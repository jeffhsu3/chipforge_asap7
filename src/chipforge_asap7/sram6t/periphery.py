"""The 6T macro's clocking, control and decode, and its netlist.

One ``CLK``, one port.  An access starts on CLK's rising edge if ``CEB`` was
low there; ``WEB`` low makes it a write.  The macro is the split column
(`chipforge_asap7.sram6t.column`) once per data bit, in two half words as
GT2N's centered 6T macro is: bits ``[0, h)`` above a centre band and
``[h, bits)`` below it.  Each half has its own wordline drivers for each side
of its spines, ``WLU[k]``/``WLU_R[k]`` and ``WLL[k]``/``WLL_R[k]``; everything
else is in the centre band, once for both halves.

Address ``a`` of ``2 * wordlines * 4`` words: bits 0 and 1 are the mux row,
bits ``2 .. 2 + log2(wordlines)`` the word slot, and the top bit the side
(left or right array), as `ColumnSpec.location` maps a word.

The band holds:

* **enable latch** (`RomAddressLatchRowSpec`, one latch on ``CLK``): ``CEB``,
  held while CLK is high, as ``CEBL``.
* **controller** (`control_row`): the NOR ROM's edge controller, as the 1R1W
  macro's read port uses it (`chipforge_asap7.sram1r1w.periphery.control_row`).
  CLK's rise latches a request; ``PRECHN`` rises (precharge off), then
  ``WLEN`` (the wordline enable), then, once the replica bitline has fallen,
  ``SAMPLE``; ``DONE`` drops the request and they fall in reverse.
* **mode gates** (`mode_row`): ``wrena = WLEN . WE`` (and ``wrenan``, its
  NAND), ``SAE = SAMPLE . !WE``.  A write holds its driver for the whole
  wordline pulse; a read samples once the replica says the bitlines have split.
* **address latches** (`RomAddressLatchRowSpec` on ``PRECHN``): the address,
  ``WEB`` and ``DIN``, held through the access.  They are cut into the rows
  the control end's width holds (`MacroSpec.access_latches`), each row with
  its own clock inverter, as they are drawn.
* **literal row** (`literal_row`): the complements of the latched bits,
  ``CE``, ``WE`` and ``ALN<k>``, each an inverter on its latch's ``Q``.  The
  latch row's layout has no pin on its own complement node.
* **select row** (`select_row`): each side's column selects, the ``B`` lines,
  and past `RANK_BITS` the rank's predecoded groups.
* **rank** (`rank_row`): one ``PS`` line per slice of each side.

Decode, from the latched address ``AL<k>`` and its complement ``ALN<k>``:

* ``YSEL[r]``/``YSEL_R[r]`` (and complements): bits 0 and 1 and the side,
  ``NAND3 -> INV -> INV``.  The other side's selects stay off;
* ``B[j] = WLEN . a2 . a3``, ``NAND3 -> INV`` chain, shared by both sides;
* ``PS[v]``: the upper bits, side included (the address's top bits), one
  AND per slice of either side: ``v = side * slices + slice``;
* each half's slices: ``WL{h}[4s + j] = PS[s] . B[j]`` on the left,
  ``WL{h}_R[4s + j] = PS[slices + s] . B[j]`` on the right.

Both sides share one ``PRECHN``: the side not accessed has neither a
wordline nor a select on, so its bitlines just float at the precharge for
the access.

The replica (`replica.py`): `replica_cells` replica cells read 0 onto a real
column's bitline, ``RBLR``, on a wordline ``RWLR`` loaded about as a half's
and driven from ``RB`` as a slice drives one (`replica_row`).  ``SAMPLE``
waits for it.  A write's wordline pulse is the same replica delay plus the
``DONE`` chain.

The netlist is flat outside the columns: one `Transistor` per device on the
macro's nets.  Each bit's column is an instance of `column_netlist`, with
the dummy end rows its place in its half's stack gives it
(`MacroSpec.column_of`).  It is the drawn macro's netlist (`macro.py`)
flattened, device for device.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

from ..devices.driver_slice import RUNSET_ACTIVE_FINS, DriverSliceSpec
from ..devices.finfet import MAX_FINS
from ..devices.gate_row import Gate, GateRowSpec
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_netlist import Transistor
from ..devices.rom_wire import OHM_PER_UM, WIRE_FF_PER_UM
from ..devices.sizing import LogicalEffortModel, size_decoder
from ..sram1r1w.periphery import (
    FINGER_FINS,
    RANK_BITS,
    _chain,
    _fingers,
    _gate_row,
    _groups,
    _latch_row,
    _slice_driver,
    _slice_nand,
    _taper,
)
from ..sram1r1w.periphery import control_row as _edge_controller
from .array import WORDLINE_M3_NM
from .column import MUX, ColumnSpec, column_netlist, column_pins, io_spec

__all__ = [
    "MacroSpec",
    "auto_control_fingers",
    "auto_done_delay",
    "control_row",
    "decode_devices",
    "literal_row",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "mode_row",
    "rank_row",
    "replica_row",
    "select_row",
]

#: One column's height, um: a wordline crosses this much of each bit.
COLUMN_UM = MUX * 0.270
#: What one 6T cell's two 2-fin pass gates present to its wordline: the 8T
#: figure, 0.181 fF, less its 0.594 um of wire.
WORDLINE_GATE_FF_PER_CELL = 0.181 - 0.594 * WIRE_FF_PER_UM
#: The tallest post-decode NAND a wordline driver slice takes (fins): the
#: tallest device there is (`finfet.MAX_FINS`, from the released collateral).
#: ASAP7's ACTIVE.W.2 asks for a whole number of fins and names no maximum;
#: the public KLayout runset lists heights to 12 fins only
#: (`RUNSET_ACTIVE_FINS`) and reports a taller NAND falsely, so a slice past
#: 64 bits is not `drc_verifiable` there.  gdscheck checks the rule itself.
#: The driver's own rows are still cut at 12 fins: more rows cost them nothing.
SLICE_NAND_FINS = MAX_FINS
#: The wide wordline's capacitance over the bitcell's, per um.  A field solve
#: (``scripts/sram6t_wordline_cap.py``, FasterCap) of one wordline among its
#: neighbours, over the array's own M1 and M2 and under each column's two M4
#: ties, at the open stack's heights and k = 2.7, gives 0.185 fF/um at 54 nm
#: against 0.119 at 18 nm: 1.51 and 1.60 at solver tolerances of 5 and 3%.
#: Scaling the nominal figure by the ratio (0.31 fF/um) is the heavier
#: reading; adding the solved difference to it would give 0.27.
WIDE_WORDLINE_CAP_RATIO = 1.55
#: A stack this many bits wide or less keeps the bitcell's own 18 nm wordline;
#: a wider one (more than 32 columns a half) draws `WIDE_WORDLINE_M3_NM`.
#: At 64 columns the 18 nm line is 11.6 kOhm from end to end: the far cell's
#: wordline rises late and low, and neither a longer sense delay nor more
#: ``SAE`` risers recover the far read.
WIDE_WORDLINE_BITS = 64
#: The wide wordline: three times the bitcell's, 54 nm from the next one.
WIDE_WORDLINE_M3_NM = 54
#: A wordline's M3 capacitance (fF/um) by its width (nm): the bitcell's is
#: the nominal wire figure, the wide one's that times the solved ratio.
WORDLINE_M3_FF_PER_UM = {WORDLINE_M3_NM: WIRE_FF_PER_UM, WIDE_WORDLINE_M3_NM: WIRE_FF_PER_UM * WIDE_WORDLINE_CAP_RATIO}


def wordline_ff_per_cell(m3_nm: int = WORDLINE_M3_NM) -> float:
    """What one 6T cell presents to its wordline: its pass gates and its 0.270 um of M3."""
    return WORDLINE_GATE_FF_PER_CELL + 0.270 * WORDLINE_M3_FF_PER_UM[m3_nm]


def wordline_ohm_per_um(m3_nm: int = WORDLINE_M3_NM) -> float:
    """A wordline's M3 resistance by its drawn width: the layer's sheet resistance."""
    return OHM_PER_UM["M3"] * WORDLINE_M3_NM / m3_nm


WORDLINE_FF_PER_CELL = wordline_ff_per_cell()
#: Fins each select line drives per bit: two 3-fin mux pass gates (one leaf).
SELECT_FINS_PER_BIT = 6
#: Fins ``SAE`` drives per bit: the amplifier's two 3-fin tails and four
#: 3-fin precharge pFETs.
SAE_FINS_PER_BIT = 18
#: Fins of ``wrena`` and ``wrenan`` per bit (the write driver's pass gates;
#: ``wrenan`` also its two pull-down gates).
WRENA_FINS_PER_BIT = 6
WRENAN_FINS_PER_BIT = 12
SIDES = ("L", "R")
#: The widths (nm) that set the band's: a half array's outer end (edge filler
#: and cap) and each of its bitcells (`array.half_geometry` measures them),
#: the strips' overhang past each edge of the columns, and the supply margin
#: the control end gives up on the left (`centre.SUPPLY_MARGIN`).
HALF_END_NM, BITCELL_NM, STRIP_OVERHANG_NM, SUPPLY_MARGIN_NM = 216, 108, 108, 108
#: The control end's gate pitch, and a latch row's tap past its end (nm).
GATE_PITCH_NM, LATCH_TAP_NM = 54, 108
#: The widest control-end row, its tap included (nm).  The row's one tap is
#: at its end, and ACTIVE.LUP.1 allows 30 um from an active to its tap: less
#: the strips' margin (`strips.ONE_TAP_STRIP_UM`).  A wider macro's control
#: end (past 128 word slots a side) takes more rows.
ROW_TAP_REACH_NM = 28_000
#: The most fingers the replica's ``RB`` load takes in one gate (21.7 um),
#: or as many as a narrower control-end row holds (`_load_gate_fingers`):
#: a heavier load is cut into equal gates, each its own net, that fit
#: control-end rows (at 128 word slots a side and 64 bits it is 572).
MAX_LOAD_FINGERS = 400


def auto_control_fingers(wordlines: int, bits: int) -> int:
    """Default controller output driver fingers scaling with ``PRECHN`` fanout."""
    _ = wordlines
    if bits <= 16:
        return 4
    if bits <= 32:
        return 8
    return 12


def auto_done_delay(wordlines: int, bits: int) -> int:
    """Default odd ``done_delay`` inverter count scaling with M5 ``SAE`` riser RC.

    Past `WIDE_WORDLINE_BITS` the far column waits on its wordline too, and
    13 inverters fire ``SAE`` before its bitlines have split.
    """
    _ = wordlines
    if bits <= 32:
        return 9
    return 13 if bits <= WIDE_WORDLINE_BITS else 21


@dataclass(frozen=True)
class MacroSpec:
    """A ``2 * wordlines * 4`` word by `bits` macro, in two half words.

    Args:
        wordlines: word slots on each side of the spine; a power of two, 4 to 512.
        bits: data bits, one split column each; the upper half takes ``ceil(bits / 2)``.
        done_delay: inverters (odd) from ``SAMPLE`` to ``DONE``: how long the
            amplifier stays enabled, and how much of the write pulse follows
            the replica.  Defaults via `auto_done_delay`.
        replica_cells: cells discharging the replica bitline.
        control_fingers: fingers of each controller output driver.  Defaults
            via `auto_control_fingers`.
    """

    wordlines: int = 16
    bits: int = 2
    done_delay: int | None = None
    replica_cells: int = 2
    control_fingers: int | None = None
    model: LogicalEffortModel = field(default_factory=LogicalEffortModel, repr=False)

    def __post_init__(self) -> None:
        w = self.wordlines
        if not 4 <= w <= 512 or w & (w - 1):
            raise ValueError(f"wordlines must be a power of two, 4 to 512, got {w}")
        if self.bits < 2:
            raise ValueError(f"bits must be at least 2, one per half, got {self.bits}")
        if self.done_delay is None:
            object.__setattr__(self, "done_delay", auto_done_delay(w, self.bits))
        if self.control_fingers is None:
            object.__setattr__(self, "control_fingers", auto_control_fingers(w, self.bits))
        if self.done_delay < 1 or self.done_delay % 2 == 0:
            raise ValueError(f"done_delay must be odd and positive, got {self.done_delay}")
        if self.control_fingers < 1:
            raise ValueError(f"control_fingers must be positive, got {self.control_fingers}")
        if not 1 <= self.replica_cells <= w:
            raise ValueError(f"replica_cells must be 1..{w}, got {self.replica_cells}")

    @property
    def words(self) -> int:
        return 2 * self.wordlines * MUX

    @property
    def address_bits(self) -> int:
        return self.words.bit_length() - 1

    @property
    def side_bit(self) -> int:
        return self.address_bits - 1

    @property
    def upper_bits(self) -> int:
        """Address bits the ``PS`` lines decode: the slot's above ``B``'s, and the side."""
        return self.address_bits - 4

    @property
    def slices(self) -> int:
        """Slices on each side."""
        return self.wordlines // 4

    @property
    def halves(self) -> dict[str, range]:
        h = (self.bits + 1) // 2
        return {"U": range(h), "L": range(h, self.bits)}

    def half_of(self, bit: int) -> str:
        return "U" if bit in self.halves["U"] else "L"

    def location(self, address: int) -> dict[str, int | str]:
        return self.column.location(address)

    @property
    def wordline_m3_nm(self) -> int:
        """The wordlines' width on M3: the bitcell's, or wide past `WIDE_WORDLINE_BITS`."""
        return WIDE_WORDLINE_M3_NM if self.bits > WIDE_WORDLINE_BITS else WORDLINE_M3_NM

    @property
    def wordline_ohm_per_um(self) -> float:
        return wordline_ohm_per_um(self.wordline_m3_nm)

    @property
    def wordline_wire_ff_per_um(self) -> float:
        return WORDLINE_M3_FF_PER_UM[self.wordline_m3_nm]

    @property
    def column(self) -> ColumnSpec:
        """A column inside a stack: without its dummy end rows."""
        return ColumnSpec(self.wordlines, bottom=False, top=False, wordline_m3=self.wordline_m3_nm)

    def column_of(self, bit: int) -> ColumnSpec:
        """Bit `bit`'s column: the dummy end row closes its half's stack below
        the column next to the band and above the last (`stack.py`)."""
        bits = self.halves[self.half_of(bit)]
        j = bits.index(bit)
        return replace(self.column, bottom=j == 0, top=j == len(bits) - 1)

    @property
    def name(self) -> str:
        return f"sram6t_{self.words}x{self.bits}"

    @property
    def wordline_load_ff(self) -> float:
        """One half's wordline: every cell along it."""
        return wordline_ff_per_cell(self.wordline_m3_nm) * len(self.halves["U"]) * MUX

    @property
    def slice_stage_effort(self) -> float:
        """The wordline driver's stage effort: 4, raised when the NAND would outgrow a device.

        At 4 the post-decode NAND grows with the wordline's load.  To 64 bits
        it is 12 fins at most.  Past that it is taller, up to
        `SLICE_NAND_FINS`; where the load asks for more still, a higher
        effort holds the NAND there and gives the driver fewer fins than the
        load asks at 4.
        """

        def nand_fins(effort: float) -> int:
            return size_decoder(self.wordline_load_ff, self.wordlines, stage_effort=effort).nand_rows[0][0]

        effort = 4.0
        while nand_fins(effort) > SLICE_NAND_FINS:
            effort += 0.25
        return effort

    @cached_property
    def slice(self) -> DriverSliceSpec:
        sizing = size_decoder(self.wordline_load_ff, self.wordlines, stage_effort=self.slice_stage_effort)
        return DriverSliceSpec.from_sizing(sizing, max_active_fins=RUNSET_ACTIVE_FINS)

    # ── Sizing ────────────────────────────────────────────────────────────────
    @property
    def _slice_input_fins(self) -> int:
        nand = self.slice.nand
        return nand.fingers * (nand.n_band.spec.fins + nand.p_band.spec.fins)

    @property
    def select_fingers(self) -> int:
        return _fingers(SELECT_FINS_PER_BIT * self.bits)

    @property
    def b_fingers(self) -> tuple[int, ...]:
        """Each ``B`` line: one slice NAND input per slice, both sides, both halves."""
        return _taper(_fingers(4 * self.slices * self._slice_input_fins))

    @property
    def sae_fingers(self) -> tuple[int, ...]:
        return _taper(_fingers(SAE_FINS_PER_BIT * self.bits))

    @property
    def sae_m5_tracks(self) -> int:
        """Parallel M5 risers carrying ``SAE`` up each column stack.

        One to 32 bits, two to 64.  Past that the pulse reaches the far
        column of a 64-column stack too low on two risers to fire its sense
        amplifier, so it takes four.
        """
        if self.bits <= 32:
            return 1
        return 2 if self.bits <= WIDE_WORDLINE_BITS else 4

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def controller(self) -> GateRowSpec:
        return control_row(self.done_delay, self.control_fingers)

    @property
    def mode(self) -> GateRowSpec:
        return mode_row(self)

    @property
    def control_width_nm(self) -> int:
        """The control end's width, nm: the band's (a column and the strips'
        overhang past each of its edges) less the supply margin.  `centre`
        checks it against the drawn band."""
        half = HALF_END_NM + (self.wordlines + 2) * BITCELL_NM
        return 2 * half + io_spec().width + 2 * STRIP_OVERHANG_NM - SUPPLY_MARGIN_NM

    @property
    def control_row_nm(self) -> int:
        """The widest row the control end holds, nm: a gate pitch inside its
        width, and within `ROW_TAP_REACH_NM` of its tap."""
        return min(self.control_width_nm - GATE_PITCH_NM, ROW_TAP_REACH_NM)

    @property
    def access_latches(self) -> tuple[tuple[tuple[str, str], ...], ...]:
        """The access latches' ``(D, Q)`` nets (the address, ``WEB``, each
        ``DIN``), cut into the rows the control end holds: as many to a row as
        fit, with its tap, in `control_row_nm`.  Each row has its own clock
        inverter."""
        a = self.address_bits
        access = [(f"ADDR<{k}>", f"AL<{k}>") for k in range(a)] + [("WEB", "RE")]
        access += [(f"DIN<{i}>", f"DL<{i}>") for i in range(self.bits)]
        room = self.control_row_nm - LATCH_TAP_NM
        fit = 1
        while fit < len(access) and RomAddressLatchRowSpec(latches=fit + 1).width <= room:
            fit += 1
        return tuple(tuple(access[k : k + fit]) for k in range(0, len(access), fit))

    @property
    def literals(self) -> GateRowSpec:
        return literal_row(self)

    @property
    def select(self) -> GateRowSpec:
        return select_row(self)

    @property
    def replica(self) -> GateRowSpec:
        return replica_row(self)

    @property
    def rank(self) -> GateRowSpec:
        return rank_row(self)


def macro_pins(spec: MacroSpec) -> tuple[str, ...]:
    return (
        "CLK",
        "CEB",
        "WEB",
        *(f"ADDR<{k}>" for k in range(spec.address_bits)),
        *(f"DIN<{i}>" for i in range(spec.bits)),
        *(f"DOUT<{i}>" for i in range(spec.bits)),
        "VDD",
        "VSS",
    )


# ── Rows ──────────────────────────────────────────────────────────────────────
def control_row(delay: int, fingers: int) -> GateRowSpec:
    """The NOR ROM's edge controller, sampling once the replica bitline ``RBL`` falls."""
    row = _edge_controller("R", delay, fingers)
    return replace(row, name=f"sram6t_control_d{delay}_f{fingers}")


def mode_row(spec: MacroSpec) -> GateRowSpec:
    """``wrenan = NAND(WLEN, WE)``, ``wrena``; ``SAE = SAMPLE . !WE`` (``RE`` is the
    latched ``WEB``)."""
    wd = _fingers(WRENAN_FINS_PER_BIT * spec.bits)
    gates = [
        Gate("wrenan", "nand2", ("WLEN", "WE"), wd),
        Gate("wrena", "inv", ("wrenan",), _fingers(WRENA_FINS_PER_BIT * spec.bits)),
        Gate("SAEN", "nand2", ("SAMPLE", "RE")),
        *_chain("SAEN", "SAE", spec.sae_fingers),
    ]
    return GateRowSpec(
        tuple(gates),
        inputs=("WLEN", "WE", "SAMPLE", "RE"),
        outputs=("wrena", "wrenan", "SAE"),
        name=f"sram6t_mode_{spec.words}x{spec.bits}",
    )


def literal_row(spec: MacroSpec) -> GateRowSpec:
    """``CE``, ``WE`` and every ``ALN<k>``: an inverter on each latch's ``Q``."""
    gates = [Gate("CE", "inv", ("CEBL",)), Gate("WE", "inv", ("RE",))]
    gates += [Gate(f"ALN<{k}>", "inv", (f"AL<{k}>",), 2) for k in range(spec.address_bits)]
    return GateRowSpec(
        tuple(gates),
        inputs=tuple(g.ins[0] for g in gates),
        outputs=tuple(g.out for g in gates),
        name=f"sram6t_literals_{spec.words}x{spec.bits}",
    )


def _lit(bit: int, value: int) -> str:
    """Latched address bit `bit` (``value`` 1) or its complement (0)."""
    return f"AL<{bit}>" if value else f"ALN<{bit}>"


def _group_line(group: int, value: int) -> str:
    return f"G{group}[{value}]"


def _rank_groups(bits: int) -> tuple[int, ...]:
    """Predecode group widths, smallest first so the top side bit sits in the
    largest group (e.g. ``(2, 3)`` at 5 upper bits -> 4 + 4 = 8 literals per
    rank row instead of 8 + 2 = 10)."""
    return tuple(reversed(_groups(bits)))


def _select_name(side: str, net: str, row: int) -> str:
    return f"{net}{'' if side == 'L' else '_R'}[{row}]"


def select_row(spec: MacroSpec) -> GateRowSpec:
    """Each side's column selects, the ``B`` lines, the replica's ``RB``, and the rank's groups."""
    gates: list[Gate] = []
    outputs: list[str] = []
    for s, side in enumerate(SIDES):
        for k in range(MUX):
            yb = f"YB{side}{k}"
            ysel, yseln = _select_name(side, "YSEL", k), _select_name(side, "YSELN", k)
            gates += [
                Gate(yb, "nand3", (_lit(0, k & 1), _lit(1, k >> 1 & 1), _lit(spec.side_bit, s))),
                Gate(ysel, "inv", (yb,), spec.select_fingers),
                Gate(yseln, "inv", (ysel,), spec.select_fingers),
            ]
            outputs += [ysel, yseln]
    for j in range(4):
        gates.append(Gate(f"BN{j}", "nand3", ("WLEN", _lit(2, j & 1), _lit(3, j >> 1 & 1))))
        gates += _chain(f"BN{j}", f"B[{j}]", spec.b_fingers)
        outputs.append(f"B[{j}]")
    if spec.upper_bits > RANK_BITS:
        loads = spec.slices  # rank gates on each group line, at least
        start = 4
        for g, width in enumerate(_rank_groups(spec.upper_bits)):
            for v in range(1 << width):
                lits = tuple(_lit(start + b, v >> b & 1) for b in range(width))
                line = _group_line(g, v)
                gates += [
                    Gate(f"{line}N", f"nand{width}", lits),  # type: ignore[arg-type]
                    Gate(line, "inv", (f"{line}N",), _fingers(loads * FINGER_FINS)),
                ]
                outputs.append(line)
            start += width
    gates.append(Gate("RBN", "nand3", ("WLEN", "WLEN", "WLEN")))
    gates += _chain("RBN", "RB", spec.b_fingers)
    outputs.append("RB")
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    return GateRowSpec(tuple(gates), inputs=tuple(sorted(used)), outputs=tuple(outputs),
                       name=f"sram6t_select_{spec.words}x{spec.bits}")  # fmt: skip


def rank_row(spec: MacroSpec) -> GateRowSpec:
    """The ``PS`` gates, one per slice of each side: left slices, then right."""
    u = spec.upper_bits
    gates: list[Gate] = []
    lines = 2 * spec.slices
    for v in range(lines):
        out = f"PS[{v}]"
        if u == 1:
            gates.append(Gate(out, "inv", (_lit(4, 1 - v),)))
            continue
        if u <= RANK_BITS:
            ins = tuple(_lit(4 + b, v >> b & 1) for b in range(u))
        else:
            ins_list, shift = [], 0
            for g, width in enumerate(_rank_groups(u)):
                ins_list.append(_group_line(g, v >> shift & ((1 << width) - 1)))
                shift += width
            ins = tuple(ins_list)
        gates += [Gate(f"PSN{v}", f"nand{len(ins)}", ins), Gate(out, "inv", (f"PSN{v}",))]  # type: ignore[arg-type]
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    return GateRowSpec(tuple(gates), inputs=tuple(sorted(used)),
                       outputs=tuple(f"PS[{v}]" for v in range(lines)),
                       name=f"sram6t_rank_{spec.words}x{spec.bits}")  # fmt: skip


# ── Devices ───────────────────────────────────────────────────────────────────
def wordline_net(half: str, side: str, slot: int) -> str:
    return f"WL{half}{'' if side == 'L' else '_R'}[{slot}]"


def _slices(spec: MacroSpec) -> list[Transistor]:
    """Every half's slices on both sides: ``WL{h}[4s + j] = PS[side * slices + s] . B[j]``."""
    out = []
    for half, bits in spec.halves.items():
        if not bits:
            continue
        for si, side in enumerate(SIDES):
            for s in range(spec.slices):
                ps = f"PS[{si * spec.slices + s}]"
                for j in range(4):
                    i = 4 * s + j
                    node, tag = f"WN{half}{side}{i}", f"{half}{side}{i}_"
                    out += _slice_nand(spec.slice.nand, ps, f"B[{j}]", node, f"WS{tag}")
                    out += _slice_driver(spec.slice.inverter, node, wordline_net(half, side, i), f"WD{tag}")
    return out


def decode_devices(spec: MacroSpec) -> list[Transistor]:
    """The select row, rank and slices: from ``AL<k>``, ``ALN<k>`` and ``WLEN`` to the
    selects and every half's wordlines on both sides."""
    return _gate_row(spec.select, "S_") + _gate_row(spec.rank, "K_") + _slices(spec)


def _load_gate_fingers(spec: MacroSpec) -> int:
    """The most fingers one ``RB`` load gate takes: `MAX_LOAD_FINGERS`, or
    what a control-end row holds beside its tap where that is fewer (at 64
    word slots a side, 320)."""
    alone = GateRowSpec((Gate("RBX", "inv", ("RB",), 1),), inputs=("RB",), outputs=(), tap=True, name="load")
    return min(MAX_LOAD_FINGERS, spec.control_row_nm // GATE_PITCH_NM - alone.columns)


def replica_row(spec: MacroSpec) -> GateRowSpec:
    """The replica wordline's driver: ``RWLR`` from ``RB`` as a slice drives a
    wordline from its ``B`` line (a NAND, then an inverter), and on ``RB`` an
    inverter whose input is about the rest of a ``B`` line's slice inputs
    (``RBX``; cut into ``RBX0``, ``RBX1``, ... past `MAX_LOAD_FINGERS`)."""
    nand, inverter = spec.slice.nand, spec.slice.inverter
    load_fins = (4 * spec.slices - 1) * spec._slice_input_fins
    gate_fins = 4 + 4  # one finger of a row's inverter: 4 fins each way
    drive = inverter.fingers * inverter.rows[0][0]
    fingers = max(1, round(load_fins / gate_fins))
    parts = -(-fingers // _load_gate_fingers(spec))
    loads = tuple(
        Gate("RBX" if parts == 1 else f"RBX{k}", "inv", ("RB",), fingers // parts + (k < fingers % parts))
        for k in range(parts)
    )
    gates = (
        *loads,
        Gate("RPWN", "nand2", ("RB", "RB"), nand.fingers),
        Gate("RWLR", "inv", ("RPWN",), max(1, round(drive / 4))),
    )
    return GateRowSpec(gates, inputs=("RB",), outputs=("RWLR",), name=f"sram6t_replica_{spec.words}x{spec.bits}")


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the columns."""
    out = _latch_row(RomAddressLatchRowSpec(latches=1), "CLK", {"D<0>": "CEB", "Q<0>": "CEBL"}, "E_")
    out += _gate_row(spec.controller, "C_", {
        "CLK": "CLK", "EB": "CE", "RBL": "RBLR", "PRECHN": "PRECHN", "EVAL": "WLEN", "SAMPLE": "SAMPLE"})  # fmt: skip
    out += _gate_row(spec.mode, "W_")
    for c, chunk in enumerate(spec.access_latches):
        nets = {}
        for k, (d, q) in enumerate(chunk):
            nets |= {f"D<{k}>": d, f"Q<{k}>": q}
        out += _latch_row(RomAddressLatchRowSpec(latches=len(chunk)), "PRECHN", nets, f"A{c}_")
    out += _gate_row(spec.literals, "N_")
    return out + decode_devices(spec) + _gate_row(spec.replica, "R_")


def macro_cdl(spec: MacroSpec) -> str:
    """The macro: the column subcircuits, then the periphery flat and one column per bit."""
    from .replica import replica_column_netlist, replica_nets
    from .stack import _cdl_blocks

    columns = {i: spec.column_of(i) for i in range(spec.bits)}
    blocks: dict[str, str] = {}
    for s in dict.fromkeys(columns.values()):
        for key, text in _cdl_blocks(column_netlist(s)).items():
            blocks.setdefault(key, text)
    for key, text in _cdl_blocks(replica_column_netlist(spec)).items():
        blocks.setdefault(key, text)
    lines = list(blocks.values())
    lines.append(f".SUBCKT {spec.name} {' '.join(macro_pins(spec))}")
    lines += [d.cdl() for d in macro_devices(spec)]
    shared = {"OE": "VDD", "OEB": "VSS", "PRECHN_R": "PRECHN", "WRENA": "wrena", "WRENAN": "wrenan"}
    for i in range(spec.bits):
        half = spec.half_of(i)
        nets = {**shared, "D": f"DL<{i}>", "Q": f"DOUT<{i}>"}
        for w in range(spec.wordlines):
            nets[f"WL[{w}]"] = wordline_net(half, "L", w)
            nets[f"WL_R[{w}]"] = wordline_net(half, "R", w)
        lines.append(f"Xbit{i} {' '.join(nets.get(p, p) for p in column_pins(columns[i]))} {columns[i].name}")
    rep = replica_nets(spec)
    replica = list(_cdl_blocks(replica_column_netlist(spec)))[-1]
    lines.append(f"Xreplica {' '.join(rep[p] for p in [*column_pins(ColumnSpec(spec.wordlines)), 'RBL'])} {replica}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)
