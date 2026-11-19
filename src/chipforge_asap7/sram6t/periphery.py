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
  ``WEB`` and ``DIN``, held through the access.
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

The replica (`_replica`): `replica_cells` cells read 0 onto a bitline loaded
like one side's, on a wordline loaded like a half's and driven from ``WLEN``
through a slice, as a real wordline is.  ``SAMPLE`` waits for it.  A write's
wordline pulse is the same replica delay plus the ``DONE`` chain.

The netlist is flat outside the columns: one `Transistor` per device on the
macro's nets.  Each bit's column is an instance of `column_netlist`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property

from ..devices.driver_slice import DriverSliceSpec
from ..devices.gate_row import Gate, GateRowSpec
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_netlist import Transistor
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
    _t,
    _taper,
)
from ..sram1r1w.periphery import control_row as _edge_controller
from .column import MUX, ColumnSpec, column_netlist, column_pins

__all__ = [
    "MacroSpec",
    "control_row",
    "decode_devices",
    "literal_row",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "mode_row",
    "rank_row",
    "select_row",
]

#: One column's height, um: a wordline crosses this much of each bit.
COLUMN_UM = MUX * 0.270
#: What one 6T cell presents to its wordline: its two 2-fin pass gates (the
#: 8T figure, 0.181 fF, less its 0.594 um of wire) and its 0.270 um of M3.
WORDLINE_FF_PER_CELL = 0.181 - 0.594 * 0.2 + 0.270 * 0.2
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


@dataclass(frozen=True)
class MacroSpec:
    """A ``2 * wordlines * 4`` word by `bits` macro, in two half words.

    Args:
        wordlines: word slots on each side of the spine; a power of two, 4 to 512.
        bits: data bits, one split column each; the upper half takes ``ceil(bits / 2)``.
        done_delay: inverters (odd) from ``SAMPLE`` to ``DONE``: how long the
            amplifier stays enabled, and how much of the write pulse follows
            the replica.
        replica_cells: cells discharging the replica bitline.
        control_fingers: fingers of each controller output driver.
    """

    wordlines: int = 16
    bits: int = 2
    done_delay: int = 9
    replica_cells: int = 2
    control_fingers: int = 4
    model: LogicalEffortModel = field(default_factory=LogicalEffortModel, repr=False)

    def __post_init__(self) -> None:
        w = self.wordlines
        if not 4 <= w <= 512 or w & (w - 1):
            raise ValueError(f"wordlines must be a power of two, 4 to 512, got {w}")
        if self.bits < 2:
            raise ValueError(f"bits must be at least 2, one per half, got {self.bits}")
        if self.done_delay < 1 or self.done_delay % 2 == 0:
            raise ValueError(f"done_delay must be odd and positive, got {self.done_delay}")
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
    def column(self) -> ColumnSpec:
        """The netlist's column: without its dummy end rows."""
        return ColumnSpec(self.wordlines, bottom=False, top=False)

    @property
    def name(self) -> str:
        return f"sram6t_{self.words}x{self.bits}"

    @property
    def wordline_load_ff(self) -> float:
        """One half's wordline: every cell along it."""
        return WORDLINE_FF_PER_CELL * len(self.halves["U"]) * MUX

    @cached_property
    def slice(self) -> DriverSliceSpec:
        return DriverSliceSpec.from_sizing(size_decoder(self.wordline_load_ff, self.wordlines), max_active_fins=12)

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

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def controller(self) -> GateRowSpec:
        return control_row(self.done_delay, self.control_fingers)

    @property
    def mode(self) -> GateRowSpec:
        return mode_row(self)

    @property
    def latch_rows(self) -> dict[str, RomAddressLatchRowSpec]:
        """The enable latch (on CLK); the address, ``WEB`` and ``DIN`` (on ``PRECHN``)."""
        return {
            "enable": RomAddressLatchRowSpec(latches=1),
            "access": RomAddressLatchRowSpec(latches=self.address_bits + 1 + self.bits),
        }

    @property
    def literals(self) -> GateRowSpec:
        return literal_row(self)

    @property
    def select(self) -> GateRowSpec:
        return select_row(self)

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
        for g, width in enumerate(_groups(spec.upper_bits)):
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
            for g, width in enumerate(_groups(u)):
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


def _replica(spec: MacroSpec) -> list[Transistor]:
    """A bitline loaded as one side's, `replica_cells` cells reading 0 onto it, on a
    wordline loaded as one half's and driven from ``RB`` through a slice."""
    slice_ = spec.slice
    out = _slice_nand(slice_.nand, "RB", "RB", "RPWN", "RPS_")
    out += _slice_driver(slice_.inverter, "RPWN", "RWLR", "RPD_")
    # RB carries one slice NAND; a B line one per slice on each side of each half.
    nand = slice_.nand
    for c in range(4 * spec.slices - 1):
        for k in range(nand.fingers):
            out += [
                _t(f"MRPBN{c}_{k}", "VSS", "RB", "VSS", "n", nand.n_band.spec.fins),
                _t(f"MRPBP{c}_{k}", "VDD", "RB", "VDD", "p", nand.p_band.spec.fins),
            ]
    cells = len(spec.halves["U"]) * MUX
    for c in range(cells * 2 - spec.replica_cells):
        out.append(Transistor(f"MRPL{c}", "VSS", "RWLR", "VSS", "VSS", "nmos_sram", 20, 2))
    for c in range(spec.replica_cells):
        q = f"RPQ{c}"
        out += [
            Transistor(f"MRPA{c}", "RBLR", "RWLR", q, "VSS", "nmos_sram", 20, 2),
            Transistor(f"MRPD{c}", q, "VDD", "VSS", "VSS", "nmos_sram", 20, 2),
        ]
    for c in range(spec.wordlines - spec.replica_cells):
        out.append(Transistor(f"MRPO{c}", "RBLR", "VSS", "VDD", "VSS", "nmos_sram", 20, 2))
    # The precharge and a leaf's pass gates, as a real bitline's.
    out += [
        _t("MRPPRE", "RBLR", "PRECHN", "VDD", "p", 3),
        _t("MRPMN", "RBLR", "VSS", "VDD", "n", 3),
        _t("MRPMP", "VDD", "VDD", "RBLR", "p", 3),
    ]
    return out


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the columns."""
    a, b = spec.address_bits, spec.bits
    rows = spec.latch_rows
    out = _latch_row(rows["enable"], "CLK", {"D<0>": "CEB", "Q<0>": "CEBL"}, "E_")
    out += _gate_row(spec.controller, "C_", {
        "CLK": "CLK", "EB": "CE", "RBL": "RBLR", "PRECHN": "PRECHN", "EVAL": "WLEN", "SAMPLE": "SAMPLE"})  # fmt: skip
    out += _gate_row(spec.mode, "W_")
    access = {f"D<{k}>": f"ADDR<{k}>" for k in range(a)}
    access |= {f"Q<{k}>": f"AL<{k}>" for k in range(a)}
    access |= {f"D<{a}>": "WEB", f"Q<{a}>": "RE"}
    access |= {f"D<{a + 1 + i}>": f"DIN<{i}>" for i in range(b)}
    access |= {f"Q<{a + 1 + i}>": f"DL<{i}>" for i in range(b)}
    out += _latch_row(rows["access"], "PRECHN", access, "A_")
    out += _gate_row(spec.literals, "N_")
    return out + decode_devices(spec) + _replica(spec)


def macro_cdl(spec: MacroSpec) -> str:
    """The macro: the column subcircuits, then the periphery flat and one column per bit."""
    column = spec.column
    lines = [column_netlist(column).replace("\n.END\n", "\n")]
    lines.append(f".SUBCKT {spec.name} {' '.join(macro_pins(spec))}")
    lines += [d.cdl() for d in macro_devices(spec)]
    shared = {"OE": "VDD", "OEB": "VSS", "PRECHN_R": "PRECHN", "WRENA": "wrena", "WRENAN": "wrenan"}
    for i in range(spec.bits):
        half = spec.half_of(i)
        nets = {**shared, "D": f"DL<{i}>", "Q": f"DOUT<{i}>"}
        for w in range(spec.wordlines):
            nets[f"WL[{w}]"] = wordline_net(half, "L", w)
            nets[f"WL_R[{w}]"] = wordline_net(half, "R", w)
        lines.append(f"Xbit{i} {' '.join(nets.get(p, p) for p in column_pins(column))} {column.name}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)
