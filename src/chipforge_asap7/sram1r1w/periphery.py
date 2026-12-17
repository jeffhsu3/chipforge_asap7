"""The 1R1W macro's clocking, control and decode, and its netlist.

One ``CLK``.  Each port starts a self-timed access on CLK's rising edge if its
enable was low there, and a read and a write may share a cycle.

The macro is two mirrored half words, as GT2N's rd8t macro is: bits
``[0, h)`` above a centre band and ``[h, bits)`` below it, each half with its
own wordline drivers (`chipforge_asap7.sram1r1w.strips`) on its own
wordlines, ``WWLU``/``RWLU`` and ``WWLL``/``RWLL``.  Everything else is in the
centre band, once for both halves.

Per port, the band holds four rows:

* **enable latch** (`RomAddressLatchRowSpec` on ``CLK``, one row for both
  ports): ``WEB`` or ``REB``, held while CLK is high, as ``WEBL`` or ``REBL``.  An inverter
  in the literal row makes the port's active-high enable ``WE`` or ``RE``.
* **controller** (`control_row`): the NOR ROM's edge-triggered controller
  (`chipforge_asap7.devices.rom_control`), as a `GateRowSpec`.  CLK's rise
  latches a request; three phases rise in order and fall in reverse once
  ``DONE`` drops it:

  ====================  ===================  =========================
  controller output     write port           read port
  ====================  ===================  =========================
  ``PRECHN``            ``wprechn``          ``rprechn``
  ``EVAL``              ``wrena``            ``REN``: wordline enable
  ``SAMPLE``            ``WEN``: wordline    ``sae``, once ``READY``
  ``DONE`` delay        `write_delay`        `read_delay`
  ====================  ===================  =========================

* **address latches** (`RomAddressLatchRowSpec` on the port's ``LCK``),
  and the write port's ``DIN`` latches, cut into rows as wide as the control
  end (`MacroSpec.access_latches`).  The literal row (`literal_row`) inverts
  each latched address bit into its complement, since a latch's own
  complement node is not a pin of its row.
* **select row** (`select_row`): the column select and the ``B`` lines.

and the two ports share one **rank** of ``PS`` gates (`rank_row`), one per
wordline slice, between the two halves' slices.

The read's ``READY`` is a replica bitline, ``RBLR``: one more column at the
foot of the upper half (`MacroSpec.replica_column`), on the upper half's real
wordlines, whose row `REPLICA_ROW` holds replica cells (``QB`` on VDD, so
each reads 0).  Whatever word a read selects, one cell on its wordline
discharges ``RBLR``, through the same decode and wordline as the word's own
cell, so ``sae`` fires once a real bitline has fallen about as far as
``RBLR`` has to trip the controller, about ``VDD / 2``.
The read IO's output latch takes the word then.

Decode, from the latched address ``AL<k>`` and its complement ``ALN<k>``:

* ``ysel[k]`` (and ``yseln[k]``): bits 0 and 1, ``NAND2 -> INV -> INV``;
* ``B[j] = EN . a2 . a3``, ``NAND3 -> INV``, with ``EN`` the port's
  ``WEN`` or ``REN``;
* ``PS[s]``: the remaining bits, one AND per slice; past three bits the rank
  ANDs predecoded groups of two or three bits, made in the select row;
* each half's slice: ``WL[4s + j] = PS[s] . B[j]``.

The enable is on the four ``B`` lines rather than on every slice's select, so
the ``PS`` lines are static through an access and only ``B`` carries its edge.

The rows are the ones the control end draws (`chipforge_asap7.sram1r1w.centre`),
so this netlist is the drawn macro's.  Compared with one controller per port
fed through a gated clock, these are fused:

* ``CLKB = NAND(CLK, WE)``: the clock gate is the controller's first gate;
* ``REQ = NOR(DONE, REQB)``: there is no reset;
* ``wrenan`` is the write controller's ``EVB`` node, and ``READY`` the read
  controller's own inverter;
* the write controller's ``SN`` is a NAND2, its ``READY`` being high.

Each port's access latches hold while its ``LCK = NAND(CLKB, PN)`` is high:
from one gate after ``CLKB`` falls (``CLK`` rising with the port enabled)
until both ``CLK`` has fallen and the precharge is back on (``PN``, the
complement of ``PRECHN``).  So their hold is two gates from ``CLK``, and a
``CLK`` low phase shorter than the access cannot open them under it.

The netlist is flat outside the columns: one `Transistor` per device on the
macro's nets.  Each bit's column is an instance of `column_netlist`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property

from ..devices.driver_slice import DriverSliceSpec
from ..devices.gate_row import Gate, GateRowSpec
from ..devices.inverter import InverterSpec
from ..devices.nand import NandSpec
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_netlist import Transistor, _rows
from ..devices.sizing import LogicalEffortModel, size_decoder
from .array import MUX_ROWS, WIDE_WORDLINE_M3_NM, WORDLINE_M3_NM
from .cells import CellLibrary
from .column import ColumnSpec, column_netlist, column_pins

__all__ = [
    "CONTROLLER_NETS",
    "LATCH_CLOCKS",
    "MACRO_WORDS",
    "MAX_BITS",
    "MAX_BITS_BY_WORDS",
    "MIN_DRIVER_FINS",
    "REPLICA_ROW",
    "ROW_TAP_REACH_NM",
    "SAE_FINS_PER_BIT",
    "WIDE_CTRL_CHAIN",
    "WIDE_PN_FINGERS",
    "WIDE_WORDLINE_BITS",
    "WIDE_WORDLINE_FF_PER_CELL",
    "MacroSpec",
    "auto_control_fingers",
    "auto_read_delay",
    "auto_write_delay",
    "control_row",
    "decode_devices",
    "even_driver_rows",
    "literal_row",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "rank_row",
    "replica_nets",
    "select_row",
]

#: Supported macro depths (4 words per wordline, 8 to 256 wordlines) and width limits.
MACRO_WORDS = (32, 64, 128, 256, 512, 1024)
MAX_BITS_BY_WORDS = {32: 32, 64: 32, 128: 32, 256: 64, 512: 64, 1024: 64}
MAX_BITS = 64
#: Max control-end / latch-row span (nm) within ACTIVE.LUP.1 (30 um) minus margins.
ROW_TAP_REACH_NM = 28_000
#: Stacks wider than this widen WWL M3 to 36 nm and use 2-track tapered precharge.
WIDE_WORDLINE_BITS = 32
#: What one 8T cell presents to a 36 nm WWL (FasterCap scaled M3 cap + pass gates).
WIDE_WORDLINE_FF_PER_CELL = 0.207
#: Tapered controller stages and feedback inverter sizing past `WIDE_WORDLINE_BITS`.
WIDE_CTRL_CHAIN = (3, 8, 24)
#: M5 risers for ``rprechn`` past `WIDE_WORDLINE_BITS` (`MacroSpec.rprechn_m5_tracks`).
RPRECHN_TRACKS_WIDE = 3
WIDE_PN_FINGERS = 4

#: The column's fixed widths, nm: the write IO, the edge cap, the read IO;
#: a cell's pitch and a tap's (`ColumnSpec`).
WRITE_IO_NM, CAP_NM, READ_IO_NM, CELL_NM, TAP_NM = 1404, 216, 1620, 108, 216
#: The control end's left margin, nm, for the supply straps (as the 6T's).
SUPPLY_MARGIN_NM = 108
GATE_PITCH_NM, LATCH_TAP_NM = 54, 108
#: The replica column's replica row: its ``RBL`` is ``RBLR``.
REPLICA_ROW = 0
#: Each group of access latches' clock (`MacroSpec.access_latches`).
LATCH_CLOCKS = {"DL": "wlck", "W": "wlck", "R": "rlck", "DU": "wlck"}
#: Each controller's pins on the macro's nets.
CONTROLLER_NETS = {
    "W": {"CLK": "CLK", "EB": "WE", "PRECHN": "wprechn", "EVAL": "wrena", "SAMPLE": "WEN", "EVB": "wrenan",
          "LCK": "wlck"},
    "R": {"CLK": "CLK", "EB": "RE", "RBL": "RBLR", "PRECHN": "rprechn", "EVAL": "REN", "SAMPLE": "sae",
          "LCK": "rlck"},
}  # fmt: skip
#: One column's height, um: a wordline crosses this much of each bit.
COLUMN_UM = MUX_ROWS * 0.594
#: What one 8T cell presents to its wordline, with its 0.594 um of wire: the
#: figure OpenFinRAM sizes its slices by (``generate_asap7_8t_wl_slices.py``).
WORDLINE_FF_PER_CELL = 0.181
#: Fins of the gate on each column's select, per bit: the two mux pass gates
#: of a 6-fin transmission gate pair.
SELECT_FINS_PER_BIT = 12
#: Fins ``sae`` drives per column: the sense amplifier's two 3-fin tails and
#: four 3-fin precharge pFETs.
SAE_FINS_PER_BIT = 18
#: A gate-row finger's input: one 4-fin nFET and one 4-fin pFET.
FINGER_FINS = 8
#: Fanout a buffer finger drives.
FANOUT = 4
#: Upper address bits a rank gate takes directly; past it, predecoded groups.
RANK_BITS = 3
PORTS = {"W": "write", "R": "read"}


def auto_control_fingers(wordlines: int, bits: int) -> int:
    """Default controller output driver fingers for a ``wordlines * 4`` x ``bits`` macro."""
    _ = wordlines
    if bits <= 16:
        return 4
    if bits <= WIDE_WORDLINE_BITS:
        return 8
    return 12


def auto_read_delay(wordlines: int, bits: int) -> int:
    """Default odd ``read_delay`` inverter count scaling with M5 ``sae`` riser RC."""
    _ = wordlines
    if bits <= 12:
        return 7
    if bits <= 28:
        return 9
    if bits <= WIDE_WORDLINE_BITS:
        return 11
    return 51


def auto_write_delay(wordlines: int, bits: int) -> int:
    """Default odd ``write_delay`` inverter count scaling with ``WWL`` and ``WBL`` RC."""
    if bits <= 16:
        base = 19
    elif bits <= 20:
        base = 27
    elif bits <= 28:
        base = 39
    elif bits <= WIDE_WORDLINE_BITS:
        base = 47
    else:
        base = 83
    if wordlines >= 256:
        return max(base, 45 if bits <= 28 else (65 if bits <= WIDE_WORDLINE_BITS else 95))
    return base


def _fingers(load_fins: float) -> int:
    return max(1, math.ceil(load_fins / (FANOUT * FINGER_FINS)))


def _taper(fingers: int) -> tuple[int, ...]:
    """An odd chain of inverters ending at `fingers`, each at most `FANOUT`
    times the one before, from one finger."""
    stages = 1
    while fingers ** (1 / stages) > FANOUT:
        stages += 2
    return tuple(max(1, round(fingers ** ((k + 1) / stages))) for k in range(stages))


def _groups(bits: int) -> tuple[int, ...]:
    """Bits per predecoded group: two or three each, as few groups as can be."""
    count = math.ceil(bits / 3)
    base, extra = divmod(bits, count)
    return tuple(base + (g < extra) for g in range(count))


def _rank_groups(bits: int) -> tuple[int, ...]:
    """1R1W rank predecode groups: ``(2, 2, 2)`` at 6 upper bits (12 lines, 13 M2 levels)."""
    return (2, 2, 2) if bits == 6 else _groups(bits)


#: The fewest fins a driver row is drawn with (`DriverSliceSpec.from_sizing`'s floor).
MIN_DRIVER_FINS = 2


def even_driver_rows(spec: DriverSliceSpec) -> DriverSliceSpec:
    """`spec` with its tallest driver row split in two, balanced (at least
    `MIN_DRIVER_FINS` each), if it has an odd number of driver rows.

    The slice's rails run VSS, VDD, VSS up its NAND, then alternate up the
    driver's rows, so an even number of them puts VSS on its top rail.  The
    strip pair's outer rails are that top rail (`strips.build_strip_pair`),
    and the stacks' column IO blocks, abutted on the band's edges, carry VSS
    on the rail they share with it: a VDD top rail would short the two.
    """
    rows = spec.inverter.rows
    if len(rows) % 2 == 0:
        return spec
    k = max(range(len(rows)), key=lambda i: max(rows[i]))
    n, p = rows[k]
    halves = tuple(
        (max(a, MIN_DRIVER_FINS), max(b, MIN_DRIVER_FINS))
        for a, b in (((n + 1) // 2, (p + 1) // 2), (n // 2, p // 2))
    )
    rows = (*rows[:k], *halves, *rows[k + 1 :])
    return replace(spec, inverter=replace(spec.inverter, rows=rows))


@dataclass(frozen=True)
class MacroSpec:
    """A ``wordlines * 4`` word by `bits` macro, in two half words.

    Args:
        wordlines: wordline slots; a power of two, 4 to 1024.
        bits: data bits, one column each; the upper half takes ``ceil(bits / 2)``.
        write_delay: inverters (odd) from the write wordline's rise to its
            controller's ``DONE``: the write pulse.
        read_delay: inverters (odd) that ``sae`` stays high.
        tap_pitch: the columns' (`ColumnSpec`).
        control_fingers: fingers of each controller output driver.
    """

    wordlines: int = 32
    bits: int = 2
    write_delay: int | None = None
    read_delay: int | None = None
    tap_pitch: int | None = None
    control_fingers: int | None = None
    model: LogicalEffortModel = field(default_factory=LogicalEffortModel, repr=False)

    def __post_init__(self) -> None:
        w = self.wordlines
        if not 4 <= w <= 1024 or w & (w - 1):
            raise ValueError(f"wordlines must be a power of two, 4 to 1024, got {w}")
        if self.bits < 2:
            raise ValueError(f"bits must be at least 2, one per half, got {self.bits}")
        if self.write_delay is None:
            object.__setattr__(self, "write_delay", auto_write_delay(w, self.bits))
        if self.read_delay is None:
            object.__setattr__(self, "read_delay", auto_read_delay(w, self.bits))
        if self.control_fingers is None:
            object.__setattr__(self, "control_fingers", auto_control_fingers(w, self.bits))
        for name in ("write_delay", "read_delay"):
            value = getattr(self, name)
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be odd and positive, got {value}")
        if self.control_fingers < 1:
            raise ValueError(f"control_fingers must be positive, got {self.control_fingers}")

    @property
    def words(self) -> int:
        return self.wordlines * MUX_ROWS

    @property
    def address_bits(self) -> int:
        return self.words.bit_length() - 1

    @property
    def upper_bits(self) -> int:
        """Address bits the ``PS`` lines decode: all but the mux's and ``B``'s."""
        return self.address_bits - 4

    @property
    def slices(self) -> int:
        return self.wordlines // 4

    @property
    def halves(self) -> dict[str, range]:
        """Each half's bits: ``"U"`` above the centre band, ``"L"`` below it."""
        h = (self.bits + 1) // 2
        return {"U": range(h), "L": range(h, self.bits)}

    def half_of(self, bit: int) -> str:
        return "U" if bit in self.halves["U"] else "L"

    @property
    def wordline_m3(self) -> int:
        """Drawn M3 width (nm) for ``WWL`` inside each array row."""
        return WIDE_WORDLINE_M3_NM if self.bits > WIDE_WORDLINE_BITS else WORDLINE_M3_NM

    @property
    def column(self) -> ColumnSpec:
        return ColumnSpec(self.wordlines, self.tap_pitch, wordline_m3=self.wordline_m3)

    @property
    def replica_column(self) -> ColumnSpec:
        """The replica: a column whose row `REPLICA_ROW` is a replica row."""
        return ColumnSpec(
            self.wordlines, self.tap_pitch, replica_row=REPLICA_ROW, wordline_m3=self.wordline_m3
        )

    @property
    def name(self) -> str:
        return f"sram1r1w_{self.words}x{self.bits}"

    @property
    def wordline_load_ff(self) -> float:
        """What one half's wordline driver sees: every cell along it, with its wire."""
        per_cell = (
            WIDE_WORDLINE_FF_PER_CELL if self.bits > WIDE_WORDLINE_BITS else WORDLINE_FF_PER_CELL
        )
        return per_cell * len(self.halves["U"]) * MUX_ROWS

    @cached_property
    def slice(self) -> DriverSliceSpec:
        """Both halves' slice, sized for the larger half, with an even number
        of driver rows (`even_driver_rows`)."""
        return even_driver_rows(
            DriverSliceSpec.from_sizing(
                size_decoder(self.wordline_load_ff, self.wordlines, stage_effort=5.0), max_active_fins=12
            )
        )

    # ── Sizing ────────────────────────────────────────────────────────────────
    @property
    def _slice_input_fins(self) -> int:
        """One input of one slice NAND."""
        nand = self.slice.nand
        return nand.fingers * (nand.n_band.spec.fins + nand.p_band.spec.fins)

    @property
    def select_fingers(self) -> int:
        """Each ``ysel``/``yseln`` buffer: one select of every bit."""
        return _fingers(SELECT_FINS_PER_BIT * self.bits)

    @property
    def b_fingers(self) -> tuple[int, ...]:
        """Each ``B`` line's inverter chain: one NAND input in every slice of
        both halves.  ``B`` carries the access's edge, so it is tapered."""
        return _taper(_fingers(2 * self.slices * self._slice_input_fins))

    @property
    def rank_fingers(self) -> int:
        """Each ``PS`` inverter: one finger, all a slice's pitch leaves beside
        its NAND.  It drives four slice NAND inputs in each half, but its line
        follows the address, not the clock: it has to settle before the
        ``B`` lines rise, so a slow one adds to the address's setup time,
        not to the access."""
        return 1

    @property
    def sae_fingers(self) -> tuple[int, ...]:
        """Odd inverter chain driving ``sae`` from ``SN``.

        Small macros (``bits <= 16``) keep a single `control_fingers` inverter;
        wider macros taper for all ``bits + 1`` columns (including the replica
        column) so every stage keeps ``FO <= 4``.
        """
        if self.bits <= 16:
            return (self.control_fingers,)
        return _taper(_fingers(SAE_FINS_PER_BIT * (self.bits + 1)))

    @property
    def sae_m5_tracks(self) -> int:
        """Parallel M5 risers carrying ``sae`` up each column stack."""
        return 2 if self.bits > 16 else 1

    @property
    def wprechn_m5_tracks(self) -> int:
        """Parallel M5 risers carrying ``wprechn`` up each column stack."""
        return 2 if self.bits > WIDE_WORDLINE_BITS else 1

    @property
    def rprechn_m5_tracks(self) -> int:
        """Parallel M5 risers carrying ``rprechn`` up each column stack.

        Past 32 bits one riser is too slow: at 256x64, fast corner, precharge
        let go of the far column 259 ps after the near one, after ``sae`` had
        fired there, so the far column sensed a bitline still held high.  With
        maximum wires two still let go of it 72 ps after its read wordline
        rose; three, 20 ps after."""
        return RPRECHN_TRACKS_WIDE if self.bits > WIDE_WORDLINE_BITS else 1

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def controllers(self) -> dict[str, GateRowSpec]:
        if self.bits <= WIDE_WORDLINE_BITS:
            return {
                "W": control_row("W", self.write_delay, self.control_fingers, self.latch_clock_fingers("W")),
                "R": control_row(
                    "R",
                    self.read_delay,
                    self.control_fingers,
                    self.latch_clock_fingers("R"),
                    sample_fingers=self.sae_fingers,
                ),
            }
        return {
            "W": control_row(
                "W",
                self.write_delay,
                self.control_fingers,
                self.latch_clock_fingers("W"),
                prechn_fingers=WIDE_CTRL_CHAIN,
                eval_fingers=WIDE_CTRL_CHAIN,
                pn_fingers=WIDE_PN_FINGERS,
            ),
            "R": control_row(
                "R",
                self.read_delay,
                self.control_fingers,
                self.latch_clock_fingers("R"),
                sample_fingers=self.sae_fingers,
                prechn_fingers=WIDE_CTRL_CHAIN,
                pn_fingers=WIDE_PN_FINGERS,
            ),
        }

    def latch_clock_fingers(self, port: str) -> int:
        """``LCK``'s NAND2: the clock input of every latch on the port's
        ``LCK`` (`access_latches`), each row's ``CK`` inverter included; at
        least `control_fingers`, as the controller's other outputs, for its
        wire through the control end."""
        clock = CONTROLLER_NETS[port]["LCK"]
        fins = sum(
            fins
            for group, chunks in self.access_latches.items()
            if LATCH_CLOCKS[group] == clock
            for chunk in chunks
            for _, _, gate, _, _, fins in RomAddressLatchRowSpec(latches=len(chunk)).devices
            if gate == "PRECHN"
        )
        return max(self.control_fingers, _fingers(fins))

    @property
    def column_width_nm(self) -> int:
        """The column's width: both IO blocks, the cap, the cells and the taps."""
        pitch = self.tap_pitch or math.gcd(self.wordlines, 16)
        taps = self.wordlines // pitch
        return WRITE_IO_NM + CAP_NM + self.wordlines * CELL_NM + taps * TAP_NM + READ_IO_NM

    @property
    def control_width_nm(self) -> int:
        """The control end's width: the column's, less the supply margin.
        `centre` checks it against the drawn band."""
        return self.column_width_nm - SUPPLY_MARGIN_NM

    @property
    def access_latches(self) -> dict[str, tuple[tuple[tuple[str, str], ...], ...]]:
        """The latches on each port's ``PRECHN`` as ``(D, Q)`` nets, cut into
        rows: as many to a row as fit, with its tap, a gate pitch inside the
        control end's width.  ``"W"`` and ``"R"`` are each port's address;
        ``"DL"`` and ``"DU"`` the write port's ``DIN`` of each half, which
        the control end puts in its bottom and top rows, by the half they
        drive."""
        a = self.address_bits
        access = {
            "DL": [(f"DIN<{i}>", f"DL<{i}>") for i in self.halves["L"]],
            "W": [(f"WADDR<{k}>", f"WAL<{k}>") for k in range(a)],
            "R": [(f"RADDR<{k}>", f"RAL<{k}>") for k in range(a)],
            "DU": [(f"DIN<{i}>", f"DL<{i}>") for i in self.halves["U"]],
        }  # fmt: skip
        room = min(self.control_width_nm - GATE_PITCH_NM, ROW_TAP_REACH_NM) - LATCH_TAP_NM
        fit = 1
        while RomAddressLatchRowSpec(latches=fit + 1).width <= room:
            fit += 1
        return {p: tuple(tuple(v[k : k + fit]) for k in range(0, len(v), fit)) for p, v in access.items()}

    @property
    def literals(self) -> GateRowSpec:
        return literal_row(self)

    @property
    def select_rows(self) -> dict[str, GateRowSpec]:
        return {port: select_row(self, port) for port in PORTS}

    @property
    def rank_rows(self) -> dict[str, GateRowSpec]:
        return {port: rank_row(self, port) for port in PORTS if self.upper_bits}


def macro_pins(spec: MacroSpec) -> tuple[str, ...]:
    a, b = spec.address_bits, spec.bits
    return (
        "CLK",
        "WEB",
        *(f"WADDR<{k}>" for k in range(a)),
        *(f"DIN<{i}>" for i in range(b)),
        "REB",
        *(f"RADDR<{k}>" for k in range(a)),
        *(f"DOUT<{i}>" for i in range(b)),
        "VDD",
        "VSS",
    )


# ── Rows ──────────────────────────────────────────────────────────────────────
def literal_row(spec: MacroSpec) -> GateRowSpec:
    """``WE``, ``RE`` and each port's ``ALN<k>``: an inverter on each latch's ``Q``."""
    gates = [Gate("WE", "inv", ("WEBL",)), Gate("RE", "inv", ("REBL",))]
    for port in PORTS:
        gates += [Gate(f"{port}ALN<{k}>", "inv", (f"{port}AL<{k}>",), 2) for k in range(spec.address_bits)]
    return GateRowSpec(
        tuple(gates),
        inputs=tuple(g.ins[0] for g in gates),
        outputs=tuple(g.out for g in gates),
        name=f"sram1r1w_literals_{spec.words}x{spec.bits}",
    )


def control_row(
    port: str,
    delay: int,
    fingers: int,
    latch_fingers: int = 1,
    sample_fingers: tuple[int, ...] | None = None,
    prechn_fingers: tuple[int, ...] | None = None,
    eval_fingers: tuple[int, ...] | None = None,
    pn_fingers: int = 1,
) -> GateRowSpec:
    """A port's controller: the NOR ROM's edge controller, fused for this macro.

    Inputs ``CLK``, the enable ``EB`` and, reading, the replica bitline
    ``RBL``.  The write controller's ``EVB`` is ``wrenan``: a driver too.
    ``LCK = NAND(CLKB, PN)``, of `latch_fingers`, clocks the port's access
    latches; ``CLKB`` is sized for it and the two NOR2s it also drives.
    `sample_fingers`, when given, tapers ``SN -> SAMPLE`` with an odd inverter
    chain (defaulting to a single `fingers`-finger inverter); `prechn_fingers`
    does the same for ``EN -> PRECHN`` and `eval_fingers` for ``EV0 -> EVB``.
    `pn_fingers` sizes ``PN``, which a wide ``LCK`` loads on the way to ``EVAL``."""
    read = port == "R"
    sample_chain = (fingers,) if sample_fingers is None else tuple(sample_fingers)
    prechn_chain = (fingers,) if prechn_fingers is None else tuple(prechn_fingers)
    eval_chain = (fingers,) if eval_fingers is None else tuple(eval_fingers)
    for label, given, stages in (("sample_fingers", sample_fingers, sample_chain),
                                 ("prechn_fingers", prechn_fingers, prechn_chain),
                                 ("eval_fingers", eval_fingers, eval_chain)):  # fmt: skip
        if not stages or len(stages) % 2 == 0 or any(f < 1 for f in stages):
            raise ValueError(f"{label} must be a non-empty odd sequence of positive ints, got {given!r}")
    chain = [f"DL{i}" for i in range(delay - 1)] + ["DONE"]
    clkb = _fingers((2 + latch_fingers) * FINGER_FINS)
    gates = [
        Gate("CLKB", "nand2", ("CLK", "EB"), clkb),
        Gate("ARMED", "nor2", ("REQ", "ARMB")),
        Gate("ARMB", "nor2", ("CLKB", "ARMED")),
        Gate("SET", "nor2", ("CLKB", "ARMB")),
        Gate("REQB", "nor2", ("SET", "REQ")),
        Gate("REQ", "nor2", ("DONE", "REQB")),
        Gate("EN", "nor2", ("REQ", "EVAL")),
        *_chain("EN", "PRECHN", prechn_chain),
        Gate("PN", "inv", ("PRECHN",), pn_fingers),
        Gate("LCK", "nand2", ("CLKB", "PN"), latch_fingers),
        Gate("ERN", "nor2", ("REQ", "SAMPLE")),
        Gate("EV0", "nor2", ("ERN", "PN")),
    ]
    if read or len(eval_chain) == 1:
        ev_f = eval_chain[0]
        gates += [
            Gate("EVB", "inv", ("EV0",), 1 if read else ev_f),
            Gate("EVAL", "inv", ("EVB",), ev_f),
        ]
    else:
        gates += [
            *_chain("EV0", "EVB", eval_chain),
            Gate("EVAL", "inv", ("EVB",), eval_chain[-1]),
        ]
    if read:
        gates += [
            Gate("READY", "inv", ("RBL",)),
            Gate("SN", "nand3", ("REQ", "EVAL", "READY")),
        ]
    else:
        gates.append(Gate("SN", "nand2", ("REQ", "EVAL")))
    gates += _chain("SN", "SAMPLE", sample_chain)
    gates += [
        Gate(out, "inv", (src,))
        for src, out in zip(["SN", *chain], chain, strict=False)
    ]
    s_tag = "" if sample_chain == (fingers,) else f"_s{'x'.join(map(str, sample_chain))}"
    s_tag += "" if prechn_chain == (fingers,) else f"_p{'x'.join(map(str, prechn_chain))}"
    s_tag += "" if (read or eval_chain == (fingers,)) else f"_e{'x'.join(map(str, eval_chain))}"
    s_tag += "" if pn_fingers == 1 else f"_n{pn_fingers}"
    return GateRowSpec(
        tuple(gates),
        inputs=("CLK", "EB", "RBL") if read else ("CLK", "EB"),
        outputs=("PRECHN", "EVAL", "SAMPLE", "LCK")
        if read
        else ("PRECHN", "EVAL", "SAMPLE", "EVB", "LCK"),
        name=f"sram1r1w_control_{PORTS[port]}_d{delay}_f{fingers}_l{latch_fingers}{s_tag}",
    )


def _lit(port: str, bit: int, value: int) -> str:
    """Latched address bit `bit` (``value`` 1) or its complement (0)."""
    return f"{port}AL<{bit}>" if value else f"{port}ALN<{bit}>"


def _enable(port: str) -> str:
    return "WEN" if port == "W" else "REN"


def _group_line(port: str, group: int, value: int) -> str:
    return f"{port}G{group}[{value}]"


def select_row(spec: MacroSpec, port: str) -> GateRowSpec:
    """A port's column select, ``B`` lines and, past `RANK_BITS`, the rank's groups.

    """
    select = "wysel" if port == "W" else "rysel"
    gates: list[Gate] = []
    for k in range(MUX_ROWS):
        yb = f"{port}YB{k}"
        gates += [
            Gate(yb, "nand2", (_lit(port, 0, k & 1), _lit(port, 1, k >> 1 & 1))),
            Gate(f"{select}[{k}]", "inv", (yb,), spec.select_fingers),
            Gate(f"{select}n[{k}]", "inv", (f"{select}[{k}]",), spec.select_fingers),
        ]
    en = _enable(port)
    for j in range(4):
        gates.append(
            Gate(
                f"{port}BN{j}",
                "nand3",
                (en, _lit(port, 2, j & 1), _lit(port, 3, j >> 1 & 1)),
            )
        )
        gates += _chain(f"{port}BN{j}", f"{port}B[{j}]", spec.b_fingers)
    outputs = [f"{select}{n}[{k}]" for k in range(MUX_ROWS) for n in ("", "n")]
    outputs += [f"{port}B[{j}]" for j in range(4)]
    if spec.upper_bits > RANK_BITS:
        loads = spec.slices // 2  # rank gates on each group line, at least
        start = 4
        for g, width in enumerate(_rank_groups(spec.upper_bits)):
            for v in range(1 << width):
                lits = tuple(_lit(port, start + b, v >> b & 1) for b in range(width))
                line = _group_line(port, g, v)
                gates += [
                    Gate(f"{line}N", f"nand{width}", lits),
                    Gate(line, "inv", (f"{line}N",), _fingers(loads * FINGER_FINS)),
                ]
                outputs.append(line)
            start += width
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    return GateRowSpec(
        tuple(gates),
        inputs=tuple(sorted(used)),
        outputs=tuple(outputs),
        name=f"sram1r1w_select_{PORTS[port]}_{spec.words}x{spec.bits}",
    )


def _chain(src: str, out: str, fingers: tuple[int, ...]) -> list[Gate]:
    """Inverters from `src` to `out`, one per entry of `fingers`."""
    nets = [src, *(f"{out}_T{k}" for k in range(len(fingers) - 1)), out]
    return [Gate(nets[k + 1], "inv", (nets[k],), f) for k, f in enumerate(fingers)]


def rank_row(spec: MacroSpec, port: str) -> GateRowSpec:
    """A port's ``PS`` gates, one per slice, in slice order."""
    u = spec.upper_bits
    if u == 0:
        raise ValueError("a macro of 4 wordlines has no PS lines")
    gates: list[Gate] = []
    for s in range(spec.slices):
        out = f"{port}PS[{s}]"
        if u == 1:
            gates.append(Gate(out, "inv", (_lit(port, 4, 1 - s),), spec.rank_fingers))
            continue
        if u <= RANK_BITS:
            ins = tuple(_lit(port, 4 + b, s >> b & 1) for b in range(u))
        else:
            ins, shift = [], 0
            for g, width in enumerate(_rank_groups(u)):
                ins.append(_group_line(port, g, s >> shift & ((1 << width) - 1)))
                shift += width
            ins = tuple(ins)
        gates += [
            Gate(f"{port}PSN{s}", f"nand{len(ins)}", ins),
            Gate(out, "inv", (f"{port}PSN{s}",), spec.rank_fingers),
        ]
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    return GateRowSpec(
        tuple(gates),
        inputs=tuple(sorted(used)),
        outputs=tuple(f"{port}PS[{s}]" for s in range(spec.slices)),
        name=f"sram1r1w_rank_{PORTS[port]}_{spec.words}x{spec.bits}",
    )


# ── Devices ───────────────────────────────────────────────────────────────────
def _t(name: str, d: str, g: str, s: str, flavor: str, fins: int,
       series: Iterable[str] = ()) -> Transistor:  # fmt: skip
    bulk = "VSS" if flavor == "n" else "VDD"
    model = "nmos_rvt" if flavor == "n" else "pmos_rvt"
    return Transistor(name, d, g, s, bulk, model, 20, fins, frozenset(series))


def _gate_row(
    row: GateRowSpec, tag: str, rename: dict[str, str] | None = None
) -> list[Transistor]:
    rename = rename or {}
    local = set(row.local_nets) - set(rename)
    return _rows(row.devices, row.bands, tag, rename, local, set(row.series_nodes))


def _latch_row(
    row: RomAddressLatchRowSpec, clock: str, rename: dict[str, str], tag: str
) -> list[Transistor]:
    nets = {n for d in row.devices for n in d[1:4]}
    local = {n for n in nets if n in ("CK", "CKP") or n[0] in "XY" and n[1:].isdigit()} - set(
        rename
    )
    return _rows(row.devices, row.bands, tag, {"PRECHN": clock, **rename}, local, set())


def _slice_nand(spec: NandSpec, a: str, b: str, y: str, tag: str) -> list[Transistor]:
    n, p = spec.n_band.spec, spec.p_band.spec
    out = []
    for k in range(spec.fingers):
        x = f"{tag}X{k}"
        out += [
            Transistor(f"M{tag}NA{k}", y, a, x, "VSS", n.model, n.gate_length, n.fins, frozenset({x})),
            Transistor(f"M{tag}NB{k}", x, b, "VSS", "VSS", n.model, n.gate_length, n.fins, frozenset({x})),
            Transistor(f"M{tag}PA{k}", y, a, "VDD", "VDD", p.model, p.gate_length, p.fins),
            Transistor(f"M{tag}PB{k}", y, b, "VDD", "VDD", p.model, p.gate_length, p.fins),
        ]  # fmt: skip
    return out


def _slice_driver(spec: InverterSpec, a: str, y: str, tag: str) -> list[Transistor]:
    out = []
    for index, band in enumerate(spec.bands):
        rail, model = band.rail_net, band.spec
        for k in range(spec.fingers):
            out.append(Transistor(f"M{tag}D{index}_{k}", y, a, rail, rail, model.model,
                                  model.gate_length, band.fins))  # fmt: skip
    return out


def _ps(spec: MacroSpec, port: str, s: int) -> str:
    return f"{port}PS[{s}]" if spec.upper_bits else "VDD"


def _slices(spec: MacroSpec, port: str) -> list[Transistor]:
    """Both halves' slices of a port: ``{WL}{H}[4s + j] = PS[s] . B[j]``."""
    wordline = "WWL" if port == "W" else "RWL"
    out = []
    for half, bits in spec.halves.items():
        if not bits:
            continue
        for s in range(spec.slices):
            for j in range(4):
                i, node = 4 * s + j, f"{port}WN{half}{4 * s + j}"
                out += _slice_nand(spec.slice.nand, _ps(spec, port, s), f"{port}B[{j}]", node,
                                   f"{port}WS{half}{i}_")  # fmt: skip
                out += _slice_driver(
                    spec.slice.inverter,
                    node,
                    f"{wordline}{half}[{i}]",
                    f"{port}WD{half}{i}_",
                )
    return out


def decode_devices(spec: MacroSpec, port: str) -> list[Transistor]:
    """A port's select row, rank and slices: from ``{port}AL<k>``, its
    complements and the enable to the selects and both halves' wordlines."""
    out = _gate_row(spec.select_rows[port], f"{port}S_")
    if spec.upper_bits:
        out += _gate_row(spec.rank_rows[port], f"{port}K_")
    return out + _slices(spec, port)


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the columns."""
    enables = {}
    for k, port in enumerate(PORTS):
        enables |= {f"D<{k}>": f"{port}EB", f"Q<{k}>": f"{port}EBL"}
    out = _latch_row(RomAddressLatchRowSpec(latches=len(PORTS)), "CLK", enables, "E_")
    for port in PORTS:
        out += _gate_row(spec.controllers[port], f"C{port}_", CONTROLLER_NETS[port])
    for group, chunks in spec.access_latches.items():
        for c, chunk in enumerate(chunks):
            nets = {}
            for k, (d, q) in enumerate(chunk):
                nets |= {f"D<{k}>": d, f"Q<{k}>": q}
            out += _latch_row(RomAddressLatchRowSpec(latches=len(chunk)), LATCH_CLOCKS[group], nets, f"{group}A{c}_")
    out += _gate_row(spec.literals, "N_")
    out += decode_devices(spec, "W") + decode_devices(spec, "R")
    return out


def replica_nets(spec: MacroSpec) -> dict[str, str]:
    """The macro's net on each of the replica column's pins that is not the
    column's own: its wordlines are the upper half's, its ``RBL`` is
    ``RBLR``, its ``D`` on VSS and its ``Q`` (``RPQ``) unused."""
    nets = {"oe": "VDD", "oeb": "VSS", "D": "VSS", "Q": "RPQ", f"RBL[{REPLICA_ROW}]": "RBLR"}
    for w in range(spec.wordlines):
        nets[f"WWL[{w}]"] = f"WWLU[{w}]"
        nets[f"RWL[{w}]"] = f"RWLU[{w}]"
    return nets


def macro_cdl(spec: MacroSpec, cells: CellLibrary) -> str:
    """The macro: the column subcircuits, then the periphery flat, one column
    per bit and the replica column."""
    column, replica = spec.column, spec.replica_column
    blocks: dict[str, str] = {}
    for c in (column, replica):
        for name, text in _subckts(column_netlist(cells, c)).items():
            blocks.setdefault(name, text)
    lines = [*blocks.values()]
    devices = macro_devices(spec)
    lines.append(f".SUBCKT {spec.name} {' '.join(macro_pins(spec))}")
    lines += [d.cdl() for d in devices]
    shared = {"oe": "VDD", "oeb": "VSS"}
    for i in range(spec.bits):
        half = spec.half_of(i)
        nets = {**shared, "D": f"DL<{i}>", "Q": f"DOUT<{i}>"}
        for w in range(spec.wordlines):
            nets[f"WWL[{w}]"] = f"WWL{half}[{w}]"
            nets[f"RWL[{w}]"] = f"RWL{half}[{w}]"
        lines.append(
            f"Xbit{i} {' '.join(nets.get(p, p) for p in column_pins(column))} {column.name}"
        )
    nets = replica_nets(spec)
    lines.append(f"Xreplica {' '.join(nets.get(p, p) for p in column_pins(replica))} {replica.name}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)


def _subckts(text: str) -> dict[str, str]:
    """Each ``.SUBCKT`` block of `text` by name."""
    out, current, name = {}, [], None
    for line in text.splitlines():
        if line.upper().startswith(".SUBCKT"):
            name, current = line.split()[1], [line]
        elif name is not None:
            current.append(line)
            if line.upper().startswith(".ENDS"):
                out[name] = "\n".join(current) + "\n"
                name = None
    return out
