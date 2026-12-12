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
* **address latches** (`access_latch_row` on ``LCK``): the address, ``WEB``
  and ``DIN``, held through the access.  ``LCK = NAND(CLKB, PN)`` is the
  controller's: it rises two gates after CLK and falls once CLK is low and
  the precharge is back, so the latches close three and four gates after the
  edge, and their hold does not wait for ``PRECHN``.  They are cut into the
  rows the control end's width holds (`MacroSpec.access_latches`), each row
  with its own two clock inverters at its middle, as they are drawn.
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

import math
from dataclasses import dataclass, field, replace
from functools import cached_property

from ..devices.driver_slice import RUNSET_ACTIVE_FINS, DriverSliceSpec
from ..devices.finfet import MAX_FINS
from ..devices.gate_row import Gate, GateRowSpec
from ..devices.rom_latch import LATCH_COLUMNS, RomAddressLatchRowSpec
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
    "controller_nets",
    "decode_devices",
    "literal_row",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "mode_row",
    "prechn_chain_idle",
    "prechn_row",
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
#: The spine's ``PRECHN`` track on M3, nm: the leaf's own, one a spine side.
PRECHN_M3_NM = 18
#: Bits past which ``PRECHN`` takes its strap, its tapered chain, its driver
#: rows and its second risers (`PRECHN_STRAP_NM`, `PRECHN_ROWS`), and the
#: timing model draws the spine's lines (`MacroSpec.spine_lines_rc`).  The
#: line's RC goes with the square of the width: at 64 bits a stack's two
#: tracks are 2.9 kOhm and the band's wiring from one driver 1.1 to 2.5 kOhm
#: under 3,700 fins (the access latches' 600 were then on it too), and with
#: those in the netlist 512x64 and 1024x64 do not read their far column at
#: the fast corner; at 32 bits it is a quarter.
PRECHN_ROWS_BITS = 32
#: The strap beside each ``PRECHN`` track past `PRECHN_ROWS_BITS`, nm
#: (`ColumnSpec.prechn_strap`).  At 64 columns a track alone is 11.6 kOhm
#: under 1536 fins of precharge gates: its far end is still below the
#: precharge pFETs' threshold when the amplifiers fire.  With the strap the
#: line is 8 times the metal, and its far end follows within some 100 ps.
PRECHN_STRAP_NM = 126


def m3_line_ff_per_um(m3_nm: int) -> float:
    """An M3 line's capacitance by its drawn width: the nominal wire figure
    at 18 nm, growing with the width at the rate the wide wordline's solve
    gives (`WIDE_WORDLINE_CAP_RATIO` at `WIDE_WORDLINE_M3_NM`)."""
    slope = (WIDE_WORDLINE_CAP_RATIO - 1) / (WIDE_WORDLINE_M3_NM - WORDLINE_M3_NM)
    return WIRE_FF_PER_UM * (1 + (m3_nm - WORDLINE_M3_NM) * slope)


#: Fins each select line drives per bit: two 3-fin mux pass gates (one leaf).
SELECT_FINS_PER_BIT = 6
#: Fins ``SAE`` drives per bit: the amplifier's two 3-fin tails and four
#: 3-fin precharge pFETs.
SAE_FINS_PER_BIT = 18
#: Fins of ``wrena`` and ``wrenan`` per bit (the write driver's pass gates;
#: ``wrenan`` also its two pull-down gates).
WRENA_FINS_PER_BIT = 6
WRENAN_FINS_PER_BIT = 12
#: Fins ``PRECHN`` drives per bit: each side's four leaves precharge both
#: bitlines through 3-fin pFETs.
PRECHN_FINS_PER_BIT = 48
#: Past `PRECHN_ROWS_BITS`, the rows the last `PRECHN_ROW_STAGES` stages of
#: the ``PRECHN`` chain are drawn as: one at the control end's foot and one at
#: its top, each under the spine and beside the stack it drives.  From one
#: driver among the controller's gates the line crosses the control end on
#: 18 nm M3 and 24 nm M4 and M5, some 2 kOhm at 128 bits under 300 fF: the
#: stacks' precharge would still be on when their wordlines rise.
PRECHN_ROWS = 2
#: Stages of the chain in each driver row.  The net that reaches the rows
#: crosses the control end (some 20 um of 24 nm M4 and M5), so it is the
#: lightest one a stage of the controller's own row can still drive: with
#: three stages a row it carries 20 fingers of gate at 128 bits, not 50.
PRECHN_ROW_STAGES = 3
#: The gate load a finger of the chain's last stage takes, in fingers.  The
#: stage's own load is mostly wire (a stack's line is some 400 ohm to its
#: middle), so it is sized past `FANOUT`: more fingers only lengthen the row
#: and the strip of local interconnect that feeds their gates.
PRECHN_FANOUT = 6
#: Fingers between gate contacts, and between output columns, of the driver
#: rows' inverters (`Gate.taps`).
PRECHN_TAPS = 8
#: ``PRECHN``'s band wiring from a driver row's output bars to its stack's two
#: lines at the band's edge, ohm: the upper stack's, the lower stack's.  It
#: is a part every macro has (for each line two M5 risers, about 4 um to the
#: upper edge's jog, past the replica column and a rank row, and 2.2 um to
#: the lower; a V4 and a V3 each; 4.6 um of strapped M3 under the strips),
#: `PRECHN_FEED_OHM`, and the row's own bars and output columns in parallel,
#: `PRECHN_TAP_OHM` over the last stage's output columns.  Both bound what
#: ``scripts/sram6t_band_feed.py`` solves from drawn bands, as resistor
#: networks, over 256x34 to 2048x128: with 3 columns (34 bits) 160 to 216
#: ohm up and 122 to 152 down, with 5 (64 bits) 146 to 178 and 107 to 126,
#: with 10 (128 bits) 138 to 162 and 101 to 111.
PRECHN_FEED_OHM = (137.0, 90.0)
PRECHN_TAP_OHM = (250.0, 190.0)
#: Half the control end's height, um: the M5 from the controller's row to a
#: driver row, of the net that reaches both.
PRECHN_LINK_M5_UM = 10.0
#: From the spine's centre left to the driver rows' input pin, um: half the
#: last stage and the stages before it.
PRECHN_ROW_REACH_UM = 4.5
#: The controller's last ``PRECHN`` stage of its own row, from the control
#: end's left, um.
PRECHN_HEAD_UM = 2.0
#: Fins an access latch puts on each of its row's two clock nets.
LATCH_CLOCK_FINS = 8
#: Fanout of a latch row's two clock inverters (`access_latch_row`).
LATCH_CLOCK_FANOUT = 5
#: ``LCK``'s M5 between the controller's row and the latch rows' channel,
#: um: a gate row and the latch row under it.
LCK_RISER_UM = 1.5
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
    def prechn_strap_nm(self) -> int:
        """The strap beside each ``PRECHN`` track up a stack: `PRECHN_STRAP_NM`
        past `PRECHN_ROWS_BITS`, none to there."""
        return PRECHN_STRAP_NM if self.bits > PRECHN_ROWS_BITS else 0

    @property
    def prechn_m3_nm(self) -> int:
        """Each ``PRECHN`` line's metal on M3 up a stack: its track and its strap."""
        return PRECHN_M3_NM + self.prechn_strap_nm

    @property
    def wordline_wire_ff_per_um(self) -> float:
        return WORDLINE_M3_FF_PER_UM[self.wordline_m3_nm]

    @property
    def column(self) -> ColumnSpec:
        """A column inside a stack: without its dummy end rows."""
        return ColumnSpec(
            self.wordlines, bottom=False, top=False,
            wordline_m3=self.wordline_m3_nm, prechn_strap=self.prechn_strap_nm,
        )  # fmt: skip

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
    def prechn_load_fins(self) -> int:
        """Gate fins on ``PRECHN``: every column's precharge and the replica
        column's, and the controller's own ``PN`` inverter."""
        return PRECHN_FINS_PER_BIT * (self.bits + 1) + FINGER_FINS * self.pn_fingers

    @property
    def prechn_rows(self) -> int:
        """Rows the ``PRECHN`` chain's last stages are drawn as, an equal
        share in each (`PRECHN_ROWS`); 0 to `PRECHN_ROWS_BITS`, where the
        chain is the controller's one inverter."""
        return PRECHN_ROWS if self.bits > PRECHN_ROWS_BITS else 0

    @property
    def spine_lines_rc(self) -> bool:
        """Whether the timing model draws ``PRECHN``, ``YSEL`` and ``YSELN`` up
        each stack as RC ladders: past `PRECHN_ROWS_BITS`.  To there they
        are one node each, as the anchors to 32 bits were taken."""
        return self.bits > PRECHN_ROWS_BITS

    @property
    def prechn_m5_tracks(self) -> int:
        """M5 risers that take ``PRECHN`` from the control end to each of the
        spine's two lines: one, and two with `prechn_rows`.  A driver row is
        some 4 um of M5 from the upper stack's line (the replica column and a
        rank row stand between), 360 ohm on one 24 nm track."""
        return 2 if self.prechn_rows else 1

    @property
    def prechn_fingers(self) -> tuple[int, ...] | None:
        """The inverters from ``EN`` to ``PRECHN``, or None for the
        controller's one inverter of `control_fingers`.

        To `PRECHN_ROWS_BITS` it is that one inverter.  Past that the one
        inverter (48 fins a side) would face a fanout near 45 at 64 bits and
        90 at 128, so the chain is tapered for the load.  Its last
        `prechn_row_stages` stages are whole multiples of `prechn_rows`,
        which draws them (`control_end.control_items`).
        """
        rows = self.prechn_rows
        if not rows:
            return None
        last = rows * math.ceil(self.prechn_load_fins / (PRECHN_FANOUT * FINGER_FINS * rows))
        chain = _taper(last)
        head = len(chain) - min(PRECHN_ROW_STAGES, len(chain) - 1)
        return (*chain[:head], *(rows * math.ceil(f / rows) for f in chain[head:]))

    @property
    def prechn_feed_ohm(self) -> tuple[float, float] | None:
        """``PRECHN``'s resistance from its driver rows to the upper stack's
        lines and to the lower stack's (`PRECHN_FEED_OHM`, and
        `PRECHN_TAP_OHM` over the output columns of a row's last stage); None
        without `prechn_rows`, where the timing model takes the band's
        wiring as a capacitance alone."""
        if not self.prechn_rows:
            return None
        columns = len(self.prechn_row.gates[-1].out_columns)
        up, down = (base + tap / columns for base, tap in zip(PRECHN_FEED_OHM, PRECHN_TAP_OHM, strict=True))
        return up, down

    @property
    def prechn_row_wiring(self) -> dict[str, tuple[str, float, float]] | None:
        """The driver rows' own wires the timing model keeps, by the macro's
        net: ``{net: (the gates behind it, ohm, fF)}``.

        The net that reaches the rows runs an M4 trunk from the controller's
        gates to the rows' input column, then M5 down to one row and up to
        the other (the two in parallel).  In each row the net on the last
        stage's gates crosses that stage on an 18 nm M2 track: half its
        resistance in front of the gates.
        """
        rows, chain = self.prechn_rows, self.prechn_fingers
        if not rows:
            return None
        trunk = max(0.0, self.control_width_nm / 2000 - PRECHN_ROW_REACH_UM - PRECHN_HEAD_UM)
        m5 = PRECHN_LINK_M5_UM / 2
        track = chain[-1] / rows * GATE_PITCH_NM / 1000
        wiring = {
            f"C_{self.prechn_link}": ("rows", OHM_PER_UM["M4"] * trunk + OHM_PER_UM["M5"] * m5,
                                      WIRE_FF_PER_UM * (trunk + 2 * PRECHN_LINK_M5_UM)),
        }  # fmt: skip
        for r in range(rows):
            wiring[f"P{r}_PRECHN_T{len(chain) - 2}"] = ("gates", OHM_PER_UM["M2"] * track / 2, WIRE_FF_PER_UM * track)
        return wiring

    @property
    def prechn_row_stages(self) -> int:
        """Stages of the ``PRECHN`` chain each driver row holds, its last:
        `PRECHN_ROW_STAGES`, the controller's row keeping at least the first."""
        chain = self.prechn_fingers
        return min(PRECHN_ROW_STAGES, len(chain) - 1) if chain else 0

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
        return control_row(self.done_delay, self.control_fingers, self.prechn_fingers, self.prechn_row_stages,
                           self.latch_clock_fingers)  # fmt: skip

    @property
    def prechn_link(self) -> str | None:
        """The controller's net that reaches the ``PRECHN`` driver rows, by its
        own name; None without rows."""
        if not self.prechn_rows:
            return None
        return f"PRECHN_T{len(self.prechn_fingers) - self.prechn_row_stages - 1}"

    @property
    def prechn_row(self) -> GateRowSpec | None:
        return prechn_row(self)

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
        ``DIN``), cut into the rows the control end holds: the fewest whose
        latches fit, with their clock inverters and tap, in `control_row_nm`,
        and an equal share in each (a short row's clock tracks are short)."""
        a = self.address_bits
        access = [(f"ADDR<{k}>", f"AL<{k}>") for k in range(a)] + [("WEB", "RE")]
        access += [(f"DIN<{i}>", f"DL<{i}>") for i in range(self.bits)]
        room = self.control_row_nm - LATCH_TAP_NM
        fit = 1
        while fit < len(access) and access_latch_row(fit + 1).width <= room:
            fit += 1
        share = -(-len(access) // -(-len(access) // fit))
        return tuple(tuple(access[k : k + share]) for k in range(0, len(access), share))

    @property
    def latch_rows(self) -> tuple[RomAddressLatchRowSpec, ...]:
        """The row cell of each of `access_latches`' rows, centred on the
        spine where its tap's reach lets it (`RomAddressLatchRowSpec.offset`).

        Each latched ``DIN`` leaves its row for a riser at the spine, and
        each input comes in from the right edge, all on one channel's M4
        tracks.  A row that straddles the spine takes about a track a latch;
        one to its left takes two, as every one of its nets crosses the
        spine's edge (as at 2048 words, where the spine is past a row's
        reach).  Every second row stands a column further right, so two
        rows facing each other across a channel put no ``D`` or ``Q`` on
        one column."""
        rows = []
        for c, chunk in enumerate(self.access_latches):
            row = access_latch_row(len(chunk))
            room = (self.control_row_nm - LATCH_TAP_NM - row.width) // GATE_PITCH_NM
            centre = (self.control_width_nm - row.width) // (2 * GATE_PITCH_NM)
            offset = (centre if centre <= room else 0) + c % 2
            rows.append(replace(row, offset=max(0, min(room, offset))))
        return tuple(rows)

    @property
    def latch_clock_fingers(self) -> int:
        """Fingers of the controller's ``LCK`` NAND, which drives the first
        clock inverter of every latch row."""
        return _fingers(FINGER_FINS * sum(row.clock_fingers[0] for row in self.latch_rows))

    @property
    def lck_wire(self) -> tuple[float, float]:
        """``LCK``'s wire from the controller's NAND to the latch rows'
        leads, ``(ohm, fF)``: an M4 trunk from the NAND's place in its row to
        the lead of the widest latch row, and `LCK_RISER_UM` of M5 between
        the two rows."""
        row = self.controller
        nand = next(g for g in row.gates if g.out == "LCK")
        lead = max(self.latch_rows, key=lambda r: r.width)
        trunk_um = abs(lead.prechn_x - row.out_x(nand)) / 1000
        ohm = OHM_PER_UM["M4"] * trunk_um + OHM_PER_UM["M5"] * LCK_RISER_UM
        return ohm, WIRE_FF_PER_UM * (trunk_um + LCK_RISER_UM)

    @property
    def pn_fingers(self) -> int:
        """Fingers of the controller's ``PN`` inverter: for ``LCK``'s NAND
        and the NOR2 on the way to ``WLEN``."""
        return _fingers(FINGER_FINS * (1 + self.latch_clock_fingers))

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
def access_latch_row(latches: int) -> RomAddressLatchRowSpec:
    """A row of `latches` access latches on ``LCK``, with its own clock
    buffer at its middle: ``CK = NOT(LCK)`` and ``CKP = NOT(CK)``, each at
    `LATCH_CLOCK_FANOUT` for the row's `LATCH_CLOCK_FINS` a latch.

    One 4-fin inverter to a row, as the NOR ROM's few address latches have,
    is a fanout of two per latch: 146 on a row of 73, which shut 130 ps
    after its clock at the slow corner.  From the middle each clock track
    (18 nm M2) is a quarter of the RC it is from one end: 8 ps a side on a
    128-bit macro's rows of 47 (`latch_track_rc`)."""
    load = LATCH_CLOCK_FINS * latches
    drive = LATCH_CLOCK_FANOUT * FINGER_FINS
    second = max(1, math.ceil(load / drive))
    first = max(2, math.ceil((load + FINGER_FINS * second) / drive))
    return RomAddressLatchRowSpec(latches=latches, clock_fingers=(first + first % 2, second), lead_slot=latches // 2)


def latch_track_rc(row: RomAddressLatchRowSpec) -> dict[str, tuple[float, float]]:
    """Each side of one of `row`'s two clock tracks (18 nm M2), from its
    lead to the row's end: ``{"l" or "r": (ohm, fF)}``.  The resistance is
    half the side's, which with the side's whole load behind it is the delay
    of the side's last latch on a line loaded evenly; the capacitance is the
    wire's.  A side without latches is left out."""
    pitch_um = LATCH_COLUMNS * GATE_PITCH_NM / 1000
    lead_um = row.lead_columns * GATE_PITCH_NM / 1000
    sides = {}
    for side, latches in (("l", row.lead_slot), ("r", row.latches - row.lead_slot)):
        if latches:
            length = lead_um / 2 + latches * pitch_um
            sides[side] = (OHM_PER_UM["M2"] * length / 2, WIRE_FF_PER_UM * length)
    return sides


def control_row(
    delay: int,
    fingers: int,
    prechn_fingers: tuple[int, ...] | None = None,
    row_stages: int = 0,
    latch_fingers: int = 1,
) -> GateRowSpec:
    """The NOR ROM's edge controller, sampling once the replica bitline ``RBL`` falls.

    `latch_fingers` sizes ``LCK``, the access latches' clock
    (`MacroSpec.latch_clock_fingers`), and with it ``CLKB`` and ``PN``.
    `prechn_fingers` tapers ``EN -> PRECHN`` (`MacroSpec.prechn_fingers`).
    With `row_stages` the chain's last that many stages are not the
    controller's (`prechn_row` draws them): its last net of the chain is an
    output, and ``PRECHN`` an input."""
    row = _edge_controller("R", delay, fingers, latch_fingers, prechn_fingers=prechn_fingers,
                           pn_fingers=_fingers(FINGER_FINS * (1 + latch_fingers)))  # fmt: skip
    tag = "" if prechn_fingers is None else f"_p{'x'.join(map(str, prechn_fingers))}"
    row = replace(row, name=f"sram6t_control_d{delay}_f{fingers}_l{latch_fingers}{tag}")
    if not row_stages:
        return row
    tail = {g.out for g in _prechn_tail(row, row_stages)}
    link = f"PRECHN_T{len(prechn_fingers) - row_stages - 1}"
    return replace(
        row,
        gates=tuple(g for g in row.gates if g.out not in tail),
        inputs=(*row.inputs, "PRECHN"),
        outputs=(*(o for o in row.outputs if o != "PRECHN"), link),
        name=f"{row.name}_r{row_stages}",
    )


def _prechn_tail(row: GateRowSpec, stages: int) -> list[Gate]:
    """The last `stages` inverters of `row`'s ``EN -> PRECHN`` chain, in order."""
    by_out = {g.out: g for g in row.gates}
    tail = [by_out["PRECHN"]]
    while len(tail) < stages:
        tail.insert(0, by_out[tail[0].ins[0]])
    return tail


def prechn_row(spec: MacroSpec) -> GateRowSpec | None:
    """One of the `MacroSpec.prechn_rows` driver rows: its share of the
    ``PRECHN`` chain's last `MacroSpec.prechn_row_stages` stages, each gate
    contacted and tapped every `PRECHN_TAPS` fingers.  None without rows."""
    rows = spec.prechn_rows
    if not rows:
        return None
    chain = spec.prechn_fingers
    whole = _edge_controller("R", spec.done_delay, spec.control_fingers, prechn_fingers=chain)
    gates = tuple(
        replace(g, fingers=g.fingers // rows, taps=PRECHN_TAPS if g.fingers // rows > PRECHN_TAPS else 0)
        for g in _prechn_tail(whole, spec.prechn_row_stages)
    )
    sizes = "x".join(str(g.fingers) for g in gates)
    return GateRowSpec(gates, inputs=gates[0].ins, outputs=("PRECHN",), tap=True, name=f"sram6t_prechn_row_{sizes}")


def prechn_chain_idle(spec: MacroSpec) -> dict[str, int]:
    """Between cycles, the level of each net inside the ``PRECHN`` driver's
    chain (``EN`` idles high and ``PRECHN`` low), by the macro's name: the
    controller's stages ``C_PRECHN_T<k>``, each driver row's ``P<r>_PRECHN_T<k>``."""
    chain = spec.prechn_fingers or ()
    head = len(chain) - spec.prechn_row_stages
    levels = {f"C_PRECHN_T{k}": k % 2 for k in range(min(head, len(chain) - 1))}
    for r in range(spec.prechn_rows):
        levels |= {f"P{r}_PRECHN_T{k}": k % 2 for k in range(head, len(chain) - 1)}
    return levels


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


def controller_nets(spec: MacroSpec) -> dict[str, str]:
    """The macro's net on each of the controller row's pins that is not its
    own ``C_`` net of the same name."""
    nets = {"CLK": "CLK", "EB": "CE", "RBL": "RBLR", "PRECHN": "PRECHN", "EVAL": "WLEN", "SAMPLE": "SAMPLE"}
    if spec.prechn_link:  # an output of the row, yet the controller's own net
        nets[spec.prechn_link] = f"C_{spec.prechn_link}"
    return nets


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the columns."""
    out = _latch_row(RomAddressLatchRowSpec(latches=1), "CLK", {"D<0>": "CEB", "Q<0>": "CEBL"}, "E_")
    out += _gate_row(spec.controller, "C_", controller_nets(spec))
    for r in range(spec.prechn_rows):
        out += _gate_row(spec.prechn_row, f"P{r}_", {"PRECHN": "PRECHN", spec.prechn_link: f"C_{spec.prechn_link}"})
    out += _gate_row(spec.mode, "W_")
    for c, (chunk, row) in enumerate(zip(spec.access_latches, spec.latch_rows, strict=True)):
        nets = {}
        for k, (d, q) in enumerate(chunk):
            nets |= {f"D<{k}>": d, f"Q<{k}>": q}
        out += _latch_row(row, "LCK", nets, f"A{c}_")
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
