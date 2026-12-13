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
from collections.abc import Iterable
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
from ..verification.stack import wire_ohm_per_um
from .array import WORDLINE_M3_NM
from .column import MUX, ColumnSpec, column_netlist, column_pins, io_spec

__all__ = [
    "MacroSpec",
    "auto_control_fingers",
    "auto_done_delay",
    "b_driver_rows",
    "control_row",
    "controller_nets",
    "decode_devices",
    "literal_row",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "mode_row",
    "prechn_chain_idle",
    "driver_row",
    "driver_row_nets",
    "rank_row",
    "replica_row",
    "select_row",
    "split_replica_row",
]

#: One column's height, um: a wordline crosses this much of each bit.
COLUMN_UM = MUX * 0.270
#: What one 6T cell's two 2-fin pass gates present to its wordline: the 8T
#: figure, 0.181 fF, less its 0.594 um of wire.
WORDLINE_GATE_FF_PER_CELL = 0.181 - 0.594 * WIRE_FF_PER_UM
#: The tallest post-decode NAND a wordline driver slice takes past
#: `WIDE_STACK_BITS` (fins; to there it is `RUNSET_ACTIVE_FINS`): the tallest
#: device there is (`finfet.MAX_FINS`, from the released collateral).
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
#: a wider one (more than 16 columns a half) draws `WIDE_WORDLINE_M3_NM`.
#: At 64 columns the 18 nm line is 16.1 kOhm from end to end: the far cell's
#: wordline rises late and low, and neither a longer sense delay nor more
#: ``SAE`` risers recover the far read.  At 32 columns, 8.1 kOhm, a macro
#: reads, but at the fast corner 2048x64's far bitlines have split 96 mV when
#: ``SAE`` fires and 512x64's write margin is 30 ps; wide, 412 mV and 185 ps.
WIDE_WORDLINE_BITS = 32
#: A stack past this many bits takes four ``SAE`` risers for two, a longer
#: pulse and a taller post-decode NAND (`MacroSpec.sae_m5_tracks`,
#: `auto_done_delay`, `SLICE_NAND_FINS`).
WIDE_STACK_BITS = 64
#: The wide wordline: three times the bitcell's, 54 nm from the next one.
WIDE_WORDLINE_M3_NM = 54
#: A wordline's M3 capacitance (fF/um) by its width (nm): the bitcell's is
#: the nominal wire figure, the wide one's that times the solved ratio.
WORDLINE_M3_FF_PER_UM = {WORDLINE_M3_NM: WIRE_FF_PER_UM, WIDE_WORDLINE_M3_NM: WIRE_FF_PER_UM * WIDE_WORDLINE_CAP_RATIO}


def wordline_ff_per_cell(m3_nm: int = WORDLINE_M3_NM) -> float:
    """What one 6T cell presents to its wordline: its pass gates and its 0.270 um of M3."""
    return WORDLINE_GATE_FF_PER_CELL + 0.270 * WORDLINE_M3_FF_PER_UM[m3_nm]


def wordline_ohm_per_um(m3_nm: int = WORDLINE_M3_NM) -> float:
    """An M3 line's resistance by its drawn width."""
    return wire_ohm_per_um("M3", m3_nm)


WORDLINE_FF_PER_CELL = wordline_ff_per_cell()
#: The spine's ``PRECHN`` track on M3, nm: the leaf's own, one a spine side.
PRECHN_M3_NM = 18
#: Bits past which ``PRECHN`` takes its strap, its tapered chain, its driver
#: rows and its second risers (`PRECHN_STRAP_NM`, `PRECHN_ROWS`), and
#: ``SAE`` its last stages in those rows.  At 64 bits a stack's two tracks
#: are 4.0 kOhm and the band's wiring from one driver 1.1 to 2.5 kOhm, and
#: 512x64 and 1024x64 do not read their far column at the fast corner.  At 32
#: bits they do, but from one driver the far column's precharge turns off 50
#: (256 words) to 110 ps (1024) after its wordline rises, at 1024 words after
#: ``SAE``; from the rows it is 70 to 130 ps before the wordline.  At 16 bits
#: the two meet within some 5 ps.
PRECHN_ROWS_BITS = 16
#: The strap beside each ``PRECHN`` track past `PRECHN_ROWS_BITS`, nm
#: (`ColumnSpec.prechn_strap`).  At 64 columns a track alone is 16.1 kOhm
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
#: Stages of ``SAE``'s chain in each of those rows, beside ``PRECHN``'s.  From
#: the mode row the pulse had 8 um of trunk and 18 um of riser to go before
#: the stacks (1.2 kOhm at 128 bits, on 220 fF), and did not reach the far
#: columns: from the rows it is 2 and 5 um.
SAE_ROW_STAGES = 2
#: The gate load a finger of the chain's last stage takes, in fingers.  The
#: stage's own load is mostly wire (a stack's line is some 400 ohm to its
#: middle), so it is sized past `FANOUT`: more fingers only lengthen the row
#: and the strip of local interconnect that feeds their gates.
PRECHN_FANOUT = 6
#: Fingers between gate contacts, and between output columns, of the control
#: end's long gates (`Gate.taps`).
GATE_TAPS = 8
#: The longest gate left with one contact and one output column.  At 16
#: fingers its strip and bar are 320 and 140 ohm, under a picosecond each.
LONG_GATE_FINGERS = 16
#: Fingers of a ``B`` line's last stage past which the line has four drivers,
#: one by each strip (`MacroSpec.b_split`), not one in the gate rows.  The
#: line is a rail along each of the four strips (1.3 kOhm of M4 at 128 word
#: slots a side) and the trunk and risers to them (0.3 to 3 kOhm more): from
#: one driver the rails of 1024 words wait 300 ps on that wire, whatever the
#: driver's size, and the sense amplifiers fire before the wordlines rise.
B_SPLIT_FINGERS = 64
#: The same for a stack past `B_SPLIT_WIDE_BITS`, where a slice's NAND takes
#: half as many fins more.  At 512 words the replica's one ``RB`` driver and
#: its load, as heavy as a whole line's, then stand in rows some 11 um apart
#: at 28 to 38 and 52 to 60 bits: ``RWLR`` rises 45 to 60 ps after the
#: wordlines, and ``SAE`` waits for it.  The split replica has both in one row.
#: To `B_SPLIT_WIDE_WORDLINES` word slots a side (256 words) the line keeps its
#: one driver, 36 fingers at most: from 56 bits the band there has no M5
#: tracks for four units.
B_SPLIT_WIDE_FINGERS, B_SPLIT_WIDE_BITS, B_SPLIT_WIDE_WORDLINES = 32, 26, 32
#: Band wiring from a driver row's output bars to its own stack's pins, ohm:
#: the upper stack's, the lower stack's.  ``PRECHN``'s is two M5 risers for
#: each of the spine's two lines, about 4 um to the upper edge's jog (past the
#: replica column and a rank row) and 2.2 um to the lower, a V4 and a V3 each
#: and 4.6 um of strapped M3 under the strips; ``SAE``'s is two or four risers
#: (`MacroSpec.sae_m5_tracks`) from its own gate beside.  These are what
#: ``scripts/sram6t_band_feed.py`` solves from drawn bands, as resistor
#: networks, over 26 sizes from 64x18 to 2048x128, the mean of the row's p and
#: n bars: 160 to 218 ohm up and 120 to 179 down for ``PRECHN``, and for
#: ``SAE`` 304 to 385 and 238 to 309 on two risers, 256 to 294 and 210 to 245
#: on four.
PRECHN_FEED_OHM = (220.0, 180.0)
SAE_FEED_OHM = {2: (400.0, 310.0), 4: (295.0, 245.0)}
#: Half the control end's height, um: the M5 from the controller's row to a
#: driver row, of the net that reaches both.
PRECHN_LINK_M5_UM = 10.0
#: The controller's last ``PRECHN`` stage of its own row, from that row's
#: left end (`MacroSpec.row_x_nm`), um.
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
    """Default odd ``done_delay`` inverter count, the length of ``SAE``'s pulse.

    The pulse thins on the way to the far column, up a stack of M5 with a
    sense amplifier's 18 fins on it every um.  At the fast corner, where an
    inverter is 3.3 ps, the far one takes about 20 ps over half the supply to
    latch.  These leave it 43 to 81 past 32 bits, and 25 to 42 to 32, the
    least at 1024 and 2048 words of 16 bits (``docs/sram_6t.md``, "The sense
    pulse").
    """
    _ = wordlines
    for most, inverters in ((32, 11), (WIDE_STACK_BITS, 17), (96, 27)):
        if bits <= most:
            return inverters
    return 35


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

        At 4 the post-decode NAND grows with the wordline's load.  To
        `WIDE_STACK_BITS` it stops at the 12 fins the public runset lists,
        past that at `SLICE_NAND_FINS`; where the load asks for more, a
        higher effort holds the NAND there and gives the driver fewer fins
        than the load asks at 4.
        """
        tallest = RUNSET_ACTIVE_FINS if self.bits <= WIDE_STACK_BITS else SLICE_NAND_FINS

        def nand_fins(effort: float) -> int:
            return size_decoder(self.wordline_load_ff, self.wordlines, stage_effort=effort).nand_rows[0][0]

        effort = 4.0
        while nand_fins(effort) > tallest:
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
        """The inverters from ``SAEN`` to ``SAE``.  The last `sae_row_stages`
        are in the driver rows, an equal share in each."""
        chain, rows = _taper(_fingers(SAE_FINS_PER_BIT * self.bits)), self.prechn_rows
        head = len(chain) - (min(SAE_ROW_STAGES, len(chain) - 1) if rows else 0)
        return (*chain[:head], *(rows * math.ceil(f / rows) for f in chain[head:]))

    @property
    def sae_row_stages(self) -> int:
        """Stages of ``SAE``'s chain in each driver row, its last:
        `SAE_ROW_STAGES`, the mode row keeping at least the first; 0 without
        `prechn_rows`, where the mode row has them all."""
        return min(SAE_ROW_STAGES, len(self.sae_fingers) - 1) if self.prechn_rows else 0

    @property
    def sae_link(self) -> str | None:
        """The net of ``SAE``'s chain that goes from the mode row to the
        driver rows, or None where the chain stays whole."""
        stages = self.sae_row_stages
        return f"SAE_T{len(self.sae_fingers) - 1 - stages}" if stages else None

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
        lines and to the lower stack's (`PRECHN_FEED_OHM`); None without
        `prechn_rows`, where a trunk and two risers take it from the
        controller's row (`band_wires.spine_wires`)."""
        return PRECHN_FEED_OHM if self.prechn_rows else None

    @property
    def sae_feed_ohm(self) -> tuple[float, float] | None:
        """`prechn_feed_ohm` for ``SAE`` (`SAE_FEED_OHM`), or None where the
        mode row drives it."""
        return SAE_FEED_OHM[self.sae_m5_tracks] if self.sae_row_stages else None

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
        head = self.row_x_nm / 1000 + PRECHN_HEAD_UM
        tail = chain[-self.prechn_row_stages :]  # in each row, left of the spine's centre
        reach = (sum(tail) / rows + 2 * len(tail)) * GATE_PITCH_NM / 1000
        trunk = max(0.0, self.control_width_nm / 2000 - reach - head)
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

        One to 16 bits, two to 64.  Past that the pulse reaches the far
        column of a 64-column stack too low on two risers to fire its sense
        amplifier, so it takes four.
        """
        if self.bits <= 16:
            return 1
        return 2 if self.bits <= WIDE_STACK_BITS else 4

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
    def driver_row(self) -> GateRowSpec | None:
        return driver_row(self)

    @property
    def b_split(self) -> bool:
        """Whether each ``B`` line's last two stages are units beside the strips
        (`b_driver_rows`), and ``RB``'s a copy of one (`replica_row`)."""
        wide = self.bits > B_SPLIT_WIDE_BITS and self.wordlines > B_SPLIT_WIDE_WORDLINES
        return self.b_fingers[-1] > (B_SPLIT_WIDE_FINGERS if wide else B_SPLIT_FINGERS)

    @property
    def b_unit(self) -> tuple[int, int]:
        """A driver unit's fingers: each of its last stage's two gates, and the
        stage before.  Four units are a ``B`` line's last two stages."""
        return -(-self.b_fingers[-1] // 8), -(-self.b_fingers[-2] // 4)

    @property
    def b_rows(self) -> int:
        """Rows of driver units by each half's strips: one where a side's four
        units stand side by side over its strip, else two of two lines each."""
        if not self.b_split:
            return 0
        room = (self.control_width_nm // 2 - LATCH_TAP_NM) // GATE_PITCH_NM - 2
        return 1 if 4 * _b_unit_columns(self) <= room else 2

    @property
    def strip_middles_nm(self) -> tuple[int, int]:
        """The x of each strip's middle word slot, nm from the control end's left."""
        half = HALF_END_NM + (self.wordlines + 2) * BITCELL_NM
        middle = STRIP_OVERHANG_NM + half // 2 - SUPPLY_MARGIN_NM
        return middle, self.control_width_nm - SUPPLY_MARGIN_NM - middle

    @property
    def b_riser_nm(self) -> dict[int, tuple[int, int]]:
        """Each ``B`` line's two risers, left and right, nm from the control
        end's left: over the middle of its units, which are one above the
        other in the two halves' rows."""
        out: dict[int, list[int]] = {j: [] for j in range(4)}
        for cells in b_driver_rows(self):
            for x0, row, nets in cells:
                for gate in row.gates:
                    if gate.out.startswith("BM"):
                        net = nets[gate.ins[0]]
                        middle = (row.placement[0][gate.out] + (gate.columns + 1) / 2) * GATE_PITCH_NM
                        out[int(net[2])].append(round(x0 + middle))
        return {j: (xs[0], xs[1]) for j, xs in out.items()}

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
    def row_x_nm(self) -> int:
        """Where the latch rows and the gate rows start, nm from the control
        end's left: in its middle, under the spine, where it is wider than a
        row may be.  From 1024 words it is; at 2048 a row at the left end
        stops short of the spine, and every spine line had 15 to 30 um of
        trunk (3 kOhm) to its risers.  A multiple of two word slots, so that
        a row stands to the strips' M3 risers as it does at the left end."""
        spare = (self.control_width_nm - GATE_PITCH_NM - self.control_row_nm) // 2
        return max(0, spare // (2 * BITCELL_NM) * (2 * BITCELL_NM))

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
        spine's edge.  Every second row stands a column further right, so two
        rows facing each other across a channel put no ``D`` or ``Q`` on
        one column."""
        rows = []
        for c, chunk in enumerate(self.access_latches):
            row = access_latch_row(len(chunk))
            room = (self.control_row_nm - LATCH_TAP_NM - row.width) // GATE_PITCH_NM
            centre = (self.control_width_nm - row.width) // (2 * GATE_PITCH_NM) - self.row_x_nm // GATE_PITCH_NM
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
    controller's (`driver_row` draws them): its last net of the chain is an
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


def _tapped(gates: Iterable[Gate]) -> tuple[Gate, ...]:
    """`gates`, each inverter and NAND2 past `LONG_GATE_FINGERS` contacted and
    tapped every `GATE_TAPS` fingers."""
    return tuple(
        replace(g, taps=GATE_TAPS) if g.fingers > LONG_GATE_FINGERS and g.kind in ("inv", "nand2") else g for g in gates
    )


def driver_row(spec: MacroSpec) -> GateRowSpec | None:
    """One of the `MacroSpec.prechn_rows` driver rows: its share of the
    ``PRECHN`` chain's last `MacroSpec.prechn_row_stages` stages and, right
    of them and the other way round, of ``SAE``'s last
    `MacroSpec.sae_row_stages`, so that the two lines' own gates stand side
    by side: ``[PRECHN_T2][PRECHN_T3][PRECHN][SAE][SAE_T3]``.  Each gate is
    contacted and tapped every `GATE_TAPS` fingers.  None without rows."""
    rows = spec.prechn_rows
    if not rows:
        return None
    chain = spec.prechn_fingers
    whole = _edge_controller("R", spec.done_delay, spec.control_fingers, prechn_fingers=chain)
    tail = _prechn_tail(whole, spec.prechn_row_stages)
    inputs, outputs = tail[0].ins, ["PRECHN"]
    if stages := spec.sae_row_stages:
        sae = _chain("SAEN", "SAE", spec.sae_fingers)[-stages:]
        tail += sae[::-1]
        inputs, outputs = (*inputs, *sae[0].ins), [*outputs, "SAE"]
    gates = tuple(
        replace(g, fingers=g.fingers // rows, taps=GATE_TAPS if g.fingers // rows > GATE_TAPS else 0) for g in tail
    )
    sizes = "x".join(str(g.fingers) for g in gates)
    return GateRowSpec(gates, inputs=inputs, outputs=tuple(outputs), tap=True, name=f"sram6t_driver_row_{sizes}")


def _b_unit_columns(spec: MacroSpec) -> int:
    """Columns of one driver unit: arm, gap, input pin, pre-driver, gap, arm, gap."""
    arm, pre = spec.b_unit
    return 2 * (arm + 2) + pre + 3


def b_driver_rows(spec: MacroSpec) -> tuple[tuple[tuple[int, GateRowSpec, dict[str, str]], ...], ...]:
    """The ``B`` lines' driver rows by one half's strips, the same for both
    halves: for each of `MacroSpec.b_rows` rows its two cells, left and right,
    as ``(x nm from the control end's left, row, {pin: the macro's net})``.

    Each line has a unit by each strip: the last stage in two gates, an arm
    each side of the stage before, ``[B/8][T3/4][B/8]``, so that no gate is
    more than an arm from its driver along 9 ohm a finger of M2.  The line's
    earlier stages stay in the select row, whose ``B[j]_T2`` comes in on M5.
    A cell's units stand together, centred on their strip, and it ends in its
    own tap: from one tap at the row's end the far units of 512 word slots
    would be past ACTIVE.LUP.1's 30 um.  The right cell starts where the left
    one ends, so the row's supply rails run through."""
    if not spec.b_split:
        return ()
    arm, pre = spec.b_unit
    unit = _b_unit_columns(spec)
    per_row = 4 // spec.b_rows
    taps = {n: GATE_TAPS if n > GATE_TAPS else 0 for n in (arm, pre)}
    rows = []
    for r in range(spec.b_rows):
        lines = range(r * per_row, (r + 1) * per_row)
        cells: list[tuple[int, GateRowSpec, dict[str, str]]] = []
        x0 = 0
        for side, middle in zip(SIDES, spec.strip_middles_nm, strict=True):
            gates, at, nets = [], [], {}
            start = (middle - x0) // GATE_PITCH_NM - per_row * unit // 2
            last = (spec.control_width_nm - x0 - LATCH_TAP_NM) // GATE_PITCH_NM - 2  # the tap's room
            start = max(1, min(start, last - per_row * unit))
            for k, j in enumerate(lines):
                a = start + k * unit
                gates += [
                    Gate(f"BL{j}", "inv", (f"BM{j}",), arm, taps=taps[arm]),
                    Gate(f"BM{j}", "inv", (f"BT{j}",), pre, taps=taps[pre]),
                    Gate(f"BR{j}", "inv", (f"BM{j}",), arm, taps=taps[arm]),
                ]
                at += [a, a + arm + 3, a + arm + pre + 5]
                nets |= {f"BT{j}": f"B[{j}]_T{len(spec.b_fingers) - 3}", f"BL{j}": f"B[{j}]", f"BR{j}": f"B[{j}]"}
            row = GateRowSpec(
                tuple(gates),
                inputs=tuple(f"BT{j}" for j in lines),
                outputs=tuple(f"B{e}{j}" for j in lines for e in "LR"),
                at=tuple(at),
                tap=True,
                name=f"sram6t_b_{spec.words}x{spec.bits}_{side.lower()}{r}",
            )
            cells.append((x0, row, nets))
            x0 += row.width
        rows.append(tuple(cells))
    return tuple(rows)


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
    latched ``WEB``), or the stages of it before the driver rows'
    (`MacroSpec.sae_link`)."""
    chain = _chain("SAEN", "SAE", spec.sae_fingers)
    wd = _fingers(WRENAN_FINS_PER_BIT * spec.bits)
    gates = [
        Gate("wrenan", "nand2", ("WLEN", "WE"), wd),
        Gate("wrena", "inv", ("wrenan",), _fingers(WRENA_FINS_PER_BIT * spec.bits)),
        Gate("SAEN", "nand2", ("SAMPLE", "RE")),
        *chain[: len(chain) - spec.sae_row_stages],
    ]
    return GateRowSpec(
        _tapped(gates),
        inputs=("WLEN", "WE", "SAMPLE", "RE"),
        outputs=("wrena", "wrenan", spec.sae_link or "SAE"),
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
    """Each side's column selects, the ``B`` lines, the replica's ``RB``, and the rank's groups.

    With `MacroSpec.b_split` the lines' last two stages are not here
    (`b_driver_rows`, `replica_row`), and ``RB``'s third stage also drives
    ``RBD``: the three quarters of a ``B`` line's next stage that the
    replica's one unit lacks."""
    head = len(spec.b_fingers) - (2 if spec.b_split else 0)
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
        gates += _chain(f"BN{j}", f"B[{j}]", spec.b_fingers)[:head]
        outputs.append(gates[-1].out)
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
    gates += _chain("RBN", "RB", spec.b_fingers)[:head]
    outputs.append(gates[-1].out)
    if spec.b_split:
        gates.append(Gate("RBD", "inv", (gates[-1].out,), max(1, spec.b_fingers[-2] - spec.b_unit[1])))
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    return GateRowSpec(_tapped(gates), inputs=tuple(sorted(used)), outputs=tuple(outputs),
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
    """The select row, the ``B`` lines' driver rows, rank and slices: from ``AL<k>``,
    ``ALN<k>`` and ``WLEN`` to the selects and every half's wordlines on both sides."""
    out = _gate_row(spec.select, "S_")
    for half in spec.halves:
        for cells in b_driver_rows(spec):
            for side, (_, row, nets) in zip(SIDES, cells, strict=True):
                out += _gate_row(row, f"D{half}{side}_", nets)
    return out + _gate_row(spec.rank, "K_") + _slices(spec)


def _replica_devices(spec: MacroSpec) -> list[Transistor]:
    """The replica wordline's driver, on the macro's nets."""
    if not spec.b_split:
        return _gate_row(spec.replica, "R_")
    out = []
    for k, (_, row) in enumerate(split_replica_row(spec)):
        out += _gate_row(row, "R_" if k == 0 else f"R{k}_", {"RB": "RB"})
    return out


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
    (``RBX``; cut into ``RBX0``, ``RBX1``, ... past `MAX_LOAD_FINGERS`).

    With `MacroSpec.b_split` it is one driver unit and its rail in one row
    (`split_replica_row`), and this is that row's first cell."""
    if spec.b_split:
        return split_replica_row(spec)[0][1]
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
    return GateRowSpec(_tapped(gates), inputs=("RB",), outputs=("RWLR",), name=f"sram6t_replica_{spec.words}x{spec.bits}")


def split_replica_row(spec: MacroSpec) -> tuple[tuple[int, GateRowSpec], ...]:
    """The replica of one of a ``B`` line's four units, its rail and the slice
    at the rail's end, as ``(x nm, row)`` cells side by side.

    ::

        [RWLR][RPWN][RBX0][ RB ][RB_T3][RBX1]

    ``RB`` is a unit's last stage and ``RB_T3`` the stage before.  The two
    loads are a rail's slice inputs, half each side of the driver, hung every
    `GATE_TAPS` fingers on ``RB``'s M2 track: 9.1 ohm a finger beside the
    gates' own strip, some 6 ohm together, where a strip's rail is 1.31 kOhm
    over 216 fingers of slice inputs, so each half of it is as long in RC as
    a half rail.  ``RWLR``'s NAND stands at the track's far end, as the last
    slice does on its rail.  Past a row's reach from its tap (`512` word
    slots at 128 bits) ``RBX1`` is a cell of its own, the track running on
    over the first cell's right edge."""
    nand, inverter = spec.slice.nand, spec.slice.inverter
    arm, pre = spec.b_unit
    drive = inverter.fingers * inverter.rows[0][0]
    half = max(1, round((spec.slices - 0.5) * spec._slice_input_fins / (2 * FINGER_FINS)))
    stage = f"RB_T{len(spec.b_fingers) - 3}"
    gates = _tapped((
        Gate("RWLR", "inv", ("RPWN",), max(1, round(drive / 4))),
        Gate("RPWN", "nand2", ("RB", "RB"), nand.fingers),
        Gate("RBX0", "inv", ("RB",), half),
        Gate("RB", "inv", ("RB_T3",), 2 * arm),
        Gate("RB_T3", "inv", (stage,), pre),
        Gate("RBX1", "inv", ("RB",), half),
    ))  # fmt: skip
    name = f"sram6t_replica_{spec.words}x{spec.bits}"
    whole = GateRowSpec(gates, inputs=(stage,), outputs=("RWLR",), tap=True, name=name)
    if whole.width <= spec.control_row_nm:
        return ((0, whole),)
    first = GateRowSpec(gates[:-1], inputs=(stage,), outputs=("RWLR",), right=("RB",), tap=True, name=name)
    rest = GateRowSpec(gates[-1:], inputs=("RB",), left=("RB",), tap=True, name=f"{name}_x")
    return ((0, first), (first.width, rest))


def controller_nets(spec: MacroSpec) -> dict[str, str]:
    """The macro's net on each of the controller row's pins that is not its
    own ``C_`` net of the same name."""
    nets = {"CLK": "CLK", "EB": "CE", "RBL": "RBLR", "PRECHN": "PRECHN", "EVAL": "WLEN", "SAMPLE": "SAMPLE"}
    if spec.prechn_link:  # an output of the row, yet the controller's own net
        nets[spec.prechn_link] = f"C_{spec.prechn_link}"
    return nets


def driver_row_nets(spec: MacroSpec) -> dict[str, str]:
    """The macro's net on each of a driver row's pins."""
    nets = {spec.prechn_link: f"C_{spec.prechn_link}", "PRECHN": "PRECHN"}
    if spec.sae_link:  # an output of the mode row, under its own name
        nets |= {spec.sae_link: spec.sae_link, "SAE": "SAE"}
    return nets


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the columns."""
    out = _latch_row(RomAddressLatchRowSpec(latches=1), "CLK", {"D<0>": "CEB", "Q<0>": "CEBL"}, "E_")
    out += _gate_row(spec.controller, "C_", controller_nets(spec))
    for r in range(spec.prechn_rows):
        out += _gate_row(spec.driver_row, f"P{r}_", driver_row_nets(spec))
    out += _gate_row(spec.mode, "W_")
    for c, (chunk, row) in enumerate(zip(spec.access_latches, spec.latch_rows, strict=True)):
        nets = {}
        for k, (d, q) in enumerate(chunk):
            nets |= {f"D<{k}>": d, f"Q<{k}>": q}
        out += _latch_row(row, "LCK", nets, f"A{c}_")
    out += _gate_row(spec.literals, "N_")
    return out + decode_devices(spec) + _replica_devices(spec)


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
    shared = {"PRECHN_R": "PRECHN", "WRENA": "wrena", "WRENAN": "wrenan"}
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
