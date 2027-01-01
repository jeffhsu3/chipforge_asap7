"""Transposed wordline decoder for the poly-wordline NOR-ROM.

The ROM's words are poly columns 81 nm apart, so its decoder sits *above* the
array and drives each wordline straight down an M3 track.  One AND gate --
`NandSpec` then `InverterSpec`, 216 + 162 nm on a 270 nm row -- is far wider
than a word, so the gates are spread over `interleave` rows: word ``w`` sits in
row ``w % interleave``, in a slot ``interleave * 81`` nm wide that holds its
NAND, its driver and a filler::

    pair 1  ── vss ── row 3 (flipped)  [NAND INV fill][NAND INV fill] ...
            ── vdd ── row 2            [NAND INV fill][NAND INV fill] ...
            ── vss ──                       M4 predecode rails over each pair
                      (54 nm gap)
    pair 0  ── vss ── row 1 (flipped)  [NAND INV fill][NAND INV fill] ...
            ── vdd ── row 0            [NAND INV fill][NAND INV fill] ...
            ── vss ──
              |  |  |  |  |  |  |  |   WL<w> on M3, down into the array

The interleave is a power of two, so a word's row is its low address bits.
The address splits into two predecode groups: ``PA`` takes the low
`split` bits, ``PB`` the rest, and ``WL<w> = PA<w mod 2^split> . PB<w >>
split>``.  Row ``r`` only ever sees the ``PA`` lines that are ``r`` modulo the
interleave, so a pair of rows needs its own two shares of ``PA`` and all of
``PB`` -- 8 rails for 64 words, 16 for 256 -- not every line.

Each slot routes what its cells leave open:

* NAND ``Y`` to the driver's input on M2, above the seam.
* The driver's output on M2 along its p-band contact row to a V2 on the word's
  wordline track, and M3 from there down to the array.
* ``A`` and ``B`` each on an M3 stub to a V3 on their M4 rail.  The stubs run
  on free tracks, 36 nm from every wordline track, so the wordlines of the
  rows above pass between them.

The two rows of a pair share their VDD rail and stand slot over slot: word
``w`` below, ``w + 1`` above.  That is the one alignment at which neither
row's rail contacts land on the other's source stubs.  The two words share
their PB line, and with it one B stub.  Pairs do not share a rail: the next
pair's slots are a tile further on, so they sit `PAIR_GAP` apart.  Each pair
is as tall as its rails need, and at least its two rows and the gap.

The array is split in two, words below ``words / 2`` on the left and the
rest on the right, with a center lane between the halves.  The same rows
hold the predecoders there (`chipforge_asap7.devices.rom_predecoder`), from
address pins ``A<i>`` to the ``PA`` and ``PB`` lines, in columns of AND2 and
inverter slots, and each half's bitlines end in the lane::

    [ends][left slots][joins][predecoder columns][joins][right slots][ends]
       [ left half array ]== BLL<b>          BLR<b> ==[ right half array ]

The right half stands a whole number of tiles along, so its slots are the
left half's, shifted.  Over each pair a line is an M4 segment, from its
leftmost V3 to its rightmost: the wordline gates' lines keep their fixed
tracks and the predecoders' take whichever track is free over their span.  A
line used in more than one pair -- every ``PB``, and the predecoders' shared
lines -- has an M3 join column beside the predecoders: on the lane's left
side for a ``PB`` line only the left half uses, else on its right.  Each row
is padded with filler to one common span and ends in ``filler tap filler``
and ``tap filler``; a row too long for those to reach gets another tap in the
lane (`RomDecoderSpec.lane_tap_x`).  ``lane=False`` keeps the predecoders at the rows' left
end, ``[ends][predecoder columns][join columns][slots ...][ends]``, and one
array whose bitlines leave its left edge.

The supply grid is an M3 VSS and VDD strap on the outer filler at each end,
with a via stack onto every rail of its net.  The VSS straps run on down to
an M2 bar along the array's top edge, which `build_rom` lands on every tile's
VSS column in both halves.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path
from typing import Any, Literal, Self

from ..layout.grid import FIN_PITCH, FIN_WIDTH, GATE_PITCH, GATE_WIDTH
from ..layout.layers import LAYERS, PIN_LAYERS, box, require_gdspy
from ..layout.rules import (
    CONTACT_SIZE,
    M1_WIDTH,
    M2_V1_ENCLOSURE,
    M4_PITCH,
    M4_WIDTH,
    M4_X_GRID,
    TRACK_PITCH,
    V3_M4_ENCLOSURE,
)
from .cli import Option, parse_spec, write_gds
from .delay_cell import checked_in_chain
from .finfet import (
    DEVICE_GATE_CUT_HEIGHT,
    LI_RAIL_HEIGHT,
    POLY_OVERHANG,
    VT_LAYERS,
)
from .inverter import InverterSpec, build_inverter
from .nand import NandSpec, build_nand
from .rom_bitcell import (
    LATCHUP_REACH,
    ROM_TILE_WORDS,
    STRAP_VSS_Y,
    STRAP_WL_XS,
    GuardedRomArray,
    RomArraySpec,
    build_rom_array,
    wide_spans,
)
from .rom_control import (
    RomControlSpec,
    auto_done_delay,
    auto_prech_delay,
    auto_shift_delay,
    build_rom_control_row,
)
from .rom_lane import M5_WIDTH, TOP_CLEAR, V4_CAP, RomLaneSpec, build_rom_lane
from .rom_latch import M3_EDGE as M3_EDGE_LATCH
from .rom_latch import RomAddressLatchRowSpec, build_rom_address_latch_row
from .rom_predecoder import Gate, Placement, network, validate_placement
from .rom_predecoder import place as place_gates
from .rom_sense import VALID_MUX
from .rom_sequential_sizing import driver_layout, isolated_layout
from .rom_shift import (
    RETURN_COLUMNS,
    SHIFT_BAND_HEIGHT,
    SHIFT_STAGE_CPP,
    RomShiftRowSpec,
    build_rom_shift_row,
)
from .row import RowStack
from .row_support import RowSupportSpec, build_row_support

__all__ = ["VALID_BANKS", "RomDecoderSpec", "build_rom", "build_rom_decoder"]

#: Supported array bank counts (1 = single bottom array; 2 = top + bottom split).
VALID_BANKS = (1, 2)

HALF = CONTACT_SIZE // 2
PAD = HALF + M2_V1_ENCLOSURE  # 17: M2 past a V1 or V2, along the pad
CAP = HALF + 5  # 14: M3 past a V2 (V2.M3.EN.2)
_HALF_M4 = M4_WIDTH // 2
#: M3 past a V3, which is as tall as its 24 nm M4 (V3.M4.AUX.2, V3.M3.EN.1).
V3_CAP = _HALF_M4 + 5
#: M4 tracks are centred on 12 + 48k in absolute Y (M4.AUX.1, M4.AUX.2), so
#: the decoder is drawn where it will sit, on top of the array.
M4_TRACK_OFFSET = _HALF_M4
#: The coarse ring's local ``P1B`` / ``P2B``, returned from its far end to the
#: controller, by macro net (`rom_control._seq_shift_gates`).
COARSE_RETURNS = {"CRB1": "P1B", "CRB2": "P2B"}
#: Nets between the controller and the coarse ring's bottom edge.
COARSE_CLOCK_NETS = ("CPHI1", "CPHI2", "PTR_RSTN", *COARSE_RETURNS)
#: Shortest M2 pad: past 36 nm its ends face a neighbour as long edges.
MIN_PAD = 2 * TRACK_PITCH
#: The array's PSELECT frame takes the first 27 nm above it; at 27 the
#: decoder's bottom rail would also sit under the array's poly ends
#: (GCUT.GATE.S.2) and against its VSS column (M1.S.2).
MIN_GAP = 2 * FIN_PITCH
#: Rails keep this far inside their pair, so the M3 stubs that end on them
#: stay 31 nm from the next pair's (M3.S.4, end to end).
RAIL_MARGIN = V3_CAP + 16
#: An M3 stub at least this long has long edges (M3.S.1, 18 nm) and its area.
MIN_STUB = 2 * TRACK_PITCH
#: The wordline lands on the output pad at least this far right of the
#: driver's output via, so the two vias keep V2.S.1 apart and the pad is long.
OUT_TO_WORDLINE = 2 * TRACK_PITCH
#: Support cells at each row end: ``filler tap filler``, two CPP each.
END_CPP = 2
#: How far along a row a PMOS may stand from its well's tap: ACTIVE.LUP.1's reach,
#: less a margin for its round corner across the row and the cells' own widths.
WELL_TAP_REACH = LATCHUP_REACH - 1_000
#: Space between pairs.  Their VSS rails are not shared: at the 162 nm shift
#: between one pair's slots and the next one's, a filler's rail contact would
#: land on a source stub of the other row (V0.M1.AUX.3).  Two fin pitches
#: keep the two rails 36 nm apart.
PAIR_GAP = 2 * FIN_PITCH
#: M4 segments start and end on this grid.  Tips on adjacent tracks are then
#: aligned or 48 nm apart (M4.S.4), and segments that run alongside do so for
#: at least 48 nm (M4.S.5); `_fits` forbids the one case left, two tips
#: touching corner to corner (M4.S.3).
SEGMENT_GRID = 2 * M4_X_GRID
#: M4 past the centre of a V3 at a segment's end, along the track.
SEGMENT_END = HALF + V3_M4_ENCLOSURE
#: M3.S.6: stubs on neighbouring tracks closer than this corner to corner
#: are made to run alongside instead, for `M3_RUN`.
M3_CORNER = 20
M3_RUN = 2 * HALF
#: The lane's VDD strap top under the latch row's lowest M3: M3.S.6's corner
#: and two short edges' 31 nm, with room.
LATCH_STRAP_CLEAR = 40
#: The latch row's VSS strap from the lane's VDD strap, centre to centre, where
#: they run side by side: well past M3.S.6, and a whole column from touching.
LATCH_STRAP_SPACE = 54
#: The latch row's bottom rail over the lane's top one: a gate cut (44 nm)
#: and GCUT.S.3's 35 nm, on the fin grid.
LATCH_RAIL_CLEAR = 3 * FIN_PITCH
#: The latch channel's first track centre over the latch row's top edge: the
#: output columns' tops (17 nm under it) and the join columns' ends clear.
LATCH_CHANNEL_CLEAR = 34
#: The decoder's bottom edge over the channel's last track centre.
LATCH_CHANNEL_TOP = 60
#: The last join column stands this far left of the first wordline slot.
JOIN_MARGIN = 27
#: M5/M6 and V4/V5 rules for split M4+M6 horizontal decoder routing.
M5_PITCH = 2 * M5_WIDTH  # 48 (M5.AUX.2)
M5_TRACK_OFFSET = M5_WIDTH // 2  # 12
_HALF_M5 = M5_WIDTH // 2  # 12
M6_WIDTH = 32  # M6.W.1
M6_PITCH = 2 * M6_WIDTH  # 64 (M6.AUX.2)
M6_TRACK_OFFSET = M6_WIDTH // 2  # 16
_HALF_M6 = M6_WIDTH // 2  # 16
V4_M4_CAP = _HALF_M5 + 11  # 23 (V4.M4.EN.1 = 11)
V4_M5_CAP = _HALF_M5 + 11  # 23 (V4.M5.EN.2 = 11)
V5_M5_CAP = _HALF_M6 + 11  # 27 (V5.M5.EN.1 = 11)
V5_M6_CAP = _HALF_M5 + 11  # 23 (V5.M6.EN.2 = 11)
V4_SPACE = 33  # V4.S.2
V5_SPACE = 33  # V5.S.2
#: Separation between outer PB join columns and inner predecoder join columns
#: so their M4/M6 segments keep >= 48 nm tip clearance and share tracks.
JOIN_GROUP_GAP = 4 * SEGMENT_GRID  # 192 nm
#: Periodic in-slot N-well tap requires >= 4 CPP of filler (1 spacer + 2 tap + >= 1 filler).
IN_SLOT_TAP_MIN_FILLER_CPP = 4
#: Coarse-ring stages packed at `SHIFT_STAGE_CPP` to clear a well-tap window.
#: The coarse ring's 12-CPP stages abut, and each leaves its three free columns
#: in a different row, so no column is free in both rows for a tap.  Packing
#: this many stages at the 10-CPP minimum pitch frees 6 columns in both rows
#: (2 filler, a 2-CPP tap, 2 filler), and moves their bottom ``COARSE`` pins
#: left by up to 324 nm, which the M4 jog to ``x_coarse`` absorbs.
COARSE_TAP_RUN = 4


@dataclass(frozen=True)
class _SlotSpec:
    """Local routing for an independently sized NAND/inverter pair."""

    nand: NandSpec
    inverter: InverterSpec
    stack: RowStack
    interleave: int

    def __post_init__(self) -> None:
        lo, hi = self.inverter.input_strap_y(0)
        if self.link_y < self.nand.seam_y + 45 or not lo + 14 <= self.link_y <= hi - 14:
            raise ValueError(
                "ROM NAND/driver bands leave insufficient M2 link clearance; increase rows or driver fins"
            )

    @cached_property
    def slot_width(self) -> int:
        return self.interleave * 81

    @cached_property
    def inverter_x(self) -> int:
        return self.nand.width

    @cached_property
    def nand_y_x(self) -> int:
        x0, x1 = self.nand.output_bar_x(self.nand.columns("n", "Y")[0])
        return (x0 + x1) // 2

    @cached_property
    def link_y(self) -> int:
        """NAND Y to driver input, on M2: high on the driver's input strap.

        That keeps it 27 nm above the A pad on the seam (M2.S.2: the pad's ends
        are short) and the input strap's own end 13 nm past the via.
        """
        return int(
            min(self.inverter.input_strap_y(0)[1] - 22, self.nand.p_band.contact_y - 5)
        )

    @cached_property
    def out_via(self) -> tuple[int, int]:
        """V1 on the driver's output, in the p-band contact row's arm.

        5 nm inside the strap's left edge, so the arm gives it the V1.M1.EN.1
        end-cap along the row.
        """
        x0, _ = self.inverter.output_strap_x(self.inverter.drain_xs[0])
        return int(self.inverter_x + x0 + 5 + HALF), int(
            self.inverter.bands[1].contact_y
        )

    def wordline_local(self, parity: int) -> int:
        """Slot-local X of the word's own M3 track, for an even or odd word.

        An even word's track is the first one `OUT_TO_WORDLINE` past the
        output via.  An odd word's is its neighbour's, one tile track further
        on: that lines the two rows of a pair up slot over slot, which is the
        only alignment where neither row's rail contacts land on the other's
        source stubs in the rail they share (V0.M1.AUX.3).
        """
        least = self.out_via[0] + OUT_TO_WORDLINE
        even = least + (STRAP_WL_XS[0] - least) % GATE_PITCH
        return even + STRAP_WL_XS[parity] - STRAP_WL_XS[0]

    def wordline_tracks(self, parity: int) -> list[int]:
        """Slot-local X of every wordline track the slot sits under."""
        tile = 3 * GATE_PITCH
        shift = (self.wordline_local(parity) - STRAP_WL_XS[parity]) % tile
        return [
            t * tile + x + shift
            for t in range(-2, self.interleave // ROM_TILE_WORDS + 2)
            for x in STRAP_WL_XS
        ]

    def stubs(self, parity: int) -> dict[str, int]:
        """Slot-local X of the A and B stubs: free tracks nearest their pins.

        The two words of a slot column, ``w`` below and ``w + 1`` above, take
        the same PB line, so they share one B stub, from one pin through the
        rail to the other.  Their PA lines differ, so the odd word's A stub
        keeps a track from the even word's.
        """
        # A frozen spec's stubs never change, and the sizer and the router ask
        # for them once per word: keep each parity's on the instance.
        cache = self.__dict__.setdefault("_stub_cache", {})
        if parity not in cache:
            cache[parity] = self._stubs(parity)
        return dict(cache[parity])

    def _stubs(self, parity: int) -> dict[str, int]:
        taken = list(self.wordline_tracks(parity))
        if parity:
            even = self.stubs(0)
            taken.append(even["A"])
        free = [
            x
            for x in range(0, self.slot_width, HALF)
            if all(abs(x - t) >= TRACK_PITCH for t in taken)
        ]
        a_pin = self.nand.pad_gate_xs("A")[0]
        b_lo, b_hi = self._b_tie_x
        b_mid = (b_lo + b_hi) / 2
        # B lands on its own M2 tie; A needs a pad from its pin.  Take the pair
        # with the least M2, keeping A's V2 clear of the tie's.
        pairs = [
            (abs(x_a - a_pin) + abs(x_b - b_mid), x_a, x_b)
            for x_a in free
            for x_b in free
            if b_lo <= x_b <= b_hi and abs(x_a - x_b) >= TRACK_PITCH + PAD
        ]
        if not pairs:
            raise ValueError(
                f"no two free M3 tracks for the NAND's inputs in a {('even', 'odd')[parity]}-word slot"
            )
        if parity:
            pairs = [p for p in pairs if p[2] == even["B"]]
        if not pairs:
            raise ValueError(
                "no free M3 track for the NAND's A input beside the shared B stub"
            )
        _, x_a, x_b = min(pairs)
        return {"A": x_a, "B": x_b}

    @cached_property
    def _b_tie_x(self) -> tuple[int, int]:
        xs = self.nand.pad_gate_xs("B")
        return xs[0], xs[-1]

    @cached_property
    def pre_tracks(self) -> tuple[dict[str, int], dict[str, int]]:
        """Slot-local X of each stub of a predecoder slot, lower and upper row.

        The lower row takes an even wordline slot's tracks.  The upper row
        takes an odd one's A and Y; its B, which unlike a wordline gate's is
        not the lower row's line, takes the free track nearest the B tie.
        An inverter's input ``I`` uses the A track.
        """
        lower = {**self.stubs(0), "Y": self.wordline_local(0)}
        upper = {"A": self.stubs(1)["A"], "Y": self.wordline_local(1)}
        taken = [*lower.values(), *upper.values()]
        b_lo, b_hi = self._b_tie_x
        free = [
            x
            for x in range(b_lo, b_hi + 1, HALF)
            if all(abs(x - t) >= TRACK_PITCH for t in taken)
            and abs(x - upper["A"]) >= TRACK_PITCH + PAD
        ]
        if not free:
            raise ValueError("no free M3 track for an upper predecoder gate's B input")
        upper["B"] = min(free, key=lambda x: abs(x - (b_lo + b_hi) / 2))
        return (
            {**lower, "I": lower["A"]},
            {**upper, "I": upper["A"]},
        )

    @cached_property
    def pre_slot_width(self) -> int:
        """NAND, driver and the narrowest filler that keeps the next slot's
        stubs two tracks clear and this one's output pad inside."""
        tracks = [x for row in self.pre_tracks for x in row.values()]
        cpp = END_CPP
        while True:
            width = self.nand.width + self.inverter.width + cpp * GATE_PITCH
            if (
                width - max(tracks) + min(tracks) >= 2 * TRACK_PITCH
                and width >= max(tracks) + PAD + HALF
            ):
                return width
            cpp += 1


#: The read path's parts and the parts each stands on, top of the read
#: first: a part turns on what it needs, so one option names a macro.
#: ``predecode`` and ``lane`` are on by default; turning one off is a choice,
#: and a part that needs it says so instead.
_NEEDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ce_paced", ("chip_enable", "edge_pins")),
    ("m5_mesh", ("edge_pins",)),
    ("flow_through", ("control",)),
    ("chip_enable", ("control",)),
    ("edge_pins", ("control",)),
    ("control", ("enable", "latch", "sample")),
    ("register", ("sample",)),
    ("keeper", ("sample",)),
    ("latch", ("sense",)),
    ("sample", ("sense",)),
)


class _AutoCount(int):
    """An automatically sized count to re-evaluate on a new geometry."""


class _ResolvedDoneDelay(int):
    """An integer in timing views and manifests, with its setting retained for replace()."""

    requested: int | None | Literal["default"]

    def __new__(
        cls, count: int, requested: int | None | Literal["default"] = "default"
    ) -> Self:
        delay = super().__new__(cls, count)
        delay.requested = requested
        return delay


@lru_cache(maxsize=256)
def _shared_lane(half: RomArraySpec, **options: Any) -> RomLaneSpec:
    """One sense lane per geometry and options.

    A lane plans its bitline routes as it is built. Spec rebuilds and the
    automatic controller search request the same lanes many times.
    """
    return RomLaneSpec(half, **options)


@dataclass(frozen=True)
class RomDecoderSpec:
    """The post-decode AND gates and wordline drivers for `array`.

    Args:
        array: the ROM array the decoder drives; its words must be a power of
            two, at least `interleave`.
        rows: fallback fin counts and minimum physical row stack. Each role
            can override its fins; their bands grow to common heights so all
            power rails and wells still align. ``((3, 3),)`` starts at 270 nm.
        interleave: decoder rows, a power of two.  Each word gets a slot this
            many words wide, which must hold a NAND, a driver and a filler.
        split: address bits in the ``PA`` group, at least log2(`interleave`).
            ``None`` picks the split with the fewest rails per pair.
        gap: minimum array-to-decoder spacing, a fin-pitch multiple of at
            least `MIN_GAP`. `effective_gap` includes the routed latch channel.
        predecode: draw the predecoders, from address pins ``A<i>`` to the
            ``PA`` and ``PB`` rails.  They need at least ``2 * interleave``
            words; without them the rails are pins.
        lane: split the array in two, words below ``words / 2`` on the left
            and the rest on the right, with a lane between the halves for the
            predecoders, the join columns and both halves' bitline ends.  It
            needs at least ``2 * interleave`` words.  Without it the
            predecoders sit at the rows' left end and the bitlines leave the
            array's left edge.
        nand_fins: postdecode NAND (n, p) fins per finger; None uses rows.
        driver_fins: wordline inverter (n, p) fins per finger; None uses rows.
        predecoder_nand_fins: predecoder NAND fins, independent of postdecode.
        predecoder_driver_fins: predecoder output/address-complement inverter
            fins, independent of the wordline drivers.
        nand_fingers: even finger count per postdecode NAND input.
        driver_fingers: even wordline-inverter finger count.
        predecoder_nand_fingers: even finger count per predecoder NAND input.
            A sequential macro's FE NAND stays at 2: four fingers and the two
            input ties do not fit the 3-fin band of the center-lane slot.
        predecoder_driver_fingers: even predecoder-inverter finger count;
            ``None`` (auto) is 2, or scaled with the array for a sequential
            macro's FE drivers (see `_default_predecoder_driver_fingers`).
        predecoder_placement: optional explicit placement from the ROM search.
            PA gates must remain in their wordline pair; every column must
            contain both rows. None uses the original greedy placement.
        enable: gate the wordlines with an ``EVAL`` pin: the predecoders
            AND the top address bit's literals with it, so no wordline rises
            while it is low (`chipforge_asap7.devices.rom_predecoder.network`).
        latch: latch the address on ``PRECHN``: a row of static latches in
            the gap over the lane (`chipforge_asap7.devices.rom_latch`),
            transparent while it is low.  The pins ``A<i>`` move to the
            latches' inputs and the decoder's lines become ``AL<i>``; each
            latch's output reaches its line's join column on M4, in a
            channel over the latches.  Turns on the sense lane, whose
            ``PRECHN`` column the latches share; the gap grows to fit.
        sense: fill the lane beside the array with read leaves, one per bit,
            and route both halves' bitlines to them
            (`chipforge_asap7.devices.rom_lane`).  Needs the lane; the right
            half moves out if the leaves need more room than the predecoders.
        sample: put a sample latch beside each read leaf, transparent while
            the ``SAMPLE`` pin is high, with each bit's output on ``Q<b>``
            (`chipforge_asap7.devices.rom_sense`).  Turns on the sense
            lane, whose rows grow to fit.
        register: make ``Q`` a rising-edge register output: a register
            latch after each sample latch, open while ``SAMPLE`` is low, so
            that ``Q<b>`` takes the word as ``SAMPLE`` falls and holds it
            for a cycle.  With ``control`` that is just after ``CLK`` rises,
            one cycle after the address was latched.  Turns on sample.
        keeper: hold each bitline up once its leaf has read 0, with two
            pFETs in series from VDD, gated by the leaf's output and
            ``SAMPLEB`` (`chipforge_asap7.devices.rom_sense`).  It is off
            while the bitlines evaluate and holds them from ``SAMPLE`` rising
            until ``CLK`` rises.  Without it a line that nothing discharges
            droops while ``CLK`` is low, which limits how long ``CLK`` may
            stay low.  Costs three columns per bit.  Turns on sample.
        control: time each read itself from ``CLK`` and ``RESETN``: the
            controller (`chipforge_asap7.devices.rom_control`) stands at the
            end of the address-latch row and drives ``PRECHN``, ``EVAL`` and
            ``SAMPLE``, and a replica bit, one more bit row programmed in
            every word (`cells`), tells it when a read is done.  Turns on
            enable, latch and sample, and through them sense.
        flow_through: read on ``CLK``'s rising edge instead of while it is
            low.  The edge closes the address latches and starts a read that
            ends itself from the replica, the bitlines precharge in between,
            and ``Q`` follows the sample latches, holding each word until
            the next read's arrives (`chipforge_asap7.devices.rom_control`).
            Turns on control, and with it the whole read path; the register
            and keepers have no part in it.
        bitline_isolation: use shifted M2 ground guards on the two supported
            SRAMVT streaming banks. The mux-one bank also uses a weak
            two-device evaluation keeper on each sense input.
        far_replica: place the always-programmed replica at the outermost
            bottom wordline tap. Data bit zero moves one bitline in.
        ready_delay: even inverter units in the replica path before the
            controller opens the sampling gates. Zero preserves direct READY.
        hold_eval: on muxed sequential reads, keep the wordline and way
            selected until the far sample latch has acknowledged closure.
        taper_sample: reduce charge sharing with the old latch state by
            limiting the pass and feedback transmission gates to two fins.
        compact_latch: limit both sample latch inverters to two fins.
        done_delay: odd inverter count for the sample window. Sequential ROMs
            default to `auto_done_delay`, sized for SAMPLE to reach the far
            latch at mux 1 or for the acknowledgement from the far row with
            column muxing. Other reads default to 15. ``None`` requests
            automatic sizing for any flow-through read.
        edge_pins: carry the interface to M5 columns reaching the macro's bottom
            edge, labelled there, as a placed block needs
            (`chipforge_asap7.devices.rom_pins`).  The bus pins become
            ``A[i]`` and ``Q[b]``, the B-ROM's names.  Turns on control.
        mux: bitline column mux ratio (``1``, ``2``, ``4``, or ``8``).  Folds
            ``words`` into ``words // mux`` physical wordlines and ``bits * mux``
            physical bitlines with in-lane column selection; ``mux > 1`` turns
            on control.
        banks: number of vertical array banks sharing the central wordline
            decoder (``1`` = bottom array only; ``2`` = bottom + x-reflected top
            array splitting ``bits`` into ``bot_bits`` and ``top_bits``, cutting
            wordline M3 RC by 4x).
        selective_precharge: replace idle global bitline precharge with
            on-demand single-way selective precharge (requires ``mux > 1``),
            precharging only the addressed column way, sense-amp nodes, and
            replica bitline on each read request.
        prech_delay: even number of inverters (``>= 2``) extending the
            selective-precharge tail after replica ``READY`` falls; ``None``
            selects a calibrated value via ``auto_prech_delay`` when
            ``selective_precharge=True``.
        chip_enable: add active-high synchronous ``CE`` input pin, latched on
            ``CLK`` rising (`flow_through=True`) or ``CLK`` falling
            (`flow_through=False`) to inhibit reads cleanly when ``CE=0``.
            Turns on control.
        ce_paced: ship the macro for a clock faster than its read: ``CLK``
            may run at its pulse widths alone, and ``CE`` is high on edges at
            least a read interval (the Liberty's ``min_period``, which a paced
            Liberty names ``rom_read_interval``) apart.  An edge with ``CE``
            low starts nothing, and one during a read is absorbed
            (`chipforge_asap7.devices.rom_control`).  The macro is the same
            circuit; its Liberty, manifest and name differ.  Its done_delay
            is at least `auto_done_delay`'s, which a wide paced macro needs
            at the fast corner.  Needs ``flow_through``; turns on chip_enable
            and edge_pins.
        m5_mesh: reinforce macro supply distribution with periodic vertical M3
            ``VSS`` risers on array tile source columns and obstacle-aware
            full-height M5 ``VSS`` and ``VDD`` supply straps over the array.
            Turns on edge_pins.
        m5_mesh_pitch_um: target horizontal spacing in um between periodic
            over-array M5 supply strap pairs when ``m5_mesh=True``.
        periph_vt: threshold flavor for all peripheral blocks (controller,
            address latches, predecoder, WL drivers, sense lane) while keeping
            the bitcell array strictly at ``array.bitcell.vt`` (``"rvt"``) and
            selective-precharge ``PL*`` delay inverters ``"rvt"``.  ``None``
            matches ``array.bitcell.vt`` except for SRAMVT sequential
            arrays, which use RVT periphery by default.
        skew_sense: taper the sense NAND2 NMOS ``MNA``/``MNB`` to
            ``min(n_fins, p_fins, max(2, p_fins // 3))`` (``12p:4n`` on ``M=8``,
            0% area) and keep ``MNA``/``MNB`` at ``"rvt"`` when ``periph_vt``
            is ``"lvt"`` or ``"slvt"`` to raise the sense trip point.
        seq_drive_fingers: resolved PRECHN and local coarse clock drive for
            a characterized sequential macro. Omit to replay legacy layouts.
        sample_m3: width in nm (18 or 36) between SAMPLE taps and on the
            feedback riser of a muxed sequential macro.
        stacked_delay: draw the controller's ``DONE`` timer, and a sequential
            macro's ``P2DONE`` timer, as stacked delay chains
            (`chipforge_asap7.devices.delay_cell`) sized for their inverter
            targets wherever that narrows the controller. ``None``
            (the default) is on for sequential and flow-through macros.
        control_inset_cpp: place the sequential controller in the wordline
            decoder, this many 54 nm gate pitches from the left array's inner
            edge. The controller pins then face down towards the shift rings.
            ``"auto"`` searches offsets within the original spine and keeps
            the smaller routed envelope, or the side-by-side placement when no
            offset is smaller. ``0`` keeps the controller beside the decoder.
            ``None`` (the default) is ``"auto"`` for a sequential macro and
            ``0`` otherwise.
        precharge_fingers: independent finger count for the controller's global
            ``PRECHN`` driver (``selective_precharge=False``); ``None`` uses
            ``control_fingers``.
        latch_rows: rows of an address-decoded macro's address latches: ``1``,
            or ``2`` to fold them and narrow the latch and controller band.
            ``None`` (the default) picks the fold with `control_rows`
            (`latch_fold`). A macro without latches and a controller, or a
            sequential one, has one row.
        control_rows: the controller's rows (``1``, ``2`` or ``3``). ``None``
            chooses them: a sequential macro by its own fold search, an
            address-decoded one with `latch_rows` (`latch_fold`), or the first
            fold that builds when `latch_rows` is given.
    """

    array: RomArraySpec = field(default_factory=RomArraySpec)
    rows: tuple[tuple[int, int], ...] = ((3, 3),)
    interleave: int = 8
    split: int | None = None
    gap: int = MIN_GAP
    predecode: bool = True
    lane: bool = True
    nand_fins: tuple[int, int] | None = None
    driver_fins: tuple[int, int] | None = None
    predecoder_nand_fins: tuple[int, int] | None = None
    predecoder_driver_fins: tuple[int, int] | None = None
    nand_fingers: int = 2
    driver_fingers: int | None = None
    predecoder_nand_fingers: int = 2
    predecoder_driver_fingers: int | None = None
    predecoder_placement: tuple[Placement, ...] | None = field(default=None, repr=False)
    enable: bool = False
    latch: bool = False
    sense: bool = False
    sample: bool = False
    register: bool = False
    keeper: bool = False
    control: bool = False
    control_fingers: int = _AutoCount(4)
    precharge_fingers: int | None = None
    latch_rows: int | None = None
    control_rows: int | None = None
    flow_through: bool = False
    done_delay: int | None = _ResolvedDoneDelay(15)
    edge_pins: bool = False
    mux: int = 1
    banks: int = 1
    far_replica: bool = field(default=False, kw_only=True)
    bitline_isolation: bool = field(default=False, kw_only=True)
    ready_delay: int = field(default=0, kw_only=True)
    hold_eval: bool = field(default=False, kw_only=True)
    taper_sample: bool = field(default=False, kw_only=True)
    compact_latch: bool = field(default=False, kw_only=True)
    selective_precharge: bool = False
    prech_delay: int | None = None
    chip_enable: bool = False
    ce_paced: bool = False
    m5_mesh: bool = False
    m5_mesh_pitch_um: float = 10.0
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = None
    skew_sense: bool = False
    sequential: bool = False
    shift_delay: int | None = None
    stacked_delay: bool | None = None
    control_inset_cpp: int | Literal["auto"] | None = None
    sample_m3: int = 18
    seq_drive_fingers: int | None = field(default=None, kw_only=True)

    def wide_sample_spans(self, lane: RomLaneSpec) -> tuple[tuple[int, int], ...]:
        """M3 between SAMPLE's row taps, with 18 nm wire at each V2."""
        if self.sample_m3 == 18:
            return ()
        return self._wide_lane_spans(lane, "CK")

    def wide_prechn_spans(self, lane: RomLaneSpec) -> tuple[tuple[int, int], ...]:
        """Widen the unbuffered trunk to 36 nm between the isolated leaf rows."""
        if not self.evaluation_keeper:
            return ()
        return self._wide_lane_spans(lane, "PRECHN")

    @staticmethod
    def _wide_lane_spans(lane: RomLaneSpec, level: str) -> tuple[tuple[int, int], ...]:
        track = lane.row_spec(1).levels[level]
        taps = (
            int(lane.to_absolute(r, track))
            for r in range(lane.rows)
            if lane.row_leaves(r)
        )
        return wide_spans(lane.y_origin, lane.y_origin + lane.height, taps)

    @property
    def wide_ack_span(self) -> tuple[int, int]:
        """Keep the ACK return narrow in the decoder channel and at its tap."""
        lane = self.sense_lane
        return lane.feedback_y + 54, lane.height - 54

    def __post_init__(self) -> None:
        # The SRAM marker applies to the array and replica, never to the
        # sequential logic. Resolve this here for CLI and Python callers alike.
        if self.sequential and self.array.bitcell.vt == "sram" and self.periph_vt is None:
            object.__setattr__(self, "periph_vt", "rvt")
        if not isinstance(self.bitline_isolation, bool):
            raise TypeError("bitline_isolation must be a boolean")
        if self.bitline_isolation and (
            not self.far_replica
            or self.banks != 2
            or (layout := isolated_layout(self)) is None
            or self.mux != layout.mux
        ):
            raise ValueError(
                "bitline_isolation requires a dual-bank paced SRAMVT ROM with a far replica "
                "(1536x532 mux 1 or 3840x276 mux 2, RVT periphery, one fin, strap_every=64)"
            )
        if not isinstance(self.far_replica, bool) or (
            self.far_replica and not self.sequential
        ):
            raise ValueError("far_replica requires a sequential ROM")
        if (
            type(self.ready_delay) is not int
            or self.ready_delay < 0
            or self.ready_delay % 2
            or (self.ready_delay and not self.far_replica)
        ):
            raise ValueError("ready_delay must be even and nonnegative with far_replica")
        if not isinstance(self.hold_eval, bool) or (
            self.hold_eval and (not self.sequential or self.mux == 1 or self.selective_precharge)
        ):
            raise ValueError("hold_eval requires a muxed sequential ROM with shared precharge")
        if not isinstance(self.taper_sample, bool) or (self.taper_sample and not self.sequential):
            raise ValueError("taper_sample requires a sequential ROM")
        if not isinstance(self.compact_latch, bool) or (
            self.compact_latch and (not self.taper_sample or self.mux not in (2, 4))
        ):
            raise ValueError("compact_latch requires taper_sample and mux two or four")
        inset = self._inset_choice
        if inset != "auto" and (
            isinstance(inset, bool) or not isinstance(inset, int) or inset < 0
        ):
            raise ValueError("control_inset_cpp must be a nonnegative integer or auto")
        if inset != 0 and not self.sequential:
            raise ValueError("control_inset_cpp requires a sequential ROM")
        if not isinstance(self.sequential, bool):
            raise TypeError(f"sequential must be a bool, got {self.sequential!r}")
        if self.stacked_delay is not None and not isinstance(self.stacked_delay, bool):
            raise TypeError(f"stacked_delay must be a bool, got {self.stacked_delay!r}")
        if self.stacked_delay and not (self.sequential or self.flow_through):
            raise ValueError("stacked_delay needs a sequential or flow-through macro")
        if self.shift_delay is not None:
            if isinstance(self.shift_delay, bool) or not isinstance(
                self.shift_delay, int
            ):
                raise TypeError(
                    f"shift_delay must be an integer, got {self.shift_delay!r}"
                )
            if self.shift_delay < 2 or self.shift_delay % 2 != 0:
                raise ValueError(
                    f"shift_delay must be an even integer >= 2, got {self.shift_delay}"
                )
        if self.periph_vt is not None and (
            not isinstance(self.periph_vt, str)
            or self.periph_vt not in ("rvt", "lvt", "slvt")
        ):
            raise ValueError(
                f"periph_vt must be one of ('rvt', 'lvt', 'slvt') or None, "
                f"got {self.periph_vt!r}"
            )
        if self.sample_m3 not in (18, 36) or not isinstance(self.sample_m3, int):
            raise ValueError("sample_m3 must be 18 or 36 nm")
        if self.sample_m3 != 18 and not (self.sequential and self.mux > 1):
            raise ValueError("wide SAMPLE requires a muxed flow-through sequential ROM")
        if not isinstance(self.skew_sense, bool):
            raise TypeError(f"skew_sense must be a bool, got {self.skew_sense!r}")
        if not isinstance(self.chip_enable, bool):
            raise TypeError(f"chip_enable must be a bool, got {self.chip_enable!r}")
        if not isinstance(self.ce_paced, bool):
            raise TypeError(f"ce_paced must be a bool, got {self.ce_paced!r}")
        if self.ce_paced and not self.flow_through:
            raise ValueError(
                "a paced read is a flow-through read: ce_paced needs flow_through"
            )
        if not isinstance(self.m5_mesh, bool):
            raise TypeError(f"m5_mesh must be a bool, got {self.m5_mesh!r}")
        if (
            isinstance(self.m5_mesh_pitch_um, bool)
            or not isinstance(self.m5_mesh_pitch_um, (int, float))
            or not math.isfinite(self.m5_mesh_pitch_um)
            or self.m5_mesh_pitch_um <= 0
        ):
            raise ValueError(
                f"m5_mesh_pitch_um must be a finite positive number, got {self.m5_mesh_pitch_um!r}"
            )
        if isinstance(self.mux, bool) or not isinstance(self.mux, int):
            raise TypeError(f"mux must be an integer, got {self.mux!r}")
        if self.mux not in VALID_MUX:
            raise ValueError(f"mux must be one of {VALID_MUX}, got {self.mux}")
        if isinstance(self.banks, bool) or not isinstance(self.banks, int):
            raise TypeError(f"banks must be an integer, got {self.banks!r}")
        if self.banks not in VALID_BANKS:
            raise ValueError(f"banks must be one of {VALID_BANKS}, got {self.banks}")
        if not isinstance(self.selective_precharge, bool):
            raise TypeError(
                f"selective_precharge must be a bool, got {self.selective_precharge!r}"
            )
        if self.selective_precharge and self.mux == 1:
            raise ValueError("selective_precharge requires column muxing (mux > 1)")
        if self.prech_delay is not None:
            if isinstance(self.prech_delay, bool) or not isinstance(
                self.prech_delay, int
            ):
                raise TypeError(
                    f"prech_delay must be an integer, got {self.prech_delay!r}"
                )
            if self.prech_delay < 2 or self.prech_delay % 2 != 0:
                raise ValueError(
                    f"prech_delay must be an even integer >= 2, got {self.prech_delay}"
                )
        if self.sequential:
            if self.register or self.keeper:
                raise ValueError(
                    "sequential-wordline ROM is edge flow-through and takes no "
                    "register or keeper"
                )
            if not self.lane:
                raise ValueError("sequential-wordline ROM requires lane=True")
            if self.interleave != 8:
                raise ValueError(
                    f"sequential-wordline ROM requires interleave=8, got {self.interleave}"
                )
            object.__setattr__(self, "flow_through", True)
            object.__setattr__(self, "chip_enable", True)
            object.__setattr__(self, "control", True)
            object.__setattr__(self, "sense", True)
            object.__setattr__(self, "sample", True)
            object.__setattr__(self, "enable", True)
            object.__setattr__(self, "predecode", False)
            object.__setattr__(self, "latch", False)
            if self.m5_mesh or self.ce_paced:
                object.__setattr__(self, "edge_pins", True)
        else:
            if self.mux > 1:
                object.__setattr__(self, "control", True)
            for part, needs in _NEEDS:
                if getattr(self, part):
                    for need in needs:
                        object.__setattr__(self, need, True)
        if self.banks == 2:
            if not self.lane:
                raise ValueError("dual-bank top+bottom layout requires lane=True")
            if self.array.bits < 2:
                raise ValueError(
                    f"banks=2 requires at least 2 logical bits, got {self.array.bits}"
                )
        k = self.interleave
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"interleave must be an integer, got {k!r}")
        if k < 2 or k & (k - 1):
            raise ValueError(f"interleave must be a power of two >= 2, got {k}")
        words = self.array.words
        if self.sequential:
            step = 2 * k * self.mux
            if words < step or words % step:
                raise ValueError(
                    f"sequential depth must be a positive multiple of {step}; got {words}"
                )
        else:
            wl_step = 2 * k if self.lane else k
            step = wl_step * self.mux
            if words < step or words % step:
                raise ValueError(
                    f"the decoder needs a positive multiple of {step} words "
                    f"(wordline count a positive multiple of {wl_step} at mux {self.mux}); "
                    f"got {words}"
                )
        wl_words = self.wl_words
        if self.selective_precharge:
            half_words = max(1, wl_words // 2)
            if self.prech_delay is None or isinstance(self.prech_delay, _AutoCount):
                object.__setattr__(self, "prech_delay", _AutoCount(auto_prech_delay(self)))
            elif half_words > 512 and self.prech_delay <= 28:
                raise ValueError(
                    f"selective_precharge with prech_delay={self.prech_delay} is "
                    f"insufficient for wl_words={wl_words} (half_words={half_words} > 512): "
                    f"far-end M2 bitline precharge exceeds the 28-stage cap and fails read-0; "
                    f"use selective_precharge=False (global precharge)"
                )
        if self.predecode and wl_words < 2 * k:
            raise ValueError(
                f"predecoders need at least 2 * interleave = {2 * k} wordlines, so "
                f"that PB has an address bit; got {wl_words}"
            )
        if self.lane and wl_words < 2 * k:
            raise ValueError(
                f"the center lane needs at least 2 * interleave = {2 * k} wordlines, "
                f"so that each half has a slot in every row; got {wl_words} "
                "(lane=False puts every word on one side)"
            )
        if self.enable and not self.predecode and not self.sequential:
            raise ValueError(
                "the EVAL gate is in the predecoders: enable needs predecode"
            )
        if self.sense and not self.lane:
            raise ValueError(
                "the sense leaves stand in the center lane: sense needs lane"
            )
        if self.flow_through and (self.register or self.keeper):
            raise ValueError(
                "a flow-through read holds Q in the sample latches and precharges "
                "the bitlines between reads: it takes no register and no keeper"
            )
        if self.latch and not self.predecode:
            raise ValueError(
                "the address latches feed the predecoders: latch needs predecode"
            )
        if self.latch_rows is not None:
            if isinstance(self.latch_rows, bool) or not isinstance(
                self.latch_rows, int
            ):
                raise TypeError(
                    f"latch_rows must be an integer, got {self.latch_rows!r}"
                )
            if self.latch_rows not in (1, 2):
                raise ValueError(f"latch_rows must be 1 or 2, got {self.latch_rows}")
            if self.latch_rows > 1:
                if self.sequential or not self.latch:
                    raise ValueError(
                        "latch_rows=2 requires an addressed macro with latch=True"
                    )
                if self.address_bits < self.latch_rows:
                    raise ValueError(
                        f"cannot fold {self.address_bits} address latches across "
                        f"{self.latch_rows} rows"
                    )
        if self.control_rows is not None:
            if isinstance(self.control_rows, bool) or not isinstance(
                self.control_rows, int
            ):
                raise TypeError(
                    f"control_rows must be an integer, got {self.control_rows!r}"
                )
            if self.control_rows not in (1, 2, 3):
                raise ValueError(
                    f"control_rows must be 1, 2, or 3, got {self.control_rows}"
                )
            if not self.control:
                raise ValueError("control_rows requires control=True")
            if (
                not self.sequential
                and self.latch_rows is not None
                and self.control_rows < self.latch_rows
            ):
                raise ValueError(
                    f"control_rows ({self.control_rows}) must be >= latch_rows ({self.latch_rows})"
                )
        if self.precharge_fingers is not None:
            if isinstance(self.precharge_fingers, bool) or not isinstance(
                self.precharge_fingers, int
            ):
                raise TypeError(
                    f"precharge_fingers must be an integer, got {self.precharge_fingers!r}"
                )
            if self.precharge_fingers < 1:
                raise ValueError(
                    f"precharge_fingers must be >= 1, got {self.precharge_fingers}"
                )
            if self.selective_precharge:
                raise ValueError(
                    "precharge_fingers requires global precharge (selective_precharge=False)"
                )
        if self.sequential and self.shift_delay is None:
            object.__setattr__(self, "shift_delay", auto_shift_delay(self))
        # ``None`` is auto: an explicit finger count, even 2, is kept as given.
        if self.predecoder_driver_fingers is None:
            object.__setattr__(
                self,
                "predecoder_driver_fingers",
                self._default_predecoder_driver_fingers(),
            )
        # Shape trials and the CLI copy resolved specs. Reapply the original
        # setting, including an explicit count below a previous shape's paced floor.
        requested: int | None | Literal["default"] = self.done_delay
        if isinstance(requested, _ResolvedDoneDelay):
            requested = requested.requested
        done = requested
        if done == "default":
            done = None if self.sequential else 15
        if done is None:
            done = auto_done_delay(self) if self.flow_through else 15
        if self.ce_paced:
            done = max(done, auto_done_delay(self))
        object.__setattr__(
            self,
            "done_delay",
            done if done == requested else _ResolvedDoneDelay(done, requested),
        )
        if isinstance(self.control_fingers, _AutoCount):
            object.__setattr__(
                self, "control_fingers", _AutoCount(8 if self.wide_burst else 4)
            )
        if self.seq_drive_fingers is not None and not (
            isinstance(self.seq_drive_fingers, int)
            and self.seq_drive_fingers == 8
            and self.skew_sense
            and driver_layout(self) is not None
        ):
            raise ValueError("Unsupported sequential ROM driver sizing or sense path")
        if self.driver_fingers is None or isinstance(self.driver_fingers, _AutoCount):
            default_df = self._default_driver_fingers()
            object.__setattr__(self, "driver_fingers", _AutoCount(default_df))
            # A mux-one search seed for 3840 words gets the deep-array
            # driver. Its isolated mux-two layout has only 1920 wordlines.
            # Recompute only automatic sizing, preserving explicit fins
            # and the resolved integer counts from historical manifests.
            if (
                self.bitline_isolation
                and self.driver_fins
                and isinstance(self.driver_fins[0], _AutoCount)
            ):
                object.__setattr__(self, "driver_fins", None)
            # For ultra-deep tall macros (e.g. wl_words >= 2048 at k=8) where
            # periodic in-slot well taps require filler_cpp >= 4 so fingers stay
            # at 2, double WL driver fins vertically inside the already-paid
            # routing pair height (0% macro area penalty).
            deep = (
                default_df == 2
                and self._needs_strong_wl_driver()
                and self.wl_words >= 2048
            )
            # Each widened branch adds gate-side capacitance. The two
            # banks share a single driver at the decoder.
            wide_pair = (
                self.sequential
                and self.banks == 2
                and self.array.wordline_m3 == 36
                and self.bot_phys_data_bits >= 640
            )
            if self.driver_fins is None and self.rows == ((3, 3),) and (deep or wide_pair):
                object.__setattr__(self, "driver_fins", (_AutoCount(6), _AutoCount(6)))
        if self.nand.stack.rails != self.inverter.stack.rails:
            raise ValueError(
                f"rows {self.rows} give the NAND and the driver different rails"
            )
        if self.filler_cpp < END_CPP:
            raise ValueError(
                f"a {self.slot_width} nm slot cannot hold a {self.nand.width} nm "
                f"NAND, a {self.inverter.width} nm driver and a filler; raise "
                "interleave"
            )
        lo = self.row_bits
        hi = self._max_pa_bits
        if self.split is not None and not lo <= self.split <= hi:
            raise ValueError(f"split must be {lo}..{hi} address bits, got {self.split}")
        if self.gap < MIN_GAP or self.gap % FIN_PITCH:
            raise ValueError(
                f"gap must be a multiple of {FIN_PITCH} and at least {MIN_GAP}; "
                f"got {self.gap}"
            )
        for parity in (0, 1):
            self.stubs(parity)  # raises if the slot has no free tracks
        if self.predecode or self.sequential:
            self.pre_tracks  # noqa: B018 - raises if the slot has no free tracks
        if self.predecoder_placement is not None:
            if not self.predecode:
                raise ValueError(
                    "an explicit predecoder placement needs predecode=True"
                )
            object.__setattr__(
                self, "predecoder_placement", tuple(self.predecoder_placement)
            )
            validate_placement(
                network(
                    self.wl_address_bits,
                    self.pa_bits,
                    self.row_bits,
                    self.enable_line,
                    address=self.address_line,
                    pb_count=self.pb_count,
                    address_offset=self.wl_bit_offset,
                ),
                self.interleave,
                self.predecoder_placement,
            )
        if self.latch or self.sequential:
            _ = self.effective_gap  # Validate the channel at construction.
        if self.inset_cpp is not None:
            self._check_inset_window()
        self._check_decoder_taps()

    def _check_inset_window(self) -> None:
        self.fills(0)  # The rows share their inner tap and the common slot span.
        top = self.y0 + 2 * FIN_PITCH + self.control_row.height
        if self.row_y(6) - top < LATCH_RAIL_CLEAR:
            raise ValueError("the inset controller does not clear decoder row 6")

    def _check_decoder_taps(self) -> None:
        if self.half.width > WELL_TAP_REACH:  # no shorter row can be too long
            longest = max(
                b - a
                for pair in range(self.pairs)
                for a, b in pairwise(self.row_well_taps(2 * pair))
            )
            if longest > 2 * WELL_TAP_REACH:
                raise ValueError(
                    f"a {self.wl_words}-wordline decoder has {longest} nm of row between "
                    f"N-well taps, which leaves PMOS further than {LATCHUP_REACH} nm "
                    "from a tap (ACTIVE.LUP.1)"
                    + ("" if self.lane else "; the lane would add one")
                )

    def _default_predecoder_driver_fingers(self) -> int:
        """Auto predecoder-inverter fingers for this shape.

        A sequential macro's FE<0..7> drives wl_words/8 wordline NANDs across
        the full array width from one center-lane column, so its inverter
        scales with the array inside the already-reserved center lane.
        """
        if self.sequential and self.wl_words >= 128:
            return min(16, max(4, 2 * (self.wl_words // 64)))
        return 2

    @property
    def wide_burst(self) -> bool:
        """Paced, unbuffered read with at least 256 bits on each bank."""
        return (
            self.ce_paced and not self.sequential and self.mux == 1
            and self.banks == 2 and self.bot_bits >= 256
        )

    def _needs_strong_wl_driver(self) -> bool:
        """Whether this macro benefits from stronger WL drivers inside the slot."""
        return self.banks == 2 or self.mux >= 4 or self.phys_data_bits >= 128

    def _needs_in_slot_taps(self) -> bool:
        """Whether a half-row exceeds well-tap reach and needs periodic slot taps."""
        span_words = self.wl_words // 2 if self.lane else self.wl_words
        span_nm = span_words * self.array.bitcell.word_pitch
        return span_nm > 2 * WELL_TAP_REACH - 1000

    def _default_driver_fingers(self) -> int:
        """Default WL driver finger count (4 inside the 5-CPP slot filler for
        tall/deep macros whenever slot and well-tap budgets permit, else 2)."""
        # A long unbuffered PRECHN must release before the replica starts
        # discharging. Strengthen the controller and keep the slower WL edge.
        if self.wide_burst or not self._needs_strong_wl_driver():
            return 2
        slot_cpp = (self.interleave * self.array.bitcell.word_pitch) // GATE_PITCH
        nand_cpp = 2 * self.nand_fingers
        inv4_cpp = 5  # 4 fingers + 1 shared edge gate
        req_filler = (
            IN_SLOT_TAP_MIN_FILLER_CPP if self._needs_in_slot_taps() else END_CPP
        )
        if slot_cpp - nand_cpp - inv4_cpp >= req_filler:
            return 4
        return 2

    # ── Address ───────────────────────────────────────────────────────────────
    @cached_property
    def mux_bits(self) -> int:
        return self.mux.bit_length() - 1

    @cached_property
    def wl_words(self) -> int:
        """Physical wordlines in the array (``array.words // mux``)."""
        return self.array.words // self.mux

    @cached_property
    def address_bits(self) -> int:
        return (self.array.words - 1).bit_length()

    @cached_property
    def wl_address_bits(self) -> int:
        """Bits needed to index all physical wordlines."""
        return (self.wl_words - 1).bit_length()

    @cached_property
    def way_in_low_bits(self) -> bool:
        """Whether logical addresses place column-mux ways in the low bits.

        Sequential macros step through ways on each wordline first.
        Non-power-of-two addressed muxed macros also place ``AMUX`` in
        ``A<0..mux_bits-1>`` and the wordline index in
        ``A<mux_bits..address_bits-1>`` so addresses ``0..array.words-1`` stay
        contiguous and out-of-range addresses ``>= array.words`` raise no
        wordline.  Power-of-two addressed muxed macros keep their historical
        high-bit ``AMUX`` mapping.
        """
        return self.sequential or (
            self.mux > 1 and bool(self.wl_words & (self.wl_words - 1))
        )

    @cached_property
    def wl_bit_offset(self) -> int:
        """Lowest logical address bit feeding the wordline predecoder."""
        return self.mux_bits if (not self.sequential and self.way_in_low_bits) else 0

    @cached_property
    def mux_bit_offset(self) -> int:
        """Lowest logical address bit feeding ``AMUX<0..mux_bits-1>``."""
        return 0 if self.way_in_low_bits else self.wl_address_bits

    def word_for_wl_way(self, wl: int, way: int = 0) -> int:
        """Logical word index for physical ``(wl, way)``."""
        if self.mux == 1:
            return wl
        if self.way_in_low_bits:
            return (wl << self.mux_bits) | way
        return (way << self.wl_address_bits) | wl

    @cached_property
    def bot_bits(self) -> int:
        """Logical data bits in the bottom bank (all bits when ``banks == 1``)."""
        return self.array.bits // 2 if self.banks == 2 else self.array.bits

    @cached_property
    def top_bits(self) -> int:
        """Logical data bits in the top bank (0 when ``banks == 1``)."""
        return self.array.bits - self.bot_bits

    @cached_property
    def bot_phys_data_bits(self) -> int:
        """Physical data bitlines in each bottom half (``bot_bits * mux``)."""
        return self.bot_bits * self.mux

    @cached_property
    def top_phys_data_bits(self) -> int:
        """Physical data bitlines in each top half (``top_bits * mux``)."""
        return self.top_bits * self.mux

    @cached_property
    def phys_data_bits(self) -> int:
        """Total physical data bitlines across all banks (``array.bits * mux``)."""
        return self.array.bits * self.mux

    def map_bank_site(self, word: int, bit: int) -> tuple[int, int, int]:
        """Map logical ``(word, bit)`` to ``(bank, wl, phys_bit)``."""
        if self.mux == 1:
            wl = word
            way = 0
        elif self.way_in_low_bits:
            wl = word >> self.mux_bits
            way = word & (self.mux - 1)
        else:
            wl = word & (self.wl_words - 1)
            way = word >> self.wl_address_bits
        if self.banks == 2 and bit >= self.bot_bits:
            return 1, wl, (bit - self.bot_bits) * self.mux + way
        offset = self.sense_lane.data_phys_offset if self.sense else 0
        return 0, wl, offset + bit * self.mux + way

    def map_site(self, word: int, bit: int) -> tuple[int, int]:
        """Map logical ``(word, bit)`` to physical ``(wl, phys_bit)`` within its bank."""
        _, wl, phys_bit = self.map_bank_site(word, bit)
        return wl, phys_bit

    @cached_property
    def row_bits(self) -> int:
        return self.interleave.bit_length() - 1

    @cached_property
    def pa_bits(self) -> int:
        """Address bits in the PA group: `split`, or the split with smallest
        routed decoder/macro envelope area."""
        if self.sequential:
            return self.row_bits
        if self.split is not None:
            return self.split
        choices = list(range(self.row_bits, self._max_pa_bits + 1))
        if not self.predecode or len(choices) <= 1:
            return min(choices, key=lambda a: (self._pair_rails(a), a))
        # Candidate splits near the fewest-rails optimum (plus one step lower/higher
        # to account for L/R PB track sharing and predecoder internal nets).
        base = min(choices, key=lambda a: (self._pair_rails(a), a))
        near = [a for a in choices if base - 2 <= a <= base + 1]
        best: tuple[tuple[int, int, int], int] | None = None
        for a in near:
            try:
                cand = replace(self, split=a, predecoder_placement=None)
                lo, hi = cand.rows_span
                tot_h = (
                    cand.top_array_y + cand.top_cells.height
                    if cand.banks == 2
                    else cand.y0 + cand.height
                )
                key = ((hi - lo) * tot_h, cand.pair_height, a)
            except ValueError:
                continue
            if best is None or key < best[0]:
                best = (key, a)
        if best is not None:
            return best[1]
        return base

    @cached_property
    def _max_pa_bits(self) -> int:
        """All the wordline address bits, or with predecoders all but one for PB."""
        return self.wl_address_bits - (1 if self.predecode else 0)

    def _pb_count(self, pa_bits: int) -> int:
        """Number of ``PB`` lines needed to cover `wl_words` with `pa_bits` PA bits."""
        return (self.wl_words + (1 << pa_bits) - 1) >> pa_bits

    @cached_property
    def pb_count(self) -> int:
        """Number of ``PB`` lines in this decoder."""
        return self._pb_count(self.pa_bits)

    def _pair_rails(self, pa_bits: int) -> int:
        share = 2 ** (pa_bits - self.row_bits)
        return 2 * share + self._pb_count(pa_bits)

    @cached_property
    def pair_rails(self) -> int:
        """M4 rails over each pair of rows: two shares of PA, all of PB."""
        return self._pair_rails(self.pa_bits)

    @property
    def coarse_stages(self) -> int:
        """Number of coarse walking-1 groups (``wl_words // interleave``)."""
        return self.wl_words // self.interleave

    def x_coarse(self, group: int) -> int:
        """Conflict-free vertical M3 X of ``COARSE<group>`` spanning Pairs 0..3
        (aligned directly on Pair 2's ``B`` stub)."""
        return self.slot_x(self.interleave * group + 4) + self.stubs(0)["B"]

    def lines(self, word: int) -> tuple[str, str]:
        """``(A line, B line)`` that select physical wordline `word`."""
        self.cells.wordline_x(word)  # range check
        if self.sequential:
            return f"FE<{word % self.interleave}>", f"COARSE<{word // self.interleave}>"
        mask = (1 << self.pa_bits) - 1
        return f"PA<{word & mask}>", f"PB<{word >> self.pa_bits}>"

    def rail_groups(self, pair: int) -> tuple[list[str], list[str], list[str]]:
        """``(lower row's A-rails, middle B-rails, upper row's A-rails)`` over `pair`."""
        k = self.interleave
        lower, upper = 2 * pair, 2 * pair + 1
        if self.sequential:
            return ([f"FE<{lower}>"], [], [f"FE<{upper}>"])
        return (
            [f"PA<{i}>" for i in range(lower, 2**self.pa_bits, k)],
            [f"PB<{j}>" for j in range(self.pb_count)],
            [f"PA<{i}>" for i in range(upper, 2**self.pa_bits, k)],
        )

    def rails(self, pair: int) -> list[str]:
        """Rails over `pair`, bottom to top."""
        return [line for group in self.rail_groups(pair) for line in group]

    # ── Cells ─────────────────────────────────────────────────────────────────
    @cached_property
    def cell_fins(self) -> tuple[tuple[int, int], ...]:
        if len(self.rows) != 1:
            raise ValueError("the ROM decoder needs one (n_fins, p_fins) row")
        sizes = tuple(
            size if size is not None else self.rows[0]
            for size in (
                self.nand_fins,
                self.driver_fins,
                self.predecoder_nand_fins,
                self.predecoder_driver_fins,
            )
        )
        for size in sizes:
            if len(size) != 2 or any(
                isinstance(f, bool) or not isinstance(f, int) or f < 1 for f in size
            ):
                raise ValueError(
                    "each ROM cell size must be two positive integer fin counts"
                )
        return sizes

    @property
    def effective_periph_vt(self) -> Literal["rvt", "lvt", "slvt", "sram"]:
        """Threshold flavor of peripheral blocks; array bitcells stay ``array.bitcell.vt``."""
        return self.array.bitcell.vt if self.periph_vt is None else self.periph_vt

    @property
    def effective_sample_fingers(self) -> int:
        """Resolved finger count for the controller's ``SAMPLE`` output driver."""
        if self.banks == 2 or self.mux >= 4 or self.phys_data_bits >= 128:
            return max(self.control_fingers, 8)
        return self.control_fingers

    @cached_property
    def stack(self) -> RowStack:
        sizes = (
            self.cell_fins
            if (self.predecode or self.sequential)
            else self.cell_fins[:2]
        )
        return RowStack(
            rows=(tuple(max(self.rows[0][i], *(s[i] for s in sizes)) for i in (0, 1)),),
            vt=self.effective_periph_vt,
        )

    @property
    def band_height(self) -> tuple[int, int] | None:
        # Preserve the original geometry/names when all roles have one size.
        sizes = (
            self.cell_fins
            if (self.predecode or self.sequential)
            else self.cell_fins[:2]
        )
        if all(size == self.stack.rows[0] for size in sizes):
            return None
        return tuple(b.height for b in self.stack.bands())

    @cached_property
    def nand(self) -> NandSpec:
        return NandSpec(
            rows=(self.cell_fins[0],),
            fingers=self.nand_fingers,
            vt=self.effective_periph_vt,
            band_height=self.band_height,
            rail_sources=self.band_height is not None,
        )

    @cached_property
    def inverter(self) -> InverterSpec:
        return InverterSpec(
            rows=(self.cell_fins[1],),
            fingers=self.driver_fingers,
            vt=self.effective_periph_vt,
            band_height=self.band_height,
            rail_sources=self.band_height is not None,
            output_tie_offset=-54 if self.driver_fingers > 2 else 0,
        )

    @cached_property
    def word_slot(self) -> _SlotSpec:
        return _SlotSpec(self.nand, self.inverter, self.stack, self.interleave)

    @cached_property
    def pre_slot(self) -> _SlotSpec:
        return _SlotSpec(
            NandSpec(
                rows=(self.cell_fins[2],),
                fingers=self.predecoder_nand_fingers,
                vt=self.effective_periph_vt,
                band_height=self.band_height,
                rail_sources=self.band_height is not None,
            ),
            InverterSpec(
                rows=(self.cell_fins[3],),
                fingers=self.predecoder_driver_fingers,
                vt=self.effective_periph_vt,
                band_height=self.band_height,
                rail_sources=self.band_height is not None,
                output_tie_offset=-54 if self.predecoder_driver_fingers > 2 else 0,
            ),
            self.stack,
            self.interleave,
        )

    @cached_property
    def row_height(self) -> int:
        return self.nand.height

    @cached_property
    def slot_width(self) -> int:
        width = self.interleave * self.array.bitcell.word_pitch
        if width % GATE_PITCH:
            raise ValueError(f"a {width} nm slot is off the {GATE_PITCH} nm gate grid")
        return int(width)

    @property
    def filler_cpp(self) -> int:
        return (self.slot_width - self.nand.width - self.inverter.width) // GATE_PITCH

    @cached_property
    def pairs(self) -> int:
        return self.interleave // 2

    @cached_property
    def _min_pair_height(self) -> int:
        """Two rows and `PAIR_GAP`, or enough tracks for the fixed PA rails."""
        pa_per_pair = 2 * (2 ** (self.pa_bits - self.row_bits))
        rails = M4_PITCH * (pa_per_pair + 1) + 2 * RAIL_MARGIN
        rows = 2 * self.row_height + PAIR_GAP
        return max(rows, -(-rails // FIN_PITCH) * FIN_PITCH)

    @cached_property
    def _max_pair_clique(self) -> int:
        """Lower bound on simultaneous horizontal tracks needed in any pair."""
        best = 0
        for spans in self._routing_spans:
            events: list[tuple[int, int]] = []
            for x0, x1 in spans.values():
                events.append((x0, 1))
                events.append((x1 + SEGMENT_GRID, -1))
            cur = 0
            for _, d in sorted(events):
                cur += d
                best = max(best, cur)
        return best

    @cached_property
    def _routing_plan(
        self,
    ) -> tuple[
        int,
        dict[tuple[int, str], tuple[int, int, int]],
        dict[tuple[int, str], Literal["M4", "M6"]],
        dict[tuple[int, str], list[tuple[int, int, int, int, int, int, int]]],
    ]:
        """Minimal pair height and its complete M4+M6 routing plan."""
        # Adjacent fixed PA lines stay adjacent at every height.
        for pair, spans in enumerate(self._routing_spans):
            lower, _, upper = self.rail_groups(pair)
            for group in (lower, upper):
                for a, b in pairwise(group):
                    x0, x1 = spans[a]
                    y0, y1 = spans[b]
                    if x0 == y1 or x1 == y0:
                        raise ValueError(
                            f"fixed M4 rails {a} and {b} have conflicting tips in pair {pair}"
                        )
        # Start from the smallest height whose M4+M6 track count can hold the clique.
        clique = self._max_pair_clique
        start = self._min_pair_height
        while True:
            if all(
                len(self._tracks(p, start)) + len(self._m6_tracks(p, start)) >= clique
                for p in range(self.pairs)
            ):
                break
            start += FIN_PITCH
        extra = (2 * max(map(len, self._routing_spans), default=0) + 4) * M4_PITCH
        steps = -(-extra // FIN_PITCH)
        for step in range(steps + 1):
            height = start + step * FIN_PITCH
            segments = self._pack(height)
            if segments is not None:
                last = self.__dict__.get("_last_pack")
                if last is not None and last[0] == height and last[1] is not None:
                    return height, *last[1]
                return height, segments, {k: "M4" for k in segments}, {}
        raise ValueError(
            "ROM M4/M6 segments do not fit within the row-pair routing bound"
        )

    @cached_property
    def pair_height(self) -> int:
        """`_min_pair_height`, grown a fin pitch at a time until every pair's
        M4/M6 segments find tracks, or a bounded routing attempt is rejected."""
        return self._routing_plan[0]

    @cached_property
    def y0(self) -> int:
        """Bottom edge of the decoder, in array coordinates."""
        return self.cells.height + self.effective_gap

    @cached_property
    def height(self) -> int:
        return self.pairs * self.pair_height

    def row_of(self, word: int) -> int:
        return word % self.interleave

    def row_y(self, row: int) -> int:
        """Bottom Y of `row`; odd rows are flipped, so their VSS rail is on top."""
        return self.y0 + (row // 2) * self.pair_height + (row % 2) * self.row_height

    def rail_y(self, pair: int, line: str) -> int:
        """Centre Y of `line`'s horizontal segment over `pair` (M4 or M6 lattice)."""
        return self.segments[pair, line][0]

    @cached_property
    def segments(self) -> dict[tuple[int, str], tuple[int, int, int]]:
        """``(y, x0, x1)`` of each line's horizontal segment (M4 or M6) over each pair."""
        return self._routing_plan[1]

    @cached_property
    def segment_layers(self) -> dict[tuple[int, str], Literal["M4", "M6"]]:
        """Horizontal layer (``"M4"`` or ``"M6"``) carrying each ``(pair, line)``."""
        return self._routing_plan[2]

    @cached_property
    def m6_drops(
        self,
    ) -> dict[tuple[int, str], list[tuple[int, int, int, int, int, int, int]]]:
        """For each M6 segment, ``(x_m3, y_m4, pad_x0, pad_x1, x_m5, m5_y0, m5_y1)``
        via-stack drops from M3 up to M6."""
        return self._routing_plan[3]

    @cached_property
    def _drop_y4(self) -> dict[tuple[int, str, int], int]:
        """Lookup ``(pair, line, x_m3) -> y_m4`` for M6-routed lines."""
        return {
            (pair, line, x_m3): y4
            for (pair, line), drops in self.m6_drops.items()
            for x_m3, y4, *_ in drops
        }

    def pin_v3_y(self, pair: int, line: str, x_m3: int) -> int:
        """Y of the V3 connecting an M3 stub/join at `x_m3` to `line` in `pair`."""
        if self.segment_layers[pair, line] == "M6":
            return self._drop_y4[pair, line, x_m3]
        return self.segments[pair, line][0]

    def _tracks(self, pair: int, height: int) -> list[int]:
        """Y of every M4 track over `pair`, `RAIL_MARGIN` inside it."""
        y_lo = self.y0 + pair * height + RAIL_MARGIN
        y_hi = self.y0 + (pair + 1) * height - RAIL_MARGIN
        first = y_lo + (M4_TRACK_OFFSET - y_lo) % M4_PITCH
        return list(range(first, y_hi + 1, M4_PITCH))

    def _m6_tracks(self, pair: int, height: int) -> list[int]:
        """Y of every M6 track over `pair`, on the absolute 64 nm M6 lattice."""
        y_lo = self.y0 + pair * height + _HALF_M6
        y_hi = self.y0 + (pair + 1) * height - _HALF_M6
        first = y_lo + (M6_TRACK_OFFSET - y_lo) % M6_PITCH
        return list(range(first, y_hi + 1, M6_PITCH))

    def _wordline_track(self, pair: int, line: str, tracks: int) -> int | None:
        """The fixed M4 track index of a PA rail (lower PA at bottom, upper PA at top)."""
        lower, _, upper = self.rail_groups(pair)
        if line in lower:
            return lower.index(line)
        if line in upper:
            return tracks - len(upper) + upper.index(line)
        return None

    @cached_property
    def _routing_spans(self) -> tuple[dict[str, tuple[int, int]], ...]:
        """Horizontal spans are independent of the row-pair height being tried."""
        return tuple(
            {line: _span(xs) for line, xs in self.pins(pair).items()}
            for pair in range(self.pairs)
        )

    @cached_property
    def _pair_pins(self) -> tuple[dict[str, list[int]], ...]:
        return tuple(self.pins(pair) for pair in range(self.pairs))

    def _pack(self, height: int) -> dict[tuple[int, str], tuple[int, int, int]] | None:
        """Tracks for every segment at `height`, or None if a pair runs out."""
        packed = self._pack_full(height)
        self.__dict__["_last_pack"] = (height, packed)
        return None if packed is None else packed[0]

    def _pack_m4_only(
        self, height: int
    ) -> (
        tuple[
            dict[tuple[int, str], tuple[int, int, int]],
            dict[tuple[int, str], Literal["M4", "M6"]],
            dict[tuple[int, str], list[tuple[int, int, int, int, int, int, int]]],
        ]
        | None
    ):
        """Try packing every segment onto M4 alone (with L/R PB track sharing)."""
        plan: dict[tuple[int, str], tuple[int, int, int]] = {}
        layers: dict[tuple[int, str], Literal["M4", "M6"]] = {}
        for pair in range(self.pairs):
            ys = self._tracks(pair, height)
            lower, _, upper = self.rail_groups(pair)
            if len(ys) < len(lower) + len(upper):
                return None
            taken: list[list[tuple[int, int]]] = [[] for _ in ys]
            spans = self._routing_spans[pair]
            fixed = {line: self._wordline_track(pair, line, len(ys)) for line in spans}
            order = sorted(
                spans,
                key=lambda line: (
                    fixed[line] is None,
                    not line.startswith("PB<"),
                    spans[line],
                ),
            )
            for line in order:
                x0, x1 = spans[line]
                choices = [fixed[line]] if fixed[line] is not None else range(len(ys))
                track = next((t for t in choices if _fits(taken, t, x0, x1)), None)
                if track is None:
                    return None
                taken[track].append((x0, x1))
                plan[pair, line] = (ys[track], x0, x1)
                layers[pair, line] = "M4"
        return plan, layers, {}

    def _pack_m4_m6(
        self, height: int, m4_reserve: int
    ) -> tuple[
        bool,
        tuple[
            dict[tuple[int, str], tuple[int, int, int]],
            dict[tuple[int, str], Literal["M4", "M6"]],
            dict[tuple[int, str], list[tuple[int, int, int, int, int, int, int]]],
        ]
        | None,
    ]:
        """Pack PA on M4 and split PB + predecoder internal nets across M4 and M6.

        Returns ``(tracks_fit, plan_or_none)`` so callers only retry with larger
        `m4_reserve` when track placement succeeded and via drops were blocked.
        """
        m4_taken: dict[int, list[Any]] = defaultdict(list)
        m6_taken: dict[int, list[Any]] = defaultdict(list)
        m5_taken: dict[int, list[Any]] = defaultdict(list)
        v4_pts: dict[int, list[int]] = defaultdict(list)
        v5_pts: dict[int, list[int]] = defaultdict(list)
        m4_ys_all = [self._tracks(p, height) for p in range(self.pairs)]
        m6_ys_all = [self._m6_tracks(p, height) for p in range(self.pairs)]
        plan_mut: dict[tuple[int, str], tuple[int, Any]] = {}
        layers: dict[tuple[int, str], Literal["M4", "M6"]] = {}
        drops: dict[
            tuple[int, str], list[tuple[int, int, int, int, int, int, int]]
        ] = {}

        # 1. Fixed PA rails on M4 (lower at bottom, upper at top of each pair).
        for pair in range(self.pairs):
            ys4 = m4_ys_all[pair]
            lower, _, upper = self.rail_groups(pair)
            if len(lower) + len(upper) > len(ys4):
                return False, None
            spans = self._routing_spans[pair]
            for idx, line in enumerate(lower):
                if line not in spans:
                    continue
                y = ys4[idx]
                x0, x1 = spans[line]
                if not _fits_track(m4_taken, y, M4_PITCH, x0, x1):
                    return False, None
                m4_taken[y].append((x0, x1))
                plan_mut[pair, line] = (y, (x0, x1))
                layers[pair, line] = "M4"
            for idx, line in enumerate(upper):
                if line not in spans:
                    continue
                y = ys4[len(ys4) - len(upper) + idx]
                x0, x1 = spans[line]
                if not _fits_track(m4_taken, y, M4_PITCH, x0, x1):
                    return False, None
                m4_taken[y].append((x0, x1))
                plan_mut[pair, line] = (y, (x0, x1))
                layers[pair, line] = "M4"

        # 2. Pack PB (L/R track-shared, M6-first) and internal nets across M4 & M6.
        for pair in range(self.pairs):
            ys4 = m4_ys_all[pair]
            ys6 = m6_ys_all[pair]
            lower, _, upper = self.rail_groups(pair)
            mid4 = ys4[len(lower) : len(ys4) - len(upper)]
            if m4_reserve and len(mid4) > m4_reserve:
                step = len(mid4) / m4_reserve
                reserved = {int((i + 0.5) * step) for i in range(m4_reserve)}
                long4 = [y for i, y in enumerate(mid4) if i not in reserved]
            else:
                long4 = list(mid4) if m4_reserve == 0 else []

            spans = self._routing_spans[pair]
            remaining = [
                line
                for line in sorted(
                    spans, key=lambda name: (not name.startswith("PB<"), spans[name])
                )
                if (pair, line) not in plan_mut
            ]

            def place_line(
                line: str,
                order: tuple[Literal["M4", "M6"], ...],
                pair: int = pair,
                spans: dict[str, tuple[int, int]] = spans,
                ys6: list[int] = ys6,
                long4: list[int] = long4,
            ) -> bool:
                x0, x1 = spans[line]
                for layer in order:
                    if layer == "M6":
                        for y6 in ys6:
                            if _fits_track(m6_taken, y6, M6_PITCH, x0, x1):
                                seg = [x0, x1]
                                m6_taken[y6].append(seg)
                                plan_mut[pair, line] = (y6, seg)
                                layers[pair, line] = "M6"
                                return True
                    else:
                        for y4 in long4:
                            if _fits_track(m4_taken, y4, M4_PITCH, x0, x1):
                                m4_taken[y4].append((x0, x1))
                                plan_mut[pair, line] = (y4, (x0, x1))
                                layers[pair, line] = "M4"
                                return True
                return False

            for line in remaining:
                if line.startswith("PB<"):
                    order: tuple[Literal["M4", "M6"], ...] = ("M6", "M4")
                else:
                    n_pins = len(set(self._pair_pins[pair][line]))
                    order = ("M4", "M6") if n_pins >= 4 else ("M6", "M4")
                if not place_line(line, order):
                    return False, None

        # 3. Route M3 -> V3 -> M4 pad -> V4 -> M5 -> V5 -> M6 via drops.
        # Reserve vertical M5 bridge tracks crossing the central decoder in
        # dual-bank mode so M6 via drops stay clear of them.
        if self.bridge_nets:
            y_res_lo = self.y0 - 200
            y_res_hi = self.y0 + self.pairs * height + 200
            for tracks in self.bridge_m5_tracks.values():
                for x_br in tracks:
                    m5_taken[x_br].append((y_res_lo, y_res_hi))
        # Keep M5/M6 inside slots_span so outer supply straps remain clear.
        x_min, x_max = self.slots_span
        for (pair, line), layer in layers.items():
            if layer != "M6":
                continue
            y6, seg = plan_mut[pair, line]
            ys4 = m4_ys_all[pair]
            cand_y4 = sorted(ys4, key=lambda y: abs(y - y6))
            xs = sorted(set(self._pair_pins[pair][line]))
            line_drops: list[tuple[int, int, int, int, int, int, int]] = []
            for x_m3 in xs:
                m0 = round((x_m3 - M5_TRACK_OFFSET) / M5_PITCH)
                found = None
                for dm in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
                    x_m5 = M5_TRACK_OFFSET + (m0 + dm) * M5_PITCH
                    if x_m5 - _HALF_M5 < x_min or x_m5 + _HALF_M5 > x_max:
                        continue
                    new_x0 = min(
                        seg[0], (x_m5 - V5_M6_CAP) // SEGMENT_GRID * SEGMENT_GRID
                    )
                    new_x1 = max(
                        seg[1], -(-(x_m5 + V5_M6_CAP) // SEGMENT_GRID) * SEGMENT_GRID
                    )
                    if (new_x0, new_x1) != (seg[0], seg[1]) and not _fits_track(
                        m6_taken, y6, M6_PITCH, new_x0, new_x1, ignore=seg
                    ):
                        continue
                    if not _via_clear(v5_pts, x_m5, y6, M5_WIDTH, M6_WIDTH, V5_SPACE):
                        continue
                    pad_x0 = (
                        min(x_m3 - SEGMENT_END, x_m5 - V4_M4_CAP)
                        // SEGMENT_GRID
                        * SEGMENT_GRID
                    )
                    pad_x1 = (
                        -(-(max(x_m3 + SEGMENT_END, x_m5 + V4_M4_CAP)) // SEGMENT_GRID)
                        * SEGMENT_GRID
                    )
                    for y4 in cand_y4:
                        if not _via_clear(
                            v4_pts, x_m5, y4, M5_WIDTH, M4_WIDTH, V4_SPACE
                        ):
                            continue
                        m5_y0 = (
                            min(y4 - V4_M5_CAP, y6 - V5_M5_CAP)
                            // SEGMENT_GRID
                            * SEGMENT_GRID
                        )
                        m5_y1 = (
                            -(-(max(y4 + V4_M5_CAP, y6 + V5_M5_CAP)) // SEGMENT_GRID)
                            * SEGMENT_GRID
                        )
                        if not _fits_track(m5_taken, x_m5, M5_PITCH, m5_y0, m5_y1):
                            continue
                        if not _fits_track(m4_taken, y4, M4_PITCH, pad_x0, pad_x1):
                            continue
                        found = (
                            x_m3,
                            y4,
                            pad_x0,
                            pad_x1,
                            x_m5,
                            m5_y0,
                            m5_y1,
                            new_x0,
                            new_x1,
                        )
                        break
                    if found is not None:
                        break
                if found is None:
                    return True, None
                _, y4, pad_x0, pad_x1, x_m5, m5_y0, m5_y1, new_x0, new_x1 = found
                seg[0], seg[1] = new_x0, new_x1
                m4_taken[y4].append((pad_x0, pad_x1))
                m5_taken[x_m5].append((m5_y0, m5_y1))
                v4_pts[x_m5].append(y4)
                v5_pts[x_m5].append(y6)
                line_drops.append(found[:7])
            drops[pair, line] = line_drops

        plan = {
            key: (y, int(span[0]), int(span[1])) for key, (y, span) in plan_mut.items()
        }
        return True, (plan, layers, drops)

    def _pack_full(
        self, height: int
    ) -> (
        tuple[
            dict[tuple[int, str], tuple[int, int, int]],
            dict[tuple[int, str], Literal["M4", "M6"]],
            dict[tuple[int, str], list[tuple[int, int, int, int, int, int, int]]],
        ]
        | None
    ):
        """Try M4-only first (zero M5/M6 vias when M4 suffices), else split M4+M6."""
        if all(
            len(self._tracks(p, height)) >= self._max_pair_clique
            for p in range(self.pairs)
        ):
            m4_only = self._pack_m4_only(height)
            if m4_only is not None:
                return m4_only
        for m4_reserve in (0, 2, 3, 4):
            tracks_fit, split = self._pack_m4_m6(height, m4_reserve)
            if split is not None:
                return split
            if not tracks_fit:
                break
        return None

    def pins(self, pair: int) -> dict[str, list[int]]:
        """X of every V3 over `pair`, by line: stubs and join columns."""
        pins: dict[str, list[int]] = {}
        for row in (2 * pair, 2 * pair + 1):
            for w in range(row, self.wl_words, self.interleave):
                stubs = self.stubs(w % 2)
                for pin, line in zip(("A", "B"), self.lines(w)):
                    if self.sequential and pin == "B" and pair == 2:
                        # Pair 2's B stub IS x_coarse(g): no horizontal M4 segment.
                        continue
                    pins.setdefault(line, []).append(self.slot_x(w) + stubs[pin])
        if self.sequential and pair != 2:
            for g in range(self.coarse_stages):
                pins.setdefault(f"COARSE<{g}>", []).append(self.x_coarse(g))
        for placed in self.predecoder:
            if placed.pair == pair:
                x = self.pre_x(placed.column)
                for pin, line in self.pre_pins(placed.gate):
                    pins.setdefault(line, []).append(
                        x + self.pre_tracks[placed.row][pin]
                    )
        for line, x in self.joins.items():
            if pair in self.presence[line]:
                pins.setdefault(line, []).append(x)
        return pins

    # ── Predecoders ───────────────────────────────────────────────────────────
    @cached_property
    def predecoder(self) -> list[Placement]:
        """Each predecoder gate's pair, row and column; empty without them."""
        if self.sequential:
            return [
                Placement(
                    Gate(f"FE<{r}>", ("EVAL", f"FINE<{r}>")),
                    pair=r // 2,
                    row=r % 2,
                    column=0,
                )
                for r in range(self.interleave)
            ]
        if not self.predecode:
            return []
        if self.predecoder_placement is not None:
            return list(self.predecoder_placement)
        gates = network(
            self.wl_address_bits,
            self.pa_bits,
            self.row_bits,
            self.enable_line,
            address=self.address_line,
            pb_count=self.pb_count,
            address_offset=self.wl_bit_offset,
        )
        return place_gates(gates, self.interleave)

    @property
    def address_line(self) -> str:
        """The decoder's address lines: ``A`` from the pins, ``AL`` from the latches."""
        return "AL" if self.latch else "A"

    @property
    def enable_line(self) -> str | None:
        """The wordline enable's line, ``EVAL``, or None without one."""
        return "EVAL" if self.enable else None

    @cached_property
    def pre_columns(self) -> int:
        return max((p.column + 1 for p in self.predecoder), default=0)

    @staticmethod
    def pre_pins(gate: Gate) -> list[tuple[str, str]]:
        """``(pin, line)`` of a predecoder gate's stubs: inputs, then ``Y``."""
        names = ("A", "B") if gate.kind == "and" else ("I",)
        return [*zip(names, gate.ins), ("Y", gate.out)]

    @cached_property
    def pre_tracks(self) -> tuple[dict[str, int], dict[str, int]]:
        return self.pre_slot.pre_tracks

    @cached_property
    def pre_slot_width(self) -> int:
        return self.pre_slot.pre_slot_width

    @cached_property
    def presence(self) -> dict[str, set[int]]:
        """The pairs each line has a V3 in: its gate's and its consumers'."""
        presence: dict[str, set[int]] = {}
        for w in range(self.wl_words):
            for line in self.lines(w):
                if self.sequential and line.startswith("COARSE<"):
                    continue
                presence.setdefault(line, set()).add(self.row_of(w) // 2)
        for placed in self.predecoder:
            for _, line in self.pre_pins(placed.gate):
                presence.setdefault(line, set()).add(placed.pair)
        return presence

    @cached_property
    def _join_groups_split(
        self,
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
        """Ordered join columns: ``(left_pb, left_int, right_int, right_pb)``.

        Keeping outer PB joins (whose wires extend away from the lane into the
        arrays) separated from inner predecoder joins (whose wires enter from
        the predecoder columns) prevents internal nets and PB rails from
        overlapping at the join boundary, cutting peak horizontal track demand.
        """
        left_only: set[str] = set()
        right_only: set[str] = set()
        if self.lane:
            n, words = self.half.words, self.wl_words
            right_w = {line for w in range(n, words) for line in self.lines(w)}
            left_w = {line for w in range(n) for line in self.lines(w)}
            left_only = left_w - right_w
            right_only = right_w - left_w

        # Predecoder column span of each net (independent of pre_x / right_x).
        pre_cols_of: dict[str, list[int]] = defaultdict(list)
        for placed in self.predecoder:
            for _, line in self.pre_pins(placed.gate):
                pre_cols_of[line].append(placed.column)
        mid_col = (self.pre_columns - 1) / 2.0

        buckets: tuple[list[tuple[int, int, str]], ...] = ([], [], [], [])
        latched = set(self.channel_lines)
        for line, pairs in self.presence.items():
            if line in latched:
                lo, hi = 0, max(pairs)
                if self.lane and self.pre_columns > 1:
                    cols = pre_cols_of.get(line)
                    if cols and (min(cols) + max(cols)) / 2.0 < mid_col:
                        buckets[1].append((lo, hi, line))
                    else:
                        buckets[2].append((lo, hi, line))
                else:
                    buckets[2].append((lo, hi, line))
            elif len(pairs) > 1:
                lo, hi = min(pairs), max(pairs)
                if not self.lane:
                    buckets[3 if line.startswith("PB<") else 2].append((lo, hi, line))
                elif line in left_only:
                    buckets[0].append((lo, hi, line))
                elif line in right_only:
                    buckets[3].append((lo, hi, line))
                else:
                    cols = pre_cols_of.get(line)
                    if (
                        self.pre_columns > 1
                        and cols
                        and (min(cols) + max(cols)) / 2.0 < mid_col
                    ):
                        buckets[1].append((lo, hi, line))
                    else:
                        buckets[2].append((lo, hi, line))

        packed: list[dict[str, int]] = []
        for group in buckets:
            columns: list[int] = []
            column_of: dict[str, int] = {}
            for lo, hi, line in sorted(group):
                c = next((c for c, top in enumerate(columns) if top < lo), len(columns))
                if c == len(columns):
                    columns.append(hi)
                columns[c] = hi
                column_of[line] = c
            packed.append(column_of)
        return packed[0], packed[1], packed[2], packed[3]

    @cached_property
    def _join_groups(self) -> tuple[dict[str, int], dict[str, int]]:
        """Combined left and right join column indices (compatibility view)."""
        lpb, lint, rint, rpb = self._join_groups_split
        n_lpb = max(lpb.values(), default=-1) + 1
        n_rint = max(rint.values(), default=-1) + 1
        left = {**lpb, **{line: n_lpb + c for line, c in lint.items()}}
        right = {**rint, **{line: n_rint + c for line, c in rpb.items()}}
        return left, right

    @cached_property
    def _left_join_end_x(self) -> int:
        """Rightmost X used by the left join groups (empty -> side_span(0)[1])."""
        lpb, lint, _, _ = self._join_groups_split
        n_lpb = max(lpb.values(), default=-1) + 1
        n_lint = max(lint.values(), default=-1) + 1
        if not (n_lpb or n_lint):
            return self.side_span(0)[1]
        x = self._left_join_x
        if n_lpb:
            x += (n_lpb - 1) * TRACK_PITCH
            if n_lint:
                x += JOIN_GROUP_GAP + (n_lint - 1) * TRACK_PITCH
        else:
            x += (n_lint - 1) * TRACK_PITCH
        return x

    @cached_property
    def joins(self) -> dict[str, int]:
        """X of the M3 column joining each line that is in more than one pair."""
        lpb, lint, rint, rpb = self._join_groups_split
        if not self.lane:
            n_rint = max(rint.values(), default=-1) + 1
            n_rpb = max(rpb.values(), default=-1) + 1
            last = self.slots_span[0] - JOIN_MARGIN
            out: dict[str, int] = {}
            for line, c in rpb.items():
                out[line] = last - (n_rpb - 1 - c) * TRACK_PITCH
            if n_rint:
                end_int = (
                    last - (n_rpb - 1) * TRACK_PITCH - JOIN_GROUP_GAP if n_rpb else last
                )
                for line, c in rint.items():
                    out[line] = end_int - (n_rint - 1 - c) * TRACK_PITCH
            return out
        out = {}
        n_lint = max(lint.values(), default=-1) + 1
        n_rint = max(rint.values(), default=-1) + 1
        for line, c in lpb.items():
            out[line] = self._left_join_x + c * TRACK_PITCH
        if n_lint:
            # Place left internal joins immediately left of pre_x(0).
            rightmost_lint = self.pre_x(0) - TRACK_PITCH
            for line, c in lint.items():
                out[line] = rightmost_lint - (n_lint - 1 - c) * TRACK_PITCH
        first_r = self.pre_x(self.pre_columns) + TRACK_PITCH
        for line, c in rint.items():
            out[line] = first_r + c * TRACK_PITCH
        if rpb:
            first_rpb = (
                first_r + (n_rint - 1) * TRACK_PITCH + JOIN_GROUP_GAP
                if n_rint
                else first_r
            )
            for line, c in rpb.items():
                out[line] = first_rpb + c * TRACK_PITCH
        return out

    @cached_property
    def _left_join_x(self) -> int:
        """X of the lane's first left join column, `JOIN_MARGIN` past the left
        half's slots."""
        return self.side_span(0)[1] + JOIN_MARGIN

    @cached_property
    def join_x0(self) -> int:
        """Left edge of the filler the join columns stand on, on the gate grid."""
        lo = self.slots_span[0]
        first = min(self.joins.values(), default=lo)
        return min(
            lo - END_CPP * GATE_PITCH, (first - TRACK_PITCH) // GATE_PITCH * GATE_PITCH
        )

    @cached_property
    def _pre_x0_base(self) -> int:
        """Left edge of predecoder column 0 before checking `left_lane_tap_x`."""
        lo = self.side_span(0)[1] + END_CPP * GATE_PITCH
        lpb, lint, _, _ = self._join_groups_split
        if lpb or lint:
            last = self._left_join_end_x
            lo = max(lo, -(-(last + TRACK_PITCH) // GATE_PITCH) * GATE_PITCH)
        return lo

    @cached_property
    def left_lane_tap_x(self) -> int | None:
        """Optional well tap on the left side of the predecoder when the span
        from the left end tap to the right lane tap exceeds `2 * WELL_TAP_REACH`."""
        if not self.lane:
            return None
        left_end = self._left_slot_span[0] - 2 * END_CPP * GATE_PITCH
        right_tap = (
            self._pre_x0_base
            + self.pre_columns * self.pre_slot_width
            + END_CPP * GATE_PITCH
        )
        if right_tap - left_end <= 2 * WELL_TAP_REACH:
            return None
        return self.side_span(0)[1] + END_CPP * GATE_PITCH

    def pre_x(self, column: int) -> int:
        """Left edge of predecoder column `column`.

        With the lane the columns start on the gate grid past the left joins
        and at least `END_CPP` past the left half's slots (and any left lane tap).
        """
        if not self.lane:
            return self.join_x0 - (self.pre_columns - column) * self.pre_slot_width
        lo = self._pre_x0_base
        if self.left_lane_tap_x is not None:
            lo = max(lo, self.left_lane_tap_x + 2 * END_CPP * GATE_PITCH)
        return lo + column * self.pre_slot_width

    # ── Halves and the lane ───────────────────────────────────────────────────
    @property
    def evaluation_keeper(self) -> bool:
        """The deeper mux-two path needs the full weak-cell discharge current."""
        return self.bitline_isolation and self.mux == 1

    @cached_property
    def half(self) -> RomArraySpec:
        """The array on each side of the lane, or without it the whole array."""
        if not self.lane:
            return self.cells
        return replace(self.cells, words=self.cells.words // 2)

    @cached_property
    def cells(self) -> RomArraySpec:
        """The bottom physical array as drawn: ``(wl_words, bot_phys_data_bits [+ 1])``.

        Its strap rows are as close as `array` says or closer: the lane's rows
        are taller than a few bits, and a narrow array whose lane has too few
        tracks gets the height for another row from more straps.
        """
        phys_bits = self.bot_phys_data_bits + (1 if self.control else 0)
        cells = (
            replace(self.array, words=self.wl_words, bits=phys_bits)
            if self.control or self.mux > 1 or self.banks == 2
            else self.array
        )
        if self.bitline_isolation:
            cells = GuardedRomArray.from_array(cells, replica_first=True)
        if not self.lane or not self.sense:
            return cells
        every = cells.strap_every
        while every >= 1:
            try:
                candidate = replace(cells, strap_every=every)
                half = replace(candidate, words=candidate.words // 2)
                self._lane_of(half).plan  # noqa: B018
            except ValueError:
                every //= 2
            else:
                return candidate
        return cells

    @cached_property
    def top_cells(self) -> RomArraySpec:
        """The top physical array for ``banks == 2``: ``(wl_words, top_phys_data_bits)``."""
        if self.banks != 2:
            raise ValueError("only a dual-bank ROM (banks=2) has a top array")
        cells = replace(self.array, words=self.wl_words, bits=self.top_phys_data_bits)
        if self.bitline_isolation:
            cells = GuardedRomArray.from_array(cells, replica_first=False)
        if not self.sense:
            return cells
        every = cells.strap_every
        while every >= 1:
            try:
                candidate = replace(cells, strap_every=every)
                half = replace(candidate, words=candidate.words // 2)
                self._top_lane_of(half, None, y_origin=2 * FIN_PITCH, array_y=0).plan  # noqa: B018
            except ValueError:
                every //= 2
            else:
                return candidate
        return cells

    @cached_property
    def top_half(self) -> RomArraySpec:
        """The top bank's half array on each side of the lane (``banks == 2``)."""
        return replace(self.top_cells, words=self.top_cells.words // 2)

    @property
    def replica_bit(self) -> int:
        """The physical bit row reserved for the bottom bank's replica."""
        if not self.control:
            raise ValueError("this ROM has no replica bit (control=False)")
        return self.sense_lane.replica_bit

    @cached_property
    def half_xs(self) -> tuple[int, ...]:
        """X of each half array's origin, left to right."""
        return (0, self.right_x) if self.lane else (0,)

    @cached_property
    def _lane_end(self) -> int:
        """X the lane's predecoders and right join columns need, tap aside."""
        end = self.pre_x(self.pre_columns) + END_CPP * GATE_PITCH
        _, _, rint, rpb = self._join_groups_split
        n_rint = max(rint.values(), default=-1) + 1
        n_rpb = max(rpb.values(), default=-1) + 1
        if n_rint or n_rpb:
            first = self.pre_x(self.pre_columns) + TRACK_PITCH
            if n_rpb:
                last_r = (
                    first
                    + ((n_rint - 1) * TRACK_PITCH + JOIN_GROUP_GAP if n_rint else 0)
                    + (n_rpb - 1) * TRACK_PITCH
                )
            else:
                last_r = first + (n_rint - 1) * TRACK_PITCH
            end = max(end, last_r + JOIN_MARGIN)
        return end

    @property
    def _inset_choice(self) -> int | Literal["auto"]:
        """``control_inset_cpp`` with its default read: ``"auto"`` for a
        sequential macro, ``0`` (beside the decoder) otherwise. It is read here
        rather than stored, so a spec rebuilt with ``replace`` follows its own
        ``sequential``."""
        if self.control_inset_cpp is None:
            return "auto" if self.sequential else 0
        return self.control_inset_cpp

    @cached_property
    def inset_cpp(self) -> int | None:
        """Selected controller offset in gate pitches, or None for side-by-side."""
        if self._inset_choice == "auto":
            from .rom_search import _choose_control_inset

            return _choose_control_inset(self)
        return self._inset_choice or None

    def _right_x_past(self, end: int) -> int:
        """The first whole tile's x whose slots clear `end` and the lane's rows.

        A whole tile keeps the right half's slots the left half's, shifted.
        """
        tile = self.half.bitcell.width
        if self.inset_cpp is not None:
            # Two CPP for a new right-hand decoder tap and two for filler.
            end = max(end, self.control_window[1] + 2 * END_CPP * GATE_PITCH)
        right = -(-(end - self.side_span(0)[0]) // tile) * tile
        if self.sense:
            right = max(right, self._lane().min_right_x)
            if self.banks == 2:
                # Extra lift-column margin absorbs any 1-column lift variance
                # across absolute M4/M6 track phases at `top_lane_y`.
                top_min = self._top_min_lane
                margin = 6 * GATE_PITCH if top_min.m6_lifts else 2 * GATE_PITCH
                top_need = top_min.min_right_x + margin
                right = max(right, -(-top_need // tile) * tile)
        if self.latch or self.sequential:
            # The right half's wordlines climb through the gap the latches/shift rings sit in.
            end = self.latch_ends[1] + GATE_PITCH
            right = max(right, -(-end // tile) * tile)
        return right

    @cached_property
    def lane_tap_x(self) -> int | None:
        """X of the well tap in the lane, or ``None`` if the row ends reach it all.

        A row's N-well has its taps at the row's two ends, which hold a PMOS to
        30 um (ACTIVE.LUP.1).  A row too long for that gets a tap just past the
        predecoders, on the filler every row has there.
        """
        if not self.lane:
            return None
        lo, hi = self._left_slot_span
        right = self._right_x_past(self._lane_end)
        span = right + hi - lo + 2 * END_CPP * GATE_PITCH
        if span <= 2 * WELL_TAP_REACH:
            return None
        tap = self.pre_x(self.pre_columns) + END_CPP * GATE_PITCH
        if self.sequential and self.filler_cpp < IN_SLOT_TAP_MIN_FILLER_CPP:
            # Four-finger word drivers leave too little filler for a tap inside
            # a slot. A wide shift/controller lane can then put the right end
            # out of reach. Slide the lane tap along its existing filler.
            pitch = GATE_PITCH
            nearest = -(-(right + hi - 2 * WELL_TAP_REACH) // pitch) * pitch
            tap = max(tap, nearest)
        return tap

    @cached_property
    def right_x(self) -> int:
        """X of the right half: the first whole tile whose slots clear the lane."""
        if not self.lane:
            raise ValueError("only a ROM with the lane has a right half")
        end = self._lane_end
        if self.lane_tap_x is not None:
            # The tap and the filler after it, before the right half's slots.
            end = max(end, self.lane_tap_x + 2 * END_CPP * GATE_PITCH)
        right = self._right_x_past(end)
        if self.banks == 2 and self.sense:
            for _ in range(2):
                snap = set(self.__dict__)
                self.__dict__["right_x"] = right
                top_need = self._top_lane_of(
                    self.top_half,
                    None,
                    y_origin=self.top_array_y + 2 * FIN_PITCH,
                    array_y=self.top_array_y,
                ).min_right_x
                if top_need <= right:
                    break
                for k in set(self.__dict__) - snap:
                    del self.__dict__[k]
                right = top_need
        return right

    @cached_property
    def _base_well_taps(self) -> tuple[int, ...]:
        """End and lane well taps shared by every row, left to right."""
        left = self.rows_span[0] + END_CPP * GATE_PITCH
        taps = [left]
        if self.left_lane_tap_x is not None:
            taps.append(self.left_lane_tap_x)
        if self.lane_tap_x is not None:
            taps.append(self.lane_tap_x)
        taps.append(self.slots_span[1])
        return tuple(taps)

    @cached_property
    def slot_tap_words(self) -> frozenset[int]:
        """Word indices whose wordline slot embeds a periodic 2-CPP N-well tap
        inside its filler (zero added width) whenever a tap-to-tap span exceeds
        `2 * WELL_TAP_REACH` and `filler_cpp >= IN_SLOT_TAP_MIN_FILLER_CPP`."""
        if self.filler_cpp < IN_SLOT_TAP_MIN_FILLER_CPP:
            return frozenset()
        tapped: set[int] = set()
        tap_offset = self.nand.width + self.inverter.width + GATE_PITCH
        for t_a, t_b in pairwise(self._base_well_taps):
            if t_b - t_a <= 2 * WELL_TAP_REACH:
                continue
            count = math.ceil((t_b - t_a) / (2 * WELL_TAP_REACH)) - 1
            for pair in range(self.pairs):
                row_even = 2 * pair
                cands = [
                    (self.slot_x(w) + tap_offset, w)
                    for w in range(row_even, self.wl_words, self.interleave)
                    if t_a < self.slot_x(w) + tap_offset < t_b
                ]
                if not cands:
                    continue
                for i in range(count):
                    target = t_a + (i + 1) * (t_b - t_a) / (count + 1)
                    _, w = min(cands, key=lambda item: abs(item[0] - target))
                    tapped.add(w)
                    tapped.add(w + 1)
        return frozenset(tapped)

    def row_well_taps(self, row: int) -> tuple[int, ...]:
        """X of every N-well tap along `row`, left to right."""
        tap_offset = self.nand.width + self.inverter.width + GATE_PITCH
        extra = [
            self.slot_x(w) + tap_offset
            for w in range(row, self.wl_words, self.interleave)
            if w in self.slot_tap_words
        ]
        if self.inset_cpp is not None and row < 6:
            left, right = self.control_window
            extra.extend((left - END_CPP * GATE_PITCH, right))
        return tuple(sorted((*self._base_well_taps, *extra)))

    @cached_property
    def well_taps(self) -> tuple[int, ...]:
        """X of the N-well taps along row 0, left to right."""
        return self.row_well_taps(0)

    @cached_property
    def vdd_stripe_y(self) -> int:
        """Y of the M4 stripe that joins the sense lane's VDD to the decoder's."""
        top = self.cells.height
        y = top + (M4_TRACK_OFFSET - top) % M4_PITCH
        lowest = min(
            self.pin_v3_y(pair, line, x)
            for (pair, line) in self.segments
            for x in self._pair_pins[pair][line]
        )
        if lowest - y < M4_PITCH:
            raise ValueError(
                f"the {self.effective_gap} nm gap leaves no M4 track for the lane's VDD stripe"
            )
        return y

    # ── Address latches / Sequential shift rings ─────────────────────────────
    @cached_property
    def fine_row(self) -> RomShiftRowSpec:
        """8-stage center-lane ``FINE<0..7>`` walking-1 ring (``sequential=True``)."""
        if not self.sequential:
            raise ValueError("fine_row requires sequential=True")
        return RomShiftRowSpec(
            stages=self.interleave,
            vt=self.effective_periph_vt,
            prefix="FINE",
            export_m0=True,
            ring=True,
            set_stage=0,
        )

    @cached_property
    def ysel_row(self) -> RomShiftRowSpec | None:
        """``mux``-stage center-lane ``YSEL_Q<0..mux-1>`` ring (``sequential=True, mux>1``)."""
        if not self.sequential or self.mux == 1:
            return None
        return RomShiftRowSpec(
            stages=self.mux,
            vt=self.effective_periph_vt,
            prefix="YSEL_Q",
            export_m0=True,
            ring=True,
            set_stage=0,
        )

    @property
    def fine_x(self) -> int:
        return self.latch_x

    @property
    def ysel_x(self) -> int:
        return self.fine_x + self.fine_row.width + 2 * GATE_PITCH

    @property
    def coarse_x0(self) -> int:
        """Left edge of the array-wide coarse shift register cell.

        Shifted +3 CPP from ``slot_x(0)`` so ``q_bot_x(g)`` lands at
        ``slot_x(8g) + 378`` (81 nm left of ``x_coarse(g) = slot_x(8g) + 459``),
        keeping >= 63 nm edge-to-edge M3 / V3 clearance and >= 5 CPP balanced
        inner filler at both ends.
        """
        return self.slot_x(0) + 3 * GATE_PITCH

    @property
    def _coarse_lead_fingers(self) -> int:
        """Nominal clock drive anchoring the center-lane tap and M5 risers."""
        return 4 if self.coarse_stages >= 16 else 2

    @cached_property
    def coarse_row(self) -> RomShiftRowSpec:
        """Array-wide ``G = wl_words // 8`` coarse walking-1 shift register."""
        if not self.sequential:
            raise ValueError("coarse_row requires sequential=True")
        g_total = self.coarse_stages
        g_half = g_total // 2
        s0 = self.slot_x(0)
        stage_cols = tuple(
            (self.slot_x(self.interleave * g) - s0) // GATE_PITCH
            for g in range(g_total)
        )
        clk_fingers = self._coarse_lead_fingers
        lead_w = 4 + clk_fingers
        # Place clock/reset block in the center lane, clear of left stages,
        # predecoder joins, and any lane tap.
        left_stage_hi = stage_cols[g_half - 1] + 12
        right_stage_lo = stage_cols[g_half]
        min_x = max(
            self.pre_x(self.pre_columns) + 2 * GATE_PITCH,
            max(self.joins.values(), default=0) + 3 * GATE_PITCH,
            (self.lane_tap_x + 3 * END_CPP * GATE_PITCH)
            if self.lane_tap_x is not None
            else 0,
        )
        # Convert macro X to coarse_row column index (M3 of col c is at coarse_x0 + (c+1)*54).
        lead_col = max(left_stage_hi + 3, -(-(min_x - self.coarse_x0) // GATE_PITCH))
        # Ensure lead block stays at least 2 cols clear of right half stages.
        if lead_col + lead_w + 2 > right_stage_lo:
            lead_col = left_stage_hi + 3
        # Add a center-lane N-well tap inside coarse_row when total width > 2 * WELL_TAP_REACH.
        tap_cols: tuple[int, ...] = ()
        span = self.rows_span[1] - self.rows_span[0]
        if span > 2 * WELL_TAP_REACH:
            cand_tap = lead_col + lead_w + 3
            if cand_tap + 4 <= right_stage_lo:
                tap_cols = (cand_tap,)
            elif left_stage_hi + 3 + 4 <= lead_col:
                tap_cols = (left_stage_hi + 3,)
        stage_cols, tap_cols = self._coarse_well_taps(stage_cols, tap_cols)
        # Expand left into the center lane. Preserve P2, the tap and every stage.
        if self.seq_drive_fingers is not None:
            lead_col -= self.seq_drive_fingers - clk_fingers
            clk_fingers = self.seq_drive_fingers
        total_cols = stage_cols[-1] + 12 + RETURN_COLUMNS
        return RomShiftRowSpec(
            stages=g_total,
            stage_cpp=12,
            stage_columns=stage_cols,
            total_columns=total_cols,
            lead_column=lead_col,
            clk_fingers=clk_fingers,
            vt=self.effective_periph_vt,
            ring=True,
            set_stage=0,
            export_m0=False,
            bottom_q_pins=True,
            bottom_clk_pins=True,
            return_clk_pins=True,
            # Below 16 stages the strap's capacitance costs more than its
            # resistance saves.
            clk_straps=g_total >= 16,
            well_tap_columns=tap_cols,
            prefix="COARSE",
        )

    def _coarse_well_taps(
        self, stage_cols: tuple[int, ...], tap_cols: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Stage and tap columns that keep every coarse-ring PMOS within reach of
        an N-well tap (ACTIVE.LUP.1).

        The row has taps at its two ends and maybe one in the center lane.  Each
        gap longer than ``2 * WELL_TAP_REACH`` gets evenly spaced extra taps, each
        in the window cleared by packing `COARSE_TAP_RUN` stages (see there).
        Raises ``ValueError`` if a gap is still too long.
        """
        x0 = self.coarse_x0
        ends = (self.rows_span[0] + END_CPP * GATE_PITCH, self.slots_span[1])

        def tap_xs(cols: Sequence[int]) -> list[int]:
            return sorted((*ends, *(x0 + c * GATE_PITCH for c in cols)))

        g_half = len(stage_cols) // 2
        halves = ((0, g_half - 1), (g_half, len(stage_cols) - 1))
        packed = list(stage_cols)
        taps = list(tap_cols)
        runs: list[tuple[int, int]] = []
        for a, b in pairwise(tap_xs(tap_cols)):
            if b - a <= 2 * WELL_TAP_REACH:
                continue
            count = math.ceil((b - a) / (2 * WELL_TAP_REACH)) - 1
            for i in range(count):
                target = a + (i + 1) * (b - a) / (count + 1)
                best: tuple[float, int, int] | None = None
                for lo, hi in halves:
                    # Stages s..s+RUN-1 are packed; stage s+RUN keeps its column.
                    for s in range(lo, hi - COARSE_TAP_RUN + 1):
                        if any(s <= r1 and r0 <= s + COARSE_TAP_RUN for r0, r1 in runs):
                            continue
                        tc = stage_cols[s] + SHIFT_STAGE_CPP * COARSE_TAP_RUN + 4
                        d = abs(x0 + tc * GATE_PITCH - target)
                        if best is None or d < best[0]:
                            best = (d, s, tc)
                if best is None:
                    raise ValueError(
                        f"no room for a well tap near x={target:.0f} nm in the "
                        f"{len(stage_cols)}-stage coarse ring (ACTIVE.LUP.1)"
                    )
                _, s, tc = best
                for k in range(1, COARSE_TAP_RUN):
                    packed[s + k] = stage_cols[s] + SHIFT_STAGE_CPP * k
                taps.append(tc)
                runs.append((s, s + COARSE_TAP_RUN))
        worst = max(b - a for a, b in pairwise(tap_xs(taps)))
        if worst > 2 * WELL_TAP_REACH:
            raise ValueError(
                f"the coarse ring has {worst} nm between N-well taps, which leaves "
                f"PMOS further than {LATCHUP_REACH} nm from a tap (ACTIVE.LUP.1)"
            )
        return tuple(packed), tuple(sorted(taps))

    def coarse_q_bot_x(self, group: int) -> int:
        return self.coarse_x0 + self.coarse_row.q_bot_x(group)

    def coarse_clk_x(self, net: str) -> int:
        """X of a `COARSE_CLOCK_NETS` pin on ``coarse_row``'s bottom edge."""
        cr = self.coarse_row
        if net == "CPHI1":
            return self.coarse_x0 + cr.p1_x
        if net == "CPHI2":
            return self.coarse_x0 + cr.p2_x
        if net == "PTR_RSTN":
            return self.coarse_x0 + cr.rstn_x
        if net in COARSE_RETURNS:
            return self.coarse_x0 + cr.return_xs[COARSE_RETURNS[net]]
        raise KeyError(net)

    @cached_property
    def coarse_drop_y(self) -> int:
        """Y of the M4 track directly above Pair 3 where ``x_coarse(g)`` connects
        to ``coarse_q_bot_x(g)`` (``banks=1``) or ``coarse_m5_xs[g]`` (``banks=2``)."""
        if not self.sequential:
            raise ValueError("coarse_drop_y requires sequential=True")
        y_lo = self.y0 + self.height + LATCH_STRAP_CLEAR + V3_CAP
        return y_lo + (M4_TRACK_OFFSET - y_lo) % M4_PITCH

    @cached_property
    def top_coarse_jog_y(self) -> int:
        """Y of the M4 track above the top array where ``COARSE<g>`` M5 drops
        meet ``coarse_row`` (``sequential=True, banks=2``)."""
        if not (self.sequential and self.banks == 2):
            raise ValueError("top_coarse_jog_y requires sequential=True and banks=2")
        y_lo = self.top_array_y + self.top_cells.height + MIN_GAP + V3_CAP
        return y_lo + (M4_TRACK_OFFSET - y_lo) % M4_PITCH

    @cached_property
    def top_coarse_clk_ys(self) -> dict[str, int]:
        """M4 track Ys above `top_coarse_jog_y` landing ``CPHI1``, ``CPHI2``,
        ``PTR_RSTN`` M5 bridges onto ``coarse_row`` (``sequential=True, banks=2``)."""
        if not (self.sequential and self.banks == 2):
            return {}
        base = self.top_coarse_jog_y + 2 * M4_PITCH
        return {net: base + i * M4_PITCH for i, net in enumerate(COARSE_CLOCK_NETS)}

    @cached_property
    def coarse_y(self) -> int:
        """Bottom Y of the 2-row coarse shift register."""
        if not self.sequential:
            raise ValueError("coarse_y requires sequential=True")
        if self.banks == 2:
            y_top_m4 = max(self.top_coarse_clk_ys.values())
            need = y_top_m4 + V3_CAP + 2 * FIN_PITCH
        else:
            need = max(
                self.y0 + self.height + LATCH_RAIL_CLEAR,
                self.coarse_drop_y + V3_CAP + 2 * FIN_PITCH,
            )
        return -(-need // FIN_PITCH) * FIN_PITCH

    @cached_property
    def coarse_m5_xs(self) -> tuple[int, ...]:
        """Vertical M5 X track for each ``COARSE<g>`` crossing the top array
        (``sequential=True, banks=2``)."""
        if not (self.sequential and self.banks == 2):
            return ()
        lane = self._lane()
        used: set[int] = {
            lane.ready_x - M5_PITCH,
            lane.ready_x,
            lane.ready_x + M5_PITCH,
        }
        used.update(self.top_sense_lane.m5_bitline_keepout)
        for tracks in self.bridge_m5_tracks.values():
            for x_br in tracks:
                used.update((x_br - M5_PITCH, x_br, x_br + M5_PITCH))
        x_lo, x_hi = self.slots_span
        x_min, x_max = x_lo + M5_PITCH, x_hi - M5_PITCH
        out: list[int] = []
        for g in range(self.coarse_stages):
            target = (self.x_coarse(g) + self.coarse_q_bot_x(g)) // 2
            m0 = round((target - M5_TRACK_OFFSET) / M5_PITCH)
            chosen: int | None = None
            for step in range(32):
                deltas = (0,) if step == 0 else (step, -step)
                for dm in deltas:
                    x = M5_TRACK_OFFSET + (m0 + dm) * M5_PITCH
                    if x_min <= x <= x_max and x not in used:
                        used.update((x - M5_PITCH, x, x + M5_PITCH))
                        chosen = x
                        break
                if chosen is not None:
                    break
            if chosen is None:
                raise ValueError(f"no free M5 track for COARSE<{g}>")
            out.append(chosen)
        return tuple(out)

    @cached_property
    def latch_row(self) -> RomAddressLatchRowSpec:
        return RomAddressLatchRowSpec(
            latches=self.address_bits,
            vt=self.effective_periph_vt,
            rows=self.effective_latch_rows,
        )

    @property
    def _searches_fold(self) -> bool:
        """Whether `latch_fold` chooses this macro's latch rows (and, with
        `control_rows` ``None``, its controller rows): an address-decoded macro
        with latches and a controller, and `latch_rows` ``None``."""
        return (
            not self.sequential
            and self.latch
            and self.control
            and self.latch_rows is None
        )

    @cached_property
    def latch_fold(self) -> tuple[int, int]:
        """``(latch rows, controller rows)`` of an address-decoded macro.

        With `latch_rows` ``None``, each legal pair is laid out: one or two
        latch rows, and each controller fold that builds beside them (or the
        given `control_rows`). The smallest macro is kept if its typical read
        is no slower than the default's, one latch row and the first
        controller fold that builds (`rom_search._choose_addressed_fold`, the
        sequential fold's rule). Folding narrows the band the latches and
        controller share and adds a row to it, so it pays only where that band
        sets the macro's width. With `latch_rows` given, the controller takes
        the first fold that builds, as before.
        """
        if not self._searches_fold:
            return (self.effective_latch_rows, self.control_row.rows)
        return self._addressed_layout[:2]

    @cached_property
    def _addressed_layout(self) -> tuple[int, int, bool]:
        """`latch_fold`'s search, with whether the ``DONE`` timer is stacked."""
        from .rom_search import _choose_addressed_fold

        return _choose_addressed_fold(self)

    @property
    def effective_latch_rows(self) -> int:
        """The address latches' rows: `latch_rows`, or with ``None`` the fold's."""
        if self.latch_rows is not None:
            return self.latch_rows
        if self._searches_fold:
            return self.latch_fold[0]
        return 1

    @property
    def fold_moved(self) -> bool:
        """Whether an address-decoded macro's latches or controller sit in
        other rows than the unfolded default's."""
        if self.sequential or not self.control:
            return False
        latch_rows = self.effective_latch_rows
        return latch_rows != 1 or self.control_row.rows != self._default_control_rows(1)

    @cached_property
    def latch_y(self) -> int:
        """Y of the latch / shift-control row: on the array's top edge, a rail clear of the lane's rows.

        Clear means the two rails' gate cuts 35 nm apart (GCUT.S.3).
        """
        lane = self._lane().height
        if self.cells.height - lane >= LATCH_RAIL_CLEAR:
            y = self.cells.height
        else:
            y = lane + LATCH_RAIL_CLEAR
            if 0 < y - self.cells.height < TOP_CLEAR:
                # Just off the VSS bar: its strap pad must clear the bar's M2.
                y = -(-(self.cells.height + TOP_CLEAR) // FIN_PITCH) * FIN_PITCH
        if self.latch_ends[1] > self._lane().strap_xs["VSS"] - GATE_PITCH:
            # The row stands over the lane's VDD strap, which climbs to the
            # VDD stripe: its lowest M3 clears the strap's top.
            top = self.cells.height
            stripe = top + (M4_TRACK_OFFSET - top) % M4_PITCH
            low_n = (
                self.fine_row.row_levels(0)["n"]
                if self.sequential
                else self.latch_row.levels["n"]
            )
            need = stripe + V3_CAP + LATCH_STRAP_CLEAR - low_n + PAD
            if need > y:
                # Off the VSS bar, its VSS rail's strap pad clears the bar's M2.
                need = max(need, top + TOP_CLEAR)
                y = -(-need // FIN_PITCH) * FIN_PITCH
        return y

    @property
    def channel_lines(self) -> tuple[str, ...]:
        """The decoder lines a channel track brings in from below."""
        if self.sequential:
            return ("EVAL", *(f"FINE<{r}>" for r in range(self.interleave)))
        if not self.latch:
            return ()
        lines = tuple(
            f"AL<{self.wl_bit_offset + i}>" for i in range(self.wl_address_bits)
        )
        return (*lines, "EVAL") if self.control else lines

    @property
    def lane_prech_net(self) -> str:
        """Control net feeding the sense lane's precharge column."""
        return "PRECH_SELN" if self.selective_precharge else "PRECHN"

    @property
    def lane_bridge_nets(self) -> tuple[str, ...]:
        """Sense-lane control signals bridged vertically on M5 to the top lane (``banks == 2``)."""
        if self.banks != 2 or not self.sense:
            return ()
        nets: list[str] = [self.lane_prech_net]
        if self.sample:
            nets.append("SAMPLE")
        if self.mux > 1:
            nets.extend(f"YSEL<{w}>" for w in range(self.mux))
        return tuple(nets)

    @property
    def coarse_clk_bridge_nets(self) -> tuple[str, ...]:
        """Coarse shift-register clock/reset signals bridged on M5 to ``coarse_row`` (``banks == 2``)."""
        if self.sequential and self.banks == 2:
            return COARSE_CLOCK_NETS
        return ()

    @property
    def bridge_nets(self) -> tuple[str, ...]:
        """All signals bridged vertically on M5 across the central decoder (``banks == 2``)."""
        return (*self.lane_bridge_nets, *self.coarse_clk_bridge_nets)

    @cached_property
    def bridge_m5_tracks(self) -> dict[str, tuple[int, ...]]:
        """Parallel-strapped M5 bridge column Xs (>= 96 nm apart) per bridge net.

        Sense controls use two columns with double V4 transitions at both ends.
        Coarse clocks, returns and reset each use one column extending across
        the upper bank. These columns must also clear the M5 stubs at both
        ends of every M6 bitline route. Keeping at least two M5 pitches between
        columns and READY preserves V4.S.2 and M5.S.3-S.5.
        """
        if not self.bridge_nets:
            return {}
        avoid: frozenset[int] = frozenset()
        while True:
            tracks = self._allocate_bridge_tracks(avoid)
            if not self.coarse_clk_bridge_nets:
                return tracks
            # The bottom M4 channel sets the upper bank's Y coordinate. Resolve
            # it with these trial bridges before checking the upper M6 landings.
            trial = copy(self)
            object.__setattr__(trial, "bridge_m5_tracks", tracks)
            blocked = trial.top_sense_lane.m5_bitline_keepout
            if all(
                tracks[net][0] not in blocked for net in self.coarse_clk_bridge_nets
            ):
                return tracks
            avoid |= blocked

    def _allocate_bridge_tracks(
        self, top_keepout: frozenset[int]
    ) -> dict[str, tuple[int, ...]]:
        nets = self.bridge_nets
        lane = self._lane()
        used: set[int] = (
            {lane.ready_x - M5_PITCH, lane.ready_x, lane.ready_x + M5_PITCH}
            if self.control
            else set()
        )
        x_lo, x_hi = self.slots_span
        x_min = x_lo + M5_PITCH
        x_max = x_hi - M5_PITCH

        def alloc_near(target: int, *, across_top: bool = False) -> int:
            unavailable = used | top_keepout if across_top else used
            m0 = round((target - M5_TRACK_OFFSET) / M5_PITCH)
            for step in range(256):
                deltas = (0,) if step == 0 else (step, -step)
                for dm in deltas:
                    x = M5_TRACK_OFFSET + (m0 + dm) * M5_PITCH
                    if x_min <= x <= x_max and x not in unavailable:
                        used.update((x - M5_PITCH, x, x + M5_PITCH))
                        return x
            raise ValueError("no free M5 track for dual-bank bridge")

        def lane_target(net: str) -> int:
            if net == "PRECHN":
                return lane.prechn_x
            if net == "PRECH_SELN":
                return lane.prech_seln_x
            if net == "SAMPLE":
                return lane.sample_x
            if net in COARSE_CLOCK_NETS:
                # Widen left of the fixed P2 column. Keep the original M5
                # bridges so the edge-pin escape keeps its track assignments.
                x = self.coarse_clk_x(net)
                if self.seq_drive_fingers is not None and net != "CPHI2":
                    x += (self.seq_drive_fingers - self._coarse_lead_fingers) * GATE_PITCH
                return x
            return lane.ysel_x(int(net[5:-1]))

        # Pass 1: primary M5 column near each net's target entry.
        first = {
            net: alloc_near(
                lane_target(net), across_top=net in self.coarse_clk_bridge_nets
            )
            for net in nets
        }
        # Pass 2: parallel M5 strap near the controller pin for sense-lane nets;
        # coarse clock/reset nets use 1 dedicated M5 column each.
        out: dict[str, tuple[int, ...]] = {}
        for net in nets:
            if net in self.coarse_clk_bridge_nets:
                out[net] = (first[net],)
            elif self.control:
                second = alloc_near(self.control_pin_x(net))
                out[net] = tuple(sorted((first[net], second)))
            else:
                second = alloc_near(lane_target(net))
                out[net] = tuple(sorted((first[net], second)))
        return out

    @cached_property
    def bridge_m5_xs(self) -> dict[str, int]:
        """Primary M5 column X for each net in `bridge_nets`."""
        return {net: tracks[0] for net, tracks in self.bridge_m5_tracks.items()}

    def _seq_under_xs(self) -> dict[str, tuple[int, ...]]:
        """Bottom-gap M3 terminals (all rising from below the channel) for each
        sequential control/ring net."""
        lane = self._lane()
        fr = self.fine_row
        fx = self.fine_x
        out: dict[str, tuple[int, ...]] = {
            "SAMPLE": (self.control_pin_x("SAMPLE"), lane.sample_x),
            "READY": (self.control_pin_x("READY"),),
        }
        if self.selective_precharge:
            out["PRECH_SELN"] = (self.control_pin_x("PRECH_SELN"), lane.prech_seln_x)
        else:
            out["PRECHN"] = (self.control_pin_x("PRECHN"), lane.prechn_x)
        if self.sample_feedback:
            out["SAMPLE_ACKB"] = (self.control_pin_x("SAMPLE_ACKB"), lane.sense_x)
        if self.mux > 1:
            yr = self.ysel_row
            assert yr is not None
            yx = self.ysel_x
            for way in range(self.mux):
                out[f"YSEL<{way}>"] = (
                    self.control_pin_x(f"YSEL<{way}>"),
                    lane.ysel_x(way),
                )
                out[f"YSEL_Q<{way}>"] = (
                    yx + yr.q_top_x(way),
                    self.control_pin_x(f"YSEL_Q<{way}>"),
                )
            out["YSEL_M<0>"] = (yx + yr.m_x(0), self.control_pin_x("YSEL_M<0>"))
            out["PHI1"] = (self.control_pin_x("PHI1"), yx + yr.p1_x)
            out["PHI2"] = (self.control_pin_x("PHI2"), yx + yr.p2_x)
            out["FPHI1"] = (self.control_pin_x("FPHI1"), fx + fr.p1_x)
            out["FPHI2"] = (self.control_pin_x("FPHI2"), fx + fr.p2_x)
            out["PTR_RSTN"] = (
                self.control_pin_x("PTR_RSTN"),
                fx + fr.rstn_x,
                yx + yr.rstn_x,
            )
        else:
            out["PHI1"] = (self.control_pin_x("PHI1"), fx + fr.p1_x)
            out["PHI2"] = (self.control_pin_x("PHI2"), fx + fr.p2_x)
            out["PTR_RSTN"] = (self.control_pin_x("PTR_RSTN"), fx + fr.rstn_x)
        out["FINE_M<0>"] = (fx + fr.m_x(0), self.control_pin_x("FINE_M<0>"))
        for net in ("CPHI1", "CPHI2", *COARSE_RETURNS):
            out[net] = (self.control_pin_x(net),)
        return out

    def _seq_descend_x(self, net: str) -> int | None:
        """X of the M3 column descending from above the bottom-gap channel for `net`, or None."""
        if net in self.joins:
            return self.joins[net]
        if self.banks == 1 and net in COARSE_CLOCK_NETS:
            return self.coarse_clk_x(net)
        return None

    def _seq_source_xs(self, net: str) -> tuple[int, ...]:
        """All upward M3 source Xs from below the channel for a sequential upward `channel_line`."""
        if net == "EVAL":
            return (self.control_pin_x("EVAL"),)
        if net.startswith("FINE<"):
            idx = int(net[5:-1])
            xs = [self.fine_x + self.fine_row.q_top_x(idx)]
            if idx == self.interleave - 1:
                xs.append(self.control_pin_x("FINE<7>"))
            return tuple(xs)
        return self._seq_under_xs()[net]

    @property
    def channel_nets(self) -> tuple[str, ...]:
        """Every net on the channel: the controller/mux nets, and the decoder lines."""
        if self.sequential:
            under = tuple(self._seq_under_xs().keys())
            return (*under, *self.channel_lines)
        under: tuple[str, ...] = ("SAMPLE", "READY") if self.control else ()
        if self.selective_precharge:
            under = (*under, "PRECH_SELN")
        if self.banks == 2 and self.sense:
            extra = tuple(n for n in self.bridge_nets if n not in under)
            under = (*under, *extra)
        if self.mux > 1:
            under = (
                *under,
                *(("SAMPLE_ACKB",) if self.sample_feedback else ()),
                *(f"YSEL<{w}>" for w in range(self.mux) if f"YSEL<{w}>" not in under),
                *(f"AMUX<{i}>" for i in range(self.mux_bits)),
            )
        return (*under, *self.channel_lines)

    def _channel_first_track(self) -> int:
        """Y of the lowest M4 track over the latch/controller row(s)."""
        row_h = (
            max(self.control_row.height, self.latch_row.height)
            if self.control and not self.sequential
            else (self.control_row.height if self.control else self.latch_row.height)
        )
        if self.inset_cpp is not None:
            row_h = self.fine_row.height
        y = self.latch_y + row_h + LATCH_CHANNEL_CLEAR
        return y + (M4_TRACK_OFFSET - y) % M4_PITCH

    def _channel_tracks(self) -> list[int]:
        """Sorted M4 track Ys used by the compacted gap channel."""
        return sorted(set(self._compute_latch_tracks().values()))

    def _channel_span(self, net: str) -> tuple[int, int]:
        """Snapped M4 X span of gap channel net `net`."""
        if self.sequential:
            xs: list[int] = []
            if net == "READY":
                lane = self._lane()
                xc = self.control_pin_x("READY")
                x0 = min(xc - SEGMENT_END, lane.ready_x - V4_CAP)
                x1 = max(xc + SEGMENT_END, lane.ready_x + V4_CAP)
            else:
                if net in self._seq_under_xs():
                    xs.extend(self._seq_under_xs()[net])
                else:
                    xs.extend(self._seq_source_xs(net))
                desc = self._seq_descend_x(net)
                if desc is not None:
                    xs.append(desc)
                x0 = min(xs) - SEGMENT_END
                x1 = max(xs) + SEGMENT_END
            if net in self.bridge_m5_tracks:
                xs_br = self.bridge_m5_tracks[net]
                x0 = min(x0, min(xs_br) - V4_M4_CAP)
                x1 = max(x1, max(xs_br) + V4_M4_CAP)
            x0 -= x0 % SEGMENT_GRID
            x1 += -x1 % SEGMENT_GRID
            return x0, x1
        if net in ("SAMPLE", "READY") and self.control:
            lane = self._lane()
            xc = self.control_pin_x(net)
            x_far = lane.sample_x if net == "SAMPLE" else lane.ready_x
            cap = SEGMENT_END if net == "SAMPLE" else V4_CAP
            x0 = min(xc - SEGMENT_END, x_far - cap)
            x1 = max(xc + SEGMENT_END, x_far + cap)
        elif net == "PRECH_SELN":
            lane = self._lane()
            xc = self.control_pin_x("PRECH_SELN")
            x_far = lane.prech_seln_x
            x0 = min(xc, x_far) - SEGMENT_END
            x1 = max(xc, x_far) + SEGMENT_END
        elif net == "PRECHN" or (net == "SAMPLE" and not self.control):
            lane = self._lane()
            x_m3 = lane.prechn_x if net == "PRECHN" else lane.sample_x
            xs_m5 = self.bridge_m5_tracks[net]
            x0 = min(x_m3 - SEGMENT_END, min(xs_m5) - V4_M4_CAP)
            x1 = max(x_m3 + SEGMENT_END, max(xs_m5) + V4_M4_CAP)
            if net == "PRECHN" and self.control:
                xc = self.control_pin_x("PRECHN")
                x0 = min(x0, xc - SEGMENT_END)
                x1 = max(x1, xc + SEGMENT_END)
        elif net.startswith("YSEL<") or net == "SAMPLE_ACKB":
            lane = self._lane()
            xc = self.control_pin_x(net)
            x_far = (
                lane.sense_x if net == "SAMPLE_ACKB" else lane.ysel_x(int(net[5:-1]))
            )
            x0 = min(xc, x_far) - SEGMENT_END
            x1 = max(xc, x_far) + SEGMENT_END
        elif net.startswith("AMUX<"):
            idx = int(net[5:-1])
            xq = self.q_x(self.mux_bit_offset + idx)
            xc = self.control_pin_x(net)
            x0 = min(xq, xc) - SEGMENT_END
            x1 = max(xq, xc) + SEGMENT_END
        else:
            xq, xj = self.channel_source_x(net), self.joins[net]
            x0 = min(xq, xj) - SEGMENT_END
            x1 = max(xq, xj) + SEGMENT_END
        if net in self.bridge_m5_tracks:
            xs_br = self.bridge_m5_tracks[net]
            x0 = min(x0, min(xs_br) - V4_M4_CAP)
            x1 = max(x1, max(xs_br) + V4_M4_CAP)
        x0 -= x0 % SEGMENT_GRID
        x1 += -x1 % SEGMENT_GRID
        return x0, x1

    def _compute_latch_tracks(self) -> dict[str, int]:
        """Pack the gap channel onto 48 nm M4 tracks with interval sharing.

        Preserves M4.S.2/S.3/S.4/S.5 on the 48 nm grid, keeps ``SAMPLE < READY
        < channel_lines``, and maintains >= 2 M4 pitches (96 nm, leaving 62 nm
        M3 end-to-end clearance) whenever an upward source column stands within
        a gate pitch of a downward join column.
        """
        first = self._channel_first_track()
        if self.sequential:
            return self._compute_seq_channel_tracks(first)
        bits = self.channel_lines
        joins = {b: self.joins[b] for b in bits}
        source = {b: self.channel_source_x(b) for b in bits}
        below = {b: set() for b in bits}
        for b in bits:
            for o in bits:
                if o != b and abs(source[b] - joins[o]) < GATE_PITCH:
                    below[b].add(o)
        order: list[str] = []
        placed_set: set[str] = set()
        while len(order) < len(bits):
            ready = [
                b
                for b in bits
                if b not in placed_set
                and not any(
                    b in below[o] for o in bits if o not in placed_set and o != b
                )
            ]
            if not ready:
                raise ValueError("the latch outputs and join columns cannot be ordered")
            b = min(ready, key=lambda b: abs(source[b] - joins[b]))
            order.append(b)
            placed_set.add(b)

        taken: dict[int, list[tuple[int, int]]] = defaultdict(list)
        idx_of: dict[str, int] = {}
        result: dict[str, int] = {}

        def assign(net: str, min_idx: int) -> int:
            x0, x1 = self._channel_span(net)
            t = min_idx
            while True:
                y = first + t * M4_PITCH
                if _fits_track(taken, y, M4_PITCH, x0, x1):
                    taken[y].append((x0, x1))
                    idx_of[net] = t
                    result[net] = y
                    return t
                t += 1

        under_xs: dict[str, tuple[int, ...]] = {}
        max_under_t = -1
        if self.control:
            lane = self._lane()
            t_sample = assign("SAMPLE", 0)
            t_ready = assign("READY", t_sample + 1)
            under_xs["SAMPLE"] = (self.control_pin_x("SAMPLE"), lane.sample_x)
            under_xs["READY"] = (self.control_pin_x("READY"),)
            max_under_t = t_ready
            if self.selective_precharge:
                net = "PRECH_SELN"
                t_ps = assign(net, 0)
                under_xs[net] = (self.control_pin_x(net), lane.prech_seln_x)
                max_under_t = max(max_under_t, t_ps)
            if self.sample_feedback:
                net = "SAMPLE_ACKB"
                max_under_t = max(max_under_t, assign(net, 0))
                under_xs[net] = (self.control_pin_x(net), lane.sense_x)
            if self.mux > 1:
                for way in range(self.mux):
                    net = f"YSEL<{way}>"
                    t_ys = assign(net, 0)
                    under_xs[net] = (self.control_pin_x(net), lane.ysel_x(way))
                    max_under_t = max(max_under_t, t_ys)
                for idx in range(self.mux_bits):
                    net = f"AMUX<{idx}>"
                    t_am = assign(net, 0)
                    under_xs[net] = (
                        self.q_x(self.mux_bit_offset + idx),
                        self.control_pin_x(net),
                    )
                    max_under_t = max(max_under_t, t_am)
        if self.banks == 2 and self.sense:
            lane = self._lane()
            for net in self.bridge_nets:
                if net not in result:
                    t_br = assign(net, 0)
                    x_m3 = lane.prechn_x if net == "PRECHN" else lane.sample_x
                    under_xs[net] = (
                        (x_m3, self.control_pin_x("PRECHN"))
                        if net == "PRECHN" and self.control
                        else (x_m3,)
                    )
                    max_under_t = max(max_under_t, t_br)
        min_line_t = max_under_t + 1

        row_h = (
            max(self.control_row.height, self.latch_row.height)
            if self.control
            else self.latch_row.height
        )
        strap_top = self.latch_y + row_h + CAP
        strap_xs = tuple(self.latch_strap_xs.values())
        for b in order:
            lo_t = min_line_t
            # Any latch strap rising to latch_top + CAP within GATE_PITCH of
            # joins[b] descending from above needs >= LATCH_STRAP_CLEAR M3
            # end-to-end clearance (M3.S.4/S.6).
            if any(abs(joins[b] - sx) < GATE_PITCH for sx in strap_xs):
                while (
                    first + lo_t * M4_PITCH - V3_CAP
                ) - strap_top < LATCH_STRAP_CLEAR:
                    lo_t += 1
            # Any source[p] climbing up within GATE_PITCH of joins[b] coming down
            # needs >= 2 M4 tracks (96 nm) vertical clearance (M3.S.4/S.6).
            for p, pt in idx_of.items():
                if (p in below and b in below[p]) or (
                    p in under_xs
                    and any(abs(ux - joins[b]) < GATE_PITCH for ux in under_xs[p])
                ):
                    lo_t = max(lo_t, pt + 2)
            assign(b, lo_t)
        return result

    def _compute_seq_channel_tracks(self, first: int) -> dict[str, int]:
        """Pack the sequential bottom-gap M4 channel cleanly with exact upward/downward M3 clearances."""
        if self.inset_cpp is not None:
            return self._inset_channel_tracks(first)
        under_map = self._seq_under_xs()
        # Nets that have a descending M3 column from above (joins or banks==1 coarse_clk_x).
        desc_nets = [
            *self.channel_lines,
            *(COARSE_CLOCK_NETS if self.banks == 1 else ()),
        ]
        desc_set = set(desc_nets)
        joins = {n: self._seq_descend_x(n) for n in desc_nets}
        assert all(v is not None for v in joins.values())
        sources = {n: self._seq_source_xs(n) for n in desc_nets}
        below: dict[str, set[str]] = {n: set() for n in desc_nets}
        for b in desc_nets:
            for o in desc_nets:
                if o != b and any(abs(sx - joins[o]) < GATE_PITCH for sx in sources[b]):  # type: ignore[operator]
                    below[b].add(o)
        order: list[str] = []
        placed_set: set[str] = set()
        while len(order) < len(desc_nets):
            ready = [
                b
                for b in desc_nets
                if b not in placed_set
                and not any(
                    b in below[o] for o in desc_nets if o not in placed_set and o != b
                )
            ]
            if not ready:
                raise ValueError(
                    "sequential channel outputs and join columns cannot be ordered"
                )
            b = min(
                ready,
                key=lambda n: min(abs(sx - joins[n]) for sx in sources[n]),  # type: ignore[operator]
            )
            order.append(b)
            placed_set.add(b)

        taken: dict[int, list[tuple[int, int]]] = defaultdict(list)
        idx_of: dict[str, int] = {}
        result: dict[str, int] = {}

        def assign(net: str, min_idx: int) -> int:
            x0, x1 = self._channel_span(net)
            t = min_idx
            while True:
                y = first + t * M4_PITCH
                if _fits_track(taken, y, M4_PITCH, x0, x1):
                    taken[y].append((x0, x1))
                    idx_of[net] = t
                    result[net] = y
                    return t
                t += 1

        # 1. Pure bottom-gap nets (no descending M3 from Pairs 0..3).
        pure_under = [n for n in under_map if n not in desc_set]
        t_sample = assign("SAMPLE", 0)
        t_ready = assign("READY", t_sample + 1)
        max_under_t = t_ready
        for net in pure_under:
            if net in result:
                continue
            max_under_t = max(max_under_t, assign(net, 0))

        # 2. Ascending/descending nets (EVAL, FINE<0..7>, and banks==1 CPHI1/CPHI2/PTR_RSTN).
        min_line_t = max_under_t + 1
        row_h = self.control_row.height
        strap_top = self.latch_y + row_h + CAP
        strap_xs = tuple(self.latch_strap_xs.values())
        for b in order:
            lo_t = min_line_t
            jx = joins[b]
            assert jx is not None
            if any(abs(jx - sx) < GATE_PITCH for sx in strap_xs):
                while (
                    first + lo_t * M4_PITCH - V3_CAP
                ) - strap_top < LATCH_STRAP_CLEAR:
                    lo_t += 1
            for p, pt in idx_of.items():
                if (p in below and b in below[p]) or (
                    p in under_map
                    and any(abs(ux - jx) < GATE_PITCH for ux in under_map[p])
                ):
                    lo_t = max(lo_t, pt + 2)
            assign(b, lo_t)
        return result

    def _inset_channel_tracks(self, first: int) -> dict[str, int]:
        """Pack the M4 channel between the rings below and the controller and decoder above."""
        left, right = self.control_window
        risers = dict(self.joins)
        risers.update((net, self.coarse_clk_x(net)) for net in COARSE_CLOCK_NETS)
        for net, x in risers.items():
            if left - TRACK_PITCH <= x <= right + TRACK_PITCH:
                raise ValueError(f"controller window overlaps the {net} riser at x={x}")
        under = self._seq_under_xs()
        lower = {}
        upper = {}
        for net in self.channel_nets:
            pins = list(self._seq_source_xs(net))
            decoder = self._seq_descend_x(net)
            upper[net] = [] if decoder is None else [decoder]
            if net in under or net in ("EVAL", "FINE<7>"):
                x = self.control_pin_x(net)
                pins.remove(x)
                upper[net].append(x)
            lower[net] = pins

        # Facing M3 pins on the same or neighbouring column need separate
        # endpoints. The lower pin's M4 track must precede the upper one.
        before = {
            net: {
                other
                for other, pins in lower.items()
                if other != net
                and any(abs(a - b) < GATE_PITCH for a in pins for b in ends)
            }
            for net, ends in upper.items()
        }
        spans = {net: self._channel_span(net) for net in lower}
        tracks: dict[str, int] = {}
        taken: dict[int, list[tuple[int, int]]] = defaultdict(list)
        while len(tracks) < len(spans):
            ready = [n for n in spans if n not in tracks and before[n] <= tracks.keys()]
            if not ready:
                raise ValueError(
                    "controller inset creates a cycle between opposed M3 pins"
                )
            net = max(ready, key=lambda n: spans[n][1] - spans[n][0])
            y = max((tracks[n] + 2 * M4_PITCH for n in before[net]), default=first)
            if any(
                abs(x - strap) < GATE_PITCH
                for x in upper[net]
                for strap in self.latch_strap_xs.values()
            ):
                clearance = (
                    self.latch_y
                    + self.fine_row.height
                    + CAP
                    + LATCH_STRAP_CLEAR
                    + V3_CAP
                )
                y = max(y, clearance + (M4_TRACK_OFFSET - clearance) % M4_PITCH)
            while not _fits_track(taken, y, M4_PITCH, *spans[net]):
                y += M4_PITCH
            taken[y].append(spans[net])
            tracks[net] = y
        return tracks

    def control_pin_x(self, net: str) -> int:
        """X of a controller pin or output column, in macro coordinates."""
        cs = self.control_row
        if net in cs.input_pins:
            return self.control_x + cs.pin_x(net)
        gate = next(g for g in cs.gates if g.out == net)
        return self.control_x + cs.out_x(gate)

    @property
    def port_names(self) -> dict[str, str]:
        """Each bus net's name as a pin, where that is not the net's own."""
        if not self.edge_pins:
            return {}
        if self.sequential:
            return {f"Q<{b}>": f"Q[{b}]" for b in range(self.array.bits)}
        return {
            **{f"A<{i}>": f"A[{i}]" for i in range(self.address_bits)},
            **{f"Q<{b}>": f"Q[{b}]" for b in range(self.array.bits)},
        }

    @property
    def interface_points(self) -> dict[str, tuple[float, float]]:
        """Where each signal pin meets its M3, in macro coordinates."""
        lane = self.sense_lane
        names = self.port_names
        q_pts = {names[f"Q<{b}>"]: lane.q_pin(b) for b in range(self.bot_bits)}
        if self.banks == 2:
            top_lane = self.top_sense_lane
            for b in range(self.top_bits):
                q_pts[names[f"Q<{self.bot_bits + b}>"]] = top_lane.q_pin(b)
        if self.sequential:
            return {
                **q_pts,
                **{
                    pin: (self.control_pin_x(pin), self.control_label_y)
                    for pin in ("CLK", "RESETN", "CE", "REWIND")
                },
            }
        rs = self.latch_row
        return {
            **q_pts,
            **{
                names[f"A<{i}>"]: (
                    self.latch_x + rs.d_pin(i)[0],
                    self.latch_y + rs.d_pin(i)[1],
                )
                for i in range(self.address_bits)
            },
            **{
                pin: (self.control_pin_x(pin), self.control_label_y)
                for pin in (
                    ("CLK", "RESETN", "CE") if self.chip_enable else ("CLK", "RESETN")
                )
            },
        }

    @cached_property
    def m5_mesh_tiles(self) -> tuple[int, ...]:
        """Tile indices ``0 .. half.tiles - 1`` carrying periodic array VSS risers."""
        if not self.m5_mesh:
            return ()
        tiles = self.half.tiles
        if tiles <= 1:
            return (0,) if tiles == 1 else ()
        half_w_um = self.half.width / 1000.0
        n_straps = max(2, round(half_w_um / self.m5_mesh_pitch_um) + 1)
        if n_straps % 2 == 1:
            n_straps += 1
        n_straps = min(n_straps, tiles)
        if n_straps == 1:
            return (0,)
        return tuple(
            sorted({round(i * (tiles - 1) / (n_straps - 1)) for i in range(n_straps)})
        )

    @cached_property
    def vss_mesh_columns(
        self,
    ) -> tuple[tuple[int, tuple[tuple[int, int, tuple[int, ...]], ...]], ...]:
        """``(x_s, ((y_lo, y_hi, v2_ys), ...))`` for each over-array M3 VSS riser."""
        if not self.m5_mesh:
            return ()
        bitcell = self.half.bitcell
        v2_bot = (
            *(y_s + STRAP_VSS_Y for y_s in self.half.strap_ys),
            self.cells.height,
        )
        bot_span = (v2_bot[0] - CAP, v2_bot[-1] + CAP, v2_bot)
        spans: list[tuple[int, int, tuple[int, ...]]] = [bot_span]
        if self.banks == 2:
            top_half = self.top_half
            y_ref = self.top_array_y + top_half.height
            v2_top = tuple(
                sorted(
                    [
                        self.top_array_y,
                        *(y_ref - (y_s + STRAP_VSS_Y) for y_s in top_half.strap_ys),
                    ]
                )
            )
            spans.append((v2_top[0] - CAP, v2_top[-1] + CAP, v2_top))
        span_tup = tuple(spans)
        return tuple(
            (x_half + t * bitcell.width + bitcell.sd_xs["S"], span_tup)
            for x_half in self.half_xs
            for t in self.m5_mesh_tiles
        )

    @property
    def vss_strap_points(self) -> list[tuple[int, int]]:
        """A point on each M3 VSS strap: the decoder's two, the lane's and the
        latch/shift row's."""
        rails = [y for y, net in self.supply_rails if net == "VSS"]
        rows = (min(rails) + max(rails)) // 2
        row_h = (
            self.fine_row.height
            if self.sequential
            else (
                max(self.control_row.height, self.latch_row.height)
                if self.control
                else self.latch_row.height
            )
        )
        return [
            *((x, rows) for x in self.strap_xs["VSS"]),
            (self.sense_lane.strap_xs["VSS"], self.sense_lane.height // 2),
            (self.latch_strap_xs["VSS"], self.latch_y + row_h // 2),
        ]

    @property
    def vdd_strap_xs(self) -> list[int]:
        """Each M3 VDD strap that lands on the M4 stripe."""
        return [
            *self.strap_xs["VDD"],
            self.sense_lane.strap_xs["VDD"],
            self.latch_strap_xs["VDD"],
        ]

    @cached_property
    def effective_gap(self) -> int:
        """Drawn gap after fitting this geometry's latch/shift row and channel tracks."""
        if self.latch or self.sequential:
            return max(self.gap, self._latch_gap)
        if self.banks == 2 and self.sense:
            # Bare dual-bank sense lane needs space in the bottom gap for the
            # VDD stripe plus M4 bridge launches to the top lane.
            top = self.cells.height
            y_vdd = top + (M4_TRACK_OFFSET - top) % M4_PITCH
            y_hi = y_vdd + len(self.bridge_nets) * M4_PITCH
            need = y_hi + LATCH_CHANNEL_TOP - top
            return max(self.gap, -(-need // FIN_PITCH) * FIN_PITCH)
        return self.gap

    @cached_property
    def top_vdd_stripe_y(self) -> int:
        """Y of the top gap's M4 VDD stripe (``banks == 2``)."""
        if self.banks != 2:
            raise ValueError("only a dual-bank ROM (banks=2) has a top VDD stripe")
        if self.sequential:
            return self.coarse_drop_y + 2 * M4_PITCH
        y_lo = self.y0 + self.height + LATCH_STRAP_CLEAR + V3_CAP
        return y_lo + (M4_TRACK_OFFSET - y_lo) % M4_PITCH

    @cached_property
    def top_array_y(self) -> int:
        """Bottom Y of the x-reflected top array (where its tap row and Top VSS M2 bar sit)."""
        if self.banks != 2:
            raise ValueError("only a dual-bank ROM (banks=2) has a top array")
        if not self.sense:
            need = self.y0 + self.height + MIN_GAP
            return -(-need // FIN_PITCH) * FIN_PITCH
        # Reserve top_vdd_stripe_y plus (len(lane_bridge_nets) + 2) M4 tracks for
        # top-gap bridge landings, keeping >= 1 M4_PITCH clear of top_sense_lane.
        y_max = self.top_vdd_stripe_y + (len(self.lane_bridge_nets) + 2) * M4_PITCH
        need = y_max + M4_PITCH
        return -(-need // FIN_PITCH) * FIN_PITCH

    def _top_bridge_col_x(self, net: str) -> int:
        top_lane = self.top_sense_lane
        if net == "PRECHN":
            return top_lane.prechn_x
        if net == "PRECH_SELN":
            return top_lane.prech_seln_x
        if net == "SAMPLE":
            return top_lane.sample_x
        return top_lane.ysel_x(int(net[5:-1]))

    def _top_bridge_span(self, net: str) -> tuple[int, int]:
        xs_m5 = self.bridge_m5_tracks[net]
        x_m3 = self._top_bridge_col_x(net)
        x0 = min(min(xs_m5) - V4_M4_CAP, x_m3 - SEGMENT_END)
        x1 = max(max(xs_m5) + V4_M4_CAP, x_m3 + SEGMENT_END)
        x0 -= x0 % SEGMENT_GRID
        x1 += -x1 % SEGMENT_GRID
        return x0, x1

    @cached_property
    def top_bridge_tracks(self) -> dict[str, int]:
        """Top-gap M4 track Y for each net in `lane_bridge_nets`, packed DRC-cleanly."""
        if not self.lane_bridge_nets:
            return {}
        taken: dict[int, list[tuple[int, int]]] = defaultdict(list)
        # Keep clear of the top VDD stripe at top_vdd_stripe_y.
        vdd_xs = [*self.strap_xs["VDD"], self.top_sense_lane.strap_xs["VDD"]]
        vx0 = (min(vdd_xs) - SEGMENT_END) // SEGMENT_GRID * SEGMENT_GRID
        vx1 = -(-(max(vdd_xs) + SEGMENT_END) // SEGMENT_GRID) * SEGMENT_GRID
        taken[self.top_vdd_stripe_y].append((vx0, vx1))
        first = self.top_vdd_stripe_y + M4_PITCH
        result: dict[str, int] = {}
        for net in self.lane_bridge_nets:
            x0, x1 = self._top_bridge_span(net)
            t = 0
            while True:
                y = first + t * M4_PITCH
                if _fits_track(taken, y, M4_PITCH, x0, x1):
                    taken[y].append((x0, x1))
                    result[net] = y
                    break
                t += 1
        assert max(result.values()) <= self.top_array_y - M4_PITCH
        return result

    @cached_property
    def bot_bridge_tracks(self) -> dict[str, int]:
        """Bottom-gap M4 track Y for each net in `bridge_nets`."""
        if not self.bridge_nets:
            return {}
        if self.latch or self.sequential:
            tracks = self.channel_track_y
            return {net: tracks[net] for net in self.bridge_nets}
        first = self.vdd_stripe_y + M4_PITCH
        return {net: first + i * M4_PITCH for i, net in enumerate(self.bridge_nets)}

    @property
    def _latch_gap(self) -> int:
        """The gap the latch/shift row and its channel need, on the fin grid."""
        tracks = self._compute_latch_tracks()
        need = max(tracks.values()) + LATCH_CHANNEL_TOP - self.cells.height
        return -(-need // FIN_PITCH) * FIN_PITCH

    @property
    def latch_x(self) -> int:
        """X of the latch/shift row's cell."""
        if self.sequential:
            # Start 2 gate pitches right of the lane's rightmost control M3 column (sample_x).
            x = self._lane().sample_x + 2 * GATE_PITCH
            return -(-x // GATE_PITCH) * GATE_PITCH
        if self.selective_precharge:
            return self._lane().latch_align_x - self.latch_row.prechn_x
        return self._lane().prechn_x - self.latch_row.prechn_x

    @property
    def sample_feedback(self) -> bool:
        return self.flow_through and self.mux > 1

    @cached_property
    def sample_return_segments(self) -> tuple[tuple[str, float], ...]:
        """Centre-line lengths in um from the far receiver to the DONE input."""
        lane = self.sense_lane
        track = self.channel_track_y["SAMPLE_ACKB"]
        top = self.control_terminal_y
        return (
            ("M2", (lane.sample_x + GATE_PITCH - lane.sense_x) / 1000),
            ("M3", (track - lane.feedback_y) / 1000),
            ("M4", abs(self.control_pin_x("SAMPLE_ACKB") - lane.sense_x) / 1000),
            ("M3", abs(track - top) / 1000),
        )

    @cached_property
    def control_row(self) -> RomControlSpec:
        if self._inset_choice != 0:
            # Relocate the same gates, timers and controller fold as the ordinary layout.
            return replace(self, control_inset_cpp=0).control_row
        if self.sequential:
            assert self.shift_delay is not None and self.done_delay is not None
            row_choices = self._sequential_control_rows
            last_err: ValueError | None = None
            # Each timer is stacked only where that narrows the controller:
            # its width follows where M2 congestion falls between rows.
            stack_choices = (True, False) if self.stacked_timers else (False,)
            done_choices = stack_choices
            if self.stacked_timers:
                site = "ack" if self.sample_feedback else "sn"
                routed = checked_in_chain(self.done_delay, True, site)
                # Rebuilding a manifest supplies the resolved integer. The
                # geometry's default must build the same way in either form.
                if routed is not None:
                    can_stack_done = routed.columns < 2 * self.done_delay
                else:
                    can_stack_done = (
                        self.done_delay > 1 and self.done_delay != auto_done_delay(self)
                    )
                if not can_stack_done:
                    done_choices = (False,)
            folds: list[list[RomControlSpec]] = []
            for ctrl_rows in row_choices:
                built: list[RomControlSpec] = []
                for done, shift in product(done_choices, stack_choices):
                    try:
                        built.append(self._sequential_control(ctrl_rows, done, shift))
                    except ValueError as exc:
                        last_err = exc
                if built:
                    folds.append(sorted(built, key=lambda c: c.columns))
            if folds and len(row_choices) == 1:
                return folds[0][0]
            if folds:
                from .rom_search import _select_sequential_control

                return _select_sequential_control(self, folds)
            assert last_err is not None
            raise last_err
        return self._plain_control_row

    @property
    def _sequential_control_rows(self) -> tuple[int, ...]:
        """Legal row counts in the original routing preference order."""
        if self.control_rows is not None:
            return (self.control_rows,)
        return (3,) if self.mux >= 4 or self.selective_precharge else (2, 3)

    @property
    def stacked_timers(self) -> bool:
        """Whether the controller's timers may be stacked delay chains."""
        if self.stacked_delay is None:
            return self.sequential or self.flow_through
        return self.stacked_delay

    def _sequential_control(
        self, ctrl_rows: int, stacked_done: bool, stacked_shift: bool
    ) -> RomControlSpec:
        assert self.shift_delay is not None
        return RomControlSpec(
            fingers=self.control_fingers,
            edge=True,
            ready_delay=self.ready_delay,
            hold_eval=self.hold_eval,
            sample_feedback=self.sample_feedback,
            done_delay=self.done_delay,
            n_fins=4,
            p_fins=4,
            band_height=SHIFT_BAND_HEIGHT,
            vt=self.effective_periph_vt,
            rows=ctrl_rows,
            mux=self.mux,
            selective_precharge=self.selective_precharge,
            prech_delay=self.prech_delay or 4,
            chip_enable=True,
            sample_fingers=self.effective_sample_fingers,
            precharge_fingers=self.seq_drive_fingers or self.precharge_fingers,
            sequential=True,
            shift_delay=self.shift_delay,
            stacked_done=stacked_done,
            stacked_shift=stacked_shift,
        )

    @property
    def _plain_control_row(self) -> RomControlSpec:
        if self._searches_fold:
            _, ctrl_rows, stacked = self._addressed_layout
            return self._plain_control(ctrl_rows, stacked=stacked)
        if self.control_rows is not None:
            choices: tuple[int, ...] = (self.control_rows,)
        else:
            choices = self._plain_control_row_choices(self.effective_latch_rows)
        last_err: ValueError | None = None
        for ctrl_rows in choices:
            built = []
            for stacked in self._done_stack_choices:
                try:
                    built.append(self._plain_control(ctrl_rows, stacked=stacked))
                except ValueError as exc:
                    last_err = exc
            if built:
                # The DONE chain is stacked only where that narrows the controller.
                return min(built, key=lambda c: (c.columns, c.stacked_done))
        assert last_err is not None
        raise last_err

    @cached_property
    def _done_stack_choices(self) -> tuple[bool, ...]:
        """Whether an address-decoded controller may try a stacked ``DONE``
        chain: allowed (`stacked_timers`), more than one stage, and a chain
        checked in for its rows that is narrower than the inverters."""
        if not (self.stacked_timers and self.flow_through) or self.sequential:
            return (False,)
        assert self.done_delay is not None
        if self.done_delay < 2:
            return (False,)
        frame = None
        for rows in (1, 2, 3):
            try:
                frame = self._plain_control(rows).delay_frame(0)
            except ValueError:
                continue
            break
        if frame is None:
            return (False,)
        site = "ack" if self.sample_feedback else "sn"
        routed = checked_in_chain(self.done_delay, self.done_delay % 2 == 1, site, frame)
        if routed is None or routed.columns >= 2 * self.done_delay:
            return (False,)
        return (True, False)

    def _plain_control_row_choices(self, latch_rows: int) -> tuple[int, ...]:
        """An address-decoded controller's row counts beside `latch_rows`
        latch rows, in the original preference order."""
        if not self.selective_precharge:
            if latch_rows > 1:
                return (2, 3)
            if self.chip_enable:
                return (2, 3) if self.mux >= 4 else (1, 2)
            return (2,) if self.mux >= 4 else (1,)
        assert self.prech_delay is not None
        choices = (3,) if self.mux == 8 and self.prech_delay > 14 else (2, 3)
        return tuple(r for r in choices if r >= latch_rows)

    def _default_control_rows(self, latch_rows: int) -> int:
        """The first of `_plain_control_row_choices` whose controller builds:
        the rows an address-decoded macro used before the fold was searched."""
        known = self._default_control_rows_known
        if latch_rows in known:
            return known[latch_rows]
        last_err: ValueError | None = None
        for ctrl_rows in self._plain_control_row_choices(latch_rows):
            try:
                self._plain_control(ctrl_rows)
            except ValueError as exc:
                last_err = exc
                continue
            known[latch_rows] = ctrl_rows
            return ctrl_rows
        assert last_err is not None
        raise last_err

    @cached_property
    def _default_control_rows_known(self) -> dict[int, int]:
        """`_default_control_rows` by latch rows, as found: the cell name asks often."""
        return {}

    def _plain_control(self, ctrl_rows: int, *, stacked: bool = False) -> RomControlSpec:
        """The address-decoded controller folded into `ctrl_rows` rows, its
        ``DONE`` timer a stacked chain with `stacked`."""
        rs = self.latch_row if self.latch_rows is not None else self._unfolded_latch_row
        if not self.selective_precharge:
            return RomControlSpec(
                fingers=self.control_fingers,
                edge=self.flow_through,
                sample_feedback=self.sample_feedback,
                done_delay=self.done_delay,
                n_fins=rs.n_fins,
                p_fins=rs.p_fins,
                band_height=rs.band_height,
                vt=rs.vt,
                rows=ctrl_rows,
                mux=self.mux,
                chip_enable=self.chip_enable,
                sample_fingers=self.effective_sample_fingers,
                precharge_fingers=self.precharge_fingers,
                stacked_done=stacked,
            )
        assert self.prech_delay is not None
        return RomControlSpec(
            fingers=self.control_fingers,
            edge=self.flow_through,
            sample_feedback=self.sample_feedback,
            done_delay=self.done_delay,
            n_fins=rs.n_fins,
            p_fins=rs.p_fins,
            band_height=rs.band_height,
            vt=rs.vt,
            rows=ctrl_rows,
            mux=self.mux,
            selective_precharge=True,
            prech_delay=self.prech_delay,
            chip_enable=self.chip_enable,
            sample_fingers=self.effective_sample_fingers,
            stacked_done=stacked,
        )

    @property
    def _unfolded_latch_row(self) -> RomAddressLatchRowSpec:
        """The latch row with one row: its fins, bands and flavour are the
        folded row's, without resolving the fold."""
        return RomAddressLatchRowSpec(
            latches=self.address_bits, vt=self.effective_periph_vt, rows=1
        )

    @property
    def control_x(self) -> int:
        """Left edge of the controller cell."""
        if self.inset_cpp is not None:
            return self.half.width + self.inset_cpp * GATE_PITCH
        if self.sequential:
            return self.shift_end_x + 2 * GATE_PITCH
        return self.latch_x + self.latch_row.width

    @property
    def shift_end_x(self) -> int:
        if self.ysel_row is not None:
            return self.ysel_x + self.ysel_row.width
        return self.fine_x + self.fine_row.width

    @property
    def control_window(self) -> tuple[int, int]:
        """Opening in the first three decoder row pairs, including end cells and well spacing."""
        end = END_CPP * GATE_PITCH
        return (
            self.control_x - 2 * end,
            self.control_x + self.control_row.width + 4 * end,
        )

    @property
    def control_terminal_y(self) -> int:
        """Channel-facing end of the controller's M3 pins."""
        if self.inset_cpp is not None:
            return self.y0 + 2 * FIN_PITCH + M3_EDGE_LATCH
        return self.latch_y + self.control_row.height - M3_EDGE_LATCH

    @property
    def control_label_y(self) -> int:
        inset = HALF if self.inset_cpp is not None else -HALF
        return self.control_terminal_y + inset

    @cached_property
    def coarse_riser_segments(self) -> tuple[tuple[str, float], ...]:
        """Vertical wire by layer in the shared coarse-clock RC model, in micrometres."""
        if self.inset_cpp is None:
            layer = "M5" if self.banks == 2 else "M3"
            return ((layer, (self.coarse_y - self.latch_y) / 1000),)
        # Both endpoints are above the M4 channel. Use the longest out-and-back
        # vertical run among the five nets that share the clock riser model.
        net = min(COARSE_CLOCK_NETS, key=self.channel_track_y.__getitem__)
        track = self.channel_track_y[net]
        length = self.coarse_y + self.control_terminal_y - 2 * track
        if self.banks == 2:
            bridge = self.top_coarse_clk_ys[net] - track
            return (("M3", (length - bridge) / 1000), ("M5", bridge / 1000))
        return (("M3", length / 1000),)

    @property
    def coarse_riser_um(self) -> float:
        """Total vertical length in the shared coarse-clock model, in micrometres."""
        return sum(length for _, length in self.coarse_riser_segments)

    @property
    def _latch_cells_width(self) -> int:
        if self.inset_cpp is not None:
            return self.shift_end_x - self.latch_x
        if self.sequential:
            return (self.control_x - self.latch_x) + self.control_row.width
        return self.latch_row.width + (self.control_row.width if self.control else 0)

    @cached_property
    def latch_tap_shift(self) -> int:
        """Columns added before the latch row's tap to clear the lane's straps.

        The lane's VDD strap climbs past the array's top edge to the VDD
        stripe, and the latch row's VSS strap comes down to the same edge, so
        the two run side by side wherever their x are close. The latch row's
        VDD strap comes down to that stripe beside the lane's VSS strap in the
        same way: a narrow latch row and controller can end with the two
        touching. Moving the row's tap and last filler moves its straps.
        """
        vss = (
            self.latch_x
            + self._latch_cells_width
            + 2 * END_CPP * GATE_PITCH
            + TRACK_PITCH
        )
        lane = self._lane().strap_xs
        shift = 0
        while (
            abs(vss + shift * GATE_PITCH - lane["VDD"]) < LATCH_STRAP_SPACE
            or abs(vss + TRACK_PITCH + shift * GATE_PITCH - lane["VSS"]) < LATCH_STRAP_SPACE
        ):
            shift += 1
        return shift

    @property
    def latch_ends(self) -> tuple[int, int]:
        """X span of the latch row with its row ends: filler, cell(s), filler, tap, filler."""
        x0 = self.latch_x - END_CPP * GATE_PITCH
        fill = 3 * END_CPP + self.latch_tap_shift
        return x0, self.latch_x + self._latch_cells_width + fill * GATE_PITCH

    @property
    def latch_strap_xs(self) -> dict[str, int]:
        f = self.latch_ends[1] - END_CPP * GATE_PITCH
        return {"VSS": f + TRACK_PITCH, "VDD": f + 2 * TRACK_PITCH}

    def q_x(self, bit: int) -> int:
        return self.latch_x + self.latch_row.q_x(bit)

    def channel_source_x(self, line: str) -> int:
        """X of the column a channel line climbs from: its latch's output, or
        the controller's ``EVAL``."""
        if line == "EVAL":
            return self.control_pin_x("EVAL")
        return self.q_x(int(line[3:-1]))

    def join_bottom(self, line: str) -> int:
        """Bottom of `line`'s join column as the decoder draws it."""
        x = self.joins[line]
        return (
            min(self.pin_v3_y(pair, line, x) for pair in self.presence[line]) - V3_CAP
        )

    @cached_property
    def latch_tracks(self) -> dict[str, int]:
        """The channel track of each channel net, by name."""
        result = self._compute_latch_tracks()
        lowest = min(
            self.pin_v3_y(pair, line, x)
            for (pair, line) in self.segments
            for x in self._pair_pins[pair][line]
        )
        if result and lowest - max(result.values()) < M4_PITCH:
            raise ValueError("the latch channel runs into the decoder's M4")
        return result

    @property
    def channel_track_y(self) -> dict[str, int]:
        """The channel track of every channel net."""
        return self.latch_tracks

    @cached_property
    def sense_lane(self) -> RomLaneSpec:
        """The read leaves and bitline routes in the lane beside the bottom array."""
        if not self.sense:
            raise ValueError("this ROM has no sense lane (sense=False)")
        return self._lane(right_x=self.right_x)

    @cached_property
    def top_sense_lane(self) -> RomLaneSpec:
        """The top bank's sense lane (``banks == 2``, ``sense=True``).

        Starts ``2 * FIN_PITCH`` (54 nm) above `top_array_y` so row 0's M2
        landings stay clear of the top array's VSS M2 bar (`M2.S.2`).
        """
        if self.banks != 2 or not self.sense:
            raise ValueError("top_sense_lane requires banks=2 and sense=True")
        return self._top_lane_of(
            self.top_half,
            right_x=self.right_x,
            y_origin=self.top_array_y + 2 * FIN_PITCH,
            array_y=self.top_array_y,
        )

    @cached_property
    def _min_lane(self) -> RomLaneSpec:
        """Cached narrowest bottom sense lane (``right_x=None``)."""
        return self._lane_of(self.half, None)

    @cached_property
    def _top_min_lane(self) -> RomLaneSpec:
        """Cached narrowest top sense lane at ``array_y=0`` (for width sizing)."""
        return self._top_lane_of(self.top_half, None, y_origin=2 * FIN_PITCH, array_y=0)

    def _lane(self, right_x: int | None = None) -> RomLaneSpec:
        """The bottom sense lane, at `right_x` or at its narrowest."""
        if right_x is None:
            return self._min_lane
        return self._lane_of(self.half, right_x)

    def _lane_of(self, half: RomArraySpec, right_x: int | None = None) -> RomLaneSpec:
        return _shared_lane(
            half,
            right_x=right_x,
            vt=self.effective_periph_vt,
            sample=self.sample,
            register=self.register,
            keeper=self.keeper,
            evaluation_keeper=self.evaluation_keeper,
            replica=self.control,
            far_replica=self.far_replica,
            q_labels=not self.edge_pins,
            mux=self.mux,
            selective_precharge=self.selective_precharge,
            skew_sense=self.skew_sense,
            taper_sample=self.taper_sample,
            compact_latch=self.compact_latch,
        )

    def _top_lane_of(
        self,
        half: RomArraySpec,
        right_x: int | None = None,
        *,
        y_origin: int = 2 * FIN_PITCH,
        array_y: int = 0,
    ) -> RomLaneSpec:
        return _shared_lane(
            half,
            right_x=right_x,
            vt=self.effective_periph_vt,
            sample=self.sample,
            register=self.register,
            keeper=self.keeper,
            evaluation_keeper=self.evaluation_keeper,
            replica=False,
            q_labels=not self.edge_pins,
            mux=self.mux,
            selective_precharge=self.selective_precharge,
            skew_sense=self.skew_sense,
            taper_sample=self.taper_sample,
            compact_latch=self.compact_latch,
            y_origin=y_origin,
            array_y=array_y,
            flip_bitlines=True,
            bit_offset=self.bot_bits,
            bitline_names=("BLLT", "BLRT"),
        )

    def wordline_x(self, word: int) -> int:
        """X of physical wordline `word`'s M3, in either half."""
        self.cells.wordline_x(word)  # range check
        n = self.half.words
        if word >= n:
            return self.right_x + self.half.wordline_x(word - n)
        return self.half.wordline_x(word)

    @cached_property
    def _left_slot_span(self) -> tuple[int, int]:
        k, n = self.interleave, self.half.words
        lo = min(self.slot_x(r) for r in range(k))
        hi = max(self.slot_x(n - k + r) for r in range(k)) + self.slot_width
        return lo, hi

    def side_span(self, side: int) -> tuple[int, int]:
        """X span of one half's slots, 0 left and 1 right, as `slots_span`."""
        lo, hi = self._left_slot_span
        shift = self.right_x if side else 0
        return lo + shift, hi + shift

    @property
    def slots_span(self) -> tuple[int, int]:
        """X span of every row's slots, once the shorter rows are padded.

        Each pair's slots stand two words, 3 CPP, right of the pair below's,
        so a row is padded with at most ``3 * (pairs - 1)`` CPP of filler on
        either side.
        """
        k, words = self.interleave, self.wl_words
        lo = min(self.slot_x(r) for r in range(k))
        hi = max(self.slot_x(words - k + r) for r in range(k)) + self.slot_width
        return lo, hi

    @cached_property
    def rows_span(self) -> tuple[int, int]:
        """X span of every row: predecoders, joins, slots and end cells."""
        lo, hi = self.slots_span
        if not self.lane:
            lo = self.pre_x(0)
        return lo - 3 * END_CPP * GATE_PITCH, hi + 2 * END_CPP * GATE_PITCH

    def fills(self, row: int) -> list[tuple[int, int]]:
        """X spans of `row` between its slots, predecoders and row ends.

        Rows are padded to `slots_span`; with the lane each half's slots end
        in filler up to the predecoders, which covers the join columns.  The
        filler leaves room for `lane_tap_x`'s tap.
        """
        k, sw = self.interleave, self.slot_width
        xs = [self.slot_x(w) for w in range(row, self.wl_words, k)]
        lo, hi = self.slots_span
        if not self.lane:
            spans = [(self.join_x0, xs[0]), (xs[-1] + sw, hi)]
        else:
            m = self.half.words // k
            left_lane = [(xs[m - 1] + sw, self.pre_x(0))]
            if self.left_lane_tap_x is not None:
                ltap = self.left_lane_tap_x
                left_lane = [
                    (xs[m - 1] + sw, ltap),
                    (ltap + END_CPP * GATE_PITCH, self.pre_x(0)),
                ]
            lane = [(self.pre_x(self.pre_columns), xs[m])]
            if self.lane_tap_x is not None:
                tap = self.lane_tap_x
                lane = [
                    (self.pre_x(self.pre_columns), tap),
                    (tap + END_CPP * GATE_PITCH, xs[m]),
                ]
            if self.inset_cpp is not None and row < 6:
                left, right = self.control_window
                end = END_CPP * GATE_PITCH
                start, stop = lane[-1]
                # Leave a tap on each cut well and at least one legal filler
                # between that tap and the previous cell on either side.
                if left - start < 2 * end or stop - right < 2 * end:
                    raise ValueError(
                        f"controller inset does not fit the filler in decoder row {row}"
                    )
                lane[-1:] = [(start, left - end), (right + end, stop)]
            spans = [
                (lo, xs[0]),
                *left_lane,
                *lane,
                (xs[-1] + sw, hi),
            ]
        return [(x0, x1) for x0, x1 in spans if x1 > x0]

    @property
    def strap_xs(self) -> dict[str, tuple[int, int]]:
        """X of the left and right M3 strap of each supply.

        They stand on the outer filler at each row end, which has no M2 of its
        own, a track apart from each other and from its edges.  VSS is the
        outer one.
        """
        lo, hi = self.rows_span
        return {
            "VSS": (lo + TRACK_PITCH, hi - TRACK_PITCH),
            "VDD": (lo + 2 * TRACK_PITCH, hi - 2 * TRACK_PITCH),
        }

    @property
    def supply_rails(self) -> list[tuple[int, str]]:
        """``(y, net)`` of every row's M1 rail, bottom to top, shared ones once."""
        rails = set()
        for row in range(self.interleave):
            for y, net in self.nand.rails:
                local = self.row_height - y if row % 2 else y
                rails.add((self.row_y(row) + local, net))
        return sorted(rails)

    # ── Slot geometry, in slot coordinates (row unflipped) ────────────────────
    @property
    def inverter_x(self) -> int:
        return self.word_slot.inverter_x

    @property
    def nand_y_x(self) -> int:
        return self.word_slot.nand_y_x

    @property
    def link_y(self) -> int:
        return self.word_slot.link_y

    @property
    def out_via(self) -> tuple[int, int]:
        return self.word_slot.out_via

    @property
    def _b_tie_x(self) -> tuple[int, int]:
        return self.word_slot._b_tie_x

    def wordline_local(self, parity: int) -> int:
        return self.word_slot.wordline_local(parity)

    def wordline_tracks(self, parity: int) -> list[int]:
        return self.word_slot.wordline_tracks(parity)

    def stubs(self, parity: int) -> dict[str, int]:
        return self.word_slot.stubs(parity)

    def slot_x(self, word: int) -> int:
        """Left edge of `word`'s slot, on the gate grid."""
        return self.wordline_x(word) - self.wordline_local(word % 2)

    def pin_y(
        self, row: int, pin: Literal["A", "B", "I", "Y"], *, predecode: bool = False
    ) -> int:
        """Y of `pin`'s V2 in `row`, in decoder coordinates.

        ``I`` is an inverter slot's input, ``Y`` a slot's output.
        """
        slot = self.pre_slot if predecode else self.word_slot
        local = {
            "A": slot.nand.seam_y,
            "B": slot.nand.tie_ys["B"],
            "I": slot.link_y,
            "Y": slot.out_via[1],
        }[pin]
        y0 = self.row_y(row)
        return y0 + local if row % 2 == 0 else y0 + self.row_height - local

    @property
    def macro_name(self) -> str:
        """``build_rom``'s default name: this shape's, whatever its contents."""
        return f"rom_{self.cell_name.removeprefix('rom_decoder_')}"

    @property
    def cell_name(self) -> str:
        tag = ""
        identity = (
            self.cell_fins,
            self.rows,
            self.effective_gap,
            self.nand_fingers,
            self.driver_fingers,
            self.predecoder_nand_fingers,
            self.predecoder_driver_fingers,
        )
        if identity != (((3, 3),) * 4, ((3, 3),), MIN_GAP, 2, 2, 2, 2):
            tag = "_" + sha256(repr(identity).encode()).hexdigest()[:12]
        if self.predecoder_placement is not None:
            placement = tuple(
                (p.gate.out, p.pair, p.row, p.column) for p in self.predecoder_placement
            )
            tag += "_p" + sha256(repr(placement).encode()).hexdigest()[:12]
        mesh_tag = ""
        if self.m5_mesh:
            mesh_tag = (
                "_mesh"
                if self.m5_mesh_pitch_um == 10.0
                else f"_mesh{self.m5_mesh_pitch_um:g}".replace(".", "p")
            )
        periph_vt_tag = (
            ""
            if self.periph_vt is None or self.periph_vt == self.array.bitcell.vt
            else f"_p{self.periph_vt}"
        )
        skew_tag = "_sk" if self.skew_sense else ""
        seq_tag = f"_seq{self.shift_delay}" if self.sequential else ""
        if self.seq_drive_fingers is not None:
            seq_tag += f"_drv{self.seq_drive_fingers}"
        if self.sample_m3 != 18:
            seq_tag += f"_smp{self.sample_m3}"
        seq_tag += "_sd" if self.sequential and self.stacked_timers else ""
        if (
            self.sequential
            and self.control_row.rows != self._sequential_control_rows[0]
        ):
            seq_tag += f"_r{self.control_row.rows}"
        if self.inset_cpp is not None:
            seq_tag += f"_inset{self.inset_cpp}"
        if self.far_replica:
            seq_tag += "_far"
        if self.ready_delay:
            seq_tag += f"_rd{self.ready_delay}"
        if self.hold_eval:
            seq_tag += "_held"
        if self.taper_sample:
            seq_tag += "_tg2_li2" if self.compact_latch else "_tg2"
        pre_tag = (
            f"_pre{self.precharge_fingers}"
            if self.control
            and self.precharge_fingers is not None
            and self.precharge_fingers != self.control_fingers
            else ""
        )
        fold_tag = ""
        if not self.sequential and self.control:
            # Tag the rows a default build would not use, as given or chosen.
            latch_rows = self.effective_latch_rows if self.latch else 1
            if latch_rows != 1:
                fold_tag += f"_lr{latch_rows}"
            if self.control_row.rows != self._default_control_rows(latch_rows):
                fold_tag += f"_cr{self.control_row.rows}"
            if self.control_row.stacked_done:
                fold_tag += "_sd"
        elif self.latch and self.effective_latch_rows != 1:
            fold_tag = f"_lr{self.effective_latch_rows}"
        return (
            f"rom_decoder_{self.array.cell_name.removeprefix('rom_array_')}"
            f"{'_shield_shifted' if self.bitline_isolation else ''}"
            f"{'' if self.mux == 1 else f'_m{self.mux}'}"
            f"{'' if self.banks == 1 else f'_b{self.banks}'}"
            f"_k{self.interleave}_a{self.pa_bits}{'' if self.predecode else '_np'}"
            f"{'' if self.lane else '_edge'}{'_e' if self.enable else ''}"
            f"{'_l' if self.latch else ''}"
            f"{'_s' if self.sense else ''}{'_q' if self.sample else ''}"
            f"{'r' if self.register else ''}{'k' if self.keeper else ''}"
            f"{f'_c{self.control_fingers}' if self.control else ''}{pre_tag}{fold_tag}"
            f"{f'_ft{self.done_delay}' if self.flow_through else ''}{'_ack' if self.sample_feedback else ''}"
            f"{f'_sp{self.prech_delay}' if self.selective_precharge else ''}"
            f"{'_ce' if self.chip_enable else ''}{'_cp' if self.ce_paced else ''}"
            f"{seq_tag}{'_pins' if self.edge_pins else ''}"
            f"{mesh_tag}{periph_vt_tag}{skew_tag}{tag}"
            f"{'_weak_pre36' if self.evaluation_keeper else ''}"
        )


def _new_cell(lib: Any, name: str) -> Any:
    gdspy = require_gdspy()
    if lib is None:
        return gdspy.Cell(name, exclude_from_current=True)
    return lib.new_cell(name)


def _shared(lib: Any, name: str, build: Any) -> Any:
    if lib is not None and name in lib.cells:
        return lib.cells[name]
    return build()


def _square(cell: Any, layer: str, x: float, y: float) -> None:
    box(cell, layer, x - HALF, y - HALF, x + HALF, y + HALF)


def _label(cell: Any, text: str, metal: str, origin: tuple[float, float]) -> None:
    if metal in PIN_LAYERS:
        layer, texttype = PIN_LAYERS[metal]
    else:
        pin = LAYERS[f"{metal}_PIN"]
        layer, texttype = pin["layer"], pin["datatype"]
    cell.add(require_gdspy().Label(text, origin, layer=layer, texttype=texttype))


def _span(xs: list[int]) -> tuple[int, int]:
    """An M4 segment over V3s at `xs`, its ends out on `SEGMENT_GRID`."""
    x0 = (min(xs) - SEGMENT_END) // SEGMENT_GRID * SEGMENT_GRID
    x1 = -(-(max(xs) + SEGMENT_END) // SEGMENT_GRID) * SEGMENT_GRID
    return x0, x1


def _clear_tip_touches(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """`spans` on consecutive M4 tracks, lengthened so no two tips on
    neighbouring tracks touch corner to corner (M4.S.3).  A tip that meets
    the track below's opposite tip moves out one `SEGMENT_GRID`, so the two
    run alongside for 48 nm (M4.S.5); only the upper segment grows, so a
    change can only ripple upward.  The tracks must hold nothing else."""
    out = list(spans)
    for i in range(1, len(out)):
        (a0, a1), (b0, b1) = out[i - 1], out[i]
        if b0 == a1:
            b0 -= SEGMENT_GRID
        if b1 == a0:
            b1 += SEGMENT_GRID
        out[i] = (b0, b1)
    return out


def _fits(taken: list[list[tuple[int, int]]], track: int, x0: int, x1: int) -> bool:
    """Whether ``[x0, x1]`` is free on `track` (M4.S.2) and touches no tip of
    a segment on the next track corner to corner (M4.S.3)."""
    if any(x0 < b + SEGMENT_GRID and a < x1 + SEGMENT_GRID for a, b in taken[track]):
        return False
    for t in (track - 1, track + 1):
        if 0 <= t < len(taken) and any(x0 == b or x1 == a for a, b in taken[t]):
            return False
    return True


def _fits_track(
    taken: dict[int, list[Any]],
    track: int,
    pitch: int,
    a0: int,
    a1: int,
    ignore: Any = None,
) -> bool:
    """Same-track and adjacent-track 48 nm-grid clearance for M4, M5 or M6."""
    for item in taken.get(track, ()):
        if item is ignore:
            continue
        b0, b1 = item
        if a0 < b1 + SEGMENT_GRID and b0 < a1 + SEGMENT_GRID:
            return False
    for nb in (track - pitch, track + pitch):
        for item in taken.get(nb, ()):
            if item is ignore:
                continue
            b0, b1 = item
            if a0 == b1 or a1 == b0:
                return False
    return True


def _via_clear(
    vias: dict[int, list[int]], x: int, y: int, width: int, height: int, space: int
) -> bool:
    """Euclidean corner-to-corner clearance for V4 or V5 (`V4.S.2`, `V5.S.2`)."""
    for vx in (x - M5_PITCH, x, x + M5_PITCH):
        for vy in vias.get(vx, ()):
            gx = max(0, abs(x - vx) - width)
            gy = max(0, abs(y - vy) - height)
            if math.hypot(gx, gy) < space:
                return False
    return True


def _spacer(spec: RomDecoderSpec | _SlotSpec, lib: Any) -> Any:
    """One gate-pitch (54 nm) abutting filler cell matching `spec.stack`.

    Used on either side of an in-slot 2-CPP N-well tap so the adjacent logic
    diffusion keeps its 46 nm implant enclosure (`NSELECT/PSELECT.ACTIVE.EN.1`)
    and 92 nm active separation (`ACTIVE.S.2A`) without widening the slot.
    """
    stack = spec.stack
    vt_tag = "" if stack.vt == "rvt" else f"_{stack.vt}"
    name = f"spacer_fin_{stack.code}_1cpp{vt_tag}"

    def build() -> Any:
        cell = _new_cell(lib, name)
        width = GATE_PITCH
        half_m1 = M1_WIDTH / 2
        half_gate = GATE_WIDTH / 2
        half_cut = DEVICE_GATE_CUT_HEIGHT / 2
        half_rail = LI_RAIL_HEIGHT / 2
        for band in stack.bands():
            box(cell, band.implant, 0, band.y0, width, band.y1)
            if band.in_nwell:
                box(cell, "NWELL", 0, band.y0, width, band.y1)
        if vt_layer := VT_LAYERS[stack.vt]:
            box(cell, vt_layer, 0, 0, width, stack.height)
        for y_fin in stack.fin_grid_ys:
            box(cell, "FIN", 0, y_fin, width, y_fin + FIN_WIDTH)
        x_gate = GATE_PITCH // 2
        box(
            cell,
            "GATE",
            x_gate - half_gate,
            -POLY_OVERHANG,
            x_gate + half_gate,
            stack.height + POLY_OVERHANG,
        )
        for y_rail, _ in stack.rails:
            box(cell, "GATE_CUT", 0, y_rail - half_cut, width, y_rail + half_cut)
            box(cell, "LIG", 0, y_rail - half_rail, width, y_rail + half_rail)
            box(cell, "M1", 0, y_rail - half_m1, width, y_rail + half_m1)
        for y_seam in stack.seam_ys:
            box(cell, "GATE_CUT", 0, y_seam - half_cut, width, y_seam + half_cut)
        for row, y0 in enumerate(stack.row_ys[:-1]):
            box(cell, "BOUNDARY", 0, y0, width, stack.row_ys[row + 1])
        return cell

    return _shared(lib, name, build)


def _tap(spec: RomDecoderSpec | _SlotSpec, lib: Any) -> Any:
    support = RowSupportSpec(stack=spec.stack, kind="tap", width_cpp=END_CPP)
    return _shared(
        lib,
        support.cell_name,
        lambda: build_row_support(support, lib=lib, draw_pin_labels=False),
    )


def _slot(
    spec: _SlotSpec,
    kind: Literal["and", "inv"],
    tracks: dict[str, int],
    width: int,
    name: str,
    lib: Any,
    *,
    tapped: bool = False,
) -> Any:
    """A NAND, driver and filler (or, for ``inv``, filler, driver and filler),
    routed up to M2 and a V2 on each pin's M3 track in `tracks`."""

    def build() -> Any:
        gdspy = require_gdspy()
        inv = _shared(
            lib,
            spec.inverter.cell_name,
            lambda: build_inverter(spec.inverter, lib=lib, draw_pin_labels=False),
        )
        cell = _new_cell(lib, name)
        x_inv = spec.inverter_x
        if kind == "and":
            nand = _shared(
                lib,
                spec.nand.cell_name,
                lambda: build_nand(spec.nand, lib=lib, draw_pin_labels=False),
            )
            cell.add(gdspy.CellReference(nand, (0, 0)))
        else:
            cell.add(gdspy.CellReference(_filler(spec, lib, x_inv // GATE_PITCH)))
        cell.add(gdspy.CellReference(inv, (x_inv, 0)))
        x_fill = x_inv + spec.inverter.width
        fill_cpp = (width - x_fill) // GATE_PITCH
        if tapped:
            assert fill_cpp >= IN_SLOT_TAP_MIN_FILLER_CPP
            cell.add(gdspy.CellReference(_spacer(spec, lib), (x_fill, 0)))
            cell.add(gdspy.CellReference(_tap(spec, lib), (x_fill + GATE_PITCH, 0)))
            rem_cpp = fill_cpp - 1 - END_CPP
            x_rem = x_fill + (1 + END_CPP) * GATE_PITCH
            if rem_cpp == 1:
                cell.add(gdspy.CellReference(_spacer(spec, lib), (x_rem, 0)))
            else:
                cell.add(gdspy.CellReference(_filler(spec, lib, rem_cpp), (x_rem, 0)))
        else:
            cell.add(gdspy.CellReference(_filler(spec, lib, fill_cpp), (x_fill, 0)))

        y, x_in = spec.link_y, x_inv + spec.inverter.input_gate_x
        _square(cell, "V1", x_in, y)
        if kind == "and":
            # NAND Y -> driver input.
            x_y = spec.nand_y_x
            _square(cell, "V1", x_y, y)
            box(cell, "M2", x_y - PAD, y - HALF, x_in + PAD, y + HALF)
        else:
            # The driver's input, from its track on the same M2 row.
            x_i = tracks["I"]
            box(cell, "M2", x_i - PAD, y - HALF, x_in + PAD, y + HALF)
            _square(cell, "V2", x_i, y)

        # Driver output -> its M3 track.
        (x_out, y_out), x_wl = spec.out_via, tracks["Y"]
        _square(cell, "V1", x_out, y_out)
        box(cell, "M2", x_out - PAD, y_out - HALF, x_wl + PAD, y_out + HALF)
        _square(cell, "V2", x_wl, y_out)
        if kind == "inv":
            return cell

        # A: a V1 over the seam V0 of its pad, an M2 pad to its stub's V2.
        x_a, y_a = spec.nand.pad_gate_xs("A")[0], spec.nand.seam_y
        _square(cell, "V1", x_a, y_a)
        lo, hi = sorted((x_a, tracks["A"]))
        # Grow a short pad away from the link above it, toward the cell edge.
        box(
            cell,
            "M2",
            min(lo - PAD, hi + PAD - MIN_PAD),
            y_a - HALF,
            hi + PAD,
            y_a + HALF,
        )
        _square(cell, "V2", tracks["A"], y_a)
        # B: its V2 lands on the NAND's own M2 tie, which may need lengthening.
        y_b = spec.nand.tie_ys["B"]
        b_lo, b_hi = spec._b_tie_x
        box(
            cell,
            "M2",
            min(b_lo, tracks["B"] - PAD),
            y_b - HALF,
            max(b_hi, tracks["B"] + PAD),
            y_b + HALF,
        )
        _square(cell, "V2", tracks["B"], y_b)
        return cell

    return _shared(lib, name, build)


def _word_slot(
    spec: RomDecoderSpec, parity: int, lib: Any, *, tapped: bool = False
) -> Any:
    """One word's AND gate, its output on the word's own wordline track."""
    tracks = {**spec.stubs(parity), "Y": spec.wordline_local(parity)}
    name = f"{spec.cell_name}_slot{parity}{'_tap' if tapped else ''}"
    return _slot(
        spec.word_slot, "and", tracks, spec.slot_width, name, lib, tapped=tapped
    )


def _pre_slot(spec: RomDecoderSpec, kind: str, row: int, lib: Any) -> Any:
    name = f"{spec.cell_name}_pre_{kind}{row}"
    return _slot(
        spec.pre_slot, kind, spec.pre_tracks[row], spec.pre_slot_width, name, lib
    )  # type: ignore[arg-type]


def _stub_span(y_pin: int, y_rail: int) -> tuple[int, int]:
    """Y span of the M3 from a pin's V2 at `y_pin` to a V3 at `y_rail`."""
    lo = min(y_pin - CAP, y_rail - V3_CAP)
    hi = max(y_pin + CAP, y_rail + V3_CAP)
    if hi - lo < MIN_STUB:
        grow = MIN_STUB - (hi - lo)
        lo, hi = lo - grow // 2, hi + grow - grow // 2
    return lo, hi


def _stub(
    cell: Any, x: int, y_pin: int, y_rail: int, span: tuple[int, int] | None = None
) -> None:
    """M3 from a pin's V2 at `y_pin` to a V3 on the M4 rail at `y_rail`."""
    lo, hi = span or _stub_span(y_pin, y_rail)
    box(cell, "M3", x - HALF, lo, x + HALF, hi)
    box(cell, "V3", x - HALF, y_rail - _HALF_M4, x + HALF, y_rail + _HALF_M4)


def _overlap_corners(stubs: list[list[int]]) -> None:
    """Stretch stubs on neighbouring tracks that nearly meet end to end.

    A predecoder column's two rows put stubs one track apart (the upper B
    beside the lower A), and two such stubs that miss each other in Y face
    corner to corner, closer than M3.S.6's 20 nm.  The lower one is carried
    up to run alongside the upper for `M3_RUN` instead, which M3.S.1 allows.
    Each stub is ``[x, lo, hi, y_pin, y_rail]``.
    """
    for a in stubs:
        for b in stubs:
            if a is b or abs(a[0] - b[0]) >= TRACK_PITCH + HALF or a[2] > b[1]:
                continue
            if b[1] - a[2] < M3_CORNER:
                a[2] = b[1] + M3_RUN


def _filler(spec: RomDecoderSpec | _SlotSpec, lib: Any, cpp: int) -> Any:
    support = RowSupportSpec(stack=spec.stack, kind="filler", width_cpp=cpp)
    return _shared(
        lib,
        support.cell_name,
        lambda: build_row_support(support, lib=lib, draw_pin_labels=False),
    )


def _end(spec: RomDecoderSpec, lib: Any, kinds: tuple[str, ...]) -> list[Any]:
    cells = []
    for kind in kinds:
        support = RowSupportSpec(stack=spec.stack, kind=kind, width_cpp=END_CPP)  # type: ignore[arg-type]
        cells.append(
            _shared(
                lib,
                support.cell_name,
                lambda support=support: build_row_support(
                    support, lib=lib, draw_pin_labels=False
                ),
            )
        )
    return cells


def build_rom_decoder(
    spec: RomDecoderSpec, *, name: str | None = None, lib: Any = None
) -> Any:
    """Draw the decoder in array coordinates and return the gdspy Cell.

    It is drawn where it sits, `spec.effective_gap` above `spec.array`: each wordline's
    M3 lands on `RomArraySpec.wordline_x` and runs down across the gap to the
    array's top edge, where the array's own M3 wordline begins.
    """
    gdspy = require_gdspy()
    cell = _new_cell(lib, name or spec.cell_name)
    left = _end(spec, lib, ("filler", "tap", "filler"))
    right = _end(spec, lib, ("tap", "filler"))
    end_w = END_CPP * GATE_PITCH
    h = spec.row_height
    x_left, x_right = spec.rows_span[0], spec.slots_span[1]
    gates = {(p.pair, p.row, p.column): p.gate for p in spec.predecoder}
    pre_stubs: dict[tuple[int, int], list[list[int]]] = {}

    for row in range(spec.interleave):
        y0 = spec.row_y(row)
        flip = row % 2 == 1
        y_ref = y0 + h if flip else y0

        def put(item: Any, x: int, y_ref: int = y_ref, flip: bool = flip) -> None:
            cell.add(gdspy.CellReference(item, (x, y_ref), x_reflection=flip))

        words = range(row, spec.wl_words, spec.interleave)
        xs = [spec.slot_x(w) for w in words]
        slot = _word_slot(spec, row % 2, lib)
        tapped_words = spec.slot_tap_words
        slot_tap = _word_slot(spec, row % 2, lib, tapped=True) if tapped_words else None
        for w, x in zip(words, xs):
            put(slot_tap if w in tapped_words else slot, x)
        # Filler under the join columns, and to pad every row to one span.
        for x0, x1 in spec.fills(row):
            put(_filler(spec, lib, (x1 - x0) // GATE_PITCH), x0)
        for i, support in enumerate(left):
            put(support, x_left + i * end_w)
        for i, support in enumerate(right):
            put(support, x_right + i * end_w)
        if spec.left_lane_tap_x is not None:
            put(left[1], spec.left_lane_tap_x)
        if spec.lane_tap_x is not None:
            put(left[1], spec.lane_tap_x)
        if spec.inset_cpp is not None and row < 6:
            opening, closing = spec.control_window
            put(left[1], opening - end_w)
            put(left[1], closing)

        for w, x in zip(words, xs):
            # The wordline: from its V2 down to the bottom array's top edge
            # (and, with banks=2, up to the x-reflected top array's bottom edge).
            y_v2 = spec.pin_y(row, "Y")
            x_wl = spec.wordline_x(w)
            y_wl_top = spec.top_array_y if spec.banks == 2 else y_v2 + CAP
            box(cell, "M3", x_wl - HALF, spec.cells.height, x_wl + HALF, y_wl_top)
            # A and B: M3 stubs up or down to a V3 on their M4 rail or drop pad.
            stubs = spec.stubs(w % 2)
            for pin, line in zip(("A", "B"), spec.lines(w)):
                if spec.sequential and pin == "B" and row // 2 == 2:
                    # Pair 2's B V2 lands directly on the continuous vertical COARSE<g> M3 bar.
                    continue
                x_s = x + stubs[pin]
                _stub(
                    cell,
                    x_s,
                    spec.pin_y(row, pin),
                    spec.pin_v3_y(row // 2, line, x_s),
                )

        # Predecoder gates, each pin on an M3 stub to its line's M4 rail or drop pad.
        pair, half = divmod(row, 2)
        for column in range(spec.pre_columns):
            x = spec.pre_x(column)
            gate = gates.get((pair, half, column))
            if gate is None:
                put(_filler(spec, lib, spec.pre_slot_width // GATE_PITCH), x)
                continue
            put(_pre_slot(spec, gate.kind, half, lib), x)
            for pin, line in spec.pre_pins(gate):
                y_pin = spec.pin_y(row, pin, predecode=True)  # type: ignore[arg-type]
                x_s = x + spec.pre_tracks[half][pin]
                y_v3 = spec.pin_v3_y(pair, line, x_s)
                pre_stubs.setdefault((pair, column), []).append(
                    [x_s, *_stub_span(y_pin, y_v3), y_pin, y_v3]
                )
    for stubs in pre_stubs.values():
        _overlap_corners(stubs)
        for x_s, lo, hi, y_pin, y_rail in stubs:
            _stub(cell, x_s, y_pin, y_rail, (lo, hi))

    # Between pairs the two VSS rails' gate cuts would face across 10 nm
    # (GCUT.S.3); one cut spans the gap instead.
    half_cut = DEVICE_GATE_CUT_HEIGHT // 2
    x0, x1 = spec.rows_span
    for pair in range(1, spec.pairs):
        below, above = 2 * pair - 1, 2 * pair
        y_below = spec.row_y(below) + spec.row_height
        spans = [(x0, x1)]
        if spec.inset_cpp is not None:
            opening, closing = spec.control_window
            spans = [(x0, opening), (closing, x1)]
        for start, stop in spans:
            box(
                cell,
                "GATE_CUT",
                start,
                y_below - half_cut,
                stop,
                spec.row_y(above) + half_cut,
            )

    # M4/M6 horizontal segments, M6 via stacks, and M3 join columns across pairs.
    labelled = set()
    layers = spec.segment_layers
    drops = spec.m6_drops
    for (pair, line), (y, x0, x1) in sorted(spec.segments.items()):
        layer = layers[pair, line]
        if layer == "M4":
            box(cell, "M4", x0, y - _HALF_M4, x1, y + _HALF_M4)
            if line in spec.joins:
                x = spec.joins[line]
                box(cell, "V3", x - HALF, y - _HALF_M4, x + HALF, y + _HALF_M4)
            if (
                line[:2] in ("PA", "PB", "A<", "FE")
                or line.startswith("FINE<")
                or line == "EVAL"
            ) and line not in labelled:
                labelled.add(line)
                _label(cell, line, "M4", (x0 + V3_M4_ENCLOSURE, y))
        else:
            box(cell, "M6", x0, y - _HALF_M6, x1, y + _HALF_M6)
            seg_drops = drops[pair, line]
            for x_m3, y4, pad_x0, pad_x1, x_m5, m5_y0, m5_y1 in seg_drops:
                box(cell, "M4", pad_x0, y4 - _HALF_M4, pad_x1, y4 + _HALF_M4)
                box(
                    cell,
                    "V4",
                    x_m5 - _HALF_M5,
                    y4 - _HALF_M4,
                    x_m5 + _HALF_M5,
                    y4 + _HALF_M4,
                )
                box(cell, "M5", x_m5 - _HALF_M5, m5_y0, x_m5 + _HALF_M5, m5_y1)
                box(
                    cell,
                    "V5",
                    x_m5 - _HALF_M5,
                    y - _HALF_M6,
                    x_m5 + _HALF_M5,
                    y + _HALF_M6,
                )
            if line in spec.joins:
                x = spec.joins[line]
                y_v3 = spec.pin_v3_y(pair, line, x)
                box(cell, "V3", x - HALF, y_v3 - _HALF_M4, x + HALF, y_v3 + _HALF_M4)
            if (
                line[:2] in ("PA", "PB", "A<", "FE")
                or line.startswith("FINE<")
                or line == "EVAL"
            ) and line not in labelled:
                labelled.add(line)
                _, y4, pad_x0, _, _, _, _ = seg_drops[0]
                _label(cell, line, "M4", (pad_x0 + V3_M4_ENCLOSURE, y4))
    for line, x in spec.joins.items():
        ys = [spec.pin_v3_y(pair, line, x) for pair in spec.presence[line]]
        y_lo = min(ys) - V3_CAP
        y_hi = max(max(ys) + V3_CAP, y_lo + MIN_STUB)
        box(cell, "M3", x - HALF, y_lo, x + HALF, y_hi)
    if spec.sequential:
        # Vertical M3 COARSE<g> drops spanning Pairs 0..3 up to coarse_drop_y.
        y_drop = spec.coarse_drop_y
        for g in range(spec.coarse_stages):
            xc = spec.x_coarse(g)
            line = f"COARSE<{g}>"
            ys_c = [spec.pin_v3_y(p, line, xc) for p in (0, 1, 3)]
            y_lo = min(ys_c) - V3_CAP
            box(cell, "M3", xc - HALF, y_lo, xc + HALF, y_drop + V3_CAP)
            for yp in (*ys_c, y_drop):
                box(cell, "V3", xc - HALF, yp - _HALF_M4, xc + HALF, yp + _HALF_M4)
            _label(cell, line, "M3", (xc, spec.y0 + spec.row_height))
    for w in range(spec.wl_words):
        x = spec.wordline_x(w)
        _label(cell, f"WL<{w}>", "M3", (x, spec.y0 + HALF))
    for y, net in spec.supply_rails:
        _label(cell, net, "M1", (spec.rows_span[0] + HALF, y))
    _supply_grid(spec, cell)
    return cell


def _supply_grid(spec: RomDecoderSpec, cell: Any) -> None:
    """M3 VDD and VSS straps at both row ends.

    Each strap takes a V1, an M2 pad and a V2 on every rail of its net.  The
    VSS straps run on down across the gap to the array's top edge, where
    `build_rom` ties them to the array.
    """
    rails = spec.supply_rails
    top = spec.cells.height
    for net, xs in spec.strap_xs.items():
        ys = [y for y, n in rails if n == net]
        y_lo = top if net == "VSS" else min(ys)
        y_hi = spec.top_array_y if (spec.banks == 2 and net == "VSS") else max(ys)
        for x in xs:
            box(cell, "M3", x - HALF, y_lo - CAP, x + HALF, y_hi + CAP)
            for y in ys:
                _square(cell, "V1", x, y)
                box(cell, "M2", x - PAD, y - HALF, x + PAD, y + HALF)
                _square(cell, "V2", x, y)
            _label(cell, net, "M3", (x, (y_lo + y_hi) / 2))


def _tie_array_vss(spec: RomDecoderSpec, cell: Any) -> None:
    """An M2 bar along the array's top edge, from VSS strap to VSS strap.

    A V1 lands it on each tile's VSS column, carried up past the edge for the
    via's end-cap; the decoder's bottom rail stays at least 31 nm clear above.
    """
    top = spec.cells.height
    vss = spec.strap_xs["VSS"]
    box(cell, "M2", min(vss) - PAD, top - HALF, max(vss) + PAD, top + HALF)
    for x in vss:
        _square(cell, "V2", x, top)
    bitcell = spec.half.bitcell
    for x_half in spec.half_xs:
        for t in range(spec.half.tiles):
            x_s = x_half + t * bitcell.width + bitcell.sd_xs["S"]
            box(cell, "M1", x_s - HALF, top - HALF, x_s + HALF, top + CAP)
            _square(cell, "V1", x_s, top)


def _tie_top_array_vss(spec: RomDecoderSpec, cell: Any) -> None:
    """An M2 bar along the x-reflected top array's bottom edge (`top_array_y`)."""
    y_bar = spec.top_array_y
    vss = spec.strap_xs["VSS"]
    box(cell, "M2", min(vss) - PAD, y_bar - HALF, max(vss) + PAD, y_bar + HALF)
    for x in vss:
        _square(cell, "V2", x, y_bar)
    bitcell = spec.top_half.bitcell
    for x_half in spec.half_xs:
        for t in range(spec.top_half.tiles):
            x_s = x_half + t * bitcell.width + bitcell.sd_xs["S"]
            box(cell, "M1", x_s - HALF, y_bar - CAP, x_s + HALF, y_bar + HALF)
            _square(cell, "V1", x_s, y_bar)


def _draw_array_vss_mesh(spec: RomDecoderSpec, cell: Any) -> None:
    """Periodic vertical M3 VSS risers on tile S columns across each array half."""
    for x_s, spans in spec.vss_mesh_columns:
        for y_lo, y_hi, v2_ys in spans:
            box(cell, "M3", x_s - HALF, y_lo, x_s + HALF, y_hi)
            for y_v2 in v2_ys:
                _square(cell, "V2", x_s, y_v2)


def build_rom(
    spec: RomDecoderSpec,
    programmed: Any = (),
    *,
    name: str | None = None,
    lib: Any = None,
) -> Any:
    """The array with its decoder on top (or centered between top & bottom banks),
    sharing every wordline's M3 and VSS.

    With the lane the array is two halves, each its own cell: the left one's
    bitlines ``BLL<b>`` leave its right edge and the right one's ``BLR<b>``
    its left edge, both into the lane.
    """
    gdspy = require_gdspy()
    sites = list(programmed)
    for word, bit in sites:
        if not (0 <= word < spec.array.words and 0 <= bit < spec.array.bits):
            raise IndexError(
                f"programmed site {(word, bit)} is outside "
                f"{spec.array.words} x {spec.array.bits}"
            )
    bot_sites: list[tuple[int, int]] = []
    top_sites: list[tuple[int, int]] = []
    for w, b in sites:
        bank, wl, phys_bit = spec.map_bank_site(w, b)
        (top_sites if bank else bot_sites).append((wl, phys_bit))
    if spec.control:
        bot_sites += [(w, spec.replica_bit) for w in range(spec.wl_words)]
    decoder = build_rom_decoder(spec, lib=lib)
    cell = _new_cell(lib, name or spec.macro_name)
    if spec.lane:
        n, half = spec.half.words, spec.half
        for side, (x, label, edge) in enumerate(
            ((0, "BLL", "right"), (spec.right_x, "BLR", "left"))
        ):
            array = build_rom_array(
                half,
                [(w - side * n, b) for w, b in bot_sites if (w >= n) == side],
                name=f"{cell.name}_{('left', 'right')[side]}",
                lib=lib,
                bitline=label,
                bitline_side=edge,  # type: ignore[arg-type]
                first_word=side * n,
            )
            cell.add(gdspy.CellReference(array, (x, 0)))
        if spec.banks == 2:
            top_half = spec.top_half
            y_ref = spec.top_array_y + top_half.height
            for side, (x, label, edge) in enumerate(
                ((0, "BLLT", "right"), (spec.right_x, "BLRT", "left"))
            ):
                array = build_rom_array(
                    top_half,
                    [(w - side * n, b) for w, b in top_sites if (w >= n) == side],
                    name=f"{cell.name}_top_{('left', 'right')[side]}",
                    lib=lib,
                    bitline=label,
                    bitline_side=edge,  # type: ignore[arg-type]
                    first_word=side * n,
                )
                cell.add(gdspy.CellReference(array, (x, y_ref), x_reflection=True))
    else:
        cell.add(gdspy.CellReference(build_rom_array(spec.cells, bot_sites, lib=lib)))
    cell.add(gdspy.CellReference(decoder))
    _tie_array_vss(spec, cell)
    if spec.banks == 2:
        _tie_top_array_vss(spec, cell)
    if spec.m5_mesh:
        _draw_array_vss_mesh(spec, cell)
    if spec.sense:
        lane = build_rom_lane(spec.sense_lane, top=spec.cells.height, lib=lib)
        cell.add(gdspy.CellReference(lane))
        _tie_lane_vdd(spec, cell)
    if spec.latch:
        _draw_address_latches(spec, cell, lib)
    if spec.sequential:
        _draw_seq_shift_and_control(spec, cell, lib)
        if spec.evaluation_keeper:
            for bank_lane in (spec.sense_lane, spec.top_sense_lane):
                x = bank_lane.prechn_x
                for lo, hi in spec.wide_prechn_spans(bank_lane):
                    box(cell, "M3", x - 18, lo, x + 18, hi)
        if spec.sample_m3 != 18:
            half_width = spec.sample_m3 // 2
            lanes = [spec.sense_lane]
            if spec.banks == 2:
                lanes.append(spec.top_sense_lane)
            for bank_lane in lanes:
                x = bank_lane.sample_x
                for lo, hi in spec.wide_sample_spans(bank_lane):
                    box(cell, "M3", x - half_width, lo, x + half_width, hi)
            x = spec.sense_lane.sense_x
            lo, hi = spec.wide_ack_span
            if hi > lo:
                box(cell, "M3", x - half_width, lo, x + half_width, hi)
        _draw_coarse_shift(spec, cell, lib)
    if spec.banks == 2 and spec.sense:
        top_lane = build_rom_lane(spec.top_sense_lane, top=spec.top_array_y, lib=lib)
        cell.add(gdspy.CellReference(top_lane))
        _tie_top_lane_vdd(spec, cell)
        _draw_bank_bridge(spec, cell)
    if spec.edge_pins:
        from .rom_pins import draw_macro_pins

        draw_macro_pins(spec, cell)
    return cell


def _draw_inset_control(
    spec: RomDecoderSpec, cell: Any, lib: Any, controller: Any
) -> None:
    """Place the controller over the channel, under the decoder's M4 and M6 wires."""
    gdspy = require_gdspy()
    cs = spec.control_row
    top = spec.y0 + 2 * FIN_PITCH + cs.height
    cell.add(gdspy.CellReference(controller, (spec.control_x, top), x_reflection=True))
    end = END_CPP * GATE_PITCH
    right = spec.control_x + cs.width
    for kind, x in (
        ("filler", spec.control_x - end),
        ("filler", right),
        ("tap", right + end),
        ("filler", right + 2 * end),
    ):
        support = RowSupportSpec(stack=cs.stack, kind=kind, width_cpp=END_CPP)
        item = _shared(
            lib,
            support.cell_name,
            lambda s=support: build_row_support(s, lib=lib, draw_pin_labels=False),
        )
        cell.add(gdspy.CellReference(item, (x, top), x_reflection=True))

    # The fourth decoder pair still spans the opening. Its M1 rails feed two
    # short M3 straps on the outer filler of the controller's mirrored stack.
    for i, net in enumerate(("VSS", "VDD"), 1):
        x = right + 2 * end + i * TRACK_PITCH
        rails = [top - y for y, name in cs.rails if name == net]
        feed = min(
            y for y, name in spec.supply_rails if y >= spec.row_y(6) and name == net
        )
        rails.append(feed)
        box(cell, "M3", x - HALF, min(rails) - CAP, x + HALF, max(rails) + CAP)
        for y in rails:
            _square(cell, "V1", x, y)
            box(cell, "M2", x - PAD, y - HALF, x + PAD, y + HALF)
            _square(cell, "V2", x, y)


def _draw_seq_shift_and_control(spec: RomDecoderSpec, cell: Any, lib: Any) -> None:
    """Bottom-gap ``FINE`` (+ optional ``YSEL``) walking-1 rings, sequential
    controller, supply straps, and M4 channel routing."""
    gdspy = require_gdspy()
    y = spec.latch_y
    fr_placed = replace(spec.fine_row, m4_y_origin=y)
    yr_placed = (
        replace(spec.ysel_row, m4_y_origin=y) if spec.ysel_row is not None else None
    )
    cs = spec.control_row
    inset = spec.inset_cpp is not None

    fine_cell = _shared(
        lib,
        fr_placed.cell_name,
        lambda: build_rom_shift_row(fr_placed, lib=lib, draw_pin_labels=False),
    )
    ysel_cell = (
        _shared(
            lib,
            yr_placed.cell_name,
            lambda: build_rom_shift_row(yr_placed, lib=lib, draw_pin_labels=False),
        )
        if yr_placed is not None
        else None
    )
    ctrl_cell = _shared(
        lib,
        cs.cell_name,
        lambda: build_rom_control_row(cs, lib=lib, draw_pin_labels=False),
    )

    row_stack_1 = RowStack(
        rows=((4, 4),), vt=spec.effective_periph_vt, band_height=SHIFT_BAND_HEIGHT
    )
    row_stack_2 = fr_placed.stack

    def support_2(kind: str, cpp: int) -> Any:
        s = RowSupportSpec(stack=row_stack_2, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
        return _shared(
            lib,
            s.cell_name,
            lambda: build_row_support(s, lib=lib, draw_pin_labels=False),
        )

    def support_1(kind: str, cpp: int) -> Any:
        s = RowSupportSpec(stack=row_stack_1, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
        return _shared(
            lib,
            s.cell_name,
            lambda: build_row_support(s, lib=lib, draw_pin_labels=False),
        )

    # Bottom 2 rows (rows 0..1): filler + FINE [+ filler + YSEL] + filler + CTRL[0..1] + right ends.
    cell.add(gdspy.CellReference(support_2("filler", END_CPP), (spec.latch_ends[0], y)))
    cell.add(gdspy.CellReference(fine_cell, (spec.fine_x, y)))
    if ysel_cell is not None and yr_placed is not None:
        x_after_fine = spec.fine_x + fr_placed.width
        cell.add(gdspy.CellReference(support_2("filler", 2), (x_after_fine, y)))
        cell.add(gdspy.CellReference(ysel_cell, (spec.ysel_x, y)))
    if inset:
        _draw_inset_control(spec, cell, lib, ctrl_cell)
        right_x = spec.shift_end_x
    else:
        cell.add(gdspy.CellReference(support_2("filler", 2), (spec.shift_end_x, y)))
        cell.add(gdspy.CellReference(ctrl_cell, (spec.control_x, y)))
        right_x = spec.control_x + cs.width
    right_fills = (
        ("filler", END_CPP + spec.latch_tap_shift),
        ("tap", END_CPP),
        ("filler", END_CPP),
    )
    xr = right_x
    for kind, cpp in right_fills:
        cell.add(gdspy.CellReference(support_2(kind, cpp), (xr, y)))
        xr += cpp * GATE_PITCH

    # If controller uses 3 rows, fill Row 2 over the 2-row shift rings and right ends.
    if cs.rows > 2 and not inset:
        row1_h = row_stack_1.height
        left_cpp = (spec.control_x - spec.latch_ends[0]) // GATE_PITCH
        for r in range(2, cs.rows):
            flip = bool(r % 2)
            y_r = y + r * row1_h + (row1_h if flip else 0)
            cell.add(
                gdspy.CellReference(
                    support_1("filler", left_cpp),
                    (spec.latch_ends[0], y_r),
                    x_reflection=flip,
                )
            )
            xr = right_x
            for kind, cpp in right_fills:
                cell.add(
                    gdspy.CellReference(
                        support_1(kind, cpp), (xr, y_r), x_reflection=flip
                    )
                )
                xr += cpp * GATE_PITCH

    # Supply straps on the outer right filler of the bottom-gap row stack.
    top_arr = spec.cells.height
    bottom_stack = fr_placed if inset else cs
    strap_hi = y + bottom_stack.height + CAP
    for net, xs in spec.latch_strap_xs.items():
        net_rails = [y + ry for ry, rn in bottom_stack.rails if rn == net]
        lo = top_arr - CAP if net == "VSS" else spec.vdd_stripe_y - V3_CAP
        box(cell, "M3", xs - HALF, lo, xs + HALF, strap_hi)
        for rail in net_rails:
            _square(cell, "V1", xs, rail)
            box(cell, "M2", xs - PAD, rail - HALF, xs + PAD, rail + HALF)
            _square(cell, "V2", xs, rail)
        if net == "VSS":
            _square(cell, "V2", xs, top_arr)
        else:
            y_s = spec.vdd_stripe_y
            box(cell, "V3", xs - HALF, y_s - _HALF_M4, xs + HALF, y_s + _HALF_M4)

    # Bottom-gap M4 channel routing.
    lane = spec.sense_lane
    tracks = spec.channel_track_y
    shift_top = y + fr_placed.height - M3_EDGE_LATCH

    def draw_m4_seg(net: str) -> int:
        tr = tracks[net]
        x0, x1 = spec._channel_span(net)
        box(cell, "M4", x0, tr - _HALF_M4, x1, tr + _HALF_M4)
        return tr

    def connect_up(x: int, y_start: int, tr: int) -> None:
        box(cell, "M3", x - HALF, y_start, x + HALF, tr + V3_CAP)
        box(cell, "V3", x - HALF, tr - _HALF_M4, x + HALF, tr + _HALF_M4)

    def connect_down(x: int, tr: int, y_end: int) -> None:
        box(cell, "M3", x - HALF, tr - V3_CAP, x + HALF, y_end)
        box(cell, "V3", x - HALF, tr - _HALF_M4, x + HALF, tr + _HALF_M4)

    def connect_control(net: str, track: int) -> None:
        x = spec.control_pin_x(net)
        if inset:
            connect_down(x, track, spec.control_terminal_y)
        else:
            connect_up(x, spec.control_terminal_y, track)

    # 1. Sense-lane <-> controller signals (SAMPLE, READY, PRECHN/PRECH_SELN, SAMPLE_ACKB, YSEL*).
    tr_s = draw_m4_seg("SAMPLE")
    connect_control("SAMPLE", tr_s)
    connect_up(lane.sample_x, lane.height, tr_s)

    tr_r = draw_m4_seg("READY")
    connect_control("READY", tr_r)
    h5 = M5_WIDTH // 2
    box(cell, "V4", lane.ready_x - h5, tr_r - h5, lane.ready_x + h5, tr_r + h5)
    box(cell, "M5", lane.ready_x - h5, lane.height, lane.ready_x + h5, tr_r + V4_CAP)

    if spec.selective_precharge:
        tr_p = draw_m4_seg("PRECH_SELN")
        connect_control("PRECH_SELN", tr_p)
        connect_up(lane.prech_seln_x, lane.height, tr_p)
    else:
        tr_p = draw_m4_seg("PRECHN")
        connect_control("PRECHN", tr_p)
        connect_up(lane.prechn_x, lane.height, tr_p)

    if spec.sample_feedback:
        x_fb, yf = lane.sense_x, lane.feedback_y
        box(
            cell,
            "M2",
            x_fb - PAD,
            yf - HALF,
            lane.sample_x + GATE_PITCH + PAD,
            yf + HALF,
        )
        box(cell, "V2", x_fb - HALF, yf - HALF, x_fb + HALF, yf + HALF)
        tr_fb = draw_m4_seg("SAMPLE_ACKB")
        connect_control("SAMPLE_ACKB", tr_fb)
        connect_up(x_fb, yf - PAD, tr_fb)

    if spec.mux > 1:
        assert yr_placed is not None
        for way in range(spec.mux):
            net = f"YSEL<{way}>"
            tr_y = draw_m4_seg(net)
            connect_control(net, tr_y)
            connect_up(lane.ysel_x(way), lane.height, tr_y)

            qnet = f"YSEL_Q<{way}>"
            tr_q = draw_m4_seg(qnet)
            connect_up(spec.ysel_x + yr_placed.q_top_x(way), shift_top, tr_q)
            connect_control(qnet, tr_q)

        tr_ym = draw_m4_seg("YSEL_M<0>")
        connect_up(spec.ysel_x + yr_placed.m_x(0), shift_top, tr_ym)
        connect_control("YSEL_M<0>", tr_ym)

        tr_p1 = draw_m4_seg("PHI1")
        connect_control("PHI1", tr_p1)
        connect_up(spec.ysel_x + yr_placed.p1_x, shift_top, tr_p1)

        tr_p2 = draw_m4_seg("PHI2")
        connect_control("PHI2", tr_p2)
        connect_up(spec.ysel_x + yr_placed.p2_x, shift_top, tr_p2)

        tr_fp1 = draw_m4_seg("FPHI1")
        connect_control("FPHI1", tr_fp1)
        connect_up(spec.fine_x + fr_placed.p1_x, shift_top, tr_fp1)

        tr_fp2 = draw_m4_seg("FPHI2")
        connect_control("FPHI2", tr_fp2)
        connect_up(spec.fine_x + fr_placed.p2_x, shift_top, tr_fp2)
    else:
        tr_p1 = draw_m4_seg("PHI1")
        connect_control("PHI1", tr_p1)
        connect_up(spec.fine_x + fr_placed.p1_x, shift_top, tr_p1)

        tr_p2 = draw_m4_seg("PHI2")
        connect_control("PHI2", tr_p2)
        connect_up(spec.fine_x + fr_placed.p2_x, shift_top, tr_p2)

    # FINE_M<0> -> controller
    tr_fm = draw_m4_seg("FINE_M<0>")
    connect_up(spec.fine_x + fr_placed.m_x(0), shift_top, tr_fm)
    connect_control("FINE_M<0>", tr_fm)

    # PTR_RSTN, CPHI1, CPHI2: bottom-gap sources + upward riser to coarse_row (banks=1).
    tr_rst = draw_m4_seg("PTR_RSTN")
    connect_control("PTR_RSTN", tr_rst)
    connect_up(spec.fine_x + fr_placed.rstn_x, shift_top, tr_rst)
    if yr_placed is not None:
        connect_up(spec.ysel_x + yr_placed.rstn_x, shift_top, tr_rst)
    if spec.banks == 1:
        connect_down(spec.coarse_clk_x("PTR_RSTN"), tr_rst, spec.coarse_y)

    for cnet in ("CPHI1", "CPHI2", *COARSE_RETURNS):
        tr_c = draw_m4_seg(cnet)
        connect_control(cnet, tr_c)
        if spec.banks == 1:
            connect_down(spec.coarse_clk_x(cnet), tr_c, spec.coarse_y)

    # Upward channel lines into Pairs 0..3: EVAL and FINE<0..7> (FINE<7> also feeds controller).
    tr_ev = draw_m4_seg("EVAL")
    connect_control("EVAL", tr_ev)
    connect_down(spec.joins["EVAL"], tr_ev, spec.join_bottom("EVAL"))

    for r in range(spec.interleave):
        fnet = f"FINE<{r}>"
        tr_f = draw_m4_seg(fnet)
        connect_up(spec.fine_x + fr_placed.q_top_x(r), shift_top, tr_f)
        if r == spec.interleave - 1:
            connect_control("FINE<7>", tr_f)
        connect_down(spec.joins[fnet], tr_f, spec.join_bottom(fnet))

    for pin in ("CLK", "RESETN", "CE", "REWIND"):
        _label(cell, pin, "M3", (spec.control_pin_x(pin), spec.control_label_y))


def _draw_coarse_shift(spec: RomDecoderSpec, cell: Any, lib: Any) -> None:
    """Array-wide 2-row ``COARSE<0..G-1>`` shift register, outer supply ties,
    and vertical connections down to Pairs 0..3 (direct M4 jog for ``banks=1``;
    M5 drops across the top array + M5 clock bridges for ``banks=2``)."""
    gdspy = require_gdspy()
    cy = spec.coarse_y
    cx0 = spec.coarse_x0
    cr_placed = replace(spec.coarse_row, m4_y_origin=cy)
    coarse_cell = _shared(
        lib,
        cr_placed.cell_name,
        lambda: build_rom_shift_row(cr_placed, lib=lib, draw_pin_labels=False),
    )
    cell.add(gdspy.CellReference(coarse_cell, (cx0, cy)))

    def support(kind: str, cpp: int) -> Any:
        s = RowSupportSpec(stack=cr_placed.stack, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
        return _shared(
            lib,
            s.cell_name,
            lambda: build_row_support(s, lib=lib, draw_pin_labels=False),
        )

    # Left & right outer row ends matching decoder rows_span and strap_xs.
    x_left, x_right = spec.rows_span[0], spec.slots_span[1]
    end_w = END_CPP * GATE_PITCH
    cell.add(gdspy.CellReference(support("filler", END_CPP), (x_left, cy)))
    cell.add(gdspy.CellReference(support("tap", END_CPP), (x_left + end_w, cy)))
    left_in_cpp = (cx0 - (x_left + 2 * end_w)) // GATE_PITCH
    assert left_in_cpp >= 2, f"coarse left filler too narrow: {left_in_cpp} CPP"
    cell.add(
        gdspy.CellReference(support("filler", left_in_cpp), (x_left + 2 * end_w, cy))
    )

    x_coarse_end = cx0 + cr_placed.width
    right_in_cpp = (x_right - x_coarse_end) // GATE_PITCH
    assert right_in_cpp >= 2, f"coarse right filler too narrow: {right_in_cpp} CPP"
    cell.add(gdspy.CellReference(support("filler", right_in_cpp), (x_coarse_end, cy)))
    cell.add(gdspy.CellReference(support("tap", END_CPP), (x_right, cy)))
    cell.add(gdspy.CellReference(support("filler", END_CPP), (x_right + end_w, cy)))

    # Extend outer decoder VDD/VSS M3 straps straight up through coarse_row's rails.
    coarse_top = cy + cr_placed.height
    for net, xs in spec.strap_xs.items():
        net_rails = [cy + ry for ry, rn in cr_placed.rails if rn == net]
        dec_rails = [y_r for y_r, rn in spec.supply_rails if rn == net]
        y_start = (
            spec.top_array_y
            if (spec.banks == 2 and net == "VSS")
            else (
                spec.top_vdd_stripe_y
                if (spec.banks == 2 and net == "VDD")
                else max(dec_rails)
            )
        )
        for x in xs:
            box(cell, "M3", x - HALF, y_start, x + HALF, coarse_top + CAP)
            for rail in net_rails:
                _square(cell, "V1", x, rail)
                box(cell, "M2", x - PAD, rail - HALF, x + PAD, rail + HALF)
                _square(cell, "V2", x, rail)

    # Connect COARSE<0..G-1> from coarse_row bottom pins to x_coarse(g).
    y_drop = spec.coarse_drop_y
    if spec.banks == 1:
        for g in range(spec.coarse_stages):
            xc = spec.x_coarse(g)
            xq = spec.coarse_q_bot_x(g)
            box(cell, "M3", xq - HALF, y_drop - V3_CAP, xq + HALF, cy)
            box(cell, "V3", xq - HALF, y_drop - _HALF_M4, xq + HALF, y_drop + _HALF_M4)
            x0, x1 = _span([xc, xq])
            box(cell, "M4", x0, y_drop - _HALF_M4, x1, y_drop + _HALF_M4)
    else:
        y_top_jog = spec.top_coarse_jog_y
        m5_xs = spec.coarse_m5_xs
        for g in range(spec.coarse_stages):
            xc = spec.x_coarse(g)
            xq = spec.coarse_q_bot_x(g)
            xm5 = m5_xs[g]
            # Bottom jog at y_drop: x_coarse(g) (V3 already drawn by decoder) <-> xm5 (V4).
            bx0 = min(xc - SEGMENT_END, xm5 - V4_M4_CAP)
            bx1 = max(xc + SEGMENT_END, xm5 + V4_M4_CAP)
            bx0 -= bx0 % SEGMENT_GRID
            bx1 += -bx1 % SEGMENT_GRID
            box(cell, "M4", bx0, y_drop - _HALF_M4, bx1, y_drop + _HALF_M4)
            box(
                cell,
                "V4",
                xm5 - _HALF_M5,
                y_drop - _HALF_M4,
                xm5 + _HALF_M5,
                y_drop + _HALF_M4,
            )
            # Vertical M5 across top array.
            box(
                cell,
                "M5",
                xm5 - _HALF_M5,
                y_drop - V4_M5_CAP,
                xm5 + _HALF_M5,
                y_top_jog + V4_M5_CAP,
            )
            box(
                cell,
                "V4",
                xm5 - _HALF_M5,
                y_top_jog - _HALF_M4,
                xm5 + _HALF_M5,
                y_top_jog + _HALF_M4,
            )
            # Top jog at y_top_jog: xm5 <-> xq (V3) -> M3 up into coarse_row.
            tx0 = min(xq - SEGMENT_END, xm5 - V4_M4_CAP)
            tx1 = max(xq + SEGMENT_END, xm5 + V4_M4_CAP)
            tx0 -= tx0 % SEGMENT_GRID
            tx1 += -tx1 % SEGMENT_GRID
            box(cell, "M4", tx0, y_top_jog - _HALF_M4, tx1, y_top_jog + _HALF_M4)
            box(
                cell,
                "V3",
                xq - HALF,
                y_top_jog - _HALF_M4,
                xq + HALF,
                y_top_jog + _HALF_M4,
            )
            box(cell, "M3", xq - HALF, y_top_jog - V3_CAP, xq + HALF, cy)

        # M5 bridges for the coarse clocks, PTR_RSTN and the returns, from the
        # bottom-gap channel up to coarse_row, each on its own M4 track there.
        nets = sorted(
            spec.coarse_clk_bridge_nets, key=spec.top_coarse_clk_ys.__getitem__
        )
        spans = []
        for cnet in nets:
            xm5 = spec.bridge_m5_tracks[cnet][0]
            x_clk = spec.coarse_clk_x(cnet)
            cx_lo = min(x_clk - SEGMENT_END, xm5 - V4_M4_CAP)
            cx_hi = max(x_clk + SEGMENT_END, xm5 + V4_M4_CAP)
            spans.append((cx_lo - cx_lo % SEGMENT_GRID, cx_hi + -cx_hi % SEGMENT_GRID))
        for cnet, (cx_lo, cx_hi) in zip(nets, _clear_tip_touches(spans), strict=True):
            y_bot = spec.bot_bridge_tracks[cnet]
            y_top = spec.top_coarse_clk_ys[cnet]
            xm5 = spec.bridge_m5_tracks[cnet][0]
            x_clk = spec.coarse_clk_x(cnet)
            box(
                cell,
                "V4",
                xm5 - _HALF_M5,
                y_bot - _HALF_M4,
                xm5 + _HALF_M5,
                y_bot + _HALF_M4,
            )
            box(
                cell,
                "M5",
                xm5 - _HALF_M5,
                y_bot - V4_M5_CAP,
                xm5 + _HALF_M5,
                y_top + V4_M5_CAP,
            )
            box(
                cell,
                "V4",
                xm5 - _HALF_M5,
                y_top - _HALF_M4,
                xm5 + _HALF_M5,
                y_top + _HALF_M4,
            )
            box(cell, "M4", cx_lo, y_top - _HALF_M4, cx_hi, y_top + _HALF_M4)
            box(
                cell,
                "V3",
                x_clk - HALF,
                y_top - _HALF_M4,
                x_clk + HALF,
                y_top + _HALF_M4,
            )
            box(cell, "M3", x_clk - HALF, y_top - V3_CAP, x_clk + HALF, cy)


def _draw_address_latches(spec: RomDecoderSpec, cell: Any, lib: Any) -> None:
    """The latch row in the gap, its supplies, PRECHN, and the M4 channel to the joins.

    The row ends in ``filler tap filler`` like every other row, with an M3
    VSS and VDD strap on its outer filler: VSS lands on the array's VSS bar,
    VDD on the lane's VDD stripe.  ``PRECHN`` is the lane's column carried on
    up.  Each latch output climbs on M3 to its channel track, the M4 runs to
    the line's join column, and the join column comes down to meet it.
    """
    gdspy = require_gdspy()
    rs = spec.latch_row
    y = spec.latch_y
    row = _shared(
        lib,
        rs.cell_name,
        lambda: build_rom_address_latch_row(rs, lib=lib, draw_pin_labels=False),
    )

    def support(kind: str, cpp: int) -> Any:
        s = RowSupportSpec(stack=rs.stack, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
        return _shared(lib, s.cell_name, lambda: build_row_support(s, lib=lib))

    x = spec.latch_ends[0]
    fills = (
        ("filler", END_CPP),
        (row, 0),
        ("filler", END_CPP + spec.latch_tap_shift),
        ("tap", END_CPP),
        ("filler", END_CPP),
    )
    for item, cpp in fills:
        ref = support(item, cpp) if isinstance(item, str) else item
        cell.add(gdspy.CellReference(ref, (x, y)))
        x += rs.width if ref is row else cpp * GATE_PITCH
        if ref is row and spec.control:
            x += spec.control_row.width  # the controller's cell stands here

    if spec.control and spec.control_row.rows > rs.rows:
        one_row_stack = (
            rs.stack
            if rs.rows == 1
            else RowStack(
                rows=((rs.n_fins, rs.p_fins),),
                vt=rs.vt,
                band_height=rs.band_height,
            )
        )
        one_row_h = one_row_stack.height

        def support_1r(kind: str, cpp: int) -> Any:
            s = RowSupportSpec(stack=one_row_stack, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
            return _shared(lib, s.cell_name, lambda: build_row_support(s, lib=lib))

        left_cpp = END_CPP + rs.width // GATE_PITCH
        right_x = spec.control_x + spec.control_row.width
        right_fills = (
            ("filler", END_CPP + spec.latch_tap_shift),
            ("tap", END_CPP),
            ("filler", END_CPP),
        )
        for r in range(rs.rows, spec.control_row.rows):
            flip = bool(r % 2)
            y_r = y + r * one_row_h + (one_row_h if flip else 0)
            cell.add(
                gdspy.CellReference(
                    support_1r("filler", left_cpp),
                    (spec.latch_ends[0], y_r),
                    x_reflection=flip,
                )
            )
            xr = right_x
            for kind, cpp in right_fills:
                cell.add(
                    gdspy.CellReference(
                        support_1r(kind, cpp), (xr, y_r), x_reflection=flip
                    )
                )
                xr += cpp * GATE_PITCH

    top = spec.cells.height
    row_rails = (
        spec.control_row.rails
        if (spec.control and spec.control_row.rows >= rs.rows)
        else rs.rails
    )
    row_h = max(spec.control_row.height, rs.height) if spec.control else rs.height
    strap_hi = y + row_h + CAP
    for net, xs in spec.latch_strap_xs.items():
        net_rails = [y + ry for ry, rn in row_rails if rn == net]
        lo = top - CAP if net == "VSS" else spec.vdd_stripe_y - V3_CAP
        box(cell, "M3", xs - HALF, lo, xs + HALF, strap_hi)
        for rail in net_rails:
            _square(cell, "V1", xs, rail)
            box(cell, "M2", xs - PAD, rail - HALF, xs + PAD, rail + HALF)
            _square(cell, "V2", xs, rail)
        if net == "VSS":
            _square(cell, "V2", xs, top)
        else:
            y_s = spec.vdd_stripe_y
            box(cell, "V3", xs - HALF, y_s - _HALF_M4, xs + HALF, y_s + _HALF_M4)

    x_pre = spec.sense_lane.prechn_x
    if not spec.selective_precharge:
        box(cell, "M3", x_pre - HALF, spec.sense_lane.height, x_pre + HALF, y)

    q_top = y + rs.height - M3_EDGE_LATCH
    ctrl_top = y + row_h - M3_EDGE_LATCH
    if spec.control:
        _draw_controller(spec, cell, lib, ctrl_top, q_top)
    if spec.banks == 2 and spec.sense and not spec.selective_precharge:
        # Bring PRECHN (and SAMPLE when control=False) up from the latch/lane
        # to their bottom-gap M4 channel tracks for the vertical M5 bridge.
        for net, x_m3, y_bot_m3 in (
            ("PRECHN", x_pre, y),
            *(
                (("SAMPLE", spec.sense_lane.sample_x, spec.sense_lane.height),)
                if spec.sample and not spec.control
                else ()
            ),
        ):
            track = spec.channel_track_y[net]
            box(cell, "M3", x_m3 - HALF, y_bot_m3, x_m3 + HALF, track + V3_CAP)
            box(
                cell, "V3", x_m3 - HALF, track - _HALF_M4, x_m3 + HALF, track + _HALF_M4
            )
            x0, x1 = spec._channel_span(net)
            box(cell, "M4", x0, track - _HALF_M4, x1, track + _HALF_M4)
    for line in spec.channel_lines:
        track = spec.latch_tracks[line]
        xq, xj = spec.channel_source_x(line), spec.joins[line]
        src_top = ctrl_top if line == "EVAL" else q_top
        box(cell, "M3", xq - HALF, src_top, xq + HALF, track + V3_CAP)
        box(cell, "M3", xj - HALF, track - V3_CAP, xj + HALF, spec.join_bottom(line))
        x0 = min(xq, xj) - SEGMENT_END
        x1 = max(xq, xj) + SEGMENT_END
        x0 -= x0 % SEGMENT_GRID
        x1 += -x1 % SEGMENT_GRID
        box(cell, "M4", x0, track - _HALF_M4, x1, track + _HALF_M4)
        for xv in (xq, xj):
            box(cell, "V3", xv - HALF, track - _HALF_M4, xv + HALF, track + _HALF_M4)
    if not spec.edge_pins:
        for bit in range(spec.address_bits):
            dx, dy = rs.d_pin(bit)
            _label(
                cell,
                f"A<{bit}>",
                "M3",
                (spec.latch_x + dx, y + dy),
            )


def _draw_controller(
    spec: RomDecoderSpec, cell: Any, lib: Any, top: int, q_top: int
) -> None:
    """The controller at the latch row's end, and its routes.

    ``PRECHN`` reaches the latch row's own track on M2.  ``SAMPLE`` climbs to
    the channel's lowest track and comes down to the lane's ``SAMPLE`` column
    through the latch row's column 1, which carries nothing on M3.
    ``READY`` comes up from the replica on M5, over the latch row, to the
    next track, and down to the controller's pin.
    """
    gdspy = require_gdspy()
    rs, cs = spec.latch_row, spec.control_row
    y = spec.latch_y
    row = _shared(
        lib,
        cs.cell_name,
        lambda: build_rom_control_row(cs, lib=lib, draw_pin_labels=False),
    )
    cell.add(gdspy.CellReference(row, (spec.control_x, y)))
    y_pre = y + rs.levels["CKB"]
    x_last = spec.latch_x + rs.gate_x(rs.latches_per_row - 1, 3)
    box(cell, "M2", x_last, y_pre - HALF, spec.control_x + PAD, y_pre + HALF)
    lane = spec.sense_lane
    tracks = spec.channel_track_y
    if spec.banks == 2 and "PRECHN" in tracks:
        track = tracks["PRECHN"]
        xc = spec.control_pin_x("PRECHN")
        box(cell, "M3", xc - HALF, top, xc + HALF, track + V3_CAP)
        box(cell, "V3", xc - HALF, track - _HALF_M4, xc + HALF, track + _HALF_M4)
    for net in ("SAMPLE", "READY"):
        track = tracks[net]
        xc = spec.control_pin_x(net)
        x_far = lane.sample_x if net == "SAMPLE" else lane.ready_x
        box(cell, "M3", xc - HALF, top, xc + HALF, track + V3_CAP)
        box(cell, "V3", xc - HALF, track - _HALF_M4, xc + HALF, track + _HALF_M4)
        x0, x1 = spec._channel_span(net)
        box(cell, "M4", x0, track - _HALF_M4, x1, track + _HALF_M4)
        if net == "SAMPLE":
            box(cell, "V3", x_far - HALF, track - _HALF_M4, x_far + HALF,
                track + _HALF_M4)  # fmt: skip
            box(cell, "M3", x_far - HALF, lane.height, x_far + HALF, track + V3_CAP)
        else:
            h5 = M5_WIDTH // 2
            box(cell, "V4", x_far - h5, track - h5, x_far + h5, track + h5)
            box(cell, "M5", x_far - h5, lane.height, x_far + h5, track + V4_CAP)
    if spec.mux > 1:
        columns = [
            (f"YSEL<{way}>", lane.ysel_x(way), lane.height) for way in range(spec.mux)
        ]
        if spec.selective_precharge:
            columns.insert(0, ("PRECH_SELN", lane.prech_seln_x, lane.height))
        if spec.sample_feedback:
            # Tap the far row's inverted SAMPLE at its receiver. The empty M3
            # column immediately left of the mux controls returns it to DONE.
            x, yf = lane.sense_x, lane.feedback_y
            box(
                cell,
                "M2",
                x - PAD,
                yf - HALF,
                lane.sample_x + GATE_PITCH + PAD,
                yf + HALF,
            )
            box(cell, "V2", x - HALF, yf - HALF, x + HALF, yf + HALF)
            columns.append(("SAMPLE_ACKB", x, yf - PAD))
        for net, x_far, bottom in columns:
            track = tracks[net]
            xc = spec.control_pin_x(net)
            box(cell, "M3", xc - HALF, top, xc + HALF, track + V3_CAP)
            box(cell, "M3", x_far - HALF, bottom, x_far + HALF, track + V3_CAP)
            x0, x1 = spec._channel_span(net)
            box(cell, "M4", x0, track - _HALF_M4, x1, track + _HALF_M4)
            for xv in (xc, x_far):
                box(
                    cell,
                    "V3",
                    xv - HALF,
                    track - _HALF_M4,
                    xv + HALF,
                    track + _HALF_M4,
                )
        for idx in range(spec.mux_bits):
            net = f"AMUX<{idx}>"
            track = tracks[net]
            xq = spec.q_x(spec.mux_bit_offset + idx)
            xc = spec.control_pin_x(net)
            box(cell, "M3", xq - HALF, q_top, xq + HALF, track + V3_CAP)
            box(cell, "M3", xc - HALF, top, xc + HALF, track + V3_CAP)
            x0, x1 = spec._channel_span(net)
            box(cell, "M4", x0, track - _HALF_M4, x1, track + _HALF_M4)
            for xv in (xq, xc):
                box(
                    cell,
                    "V3",
                    xv - HALF,
                    track - _HALF_M4,
                    xv + HALF,
                    track + _HALF_M4,
                )
    for pin in ("CLK", "RESETN", *(("CE",) if spec.chip_enable else ())):
        _label(cell, pin, "M3", (spec.control_pin_x(pin), top - 9))


def _tie_lane_vdd(spec: RomDecoderSpec, cell: Any) -> None:
    """An M4 VDD stripe in the gap over the array, from VDD strap to VDD strap.

    The decoder's VDD straps come down to it, and so does the sense lane's;
    a V3 joins each.  It is the first M4 track over the array's top edge,
    under the VSS bar's M2, and its ends stand on the decoder's segment grid
    so that its tips meet the bottom pair's rails aligned or a grid apart
    (M4.S.4).
    """
    y = spec.vdd_stripe_y
    xs = [*spec.strap_xs["VDD"], spec.sense_lane.strap_xs["VDD"]]
    x0 = min(xs) - SEGMENT_END
    x1 = max(xs) + SEGMENT_END
    x0 -= x0 % SEGMENT_GRID
    x1 += -x1 % SEGMENT_GRID
    box(cell, "M4", x0, y - _HALF_M4, x1, y + _HALF_M4)
    for x in xs:
        box(cell, "V3", x - HALF, y - _HALF_M4, x + HALF, y + _HALF_M4)
    # The decoder's VDD straps start at its first VDD rail.
    first = min(y_rail for y_rail, net in spec.supply_rails if net == "VDD")
    for x in spec.strap_xs["VDD"]:
        box(cell, "M3", x - HALF, y - V3_CAP, x + HALF, first)
    x = spec.sense_lane.strap_xs["VDD"]
    box(cell, "M3", x - HALF, spec.sense_lane.height, x + HALF, y + V3_CAP)


def _tie_top_lane_vdd(spec: RomDecoderSpec, cell: Any) -> None:
    """An M4 VDD stripe in the top gap joining the decoder's VDD straps to the top lane's."""
    y = spec.top_vdd_stripe_y
    top_lane = spec.top_sense_lane
    xs = [*spec.strap_xs["VDD"], top_lane.strap_xs["VDD"]]
    x0 = min(xs) - SEGMENT_END
    x1 = max(xs) + SEGMENT_END
    x0 -= x0 % SEGMENT_GRID
    x1 += -x1 % SEGMENT_GRID
    box(cell, "M4", x0, y - _HALF_M4, x1, y + _HALF_M4)
    for x in xs:
        box(cell, "V3", x - HALF, y - _HALF_M4, x + HALF, y + _HALF_M4)
    last_vdd = max(y_rail for y_rail, net in spec.supply_rails if net == "VDD")
    for x in spec.strap_xs["VDD"]:
        box(cell, "M3", x - HALF, last_vdd, x + HALF, y + V3_CAP)
    x_top = top_lane.strap_xs["VDD"]
    box(cell, "M3", x_top - HALF, y - V3_CAP, x_top + HALF, top_lane.y_origin)


def _draw_bank_bridge(spec: RomDecoderSpec, cell: Any) -> None:
    """Bridge ``PRECHN``, ``SAMPLE`` and ``YSEL<0..M-1>`` vertically on parallel
    M5 straps across the central decoder from the bottom gap to the top lane."""
    bot_tracks = spec.bot_bridge_tracks
    top_tracks = spec.top_bridge_tracks
    bot_lane = spec.sense_lane
    top_lane_y = spec.top_sense_lane.y_origin
    for net in spec.lane_bridge_nets:
        xs_m5 = spec.bridge_m5_tracks[net]
        y_bot = bot_tracks[net]
        y_top = top_tracks[net]
        x_top_m3 = spec._top_bridge_col_x(net)
        if not (spec.latch or spec.sequential):
            # Bare dual-bank sense lane without latches: launch M3 -> V3 -> M4 in bottom gap.
            x_bot_m3 = bot_lane.prechn_x if net == "PRECHN" else bot_lane.sample_x
            box(
                cell,
                "M3",
                x_bot_m3 - HALF,
                bot_lane.height,
                x_bot_m3 + HALF,
                y_bot + V3_CAP,
            )
            box(
                cell,
                "V3",
                x_bot_m3 - HALF,
                y_bot - _HALF_M4,
                x_bot_m3 + HALF,
                y_bot + _HALF_M4,
            )
            bx0 = min(x_bot_m3 - SEGMENT_END, min(xs_m5) - V4_M4_CAP)
            bx1 = max(x_bot_m3 + SEGMENT_END, max(xs_m5) + V4_M4_CAP)
            bx0 -= bx0 % SEGMENT_GRID
            bx1 += -bx1 % SEGMENT_GRID
            box(cell, "M4", bx0, y_bot - _HALF_M4, bx1, y_bot + _HALF_M4)
        # Parallel bottom V4 -> vertical M5 bridges -> top V4 -> top M4 -> top V3 -> top lane M3.
        for x_m5 in xs_m5:
            box(
                cell,
                "V4",
                x_m5 - _HALF_M5,
                y_bot - _HALF_M4,
                x_m5 + _HALF_M5,
                y_bot + _HALF_M4,
            )
            box(
                cell,
                "M5",
                x_m5 - _HALF_M5,
                y_bot - V4_M5_CAP,
                x_m5 + _HALF_M5,
                y_top + V4_M5_CAP,
            )
            box(
                cell,
                "V4",
                x_m5 - _HALF_M5,
                y_top - _HALF_M4,
                x_m5 + _HALF_M5,
                y_top + _HALF_M4,
            )
        tx0, tx1 = spec._top_bridge_span(net)
        box(cell, "M4", tx0, y_top - _HALF_M4, tx1, y_top + _HALF_M4)
        box(
            cell,
            "V3",
            x_top_m3 - HALF,
            y_top - _HALF_M4,
            x_top_m3 + HALF,
            y_top + _HALF_M4,
        )
        box(cell, "M3", x_top_m3 - HALF, y_top - V3_CAP, x_top_m3 + HALF, top_lane_y)


# Spec fields a command line leaves for the spec to derive unless it gives
# them: the wordline drivers widen on tall or wide arrays, and a sequential
# macro's predecoder drivers scale with its wordlines.
CLI_DERIVED = ("driver_fingers", "predecoder_driver_fingers")


def main(argv: list[str] | None = None) -> None:
    """Write a ROM with its decoder: ``asap7-rom --array.words 64 --array.bits 8``.

    ``--pattern`` fills it: ``none``, ``all`` or ``checker`` bits set.
    """
    args = parse_spec(
        RomDecoderSpec,
        argv,
        description="Generate an ASAP7 NOR-ROM array with its wordline decoder.",
        hide=("predecoder_placement",),
        derived=CLI_DERIVED,
        options=(
            Option(
                "pattern",
                Literal["none", "all", "checker"],
                "checker",
                "Which bits to program.",
            ),
            Option(
                "auto_size",
                bool,
                False,
                "Size the four ROM cell roles from their routed RC loads.",
            ),
            Option(
                "auto_done_delay",
                bool,
                False,
                "Size the flow-through DONE timer for this geometry (the sequential default).",
            ),
            Option(
                "wl_load_ff",
                float | None,
                None,
                "Worst wordline total capacitance in fF; enables sizing and replaces the estimate.",
            ),
            Option(
                "stage_effort",
                float,
                4.0,
                "Target logical effort for automatic sizing.",
            ),
            Option(
                "search",
                bool,
                False,
                "Search decoder splits and shapes before writing the best GDS.",
            ),
            Option("pack", bool, False, "Optimize predecoder placement at this shape."),
            Option(
                "search_interleaves",
                tuple[int, ...] | None,
                None,
                "Decoder interleaves to search; default: current, 8 and 16.",
            ),
            Option(
                "search_straps",
                tuple[int, ...] | None,
                None,
                "Strap intervals to search; default: retain the current interval.",
            ),
            Option(
                "search_fins",
                tuple[int, ...] | None,
                None,
                "Bitcell fin counts to search; default: retain the current fin count.",
            ),
            Option(
                "search_muxes",
                tuple[int, ...] | None,
                None,
                "Bitline column mux ratios to search (1, 2, 4, 8); default: retain the current mux.",
            ),
            Option(
                "search_banks",
                tuple[int, ...] | None,
                None,
                "Vertical array bank counts to search (1, 2); default: retain the current banks.",
            ),
            Option(
                "packing_evaluations",
                int,
                64,
                "Maximum placement evaluations per shape, including the baseline.",
            ),
            Option("search_seed", int, 0, "Seed for reproducible placement search."),
            Option(
                "search_report",
                Path | None,
                None,
                "JSON search report; defaults to the GDS path with .search.json.",
            ),
            Option(
                "cdl",
                Path | None,
                None,
                "Also write the macro's flat CDL netlist here.",
            ),
            Option(
                "views",
                Path | None,
                None,
                "Also write the macro's LEF, Verilog and Liberty to "
                "this directory; turns on --edge_pins.",
            ),
            Option(
                "words",
                Path | None,
                None,
                "JSON array of unsigned word values to program; replaces --pattern. "
                "A 1 is a programmed bit, and reads back as 1.",
            ),
            Option(
                "package",
                Path | None,
                None,
                "Write the whole macro to this directory: GDS, CDL, views, the "
                "stable-named abstract and manifest.json; turns on --edge_pins "
                "and replaces --out, --cdl and --views.",
            ),
            Option("drc", bool, False, "Run gdscheck on the packaged macro."),
            Option("lvs", bool, False, "Run LVS of the packaged macro on its CDL."),
            Option(
                "characterize",
                Path | None,
                None,
                "Simulate the read and write a timing report here instead of "
                "a macro; its working files go beside it.  Needs --flow-through "
                "or --register; turns on --edge_pins.",
            ),
            Option(
                "corners",
                tuple[Literal["typical", "fast", "slow"], ...],
                ("typical", "fast", "slow"),
                "The corners --characterize measures.",
            ),
            Option("jobs", int, 6, "Simulations --characterize runs at a time."),
            Option(
                "resolution",
                float,
                10.0,
                "How closely --characterize brackets each limit, in ps.",
            ),
            Option(
                "osdi",
                Path | None,
                None,
                "BSIM-CMG's OSDI library for --characterize; compiled beside the "
                "report if absent.",
            ),
            Option(
                "timing",
                Path | None,
                None,
                "A report from --characterize: --package and --views take each "
                "measured corner's Liberty from it.",
            ),
            Option(
                "target_period_ps",
                float | None,
                None,
                "Clock period to meet, in ps: choose mux, banks and the "
                "periphery's VT and sense skew for the smallest macro whose "
                "Liberty meets it at --target-corner (50% duty); turns on "
                "--edge_pins.  Does not combine with --search, --pack or sizing.",
            ),
            Option(
                "target_corner",
                Literal["typical", "fast", "slow"],
                "slow",
                "The corner --target-period-ps is checked at.",
            ),
            Option(
                "plan_only",
                bool,
                False,
                "With --target-period-ps, print the plan as JSON and build "
                "nothing; exit 1 if the target cannot be met.",
            ),
            Option(
                "read_interval_cycles",
                int,
                1,
                "With --target-period-ps and --ce-paced: clock edges between "
                "reads (S); the read interval must fit S periods.",
            ),
            Option(
                "capture_cycles",
                int | None,
                None,
                "With --target-period-ps and --ce-paced: clock edges from a read "
                "to the one that captures Q (C); clk_q plus --capture-margin-ps "
                "must fit C periods.",
            ),
            Option(
                "capture_margin_ps",
                float,
                0.0,
                "What --capture-cycles leaves after clk_q, in ps: the capture "
                "path's wire, mux and setup.",
            ),
            Option(
                "carry_spacing_cycles",
                int | None,
                None,
                "With --sequential and --ce-paced: clock edges from a read "
                "whose shift carries, the last of each interleave * mux, to "
                "the next (at least S).  The other reads' interval must then "
                "fit S periods and only a carry read's this many.",
            ),
            Option(
                "check_carry_pacing",
                Path | None,
                None,
                "Simulate a walk through the first coarse carry on a "
                "--clock-period-ps clock, reads --read-interval-cycles edges "
                "apart and --carry-spacing-cycles after the one that carries, "
                "and write the result here instead of a macro; its working "
                "files go beside it.  Needs --sequential and --ce-paced.",
            ),
            Option(
                "clock_period_ps",
                float | None,
                None,
                "The clock --check-carry-pacing runs at, in ps.",
            ),
        ),
    )
    spec: RomDecoderSpec = args.spec
    if args.auto_done_delay and spec.flow_through:
        spec = replace(spec, done_delay=None)
    if any(
        path is not None
        for path in (
            args.views,
            args.package,
            args.characterize,
            args.check_carry_pacing,
        )
    ):
        # A macro that is placed or simulated has its pins at its edge.
        spec = replace(spec, edge_pins=True)
    sizing = None
    search = None
    target_plan = None
    sites: list[tuple[int, int]] | None = None
    size_options = (
        {"wl_load_fF": args.wl_load_ff, "stage_effort": args.stage_effort}
        if args.auto_size or args.wl_load_ff is not None
        else None
    )
    try:
        if args.target_period_ps is not None or args.plan_only:
            target_plan = _plan_target(args, spec, size_options)
            spec = target_plan.best.spec
            if args.plan_only:
                return
        if args.characterize is not None:
            import json

            from .rom_timing import characterize, default_osdi

            if not (spec.register or spec.flow_through):
                raise ValueError("--characterize needs --flow-through or --register")
            work = args.characterize.with_suffix(".work")
            osdi = args.osdi or default_osdi(work / "model")
            report = characterize(
                spec,
                args.corners,
                osdi,
                work,
                jobs=args.jobs,
                resolution=args.resolution,
            )
            args.characterize.parent.mkdir(parents=True, exist_ok=True)
            args.characterize.write_text(json.dumps(report, indent=2) + "\n")
            print(f"✓ {spec.macro_name} -> {args.characterize}")
            if report["failed"]:
                reasons = "; ".join(f"{c}: {r}" for c, r in report["failed"].items())
                raise SystemExit(f"error: corners failed: {reasons}")
            return
        if args.check_carry_pacing is not None:
            _check_carry_pacing(args, spec)
            return
        if args.timing is not None and args.package is None and args.views is None:
            raise ValueError("--timing is for --package or --views")
        if args.package is None and (args.drc or args.lvs):
            raise ValueError("--drc and --lvs check a macro written by --package")
        if args.package is not None and (
            args.out is not None or args.cdl is not None or args.views is not None
        ):
            raise ValueError("--package replaces --out, --cdl and --views")
        if args.search or args.pack:
            from .rom_search import (
                RomShapeSearch,
                optimize_rom_packing,
                search_rom_shapes,
            )

            if args.search:
                search = search_rom_shapes(
                    spec,
                    interleaves=args.search_interleaves,
                    strap_intervals=args.search_straps,
                    fins=args.search_fins,
                    muxes=args.search_muxes,
                    banks=args.search_banks,
                    packing_evaluations=args.packing_evaluations,
                    seed=args.search_seed,
                    sizing=size_options,
                )
            else:
                if (
                    args.search_interleaves is not None
                    or args.search_straps is not None
                    or args.search_fins is not None
                    or args.search_muxes is not None
                    or args.search_banks is not None
                ):
                    raise ValueError("shape choices require --search")
                packed = optimize_rom_packing(
                    spec,
                    evaluations=args.packing_evaluations,
                    seed=args.search_seed,
                    sizing=size_options,
                )
                search = RomShapeSearch(
                    (packed.selected,), (), args.search_seed, args.packing_evaluations
                )
            spec, sizing = search.best.spec, search.best.sizing
        elif (
            (args.search_report is not None and target_plan is None)
            or args.search_interleaves is not None
            or args.search_straps is not None
            or args.search_fins is not None
            or args.search_muxes is not None
            or args.search_banks is not None
        ):
            raise ValueError("search options require --search or --pack")
        elif size_options is not None:
            from .rom_sizing import size_rom_decoder

            sizing = size_rom_decoder(spec, **size_options)
            spec = sizing.spec
        if args.words is not None:
            import json

            from .rom_package import sites_from_words

            sites = sites_from_words(json.loads(args.words.read_text()), spec)
    except (OSError, TypeError, ValueError) as exc:
        import sys

        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    array = spec.array
    every = [(w, b) for w in range(array.words) for b in range(array.bits)]
    if sites is None:
        sites = {
            "none": [],
            "all": every,
            "checker": [(w, b) for w, b in every if (w + b) % 2],
        }[args.pattern]
    failed = False
    if args.package is not None:
        from .rom_package import rom_image_name, write_rom_package

        failed = write_rom_package(
            spec,
            sites,
            args.package,
            drc=args.drc,
            lvs=args.lvs,
            timing=args.timing,
            target=(
                None
                if target_plan is None
                else {
                    "period_ps": target_plan.target_period_ps,
                    "corner": target_plan.corner,
                    **_paced_target(args),
                }
            ),
        )
        top_name, out = rom_image_name(spec, sites), args.package / "macro.gds"
        print(f"✓ {top_name} -> {args.package / 'manifest.json'}")
    else:
        cell, out = write_gds(lambda lib: build_rom(spec, sites, lib=lib), args.out)
        top_name = cell.name
        print(f"✓ {top_name} -> {out}")
    if args.cdl is not None:
        from .rom_netlist import rom_macro_ports, write_rom_macro_cdl

        args.cdl.parent.mkdir(parents=True, exist_ok=True)
        with args.cdl.open("w") as file:
            write_rom_macro_cdl(spec, sites, name=top_name, file=file)
        print(f"  CDL -> {args.cdl}: pins {' '.join(rom_macro_ports(spec))}")
    if args.views is not None:
        from .rom_timing import load_report
        from .rom_views import rom_macro_views

        args.views.mkdir(parents=True, exist_ok=True)
        measured = load_report(args.timing, spec) if args.timing else None
        for filename, text in rom_macro_views(spec, sites, cell, measured).items():
            (args.views / filename).write_text(text)
            print(f"  view -> {args.views / filename}")
    if search is not None:
        import json

        report_path = args.search_report or out.with_suffix(".search.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = search.report()
        report["gds"] = {"path": str(out), "cell": top_name}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"  search: {len(search.candidates)} feasible shapes, {len(search.rejected)} rejected; "
            f"array/decoder envelope {search.best.metrics.area_um2:.3f} um² -> {report_path}"
        )
    if target_plan is not None:
        import json

        report_path = args.search_report or (
            args.package / "target.json"
            if args.package is not None
            else out.with_suffix(".target.json")
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = target_plan.report()
        report["gds"] = {"path": str(out), "cell": top_name}
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"  target plan -> {report_path}")
    if sizing is not None:
        print(sizing.summary())
    print(
        f"  {array.words} words x {array.bits} bits; decoder {spec.interleave} rows, "
        f"{spec.pa_bits}+{spec.address_bits - spec.pa_bits} predecode bits, "
        f"{spec.pair_rails} rails per pair, {spec.height} nm tall"
    )
    if spec.predecode:
        print(
            f"  predecoders: {len(spec.predecoder)} gates in {spec.pre_columns} "
            f"columns, {len(spec.joins)} join columns; address pins "
            f"A<0>..A<{spec.address_bits - 1}>"
        )
    if spec.lane:
        lane = spec.right_x - spec.half.width
        print(
            f"  center lane: {lane} nm between the halves, words "
            f"0..{spec.half.words - 1} | {spec.half.words}..{array.words - 1}; "
            f"bitlines BLL<b> | BLR<b>"
        )
    if failed:
        import json

        assert args.package is not None
        manifest = json.loads((args.package / "manifest.json").read_text())
        problems = []
        target = manifest.get("target")
        if target is not None and not target["met"]:
            problems.append(
                f"the macro needs {target['required_period_ps']:g} ps at "
                f"{target['corner']}, over its {target['period_ps']:g} ps clock target"
            )
        checks = manifest["artifacts"]["macro"]
        drc = checks.get("drc")
        if (isinstance(drc, dict) and drc) or checks.get("lvs") in (
            "failed",
            "timed_out",
        ):
            problems.append("ROM physical checks failed")
        raise SystemExit(
            "; ".join(problems or ["ROM checks failed"])
            + "; see manifest.json and reports"
        )


def _paced_target(args: Any) -> dict[str, Any]:
    """A paced clock target's extra terms from ``--read-interval-cycles`` and
    ``--capture-cycles``, as `write_rom_package` takes them."""
    out: dict[str, Any] = {}
    if args.read_interval_cycles != 1:
        out["read_interval_cycles"] = args.read_interval_cycles
    if args.capture_cycles is not None:
        out["capture_cycles"] = args.capture_cycles
        out["capture_margin_ps"] = args.capture_margin_ps
    out |= _carry_spacing(args)
    return out


def _carry_spacing(args: Any) -> dict[str, Any]:
    """``--carry-spacing-cycles``, where given, as a keyword."""
    if args.carry_spacing_cycles is None:
        return {}
    return {"carry_spacing_cycles": args.carry_spacing_cycles}


def _check_carry_pacing(args: Any, spec: RomDecoderSpec) -> None:
    """Check carry and corner-specific replica races at the reader's clock."""
    import json

    from ..verification.stack import WIRE_CORNER
    from .rom_self_timed import check_self_timed
    from .rom_timing import circuit_digest, default_osdi

    if args.clock_period_ps is None:
        raise ValueError("--check-carry-pacing needs --clock-period-ps")
    if not (spec.sequential and spec.ce_paced):
        raise ValueError("--check-carry-pacing needs --sequential and --ce-paced")
    every = args.read_interval_cycles
    carry_every = (
        every if args.carry_spacing_cycles is None else args.carry_spacing_cycles
    )
    if every < 1 or carry_every < every:
        raise ValueError(
            "--carry-spacing-cycles must be at least --read-interval-cycles, "
            f"which is at least 1: got {carry_every} and {every}"
        )
    work = args.check_carry_pacing.with_suffix(".work")
    osdi = args.osdi or default_osdi(work / "model")

    check = check_self_timed(
        spec, osdi, work, period=args.clock_period_ps, every=every,
        capture=every if args.capture_cycles is None else args.capture_cycles,
        carry_every=carry_every, corners=args.corners, jobs=args.jobs,
    )
    corners = {}
    for group in check["groups"]:
        wire = group["wire_corner"]
        for name, walk in group["carry"].items():
            key = name if wire == WIRE_CORNER else f"{name}_{wire}"
            errors = list(walk["errors"])
            for case in group["cases"]:
                if case["corner"] == name and not case["passed"]:
                    errors.extend(f"{case['sigma']} sigma: {e}" for e in case["errors"])
            corners[key] = {
                **walk,
                "wire_corner": wire,
                "passed": walk["passed"] and not errors,
                "errors": errors,
            }
    report = {
        "macro": spec.macro_name,
        "circuit_sha256": circuit_digest(spec),
        "clock_period_ps": args.clock_period_ps,
        "read_interval_cycles": every,
        "carry_spacing_cycles": carry_every,
        "carry_period": spec.interleave * spec.mux,
        "corners": corners,
        "self_timed": check,
        "passed": check["passed"],
    }
    args.check_carry_pacing.parent.mkdir(parents=True, exist_ok=True)
    args.check_carry_pacing.write_text(json.dumps(report, indent=2) + "\n")
    failed = [corner for corner, result in corners.items() if not result["passed"]]
    mark = "✗" if failed else "✓"
    print(
        f"{mark} {spec.macro_name}: a carry walk at {args.clock_period_ps:g} ps, "
        f"reads {every} edges apart and {carry_every} after a carry "
        f"-> {args.check_carry_pacing}"
    )
    if failed:

        def reason(result: dict[str, Any]) -> str:
            if result["errors"]:
                return result["errors"][0]
            return f"SAMPLE pulsed {result['samples']} times in {result['reads']} reads"

        reasons = "; ".join(f"{c}: {reason(corners[c])}" for c in failed)
        raise SystemExit(f"error: corners failed: {reasons}")


def _plan_target(args: Any, spec: RomDecoderSpec, size_options: Any) -> Any:
    """Choose `spec`'s shape for ``--target-period-ps``; print it, and with
    ``--plan-only`` print the plan as JSON.  An unmet target exits 1 with the
    fastest shape and the most words that would meet it."""
    import json
    import sys

    from .rom_search import RomTargetError, max_words_for_target, plan_rom_target

    if args.target_period_ps is None:
        raise ValueError("--plan-only needs --target-period-ps")
    if args.search or args.pack or size_options is not None:
        raise ValueError(
            "--target-period-ps chooses the shape itself: it does not combine "
            "with --search, --pack, --auto-size or --wl-load-ff"
        )
    paced = _paced_target(args)
    carry = _carry_spacing(args)
    max_clk_q = (
        None
        if "capture_cycles" not in paced
        else paced["capture_cycles"] * args.target_period_ps - args.capture_margin_ps
    )
    try:
        plan = plan_rom_target(
            spec, args.target_period_ps, corner=args.target_corner, jobs=args.jobs,
            read_interval_cycles=args.read_interval_cycles, max_clk_q_ps=max_clk_q,
            **carry,
        )  # fmt: skip
    except RomTargetError as exc:
        words = max_words_for_target(
            replace(spec, array=replace(spec.array, words=spec.array.words // 2)),
            args.target_period_ps,
            corner=args.target_corner,
            jobs=args.jobs,
            read_interval_cycles=args.read_interval_cycles,
            max_clk_q_ps=max_clk_q,
            **carry,
        ) if spec.array.words >= 32 else 0  # fmt: skip
        hint = (
            f"; banks of {words} words would meet it"
            if words
            else "; no depth down to 16 words meets it"
        )
        if args.plan_only:
            report = exc.plan.report()
            report["max_words"] = words
            print(json.dumps(report, indent=2))
        print(f"error: {exc}{hint}", file=sys.stderr)
        raise SystemExit(1) from None
    best = plan.best
    t = best.timing
    print(
        f"✓ target {plan.target_period_ps:g} ps at {plan.corner}: "
        f"m{best.spec.mux} b{best.spec.banks} f{best.spec.array.bitcell.fins} "
        f"{best.spec.effective_periph_vt}{'+skew' if best.spec.skew_sense else ''} "
        f"needs {t.period_for(plan.read_interval_cycles, **carry):.0f} ps "
        f"(clk_q {t.clk_q:.0f} ps"
        + (
            f", read interval {t.read_interval:.0f} ps over "
            f"{plan.read_interval_cycles} edges"
            if plan.read_interval_cycles > 1 and not carry
            else ""
        )
        + (
            f", read interval {t.normal_read_interval:.0f} ps over "
            f"{plan.read_interval_cycles} edges and {t.read_interval:.0f} ps over "
            f"{args.carry_spacing_cycles} after each carry, one read in "
            f"{t.carry_period}"
            if carry and t.normal_read_interval is not None
            else ""
        )
        + "), "
        f"{best.metrics.area_um2:.1f} um²; {len(plan.candidates)} evaluated",
        file=sys.stderr if args.plan_only else sys.stdout,
    )
    for note in plan.notes:
        print(f"  note: {note}", file=sys.stderr if args.plan_only else sys.stdout)
    if args.plan_only:
        report = plan.report()
        if args.search_report is not None:
            args.search_report.parent.mkdir(parents=True, exist_ok=True)
            args.search_report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    return plan


if __name__ == "__main__":  # pragma: no cover
    main()
