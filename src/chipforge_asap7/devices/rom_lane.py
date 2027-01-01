"""The NOR ROM's sense lane: read-leaf rows between the half arrays, and their bitlines.

`chipforge_asap7.devices.rom_decoder` splits the array in two and leaves a
lane between the halves.  Above the array it holds the predecoders; beside
the array it is empty, and this module fills it with rows of read leaves
(`chipforge_asap7.devices.rom_sense`), one leaf per bit::

    left half ]== BLL<b> ─┐                               ┌─ BLR<b> ==[ right half
                     lift │ M4 ═════════ c0 [leaf b] c4 ═══ M4 │ lift
                          └ filler [PRECHN | leaves] filler tap filler ┘

The rows stand on the array's own fin grid, 351 nm each by default, and
alternate as standard-cell rows do: odd rows are the even rows mirrored about
their shared rail.  Each half's bitline ``BL<b>`` is horizontal M2 at the bit
row's contact height; in the lane it climbs at a *lift*, an M3 segment in a
strip beside the half, onto an M4 track, and the track crosses the rows to
the leaf's bitline column (c0 for ``BLL``, c4 for ``BLR``).  A bit's two
bitlines share one track: ``BLL`` stops at its leaf's c0 and ``BLR`` starts at
its c4.

`RomLaneSpec.plan` gives each bit a row, a slot and a track: the free track
nearest its bitline, in the row that holds it or up to two rows either side,
so the lift stays short.  A track carries one bit, and a row's ends leave
none, so about four tracks in five are usable: enough for the 81 nm bit
pitch of a 2-fin array and up, not for a 1-fin array's 54 nm.  The lifts of one side are
packed into as few M3 columns as their spans allow.  The row with the most
bits sets the leaves per row, and every row is padded to the same width.

With ``sample`` each leaf has a sample latch beside it, and the rows are
taller (`chipforge_asap7.devices.rom_sense`); ``SAMPLE`` is a second
full-height M3 column beside ``PRECHN``'s, and each bit's latch output is
``Q<b>``.  With ``register`` too, a register latch follows each sample latch
and ``Q<b>`` changes only as ``SAMPLE`` falls.

With ``replica`` one physical bitline is the replica, programmed in every
word, whose leaf output is the controller's ``READY``
(`chipforge_asap7.devices.rom_control`).  Its row keeps one more M4 track,
`RomLaneSpec.ready_track`, on which ``READY`` leaves the leaf for an M5
riser (`RomLaneSpec.ready_x`).

The supply grid is an M3 VSS and VDD strap on the outer filler of each row,
with a via stack on every rail of its net.  The VSS strap runs up to the M2
bar that `build_rom` lays along the array's top edge.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import PIN_LAYERS, box, require_gdspy
from ..layout.rules import M4_PITCH, M4_WIDTH, M4_X_GRID
from .rom_bitcell import RomArraySpec
from .rom_sense import RomSenseRowSpec, build_rom_sense_row
from .row_support import RowSupportSpec, build_row_support
from .rowcell import CAP, HALF, M4_HALF, PAD, V3_M3_CAP, V3_M4_CAP, square

__all__ = ["LanePlacement", "RomLaneSpec", "build_rom_lane"]

M4_TRACK_OFFSET = M4_WIDTH // 2  # M4.AUX.2: tracks at 12 + 48k
#: M5 runs vertically, 24 nm wide, on tracks at 12 + 48k (M5.AUX.1-2).
M5_WIDTH = 24
M5_PITCH = 2 * M5_WIDTH
M5_TRACK_OFFSET = M5_WIDTH // 2
#: M6 runs horizontally, 32 nm wide, on tracks at 16 + 64k (M6.AUX.1-2).
M6_WIDTH = 32
M6_PITCH = 2 * M6_WIDTH
M6_TRACK_OFFSET = M6_WIDTH // 2
M6_HALF = M6_WIDTH // 2
M6_X_GRID = 48
#: M4 and M5 past a 24 nm V4, across the other metal (V4.M4.EN.1, V4.M5.EN.2).
V4_CAP = M5_WIDTH // 2 + 11
#: M5 past a 24 x 32 nm V5 along Y (V5.M5.EN.1) and M6 past V5 along X (V5.M6.EN.2).
V5_M5_CAP = M6_HALF + 11
V5_M6_CAP = M5_WIDTH // 2 + 11
#: Vertical clearance inside a sense row for M6 staircase vias/stubs so M5
#: stubs in consecutive rows keep >= 42 nm apart (M5.S.2 asks 40).
M6_ROW_PAD_MARGIN = V4_CAP + 21
M6_ROW_TRACK_MARGIN = V5_M5_CAP + 21
#: Two lift segments on one M3 column, end to end (two short edges).
LIFT_END_SPACE = 32
#: Two M5 staircase stubs on one M6 lift column, end to end (M5.S.2 asks 40).
M5_STUB_END_SPACE = 40
#: Lift column 0 stands where the half's bitline pin is, a gate pitch past it.
LIFT_INSET = GATE_PITCH
#: Lift columns a gate pitch apart: at 36 nm, two segments' ends that pass
#: each other by less than 20 nm meet corner to corner (M3.S.6).
LIFT_PITCH = GATE_PITCH
#: M6 lift columns keep 3 gate pitches apart so their M4 pads and M5 stubs
#: stay clear of neighbours (M4.S.2/S.3, M5.S.3/S.4/S.5, V4.S.2, V5.S.2).
M6_LIFT_PITCH = 3 * GATE_PITCH
#: Clearance from the last M6 lift column to the first M4 lift column so M4
#: pads on M6 lifts clear `m4_ends` by > 48 nm.
M6_TO_M4_LIFT_GAP = 4 * GATE_PITCH
#: The supply straps, a track apart on the outer filler.
STRAP_PITCH = 36
#: Gate pitches of filler on each side of the leaves, and of the tap.
END_CPP = 2
#: The lane's top rail under the array's VSS bar: two half tracks and the
#: 18 nm between them, unless it is a VSS rail on the bar.
TOP_CLEAR = 36


@dataclass(frozen=True)
class LanePlacement:
    """Where physical bit `bit` lands: lane row, slot, track y, lift column, metal layer,
    logical leaf index, and mux way."""

    bit: int
    row: int
    slot: int
    track: int
    lift: int
    layer: Literal["M4", "M6"] = "M4"
    pad_track: int | None = None
    leaf: int = 0
    way: int = 0


def _open_tracks(free: Iterable[int], keep: Container[int]) -> list[int]:
    """The `free` tracks a bitline may take: not the last one of `keep`."""
    tracks = list(free)
    kept = [t for t in tracks if t in keep]
    return [t for t in tracks if t not in kept] if len(kept) == 1 else tracks


@lru_cache(maxsize=256)
def _cached_row_spec(
    leaves: int,
    n_fins: int,
    p_fins: int,
    band_height: tuple[int, int] | None,
    vt: str,
    sample: bool,
    register: bool,
    keeper: bool,
    mux: int,
    selective_precharge: bool = False,
    skew_sense: bool = False,
    taper_sample: bool = False,
    compact_latch: bool = False,
    evaluation_keeper: bool = False,
) -> RomSenseRowSpec:
    return RomSenseRowSpec(
        leaves=leaves,
        n_fins=n_fins,
        p_fins=p_fins,
        band_height=band_height,
        vt=vt,
        sample=sample,
        register=register,
        keeper=keeper,
        mux=mux,
        selective_precharge=selective_precharge,
        skew_sense=skew_sense,
        taper_sample=taper_sample,
        compact_latch=compact_latch,
        evaluation_keeper=evaluation_keeper,
    )


@dataclass(frozen=True)
class RomLaneSpec:
    """The sense lane beside `half`, one of the two half arrays.

    Args:
        half: one half array; the left one stands at x = 0, the right one at
            `right_x`.
        right_x: x of the right half.  ``None`` is the narrowest lane,
            `min_right_x`.
        n_fins, p_fins, band_height, vt, sample, register, keeper, mux: the
            leaves' devices and rows, their sample latches, register latches,
            bitline keepers and column-mux ratio (see `RomSenseRowSpec`).
        replica: the extra bitline's leaf drives ``READY``.
        far_replica: put that bitline at physical bit zero and shift all
            data ways up by one. Keep logical leaf numbering unchanged.
        q_labels: label each ``Q<b>``.  A macro with its own pins does not, and
            needs a way onto M4 from each row's ``Q`` columns instead, so the
            bitlines leave it one of the tracks those columns cross.
    """

    half: RomArraySpec
    right_x: int | None = None
    n_fins: int | None = None
    p_fins: int | None = None
    band_height: tuple[int, int] | None = None
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    sample: bool = False
    register: bool = False
    keeper: bool = False
    replica: bool = False
    q_labels: bool = True
    mux: int = 1
    selective_precharge: bool = False
    skew_sense: bool = False
    y_origin: int = 0
    array_y: int | None = None
    flip_bitlines: bool = False
    bit_offset: int = 0
    bitline_names: tuple[str, str] = ("BLL", "BLR")
    far_replica: bool = False
    taper_sample: bool = False
    compact_latch: bool = False
    evaluation_keeper: bool = False

    def __post_init__(self) -> None:
        if self.far_replica and not self.replica:
            raise ValueError("a far replica requires a replica leaf")
        rs = self.row_spec(1)
        object.__setattr__(self, "n_fins", rs.n_fins)
        object.__setattr__(self, "p_fins", rs.p_fins)
        object.__setattr__(self, "band_height", rs.band_height)
        if self.phys_data_bits < self.mux or self.phys_data_bits % self.mux != 0:
            raise ValueError(
                f"physical data bitlines ({self.phys_data_bits}) must be a positive "
                f"multiple of mux ({self.mux})"
            )
        if self.rows < 1:
            raise ValueError(
                f"a {self.half.height} nm array has no room for a {self.row_height} nm "
                "sense row"
            )
        if self.right_x is not None and self.right_x < self.min_right_x:
            raise ValueError(
                f"the sense lane needs the right half at x >= {self.min_right_x}, "
                f"got {self.right_x}"
            )

    @property
    def phys_data_bits(self) -> int:
        """Physical data bitlines in `half` (excluding the replica bit)."""
        return self.half.bits - (1 if self.replica else 0)

    @property
    def logical_data_bits(self) -> int:
        """Logical data bits (sense leaves, excluding the replica)."""
        return self.phys_data_bits // self.mux

    @property
    def logical_leaves(self) -> int:
        """Total sense leaves (data leaves + optional replica leaf)."""
        return self.logical_data_bits + (1 if self.replica else 0)

    # ── Rows ──────────────────────────────────────────────────────────────────
    def row_spec(self, leaves: int) -> RomSenseRowSpec:
        return _cached_row_spec(
            leaves,
            self.n_fins,
            self.p_fins,
            self.band_height,
            self.vt,
            self.sample,
            self.register,
            self.keeper,
            self.mux,
            self.selective_precharge,
            self.skew_sense,
            self.taper_sample,
            self.compact_latch,
            self.evaluation_keeper,
        )

    @cached_property
    def row_height(self) -> int:
        return self.row_spec(1).height

    @cached_property
    def rows(self) -> int:
        """Rows that fit inside the array height.

        When the array's VSS bar runs along the top edge (``flip_bitlines=False``),
        the top rail's strap pad is M2 too: a VSS rail may meet the bar, a VDD
        rail has to stand `TOP_CLEAR` under it.  When ``flip_bitlines=True``
        (top bank of a dual-bank macro), the lane starts ``y_origin - array_y``
        above the VSS bar at ``array_y`` so row 0's M2 pads stay clear of the bar.
        """
        top, h = self.half.height, self.row_height
        if self.flip_bitlines:
            base = self.y_origin if self.array_y is None else self.array_y
            avail = top - (self.y_origin - base)
            return avail // h
        rows = top // h
        while rows and not (
            top - rows * h >= TOP_CLEAR or (top == rows * h and rows % 2 == 0)
        ):
            rows -= 1
        return rows

    @property
    def height(self) -> int:
        return self.rows * self.row_height

    def row_y(self, row: int) -> int:
        return self.y_origin + row * self.row_height

    def bitline_y(self, bit: int) -> int:
        y_local = self.half.row_y(bit) + self.half.bitcell.contact_y
        base = self.y_origin if self.array_y is None else self.array_y
        if self.flip_bitlines:
            return base + self.half.height - y_local
        return base + y_local

    def tracks(self, row: int) -> list[int]:
        """M4 track centres a bitline column in `row` can take a V3 at."""
        lo, hi = self.row_spec(1).track_span
        y0 = self.row_y(row)
        first = y0 + lo + (M4_TRACK_OFFSET - y0 - lo) % M4_PITCH
        return list(range(first, y0 + hi + 1, M4_PITCH))

    def m6_tracks(self, row: int) -> list[int]:
        """M6 track centres inside `row`, clear of adjacent rows' M5 stubs."""
        y0 = self.row_y(row)
        lo = y0 + M6_ROW_TRACK_MARGIN
        hi = y0 + self.row_height - M6_ROW_TRACK_MARGIN
        first = lo + (M6_TRACK_OFFSET - lo) % M6_PITCH
        return list(range(first, hi + 1, M6_PITCH))

    def q_tracks(self, row: int) -> set[int]:
        """The tracks of `row` that its ``Q`` columns can take a V3 at."""
        lo, hi = self.row_spec(1).q_track_span
        if row % 2:
            lo, hi = self.row_height - hi, self.row_height - lo
        y0 = self.row_y(row)
        return {t for t in self.tracks(row) if y0 + lo <= t <= y0 + hi}

    # ── Plan ──────────────────────────────────────────────────────────────────
    @staticmethod
    def lift_span(y_bitline: int, y_track: int) -> tuple[int, int]:
        """M3 extent of a lift: a V2 on the bitline, a V3 on the track."""
        return (
            min(y_bitline - CAP, y_track - V3_M3_CAP),
            max(y_bitline + CAP, y_track + V3_M3_CAP),
        )

    @staticmethod
    def _nearest_m4(y: int) -> int:
        return M4_TRACK_OFFSET + round((y - M4_TRACK_OFFSET) / M4_PITCH) * M4_PITCH

    @staticmethod
    def _nearest_m5(x: int) -> int:
        return M5_TRACK_OFFSET + round((x - M5_TRACK_OFFSET) / M5_PITCH) * M5_PITCH

    @staticmethod
    def _m5_stub_span(y4: int, y6: int) -> tuple[int, int]:
        """Vertical M5 extent joining an M4 V4 at `y4` to an M6 V5 at `y6`."""
        return (
            min(y4 - V4_CAP, y6 - V5_M5_CAP),
            max(y4 + V4_CAP, y6 + V5_M5_CAP),
        )

    def _pack_lifts(
        self,
        placed: list[
            tuple[int, int, int, int, int, int, Literal["M4", "M6"], int | None]
        ],
    ) -> tuple[LanePlacement, ...]:
        """Pack M4 lifts and M6 lifts separately onto their own column groups."""
        m4_ends: list[int] = []
        m6_col_ends: list[tuple[int, int]] = []  # (m3_hi, m5_hi) per M6 lift column
        plan = []
        for bit, leaf, way, r, slot, t, layer, pt in sorted(
            placed, key=lambda p: self.bitline_y(p[0])
        ):
            y_bl = self.bitline_y(bit)
            if layer == "M4":
                lo, hi = self.lift_span(y_bl, t)
                column = next(
                    (c for c, end in enumerate(m4_ends) if lo - end >= LIFT_END_SPACE),
                    len(m4_ends),
                )
                if column == len(m4_ends):
                    m4_ends.append(hi)
                else:
                    m4_ends[column] = hi
            else:
                y4_lift = self._nearest_m4(t)
                m3_lo, m3_hi = self.lift_span(y_bl, y4_lift)
                m5_lo, m5_hi = self._m5_stub_span(y4_lift, t)
                column = next(
                    (
                        c
                        for c, (e3, e5) in enumerate(m6_col_ends)
                        if m3_lo - e3 >= LIFT_END_SPACE
                        and m5_lo - e5 >= M5_STUB_END_SPACE
                    ),
                    len(m6_col_ends),
                )
                if column == len(m6_col_ends):
                    m6_col_ends.append((m3_hi, m5_hi))
                else:
                    m6_col_ends[column] = (m3_hi, m5_hi)
            plan.append(LanePlacement(bit, r, slot, t, column, layer, pt, leaf, way))
        return tuple(sorted(plan, key=lambda p: p.bit))

    def _plan_mux_routes(self, *, allow_m6: bool) -> tuple[LanePlacement, ...]:
        """Assign each logical leaf a (row, slot) and route all ``mux`` ways on M4/M6."""
        free = {r: self.tracks(r) for r in range(self.rows)}
        m6_free = {r: self.m6_tracks(r) if allow_m6 else [] for r in range(self.rows)}
        used: dict[int, int] = {r: 0 for r in range(self.rows)}
        keep = {
            r: self.q_tracks(r) if self.sample and not self.q_labels else set()
            for r in range(self.rows)
        }
        # Per-row M4 pad tracks used by M6 staircases: list of (y4, [rel_m3_xs]).
        pad_tracks: dict[int, list[tuple[int, list[int]]]] = {
            r: [] for r in range(self.rows)
        }
        placed: list[
            tuple[int, int, int, int, int, int, Literal["M4", "M6"], int | None]
        ] = []
        ready_track: int | None = None

        def pick_new_pad(
            r: int, fr: list[int], existing_pads: list[tuple[int, list[int]]]
        ) -> int | None:
            y0 = self.row_y(r)
            lo = y0 + M6_ROW_PAD_MARGIN
            hi = y0 + self.row_height - M6_ROW_PAD_MARGIN
            used_ys = [oy for oy, _ in existing_pads]
            candidates = [
                t
                for t in _open_tracks(fr, keep[r])
                if lo <= t <= hi
                and all(abs(t - oy) >= 2 * M4_PITCH for oy in used_ys)
                and (ready_track is None or abs(t - ready_track) >= 2 * M4_PITCH)
            ]
            if not candidates:
                candidates = [
                    t
                    for t in _open_tracks(fr, keep[r])
                    if lo <= t <= hi
                    and all(abs(t - oy) >= 2 * M4_PITCH for oy in used_ys)
                ]
            if not candidates:
                return None
            non_q = [t for t in candidates if t not in keep[r]]
            return (non_q or candidates)[0]

        def m4_budget(r: int, fr: list[int]) -> int:
            if keep[r] and any(t in keep[r] for t in fr):
                return len(fr) - 1
            return len(fr)

        def try_place_leaf(
            r: int, slot: int, phys_bits: list[int]
        ) -> (
            tuple[
                int,
                list[tuple[int, int, Literal["M4", "M6"], int | None]],
                list[int],
                list[int],
                list[tuple[int, list[int]]],
            ]
            | None
        ):
            rs_probe = self.row_spec(slot + 1)
            m6_way_order = (*range(0, self.mux, 2), *range(1, self.mux, 2))
            max_m6 = self.mux if allow_m6 else 0
            for n_m6 in range(max_m6 + 1):
                if len(m6_free[r]) < n_m6:
                    break
                m6_ways = list(m6_way_order[:n_m6])
                m4_ways = [w for w in range(self.mux) if w not in m6_ways]
                fr = list(free[r])
                mr = list(m6_free[r])
                pr = [(y4, list(xs)) for y4, xs in pad_tracks[r]]
                way_pt: dict[int, int] = {}
                ok = True
                for w in m6_ways:
                    rel_xs = [rs_probe.bl_x(slot, 0, w), rs_probe.bl_x(slot, 1, w)]
                    chosen_pt: int | None = None
                    for y4, xs in pr:
                        if all(
                            abs(x - ox) >= 4 * GATE_PITCH
                            for x in rel_xs
                            for ox in xs
                        ):
                            xs.extend(rel_xs)
                            chosen_pt = y4
                            break
                    if chosen_pt is None:
                        chosen_pt = pick_new_pad(r, fr, pr)
                        if chosen_pt is None:
                            ok = False
                            break
                        fr.remove(chosen_pt)
                        pr.append((chosen_pt, list(rel_xs)))
                    way_pt[w] = chosen_pt
                if not ok or m4_budget(r, fr) < len(m4_ways):
                    continue
                assigns: list[tuple[int, int, Literal["M4", "M6"], int | None]] = []
                for w in m4_ways:
                    y = self.bitline_y(phys_bits[w])
                    # Keep adjacent ways' M4 tips >= 2 tracks off an M6 pad
                    # track so their ends cannot meet corner-to-corner (M4.S.3).
                    adj_pads = [
                        way_pt[mw] for mw in m6_ways if abs(w - mw) == 1
                    ]
                    avail = [
                        t
                        for t in _open_tracks(fr, keep[r])
                        if all(abs(t - pt) >= 2 * M4_PITCH for pt in adj_pads)
                    ]
                    if not avail:
                        ok = False
                        break
                    t = min(avail, key=lambda t: (abs(t - y), t))
                    fr.remove(t)
                    assigns.append((w, t, "M4", None))
                if not ok:
                    continue
                for w in m6_ways:
                    y = self.bitline_y(phys_bits[w])
                    t = min(mr, key=lambda t: (abs(t - y), t))
                    mr.remove(t)
                    assigns.append((w, t, "M6", way_pt[w]))
                return n_m6, assigns, fr, mr, pr
            return None

        # Place the replica leaf first so its row keeps an M4 track for READY.
        replica_home = -1
        if self.replica:
            bit = self.replica_bit
            y = self.bitline_y(bit)
            replica_home = min(
                max((y - self.y_origin) // self.row_height, 0), self.rows - 1
            )
            best_rep = None
            for r in (
                replica_home,
                replica_home - 1,
                replica_home + 1,
                replica_home - 2,
                replica_home + 2,
            ):
                if r not in free:
                    continue
                if open_m4 := _open_tracks(free[r], keep[r]):
                    t = min(open_m4, key=lambda t: (abs(t - y), t))
                    key = (abs(t - y), used[r])
                    if best_rep is None or key < best_rep[0]:
                        best_rep = (key, r, t)
            if best_rep is None:
                raise ValueError(
                    f"replica bit {bit} at y = {y} finds no free M4 track"
                )
            _, r, t = best_rep
            free[r].remove(t)
            lv = self.row_spec(1).levels
            lo, hi = lv["n"] + 3, lv["p"] - 3
            y0 = self.row_y(r)
            ok = [
                ty
                for ty in free[r]
                if abs(ty - t) >= 2 * M4_PITCH
                and lo <= (self.row_height - (ty - y0) if r % 2 else ty - y0) <= hi
            ]
            if not ok:
                raise ValueError(f"row {r} has no M4 track left for READY")
            ready_track = min(ok, key=lambda ty: (abs(ty - t), ty))
            free[r].remove(ready_track)
            if ready_track in keep[r]:
                keep[r] = set()
            placed.append((bit, self.replica_leaf, 0, r, used[r], t, "M4", None))
            used[r] += 1
            object.__setattr__(self, "_ready_track", ready_track)

        # When M6 is enabled, reserve two M4 pad tracks per row up front (one
        # for even ways, one for odd ways, >= 2 tracks apart) so earlier M4
        # leaves cannot starve a row of full-width M6 access.
        if allow_m6:
            for r in range(self.rows):
                for _ in range(2):
                    pt = pick_new_pad(r, free[r], pad_tracks[r])
                    if pt is not None:
                        free[r].remove(pt)
                        pad_tracks[r].append((pt, []))

        row_cap = -(-self.logical_leaves // self.rows)
        for leaf in range(self.logical_data_bits):
            phys_bits = [self.phys_bit_of(leaf, w) for w in range(self.mux)]
            y_mid = (
                self.bitline_y(phys_bits[0]) + self.bitline_y(phys_bits[-1])
            ) // 2
            if allow_m6:
                home = min(
                    leaf * self.rows // max(self.logical_leaves, 1), self.rows - 1
                )
                if self.flip_bitlines:
                    home = self.rows - 1 - home
            else:
                home = min(
                    max((y_mid - self.y_origin) // self.row_height, 0), self.rows - 1
                )
            nearby = [
                r
                for r in (
                    home,
                    home - 1,
                    home + 1,
                    home - 2,
                    home + 2,
                    home - 3,
                    home + 3,
                )
                if r in free
            ]
            best = None
            for r in nearby:
                trial = try_place_leaf(r, used[r], phys_bits)
                if trial is None:
                    continue
                n_m6, assigns, fr, mr, pr = trial
                over = max(0, used[r] - row_cap + 1) if allow_m6 else 0
                dist = abs((self.row_y(r) + self.row_height // 2) - y_mid)
                if allow_m6:
                    key = (over, 0 if r == home else abs(r - home), n_m6, dist, used[r])
                else:
                    key = (0, 0, n_m6, dist, used[r])
                if best is None or key < best[0]:
                    best = (key, r, assigns, fr, mr, pr)
            if best is None:
                raise ValueError(
                    f"leaf {leaf} (bits {phys_bits[0]}..{phys_bits[-1]}) at "
                    f"y = {y_mid} finds no free tracks in rows "
                    f"{home - 3}..{home + 3}"
                )
            _, r, assigns, fr, mr, pr = best
            free[r] = fr
            m6_free[r] = mr
            pad_tracks[r] = pr
            slot = used[r]
            used[r] += 1
            for w, t, layer, pt in assigns:
                placed.append((phys_bits[w], leaf, w, r, slot, t, layer, pt))

        return self._pack_lifts(placed)

    def _plan_routes(self, *, allow_m6: bool) -> tuple[LanePlacement, ...]:
        """Assign each bit a row, slot, track, layer and lift column."""
        if self.mux > 1:
            return self._plan_mux_routes(allow_m6=allow_m6)
        free = {r: self.tracks(r) for r in range(self.rows)}
        m6_free = {r: self.m6_tracks(r) if allow_m6 else [] for r in range(self.rows)}
        used: dict[int, int] = {r: 0 for r in range(self.rows)}
        keep = {
            r: self.q_tracks(r) if self.sample and not self.q_labels else set()
            for r in range(self.rows)
        }
        # Reserve one M4 pad track per row only when M6 routing is needed.
        pad_track_of: dict[int, int] = {}
        placed: list[tuple[int, int, int, int, Literal["M4", "M6"], int | None]] = []
        ready_track: int | None = None

        def pick_pad_track(r: int) -> int | None:
            if r in pad_track_of:
                return pad_track_of[r]
            y0 = self.row_y(r)
            lo = y0 + M6_ROW_PAD_MARGIN
            hi = y0 + self.row_height - M6_ROW_PAD_MARGIN
            candidates = [
                t
                for t in _open_tracks(free[r], keep[r])
                if lo <= t <= hi
                and (ready_track is None or abs(t - ready_track) >= 2 * M4_PITCH)
            ]
            if not candidates:
                candidates = [
                    t for t in _open_tracks(free[r], keep[r]) if lo <= t <= hi
                ]
            if not candidates:
                return None
            # Prefer a track outside q_tracks so Q escapes stay maximally open.
            non_q = [t for t in candidates if t not in keep[r]]
            chosen = (non_q or candidates)[0]
            free[r].remove(chosen)
            pad_track_of[r] = chosen
            return chosen

        # When M6 is enabled, reserve each non-replica row's M4 staircase pad
        # track up front so M4 bitlines cannot starve a row of M6 access.
        replica_home = (
            min(
                max(
                    (self.bitline_y(self.replica_bit) - self.y_origin)
                    // self.row_height,
                    0,
                ),
                self.rows - 1,
            )
            if self.replica
            else -1
        )
        if allow_m6:
            for r in range(self.rows):
                if r != replica_home:
                    pick_pad_track(r)

        # Target leaves per row to keep row width balanced when M6 is active.
        row_cap = -(-self.half.bits // self.rows)
        for bit in self._plan_order:
            y = self.bitline_y(bit)
            is_replica = self.replica and bit == self.replica_bit
            if allow_m6 and not is_replica:
                # Spread bits evenly across the lane's rows so bits above
                # `rows * row_height` do not pile into the top row and create
                # long overlapping M6 lifts.
                home = min(bit * self.rows // self.half.bits, self.rows - 1)
                if self.flip_bitlines:
                    home = self.rows - 1 - home
            else:
                home = min(
                    max((y - self.y_origin) // self.row_height, 0), self.rows - 1
                )
            best = None
            for r in (home, home - 1, home + 1, home - 2, home + 2):
                if r not in free:
                    continue
                over = max(0, used[r] - row_cap + 1) if allow_m6 else 0
                if open_m4 := _open_tracks(free[r], keep[r]):
                    t = min(open_m4, key=lambda t: (abs(t - y), t))
                    if allow_m6:
                        key = (over, 0 if r == home else 1, 0, abs(t - y), used[r])
                    else:
                        key = (0, 0, 0, abs(t - y), used[r])
                    if best is None or key < best[0]:
                        best = (key, r, t, "M4")
                if allow_m6 and not is_replica and m6_free[r]:
                    # For compact `sample=False` rows, keep at most as many M6
                    # bits as M4 bits so M4/M6 interleaving separates every pair
                    # of M6 landing pads by at least one leaf.
                    m6_in_row = sum(1 for p in placed if p[1] == r and p[4] == "M6")
                    m4_in_row = used[r] - m6_in_row
                    if not self.sample and m6_in_row >= max(m4_in_row, 1):
                        continue
                    if r in pad_track_of or any(
                        self.row_y(r) + M6_ROW_PAD_MARGIN
                        <= mt
                        <= self.row_y(r) + self.row_height - M6_ROW_PAD_MARGIN
                        for mt in _open_tracks(free[r], keep[r])
                    ):
                        t = min(m6_free[r], key=lambda t: (abs(t - y), t))
                        key = (over, 0 if r == home else 1, 1, abs(t - y), used[r])
                        if best is None or key < best[0]:
                            best = (key, r, t, "M6")
            if best is None:
                raise ValueError(
                    f"bit {bit} at y = {y} finds no free M4 track in rows "
                    f"{home - 2}..{home + 2}: a {self.half.bitcell.height} nm bit "
                    f"pitch is denser than the lane's tracks ({M4_PITCH} nm, less "
                    "each row's ends)"
                )
            _, r, t, layer = best
            if layer == "M4":
                free[r].remove(t)
                pt = None
            else:
                pt = pick_pad_track(r)
                assert pt is not None
                m6_free[r].remove(t)
            if is_replica:
                # READY's own track: a free one that its D column reaches, not
                # beside the replica's own (their tips would meet, M4.S.3).
                lv = self.row_spec(1).levels
                lo, hi = lv["n"] + 3, lv["p"] - 3  # V3_M3_CAP inside the column
                y0 = self.row_y(r)
                ok = [
                    ty
                    for ty in free[r]
                    if abs(ty - t) >= 2 * M4_PITCH
                    and lo <= (self.row_height - (ty - y0) if r % 2 else ty - y0) <= hi
                ]
                if not ok:
                    raise ValueError(f"row {r} has no M4 track left for READY")
                ready_track = min(ok, key=lambda ty: (abs(ty - t), ty))
                free[r].remove(ready_track)
                # READY's wire stops at the replica's own leaf, so a Q column
                # further along can still use its track.
                if ready_track in keep[r]:
                    keep[r] = set()
                if allow_m6 and r not in pad_track_of:
                    pick_pad_track(r)
            placed.append((bit, r, used[r], t, layer, pt))
            used[r] += 1

        if self.replica:
            assert ready_track is not None
            object.__setattr__(self, "_ready_track", ready_track)

        # When M6 is used, interleave M4 and M6 bits across slots in each row
        # (keeping the replica bit at slot 0) so M6 landing pads on `pad_track`
        # stay separated by at least one leaf even in compact `sample=False` rows.
        if allow_m6 and any(p[4] == "M6" for p in placed):
            by_row: dict[int, list[tuple[int, int, int, int, Literal["M4", "M6"], int | None]]] = {}
            for item in placed:
                by_row.setdefault(item[1], []).append(item)
            reassigned = []
            for r, items in by_row.items():
                m4_items = [x for x in items if x[4] == "M4"]
                m6_items = [x for x in items if x[4] == "M6"]
                ordered: list[tuple[int, int, int, int, Literal["M4", "M6"], int | None]] = []
                # Keep replica bit first if present (always in m4_items[0]).
                while m4_items or m6_items:
                    if m4_items:
                        ordered.append(m4_items.pop(0))
                    if m6_items:
                        ordered.append(m6_items.pop(0))
                for slot, (bit, row, _, t, layer, pt) in enumerate(ordered):
                    reassigned.append((bit, row, slot, t, layer, pt))
            placed = reassigned

        def _leaf_of(bit: int) -> int:
            if self.replica:
                return (
                    self.replica_leaf
                    if bit == self.replica_bit
                    else bit - self.data_phys_offset
                )
            return bit

        return self._pack_lifts(
            [
                (bit, _leaf_of(bit), 0, r, slot, t, layer, pt)
                for bit, r, slot, t, layer, pt in placed
            ]
        )

    @cached_property
    def plan(self) -> tuple[LanePlacement, ...]:
        """Row, slot, track, layer and lift column of every bit, in bit order."""
        try:
            return self._plan_routes(allow_m6=False)
        except ValueError:
            return self._plan_routes(allow_m6=True)

    @cached_property
    def leaf_plan(self) -> tuple[LanePlacement, ...]:
        """One representative placement per logical leaf (indexed by leaf 0..logical_leaves-1)."""
        by_leaf: dict[int, LanePlacement] = {}
        for p in self.plan:
            if p.leaf not in by_leaf:
                by_leaf[p.leaf] = p
        return tuple(by_leaf[leaf] for leaf in range(self.logical_leaves))

    @property
    def data_phys_offset(self) -> int:
        """Physical bitline offset of logical data bit 0 in `half`.

        Only the bottom half with a far replica reserves physical bit zero.
        """
        return int(self.far_replica)

    def phys_bit_of(self, leaf: int, way: int = 0) -> int:
        """Physical bitline index in `half` for logical `(leaf, way)`."""
        if self.replica and leaf == self.replica_leaf:
            return self.replica_bit
        return self.data_phys_offset + leaf * self.mux + way

    @property
    def replica_bit(self) -> int:
        """Physical replica bit. Legacy layouts use the controller end."""
        if not self.replica:
            raise ValueError("this lane has no replica bit (replica=False)")
        return 0 if self.far_replica else self.half.bits - 1

    @property
    def replica_leaf(self) -> int:
        """The replica's logical leaf index."""
        if not self.replica:
            raise ValueError("this lane has no replica bit (replica=False)")
        return self.logical_data_bits

    @property
    def replica_row(self) -> int:
        """Sense-lane row hosting the replica leaf."""
        return self.leaf_plan[self.replica_leaf].row

    @property
    def _plan_order(self) -> list[int]:
        """Bits in planning order: the replica first, so that its row keeps
        a track for READY."""
        bits = list(range(self.half.bits))
        if self.replica:
            bits.remove(self.replica_bit)
            bits.insert(0, self.replica_bit)
        return bits

    @property
    def ready_track(self) -> int:
        """The M4 track READY leaves the replica's leaf on."""
        self.plan  # noqa: B018
        return self._ready_track  # type: ignore[attr-defined]

    @property
    def ready_x(self) -> int:
        """X of READY's M5 riser: the M5 track nearest the replica's D column."""
        x = self.leaf_x(self.leaf_plan[self.replica_leaf].slot, 2)
        return M5_TRACK_OFFSET + round((x - M5_TRACK_OFFSET) / M5_PITCH) * M5_PITCH

    @cached_property
    def leaves(self) -> int:
        """Leaves on the fullest row: every row is padded to it."""
        return max(p.slot for p in self.leaf_plan) + 1

    @cached_property
    def lifts(self) -> int:
        """Number of M4 lift columns per side."""
        return max((p.lift for p in self.plan if p.layer == "M4"), default=-1) + 1

    @cached_property
    def m6_lifts(self) -> int:
        """Number of M6 lift columns per side (0 when all bits fit on M4)."""
        return max((p.lift for p in self.plan if p.layer == "M6"), default=-1) + 1

    @cached_property
    def m5_bitline_keepout(self) -> frozenset[int]:
        """M5 tracks that a wire crossing this lane must leave clear of M6 bitline stubs."""
        stubs: set[int] = set()
        for p in self.plan:
            if p.layer == "M6":
                way = 0 if self.replica and p.bit == self.replica_bit else p.way
                for side in (0, 1):
                    stubs.add(self._nearest_m5(self.m6_lift_x(side, p.lift)))
                    stubs.add(self._nearest_m5(self.leaf_bl_x(p.slot, side, way)))
        return frozenset(x + delta for x in stubs for delta in (-M5_PITCH, 0, M5_PITCH))

    def row_leaves(self, row: int) -> int:
        return sum(1 for p in self.leaf_plan if p.row == row)

    # ── X ─────────────────────────────────────────────────────────────────────
    @property
    def _m4_lift_offset(self) -> int:
        if not self.m6_lifts:
            return 0
        return (self.m6_lifts - 1) * M6_LIFT_PITCH + M6_TO_M4_LIFT_GAP

    def m6_lift_x(self, side: int, column: int) -> int:
        """X of M6 lift column `column` on side 0 (left) or 1 (right)."""
        if side == 0:
            return self.half.width + LIFT_INSET + column * M6_LIFT_PITCH
        return self.x_right - LIFT_INSET - column * M6_LIFT_PITCH

    def lift_x(self, side: int, column: int) -> int:
        """X of M4 lift column `column` on side 0 (left) or 1 (right)."""
        if side == 0:
            return (
                self.half.width
                + LIFT_INSET
                + self._m4_lift_offset
                + column * LIFT_PITCH
            )
        return self.x_right - LIFT_INSET - self._m4_lift_offset - column * LIFT_PITCH

    def placement_lift_x(self, side: int, p: LanePlacement) -> int:
        """X of placement `p`'s lift column on `side`."""
        if p.layer == "M6":
            return self.m6_lift_x(side, p.lift)
        return self.lift_x(side, p.lift)

    @property
    def x_right(self) -> int:
        return self.min_right_x if self.right_x is None else self.right_x

    @cached_property
    def _lift_strip_width(self) -> int:
        """Span from half edge to the innermost lift column centre on one side."""
        if self.lifts:
            return LIFT_INSET + self._m4_lift_offset + (self.lifts - 1) * LIFT_PITCH
        return LIFT_INSET + (self.m6_lifts - 1) * M6_LIFT_PITCH + GATE_PITCH

    @cached_property
    def x0(self) -> int:
        """X of the rows' left edge: a gate pitch past the last left lift, on the gate grid."""
        edge = self.half.width + self._lift_strip_width + 2 * GATE_PITCH
        return -(-edge // GATE_PITCH) * GATE_PITCH

    @property
    def sense_x(self) -> int:
        """X of the leaf rows, past the left filler."""
        return self.x0 + END_CPP * GATE_PITCH

    @cached_property
    def row_width(self) -> int:
        return (
            self.row_spec(self.leaves).width
            + 3 * END_CPP * GATE_PITCH
            + END_CPP * GATE_PITCH
        )

    @property
    def x1(self) -> int:
        return self.x0 + self.row_width

    @cached_property
    def min_right_x(self) -> int:
        """The narrowest right half: its lifts a gate pitch clear of the rows, on a whole tile."""
        need = self.x1 + 2 * GATE_PITCH + self._lift_strip_width
        tile = self.half.bitcell.width
        return -(-need // tile) * tile

    @property
    def strap_xs(self) -> dict[str, int]:
        """The supply straps, a track apart on the outer filler."""
        f = self.x1 - END_CPP * GATE_PITCH
        return {"VSS": f + STRAP_PITCH, "VDD": f + 2 * STRAP_PITCH}

    @property
    def prech_pin(self) -> str:
        """Name of the lane's precharge input pin."""
        return self.row_spec(1).prech_pin

    @property
    def prechn_x(self) -> int:
        return self.sense_x + self.row_spec(1).prechn_x

    @property
    def prech_seln_x(self) -> int:
        """X of ``PRECH_SELN``'s column, which runs the lane's height (col 0)."""
        return self.sense_x + self.row_spec(1).prech_seln_x

    @property
    def latch_align_x(self) -> int:
        """X of the column aligned directly beneath ``rom_latch`` col 0 (``AL_HOLD``)."""
        return self.sense_x + self.row_spec(1).latch_align_x

    @property
    def sample_x(self) -> int:
        """X of ``SAMPLE``'s column, which runs the lane's height."""
        return self.sense_x + self.row_spec(1).sample_x

    @cached_property
    def feedback_row(self) -> int:
        """Populated row furthest from the controller above the lane."""
        return min(p.row for p in self.leaf_plan)

    @property
    def feedback_net(self) -> str:
        return f"S_SAMPLEB_R{self.feedback_row}"

    @property
    def feedback_y(self) -> int:
        return int(self.to_absolute(self.feedback_row, self.row_spec(1).levels["CKB"]))

    def ysel_x(self, way: int) -> int:
        """X of ``YSEL<way>``'s column, which runs the lane's height."""
        return self.sense_x + self.row_spec(1).ysel_x(way)

    def leaf_x(self, slot: int, column: int) -> int:
        return self.sense_x + self.row_spec(self.leaves).leaf_x(slot, column)

    def leaf_bl_x(self, slot: int, side: int, way: int = 0) -> int:
        """X of `slot`'s bitline M3 column for `side` (0=BLL, 1=BLR) and `way`."""
        return self.sense_x + self.row_spec(self.leaves).bl_x(slot, side, way)

    def m4_ends(self, side: int) -> int:
        """X of every M4 wire's outer end on `side`, past lift column 0, on the M4 grid.

        Tips on adjacent tracks have to be aligned or 40 nm apart (M4.S.4),
        and lifts on different columns would leave them 54 nm apart, so every
        wire runs out to the same x.
        """
        if side == 0:
            x = self.lift_x(0, 0) - V3_M4_CAP
            return x - x % M4_X_GRID
        x = self.lift_x(1, 0) + V3_M4_CAP
        return x + -x % M4_X_GRID

    def m6_ends(self, side: int) -> int:
        """X of every M6 bitline's outer end on `side`, on the 48 nm M6 X-grid."""
        x5 = self._nearest_m5(self.m6_lift_x(side, 0))
        if side == 0:
            x = x5 - V5_M6_CAP
            return x - x % M6_X_GRID
        x = x5 + V5_M6_CAP
        return x + -x % M6_X_GRID

    def to_absolute(self, row: int, y_local: float) -> float:
        """Y of a point at `y_local` in `row`'s unflipped cell."""
        y0 = self.row_y(row)
        return y0 + (self.row_height - y_local if row % 2 else y_local)

    def d_pin(self, bit: int) -> tuple[float, float]:
        p = self.leaf_plan[bit]
        rs = self.row_spec(self.leaves)
        x = self.leaf_x(p.slot, 2)
        return x, self.to_absolute(p.row, rs.levels["n"])

    def q_pin(self, bit: int) -> tuple[float, float]:
        """Where logical bit `bit`'s latch output ``Q<b>`` is labelled: its M3 at the Q track."""
        p = self.leaf_plan[bit]
        rs = self.row_spec(self.leaves)
        x = self.sense_x + rs.q_x(p.slot)
        return x, self.to_absolute(p.row, rs.levels["Q"])

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        mux_tag = "" if self.mux == 1 else f"_m{self.mux}"
        sp_tag = "_sp" if self.selective_precharge else ""
        sk_tag = "_sk" if self.skew_sense else ""
        bank_tag = "_far" if self.far_replica else ""
        if self.taper_sample:
            bank_tag += "_tg2_li2" if self.compact_latch else "_tg2"
        if self.y_origin:
            bank_tag += f"_y{self.y_origin}"
        if self.flip_bitlines:
            bank_tag += "_fb"
        if self.bit_offset:
            bank_tag += f"_o{self.bit_offset}"
        if self.bitline_names != ("BLL", "BLR"):
            bank_tag += f"_{self.bitline_names[0]}"
        return (
            f"rom_lane{'_q' if self.sample else ''}{'r' if self.register else ''}"
            f"{'k' if self.keeper else ''}{mux_tag}{sp_tag}{sk_tag}"
            f"_{self.half.cell_name.removeprefix('rom_array_')}"
            f"_x{self.x_right}_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{vt_tag}"
            f"{'' if self.q_labels else '_nq'}{bank_tag}"
            f"{'_weak' if self.evaluation_keeper else ''}"
        )

    def device_vt(self, device: str, flavor: str) -> str:
        """Threshold flavor of lane transistor `device` (``MNA``/``MNB`` stay RVT when skewed)."""
        return self.row_spec(1).device_vt(device, flavor)

    # ── Netlist ───────────────────────────────────────────────────────────────
    def devices(self) -> list[tuple[str, str, str, str, str, int]]:
        """Every leaf's transistors, named and netted by logical leaf, then each row's own.

        A row's two clock inverters drive that row's latches only, so their
        outputs are ``SAMPLEB_R<row>`` and ``SAMPLEL_R<row>``.
        """
        rs = self.row_spec(1)
        bll_name, blr_name = self.bitline_names
        out = []
        for p in self.leaf_plan:
            leaf = p.leaf
            is_rep = self.replica and leaf == self.replica_leaf
            rename: dict[str, str] = {
                "D<0>": self.d_net(leaf),
                "Q<0>": "Q_REPLICA" if is_rep else f"Q<{self.bit_offset + leaf}>",
                "X0": f"X{leaf}",
                "LX0": f"LX{leaf}",
                "LY0": f"LY{leaf}",
                "LQ0": f"LQ{leaf}",
                "RX0": f"RX{leaf}",
                "RY0": f"RY{leaf}",
                "SAMPLEB": f"SAMPLEB_R{p.row}",
                "SAMPLEL": f"SAMPLEL_R{p.row}",
                **{
                    f"K{side}{i}0": f"K{side}{i}_{leaf}"
                    for side in "LR"
                    for i in range(rs.stack_depth - 1)
                },
            }
            if self.mux == 1:
                phys_b = self.phys_bit_of(leaf)
                rename["BLL<0>"] = f"{bll_name}<{phys_b}>"
                rename["BLR<0>"] = f"{blr_name}<{phys_b}>"
            else:
                rename["SAL0"] = f"SAL{leaf}"
                rename["SAR0"] = f"SAR{leaf}"
                if self.selective_precharge:
                    rename["PRECHNSA"] = f"PRECHNSA_R{p.row}"
                else:
                    rename["PRECHNL"] = f"PRECHNL_R{p.row}"
                for way in range(self.mux):
                    phys_b = self.phys_bit_of(leaf, way)
                    rename[f"BLL<0_{way}>"] = f"{bll_name}<{phys_b}>"
                    rename[f"BLR<0_{way}>"] = f"{blr_name}<{phys_b}>"
                    rename[f"YSELL{way}"] = f"YSELL{way}_R{p.row}"
                    if self.selective_precharge:
                        rename[f"PRECHNL{way}"] = f"PRECHNL{way}_R{p.row}"
            for device, drain, gate, source, flavor, fins in rs.leaf_devices(0):
                out.append(
                    (
                        f"{device[:-1]}_B{leaf}",
                        rename.get(drain, drain),
                        rename.get(gate, gate),
                        rename.get(source, source),
                        flavor,
                        fins,
                    )
                )
        for r in range(self.rows):
            if not self.row_leaves(r):
                continue
            for device, drain, gate, source, flavor, fins in rs.lead_devices:
                rename = {
                    "SAMPLEB": f"SAMPLEB_R{r}",
                    "SAMPLEL": f"SAMPLEL_R{r}",
                    "PRECHNB": f"PRECHNB_R{r}",
                    "PRECHNL": f"PRECHNL_R{r}",
                    "PRECH_SELL": f"PRECH_SELL_R{r}",
                    "PRECHNSA": f"PRECHNSA_R{r}",
                    **{
                        f"YSEL{tag}{w}": f"YSEL{tag}{w}_R{r}"
                        for w in range(self.mux)
                        for tag in ("B", "L")
                    },
                    **(
                        {
                            **{f"PRECHNL{w}": f"PRECHNL{w}_R{r}" for w in range(self.mux)},
                            **{f"PN{w}": f"PN{w}_R{r}" for w in range(self.mux)},
                        }
                        if self.selective_precharge
                        else {}
                    ),
                }
                out.append(
                    (
                        f"{device}_R{r}",
                        rename.get(drain, drain),
                        rename.get(gate, gate),
                        rename.get(source, source),
                        flavor,
                        fins,
                    )
                )
        return out

    def d_net(self, bit: int) -> str:
        """The net of logical leaf `bit`'s output: ``READY`` for the replica."""
        return (
            "READY"
            if self.replica and bit == self.replica_leaf
            else f"D<{self.bit_offset + bit}>"
        )

    @property
    def data_bits(self) -> range:
        """The logical data bits, not the replica."""
        return range(self.logical_data_bits)

    @property
    def pins(self) -> tuple[str, ...]:
        phys_bits = range(self.half.bits)
        leaves = range(self.logical_leaves)
        bll_name, blr_name = self.bitline_names
        return (
            *(f"{bll_name}<{b}>" for b in phys_bits),
            *(f"{blr_name}<{b}>" for b in phys_bits),
            *(self.d_net(leaf) for leaf in leaves),
            *(
                (f"Q<{self.bit_offset + b}>" for b in self.data_bits)
                if self.sample
                else ()
            ),
            self.prech_pin,
            *(("SAMPLE",) if self.sample else ()),
            *(tuple(f"YSEL<{w}>" for w in range(self.mux)) if self.mux > 1 else ()),
            "VDD",
            "VSS",
        )

    def lvs_reference(self, name: str | None = None) -> str:
        """The lane alone as an LVS reference: one MOS per FIN x GATE channel."""
        title = name or self.cell_name
        rs = self.row_spec(1)
        lines = []
        for device, drain, gate, source, flavor, fins in self.devices():
            model = rs.bands[flavor].spec
            dev_vt = self.device_vt(device, flavor)
            model_name = f"{'n' if flavor == 'n' else 'p'}mos_{dev_vt}"
            bulk = "VSS" if flavor == "n" else "VDD"
            for fin in range(fins):
                d, s = (
                    f"{net}_f{fin}"
                    if net.startswith(("X", "KL", "KR", "PN"))
                    else net
                    for net in (drain, source)
                )
                lines.append(
                    f"{device}_f{fin} {d} {gate} {s} {bulk} {model_name} "
                    f"L={model.gate_length}n W={FIN_WIDTH}n"
                )
        return "\n".join(
            [
                "* ASAP7 NOR ROM sense lane LVS reference: one MOS per FIN x GATE channel",
                f".SUBCKT {title} {' '.join(self.pins)}",
                *lines,
                f".ENDS {title}",
                ".END",
                "",
            ]
        )


def _label(cell: Any, text: str, metal: str, origin: tuple[float, float]) -> None:
    layer, texttype = PIN_LAYERS[metal]
    cell.add(require_gdspy().Label(text, origin, layer=layer, texttype=texttype))


def _shared(lib: Any, name: str, build: Any) -> Any:
    if lib is not None and name in lib.cells:
        return lib.cells[name]
    return build()


def build_rom_lane(
    spec: RomLaneSpec,
    *,
    top: int | None = None,
    name: str | None = None,
    lib: Any = None,
) -> Any:
    """Draw the lane in macro coordinates (left half at the origin).

    `top` is the y of the array's VSS bar; the VSS strap reaches it with a V2.
    """
    gdspy = require_gdspy()
    cell = (
        lib.new_cell(name or spec.cell_name)
        if lib is not None
        else gdspy.Cell(name or spec.cell_name, exclude_from_current=True)
    )
    h, k = spec.row_height, spec.leaves
    stack = spec.row_spec(1).stack
    rows = {}
    for leaves in sorted({spec.row_leaves(r) for r in range(spec.rows)} - {0}):
        rs = spec.row_spec(leaves)
        rows[leaves] = _shared(
            lib,
            rs.cell_name,
            lambda rs=rs: build_rom_sense_row(rs, lib=lib, draw_pin_labels=False),
        )

    def support(kind: str, cpp: int) -> Any:
        s = RowSupportSpec(stack=stack, kind=kind, width_cpp=cpp)  # type: ignore[arg-type]
        return _shared(lib, s.cell_name, lambda: build_row_support(s, lib=lib))

    full = spec.row_spec(k).width
    for r in range(spec.rows):
        x = spec.x0
        n = spec.row_leaves(r)
        if n:
            width = spec.row_spec(n).width
            pad = END_CPP + (full - width) // GATE_PITCH
            items = [
                (support("filler", END_CPP), END_CPP),
                (rows[n], width // GATE_PITCH),
            ]
        else:  # a row with no bit on it is all filler
            pad = 2 * END_CPP + full // GATE_PITCH
            items = []
        items += [
            (support("filler", pad), pad),
            (support("tap", END_CPP), END_CPP),
            (support("filler", END_CPP), END_CPP),
        ]
        flip = bool(r % 2)
        y = spec.row_y(r) + (h if flip else 0)
        for item, cpp in items:
            cell.add(gdspy.CellReference(item, (x, y), x_reflection=flip))
            x += cpp * GATE_PITCH
        assert x == spec.x1

    # Bitlines: M2 on to the lift, M3 up to the track, M4 (or M4->M5->M6) to the leaf.
    half5 = M5_WIDTH // 2
    for p in spec.plan:
        y_bl = spec.bitline_y(p.bit)
        is_rep = spec.replica and p.bit == spec.replica_bit
        if is_rep and spec.mux > 1:
            # Replica bitline ties all M ways on its leaf so whichever YSEL<w>
            # is high turns on exactly one pass-NMOS (tracking mux delay).
            leaf_cols = (
                [spec.leaf_bl_x(p.slot, 0, w) for w in range(spec.mux)],
                [spec.leaf_bl_x(p.slot, 1, w) for w in range(spec.mux)],
            )
        else:
            leaf_cols = (
                [spec.leaf_bl_x(p.slot, 0, p.way)],
                [spec.leaf_bl_x(p.slot, 1, p.way)],
            )
        if p.layer == "M4":
            lo, hi = spec.lift_span(y_bl, p.track)
            for side in (0, 1):
                x = spec.lift_x(side, p.lift)
                edge = spec.half.width if side == 0 else spec.x_right
                box(
                    cell,
                    "M2",
                    min(edge, x - PAD),
                    y_bl - HALF,
                    max(edge, x + PAD),
                    y_bl + HALF,
                )
                square(cell, "V2", x, y_bl)
                _label(cell, f"{spec.bitline_names[side]}<{p.bit}>", "M2", (x, y_bl))
                box(cell, "M3", x - HALF, lo, x + HALF, hi)
                far_leaf = max(leaf_cols[side]) if side == 0 else min(leaf_cols[side])
                inner = far_leaf + (V3_M4_CAP if side == 0 else -V3_M4_CAP)
                inner += -inner % M4_X_GRID if side == 0 else -(inner % M4_X_GRID)
                outer = spec.m4_ends(side)
                box(cell, "M4", min(outer, inner), p.track - M4_HALF,
                    max(outer, inner), p.track + M4_HALF)  # fmt: skip
                for xv in (x, *leaf_cols[side]):
                    box(
                        cell,
                        "V3",
                        xv - HALF,
                        p.track - M4_HALF,
                        xv + HALF,
                        p.track + M4_HALF,
                    )
        else:
            assert p.pad_track is not None
            y6 = p.track
            y4_lift = spec._nearest_m4(y6)
            y4_leaf = p.pad_track
            lo, hi = spec.lift_span(y_bl, y4_lift)
            for side in (0, 1):
                leaf_x = leaf_cols[side][0]
                x_lift = spec.m6_lift_x(side, p.lift)
                edge = spec.half.width if side == 0 else spec.x_right
                box(
                    cell,
                    "M2",
                    min(edge, x_lift - PAD),
                    y_bl - HALF,
                    max(edge, x_lift + PAD),
                    y_bl + HALF,
                )
                square(cell, "V2", x_lift, y_bl)
                _label(cell, f"{spec.bitline_names[side]}<{p.bit}>", "M2", (x_lift, y_bl))
                box(cell, "M3", x_lift - HALF, lo, x_lift + HALF, hi)
                # Staircases M3 -> V3 -> M4 pad -> V4 -> M5 stub -> V5 at both ends.
                x5_lift = spec._nearest_m5(x_lift)
                x5_leaf = spec._nearest_m5(leaf_x)
                for xm3, xm5, y4 in (
                    (x_lift, x5_lift, y4_lift),
                    (leaf_x, x5_leaf, y4_leaf),
                ):
                    box(
                        cell,
                        "V3",
                        xm3 - HALF,
                        y4 - M4_HALF,
                        xm3 + HALF,
                        y4 + M4_HALF,
                    )
                    p0 = min(xm3 - V3_M4_CAP, xm5 - V4_CAP)
                    p1 = max(xm3 + V3_M4_CAP, xm5 + V4_CAP)
                    p0 -= p0 % M4_X_GRID
                    p1 += -p1 % M4_X_GRID
                    box(cell, "M4", p0, y4 - M4_HALF, p1, y4 + M4_HALF)
                    box(
                        cell,
                        "V4",
                        xm5 - half5,
                        y4 - half5,
                        xm5 + half5,
                        y4 + half5,
                    )
                    m5_lo, m5_hi = spec._m5_stub_span(y4, y6)
                    box(cell, "M5", xm5 - half5, m5_lo, xm5 + half5, m5_hi)
                    box(
                        cell,
                        "V5",
                        xm5 - half5,
                        y6 - M6_HALF,
                        xm5 + half5,
                        y6 + M6_HALF,
                    )
                inner = x5_leaf + (V5_M6_CAP if side == 0 else -V5_M6_CAP)
                inner += -inner % M6_X_GRID if side == 0 else -(inner % M6_X_GRID)
                outer = spec.m6_ends(side)
                box(
                    cell,
                    "M6",
                    min(outer, inner),
                    y6 - M6_HALF,
                    max(outer, inner),
                    y6 + M6_HALF,
                )

    for lp in spec.leaf_plan:
        _label(cell, spec.d_net(lp.leaf), "M3", spec.d_pin(lp.leaf))
        if spec.sample and spec.q_labels and lp.leaf in spec.data_bits:
            _label(cell, f"Q<{spec.bit_offset + lp.leaf}>", "M3", spec.q_pin(lp.leaf))

    if spec.replica:
        # READY: a V3 off the replica's D column onto its own track, and a V4
        # up to the M5 riser, which the parent carries on up.
        p = spec.leaf_plan[spec.replica_leaf]
        x_d, y = spec.leaf_x(p.slot, 2), spec.ready_track
        x5 = spec.ready_x
        x0 = min(x_d - V3_M4_CAP, x5 - V4_CAP)
        x1 = max(x_d + V3_M4_CAP, x5 + V4_CAP)
        x0 -= x0 % M4_X_GRID
        x1 += -x1 % M4_X_GRID
        box(cell, "M4", x0, y - M4_HALF, x1, y + M4_HALF)
        box(cell, "V3", x_d - HALF, y - M4_HALF, x_d + HALF, y + M4_HALF)
        half5 = M5_WIDTH // 2
        box(cell, "V4", x5 - half5, y - half5, x5 + half5, y + half5)
        box(cell, "M5", x5 - half5, y - V4_CAP, x5 + half5, spec.y_origin + spec.height)

    # PRECHN / PRECH_SELN, SAMPLE and (with mux > 1) YSEL<0..mux-1>: full-height M3 columns.
    columns = {spec.prech_pin: spec.prechn_x}
    if spec.sample:
        columns["SAMPLE"] = spec.sample_x
    if spec.mux > 1:
        for way in range(spec.mux):
            columns[f"YSEL<{way}>"] = spec.ysel_x(way)
    y_bot, y_top = spec.y_origin, spec.y_origin + spec.height
    for net, x in columns.items():
        box(cell, "M3", x - HALF, y_bot, x + HALF, y_top)
        _label(cell, net, "M3", (x, y_top - h / 2))

    # Supplies: a via stack on every rail of the strap's net.
    for net, x in spec.strap_xs.items():
        y0_s = y_bot
        y1_s = y_top
        if net == "VSS" and top is not None:
            y0_s = min(y0_s, top)
            y1_s = max(y1_s, top)
        box(cell, "M3", x - HALF, y0_s - CAP, x + HALF, y1_s + CAP)
        vss_rail_ys = set()
        for r in range(spec.rows + 1):
            rail_net = "VSS" if r % 2 == 0 else "VDD"
            if rail_net != net:
                continue
            y = spec.row_y(r)
            if rail_net == "VSS":
                vss_rail_ys.add(y)
            square(cell, "V1", x, y)
            box(cell, "M2", x - PAD, y - HALF, x + PAD, y + HALF)
            square(cell, "V2", x, y)
        if net == "VSS" and top is not None and top not in vss_rail_ys:
            square(cell, "V2", x, top)
        _label(cell, net, "M3", (x, y_top - h / 2))
    return cell
