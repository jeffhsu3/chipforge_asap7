"""The NOR ROM macro's pins: M5 columns down to its bottom edge.

A self-timed macro (`RomDecoderSpec(control=True)`) names its interface
on M3, deep inside: the address latches' inputs, the controller's
``CLK`` and ``RESETN``, the sample or register latches' outputs, and the
supply straps.  `RomDecoderSpec(edge_pins=True)` carries each one to the
bottom edge on M5, as the B-ROM's pins are: a V3 off the M3 onto a short
M4 pad on a free track, a V4 at an M5 track, and the M5 down to the
edge, where the pin is labelled.  ``VDD`` lands straight on the M4 stripe
over the array with a V4 beside each VDD strap; ``VSS`` escapes from each
VSS strap like a signal.  The bus pins are named as the B-ROM's are,
``A[i]`` and ``Q[b]``, which is how a gate netlist and DEF name them.

The search reads the drawn M4 and M5 and keeps away from them by rules
stricter than the deck's:

- A new M4 pad or M5 column stays 48 nm tip to tip from anything on its
  own track and 24 nm from anything wider beside it (S.1, S.2).
- On an adjacent track it either stays 48 nm clear of the other wire's
  corners (S.3), or runs alongside for at least 48 nm with each pair of
  tips aligned or at least 48 nm apart (S.4, S.5).
- A V4 keeps V4.S.2's 33 nm from every other V4.

Up to 25 lane rows stack their outputs at one x, more than a slot has M5
tracks, so a column may have to stand far from its pin; and in some rows the
M3 crosses a single free M4 track, which its neighbour's pad must not take.
So a pin with one free track reserves its shortest pad there before anything
routes, each pin's reachable M5 span is read around those reservations, and
`_assign` gives every pin its own track within its span, moving none further
than it must.  Nothing else on M5 runs low in the macro: only the replica's
``READY`` riser, which the search avoids like any other M5.

Pads share a row's few free tracks and columns fill a slot's M5, so on a wide
macro an early pin can still shut a later one out.  That pin then goes first and
the signals route again, up to `MAX_ROUTING_PASSES` times.

A pin with no column in reach on M4 hops over its neighbours: a short M5 stub
beside its M3, an M6 wire out of the lane, and its column where M5 is free.  The
stub needs an M5 track that is free at the pin's own height, and a column takes
its track from the bottom edge up to its pin.  So in a tall lane the columns of
the higher pins, placed by the smallest displacement, stand where the lower
pins' stubs must, and a pass frees one such pin: a mux-2 lane of 87 rows
(2048x444) takes all 40, and one of 104 rows (2048x532) runs out.  The signals
then route from the bottom of the macro up (`_rising`), each to the free column
nearest its M3, so every column ends below the stubs still to come.  That
routes the 104 rows in one pass, and two banks of them (2048x1064).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..layout.layers import LAYERS, PIN_LAYERS, box, require_gdspy
from ..layout.rules import M4_WIDTH, M4_X_GRID

if TYPE_CHECKING:
    from .rom_decoder import RomDecoderSpec

__all__ = ["PinEscape", "draw_macro_pins", "plan_macro_pins"]

TRACK_PITCH = 48  # M4 and M5: M4.AUX.2 and M5.AUX.2
TRACK_OFFSET = 12  # their tracks' centres: 12 + 48k
M5_WIDTH = 24
M6_WIDTH = 32  # M6.W.1
M6_PITCH = 64  # M6.W.1 + M6.S.1
M6_OFFSET = 16  # M6.AUX.2: tracks at 16 + 64k
M6_X_GRID = 48  # 48 nm X-grid keeps tip stagger/run >= 48 nm (M6.S.2/S.4/S.5)
M6_SIDE_SPACE = 32  # M6.S.1
M6_ADJACENT = 3 * M6_WIDTH  # wall to wall: under this, M6 wires are adjacent
HALF = 9  # half a V3's side across the M3
V3_M3_CAP = M4_WIDTH // 2 + 5  # M3 past a V3, along the M3 (V3.M3.EN.1)
V3_M4_CAP = HALF + 11  # M4 past a V3, along the M4 (V3.M4.EN.2)
V4_M4_CAP = M5_WIDTH // 2 + 11  # M4 past a V4, along the M4 (V4.M4.EN.1)
V4_M5_CAP = M5_WIDTH // 2 + 12  # M5 past a V4, along the M5 (V4.M5.EN.2)
V5_M6_CAP = M5_WIDTH // 2 + 11  # M6 past a V5, along the M6 (V5.M6.EN.2)
V5_M5_CAP = M6_WIDTH // 2 + 11  # M5 past a V5, along the M5 (V5.M5.EN.1)
TIP_SPACE = 48  # M4/M5/M6 tip to tip on one track, and tips on the next track
SIDE_SPACE = 24  # M4.S.1, M5.S.1
ADJACENT = 3 * M4_WIDTH  # wall to wall: under this, M4/M5 wires are adjacent
V3_SPACE = 26  # V3.S.2 (18 nm orthogonal, 26 nm corner)
V4_SPACE = 33  # V4.S.2
V5_SPACE = 33  # V5.S.2
REACH = 128  # minimum M5 tracks either side of its M3 that a pin may reach
M6_STUB_REACH = 8  # local M5 tracks around px to try for an M6 escape stub
M6_TRACK_REACH = 8  # M6 tracks above/below track to try for an M6 escape
MAX_ROUTING_PASSES = 40  # tries at the signals in one order, a shut-out pin first

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class PinEscape:
    """One pin's route to the bottom edge (or full-height M5 mesh strap).

    ``via3_x`` is the M3 it leaves, or ``None`` when it lands on drawn M4
    (the VDD stripe); ``pad`` the M4 pad's x span then is ``None`` too.
    When an M6 hop is used to escape a congested row, ``stub_x`` is the local
    M5 stub's x, ``m6_track`` is the horizontal M6 track y, and ``m6_pad`` is
    the M6 wire's x span reaching the final M5 column at ``x``.  When ``top``
    is set (`m5_mesh=True`), the M5 column spans ``[bottom, top]`` and may
    carry additional ``(track, via3_x, pad)`` landings in ``extra_taps``.
    """

    port: str
    x: int
    track: int
    via3_x: int | None
    pad: tuple[int, int] | None
    bottom: float
    stub_x: int | None = None
    m6_track: int | None = None
    m6_pad: tuple[int, int] | None = None
    top: float | None = None
    extra_taps: tuple[tuple[int, int | None, tuple[int, int] | None], ...] = ()

    @property
    def column(self) -> Rect:
        h = M5_WIDTH // 2
        if self.top is not None:
            top = self.top
        elif self.m6_track is not None:
            top = self.m6_track + V5_M5_CAP
        else:
            top = self.track + V4_M5_CAP
        return (self.x - h, self.bottom, self.x + h, top)

    @property
    def m5_stub(self) -> Rect | None:
        if self.stub_x is None or self.m6_track is None:
            return None
        h = M5_WIDTH // 2
        return (
            self.stub_x - h,
            min(self.track - V4_M5_CAP, self.m6_track - V5_M5_CAP),
            self.stub_x + h,
            max(self.track + V4_M5_CAP, self.m6_track + V5_M5_CAP),
        )


def _rects(cell: Any, layer: str) -> list[Rect]:
    spec = (LAYERS[layer]["layer"], LAYERS[layer]["datatype"])
    return [
        (
            float(p[:, 0].min()),
            float(p[:, 1].min()),
            float(p[:, 0].max()),
            float(p[:, 1].max()),
        )
        for p in cell.get_polygons(by_spec=spec)
    ]


def _tracks(lo: float, hi: float) -> range:
    """Track centres ``c`` with ``lo <= c <= hi``."""
    start = math.ceil(lo)
    first = start + (TRACK_OFFSET - start) % TRACK_PITCH
    return range(first, int(hi) + 1, TRACK_PITCH)


def _gap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(b0 - a1, a0 - b1)


def _beside(a0: float, a1: float, b0: float, b1: float) -> bool:
    """Whether two wires on adjacent tracks may stand at these spans: alongside
    by S.5's run with each pair of tips aligned or S.4's stagger apart, or
    clear of each other's corners (S.3)."""
    if _gap(a0, a1, b0, b1) >= 0:
        return _gap(a0, a1, b0, b1) >= TIP_SPACE
    run = min(a1, b1) - max(a0, b0)
    return (
        run >= TIP_SPACE
        and (a0 == b0 or abs(a0 - b0) >= TIP_SPACE)
        and (a1 == b1 or abs(a1 - b1) >= TIP_SPACE)
    )


def _m4_clear(pad: tuple[int, int], track: int, m4: Iterable[Rect]) -> bool:
    x0, x1 = pad
    y0, y1 = track - M4_WIDTH // 2, track + M4_WIDTH // 2
    for r in m4:
        gy = _gap(y0, y1, r[1], r[3])
        if gy >= ADJACENT:
            continue
        if gy < SIDE_SPACE:
            if _gap(x0, x1, r[0], r[2]) < (TIP_SPACE if gy < 0 else SIDE_SPACE):
                return False
        elif not _beside(x0, x1, r[0], r[2]):
            return False
    return True


def _m5_clear(column: Rect, m5: Iterable[Rect]) -> bool:
    for r in m5:
        gx = _gap(column[0], column[2], r[0], r[2])
        if gx >= ADJACENT:
            continue
        if gx < SIDE_SPACE:
            if _gap(column[1], column[3], r[1], r[3]) < (
                TIP_SPACE if gx < 0 else SIDE_SPACE
            ):
                return False
        elif not _beside(column[1], column[3], r[1], r[3]):
            return False
    return True


def _via_clear(
    x0: float, y0: float, x1: float, y1: float, vias: Iterable[Rect], space: int
) -> bool:
    """Whether the cut ``(x0, y0, x1, y1)`` stands `space` from each of `vias`,
    corners by distance.  Most of a macro's cuts are far off along x, and those
    are passed over before any distance is worked out."""
    lo, hi = x0 - space, x1 + space
    for r in vias:
        if r[0] >= hi or r[2] <= lo:
            continue
        gx = max(r[0] - x1, x0 - r[2], 0)
        gy = max(r[1] - y1, y0 - r[3], 0)
        if math.hypot(gx, gy) < space:
            return False
    return True


def _v4_clear(x: int, track: int, v4: Iterable[Rect]) -> bool:
    """V4.S.2: 33 nm to any other V4, corners by distance."""
    h = M5_WIDTH // 2
    return _via_clear(x - h, track - h, x + h, track + h, v4, V4_SPACE)


def _m6_tracks(lo: float, hi: float) -> range:
    """M6 track centres ``c`` with ``lo <= c <= hi``."""
    start = math.ceil(lo)
    first = start + (M6_OFFSET - start) % M6_PITCH
    return range(first, int(hi) + 1, M6_PITCH)


def _m6_clear(pad: tuple[int, int], track: int, m6: Iterable[Rect]) -> bool:
    x0, x1 = pad
    y0, y1 = track - M6_WIDTH // 2, track + M6_WIDTH // 2
    for r in m6:
        gy = _gap(y0, y1, r[1], r[3])
        if gy >= M6_ADJACENT:
            continue
        if gy < M6_SIDE_SPACE:
            if _gap(x0, x1, r[0], r[2]) < (TIP_SPACE if gy < 0 else M6_SIDE_SPACE):
                return False
        elif not _beside(x0, x1, r[0], r[2]):
            return False
    return True


def _v3_clear(x: int, track: int, v3: Iterable[Rect]) -> bool:
    """V3.S.2: 26 nm corner-to-corner clearance to any other V3."""
    hx, hy = HALF, M4_WIDTH // 2
    return _via_clear(x - hx, track - hy, x + hx, track + hy, v3, V3_SPACE)


def _v5_clear(x: int, track: int, v5: Iterable[Rect]) -> bool:
    """V5.S.2: 33 nm to any other V5, corners by distance."""
    hx, hy = M5_WIDTH // 2, M6_WIDTH // 2
    return _via_clear(x - hx, track - hy, x + hx, track + hy, v5, V5_SPACE)


def _pad(px: int, cx: int) -> tuple[int, int]:
    x0 = min(px - V3_M4_CAP, cx - V4_M4_CAP)
    x1 = max(px + V3_M4_CAP, cx + V4_M4_CAP)
    return x0 - x0 % M4_X_GRID, x1 + -x1 % M4_X_GRID


def _m6_pad(x_a: int, x_b: int) -> tuple[int, int]:
    x0 = min(x_a, x_b) - V5_M6_CAP
    x1 = max(x_a, x_b) + V5_M6_CAP
    return x0 - x0 % M6_X_GRID, x1 + -x1 % M6_X_GRID


def _near(m4: Iterable[Rect], track: int) -> list[Rect]:
    """The M4 a wire on `track` has to mind."""
    lo, hi = track - M4_WIDTH // 2 - ADJACENT, track + M4_WIDTH // 2 + ADJACENT
    return [r for r in m4 if r[1] < hi and r[3] > lo]


def _near_m6(m6: Iterable[Rect], track: int) -> list[Rect]:
    """The M6 a wire on `track` has to mind."""
    lo, hi = track - M6_WIDTH // 2 - M6_ADJACENT, track + M6_WIDTH // 2 + M6_ADJACENT
    return [r for r in m6 if r[1] < hi and r[3] > lo]


def _bar(pad: tuple[int, int], track: int) -> Rect:
    h = M4_WIDTH // 2
    return (pad[0], track - h, pad[1], track + h)


def _bar_m6(pad: tuple[int, int], track: int) -> Rect:
    h = M6_WIDTH // 2
    return (pad[0], track - h, pad[1], track + h)


@dataclass
class _Pin:
    """A signal pin as the search sees it: its M3 and where it can reach."""

    port: str
    x: int
    tracks: list[int]
    lo: int = 0
    hi: int = 0
    target: int = 0


def _reach(
    pin: _Pin,
    m4: list[Rect],
    reach_tracks: int = REACH,
    x_bounds: tuple[float, float] | None = None,
) -> None:
    """Read the span of M5 tracks `pin` can get to (on M4, or via M6 fan-out)."""
    lo_x = pin.x - reach_tracks * TRACK_PITCH
    hi_x = pin.x + reach_tracks * TRACK_PITCH
    if x_bounds is not None:
        lo_x = max(lo_x, x_bounds[0])
        hi_x = min(hi_x, x_bounds[1])
    around = _tracks(lo_x, hi_x)
    reached = []
    for track in pin.tracks:
        near = _near(m4, track)
        reached += [c for c in around if _m4_clear(_pad(pin.x, c), track, near)]
    if not reached:
        raise ValueError(f"no free M4 track for {pin.port}")
    # With M6 escape available from any local free M4 pad, the pin's reachable
    # M5 span covers `around` whenever a local M4 launch pad exists.
    if around:
        pin.lo, pin.hi = min(min(reached), around[0]), max(max(reached), around[-1])
    else:
        pin.lo, pin.hi = min(reached), max(reached)


def _assign(pins: list[_Pin], reach_tracks: int = REACH) -> None:
    """Give each pin its own M5 track in its span, by the smallest displacement
    that fits them all: earliest-deadline-first matching, which finds an
    assignment of tracks to intervals whenever there is one."""
    for reach in range(0, (reach_tracks + 1) * TRACK_PITCH, TRACK_PITCH):
        spans = sorted(
            (
                max(p.lo, _first_track(p.x - reach)),
                min(p.hi, p.x + reach + TRACK_PITCH),
                i,
            )
            for i, p in enumerate(pins)
        )
        if _match(spans, pins):
            return
    raise ValueError("the pins' M5 spans hold fewer tracks than there are pins")


def _first_track(x: int) -> int:
    return x + (TRACK_OFFSET - x) % TRACK_PITCH


def _match(spans: list[tuple[int, int, int]], pins: list[_Pin]) -> bool:
    waiting: list[tuple[int, int]] = []
    next_span, placed = 0, {}
    track = spans[0][0]
    while next_span < len(spans) or waiting:
        if not waiting and spans[next_span][0] > track:
            track = spans[next_span][0]
        while next_span < len(spans) and spans[next_span][0] <= track:
            _, hi, i = spans[next_span]
            heapq.heappush(waiting, (hi, i))
            next_span += 1
        hi, i = heapq.heappop(waiting)
        if track > hi:
            return False
        placed[i] = track
        track += TRACK_PITCH
    for i, target in placed.items():
        pins[i].target = target
    return True


def _near_m5(m5: Iterable[Rect], cx: int) -> list[Rect]:
    """The M5 a column or stub at `cx` has to mind."""
    lo, hi = cx - M5_WIDTH // 2 - ADJACENT, cx + M5_WIDTH // 2 + ADJACENT
    return [r for r in m5 if r[0] < hi and r[2] > lo]


def _escape(
    port: str,
    px: int,
    target: int,
    tracks: Iterable[int],
    bottom: float,
    m4: list[Rect],
    m5: list[Rect],
    v4: list[Rect],
    *,
    reach_tracks: int = REACH,
    x_bounds: tuple[float, float] | None = None,
    taken_m5: set[int] | None = None,
) -> PinEscape | None:
    """A pad off the M3 at `px` on one of `tracks`, to the free M5 track
    nearest `target`."""
    lo_x = target - reach_tracks * TRACK_PITCH
    hi_x = target + reach_tracks * TRACK_PITCH
    if x_bounds is not None:
        lo_x = max(lo_x, x_bounds[0])
        hi_x = min(hi_x, x_bounds[1])
    # Pre-filter M4 obstacles per track and bound how far left/right each track
    # is unobstructed on its own track (same-track M4 obstacles block all further cx).
    near: dict[int, tuple[list[Rect], float, float]] = {}
    h4 = M4_WIDTH // 2
    for track in tracks:
        around = _near(m4, track)
        t_lo, t_hi = lo_x, hi_x
        for r in around:
            if _gap(track - h4, track + h4, r[1], r[3]) < SIDE_SPACE:
                if r[2] <= px:
                    t_lo = max(t_lo, r[2] + TIP_SPACE - V4_M4_CAP)
                elif r[0] >= px:
                    t_hi = min(t_hi, r[0] - TIP_SPACE + V4_M4_CAP)
        near[track] = (around, t_lo, t_hi)
    if not near:
        return None
    eff_lo = min(t_lo for _, t_lo, _ in near.values())
    eff_hi = max(t_hi for _, _, t_hi in near.values())
    span = _tracks(eff_lo, eff_hi)
    for cx in sorted(span, key=lambda c: (abs(c - target), c)):
        if taken_m5 and cx in taken_m5:
            continue
        m5_local: list[Rect] | None = None
        for track, (around, t_lo, t_hi) in near.items():
            if not (t_lo <= cx <= t_hi):
                continue
            pad = _pad(px, cx)
            if not _m4_clear(pad, track, around):
                continue
            if not _v4_clear(cx, track, v4):
                continue
            route = PinEscape(port, cx, track, px, pad, bottom)
            if m5_local is None:
                m5_local = _near_m5(m5, cx)
            if _m5_clear(route.column, m5_local):
                return route
    return None


def _escape_m6(
    port: str,
    px: int,
    target: int,
    tracks: Iterable[int],
    bottom: float,
    m4: list[Rect],
    m5: list[Rect],
    m6: list[Rect],
    v4: list[Rect],
    v5: list[Rect],
    *,
    reach_tracks: int = REACH,
    x_bounds: tuple[float, float] | None = None,
    taken_m5: set[int] | None = None,
) -> PinEscape | None:
    """Escape a congested pin via M4 pad -> M5 stub -> horizontal M6 -> M5 column."""
    near_m4 = {track: _near(m4, track) for track in tracks}
    stub_span = _tracks(
        px - M6_STUB_REACH * TRACK_PITCH, px + M6_STUB_REACH * TRACK_PITCH
    )
    stub_xs = sorted(stub_span, key=lambda s: (abs(s - px), s))
    lo_x = target - reach_tracks * TRACK_PITCH
    hi_x = target + reach_tracks * TRACK_PITCH
    if x_bounds is not None:
        lo_x = max(lo_x, x_bounds[0])
        hi_x = min(hi_x, x_bounds[1])
    col_xs = [
        cx
        for cx in sorted(_tracks(lo_x, hi_x), key=lambda c: (abs(c - target), c))
        if not (taken_m5 and cx in taken_m5)
    ]
    h5, h6 = M5_WIDTH // 2, M6_WIDTH // 2
    min_y6 = bottom + V5_M5_CAP + TIP_SPACE

    for track, around_m4 in near_m4.items():
        y6_candidates = sorted(
            _m6_tracks(
                max(min_y6, track - M6_TRACK_REACH * M6_PITCH),
                track + M6_TRACK_REACH * M6_PITCH,
            ),
            key=lambda y6: (abs(y6 - track), y6),
        )
        for x_stub in stub_xs:
            pad = _pad(px, x_stub)
            if not (_m4_clear(pad, track, around_m4) and _v4_clear(x_stub, track, v4)):
                continue
            m5_near_stub = _near_m5(m5, x_stub)
            for y6 in y6_candidates:
                stub_rect = (
                    x_stub - h5,
                    min(track - V4_M5_CAP, y6 - V5_M5_CAP),
                    x_stub + h5,
                    max(track + V4_M5_CAP, y6 + V5_M5_CAP),
                )
                if not (_m5_clear(stub_rect, m5_near_stub) and _v5_clear(x_stub, y6, v5)):
                    continue
                around_m6 = _near_m6(m6, y6)
                # Bound unobstructed M6 reach left/right of x_stub on y6.
                m6_lo, m6_hi = lo_x, hi_x
                for r in around_m6:
                    if _gap(y6 - h6, y6 + h6, r[1], r[3]) < M6_SIDE_SPACE:
                        if r[2] <= x_stub:
                            m6_lo = max(m6_lo, r[2] + TIP_SPACE - V5_M6_CAP)
                        elif r[0] >= x_stub:
                            m6_hi = min(m6_hi, r[0] - TIP_SPACE + V5_M6_CAP)
                v5_stub = (x_stub - h5, y6 - h6, x_stub + h5, y6 + h6)
                v5_local = [r for r in v5 if _gap(y6 - h6, y6 + h6, r[1], r[3]) < V5_SPACE]
                v5_local.append(v5_stub)
                for cx in col_xs:
                    if not (m6_lo <= cx <= m6_hi) or abs(cx - x_stub) < 2 * TRACK_PITCH:
                        continue
                    m6_pad = _m6_pad(x_stub, cx)
                    if not _m6_clear(m6_pad, y6, around_m6):
                        continue
                    if not _v5_clear(cx, y6, v5_local):
                        continue
                    route = PinEscape(
                        port,
                        cx,
                        track,
                        px,
                        pad,
                        bottom,
                        stub_x=x_stub,
                        m6_track=y6,
                        m6_pad=m6_pad,
                    )
                    m5_local = _near_m5(m5, cx)
                    if abs(cx - x_stub) < ADJACENT + M5_WIDTH:
                        m5_local.append(stub_rect)
                    if _m5_clear(route.column, m5_local):
                        return route
    return None


def _land(
    port: str,
    near: int,
    stripe: Rect,
    bottom: float,
    m5: list[Rect],
    v4: list[Rect],
    *,
    reach_tracks: int = REACH,
    taken_m5: set[int] | None = None,
) -> PinEscape | None:
    """A V4 on the drawn M4 `stripe`, at the free M5 track nearest `near`."""
    track = round((stripe[1] + stripe[3]) / 2)
    lo, hi = stripe[0] + V4_M4_CAP, stripe[2] - V4_M4_CAP
    span = _tracks(
        max(lo, near - reach_tracks * TRACK_PITCH),
        min(hi, near + reach_tracks * TRACK_PITCH),
    )
    for cx in sorted(span, key=lambda c: (abs(c - near), c)):
        if taken_m5 and cx in taken_m5:
            continue
        route = PinEscape(port, cx, track, None, None, bottom)
        if _m5_clear(route.column, m5) and _v4_clear(cx, track, v4):
            return route
    return None


def _rising(pins: list[_Pin]) -> list[_Pin]:
    """`pins` from the bottom of the macro up, each aimed at its own M3.

    A column fills its M5 track from the bottom edge up to its pin, so one low
    in the macro leaves the track free above it, where a higher pin's stub to M6
    can stand, while a high pin's column takes the track from every pin below.
    Routed in this order, each output finds the tracks beside its M3 as free as
    they will ever be: the lowest rows fill the lane's own M5 and the rest hop
    over them on M6 to columns further out.  The few pins that are not outputs
    go first, to keep their columns over their M3.
    """
    return sorted(
        (replace(p, target=p.x) for p in pins),
        key=lambda p: (p.port.startswith("Q["), min(p.tracks), p.x),
    )


def _route_signals(
    order: list[_Pin],
    reserved: dict[str, Rect],
    bottom: float,
    m4: list[Rect],
    m5: list[Rect],
    m6: list[Rect],
    v4: list[Rect],
    v5: list[Rect],
    *,
    reach_tracks: int = REACH,
    x_bounds: tuple[float, float] | None = None,
) -> tuple[list[PinEscape], list[Rect], list[Rect], list[Rect], list[Rect], list[Rect], set[int]]:
    """Route each pin in turn; a pin that finds no way out goes first next time.

    Direct M4 escapes are tried first.  If a pin is blocked on M4 (e.g. wide
    flow-through macros where stacked Q columns fill a row's free M4 tracks),
    it falls back to an M6 hop out to a free M5 column.

    When the passes in `order` run out, the pins route in `_rising`'s order,
    with the M6 hop from the first pass.  A macro that routes in `order` is
    drawn as it always was.
    """
    # First try pure M4 (preserving zero-M6 routes when M4 suffices); if a pass
    # fails on M4, allow M6 fallback for blocked pins.
    shut_out: _Pin | None = None
    for rising in (False, True):
        plan = _rising(order) if rising else list(order)
        first_m6_pass = 0 if rising else 2
        for attempt in range(MAX_ROUTING_PASSES):
            passed = _route_in_order(
                plan,
                reserved,
                bottom,
                m4,
                m5,
                m6,
                v4,
                v5,
                allow_m6=attempt >= first_m6_pass,
                reach_tracks=reach_tracks,
                x_bounds=x_bounds,
            )
            if not isinstance(passed, _Pin):
                return passed
            shut_out = passed
            plan.remove(passed)
            plan.insert(0, passed)
    assert shut_out is not None
    raise ValueError(
        f"no free M4/M6 track and M5 column for {shut_out.port} "
        f"({len(shut_out.tracks)} free tracks) in {MAX_ROUTING_PASSES} passes"
    )


def _route_in_order(
    order: list[_Pin],
    reserved: dict[str, Rect],
    bottom: float,
    m4: list[Rect],
    m5: list[Rect],
    m6: list[Rect],
    v4: list[Rect],
    v5: list[Rect],
    *,
    allow_m6: bool = False,
    reach_tracks: int = REACH,
    x_bounds: tuple[float, float] | None = None,
) -> tuple[list[PinEscape], list[Rect], list[Rect], list[Rect], list[Rect], list[Rect], set[int]] | _Pin:
    """Route `order` on copies of the drawn metal, or return the pin that failed."""
    m4, m5, m6, v4, v5 = [*m4], [*m5], [*m6], [*v4], [*v5]
    waiting = dict(reserved)
    taken_m5: set[int] = set()
    routes = []
    for pin in order:
        others = [*m4, *(r for q, r in waiting.items() if q != pin.port)]
        route = _escape(
            pin.port,
            pin.x,
            pin.target,
            pin.tracks,
            bottom,
            others,
            m5,
            v4,
            reach_tracks=reach_tracks,
            x_bounds=x_bounds,
            taken_m5=taken_m5,
        )
        if route is None and allow_m6:
            route = _escape_m6(
                pin.port,
                pin.x,
                pin.target,
                pin.tracks,
                bottom,
                others,
                m5,
                m6,
                v4,
                v5,
                reach_tracks=reach_tracks,
                x_bounds=x_bounds,
                taken_m5=taken_m5,
            )
        if route is None:
            return pin
        waiting.pop(pin.port, None)
        routes.append(route)
        _add_route(route, m4, m5, m6, v4, v5, taken_m5)
    return routes, m4, m5, m6, v4, v5, taken_m5


def _add_route(
    route: PinEscape,
    m4: list[Rect],
    m5: list[Rect],
    m6: list[Rect],
    v4: list[Rect],
    v5: list[Rect],
    taken_m5: set[int] | None = None,
) -> None:
    m5.append(route.column)
    if taken_m5 is not None:
        taken_m5.add(route.x)
    h5 = M5_WIDTH // 2
    v4_x = route.stub_x if route.stub_x is not None else route.x
    v4.append((v4_x - h5, route.track - h5, v4_x + h5, route.track + h5))
    if route.pad is not None:
        m4.append(_bar(route.pad, route.track))
    for t_y, _, t_pad in route.extra_taps:
        v4.append((route.x - h5, t_y - h5, route.x + h5, t_y + h5))
        if t_pad is not None:
            m4.append(_bar(t_pad, t_y))
    if route.m5_stub is not None and route.m6_track is not None and route.m6_pad is not None:
        assert route.stub_x is not None
        h6 = M6_WIDTH // 2
        m5.append(route.m5_stub)
        m6.append(_bar_m6(route.m6_pad, route.m6_track))
        v5.append((route.stub_x - h5, route.m6_track - h6, route.stub_x + h5, route.m6_track + h6))
        v5.append((route.x - h5, route.m6_track - h6, route.x + h5, route.m6_track + h6))


def _plan_mesh_pins(
    spec: RomDecoderSpec,
    cell: Any,
    bottom: float,
    y_top: float,
    m4: list[Rect],
    m5: list[Rect],
    m6: list[Rect],
    v4: list[Rect],
    v5: list[Rect],
    taken_m5: set[int],
    *,
    reach_tracks: int,
    x_bounds: tuple[float, float] | None,
) -> list[PinEscape]:
    """Obstacle-aware full-height M5 VSS and VDD straps over the array."""
    v3 = _rects(cell, "V3")
    h4, h5 = M4_WIDTH // 2, M5_WIDTH // 2
    mesh_routes: list[PinEscape] = []

    def record(route: PinEscape) -> None:
        mesh_routes.append(route)
        _add_route(route, m4, m5, m6, v4, v5, taken_m5)
        for t_y, v3_x, _ in ((route.track, route.via3_x, route.pad), *route.extra_taps):
            if v3_x is not None:
                v3.append((v3_x - HALF, t_y - h4, v3_x + HALF, t_y + h4))

    for x_s, spans in spec.vss_mesh_columns:
        lo_x = float(x_s - reach_tracks * TRACK_PITCH)
        hi_x = float(x_s + reach_tracks * TRACK_PITCH)
        if x_bounds is not None:
            lo_x = max(lo_x, x_bounds[0])
            hi_x = min(hi_x, x_bounds[1])
        span_tracks = [
            (
                [
                    t
                    for t in _crossing((x_s - HALF, y_lo, x_s + HALF, y_hi))
                    if bottom + V4_M5_CAP <= t <= y_top - V4_M5_CAP
                    and _v3_clear(x_s, t, v3)
                ],
                v2_ys,
            )
            for y_lo, y_hi, v2_ys in spans
        ]
        placed_vss: PinEscape | None = None
        for cx in sorted(_tracks(lo_x, hi_x), key=lambda c: (abs(c - x_s), c)):
            if cx in taken_m5:
                continue
            col_rect = (cx - h5, bottom, cx + h5, y_top)
            if not _m5_clear(col_rect, _near_m5(m5, cx)):
                continue
            pad = _pad(x_s, cx)
            taps: list[tuple[int, int | None, tuple[int, int] | None]] = []
            ok = True
            for cand_ts, v2_ys in span_tracks:
                span_taps = 0
                for y_target in v2_ys:
                    for t in sorted(cand_ts, key=lambda ty: (abs(ty - y_target), ty)):
                        if any(abs(t - pt) < 2 * TRACK_PITCH for pt, _, _ in taps):
                            continue
                        if not _m4_clear(pad, t, _near(m4, t)):
                            continue
                        if not _v4_clear(cx, t, v4):
                            continue
                        taps.append((t, x_s, pad))
                        span_taps += 1
                        break
                if span_taps == 0:
                    ok = False
                    break
            if ok and taps:
                t0, v3_0, pad_0 = taps[0]
                placed_vss = PinEscape(
                    "VSS",
                    cx,
                    t0,
                    v3_0,
                    pad_0,
                    bottom,
                    top=y_top,
                    extra_taps=tuple(taps[1:]),
                )
                break
        if placed_vss is None:
            raise ValueError(f"no free M5 mesh column for VSS at x={x_s}")
        record(placed_vss)

    y_vdd_bot = spec.vdd_stripe_y
    stripe_bot = next(
        r for r in m4 if r[1] < y_vdd_bot < r[3] and r[2] - r[0] > M4_WIDTH * 20
    )
    stripes_vdd = [stripe_bot]
    if spec.banks == 2:
        y_vdd_top = spec.top_vdd_stripe_y
        stripe_top = next(
            r for r in m4 if r[1] < y_vdd_top < r[3] and r[2] - r[0] > M4_WIDTH * 20
        )
        stripes_vdd.append(stripe_top)
    vdd_lo = max(st[0] + V4_M4_CAP for st in stripes_vdd)
    vdd_hi = min(st[2] - V4_M4_CAP for st in stripes_vdd)
    if x_bounds is not None:
        vdd_lo = max(vdd_lo, x_bounds[0])
        vdd_hi = min(vdd_hi, x_bounds[1])
    vdd_ys = [round((st[1] + st[3]) / 2) for st in stripes_vdd]

    for x_s, _ in spec.vss_mesh_columns:
        near = min(max(x_s + 2 * TRACK_PITCH, int(vdd_lo)), int(vdd_hi))
        lo_x = max(vdd_lo, near - reach_tracks * TRACK_PITCH)
        hi_x = min(vdd_hi, near + reach_tracks * TRACK_PITCH)
        placed_vdd: PinEscape | None = None
        for cx in sorted(_tracks(lo_x, hi_x), key=lambda c: (abs(c - near), c)):
            if cx in taken_m5:
                continue
            col_rect = (cx - h5, bottom, cx + h5, y_top)
            if not _m5_clear(col_rect, _near_m5(m5, cx)):
                continue
            if not all(_v4_clear(cx, ty, v4) for ty in vdd_ys):
                continue
            placed_vdd = PinEscape(
                "VDD",
                cx,
                vdd_ys[0],
                None,
                None,
                bottom,
                top=y_top,
                extra_taps=tuple((ty, None, None) for ty in vdd_ys[1:]),
            )
            break
        if placed_vdd is None:
            raise ValueError(f"no free M5 mesh column for VDD near x={x_s}")
        record(placed_vdd)

    return mesh_routes


def _m3_at(m3: list[Rect], x: float, y: float) -> Rect | None:
    """The M3 column centred on `x` that holds ``(x, y)``."""
    under = [
        r for r in m3 if r[0] <= x - HALF and x + HALF <= r[2] and r[1] <= y <= r[3]
    ]
    return max(under, key=lambda r: r[3] - r[1], default=None)


def _crossing(shape: Rect) -> range:
    """The M4 tracks a V3 can land on along the M3 `shape`."""
    return _tracks(shape[1] + V3_M3_CAP, shape[3] - V3_M3_CAP)


def plan_macro_pins(spec: RomDecoderSpec, cell: Any) -> list[PinEscape]:
    """Every pin's escape from `cell`, the macro `build_rom` drew for `spec`.

    Signals go first, those with the fewest free M4 tracks ahead of the rest,
    then one ``VSS`` per VSS strap and one ``VDD`` beside each VDD strap.  A
    signal with no way out raises; a supply strap with none is skipped, but
    each supply needs one.
    """
    m3, m4, m5, m6, v4, v5 = (
        _rects(cell, layer) for layer in ("M3", "M4", "M5", "M6", "V4", "V5")
    )
    (x_min, bottom), (x_max, y_top) = cell.get_bounding_box()
    bottom, y_top = float(bottom), float(y_top)
    routes: list[PinEscape] = []

    pins = []
    for port, (px, py) in spec.interface_points.items():
        shape = _m3_at(m3, px, py)
        if shape is None:
            raise ValueError(f"no M3 under {port} at {(px, py)}")
        x = int(px)
        tracks = [t for t in _crossing(shape) if _m4_clear(_pad(x, x), t, _near(m4, t))]
        if not tracks:
            raise ValueError(f"no free M4 track crosses {port}'s M3")
        pins.append(_Pin(port, x, tracks))

    reach_tracks = max(REACH, len(pins) + 64)
    # Clamp pin M5 columns inside the macro footprint whenever it fits all pins.
    x_bounds: tuple[float, float] | None = None
    if x_max - x_min >= (len(pins) + 32) * TRACK_PITCH:
        x_bounds = (float(x_min) + M5_WIDTH, float(x_max) - M5_WIDTH)

    # Reserve each pin's local M4 landing pad on its first free track so an
    # earlier sibling in the same row cannot block its V3 -> M4 launch point.
    reserved = {
        p.port: _bar(_pad(p.x, p.x), p.tracks[0])
        for p in pins
        if len(p.tracks) == 1 or p.port.startswith("Q[")
    }
    for pin in pins:
        _reach(
            pin,
            [*m4, *(r for q, r in reserved.items() if q != pin.port)],
            reach_tracks=reach_tracks,
            x_bounds=x_bounds,
        )
    _assign(pins, reach_tracks=reach_tracks)
    order = sorted(pins, key=lambda p: (len(p.tracks), abs(p.target - p.x), p.port))
    routed, m4, m5, m6, v4, v5, taken_m5 = _route_signals(
        order,
        reserved,
        bottom,
        m4,
        m5,
        m6,
        v4,
        v5,
        reach_tracks=reach_tracks,
        x_bounds=x_bounds,
    )
    routes += routed

    def take(route: PinEscape) -> None:
        routes.append(route)
        _add_route(route, m4, m5, m6, v4, v5, taken_m5)

    if spec.m5_mesh:
        routes += _plan_mesh_pins(
            spec,
            cell,
            bottom,
            y_top,
            m4,
            m5,
            m6,
            v4,
            v5,
            taken_m5,
            reach_tracks=reach_tracks,
            x_bounds=x_bounds,
        )

    for x, y in spec.vss_strap_points:
        shape = _m3_at(m3, x, y)
        route = shape and _escape(
            "VSS",
            x,
            x,
            _crossing(shape),
            bottom,
            m4,
            m5,
            v4,
            reach_tracks=reach_tracks,
            x_bounds=x_bounds,
            taken_m5=taken_m5,
        )
        if route:
            take(route)
    y = spec.vdd_stripe_y
    stripe = next(r for r in m4 if r[1] < y < r[3] and r[2] - r[0] > M4_WIDTH * 100)
    for x in spec.vdd_strap_xs:
        route = _land(
            "VDD",
            x,
            stripe,
            bottom,
            m5,
            v4,
            reach_tracks=reach_tracks,
            taken_m5=taken_m5,
        )
        if route:
            take(route)
    for net in ("VSS", "VDD"):
        if not any(r.port == net for r in routes):
            raise ValueError(f"no free M5 column for {net}")
    return routes


def draw_macro_pins(spec: RomDecoderSpec, cell: Any) -> list[PinEscape]:
    """Draw `plan_macro_pins` into `cell` and label each column at the edge."""
    gdspy = require_gdspy()
    routes = plan_macro_pins(spec, cell)
    h4, h5, h6 = M4_WIDTH // 2, M5_WIDTH // 2, M6_WIDTH // 2
    layer, texttype = PIN_LAYERS["M5"]
    for r in routes:
        if r.via3_x is not None:
            assert r.pad is not None
            box(
                cell,
                "V3",
                r.via3_x - HALF,
                r.track - h4,
                r.via3_x + HALF,
                r.track + h4,
            )
            box(cell, "M4", r.pad[0], r.track - h4, r.pad[1], r.track + h4)
        v4_x = r.stub_x if r.stub_x is not None else r.x
        box(cell, "V4", v4_x - h5, r.track - h5, v4_x + h5, r.track + h5)
        for t_y, v3_x, t_pad in r.extra_taps:
            if v3_x is not None:
                assert t_pad is not None
                box(cell, "V3", v3_x - HALF, t_y - h4, v3_x + HALF, t_y + h4)
                box(cell, "M4", t_pad[0], t_y - h4, t_pad[1], t_y + h4)
            box(cell, "V4", r.x - h5, t_y - h5, r.x + h5, t_y + h5)
        if r.m5_stub is not None and r.m6_track is not None and r.m6_pad is not None:
            assert r.stub_x is not None
            box(cell, "M5", *r.m5_stub)
            box(cell, "V5", r.stub_x - h5, r.m6_track - h6, r.stub_x + h5, r.m6_track + h6)
            box(cell, "M6", r.m6_pad[0], r.m6_track - h6, r.m6_pad[1], r.m6_track + h6)
            box(cell, "V5", r.x - h5, r.m6_track - h6, r.x + h5, r.m6_track + h6)
        box(cell, "M5", *r.column)
        cell.add(
            gdspy.Label(r.port, (r.x, r.bottom + h5), layer=layer, texttype=texttype)
        )
    return routes
