"""Short M4 jogs from an M3 pin to an M5 line, packed onto tracks by the M4 rules.

A jog joins a V3 on an M3 pin to a V4 on an M5 line, or two V3s.  Its ends
sit half a gate pitch past a multiple of 54 nm (`control_end._end`), so the
ends of two jogs on neighbouring tracks are aligned or 54 nm or more apart,
and their overlap 0 or 54 nm or more.  Against other M4 (the spine's own,
which is not on that grid) each candidate is checked by the rules directly:

* M4.S.1, 24 nm between M4 facing in y; M4.S.2, 40 nm between line ends;
  M4.S.3, 40 nm corner to corner;
* M4.S.4, line ends within 72 nm in y aligned or 40 nm or more apart;
* M4.S.5, lines within 72 nm in y overlapping by 0 or 44 nm or more.

A jog that breaks one of them is lengthened a grid step at either end, then
tried on the next track.  All lengths nm.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

from .control_end import _end

__all__ = ["TRACK", "TRACK_OFFSET", "Jog", "Shape", "on_tracks", "pack_jogs", "pack_on_tracks", "span"]

HALF = 12  # an M4 line's half width
SPACE, END_SPACE, CORNER, WITHIN, STAGGER, RUN = 24, 40, 40, 72, 40, 44
STEP = 54


@dataclass(frozen=True)
class Shape:
    """An M4 rectangle."""

    x0: int
    y0: int
    x1: int
    y1: int


@dataclass(frozen=True)
class Jog:
    """M4 to draw: from `lo` to `hi` on the track at `y`."""

    lo: int
    hi: int
    y: int

    @property
    def shape(self) -> Shape:
        return Shape(self.lo, self.y - HALF, self.hi, self.y + HALF)


#: The M4 tracks: line centres 12 nm past a multiple of 48 in the macro's
#: frame (M4.AUX.2), so their edges are on its 24 nm grid (M4.AUX.1).
TRACK, TRACK_OFFSET = 48, 12


def on_tracks(foot: int, lo: int, hi: int, offset: int = TRACK_OFFSET) -> list[int]:
    """The heights in ``[lo, hi]`` above a column's `foot` on the M4 tracks,
    where a frame's tracks are `offset` past a multiple of 48."""
    first = lo + (offset - foot - lo) % TRACK
    return list(range(first, hi + 1, TRACK))


def pack_on_tracks(
    wanted: list[tuple[str, tuple[int, int], int, tuple[int, int]]],
    obstacles: Sequence[Shape] = (),
    offset: int = TRACK_OFFSET,
    *,
    reach: int = 3,
) -> dict[str, Jog]:
    """Jogs that compete for one window: ``(key, (lo, hi), foot, window)``,
    with as many on the M4 tracks as fit.

    Each jog may take any height in its window, its tracks first, then every
    6 nm between them (M4.AUX); at each height it takes the shortest
    lengthening (up to `reach` grid steps either end) clear of the obstacles
    and the jogs placed before it.  A depth-first search keeps the first
    placement with the most jogs on tracks.
    """
    options = []
    for key, (lo, hi), foot, (w0, w1) in wanted:
        on = [foot + c for c in on_tracks(foot, w0, w1, offset)]
        off = [foot + c for c in range(w0, w1 + 1, 6) if foot + c not in on]
        options.append((key, lo, hi, [(y, True) for y in on] + [(y, False) for y in off]))
    best: list[tuple[int, dict[str, Jog]]] = []

    def fit(lo: int, hi: int, y: int, shapes: list[Shape]) -> Jog | None:
        for a, b in sorted(product(range(reach + 1), repeat=2), key=sum):
            jog = Jog(lo - a * STEP, hi + b * STEP, y)
            if not any(conflict(jog.shape, s) for s in shapes):
                return jog
        return None

    def search(k: int, placed: dict[str, Jog], score: int) -> None:
        if best and score + len(options) - k <= best[0][0]:
            return  # cannot beat the best
        if k == len(options):
            best[:] = [(score, dict(placed))]
            return
        key, lo, hi, ys = options[k]
        shapes = [*obstacles, *(j.shape for j in placed.values())]
        for y, on in ys:
            jog = fit(lo, hi, y, shapes)
            if jog is None:
                continue
            placed[key] = jog
            search(k + 1, placed, score + on)
            del placed[key]
            if best and best[0][0] == len(options):
                return

    search(0, {}, 0)
    if not best:
        raise RuntimeError(f"no M4 room for the jogs of {[w[0] for w in wanted]}")
    return best[0][1]


def span(*xs: float) -> tuple[int, int]:
    """The grid span covering a via pad (24 nm either way) at each of `xs` (nm)."""
    return _end(min(xs) - 24, -1), _end(max(xs) + 24, 1)


def conflict(a: Shape, b: Shape) -> bool:
    """Whether two M4 rectangles break one of the rules in the module docstring."""
    dy = max(b.y0 - a.y1, a.y0 - b.y1)  # < 0: they share a track
    dx = max(b.x0 - a.x1, a.x0 - b.x1)  # < 0: their x ranges overlap
    if dy < 0:
        return dx < END_SPACE
    if dx < 0 and dy < SPACE:
        return True
    if dx >= 0 and math.hypot(dx, dy) < CORNER:
        return True
    if dy < WITHIN:
        if any(0 < abs(p - q) < STAGGER for p in (a.x0, a.x1) for q in (b.x0, b.x1)):
            return True
        run = min(a.x1, b.x1) - max(a.x0, b.x0)
        if 0 < run < RUN:
            return True
    return False


def pack_jogs(
    wanted: list[tuple[str, tuple[int, int], list[int]]],
    obstacles: Sequence[Shape] = (),
    *,
    reach: int = 3,
) -> dict[str, Jog]:
    """Place each jog, in order: ``(key, (lo, hi), candidate track ys)``.

    Each is tried on its tracks in order, at its span and then lengthened by
    up to `reach` grid steps at either end; the first placement clear of the
    obstacles and the jogs before it wins.
    """
    placed: dict[str, Jog] = {}
    for key, (lo, hi), ys in wanted:
        found = None
        for y in ys:
            for a, b in sorted(product(range(reach + 1), repeat=2), key=sum):
                jog = Jog(lo - a * STEP, hi + b * STEP, y)
                if not any(conflict(jog.shape, s) for s in [*obstacles, *(j.shape for j in placed.values())]):
                    found = jog
                    break
            if found:
                break
        if found is None:
            raise RuntimeError(f"no M4 track for the jog of {key} ({lo}..{hi}) on {ys}")
        placed[key] = found
    return placed
