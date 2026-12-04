"""The split 6T macro's supply grid: M5 straps at its edges, M4 ties to every column.

Four M5 straps run the macro's full height, VSS outside VDD at each edge
(`straps`).  They are the macro's supply pins, as the NOR ROM's M5 straps
are.  The band's routing keeps its risers off their tracks.

Each column's spine carries its supplies on four M3 lines: ``VSS`` and
``VDD`` towards the left half, ``VDD.R`` and ``VSS.R`` towards the right.  A
column ties each supply's two lines to its two straps with one M4 tie across
the macro's full width (`column_ties`): V3s on the lines, V4s on the straps.
The arrays have no M4 of their own; the ties' heights (`TIE_Y`) are the two
the spine's M4 leaves clear across its width, between the windows the
stack's jogs take (`stack.WINDOWS`), which pack around them as obstacles.
So the ties also join the macro's left and right straps.

All lengths nm: x in the macro's frame (the columns' left edge at 0), y from
a column's foot.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import rect, require_gdstk
from ..sram1r1w.strips import _via_cells
from .column import io_spec
from .jogs import Shape, conflict

__all__ = ["TIE_Y", "Tie", "column_ties", "draw_straps", "draw_ties", "straps", "tie_band"]

M1, M2, M3 = LAYERS["M1"]["layer"], LAYERS["M2"]["layer"], LAYERS["M3"]["layer"]
V1, V2 = LAYERS["V1"]["layer"], LAYERS["V2"]["layer"]
M4, M5 = LAYERS["M4"]["layer"], LAYERS["M5"]["layer"]
PIN_TEXTTYPE = 251
TRACK, TRACK_OFFSET = 48, 12
#: The V4's M4 and M5 pads reach 23 nm from its centre.
PAD = 23
#: M4's vertices sit on a 24 nm grid in x (M4.AUX.1), its lines' centres on
#: 12 + 48k in y (M4.AUX.2): a V4 on an M5 track takes an M4 pad 36 nm each way.
GRID_X, GRID_PAD = 24, 36
#: Each supply's spine lines' offsets in the spine, and the height (from the
#: column's foot) of its tie: the spine's M4 leaves 384-411 and 750-797 clear
#: across its width, between the jog windows (145-235 and 809-1077).
_SPINE = io_spec()
LINES = {
    "VSS": (round(_SPINE.straps["VSS"]), round(_SPINE.right_straps["VSS"])),
    "VDD": (round(_SPINE.straps["VDD"]), round(_SPINE.right_straps["VDD"])),
}
TIE_Y = {"VSS": 396, "VDD": 760}


def _track_up(v: int) -> int:
    return -(-(v - TRACK_OFFSET) // TRACK) * TRACK + TRACK_OFFSET


def _track_down(v: int) -> int:
    return (v - TRACK_OFFSET) // TRACK * TRACK + TRACK_OFFSET


def straps(x_left: int, x_right: int) -> dict[str, dict[str, int]]:
    """Each edge's strap x, VSS outermost, on the M5 tracks (12 nm past a
    multiple of 48) whose on-grid M4 pads stay inside the macro."""
    vss_left = _track_up(x_left + GRID_PAD)
    vss_right = _track_down(x_right - GRID_PAD)
    return {
        "left": {"VSS": vss_left, "VDD": vss_left + TRACK},
        "right": {"VSS": vss_right, "VDD": vss_right - TRACK},
    }


@dataclass(frozen=True)
class Tie:
    """An M4 tie at height `y`: V3s on the spine lines at `lines`, V4s on the
    straps at `straps`."""

    net: str
    lines: tuple[int, ...]
    straps: tuple[int, ...]
    y: int

    @property
    def shape(self) -> Shape:
        xs = (*self.lines, *self.straps)
        lo, hi = min(xs) - PAD, max(xs) + PAD
        return Shape(lo // GRID_X * GRID_X, self.y - 12, -(-hi // GRID_X) * GRID_X, self.y + 12)


def column_ties(
    io_x: int, xs: dict[str, dict[str, int]], foot: int, track: int | None = None, obstacles: Sequence[Shape] = ()
) -> list[Tie]:
    """The two ties of the column whose foot is at `foot`, its spine at `io_x`.

    Given `track` (a height above the foot, mod 48, of an M4 track), each tie
    takes the track nearest its `TIE_Y` that keeps the M4 rules with
    `obstacles` (the spine's M4, in the same frame).
    """
    ties = []
    for net in ("VSS", "VDD"):
        lines, ends = tuple(io_x + o for o in LINES[net]), (xs["left"][net], xs["right"][net])
        if track is None:
            ties.append(Tie(net, lines, ends, foot + TIE_Y[net]))
            continue
        near = TIE_Y[net] + (track - TIE_Y[net]) % TRACK
        for c in sorted((near - 2 * TRACK, near - TRACK, near, near + TRACK), key=lambda c: abs(c - TIE_Y[net])):
            tie = Tie(net, lines, ends, foot + c)
            if not any(conflict(tie.shape, s) for s in obstacles):
                ties.append(tie)
                break
        else:
            raise RuntimeError(f"no M4 track for the column's {net} tie near {TIE_Y[net]} nm")
    return ties


def draw_ties(cell: Any, library: Any, ties: list[Tie]) -> None:
    """Each tie's M4, its V3s on the lines and its V4s (with M5 pads) on the straps."""
    gdstk = require_gdstk()
    via34, via45 = _via_cells(library)
    for t in ties:
        s = t.shape
        rect(cell, (s.x0 / 1000, s.y0 / 1000, s.x1 / 1000, s.y1 / 1000), M4)
        for x in t.lines:
            cell.add(gdstk.Reference(via34, (x / 1000, t.y / 1000)))
        for x in t.straps:
            cell.add(gdstk.Reference(via45, (x / 1000, t.y / 1000)))


def draw_straps(cell: Any, xs: dict[str, dict[str, int]], y0: float, y1: float) -> None:
    """The four M5 straps from `y0` to `y1` (um), each labelled as a pin at its middle."""
    gdstk = require_gdstk()
    for side in xs.values():
        for net, x in side.items():
            rect(cell, ((x - 12) / 1000, y0, (x + 12) / 1000, y1), M5)
            cell.add(gdstk.Label(net, (x / 1000, (y0 + y1) / 2), layer=M5, texttype=PIN_TEXTTYPE))


def _box(p: Any) -> tuple[int, int, int, int]:
    (a, b), (c, d) = p.bounding_box()
    return round(a * 1000), round(b * 1000), round(c * 1000), round(d * 1000)


def _near(boxes: list[tuple[int, int, int, int]], box: tuple[int, int, int, int], space: int) -> bool:
    x0, y0, x1, y1 = box
    return any(a < x1 + space and c > x0 - space and b < y1 + space and d > y0 - space for a, b, c, d in boxes)


#: Spacings (nm): M1, M2 and M3 lines, and V1/V2 cuts.
M1_SPACE, M2_SPACE, M3_SPACE, VIA_SPACE = 18, 18, 18, 18
#: Distance (nm) between the V3/V4 drops from each M3 strap to its M5 strap.
DROP_PITCH = 1000
#: The M3 straps run this far (nm) past the band's edges, into the columns'
#: clear corners, so the V2s on its edge rails have their M3 end enclosure
#: (V2.M3.EN.2).
END = 40


def tie_band(cell: Any, library: Any, xs: dict[str, dict[str, int]], box: tuple[int, int, int, int],
             skip: tuple[int, int] = (0, 0), end: int = END) -> list[str]:
    """Tie the band's M1 rails to M3 straps under the M5 straps, and those to the M5.

    Each rail (a horizontal M1 run, its net from the M1 label on it) is run on
    to the band's edges where nothing else on M1 is in the way, and takes a
    V1, an M2 pad and a V2 on each M3 strap of its net it reaches.  The M3
    straps run the band's height; V3s and V4s join them to the M5 straps
    above wherever M4 is clear.  `box` is the band's (x0, y0, x1, y1), nm.
    Rails with y in `skip` (the replica column,
    tied as a column) are left alone.  The M3 straps reach `end` past the
    band's edges (negative: they stop inside it, and rails beyond them are
    left to the columns they are shared with).  Returns the rails (``"net@y"``) that
    reached no strap.
    """  # fmt: skip
    gdstk = require_gdstk()
    via34, via45 = _via_cells(library)
    polys = [(p.layer, _box(p)) for p in cell.get_polygons(depth=None) if p.datatype == 0]
    on = {layer: [b for lay, b in polys if lay == layer] for layer in (M1, M2, M3, M4, V1, V2)}
    x_left, bottom, x_right, top = box
    labels = [(lb.text, round(lb.origin[0] * 1000), round(lb.origin[1] * 1000))
              for lb in cell.get_labels(depth=None) if lb.layer == M1 and lb.text in ("VDD", "VSS")]  # fmt: skip

    # Rails: horizontal M1 runs at least 150 nm long, merged per y from
    # pieces that touch (a strip's rail is one piece per slice).
    pieces: dict[tuple[int, int], list[list[int]]] = {}
    for x0, y0, x1, y1 in sorted(on[M1]):
        if y1 - y0 <= 30 and not skip[0] <= y0 <= skip[1]:
            merged = pieces.setdefault((y0, y1), [])
            if merged and x0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], x1)
            else:
                merged.append([x0, x1])
    runs = {key: [r for r in rs if r[1] - r[0] >= 150] for key, rs in pieces.items()}
    runs = {key: rs for key, rs in runs.items() if rs}

    def net_of(y0: int, y1: int, x0: int, x1: int) -> str | None:
        found = {t for t, lx, ly in labels if x0 <= lx <= x1 and y0 <= ly <= y1}
        return found.pop() if len(found) == 1 else None

    strap_m3 = {x: net for side in xs.values() for net, x in side.items()}
    untied = []
    for (y0, y1), segs in sorted(runs.items()):
        for k, (x0, x1) in enumerate(segs):
            net = net_of(y0, y1, x0, x1) or next(
                (n for a, b in segs if (n := net_of(y0, y1, a, b))), None)  # fmt: skip
            if net is None:
                continue
            if not bottom - end + 9 <= (y0 + y1) // 2 <= top + end - 9:  # past the straps: the columns tie it
                continue
            others = [b for b in on[M1] if not (b[1] == y0 and b[3] == y1 and x0 <= b[0] and b[2] <= x1)]
            if k == 0 and x0 > x_left and not _near(others, (x_left, y0, x0, y1), M1_SPACE):
                rect(cell, (x_left / 1000, y0 / 1000, x0 / 1000, y1 / 1000), M1)
                x0 = x_left
            if k == len(segs) - 1 and x1 < x_right and not _near(others, (x1, y0, x_right, y1), M1_SPACE):
                rect(cell, (x1 / 1000, y0 / 1000, x_right / 1000, y1 / 1000), M1)
                x1 = x_right
            tied = False
            y = (y0 + y1) // 2
            for x, n in strap_m3.items():
                if n != net or not x0 <= x - 14 or not x + 14 <= x1:
                    continue
                pad, cut = (x - 15, y - 9, x + 15, y + 9), (x - 9, y - 9, x + 9, y + 9)
                if _near(on[M2], pad, M2_SPACE) or _near(on[V1] + on[V2], cut, VIA_SPACE):
                    continue
                rect(cell, tuple(v / 1000 for v in cut), V1)
                rect(cell, tuple(v / 1000 for v in pad), M2)
                rect(cell, tuple(v / 1000 for v in cut), V2)
                tied = True
            if not tied:
                untied.append(f"{net}@{y} ({x0}..{x1})")

    # The M3 straps, and their drops to the M5 straps.
    for x in strap_m3:
        strap = (x - 9, bottom - end, x + 9, top + end)
        if _near(on[M3], strap, M3_SPACE):
            raise RuntimeError(f"the supply strap at x = {x} nm meets the band's M3")
        rect(cell, tuple(v / 1000 for v in strap), M3)
        last = None
        first = bottom + 60 + (TRACK_OFFSET - bottom - 60) % TRACK
        for y in range(first, top - 60, TRACK):  # on the M4 tracks
            if last is not None and y - last < DROP_PITCH:
                continue
            pad = Shape(x - GRID_PAD, y - 12, x + GRID_PAD, y + 12)
            if any(conflict(pad, Shape(*b)) for b in on[M4]):
                continue
            rect(cell, (pad.x0 / 1000, pad.y0 / 1000, pad.x1 / 1000, pad.y1 / 1000), M4)
            cell.add(gdstk.Reference(via34, (x / 1000, y / 1000)), gdstk.Reference(via45, (x / 1000, y / 1000)))
            on[M4].append((pad.x0, pad.y0, pad.x1, pad.y1))
            last = y
        if last is None:
            raise RuntimeError(f"no room on M4 to join the supply strap at x = {x} nm to its M5")
    return untied
