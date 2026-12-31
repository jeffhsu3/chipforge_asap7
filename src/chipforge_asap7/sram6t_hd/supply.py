"""Supply grid for the split 6T 1:1:1 HD macro: edge M5 straps and column M4 ties.

Reuses the strap/band primitives from :mod:`chipforge_asap7.sram6t.supply`
with the 216 nm spine's M3 strap offsets and ``TIE_Y = {"VSS": 444, "VDD": 492}``
placed in the open middle window ``[252, 684]`` nm of the 864 nm column.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..sram6t.jogs import Shape, conflict
from ..sram6t.supply import TRACK, Tie, draw_straps, draw_ties, straps, tie_band
from .column import io_spec

__all__ = ["LINES", "TIE_Y", "Tie", "column_ties", "draw_straps", "draw_ties", "straps", "tie_band"]

_SPINE = io_spec()
LINES: dict[str, tuple[int, int]] = {
    "VSS": (round(_SPINE.left_straps["VSS"]), round(_SPINE.right_straps["VSS"])),
    "VDD": (round(_SPINE.left_straps["VDD"]), round(_SPINE.right_straps["VDD"])),
}
#: Full-width M4 supply ties in the 864 nm column frame (centred at 462 / 510 nm
#: so every M4 phase 0..47 keeps >= 4 lower tracks for WRENA/WRENAN/DLCK/DLCKB
#: and >= 4 upper tracks for SAE/Q/guard/DIN, while p=30 lands on 462/510 and
#: p=12 lands on 444/492).
TIE_Y: dict[str, int] = {"VSS": 462, "VDD": 510}


def column_ties(
    io_x: int,
    xs: dict[str, dict[str, int]],
    foot: int,
    track: int | None = None,
    obstacles: Sequence[Shape] = (),
) -> list[Tie]:
    """Two full-width M4 supply ties for one 864 nm column at `foot` with spine at `io_x`."""
    ties: list[Tie] = []
    for net in ("VSS", "VDD"):
        lines = tuple(io_x + o for o in LINES[net])
        ends = (xs["left"][net], xs["right"][net])
        if track is None:
            ties.append(Tie(net, lines, ends, foot + TIE_Y[net]))
            continue
        near = TIE_Y[net] + (track - TIE_Y[net]) % TRACK
        candidates = sorted(
            (near - 2 * TRACK, near - TRACK, near, near + TRACK),
            key=lambda c: abs(c - TIE_Y[net]),
        )
        for c in candidates:
            tie = Tie(net, lines, ends, foot + c)
            if not any(conflict(tie.shape, s) for s in obstacles) and not any(
                conflict(tie.shape, prev.shape) for prev in ties
            ):
                ties.append(tie)
                break
        else:
            raise RuntimeError(f"no M4 track for the HD column's {net} tie near {TIE_Y[net]} nm")
    return ties
