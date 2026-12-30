"""Wordline driver strips under a split 6T 1:1:1 HD column: one under each half array.

Mirrors :mod:`chipforge_asap7.sram6t.strips` for the 108 x 216 nm HD array
geometry (`sram6t_hd.array.half_geometry`).
"""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Any

from ..devices.driver_slice import DriverSliceSpec
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.strips import (
    B_JOIN,
    BOUNDARY,
    M3,
    M4,
    PIN_TEXTTYPE,
    SLICE_WIDTH,
    SUPPORT,
    V2,
    V3,
    WORDLINE_PITCH,
    _slice_cells,
    _snap,
)
from ..sram6t.strips import ONE_TAP_STRIP_UM, strips_netlist, strips_pins
from .array import half_geometry
from .cells import CellLibrary

__all__ = ["ONE_TAP_STRIP_UM", "build_strips", "strips_netlist", "strips_pins"]


def _wordline_x(column: Any) -> dict[int, float]:
    found = {}
    for lb in column.labels:
        m = re.fullmatch(r"WL\[(\d+)\]", lb.text)
        if m:
            found[int(m[1])] = float(lb.origin[0])
    return found


def _build_strip(cells: CellLibrary, column: Any, spec: DriverSliceSpec, wordlines: int) -> Any:
    gdstk = require_gdstk()
    library = cells.library
    name = f"wl6t_hd_strip_{spec.cell_name}_x{wordlines // 4}"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found
    parts = _slice_cells(spec, library)
    slice_cell = parts["slice"]
    x_of = _wordline_x(column)
    if sorted(x_of) != list(range(wordlines)):
        raise ValueError(f"{column.name}: no WL[0..{wordlines}) labels")
    _, _, _, height = edge_boundary(slice_cell)
    pins = {lb.text: (float(lb.origin[0]), float(lb.origin[1]), lb.layer) for lb in slice_cell.labels}
    strip = library.new_cell(name)
    starts = []
    for k in range(wordlines // 4):
        x0 = x_of[4 * k] - WORDLINE_PITCH / 2
        for j in range(4):
            if abs(x_of[4 * k + j] - (x0 + WORDLINE_PITCH * (j + 0.5))) > 1e-6:
                raise RuntimeError(f"slice {k}: WL[{4 * k + j}] is off the slice's output")
        strip.add(gdstk.Reference(slice_cell, (x0, 0)))
        starts.append(x0)
    spans = [(x0, x0 + SLICE_WIDTH) for x0 in starts]
    g = half_geometry(cells, wordlines)
    x_left = -WORDLINE_PITCH
    left_slots = round((starts[0] - x_left) / WORDLINE_PITCH)
    if abs(starts[0] - x_left - left_slots * WORDLINE_PITCH) > 1e-6 or left_slots < 2:
        raise RuntimeError(f"unexpected left strip margin {(starts[0] - x_left) * 1000:.0f} nm")
    two_tap = spans[-1][1] - x_left > ONE_TAP_STRIP_UM
    if spans[-1][1] - x_left > 2 * ONE_TAP_STRIP_UM:
        raise ValueError("a strip this long needs a third tap (ACTIVE.LUP.1, 30 um)")
    gaps = [(a[1], b[0]) for a, b in pairwise(spans) if b[0] - a[1] > 1e-6]
    trailing_end = g["width"]
    columns = [
        (x_left, "tap"),
        *((x_left + (c + 1) * WORDLINE_PITCH, "filler") for c in range(left_slots - 1)),
    ]
    for g0, g1 in gaps:
        count = round((g1 - g0) / WORDLINE_PITCH)
        if abs(g1 - g0 - count * WORDLINE_PITCH) > 1e-6:
            raise RuntimeError(f"a {(g1 - g0) * 1000:.0f} nm gap between slices is not whole slots")
        columns += [(g0 + c * WORDLINE_PITCH, "filler") for c in range(count)]
    trail_count = round((trailing_end - spans[-1][1]) / WORDLINE_PITCH)
    if abs(trailing_end - spans[-1][1] - trail_count * WORDLINE_PITCH) > 1e-6:
        raise RuntimeError(
            f"a {(trailing_end - spans[-1][1]) * 1000:.0f} nm trailing gap is not whole slots"
        )
    if two_tap:
        columns += [(spans[-1][1] + c * WORDLINE_PITCH, "filler") for c in range(trail_count)]
        # Stand the inner tap past g["width"] (inside the spine's 108 nm entry margin),
        # completely clear of the array's SRAMDRC marker (zero SRAM.LISD.AUX.1).
        columns.append((trailing_end, "tap"))
        x_right = trailing_end + WORDLINE_PITCH
    else:
        columns += [(spans[-1][1] + c * WORDLINE_PITCH, "filler") for c in range(trail_count)]
        x_right = trailing_end
    for x, kind in columns:
        strip.add(gdstk.Reference(parts[SUPPORT[kind]], (x, 0)))
    sx, sy, layer = pins["SEL"]
    if layer != M3:
        raise RuntimeError("the slice's SEL pin is not on M3")

    def track(y: float) -> float:
        return round(y + (_snap(y - height) - (y - height)), 4)

    rails: dict[int, float] = {}
    for j in range(4):
        jx, dy = B_JOIN[f"B{j}"]
        _, pin_y, _ = pins[f"B{j}"]
        if j < 2:
            rail = track(pin_y + dy)
        elif abs(pin_y - pins[f"B{j - 2}"][1]) > 1e-6:
            raise RuntimeError(f"B{j} is not on B{j - 2}'s row")
        else:
            rail = round(rails[j - 2] + dy, 4)
        rails[j] = rail
        lo, hi = min(pin_y - 0.014, rail - 0.017), max(pin_y + 0.014, rail + 0.017)
        for x in (x0 + jx for x0 in starts):
            rect(strip, (x - 0.009, pin_y - 0.009, x + 0.009, pin_y + 0.009), V2)
            rect(strip, (x - 0.009, rail - 0.012, x + 0.009, rail + 0.012), V3)
            rect(strip, (x - 0.009, lo, x + 0.009, hi), M3)
        rect(strip, (x_left, rail - 0.012, x_right, rail + 0.012), M4)
        strip.add(gdstk.Label(f"B[{j}]", (x_right - 0.010, rail), layer=M4, texttype=PIN_TEXTTYPE))
    for k, x0 in enumerate(starts):
        x = x0 + sx
        rect(strip, (x - 0.009, 0, x + 0.009, sy), M3)
        strip.add(gdstk.Label(f"SEL[{k}]", (x, 0.005), layer=M3, texttype=PIN_TEXTTYPE))
    for i, x in x_of.items():
        strip.add(gdstk.Label(f"WL[{i}]", (x, height - 0.005), layer=M3, texttype=PIN_TEXTTYPE))
    rect(strip, (x_left, 0, x_right, height), BOUNDARY)
    return strip


def build_strips(cells: CellLibrary, column: Any, spec: DriverSliceSpec, wordlines: int) -> Any:
    """Both wordline driver strips under `column`, in its x frame."""
    gdstk = require_gdstk()
    library = cells.library
    name = f"wl6t_hd_strips_{spec.cell_name}_{column.name}"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found
    strip = _build_strip(cells, column, spec, wordlines)
    cx0, _, cx1, _ = edge_boundary(column)
    width = cx1 - cx0
    sx0, _, _, height = edge_boundary(strip)
    pair = library.new_cell(name)
    pair.add(gdstk.Reference(strip))
    pair.add(gdstk.Reference(strip, (width, 0), rotation=3.141592653589793, x_reflection=True))
    for lb in strip.labels:
        x, y = float(lb.origin[0]), float(lb.origin[1])
        pair.add(gdstk.Label(lb.text, (x, y), layer=lb.layer, texttype=PIN_TEXTTYPE))
        right = re.sub(r"^(\w+)\[", r"\1_R[", lb.text)
        pair.add(gdstk.Label(right, (width - x, y), layer=lb.layer, texttype=PIN_TEXTTYPE))
    rect(pair, (sx0, 0, width - sx0, height), BOUNDARY)
    return pair
