"""The wordline driver strips under a split 6T column: one under each half array.

One `DriverSliceSpec` slice drives four wordlines on the array's 108 nm pitch,
``WL[4k + j] = SEL[k] . B[j]``, as in the 1R1W macro
(`chipforge_asap7.sram1r1w.strips`).  The 6T column has one wordline a slot,
so each array takes one strip, as the 1R1W pair's port A strip is drawn:
NANDs at the bottom, drivers at the top, each output straight up on M3 into
the column::

    ── split column above: WL[k] (left), WL_R[k] (right) on M3 ──────────────
       left strip: slices under the left array   │   right strip, mirrored
    ── bottom: SEL[k], SEL_R[k] on M3; B[j], B_R[j] on M4 at the inner ends ─

Under the spine there is no strip: the macro's centre band takes that room.
The decode comes in from the bottom edge, where the macro's ``PS`` rank
stands:

* each strip's ``B[j]`` are joined across its slices on an M4 rail
  (`chipforge_asap7.sram1r1w.strips.B_JOIN`), which runs the strip's whole
  width: pins ``B[j]`` and ``B_R[j]`` at its inner end, by the spine;
* each slice's ``SEL`` is its own M3, carried straight down to the bottom
  edge (the NAND is the slice's bottom row): pins ``SEL[k]`` and ``SEL_R[k]``
  on M3, where the rank's lines (`chipforge_asap7.sram6t.band`) meet them.

A filler stands in every slot of the half that is not a slice's (the cap,
the dummy, the row's tap); a tap and a filler past the half's outer end.
The strip abuts the column's bottom: the column's dummy end row ends half a
fin pitch from its edge, the slices' grid (OpenFinRAM's ``END_ROW_MARGIN``).

Coordinates are um.
"""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Any

from ..devices.driver_slice import DRIVER_SLICE_PINS, DriverSliceSpec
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
from .array import half_geometry
from .cells import CellLibrary

__all__ = ["build_strips", "strips_netlist", "strips_pins"]

#: How far along a strip its one tap, at the outer end, serves (um):
#: ACTIVE.LUP.1 allows 30 um from an active to its tap, less a margin.
ONE_TAP_STRIP_UM = 28.0


def strips_pins(slices: int, wordlines: int) -> list[str]:
    pins = []
    for suffix in ("", "_R"):
        pins += [f"SEL{suffix}[{k}]" for k in range(slices)]
        pins += [f"B{suffix}[{j}]" for j in range(4)]
        pins += [f"WL{suffix}[{i}]" for i in range(wordlines)]
    return [*pins, "VDD", "VSS"]


def _wordline_x(column: Any) -> dict[int, float]:
    """The left array's ``WL[k]`` x, from the column's labels."""
    found = {}
    for lb in column.labels:
        m = re.fullmatch(r"WL\[(\d+)\]", lb.text)
        if m:
            found[int(m[1])] = float(lb.origin[0])
    return found


def _build_strip(cells: CellLibrary, column: Any, spec: DriverSliceSpec, wordlines: int) -> Any:
    """One strip, under the left half of `column`, in the column's x."""
    gdstk = require_gdstk()
    library = cells.library
    name = f"wl6t_strip_{spec.cell_name}_x{wordlines // 4}"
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
    # Fillers under every slot of the half that no slice takes (the edge
    # filler and cap on the left, the dummy and tap on the right), and a tap
    # past the outer end.
    x_left = starts[0] - 3 * WORDLINE_PITCH
    two_tap = spans[-1][1] - x_left > ONE_TAP_STRIP_UM
    if spans[-1][1] - x_left > 2 * ONE_TAP_STRIP_UM:
        raise ValueError("a strip this long needs a third tap (ACTIVE.LUP.1, 30 um)")
    gaps = [(a[1], b[0]) for a, b in pairwise(spans) if b[0] - a[1] > 1e-6]
    columns = [(x_left, "tap"), (x_left + WORDLINE_PITCH, "filler"), (x_left + 2 * WORDLINE_PITCH, "filler")]
    for g0, g1 in gaps:
        count = round((g1 - g0) / WORDLINE_PITCH)
        if abs(g1 - g0 - count * WORDLINE_PITCH) > 1e-6:
            raise RuntimeError(f"a {(g1 - g0) * 1000:.0f} nm gap between slices is not whole slots")
        columns += [(g0 + c * WORDLINE_PITCH, "filler") for c in range(count)]
    trail_count = round((g["width"] - spans[-1][1]) / WORDLINE_PITCH)
    if abs(g["width"] - spans[-1][1] - trail_count * WORDLINE_PITCH) > 1e-6:
        raise RuntimeError(f"a {(g['width'] - spans[-1][1]) * 1000:.0f} nm gap between slices is not whole slots")
    if two_tap:
        columns += [(spans[-1][1] + c * WORDLINE_PITCH, "filler") for c in range(trail_count)]
        columns.append((g["width"], "tap"))
        x_right = g["width"] + WORDLINE_PITCH
    else:
        columns += [(spans[-1][1] + c * WORDLINE_PITCH, "filler") for c in range(trail_count)]
        x_right = g["width"]
    for x, kind in columns:
        strip.add(gdstk.Reference(parts[SUPPORT[kind]], (x, 0)))
    sx, sy, layer = pins["SEL"]
    if layer != M3:
        raise RuntimeError("the slice's SEL pin is not on M3")

    def track(y: float) -> float:
        """The strip-local y nearest `y` whose M4 is on a track of the column's frame
        (the strip's top on the column's bottom)."""
        return round(y + (_snap(y - height) - (y - height)), 4)

    # B[j]: a V2 + V3 stack on every slice to an M4 rail out to the outer end.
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
    # SEL[k]: the slice's own M3, down to the bottom edge.
    for k, x0 in enumerate(starts):
        x = x0 + sx
        rect(strip, (x - 0.009, 0, x + 0.009, sy), M3)
        strip.add(gdstk.Label(f"SEL[{k}]", (x, 0.005), layer=M3, texttype=PIN_TEXTTYPE))
    for i, x in x_of.items():
        strip.add(gdstk.Label(f"WL[{i}]", (x, height - 0.005), layer=M3, texttype=PIN_TEXTTYPE))
    rect(strip, (x_left, 0, x_right, height), BOUNDARY)
    return strip


def build_strips(cells: CellLibrary, column: Any, spec: DriverSliceSpec, wordlines: int) -> Any:
    """Both strips under `column` (a split `build_column` cell), in its x; returns the gdstk cell.

    Its top edge goes on the column's bottom edge.
    """
    gdstk = require_gdstk()
    library = cells.library
    name = f"wl6t_strips_{spec.cell_name}_{column.name}"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found
    strip = _build_strip(cells, column, spec, wordlines)
    cx0, _, cx1, _ = edge_boundary(column)
    width = cx1 - cx0
    sx0, _, _, height = edge_boundary(strip)
    pair = library.new_cell(name)
    pair.add(gdstk.Reference(strip))
    # A reflection in y then a half turn is a mirror in x.
    pair.add(gdstk.Reference(strip, (width, 0), rotation=3.141592653589793, x_reflection=True))
    for lb in strip.labels:
        x, y = float(lb.origin[0]), float(lb.origin[1])
        pair.add(gdstk.Label(lb.text, (x, y), layer=lb.layer, texttype=PIN_TEXTTYPE))
        right = re.sub(r"^(\w+)\[", r"\1_R[", lb.text)
        pair.add(gdstk.Label(right, (width - x, y), layer=lb.layer, texttype=PIN_TEXTTYPE))
    rect(pair, (sx0, 0, width - sx0, height), BOUNDARY)
    return pair


def strips_netlist(spec: DriverSliceSpec, wordlines: int, name: str) -> str:
    """The strips' CDL: one slice instance per four wordlines and side."""
    slices = wordlines // 4
    lines = [spec.netlist().replace("\n.END\n", "\n").rstrip()]
    lines.append(f".SUBCKT {name} {' '.join(strips_pins(slices, wordlines))}")
    for suffix in ("", "_R"):
        for k in range(slices):
            nets = {"SEL": f"SEL{suffix}[{k}]", "VDD": "VDD", "VSS": "VSS"}
            nets |= {f"B{j}": f"B{suffix}[{j}]" for j in range(4)}
            nets |= {f"WL{j}": f"WL{suffix}[{4 * k + j}]" for j in range(4)}
            lines.append(f"X{suffix or '_L'}{k} {' '.join(nets[p] for p in DRIVER_SLICE_PINS)} {spec.cell_name}")
    lines += [f".ENDS {name}", ".END", ""]
    return "\n".join(lines)
