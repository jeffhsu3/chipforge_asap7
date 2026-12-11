"""Tile the 6T cell into one half of a data bit's column, as OpenFinRAM's 6T tile does.

A *row* is one bitline pair through `wordlines` cells, 108 nm apart, every
other one mirrored in x, then the row's dummy and its tap.  `mux` rows,
every other one mirrored in y, with a column cap at their left, are one
data bit's half array; the edge filler stands left of the caps.  A dummy end
row closes the half below its first row and above its last.  This follows
OpenFinRAM's ``scripts/generate_asap7_6t_iocolumn.py`` (`build_row`,
`build_array`, `build_end_row`), which places the released bank's cells the
way the bank does.

Coordinates are um, the cells' unit.
"""

from __future__ import annotations

import math
from typing import Any

from ..layout.transform import edge_boundary, rect, require_gdstk
from .cells import BITCELL, CAPS, DUMMY, EDGE_FILLER, TAP, CellLibrary

__all__ = [
    "END_ROW_HEIGHT",
    "END_ROW_MARGIN",
    "build_array",
    "build_end_row",
    "WORDLINE_M3_NM",
    "build_half",
    "build_row",
    "half_geometry",
]

BOUNDARY, M3 = 100, 30
#: The SRAM array's marker: the SRAM design rules apply under it.
SRAMDRC = 99
GCUT = 10
PIN_TEXTTYPE = 251
#: The released dummy row (`dummy_vertical_array_X64`) is 283.5 nm.
END_ROW_HEIGHT = 0.2835
#: The bitcell's own wordline width on M3 (nm).  A long wordline is drawn
#: wider over the same track (`wordline_m3`): its neighbours on M3 are the
#: other wordlines, 108 nm away, so 54 nm still leaves 54 nm between them.
WORDLINE_M3_NM = 18


def _wide(wordline_m3: int) -> str:
    """The cell-name tag of a wordline width other than the bitcell's."""
    if wordline_m3 < WORDLINE_M3_NM or wordline_m3 % 2:
        raise ValueError(
            f"wordline_m3 must be even and at least {WORDLINE_M3_NM} nm, got {wordline_m3}"
        )
    return "" if wordline_m3 == WORDLINE_M3_NM else f"_wl{wordline_m3}"


#: Past the dummy row to the half's edge (OpenFinRAM's tile: an odd number of
#: half fin pitches, so the edge falls on a fin and on the DEF grid).
END_ROW_MARGIN = 0.0405


def _box(cell: Any) -> tuple[float, float, float, float]:
    return tuple(round(float(v), 7) for v in edge_boundary(cell))  # type: ignore[return-value]


def _existing(library: Any, name: str) -> Any | None:
    return next((c for c in library.cells if c.name == name), None)


def _label(cell: Any, text: str, point: tuple[float, float], layer: int) -> None:
    gdstk = require_gdstk()
    cell.add(gdstk.Label(text, point, layer=layer, texttype=PIN_TEXTTYPE))


def build_row(
    cells: CellLibrary, wordlines: int, wordline_m3: int = WORDLINE_M3_NM
) -> Any:
    """One bitline pair's row: `wordlines` bitcells, alternate ones mirrored, then the dummy and the tap.

    Labels ``WL[k]`` on each cell's M3 wordline track.  `wordline_m3` (nm)
    wider than the bitcell's own draws each wordline that wide over it.
    """
    gdstk = require_gdstk()
    library = cells.library
    name = f"sramcol_x{wordlines}_6t{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found
    bitcell, dummy, tap = cells.cells[BITCELL], cells.cells[DUMMY], cells.cells[TAP]
    x0, y0, x1, y1 = _box(bitcell)
    width = x1 - x0
    (tx0, ty0), (tx1, ty1) = next(
        p for p in bitcell.polygons if p.layer == M3
    ).bounding_box()
    track = (float(tx0) + float(tx1)) / 2 - x0
    half_w = wordline_m3 / 2000
    row = library.new_cell(name)
    for k in range(wordlines):
        if k % 2:
            row.add(
                gdstk.Reference(
                    bitcell,
                    origin=((k + 1) * width + x0, -y0),
                    rotation=math.pi,
                    x_reflection=True,
                )
            )
            lx = (k + 1) * width - track
        else:
            row.add(gdstk.Reference(bitcell, origin=(k * width - x0, -y0)))
            lx = k * width + track
        _label(row, f"WL[{k}]", (lx, (y1 - y0) / 2), M3)
        if wordline_m3 != WORDLINE_M3_NM:  # over the cell's line, end to end
            rect(row, (lx - half_w, float(ty0) - y0, lx + half_w, float(ty1) - y0), M3)
    for slot, master in ((wordlines, dummy), (wordlines + 1, tap)):
        mx0, my0, _, _ = _box(master)
        row.add(gdstk.Reference(master, origin=(slot * width - mx0, -my0)))
    rect(row, (0.0, 0.0, (wordlines + 2) * width, y1 - y0), BOUNDARY)
    return row


def build_array(
    cells: CellLibrary, wordlines: int, mux: int = 4, wordline_m3: int = WORDLINE_M3_NM
) -> Any:
    """``cap | rows``: `mux` rows, alternate ones mirrored in y, the cap column at their left (x < 0)."""
    gdstk = require_gdstk()
    library = cells.library
    name = f"array_x{wordlines}x{mux}_6t{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found
    row = build_row(cells, wordlines, wordline_m3)
    _, _, row_width, pitch = _box(row)
    array = library.new_cell(name)
    for r in range(mux):
        if r % 2:
            array.add(
                gdstk.Reference(row, origin=(0.0, (r + 1) * pitch), x_reflection=True)
            )
        else:
            array.add(gdstk.Reference(row, origin=(0.0, r * pitch)))
        cap = cells.cells[CAPS[r % 2]]
        cx0, cy0, _, _ = _box(cap)
        # Mirrored in x, its right edge on the array's left one.
        array.add(
            gdstk.Reference(
                cap, origin=(cx0, r * pitch - cy0), rotation=math.pi, x_reflection=True
            )
        )
    for lb in row.labels:
        _label(array, lb.text, (float(lb.origin[0]), float(lb.origin[1])), lb.layer)
    rect(array, (0.0, 0.0, row_width, mux * pitch), BOUNDARY)
    return array


def half_geometry(cells: CellLibrary, wordlines: int, mux: int = 4) -> dict[str, float]:
    """``array_x`` (the array's left edge), ``dummy_x``, ``width`` (the tap's right edge), ``height``."""
    fx0, fy0, fx1, fy1 = _box(cells.cells[EDGE_FILLER])
    cap_width = cells.width(CAPS[0])
    array_x = (fx1 - fx0) + cap_width
    cell = cells.width(BITCELL)
    return {
        "filler_width": fx1 - fx0,
        "filler_height": fy1 - fy0,
        "array_x": array_x,
        "dummy_x": array_x + wordlines * cell,
        "width": array_x + (wordlines + 2) * cell,
        "height": mux * cells.height(BITCELL),
    }


def build_end_row(
    cells: CellLibrary, wordlines: int, wordline_m3: int = WORDLINE_M3_NM
) -> Any:
    """The dummy row below row 0 (``y`` in ``[-END_ROW_HEIGHT, 0]``), in the half's x.

    Over each bitcell a ``dummy_vertical_6t122`` whose wordline stub
    continues the column's; ``dummy_corner`` over the dummy,
    ``tapcell_dummy_6t122`` over the tap, ``dummy_corner_v2`` over the cap,
    two blank fillers over the edge filler, as the released row places them.
    A `wordline_m3` wider than the bitcell's is drawn over each stub too.
    """
    gdstk = require_gdstk()
    library = cells.library
    name = f"end_row_x{wordlines}_6t{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found
    c = cells.cells
    row = library.new_cell(name)
    array_x = half_geometry(cells, wordlines)["array_x"]
    dx, dy = array_x - 0.027, -END_ROW_HEIGHT  # the released row's frame
    y_cells = 0.297  # where the released row puts its flipped cells' origin
    for k in range(wordlines):
        if k % 2:
            row.add(gdstk.Reference(c["dummy_vertical_6t122"], origin=(dx + 0.27 + 0.108 * (k - 1), dy + y_cells),
                                    rotation=math.pi))  # fmt: skip
        else:
            row.add(gdstk.Reference(c["dummy_vertical_6t122"], origin=(dx + 0.108 * k, dy + y_cells),
                                    x_reflection=True))  # fmt: skip
    row.add(
        gdstk.Reference(
            c["dummy_corner"],
            origin=(dx + 0.108 * wordlines, dy + y_cells),
            x_reflection=True,
        )
    )
    row.add(gdstk.Reference(c["tapcell_dummy_6t122"], origin=(dx + 0.108 * (wordlines + 1) + 0.027, dy + y_cells),
                            x_reflection=True))  # fmt: skip
    row.add(
        gdstk.Reference(
            c["dummy_corner_v2"],
            origin=(dx + 0.027, dy),
            rotation=math.pi,
            x_reflection=True,
        )
    )
    # The released row's own shapes between the corner and the tap's dummy
    # (well, implants, a fin column, a gate, rails), drawn for its 32
    # bitcells: moved to this row's dummy and tap.
    shift = 0.108 * (wordlines - 32)
    for poly in c["dummy_vertical_array_X64"].polygons:
        (_, _), (px1, _) = poly.bounding_box()
        if px1 <= 3.76 and poly.layer != BOUNDARY:
            moved = poly.copy()
            moved.translate(dx + shift, dy)
            row.add(moved)
    for col in range(2):
        row.add(gdstk.Reference(c["FILLER_BLANK_6t122"], origin=(0.054 * col, dy)))
    rect(row, (0.0, dy, 0.108, 0.0), SRAMDRC)
    # One gate-cut bar across the margin joins the row's and a strip's.
    rect(
        row,
        (array_x - 0.108, dy - END_ROW_MARGIN, array_x + (wordlines + 1) * 0.108, dy),
        GCUT,
    )
    # Each wordline on across the margin to the half's edge; a wide one
    # across the dummy row as well, up to the array's own.
    half_w = wordline_m3 / 2000
    top = dy + 0.010 if wordline_m3 == WORDLINE_M3_NM else 0.0
    for k in range(wordlines):
        x = array_x + 0.054 + 0.108 * k
        rect(row, (x - half_w, dy - END_ROW_MARGIN, x + half_w, top), M3)
    rect(row, (0.0, dy, array_x + (wordlines + 2) * 0.108, 0.0), BOUNDARY)
    return row


def build_half(
    cells: CellLibrary,
    wordlines: int,
    mux: int = 4,
    *,
    bottom: bool = True,
    top: bool = True,
    wordline_m3: int = WORDLINE_M3_NM,
) -> Any:
    """``edge filler | cap | array (rows, dummy, tap)``, row 0 at y = 0, end rows as asked.

    Labels ``WL[k]`` on the array's wordlines.  The boundary takes in the
    end rows and their margin.  `wordline_m3` is the wordlines' width (nm).
    """
    gdstk = require_gdstk()
    library = cells.library
    tag = {
        (True, True): "",
        (True, False): "_endb",
        (False, True): "_endt",
        (False, False): "_noend",
    }[(bottom, top)]
    name = f"half_x{wordlines}x{mux}_6t{tag}{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found
    g = half_geometry(cells, wordlines, mux)
    array = build_array(cells, wordlines, mux, wordline_m3)
    height = g["height"]
    filler = cells.cells[EDGE_FILLER]
    fx0, fy0, _, _ = _box(filler)
    copies = round(height / g["filler_height"])
    if abs(copies * g["filler_height"] - height) > 1e-6:
        raise RuntimeError(
            f"{EDGE_FILLER} is {g['filler_height']} um, the array {height}"
        )
    half = library.new_cell(name)
    for k in range(copies):
        half.add(gdstk.Reference(filler, origin=(-fx0, k * g["filler_height"] - fy0)))
    rect(half, (0.0, 0.0, g["filler_width"], height), SRAMDRC)
    half.add(gdstk.Reference(array, origin=(g["array_x"], 0.0)))
    for lb in array.labels:
        x, y = map(float, lb.origin)
        _label(half, lb.text, (g["array_x"] + x, y), lb.layer)
    end_row = build_end_row(cells, wordlines, wordline_m3)
    if bottom:
        half.add(gdstk.Reference(end_row))
    if top:
        half.add(gdstk.Reference(end_row, origin=(0.0, height), x_reflection=True))
        # The last row's cap is the v2 cap, whose VSS bar stops 9 nm short of
        # the mirrored corner's: close the gap.
        rect(
            half,
            (
                g["array_x"] - 0.108,
                height - 0.0045,
                g["array_x"] - 0.067,
                height + 0.0045,
            ),
            19,
        )
    reach = END_ROW_HEIGHT + END_ROW_MARGIN
    rect(
        half,
        (0.0, -reach if bottom else 0.0, g["width"], height + (reach if top else 0.0)),
        BOUNDARY,
    )
    return half
