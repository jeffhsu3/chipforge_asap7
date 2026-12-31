"""Tile the 6T 1:1:1 HD bitcell into rows, arrays, end rows, and half-arrays.

Mirrors :mod:`chipforge_asap7.sram6t.array` for the 108 x 216 nm 1:1:1 HD cell:

* A *row* (``sramcol_x{W}_6t_111``) is one bitline pair across `wordlines`
  bitcells (every odd slot mirrored in x), followed by the row dummy and the
  well/substrate tap cell.
* An *array* (``array_x{W}x{M}_6t_111``) stacks `mux` rows (every odd row
  mirrored in y) with the column cap column at their left (``x < 0``).
* A *dummy end row* (``end_row_x{W}_6t_111``) closes the half below row 0
  (``y in [-216, 0]`` nm) and, mirrored in y, above row ``mux - 1``, carrying
  each ``WL[k]`` M3 stub across ``END_ROW_MARGIN`` to the half's boundary.
* A *half* (``half_x{W}x{M}_6t_111``) combines ``edge_filler | cap | array``
  plus the requested bottom and top dummy end rows.

Coordinates are um, matching ``gdstk`` and :mod:`chipforge_asap7.sram6t`.
"""

from __future__ import annotations

import math
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from .cells import (
    BITCELL,
    BITCELL_NETLIST,
    CAP,
    CAP_NETLIST,
    CELL_HEIGHT_NM,
    CELL_WIDTH_NM,
    DUMMY,
    DUMMY_CAP_CORNER,
    DUMMY_CORNER,
    DUMMY_NETLIST,
    DUMMY_VERTICAL,
    EDGE_FILLER,
    M2_Y_NM,
    REPLICA_CELL,
    TAP,
    TAP_CAP,
    TAP_DUMMY,
    CellLibrary,
)

__all__ = [
    "END_ROW_HEIGHT",
    "END_ROW_MARGIN",
    "TWO_TAP_WORDLINES",
    "WORDLINE_M3_NM",
    "array_netlist",
    "build_array",
    "build_bitcell_tile_array",
    "build_end_row",
    "build_half",
    "build_row",
    "end_row_netlist",
    "half_geometry",
    "half_netlist",
]

BOUNDARY = LAYERS["BOUNDARY"]["layer"]
SRAMDRC = LAYERS["SRAMDRC"]["layer"]
GCUT = LAYERS["GATE_CUT"]["layer"]
M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
PIN_TEXTTYPE = 251

#: Height of the top/bottom dummy end row (um): one exact 1:1:1 cell pitch (216 nm).
END_ROW_HEIGHT = CELL_HEIGHT_NM / 1000.0
#: Extension past the dummy end row to the half's edge (54 nm = 2 fin pitches).
#: Keeps END = 216 + 54 = 270 nm (10 fin pitches) an exact integer fin multiple so
#: wordline driver strips and stacked 216 nm spines stay on the 13.5 + 27*k fin grid.
END_ROW_MARGIN = 0.054
#: Native bitcell M3 wordline width (nm); widens cleanly up to 54 nm on 108 nm pitch.
WORDLINE_M3_NM = 18
#: Wordlines per half above which an outer well/substrate tap (`TAP_CAP`) sits
#: between `edge_filler` and `col_cap` so every bitcell stays within 28 um of a tap.
TWO_TAP_WORDLINES = 256


def _wide(wordline_m3: int) -> str:
    if wordline_m3 < WORDLINE_M3_NM or wordline_m3 % 2 or wordline_m3 > 54:
        raise ValueError(
            f"wordline_m3 must be even in [{WORDLINE_M3_NM}, 54] nm, got {wordline_m3}"
        )
    return "" if wordline_m3 == WORDLINE_M3_NM else f"_wl{wordline_m3}"


def _box(cell: Any) -> tuple[float, float, float, float]:
    return tuple(round(float(v), 7) for v in edge_boundary(cell))  # type: ignore[return-value]


def _existing(library: Any, name: str) -> Any | None:
    return next((c for c in library.cells if c.name == name), None)


def _label(cell: Any, text: str, point: tuple[float, float], layer: int) -> None:
    gdstk = require_gdstk()
    cell.add(gdstk.Label(text, point, layer=layer, texttype=PIN_TEXTTYPE))


def _check_wordlines(wordlines: int) -> None:
    if wordlines < 2 or wordlines % 2:
        raise ValueError(f"wordlines must be even and at least 2, got {wordlines}")


def _check_mux(mux: int) -> None:
    if mux < 2 or mux % 2:
        raise ValueError(f"mux must be even and at least 2, got {mux}")


def build_bitcell_tile_array(
    cells: CellLibrary,
    wordlines: int = 2,
    rows: int = 4,
) -> Any:
    """Pure periodic tiled array of `sram_cell_6t_111` (x-mirrored odd cols, y-mirrored odd rows).

    Used as the finite array witness for DRC and the Z3 minimum-area proof
    (default ``array_x2x4_6t_111``, matching ``array_x2x4`` in ``sram_6t_minimum``).
    """
    _check_wordlines(wordlines)
    _check_mux(rows)
    gdstk = require_gdstk()
    library = cells.library
    name = f"array_x{wordlines}x{rows}_6t_111"
    if (found := _existing(library, name)) is not None:
        return found
    bitcell = cells.cells[BITCELL]
    x0, y0, x1, y1 = _box(bitcell)
    w, h = x1 - x0, y1 - y0
    arr = library.new_cell(name)
    for r in range(rows):
        for k in range(wordlines):
            mx, my = bool(k % 2), bool(r % 2)
            if not mx and not my:
                ref = gdstk.Reference(bitcell, origin=(k * w - x0, r * h - y0))
            elif mx and not my:
                ref = gdstk.Reference(
                    bitcell,
                    origin=((k + 1) * w + x0, r * h - y0),
                    rotation=math.pi,
                    x_reflection=True,
                )
            elif not mx and my:
                ref = gdstk.Reference(
                    bitcell,
                    origin=(k * w - x0, (r + 1) * h + y0),
                    x_reflection=True,
                )
            else:
                ref = gdstk.Reference(
                    bitcell,
                    origin=((k + 1) * w + x0, (r + 1) * h + y0),
                    rotation=math.pi,
                )
            arr.add(ref)
    rect(arr, (0.0, 0.0, wordlines * w, rows * h), BOUNDARY)
    return arr


def build_row(
    cells: CellLibrary,
    wordlines: int,
    wordline_m3: int = WORDLINE_M3_NM,
    *,
    replica_cells: int = 0,
) -> Any:
    """One bitline pair's row: `wordlines` bitcells (alternate x-mirrored), dummy, and tap.

    When `replica_cells > 0`, the first `replica_cells` slots instantiate
    `sram_cell_6t_111_rep` (QB tied to VDD, deterministic read-0 onto BL).
    """
    _check_wordlines(wordlines)
    if not 0 <= replica_cells <= wordlines:
        raise ValueError(f"replica_cells must be in [0, {wordlines}], got {replica_cells}")
    gdstk = require_gdstk()
    library = cells.library
    rep_tag = f"_rep{replica_cells}" if replica_cells else ""
    name = f"sramcol_x{wordlines}_6t_111{rep_tag}{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found

    bitcell = cells.cells[BITCELL]
    rep_cell = cells.cells[REPLICA_CELL]
    dummy, tap = cells.cells[DUMMY], cells.cells[TAP]
    x0, y0, x1, y1 = _box(bitcell)
    width, height = x1 - x0, y1 - y0
    track = 0.054  # M3 wordline centreline in bitcell frame (um)
    half_w = wordline_m3 / 2000.0
    row = library.new_cell(name)
    for k in range(wordlines):
        master = rep_cell if k < replica_cells else bitcell
        if k % 2:
            row.add(
                gdstk.Reference(
                    master,
                    origin=((k + 1) * width + x0, -y0),
                    rotation=math.pi,
                    x_reflection=True,
                )
            )
            lx = (k + 1) * width - track
        else:
            row.add(gdstk.Reference(master, origin=(k * width - x0, -y0)))
            lx = k * width + track
        _label(row, f"WL[{k}]", (lx, height / 2.0), M3)
        if wordline_m3 != WORDLINE_M3_NM:
            rect(row, (lx - half_w, -0.040, lx + half_w, height + 0.040), M3)

    for slot, master in ((wordlines, dummy), (wordlines + 1, tap)):
        mx0, my0, _, _ = _box(master)
        row.add(gdstk.Reference(master, origin=(slot * width - mx0, -my0)))

    total_w = (wordlines + 2) * width
    # Row-level signal/supply labels on tap M2/M3 at right edge.
    _label(row, "BLN", (total_w - 0.018, M2_Y_NM["BLN"] / 1000.0), M2)
    _label(row, "BL", (total_w - 0.018, M2_Y_NM["BL"] / 1000.0), M2)
    _label(row, "VDD", (total_w - 0.090, height / 2.0), M3)
    _label(row, "VSS", (total_w - 0.018, height / 2.0), M3)
    rect(row, (0.0, 0.0, total_w, height), BOUNDARY)
    return row


def build_array(
    cells: CellLibrary,
    wordlines: int,
    mux: int = 4,
    wordline_m3: int = WORDLINE_M3_NM,
) -> Any:
    """``cap | rows``: `mux` rows (alternate y-mirrored) with column cap at ``x in [-0.108, 0]``."""
    _check_wordlines(wordlines)
    _check_mux(mux)
    gdstk = require_gdstk()
    library = cells.library
    name = f"array_x{wordlines}x{mux}_6t_111_full{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found

    row = build_row(cells, wordlines, wordline_m3)
    _, _, row_width, pitch = _box(row)
    cap = cells.cells[CAP]
    cx0, cy0, cx1, cy1 = _box(cap)
    cap_w = cx1 - cx0
    cap_h = cy1 - cy0
    cap_tap = cells.cells[TAP_CAP] if wordlines > TWO_TAP_WORDLINES else None

    array = library.new_cell(name)
    for r in range(mux):
        if r % 2:
            array.add(
                gdstk.Reference(row, origin=(0.0, (r + 1) * pitch), x_reflection=True)
            )
            # Mirrored in both x and y (180-deg rotation): right edge matches y-mirrored row.
            array.add(
                gdstk.Reference(
                    cap,
                    origin=(cx0, (r + 1) * pitch + cy0),
                    rotation=math.pi,
                )
            )
            if cap_tap is not None:
                array.add(
                    gdstk.Reference(
                        cap_tap,
                        origin=(-2.0 * cap_w, (r + 1) * pitch),
                        x_reflection=True,
                    )
                )
            bln_y = (r + 1) * pitch - M2_Y_NM["BLN"] / 1000.0
            bl_y = (r + 1) * pitch - M2_Y_NM["BL"] / 1000.0
        else:
            array.add(gdstk.Reference(row, origin=(0.0, r * pitch)))
            # Mirrored in x only: right edge matches unmirrored row.
            array.add(
                gdstk.Reference(
                    cap,
                    origin=(cx0, r * pitch - cy0),
                    rotation=math.pi,
                    x_reflection=True,
                )
            )
            if cap_tap is not None:
                array.add(gdstk.Reference(cap_tap, origin=(-2.0 * cap_w, r * pitch)))
            bln_y = r * pitch + M2_Y_NM["BLN"] / 1000.0
            bl_y = r * pitch + M2_Y_NM["BL"] / 1000.0
        _label(array, f"BLN[{r}]", (row_width - 0.018, bln_y), M2)
        _label(array, f"BL[{r}]", (row_width - 0.018, bl_y), M2)

    for k in range(wordlines):
        _label(array, f"WL[{k}]", (0.054 + k * (CELL_WIDTH_NM / 1000.0), pitch / 2.0), M3)
    _label(array, "VDD", (row_width - 0.090, cap_h / 2.0), M3)
    _label(array, "VSS", (row_width - 0.018, cap_h / 2.0), M3)
    rect(array, (0.0, 0.0, row_width, mux * pitch), BOUNDARY)
    return array


def half_geometry(
    cells: CellLibrary,
    wordlines: int,
    mux: int = 4,
) -> dict[str, float]:
    """Key x/y coordinates (um) of a 1:1:1 half-array."""
    fx0, fy0, fx1, fy1 = _box(cells.cells[EDGE_FILLER])
    cap_width = cells.width(CAP)
    cap_tap_width = cells.width(TAP_CAP) if wordlines > TWO_TAP_WORDLINES else 0.0
    array_x = (fx1 - fx0) + cap_tap_width + cap_width
    cell_w = cells.width(BITCELL)
    cell_h = cells.height(BITCELL)
    return {
        "filler_width": fx1 - fx0,
        "filler_height": fy1 - fy0,
        "cap_tap_width": cap_tap_width,
        "cap_width": cap_width,
        "array_x": array_x,
        "dummy_x": array_x + wordlines * cell_w,
        "tap_x": array_x + (wordlines + 1) * cell_w,
        "width": array_x + (wordlines + 2) * cell_w,
        "height": mux * cell_h,
        "bitcell_width": cell_w,
        "bitcell_height": cell_h,
    }


def build_end_row(
    cells: CellLibrary,
    wordlines: int,
    wordline_m3: int = WORDLINE_M3_NM,
) -> Any:
    """Bottom dummy end row (``y in [-END_ROW_HEIGHT, 0]``) in the half's x frame.

    Layout left-to-right:
    ``edge_filler | dummy_cap_corner (x-mirrored) | wordlines * dummy_vertical | dummy_corner | tapcell_dummy``.
    Each wordline M3 stub extends across ``END_ROW_MARGIN`` to the half's bottom edge.
    """
    _check_wordlines(wordlines)
    gdstk = require_gdstk()
    library = cells.library
    name = f"end_row_x{wordlines}_6t_111{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found

    g = half_geometry(cells, wordlines)
    array_x = g["array_x"]
    w = g["bitcell_width"]
    dy = -END_ROW_HEIGHT
    c = cells.cells
    row = library.new_cell(name)

    # Left edge filler (y in [-END_ROW_HEIGHT, 0]).
    row.add(gdstk.Reference(c[EDGE_FILLER], origin=(0.0, dy)))

    # Optional outer cap-tap end-row dummy for wide (> 256 WL) half-arrays.
    if wordlines > TWO_TAP_WORDLINES:
        row.add(
            gdstk.Reference(
                c[TAP_DUMMY],
                origin=(g["filler_width"], 0.0),
                x_reflection=True,
            )
        )

    # Cap corner (mirrored in both x and y => 180-deg rotation at (array_x, 0)).
    row.add(
        gdstk.Reference(
            c[DUMMY_CAP_CORNER],
            origin=(array_x, 0.0),
            rotation=math.pi,
        )
    )

    # Vertical dummies over every bitcell slot (y-mirrored at y=0, odd slots also x-mirrored).
    for k in range(wordlines):
        if k % 2:
            row.add(
                gdstk.Reference(
                    c[DUMMY_VERTICAL],
                    origin=(array_x + (k + 1) * w, 0.0),
                    rotation=math.pi,
                )
            )
        else:
            row.add(
                gdstk.Reference(
                    c[DUMMY_VERTICAL],
                    origin=(array_x + k * w, 0.0),
                    x_reflection=True,
                )
            )

    # Row-dummy corner and tap dummy at right end (y-mirrored at y=0).
    row.add(
        gdstk.Reference(
            c[DUMMY_CORNER],
            origin=(array_x + wordlines * w, 0.0),
            x_reflection=True,
        )
    )
    row.add(
        gdstk.Reference(
            c[TAP_DUMMY],
            origin=(array_x + (wordlines + 1) * w, 0.0),
            x_reflection=True,
        )
    )

    # Extend each wordline M3 stub across END_ROW_MARGIN to the outer edge;
    # if wordline_m3 > 18 nm, widen the entire end-row stub up to y = 0.
    half_w = wordline_m3 / 2000.0
    top = dy + 0.010 if wordline_m3 == WORDLINE_M3_NM else 0.0
    for k in range(wordlines):
        x = array_x + 0.054 + k * w
        rect(row, (x - half_w, dy - END_ROW_MARGIN, x + half_w, top), M3)

    # Outer SRAMDRC coverage across the margin where M3 stubs exit (and gate-cut tie bar).
    rect(row, (0.0, dy - END_ROW_MARGIN, g["width"], dy), SRAMDRC)
    rect(
        row,
        (g["filler_width"], dy - END_ROW_MARGIN, array_x + (wordlines + 1) * w, dy),
        GCUT,
    )
    rect(row, (0.0, dy, g["width"], 0.0), BOUNDARY)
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
    """Assemble ``edge_filler | cap | array (mux rows + dummy + tap)`` plus end rows.

    Exposes ``WL[0..wordlines-1]`` on M3, ``BL[0..mux-1]`` and ``BLN[0..mux-1]``
    on M2 at the tap's right edge, and ``VDD`` / ``VSS`` on the tap's M3 straps.
    """
    _check_wordlines(wordlines)
    _check_mux(mux)
    gdstk = require_gdstk()
    library = cells.library
    tag = {
        (True, True): "",
        (True, False): "_endb",
        (False, True): "_endt",
        (False, False): "_noend",
    }[(bottom, top)]
    name = f"half_x{wordlines}x{mux}_6t_111{tag}{_wide(wordline_m3)}"
    if (found := _existing(library, name)) is not None:
        return found

    g = half_geometry(cells, wordlines, mux)
    array = build_array(cells, wordlines, mux, wordline_m3)
    height = g["height"]
    filler = cells.cells[EDGE_FILLER]
    fh = g["filler_height"]
    copies = round(height / fh)
    if abs(copies * fh - height) > 1e-6:
        raise RuntimeError(f"{EDGE_FILLER} height {fh} um does not divide {height} um")

    half = library.new_cell(name)
    for r in range(copies):
        half.add(gdstk.Reference(filler, origin=(0.0, r * fh)))
    half.add(gdstk.Reference(array, origin=(g["array_x"], 0.0)))

    for lb in array.labels:
        x, y = map(float, lb.origin)
        _label(half, lb.text, (g["array_x"] + x, y), lb.layer)

    end_row = build_end_row(cells, wordlines, wordline_m3)
    if bottom:
        half.add(gdstk.Reference(end_row))
    if top:
        half.add(gdstk.Reference(end_row, origin=(0.0, height), x_reflection=True))

    y0 = -(END_ROW_HEIGHT + END_ROW_MARGIN) if bottom else 0.0
    y1 = height + (END_ROW_HEIGHT + END_ROW_MARGIN) if top else height
    rect(half, (0.0, y0, g["width"], y1), BOUNDARY)
    return half


# ── CDL netlists for LVS and SPICE verification ───────────────────────────────


def end_row_netlist(wordlines: int) -> str:
    """One half's 1:1:1 dummy end row CDL (RVT, matching KLayout LVS extraction).

    Each `dummy_vertical_6t_111` contributes one 1-fin nFET on ``WL[k]`` with
    source/drain on ``VSS``, three 1-fin nFETs tied ``VSS VDD VSS VSS``, and two
    1-fin pFETs tied ``VDD VDD VDD VDD``. The two corner cells (cap corner and
    dummy corner) each contribute one ``VSS VSS VSS VSS`` nFET, one
    ``VSS VDD VSS VSS`` nFET, and one ``VDD VDD VDD VDD`` pFET.
    """
    _check_wordlines(wordlines)
    wls = " ".join(f"WL[{k}]" for k in range(wordlines))
    lines = [
        f"* One half's 6T 1:1:1 dummy end row of {wordlines} word slots.",
        f".SUBCKT end_row_6t_111_x{wordlines} {wls} VDD VSS",
    ]
    for k in range(wordlines):
        lines.append(f"MW{k} VSS WL[{k}] VSS VSS nmos_rvt nfin=1 l=20n nf=1 m=1")
    lines.append("MNT_OFF VSS VSS VSS VSS nmos_rvt nfin=2 l=20n nf=1 m=1")
    lines.append(f"MNT_CAP VSS VDD VSS VSS nmos_rvt nfin={3 * wordlines + 2} l=20n nf=1 m=1")
    lines.append(f"MPT_OFF VDD VDD VDD VDD pmos_rvt nfin={2 * wordlines + 2} l=20n nf=1 m=1")
    lines += [f".ENDS end_row_6t_111_x{wordlines}", ""]
    return "\n".join(lines)


def array_netlist(wordlines: int, mux: int = 4, *, name: str | None = None) -> str:
    """CDL netlist for `build_array` (``cap | mux rows of wordlines cells + dummy``)."""
    _check_wordlines(wordlines)
    _check_mux(mux)
    sub = name or f"array_x{wordlines}x{mux}_6t_111_full"
    pins = [
        *(f"WL[{k}]" for k in range(wordlines)),
        *(f"BL[{r}]" for r in range(mux)),
        *(f"BLN[{r}]" for r in range(mux)),
        "VDD",
        "VSS",
    ]
    lines = [BITCELL_NETLIST, CAP_NETLIST, DUMMY_NETLIST, f".SUBCKT {sub} {' '.join(pins)}"]
    for r in range(mux):
        for k in range(wordlines):
            lines.append(f"Xc_{r}_{k} WL[{k}] BL[{r}] BLN[{r}] VDD VSS {BITCELL}")
        lines.append(f"Xcap_{r} BLN[{r}] VDD VSS {CAP}")
        lines.append(f"Xdum_{r} BLN[{r}] VDD VSS {DUMMY}")
    lines += [f".ENDS {sub}", ".END", ""]
    return "\n".join(lines)


def half_netlist(
    wordlines: int,
    mux: int = 4,
    *,
    bottom: bool = True,
    top: bool = True,
    wordline_m3: int = WORDLINE_M3_NM,
) -> str:
    """CDL netlist for `build_half`, matching its exact cell name and device hierarchy."""
    _check_wordlines(wordlines)
    _check_mux(mux)
    tag = {
        (True, True): "",
        (True, False): "_endb",
        (False, True): "_endt",
        (False, False): "_noend",
    }[(bottom, top)]
    sub = f"half_x{wordlines}x{mux}_6t_111{tag}{_wide(wordline_m3)}"
    pins = [
        *(f"WL[{k}]" for k in range(wordlines)),
        *(f"BL[{r}]" for r in range(mux)),
        *(f"BLN[{r}]" for r in range(mux)),
        "VDD",
        "VSS",
    ]
    lines = [
        BITCELL_NETLIST,
        CAP_NETLIST,
        DUMMY_NETLIST,
        end_row_netlist(wordlines),
        f".SUBCKT {sub} {' '.join(pins)}",
    ]
    for r in range(mux):
        for k in range(wordlines):
            lines.append(f"Xc_{r}_{k} WL[{k}] BL[{r}] BLN[{r}] VDD VSS {BITCELL}")
        lines.append(f"Xcap_{r} BLN[{r}] VDD VSS {CAP}")
        lines.append(f"Xdum_{r} BLN[{r}] VDD VSS {DUMMY}")
    wls = " ".join(f"WL[{k}]" for k in range(wordlines))
    for end, wanted in (("bottom", bottom), ("top", top)):
        if wanted:
            lines.append(f"Xend_{end} {wls} VDD VSS end_row_6t_111_x{wordlines}")
    lines += [f".ENDS {sub}", ".END", ""]
    return "\n".join(lines)
