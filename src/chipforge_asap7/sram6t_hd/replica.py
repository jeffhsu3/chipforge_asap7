"""The split 6T 1:1:1 HD macro's replica column: bitline self-timing reference.

Mirrors :mod:`chipforge_asap7.sram6t.replica` using the native DRC-clean
``sram_cell_6t_111_rep`` cell from :mod:`chipforge_asap7.sram6t_hd.cells`
(no overlay polygons needed) and the 864 nm pitch-matched 216 nm column IO spine:

* Row 0 of the left half places `spec.replica_cells` instances of
  ``sram_cell_6t_111_rep`` followed by regular ``sram_cell_6t_111`` cells, so
  ``RBLR`` discharges at ``replica_cells x I_read_111`` on a wordline ``RWLR``
  matched to a real half-wordline's load.
* ``RBLR`` is tapped via V2 at ``x = io_x + 120 nm`` (over the 2-CPP N-well tap
  where M3 is completely open between the seam VDD M3 bar at 66 nm and
  ``PRECHN`` at 267 nm) and brought straight down to its M4 strap in the 270 nm
  bottom end row.
* All five bottom end-row M4 straps sit on exact ``12 mod 48`` macro M4 tracks
  (``STRAP_YS = [-228, -180, -132, -84, -36]`` nm relative to column foot).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.strips import _via_cells
from ..sram6t.jogs import Shape, on_tracks, pack_jogs, span
from .array import (
    END_ROW_HEIGHT,
    END_ROW_MARGIN,
    TWO_TAP_WORDLINES,
    build_end_row,
    build_row,
    half_geometry,
)
from .bitline_mux_216 import ROW_216
from .cells import (
    CAP,
    EDGE_FILLER,
    REPLICA_CELL,
    REPLICA_CELL_NETLIST,
    TAP_CAP,
    CellLibrary,
)
from .column import (
    MUX,
    ColumnSpec,
    _add_seam_supply_bridge,
    _spine_io,
    build_column,
    column_netlist,
    column_pins,
    io_spec,
)
from .supply import column_ties, draw_ties

if TYPE_CHECKING:
    from .periphery import MacroSpec

__all__ = [
    "END",
    "REPLICA_CELL",
    "REPLICA_CELL_NETLIST",
    "ReplicaColumn",
    "build_replica_column",
    "replica_column_netlist",
    "replica_nets",
    "replica_slots",
    "replica_targets",
]

M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
V2 = LAYERS["V2"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
#: Bottom/top end-row + margin height: 216 + 54 = 270 nm (10 exact fin pitches).
END = round((END_ROW_HEIGHT + END_ROW_MARGIN) * 1000)
#: RBLR V2 tap offset inside the spine (um): x = 120 nm sits cleanly over the
#: N-well tap between the seam VDD M3 bar (66 nm) and PRECHN M3 (267 nm).
TAP_FROM_SPINE = 0.120
#: Selected bitline pair on the replica spine: row 0 on the left half.
SELECTED = ("", 0)
#: Five exact 12 mod 48 M4 tracks inside the 270 nm bottom end row (column frame).
#: Because centre.py places the replica column foot at a multiple of 48 nm,
#: foot + strap_y is 12 mod 48 in the macro frame.
STRAP_YS = [-228, -180, -132, -84, -36]
#: Spine M4 track phase (column foot is 0 mod 48 in macro frame -> track = 12).
TRACK = 12


def replica_slots(spec: MacroSpec) -> tuple[range, range]:
    """Word slots driven by ``RWLR``: left replica cells + right load-matching slots."""
    real = MUX * len(spec.halves["U"])
    extra = max(0, min(spec.wordlines, real // MUX - spec.replica_cells))
    return range(spec.replica_cells), range(extra)


def replica_nets(spec: MacroSpec) -> dict[str, str]:
    """Macro net tied to each replica column pin."""
    left, right = replica_slots(spec)
    nets = {
        "RBL": "RBLR",
        "VDD": "VDD",
        "VSS": "VSS",
        "PRECHN": "PRECHN",
        "PRECHN_R": "PRECHN",
        "SAE": "VSS",
        # Keep the replica's pitch-matched DIN latch transparent (DLCK=VSS, DLCKB=VDD)
        # with DIN=VSS so X=VSS, Y=VDD, DL=VSS deterministically (no BSIM-CMG DC metastability).
        "DIN": "VSS",
        "DLCK": "VSS",
        "DLCKB": "VDD",
        "WRENA": "VSS",
        "WRENAN": "VDD",
        "Q": "RPQ",
    }
    for k in range(spec.wordlines):
        nets[f"WL[{k}]"] = "RWLR" if k in left else "VSS"
        nets[f"WL_R[{k}]"] = "RWLR" if k in right else "VSS"
    for r in range(MUX):
        for side in ("", "_R"):
            on = (side, r) == SELECTED
            nets[f"YSEL{side}[{r}]"] = "VDD" if on else "VSS"
            nets[f"YSELN{side}[{r}]"] = "VSS" if on else "VDD"
    return nets


def _column(spec: MacroSpec, ends: bool = True) -> ColumnSpec:
    return ColumnSpec(spec.wordlines, bottom=ends, top=ends, m4_track=TRACK)


def _name(spec: MacroSpec) -> str:
    return f"col6t_hd_replica_x{spec.wordlines}x{MUX}_r{spec.replica_cells}_{spec.words}x{spec.bits}"


def replica_column_netlist(spec: MacroSpec) -> str:
    """CDL of the 1:1:1 replica column: swaps row-0 left replica cells and exports ``RBL``."""
    column = _column(spec)
    text = column_netlist(column).replace(".END\n", "")
    name = _name(spec)
    out = [REPLICA_CELL_NETLIST]
    for line in text.splitlines():
        if line.startswith(f".SUBCKT {column.name} "):
            line = f".SUBCKT {name} {' '.join(column_pins(column))} RBL"
        elif line.startswith(f".ENDS {column.name}"):
            line = f".ENDS {name}"
        elif (
            line.startswith("Xl_0_")
            and int(line.split()[0].rsplit("_", 1)[1]) < spec.replica_cells
        ):
            line = line.rsplit(" ", 1)[0] + f" {REPLICA_CELL}"
        out.append(line.replace("BL[0] ", "RBL ") if line.startswith("X") else line)
    return "\n".join(out) + "\n"


def replica_targets(spec: MacroSpec, cells: CellLibrary) -> dict[str, float]:
    """Preferred riser x positions (um) for ``RBLR`` and ``RWLR``."""
    g = half_geometry(cells, spec.wordlines)
    return {"RBLR": g["width"] + TAP_FROM_SPINE, "RWLR": g["array_x"] + 0.054}


@dataclass(frozen=True)
class ReplicaColumn:
    cell: Any
    height: float
    end: float


def _build_replica_left_half(cells: CellLibrary, wordlines: int, replica_cells: int) -> Any:
    """Build a left half-array identical to `build_half` except row 0 starts with
    `replica_cells` native `sram_cell_6t_111_rep` cells (0 DRC violations)."""
    gdstk = require_gdstk()
    library = cells.library
    name = f"half_rep_x{wordlines}x{MUX}_r{replica_cells}_6t_111"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found

    g = half_geometry(cells, wordlines, MUX)
    row_rep = build_row(cells, wordlines, replica_cells=replica_cells)
    row_std = build_row(cells, wordlines)
    cap = cells.cells[CAP]
    cap_tap = cells.cells[TAP_CAP] if wordlines > TWO_TAP_WORDLINES else None
    filler = cells.cells[EDGE_FILLER]
    h = ROW_216 / 1000.0
    height = g["height"]
    cap_x0, cap_y0, cap_x1, _cap_y1 = edge_boundary(cap)
    cap_w = cap_x1 - cap_x0
    _, ry0, _, _ = edge_boundary(row_std)

    arr_name = f"array_rep_x{wordlines}x{MUX}_r{replica_cells}_6t_111"
    arr = next((c for c in library.cells if c.name == arr_name), None)
    if arr is None:
        arr = library.new_cell(arr_name)
        for r in range(MUX):
            row = row_rep if r == 0 else row_std
            if r % 2:
                arr.add(
                    gdstk.Reference(
                        row, origin=(0.0, (r + 1) * h + ry0), x_reflection=True
                    )
                )
                arr.add(
                    gdstk.Reference(
                        cap,
                        origin=(cap_x0, (r + 1) * h + cap_y0),
                        rotation=math.pi,
                    )
                )
                if cap_tap is not None:
                    arr.add(
                        gdstk.Reference(
                            cap_tap,
                            origin=(-2.0 * cap_w, (r + 1) * h),
                            x_reflection=True,
                        )
                    )
            else:
                arr.add(gdstk.Reference(row, origin=(0.0, r * h - ry0)))
                arr.add(
                    gdstk.Reference(
                        cap,
                        origin=(cap_x0, r * h - cap_y0),
                        rotation=math.pi,
                        x_reflection=True,
                    )
                )
                if cap_tap is not None:
                    arr.add(gdstk.Reference(cap_tap, origin=(-2.0 * cap_w, r * h)))
        rect(arr, (-(cap_w + g["cap_tap_width"]), 0.0, g["width"] - g["array_x"], height), BOUNDARY)

    half = library.new_cell(name)
    for r in range(MUX):
        half.add(gdstk.Reference(filler, origin=(0.0, r * h)))
    half.add(gdstk.Reference(arr, origin=(g["array_x"], 0.0)))
    end_row = build_end_row(cells, wordlines)
    half.add(gdstk.Reference(end_row))
    half.add(gdstk.Reference(end_row, origin=(0.0, height), x_reflection=True))
    y0 = -(END_ROW_HEIGHT + END_ROW_MARGIN)
    y1 = height + (END_ROW_HEIGHT + END_ROW_MARGIN)
    rect(half, (0.0, y0, g["width"], y1), BOUNDARY)
    return half


def _build_replica_base_column(cells: CellLibrary, spec: MacroSpec) -> Any:
    """Assemble the replica's physical split column with native replica cells in row 0."""
    gdstk = require_gdstk()
    library = cells.library
    col_name = f"col6t_hd_repbase_x{spec.wordlines}_r{spec.replica_cells}"
    if (found := next((c for c in library.cells if c.name == col_name), None)) is not None:
        return found

    from .array import build_half

    io = io_spec(TRACK)
    left_half = _build_replica_left_half(cells, spec.wordlines, spec.replica_cells)
    right_half = build_half(cells, spec.wordlines, MUX, bottom=True, top=True)
    g = half_geometry(cells, spec.wordlines, MUX)
    spine = _spine_io(library, io)
    io_x = g["width"]
    io_w = io.width / 1000.0
    width = 2.0 * g["width"] + io_w
    _, hy0, _, hy1 = edge_boundary(right_half)

    col = library.new_cell(col_name)
    col.add(gdstk.Reference(left_half))
    col.add(gdstk.Reference(spine, origin=(io_x, 0.0)))
    col.add(
        gdstk.Reference(
            right_half, origin=(width, 0.0), rotation=math.pi, x_reflection=True
        )
    )
    for r in range(MUX):
        for y_nm in io.bitline_ys(r).values():
            y = y_nm / 1000.0
            rect(col, (io_x - 0.018, y - 0.009, io_x + 0.018, y + 0.009), M2)
            rect(
                col,
                (io_x + io_w - 0.018, y - 0.009, io_x + io_w + 0.018, y + 0.009),
                M2,
            )
    _add_seam_supply_bridge(col, edge_x_nm=io_x * 1000.0, inward=+1, io=io)
    _add_seam_supply_bridge(col, edge_x_nm=(io_x + io_w) * 1000.0, inward=-1, io=io)
    rect(col, (0.0, hy0, width, hy1), BOUNDARY)
    return col


def _spine_m4(column: Any) -> list[Shape]:
    out = []
    for p in column.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.layer == M4:
            (x0, y0), (x1, y1) = p.bounding_box()
            out.append(Shape(round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)))
    return out


def build_replica_column(
    cells: CellLibrary,
    spec: MacroSpec,
    risers: dict[str, float],
    supply: dict[str, dict[str, int]] | None = None,
) -> ReplicaColumn:
    """Build the 1:1:1 HD replica column (foot at `y = END = 270 nm`), wired to
    ``RWLR``, ``RBLR``, ``PRECHN`` M5 risers and optional macro supply straps."""
    gdstk = require_gdstk()
    library = cells.library
    name = _name(spec)
    column = _build_replica_base_column(cells, spec)
    g = half_geometry(cells, spec.wordlines)
    io = io_spec(TRACK)
    io_x = round(g["width"] * 1000)
    pins = io.pin_positions
    _, _, width, _ = edge_boundary(column)
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(column, (0.0, END / 1000.0)))
    via34, via45 = _via_cells(library)

    def um(v: float) -> float:
        return v / 1000.0

    def pin_x(pin: str) -> int:
        return io_x + round(pins[pin][1][0])

    # RBLR: drop V2 on row 0's BL (y = 144 nm) over the 2-CPP N-well tap (x = io_x + 120 nm).
    bl_y = END + round(io.bitline_ys(0)["BL"])
    tap = io_x + round(TAP_FROM_SPINE * 1000)
    rect(cell, (um(tap - 9), um(bl_y - 9), um(tap + 9), um(bl_y + 9)), V2)

    # ── Spine local pins tied off on M4 inside the 864 nm spine ──────────────
    vss, vdd = pin_x("VSS"), pin_x("VDD")
    vss_r, vdd_r = pin_x("VSS.R"), pin_x("VDD.R")
    windows = {
        "SAE": (540, 684),
        "DIN": (540, 729),
        "WRENAN": (270, 426),
        "WRENA": (252, 426),
        "DLCK": (252, 426),
        "DLCKB": (252, 426),
    }
    ties = [
        ("SAE", vss),
        ("DIN", vss),
        ("WRENAN", vdd),
        ("WRENA", vss),
        ("DLCK", vss),
        ("DLCKB", vdd),
    ]
    obstacles = [
        Shape(s.x0, s.y0 + END, s.x1, s.y1 + END)
        for s in _spine_m4(build_column(cells, _column(spec, ends=False)))
    ]
    supply_ties = column_ties(io_x, supply, END, TRACK, obstacles) if supply else []
    draw_ties(cell, library, supply_ties)
    obstacles += [t.shape for t in supply_ties]
    wanted = [
        (pin, span(pin_x(pin), line), [END + c for c in on_tracks(0, *windows[pin])])
        for pin, line in ties
    ]
    placed = pack_jogs(wanted, obstacles)
    for pin, line in ties:
        jog = placed[pin]
        rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
        cell.add(
            gdstk.Reference(via34, (um(pin_x(pin)), um(jog.y))),
            gdstk.Reference(via34, (um(line), um(jog.y))),
        )

    # ── Bottom end-row M4 straps (exact 12 mod 48 tracks) ────────────────────
    left, right = replica_slots(spec)
    slot_x = {
        ("L", k): round((g["array_x"] + 0.054 + 0.108 * k) * 1000)
        for k in range(spec.wordlines)
    }
    slot_x |= {
        ("R", k): round((width - g["array_x"] - 0.054 - 0.108 * k) * 1000)
        for k in range(spec.wordlines)
    }
    rwlr = [
        x for (side, k), x in slot_x.items() if (k in left if side == "L" else k in right)
    ]
    off = [x for x in slot_x.values() if x not in rwlr]
    sel = [(s, r) for s in ("", "_R") for r in range(MUX)]
    ysel = [pin_x(f"YSEL{s}[{r}]") for s, r in sel if (s, r) != SELECTED]
    yseln = [pin_x(f"YSELN{s}[{r}]") for s, r in sel if (s, r) != SELECTED]
    on = [pin_x(f"YSEL{SELECTED[0]}[{SELECTED[1]}]")]
    on_n = [pin_x(f"YSELN{SELECTED[0]}[{SELECTED[1]}]")]
    prechn = [pin_x("PRECHN"), pin_x("PRECHN_R")]
    x5 = {net: round(x * 1000) for net, x in risers.items()}
    straps_spec = [
        ("RWLR", rwlr, [x5["RWLR"]]),
        ("VSS", [*off, *ysel, *on_n, vss], []),
        ("VDD", [*yseln, *on, vdd], []),
        ("PRECHN", prechn, [x5["PRECHN"]]),
        ("RBLR", [tap], [x5["RBLR"]]),
    ]
    tracks = [END + y for y in STRAP_YS]
    placed_straps = pack_jogs([(key, span(*m3, *m5), tracks) for key, m3, m5 in straps_spec])
    spine_lines = {*ysel, *yseln, *on, *on_n, *prechn, vss, vdd}
    for key, m3, m5 in straps_spec:
        jog = placed_straps[key]
        rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
        for x in m3:
            cell.add(gdstk.Reference(via34, (um(x), um(jog.y))))
            if x in spine_lines:
                rect(cell, (um(x - 9), um(jog.y - 17), um(x + 9), um(END + 30)), M3)
            elif x == tap:
                rect(cell, (um(x - 9), um(jog.y - 17), um(x + 9), um(bl_y + 17)), M3)
        for x in m5:
            cell.add(gdstk.Reference(via45, (um(x), um(jog.y))))
            rect(cell, (um(x - 12), 0.0, um(x + 12), um(jog.y + 36)), M5)

    for text, x in (("VDD", vdd), ("VDD", vdd_r), ("VSS", vss), ("VSS", vss_r)):
        cell.add(
            gdstk.Label(text, (um(x), um(END + MUX * ROW_216 // 2)), layer=M3, texttype=PIN_TEXTTYPE)
        )
    height = 2 * END + MUX * ROW_216
    rect(cell, (0.0, 0.0, width, um(height)), BOUNDARY)
    return ReplicaColumn(cell, um(height), um(END))
