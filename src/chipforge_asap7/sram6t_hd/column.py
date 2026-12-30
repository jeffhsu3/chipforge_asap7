"""One data bit of the 6T 1:1:1 HD SRAM: two half arrays and the 216 nm sense spine.

Mirrors :mod:`chipforge_asap7.sram6t.column` for the 108 x 216 nm 1:1:1 HD
bitcell (:mod:`chipforge_asap7.sram6t_hd.cells`) and its pitch-matched 864 nm
two-sided column IO spine (:mod:`chipforge_asap7.sram6t_hd.spine`)::

    edge | cap | left array ... dummy tap | 216 nm IO spine | tap dummy ... right array | cap | edge
                 (WL[k])                       (2-sided)                (WL_R[k], mirrored)

The spine's height is ``4 x 216 nm = 864 nm`` (exact ``18 x 48 nm`` M4 pitch,
zero ``grid_offset`` overhang), so stacked columns share identical fin and M4
track phases.  Inside each 108 nm entry margin, two vertical M3 supply tie
bars (``VSS`` at 24 nm, ``VDD`` at 66 nm from the array edge) stitch each
half's tapcell M2 power rails directly to the spine's leaf M2 rails, unifying
``VDD`` and ``VSS`` across the entire split column with zero added area.

Column pin contract (identical to :mod:`chipforge_asap7.sram6t.column`):

==========================  ==================================================
``WL[k]``, ``WL_R[k]``       word slot ``k``'s wordline, left and right (M3)
``YSEL[r]``/``YSELN[r]``     left mux row ``r``'s select and complement
``PRECHN``                   left bitline precharge, active low
``YSEL_R[r]``..., ``PRECHN_R``  the same for the right half
``SAE``                      sense enable (single phase: low precharges)
``DIN``, ``DLCK``, ``DLCKB``   write data and dual-phase DIN latch clocks
``WRENA``, ``WRENAN``          write driver enables
``Q``                        output latch output (always driven when ``tie_oe=True``)
``VDD``, ``VSS``             unified column supply rails
==========================  ==================================================

Coordinates are um (gdstk); the spine is drawn in nm (gdspy) and read back.
"""

from __future__ import annotations

import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from .array import WORDLINE_M3_NM, build_half, end_row_netlist, half_geometry
from .bitline_mux_216 import M2_Y_216, ROW_216
from .cells import (
    BITCELL,
    BITCELL_NETLIST,
    CAP,
    CAP_NETLIST,
    DUMMY,
    DUMMY_NETLIST,
    CellLibrary,
)
from .spine import (
    SplitIoColumn216Spec,
    build_split_io_column_216,
    spine_netlist,
    spine_pins,
)

__all__ = [
    "M3_SPACE",
    "MUX",
    "ColumnSpec",
    "build_column",
    "column_netlist",
    "column_pins",
    "io_spec",
    "prechn_strap_boxes",
]

BOUNDARY = LAYERS["BOUNDARY"]["layer"]
M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M1 = LAYERS["M1"]["layer"]
V2 = LAYERS["V2"]["layer"]
PIN_TEXTTYPE = 251
MUX = 4
M3_SPACE = 18
STRAP_SLOT = 18

# Seam power-bridge M3 bar offsets inside the 108 nm entry margin (nm from half edge).
# VSS at 24 nm (24 nm clear of tapcell VSS M3 at -18 nm), VDD at 66 nm (24 nm clear of VSS
# and 30 nm > 27 nm V2.S.4 corner-to-corner between adjacent-row V2s).
_SEAM_VSS_X_NM = 24.0
_SEAM_VDD_X_NM = 66.0
_M2_PAST_V2_NM = 17.0
_HALF_NM = 9.0
_CAP_NM = 14.0


@dataclass(frozen=True)
class ColumnSpec:
    """One bit's split 6T 1:1:1 HD column: `wordlines` word slots per half, 4:1 muxed.

    Args:
        wordlines: word slots in each half (even, >= 2).
        bottom, top: close that end with the 1:1:1 dummy end row.
        m4_track: M4 track centre offset (nm mod 48); defaults to ``12`` so
            every horizontal M4 edge lands on ASAP7's canonical ``0 mod 24`` nm
            grid (zero ``M4.AUX.1`` / ``M4.AUX.2``).
        wordline_m3: wordline M3 width in nm (18..54 even).
        prechn_strap: optional M3 parallel strap width (nm, even) beside each
            ``PRECHN`` / ``PRECHN_R`` track, or 0 for the track alone.
        tie_oe: tie output-latch ``OE=VDD`` and ``OEB=VSS`` inside the spine
            so ``Q`` is always driven (default ``True``).
    """

    wordlines: int = 16
    bottom: bool = True
    top: bool = True
    m4_track: int = 12
    wordline_m3: int = WORDLINE_M3_NM
    prechn_strap: int = 0
    tie_oe: bool = True

    def __post_init__(self) -> None:
        if self.wordlines < 2 or self.wordlines % 2:
            raise ValueError(f"wordlines must be even and at least 2, got {self.wordlines}")
        if self.prechn_strap < 0 or self.prechn_strap % 2:
            raise ValueError(
                f"prechn_strap must be even and not negative, got {self.prechn_strap}"
            )

    @property
    def words(self) -> int:
        return 2 * self.wordlines * MUX

    @property
    def name(self) -> str:
        ends = {
            (True, True): "",
            (True, False): "_endb",
            (False, True): "_endt",
            (False, False): "_noend",
        }
        track = "" if self.m4_track % 48 == 12 else f"_t{self.m4_track % 48}"
        wide = "" if self.wordline_m3 == WORDLINE_M3_NM else f"_wl{self.wordline_m3}"
        wide += f"_pc{self.prechn_strap}" if self.prechn_strap else ""
        oe = "" if self.tie_oe else "_oe"
        return (
            f"col6t_hd_split_x{self.wordlines}x{MUX}"
            f"{ends[(self.bottom, self.top)]}{track}{wide}{oe}"
        )

    def location(self, address: int) -> dict[str, Any]:
        """Map logical word `address` to its half side, wordline slot, and mux row."""
        if not 0 <= address < self.words:
            raise ValueError(f"address {address} outside {self.words} words")
        side, rest = divmod(address, self.wordlines * MUX)
        slot, row = divmod(rest, MUX)
        return {"side": "LR"[side], "wordline": slot, "row": row}


def io_spec(m4_track: int = 12, *, tie_oe: bool = True) -> SplitIoColumn216Spec:
    """Return the two-sided 216 nm spine spec matching `ColumnSpec`."""
    return SplitIoColumn216Spec(m4_grid=(0.0, float(m4_track % 48)), tie_oe=tie_oe)


def column_pins(spec: ColumnSpec) -> list[str]:
    rows = range(MUX)
    enables = () if spec.tie_oe else ("OE", "OEB")
    return [
        *(f"WL[{k}]" for k in range(spec.wordlines)),
        *(f"WL_R[{k}]" for k in range(spec.wordlines)),
        *(f"{net}[{r}]" for net in ("YSEL", "YSELN") for r in rows),
        "PRECHN",
        *(f"{net}_R[{r}]" for net in ("YSEL", "YSELN") for r in rows),
        "PRECHN_R",
        "SAE",
        "DIN",
        "DLCK",
        "DLCKB",
        "WRENA",
        "WRENAN",
        *enables,
        "Q",
        "VDD",
        "VSS",
    ]


def _build_spine(spec: SplitIoColumn216Spec, library: Any) -> Any:
    """Draw the 216 nm spine in gdspy (nm) and read it back into `library` (gdstk, um)."""
    import gdspy

    gdstk = require_gdstk()
    if (found := next((c for c in library.cells if c.name == spec.cell_name), None)) is not None:
        return found
    nm = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    previous = gdspy.current_library
    gdspy.current_library = nm
    try:
        name = build_split_io_column_216(spec, lib=nm, draw_pin_labels=False).name
    finally:
        gdspy.current_library = previous
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "spine216.gds"
        nm.write_gds(str(path))
        um = gdstk.read_gds(str(path), unit=1e-6)
    cells = {cell.name: cell for cell in um.cells}
    have = {c.name for c in library.cells}
    for cell in (cells[name], *cells[name].dependencies(True)):
        if cell.name not in have:
            library.add(cell)
            have.add(cell.name)
    return cells[name]


def _spine_io(library: Any, spec: SplitIoColumn216Spec) -> Any:
    """Wrap the spine block with external pin labels (excluding internal bitlines)."""
    gdstk = require_gdstk()
    name = f"io6t_hd_{spec.cell_name}"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found
    block = _build_spine(spec, library)
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(block))
    layers = {"M1": M1, "M2": M2, "M3": M3, "M4": M4}
    for pin, (metal, (x, y)) in spec.pin_positions.items():
        base = pin.split(".")[0]
        if re.fullmatch(r"BLN?(_R)?\[\d+\]", base):
            continue
        cell.add(
            gdstk.Label(
                base, (x / 1000.0, y / 1000.0), layer=layers[metal], texttype=PIN_TEXTTYPE
            )
        )
    rect(cell, (0.0, 0.0, spec.width / 1000.0, spec.height / 1000.0), BOUNDARY)
    return cell


def _add_seam_supply_bridge(
    column: Any,
    *,
    edge_x_nm: float,
    inward: int,
    io: SplitIoColumn216Spec,
) -> None:
    """Bridge half tapcell M2 supplies (y=36/108/180 per row) to spine leaf M2 rails
    (y=0/216/432/648/864) across the 108 nm entry margin using two vertical M3 bars.

    ``inward = +1`` for the left seam (into the spine rightward), ``-1`` for the right seam.
    """
    margin = float(io.entry_margin)
    x_vss = edge_x_nm + inward * _SEAM_VSS_X_NM
    x_vdd = edge_x_nm + inward * _SEAM_VDD_X_NM
    leaf_edge = edge_x_nm + inward * margin
    h = float(io.height)

    def nm_box(x0: float, y0: float, x1: float, y1: float, layer: int) -> None:
        lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
        rect(column, (lo_x / 1000.0, y0 / 1000.0, hi_x / 1000.0, y1 / 1000.0), layer)

    def nm_v2(cx: float, cy: float) -> None:
        nm_box(cx - _HALF_NM, cy - _HALF_NM, cx + _HALF_NM, cy + _HALF_NM, V2)

    # Vertical M3 tie bars spanning the column height (extend by CAP at ends for vertical stacking).
    for cx in (x_vss, x_vdd):
        nm_box(cx - _HALF_NM, -_CAP_NM, cx + _HALF_NM, h + _CAP_NM, M3)

    # Array side: tapcell M2 rails (VSS at 36/180, VDD at 108 in every 216 nm row) -> V2 on bars.
    for r in range(MUX):
        y0 = r * ROW_216
        for y_vss in (y0 + 36.0, y0 + 180.0):
            nm_box(
                edge_x_nm - inward * _HALF_NM,
                y_vss - _HALF_NM,
                x_vss + inward * _M2_PAST_V2_NM,
                y_vss + _HALF_NM,
                M2,
            )
            nm_v2(x_vss, y_vss)
        y_vdd = y0 + 108.0
        nm_box(
            edge_x_nm - inward * _HALF_NM,
            y_vdd - _HALF_NM,
            x_vdd + inward * _M2_PAST_V2_NM,
            y_vdd + _HALF_NM,
            M2,
        )
        nm_v2(x_vdd, y_vdd)

    # Spine side: leaf/nwell-tap M2 rails (VSS at 0/432/864, VDD at 216/648) -> V2 on bars.
    for y_rail, net in io.leaf_rails:
        cx = x_vss if net == "VSS" else x_vdd
        nm_box(
            leaf_edge + inward * _HALF_NM,
            y_rail - _HALF_NM,
            cx - inward * _M2_PAST_V2_NM,
            y_rail + _HALF_NM,
            M2,
        )
        nm_v2(cx, float(y_rail))


def prechn_strap_boxes(
    io: SplitIoColumn216Spec, strap: int
) -> list[tuple[float, float, float, float]]:
    """M3 rectangles for optional parallel ``PRECHN`` / ``PRECHN_R`` straps (nm, spine frame)."""
    half = WORDLINE_M3_NM / 2
    leaf = io.height / MUX
    boxes = []
    for pin, out in (("PRECHN", -1), ("PRECHN_R", 1)):
        _, (tx, via_y) = io.pin_positions[pin]
        y0 = via_y - M2_Y_216["PRECHN"]
        y1 = y0 + io.height
        edge = tx + out * half
        near, far = edge + out * M3_SPACE, edge + out * (M3_SPACE + strap)
        boxes.append((min(near, far), y0, max(near, far), y1))
        y = y0
        for k in range(MUX):
            slot = via_y + k * leaf
            boxes.append((min(edge, near), y, max(edge, near), slot - half - STRAP_SLOT))
            y = slot + half + STRAP_SLOT
        boxes.append((min(edge, near), y, max(edge, near), y1))
    return boxes


def build_column(cells: CellLibrary, spec: ColumnSpec | None = None) -> Any:
    """Assemble one bit's split 6T 1:1:1 HD column into `cells.library`."""
    gdstk = require_gdstk()
    spec = spec or ColumnSpec()
    library = cells.library
    if (found := next((c for c in library.cells if c.name == spec.name), None)) is not None:
        return found
    io = io_spec(spec.m4_track, tie_oe=spec.tie_oe)
    if abs(io.height / 1000.0 - MUX * cells.height(BITCELL)) > 1e-6:
        raise RuntimeError(
            f"the 216 nm spine is {io.height} nm, {MUX} rows {MUX * cells.height(BITCELL)} um"
        )
    half = build_half(
        cells,
        spec.wordlines,
        MUX,
        bottom=spec.bottom,
        top=spec.top,
        wordline_m3=spec.wordline_m3,
    )
    g = half_geometry(cells, spec.wordlines, MUX)
    spine = _spine_io(library, io)
    io_x = g["width"]
    io_w = io.width / 1000.0
    width = 2.0 * g["width"] + io_w
    _, hy0, _, hy1 = edge_boundary(half)

    column = library.new_cell(spec.name)
    column.add(gdstk.Reference(half))
    column.add(gdstk.Reference(spine, origin=(io_x, 0.0)))
    for x0, y0, x1, y1 in (
        prechn_strap_boxes(io, spec.prechn_strap) if spec.prechn_strap else ()
    ):
        rect(
            column,
            (io_x + x0 / 1000.0, y0 / 1000.0, io_x + x1 / 1000.0, y1 / 1000.0),
            M3,
        )
    column.add(
        gdstk.Reference(half, origin=(width, 0.0), rotation=math.pi, x_reflection=True)
    )

    # Bitline M2 seam overlaps across both left and right array/spine interfaces.
    for r in range(MUX):
        for y_nm in io.bitline_ys(r).values():
            y = y_nm / 1000.0
            rect(column, (io_x - 0.018, y - 0.009, io_x + 0.018, y + 0.009), M2)
            rect(
                column,
                (io_x + io_w - 0.018, y - 0.009, io_x + io_w + 0.018, y + 0.009),
                M2,
            )

    # Seam power bridges stitching half tapcell VDD/VSS into the spine's unified supply network.
    _add_seam_supply_bridge(column, edge_x_nm=io_x * 1000.0, inward=+1, io=io)
    _add_seam_supply_bridge(column, edge_x_nm=(io_x + io_w) * 1000.0, inward=-1, io=io)

    # Top-level pin labels.
    for lb in half.labels:
        match = re.fullmatch(r"WL\[(\d+)\]", lb.text)
        if match:
            x, y = map(float, lb.origin)
            column.add(
                gdstk.Label(f"WL[{match[1]}]", (x, y), layer=M3, texttype=PIN_TEXTTYPE)
            )
            column.add(
                gdstk.Label(
                    f"WL_R[{match[1]}]", (width - x, y), layer=M3, texttype=PIN_TEXTTYPE
                )
            )
    for lb in spine.labels:
        x, y = map(float, lb.origin)
        column.add(
            gdstk.Label(lb.text, (io_x + x, y), layer=lb.layer, texttype=PIN_TEXTTYPE)
        )
    rect(column, (0.0, hy0, width, hy1), BOUNDARY)
    return column


def column_netlist(spec: ColumnSpec | None = None) -> str:
    """CDL netlist of the full split 6T 1:1:1 HD column (bitcells, caps, dummies, end rows, spine)."""
    spec = spec or ColumnSpec()
    io = io_spec(spec.m4_track, tie_oe=spec.tie_oe)
    block = "io6t_hd_spine_block"
    lines = [
        BITCELL_NETLIST,
        CAP_NETLIST,
        DUMMY_NETLIST,
        end_row_netlist(spec.wordlines),
        spine_netlist(io, name=block).replace(".END\n", ""),
    ]
    lines.append(f".SUBCKT {spec.name} {' '.join(column_pins(spec))}")
    for side, suffix in (("l", ""), ("r", "_R")):
        for r in range(MUX):
            for k in range(spec.wordlines):
                lines.append(
                    f"X{side}_{r}_{k} WL{suffix}[{k}] BL{suffix}[{r}] BLN{suffix}[{r}] VDD VSS {BITCELL}"
                )
            lines.append(f"X{side}_cap_{r} BLN{suffix}[{r}] VDD VSS {CAP}")
            lines.append(f"X{side}_dummy_{r} BLN{suffix}[{r}] VDD VSS {DUMMY}")
        wls = " ".join(f"WL{suffix}[{k}]" for k in range(spec.wordlines))
        for end, wanted in (("bottom", spec.bottom), ("top", spec.top)):
            if wanted:
                lines.append(
                    f"X{side}_end_{end} {wls} VDD VSS end_row_6t_111_x{spec.wordlines}"
                )
    pins = spine_pins(io)
    lines.append(f"Xspine {' '.join(pins)} {block}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)
