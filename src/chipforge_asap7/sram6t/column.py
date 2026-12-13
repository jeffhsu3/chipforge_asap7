"""One data bit of the 6T SRAM: two half arrays and the sense spine between them.

GT2N's 6T macro (``array_layout="split"``) puts each data bit's column IO
in the middle of its bitlines, so the two halves of a bit's word slots face
one shared sense amplifier, write driver and output latch::

    edge | cap | left array ... dummy tap | IO spine | tap dummy ... right array | cap | edge
                 (WL[k])                     (2-sided)              (WL_R[k], mirrored)

The halves are OpenFinRAM's 6T tile without its IO (`array.build_half`);
the right one is the left one mirrored in x.  The spine is
`SplitIoColumnSpec`: the compact 4:1 block with a second, mirrored leaf
column.  Each half's bitlines cross its dummy and tap on M2 straps into the
spine, as OpenFinRAM's tile carries them into its one-sided block.

Logical word ``a`` of ``2 * wordlines * 4``: side ``a // (4 * wordlines)``
(left, right), word slot ``(a // 4) % wordlines``, mux row ``a % 4``.  A
cycle selects one side's mux row and word slot; the other side's selects
stay off and its bitlines precharged.

The column's pins:

==========================  ==================================================
``WL[k]``, ``WL_R[k]``       word slot ``k``'s wordline, left and right (M3)
``YSEL[r]``/``YSELN[r]``     left mux row ``r``'s select and complement
``PRECHN``                   left bitline precharge, active low
``YSEL_R[r]``..., ``PRECHN_R``  the same for the right half
``SAE``                      sense enable (one phase: low precharges)
``D``, ``WRENA``, ``WRENAN``   write data and the write driver's enables
``Q``                        the output latch's output, always driven
==========================  ==================================================

Coordinates are um, the cells' unit; the spine is drawn in nm (gdspy) and
read back.
"""

from __future__ import annotations

import math
import re
import tempfile
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..devices.bitline_mux_270 import M2_Y
from ..devices.io_column import io_column_pins
from ..devices.io_column_270 import sideways_block_netlist
from ..devices.io_column_270_split import SplitIoColumnSpec, build_split_io_column
from ..devices.output_latch_270 import OutputLatch270Spec
from ..layout.transform import edge_boundary, rect, require_gdstk
from .array import WORDLINE_M3_NM, build_half, half_geometry
from .cells import BITCELL, CellLibrary

__all__ = [
    "BITCELL_NETLIST",
    "M3_SPACE",
    "ColumnSpec",
    "build_column",
    "column_netlist",
    "column_pins",
    "end_row_netlist",
    "io_spec",
]

BOUNDARY, M1, M2, M3, M4 = 100, 19, 20, 30, 40
PIN_TEXTTYPE = 251
MUX = 4
#: The wide ``PRECHN`` line (`ColumnSpec.prechn_strap`).  Each of the spine's
#: two ``PRECHN`` tracks is the leaves' own 18 nm of M3, with a V2 in every
#: leaf; M3 is free from it to the array's last line.  The strap stands there,
#: `M3_SPACE` from the track, and is joined to it everywhere but beside a via:
#: a V2 has to be flush with its M3 on both sides (V2.M3.AUX.2), so the join
#: stops `STRAP_SLOT` short of each, above and below, and the track there
#: keeps its own edges.
M3_SPACE = 18
STRAP_SLOT = 18


@dataclass(frozen=True)
class ColumnSpec:
    """One bit's split column: `wordlines` word slots on each side, 4:1 muxed.

    Args:
        wordlines: word slots in each half (even: the rows alternate mirrored).
        bottom, top: close that end with the dummy end row (a lone column
            needs both; a stack only at its ends).
        m4_track: the height (nm, taken mod 48) above the column's foot of
            one of the macro's M4 tracks.  The spine then draws its M4 lines
            on those tracks (`SidewaysIoColumnSpec.m4_grid`, M4.AUX); a stack
            of columns 1080 nm tall alternates between two.  None keeps the
            block's own heights.
        wordline_m3: the wordlines' width on M3 (nm): the bitcell's 18, or
            wider for a tall stack, whose wordline resistance it divides.
            The netlist is the same.
        prechn_strap: the width (nm) of an M3 strap beside each ``PRECHN``
            track (`M3_SPACE`), or 0 for the track alone.  A tall stack's
            precharge line is as long as its wordlines are wide.  The
            netlist is the same.
    """

    wordlines: int = 16
    bottom: bool = True
    top: bool = True
    m4_track: int | None = None
    wordline_m3: int = WORDLINE_M3_NM
    prechn_strap: int = 0

    def __post_init__(self) -> None:
        if self.wordlines < 2 or self.wordlines % 2:
            raise ValueError(
                f"wordlines must be even and at least 2, got {self.wordlines}"
            )
        if self.prechn_strap < 0 or self.prechn_strap % 2:
            raise ValueError(f"prechn_strap must be even and not negative, got {self.prechn_strap}")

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
        track = "" if self.m4_track is None else f"_t{self.m4_track % 48}"
        wide = "" if self.wordline_m3 == WORDLINE_M3_NM else f"_wl{self.wordline_m3}"
        wide += f"_pc{self.prechn_strap}" if self.prechn_strap else ""
        return f"col6t_split_x{self.wordlines}x{MUX}{ends[(self.bottom, self.top)]}{track}{wide}"

    def location(self, address: int) -> dict[str, Any]:
        """Where logical word `address` lives: its side, word slot and mux row."""
        if not 0 <= address < self.words:
            raise ValueError(f"address {address} outside {self.words} words")
        side, rest = divmod(address, self.wordlines * MUX)
        slot, row = divmod(rest, MUX)
        return {"side": "LR"[side], "wordline": slot, "row": row}


def io_spec(m4_track: int | None = None) -> SplitIoColumnSpec:
    """The spine: the compact 4:1 block, at the 6T cell's own bitline heights
    (the defaults); its M4 lines on the tracks `m4_track` nm (mod 48) above
    its foot, if given.  The block stands at a multiple of 24 nm in x.

    The macro's outputs never float, so the latch drives ``Q`` through an
    inverter: no ``OE`` or ``OEB``."""
    return SplitIoColumnSpec(
        compact=True,
        output_latch=OutputLatch270Spec(output="inverter"),
        m4_grid=None if m4_track is None else (0, m4_track % 48),
    )


def column_pins(spec: ColumnSpec) -> list[str]:
    rows = range(MUX)
    return [
        *(f"WL[{k}]" for k in range(spec.wordlines)),
        *(f"WL_R[{k}]" for k in range(spec.wordlines)),
        *(f"{net}[{r}]" for net in ("YSEL", "YSELN") for r in rows),
        "PRECHN",
        *(f"{net}_R[{r}]" for net in ("YSEL", "YSELN") for r in rows),
        "PRECHN_R",
        "SAE", "D", "WRENA", "WRENAN", "Q", "VDD", "VSS",
    ]  # fmt: skip


def _build_spine(spec: SplitIoColumnSpec, library: Any) -> Any:
    """Draw the spine with chipforge's generators (gdspy, nm), read it back (um) into `library`."""
    import gdspy

    gdstk = require_gdstk()
    if (
        found := next((c for c in library.cells if c.name == spec.cell_name), None)
    ) is not None:
        return found
    nm = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    previous = gdspy.current_library
    gdspy.current_library = nm
    try:
        name = build_split_io_column(spec, lib=nm, draw_pin_labels=False).name
    finally:
        gdspy.current_library = previous
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "spine.gds"
        nm.write_gds(str(path))
        um = gdstk.read_gds(str(path), unit=1e-6)
    cells = {cell.name: cell for cell in um.cells}
    have = {c.name for c in library.cells}
    for cell in (cells[name], *cells[name].dependencies(True)):
        if cell.name not in have:
            library.add(cell)
            have.add(cell.name)
    return cells[name]


def _spine_io(library: Any, spec: SplitIoColumnSpec) -> Any:
    """The spine block, labelled with its pins (not its bitlines: those are the column's own)."""
    gdstk = require_gdstk()
    name = f"io6t_{spec.cell_name}"
    if (found := next((c for c in library.cells if c.name == name), None)) is not None:
        return found
    block = _build_spine(spec, library)
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(block))
    _join_edge_rails(cell, block, spec)
    layers = {"M1": M1, "M2": M2, "M3": M3, "M4": M4}
    for pin, (metal, (x, y)) in spec.pin_positions.items():
        base = pin.split(".")[0]
        if re.fullmatch(r"BLN?(_R)?\[\d+\]", base):
            continue
        cell.add(
            gdstk.Label(
                base, (x / 1000, y / 1000), layer=layers[metal], texttype=PIN_TEXTTYPE
            )
        )
    rect(cell, (0.0, 0.0, spec.width / 1000, spec.height / 1000), BOUNDARY)
    return cell


def _join_edge_rails(cell: Any, block: Any, spec: SplitIoColumnSpec) -> None:
    """Join the pieces of the spine's VSS rails at its bottom and top edges.

    The output latch's piece of each stops short of its neighbours, the
    pieces with a V1 (and V2) onto the spine's VSS lines, so it reached VSS
    only through its tap.  Each gap between neighbouring pieces with no other
    M1 within 18 nm is filled, at the pieces' own (half nm) coordinates.
    """
    tol = 1e-4
    boxes = []
    for p in block.get_polygons(depth=None):
        if p.layer == M1 and p.datatype == 0:
            (a, b), (c, d) = p.bounding_box()
            boxes.append((float(a), float(b), float(c), float(d)))
    h = spec.height / 1000
    for lo, hi in ((-0.005, 0.03), (h - 0.005, h + 0.03)):
        pieces = sorted(bx for bx in boxes if lo <= bx[1] and bx[3] <= hi)
        others = [bx for bx in boxes if bx not in pieces]
        for (_, b0, x0, d0), (x1, b1, _, d1) in pairwise(pieces):
            if x1 <= x0 + tol or abs(b0 - b1) > tol or abs(d0 - d1) > tol:
                continue
            if not any(a < x1 + 0.018 and c > x0 - 0.018 and b < d0 + 0.018 and d > b0 - 0.018
                       for a, b, c, d in others):  # fmt: skip
                rect(cell, (x0, b0, x1, d0), M1)


def prechn_strap_boxes(io: SplitIoColumnSpec, strap: int) -> list[tuple[float, float, float, float]]:
    """The M3 of both sides' ``PRECHN`` straps, nm in the spine's frame: each
    strap, and its joins to the track between the leaves' vias (`M3_SPACE`)."""
    half = WORDLINE_M3_NM / 2
    leaf = io.height / MUX
    boxes = []
    for pin, out in (("PRECHN", -1), ("PRECHN_R", 1)):  # the array's side of the track
        _, (tx, via_y) = io.pin_positions[pin]
        y0 = via_y - M2_Y["PRECHN"]  # the track's foot: the bottom leaf's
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
    """Assemble one bit's split column into `cells.library`; returns the gdstk cell."""
    gdstk = require_gdstk()
    spec = spec or ColumnSpec()
    library = cells.library
    if (
        found := next((c for c in library.cells if c.name == spec.name), None)
    ) is not None:
        return found
    io = io_spec(spec.m4_track)
    if abs(io.height / 1000 - MUX * cells.height(BITCELL)) > 1e-6:
        raise RuntimeError(
            f"the spine is {io.height} nm, {MUX} rows {MUX * cells.height(BITCELL)} um"
        )
    half = build_half(cells, spec.wordlines, MUX, bottom=spec.bottom, top=spec.top, wordline_m3=spec.wordline_m3)
    g = half_geometry(cells, spec.wordlines, MUX)
    spine = _spine_io(library, io)
    io_x = g["width"]
    io_w = io.width / 1000
    width = 2 * g["width"] + io_w
    _, hy0, _, hy1 = edge_boundary(half)

    column = library.new_cell(spec.name)
    column.add(gdstk.Reference(half))
    column.add(gdstk.Reference(spine, origin=(io_x, 0.0)))
    for x0, y0, x1, y1 in prechn_strap_boxes(io, spec.prechn_strap) if spec.prechn_strap else ():
        rect(column, (io_x + x0 / 1000, y0 / 1000, io_x + x1 / 1000, y1 / 1000), M3)
    # A reflection in y then a half turn is a mirror in x.
    column.add(
        gdstk.Reference(half, origin=(width, 0.0), rotation=math.pi, x_reflection=True)
    )

    # Each half's bitlines: the dummy's stub, which the last bitcell's bar
    # overlaps, across the tap into the spine's landing (OpenFinRAM's tile).
    for r in range(MUX):
        for y in io.bitline_ys(r).values():
            y = y / 1000
            rect(column, (g["dummy_x"] + 0.054, y - 0.009, io_x + 0.054, y + 0.009), M2)
            rect(
                column,
                (
                    width - io_x - 0.054,
                    y - 0.009,
                    width - g["dummy_x"] - 0.054,
                    y + 0.009,
                ),
                M2,
            )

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


# ── Netlist ───────────────────────────────────────────────────────────────────
BITCELL_NETLIST = """\
* The ASAP7 academic 6T cell: 2-fin pull-down and pass gates, 1-fin pull-ups, SRAM VT.
.SUBCKT sram_cell_6t_122 WL BL BLN VDD VSS
M0 Q  QB VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M1 QB Q  VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M2 Q  QB VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M3 QB Q  VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M4 Q  WL BL  VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M5 QB WL BLN VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
.ENDS sram_cell_6t_122
"""

#: One row of the released column cap (``dummy_topbot_v1``/``_v2``): an off
#: two-fin nFET hanging on the row's bitline, its far end floating, and two
#: gate-tied fills on the supplies.  RVT, not SRAM VT.
CAP_NETLIST = """\
* One row of the ASAP7 6T column cap, as the released cell draws it.
.SUBCKT col_cap_6t BLN VDD VSS
MNB BLN VSS FLOAT VSS nmos_rvt nfin=2 l=20n nf=1 m=1
MNF VSS VDD VSS VSS nmos_rvt nfin=2 l=20n nf=1 m=1
MPF VDD VDD VDD VDD pmos_rvt nfin=1 l=20n nf=1 m=1
.ENDS col_cap_6t
"""

#: The row's dummy cell (``dummy_sram_6t122``), past its last bitcell: an off
#: pass gate on BLN, its far side on a pull-down and a pull-up that are both
#: tied on.  RVT.
DUMMY_NETLIST = """\
* The ASAP7 6T row's dummy cell, as the released cell draws it.
.SUBCKT dummy_6t BLN VDD VSS
MNB FLOAT VSS BLN VSS nmos_rvt nfin=2 l=20n nf=1 m=1
MND QD VDD VSS VSS nmos_rvt nfin=2 l=20n nf=1 m=1
MPD QD VDD VDD VDD pmos_rvt nfin=1 l=20n nf=1 m=1
.ENDS dummy_6t
"""


def end_row_netlist(wordlines: int) -> str:
    """One half's dummy end row, as KLayout extracts it (RVT, fins merged).

    Each ``dummy_vertical_6t122`` puts a two-fin nFET on its wordline with
    both ends on VSS.  The rest of the row's devices have every terminal on a
    supply: ``6 * wordlines + 12`` fins of nFET with all four on VSS, and
    ``2 * wordlines + 3`` fins of pFET gated, sourced and drained by VSS in the
    VDD well.  Measured at 4, 8 and 16 word slots, top and bottom alike.
    """
    lines = [f"* One half's dummy end row of {wordlines} word slots.",
             f".SUBCKT end_row_6t_x{wordlines} {' '.join(f'WL[{k}]' for k in range(wordlines))} VDD VSS"]
    for k in range(wordlines):
        lines.append(f"MW{k} VSS WL[{k}] VSS VSS nmos_rvt nfin=2 l=20n nf=1 m=1")
    lines.append(f"MNT VSS VSS VSS VSS nmos_rvt nfin={6 * wordlines + 12} l=20n nf=1 m=1")
    lines.append(f"MPT VSS VSS VSS VDD pmos_rvt nfin={2 * wordlines + 3} l=20n nf=1 m=1")
    lines += [f".ENDS end_row_6t_x{wordlines}", ""]
    return "\n".join(lines)


def column_netlist(spec: ColumnSpec | None = None) -> str:
    """The column's CDL: the bitcell, the spine, the end rows asked for, and the column of their instances."""
    spec = spec or ColumnSpec()
    io = io_spec(spec.m4_track)
    block = "io6t_spine_block"
    lines = [
        BITCELL_NETLIST,
        CAP_NETLIST,
        DUMMY_NETLIST,
        end_row_netlist(spec.wordlines),
        sideways_block_netlist(io, name=block).replace(".END\n", ""),
    ]
    lines.append(f".SUBCKT {spec.name} {' '.join(column_pins(spec))}")
    for side, suffix in (("l", ""), ("r", "_R")):
        for r in range(MUX):
            for k in range(spec.wordlines):
                lines.append(
                    f"X{side}_{r}_{k} WL{suffix}[{k}] BL{suffix}[{r}] BLN{suffix}[{r}] VDD VSS sram_cell_6t_122"
                )
            lines.append(f"X{side}_cap_{r} BLN{suffix}[{r}] VDD VSS col_cap_6t")
            lines.append(f"X{side}_dummy_{r} BLN{suffix}[{r}] VDD VSS dummy_6t")
        wls = " ".join(f"WL{suffix}[{k}]" for k in range(spec.wordlines))
        for end, wanted in (("bottom", spec.bottom), ("top", spec.top)):
            if wanted:
                lines.append(f"X{side}_end_{end} {wls} VDD VSS end_row_6t_x{spec.wordlines}")
    pins = io_column_pins(io)
    lines.append(f"Xspine {' '.join(pins)} {block}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)
