"""The split 6T macro's replica column: the bitline the controller waits on.

A read samples once the replica bitline ``RBLR`` has fallen to half VDD.
``RBLR`` is a real column's bitline (`column.build_column`, one more column in
the centre band), read by `replica_cells` cells that always hold 0, on a
wordline ``RWLR`` loaded as a real one.  So the replica discharges
`replica_cells` times faster than a real bitline, and ``SAE`` fires once a
real one has fallen about ``VDD / (2 * replica_cells)``.

**The replica cell** is the released bitcell with its ``BLN``-side node tied
to VDD: a V0 from that node's LISD up to the cell's VDD M1 bar.  The ``BL``
side's pull-down is then always on, so the cell reads 0 onto ``BL``
whenever its wordline is up.  Extracted, it is the bitcell with ``QB`` on
VDD (`REPLICA_CELL_NETLIST`).

**The replica column** is the split column with:

* row 0 of the left half's first `replica_cells` word slots replica cells;
  that row's ``BL`` is ``RBLR``, tapped up to M3 between the half's tap and
  the spine (a V2 on its strap) and down to the bottom end row;
* ``RWLR`` on those slots, and on as many of the right half's as make its load
  a real wordline's (`replica_slots`); every other slot's wordline on VSS;
* the spine's select of ``RBLR`` held on and the others off, and its
  precharge on the macro's ``PRECHN``, so ``RBLR`` sees what an accessed
  real bitline does: its precharge, mux, sense amplifier and write driver
  (all off but the selects, the sense amplifier's nodes would float);
* the spine's sense amplifier, write driver and output latch tied off:
  ``SAE``, ``WRENA``, ``D`` and ``OEB`` on VSS, ``WRENAN`` and ``OE`` on VDD.

Below its first row, in the bottom end row (which holds no M4), M4 straps
gather each tie: the VSS slots, the selects held off and the spine's own VSS
line; the selects held on and the spine's VDD line; both ``PRECHN`` lines and a V4 to
the band's ``PRECHN`` riser; the ``RWLR`` slots and a V4 to ``RWLR``'s riser;
and ``RBLR``'s jog to its riser.  The spine's local pins are tied on M4
inside the spine, where `stack.py` drops its lines (`jogs.pack_jogs`).

Units are um, nm where named.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.strips import _via_cells
from .array import END_ROW_HEIGHT, END_ROW_MARGIN, half_geometry
from .cells import BITCELL, CellLibrary
from .column import MUX, ColumnSpec, build_column, column_netlist, column_pins, io_spec
from .jogs import Shape, on_tracks, pack_jogs, span
from .supply import column_ties, draw_ties

if TYPE_CHECKING:
    from .periphery import MacroSpec

__all__ = [
    "REPLICA_CELL",
    "REPLICA_CELL_NETLIST",
    "ReplicaColumn",
    "build_replica_column",
    "replica_column_netlist",
    "replica_nets",
    "replica_slots",
    "replica_targets",
]

M1, V0, V2 = LAYERS["M1"]["layer"], LAYERS["V0"]["layer"], LAYERS["V2"]["layer"]
M3, M4, M5 = LAYERS["M3"]["layer"], LAYERS["M4"]["layer"], LAYERS["M5"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
END = round((END_ROW_HEIGHT + END_ROW_MARGIN) * 1000)  # nm
#: The tie, in the bitcell's own frame: a V0 on the BLN-side node's LISD
#: (x 0.042-0.066, y 0.0235-0.118) and M1 up to the VDD bar (y 0.1205-0.1495).
TIE_V0 = (0.045, 0.100, 0.063, 0.118)
TIE_M1 = (0.045, 0.100, 0.063, 0.1495)
REPLICA_CELL = "sram_cell_6t_122_rep"
REPLICA_CELL_NETLIST = f"""\
* The 6T cell with its BLN-side node on VDD: it reads 0 onto BL.
.SUBCKT {REPLICA_CELL} WL BL BLN VDD VSS
M0 Q   VDD VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M1 VDD Q   VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M2 Q   VDD VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M3 VDD Q   VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M4 Q   WL  BL  VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M5 VDD WL  BLN VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
.ENDS {REPLICA_CELL}
"""
#: Where ``RBLR`` leaves row 0's BL strap, um from the column's left edge less
#: the half's width: between the tap's M3 and the spine's first line.
TAP_FROM_SPINE = -0.009
#: The select held on: ``RBLR``'s, as a real column always has one bitline
#: selected (so its sense amplifier and write driver load ``RBLR``).
SELECTED = ("", 0)
#: The bottom end row's M4 tracks, nm in the column frame.
STRAP_YS = [-276, -228, -180, -132, -84, -36]


def replica_slots(spec: MacroSpec) -> tuple[range, range]:
    """``RWLR``'s word slots: the left half's that hold replica cells, and the
    right half's that only load it, so that it carries about as many cells as
    a real wordline (one per row of each of the upper half's columns)."""
    real = MUX * len(spec.halves["U"])
    extra = max(0, min(spec.wordlines, real // MUX - spec.replica_cells))
    return range(spec.replica_cells), range(extra)


def replica_nets(spec: MacroSpec) -> dict[str, str]:
    """The macro's net on each of the replica column's pins (`replica_column_netlist`)."""
    left, right = replica_slots(spec)
    nets = {"RBL": "RBLR", "VDD": "VDD", "VSS": "VSS", "PRECHN": "PRECHN", "PRECHN_R": "PRECHN",
            "SAE": "VSS", "D": "VSS", "WRENA": "VSS", "WRENAN": "VDD", "OE": "VDD", "OEB": "VSS", "Q": "RPQ"}  # fmt: skip
    for k in range(spec.wordlines):
        nets[f"WL[{k}]"] = "RWLR" if k in left else "VSS"
        nets[f"WL_R[{k}]"] = "RWLR" if k in right else "VSS"
    for r in range(MUX):
        for side in ("", "_R"):
            on = (side, r) == SELECTED
            nets[f"YSEL{side}[{r}]"] = "VDD" if on else "VSS"
            nets[f"YSELN{side}[{r}]"] = "VSS" if on else "VDD"
    return nets


#: The band stands the replica column's foot on a multiple of 48 nm: its
#: spine's M4 tracks are 12 nm past a multiple of 48 above it.
TRACK = 12


def _column(spec: MacroSpec, ends: bool = True) -> ColumnSpec:
    """The replica's column (and, without its end rows, its spine's M4 for obstacles)."""
    return ColumnSpec(spec.wordlines, bottom=ends, top=ends, m4_track=TRACK)


def _name(spec: MacroSpec) -> str:
    """The layout's and the netlist's name: its wiring is the macro's own."""
    return f"col6t_replica_x{spec.wordlines}x{MUX}_r{spec.replica_cells}_{spec.words}x{spec.bits}"


def replica_column_netlist(spec: MacroSpec) -> str:
    """The replica column's CDL: the column's, its replica cells swapped in and
    row 0's left BL brought out as ``RBL``."""
    column = _column(spec)
    text = column_netlist(column).replace(".END\n", "")
    name = _name(spec)
    out = [REPLICA_CELL_NETLIST]
    for line in text.splitlines():
        if line.startswith(f".SUBCKT {column.name} "):
            line = f".SUBCKT {name} {' '.join(column_pins(column))} RBL"
        elif line.startswith(f".ENDS {column.name}"):
            line = f".ENDS {name}"
        elif line.startswith("Xl_0_") and int(line.split()[0].rsplit("_", 1)[1]) < spec.replica_cells:
            line = line.rsplit(" ", 1)[0] + f" {REPLICA_CELL}"
        out.append(line.replace("BL[0] ", "RBL ") if line.startswith("X") else line)
    return "\n".join(out) + "\n"


def replica_targets(spec: MacroSpec, cells: CellLibrary) -> dict[str, float]:
    """Where the replica would like each riser: ``RBLR`` by its tap, ``RWLR``
    by its first slot.  ``PRECHN`` lands on the band's own riser."""
    g = half_geometry(cells, spec.wordlines)
    return {"RBLR": g["width"] + TAP_FROM_SPINE, "RWLR": g["array_x"] + 0.054}


@dataclass(frozen=True)
class ReplicaColumn:
    cell: Any
    height: float
    #: The cell's frame: the column's foot sits `end` above its bottom edge.
    end: float


def _tie_cell(library: Any) -> Any:
    gdstk = require_gdstk()
    for cell in library.cells:
        if cell.name == "sram6t_replica_tie":
            return cell
    cell = library.new_cell("sram6t_replica_tie")
    cell.add(gdstk.rectangle(TIE_V0[:2], TIE_V0[2:], layer=V0), gdstk.rectangle(TIE_M1[:2], TIE_M1[2:], layer=M1))
    return cell


def _spine_m4(column: Any) -> list[Shape]:
    out = []
    for p in column.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.layer == M4:
            (x0, y0), (x1, y1) = p.bounding_box()
            out.append(Shape(round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)))
    return out


def build_replica_column(
    cells: CellLibrary, spec: MacroSpec, risers: dict[str, float], supply: dict[str, dict[str, int]] | None = None
) -> ReplicaColumn:
    """The replica column, its foot `END` nm above y = 0, wired to the risers
    (um) the band brings up from below: ``RWLR``, ``RBLR`` and a ``PRECHN``;
    and, given the macro's supply straps (`supply.straps`), tied to them."""
    gdstk = require_gdstk()
    library = cells.library
    name = _name(spec)
    column = build_column(cells, _column(spec))
    g = half_geometry(cells, spec.wordlines)
    io = io_spec(TRACK)
    io_x = round(g["width"] * 1000)
    pins = io.pin_positions
    _, _, width, _ = edge_boundary(column)
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(column, (0, END / 1000)))
    via34, via45 = _via_cells(library)

    def um(v: float) -> float:
        return v / 1000

    def pin_x(pin: str) -> int:
        return io_x + round(pins[pin][1][0])

    # The replica cells: row 0, left half, as `array.build_row` places them.
    tie = _tie_cell(library)
    bx0, by0, bx1, _ = edge_boundary(cells.cells[BITCELL])
    pitch = bx1 - bx0
    for k in range(spec.replica_cells):
        if k % 2:
            ref = gdstk.Reference(tie, (g["array_x"] + (k + 1) * pitch + bx0, um(END) - by0),
                                  rotation=math.pi, x_reflection=True)  # fmt: skip
        else:
            ref = gdstk.Reference(tie, (g["array_x"] + k * pitch - bx0, um(END) - by0))
        cell.add(ref)

    # RBLR: a V2 on row 0's BL strap, M3 down into the end row.
    bl_y = END + round(io.bitline_ys(0)["BL"])
    tap = io_x + round(TAP_FROM_SPINE * 1000)
    rect(cell, (um(tap - 9), um(bl_y - 9), um(tap + 9), um(bl_y + 9)), V2)

    # ── The spine's local pins, tied on M4 inside the spine ──────────────────
    vss, vdd = pin_x("VSS"), pin_x("VDD")
    vss_r, vdd_r = pin_x("VSS.R"), pin_x("VDD.R")
    windows = {"OE": (926, 1077), "OEB": (926, 1077), "SAE": (809, 995),
               "WRENAN": (145, 200), "WRENA": (169, 235), "D": (145, 235)}  # fmt: skip
    ties = [("OEB", vss_r), ("OE", vdd_r), ("SAE", vss), ("WRENAN", vdd), ("WRENA", vss), ("D", vss_r)]
    obstacles = [Shape(s.x0, s.y0 + END, s.x1, s.y1 + END)
                 for s in _spine_m4(build_column(cells, _column(spec, ends=False)))]  # fmt: skip
    supply_ties = column_ties(io_x, supply, END, TRACK, obstacles) if supply else []
    draw_ties(cell, library, supply_ties)
    obstacles += [t.shape for t in supply_ties]
    wanted = []
    for pin, line in ties:
        # The band puts the column's foot on a multiple of 48: its M4 tracks.
        wanted.append((pin, span(pin_x(pin), line), [END + c for c in on_tracks(0, *windows[pin])]))
    placed = pack_jogs(wanted, obstacles)
    for pin, line in ties:
        jog = placed[pin]
        rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
        cell.add(gdstk.Reference(via34, (um(pin_x(pin)), um(jog.y))), gdstk.Reference(via34, (um(line), um(jog.y))))

    # ── The bottom end row's straps ──────────────────────────────────────────
    left, right = replica_slots(spec)
    slot_x = {("L", k): round((g["array_x"] + 0.054 + 0.108 * k) * 1000) for k in range(spec.wordlines)}
    slot_x |= {("R", k): round((width - g["array_x"] - 0.054 - 0.108 * k) * 1000) for k in range(spec.wordlines)}
    rwlr = [x for (side, k), x in slot_x.items() if (k in left if side == "L" else k in right)]
    off = [x for x in slot_x.values() if x not in rwlr]
    sel = [(s, r) for s in ("", "_R") for r in range(MUX)]
    ysel = [pin_x(f"YSEL{s}[{r}]") for s, r in sel if (s, r) != SELECTED]
    yseln = [pin_x(f"YSELN{s}[{r}]") for s, r in sel if (s, r) != SELECTED]
    on = [pin_x(f"YSEL{SELECTED[0]}[{SELECTED[1]}]")]
    on_n = [pin_x(f"YSELN{SELECTED[0]}[{SELECTED[1]}]")]
    prechn = [pin_x("PRECHN"), pin_x("PRECHN_R")]
    x5 = {net: round(x * 1000) for net, x in risers.items()}
    straps = [  # (key, M3 lines to tie by V3, M5 risers to land on by V4)
        ("RWLR", rwlr, [x5["RWLR"]]),
        ("VSS", [*off, *ysel, *on_n, vss], []),
        ("VDD", [*yseln, *on, vdd], []),
        ("PRECHN", prechn, [x5["PRECHN"]]),
        ("RBLR", [tap], [x5["RBLR"]]),
    ]
    tracks = [END + y for y in STRAP_YS]
    placed = pack_jogs([(key, span(*m3, *m5), tracks) for key, m3, m5 in straps])
    spine_lines = {*ysel, *yseln, *on, *on_n, *prechn, vss, vdd}
    for key, m3, m5 in straps:
        jog = placed[key]
        rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
        for x in m3:
            cell.add(gdstk.Reference(via34, (um(x), um(jog.y))))
            if x in spine_lines:  # the spine's line starts 13 nm up the column: run it down to the strap
                rect(cell, (um(x - 9), um(jog.y - 17), um(x + 9), um(END + 30)), M3)
            elif x == tap:
                rect(cell, (um(x - 9), um(jog.y - 17), um(x + 9), um(bl_y + 17)), M3)
        for x in m5:
            cell.add(gdstk.Reference(via45, (um(x), um(jog.y))))
            rect(cell, (um(x - 12), 0, um(x + 12), um(jog.y + 36)), M5)
    for text, x in (("VDD", vdd), ("VDD", vdd_r), ("VSS", vss), ("VSS", vss_r)):
        cell.add(gdstk.Label(text, (um(x), um(END + 540)), layer=M3, texttype=PIN_TEXTTYPE))
    height = 2 * END + MUX * 270
    rect(cell, (0, 0, width, um(height)), BOUNDARY)
    return ReplicaColumn(cell, um(height), um(END))
