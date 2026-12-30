"""Parametric ASAP7 6T 1:1:1 high-density (HD) bitcell and array cell family.

Every leaf cell in the 1:1:1 array family is drawn directly on the ASAP7 54 nm
CPP / 27 nm fin / 36 nm M2 grids in ``gdstk`` (um units, 0.25 nm precision):

* ``sram_cell_6t_111``: 108 x 216 nm (0.023328 um^2/bit, 42.87 Mbit/mm^2 raw),
  four separate N/P/P/N 1-fin ACTIVE bands (PU:PD:PG = 1:1:1, 6 SRAM-Vt fins),
  180-degree point-symmetric about (54, 108) nm, BL/BLN horizontal on M2
  (y = 144 / 72 nm) and WL vertical on M3 (x = 54 nm).
* ``sram_cell_6t_111_rep``: replica cell with internal ``QB`` tied to ``VDD``
  through V0/M1 so it deterministically discharges ``BL`` on every read.
* ``dummy_sram_6t_111``: row-end dummy between the last bitcell and tap cell;
  terminates shared ACTIVE cleanly 46 nm before the tap's inverted implants
  with all three 1-fin RVT dummy devices tied off (zero floating nodes).
* ``col_cap_6t_111``: column-end cap abutting bitcell 0 (mirrored in x on even
  rows and in both x and y on odd rows); carries vertical M3 VDD/VSS straps.
* ``tapcell_sram_6t_111``: substrate/N-well tap cell (18 nm wide ACTIVE
  islands >= 486 nm^2 > SRAM.ACTIVE.A.2A), zero transistors, straight-through
  M2 bitlines and vertical M3 supply straps.
* ``filler_edge_6t_111``: 108 x 216 nm two-poly-column edge filler inside
  ``SRAMDRC`` for lithographic fin/gate continuity on the outer array edge.
* End-row cells (``dummy_vertical_6t_111``, ``dummy_corner_6t_111``,
  ``dummy_cap_corner_6t_111``, ``tapcell_dummy_6t_111``): 108 x 216 nm top/
  bottom boundary cells whose ``y = 0`` face mirrors row 0 identically while
  cutting gates cleanly at the outer edge and carrying each ``WL[k]`` M3 stub
  through to the wordline driver strips.

All numeric coordinates inside builders are written in nanometres and converted
to microns at emission time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk

__all__ = [
    "BITCELL",
    "BITCELL_NETLIST",
    "CAP",
    "CAPS",
    "CAP_NETLIST",
    "CELL_AREA_UM2",
    "CELL_HEIGHT_NM",
    "CELL_WIDTH_NM",
    "DUMMY",
    "DUMMY_CAP_CORNER",
    "DUMMY_CORNER",
    "DUMMY_NETLIST",
    "DUMMY_VERTICAL",
    "EDGE_FILLER",
    "M2_Y_NM",
    "REPLICA_CELL",
    "REPLICA_CELL_NETLIST",
    "TAP",
    "TAP_CAP",
    "TAP_DUMMY",
    "CellLibrary",
    "build_cell_library",
]

# ── Grid and footprint constants (nm) ─────────────────────────────────────────
CPP_NM = 54.0
FIN_PITCH_NM = 27.0
FIN_WIDTH_NM = 7.0
CELL_WIDTH_NM = 108.0  # 2 CPP
CELL_HEIGHT_NM = 216.0  # 8 fin pitches = 6 M2 tracks (exact 36 nm pitch)
CELL_AREA_UM2 = (CELL_WIDTH_NM * CELL_HEIGHT_NM) / 1e6  # 0.023328 um^2/bit

#: Exact 36 nm M2 track centrelines in the unmirrored cell frame (nm).
M2_Y_NM: dict[str, float] = {
    "WL_BOT": 0.0,
    "VSS_BOT": 36.0,
    "BLN": 72.0,
    "VDD": 108.0,
    "BL": 144.0,
    "VSS_TOP": 180.0,
    "WL_TOP": 216.0,
}

#: Master cell names.
BITCELL = "sram_cell_6t_111"
REPLICA_CELL = "sram_cell_6t_111_rep"
DUMMY = "dummy_sram_6t_111"
TAP = "tapcell_sram_6t_111"
TAP_CAP = "tapcell_cap_6t_111"
CAP = "col_cap_6t_111"
CAPS = (CAP, CAP)
EDGE_FILLER = "filler_edge_6t_111"
DUMMY_VERTICAL = "dummy_vertical_6t_111"
DUMMY_CORNER = "dummy_corner_6t_111"
DUMMY_CAP_CORNER = "dummy_cap_corner_6t_111"
TAP_DUMMY = "tapcell_dummy_6t_111"

PIN_TEXTTYPE = 251

# Layer numbers from canonical ASAP7 map.
_L = {name: info["layer"] for name, info in LAYERS.items()}


def _nm_rect(
    cell: Any,
    box_nm: tuple[float, float, float, float],
    layer_name: str,
) -> None:
    x0, y0, x1, y1 = box_nm
    rect(cell, (x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0), _L[layer_name])


def _nm_label(
    cell: Any,
    text: str,
    point_nm: tuple[float, float],
    layer_name: str,
) -> None:
    gdstk = require_gdstk()
    cell.add(
        gdstk.Label(
            text,
            (point_nm[0] / 1000.0, point_nm[1] / 1000.0),
            layer=_L[layer_name],
            texttype=PIN_TEXTTYPE,
        )
    )


def _add_fins(cell: Any, x0: float = -27.0, x1: float = 135.0) -> None:
    """Nine horizontal 7 nm fins on the 27 nm lattice (y = 0, 27, ..., 216 nm)."""
    half = FIN_WIDTH_NM / 2.0
    for idx in range(9):
        yc = idx * FIN_PITCH_NM
        _nm_rect(cell, (x0, yc - half, x1, yc + half), "FIN")


def _add_bitcell_core_shapes(cell: Any, *, replica: bool = False) -> None:
    """Populate `sram_cell_6t_111` (or its replica variant) in `cell`."""
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "BOUNDARY")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMDRC")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMVT")

    _add_fins(cell, -27.0, 135.0)

    # N-well and implants: 13.5 nm clearance/enclosure to every ACTIVE band.
    _nm_rect(cell, (-27.0, 54.0, 135.0, 162.0), "NWELL")
    _nm_rect(cell, (-27.0, 54.0, 135.0, 162.0), "PSELECT")
    _nm_rect(cell, (-27.0, 0.0, 135.0, 54.0), "NSELECT")
    _nm_rect(cell, (-27.0, 162.0, 135.0, 216.0), "NSELECT")

    # Four separate N/P/P/N 1-fin ACTIVE bands (fin centres at 27, 81, 135, 189 nm;
    # 10 nm enclosure above and below each 7 nm fin => 27 nm tall bands).
    _nm_rect(cell, (-8.0, 13.5, 116.0, 40.5), "ACTIVE")  # Band 0 (N): PG1 + PD1
    _nm_rect(cell, (46.0, 67.5, 116.0, 94.5), "ACTIVE")  # Band 1 (P): PU1
    _nm_rect(cell, (-8.0, 121.5, 62.0, 148.5), "ACTIVE")  # Band 2 (P): PU2
    _nm_rect(cell, (-8.0, 175.5, 116.0, 202.5), "ACTIVE")  # Band 3 (N): PD2 + PG2

    # Two 20 nm vertical gate columns on the 54 nm lattice (centres x = 27, 81 nm).
    _nm_rect(cell, (17.0, -19.0, 37.0, 223.0), "GATE")
    _nm_rect(cell, (71.0, -7.0, 91.0, 235.0), "GATE")

    # Four 17 nm gate cuts: 180-degree symmetric split into WL (PG1/PG2) and Q/QB gates.
    _nm_rect(cell, (0.0, 44.5, 54.0, 61.5), "GATE_CUT")
    _nm_rect(cell, (0.0, 207.5, 54.0, 224.5), "GATE_CUT")
    _nm_rect(cell, (54.0, -8.5, 108.0, 8.5), "GATE_CUT")
    _nm_rect(cell, (54.0, 154.5, 108.0, 171.5), "GATE_CUT")

    # Gate local interconnect (LIG / CA, h = 16 nm):
    # - WL contacts at y = 0 (G_L) and y = 216 (G_R), 15 x 16 = 240 nm^2 on gate;
    # - Cross-coupled feedback straps from QB -> G_L(upper) and Q -> G_R(lower),
    #   20 x 16 = 320 nm^2 on gate, 12 x 16 = 192 nm^2 on LISD.
    _nm_rect(cell, (22.0, -8.0, 54.0, 8.0), "LIG")
    _nm_rect(cell, (17.0, 66.5, 54.0, 82.5), "LIG")
    _nm_rect(cell, (54.0, 133.5, 91.0, 149.5), "LIG")
    _nm_rect(cell, (54.0, 208.0, 86.0, 224.0), "LIG")

    # SDT trenches (width 24 nm, every overlap with ACTIVE and LISD >= 18.0 nm > 17 nm).
    for box_nm in (
        # x = 0 column: BLN, VDD(PU2), VSS(PD2)
        (-12.0, 14.0, 12.0, 40.5),
        (-12.0, 121.5, 12.0, 146.5),
        (-12.0, 177.5, 12.0, 202.5),
        # x = 54 column: QB (Bands 0 & 1), Q (Bands 2 & 3)
        (42.0, 22.5, 66.0, 40.5),
        (42.0, 67.5, 66.0, 91.0),
        (42.0, 125.0, 66.0, 148.5),
        (42.0, 175.5, 66.0, 193.5),
        # x = 108 column: VSS(PD1), VDD(PU1), BL
        (96.0, 13.5, 120.0, 38.5),
        (96.0, 69.5, 120.0, 94.5),
        (96.0, 175.5, 120.0, 202.0),
    ):
        _nm_rect(cell, box_nm, "SDT")

    # LISD local interconnect (width 24 nm; every vertical tip-to-tip gap >= 28 nm > 27 nm).
    for box_nm in (
        # x = 0 column
        (-12.0, 14.0, 12.0, 40.5),  # BLN (gap across y=0: 28 nm)
        (-12.0, 99.0, 12.0, 146.5),  # VDD (gap to BLN: 58.5 nm, to VSS: 31 nm)
        (-12.0, 177.5, 12.0, 229.0),  # VSS (wraps across y=216)
        # x = 54 column
        (42.0, 22.5, 66.0, 91.0),  # QB (gap to Q: 34 nm, across y=0: 45 nm)
        (42.0, 125.0, 66.0, 193.5),  # Q (gap across y=216: 45 nm)
        # x = 108 column
        (96.0, -13.0, 120.0, 38.5),  # VSS (wraps across y=0)
        (96.0, 69.5, 120.0, 117.0),  # VDD (gap to VSS: 31 nm, to BL: 58.5 nm)
        (96.0, 175.5, 120.0, 202.0),  # BL (gap across y=216: 28 nm)
    ):
        _nm_rect(cell, box_nm, "LISD")

    # V0 vias (18 x 18 nm).
    for box_nm in (
        (-9.0, 20.0, 9.0, 38.0),  # BLN
        (-9.0, 99.0, 9.0, 117.0),  # VDD (PU2)
        (-9.0, 207.0, 9.0, 225.0),  # VSS (PD2, shared on y=216)
        (30.5, -9.0, 48.5, 9.0),  # WL_BOT
        (59.5, 207.0, 77.5, 225.0),  # WL_TOP
        (99.0, -9.0, 117.0, 9.0),  # VSS (PD1, shared on y=0)
        (99.0, 99.0, 117.0, 117.0),  # VDD (PU1)
        (99.0, 178.0, 117.0, 196.0),  # BL
    ):
        _nm_rect(cell, box_nm, "V0")

    # M1 jumpers and VDD bar (18 nm wide).
    for box_nm in (
        (-19.0, 99.0, 127.0, 117.0),  # VDD horizontal bar (centre y = 108 nm)
        (-9.0, 16.0, 9.0, 81.0),  # BLN jumper
        (-9.0, 166.0, 9.0, 230.0),  # VSS_TOP jumper (wraps across y=216)
        (30.5, -19.0, 48.5, 19.0),  # WL_BOT pad
        (59.5, 197.0, 77.5, 235.0),  # WL_TOP pad
        (99.0, -14.0, 117.0, 50.0),  # VSS_BOT jumper (wraps across y=0)
        (99.0, 135.0, 117.0, 200.0),  # BL jumper
    ):
        _nm_rect(cell, box_nm, "M1")

    if replica:
        # Tie internal QB (x=54 LISD y in [22.5, 91.0]) to the VDD M1 bar
        # (y in [99, 117]): Q is held low so the cell always reads 0 onto BL.
        _nm_rect(cell, (45.0, 73.0, 63.0, 91.0), "V0")
        _nm_rect(cell, (45.0, 73.0, 63.0, 117.0), "M1")

    # V1 vias (18 x 18 nm) onto the six exact 36 nm M2 tracks.
    for box_nm in (
        (-9.0, 63.0, 9.0, 81.0),  # BLN -> y=72
        (-9.0, 171.0, 9.0, 189.0),  # VSS_TOP -> y=180
        (30.5, -9.0, 48.5, 9.0),  # WL_BOT -> y=0
        (45.0, 99.0, 63.0, 117.0),  # VDD -> y=108
        (59.5, 207.0, 77.5, 225.0),  # WL_TOP -> y=216
        (99.0, 27.0, 117.0, 45.0),  # VSS_BOT -> y=36
        (99.0, 135.0, 117.0, 153.0),  # BL -> y=144
    ):
        _nm_rect(cell, box_nm, "V1")

    # M2 horizontal tracks (18 nm wide, exact 36 nm pitch, 18 nm space).
    for box_nm in (
        (21.5, -9.0, 72.0, 9.0),  # WL_BOT landing (y=0)
        (-27.0, 27.0, 135.0, 45.0),  # VSS_BOT (y=36)
        (-26.0, 63.0, 136.0, 81.0),  # BLN (y=72)
        (-27.0, 99.0, 135.0, 117.0),  # VDD (y=108)
        (-26.0, 135.0, 136.0, 153.0),  # BL (y=144)
        (-27.0, 171.0, 135.0, 189.0),  # VSS_TOP (y=180)
        (36.0, 207.0, 86.5, 225.0),  # WL_TOP landing (y=216)
    ):
        _nm_rect(cell, box_nm, "M2")

    # V2 vias and M3 vertical wordline (x = 54 nm, 18 nm wide).
    _nm_rect(cell, (45.0, -9.0, 63.0, 9.0), "V2")
    _nm_rect(cell, (45.0, 207.0, 63.0, 225.0), "V2")
    _nm_rect(cell, (45.0, -40.0, 63.0, 256.0), "M3")

    # Pin labels matching the verification/LVS convention.
    _nm_label(cell, "WL", (54.0, 108.0), "M3")
    _nm_label(cell, "BLN", (54.0, 72.0), "M2")
    _nm_label(cell, "BL", (54.0, 144.0), "M2")
    _nm_label(cell, "vdd!", (54.0, 108.0), "M2")
    _nm_label(cell, "vss!", (54.0, 36.0), "M2")
    _nm_label(cell, "vss!", (54.0, 180.0), "M2")


def _build_dummy_or_cap(cell: Any, *, is_cap: bool) -> None:
    """Build either `dummy_sram_6t_111` (right of array) or `col_cap_6t_111` (left of array).

    Both cells share the bitcell's ``x = 0`` face (Band 0 BLN, Band 2 VDD,
    Band 3 VSS) and stop ACTIVE at ``x = 62`` (46 nm clear of ``x = 108``) so
    implants meet the adjacent tap cell or edge filler without overlap. All
    three 1-fin RVT dummy devices have ``Vgs = 0`` and tied drains (zero
    floating nodes, zero DC leakage).
    """
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "BOUNDARY")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMDRC")

    _add_fins(cell, -27.0, 108.0 if is_cap else 135.0)

    # N-well and implants terminate cleanly at x = 108 (no overhang into tap/edge).
    _nm_rect(cell, (-27.0, 54.0, 108.0, 162.0), "NWELL")
    _nm_rect(cell, (0.0, 54.0, 108.0, 162.0), "PSELECT")
    _nm_rect(cell, (0.0, 0.0, 108.0, 54.0), "NSELECT")
    _nm_rect(cell, (0.0, 162.0, 108.0, 216.0), "NSELECT")

    # Left-side ACTIVE bands terminating the abutting bitcell's x = 0 diffusions.
    _nm_rect(cell, (-8.0, 13.5, 62.0, 40.5), "ACTIVE")  # Band 0 (N): BLN | VSS
    _nm_rect(cell, (-8.0, 121.5, 62.0, 148.5), "ACTIVE")  # Band 2 (P): VDD | VDD
    _nm_rect(cell, (-8.0, 175.5, 62.0, 202.5), "ACTIVE")  # Band 3 (N): VSS | VSS

    # Two 20 nm vertical gate columns; G_R is dummy poly over no active.
    _nm_rect(cell, (17.0, -19.0, 37.0, 226.0), "GATE")
    _nm_rect(cell, (71.0, -7.0, 91.0, 235.0), "GATE")

    # Cut G_L into NMOS (bottom + top) and PMOS (middle) segments; cut dummy G_R at y=0.
    _nm_rect(cell, (0.0, 44.5, 54.0, 61.5), "GATE_CUT")
    _nm_rect(cell, (0.0, 154.5, 54.0, 171.5), "GATE_CUT")
    _nm_rect(cell, (54.0, -8.5, 108.0, 8.5), "GATE_CUT")

    # Gate ties: G_L bottom & top -> VSS (via M3 VSS rail at x=54), G_L middle -> VDD.
    _nm_rect(cell, (22.0, -8.0, 54.0, 8.0), "LIG")
    _nm_rect(cell, (17.0, 100.0, 54.0, 116.0), "LIG")
    _nm_rect(cell, (22.0, 208.0, 54.0, 224.0), "LIG")

    # SDT (all overlaps >= 25 nm > 17 nm).
    for box_nm in (
        (-12.0, 14.0, 12.0, 40.5),  # x=0 BLN
        (-12.0, 121.5, 12.0, 146.5),  # x=0 VDD
        (-12.0, 177.5, 12.0, 202.5),  # x=0 VSS
        (42.0, 14.0, 66.0, 40.5),  # x=54 Band 0 -> VSS
        (42.0, 121.5, 66.0, 146.5),  # x=54 Band 2 -> VDD
        (42.0, 177.5, 66.0, 202.0),  # x=54 Band 3 -> VSS
    ):
        _nm_rect(cell, box_nm, "SDT")

    # LISD (all tip-to-tip gaps >= 28 nm > 27 nm).
    for box_nm in (
        (-12.0, 14.0, 12.0, 40.5),  # x=0 BLN
        (-12.0, 99.0, 12.0, 146.5),  # x=0 VDD
        (-12.0, 177.5, 12.0, 229.0),  # x=0 VSS (wraps y=216)
        (42.0, 14.0, 66.0, 40.5),  # x=54 Band 0 VSS
        (42.0, 99.0, 66.0, 146.5),  # x=54 Band 2 VDD (meets G_L middle LIG)
        (42.0, 177.5, 66.0, 202.0),  # x=54 Band 3 VSS
    ):
        _nm_rect(cell, box_nm, "LISD")

    # V0 vias.
    for box_nm in (
        (-9.0, 20.0, 9.0, 38.0),  # x=0 BLN
        (-9.0, 99.0, 9.0, 117.0),  # x=0 VDD
        (-9.0, 207.0, 9.0, 225.0),  # x=0 VSS
        (30.5, -9.0, 48.5, 9.0),  # G_L bot -> VSS
        (30.5, 207.0, 48.5, 225.0),  # G_L top -> VSS
        (45.0, 20.0, 63.0, 38.0),  # x=54 Band 0 -> VSS
        (45.0, 99.0, 63.0, 117.0),  # x=54 Band 2 + G_L mid -> VDD
        (45.0, 180.0, 63.0, 198.0),  # x=54 Band 3 -> VSS
    ):
        _nm_rect(cell, box_nm, "V0")

    # M1 jumpers.
    for box_nm in (
        (-19.0, 99.0, 72.0, 117.0),  # VDD horizontal bar (connects x=0 and x=54)
        (-9.0, 16.0, 9.0, 81.0),  # x=0 BLN jumper
        (-9.0, 166.0, 9.0, 230.0),  # x=0 VSS_TOP jumper
        (30.5, -19.0, 48.5, 19.0),  # G_L bot pad
        (30.5, 197.0, 48.5, 235.0),  # G_L top pad
        (45.0, 20.0, 63.0, 45.0),  # x=54 Band 0 -> VSS_BOT
        (45.0, 171.0, 63.0, 198.0),  # x=54 Band 3 -> VSS_TOP
    ):
        _nm_rect(cell, box_nm, "M1")

    # V1 vias.
    for box_nm in (
        (-9.0, 63.0, 9.0, 81.0),  # x=0 BLN
        (-9.0, 171.0, 9.0, 189.0),  # x=0 VSS_TOP
        (30.5, -9.0, 48.5, 9.0),  # G_L bot -> M2 pad
        (30.5, 207.0, 48.5, 225.0),  # G_L top -> M2 pad
        (45.0, 27.0, 63.0, 45.0),  # x=54 -> VSS_BOT
        (45.0, 99.0, 63.0, 117.0),  # x=54 -> VDD
        (45.0, 171.0, 63.0, 189.0),  # x=54 -> VSS_TOP
    ):
        _nm_rect(cell, box_nm, "V1")

    # M2 rails.
    m2_vss_x1 = 72.0 if is_cap else 108.0
    m2_vdd_x1 = 104.0 if is_cap else 108.0
    _nm_rect(cell, (21.5, -9.0, 72.0, 9.0), "M2")  # G_L bot tie pad -> M3 VSS
    _nm_rect(cell, (21.5, 207.0, 72.0, 225.0), "M2")  # G_L top tie pad -> M3 VSS
    _nm_rect(cell, (-27.0, 27.0, m2_vss_x1, 45.0), "M2")  # VSS_BOT
    _nm_rect(cell, (-27.0, 99.0, m2_vdd_x1, 117.0), "M2")  # VDD
    _nm_rect(cell, (-27.0, 171.0, m2_vss_x1, 189.0), "M2")  # VSS_TOP
    if is_cap:
        # Cap stops BLN on the array-facing stub (no bitline runs into edge filler).
        _nm_rect(cell, (-26.0, 63.0, 20.0, 81.0), "M2")
    else:
        # Row dummy carries BLN and BL straight through to the tap and IO spine.
        _nm_rect(cell, (-26.0, 63.0, 108.0, 81.0), "M2")
        _nm_rect(cell, (-26.0, 135.0, 108.0, 153.0), "M2")

    # Vertical M3 VSS rail at x = 54 ties G_L bot/top and both VSS M2 bars together.
    for box_nm in (
        (45.0, -9.0, 63.0, 9.0),
        (45.0, 27.0, 63.0, 45.0),
        (45.0, 171.0, 63.0, 189.0),
        (45.0, 207.0, 63.0, 225.0),
    ):
        _nm_rect(cell, box_nm, "V2")
    _nm_rect(cell, (45.0, -40.0, 63.0, 256.0), "M3")

    if is_cap:
        # Cap also carries a vertical M3 VDD rail at x = 90 (spacing 18 nm to x = 54 M3).
        _nm_rect(cell, (81.0, 99.0, 99.0, 117.0), "V2")
        _nm_rect(cell, (81.0, -40.0, 99.0, 256.0), "M3")
        _nm_label(cell, "vdd!", (90.0, 108.0), "M3")

    _nm_label(cell, "vss!", (54.0, 108.0), "M3")
    _nm_label(cell, "vdd!", (54.0, 108.0), "M2")
    _nm_label(cell, "vss!", (54.0, 36.0), "M2")
    _nm_label(cell, "vss!", (54.0, 180.0), "M2")
    _nm_label(cell, "BLN", (0.0, 72.0), "M2")
    if not is_cap:
        _nm_label(cell, "BL", (54.0, 144.0), "M2")


def _build_tapcell(cell: Any, *, end_row: bool = False, pass_bl: bool = True) -> None:
    """Build `tapcell_sram_6t_111`, outer cap tap `tapcell_cap_6t_111`, or `tapcell_dummy_6t_111`."""
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "BOUNDARY")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMDRC")

    _add_fins(cell, 0.0, 108.0)

    # Continuous NWELL with inverted tap implants (NSELECT in NWELL, PSELECT outside).
    _nm_rect(cell, (0.0, 54.0, 108.0, 162.0), "NWELL")
    _nm_rect(cell, (0.0, 54.0, 108.0, 162.0), "NSELECT")
    _nm_rect(cell, (0.0, 0.0, 108.0, 54.0), "PSELECT")
    _nm_rect(cell, (0.0, 162.0, 108.0, 216.0), "PSELECT")

    # Two dummy gate columns, zero active overlap.
    _nm_rect(cell, (17.0, -7.0, 37.0, 223.0), "GATE")
    _nm_rect(cell, (71.0, -7.0, 91.0, 223.0), "GATE")
    _nm_rect(cell, (0.0, -8.5, 108.0, 8.5), "GATE_CUT")
    if end_row:
        _nm_rect(cell, (0.0, 207.5, 108.0, 224.5), "GATE_CUT")

    # Three 18 nm wide tap ACTIVE islands (areas: 486, 1458, 486 nm^2 > 432 nm^2).
    _nm_rect(cell, (45.0, 13.5, 63.0, 40.5), "ACTIVE")  # P-tap (substrate VSS)
    _nm_rect(cell, (45.0, 67.5, 63.0, 148.5), "ACTIVE")  # N-tap (NWELL VDD)
    _nm_rect(cell, (45.0, 175.5, 63.0, 202.5), "ACTIVE")  # P-tap (substrate VSS)

    # SDT & LISD (tip-to-tip gaps >= 28 nm > 27 nm).
    for box_nm in (
        (42.0, 14.0, 66.0, 40.5),
        (42.0, 69.5, 66.0, 146.5),
        (42.0, 175.5, 66.0, 202.0),
    ):
        _nm_rect(cell, box_nm, "SDT")
        _nm_rect(cell, box_nm, "LISD")

    # V0, M1, V1 straight up to the horizontal M2 supply rails.
    for v0_box, m1_box, v1_box in (
        ((45.0, 20.0, 63.0, 38.0), (45.0, 20.0, 63.0, 45.0), (45.0, 27.0, 63.0, 45.0)),
        ((45.0, 99.0, 63.0, 117.0), (45.0, 99.0, 63.0, 117.0), (45.0, 99.0, 63.0, 117.0)),
        ((45.0, 178.0, 63.0, 196.0), (45.0, 171.0, 63.0, 196.0), (45.0, 171.0, 63.0, 189.0)),
    ):
        _nm_rect(cell, v0_box, "V0")
        _nm_rect(cell, m1_box, "M1")
        _nm_rect(cell, v1_box, "V1")

    # Horizontal M2 supply rails (outer cap tap bridges rightward into mirrored col_cap).
    m2_vss_x1 = 152.0 if (not end_row and not pass_bl) else 108.0
    m2_vdd_x1 = 124.0 if (not end_row and not pass_bl) else 108.0
    _nm_rect(cell, (0.0, 27.0, m2_vss_x1, 45.0), "M2")  # VSS_BOT
    _nm_rect(cell, (0.0, 99.0, m2_vdd_x1, 117.0), "M2")  # VDD
    _nm_rect(cell, (0.0, 171.0, m2_vss_x1, 189.0), "M2")  # VSS_TOP
    if not end_row and pass_bl:
        _nm_rect(cell, (0.0, 63.0, 108.0, 81.0), "M2")  # BLN pass-through
        _nm_rect(cell, (0.0, 135.0, 108.0, 153.0), "M2")  # BL pass-through

    # Vertical M3 supply straps: VDD at x = 18 nm, VSS at x = 90 nm.
    _nm_rect(cell, (9.0, 99.0, 27.0, 117.0), "V2")
    _nm_rect(cell, (9.0, -40.0, 27.0, 256.0 if not end_row else 216.0), "M3")
    _nm_rect(cell, (81.0, 27.0, 99.0, 45.0), "V2")
    _nm_rect(cell, (81.0, 171.0, 99.0, 189.0), "V2")
    _nm_rect(cell, (81.0, -40.0, 99.0, 256.0 if not end_row else 216.0), "M3")

    _nm_label(cell, "vdd!", (18.0, 108.0), "M3")
    _nm_label(cell, "vss!", (90.0, 108.0), "M3")
    _nm_label(cell, "vdd!", (90.0, 108.0), "M2")
    _nm_label(cell, "vss!", (54.0, 36.0), "M2")
    _nm_label(cell, "vss!", (54.0, 180.0), "M2")
    if not end_row and pass_bl:
        _nm_label(cell, "BLN", (90.0, 72.0), "M2")
        _nm_label(cell, "BL", (90.0, 144.0), "M2")


def _build_edge_filler(cell: Any) -> None:
    """108 x 216 nm two-poly-column edge filler inside `SRAMDRC`."""
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "BOUNDARY")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMDRC")
    _add_fins(cell, 0.0, 108.0)
    _nm_rect(cell, (17.0, -7.0, 37.0, 223.0), "GATE")
    _nm_rect(cell, (71.0, -7.0, 91.0, 223.0), "GATE")


def _build_dummy_vertical(cell: Any, *, is_corner: bool = False) -> None:
    """Cleanly tied `dummy_vertical_6t_111` (or `dummy_corner_6t_111`).

    Drawn with its array-facing edge at ``y = 0`` and outer edge at ``y = 216``.
    Placed mirrored in y at ``y = 0`` for the bottom end row (``y in [-216, 0]``)
    and unmirrored at ``y = mux * 216`` for the top end row.

    Its ``y = 0`` seam matches `sram_cell_6t_111` identically (shared ``WL``
    gate contact on ``G_L`` and shared ``VSS`` contact at ``x = 108``):

    * ``G_L`` bottom (Band 0 N): shared ``WL`` contact at ``y = 0`` (tied to
      ``VSS`` in corner); both sides on ``VSS`` -> 1-fin RVT cap ``VSS WL VSS VSS``.
    * ``G_L`` upper (Band 2 P + Band 3 N) and ``G_R`` (Band 0 N + Band 1 P + Band 3 N):
      tied cleanly to ``VDD`` through a single horizontal ``LIG`` strap on the
      empty centre track ``f4`` (``y = 108 nm``) directly onto the ``x = 54``
      ``VDD`` LISD. Every PMOS has ``S = D = G = VDD`` (off) and every NMOS has
      ``S = D = VSS, G = VDD`` (shorted-terminal cap, zero DC current).
    * A full-width ``GATE_CUT`` at ``y = 216`` cleanly terminates both gates at
      the outer array perimeter.
    """
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "BOUNDARY")
    _nm_rect(cell, (0.0, 0.0, CELL_WIDTH_NM, CELL_HEIGHT_NM), "SRAMDRC")

    _add_fins(cell, -27.0, 108.0 if is_corner else 135.0)

    _nm_rect(cell, (-27.0, 54.0, 108.0 if is_corner else 135.0, 162.0), "NWELL")
    _nm_rect(cell, (0.0 if is_corner else -27.0, 54.0, 108.0 if is_corner else 135.0, 162.0), "PSELECT")
    _nm_rect(cell, (0.0 if is_corner else -27.0, 0.0, 108.0 if is_corner else 135.0, 54.0), "NSELECT")
    _nm_rect(cell, (0.0 if is_corner else -27.0, 162.0, 108.0 if is_corner else 135.0, 216.0), "NSELECT")

    # ACTIVE bands (corner matches dummy's x <= 62 termination before tapcell).
    if is_corner:
        _nm_rect(cell, (-8.0, 13.5, 62.0, 40.5), "ACTIVE")
        _nm_rect(cell, (-8.0, 121.5, 62.0, 148.5), "ACTIVE")
        _nm_rect(cell, (-8.0, 175.5, 62.0, 202.5), "ACTIVE")
    else:
        _nm_rect(cell, (-8.0, 13.5, 116.0, 40.5), "ACTIVE")
        _nm_rect(cell, (46.0, 67.5, 116.0, 94.5), "ACTIVE")
        _nm_rect(cell, (-8.0, 121.5, 62.0, 148.5), "ACTIVE")
        _nm_rect(cell, (-8.0, 175.5, 116.0, 202.5), "ACTIVE")

    # Vertical gates: G_L and G_R terminate cleanly under the y=216 outer cut.
    _nm_rect(cell, (17.0, -19.0, 37.0, 223.0), "GATE")
    _nm_rect(cell, (71.0, -7.0, 91.0, 223.0), "GATE")

    # Gate cuts:
    # - G_L cut at y=53 separates Band 0 (WL) from Band 2+3;
    # - G_R cut at y=0 matches the bitcell's y=0 cut;
    # - Full-width outer cut at y=216 terminates both gates cleanly.
    _nm_rect(cell, (0.0, 44.5, 54.0, 61.5), "GATE_CUT")
    _nm_rect(cell, (54.0, -8.5, 108.0, 8.5), "GATE_CUT")
    _nm_rect(cell, (0.0, 207.5, 108.0, 224.5), "GATE_CUT")

    # LIG gate contacts (all >= 15 x 16 = 240 nm^2 on gate, zero ACTIVE overlap).
    _nm_rect(cell, (22.0, -8.0, 54.0, 8.0), "LIG")  # G_L bot (WL, or VSS in corner)
    _nm_rect(cell, (17.0, 100.0, 54.0 if is_corner else 91.0, 116.0), "LIG")  # G_L(up) [+ G_R] -> VDD

    # SDT & LISD (all tip-to-tip gaps >= 28 nm > 27 nm; all SDT overlaps >= 22.5 nm > 17 nm).
    sdt_boxes = [
        # x = 0 column: Band 0 (VSS), Band 2 (VDD), Band 3 (VSS)
        (-12.0, 14.0, 12.0, 40.5),
        (-12.0, 121.5, 12.0, 146.5),
        (-12.0, 177.5, 12.0, 202.0),
        # x = 54 column: Band 0 (VSS), Band 1+2 (VDD), Band 3 (VSS)
        (42.0, 14.0, 66.0, 40.5),
        (42.0, 121.5, 66.0, 146.5),
        (42.0, 177.5, 66.0, 202.0),
    ]
    if not is_corner:
        sdt_boxes += [
            (42.0, 69.5, 66.0, 94.5),  # x=54 Band 1 (VDD)
            (96.0, 13.5, 120.0, 38.5),  # x=108 Band 0 (VSS, wraps y=0)
            (96.0, 69.5, 120.0, 94.5),  # x=108 Band 1 (VDD)
            (96.0, 177.5, 120.0, 202.0),  # x=108 Band 3 (VSS)
        ]
    for box_nm in sdt_boxes:
        _nm_rect(cell, box_nm, "SDT")

    lisd_boxes = [
        # x = 0 column
        (-12.0, 14.0, 12.0, 40.5),  # Band 0 -> VSS
        (-12.0, 99.0, 12.0, 146.5),  # Band 2 -> VDD
        (-12.0, 177.5, 12.0, 202.0),  # Band 3 -> VSS
        # x = 54 column
        (42.0, 14.0, 66.0, 40.5),  # Band 0 -> VSS
        (42.0, 69.5 if not is_corner else 99.0, 66.0, 146.5),  # Band 1+2 -> VDD (meets LIG!)
        (42.0, 177.5, 66.0, 202.0),  # Band 3 -> VSS
    ]
    if not is_corner:
        lisd_boxes += [
            (96.0, -13.0, 120.0, 38.5),  # x=108 Band 0 -> VSS (matches bitcell y=0!)
            (96.0, 69.5, 120.0, 117.0),  # x=108 Band 1 -> VDD
            (96.0, 177.5, 120.0, 202.0),  # x=108 Band 3 -> VSS
        ]
    for box_nm in lisd_boxes:
        _nm_rect(cell, box_nm, "LISD")

    # V0 vias.
    v0_boxes = [
        (-9.0, 20.0, 9.0, 38.0),  # x=0 Band 0 -> VSS
        (-9.0, 99.0, 9.0, 117.0),  # x=0 Band 2 -> VDD
        (-9.0, 180.0, 9.0, 198.0),  # x=0 Band 3 -> VSS
        (30.5, -9.0, 48.5, 9.0),  # G_L bot (WL or VSS)
        (45.0, 20.0, 63.0, 38.0),  # x=54 Band 0 -> VSS
        (45.0, 99.0, 63.0, 117.0),  # x=54 Band 1+2 -> VDD
        (45.0, 180.0, 63.0, 198.0),  # x=54 Band 3 -> VSS
    ]
    if not is_corner:
        v0_boxes += [
            (99.0, -9.0, 117.0, 9.0),  # x=108 Band 0 -> VSS (shared on y=0)
            (99.0, 99.0, 117.0, 117.0),  # x=108 Band 1 -> VDD
            (99.0, 180.0, 117.0, 198.0),  # x=108 Band 3 -> VSS
        ]
    for box_nm in v0_boxes:
        _nm_rect(cell, box_nm, "V0")

    # M1 jumpers.
    m1_boxes = [
        (-19.0, 99.0, 72.0 if is_corner else 127.0, 117.0),  # VDD horizontal bar
        (-9.0, 20.0, 9.0, 45.0),  # x=0 Band 0 -> VSS_BOT
        (-9.0, 171.0, 9.0, 198.0),  # x=0 Band 3 -> VSS_TOP
        (30.5, -19.0, 48.5, 19.0),  # G_L bot pad
        (45.0, 20.0, 63.0, 45.0),  # x=54 Band 0 -> VSS_BOT
        (45.0, 171.0, 63.0, 198.0),  # x=54 Band 3 -> VSS_TOP
    ]
    if not is_corner:
        m1_boxes += [
            (99.0, -14.0, 117.0, 50.0),  # x=108 Band 0 -> VSS_BOT (wraps y=0)
            (99.0, 171.0, 117.0, 198.0),  # x=108 Band 3 -> VSS_TOP
        ]
    for box_nm in m1_boxes:
        _nm_rect(cell, box_nm, "M1")

    # V1 vias onto M2.
    v1_boxes = [
        (-9.0, 27.0, 9.0, 45.0),  # x=0 -> VSS_BOT
        (-9.0, 171.0, 9.0, 189.0),  # x=0 -> VSS_TOP
        (30.5, -9.0, 48.5, 9.0),  # G_L bot -> M2 pad
        (45.0, 27.0, 63.0, 45.0),  # x=54 -> VSS_BOT
        (45.0, 99.0, 63.0, 117.0),  # x=54 -> VDD
        (45.0, 171.0, 63.0, 189.0),  # x=54 -> VSS_TOP
    ]
    if not is_corner:
        v1_boxes += [
            (99.0, 27.0, 117.0, 45.0),  # x=108 -> VSS_BOT
            (99.0, 171.0, 117.0, 189.0),  # x=108 -> VSS_TOP
        ]
    for box_nm in v1_boxes:
        _nm_rect(cell, box_nm, "V1")

    # Horizontal M2 supply rails (exact 36 nm pitch).
    m2_x1 = 108.0 if is_corner else 135.0
    _nm_rect(cell, (21.5, -9.0, 72.0, 9.0), "M2")  # G_L bot pad (WL or VSS)
    _nm_rect(cell, (-27.0, 27.0, m2_x1, 45.0), "M2")  # VSS_BOT
    _nm_rect(cell, (-27.0, 99.0, m2_x1, 117.0), "M2")  # VDD
    _nm_rect(cell, (-27.0, 171.0, m2_x1, 189.0), "M2")  # VSS_TOP

    # Vertical M3 at x = 54: carries WL[k] through to outer edge (or ties VSS in corner).
    _nm_rect(cell, (45.0, -9.0, 63.0, 9.0), "V2")
    if is_corner:
        _nm_rect(cell, (45.0, 27.0, 63.0, 45.0), "V2")
        _nm_rect(cell, (45.0, 171.0, 63.0, 189.0), "V2")
        _nm_rect(cell, (45.0, -40.0, 63.0, 216.0), "M3")
        _nm_label(cell, "vss!", (54.0, 108.0), "M3")
    else:
        _nm_rect(cell, (45.0, -40.0, 63.0, 216.0), "M3")
        _nm_label(cell, "WL", (54.0, 108.0), "M3")

    _nm_label(cell, "vdd!", (54.0, 108.0), "M2")
    _nm_label(cell, "vss!", (54.0, 36.0), "M2")
    _nm_label(cell, "vss!", (54.0, 180.0), "M2")


def _build_dummy_cap_corner(cell: Any) -> None:
    """End-row corner cell placed over `col_cap_6t_111` (mirrored in x on the left edge)."""
    _build_dummy_vertical(cell, is_corner=True)
    # Also continue the cap's vertical M3 VDD rail at x = 90 nm.
    _nm_rect(cell, (81.0, 99.0, 99.0, 117.0), "V2")
    _nm_rect(cell, (81.0, -40.0, 99.0, 216.0), "M3")
    _nm_label(cell, "vdd!", (90.0, 108.0), "M3")


@dataclass
class CellLibrary:
    """The 6T 1:1:1 HD cell family in one `gdstk` library (um)."""

    library: Any
    cells: dict[str, Any]

    @property
    def bitcell(self) -> Any:
        return self.cells[BITCELL]

    def boundary(self, name: str = BITCELL) -> tuple[float, float, float, float]:
        return edge_boundary(self.cells[name])

    def width(self, name: str = BITCELL) -> float:
        x0, _, x1, _ = self.boundary(name)
        return x1 - x0

    def height(self, name: str = BITCELL) -> float:
        _, y0, _, y1 = self.boundary(name)
        return y1 - y0


def build_cell_library() -> CellLibrary:
    """Generate the complete 6T 1:1:1 HD leaf cell family in a fresh `gdstk` library."""
    gdstk = require_gdstk()
    library = gdstk.Library("sram6t_hd_cells", unit=1e-6, precision=2.5e-10)
    cells: dict[str, Any] = {}

    def _make(name: str, builder: Any) -> None:
        c = library.new_cell(name)
        builder(c)
        cells[name] = c

    _make(BITCELL, lambda c: _add_bitcell_core_shapes(c, replica=False))
    _make(REPLICA_CELL, lambda c: _add_bitcell_core_shapes(c, replica=True))
    _make(DUMMY, lambda c: _build_dummy_or_cap(c, is_cap=False))
    _make(CAP, lambda c: _build_dummy_or_cap(c, is_cap=True))
    _make(TAP, lambda c: _build_tapcell(c, end_row=False))
    _make(TAP_CAP, lambda c: _build_tapcell(c, end_row=False, pass_bl=False))
    _make(EDGE_FILLER, _build_edge_filler)
    _make(DUMMY_VERTICAL, lambda c: _build_dummy_vertical(c, is_corner=False))
    _make(DUMMY_CORNER, lambda c: _build_dummy_vertical(c, is_corner=True))
    _make(DUMMY_CAP_CORNER, _build_dummy_cap_corner)
    _make(TAP_DUMMY, lambda c: _build_tapcell(c, end_row=True))
    return CellLibrary(library, cells)


# ── CDL netlists ──────────────────────────────────────────────────────────────

BITCELL_NETLIST = f"""\
* ASAP7 6T 1:1:1 HD bitcell (108 x 216 nm): 1-fin PU, 1-fin PD, 1-fin PG, SRAM VT.
.SUBCKT {BITCELL} WL BL BLN VDD VSS
M0 Q  QB VSS VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M1 QB Q  VSS VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M2 Q  QB VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M3 QB Q  VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M4 Q  WL BL  VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M5 QB WL BLN VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
.ENDS {BITCELL}
"""

REPLICA_CELL_NETLIST = f"""\
* ASAP7 6T 1:1:1 HD replica bitcell: QB tied to VDD so it always reads 0 onto BL.
.SUBCKT {REPLICA_CELL} WL BL BLN VDD VSS
M0 Q   VDD VSS VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M1 VDD Q   VSS VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M2 Q   VDD VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M3 VDD Q   VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M4 Q   WL  BL  VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
M5 VDD WL  BLN VSS nmos_sram L=2e-08 W=2.7e-08 nfin=1
.ENDS {REPLICA_CELL}
"""

DUMMY_NETLIST = f"""\
* One row's 1:1:1 dummy cell: three cleanly tied-off 1-fin RVT devices (no floating nodes).
.SUBCKT {DUMMY} BLN VDD VSS
MNB VSS VSS BLN VSS nmos_rvt nfin=1 l=20n nf=1 m=1
MPF VDD VDD VDD VDD pmos_rvt nfin=1 l=20n nf=1 m=1
MNF VSS VSS VSS VSS nmos_rvt nfin=1 l=20n nf=1 m=1
.ENDS {DUMMY}
"""

CAP_NETLIST = f"""\
* One row's 1:1:1 column cap: identical device topology to {DUMMY}.
.SUBCKT {CAP} BLN VDD VSS
MNB VSS VSS BLN VSS nmos_rvt nfin=1 l=20n nf=1 m=1
MPF VDD VDD VDD VDD pmos_rvt nfin=1 l=20n nf=1 m=1
MNF VSS VSS VSS VSS nmos_rvt nfin=1 l=20n nf=1 m=1
.ENDS {CAP}
"""
