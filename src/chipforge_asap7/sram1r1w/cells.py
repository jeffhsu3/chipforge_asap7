"""The 1R1W column's 8T bitcell family, drawn natively on the ASAP7 grids.

Every leaf cell a 1R1W array places is drawn here from nanometre coordinates
in ``gdstk`` (um units, 0.25 nm precision), as `chipforge_asap7.sram6t_hd.cells`
draws the 6T HD family.  Nothing is read from a GDS file:

* ``sram_cell_8t``: the true dual-port 8T bitcell, 108 x 594 nm (two gate
  pitches by 22 fin pitches).  Two-fin pull-downs, one-fin pull-ups and
  two-fin access devices on both ports, all SRAM-Vt.
* ``sram_cell_8t_b``: the same cell for a row's mirrored slots.  Its ``WLB``
  landings sit on other M4 tracks, so mirrored neighbours never meet landing
  to landing, and its ``BLBN`` via stack is the neighbour's, on their seam.
* ``sram_cell_8t_b_end``: ``_b`` for an untapped row's last slot, which keeps
  its ``BLBN`` via stack inside.
* ``tapcell_sram_8t``: the well and substrate tap, two slots wide.  It holds
  no device and hands every bitline and supply rail straight through.
* ``dummy_topbot_8t_v1`` and ``_v2``: a row's edge cap, ``_v2`` for the rows
  mirrored in y.  The bitcell's process frame, bitlines and rails, no device.
* ``FILLER_BLANK_8t`` and ``FILLER_cgedge_8t``: the fin and poly tile, and the
  four-row filler of them that stands outside the caps.

The bitcell is the published ASAP7 6T ``sram_cell_6t_122``, at y 0 to 270 nm in
its own frame, with a port-B access device added below it and above it.  Its
devices, by diffusion band (centre y, nm) and gate column, as ``gate: left and
right source/drain``::

     y      band       gate A, x = 27    gate B, x = 81
     337.5  N, 2 fins                    WLB: Q, BLB
     229.5  N, 2 fins  QB: VSS, Q        WLA: Q, BLA
     162    P, 1 fin   QB: VDD, Q
     108    P, 1 fin                     Q: QB, VDD
      40.5  N, 2 fins  WLA: BLAN, QB     Q: QB, VSS
     -67.5  N, 2 fins  WLB: BLBN, QB

Port A's bitlines run on M2 and ``WLA`` on M3; port B's bitlines run on M4 and
``WLB`` on M5, over the 6T core's own metal.  The 1R1W column uses port A only
to write and port B only to read: ``WLA`` is the write wordline and
``BLA``/``BLAN`` the write bitlines, ``WLB``, ``BLB``/``BLBN`` the read ones.

Fins, implants, diffusion and horizontal metal overhang the boundary, as in the
6T cell, so neighbours mirrored about a seam merge across it.  Coordinates in
the builders are nm in the bitcell's own frame, whose boundary runs from
`CELL_BOTTOM_NM` to `CELL_TOP_NM`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import (
    edge_boundary,
    oriented_cell,
    rect,
    require_gdstk,
    topbot_name,
)

__all__ = [
    "BITCELL",
    "BITCELL_MIRRORED",
    "BITCELL_MIRRORED_END",
    "BITCELL_NETLIST",
    "CELL_BOTTOM_NM",
    "CELL_HEIGHT_NM",
    "CELL_TOP_NM",
    "CELL_WIDTH_NM",
    "FILLER",
    "FILLER_BLANK",
    "TAP",
    "CellLibrary",
    "build_cell_library",
    "load_cell_library",
]

# ── Grid and footprint (nm) ──────────────────────────────────────────────────
CPP_NM = 54.0
FIN_PITCH_NM = 27.0
FIN_WIDTH_NM = 7.0
CELL_WIDTH_NM = 2 * CPP_NM
CELL_HEIGHT_NM = 22 * FIN_PITCH_NM
CELL_BOTTOM_NM = -162.0
CELL_TOP_NM = CELL_BOTTOM_NM + CELL_HEIGHT_NM
#: The column-group filler's rows, every other one mirrored in y.
FILLER_ROWS = 4

BITCELL = "sram_cell_8t"
BITCELL_MIRRORED = "sram_cell_8t_b"
BITCELL_MIRRORED_END = "sram_cell_8t_b_end"
TAP = "tapcell_sram_8t"
FILLER_BLANK = "FILLER_BLANK_8t"
FILLER = "FILLER_cgedge_8t"

#: What tells the bitcell masters apart: the M4 tracks (centre y) of the lower
#: and upper ``WLB`` landings, and the x of ``BLBN``'s M2-to-M4 via stack.
_VARIANTS: dict[str, tuple[tuple[float, float], float]] = {
    BITCELL: ((-132.0, 396.0), 18.0),
    BITCELL_MIRRORED: ((12.0, 300.0), -18.0),
    BITCELL_MIRRORED_END: ((12.0, 300.0), 90.0),
}

PIN_TEXTTYPE = 251
_L = {name: info["layer"] for name, info in LAYERS.items()}
#: ASAP7's PSUB layer, for the substrate's body pins; `LAYERS` leaves it out.
_PSUB = 3
#: The bitcell's pins, ``(net, x, y, layer)``.  The first label of each supply
#: is the one an array takes its own from (`array.build_row`).
_LABELS: tuple[tuple[str, float, float, int], ...] = (
    ("vss!", 81.0, 235.0, _L["M2"]),
    ("vss!", 74.0, 36.0, _L["M2"]),
    ("vdd!", 79.5, 139.5, _L["M2"]),
    ("BLA", 130.0, 188.5, _L["M2"]),
    ("BLAN", -18.0, 88.0, _L["M2"]),
    ("WLA", 54.0, -28.0, _L["M3"]),
    ("vdd!", 48.0, 148.0, _L["NWELL"]),
    ("vss!", 48.0, 224.5, _PSUB),
    ("vss!", 48.0, 44.0, _PSUB),
    ("BLBN", -18.0, -36.0, _L["M4"]),
    ("BLB", 130.0, 348.0, _L["M4"]),
    ("WLB", 60.0, -150.0, _L["M5"]),
    ("vss!", 48.0, -67.5, _PSUB),
    ("vss!", 48.0, 337.5, _PSUB),
)
_SUPPLIES = frozenset({"vdd!", "vss!"})
_BITLINES = frozenset({"BLA", "BLAN", "BLB", "BLBN"})
_WORDLINES = frozenset({"WLA", "WLB"})


def _boxes(cell: Any, layer: str, *boxes_nm: tuple[float, float, float, float]) -> None:
    """Draw ``(x0, y0, x1, y1)`` boxes, nm, on the named layer."""
    for x0, y0, x1, y1 in boxes_nm:
        rect(cell, (x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000), _L[layer])


def _polygon(cell: Any, layer: str, points_nm: Sequence[tuple[float, float]]) -> None:
    gdstk = require_gdstk()
    points = [(x / 1000, y / 1000) for x, y in points_nm]
    cell.add(gdstk.Polygon(points, layer=_L[layer]))


def _pins(cell: Any, nets: frozenset[str]) -> None:
    """The bitcell's labels of `nets`, where the bitcell has them."""
    gdstk = require_gdstk()
    for net, x, y, layer in _LABELS:
        if net in nets:
            cell.add(gdstk.Label(net, (x / 1000, y / 1000), layer=layer, texttype=PIN_TEXTTYPE))


def _fins(cell: Any, x0: float, x1: float) -> None:
    """The row's fins from `x0` to `x1`: one centred on each row seam and every 27 nm between."""
    for index in range(round(CELL_HEIGHT_NM / FIN_PITCH_NM) + 1):
        y = CELL_BOTTOM_NM + index * FIN_PITCH_NM
        _boxes(cell, "FIN", (x0, y - FIN_WIDTH_NM / 2, x1, y + FIN_WIDTH_NM / 2))


def _process_frame(cell: Any) -> None:
    """Everything of the bitcell's front end but its diffusion and contacts."""
    for marker in ("BOUNDARY", "SRAMDRC", "SRAMVT"):
        _boxes(cell, marker, (0, CELL_BOTTOM_NM, CELL_WIDTH_NM, CELL_TOP_NM))
    _fins(cell, -27, 135)
    # Gate A passes the lower row seam by 19 nm and the upper by 7, gate B the
    # other way round.
    _boxes(cell, "GATE", (17, -181, 37, 439), (71, -169, 91, 451))
    # Bottom to top, the cuts split gate A into WLB, WLA, QB and a dummy, and
    # gate B into a dummy, Q, WLA and WLB.
    _boxes(
        cell, "GATE_CUT",
        (0, -35.5, 54, -18.5), (0, 71.5, 54, 88.5), (0, 261.5, 54, 278.5),
        (54, -8.5, 108, 8.5), (54, 181.5, 108, 198.5), (54, 288.5, 108, 305.5),
    )  # fmt: skip
    _boxes(cell, "NWELL", (-27, 81, 135, 189))
    _boxes(cell, "PSELECT", (-27, 81, 135, 189))
    _boxes(
        cell, "NSELECT",
        (-27, -108, 135, -27), (-27, 0, 135, 81), (-27, 189, 135, 270), (-27, 297, 135, 378),
    )  # fmt: skip


def _rails(cell: Any, stretch: float = 0.0) -> None:
    """The bitlines and supply rails across the cell, `stretch` nm longer to
    the right.  M4 keeps to its 24 nm half tracks."""
    _boxes(
        cell, "M2",
        (-27, 27, 135 + stretch, 45),  # VSS
        (-26, 74.5, 136 + stretch, 92.5),  # BLAN
        (-27, 126, 135 + stretch, 144),  # VDD
        (-26, 177.5, 136 + stretch, 195.5),  # BLA
        (-27, 225, 135 + stretch, 243),  # VSS
    )  # fmt: skip
    _boxes(
        cell, "M4",
        (-38, -48, 135 + stretch, -24),  # BLBN, 11 nm past a V3 at x = -18 (V3.M4.EN.2)
        (-27, 336, 135 + stretch, 360),  # BLB
    )  # fmt: skip


def _build_bitcell(cell: Any, wlb_tracks: tuple[float, float], blbn_x: float) -> None:
    """One bitcell master (`_VARIANTS`)."""
    lower, upper = wlb_tracks
    _process_frame(cell)
    _rails(cell)

    # Bands, bottom to top: source/drain and gate nets in turn, left to right.
    _boxes(
        cell, "ACTIVE",
        (-8, -94.5, 62, -40.5),  # BLBN | WLB | QB
        (-8, 13.5, 116, 67.5),  # BLAN | WLA | QB | Q | VSS
        (46, 94.5, 116, 121.5),  # QB | Q | VDD
        (-8, 148.5, 62, 175.5),  # VDD | QB | Q
        (-8, 202.5, 116, 256.5),  # VSS | QB | Q | WLA | BLA
        (46, 310.5, 116, 364.5),  # Q | WLB | BLB
    )  # fmt: skip
    # Contact trenches, each a whole number of fin pitches tall (SDT.W.3) and
    # inside its LISD.
    _boxes(
        cell, "SDT",
        (-12, -94.5, 12, -40.5), (-12, 19, 12, 73), (-12, 148.5, 12, 175.5), (-12, 210.5, 12, 264.5),
        (42, -94.5, 66, -40.5), (42, 23.5, 66, 77.5), (42, 91, 66, 118),
        (42, 152, 66, 179), (42, 192.5, 66, 246.5), (42, 310.5, 66, 364.5),
        (96, 5, 120, 59), (96, 94.5, 120, 121.5), (96, 197, 120, 251), (96, 310.5, 120, 364.5),
    )  # fmt: skip
    _boxes(
        cell, "LISD",
        (-12, -94.5, 12, -40.5),  # BLBN
        (-12, 19, 12, 73),  # BLAN
        (-12, 131.5, 12, 175.5),  # VDD
        (-12, 210.5, 12, 283),  # VSS
        (42, -94.5, 66, -40.5),  # QB, port B's drain
        (42, 23.5, 66, 118),  # QB
        (42, 152, 66, 246.5),  # Q
        (42, 310.5, 66, 364.5),  # Q, port B's drain
        (96, -13, 120, 59),  # VSS
        (96, 94.5, 120, 138.5),  # VDD
        (96, 197, 120, 251),  # BLA
        (96, 310.5, 120, 364.5),  # BLB
    )  # fmt: skip
    # Gate contacts.  Both WLA ones stay 16 nm inside the cell: a mirrored
    # neighbour's is then 32 nm away, past the 31 nm two short LIG edges want
    # (LIG.S.4-5).
    _boxes(
        cell, "LIG",
        (17, -140, 54, -124),  # WLB on gate A
        (16, -11.5, 37, 4.5),  # WLA on gate A
        (17, 93.5, 54, 109.5),  # QB to gate A
        (54, 160.5, 91, 176.5),  # Q to gate B
        (71, 265.5, 92, 281.5),  # WLA on gate B
        (54, 388, 86, 404),  # WLB on gate B
    )  # fmt: skip

    _boxes(
        cell, "V0",
        (-9, -88.5, 9, -70.5),  # BLBN
        (-9, 43, 9, 61),  # BLAN
        (-9, 131.5, 9, 149.5),  # VDD
        (-9, 261, 9, 279),  # VSS
        (30.5, -141, 48.5, -123),  # WLB
        (18, -12.5, 36, 5.5),  # WLA
        (45, -76.5, 63, -58.5), (45, 43, 63, 61),  # QB
        (45, 219.5, 63, 237.5), (45, 328.5, 63, 346.5),  # Q
        (72, 264.5, 90, 282.5),  # WLA
        (59.5, 387, 77.5, 405),  # WLB
        (99, -9, 117, 9),  # VSS
        (99, 120.5, 117, 138.5),  # VDD
        (99, 209, 117, 227),  # BLA
        (99, 339, 117, 357),  # BLB
    )  # fmt: skip
    _boxes(
        cell, "M1",
        (-9, -93.5, 9, -43),  # BLBN
        (-9, 34.5, 9, 102.5),  # BLAN
        (-9, 215, 9, 289),  # VSS
        (30.5, -151, 48.5, -113),  # WLB
        (18, -17, 36, 11),  # WLA
        (72, 258.5, 90, 286.5),  # WLA
        (59.5, 377, 77.5, 415),  # WLB
        (99, -19, 117, 55),  # VSS
        (99, 167.5, 117, 235.5),  # BLA
        (99, 334, 117, 362),  # BLB
    )  # fmt: skip
    # VDD: a bar across the cell, stepped from one pull-up's source contact to
    # the other's.
    _polygon(cell, "M1", (
        (127, 138.5), (72.5, 138.5), (72.5, 149.5), (-19, 149.5),
        (-19, 131.5), (35.5, 131.5), (35.5, 120.5), (127, 120.5),
    ))  # fmt: skip
    # QB and Q: port B's drain strapped to the core's storage node.  Each strap
    # jogs away from the WLA contact it passes.
    _polygon(cell, "M1", (
        (45, -81.5), (63, -81.5), (63, -71.5), (72, -71.5), (72, 56), (63, 56),
        (63, 66), (45, 66), (45, 38), (54, 38), (54, -53.5), (45, -53.5),
    ))  # fmt: skip
    _polygon(cell, "M1", (
        (45, 215.5), (63, 215.5), (63, 243.5), (54, 243.5), (54, 323.5), (63, 323.5),
        (63, 351.5), (45, 351.5), (45, 341.5), (36, 341.5), (36, 225.5), (45, 225.5),
    ))  # fmt: skip

    _boxes(
        cell, "V1",
        (-9, -66, 9, -48),  # BLBN
        (-9, 74.5, 9, 92.5),  # BLAN
        (-9, 225, 9, 243),  # VSS
        (30.5, -141, 48.5, -123),  # WLB
        (18, -12, 36, 6),  # WLA
        (45, 126, 63, 144),  # VDD
        (72, 263.5, 90, 281.5),  # WLA
        (59.5, 387, 77.5, 405),  # WLB
        (99, 27, 117, 45),  # VSS
        (99, 177.5, 117, 195.5),  # BLA
        (99, 339, 117, 357),  # BLB
    )  # fmt: skip
    _boxes(
        cell, "M2",
        (min(0, blbn_x) - 14, -66, max(0, blbn_x) + 14, -48),  # BLBN
        (4, -141, 53.5, -123),  # WLB
        (16, -12, 72, 6),  # WLA
        (40, 263.5, 92, 281.5),  # WLA
        (4, 387, 82.5, 405),  # WLB
        (93, 339, 123, 357),  # BLB
    )  # fmt: skip
    _boxes(
        cell, "V2",
        (blbn_x - 9, -66, blbn_x + 9, -48),  # BLBN
        (9, -141, 27, -123), (9, 387, 27, 405),  # WLB
        (45, -12, 63, 6), (45, 263.5, 63, 281.5),  # WLA
        (99, 339, 117, 357),  # BLB
    )  # fmt: skip
    # WLA runs the row's full height on M3.  Each WLB contact crosses on M2 to
    # an M3 bridge at x = 18, which carries it to its landing's M4 track; a V4
    # there meets WLB on M5, the row's full height too.
    _boxes(
        cell, "M3",
        (45, CELL_BOTTOM_NM, 63, CELL_TOP_NM),  # WLA
        (9, min(-132, lower) - 17, 27, max(-132, lower) + 17),  # WLB
        (9, min(396, upper) - 17, 27, max(396, upper) + 17),  # WLB
        (blbn_x - 9, -77, blbn_x + 9, -19),  # BLBN
        (99, 331, 117, 365),  # BLB
    )  # fmt: skip
    _boxes(
        cell, "V3",
        (9, lower - 12, 27, lower + 12), (9, upper - 12, 27, upper + 12),  # WLB
        (blbn_x - 9, -48, blbn_x + 9, -24),  # BLBN
        (99, 336, 117, 360),  # BLB
    )  # fmt: skip
    # 11 nm past the V3 and the V4 (V3.M4.EN.2, V4.M4.EN.1).
    _boxes(cell, "M4", (-2, lower - 12, 83, lower + 12), (-2, upper - 12, 83, upper + 12))
    _boxes(cell, "V4", (48, lower - 12, 72, lower + 12), (48, upper - 12, 72, upper + 12))
    _boxes(cell, "M5", (48, CELL_BOTTOM_NM, 72, CELL_TOP_NM))

    _pins(cell, _SUPPLIES | _BITLINES | _WORDLINES)


def _build_tap(cell: Any) -> None:
    """The well and substrate tap: n+ in the n-well to VDD, p+ to VSS in each
    band the bitcell implants n+.

    A neighbour's implants overhang the seam by 27 nm, so the tap's own start
    that far in; one slot would leave them 54 nm, under the 108 nm minimum
    (PSELECT.W.1), and two leave 162 nm.  The ties stand between the middle
    two gate columns, where no gate crosses them.
    """
    width = 2 * CELL_WIDTH_NM
    for marker in ("BOUNDARY", "SRAMDRC"):
        _boxes(cell, marker, (0, CELL_BOTTOM_NM, width, CELL_TOP_NM))
    _fins(cell, -27, 243)
    _boxes(cell, "GATE", (17, -181, 37, 439), (71, -169, 91, 451), (125, -181, 145, 439), (179, -169, 199, 451))
    _boxes(cell, "GATE_CUT", (0, -170.5, width, -153.5))
    _boxes(cell, "NWELL", (0, 81, width, 189))
    _boxes(cell, "NSELECT", (27, 81, 189, 189))
    _boxes(
        cell, "PSELECT",
        (27, -108, 189, -27), (27, 0, 189, 81), (27, 189, 189, 270), (27, 297, 189, 378),
    )  # fmt: skip
    for y0, y1 in ((-94.5, -40.5), (13.5, 67.5), (94.5, 175.5), (202.5, 256.5), (310.5, 364.5)):
        _boxes(cell, "ACTIVE", (100, y0, 116, y1))
        for layer in ("SDT", "LISD"):
            _boxes(cell, layer, (96, y0, 120, y1))
        middle = (y0 + y1) / 2
        _boxes(cell, "V0", (99, middle - 9, 117, middle + 9))
    # One strap to a run of same-net ties, each on a rail of its net.
    for y0, y1, rail in ((-94.5, 67.5, 36), (94.5, 175.5, 135), (202.5, 364.5, 234)):
        _boxes(cell, "M1", (99, y0, 117, y1))
        _boxes(cell, "V1", (99, rail - 9, 117, rail + 9))
    _rails(cell, stretch=CELL_WIDTH_NM)
    _pins(cell, _SUPPLIES)


def _build_cap(cell: Any) -> None:
    """A row's edge cap: the bitcell with no device, contact or wordline."""
    _process_frame(cell)
    _rails(cell)
    _pins(cell, _SUPPLIES | _BITLINES)


def _build_filler_blank(cell: Any) -> None:
    """Half a slot of fins and gate A, for the array's outer edge."""
    _boxes(cell, "BOUNDARY", (0, CELL_BOTTOM_NM, CPP_NM, CELL_TOP_NM))
    _fins(cell, 0, CPP_NM)
    _boxes(cell, "GATE", (17, -181, 37, 439))


def _build_filler(cell: Any, blank: Any) -> None:
    """The column-group filler, one slot by `FILLER_ROWS` rows of `blank`."""
    gdstk = require_gdstk()
    for row in range(FILLER_ROWS):
        mirror = row % 2 == 1
        y = (row + 1) * CELL_HEIGHT_NM + CELL_BOTTOM_NM if mirror else row * CELL_HEIGHT_NM - CELL_BOTTOM_NM
        for x in (0.0, CPP_NM):
            cell.add(gdstk.Reference(blank, origin=(x / 1000, y / 1000), x_reflection=mirror))
    _boxes(cell, "BOUNDARY", (0, 0, CELL_WIDTH_NM, FILLER_ROWS * CELL_HEIGHT_NM))


@dataclass
class CellLibrary:
    """The 8T family in one gdstk library (um), and the columns built into it."""

    library: Any
    cells: dict[str, Any]

    @property
    def bitcell(self) -> Any:
        return self.cells[BITCELL]

    @property
    def tap(self) -> Any:
        return self.cells[TAP]

    def boundary(self, name: str = BITCELL) -> tuple[float, float, float, float]:
        return edge_boundary(self.cells[name])

    @property
    def width(self) -> float:
        """One wordline slot, um."""
        x0, _, x1, _ = self.boundary()
        return x1 - x0

    @property
    def height(self) -> float:
        """One bitline row, um."""
        _, y0, _, y1 = self.boundary()
        return y1 - y0


def build_cell_library() -> CellLibrary:
    """Draw the 8T leaf cell family into a fresh gdstk library."""
    gdstk = require_gdstk()
    library = gdstk.Library("sram1r1w_cells", unit=1e-6, precision=2.5e-10)
    cells: dict[str, Any] = {}
    for name, (wlb_tracks, blbn_x) in _VARIANTS.items():
        cells[name] = library.new_cell(name)
        _build_bitcell(cells[name], wlb_tracks, blbn_x)
    cells[TAP] = library.new_cell(TAP)
    _build_tap(cells[TAP])
    upright, mirrored = topbot_name(), topbot_name(mirror_y=True)
    cells[upright] = library.new_cell(upright)
    _build_cap(cells[upright])
    cells[mirrored] = oriented_cell(cells[upright], mirrored, mirror_y=True)
    library.add(cells[mirrored])
    cells[FILLER_BLANK] = library.new_cell(FILLER_BLANK)
    _build_filler_blank(cells[FILLER_BLANK])
    cells[FILLER] = library.new_cell(FILLER)
    _build_filler(cells[FILLER], cells[FILLER_BLANK])
    return CellLibrary(library, cells)


#: The old name, from when the family was read from OpenFinRAM's GDS.  chipforge
#: core still imports it.
load_cell_library = build_cell_library


# ── CDL netlist ──────────────────────────────────────────────────────────────
BITCELL_NETLIST = f"""\
* ASAP7 8T dual-port bitcell (108 x 594 nm): port A writes, port B reads.
.SUBCKT {BITCELL} WLA WLB BLA BLAN BLB BLBN VDD VSS
M0 Q  QB VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M1 QB Q  VSS VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M2 Q  QB VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M3 QB Q  VDD VDD pmos_sram L=2e-08 W=2.7e-08 nfin=1
M4 Q  WLA BLA  VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M5 QB WLA BLAN VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M6 Q  WLB BLB  VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
M7 QB WLB BLBN VSS nmos_sram L=2e-08 W=5.4e-08 nfin=2
.ENDS {BITCELL}
"""
