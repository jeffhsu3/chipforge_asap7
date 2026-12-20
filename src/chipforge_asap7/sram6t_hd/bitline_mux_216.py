"""A bitline precharge + column-mux leaf one ASAP7 6T 1:1:1 HD row (216 nm) tall.

Matches :mod:`chipforge_asap7.sram6t_hd` (``sram_cell_6t_111``, 108 x 216 nm,
``BLN`` at 72 nm and ``BL`` at 144 nm on M2) with zero vertical bitline jog
and zero ``grid_offset`` fin shift (every fin sits on ASAP7's canonical
``13.5 + 27*k`` nm standard-cell grid, eliminating ``FIN.S.1``):

* Two 2-fin ACTIVE strips per leaf: lower ``y in [27, 81]`` (``BLN``/``SAN``
  on even leaves) and upper ``y in [135, 189]`` (``BL``/``SA``), separated by
  a 54 nm gate-contact channel (``y in [81, 135]``, seam at ``108 nm``).
* pFETs (precharge + TG pFET) stand left of nFETs (TG nFET), same six-device
  topology as :class:`chipforge_asap7.devices.bitline_mux_270.SidewaysMuxSpec`
  with 2-fin RVT devices sized for the 1-fin 1:1:1 HD bitcell::

        x:  0        54   81  108  135  162      216     270  297  324
            |  pFETs (NWELL, PSELECT)               | nFETs (NSELECT)  |
    BL  ->  | VDD  PRECHN  BL  YSELN  SA            | SA  YSEL  BL     |  upper strip [135, 189]
    BLN ->  | VDD  PRECHN  BLN YSELN  SAN           | SAN YSEL  BLN    |  lower strip [27, 81]

* All five interior M2 tracks sit on the exact 36 nm M2 pitch (``36, 72, 108,
  144, 180 nm``) and all eleven 4:1 M3 tracks sit on the exact 36 nm M3 pitch
  within a 486 nm (9 CPP) leaf width — 20% shorter than the 270 nm leaf in
  the same width.
* Odd leaves are ``swapped=True`` so their bitlines and rails match the
  y-mirrored odd rows of ``sram6t_hd.array`` while keeping every fin on the
  shared ``13.5 + 27*k`` nm grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from ..devices.bitline_mux import BITLINE_MUX_PINS, SENSE_END_CLEARANCE
from ..devices.row import RowBand, RowStack
from ..devices.rowcell import HALF, label, square
from ..layout.grid import GATE_PITCH
from ..layout.layers import box, require_gdspy

__all__ = [
    "M2_Y_216",
    "NWELL_TAP_WIDTH",
    "ROW_216",
    "SidewaysMux216Spec",
    "build_mux_nwell_tap_216",
    "build_sideways_mux_216",
    "build_sideways_mux_216_group",
    "sideways_mux_216_group_pins",
]

ROW_216 = 216
NWELL_TAP_WIDTH = 2 * GATE_PITCH  # 108 nm (2 CPP) N-well tap column abutting mux NWELL
P_REGION = 216  # pFET NWELL/PSELECT, x in [0, 216]
N_REGION_END = 378  # nFET NSELECT, x in [216, 378]
#: Two 2-fin ACTIVE strips: lower (BLN/SAN) and upper (BL/SA).
STRIPS = ((27, 81), (135, 189))
P_ACTIVE, N_ACTIVE = (46, 170), (262, 332)
#: Source/drain columns on 54 nm CPP.
SD = {"P_VDD": 54, "P_BL": 108, "P_SA": 162, "N_SA": 270, "N_BL": 324}
#: Active gates; all other CPP gates are dummies.
GATES = {"PRECHN": 81, "YSELN": 135, "YSEL": 297}
GATE_CONTACT_Y = (97, 119)  # LIG in the 54 nm channel between strips (centre 108)
#: Exact 36 nm M2 tracks inside the 216 nm leaf.
M2_Y_216: dict[str, int] = {
    "SAN": 36,
    "BLN": 72,
    "PRECHN": 108,
    "YSELN": 108,
    "BL": 144,
    "YSEL": 144,
    "SA": 180,
}
TRACK_PITCH = 36
PRECHN_TRACK = 51
FIRST_SELECT_TRACK = 153  # leaves 55 nm M2 gap past PRECHN and 14 nm X (>22 nm diag) past BLN/BL
FIRST_YSEL_TRACK = 315  # 261 + 54; leaves 20 nm X (26.9 nm diag > 20 nm M2.S.6) past YSELN M2 end (278)
PRECHN_V1_X = 67  # corner-to-corner 29.2 nm > 27 nm (V1.S.4) from BLN/BL V1 at (108, 72/144)
YSELN_V1_X = 176
YSEL_V1_X = 378  # M1 [369, 387] leaves 31 nm (M1.S.4) past BL M1 end at 338
SENSE_V1_X = 190  # >= 35 nm X (>27 nm V1.S.4) from rail V1s at 135 and 243
SD_HALF = 12
RAIL_V1_FIRST = 27
M2_PAST_V2 = 17
M1_CAP = 5  # V0/V1 minimum M1 enclosure on opposite sides


@dataclass(frozen=True)
class SidewaysMux216Spec:
    """One 216 nm leaf: 2-fin precharge and transmission-gate column select.

    Args:
        selects: mux ratio (number of leaves stacked per column, default 4).
        select: this leaf's index in ``0..selects-1``.
        fins: fins per device strip (fixed at 2 for the 216 nm row).
        vt: threshold flavor (default ``"rvt"``).
        bitline_entry: ``(y_BL, y_BLN)`` of an unmirrored array row's M2
            bitlines from the row's bottom (``sram_cell_6t_111``: ``(144, 72)``).
        grid_offset: vertical offset onto the fin grid (``0.0`` keeps every
            fin on ASAP7's canonical ``13.5 + 27*k`` nm grid).
        swapped: serve a y-mirrored odd array row (``BL``/``SA`` on lower
            strip, ``BLN``/``SAN`` on upper, ``VDD`` on bottom rail, ``VSS`` on
            top).
    """

    selects: int = 4
    select: int = 0
    fins: int = 2
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    bitline_entry: tuple[float, float] = (144.0, 72.0)
    grid_offset: float = 0.0
    swapped: bool = False
    _stack: RowStack = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bitline_entry", tuple(self.bitline_entry))
        if self.selects < 1:
            raise ValueError("a mux selects at least one leaf")
        if not 0 <= self.select < self.selects:
            raise ValueError(f"select {self.select} is not one of {self.selects}")
        if self.fins != 2:
            raise ValueError("the 216 nm leaf's strips are two fins; use fins=2")
        local = tuple(round(y - self.grid_offset, 3) for y in self.bitline_entry)
        if local != (M2_Y_216["BL"], M2_Y_216["BLN"]):
            raise ValueError(
                f"bitlines entering at {self.bitline_entry} (grid offset {self.grid_offset}) "
                f"land at {local}; the 216 nm leaf's BL/BLN bars are at "
                f"{(M2_Y_216['BL'], M2_Y_216['BLN'])}"
            )
        object.__setattr__(
            self,
            "_stack",
            RowStack(rows=((2, 2),), vt=self.vt, band_height=135),
        )

    @property
    def height(self) -> int:
        return ROW_216

    @property
    def track_x(self) -> dict[str, int]:
        """Each M3 track centre: PRECHN, YSELN[0..N-1], YSEL[0..N-1], SAN, SA."""
        tracks = {"PRECHN": PRECHN_TRACK}
        x = FIRST_SELECT_TRACK
        for j in range(self.selects):
            tracks[f"YSELN[{j}]"] = x
            x += TRACK_PITCH
        x = max(x, FIRST_YSEL_TRACK)
        for j in range(self.selects):
            tracks[f"YSEL[{j}]"] = x
            x += TRACK_PITCH
        tracks["SAN"], tracks["SA"] = x, x + TRACK_PITCH
        return tracks

    @property
    def width(self) -> int:
        """Whole 54 nm gate pitches covering devices, YSEL pad, and all M3 tracks."""
        max_x = max(max(self.track_x.values()) + M2_PAST_V2, YSEL_V1_X + 20, N_REGION_END)
        return GATE_PITCH * math.ceil(max_x / GATE_PITCH)

    @property
    def bands(self) -> tuple[RowBand, RowBand]:
        n_band, p_band = self._stack.bands()
        return n_band, p_band

    @property
    def cell_name(self) -> str:
        vt = "" if self.vt == "rvt" else f"_{self.vt}"
        return f"bitline_mux216_s{self.select}of{self.selects}{vt}{'_sw' if self.swapped else ''}"

    @property
    def group_cell_name(self) -> str:
        vt = "" if self.vt == "rvt" else f"_{self.vt}"
        return f"bitline_mux216_x{self.selects}{vt}"

    def for_select(self, index: int, swapped: bool | None = None) -> SidewaysMux216Spec:
        swapped = self.swapped if swapped is None else swapped
        return SidewaysMux216Spec(
            selects=self.selects,
            select=index,
            fins=self.fins,
            vt=self.vt,
            bitline_entry=self.bitline_entry,
            grid_offset=self.grid_offset,
            swapped=swapped,
        )

    @property
    def group_nets(self) -> tuple[str, ...]:
        return ()

    @property
    def leaf_nets(self) -> tuple[str, ...]:
        return ("BL", "BLN", "YSEL", "YSELN")

    @property
    def pins(self) -> tuple[str, ...]:
        return BITLINE_MUX_PINS

    def leaf_devices(
        self, index: int
    ) -> tuple[tuple[str, str, str, str, str, int], ...]:
        return self.for_select(index).devices

    @property
    def strip_nets(self) -> tuple[tuple[str, str], tuple[str, str]]:
        low, high = ("BLN", "SAN"), ("BL", "SA")
        return (high, low) if self.swapped else (low, high)

    @property
    def rails(self) -> tuple[tuple[int, str], tuple[int, str]]:
        return (
            ((0, "VDD"), (ROW_216, "VSS"))
            if self.swapped
            else ((0, "VSS"), (ROW_216, "VDD"))
        )

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        tx = self.track_x
        (bl_low, sa_low), (bl_high, sa_high) = self.strip_nets
        pins: dict[str, tuple[str, tuple[float, float]]] = {
            bl_low: ("M2", (HALF, M2_Y_216["BLN"])),
            bl_high: ("M2", (HALF, M2_Y_216["BL"])),
            sa_low: ("M3", (tx[sa_low], M2_Y_216["SAN"])),
            sa_high: ("M3", (tx[sa_high], M2_Y_216["SA"])),
            "PRECHN": ("M3", (tx["PRECHN"], M2_Y_216["PRECHN"])),
            "YSELN": ("M3", (tx[f"YSELN[{self.select}]"], M2_Y_216["YSELN"])),
            "YSEL": ("M3", (tx[f"YSEL[{self.select}]"], M2_Y_216["YSEL"])),
        }
        for y, net in self.rails:
            pins[net] = ("M1", (self.width / 2, y))
        return pins

    def group_pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        """Pins of the stacked group: leaf ``i`` at ``y = i * 216``, odd leaves swapped."""
        pins: dict[str, tuple[str, tuple[float, float]]] = {}
        tx = self.track_x
        for i in range(self.selects):
            leaf = self.for_select(i, swapped=bool(i % 2))
            for net in ("BL", "BLN"):
                metal, (x, y) = leaf.pin_positions[net]
                pins[f"{net}[{i}]"] = (metal, (x, i * ROW_216 + y))
            pins[f"YSEL[{i}]"] = ("M3", (tx[f"YSEL[{i}]"], i * ROW_216 + M2_Y_216["YSEL"]))
            pins[f"YSELN[{i}]"] = ("M3", (tx[f"YSELN[{i}]"], i * ROW_216 + M2_Y_216["YSELN"]))
        pins["SA"] = ("M3", (tx["SA"], M2_Y_216["SA"]))
        pins["SAN"] = ("M3", (tx["SAN"], M2_Y_216["SAN"]))
        pins["PRECHN"] = ("M3", (tx["PRECHN"], M2_Y_216["PRECHN"]))
        for k in range(self.selects + 1):
            net = "VDD" if k % 2 else "VSS"
            pins[f"{net}.{k}" if k > 1 else net] = ("M1", (self.width / 2, k * ROW_216))
        return pins

    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """Six 2-fin devices: two precharge pFETs and two transmission gates."""
        f = self.fins
        return (
            ("MNT", "BL", "YSEL", "SA", "n", f),
            ("MNC", "BLN", "YSEL", "SAN", "n", f),
            ("MPT", "SA", "YSELN", "BL", "p", f),
            ("MPC", "SAN", "YSELN", "BLN", "p", f),
            ("MPPT", "BL", "PRECHN", "VDD", "p", f),
            ("MPPC", "BLN", "PRECHN", "VDD", "p", f),
        )

    def netlist(self, name: str | None = None) -> str:
        """BSIM-CMG subcircuit sized by ``nfin``."""
        title = name or self.cell_name
        n_band, p_band = self.bands
        lines = [
            "* ASAP7 216 nm bitline leaf: 2-fin precharge and transmission-gate column select",
            f".SUBCKT {title} {' '.join(self.pins)}",
        ]
        for device, drain, gate, source, flavor, fins in self.devices:
            band = n_band if flavor == "n" else p_band
            bulk = "VSS" if flavor == "n" else "VDD"
            lines.append(
                f"{device} {drain} {gate} {source} {bulk} {band.spec.model} "
                f"nfin={fins} l={band.spec.gate_length}n nf=1 m=1"
            )
        lines += [f".ENDS {title}", ".END", ""]
        return "\n".join(lines)


def _new_cell(name: str, lib: Any) -> Any:
    if lib is not None:
        return lib.new_cell(name)
    return require_gdspy().Cell(name, exclude_from_current=True)


def _draw_leaf(cell: Any, spec: SidewaysMux216Spec, *, sense_tracks: bool) -> None:
    w, tx = spec.width, spec.track_x
    seam = ROW_216 // 2  # 108 nm

    # Implants and well: pFETs left, nFETs right, each full row height.
    box(cell, "NWELL", 0, 0, P_REGION, ROW_216)
    box(cell, "PSELECT", 0, 0, P_REGION, ROW_216)
    box(cell, "NSELECT", P_REGION, 0, N_REGION_END, ROW_216)

    # Fin and gate grids: 8 fins on canonical 13.5 + 27*k nm grid; gates cut at rails.
    for k in range(8):
        box(cell, "FIN", 0, 10 + 27 * k, w, 17 + 27 * k)
    for x in range(GATE_PITCH // 2, w, GATE_PITCH):
        box(cell, "GATE", x - 10, -5, x + 10, ROW_216 + 5)
    box(cell, "GATE_CUT", 0, -22, w, 22)
    box(cell, "GATE_CUT", 0, ROW_216 - 22, w, ROW_216 + 22)

    # Diffusion: two 2-fin strips per side; SDT + LISD on every active S/D column.
    for lo, hi in STRIPS:
        box(cell, "ACTIVE", P_ACTIVE[0], lo, P_ACTIVE[1], hi)
        box(cell, "ACTIVE", N_ACTIVE[0], lo, N_ACTIVE[1], hi)
        for x in SD.values():
            box(cell, "SDT", x - SD_HALF, lo, x + SD_HALF, hi)
            box(cell, "LISD", x - SD_HALF, lo, x + SD_HALF, hi)

    # Precharge source LISD tie to the leaf's VDD rail (top on even, bottom on odd).
    if spec.swapped:
        box(cell, "LISD", SD["P_VDD"] - SD_HALF, 0, SD["P_VDD"] + SD_HALF, STRIPS[0][0])
    else:
        box(cell, "LISD", SD["P_VDD"] - SD_HALF, STRIPS[1][1], SD["P_VDD"] + SD_HALF, ROW_216)

    # Rails: LIG, M1, and M2 edge-to-edge on both edges; V0 every CPP, V1 every 2 CPP.
    box(cell, "LIG", 0, -8, w, 8)
    box(cell, "LIG", 0, ROW_216 - 8, w, ROW_216 + 8)
    for y in (0, ROW_216):
        box(cell, "M1", 0, y - HALF, w, y + HALF)
        box(cell, "M2", 0, y - HALF, w, y + HALF)
        for x in range(SD["P_VDD"], w - HALF, GATE_PITCH):
            square(cell, "V0", x, y)
        for x in range(RAIL_V1_FIRST, w - HALF, 2 * GATE_PITCH):
            square(cell, "V1", x, y)

    # VDD jumper on M1 linking lower and upper precharge sources at x = 18 ([9, 27]).
    # V0 sits centred on P_VDD LISD (x = 54) for exact 3 nm V0.LISD.EN.2 on both sides.
    square(cell, "V0", SD["P_VDD"], 36)
    square(cell, "V0", SD["P_VDD"], 180)
    box(cell, "M1", 9, 27, 27, 189)
    box(cell, "M1", 9, 27, SD["P_VDD"] + HALF + M1_CAP, 45)
    box(cell, "M1", 9, 171, SD["P_VDD"] + HALF + M1_CAP, 189)

    # Gate contacts in the 54 nm middle channel (y in [97, 119], centre 108).
    box(cell, "LIG", 54, GATE_CONTACT_Y[0], 92, GATE_CONTACT_Y[1])  # PRECHN
    box(cell, "LIG", 124, GATE_CONTACT_Y[0], 161, GATE_CONTACT_Y[1])  # YSELN
    box(cell, "LIG", 285, GATE_CONTACT_Y[0], 324, GATE_CONTACT_Y[1])  # YSEL

    # PRECHN: stacked V0/V1 at (67, 108), M1 [53, 81], M2 on track y = 108 to x = 51.
    square(cell, "V0", PRECHN_V1_X, seam)
    box(
        cell,
        "M1",
        PRECHN_V1_X - HALF - M1_CAP,
        seam - HALF,
        PRECHN_V1_X + HALF + M1_CAP,
        seam + HALF,
    )
    square(cell, "V1", PRECHN_V1_X, M2_Y_216["PRECHN"])
    box(
        cell,
        "M2",
        PRECHN_TRACK - M2_PAST_V2,
        M2_Y_216["PRECHN"] - HALF,
        PRECHN_V1_X + HALF + M1_CAP,
        M2_Y_216["PRECHN"] + HALF,
    )
    square(cell, "V2", PRECHN_TRACK, M2_Y_216["PRECHN"])

    # YSELN: V0 at (145, 108), V1 at (176, 108), M2 on track y = 108 across all YSELN tracks.
    square(cell, "V0", 145, seam)
    box(cell, "M1", 145 - HALF - M1_CAP, seam - HALF, YSELN_V1_X + HALF + M1_CAP, seam + HALF)
    square(cell, "V1", YSELN_V1_X, M2_Y_216["YSELN"])
    yseln_xs = [tx[f"YSELN[{j}]"] for j in range(spec.selects)]
    box(
        cell,
        "M2",
        min(*yseln_xs, YSELN_V1_X) - M2_PAST_V2,
        M2_Y_216["YSELN"] - HALF,
        max(*yseln_xs, YSELN_V1_X) + M2_PAST_V2,
        M2_Y_216["YSELN"] + HALF,
    )
    square(cell, "V2", tx[f"YSELN[{spec.select}]"], M2_Y_216["YSELN"])

    # YSEL: V0 at (314, 108), M1 east past N_BL to x = 378, up 36 nm to y = 144 (V1 at (378, 144)).
    square(cell, "V0", 314, seam)
    box(cell, "M1", 314 - HALF - M1_CAP, seam - HALF, YSEL_V1_X + HALF, seam + HALF)
    box(cell, "M1", YSEL_V1_X - HALF, seam - HALF, YSEL_V1_X + HALF, M2_Y_216["YSEL"] + HALF + M1_CAP)
    square(cell, "V1", YSEL_V1_X, M2_Y_216["YSEL"])
    ysel_xs = [tx[f"YSEL[{j}]"] for j in range(spec.selects)]
    box(
        cell,
        "M2",
        min(*ysel_xs, YSEL_V1_X) - M2_PAST_V2,
        M2_Y_216["YSEL"] - HALF,
        max(*ysel_xs, YSEL_V1_X) + M2_PAST_V2,
        M2_Y_216["YSEL"] + HALF,
    )
    square(cell, "V2", tx[f"YSEL[{spec.select}]"], M2_Y_216["YSEL"])

    # Bitlines: straight horizontal M1 bar along inner strip edge (y = 72 for lower strip,
    # y = 144 for upper), joining P_BL (108, stacked V0/V1) to N_BL (324, V0).
    for net, y in (("BLN", M2_Y_216["BLN"]), ("BL", M2_Y_216["BL"])):
        square(cell, "V0", SD["P_BL"], y)
        square(cell, "V0", SD["N_BL"], y)
        box(cell, "M1", SD["P_BL"] - HALF - M1_CAP, y - HALF, SD["N_BL"] + HALF + M1_CAP, y + HALF)
        square(cell, "V1", SD["P_BL"], y)
        box(cell, "M2", 0, y - HALF, SD["P_BL"] + HALF + M1_CAP, y + HALF)

    # Sense lines: straight horizontal M1 bar along outer strip edge (y = 36 for lower strip,
    # y = 180 for upper), joining P_SA (162) to N_SA (270), exiting via V1 at x = 190 to M3.
    (_, sa_low), (_, sa_high) = spec.strip_nets
    for net, y in ((sa_low, M2_Y_216["SAN"]), (sa_high, M2_Y_216["SA"])):
        square(cell, "V0", SD["P_SA"], y)
        square(cell, "V0", SD["N_SA"], y)
        box(cell, "M1", SD["P_SA"] - HALF - M1_CAP, y - HALF, SD["N_SA"] + HALF + M1_CAP, y + HALF)
        square(cell, "V1", SENSE_V1_X, y)
        box(
            cell,
            "M2",
            min(SENSE_V1_X, tx[net]) - HALF - M1_CAP,
            y - HALF,
            max(SENSE_V1_X, tx[net]) + M2_PAST_V2,
            y + HALF,
        )
        square(cell, "V2", tx[net], y)

    # M3 tracks: PRECHN and select lines run full leaf height; SA/SAN only when standalone.
    for net, x in tx.items():
        if net in ("SA", "SAN") and not sense_tracks:
            continue
        box(cell, "M3", x - HALF, 0, x + HALF, ROW_216)


def build_sideways_mux_216(
    spec: SidewaysMux216Spec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw one 216 nm leaf (nm coordinates, gdspy) and return the Cell."""
    spec = spec or SidewaysMux216Spec()
    cell = _new_cell(name or spec.cell_name, lib)
    _draw_leaf(cell, spec, sense_tracks=True)
    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin, metal, origin)
    box(cell, "BOUNDARY", 0, 0, spec.width, ROW_216)
    return cell


def sideways_mux_216_group_pins(spec: SidewaysMux216Spec) -> tuple[str, ...]:
    """Pins of a stacked `spec.selects`-to-1 group."""
    per_leaf = [f"{pin}[{i}]" for i in range(spec.selects) for pin in spec.leaf_nets]
    return (*per_leaf, "SA", "SAN", "PRECHN", "VDD", "VSS")


def build_sideways_mux_216_group(
    spec: SidewaysMux216Spec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Stack `spec.selects` 216 nm leaves (``y = 216*i``), odd leaves swapped."""
    spec = spec or SidewaysMux216Spec()
    gdspy = require_gdspy()
    cell_name = name or spec.group_cell_name
    cell = _new_cell(cell_name, lib)
    for i in range(spec.selects):
        leaf = _new_cell(f"{cell_name}__leaf{i}", lib)
        _draw_leaf(leaf, spec.for_select(i, swapped=bool(i % 2)), sense_tracks=False)
        box(leaf, "BOUNDARY", 0, 0, spec.width, ROW_216)
        cell.add(gdspy.CellReference(leaf, origin=(0, i * ROW_216)))
    top = spec.selects * ROW_216
    for net in ("SA", "SAN"):
        x = spec.track_x[net]
        box(cell, "M3", x - HALF, SENSE_END_CLEARANCE, x + HALF, top - SENSE_END_CLEARANCE)
    if draw_pin_labels:
        for pin, (metal, origin) in spec.group_pin_positions().items():
            label(cell, pin.split(".")[0], metal, origin)
    box(cell, "BOUNDARY", 0, 0, spec.width, top)
    return cell


def build_mux_nwell_tap_216(
    selects: int = 4,
    *,
    name: str | None = None,
    lib: Any = None,
) -> Any:
    """Draw a 108 nm (2 CPP) N-well tap strip abutting a 216 nm mux group's NWELL.

    Carries continuous NWELL + NSELECT across ``selects * 216`` nm, a 16 x 54 nm
    N+ tap island per leaf tied by LISD directly to that leaf's VDD rail, edge-to-edge
    supply rails (LIG/M1/M2), dummy gates/fins on the canonical 13.5 + 27*k nm grid,
    and straight M2 bitline pass-throughs on ``y = 72`` and ``144`` nm. Zero transistors.
    """
    cell_name = name or f"mux_nwell_tap216_x{selects}"
    cell = _new_cell(cell_name, lib)
    w = NWELL_TAP_WIDTH
    top = selects * ROW_216

    box(cell, "NWELL", 0, 0, w, top)
    box(cell, "NSELECT", 0, 0, w, top)
    for k in range(8 * selects):
        box(cell, "FIN", 0, 10 + 27 * k, w, 17 + 27 * k)
    for x in (GATE_PITCH // 2, w - GATE_PITCH // 2):
        box(cell, "GATE", x - 10, -5, x + 10, top + 5)

    for i in range(selects):
        y0 = i * ROW_216
        swapped = bool(i % 2)
        # Tap ACTIVE (16 x 54 nm) on the 2-fin strip adjacent to this leaf's VDD rail.
        lo, hi = STRIPS[0] if swapped else STRIPS[1]
        box(cell, "ACTIVE", 46, y0 + lo, 62, y0 + hi)
        box(cell, "SDT", 42, y0 + lo, 66, y0 + hi)
        if swapped:
            box(cell, "LISD", 42, y0, 66, y0 + hi)
        else:
            box(cell, "LISD", 42, y0 + lo, 66, y0 + ROW_216)
        # Pass-through M2 bitlines at exact leaf entry tracks (72 and 144 nm).
        for y_bl in (M2_Y_216["BLN"], M2_Y_216["BL"]):
            box(cell, "M2", 0, y0 + y_bl - HALF, w, y0 + y_bl + HALF)

    # Rails and gate cuts on every leaf boundary y = k * 216.
    for k in range(selects + 1):
        y = k * ROW_216
        box(cell, "GATE_CUT", 0, y - 22, w, y + 22)
        box(cell, "LIG", 0, y - 8, w, y + 8)
        box(cell, "M1", 0, y - HALF, w, y + HALF)
        box(cell, "M2", 0, y - HALF, w, y + HALF)
        square(cell, "V0", GATE_PITCH, y)
        square(cell, "V1", RAIL_V1_FIRST, y)

    box(cell, "BOUNDARY", 0, 0, w, top)
    return cell
