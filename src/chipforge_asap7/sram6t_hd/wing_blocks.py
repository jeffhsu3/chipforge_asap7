"""DRC- and LVS-clean wing-filler blocks for large ``sram6t_hd`` SRAM macros.

Large 6T 1:1:1 HD macros (such as 2048x128 and 64 KiB ``sram6t_hd_4096x128``)
leave wide empty wing pockets on either side of the central ``control_end``
block in the centre band.  This module provides two standalone, M4/M5-free
building blocks designed to tile directly into those wings:

1. **MOSCAP decoupling capacitor** (:class:`DecapCellSpec`,
   :func:`build_decap_cell`, :func:`build_wing_decap_array`):

   - Dense ASAP7 RVT MOSCAP cell (``sram6t_hd_decap_cell``) matching
     ``GateRowSpec`` row height (``486 nm = 2 x 243 nm``) and the canonical
     ASAP7 fin grid (``13.5 + 27 * k`` nm fin centres).
   - Integrated 2-CPP substrate and N-well body taps inside every tile,
     satisfying ``ACTIVE.LUP.1`` at any tiled array width and passing
     ``gdsbend`` LVS with ``tie_bodies=False``.
   - Split poly at the n/p seam with ``nmos_rvt`` wired ``G=VDD, S=D=B=VSS``
     and ``pmos_rvt`` wired ``G=VSS, S=D=B=VDD``.  No transistor ever has all
     four terminals shorted to one net, preventing BSIM-CMG 107 ``-40 C``
     OSDI NaNs while turning every fin into a true gate-oxide capacitor
     between ``VDD`` and ``VSS``.
   - Strictly FEOL + LIG/LISD + M1-M3 only (M4 and M5 are completely empty),
     so vertical ``PS`` M5 risers and horizontal right-edge M4 input trunks
     pass unobstructed over the decap wings.

2. **Opt-in PMOS power-gating sleep header** (:class:`PgHeaderSpec`,
   :func:`build_pg_header`, :func:`build_wing_pg_header_array`):

   - Multi-finger RVT PMOS sleep header (``sram6t_hd_pg_header``,
     ``VDD -> VVDD`` gated by active-low ``SLPN``) on the same ``486 nm``
     row height and ``13.5 + 27 * k`` nm fin grid, with continuous N-well
     tied to always-on ``VDD`` via an integrated 12-fin N+ body tap.
   - Strictly M1-M3 only (M4 and M5 clear), ready for opt-in
     ``power_gate=True`` integration without altering default 1RW macro pins.

All layout geometry is generated in microns (``gdstk`` macro convention) from
exact integer nanometre coordinates.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ..devices.finfet import (
    ACTIVE_ENC,
    DEVICE_GATE_CUT_HEIGHT,
    GATE_LIG_HEIGHT,
    LI_RAIL_HEIGHT,
    LIG_GATE_EXTENSION,
    MAX_VERIFIABLE_FINS,
    POLY_OVERHANG,
    SD_BAR_WIDTH,
    SELECT_X_ENC,
    SELECT_Y_ENC,
    TAP_ACTIVE_WIDTH,
    TAP_COLUMN_WIDTH,
    VT_LAYERS,
)
from ..devices.sizing import LogicalEffortModel
from ..layout.grid import (
    FIN_PITCH,
    FIN_WIDTH,
    GATE_CUT_HEIGHT,
    GATE_PITCH,
    GATE_WIDTH,
)
from ..layout.layers import LAYERS, PIN_LAYERS
from ..layout.rules import (
    CONTACT_SIZE,
    M1_MIN_SPACE,
    M1_V0_ENCLOSURE,
    M1_WIDTH,
    M2_V1_ENCLOSURE,
)
from ..layout.transform import edge_boundary, rect, require_gdstk

__all__ = [
    "BAND_HEIGHT_NM",
    "DECAP_FF_PER_FIN",
    "DECAP_GATE_LEAK_PA_PER_FIN_TT",
    "DEFAULT_DECAP_FINGERS",
    "DEFAULT_DECAP_FINS",
    "DEFAULT_PG_FINGERS",
    "DEFAULT_PG_FINS",
    "ROW_HEIGHT_NM",
    "UPPER_METAL_LAYERS",
    "DecapCell",
    "DecapCellSpec",
    "PgHeaderCell",
    "PgHeaderSpec",
    "WingDecapArray",
    "WingDecapEstimate",
    "WingPgHeaderArray",
    "build_decap_cell",
    "build_pg_header",
    "build_wing_decap_array",
    "build_wing_pg_header_array",
    "decap_netlist",
    "estimate_wing_decap",
    "pg_header_netlist",
]

#: Single-band height matching ``GateRowSpec.band_height = (243, 243)`` (9 fin pitches).
BAND_HEIGHT_NM = 243
#: Full cell row height matching ``GateRowSpec.height = 486`` (18 fin pitches).
ROW_HEIGHT_NM = 2 * BAND_HEIGHT_NM
#: Default MOSCAP active fins per band (6 nMOS + 6 pMOS = 12 fins/finger in 486 nm).
DEFAULT_DECAP_FINS = 6
#: Default MOSCAP gate fingers per tile (width = (16 + 4) * 54 = 1,080 nm).
DEFAULT_DECAP_FINGERS = 16
#: Default PMOS header active fins per finger (12 == MAX_VERIFIABLE_FINS).
DEFAULT_PG_FINS = MAX_VERIFIABLE_FINS
#: Default PMOS header gate fingers per tile (width = 1,080 nm, matching decap tile).
DEFAULT_PG_FINGERS = 16
#: BSIM-CMG 107 MOSCAP inversion capacitance per active fin (fF/fin), averaged
#: across RVT nMOS (G=VDD) and pMOS (G=VSS) at nominal corner supplies:
#: 12.68 fF / 192 fins (TT), 16.1 fF / 192 fins (FF), 10.4 fF / 192 fins (SS).
DECAP_FF_PER_FIN: dict[str, float] = {
    "tt": 0.0660,
    "ff": 0.0839,
    "ss": 0.0542,
}
#: BSIM-CMG 107 TT gate-tunnelling leakage per MOSCAP fin (pA/fin, n+p average).
DECAP_GATE_LEAK_PA_PER_FIN_TT = 0.45
_REF_C_FIN_FF = LogicalEffortModel().c_fin_fF

#: Upper routing layers that MUST remain completely free over all wing blocks.
UPPER_METAL_LAYERS: frozenset[int] = frozenset(
    LAYERS[name]["layer"] for name in ("V3", "M4", "V4", "M5")
)

_HALF_GATE = GATE_WIDTH / 2.0
_HALF_SD = SD_BAR_WIDTH / 2.0
_HALF_RAIL = LI_RAIL_HEIGHT / 2.0
_HALF_M1 = M1_WIDTH / 2.0
_HALF_VIA = CONTACT_SIZE / 2.0
_M1_CAP = _HALF_VIA + M1_V0_ENCLOSURE  # 14 nm
_M2_PAD = _HALF_VIA + M2_V1_ENCLOSURE  # 17 nm
_M3_END_CAP = int(_M2_PAD)  # 17 nm vertical M3 enclosure past outer V2
#: Setback of cell-edge M2 rails from x=0 / x=width so adjacent ``tie_band``
#: M2 pads (27 nm from wing origin) clear M2.S.4's 31 nm tip-to-tip rule (45 nm).
_M2_EDGE_INSET = 18
_SEAM_LIG_HEIGHT = 18  # matches 18 nm V0, leaving 16 nm to LISD and 8 nm to seam GCUT
_SEAM_LIG_OFFSET = 29  # distance below seam (243 - 29 = 214 nm -> [205, 223])
_SLPN_Y = 81  # center Y of SLPN LIG/M2 routing track in 486 nm PMOS header
_MIN_M3_BAR_LEN = 80  # comfortably above M3 minimum area rule


def _um(nm: float) -> float:
    return nm / 1000.0


def _box_nm(
    cell: Any,
    layer_name: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    spec = LAYERS[layer_name]
    rect(
        cell,
        (_um(min(x0, x1)), _um(min(y0, y1)), _um(max(x0, x1)), _um(max(y0, y1))),
        spec["layer"],
        spec["datatype"],
    )


def _via_nm(cell: Any, layer_name: str, x: float, y: float) -> None:
    _box_nm(cell, layer_name, x - _HALF_VIA, y - _HALF_VIA, x + _HALF_VIA, y + _HALF_VIA)


def _label_nm(cell: Any, text: str, metal: str, x: float, y: float) -> None:
    gdstk = require_gdstk()
    layer, texttype = PIN_LAYERS[metal]
    cell.add(gdstk.Label(text, (_um(x), _um(y)), layer=layer, texttype=texttype))


def _find_cached_cell(
    library: Any,
    cell_name: str,
    width_nm: int,
    height_nm: int,
    *,
    vt: str | None = None,
    expected_device_fins: int | None = None,
    expected_v0_count: int | None = None,
) -> Any | None:
    existing = next((c for c in library.cells if c.name == cell_name), None)
    if existing is None:
        return None
    x0, y0, x1, y1 = edge_boundary(existing)
    got_w = round((x1 - x0) * 1000)
    got_h = round((y1 - y0) * 1000)
    if (got_w, got_h) != (width_nm, height_nm):
        raise ValueError(
            f"cell {cell_name!r} already exists in library with size {got_w}x{got_h} nm, "
            f"expected {width_nm}x{height_nm} nm"
        )
    polys = [p for p in existing.get_polygons(depth=0) if p.datatype == 0]
    if vt is not None:
        vt_layer_ids = {
            LAYERS[lay]["layer"]: name
            for name, lay in VT_LAYERS.items()
            if lay is not None
        }
        present_vts = {vt_layer_ids[p.layer] for p in polys if p.layer in vt_layer_ids}
        got_vt = next(iter(present_vts)) if len(present_vts) == 1 else ("rvt" if not present_vts else "+".join(sorted(present_vts)))
        if got_vt != vt:
            raise ValueError(
                f"cell {cell_name!r} already exists in library with vt={got_vt!r}, "
                f"expected vt={vt!r}"
            )
    if expected_device_fins is not None:
        active_layer = LAYERS["ACTIVE"]["layer"]
        dev_heights = {
            round((p.bounding_box()[1][1] - p.bounding_box()[0][1]) * 1000)
            for p in polys
            if p.layer == active_layer
            and round(p.bounding_box()[0][0] * 1000) >= TAP_COLUMN_WIDTH
        }
        expected_h = expected_device_fins * FIN_PITCH
        if dev_heights != {expected_h}:
            got_fins = sorted(h // FIN_PITCH for h in dev_heights)
            raise ValueError(
                f"cell {cell_name!r} already exists in library with fins={got_fins}, "
                f"expected fins={expected_device_fins}"
            )
    if expected_v0_count is not None:
        v0_layer = LAYERS["V0"]["layer"]
        got_v0 = sum(1 for p in polys if p.layer == v0_layer)
        if got_v0 != expected_v0_count:
            raise ValueError(
                f"cell {cell_name!r} already exists in library with {got_v0} V0 contacts, "
                f"expected {expected_v0_count} (mismatched gate_contact_pitch or pin layout)"
            )
    return existing


# ── Decoupling Capacitor (MOSCAP) Cell ────────────────────────────────────────
@dataclass(frozen=True)
class DecapCellSpec:
    """Specification for a dense ASAP7 split-poly MOSCAP tile.

    Every ``nmos_<vt>`` finger is wired ``G=VDD, S=D=B=VSS`` and every
    ``pmos_<vt>`` finger is wired ``G=VSS, S=D=B=VDD``, so every active fin
    is a true gate-oxide capacitor between ``VDD`` and ``VSS`` with zero
    4-terminal shorted transistors.
    """

    fins: int = DEFAULT_DECAP_FINS
    fingers: int = DEFAULT_DECAP_FINGERS
    band_height: int = BAND_HEIGHT_NM
    gate_contact_pitch: int = 4
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    name: str = "sram6t_hd_decap_cell"

    def __post_init__(self) -> None:
        if self.vt not in VT_LAYERS:
            raise ValueError(f"vt must be one of {tuple(VT_LAYERS)}, got {self.vt!r}")
        if self.band_height < BAND_HEIGHT_NM or self.band_height % FIN_PITCH:
            raise ValueError(
                f"band_height must be a multiple of {FIN_PITCH} nm and >= {BAND_HEIGHT_NM} nm, "
                f"got {self.band_height}"
            )
        # Leave 27 nm outer select enc + >= 54 nm near seam for LIG strap and seam GCUT.
        max_fins = min(
            MAX_VERIFIABLE_FINS,
            (self.band_height - SELECT_Y_ENC - 2 * FIN_PITCH) // FIN_PITCH,
        )
        if not 1 <= self.fins <= max_fins:
            raise ValueError(
                f"fins must be in 1..{max_fins} for band_height={self.band_height} nm, "
                f"got {self.fins}"
            )
        if self.fingers < 4 or self.fingers % 2:
            raise ValueError(f"fingers must be an even integer >= 4, got {self.fingers}")
        if self.gate_contact_pitch < 4 or self.gate_contact_pitch % 2:
            raise ValueError(
                f"gate_contact_pitch must be an even integer >= 4, got {self.gate_contact_pitch}"
            )

    @property
    def width_nm(self) -> int:
        return TAP_COLUMN_WIDTH + (self.fingers + 2) * GATE_PITCH

    @property
    def height_nm(self) -> int:
        return 2 * self.band_height

    @property
    def area_um2(self) -> float:
        return (self.width_nm * self.height_nm) / 1e6

    @property
    def n_fins_total(self) -> int:
        return self.fins * self.fingers

    @property
    def p_fins_total(self) -> int:
        return self.fins * self.fingers

    @property
    def total_fins(self) -> int:
        return self.n_fins_total + self.p_fins_total

    @property
    def pins(self) -> tuple[str, ...]:
        return ("VDD", "VSS")

    @property
    def nmos_model(self) -> str:
        return f"nmos_{self.vt}"

    @property
    def pmos_model(self) -> str:
        return f"pmos_{self.vt}"

    @property
    def sd_xs(self) -> tuple[int, ...]:
        return tuple(TAP_COLUMN_WIDTH + (j + 1) * GATE_PITCH for j in range(self.fingers + 1))

    @property
    def gate_xs(self) -> tuple[int, ...]:
        first = TAP_COLUMN_WIDTH + GATE_PITCH + GATE_PITCH // 2
        return tuple(first + i * GATE_PITCH for i in range(self.fingers))

    @property
    def fin_grid_ys(self) -> tuple[int, ...]:
        """Bottom Y of every drawn FIN stripe (centres at ``13.5 + 27*k`` nm)."""
        return tuple(ACTIVE_ENC + k * FIN_PITCH for k in range(self.height_nm // FIN_PITCH))

    @property
    def n_active_span(self) -> tuple[int, int]:
        return SELECT_Y_ENC, SELECT_Y_ENC + self.fins * FIN_PITCH

    @property
    def p_active_span(self) -> tuple[int, int]:
        hi = self.height_nm - SELECT_Y_ENC
        return hi - self.fins * FIN_PITCH, hi

    @property
    def n_gate_lig_y(self) -> int:
        return self.band_height - _SEAM_LIG_OFFSET

    @property
    def p_gate_lig_y(self) -> int:
        return self.band_height + _SEAM_LIG_OFFSET

    def capacitance_fF(
        self,
        model: LogicalEffortModel | None = None,
        *,
        corner: Literal["tt", "ff", "ss"] = "tt",
    ) -> float:
        """BSIM-CMG 107 inversion decoupling capacitance (fF) at ``corner``."""
        c_key = corner.lower()
        if c_key not in DECAP_FF_PER_FIN:
            raise ValueError(f"corner must be one of {tuple(DECAP_FF_PER_FIN)}, got {corner!r}")
        scale = 1.0 if model is None else (model.c_fin_fF / _REF_C_FIN_FF)
        return self.total_fins * DECAP_FF_PER_FIN[c_key] * scale

    def capacitance_density_fF_per_um2(
        self,
        model: LogicalEffortModel | None = None,
        *,
        corner: Literal["tt", "ff", "ss"] = "tt",
    ) -> float:
        return self.capacitance_fF(model, corner=corner) / self.area_um2


@dataclass(frozen=True)
class DecapCell:
    """Built MOSCAP leaf cell and its electrical/geometric metadata."""

    cell: Any
    spec: DecapCellSpec
    width_nm: int
    height_nm: int
    netlist: str
    pins: tuple[str, ...]
    cap_fF: float


def decap_netlist(
    spec: DecapCellSpec | None = None,
    *,
    name: str | None = None,
    include_end: bool = True,
) -> str:
    """CDL subcircuit for ``sram6t_hd_decap_cell``.

    Every nMOS has ``G=VDD, S=D=B=VSS`` and every pMOS has ``G=VSS, S=D=B=VDD``;
    no transistor ever has all four terminals tied to one net.
    """
    spec = spec or DecapCellSpec()
    subckt = name or spec.name
    lines = [
        "* ASAP7 RVT MOSCAP cell: G_n=VDD (S=D=B=VSS), G_p=VSS (S=D=B=VDD)",
        f".SUBCKT {subckt} {' '.join(spec.pins)}",
    ]
    for i in range(spec.fingers):
        lines.append(
            f"MN{i} VSS VDD VSS VSS {spec.nmos_model} nfin={spec.fins} l={GATE_WIDTH}n nf=1 m=1"
        )
        lines.append(
            f"MP{i} VDD VSS VDD VDD {spec.pmos_model} nfin={spec.fins} l={GATE_WIDTH}n nf=1 m=1"
        )
    lines.append(f".ENDS {subckt}")
    if include_end:
        lines.append(".END")
    return "\n".join(lines) + "\n"


def build_decap_cell(
    library: Any,
    spec: DecapCellSpec | None = None,
    *,
    name: str | None = None,
    draw_pin_labels: bool = True,
    model: LogicalEffortModel | None = None,
) -> DecapCell:
    """Build (or retrieve cached) ``sram6t_hd_decap_cell`` in ``library`` (um units)."""
    spec = spec or DecapCellSpec()
    cell_name = name or spec.name
    w, h, band_h = spec.width_nm, spec.height_nm, spec.band_height
    cdl = decap_netlist(spec, name=cell_name)
    cap_ff = spec.capacitance_fF(model)

    # Exact V0 count: 2 taps + 2*(fingers+1) S/D rails + n/p gate-LIG straps.
    step = spec.gate_contact_pitch
    n_gate_v0 = len(spec.gate_xs[0::step]) + len(spec.gate_xs[step // 2 :: step])
    expected_v0 = 2 + 2 * (spec.fingers + 1) + n_gate_v0
    cached = _find_cached_cell(
        library,
        cell_name,
        w,
        h,
        vt=spec.vt,
        expected_device_fins=spec.fins,
        expected_v0_count=expected_v0,
    )
    if cached is not None:
        return DecapCell(cached, spec, w, h, cdl, spec.pins, cap_ff)

    cell = library.new_cell(cell_name)

    # 1. Implants, N-well, and optional VT marker.
    _box_nm(cell, "PSELECT", 0, 0, TAP_COLUMN_WIDTH, band_h)
    _box_nm(cell, "NSELECT", 0, band_h, TAP_COLUMN_WIDTH, h)
    _box_nm(cell, "NSELECT", TAP_COLUMN_WIDTH, 0, w, band_h)
    _box_nm(cell, "PSELECT", TAP_COLUMN_WIDTH, band_h, w, h)
    _box_nm(cell, "NWELL", 0, band_h, w, h)
    if vt_layer := VT_LAYERS[spec.vt]:
        _box_nm(cell, vt_layer, TAP_COLUMN_WIDTH, 0, w, h)

    # 2. Manufacturing FIN (13.5 + 27*k nm centres) and GATE grids.
    for y_fin in spec.fin_grid_ys:
        _box_nm(cell, "FIN", 0, y_fin, w, y_fin + FIN_WIDTH)
    for x_gate in range(GATE_PITCH // 2, w, GATE_PITCH):
        _box_nm(
            cell,
            "GATE",
            x_gate - _HALF_GATE,
            -POLY_OVERHANG,
            x_gate + _HALF_GATE,
            h + POLY_OVERHANG,
        )

    # 3. Gate cuts on bottom/top rails and across the n/p seam (splitting G_n and G_p).
    half_rail_cut = DEVICE_GATE_CUT_HEIGHT / 2.0
    for y_rail in (0, h):
        _box_nm(cell, "GATE_CUT", 0, y_rail - half_rail_cut, w, y_rail + half_rail_cut)
    half_seam_cut = GATE_CUT_HEIGHT / 2.0
    _box_nm(cell, "GATE_CUT", 0, band_h - half_seam_cut, w, band_h + half_seam_cut)

    # 4. Full-width supply rails at y=0 (VSS) and y=h (VDD) on LIG and M1,
    #    plus inset M2 rails (set back by _M2_EDGE_INSET from x=0/w for M2.S.4).
    for y_rail in (0, h):
        _box_nm(cell, "LIG", 0, y_rail - _HALF_RAIL, w, y_rail + _HALF_RAIL)
        _box_nm(cell, "M1", 0, y_rail - _HALF_M1, w, y_rail + _HALF_M1)
        _box_nm(
            cell,
            "M2",
            _M2_EDGE_INSET,
            y_rail - _HALF_M1,
            w - _M2_EDGE_INSET,
            y_rail + _HALF_M1,
        )

    # 5. Integrated 2-CPP substrate (VSS) and N-well (VDD) body taps at x = 54 nm.
    x_tap = GATE_PITCH
    half_tap = TAP_ACTIVE_WIDTH / 2.0
    # Substrate tap (p-well / p-sub -> VSS).
    n_tap_lo, n_tap_hi = SELECT_Y_ENC, band_h - SELECT_Y_ENC
    _box_nm(cell, "ACTIVE", x_tap - half_tap, n_tap_lo, x_tap + half_tap, n_tap_hi)
    _box_nm(cell, "SDT", x_tap - _HALF_SD, n_tap_lo, x_tap + _HALF_SD, n_tap_hi)
    _box_nm(cell, "LISD", x_tap - _HALF_SD, 0, x_tap + _HALF_SD, n_tap_hi)
    _via_nm(cell, "V0", x_tap, 0)
    _via_nm(cell, "V1", x_tap, 0)
    # N-well tap (n-well -> VDD).
    p_tap_lo, p_tap_hi = band_h + SELECT_Y_ENC, h - SELECT_Y_ENC
    _box_nm(cell, "ACTIVE", x_tap - half_tap, p_tap_lo, x_tap + half_tap, p_tap_hi)
    _box_nm(cell, "SDT", x_tap - _HALF_SD, p_tap_lo, x_tap + _HALF_SD, p_tap_hi)
    _box_nm(cell, "LISD", x_tap - _HALF_SD, p_tap_lo, x_tap + _HALF_SD, h)
    _via_nm(cell, "V0", x_tap, h)
    _via_nm(cell, "V1", x_tap, h)

    # 6. Active MOSCAP diffusion islands and S/D bars tied directly to their own rails.
    act_x0 = TAP_COLUMN_WIDTH + SELECT_X_ENC
    act_x1 = w - SELECT_X_ENC
    act_n_lo, act_n_hi = spec.n_active_span
    act_p_lo, act_p_hi = spec.p_active_span
    _box_nm(cell, "ACTIVE", act_x0, act_n_lo, act_x1, act_n_hi)
    _box_nm(cell, "ACTIVE", act_x0, act_p_lo, act_x1, act_p_hi)

    sd_xs = spec.sd_xs
    for idx, x_sd in enumerate(sd_xs):
        _box_nm(cell, "SDT", x_sd - _HALF_SD, act_n_lo, x_sd + _HALF_SD, act_n_hi)
        _box_nm(cell, "LISD", x_sd - _HALF_SD, 0, x_sd + _HALF_SD, act_n_hi)
        _via_nm(cell, "V0", x_sd, 0)

        _box_nm(cell, "SDT", x_sd - _HALF_SD, act_p_lo, x_sd + _HALF_SD, act_p_hi)
        _box_nm(cell, "LISD", x_sd - _HALF_SD, act_p_lo, x_sd + _HALF_SD, h)
        _via_nm(cell, "V0", x_sd, h)

        # Stitch M1 <-> M2 rails at the outer S/D columns (and every 8 columns on wide tiles).
        if idx in (0, len(sd_xs) - 1) or idx % 8 == 0:
            _via_nm(cell, "V1", x_sd, 0)
            _via_nm(cell, "V1", x_sd, h)

    # 7. Split gate LIG straps and interleaved vertical M1 straps to opposite supply rails:
    #    G_n (nMOS gate) -> VDD rail (y = h), G_p (pMOS gate) -> VSS rail (y = 0).
    gate_xs = spec.gate_xs
    y_lig_n, y_lig_p = spec.n_gate_lig_y, spec.p_gate_lig_y
    half_glig = _SEAM_LIG_HEIGHT / 2.0
    lig_x0 = gate_xs[0] - _HALF_GATE - LIG_GATE_EXTENSION
    lig_x1 = gate_xs[-1] + _HALF_GATE + LIG_GATE_EXTENSION
    _box_nm(cell, "LIG", lig_x0, y_lig_n - half_glig, lig_x1, y_lig_n + half_glig)
    _box_nm(cell, "LIG", lig_x0, y_lig_p - half_glig, lig_x1, y_lig_p + half_glig)

    step = spec.gate_contact_pitch
    for x_g in gate_xs[0::step]:
        _via_nm(cell, "V0", x_g, y_lig_n)
        _box_nm(cell, "M1", x_g - _HALF_M1, y_lig_n - _M1_CAP, x_g + _HALF_M1, h + _HALF_M1)
    for x_g in gate_xs[step // 2 :: step]:
        _via_nm(cell, "V0", x_g, y_lig_p)
        _box_nm(cell, "M1", x_g - _HALF_M1, -_HALF_M1, x_g + _HALF_M1, y_lig_p + _M1_CAP)

    if draw_pin_labels:
        _label_nm(cell, "VSS", "M1", w / 2.0, 0)
        _label_nm(cell, "VDD", "M1", w / 2.0, h)
    _box_nm(cell, "BOUNDARY", 0, 0, w, h)
    return DecapCell(cell, spec, w, h, cdl, spec.pins, cap_ff)


# ── Wing Decoupling Capacitor Array Builder ───────────────────────────────────
@dataclass(frozen=True)
class WingDecapEstimate:
    """Pure-arithmetic estimate for tiling ``DecapCellSpec`` into a wing rectangle."""

    cols: int
    rows: int
    requested_width_nm: int
    requested_height_nm: int
    width_nm: int
    height_nm: int
    area_um2: float
    fill_ratio: float
    total_fins: int
    cap_fF: float
    cap_pF: float
    cap_density_fF_per_um2: float


def estimate_wing_decap(
    width_nm: int,
    height_nm: int,
    *,
    cell_spec: DecapCellSpec | None = None,
    model: LogicalEffortModel | None = None,
) -> WingDecapEstimate:
    """Estimate tiling counts and decoupling capacitance for a wing rectangle (nm)."""
    spec = cell_spec or DecapCellSpec()
    if width_nm < spec.width_nm or height_nm < spec.height_nm:
        raise ValueError(
            f"wing pocket {width_nm}x{height_nm} nm is smaller than one "
            f"{spec.name} tile ({spec.width_nm}x{spec.height_nm} nm)"
        )
    cols = width_nm // spec.width_nm
    rows = height_nm // spec.height_nm
    actual_w = cols * spec.width_nm
    actual_h = rows * spec.height_nm
    area_um2 = (actual_w * actual_h) / 1e6
    req_area = width_nm * height_nm
    fill_ratio = (actual_w * actual_h) / req_area
    total_fins = cols * rows * spec.total_fins
    cap_ff = cols * rows * spec.capacitance_fF(model)
    return WingDecapEstimate(
        cols=cols,
        rows=rows,
        requested_width_nm=width_nm,
        requested_height_nm=height_nm,
        width_nm=actual_w,
        height_nm=actual_h,
        area_um2=area_um2,
        fill_ratio=fill_ratio,
        total_fins=total_fins,
        cap_fF=cap_ff,
        cap_pF=cap_ff / 1000.0,
        cap_density_fF_per_um2=cap_ff / area_um2,
    )


@dataclass(frozen=True)
class WingDecapArray:
    """Tiled wing decoupling capacitor array (FEOL + M1-M3 only; M4/M5 free)."""

    cell: Any
    tile: DecapCell
    cols: int
    rows: int
    requested_width_nm: int
    requested_height_nm: int
    width_nm: int
    height_nm: int
    netlist: str
    pins: tuple[str, ...]
    total_fins: int
    cap_fF: float
    cap_pF: float
    cap_density_fF_per_um2: float
    area_um2: float
    fill_ratio: float
    m3_strap_xs: dict[str, tuple[int, ...]]


def _normalize_supply_straps(
    supply_straps: Mapping[str, Any] | None,
    origin_x_nm: int,
    actual_width_nm: int,
) -> dict[str, tuple[int, ...]]:
    """Convert macro or local supply strap coordinates into wing-local ``{"VSS": ..., "VDD": ...}``.

    Accepts either:
    - ``{"VSS": x_or_xs, "VDD": x_or_xs}`` (e.g., ``band.straps["left"]``), or
    - ``{"left": {"VSS": ..., "VDD": ...}, "right": {"VSS": ..., "VDD": ...}}``
      (full ``supply.straps(...)`` dict), automatically selecting only sides
      adjacent to ``[0, actual_width_nm]`` so rails never shoot across ``control_end``.
    """
    if not supply_straps:
        return {"VSS": (), "VDD": ()}

    out: dict[str, list[int]] = {"VSS": [], "VDD": []}
    if "left" in supply_straps or "right" in supply_straps:
        # Select sides adjacent to this wing (within 2 um of the wing edge).
        proximity_nm = 2000
        for side in ("left", "right"):
            entry = supply_straps.get(side)
            if not isinstance(entry, Mapping):
                continue
            local_vals = [int(v) - origin_x_nm for v in entry.values()]
            if any(-proximity_nm <= x <= actual_width_nm + proximity_nm for x in local_vals):
                for net in ("VSS", "VDD"):
                    if net in entry:
                        out[net].append(int(entry[net]) - origin_x_nm)
    else:
        for net in ("VSS", "VDD"):
            raw = supply_straps.get(net)
            if raw is None:
                continue
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                out[net].append(round(raw) - origin_x_nm)
            else:
                out[net].extend(round(x) - origin_x_nm for x in raw)

    return {net: tuple(sorted(set(xs))) for net, xs in out.items()}


def build_wing_decap_array(
    library: Any,
    width_nm: int,
    height_nm: int,
    *,
    name: str | None = None,
    cell_spec: DecapCellSpec | None = None,
    start_flipped: bool = False,
    m3_strap_pitch_cols: int = 4,
    supply_straps: Mapping[str, Any] | None = None,
    origin_x_nm: int = 0,
    draw_strap_m3: bool = True,
    model: LogicalEffortModel | None = None,
) -> WingDecapArray:
    """Tile ``sram6t_hd_decap_cell`` across a ``width_nm x height_nm`` wing pocket.

    Rows alternate upright and vertically flipped (``x_reflection=True``) so
    adjacent rows share horizontal ``M1``/``M2`` supply rails and merge their
    ``NWELL`` strips seamlessly with zero inter-row gap.  Vertical ``M3``
    straps tie all ``VDD`` rails and all ``VSS`` rails together into a single
    low-impedance mesh (zero split ports in LVS, zero M4/M5 geometry).

    When ``supply_straps`` is supplied (either ``{"VSS": ..., "VDD": ...}`` or
    the macro's full ``supply.straps(...)`` dict along with ``origin_x_nm``),
    every horizontal ``M1``/``M2`` supply rail extends to the matching strap
    column(s) and drops ``V1``/``V2`` ties (plus vertical ``M3`` bars when
    ``draw_strap_m3=True``), still keeping M4 and M5 completely empty.
    """
    gdstk = require_gdstk()
    spec = cell_spec or DecapCellSpec()
    est = estimate_wing_decap(width_nm, height_nm, cell_spec=spec, model=model)
    tile = build_decap_cell(library, spec, model=model)

    tile_w, tile_h = spec.width_nm, spec.height_nm
    cols, rows = est.cols, est.rows
    actual_w, actual_h = est.width_nm, est.height_nm
    array_name = name or f"sram6t_hd_wing_decap_{cols}x{rows}"
    if m3_strap_pitch_cols < 1:
        raise ValueError(f"m3_strap_pitch_cols must be >= 1, got {m3_strap_pitch_cols}")

    cell = library.new_cell(array_name)

    # 1. Tile leaf MOSCAP cells with alternate rows flipped.
    for r in range(rows):
        flip = (r % 2 == 1) ^ start_flipped
        y_ref = (r + 1) * tile_h if flip else r * tile_h
        for c in range(cols):
            cell.add(
                gdstk.Reference(
                    tile.cell,
                    origin=(_um(c * tile_w), _um(y_ref)),
                    x_reflection=flip,
                )
            )

    # Rail Y positions by supply net.
    rail_ys: dict[str, list[int]] = {"VSS": [], "VDD": []}
    for k in range(rows + 1):
        net = ("VDD" if start_flipped else "VSS") if k % 2 == 0 else ("VSS" if start_flipped else "VDD")
        rail_ys[net].append(k * tile_h)

    # Join M2 rails continuously across all tiled columns (retaining _M2_EDGE_INSET at outer edges).
    for net in ("VSS", "VDD"):
        for y_rail in rail_ys[net]:
            _box_nm(
                cell,
                "M2",
                _M2_EDGE_INSET,
                y_rail - _HALF_M1,
                actual_w - _M2_EDGE_INSET,
                y_rail + _HALF_M1,
            )

    # 2. Optional external macro supply strap ties (translated to wing-local X).
    ext_straps = _normalize_supply_straps(supply_straps, origin_x_nm, actual_w)
    ext_all_xs = (*ext_straps["VSS"], *ext_straps["VDD"])
    min_m3_pitch = M1_WIDTH + M1_MIN_SPACE  # 36 nm center-to-center

    # 3. Internal periodic vertical M3 supply mesh inside [0, actual_w].
    strap_cols = sorted({0, *range(0, cols, m3_strap_pitch_cols), cols - 1})
    internal_xs: dict[str, list[int]] = {"VSS": [], "VDD": []}
    for c in strap_cols:
        x_vss = c * tile_w + GATE_PITCH  # +54 nm (over body tap V1)
        x_vdd = c * tile_w + TAP_COLUMN_WIDTH + GATE_PITCH  # +162 nm (over first S/D V1)
        if not any(abs(x_vss - ex) < min_m3_pitch for ex in ext_all_xs):
            internal_xs["VSS"].append(x_vss)
        if not any(abs(x_vdd - ex) < min_m3_pitch for ex in ext_all_xs):
            internal_xs["VDD"].append(x_vdd)

    for net in ("VSS", "VDD"):
        for x_m3 in internal_xs[net]:
            _box_nm(
                cell,
                "M3",
                x_m3 - _HALF_M1,
                -_M3_END_CAP,
                x_m3 + _HALF_M1,
                actual_h + _M3_END_CAP,
            )
            for y_rail in rail_ys[net]:
                _via_nm(cell, "V2", x_m3, y_rail)

    # 4. Tie horizontal M1/M2 rails out to external macro supply straps if requested.
    for net in ("VSS", "VDD"):
        xs = ext_straps[net]
        if not xs:
            continue
        x_lo = min(0, *(x - _M2_PAD for x in xs))
        x_hi = max(actual_w, *(x + _M2_PAD for x in xs))
        for y_rail in rail_ys[net]:
            if x_lo < _M2_EDGE_INSET:
                if x_lo < 0:
                    _box_nm(cell, "M1", x_lo, y_rail - _HALF_M1, 0, y_rail + _HALF_M1)
                _box_nm(cell, "M2", x_lo, y_rail - _HALF_M1, _M2_EDGE_INSET, y_rail + _HALF_M1)
            if x_hi > actual_w - _M2_EDGE_INSET:
                if x_hi > actual_w:
                    _box_nm(cell, "M1", actual_w, y_rail - _HALF_M1, x_hi, y_rail + _HALF_M1)
                _box_nm(
                    cell,
                    "M2",
                    actual_w - _M2_EDGE_INSET,
                    y_rail - _HALF_M1,
                    x_hi,
                    y_rail + _HALF_M1,
                )
            for x_strap in xs:
                _via_nm(cell, "V1", x_strap, y_rail)
                _via_nm(cell, "V2", x_strap, y_rail)
        if draw_strap_m3:
            for x_strap in xs:
                _box_nm(
                    cell,
                    "M3",
                    x_strap - _HALF_M1,
                    -_M3_END_CAP,
                    x_strap + _HALF_M1,
                    actual_h + _M3_END_CAP,
                )

    all_m3_xs = {
        net: tuple(sorted({*internal_xs[net], *(ext_straps[net] if draw_strap_m3 else ())}))
        for net in ("VSS", "VDD")
    }

    # 5. Top-level M1 + M3 supply labels (compatible with both gdsbend LVS and tie_band).
    for net in ("VSS", "VDD"):
        for y_rail in rail_ys[net]:
            _label_nm(cell, net, "M1", actual_w / 2.0, y_rail)
        if all_m3_xs[net]:
            _label_nm(cell, net, "M3", all_m3_xs[net][0], actual_h / 2.0)

    _box_nm(cell, "BOUNDARY", 0, 0, actual_w, actual_h)

    # 6. Hierarchical CDL matching the tiled layout.
    leaf_cdl = decap_netlist(spec, name=tile.cell.name, include_end=False).rstrip()
    insts = [
        f"XD_{r}_{c} VDD VSS {tile.cell.name}" for r in range(rows) for c in range(cols)
    ]
    netlist = "\n".join(
        [
            leaf_cdl,
            f".SUBCKT {array_name} VDD VSS",
            *insts,
            f".ENDS {array_name}",
            ".END",
            "",
        ]
    )

    return WingDecapArray(
        cell=cell,
        tile=tile,
        cols=cols,
        rows=rows,
        requested_width_nm=width_nm,
        requested_height_nm=height_nm,
        width_nm=actual_w,
        height_nm=actual_h,
        netlist=netlist,
        pins=("VDD", "VSS"),
        total_fins=est.total_fins,
        cap_fF=est.cap_fF,
        cap_pF=est.cap_pF,
        cap_density_fF_per_um2=est.cap_density_fF_per_um2,
        area_um2=est.area_um2,
        fill_ratio=est.fill_ratio,
        m3_strap_xs=all_m3_xs,
    )


# ── Opt-in Power-Gating PMOS Sleep Header Cell ────────────────────────────────
@dataclass(frozen=True)
class PgHeaderSpec:
    """Specification for an opt-in multi-finger PMOS sleep header cell.

    Wires always-on ``VDD`` (sources + integrated N-well body tap) to virtual
    ``VVDD`` (drains on parallel low-R M2 rails + M3 straps), gated by
    active-low ``SLPN`` (``SLPN=0`` active / ON, ``SLPN=VDD`` sleep / OFF).
    Uses M1-M3 only so M4 and M5 remain completely unobstructed.
    """

    fins: int = DEFAULT_PG_FINS
    fingers: int = DEFAULT_PG_FINGERS
    height_nm: int = ROW_HEIGHT_NM
    gate_contact_pitch: int = 4
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    name: str = "sram6t_hd_pg_header"

    def __post_init__(self) -> None:
        if self.vt not in VT_LAYERS:
            raise ValueError(f"vt must be one of {tuple(VT_LAYERS)}, got {self.vt!r}")
        if self.height_nm < ROW_HEIGHT_NM or self.height_nm % FIN_PITCH:
            raise ValueError(
                f"height_nm must be a multiple of {FIN_PITCH} nm and >= {ROW_HEIGHT_NM} nm, "
                f"got {self.height_nm}"
            )
        max_fins = min(
            MAX_VERIFIABLE_FINS,
            (self.height_nm - SELECT_Y_ENC - 5 * FIN_PITCH) // FIN_PITCH,
        )
        if not 4 <= self.fins <= max_fins:
            raise ValueError(
                f"fins must be in 4..{max_fins} for height_nm={self.height_nm} nm, got {self.fins}"
            )
        if self.fingers < 2 or self.fingers % 2:
            raise ValueError(f"fingers must be an even integer >= 2, got {self.fingers}")
        if self.gate_contact_pitch < 2:
            raise ValueError(f"gate_contact_pitch must be >= 2, got {self.gate_contact_pitch}")

    @property
    def width_nm(self) -> int:
        return TAP_COLUMN_WIDTH + (self.fingers + 2) * GATE_PITCH

    @property
    def area_um2(self) -> float:
        return (self.width_nm * self.height_nm) / 1e6

    @property
    def total_fins(self) -> int:
        return self.fins * self.fingers

    @property
    def pins(self) -> tuple[str, ...]:
        return ("VDD", "VVDD", "SLPN")

    @property
    def pmos_model(self) -> str:
        return f"pmos_{self.vt}"

    @property
    def sd_xs(self) -> tuple[int, ...]:
        return tuple(TAP_COLUMN_WIDTH + (j + 1) * GATE_PITCH for j in range(self.fingers + 1))

    @property
    def source_xs(self) -> tuple[int, ...]:
        return self.sd_xs[0::2]

    @property
    def drain_xs(self) -> tuple[int, ...]:
        return self.sd_xs[1::2]

    @property
    def gate_xs(self) -> tuple[int, ...]:
        first = TAP_COLUMN_WIDTH + GATE_PITCH + GATE_PITCH // 2
        return tuple(first + i * GATE_PITCH for i in range(self.fingers))

    @property
    def fin_grid_ys(self) -> tuple[int, ...]:
        """Bottom Y of every drawn FIN stripe (centres at ``13.5 + 27*k`` nm)."""
        return tuple(ACTIVE_ENC + k * FIN_PITCH for k in range(self.height_nm // FIN_PITCH))

    @property
    def active_span(self) -> tuple[int, int]:
        hi = self.height_nm - SELECT_Y_ENC
        return hi - self.fins * FIN_PITCH, hi

    @property
    def slpn_y(self) -> int:
        return _SLPN_Y

    @property
    def vvdd_ys(self) -> tuple[int, ...]:
        """Parallel horizontal M2 track Y positions (nm) for low-R ``VVDD`` collection."""
        act_lo, act_hi = self.active_span
        y_hi = min(act_hi - 63, self.height_nm - 90)
        y_lo = max(act_lo + 45, self.slpn_y + 99)
        if y_lo > y_hi:
            mid = (act_lo + act_hi) // 2
            return (mid,)
        # Place up to 3 evenly spaced tracks on a 108 nm (3 x 36 nm M2) pitch.
        ys: list[int] = []
        y = y_hi
        while y >= y_lo:
            ys.append(y)
            y -= 108
        return tuple(reversed(ys))


@dataclass(frozen=True)
class PgHeaderCell:
    """Built PMOS power-gating sleep header cell and metadata."""

    cell: Any
    spec: PgHeaderSpec
    width_nm: int
    height_nm: int
    netlist: str
    pins: tuple[str, ...]
    total_fins: int


def pg_header_netlist(
    spec: PgHeaderSpec | None = None,
    *,
    name: str | None = None,
    include_end: bool = True,
) -> str:
    """CDL subcircuit for ``sram6t_hd_pg_header`` (``VDD -> VVDD``, active-low ``SLPN``)."""
    spec = spec or PgHeaderSpec()
    subckt = name or spec.name
    lines = [
        "* ASAP7 RVT PMOS power-gating sleep header: VDD -> VVDD, active-low SLPN",
        f".SUBCKT {subckt} {' '.join(spec.pins)}",
    ]
    for i in range(spec.fingers):
        lines.append(
            f"MP{i} VVDD SLPN VDD VDD {spec.pmos_model} nfin={spec.fins} l={GATE_WIDTH}n nf=1 m=1"
        )
    lines.append(f".ENDS {subckt}")
    if include_end:
        lines.append(".END")
    return "\n".join(lines) + "\n"


def build_pg_header(
    library: Any,
    spec: PgHeaderSpec | None = None,
    *,
    name: str | None = None,
    draw_pin_labels: bool = True,
) -> PgHeaderCell:
    """Build (or retrieve cached) ``sram6t_hd_pg_header`` in ``library`` (um units)."""
    spec = spec or PgHeaderSpec()
    cell_name = name or spec.name
    w, h = spec.width_nm, spec.height_nm
    cdl = pg_header_netlist(spec, name=cell_name)

    cached = _find_cached_cell(
        library,
        cell_name,
        w,
        h,
        vt=spec.vt,
        expected_device_fins=spec.fins,
    )
    if cached is not None:
        return PgHeaderCell(cached, spec, w, h, cdl, spec.pins, spec.total_fins)

    cell = library.new_cell(cell_name)

    # 1. Continuous N-well across the entire cell + N+ tap / P+ device implants.
    _box_nm(cell, "NWELL", 0, 0, w, h)
    _box_nm(cell, "NSELECT", 0, 0, TAP_COLUMN_WIDTH, h)
    _box_nm(cell, "PSELECT", TAP_COLUMN_WIDTH, 0, w, h)
    if vt_layer := VT_LAYERS[spec.vt]:
        _box_nm(cell, vt_layer, TAP_COLUMN_WIDTH, 0, w, h)

    # 2. Manufacturing FIN (13.5 + 27*k nm centres) and GATE grids.
    for y_fin in spec.fin_grid_ys:
        _box_nm(cell, "FIN", 0, y_fin, w, y_fin + FIN_WIDTH)
    for x_gate in range(GATE_PITCH // 2, w, GATE_PITCH):
        _box_nm(
            cell,
            "GATE",
            x_gate - _HALF_GATE,
            -POLY_OVERHANG,
            x_gate + _HALF_GATE,
            h + POLY_OVERHANG,
        )

    # 3. Gate cuts on bottom (0) and top (h) boundaries.
    half_cut = DEVICE_GATE_CUT_HEIGHT / 2.0
    for y_cut in (0, h):
        _box_nm(cell, "GATE_CUT", 0, y_cut - half_cut, w, y_cut + half_cut)

    # 4. Always-on VDD supply rail along the top boundary (y = h) on LIG, M1, and inset M2.
    _box_nm(cell, "LIG", 0, h - _HALF_RAIL, w, h + _HALF_RAIL)
    _box_nm(cell, "M1", 0, h - _HALF_M1, w, h + _HALF_M1)
    _box_nm(cell, "M2", _M2_EDGE_INSET, h - _HALF_M1, w - _M2_EDGE_INSET, h + _HALF_M1)

    act_lo, act_hi = spec.active_span

    # 5. Integrated N-well body tap at x = 54 nm tied to always-on VDD rail (y = h).
    x_tap = GATE_PITCH
    half_tap = TAP_ACTIVE_WIDTH / 2.0
    _box_nm(cell, "ACTIVE", x_tap - half_tap, act_lo, x_tap + half_tap, act_hi)
    _box_nm(cell, "SDT", x_tap - _HALF_SD, act_lo, x_tap + _HALF_SD, act_hi)
    _box_nm(cell, "LISD", x_tap - _HALF_SD, act_lo, x_tap + _HALF_SD, h)
    _via_nm(cell, "V0", x_tap, h)
    _via_nm(cell, "V1", x_tap, h)

    # 6. Multi-finger PMOS ACTIVE, alternating VDD sources (even) and VVDD drains (odd).
    _box_nm(cell, "ACTIVE", TAP_COLUMN_WIDTH + SELECT_X_ENC, act_lo, w - SELECT_X_ENC, act_hi)
    vvdd_ys = spec.vvdd_ys
    sd_xs = spec.sd_xs
    for idx, x_sd in enumerate(sd_xs):
        _box_nm(cell, "SDT", x_sd - _HALF_SD, act_lo, x_sd + _HALF_SD, act_hi)
        if idx % 2 == 0:
            # Source -> always-on VDD rail.
            _box_nm(cell, "LISD", x_sd - _HALF_SD, act_lo, x_sd + _HALF_SD, h)
            _via_nm(cell, "V0", x_sd, h)
            if idx % 4 == 0 or idx == len(sd_xs) - 1:
                _via_nm(cell, "V1", x_sd, h)
        else:
            # Drain -> vertical M1 bar stitching parallel V0/V1 contacts to VVDD M2 rails.
            _box_nm(cell, "LISD", x_sd - _HALF_SD, act_lo, x_sd + _HALF_SD, act_hi)
            _box_nm(
                cell,
                "M1",
                x_sd - _HALF_M1,
                vvdd_ys[0] - _M1_CAP,
                x_sd + _HALF_M1,
                vvdd_ys[-1] + _M1_CAP,
            )
            for y_v in vvdd_ys:
                _via_nm(cell, "V0", x_sd, y_v)
                _via_nm(cell, "V1", x_sd, y_v)

    # Parallel inset M2 rails for VVDD + internal vertical M3 bars joining them.
    for y_v in vvdd_ys:
        _box_nm(cell, "M2", _M2_EDGE_INSET, y_v - _HALF_M1, w - _M2_EDGE_INSET, y_v + _HALF_M1)
    if len(vvdd_ys) > 1:
        m3_lo = vvdd_ys[0] - _M3_END_CAP
        m3_hi = vvdd_ys[-1] + _M3_END_CAP
        if m3_hi - m3_lo < _MIN_M3_BAR_LEN:
            mid = (m3_lo + m3_hi) / 2.0
            m3_lo, m3_hi = mid - _MIN_M3_BAR_LEN / 2.0, mid + _MIN_M3_BAR_LEN / 2.0
        for x_m3 in dict.fromkeys((spec.drain_xs[0], spec.drain_xs[-1])):
            _box_nm(cell, "M3", x_m3 - _HALF_M1, m3_lo, x_m3 + _HALF_M1, m3_hi)
            for y_v in vvdd_ys:
                _via_nm(cell, "V2", x_m3, y_v)

    # 7. Active-low SLPN gate strap below ACTIVE (y = 81 nm) on LIG -> M1 -> M2.
    y_slpn = spec.slpn_y
    gate_xs = spec.gate_xs
    half_glig = GATE_LIG_HEIGHT / 2.0
    _box_nm(
        cell,
        "LIG",
        gate_xs[0] - _HALF_GATE - LIG_GATE_EXTENSION,
        y_slpn - half_glig,
        gate_xs[-1] + _HALF_GATE + LIG_GATE_EXTENSION,
        y_slpn + half_glig,
    )
    for x_g in gate_xs[0 :: spec.gate_contact_pitch]:
        _via_nm(cell, "V0", x_g, y_slpn)
        _box_nm(cell, "M1", x_g - _HALF_M1, y_slpn - _M1_CAP, x_g + _HALF_M1, y_slpn + _M1_CAP)
        _via_nm(cell, "V1", x_g, y_slpn)
    _box_nm(cell, "M2", _M2_EDGE_INSET, y_slpn - _HALF_M1, w - _M2_EDGE_INSET, y_slpn + _HALF_M1)

    if draw_pin_labels:
        _label_nm(cell, "VDD", "M2", w / 2.0, h)
        _label_nm(cell, "VVDD", "M2", w / 2.0, vvdd_ys[len(vvdd_ys) // 2])
        _label_nm(cell, "SLPN", "M2", w / 2.0, y_slpn)
    _box_nm(cell, "BOUNDARY", 0, 0, w, h)
    return PgHeaderCell(cell, spec, w, h, cdl, spec.pins, spec.total_fins)


@dataclass(frozen=True)
class WingPgHeaderArray:
    """Tiled multi-row PMOS sleep header array (FEOL + M1-M3 only; M4/M5 free)."""

    cell: Any
    tile: PgHeaderCell
    cols: int
    rows: int
    width_nm: int
    height_nm: int
    netlist: str
    pins: tuple[str, ...]
    total_fins: int


def build_wing_pg_header_array(
    library: Any,
    width_nm: int,
    height_nm: int,
    *,
    name: str | None = None,
    cell_spec: PgHeaderSpec | None = None,
    start_flipped: bool = False,
    m3_strap_pitch_cols: int = 2,
) -> WingPgHeaderArray:
    """Tile ``sram6t_hd_pg_header`` across a wing pocket with M3 rail stitching.

    Alternating rows flip vertically to share always-on ``VDD`` rails and merge
    into one continuous ``NWELL``.  Vertical ``M3`` straps tie ``VDD``,
    ``VVDD``, and ``SLPN`` across all rows while leaving M4 and M5 completely clear.
    """
    gdstk = require_gdstk()
    spec = cell_spec or PgHeaderSpec()
    tile_w, tile_h = spec.width_nm, spec.height_nm
    if width_nm < tile_w or height_nm < tile_h:
        raise ValueError(
            f"wing pocket {width_nm}x{height_nm} nm is smaller than one "
            f"{spec.name} tile ({tile_w}x{tile_h} nm)"
        )
    if m3_strap_pitch_cols < 1:
        raise ValueError(f"m3_strap_pitch_cols must be >= 1, got {m3_strap_pitch_cols}")

    cols = width_nm // tile_w
    rows = height_nm // tile_h
    actual_w = cols * tile_w
    actual_h = rows * tile_h
    tile = build_pg_header(library, spec)
    array_name = name or f"sram6t_hd_wing_pg_header_{cols}x{rows}"
    cell = library.new_cell(array_name)

    vdd_ys: set[int] = set()
    vvdd_ys: list[int] = []
    slpn_ys: list[int] = []
    for r in range(rows):
        flip = (r % 2 == 1) ^ start_flipped
        y_ref = (r + 1) * tile_h if flip else r * tile_h
        for c in range(cols):
            cell.add(
                gdstk.Reference(
                    tile.cell,
                    origin=(_um(c * tile_w), _um(y_ref)),
                    x_reflection=flip,
                )
            )
        if flip:
            vdd_ys.add(r * tile_h)
            slpn_ys.append((r + 1) * tile_h - spec.slpn_y)
            vvdd_ys.extend((r + 1) * tile_h - y for y in spec.vvdd_ys)
        else:
            vdd_ys.add((r + 1) * tile_h)
            slpn_ys.append(r * tile_h + spec.slpn_y)
            vvdd_ys.extend(r * tile_h + y for y in spec.vvdd_ys)

    sorted_vdd = sorted(vdd_ys)
    sorted_vvdd = sorted(vvdd_ys)
    sorted_slpn = sorted(slpn_ys)

    # Join horizontal M2 rails continuously across all tiled columns (inset at outer edges).
    for y_m2 in (*sorted_vdd, *sorted_vvdd, *sorted_slpn):
        _box_nm(
            cell,
            "M2",
            _M2_EDGE_INSET,
            y_m2 - _HALF_M1,
            actual_w - _M2_EDGE_INSET,
            y_m2 + _HALF_M1,
        )

    strap_cols = sorted({0, *range(0, cols, m3_strap_pitch_cols), cols - 1})
    x_vdd_first = GATE_PITCH
    x_slpn_first = TAP_COLUMN_WIDTH + GATE_PITCH
    x_vvdd_first = spec.drain_xs[0]

    for c in strap_cols:
        x_base = c * tile_w
        # Always-on VDD M3 strap over N-well tap column (+54 nm).
        x_vdd = x_base + GATE_PITCH
        _box_nm(cell, "M3", x_vdd - _HALF_M1, -_M3_END_CAP, x_vdd + _HALF_M1, actual_h + _M3_END_CAP)
        for y in sorted_vdd:
            _via_nm(cell, "V2", x_vdd, y)

        # Active-low SLPN M3 strap over first source column (+162 nm; 108 nm from VDD, 54 nm from VVDD).
        x_slpn = x_base + TAP_COLUMN_WIDTH + GATE_PITCH
        _box_nm(
            cell, "M3", x_slpn - _HALF_M1, -_M3_END_CAP, x_slpn + _HALF_M1, actual_h + _M3_END_CAP
        )
        for y in sorted_slpn:
            _via_nm(cell, "V2", x_slpn, y)

        # Virtual VVDD M3 strap(s) aligned with the tile's own VVDD drain M3 bars.
        for x_local in dict.fromkeys((spec.drain_xs[0], spec.drain_xs[-1])):
            x_vvdd = x_base + x_local
            _box_nm(
                cell,
                "M3",
                x_vvdd - _HALF_M1,
                -_M3_END_CAP,
                x_vvdd + _HALF_M1,
                actual_h + _M3_END_CAP,
            )
            for y in sorted_vvdd:
                _via_nm(cell, "V2", x_vvdd, y)

    _label_nm(cell, "VDD", "M3", x_vdd_first, actual_h / 2.0)
    _label_nm(cell, "SLPN", "M3", x_slpn_first, actual_h / 2.0)
    _label_nm(cell, "VVDD", "M3", x_vvdd_first, actual_h / 2.0)
    _box_nm(cell, "BOUNDARY", 0, 0, actual_w, actual_h)

    leaf_cdl = pg_header_netlist(spec, name=tile.cell.name, include_end=False).rstrip()
    insts = [
        f"XPG_{r}_{c} VDD VVDD SLPN {tile.cell.name}"
        for r in range(rows)
        for c in range(cols)
    ]
    netlist = "\n".join(
        [
            leaf_cdl,
            f".SUBCKT {array_name} VDD VVDD SLPN",
            *insts,
            f".ENDS {array_name}",
            ".END",
            "",
        ]
    )

    return WingPgHeaderArray(
        cell=cell,
        tile=tile,
        cols=cols,
        rows=rows,
        width_nm=actual_w,
        height_nm=actual_h,
        netlist=netlist,
        pins=spec.pins,
        total_fins=cols * rows * spec.total_fins,
    )
