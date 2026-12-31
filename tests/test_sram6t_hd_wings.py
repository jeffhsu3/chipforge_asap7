"""Unit, DRC (`gdscheck`), and LVS (`gdsbend`, `tie_bodies=False`) verification
for `chipforge_asap7.sram6t_hd.wing_blocks`:

- Dense ASAP7 RVT MOSCAP tile (`sram6t_hd_decap_cell`) and wing array builder
  (`build_wing_decap_array`) with integrated body taps, split-poly MOSCAP
  wiring (zero 4-terminal shorted transistors), M4/M5 clearance, and supply
  strap tying.
- Opt-in PMOS power-gating sleep header (`sram6t_hd_pg_header`) and tiled
  header array (`build_wing_pg_header_array`), M1-M3 only.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import gdstk
import pytest

from chipforge_asap7.devices.gate_row import Gate, GateRowSpec
from chipforge_asap7.devices.rom_timing import CORNERS
from chipforge_asap7.devices.sizing import LogicalEffortModel
from chipforge_asap7.devices.spice import _osdi_command_path, translate_asap7_model
from chipforge_asap7.layout.grid import FIN_PITCH
from chipforge_asap7.layout.layers import LAYERS
from chipforge_asap7.layout.transform import rect
from chipforge_asap7.sram1r1w.macro_bench import _osdi_netlist
from chipforge_asap7.sram6t_hd.supply import straps, tie_band
from chipforge_asap7.sram6t_hd.wing_blocks import (
    BAND_HEIGHT_NM,
    DECAP_FF_PER_FIN,
    DEFAULT_DECAP_FINGERS,
    DEFAULT_DECAP_FINS,
    DEFAULT_PG_FINGERS,
    DEFAULT_PG_FINS,
    ROW_HEIGHT_NM,
    UPPER_METAL_LAYERS,
    DecapCellSpec,
    PgHeaderSpec,
    build_decap_cell,
    build_pg_header,
    build_wing_decap_array,
    build_wing_pg_header_array,
    decap_netlist,
    estimate_wing_decap,
    pg_header_netlist,
)
from chipforge_asap7.verification.drc import find_gdscheck, run_drc
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_engine import gdsbend_root

FIN_LAYER = LAYERS["FIN"]["layer"]
M4_LAYER = LAYERS["M4"]["layer"]
M5_LAYER = LAYERS["M5"]["layer"]
BOUNDARY_LAYER = LAYERS["BOUNDARY"]["layer"]


def _new_lib() -> gdstk.Library:
    return gdstk.Library(unit=1e-6, precision=2.5e-10)


def _used_layers(cell: gdstk.Cell) -> set[int]:
    layers = {p.layer for p in cell.get_polygons(depth=None)}
    layers |= {lb.layer for lb in cell.get_labels(depth=None)}
    return layers


def _assert_no_upper_metals(cell: gdstk.Cell) -> None:
    hit = _used_layers(cell) & UPPER_METAL_LAYERS
    assert not hit, f"{cell.name} uses forbidden upper metal/via layers: {sorted(hit)}"


def _assert_canonical_fin_grid(cell: gdstk.Cell) -> None:
    centers = sorted(
        {
            round((p.bounding_box()[0][1] + p.bounding_box()[1][1]) / 2.0 * 1000.0, 2)
            for p in cell.get_polygons(depth=None)
            if p.layer == FIN_LAYER
        }
    )
    assert centers, f"{cell.name} has no FIN shapes"
    phases = {round(c % FIN_PITCH, 2) for c in centers}
    assert phases == {13.5}, f"{cell.name} FIN centres off 13.5+27k nm grid: {phases}"


def _parse_mos_devices(cdl: str) -> list[tuple[str, str, str, str, str, str]]:
    """Return ``(name, d, g, s, b, model)`` for every ``M*`` line in ``cdl``."""
    out = []
    for line in cdl.splitlines():
        tokens = line.split()
        if tokens and tokens[0].startswith("M"):
            out.append((tokens[0], tokens[1], tokens[2], tokens[3], tokens[4], tokens[5]))
    return out


@pytest.fixture
def require_gdscheck(external_tool):
    try:
        return find_gdscheck()
    except FileNotFoundError:
        external_tool(False, "gdscheck is not installed")


@pytest.fixture
def require_gdsbend(external_tool):
    root = gdsbend_root()
    external_tool(root is not None, "gdsbend checkout is missing")
    return root


# ── Unit & Contract Tests ─────────────────────────────────────────────────────
def test_decap_spec_matches_gate_row_grid_and_netlist_is_spice_safe():
    """MOSCAP cell matches GateRowSpec height/fin grid and has zero 4-terminal shorted FETs."""
    ref_row = GateRowSpec((Gate("Y", "inv", ("A",)),), inputs=("A",), outputs=("Y",), tap=True)
    spec = DecapCellSpec()
    assert spec.name == "sram6t_hd_decap_cell"
    assert spec.height_nm == ref_row.height == ROW_HEIGHT_NM == 486
    assert (spec.band_height, spec.band_height) == ref_row.band_height == (BAND_HEIGHT_NM, BAND_HEIGHT_NM)
    assert spec.fins == DEFAULT_DECAP_FINS == 6
    assert spec.fingers == DEFAULT_DECAP_FINGERS == 16
    assert spec.width_nm == 1080
    assert spec.total_fins == 192

    # BSIM-CMG 107 inversion capacitance per corner (0.0660 fF/fin TT -> 12.67 fF/tile, 24.1 fF/um^2).
    model = LogicalEffortModel()
    assert spec.capacitance_fF() == pytest.approx(192 * DECAP_FF_PER_FIN["tt"])
    assert spec.capacitance_fF(model) == pytest.approx(192 * DECAP_FF_PER_FIN["tt"])
    assert spec.capacitance_fF(corner="ss") < spec.capacitance_fF(corner="tt") < spec.capacitance_fF(corner="ff")
    assert spec.capacitance_density_fF_per_um2() == pytest.approx(
        192 * DECAP_FF_PER_FIN["tt"] / (1.080 * 0.486)
    )
    assert spec.capacitance_density_fF_per_um2() > 24.0

    # CDL electrical contract: G_n=VDD, S=D=B=VSS; G_p=VSS, S=D=B=VDD; zero shorted FETs.
    cdl = decap_netlist(spec)
    assert ".SUBCKT sram6t_hd_decap_cell VDD VSS" in cdl
    devices = _parse_mos_devices(cdl)
    assert len(devices) == 2 * spec.fingers
    for name, d, g, s, b, mod in devices:
        assert len({d, g, s, b}) == 2, f"{name} shorts all 4 terminals to one net!"
        if mod == "nmos_rvt":
            assert (d, g, s, b) == ("VSS", "VDD", "VSS", "VSS")
        elif mod == "pmos_rvt":
            assert (d, g, s, b) == ("VDD", "VSS", "VDD", "VDD")
        else:
            pytest.fail(f"unexpected device model {mod!r}")

    lib = _new_lib()
    tile = build_decap_cell(lib, spec)
    assert tile.cell.name == "sram6t_hd_decap_cell"
    assert (tile.width_nm, tile.height_nm) == (1080, 486)
    _assert_no_upper_metals(tile.cell)
    _assert_canonical_fin_grid(tile.cell)

    # Caching: identical spec returns cached master; mismatched size/fins/vt/pitch raises (M3).
    tile2 = build_decap_cell(lib, spec)
    assert tile2.cell is tile.cell
    for mismatched in (
        DecapCellSpec(fingers=8, name=spec.name),
        DecapCellSpec(fins=4, name=spec.name),
        DecapCellSpec(fins=4, vt="lvt", name=spec.name),
        DecapCellSpec(vt="lvt", name=spec.name),
        DecapCellSpec(gate_contact_pitch=8, name=spec.name),
    ):
        with pytest.raises(ValueError, match="already exists"):
            build_decap_cell(lib, mismatched)


def test_decap_spec_validation():
    with pytest.raises(ValueError, match="vt"):
        DecapCellSpec(vt="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="band_height"):
        DecapCellSpec(band_height=200)
    with pytest.raises(ValueError, match="fins"):
        DecapCellSpec(fins=7)
    with pytest.raises(ValueError, match="fingers"):
        DecapCellSpec(fingers=5)
    with pytest.raises(ValueError, match="gate_contact_pitch"):
        DecapCellSpec(gate_contact_pitch=2)


def test_pg_header_spec_and_netlist_contract():
    """PMOS sleep header matches 486 nm row grid, exposes VDD/VVDD/SLPN, M1-M3 only."""
    spec = PgHeaderSpec()
    assert spec.name == "sram6t_hd_pg_header"
    assert spec.fins == DEFAULT_PG_FINS == 12
    assert spec.fingers == DEFAULT_PG_FINGERS == 16
    assert (spec.width_nm, spec.height_nm) == (1080, 486)
    assert spec.total_fins == 192
    assert spec.pins == ("VDD", "VVDD", "SLPN")
    assert len(spec.vvdd_ys) == 3

    cdl = pg_header_netlist(spec)
    assert ".SUBCKT sram6t_hd_pg_header VDD VVDD SLPN" in cdl
    devices = _parse_mos_devices(cdl)
    assert len(devices) == spec.fingers
    for name, d, g, s, b, mod in devices:
        assert mod == "pmos_rvt"
        assert (d, g, s, b) == ("VVDD", "SLPN", "VDD", "VDD")
        assert len({d, g, s, b}) == 3, f"{name} has shorted terminals!"

    lib = _new_lib()
    hdr = build_pg_header(lib, spec)
    assert hdr.cell.name == "sram6t_hd_pg_header"
    _assert_no_upper_metals(hdr.cell)
    _assert_canonical_fin_grid(hdr.cell)
    assert build_pg_header(lib, spec).cell is hdr.cell
    for mismatched in (
        PgHeaderSpec(fingers=8, name=spec.name),
        PgHeaderSpec(fins=8, name=spec.name),
        PgHeaderSpec(vt="lvt", name=spec.name),
    ):
        with pytest.raises(ValueError, match="already exists"):
            build_pg_header(lib, mismatched)

    with pytest.raises(ValueError, match="fins"):
        PgHeaderSpec(fins=13)
    with pytest.raises(ValueError, match="fingers"):
        PgHeaderSpec(fingers=3)


def test_wing_decap_estimation_and_64kib_capacity():
    """Verify tiling math, fill ratios, and 64 KiB left+right wing total capacitance."""
    # Single 43.8 um x 10.0 um wing (representative compacted 64 KiB half-wing pocket).
    est = estimate_wing_decap(43_800, 10_000)
    assert (est.cols, est.rows) == (40, 20)
    assert (est.width_nm, est.height_nm) == (43_200, 9_720)
    assert est.fill_ratio > 0.95
    assert est.cap_density_fF_per_um2 == pytest.approx(
        192 * DECAP_FF_PER_FIN["tt"] / (1.080 * 0.486), rel=1e-4
    )
    # Two symmetric wings (left + right) yield > 20 pF at BSIM-CMG 107 TT inversion cap.
    assert 2.0 * est.cap_pF > 20.0

    with pytest.raises(ValueError, match="smaller than one"):
        estimate_wing_decap(500, 1000)
    with pytest.raises(ValueError, match="smaller than one"):
        estimate_wing_decap(2000, 400)

    lib = _new_lib()
    wing = build_wing_decap_array(lib, 3_500, 2_000)
    assert (wing.cols, wing.rows) == (3, 4)
    assert (wing.width_nm, wing.height_nm) == (3_240, 1_944)
    assert wing.total_fins == 3 * 4 * 192
    assert wing.cap_fF == pytest.approx(wing.total_fins * DECAP_FF_PER_FIN["tt"])
    assert wing.cap_pF == pytest.approx(wing.cap_fF / 1000.0)
    _assert_no_upper_metals(wing.cell)
    _assert_canonical_fin_grid(wing.cell)


# ── gdscheck ASAP7 Main-Suite DRC Tests ───────────────────────────────────────
@pytest.mark.parametrize(
    ("fins", "fingers", "vt"),
    [
        (4, 4, "rvt"),
        (5, 12, "rvt"),
        (6, 16, "rvt"),
        (6, 20, "rvt"),
        (6, 16, "lvt"),
    ],
)
def test_decap_cell_is_gdscheck_drc_clean(
    tmp_path: Path, fins: int, fingers: int, vt: str, require_gdscheck
):
    lib = _new_lib()
    spec = DecapCellSpec(fins=fins, fingers=fingers, vt=vt, name=f"decap_{fins}f_{fingers}_{vt}")  # type: ignore[arg-type]
    tile = build_decap_cell(lib, spec)
    _assert_no_upper_metals(tile.cell)
    gds = tmp_path / f"{spec.name}.gds"
    lib.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=tile.cell.name)
    assert not viols, f"{spec.name} DRC violations: {dict(Counter(v.category for v in viols))}"


@pytest.mark.parametrize(
    ("width_nm", "height_nm", "start_flipped"),
    [
        (1_080, 486, False),
        (2_160, 486, False),
        (1_080, 972, False),
        (3_240, 1_944, False),
        (3_240, 1_944, True),
        # > 30 um wide (36.72 um) proves integrated body taps satisfy ACTIVE.LUP.1 at any width.
        (36_720, 1_944, False),
    ],
)
def test_wing_decap_array_is_gdscheck_drc_clean(
    tmp_path: Path, width_nm: int, height_nm: int, start_flipped: bool, require_gdscheck
):
    lib = _new_lib()
    tag = f"wing_{width_nm}x{height_nm}_{'f' if start_flipped else 'n'}"
    wing = build_wing_decap_array(
        lib, width_nm, height_nm, name=tag, start_flipped=start_flipped
    )
    _assert_no_upper_metals(wing.cell)
    _assert_canonical_fin_grid(wing.cell)
    gds = tmp_path / f"{tag}.gds"
    lib.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=wing.cell.name)
    assert not viols, f"{tag} DRC violations: {dict(Counter(v.category for v in viols))}"


def test_wing_decap_array_supply_strap_ties_and_m4_m5_passthrough_drc(
    tmp_path: Path, require_gdscheck
):
    """Verify macro strap ties, `tie_band` integration, and unobstructed M4/M5 fly-over."""
    # Case 1: direct supply_straps tying on both left-wing and right-wing geometries.
    band_straps = straps(-108, 115_830)
    for side, origin_x in [("left", 54), ("right", 115_830 - 162 - 4_320)]:
        lib = _new_lib()
        wing = build_wing_decap_array(
            lib,
            4_320,
            1_944,
            name=f"wing_tied_{side}",
            supply_straps=band_straps,
            origin_x_nm=origin_x,
        )
        _assert_no_upper_metals(wing.cell)
        gds = tmp_path / f"wing_tied_{side}.gds"
        lib.write_gds(str(gds))
        viols = run_drc(gds, tmp_path / f"drc_{side}", cell_name=wing.cell.name)
        assert not viols, f"tied {side} wing DRC: {dict(Counter(v.category for v in viols))}"

    # Case 2: M4 horizontal trunks + M5 vertical PS risers flying directly over the wing,
    # plus `sram6t_hd.supply.tie_band` tying every M1 rail to macro edge M3/M5 straps.
    lib = _new_lib()
    wing = build_wing_decap_array(lib, 5_400, 2_916, name="wing_flyover_core")
    top = lib.new_cell("wing_flyover_top")
    x_left, x_right = -108, 5_400 + 324
    origin_x = 54
    top.add(gdstk.Reference(wing.cell, origin=(origin_x / 1000.0, 0.0)))

    # Add horizontal M4 input trunks (12 + 48*k nm, 0 mod 24 x-grid) right over the decap.
    for k in range(4, 56, 3):
        y = 12 + 48 * k
        rect(top, (0.096, (y - 12) / 1000.0, (x_right - 48) / 1000.0, (y + 12) / 1000.0), M4_LAYER)

    # Add vertical M5 PS lines (12 + 48*k nm) right over the decap.
    for k in range(6, 110, 4):
        x = 12 + 48 * k
        rect(top, ((x - 12) / 1000.0, -0.036, (x + 12) / 1000.0, (wing.height_nm + 36) / 1000.0), M5_LAYER)

    # Tie M1 rails to edge supply straps via `tie_band` + draw full-height edge M5 straps.
    s = straps(x_left, x_right)
    untied = tie_band(top, lib, s, (x_left, 0, x_right, wing.height_nm))
    assert untied == [], f"tie_band left untied wing rails: {untied}"
    for side_straps in s.values():
        for x_s in side_straps.values():
            rect(top, ((x_s - 12) / 1000.0, -0.036, (x_s + 12) / 1000.0, (wing.height_nm + 36) / 1000.0), M5_LAYER)
    rect(top, (x_left / 1000.0, 0.0, x_right / 1000.0, wing.height_nm / 1000.0), BOUNDARY_LAYER)

    gds = tmp_path / "wing_flyover.gds"
    lib.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc_flyover", cell_name=top.name)
    assert not viols, f"M4/M5 fly-over DRC: {dict(Counter(v.category for v in viols))}"


@pytest.mark.parametrize(
    ("fins", "fingers", "vt"),
    [
        (6, 2, "rvt"),
        (8, 8, "rvt"),
        (12, 16, "rvt"),
        (12, 16, "lvt"),
    ],
)
def test_pg_header_is_gdscheck_drc_clean(
    tmp_path: Path, fins: int, fingers: int, vt: str, require_gdscheck
):
    lib = _new_lib()
    spec = PgHeaderSpec(fins=fins, fingers=fingers, vt=vt, name=f"pg_{fins}f_{fingers}_{vt}")  # type: ignore[arg-type]
    hdr = build_pg_header(lib, spec)
    _assert_no_upper_metals(hdr.cell)
    _assert_canonical_fin_grid(hdr.cell)
    gds = tmp_path / f"{spec.name}.gds"
    lib.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=hdr.cell.name)
    assert not viols, f"{spec.name} DRC violations: {dict(Counter(v.category for v in viols))}"


@pytest.mark.parametrize(
    ("width_nm", "height_nm", "start_flipped"),
    [
        (1_080, 486, False),
        (2_160, 972, False),
        (4_320, 1_458, True),
    ],
)
def test_wing_pg_header_array_is_gdscheck_drc_clean(
    tmp_path: Path, width_nm: int, height_nm: int, start_flipped: bool, require_gdscheck
):
    lib = _new_lib()
    tag = f"pg_arr_{width_nm}x{height_nm}_{'f' if start_flipped else 'n'}"
    arr = build_wing_pg_header_array(
        lib, width_nm, height_nm, name=tag, start_flipped=start_flipped
    )
    _assert_no_upper_metals(arr.cell)
    _assert_canonical_fin_grid(arr.cell)
    gds = tmp_path / f"{tag}.gds"
    lib.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=arr.cell.name)
    assert not viols, f"{tag} DRC violations: {dict(Counter(v.category for v in viols))}"


# ── gdsbend Native LVS Tests (tie_bodies=False, CHIPFORGE_LVS_FALLBACK=fail) ──
@pytest.mark.parametrize(("fins", "fingers"), [(5, 8), (6, 16)])
def test_decap_cell_matches_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fins: int,
    fingers: int,
    require_gdsbend,
):
    """Standalone MOSCAP cell passes native gdsbend LVS with physical body ties."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    lib = _new_lib()
    spec = DecapCellSpec(fins=fins, fingers=fingers)
    tile = build_decap_cell(lib, spec)
    gds = tmp_path / f"decap_{fins}f_{fingers}.gds"
    cdl = tmp_path / f"decap_{fins}f_{fingers}.cdl"
    lib.write_gds(str(gds))
    cdl.write_text(tile.netlist)

    out_dir = tmp_path / "lvs"
    res = run_lvs(
        gds,
        cdl,
        out_dir,
        cell_name=tile.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert (out_dir / "layout.gdsbend.json").is_file()
    assert res.matched, f"decap gdsbend LVS mismatch: {res.summary}"

    # Negative check: mismatched fin count must fail LVS.
    bad_cdl = tmp_path / "bad.cdl"
    bad_cdl.write_text(decap_netlist(DecapCellSpec(fins=fins - 1, fingers=fingers, name=spec.name)))
    bad = run_lvs(
        gds,
        bad_cdl,
        tmp_path / "lvs_bad",
        cell_name=tile.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert not bad.matched


@pytest.mark.parametrize(
    ("width_nm", "height_nm", "start_flipped", "with_straps"),
    [
        (1_080, 486, False, False),
        (2_160, 486, False, False),
        (1_080, 972, False, False),
        (3_240, 1_944, False, False),
        (3_240, 1_944, True, False),
        (4_320, 1_944, False, True),
    ],
)
def test_wing_decap_array_matches_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    width_nm: int,
    height_nm: int,
    start_flipped: bool,
    with_straps: bool,
    require_gdsbend,
):
    """Tiled wing decap array (with and without external strap ties) passes native gdsbend LVS."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    lib = _new_lib()
    supply = straps(-108, 115_830)["left"] if with_straps else None
    wing = build_wing_decap_array(
        lib,
        width_nm,
        height_nm,
        start_flipped=start_flipped,
        supply_straps=supply,
        origin_x_nm=54 if with_straps else 0,
    )
    gds = tmp_path / f"{wing.cell.name}.gds"
    cdl = tmp_path / f"{wing.cell.name}.cdl"
    lib.write_gds(str(gds))
    cdl.write_text(wing.netlist)

    out_dir = tmp_path / "lvs"
    res = run_lvs(
        gds,
        cdl,
        out_dir,
        cell_name=wing.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert (out_dir / "layout.gdsbend.json").is_file()
    assert res.matched, f"{wing.cell.name} gdsbend LVS mismatch: {res.summary}"


@pytest.mark.parametrize(("fins", "fingers"), [(8, 4), (12, 16)])
def test_pg_header_matches_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fins: int,
    fingers: int,
    require_gdsbend,
):
    """Standalone PMOS sleep header passes native gdsbend LVS with physical N-well body tie."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    lib = _new_lib()
    spec = PgHeaderSpec(fins=fins, fingers=fingers)
    hdr = build_pg_header(lib, spec)
    gds = tmp_path / f"pg_{fins}f_{fingers}.gds"
    cdl = tmp_path / f"pg_{fins}f_{fingers}.cdl"
    lib.write_gds(str(gds))
    cdl.write_text(hdr.netlist)

    out_dir = tmp_path / "lvs"
    res = run_lvs(
        gds,
        cdl,
        out_dir,
        cell_name=hdr.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert (out_dir / "layout.gdsbend.json").is_file()
    assert res.matched, f"pg_header gdsbend LVS mismatch: {res.summary}"

    # Negative check: wrong finger count must fail LVS.
    bad_cdl = tmp_path / "bad_pg.cdl"
    bad_cdl.write_text(pg_header_netlist(PgHeaderSpec(fins=fins, fingers=fingers - 2, name=spec.name)))
    bad = run_lvs(
        gds,
        bad_cdl,
        tmp_path / "lvs_bad",
        cell_name=hdr.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert not bad.matched


@pytest.mark.parametrize(("width_nm", "height_nm", "start_flipped"), [(2_160, 972, False), (3_240, 1_458, True)])
def test_wing_pg_header_array_matches_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    width_nm: int,
    height_nm: int,
    start_flipped: bool,
    require_gdsbend,
):
    """Tiled PMOS sleep header array passes native gdsbend LVS (tie_bodies=False, 0 split ports)."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    lib = _new_lib()
    arr = build_wing_pg_header_array(lib, width_nm, height_nm, start_flipped=start_flipped)
    gds = tmp_path / f"{arr.cell.name}.gds"
    cdl = tmp_path / f"{arr.cell.name}.cdl"
    lib.write_gds(str(gds))
    cdl.write_text(arr.netlist)

    out_dir = tmp_path / "lvs"
    res = run_lvs(
        gds,
        cdl,
        out_dir,
        cell_name=arr.cell.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert (out_dir / "layout.gdsbend.json").is_file()
    assert res.matched, f"{arr.cell.name} gdsbend LVS mismatch: {res.summary}"


# ── Optional BSIM-CMG 107 -40 C SPICE Safety Check ────────────────────────────
def test_bsimcmg107_minus40c_spice_no_nan(tmp_path: Path):
    """Verify MOSCAP and PG header simulate cleanly in BSIM-CMG 107 at FF (-40 C) with zero NaN."""
    ngspice = shutil.which("ngspice")
    osdi_candidates = [
        *(
            [Path(os.environ["BSIMCMG107_OSDI"]).expanduser()]
            if os.environ.get("BSIMCMG107_OSDI")
            else []
        ),
        Path("build/bsimcmg107.osdi"),
        Path(__file__).resolve().parents[1] / "build/bsimcmg107.osdi",
    ]
    osdi = next((p for p in osdi_candidates if p.is_file()), None)
    if ngspice is None or osdi is None:
        pytest.skip("ngspice or build/bsimcmg107.osdi not available")

    corner = CORNERS["fast"]
    assert corner.temperature_c == -40
    raw = corner.model_card().read_text()
    mod = tmp_path / "fast.sp"
    mod.write_text(
        translate_asap7_model(raw, "nmos_rvt") + "\n" + translate_asap7_model(raw, "pmos_rvt")
    )
    osdi_cmd = _osdi_command_path(osdi)

    decap_osdi, _ = _osdi_netlist(decap_netlist(include_end=False))
    pg_osdi, _ = _osdi_netlist(pg_header_netlist(include_end=False))

    cir = tmp_path / "wings_ff_m40c.cir"
    cir.write_text(
        f"* Wing blocks BSIM-CMG 107 -40C check\n"
        f".temp {corner.temperature_c}\n"
        f'.include "{mod}"\n'
        f"{decap_osdi}\n"
        f"{pg_osdi}\n"
        f"Vdd vdd 0 DC {corner.vdd} PWL(0 {corner.vdd} 50p {corner.vdd} 150p {corner.vdd + 0.05} 300p {corner.vdd + 0.05})\n"
        f"Vss vss 0 DC 0\n"
        f"Vslp slpn 0 PWL(0 0 100p 0 120p {corner.vdd} 300p {corner.vdd})\n"
        f"Xdecap vdd vss sram6t_hd_decap_cell\n"
        f"Xpg vdd vvdd slpn sram6t_hd_pg_header\n"
        f"Rload vvdd 0 500\n"
        f"Cload vvdd 0 10f\n"
        f".end\n"
    )
    runner = tmp_path / "run.sp"
    runner.write_text(
        f"* runner\n"
        f".control\n"
        f"pre_osdi {osdi_cmd}\n"
        f"source {cir}\n"
        f"tran 2p 300p\n"
        f"meas tran v_on find v(vvdd) at=80p\n"
        f"meas tran v_off find v(vvdd) at=280p\n"
        f"print v_on v_off\n"
        f"quit\n"
        f".endc\n"
        f".end\n"
    )
    res = subprocess.run([ngspice, "-b", str(runner)], capture_output=True, text=True, check=False)
    output = res.stdout + "\n" + res.stderr
    assert res.returncode == 0, output
    assert "nan" not in output.lower(), f"NaN in BSIM-CMG 107 -40 C simulation:\n{output}"
    assert "v_on =" in output and "v_off =" in output
