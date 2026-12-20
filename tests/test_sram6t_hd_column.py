"""Tests for the 216 nm pitch-matched 6T 1:1:1 HD column IO spine, split column, DRC, gdsbend LVS, and SPICE."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from chipforge_asap7.layout.transform import edge_boundary
from chipforge_asap7.sram6t_hd import (
    M2_Y_216,
    ROW_216,
    ColumnSpec,
    SidewaysMux216Spec,
    SplitIoColumn216Spec,
    build_cell_library,
    build_column,
    build_sideways_mux_216,
    build_sideways_mux_216_group,
    build_split_io_column_216,
    column_netlist,
    column_pins,
    half_geometry,
    io_spec,
    sideways_mux_216_group_pins,
    spine_netlist,
    spine_pins,
)
from chipforge_asap7.sram6t_hd.column_bench import (
    DEFAULT_SEQUENCE,
    BenchTiming,
    _schedule,
    bench_spec,
)
from chipforge_asap7.verification.drc import drc_counts, find_gdscheck, run_drc
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_engine import gdsbend_root


@pytest.fixture(scope="module")
def cells():
    pytest.importorskip("gdstk")
    return build_cell_library()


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


def _write_gdstk_cell(cell, path: Path) -> Path:
    import gdstk

    lib = gdstk.Library(unit=1e-6, precision=2.5e-10)
    for dep in (cell, *cell.dependencies(True)):
        lib.add(dep)
    lib.write_gds(str(path))
    return path


def _build_gdspy_to_gds(builder, path: Path) -> tuple[str, Path]:
    import gdspy

    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    previous = gdspy.current_library
    gdspy.current_library = lib
    try:
        cell = builder(lib)
    finally:
        gdspy.current_library = previous
    lib.write_gds(str(path))
    return cell.name, path


# ── Geometry, grids, pins, and netlist structure ──────────────────────────────


def test_mux_216_geometry_and_tracks():
    even = SidewaysMux216Spec(selects=4, select=0, swapped=False)
    odd = SidewaysMux216Spec(selects=4, select=1, swapped=True)
    assert even.height == ROW_216 == 216
    assert even.width == 540
    assert even.grid_offset == 0.0
    assert even.bitline_entry == (144.0, 72.0)
    assert M2_Y_216["BLN"] == 72 and M2_Y_216["BL"] == 144
    assert even.strip_nets == (("BLN", "SAN"), ("BL", "SA"))
    assert odd.strip_nets == (("BL", "SA"), ("BLN", "SAN"))
    assert even.rails == ((0, "VSS"), (216, "VDD"))
    assert odd.rails == ((0, "VDD"), (216, "VSS"))
    assert all(fins == 2 for *_, fins in even.devices)
    assert len(even.devices) == 6
    with pytest.raises(ValueError):
        SidewaysMux216Spec(fins=3)
    with pytest.raises(ValueError):
        SidewaysMux216Spec(bitline_entry=(186.5, 83.5))


def test_spine_216_geometry_pins_and_area():
    spec = io_spec()
    assert spec.height == 4 * 216 == 864
    assert spec.height % 48 == 0  # exact 18 M4 tracks per column
    assert spec.width == 4050
    # 4.050 x 0.864 um = 3.4992 um^2, smaller than the compact 270 nm split spine (3.7325 um^2).
    assert (spec.width * spec.height) / 1e6 == pytest.approx(3.4992)
    assert (spec.width * spec.height) / 1e6 < 3.456 * 1.080

    pins = spec.pin_positions
    for r in range(4):
        for net in ("BL", "BLN", "YSEL", "YSELN"):
            (_, (x, y)), (_, (xr, yr)) = pins[f"{net}[{r}]"], pins[f"{net}_R[{r}]"]
            assert (xr, yr) == (spec.width - x, y)
    assert "PRECHN_R" in spine_pins(spec)
    assert "OE" not in spine_pins(spec) and "OEB" not in spine_pins(spec)

    spec_oe = io_spec(tie_oe=False)
    assert "OE" in spine_pins(spec_oe) and "OEB" in spine_pins(spec_oe)


def test_column_geometry_pins_and_netlist(cells):
    spec = ColumnSpec(4)
    assert spec.words == 32
    assert spec.location(0) == {"side": "L", "wordline": 0, "row": 0}
    assert spec.location(7) == {"side": "L", "wordline": 1, "row": 3}
    assert spec.location(16) == {"side": "R", "wordline": 0, "row": 0}

    col = build_column(cells, spec)
    labels = {lb.text for lb in col.labels}
    assert set(column_pins(spec)) <= labels
    assert not {t for t in labels if t.startswith("BL")}

    x0, _, x1, _ = edge_boundary(col)
    half = half_geometry(cells, 4)
    assert x1 - x0 == pytest.approx(2 * half["width"] + io_spec().width / 1000.0)

    # Netlist structure checks.
    noend = ColumnSpec(4, bottom=False, top=False)
    masters = [
        line.split()[-1]
        for line in column_netlist(noend).splitlines()
        if line.startswith("X")
    ]
    assert masters.count("sram_cell_6t_111") == 2 * 4 * 4
    assert masters.count("col_cap_6t_111") == masters.count("dummy_sram_6t_111") == 2 * 4
    assert masters.count("io6t_hd_spine_block") == 1
    assert masters.count("end_row_6t_111_x4") == 0
    full_masters = [
        line.split()[-1]
        for line in column_netlist(spec).splitlines()
        if line.startswith("X")
    ]
    assert full_masters.count("end_row_6t_111_x4") == 4

    # Area savings vs 1:2:2 split column at 1024 and 2048 words.
    w1024 = 2 * (128 + 4) * 0.108 + io_spec().width / 1000.0
    a1024_hd = w1024 * 0.864
    a1024_122 = (2 * (128 + 4) * 0.108 + 3.456) * 1.080
    assert a1024_hd / a1024_122 < 0.82  # > 18% area savings


def test_column_bench_schedule_keeps_idle_half_precharged():
    spec = bench_spec(4)
    t = BenchTiming()
    steps = _schedule(spec, DEFAULT_SEQUENCE, t)
    for n, access in enumerate(DEFAULT_SEQUENCE):
        other = "_R" if access.side == "L" else ""
        mid = n * t.period + t.sense
        level = {
            pin: max((s for s in steps[pin] if s[0] <= mid), key=lambda s: s[0])[1]
            for pin in steps
        }
        assert level[f"PRECHN{other}"] == 0
        assert all(level[f"YSEL{other}[{r}]"] == 0 for r in range(4))
        assert level["SAE"] == (0 if access.write else 1)


# ── gdscheck DRC (0-violation target) ─────────────────────────────────────────


@pytest.mark.slow
def test_mux_216_leaf_and_group_drc_clean(tmp_path: Path, require_gdscheck):
    for sw in (False, True):
        spec = SidewaysMux216Spec(selects=4, select=1 if sw else 0, swapped=sw)
        cname, gds = _build_gdspy_to_gds(
            lambda lib, spec=spec: build_sideways_mux_216(spec, lib=lib),
            tmp_path / f"{spec.cell_name}.gds",
        )
        counts = drc_counts(run_drc(gds, tmp_path / f"drc_{cname}", cell_name=cname))
        non_lup = {k: v for k, v in counts.items() if k != "ACTIVE.LUP.1"}
        assert non_lup == {}, f"{cname}: unexpected DRC findings {non_lup}"

    spec = SidewaysMux216Spec(selects=4)
    cname, gds = _build_gdspy_to_gds(
        lambda lib: build_sideways_mux_216_group(spec, lib=lib),
        tmp_path / f"{spec.group_cell_name}.gds",
    )
    counts = drc_counts(run_drc(gds, tmp_path / "drc_grp", cell_name=cname))
    non_lup = {k: v for k, v in counts.items() if k != "ACTIVE.LUP.1"}
    assert non_lup == {}, f"{cname}: unexpected DRC findings {non_lup}"


@pytest.mark.slow
def test_spine_216_and_stack_drc_zero_violations(tmp_path: Path, require_gdscheck):
    import gdspy

    for tie_oe in (True, False):
        spec = SplitIoColumn216Spec(tie_oe=tie_oe)
        cname, gds = _build_gdspy_to_gds(
            lambda lib, spec=spec: build_split_io_column_216(spec, lib=lib),
            tmp_path / f"{spec.cell_name}.gds",
        )
        counts = drc_counts(run_drc(gds, tmp_path / f"drc_{cname}", cell_name=cname))
        assert counts == {}, f"{cname}: DRC violations {counts}"

    spec = SplitIoColumn216Spec()

    def build_stack(lib):
        one = build_split_io_column_216(spec, lib=lib, draw_pin_labels=False)
        stack = lib.new_cell("spine216_stack2")
        stack.add(gdspy.CellReference(one, origin=(0, 0)))
        stack.add(gdspy.CellReference(one, origin=(0, spec.height)))
        return stack

    cname, gds = _build_gdspy_to_gds(build_stack, tmp_path / "spine216_stack2.gds")
    counts = drc_counts(run_drc(gds, tmp_path / "drc_stack2", cell_name=cname))
    assert counts == {}, f"2-column spine stack DRC violations: {counts}"


@pytest.mark.slow
def test_split_column_and_stack_drc_zero_violations(
    cells, tmp_path: Path, require_gdscheck
):
    import gdstk

    for spec in (
        ColumnSpec(4, bottom=True, top=True),
        ColumnSpec(4, bottom=False, top=False),
        ColumnSpec(4, bottom=True, top=True, wordline_m3=54, prechn_strap=36),
        ColumnSpec(16, bottom=True, top=True, wordline_m3=54),
    ):
        col = build_column(cells, spec)
        gds = _write_gdstk_cell(col, tmp_path / f"{spec.name}.gds")
        counts = drc_counts(run_drc(gds, tmp_path / f"drc_{spec.name}", cell_name=spec.name))
        assert counts == {}, f"{spec.name}: DRC violations {counts}"

    c0 = build_column(cells, ColumnSpec(4, bottom=True, top=False, wordline_m3=54))
    c1 = build_column(cells, ColumnSpec(4, bottom=False, top=True, wordline_m3=54))
    stack_name = "col6t_hd_stack2_test"
    stack = next((c for c in cells.library.cells if c.name == stack_name), None)
    if stack is None:
        stack = cells.library.new_cell(stack_name)
        stack.add(gdstk.Reference(c0, origin=(0.0, 0.0)))
        stack.add(gdstk.Reference(c1, origin=(0.0, 0.864)))
    gds2 = _write_gdstk_cell(stack, tmp_path / f"{stack_name}.gds")
    counts2 = drc_counts(run_drc(gds2, tmp_path / "drc_col_stack2", cell_name=stack_name))
    assert counts2 == {}, f"2-column split stack DRC violations: {counts2}"


# ── gdsbend LVS extraction & comparison ───────────────────────────────────────


@pytest.mark.slow
def test_mux_216_gdsbend_lvs(tmp_path: Path, monkeypatch, require_gdsbend):
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    spec = SidewaysMux216Spec(selects=4, select=0, swapped=False)
    cname, gds = _build_gdspy_to_gds(
        lambda lib: build_sideways_mux_216(spec, lib=lib),
        tmp_path / f"{spec.cell_name}.gds",
    )
    cdl = tmp_path / f"{cname}.cdl"
    cdl.write_text(spec.netlist(cname))
    res = run_lvs(
        gds,
        cdl,
        tmp_path / "lvs_leaf",
        cell_name=cname,
        tie_bodies=True,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert res.report.name == "layout.gdsbend.json"
    assert res.matched

    gname, gds_g = _build_gdspy_to_gds(
        lambda lib: build_sideways_mux_216_group(spec, lib=lib),
        tmp_path / f"{spec.group_cell_name}.gds",
    )
    n_band, p_band = spec.bands
    lines = [f".SUBCKT {gname} {' '.join(sideways_mux_216_group_pins(spec))}"]
    for i in range(spec.selects):
        for dev, d, g, s, flav, fins in spec.for_select(i).devices:
            band = n_band if flav == "n" else p_band
            bulk = "VSS" if flav == "n" else "VDD"
            nets = [f"{n}[{i}]" if n in ("BL", "BLN", "YSEL", "YSELN") else n for n in (d, g, s)]
            lines.append(
                f"M{i}_{dev[1:]} {nets[0]} {nets[1]} {nets[2]} {bulk} {band.spec.model} "
                f"nfin={fins} l={band.spec.gate_length}n nf=1 m=1"
            )
    lines += [f".ENDS {gname}", ".END", ""]
    cdl_g = tmp_path / f"{gname}.cdl"
    cdl_g.write_text("\n".join(lines))
    res_g = run_lvs(
        gds_g,
        cdl_g,
        tmp_path / "lvs_grp",
        cell_name=gname,
        tie_bodies=True,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert res_g.report.name == "layout.gdsbend.json"
    assert res_g.matched


@pytest.mark.slow
def test_spine_216_gdsbend_lvs_physical_taps(tmp_path: Path, monkeypatch, require_gdsbend):
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    for tie_oe in (True, False):
        spec = SplitIoColumn216Spec(tie_oe=tie_oe)
        cname, gds = _build_gdspy_to_gds(
            lambda lib, spec=spec: build_split_io_column_216(spec, lib=lib),
            tmp_path / f"{spec.cell_name}.gds",
        )
        cdl = tmp_path / f"{cname}.cdl"
        cdl.write_text(spine_netlist(spec, cname))
        res = run_lvs(
            gds,
            cdl,
            tmp_path / f"lvs_{cname}",
            cell_name=cname,
            tie_bodies=False,
            merge_fin_diffusion=True,
            engine="gdsbend",
        )
        assert res.report.name == "layout.gdsbend.json"
        assert res.matched, f"gdsbend LVS mismatch for {cname}"


@pytest.mark.slow
def test_split_column_gdsbend_lvs_physical_taps(
    cells, tmp_path: Path, monkeypatch, require_gdsbend
):
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    for spec in (
        ColumnSpec(4, bottom=True, top=True),
        ColumnSpec(4, bottom=False, top=False),
        ColumnSpec(4, bottom=True, top=True, wordline_m3=54, prechn_strap=36),
    ):
        col = build_column(cells, spec)
        gds = _write_gdstk_cell(col, tmp_path / f"{spec.name}.gds")
        cdl = tmp_path / f"{spec.name}.cdl"
        cdl.write_text(column_netlist(spec))
        res = run_lvs(
            gds,
            cdl,
            tmp_path / f"lvs_{spec.name}",
            cell_name=spec.name,
            tie_bodies=False,
            merge_fin_diffusion=True,
            engine="gdsbend",
        )
        assert res.report.name == "layout.gdsbend.json"
        assert res.matched, f"gdsbend LVS mismatch for {spec.name}"


# ── SPICE transient verification ──────────────────────────────────────────────


@pytest.mark.slow
def test_split_column_transient_bench_typical(tmp_path: Path, external_tool):
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram6t_hd.column_bench import run_bench

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    osdi = default_osdi(tmp_path)
    result = run_bench(4, CORNERS["typical"], osdi, tmp_path / "typ")
    assert result.passed, f"column bench failed: {result}"
    assert result.hold_margin_mv > 300.0
    assert not result.final_errors
