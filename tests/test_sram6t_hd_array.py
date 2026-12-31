"""Tests for the ASAP7 6T 1:1:1 HD bitcell, array compiler, Z3 proof, DRC, LVS, and SPICE."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from chipforge_asap7.layout.layers import LAYERS
from chipforge_asap7.layout.transform import edge_boundary
from chipforge_asap7.sram6t_hd import (
    BITCELL,
    BITCELL_NETLIST,
    CAP,
    CELL_AREA_UM2,
    CELL_HEIGHT_NM,
    CELL_WIDTH_NM,
    DUMMY,
    DUMMY_CAP_CORNER,
    DUMMY_CORNER,
    DUMMY_NETLIST,
    DUMMY_VERTICAL,
    EDGE_FILLER,
    END_ROW_HEIGHT,
    END_ROW_MARGIN,
    M2_Y_NM,
    REPLICA_CELL,
    REPLICA_CELL_NETLIST,
    TAP,
    TAP_CAP,
    TAP_DUMMY,
    TWO_TAP_WORDLINES,
    array_netlist,
    build_array,
    build_bitcell_tile_array,
    build_cell_library,
    build_end_row,
    build_half,
    build_row,
    half_geometry,
    half_netlist,
)
from chipforge_asap7.verification.drc import drc_counts, find_gdscheck, run_drc
from chipforge_asap7.verification.minimum_proof import run_query, validate_rule_source
from chipforge_asap7.verification.sram_6t_hd_minimum import (
    ARRAY_NAME,
    CELL_NAME,
    layout_constraints,
    measure_tile,
    minimum_dimensions,
    proof_queries,
    prove_minimum,
    rule_manifest,
    verify_topology,
)

FLATTEN_CHILDREN = (
    "sram_cell_*",
    "dummy_*",
    "col_cap_*",
    "tapcell_*",
    "filler_*",
    "sramcol_*",
    "array_*",
    "end_row_*",
)


@pytest.fixture(scope="module")
def cells():
    pytest.importorskip("gdstk")
    return build_cell_library()


@pytest.fixture
def z3_bin(external_tool):
    exe = shutil.which("z3")
    external_tool(exe is not None, "Z3 is not installed")
    return Path(exe)


@pytest.fixture
def pdk_dir(external_tool):
    root = Path(__file__).resolve().parents[2] / "gdscheck/pdks/asap7"
    external_tool(root.is_dir(), "the pinned gdscheck checkout is missing")
    return root


@pytest.fixture
def require_gdscheck(external_tool):
    try:
        return find_gdscheck()
    except FileNotFoundError:
        external_tool(False, "gdscheck is not installed")


# ── Geometry, grids, and netlist structure ────────────────────────────────────


def test_bitcell_dimensions_and_grid_alignment(cells):
    x0, y0, x1, y1 = cells.boundary(BITCELL)
    assert (x0, y0) == (0.0, 0.0)
    assert round((x1 - x0) * 1000, 6) == CELL_WIDTH_NM == 108.0
    assert round((y1 - y0) * 1000, 6) == CELL_HEIGHT_NM == 216.0
    assert CELL_AREA_UM2 == pytest.approx(0.023328)
    # 20.0% smaller than the 1:2:2 cell (108 x 270 nm = 0.029160 um^2).
    assert CELL_AREA_UM2 / 0.029160 == pytest.approx(0.8)
    # Exact integer multiple of fin pitch (27 nm), M2 pitch (36 nm), and 4-row M4 pitch (48 nm).
    assert CELL_HEIGHT_NM % 27 == 0
    assert CELL_HEIGHT_NM % 36 == 0
    assert (4 * CELL_HEIGHT_NM) % 48 == 0
    assert [M2_Y_NM[k] for k in ("WL_BOT", "VSS_BOT", "BLN", "VDD", "BL", "VSS_TOP", "WL_TOP")] == [
        0.0,
        36.0,
        72.0,
        108.0,
        144.0,
        180.0,
        216.0,
    ]


def test_half_geometry_and_exposed_pins(cells):
    half = build_half(cells, 8, 4, bottom=True, top=True)
    g = half_geometry(cells, 8, 4)
    assert g["width"] == pytest.approx(0.108 * (2 + 8 + 2))  # filler + cap + 8 + dummy + tap
    assert g["height"] == pytest.approx(4 * 0.216)
    x0, y0, x1, y1 = edge_boundary(half)
    assert (x0, x1) == pytest.approx((0.0, g["width"]))
    assert y0 == pytest.approx(-(END_ROW_HEIGHT + END_ROW_MARGIN))
    assert y1 == pytest.approx(g["height"] + END_ROW_HEIGHT + END_ROW_MARGIN)
    labels = {lb.text for lb in half.labels}
    assert {f"WL[{k}]" for k in range(8)} <= labels
    assert {f"BL[{r}]" for r in range(4)} <= labels
    assert {f"BLN[{r}]" for r in range(4)} <= labels
    assert {"VDD", "VSS"} <= labels


def test_half_512_wordlines_uses_outer_cap_tap(cells):
    assert TWO_TAP_WORDLINES == 256
    g256 = half_geometry(cells, 256, 4)
    g512 = half_geometry(cells, 512, 4)
    assert g256["cap_tap_width"] == pytest.approx(0.0)
    assert g512["cap_tap_width"] == pytest.approx(0.108)
    assert g512["array_x"] == pytest.approx(0.324)
    assert g512["width"] == pytest.approx(0.108 * (3 + 512 + 2))
    half512 = build_half(cells, 512, 4, bottom=True, top=True, wordline_m3=54)
    x0, y0, x1, y1 = edge_boundary(half512)
    assert (x0, x1) == pytest.approx((0.0, g512["width"]))
    assert y0 == pytest.approx(-(END_ROW_HEIGHT + END_ROW_MARGIN))
    assert y1 == pytest.approx(g512["height"] + END_ROW_HEIGHT + END_ROW_MARGIN)
    deps = {c.name for c in half512.dependencies(True)}
    assert TAP_CAP in deps and TAP_DUMMY in deps
    cdl = half_netlist(512, 4, bottom=True, top=True, wordline_m3=54)
    masters = [line.split()[-1] for line in cdl.splitlines() if line.startswith("X")]
    assert masters.count(BITCELL) == 512 * 4
    assert masters.count(CAP) == 4 and masters.count(DUMMY) == 4
    assert masters.count("end_row_6t_111_x512") == 2


def test_netlists_instantiate_every_bitcell_cap_dummy_and_end_row():
    cdl_noend = half_netlist(4, 4, bottom=False, top=False)
    masters_noend = [
        line.split()[-1] for line in cdl_noend.splitlines() if line.startswith("X")
    ]
    assert masters_noend.count(BITCELL) == 16
    assert masters_noend.count(CAP) == 4
    assert masters_noend.count(DUMMY) == 4
    assert masters_noend.count("end_row_6t_111_x4") == 0

    cdl_full = half_netlist(4, 4, bottom=True, top=True)
    masters_full = [
        line.split()[-1] for line in cdl_full.splitlines() if line.startswith("X")
    ]
    assert masters_full.count("end_row_6t_111_x4") == 2

    arr_cdl = array_netlist(4, 4)
    assert arr_cdl.count(BITCELL) >= 16


def test_invalid_shapes_are_rejected(cells):
    with pytest.raises(ValueError, match="wordlines"):
        build_row(cells, 3)
    with pytest.raises(ValueError, match="mux"):
        build_array(cells, 4, mux=3)
    with pytest.raises(ValueError, match="wordline_m3"):
        build_row(cells, 4, wordline_m3=60)
    with pytest.raises(ValueError, match="replica_cells"):
        build_row(cells, 4, replica_cells=5)


# ── Conditional minimum-area Z3 proof & topology checks ───────────────────────


def test_drawn_leaf_attains_111_template_bound_and_extracts_exact_six_devices(cells):
    flat = cells.cells[BITCELL].copy("test_6t_111").flatten()
    witness = measure_tile(flat)
    assert (witness["width"], witness["height"]) == minimum_dimensions() == (108, 216)
    assert [witness[f"f{band}_0"] for band in range(4)] == [1, 3, 5, 7]
    extracted = verify_topology(flat)
    assert extracted["transistors"] == 6
    assert (extracted["pu_fins"], extracted["pd_fins"], extracted["pg_fins"]) == (1, 1, 1)
    assert {(case["Q"], case["WL"]) for case in extracted["ideal_switch_checks"]} == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }


def test_broken_feedback_is_rejected_by_111_extraction(cells):
    flat = cells.cells[BITCELL].copy("broken_6t_111").flatten()
    feedback = next(
        p
        for p in flat.polygons
        if p.layer == LAYERS["LIG"]["layer"]
        and abs(p.bounding_box()[0][1] - 0.0665) < 1e-8
    )
    flat.remove(feedback)
    assert measure_tile(flat)["height"] == 216
    with pytest.raises(ValueError, match="6T topology"):
        verify_topology(flat)


def test_z3_proves_108x216_template_minimum_and_relaxed_counterexample(
    cells, z3_bin, tmp_path
):
    flat = cells.cells[BITCELL].copy("z3_6t_111").flatten()
    queries = proof_queries(measure_tile(flat))
    assert {name: expected for name, (_, expected) in queries.items()} == {
        "smaller_width": "unsat",
        "smaller_height": "unsat",
        "smaller_either_dimension": "unsat",
        "drawn_witness": "sat",
        "relaxed_enclosure_smaller_height": "sat",
    }
    for name, (source, expected) in queries.items():
        result = run_query(z3_bin, source, tmp_path / f"{name}.smt2", expected)
        if expected == "unsat":
            assert "(proof" in (tmp_path / result["output"]).read_text()


@pytest.mark.parametrize(
    ("constraint", "query"),
    [
        ("gate_wrap", "(< width 108)"),
        ("active_wrap", "(< height 216)"),
        ("separate_bands_2", "(< height 216)"),
    ],
)
def test_removing_essential_111_constraints_allows_smaller_cell(
    constraint, query, z3_bin, tmp_path
):
    source = "\n".join(
        line
        for line in layout_constraints().splitlines()
        if f":named {constraint})" not in line
    )
    source += f"\n(assert {query})\n(check-sat)\n(get-model)\n"
    run_query(z3_bin, source, tmp_path / "relaxed.smt2", "sat")


def test_end_to_end_pinned_minimum_proof(pdk_dir, z3_bin, require_gdscheck, tmp_path):
    pytest.importorskip("gdstk")
    assert validate_rule_source(pdk_dir, rule_manifest()) == rule_manifest()
    report = prove_minimum(
        tmp_path / "proof",
        pdk=pdk_dir,
        z3=z3_bin,
        gdscheck=require_gdscheck,
    )
    assert report["status"] == "proved_for_retained_6t_111_template"
    assert report["minimum"] == {
        "width_nm": 108,
        "height_nm": 216,
        "area_nm2": 23328,
        "area_um2": 0.023328,
    }
    assert report["drc"][CELL_NAME]["violations"] == {}
    assert report["drc"][ARRAY_NAME]["violations"] == {}


# ── gdscheck DRC (zero violations across every leaf and assembled array) ──────


def test_every_leaf_and_assembled_array_is_gdscheck_drc_clean(
    cells, require_gdscheck, tmp_path
):
    arr2x4 = build_bitcell_tile_array(cells, 2, 4)
    row4 = build_row(cells, 4)
    rep_row = build_row(cells, 4, replica_cells=2)
    arr4x4 = build_array(cells, 4, 4)
    end4 = build_end_row(cells, 4)
    half4_noend = build_half(cells, 4, 4, bottom=False, top=False)
    half4 = build_half(cells, 4, 4, bottom=True, top=True)
    half4_wl54 = build_half(cells, 4, 4, bottom=True, top=True, wordline_m3=54)
    half256 = build_half(cells, 256, 4, bottom=True, top=True, wordline_m3=54)
    half512 = build_half(cells, 512, 4, bottom=True, top=True, wordline_m3=54)

    gds = tmp_path / "sram6t_hd.gds"
    cells.library.write_gds(str(gds))
    for cname in (
        BITCELL,
        REPLICA_CELL,
        DUMMY,
        CAP,
        TAP,
        TAP_CAP,
        EDGE_FILLER,
        DUMMY_VERTICAL,
        DUMMY_CORNER,
        DUMMY_CAP_CORNER,
        TAP_DUMMY,
        arr2x4.name,
        row4.name,
        rep_row.name,
        arr4x4.name,
        end4.name,
        half4_noend.name,
        half4.name,
        half4_wl54.name,
        half256.name,
        half512.name,
    ):
        findings = run_drc(gds, tmp_path / "drc" / cname, cell_name=cname, binary=require_gdscheck)
        assert not findings, f"{cname}: {dict(drc_counts(findings))}"


# ── KLayout LVS (exact netlist match for halves, wide WL, and replica row) ────


@pytest.mark.parametrize(
    ("wordlines", "bottom", "top", "wordline_m3"),
    [
        (4, False, False, 18),
        (4, True, True, 18),
        (4, True, True, 54),
        (16, True, True, 54),
    ],
)
def test_half_array_matches_its_netlist_in_klayout_lvs(
    cells, tmp_path, require_klayout, wordlines, bottom, top, wordline_m3
):
    from chipforge_asap7.verification import run_hierarchical_lvs

    half = build_half(cells, wordlines, 4, bottom=bottom, top=top, wordline_m3=wordline_m3)
    gds = tmp_path / "half.gds"
    cells.library.write_gds(str(gds))
    cdl = tmp_path / "half.cdl"
    cdl.write_text(half_netlist(wordlines, 4, bottom=bottom, top=top, wordline_m3=wordline_m3))
    result = run_hierarchical_lvs(
        gds,
        cdl,
        tmp_path / "lvs",
        cell_name=half.name,
        flatten_circuits=FLATTEN_CHILDREN,
    )
    assert result.matched, result.failing


def test_replica_row_matches_its_netlist_in_klayout_lvs(cells, tmp_path, require_klayout):
    from chipforge_asap7.verification import run_hierarchical_lvs

    rep_row = build_row(cells, 4, replica_cells=2)
    gds = tmp_path / "rep.gds"
    cells.library.write_gds(str(gds))
    cdl = tmp_path / "rep.cdl"
    cdl.write_text(
        "\n".join(
            [
                BITCELL_NETLIST,
                REPLICA_CELL_NETLIST,
                DUMMY_NETLIST,
                f".SUBCKT {rep_row.name} WL[0] WL[1] WL[2] WL[3] BL BLN VDD VSS",
                f"Xc0 WL[0] BL BLN VDD VSS {REPLICA_CELL}",
                f"Xc1 WL[1] BL BLN VDD VSS {REPLICA_CELL}",
                f"Xc2 WL[2] BL BLN VDD VSS {BITCELL}",
                f"Xc3 WL[3] BL BLN VDD VSS {BITCELL}",
                f"Xdum BLN VDD VSS {DUMMY}",
                f".ENDS {rep_row.name}",
                ".END",
                "",
            ]
        )
    )
    result = run_hierarchical_lvs(
        gds,
        cdl,
        tmp_path / "lvs_rep",
        cell_name=rep_row.name,
        flatten_circuits=("sram_cell_*", "dummy_*", "tapcell_*"),
    )
    assert result.matched, result.failing


def test_half_array_matches_its_netlist_in_gdsbend_lvs(cells, tmp_path, monkeypatch, external_tool):
    from chipforge_asap7.verification import run_lvs
    from chipforge_asap7.verification.lvs_engine import gdsbend_root

    external_tool(gdsbend_root() is not None, "gdsbend checkout is missing")
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")

    half = build_half(cells, 4, 4, bottom=True, top=True, wordline_m3=54)
    gds = tmp_path / "half.gds"
    cells.library.write_gds(str(gds))
    cdl = tmp_path / "half.cdl"
    cdl.write_text(half_netlist(4, 4, bottom=True, top=True, wordline_m3=54))
    result = run_lvs(
        gds,
        cdl,
        tmp_path / "lvs_gdsbend",
        cell_name=half.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert result.report.name == "layout.gdsbend.json"
    assert result.matched


# ── BSIM-CMG 107 SPICE verification ───────────────────────────────────────────


@pytest.mark.slow
def test_111_bitcell_dc_margins_and_leakage_in_spice(tmp_path, external_tool):
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram6t_hd.array_bench import run_bitcell_dc_bench

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(Path("build"))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    for cname in ("typical", "slow", "fast"):
        dc_111 = run_bitcell_dc_bench(CORNERS[cname], osdi, tmp_path / f"dc111_{cname}")
        assert dc_111.hold_snm_mv > 240.0
        assert dc_111.read_snm_mv > 130.0
        assert dc_111.write_margin_mv > 200.0
        assert dc_111.iread_ua > 7.5

    dc_122_tt = run_bitcell_dc_bench(
        CORNERS["typical"], osdi, tmp_path / "dc122_tt", pu_fins=1, pd_fins=2, pg_fins=2
    )
    dc_111_tt = run_bitcell_dc_bench(CORNERS["typical"], osdi, tmp_path / "dc111_tt_cmp")
    assert dc_111_tt.ileak_pa < 0.65 * dc_122_tt.ileak_pa
    assert dc_111_tt.read_snm_mv > dc_122_tt.read_snm_mv


@pytest.mark.slow
def test_111_half_array_transient_write_read_and_half_select_hold(tmp_path, external_tool):
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram6t_hd.array_bench import (
        bitline_wire_ff,
        run_array_transient_bench,
    )

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(Path("build"))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    # Full 256-wordline (2048-word split column) bitline load at slow corner.
    extra_256 = (bitline_wire_ff(256) - bitline_wire_ff(8)) + 248 * 0.02
    res_ss = run_array_transient_bench(
        8, CORNERS["slow"], osdi, tmp_path / "tran_ss_256eq", mux=4, bl_extra_ff=extra_256
    )
    assert res_ss.passed, res_ss
    assert res_ss.min_hold_margin_mv > 500.0
    assert all(c.bitline_split_mv > 180.0 for c in res_ss.cycles if not c.access.write)
    assert all(c.write_flip_ps < 80.0 for c in res_ss.cycles if c.access.write)
