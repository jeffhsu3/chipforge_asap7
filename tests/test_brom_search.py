"""Analytical and layout-verified full-macro shape search tests for ASAP7 B-ROM."""

from __future__ import annotations

import json

import pytest

from chipforge_asap7.brom import BromSpec, ReplicaSpec, estimate_timing
from chipforge_asap7.brom.__main__ import main as brom_cli_main
from chipforge_asap7.brom.search import (
    BROM_MAX_SLICE_BITS,
    BROM_MAX_WORDS,
    BROM_SEARCH_OBJECTIVES,
    CORE_AREA_PER_BIT_UM2,
    CORE_DENSITY_CEILING_MB_PER_MM2,
    brom_metrics,
    search_brom_shapes,
)

LLM_SHAPES = (
    (256, 148),
    (512, 148),
    (1024, 148),
    (1024, 72),
    (1024, 280),
    (2048, 148),
    (4096, 148),
)


def _supports_multi_tap() -> bool:
    try:
        BromSpec(depth=2048, bits=148, ways=4)
        return True
    except ValueError:
        return False


def test_brom_metrics_accepts_spec_and_dimensions_and_matches_calibration():
    spec = BromSpec(depth=256, bits=148, ways=4, fins=2, registered_output=True)
    from_spec = brom_metrics(spec)
    from_dims = brom_metrics(256, 148, ways=4, fins=2)
    assert from_spec == from_dims

    assert from_spec.blocks == 16
    assert from_spec.ways == 4
    assert from_spec.fins == 2
    assert from_spec.replica_share == 1
    assert from_spec.verified_layout is False
    assert from_spec.area_um2 == pytest.approx(
        from_spec.width_nm * from_spec.height_nm / 1e6
    )
    assert from_spec.density_mb_per_mm2 == pytest.approx(
        (256 * 148) / from_spec.area_um2
    )
    assert from_spec.efficiency == pytest.approx(
        (256 * 148 * CORE_AREA_PER_BIT_UM2) / from_spec.area_um2
    )
    assert 0.0 < from_spec.efficiency < 1.0
    assert from_spec.density_mb_per_mm2 < CORE_DENSITY_CEILING_MB_PER_MM2

    # Calibrated against real stacked dense_macro & pruned_macro layouts (<2% error).
    for (d, b, w, f, st, reg, pr), (exp_w, exp_h) in (
        ((128, 148, 2, 2, True, True, False), (42768, 15731)),
        ((256, 148, 4, 2, True, True, False), (74736, 13571)),
        ((256, 148, 2, 2, True, True, False), (42768, 22643)),
        ((256, 148, 2, 2, False, False, False), (42336, 17891)),
        ((256, 148, 1, 2, True, True, False), (26784, 39491)),
        ((256, 148, 4, 2, False, False, False), (74304, 10547)),
        ((256, 148, 4, 1, False, False, True), (68736, 11062)),
        ((512, 148, 2, 2, True, True, False), (42768, 36467)),
        ((256, 280, 2, 2, True, True, False), (71280, 23507)),
        ((1024, 72, 4, 2, True, True, False), (41904, 33875)),
        ((1024, 148, 2, 2, True, True, False), (43200, 64979)),
        ((1024, 148, 4, 2, True, True, False), (74736, 34307)),
        ((1024, 280, 4, 2, True, True, False), (131760, 35171)),
        ((2048, 148, 4, 2, True, True, False), (75168, 62819)),
        ((4096, 148, 4, 2, True, True, False), (75600, 118979)),
    ):
        est = brom_metrics(
            d, b, ways=w, fins=f, self_timed=st, registered_output=reg, pruned=pr
        )
        assert abs(est.width_nm - exp_w) / exp_w < 0.02
        assert abs(est.height_nm - exp_h) / exp_h < 0.02


@pytest.mark.parametrize(
    ("depth", "bits", "ways", "share", "self_timed", "registered_output"),
    [
        (16, 4, 1, 1, True, True),
        (64, 16, 2, 1, True, True),
        (64, 16, 2, 4, True, True),
        (64, 16, 2, 1, False, False),
        (64, 16, 4, 1, True, True),
        (64, 16, 4, 4, True, True),
        (64, 16, 1, 1, True, True),
        (64, 16, 4, 1, False, False),
    ],
)
def test_brom_metrics_matches_live_dense_layout_envelope(
    depth, bits, ways, share, self_timed, registered_output
):
    est = brom_metrics(
        depth,
        bits,
        ways=ways,
        replica_share=share,
        self_timed=self_timed,
        registered_output=registered_output,
        verify_layout=False,
    )
    actual = brom_metrics(
        depth,
        bits,
        ways=ways,
        replica_share=share,
        self_timed=self_timed,
        registered_output=registered_output,
        verify_layout=True,
    )
    assert est.verified_layout is False
    assert actual.verified_layout is True
    assert abs(est.width_nm - actual.width_nm) / actual.width_nm < 0.02
    assert abs(est.height_nm - actual.height_nm) / actual.height_nm < 0.10
    assert abs(est.area_um2 - actual.area_um2) / actual.area_um2 < 0.10


def test_search_brom_shapes_verified_layout_ranks_by_drawn_area():
    result = search_brom_shapes(
        64,
        16,
        ways=(1, 4),
        fins=(2,),
        replica_shares=(1, 4),
        verify_layout=True,
    )
    assert result.verified_layout is True
    assert len(result.candidates) == 4
    assert not result.rejected
    assert all(c.metrics.verified_layout for c in result.candidates)
    costs = [c.metrics.cost for c in result.candidates]
    assert costs == sorted(costs)
    assert result.best.ways == 4
    assert result.best.replica_share == 4
    assert result.best in result.pareto

    report = json.loads(json.dumps(result.report(), allow_nan=False))
    assert report["format"] == "chipforge_asap7.brom_shape_search.v1"
    assert report["verified_layout"] is True
    assert report["selected"] == result.best.cell_name
    assert result.best.cell_name in report["pareto"]


@pytest.mark.parametrize(("depth", "word_bits"), LLM_SHAPES)
def test_llm_tile_shapes_analytical_and_compiler_search(depth, word_bits):
    # Analytical search always covers every LLM shape including 2048w and 4096w.
    analytical = search_brom_shapes(
        depth,
        word_bits,
        ways=(1, 4),
        fins=(1, 2),
        replica_shares=(1, 4),
        check_compiler=False,
    )
    assert len(analytical.candidates) == 8
    assert not analytical.rejected
    costs = [c.metrics.cost for c in analytical.candidates]
    assert costs == sorted(costs)
    best = analytical.best
    assert best.ways == 4
    assert best.metrics.blocks == depth // 16
    assert 0.30 < best.metrics.efficiency < 0.85
    assert 25.0 < best.metrics.density_mb_per_mm2 < CORE_DENSITY_CEILING_MB_PER_MM2

    # 4-way column mux strictly beats 1-way on density for every LLM tile shape.
    best_m4 = min(
        (c for c in analytical.candidates if c.ways == 4),
        key=lambda c: c.metrics.area_um2,
    )
    best_m1 = min(
        (c for c in analytical.candidates if c.ways == 1),
        key=lambda c: c.metrics.area_um2,
    )
    assert best_m4.metrics.area_um2 < best_m1.metrics.area_um2
    assert best_m4.metrics.density_mb_per_mm2 > best_m1.metrics.density_mb_per_mm2

    report = json.loads(json.dumps(analytical.report(), allow_nan=False))
    assert report["selected"] == best.cell_name
    assert len(report["candidates"]) == 8

    # Default compiler-checked search validates BromSpec & latch-up limits honestly.
    checked = search_brom_shapes(
        depth,
        word_bits,
        ways=(1, 4),
        fins=(2,),
        replica_shares=(1, 4),
    )
    if depth <= 1024 or _supports_multi_tap():
        assert checked.candidates
        assert checked.best.spec is not None
        assert checked.best.ways == 4
        assert checked.best.spec.depth == depth
        assert checked.best.spec.bits == word_bits
        if depth >= 512 and not _supports_multi_tap():
            assert any(r.ways == 1 and "tap" in r.reason.lower() for r in checked.rejected)
    else:
        assert not checked.candidates
        assert checked.rejected
        assert all("tap" in r.reason.lower() for r in checked.rejected)


def test_search_picks_ways2_on_shallow_wide_llm_banks():
    for depth, bits in ((128, 148), (256, 148), (256, 280)):
        res = search_brom_shapes(depth, bits, fins=(2,), replica_shares=(1, 4))
        assert {c.ways for c in res.candidates} == {1, 2, 4, 8}
        assert res.best.ways == 2
        best_m2 = min(
            (c for c in res.candidates if c.ways == 2 and c.replica_share == 1),
            key=lambda c: c.metrics.area_um2,
        )
        best_m4 = min(
            (c for c in res.candidates if c.ways == 4 and c.replica_share == 1),
            key=lambda c: c.metrics.area_um2,
        )
        assert best_m2.metrics.area_um2 < best_m4.metrics.area_um2
        assert best_m2.metrics.density_mb_per_mm2 > best_m4.metrics.density_mb_per_mm2

    # Medium-deep banks select ways=4; ultra-deep 4096w+ banks select ways=8.
    for depth, bits in ((512, 148), (1024, 148), (2048, 148)):
        res = search_brom_shapes(depth, bits, fins=(2,), replica_shares=(1, 4))
        assert res.best.ways == 4
    for depth, bits in ((4096, 148), (8192, 148)):
        res = search_brom_shapes(depth, bits, fins=(2,), replica_shares=(1, 4))
        assert res.best.ways == 8


def test_ways8_and_dual_bank_hero_calibration_and_search():
    for (d, b, w, bk), (exp_w, exp_h) in (
        ((1024, 72, 8, 1), (73008, 19619)),
        ((1024, 72, 8, 2), (73008, 22913)),
        ((1024, 148, 4, 2), (74736, 36737)),
        ((2048, 148, 4, 2), (74736, 64817)),
        ((2048, 148, 8, 1), (138672, 33875)),
        ((2048, 148, 8, 2), (138672, 38033)),
        ((4096, 148, 4, 2), (75168, 121841)),
        ((4096, 148, 8, 1), (139104, 62819)),
    ):
        est = brom_metrics(
            d,
            b,
            ways=w,
            fins=2,
            replica_share=4,
            self_timed=True,
            registered_output=True,
            banks=bk,
        )
        assert abs(est.width_nm - exp_w) / exp_w < 0.02
        assert abs(est.height_nm - exp_h) / exp_h < 0.02

    res = search_brom_shapes(
        8192, 148, ways=(4, 8), fins=(2,), replica_shares=(4,), banks=(1, 2)
    )
    assert {(c.ways, c.banks) for c in res.candidates} == {(4, 1), (4, 2), (8, 1), (8, 2)}
    b2_m8 = next(c for c in res.candidates if c.ways == 8 and c.banks == 2)
    assert b2_m8.metrics.density_mb_per_mm2 > 70.0
    assert b2_m8.metrics.efficiency > 0.81
    assert BROM_MAX_WORDS == 16384


def test_wider_280b_tile_improves_density_and_efficiency_over_narrower_tiles():
    m72 = brom_metrics(1024, 72, ways=4)
    m148 = brom_metrics(1024, 148, ways=4)
    m280 = brom_metrics(1024, 280, ways=4)

    assert m72.density_mb_per_mm2 < m148.density_mb_per_mm2 < m280.density_mb_per_mm2
    assert m72.efficiency < m148.efficiency < m280.efficiency
    assert m280.density_mb_per_mm2 > 48.0


def test_replica_share_and_pruned_mode_tradeoffs():
    st = search_brom_shapes(256, 148, ways=(4,), fins=(2,), replica_shares=(1, 4))
    by_share = {c.replica_share: c for c in st.candidates}
    assert by_share[4].metrics.area_um2 < by_share[1].metrics.area_um2
    assert st.best.replica_share == 4
    # Pareto front captures area (rs=4) vs lower SAMPLE fanout (rs=1).
    assert {c.replica_share for c in st.pareto} == {1, 4}

    pruned = search_brom_shapes(256, 148, ways=(4,), fins=(1,), pruned=True)
    assert pruned.best.pruned is True
    assert pruned.best.metrics.self_timed is False
    assert pruned.best.metrics.registered_output is False
    assert pruned.best.metrics.area_um2 < by_share[1].metrics.area_um2


def test_rejected_shapes_and_validation_errors():
    # Unsupported ways, depth > BROM_MAX_WORDS, and bits > BROM_MAX_SLICE_BITS are rejected.
    res_bad_way = search_brom_shapes(256, 148, ways=(3,))
    assert not res_bad_way.candidates
    assert len(res_bad_way.rejected) == 2
    assert "ways" in res_bad_way.rejected[0].reason
    with pytest.raises(ValueError, match="no feasible B-ROM shapes"):
        _ = res_bad_way.best

    res_pruned_m2 = search_brom_shapes(256, 148, ways=(2,), pruned=True)
    assert not res_pruned_m2.candidates
    assert "pruned" in res_pruned_m2.rejected[0].reason

    res_too_deep = search_brom_shapes(BROM_MAX_WORDS + 16, 148, ways=(4,))
    assert not res_too_deep.candidates
    assert "max_words" in res_too_deep.rejected[0].reason

    res_too_wide = search_brom_shapes(256, BROM_MAX_SLICE_BITS + 8, ways=(4,))
    assert not res_too_wide.candidates
    assert "max_slice_bits" in res_too_wide.rejected[0].reason

    res_indivisible = search_brom_shapes(20, 16, ways=(1, 4), replica_shares=(1,))
    assert {c.ways for c in res_indivisible.candidates} == {1}
    assert [r.ways for r in res_indivisible.rejected] == [4]
    assert "multiple" in res_indivisible.rejected[0].reason

    # Invalid search control parameters fail fast.
    for kwargs in (
        {"ways": ()},
        {"ways": (0,)},
        {"ways": (True,)},
        {"fins": ()},
        {"fins": (2.5,)},
        {"replica_shares": ()},
        {"replica_shares": (0,)},
        {"verify_layout": True, "check_compiler": False},
    ):
        with pytest.raises(ValueError):
            search_brom_shapes(256, 148, **kwargs)

    # Incompatible mode combinations raise ValueError on brom_metrics.
    with pytest.raises(ValueError, match="pruned"):
        brom_metrics(256, 148, ways=4, pruned=True, self_timed=True)
    with pytest.raises(ValueError, match="pruned"):
        brom_metrics(256, 148, ways=4, pruned=True, registered_output=True)
    with pytest.raises(ValueError, match="registered_output"):
        brom_metrics(256, 148, ways=4, self_timed=False, registered_output=True)
    with pytest.raises(TypeError):
        brom_metrics(BromSpec(depth=64, bits=16, ways=4), 16)
    with pytest.raises(TypeError):
        brom_metrics(64)


def test_brom_metrics_populates_analytical_timing_energy_and_leakage_across_corners():
    spec = BromSpec(
        depth=1024,
        bits=148,
        ways=4,
        banks=2,
        fins=2,
        registered_output=True,
        periph_vt="lvt",
        selective_precharge=True,
        auto_size=True,
        m5_mesh=True,
    )
    m_tt = brom_metrics(spec, replica_share=4, corner="tt")
    m_ff = brom_metrics(spec, replica_share=4, corner="ff")
    m_ss = brom_metrics(spec, replica_share=4, corner="ss")
    m_dims = brom_metrics(
        1024,
        148,
        ways=4,
        banks=2,
        fins=2,
        replica_share=4,
        periph_vt="lvt",
        selective_precharge=True,
        auto_size=True,
        m5_mesh=True,
        corner="typical",
    )
    assert m_tt == m_dims

    from chipforge_asap7.brom.sizing import auto_guard_pairs

    est_tt = estimate_timing(
        spec,
        "typical",
        self_timed=True,
        replica=ReplicaSpec(guard_pairs=auto_guard_pairs(spec), extra_blocks=1, share=4),
        replica_share=4,
    )
    assert m_tt.timing_corner == "typical"
    assert m_tt.clk_q_ps == pytest.approx(round(est_tt.clk_q, 3))
    assert m_tt.min_period_ps == pytest.approx(round(est_tt.min_period, 3))
    assert m_tt.read_energy_pj == pytest.approx(round(est_tt.read_energy_pj, 6))
    assert m_tt.bit_energy_fj == pytest.approx(round(est_tt.bit_energy_fj, 4))
    assert m_tt.leakage_uw == pytest.approx(round(est_tt.leakage_uw, 6))
    assert m_tt.fmax_ghz == pytest.approx(1000.0 / m_tt.min_period_ps)
    assert m_tt.edp_pj_ns == pytest.approx(
        m_tt.read_energy_pj * m_tt.min_period_ps / 1000.0
    )

    # Corner scaling: FF is faster than TT is faster than SS; SS leakage >> TT > FF.
    assert m_ff.clk_q_ps < m_tt.clk_q_ps < m_ss.clk_q_ps
    assert m_ff.min_period_ps < m_tt.min_period_ps < m_ss.min_period_ps
    assert m_ff.leakage_uw < m_tt.leakage_uw < m_ss.leakage_uw
    assert m_ss.read_energy_pj < m_tt.read_energy_pj < m_ff.read_energy_pj

    # edge_flow_through omits output register automatically and cuts area & read energy.
    m_ft = brom_metrics(
        1024,
        148,
        ways=4,
        banks=2,
        replica_share=4,
        read_mode="edge_flow_through",
        periph_vt="lvt",
        selective_precharge=True,
        auto_size=True,
        m5_mesh=True,
    )
    assert m_ft.registered_output is False
    assert m_ft.read_mode == "edge_flow_through"
    assert m_ft.area_um2 < m_tt.area_um2
    assert m_ft.read_energy_pj < m_tt.read_energy_pj


def test_multi_objective_search_and_pareto_across_p2_features():
    assert BROM_SEARCH_OBJECTIVES == ("area", "delay", "energy", "edp")
    sweep_kwargs = {
        "ways": (1, 2, 4, 8),
        "banks": (1, 2),
        "fins": (2,),
        "replica_shares": (4,),
        "read_mode": ("two_phase", "edge_flow_through"),
        "periph_vt": (None, "lvt", "slvt"),
        "selective_precharge": (False, True),
        "auto_size": (False, True),
        "m5_mesh": (False, True),
        "corner": "ss",
    }
    by_obj = {
        obj: search_brom_shapes(1024, 148, objective=obj, **sweep_kwargs)
        for obj in BROM_SEARCH_OBJECTIVES
    }

    # selective_precharge=True on ways=1 is recorded in rejected (not crashing the sweep).
    assert any(
        r.ways == 1 and r.selective_precharge and "ways > 1" in r.reason
        for r in by_obj["area"].rejected
    )

    for obj, res in by_obj.items():
        assert res.objective == obj
        assert res.corner == "slow"
        assert res.candidates
        keys = [c.metrics.objective_cost(obj) for c in res.candidates]
        assert keys == sorted(keys)
        assert res.best in res.pareto
        # Every candidate has unique cell_name and JSON-serializable timing/power report.
        names = [c.cell_name for c in res.candidates]
        assert len(names) == len(set(names))
        rep = json.loads(json.dumps(res.report(), allow_nan=False))
        assert rep["objective"] == obj
        assert rep["corner"] == "slow"
        assert rep["selected"] == res.best.cell_name
        assert res.best.cell_name in rep["pareto"]
        best_rep = rep["candidates"][0]
        assert best_rep["timing"]["clk_q_ps"] > 0
        assert best_rep["timing"]["min_period_ps"] > 0
        assert best_rep["power"]["read_energy_pj"] > 0
        assert best_rep["power"]["bit_energy_fj"] > 0
        assert best_rep["power"]["leakage_uw"] > 0

    # Distinct objectives select genuinely distinct optimal trade-offs:
    assert by_obj["delay"].best.auto_size is True
    assert by_obj["delay"].best.periph_vt == "slvt"
    assert by_obj["delay"].best.metrics.min_period_ps <= by_obj["area"].best.metrics.min_period_ps
    assert by_obj["energy"].best.selective_precharge is True
    assert by_obj["energy"].best.banks == 2
    assert by_obj["energy"].best.metrics.read_energy_pj < by_obj["area"].best.metrics.read_energy_pj
    assert by_obj["edp"].best.metrics.edp_pj_ns <= by_obj["area"].best.metrics.edp_pj_ns
    assert by_obj["edp"].best.metrics.edp_pj_ns <= by_obj["delay"].best.metrics.edp_pj_ns
    assert by_obj["edp"].best.metrics.edp_pj_ns <= by_obj["energy"].best.metrics.edp_pj_ns

    # Delay-vs-leakage Pareto front preserves RVT, LVT, and SLVT trade-offs.
    vt_sweep = search_brom_shapes(
        1024,
        148,
        ways=(4,),
        banks=(2,),
        fins=(2,),
        replica_shares=(4,),
        periph_vts=(None, "lvt", "slvt"),
        auto_sizes=(True,),
        selective_precharges=(True,),
        objective="delay",
    )
    assert {c.periph_vt for c in vt_sweep.pareto} == {None, "lvt", "slvt"}
    assert vt_sweep.best.periph_vt == "slvt"


def test_search_constraint_filters_and_validation_errors():
    base = search_brom_shapes(
        1024,
        148,
        ways=(4,),
        banks=(2,),
        fins=(2,),
        replica_shares=(4,),
        periph_vt=(None, "lvt", "slvt"),
        auto_size=(False, True),
        selective_precharge=(False, True),
        objective="energy",
    )
    # Tight leakage cap rejects SLVT candidates while keeping RVT/LVT candidates.
    filtered = search_brom_shapes(
        1024,
        148,
        ways=(4,),
        banks=(2,),
        fins=(2,),
        replica_shares=(4,),
        periph_vt=(None, "lvt", "slvt"),
        auto_size=(False, True),
        selective_precharge=(False, True),
        objective="delay",
        max_leakage_uw=5.0,
        max_min_period_ps=4000.0,
    )
    assert filtered.candidates
    assert all(c.metrics.leakage_uw <= 5.0 for c in filtered.candidates)
    assert all(c.metrics.min_period_ps <= 4000.0 for c in filtered.candidates)
    assert any("max_leakage_uw" in r.reason for r in filtered.rejected)
    assert any("max_min_period_ps" in r.reason for r in filtered.rejected)
    assert len(filtered.candidates) < len(base.candidates)

    for bad_kwargs in (
        {"objective": "power"},
        {"corner": "bogus"},
        {"read_mode": "async"},
        {"periph_vt": "ulvt"},
        {"read_mode": "two_phase", "read_modes": ("two_phase",)},
        {"periph_vt": "lvt", "periph_vts": ("lvt",)},
        {"selective_precharge": True, "selective_precharges": (True,)},
        {"auto_size": True, "auto_sizes": (True,)},
        {"m5_mesh": True, "m5_meshes": (True,)},
        {"max_area_um2": 0.0},
        {"max_clk_q_ps": -1.0},
        {"max_min_period_ps": float("nan")},
        {"max_read_energy_pj": 0.0},
        {"max_leakage_uw": -5.0},
    ):
        with pytest.raises(ValueError):
            search_brom_shapes(256, 148, **bad_kwargs)
    for bad_type in (
        {"selective_precharge": 1},
        {"auto_size": "yes"},
        {"m5_mesh": None},
    ):
        with pytest.raises(TypeError):
            search_brom_shapes(256, 148, **bad_type)


def test_cli_multi_objective_search_reports_and_compiles_winner(tmp_path, capsys):
    report_path = tmp_path / "edp_search.json"
    brom_cli_main(
        [
            "--search",
            "--depth",
            "1024",
            "--word-bits",
            "148",
            "--search-ways",
            "4,8",
            "--search-banks",
            "1,2",
            "--search-replica-shares",
            "4",
            "--search-read-modes",
            "two_phase,edge_flow_through",
            "--search-periph-vts",
            "rvt,lvt",
            "--search-selective-precharge",
            "--search-auto-size",
            "--search-objective",
            "edp",
            "--search-corner",
            "ss",
            "--search-report",
            str(report_path),
        ]
    )
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(report_path.read_text())
    assert stdout_payload == file_payload
    assert file_payload["objective"] == "edp"
    assert file_payload["corner"] == "slow"
    assert file_payload["selected"] in file_payload["pareto"]
    best_params = file_payload["candidates"][0]["parameters"]
    assert best_params["auto_size"] is True
    assert best_params["selective_precharge"] is True

    # End-to-end --search + --pattern + --out propagates winning P2 features into manifest.
    out_dir = tmp_path / "winner_pkg"
    brom_cli_main(
        [
            "--search",
            "--pattern",
            "checker",
            "--depth",
            "32",
            "--word-bits",
            "4",
            "--search-ways",
            "4",
            "--search-banks",
            "2",
            "--search-replica-shares",
            "4",
            "--search-periph-vts",
            "rvt,lvt",
            "--search-selective-precharge",
            "--search-auto-size",
            "--search-objective",
            "delay",
            "--output-dir",
            str(out_dir),
        ]
    )
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["auto_size"] is True
    assert manifest["periph_vt"] == "lvt"
    assert manifest["banks"] == 2
    assert (out_dir / "search.json").is_file()
    assert (out_dir / "macro_tt.lib").is_file()
