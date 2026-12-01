"""Analytical and layout-verified full-macro shape search tests for ASAP7 B-ROM."""

from __future__ import annotations

import json

import pytest

from chipforge_asap7.brom import BromSpec
from chipforge_asap7.brom.search import (
    BROM_MAX_SLICE_BITS,
    BROM_MAX_WORDS,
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
