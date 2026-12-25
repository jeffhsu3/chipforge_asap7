"""Deterministic & BSIM-CMG 107 SPICE tests for NOR ROM Phase 1B signoff."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest

from chipforge_asap7.devices.rom_signoff import (
    DEFAULT_DVTH_SWEEP_MV,
    HERO_GEOMETRIES,
    M1_OHM_PER_UM,
    M2_OHM_PER_UM,
    M5_OHM_PER_UM,
    SIGMA_VT_1FIN_MV,
    SIGMA_VT_2FIN_MV,
    SIGNOFF_CORNERS,
    V1_OHM,
    build_hero_spec,
    build_power_grid_mesh,
    find_model_card,
    find_osdi,
    render_ir_drop_deck,
    render_leakage_droop_deck,
    render_weak_drive_deck,
    run_ir_drop_analysis,
    run_leakage_droop_point,
    run_weak_drive_point,
    sigma_vt_mv,
)
from chipforge_asap7.devices.rom_signoff import (
    main as signoff_main,
)
from chipforge_asap7.verification.stack import WIRE_CORNER, WIRE_OHM_PER_UM


def _require_spice() -> Path:
    """Return OSDI path or skip (unless ASAP7_REQUIRE_TOOLS=1)."""
    require = os.environ.get("ASAP7_REQUIRE_TOOLS") == "1"
    if shutil.which("ngspice") is None:
        if require:
            pytest.fail("ngspice required when ASAP7_REQUIRE_TOOLS=1")
        pytest.skip("ngspice not installed")
    try:
        find_model_card("7nm_TT_160803.pm")
        osdi = find_osdi()
    except FileNotFoundError as exc:
        if require:
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    return osdi


# ── Deterministic geometry, mismatch & deck-generation checks ─────────────────
def test_sigma_vt_pelgrom_scaling() -> None:
    assert 35.0 <= SIGMA_VT_1FIN_MV <= 45.0
    assert 25.0 <= SIGMA_VT_2FIN_MV <= 32.0
    assert sigma_vt_mv(1) == pytest.approx(SIGMA_VT_1FIN_MV)
    assert sigma_vt_mv(2) == pytest.approx(SIGMA_VT_1FIN_MV / (2.0**0.5))
    assert sigma_vt_mv(12) < sigma_vt_mv(8) < sigma_vt_mv(6) < sigma_vt_mv(2)
    with pytest.raises(ValueError):
        sigma_vt_mv(0)


def test_hero_geometries_and_corners() -> None:
    assert [g.name for g in HERO_GEOMETRIES] == [
        "1024x148_m2_b1",
        "4096x148_m4_b1",
        "8192x148_m8_b2",
        "16384x148_m8_b2",
    ]
    assert [g.half_words for g in HERO_GEOMETRIES] == [256, 512, 512, 1024]
    assert {
        "TT_0.70V_25C",
        "FF_0.77V_125C",
        "SS_0.63V_125C",
        "SS_0.60V_125C",
        "SS_0.55V_125C",
    } <= set(SIGNOFF_CORNERS)
    assert DEFAULT_DVTH_SWEEP_MV[0] == 0.0
    assert DEFAULT_DVTH_SWEEP_MV[-1] == 240.0


def test_weak_drive_and_leakage_decks_render_cleanly(tmp_path: Path) -> None:
    g = HERO_GEOMETRIES[1]  # 4096x148_m4_b1
    spec = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1)
    fake_models = tmp_path / "models.pm"
    fake_osdi = tmp_path / "BSIMCMG107.osdi"

    wd = render_weak_drive_deck(
        spec,
        SIGNOFF_CORNERS["SS_0.63V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_cell_mv=160.0,
        dvth_mux_mv=56.57,
    )
    assert "Vshift_cell WL_FAR WL_SEL_EFF 0.16" in wd
    assert "Vshift_mux YSEL0 YSEL0_EFF 0.05657" in wd
    assert "Ncell_sel" in wd
    assert "NMNM_SEL" in wd
    assert "NMNM_UNS" in wd
    assert ".measure tran clk_q" in wd

    ld_no_k = render_leakage_droop_deck(
        spec,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=120.0,
        mismatch_mode="statistical",
        post_mux_keeper=False,
    )
    assert "Vleak_out G_LEAK_OUT 0 0.12" in ld_no_k
    assert "NBL0_OUTLIER" in ld_no_k
    assert "NMNM_UNS" in ld_no_k
    assert "NMK_SAL0" not in ld_no_k

    ld_k = render_leakage_droop_deck(
        spec,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=120.0,
        mismatch_mode="uniform",
        post_mux_keeper=True,
    )
    assert "Vleak_bg G_LEAK_BG 0 0.12" in ld_k
    assert "NMK_SAL0" in ld_k
    assert "NMK_SAL1" in ld_k


def test_power_grid_mesh_topology_and_strap_scaling() -> None:
    g = HERO_GEOMETRIES[3]  # 16384x148_m8_b2
    meshes = {}
    for s in (16, 32, 64):
        spec = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1, strap_every=s)
        meshes[s] = build_power_grid_mesh(spec, geometry_name=g.name, pdn_tier="m3_ring")
        m = meshes[s]
        # Total tiles preserved exactly across graded X-slices, active tile is 1-tile wide
        assert sum(m.x_slice_tiles) == m.tiles_per_half == 512
        assert m.x_slice_tiles[m.active_slice_idx] == 1
        # All-1 physical WL (unselected_density=1.0): 74 * 8 = 592 physical BLs/bank,
        # while decoupled logical sense-leaf D switching stays at 74/bank!
        assert sum(pw for _, pw, _, _ in m.vss_injection_nodes) == 592
        assert sum(sw for _, _, sw, _ in m.vss_injection_nodes) == 74
        assert m.simultaneous_physical_bits == 1184
        assert m.vss_mid_strap_node in {n for n, _, _, _ in m.vss_injection_nodes}
        # Exact V1 via resistance on the 1-tile active column
        active_v1 = [
            ohm
            for name, _, _, ohm in m.resistors
            if name == f"RV1_c{m.active_slice_idx}_r0"
        ]
        assert active_v1 == [pytest.approx(V1_OHM, rel=1e-4)]

    # 50%-unselected LLM weight pattern scales physical BLs to 333/bank (666 total),
    # while logical sense-leaf D switching remains 74/bank.
    spec64 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1, strap_every=64)
    m_half = build_power_grid_mesh(
        spec64, geometry_name=g.name, pdn_tier="m3_ring", unselected_density=0.5
    )
    assert sum(pw for _, pw, _, _ in m_half.vss_injection_nodes) == 333
    assert sum(sw for _, _, sw, _ in m_half.vss_injection_nodes) == 74
    assert m_half.simultaneous_physical_bits == 666

    # Coarser strap_every reduces strap count and increases intra-strap M1 span resistance
    assert meshes[16].strap_count > meshes[32].strap_count > meshes[64].strap_count
    assert (
        meshes[16].r_active_m1_strap_span_ohm
        < meshes[32].r_active_m1_strap_span_ohm
        < meshes[64].r_active_m1_strap_span_ohm
    )
    # Check sheet-resistance constants match ASAP7 stack
    wires = WIRE_OHM_PER_UM[WIRE_CORNER]
    assert M1_OHM_PER_UM == pytest.approx(wires["M1"])
    assert M2_OHM_PER_UM == pytest.approx(wires["M2"])
    assert M5_OHM_PER_UM == pytest.approx(wires["M5"])

    # PDN tiers have strictly monotonic pin resistance: edge_pins >> m3_ring > m5_mesh
    spec16 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1, strap_every=16)
    m_edge = build_power_grid_mesh(spec16, geometry_name=g.name, pdn_tier="edge_pins")
    m_ring = build_power_grid_mesh(spec16, geometry_name=g.name, pdn_tier="m3_ring")
    m_m5 = build_power_grid_mesh(spec16, geometry_name=g.name, pdn_tier="m5_mesh")
    assert m_edge.r_vss_pin_equiv_ohm > 1000 * m_ring.r_vss_pin_equiv_ohm
    assert m_edge.r_vdd_pin_equiv_ohm > 1000 * m_ring.r_vdd_pin_equiv_ohm
    assert m_ring.r_vss_pin_equiv_ohm > m_m5.r_vss_pin_equiv_ohm

    # IR deck renders unclamped NOFF_C NF (> 20000 on s=64) and decoupled NMP_D NF
    deck_s64 = render_ir_drop_deck(
        spec64,
        meshes[64],
        SIGNOFF_CORNERS["TT_0.70V_25C"],
        models=Path("models.pm"),
        osdi=Path("BSIMCMG107.osdi"),
        ideal_supply=False,
    )
    assert "RM1_c" in deck_s64
    assert "RM2_r0_s0" in deck_s64
    assert "RBAR_VSS_L" in deck_s64
    assert "NACT_C0" in deck_s64
    # On 16384x148 s=64 (W_half=1024 -> off_per_bl=1023), a 64-BL cluster has NF=65472 (> 20000)
    assert f"NF={1023 * 64}" in deck_s64
    # Verify sense-leaf NMP_D sums to 74 logical leaves (not 592 physical BLs)
    nmp_nfs = [int(x) for x in re.findall(r"NMP_D\d+ .* NF=(\d+)", deck_s64)]
    assert sum(nmp_nfs) == 74


def test_selective_precharge_auto_unselected_density_and_hero_spec() -> None:
    """``unselected_density=None`` auto-resolves to 0.0 (selective) or 1.0 (global)."""
    sp_glob = build_hero_spec(4096, 148, 8, 2, fins=1, strap_every=16)
    sp_sel = build_hero_spec(
        4096, 148, 8, 2, fins=1, strap_every=16, selective_precharge=True
    )
    sp_sel_pd = build_hero_spec(
        4096,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        selective_precharge=True,
        prech_delay=16,
    )
    assert sp_glob.selective_precharge is False
    assert sp_sel.selective_precharge is True
    assert sp_sel.prech_delay is not None and sp_sel.prech_delay >= 2
    assert sp_sel_pd.prech_delay == 16

    m_glob = build_power_grid_mesh(
        sp_glob, geometry_name="4096x148_m8_b2", pdn_tier="m5_mesh"
    )
    m_sel = build_power_grid_mesh(
        sp_sel, geometry_name="4096x148_m8_b2", pdn_tier="m5_mesh"
    )
    assert m_glob.unselected_density == pytest.approx(1.0)
    assert sum(pw for _, pw, _, _ in m_glob.vss_injection_nodes) == 592
    assert m_glob.simultaneous_physical_bits == 1184

    assert m_sel.unselected_density == pytest.approx(0.0)
    assert sum(pw for _, pw, _, _ in m_sel.vss_injection_nodes) == 74
    assert sum(sw for _, _, sw, _ in m_sel.vss_injection_nodes) == 74
    assert m_sel.simultaneous_physical_bits == 148

    # Explicit float override is still honored even when selective_precharge=True
    m_sel_override = build_power_grid_mesh(
        sp_sel,
        geometry_name="4096x148_m8_b2",
        pdn_tier="m5_mesh",
        unselected_density=0.5,
    )
    assert m_sel_override.unselected_density == pytest.approx(0.5)
    assert sum(pw for _, pw, _, _ in m_sel_override.vss_injection_nodes) == 333
    assert m_sel_override.simultaneous_physical_bits == 666

    with pytest.raises(ValueError):
        build_power_grid_mesh(
            sp_sel, geometry_name="4096x148_m8_b2", unselected_density=-0.1
        )
    with pytest.raises(ValueError):
        build_power_grid_mesh(
            sp_glob, geometry_name="4096x148_m8_b2", unselected_density=1.1
        )


# ── Real BSIM-CMG 107 SPICE smoke tests (fast, < 20s total) ───────────────────
def test_spice_weak_drive_1fin_vs_2fin_mismatch(tmp_path: Path) -> None:
    """High-Vt shift slows weak-drive read; 2-fin beats 1-fin at same k*sigma."""
    osdi = _require_spice()
    g = HERO_GEOMETRIES[0]  # 1024x148_m2_b1 (fast smoke geometry)
    corner = SIGNOFF_CORNERS["SS_0.63V_125C"]
    sp1 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1)
    sp2 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=2)

    p1_nom = run_weak_drive_point(
        sp1, corner, geometry_name=g.name, dvth_cell_mv=0.0, osdi=osdi, work_dir=tmp_path / "f1_0"
    )
    p1_4s = run_weak_drive_point(
        sp1,
        corner,
        geometry_name=g.name,
        dvth_cell_mv=4.0 * sigma_vt_mv(1),
        osdi=osdi,
        work_dir=tmp_path / "f1_4s",
    )
    p2_4s = run_weak_drive_point(
        sp2,
        corner,
        geometry_name=g.name,
        dvth_cell_mv=4.0 * sigma_vt_mv(2),
        osdi=osdi,
        work_dir=tmp_path / "f2_4s",
    )

    assert p1_nom.passed_2ns
    assert p1_4s.passed_2ns
    assert p2_4s.passed_2ns
    assert p1_nom.clk_q_ps is not None
    assert p1_4s.clk_q_ps is not None
    assert p2_4s.clk_q_ps is not None
    # +4 sigma Vt shift strictly slows down sense & clk_q
    assert p1_4s.clk_q_ps > p1_nom.clk_q_ps
    assert p1_4s.t_sense_100mv_ps is not None and p1_nom.t_sense_100mv_ps is not None
    assert p1_4s.t_sense_100mv_ps > p1_nom.t_sense_100mv_ps
    # At equal 4*sigma, 2-fin has smaller mV shift (113 mV vs 160 mV) and stronger drive
    assert p2_4s.t_sense_100mv_ps is not None
    assert p2_4s.t_sense_100mv_ps < p1_4s.t_sense_100mv_ps


def test_spice_leakage_droop_and_post_mux_keeper(tmp_path: Path) -> None:
    """FF 125C unprogrammed-0 droops over 20ns without keeper; post-mux keeper holds SAL."""
    osdi = _require_spice()
    g = HERO_GEOMETRIES[1]  # 4096x148_m4_b1 (mux=4, W_half=512)
    corner = SIGNOFF_CORNERS["FF_0.77V_125C"]
    sp2 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=2)

    no_keeper = run_leakage_droop_point(
        sp2,
        corner,
        geometry_name=g.name,
        dvth_leak_mv=120.0,
        mismatch_mode="statistical",
        post_mux_keeper=False,
        osdi=osdi,
        work_dir=tmp_path / "nok",
    )
    with_keeper = run_leakage_droop_point(
        sp2,
        corner,
        geometry_name=g.name,
        dvth_leak_mv=120.0,
        mismatch_mode="statistical",
        post_mux_keeper=True,
        osdi=osdi,
        work_dir=tmp_path / "k1",
    )

    assert no_keeper.sal_droop_20ns_mv is not None
    assert with_keeper.sal_droop_20ns_mv is not None
    # Without keeper, 20 ns hold at FF 125C droops heavily and fails
    assert not no_keeper.pass_20ns
    assert no_keeper.sal_droop_20ns_mv > 300.0
    # Post-mux keeper holds SAL firmly across 1 ns, 5 ns, and 20 ns
    assert with_keeper.pass_1ns and with_keeper.pass_5ns and with_keeper.pass_20ns
    assert with_keeper.sal_droop_20ns_mv < 100.0
    assert with_keeper.d_20ns_v is not None and with_keeper.d_20ns_v < 0.05


def test_spice_ir_drop_strap_every_and_m5_mesh(tmp_path: Path) -> None:
    """Coarser strap_every worsens VSS bounce; over-array M5 mesh mitigates IR drop."""
    osdi = _require_spice()
    g = HERO_GEOMETRIES[0]  # 1024x148_m2_b1 (fast BSIM-CMG smoke)
    corner = SIGNOFF_CORNERS["TT_0.70V_25C"]

    sp32 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=2, strap_every=32)
    sp64 = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=2, strap_every=64)

    r32_ring = run_ir_drop_analysis(
        sp32,
        corner,
        geometry_name=g.name,
        pdn_tier="m3_ring",
        osdi=osdi,
        work_dir=tmp_path / "s32_ring",
    )
    r64_ring = run_ir_drop_analysis(
        sp64,
        corner,
        geometry_name=g.name,
        pdn_tier="m3_ring",
        osdi=osdi,
        work_dir=tmp_path / "s64_ring",
    )
    r32_m5 = run_ir_drop_analysis(
        sp32,
        corner,
        geometry_name=g.name,
        pdn_tier="m5_mesh",
        osdi=osdi,
        work_dir=tmp_path / "s32_m5",
    )

    r32_m5_sel = run_ir_drop_analysis(
        sp32,
        corner,
        geometry_name=g.name,
        pdn_tier="m5_mesh",
        unselected_density=0.0,
        osdi=osdi,
        work_dir=tmp_path / "s32_m5_sel",
    )

    assert r32_ring.simultaneous_physical_bits == 296
    assert r32_m5_sel.simultaneous_physical_bits == 148
    assert r32_ring.peak_vss_bounce_mv > 0.0
    assert r64_ring.peak_vss_bounce_mv > r32_ring.peak_vss_bounce_mv
    assert r32_m5.peak_vss_bounce_mv < 0.7 * r32_ring.peak_vss_bounce_mv
    assert r32_m5.peak_vdd_droop_mv < 0.7 * r32_ring.peak_vdd_droop_mv
    # Full physical-WL discharge (M=2, 296 BLs) causes strictly higher VSS bounce than 148 selected-only
    assert r32_m5.peak_vss_bounce_mv > r32_m5_sel.peak_vss_bounce_mv
    assert r32_ring.delay_degradation_ps is not None and r32_ring.delay_degradation_ps > 0.0
    assert r32_m5.delay_degradation_ps is not None
    assert r32_m5.delay_degradation_ps < r32_ring.delay_degradation_ps


def test_spice_ir_drop_selective_precharge_hero_4096x148(tmp_path: Path) -> None:
    """Paired BSIM-CMG 107 global vs selective_precharge=True VSS IR-drop on
    hero ``4096x148 f1 M=8 b=2`` (592 vs 74 discharging BLs/bank)."""
    osdi = _require_spice()
    corner = SIGNOFF_CORNERS["TT_0.70V_25C"]
    sp_glob = build_hero_spec(4096, 148, 8, 2, fins=1, strap_every=16)
    sp_sel = build_hero_spec(
        4096, 148, 8, 2, fins=1, strap_every=16, selective_precharge=True
    )

    r_glob = run_ir_drop_analysis(
        sp_glob,
        corner,
        geometry_name="4096x148_m8_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        osdi=osdi,
        work_dir=tmp_path / "hero_glob",
    )
    r_sel = run_ir_drop_analysis(
        sp_sel,
        corner,
        geometry_name="4096x148_m8_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        osdi=osdi,
        work_dir=tmp_path / "hero_sel",
    )

    assert r_glob.unselected_density == pytest.approx(1.0)
    assert r_glob.simultaneous_physical_bits == 1184
    assert r_sel.unselected_density == pytest.approx(0.0)
    assert r_sel.simultaneous_physical_bits == 148
    # Selective precharge drops VSS bounce >3x and brings hero 4096x148 under 5% VDD
    assert r_sel.peak_vss_bounce_mv < 0.35 * r_glob.peak_vss_bounce_mv
    assert not r_glob.passed_5pct_ir
    assert r_sel.passed_5pct_ir
    assert r_glob.delay_degradation_ps is not None
    assert r_sel.delay_degradation_ps is not None
    assert r_sel.delay_degradation_ps < r_glob.delay_degradation_ps


def test_hero_spec_and_auto_pdn_tier_ce_m5_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build_hero_spec(..., chip_enable=True, selective_precharge=True, m5_mesh=True)``
    auto-defaults ``pdn_tier`` to ``'m5_mesh'`` (with ``spec.m5_mesh_pitch_um``) when
    unspecified while preserving explicit ``pdn_tier`` and pitch overrides."""
    sp_default = build_hero_spec(4096, 148, 8, 2, fins=1, strap_every=16)
    assert sp_default.chip_enable is False
    assert sp_default.m5_mesh is False
    m_default = build_power_grid_mesh(sp_default, geometry_name="4096x148_m8_b2")
    assert m_default.pdn_tier == "m3_ring"

    sp_ce_mesh = build_hero_spec(
        4096,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )
    assert sp_ce_mesh.chip_enable is True
    assert sp_ce_mesh.selective_precharge is True
    assert sp_ce_mesh.m5_mesh is True
    assert sp_ce_mesh.edge_pins is True
    assert sp_ce_mesh.m5_mesh_pitch_um == pytest.approx(10.0)
    assert "_ce" in sp_ce_mesh.macro_name and "_mesh" in sp_ce_mesh.macro_name

    # Auto-defaults to m5_mesh when pdn_tier is unspecified
    m_auto = build_power_grid_mesh(sp_ce_mesh, geometry_name="4096x148_m8_b2")
    assert m_auto.pdn_tier == "m5_mesh"
    assert m_auto.unselected_density == pytest.approx(0.0)
    assert m_auto.simultaneous_physical_bits == 148

    # Preserves explicit pdn_tier overrides even when spec.m5_mesh=True
    m_ring_override = build_power_grid_mesh(
        sp_ce_mesh, geometry_name="4096x148_m8_b2", pdn_tier="m3_ring"
    )
    m_edge_override = build_power_grid_mesh(
        sp_ce_mesh, geometry_name="4096x148_m8_b2", pdn_tier="edge_pins"
    )
    assert m_ring_override.pdn_tier == "m3_ring"
    assert m_edge_override.pdn_tier == "edge_pins"
    assert (
        m_edge_override.r_vss_pin_equiv_ohm
        > m_ring_override.r_vss_pin_equiv_ohm
        > m_auto.r_vss_pin_equiv_ohm
    )

    # T0 guard: 16K selective_precharge=True exceeds the 28-stage cap (half_words > 512)
    with pytest.raises(ValueError, match="28-stage cap"):
        build_hero_spec(
            16384,
            148,
            8,
            2,
            fins=1,
            strap_every=16,
            chip_enable=True,
            selective_precharge=True,
            m5_mesh=True,
        )
    sp_16k_glob = build_hero_spec(
        16384,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        chip_enable=True,
        selective_precharge=False,
        m5_mesh=True,
    )
    assert sp_16k_glob.selective_precharge is False

    # Uses spec.m5_mesh_pitch_um when m5_strap_pitch_um is unspecified, and honors override
    sp_dense = build_hero_spec(
        8192,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        m5_mesh_pitch_um=5.0,
    )
    sp_sparse = build_hero_spec(
        8192,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        m5_mesh_pitch_um=25.0,
    )
    m_dense = build_power_grid_mesh(sp_dense, geometry_name="8192x148_m8_b2")
    m_sparse = build_power_grid_mesh(sp_sparse, geometry_name="8192x148_m8_b2")
    m_sparse_override = build_power_grid_mesh(
        sp_sparse, geometry_name="8192x148_m8_b2", m5_strap_pitch_um=5.0
    )
    assert m_dense.r_vss_pin_equiv_ohm < m_sparse.r_vss_pin_equiv_ohm
    assert m_sparse_override.r_vss_pin_equiv_ohm == pytest.approx(
        m_dense.r_vss_pin_equiv_ohm
    )

    # Verify CLI --chip-enable, --m5-mesh, --periph-vt, and --skew-sense flags
    calls: list[dict[str, object]] = []
    monkeypatch.setattr("chipforge_asap7.devices.rom_signoff.find_osdi", lambda: Path("x.osdi"))

    def _fake_matrix(*_args: object, **kwargs: object) -> list[object]:
        calls.append(kwargs)
        return []

    monkeypatch.setattr("chipforge_asap7.devices.rom_signoff.run_ir_drop_matrix", _fake_matrix)
    out_json = tmp_path / "ir_cli.json"
    assert (
        signoff_main(
            [
                "--analysis",
                "ir-drop",
                "--fins",
                "1",
                "--strap-every",
                "16",
                "--selective-precharge",
                "--chip-enable",
                "--m5-mesh",
                "--periph-vt",
                "lvt",
                "--skew-sense",
                "--out",
                str(out_json),
            ]
        )
        == 0
    )
    assert len(calls) == 1
    assert calls[0]["chip_enable"] is True
    assert calls[0]["m5_mesh"] is True
    assert calls[0]["selective_precharge"] is True
    assert calls[0]["periph_vt"] == "lvt"
    assert calls[0]["skew_sense"] is True
    assert calls[0]["pdn_tiers"] is None


def test_periph_vt_and_skew_sense_hero_spec_and_decks(tmp_path: Path) -> None:
    """``build_hero_spec(..., periph_vt=..., skew_sense=...)`` propagates to all
    signoff SPICE decks while keeping array bitcells and skewed sense NMOS RVT."""
    sp_lvt_sk = build_hero_spec(
        4096,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert sp_lvt_sk.periph_vt == "lvt"
    assert sp_lvt_sk.effective_periph_vt == "lvt"
    assert sp_lvt_sk.skew_sense is True
    assert sp_lvt_sk.array.bitcell.vt == "rvt"
    assert "_plvt" in sp_lvt_sk.macro_name and "_sk" in sp_lvt_sk.macro_name
    assert sp_lvt_sk.sense_lane.row_spec(1).sense_n_fins == 4

    fake_models = tmp_path / "models.pm"
    fake_osdi = tmp_path / "BSIMCMG107.osdi"

    wd = render_weak_drive_deck(
        sp_lvt_sk,
        SIGNOFF_CORNERS["SS_0.63V_125C"],
        models=fake_models,
        osdi=fake_osdi,
    )
    # Peripherals use LVT; array bitcells stay RVT; skewed NAND2 NMOS uses 4-fin RVT.
    assert "ND_DP WL_TOP nandout VDD VDD pmos_lvt" in wd
    assert "NWL_LOAD0 0 WL_M1 0 0 nmos_rvt" in wd
    assert "Ncell_sel BL0_16 WL_SEL_EFF 0 0 nmos_rvt" in wd
    assert "NMNM_SEL SAL YSEL0_EFF BL0_S 0 nmos_lvt" in wd
    assert "NMPA D SAL VDD VDD pmos_lvt" in wd
    assert "NMNA XN SAL 0 0 nmos_rvt L=20n NFIN=4 NF=1" in wd
    assert "NMNB D SAR XN 0 nmos_rvt L=20n NFIN=4 NF=1" in wd

    ld = render_leakage_droop_deck(
        sp_lvt_sk,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=80.0,
        post_mux_keeper=True,
    )
    assert "NBL0_OFF0 BL0_1 G_LEAK_BG 0 0 nmos_rvt" in ld
    assert "NMNM_UNS SAL_MUX G_MUX_OFF BL_UNS 0 nmos_lvt" in ld
    assert "NMNA XN SAL 0 0 nmos_rvt L=20n NFIN=4 NF=1" in ld

    mesh = build_power_grid_mesh(
        sp_lvt_sk, geometry_name="4096x148_m8_b2", pdn_tier="m5_mesh"
    )
    ir = render_ir_drop_deck(
        sp_lvt_sk,
        mesh,
        SIGNOFF_CORNERS["TT_0.70V_25C"],
        models=fake_models,
        osdi=fake_osdi,
    )
    assert "NACT_C0 BLC_0_ACT WL_FAR" in ir and "nmos_rvt L=20n NFIN=1" in ir
    assert "NMP_D0 DC_0 BLC_0_S vdd_lane_local vdd_lane_local pmos_lvt" in ir
    assert "NMN_D0 DC_0 BLC_0_S vss_m3_lane vss_m3_lane nmos_rvt L=20n NFIN=4" in ir


def test_spice_weak_drive_periph_vt_lvt_skew_sense_speedup(tmp_path: Path) -> None:
    """BSIM-CMG 107 weak-drive check: ``periph_vt='lvt', skew_sense=True`` speeds up
    ``clk_q`` at SS 0.63 V 125 C relative to all-RVT baseline."""
    osdi = _require_spice()
    g = HERO_GEOMETRIES[0]  # 1024x148_m2_b1
    corner = SIGNOFF_CORNERS["SS_0.63V_125C"]
    sp_base = build_hero_spec(g.words, g.bits, g.mux, g.banks, fins=1)
    sp_fast = build_hero_spec(
        g.words, g.bits, g.mux, g.banks, fins=1, periph_vt="lvt", skew_sense=True
    )
    p_base = run_weak_drive_point(
        sp_base, corner, geometry_name=g.name, dvth_cell_mv=0.0, osdi=osdi, work_dir=tmp_path / "base"
    )
    p_fast = run_weak_drive_point(
        sp_fast, corner, geometry_name=g.name, dvth_cell_mv=0.0, osdi=osdi, work_dir=tmp_path / "lvt_sk"
    )
    assert p_base.passed_2ns and p_fast.passed_2ns
    assert p_base.clk_q_ps is not None and p_fast.clk_q_ps is not None
    assert p_fast.clk_q_ps < p_base.clk_q_ps


def test_spice_ir_drop_ce_selective_precharge_m5_mesh_hero(tmp_path: Path) -> None:
    """BSIM-CMG 107 IR-drop verification on ``build_hero_spec(..., chip_enable=True,
    selective_precharge=True, m5_mesh=True)`` with auto-defaulted ``m5_mesh`` PDN tier
    vs explicit ``m3_ring`` override."""
    osdi = _require_spice()
    corner = SIGNOFF_CORNERS["TT_0.70V_25C"]
    sp_hero = build_hero_spec(
        4096,
        148,
        8,
        2,
        fins=1,
        strap_every=16,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )

    r_auto_mesh = run_ir_drop_analysis(
        sp_hero,
        corner,
        geometry_name="4096x148_m8_b2",
        osdi=osdi,
        work_dir=tmp_path / "hero_ce_sp_mesh",
    )
    r_ring_override = run_ir_drop_analysis(
        sp_hero,
        corner,
        geometry_name="4096x148_m8_b2",
        pdn_tier="m3_ring",
        osdi=osdi,
        work_dir=tmp_path / "hero_ce_sp_ring",
    )

    assert r_auto_mesh.pdn_tier == "m5_mesh"
    assert r_ring_override.pdn_tier == "m3_ring"
    assert r_auto_mesh.unselected_density == pytest.approx(0.0)
    assert r_auto_mesh.simultaneous_physical_bits == 148
    assert r_auto_mesh.passed_5pct_ir
    assert r_auto_mesh.peak_vss_bounce_mv < r_ring_override.peak_vss_bounce_mv
    assert r_auto_mesh.peak_vdd_droop_mv < r_ring_override.peak_vdd_droop_mv

