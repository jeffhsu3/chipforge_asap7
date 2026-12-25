"""Deterministic & BSIM-CMG 107 SPICE tests for B-ROM Phase P2A electrical signoff."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pytest

from chipforge_asap7.brom.extraction import DEFAULT_BROM_STACK_CAP_FF_PER_UM
from chipforge_asap7.brom.signoff import (
    BROM_HERO_GEOMETRIES,
    DEFAULT_DVTH_SWEEP_MV,
    M1_OHM_PER_UM,
    M2_OHM_PER_UM,
    M3_BL_FF_PER_UM,
    M3_OHM_PER_UM,
    M4_OHM_PER_UM,
    M5_OHM_PER_UM,
    SIGMA_VT_1FIN_MV,
    SIGMA_VT_2FIN_MV,
    SIGMA_VT_3FIN_MV,
    SIGNOFF_CORNERS,
    build_brom_hero_spec,
    build_brom_power_grid_mesh,
    find_model_card,
    find_osdi,
    render_brom_ir_drop_deck,
    render_brom_keeper_eval_deck,
    render_brom_leakage_droop_deck,
    render_brom_weak_drive_deck,
    run_brom_ir_drop_analysis,
    run_brom_keeper_eval_point,
    run_brom_leakage_droop_point,
    run_brom_weak_drive_point,
    run_brom_weak_drive_sweep,
    sigma_vt_mv,
)
from chipforge_asap7.brom.signoff import (
    main as signoff_main,
)
from chipforge_asap7.verification.stack import WIRE_CORNER, WIRE_OHM_PER_UM


def _require_spice() -> Path:
    """Return BSIM-CMG 107 OSDI path or skip (fail when ASAP7_REQUIRE_TOOLS=1)."""
    require = os.environ.get("ASAP7_REQUIRE_TOOLS") == "1"
    if shutil.which("ngspice") is None:
        if require:
            pytest.fail("ngspice required when ASAP7_REQUIRE_TOOLS=1")
        pytest.skip("ngspice not installed")
    try:
        find_model_card("7nm_TT_160803.pm")
        find_model_card("7nm_FF_160803.pm")
        find_model_card("7nm_SS_160803.pm")
        osdi = find_osdi()
    except FileNotFoundError as exc:
        if require:
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    return osdi


# ── Deterministic geometry, Pelgrom, PEX calibration & deck-generation checks ─
def test_sigma_vt_pelgrom_scaling() -> None:
    assert 35.0 <= SIGMA_VT_1FIN_MV <= 45.0
    assert 25.0 <= SIGMA_VT_2FIN_MV <= 32.0
    assert 20.0 <= SIGMA_VT_3FIN_MV <= 26.0
    assert sigma_vt_mv(1) == pytest.approx(SIGMA_VT_1FIN_MV)
    assert sigma_vt_mv(2) == pytest.approx(SIGMA_VT_1FIN_MV / (2.0**0.5))
    assert sigma_vt_mv(3) == pytest.approx(SIGMA_VT_1FIN_MV / (3.0**0.5))
    assert sigma_vt_mv(6) < sigma_vt_mv(3) < sigma_vt_mv(2) < sigma_vt_mv(1)
    with pytest.raises(ValueError):
        sigma_vt_mv(0)


def test_hero_geometries_corners_and_fastercap_constants() -> None:
    assert [g.name for g in BROM_HERO_GEOMETRIES] == [
        "64x16_m4_b1",
        "1024x148_m4_b2",
        "4096x148_m8_b1",
        "4096x148_m8_b2",
    ]
    assert [g.replica_blocks for g in BROM_HERO_GEOMETRIES] == [4, 32, 128, 64]
    assert [g.columns for g in BROM_HERO_GEOMETRIES] == [64, 592, 1184, 1184]
    assert {
        "TT_0.70V_25C",
        "FF_0.77V_125C",
        "SS_0.63V_125C",
        "SS_0.60V_125C",
        "SS_0.55V_125C",
    } <= set(SIGNOFF_CORNERS)
    assert DEFAULT_DVTH_SWEEP_MV[0] == 0.0
    assert DEFAULT_DVTH_SWEEP_MV[-1] == 240.0
    # Calibrated FasterCap M3 bitline capacitance (100.9 aF/um) from brom/extraction.py
    assert M3_BL_FF_PER_UM == pytest.approx(DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3"])
    assert M3_BL_FF_PER_UM == pytest.approx(0.1009, rel=1e-4)
    # ASAP7 stack sheet resistances
    wires = WIRE_OHM_PER_UM[WIRE_CORNER]
    assert M1_OHM_PER_UM == pytest.approx(wires["M1"])
    assert M2_OHM_PER_UM == pytest.approx(wires["M2"])
    assert M3_OHM_PER_UM == pytest.approx(wires["M3"])
    assert M4_OHM_PER_UM == pytest.approx(wires["M4"])
    assert M5_OHM_PER_UM == pytest.approx(wires["M5"])


def test_weak_drive_and_leakage_decks_render_cleanly(tmp_path: Path) -> None:
    fake_models = tmp_path / "models.pm"
    fake_osdi = tmp_path / "BSIMCMG107.osdi"

    # Single-bank mux8 with CGEN/sense mismatch and mixed periph_vt='lvt'
    sp_m8 = build_brom_hero_spec(4096, 148, 8, 1, fins=1)
    wd = render_brom_weak_drive_deck(
        sp_m8,
        SIGNOFF_CORNERS["SS_0.63V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_sel_mv=240.0,
        dvth_cgen_mv=84.85,
        dvth_sense_mv=120.0,
        periph_vt="lvt",
    )
    assert "Vshift_sel C_FAR C_SEL_EFF 0.24" in wd
    assert "Vshift_cgen_g GB_PEFF 0 0.08485" in wd
    assert "Vshift_cgen_s SELB_PEFF SELB_L 0.08485" in wd
    assert "Vshift_sense BL_S_SEFF BL_S 0.12" in wd
    # Array stays RVT while spine/CGEN/readout/mux use periph_vt='lvt'
    assert "Nsel_act BL_16 C_SEL_EFF 0 0 nmos_rvt" in wd
    assert "NSP_PA SELB EVH VDD VDD pmos_lvt" in wd
    assert "NRO_P DOUT BL_S_SEFF VDD VDD pmos_lvt" in wd
    assert "NMX8A_NA" in wd
    assert ".measure tran clk_q" in wd

    # Dual-bank mux4 leakage droop: statistical vs uniform, keeperless vs k1s2 feedback vs gated
    sp_b2 = build_brom_hero_spec(1024, 148, 4, 2, fins=2)
    ld_nok = render_brom_leakage_droop_deck(
        sp_b2,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=84.85,
        mismatch_mode="statistical",
        keeper_fins=0,
    )
    assert "Vleak_out G_LEAK_OUT 0 0.08485" in ld_nok
    assert "NBL_OUTLIER" in ld_nok
    assert "NBLT_OFF0" in ld_nok  # dual-bank top bitline leaks into NAND2
    assert "NRO_PA DOUT BL_S VDD VDD" in ld_nok
    assert "NRO_PB DOUT BL_TOP_S VDD VDD" in ld_nok
    assert "NBL_KP0" not in ld_nok

    ld_fb = render_brom_leakage_droop_deck(
        sp_b2,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=80.0,
        mismatch_mode="uniform",
        keeper_fins=1,
        keeper_stack=3,
        keeper_mode="feedback",
    )
    assert "Vleak_bg G_LEAK_BG 0 0.08" in ld_fb
    assert "NBL_KP0" in ld_fb and "NBL_KP1" in ld_fb and "NBL_KP2" in ld_fb
    assert "NBLT_KP2" in ld_fb
    assert "Vken" not in ld_fb

    ld_gated = render_brom_leakage_droop_deck(
        sp_b2,
        SIGNOFF_CORNERS["FF_0.77V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        dvth_leak_mv=84.85,
        mismatch_mode="statistical",
        keeper_fins=1,
        keeper_stack=2,
        keeper_mode="gated",
    )
    assert "Vken K_ENB 0 PWL(" in ld_gated
    assert "NBL_KP1 BL_K0 K_ENB VDD_KP VDD" in ld_gated

    keval = render_brom_keeper_eval_deck(
        sp_b2,
        SIGNOFF_CORNERS["SS_0.63V_125C"],
        models=fake_models,
        osdi=fake_osdi,
        keeper_fins=1,
        keeper_stack=2,
        keeper_mode="gated",
    )
    assert "Vmeas_keeper VDD VDD_KP 0" in keval
    assert "Vken K_ENB 0 PWL(" in keval
    assert ".measure tran i_kp_peak" in keval

    with pytest.raises(ValueError, match="dvth_leak_mv"):
        render_brom_leakage_droop_deck(
            sp_b2,
            SIGNOFF_CORNERS["FF_0.77V_125C"],
            models=fake_models,
            osdi=fake_osdi,
            dvth_leak_mv=-10.0,
        )


def test_power_grid_mesh_pex_calibration_and_pdn_scaling(tmp_path: Path) -> None:
    # 1. Against brom/extraction.py's largest VSS and VDD resistance (ohm) from the edge
    # pins of the drawn macros: the mesh is within 5% under to 20% over it at each wire corner.
    extracted = {
        "typical": {"16x4_m1": (862.3, 855.9), "64x16_m4": (1252.3, 1225.7), "64x16_m4_b2": (1267.6, 1230.5)},
        "roadmap": {"16x4_m1": (1493.0, 1415.8), "64x16_m4": (2228.2, 2059.4), "64x16_m4_b2": (2217.9, 2096.2)},
        "maximum": {"16x4_m1": (2046.9, 1877.8), "64x16_m4": (3066.4, 2761.6), "64x16_m4_b2": (3037.9, 2721.8)},
    }[WIRE_CORNER]
    for name, d, b, w, bk in [
        ("16x4_m1", 16, 4, 1, 1),
        ("64x16_m4", 64, 16, 4, 1),
        ("64x16_m4_b2", 64, 16, 4, 2),
    ]:
        sp = build_brom_hero_spec(d, b, w, bk, fins=2)
        m = build_brom_power_grid_mesh(sp, geometry_name=name, pdn_tier="edge_pin")
        vss, vdd = extracted[name]
        assert 0.95 * vss <= m.r_vss_edge_max_ohm <= 1.2 * vss
        assert 0.95 * vdd <= m.r_vdd_edge_max_ohm <= 1.2 * vdd

    # 2. Hero 4096x148_m8_b1 PDN tier & pitch monotonicity + global vs selective BL count
    sp_4k = build_brom_hero_spec(4096, 148, 8, 1, fins=2)
    m_edge = build_brom_power_grid_mesh(
        sp_4k, geometry_name="4096x148_m8_b1", pdn_tier="edge_pin", selective_precharge=False
    )
    m_20_glb = build_brom_power_grid_mesh(
        sp_4k,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=20.0,
        selective_precharge=False,
    )
    m_10_glb = build_brom_power_grid_mesh(
        sp_4k,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=False,
    )
    m_10_sel = build_brom_power_grid_mesh(
        sp_4k,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=True,
    )

    assert m_edge.simultaneous_physical_bits == 1184
    assert m_20_glb.simultaneous_physical_bits == 1184
    assert m_10_sel.simultaneous_physical_bits == 148
    assert m_10_sel.simultaneous_logical_bits == 148
    assert sum(c[6] for c in m_10_glb.injection_clusters) == 1184
    assert sum(c[6] for c in m_10_sel.injection_clusters) == 148
    assert sum(c[7] for c in m_10_sel.injection_clusters) == 148
    # Denser 10 um pitch has strictly more straps and strictly lower pin/grid resistance than 20 um
    assert len(m_10_glb.m5_strap_xs_um) > len(m_20_glb.m5_strap_xs_um) >= 3
    assert m_edge.r_vss_pin_equiv_ohm > m_20_glb.r_vss_pin_equiv_ohm > m_10_glb.r_vss_pin_equiv_ohm
    assert m_edge.r_vss_edge_max_ohm > 10000.0
    assert m_10_glb.r_vss_edge_max_ohm < m_20_glb.r_vss_edge_max_ohm < m_edge.r_vss_edge_max_ohm

    # Also verify 1024x148_m4_b2 strap count is strictly distinct between 20 um and 10 um
    sp_1k = build_brom_hero_spec(1024, 148, 4, 2, fins=2)
    m1k_20 = build_brom_power_grid_mesh(
        sp_1k, geometry_name="1024x148_m4_b2", pdn_tier="m5_mesh", m5_strap_pitch_um=20.0
    )
    m1k_10 = build_brom_power_grid_mesh(
        sp_1k, geometry_name="1024x148_m4_b2", pdn_tier="m5_mesh", m5_strap_pitch_um=10.0
    )
    assert len(m1k_10.m5_strap_xs_um) > len(m1k_20.m5_strap_xs_um) >= 3
    assert m1k_10.simultaneous_physical_bits == 592

    # Denser tap_every_blocks=16 cuts bottom-block single-column M1 resistance sharply
    m_bot_drawn = build_brom_power_grid_mesh(
        sp_1k,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        active_block="bottom",
    )
    m_bot_t16 = build_brom_power_grid_mesh(
        sp_1k,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        active_block="bottom",
        tap_every_blocks=16,
    )
    assert m_bot_t16.r_active_m1_single_col_ohm < 0.25 * m_bot_drawn.r_active_m1_single_col_ohm

    # Deck renders CGEN, bitline discharge, readout, and output-register switching cleanly
    fake_m = tmp_path / "m.pm"
    fake_o = tmp_path / "b.osdi"
    deck_sel = render_brom_ir_drop_deck(
        sp_4k, m_10_sel, SIGNOFF_CORNERS["TT_0.70V_25C"], models=fake_m, osdi=fake_o
    )
    assert "NCG_L_P1" in deck_sel and "NCG_R_P1" in deck_sel
    assert "NCAND_PASS_L" in deck_sel  # unselected-way passive gate cap preserved
    assert "NACT_C0" in deck_sel and "NRO_P0" in deck_sel and "NREG_PO0" in deck_sel
    nact_nfs = [int(x) for x in re.findall(r"NACT_C\d+ .* NF=(\d+)", deck_sel)]
    assert sum(nact_nfs) == 148
    nreg_nfs = [int(x) for x in re.findall(r"NREG_PO\d+ .* NF=(\d+)", deck_sel)]
    assert sum(nreg_nfs) == 148

    # Validation guards
    with pytest.raises(ValueError, match="unselected_density"):
        build_brom_power_grid_mesh(sp_4k, geometry_name="4096x148_m8_b1", unselected_density=1.2)
    with pytest.raises(ValueError, match="m5_strap_pitch_um"):
        build_brom_power_grid_mesh(sp_4k, geometry_name="4096x148_m8_b1", m5_strap_pitch_um=0.0)
    with pytest.raises(ValueError, match="unknown pdn_tier"):
        build_brom_power_grid_mesh(
            sp_4k,
            geometry_name="4096x148_m8_b1",
            pdn_tier="bogus",  # type: ignore[arg-type]
        )


def test_cli_main_argument_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, list[dict[str, object]]] = {"wd": [], "ld": [], "ir": []}
    monkeypatch.setattr("chipforge_asap7.brom.signoff.find_osdi", lambda: Path("x.osdi"))

    def _fake_wd(*_args: object, **kwargs: object) -> list[object]:
        calls["wd"].append(kwargs)
        return []

    def _fake_ld(*_args: object, **kwargs: object) -> list[object]:
        calls["ld"].append(kwargs)
        return []

    def _fake_ir(*_args: object, **kwargs: object) -> list[object]:
        calls["ir"].append(kwargs)
        return []

    monkeypatch.setattr("chipforge_asap7.brom.signoff.run_brom_weak_drive_signoff", _fake_wd)
    monkeypatch.setattr("chipforge_asap7.brom.signoff.run_brom_leakage_droop_signoff", _fake_ld)
    monkeypatch.setattr("chipforge_asap7.brom.signoff.run_brom_ir_drop_matrix", _fake_ir)

    out_json = tmp_path / "brom_signoff_cli.json"
    rc = signoff_main(
        [
            "--analysis",
            "all",
            "--geometries",
            "1024x148_m4_b2",
            "4096x148_m8_b1",
            "--fins",
            "2",
            "--corners",
            "TT_0.70V_25C",
            "SS_0.63V_125C",
            "--include-cgen-sense-mismatch",
            "--pdn-tiers",
            "edge_pin",
            "m5_mesh",
            "--m5-pitches-um",
            "20",
            "10",
            "--periph-vt",
            "lvt",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text())
    assert payload["sigma_vt_1fin_mv"] == SIGMA_VT_1FIN_MV
    assert payload["m3_bl_ff_per_um"] == pytest.approx(0.1009, rel=1e-4)
    assert len(calls["wd"]) == 1
    assert calls["wd"][0]["include_cgen_sense_mismatch"] is True
    assert calls["wd"][0]["periph_vt"] == "lvt"
    assert len(calls["ld"]) == 1
    assert len(calls["ir"]) == 1
    assert calls["ir"][0]["pdn_configs"] == [
        ("edge_pin", 20.0),
        ("m5_mesh", 20.0),
        ("m5_mesh", 10.0),
    ]
    assert calls["ir"][0]["selective_precharge_modes"] == (False, True)


# ── Real BSIM-CMG 107 SPICE Signoff Tests ─────────────────────────────────────
def test_spice_weak_drive_1fin_2fin_3fin_and_cgen_sense_mismatch(tmp_path: Path) -> None:
    """Bench 1: +6σ Vt shift slows B-ROM read; 2/3-fin beat 1-fin at low-VDD SS 0.55V."""
    osdi = _require_spice()
    g = BROM_HERO_GEOMETRIES[2]  # 4096x148_m8_b1
    ss63 = SIGNOFF_CORNERS["SS_0.63V_125C"]
    ss55 = SIGNOFF_CORNERS["SS_0.55V_125C"]

    sp1 = build_brom_hero_spec(g.depth, g.bits, g.ways, g.banks, fins=1)
    sp2 = build_brom_hero_spec(g.depth, g.bits, g.ways, g.banks, fins=2)
    sp3 = build_brom_hero_spec(g.depth, g.bits, g.ways, g.banks, fins=3)

    # Selector-only vs selector + CGEN/sense mismatch vs periph_vt='lvt' at SS 0.63V
    p1_nom = run_brom_weak_drive_point(
        sp1, ss63, geometry_name=g.name, dvth_sel_mv=0.0, osdi=osdi, work_dir=tmp_path / "f1_0"
    )
    p1_4s = run_brom_weak_drive_point(
        sp1,
        ss63,
        geometry_name=g.name,
        dvth_sel_mv=4.0 * sigma_vt_mv(1),
        osdi=osdi,
        work_dir=tmp_path / "f1_4s",
    )
    p1_4s_cs = run_brom_weak_drive_point(
        sp1,
        ss63,
        geometry_name=g.name,
        dvth_sel_mv=4.0 * sigma_vt_mv(1),
        include_cgen_sense_mismatch=True,
        osdi=osdi,
        work_dir=tmp_path / "f1_4s_cs",
    )
    p1_lvt = run_brom_weak_drive_point(
        sp1,
        ss63,
        geometry_name=g.name,
        dvth_sel_mv=0.0,
        periph_vt="lvt",
        osdi=osdi,
        work_dir=tmp_path / "f1_lvt",
    )
    assert p1_nom.passed_2ns and p1_4s.passed_4ns and p1_lvt.passed_2ns
    assert p1_nom.clk_q_ps is not None and p1_4s.clk_q_ps is not None
    assert p1_4s_cs.clk_q_ps is not None and p1_lvt.clk_q_ps is not None
    assert p1_4s.clk_q_ps > p1_nom.clk_q_ps
    assert p1_4s_cs.clk_q_ps > p1_4s.clk_q_ps
    assert p1_lvt.clk_q_ps < p1_nom.clk_q_ps

    # Low-VDD SS 0.55V 125C 6σ sweep: 1-fin fails 6σ (240 mV) within 4 ns; 2-fin & 3-fin pass!
    sw1 = run_brom_weak_drive_sweep(
        sp1,
        ss55,
        geometry_name=g.name,
        dvth_values_mv=(0.0, 120.0, 240.0),
        osdi=osdi,
        work_dir=tmp_path / "sw1_55",
        jobs=3,
    )
    sw2 = run_brom_weak_drive_sweep(
        sp2,
        ss55,
        geometry_name=g.name,
        dvth_values_mv=(0.0, 120.0, round(6.0 * sigma_vt_mv(2), 2)),
        osdi=osdi,
        work_dir=tmp_path / "sw2_55",
        jobs=3,
    )
    sw3 = run_brom_weak_drive_sweep(
        sp3,
        ss55,
        geometry_name=g.name,
        dvth_values_mv=(0.0, 120.0, round(6.0 * sigma_vt_mv(3), 2)),
        osdi=osdi,
        work_dir=tmp_path / "sw3_55",
        jobs=3,
    )
    assert not sw1.passed_6sigma_4ns
    assert sw2.passed_6sigma_4ns
    assert sw3.passed_6sigma_4ns
    assert sw3.points[-1].clk_q_ps is not None and sw2.points[-1].clk_q_ps is not None
    assert sw3.points[-1].clk_q_ps < sw2.points[-1].clk_q_ps


def test_spice_leakage_droop_ff125c_ways_banks_and_keeper_sizing(tmp_path: Path) -> None:
    """Bench 2: FF 125C -3σ droop fails 20 ns without keeper; k1s1/2/3 & gated k1s2 hold cleanly."""
    osdi = _require_spice()
    ff125 = SIGNOFF_CORNERS["FF_0.77V_125C"]
    ss63 = SIGNOFF_CORNERS["SS_0.63V_125C"]

    # Check representative ways ∈ {1, 4, 8} and banks ∈ {1, 2}
    for ways, banks in ((1, 1), (4, 2), (8, 1)):
        sp = build_brom_hero_spec(1024, 148, ways, banks, fins=2)
        gname = f"1024x148_m{ways}_b{banks}"
        dv_3s = round(3.0 * sigma_vt_mv(2), 2)

        nok = run_brom_leakage_droop_point(
            sp,
            ff125,
            geometry_name=gname,
            dvth_leak_mv=dv_3s,
            mismatch_mode="statistical",
            keeper_fins=0,
            osdi=osdi,
            work_dir=tmp_path / f"{gname}_nok",
        )
        k1s2_fb = run_brom_leakage_droop_point(
            sp,
            ff125,
            geometry_name=gname,
            dvth_leak_mv=dv_3s,
            mismatch_mode="statistical",
            keeper_fins=1,
            keeper_stack=2,
            keeper_mode="feedback",
            osdi=osdi,
            work_dir=tmp_path / f"{gname}_k1s2_fb",
        )
        k1s2_gated = run_brom_leakage_droop_point(
            sp,
            ff125,
            geometry_name=gname,
            dvth_leak_mv=dv_3s,
            mismatch_mode="statistical",
            keeper_fins=1,
            keeper_stack=2,
            keeper_mode="gated",
            check_eval_contention=True,
            eval_corner=ss63,
            osdi=osdi,
            work_dir=tmp_path / f"{gname}_k1s2_gated",
        )
        assert not nok.pass_20ns
        assert nok.bl_droop_20ns_mv is not None and nok.bl_droop_20ns_mv > 300.0
        assert nok.dout_20ns_v is not None and nok.dout_20ns_v > 0.5

        assert k1s2_fb.pass_1ns and k1s2_fb.pass_5ns and k1s2_fb.pass_20ns
        assert k1s2_fb.bl_droop_20ns_mv is not None and k1s2_fb.bl_droop_20ns_mv < 50.0
        assert k1s2_fb.dout_20ns_v is not None and k1s2_fb.dout_20ns_v < 0.05
        assert k1s2_fb.noise_margin_20ns_mv is not None and k1s2_fb.noise_margin_20ns_mv > 200.0

        assert k1s2_gated.pass_1ns and k1s2_gated.pass_5ns and k1s2_gated.pass_20ns
        assert k1s2_gated.eval_contention is not None
        assert k1s2_gated.eval_contention.eval_passed
        assert k1s2_gated.eval_contention.zero_eval_contention
        assert k1s2_gated.eval_contention.peak_contention_ua < 0.25

    # Compare keeper_stack = 1 vs 2 vs 3 evaluation contention on 1024x148_m4_b2 at SS 0.63V
    sp_m4 = build_brom_hero_spec(1024, 148, 4, 2, fins=2)
    ev1 = run_brom_keeper_eval_point(
        sp_m4, ss63, keeper_fins=1, keeper_stack=1, osdi=osdi, work_dir=tmp_path / "ev_s1"
    )
    ev2 = run_brom_keeper_eval_point(
        sp_m4, ss63, keeper_fins=1, keeper_stack=2, osdi=osdi, work_dir=tmp_path / "ev_s2"
    )
    ev3 = run_brom_keeper_eval_point(
        sp_m4, ss63, keeper_fins=1, keeper_stack=3, osdi=osdi, work_dir=tmp_path / "ev_s3"
    )
    assert ev1.eval_passed and ev2.eval_passed and ev3.eval_passed
    assert ev1.peak_contention_ua > ev2.peak_contention_ua > ev3.peak_contention_ua
    assert (
        ev1.eval_delay_penalty_ps is not None
        and ev2.eval_delay_penalty_ps is not None
        and ev3.eval_delay_penalty_ps is not None
    )
    assert ev1.eval_delay_penalty_ps > ev2.eval_delay_penalty_ps > ev3.eval_delay_penalty_ps


def test_spice_ir_drop_hero_1024x148_m4_b2_and_4096x148_m8(tmp_path: Path) -> None:
    """Bench 3: edge_pin vs m5_mesh (20/10 um) and global vs selective_precharge on hero shapes."""
    osdi = _require_spice()
    tt = SIGNOFF_CORNERS["TT_0.70V_25C"]

    # Hero 1: 4096x148 m8 b1 (1,184 BLs global vs 148 BLs selective_precharge)
    sp_4k = build_brom_hero_spec(4096, 148, 8, 1, fins=2)
    r4k_edge = run_brom_ir_drop_analysis(
        sp_4k,
        tt,
        geometry_name="4096x148_m8_b1",
        pdn_tier="edge_pin",
        selective_precharge=False,
        osdi=osdi,
        work_dir=tmp_path / "4k_edge",
    )
    r4k_m20_glb = run_brom_ir_drop_analysis(
        sp_4k,
        tt,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=20.0,
        selective_precharge=False,
        osdi=osdi,
        work_dir=tmp_path / "4k_m20_glb",
    )
    r4k_m10_glb = run_brom_ir_drop_analysis(
        sp_4k,
        tt,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=False,
        osdi=osdi,
        work_dir=tmp_path / "4k_m10_glb",
    )
    r4k_m10_sel = run_brom_ir_drop_analysis(
        sp_4k,
        tt,
        geometry_name="4096x148_m8_b1",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=True,
        osdi=osdi,
        work_dir=tmp_path / "4k_m10_sel",
    )

    assert r4k_edge.simultaneous_physical_bits == 1184
    assert r4k_m10_sel.simultaneous_physical_bits == 148
    # edge_pin suffers severe VDD & VSS collapse; m5_mesh 20um -> 10um -> +selective cuts bounce >10x
    assert not r4k_edge.passed_5pct_ir
    assert r4k_edge.peak_vdd_droop_pct > 25.0
    assert r4k_edge.peak_vss_bounce_pct > 15.0
    assert not r4k_m20_glb.passed_5pct_ir
    assert not r4k_m10_glb.passed_5pct_ir
    assert r4k_m10_sel.passed_5pct_ir
    assert r4k_m10_sel.peak_vss_bounce_mv < 0.35 * r4k_m10_glb.peak_vss_bounce_mv
    assert r4k_m10_glb.peak_vss_bounce_mv < 0.7 * r4k_m20_glb.peak_vss_bounce_mv
    assert r4k_m10_sel.delay_degradation_ps is not None
    assert r4k_m10_glb.delay_degradation_ps is not None
    assert r4k_m10_sel.delay_degradation_ps < r4k_m10_glb.delay_degradation_ps

    # Hero 2: 1024x148 m4 b2 (592 BLs global vs 148 BLs selective_precharge + tap_every_blocks=16)
    sp_1k = build_brom_hero_spec(1024, 148, 4, 2, fins=2)
    r1k_m10_glb = run_brom_ir_drop_analysis(
        sp_1k,
        tt,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=False,
        osdi=osdi,
        work_dir=tmp_path / "1k_m10_glb",
    )
    r1k_m10_sel = run_brom_ir_drop_analysis(
        sp_1k,
        tt,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=True,
        osdi=osdi,
        work_dir=tmp_path / "1k_m10_sel",
    )
    r1k_bot_drawn = run_brom_ir_drop_analysis(
        sp_1k,
        tt,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=True,
        active_block="bottom",
        osdi=osdi,
        work_dir=tmp_path / "1k_bot_drawn",
    )
    r1k_bot_t16 = run_brom_ir_drop_analysis(
        sp_1k,
        tt,
        geometry_name="1024x148_m4_b2",
        pdn_tier="m5_mesh",
        m5_strap_pitch_um=10.0,
        selective_precharge=True,
        active_block="bottom",
        tap_every_blocks=16,
        osdi=osdi,
        work_dir=tmp_path / "1k_bot_t16",
    )
    assert not r1k_m10_glb.passed_5pct_ir
    assert r1k_m10_sel.passed_5pct_ir
    assert r1k_m10_sel.peak_vss_bounce_mv < 0.5 * r1k_m10_glb.peak_vss_bounce_mv
    # Periodic M2 tap bars every 16 blocks bring even bottom-edge block 0 cleanly under 5% VDD
    assert r1k_bot_t16.peak_vss_bounce_mv < 0.5 * r1k_bot_drawn.peak_vss_bounce_mv
    assert r1k_bot_t16.passed_5pct_ir
