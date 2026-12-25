"""Post-layout GDS RC extraction (KPEX + FasterCap) and BSIM-CMG SPICE tests
for the NOR ROM macro.

Hardware/EDA tests run real KLayout flat LVS, KPEX 2.5-D resistance extraction,
FasterCap 3-D BEM capacitance extraction, and BSIM-CMG 107 ``ngspice`` read
simulations.  They skip when a required tool or model card is absent, and fail
instead under ``ASAP7_REQUIRE_TOOLS=1``.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from chipforge_asap7.devices import RomArraySpec, RomBitcellSpec, RomDecoderSpec
from chipforge_asap7.devices.rom_extraction import (
    _DENSE_M3_RE,
    _ROUTED_NET_RE,
    DEFAULT_STACK_CAP_FF_PER_UM,
    DISCREPANCY_THRESHOLD,
    NetParasitics,
    _classify_net,
    _effective_resistance,
    _net_driver_and_sinks,
    _pex_ladders,
    _pex_read_path,
    compare_macro_pex,
    extract_array_subblock_pex,
    extract_macro_parasitics,
    find_default_osdi,
    render_pex_deck,
    simulate_pex,
)
from chipforge_asap7.devices.rom_extraction import (
    main as pex_main,
)
from chipforge_asap7.devices.rom_timing import (
    CORNERS,
    WIRE_FF_PER_UM,
    Stimulus,
    read_path,
    read_sites,
    read_words,
)
from chipforge_asap7.devices.spice import find_default_model_card
from chipforge_asap7.verification.pex import find_fastercap
from chipforge_asap7.verification.rom_macro_lvs import rom_macro_reference
from chipforge_asap7.verification.stack import WIRE_CORNER


def _require_spice(external_tool) -> Path:
    osdi = find_default_osdi()
    card = find_default_model_card()
    if card is None:
        try:
            card = CORNERS["typical"].model_card()
        except FileNotFoundError:
            card = None
    ok = bool(shutil.which("ngspice") and osdi.is_file() and card is not None)
    external_tool(
        ok, "ngspice, BSIM-CMG 107 OSDI binary, or ASAP7 model card is missing"
    )
    return osdi


def _require_fastercap(external_tool) -> Path:
    try:
        exe = find_fastercap()
    except FileNotFoundError:
        exe = None
    external_tool(exe is not None, "FasterCap executable is missing")
    assert exe is not None
    return exe


# ── Fast deterministic unit tests ─────────────────────────────────────────────
def test_stack_cap_table_covers_nor_rom_metals_and_is_below_flat_estimate():
    for layer in ("M2", "M3", "M3_dense", "M4", "M5", "M6"):
        assert 0.05 < DEFAULT_STACK_CAP_FF_PER_UM[layer] < WIRE_FF_PER_UM
    # Dense 36 nm M3 control columns have higher capacitance than 81 nm M3 wordlines.
    assert DEFAULT_STACK_CAP_FF_PER_UM["M3_dense"] > DEFAULT_STACK_CAP_FF_PER_UM["M3"]
    assert DISCREPANCY_THRESHOLD == pytest.approx(0.10)


def test_effective_resistance_exact_for_series_and_parallel_networks():
    nodes = [
        (0, 0.0, 0.0, "M3"),
        (1, 100.0, 0.0, "M3"),
        (2, 200.0, 0.0, "M3"),
    ]
    # Pure series: 100 + 250 = 350 ohm
    r_series = _effective_resistance(
        nodes, [(0, 1, 100.0), (1, 2, 250.0)], src_ids=[0], dst_ids=[2]
    )
    assert r_series == pytest.approx(350.0, rel=1e-6)
    # Parallel branch of 350 ohm || 700 ohm = 233.333... ohm
    r_par = _effective_resistance(
        nodes,
        [(0, 1, 100.0), (1, 2, 250.0), (0, 2, 700.0)],
        src_ids=[0],
        dst_ids=[2],
    )
    assert r_par == pytest.approx(350.0 * 700.0 / (350.0 + 700.0), rel=1e-6)


def test_render_pex_deck_injects_banks2_m5_bridge_elements():
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    sites = read_sites(spec)
    a, b = read_words(spec)
    path = read_path(spec, sites, (a, b), (0, spec.bot_bits))
    fake_pex = {
        "SAMPLE": NetParasitics(
            schematic_name="SAMPLE",
            layout_name="SAMPLE",
            net_class="lane_ctrl",
            r_eff_ohm=950.0,
            r_bot_ohm=250.0,
            r_top_ohm=950.0,
            r_bridge_ohm=620.0,
            c_pex_ff=1.40,
            c_bot_ff=0.45,
            c_top_ff=0.45,
            c_bridge_ff=0.50,
            rext_count=42,
            layer_length_um={"M3": 3.0, "M5": 4.2},
        ),
        "PRECHN": NetParasitics(
            schematic_name="PRECHN",
            layout_name="PRECHN",
            net_class="lane_ctrl",
            r_eff_ohm=920.0,
            r_bot_ohm=240.0,
            r_top_ohm=920.0,
            r_bridge_ohm=600.0,
            c_pex_ff=1.35,
            c_bot_ff=0.42,
            c_top_ff=0.43,
            c_bridge_ff=0.50,
            rext_count=40,
            layer_length_um={"M3": 3.0, "M5": 4.2},
        ),
    }
    deck, nodes = render_pex_deck(
        spec,
        path,
        fake_pex,
        Stimulus((a, b, a), edge=True),
        CORNERS["typical"],
        Path("bsim.osdi"),
        ["Q[0]", f"Q[{spec.bot_bits}]"],
    )
    assert len(nodes) == 2
    assert any(line.startswith("RBR") for line in deck.splitlines())
    assert any(line.startswith("CBR") for line in deck.splitlines())
    assert any(line.startswith("RWT") for line in deck.splitlines())


def test_pex_ladders_routes_top_row_step0_to_bridge_node():
    """For banks=2 macros with top_lane.rows >= 9 (where round(_along * LADDER) == 0),
    top-row-0 devices must attach to {net}@BR rather than bypassing the M5 bridge."""
    from chipforge_asap7.devices.rom_extraction import _pex_ladders

    spec = RomDecoderSpec(
        RomArraySpec(256, 32, RomBitcellSpec(fins=1)),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    assert spec.top_sense_lane.rows >= 9
    # Pick a top-bank bit sitting on top row 0.
    top_r0_leaf = next(
        p.leaf for p in spec.top_sense_lane.leaf_plan if p.row == 0
    )
    top_bit = spec.bot_bits + top_r0_leaf
    a, b = read_words(spec)
    path = read_path(spec, [(a, top_bit)], (a, b), (top_bit,))
    fake_pex = {
        net: NetParasitics(
            schematic_name=net,
            layout_name=net,
            net_class="lane_ctrl",
            r_eff_ohm=1800.0,
            r_bot_ohm=1200.0,
            r_top_ohm=1800.0,
            r_bridge_ohm=1400.0,
            c_pex_ff=3.0,
            c_bot_ff=0.8,
            c_top_ff=0.8,
            c_bridge_ff=1.4,
            rext_count=40,
            layer_length_um={"M3": 4.0, "M5": 3.5},
        )
        for net in ("PRECHN", "SAMPLE", "YSEL<0>")
    }
    _, devs, _ = _pex_ladders(spec, path, fake_pex)
    top_r0_devs = [d for d in devs if d.name.startswith("MST_") and d.name.endswith("_R0")]
    assert top_r0_devs
    for net in ("PRECHN", "SAMPLE", "YSEL<0>"):
        gates = {d.gate for d in top_r0_devs if d.gate.startswith(net)}
        assert gates == {f"{net}@BR"}, f"expected {net}@BR for top row 0, got {gates}"


def test_selective_precharge_classification_and_pex_ladders():
    """Verify selective-precharge net regexes, classification, and split ladders."""
    spec = RomDecoderSpec(
        RomArraySpec(256, 32, RomBitcellSpec(fins=1)),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    assert _DENSE_M3_RE.match("PRECH_SELN")
    assert _ROUTED_NET_RE.match("PRECH_SELN")
    assert _classify_net("PRECH_SELN", spec) == "lane_ctrl"
    assert _classify_net("PRECHN", spec) == "lane_ctrl"

    for row_net in (
        "S_PRECH_SELL_R0",
        "ST_PRECH_SELL_R2",
        "S_PRECHNSA_R0",
        "ST_PRECHNSA_R2",
        "S_PRECHNL0_R0",
        "ST_PRECHNL7_R2",
    ):
        assert _ROUTED_NET_RE.match(row_net), f"{row_net} not matched by _ROUTED_NET_RE"
        assert _classify_net(row_net, spec) == "row_clock"

    top_r0_leaf = next(p.leaf for p in spec.top_sense_lane.leaf_plan if p.row == 0)
    top_bit = spec.bot_bits + top_r0_leaf
    a, b = read_words(spec)
    path = read_path(spec, [(a, top_bit)], (a, b), (top_bit,))
    fake_pex = {
        net: NetParasitics(
            schematic_name=net,
            layout_name=net,
            net_class="lane_ctrl",
            r_eff_ohm=1800.0,
            r_bot_ohm=1200.0,
            r_top_ohm=1800.0,
            r_bridge_ohm=1200.0,
            c_pex_ff=3.0,
            c_bot_ff=0.8,
            c_top_ff=0.8,
            c_bridge_ff=1.4,
            rext_count=40,
            layer_length_um={"M3": 4.0, "M5": 6.5},
        )
        for net in ("PRECH_SELN", "SAMPLE", "YSEL<0>")
    }
    fake_pex["PRECHN"] = NetParasitics(
        schematic_name="PRECHN",
        layout_name="PRECHN",
        net_class="lane_ctrl",
        r_eff_ohm=820.0,
        r_bot_ohm=None,
        r_top_ohm=None,
        r_bridge_ohm=None,
        c_pex_ff=0.80,
        c_bot_ff=None,
        c_top_ff=None,
        c_bridge_ff=None,
        rext_count=16,
        layer_length_um={"M2": 4.5},
    )
    rc, _, _ = _pex_ladders(spec, path, fake_pex)
    rc_nodes = {n for _, na, nb, _ in rc for n in (na, nb)}
    assert "PRECH_SELN@BR" in rc_nodes
    assert "PRECH_SELN@T1" in rc_nodes
    # PRECHN is strictly local AL_HOLD under selective_precharge (must not split)
    assert "PRECHN@BR" not in rc_nodes
    assert "PRECHN@T1" not in rc_nodes

    deck, nodes = render_pex_deck(
        spec,
        path,
        fake_pex,
        Stimulus((a, b, a), edge=True),
        CORNERS["typical"],
        Path("bsim.osdi"),
        [f"Q[{top_bit}]"],
    )
    assert len(nodes) == 1
    assert any(line.startswith("RBR") for line in deck.splitlines())
    assert any(line.startswith("CBR") for line in deck.splitlines())
    assert any(line.startswith("RWT") for line in deck.splitlines())


# ── Real KLayout LVS + KPEX + FasterCap + BSIM-CMG 107 SPICE tests ───────────
def test_extract_macro_parasitics_single_and_dual_bank(tmp_path: Path, require_klayout):
    """Flat KLayout LVS + direct KPEX 2.5-D R + FasterCap-calibrated C on
    ``64x16 f1 M=1`` and ``64x16 f1 M=2 b=2``."""
    spec_s = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=1,
        banks=1,
        flow_through=True,
        edge_pins=True,
    )
    lvs_s, pex_s, br_s, fins_s, rext_s = extract_macro_parasitics(
        spec_s, tmp_path / "m1_b1"
    )
    assert lvs_s.matched
    assert fins_s == rom_macro_reference(spec_s, read_sites(spec_s), name_floating=True).fins
    assert rext_s > 1000
    assert br_s == []
    assert "WL<0>" in pex_s and pex_s["WL<0>"].r_eff_ohm > 0 and pex_s["WL<0>"].c_pex_ff > 0
    assert "BLL<0>" in pex_s and pex_s["BLL<0>"].r_eff_ohm > 0

    spec_d = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    lvs_d, pex_d, br_d, fins_d, rext_d = extract_macro_parasitics(
        spec_d, tmp_path / "m2_b2"
    )
    assert lvs_d.matched
    assert fins_d == rom_macro_reference(spec_d, read_sites(spec_d), name_floating=True).fins
    assert rext_d > 1000
    assert "BLL<0>" in pex_d and "BLLT<0>" in pex_d
    assert "S_SAL0" in pex_d and pex_d["S_SAL0"].net_class == "mux_sense_node"
    assert pex_d["S_SAL0"].r_eff_ohm > 0 and pex_d["S_SAL0"].c_pex_ff > 0
    assert pex_d["WL<0>"].r_bot_ohm is not None and pex_d["WL<0>"].r_top_ohm is not None
    # Dual-bank vertical M5 bridges must be extracted for PRECHN, SAMPLE, YSEL<0..1>.
    bridge_names = {b.net for b in br_d}
    assert {"PRECHN", "SAMPLE", "YSEL<0>", "YSEL<1>"} <= bridge_names
    for br in br_d:
        assert br.m5_length_um > 1.0
        assert br.bridge_r_ohm > 100.0
        assert br.bridge_c_ff > 0.1
        assert br.bot_r_eff_ohm > 0.0
        # Parallel 2-track M5 bridges (straddling controller and lane) can make
        # top_r_eff_ohm competitive with or below bot_r_eff_ohm, while always
        # exceeding the bridge resistance alone by the top-lane M3 branch.
        assert br.top_r_eff_ohm > br.bridge_r_ohm


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks"),
    [
        (64, 16, 2, 2),
        (128, 16, 8, 2),
    ],
)
def test_extract_macro_parasitics_selective_precharge(
    tmp_path: Path,
    require_klayout,
    words: int,
    bits: int,
    mux: int,
    banks: int,
):
    """Flat KLayout LVS + KPEX 2.5-D R + FasterCap-calibrated C extraction on
    selective-precharge dual-bank macros (``64x16 M=2 b=2`` and ``128x16 M=8 b=2``)."""
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1)),
        mux=mux,
        banks=banks,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    lvs, pex, bridges, fins, rext = extract_macro_parasitics(
        spec, tmp_path / f"{words}x{bits}_m{mux}_b{banks}_sp"
    )
    assert lvs.matched
    assert fins == rom_macro_reference(spec, read_sites(spec), name_floating=True).fins
    assert rext > 1000

    # PRECHN (AL_HOLD) stays strictly local between controller and address latches
    assert "PRECHN" in pex
    prechn = pex["PRECHN"]
    assert math.isfinite(prechn.r_eff_ohm) and prechn.r_eff_ohm > 0.0
    assert math.isfinite(prechn.c_pex_ff) and prechn.c_pex_ff > 0.0
    assert prechn.r_bot_ohm is None
    assert prechn.r_top_ohm is None
    assert prechn.r_bridge_ohm is None
    assert "M5" not in prechn.layer_length_um

    # PRECH_SELN is classified as lane_ctrl and spans both banks via 2-track M5 bridge
    assert "PRECH_SELN" in pex
    ps = pex["PRECH_SELN"]
    assert ps.net_class == "lane_ctrl"
    assert math.isfinite(ps.r_eff_ohm) and ps.r_eff_ohm > 0.0
    assert math.isfinite(ps.c_pex_ff) and ps.c_pex_ff > 0.0
    assert ps.r_bot_ohm is not None and ps.r_bot_ohm > 0.0
    assert ps.r_top_ohm is not None and ps.r_top_ohm > 0.0
    assert ps.r_bridge_ohm is not None and ps.r_bridge_ohm > 0.0

    # Selective row-local clock nets are extracted, classified as row_clock, and finite
    expected_row_nets = [
        "S_PRECH_SELL_R0",
        "ST_PRECH_SELL_R0",
        "S_PRECHNSA_R0",
        "ST_PRECHNSA_R0",
        *(f"S_PRECHNL{w}_R0" for w in range(mux)),
        *(f"ST_PRECHNL{w}_R0" for w in range(mux)),
    ]
    for rnet in expected_row_nets:
        assert rnet in pex, f"missing selective row net {rnet}"
        rp = pex[rnet]
        assert rp.net_class == "row_clock"
        assert math.isfinite(rp.r_eff_ohm) and rp.r_eff_ohm > 0.0
        assert math.isfinite(rp.c_pex_ff) and rp.c_pex_ff > 0.0

    # Dual-bank vertical M5 bridges cover PRECH_SELN, SAMPLE, YSEL<0..M-1> (not PRECHN)
    by_net = {b.net: b for b in bridges}
    expected_bridges = {"PRECH_SELN", "SAMPLE", *(f"YSEL<{w}>" for w in range(mux))}
    assert set(by_net) == expected_bridges
    assert "PRECHN" not in by_net

    # PRECH_SELN bridge matches 2-track parallel M5 bridge expectation (same topology as SAMPLE/YSEL)
    assert len(spec.bridge_m5_tracks["PRECH_SELN"]) == 2
    br_ps = by_net["PRECH_SELN"]
    br_smp = by_net["SAMPLE"]
    br_y0 = by_net["YSEL<0>"]
    decoder_h_um = spec.height / 1000.0
    assert br_ps.m5_length_um > 2.0 * decoder_h_um
    assert br_ps.m5_length_um == pytest.approx(br_y0.m5_length_um, rel=0.15)
    assert br_ps.bridge_r_ohm > 100.0
    assert br_ps.bridge_c_ff > 0.1
    assert br_ps.top_r_eff_ohm > br_ps.bridge_r_ohm
    assert 0.6 * br_smp.bridge_r_ohm <= br_ps.bridge_r_ohm <= 1.4 * br_smp.bridge_r_ohm


def test_pex_vs_analytical_spice_both_banks_and_corners(
    tmp_path: Path, require_klayout, external_tool
):
    """End-to-end extracted-RC BSIM-CMG 107 SPICE vs analytical wire-RC on
    ``64x16 f1 M=2 b=2`` across TT & SS, bottom & top banks, and both mux ways."""
    osdi = _require_spice(external_tool)
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    report = compare_macro_pex(
        spec,
        tmp_path / "cmp_m2_b2",
        corners=("typical", "slow"),
        osdi=osdi,
        measure_min_period=False,
        check_both_banks=True,
        check_mux_ways=(0, 1),
    )
    assert report.lvs_matched
    assert (tmp_path / "cmp_m2_b2/pex_comparison.json").is_file()
    loaded = json.loads((tmp_path / "cmp_m2_b2/pex_comparison.json").read_text())
    assert loaded["macro"] == spec.macro_name
    # 2 banks x 2 mux ways x 2 corners = 8 timing rows
    assert len(report.timing) == 8
    assert {t.bank for t in report.timing} == {"bottom", "top"}
    assert {t.corner for t in report.timing} == {"typical", "slow"}
    assert {t.mux_way for t in report.timing} == {0, 1}
    for row in report.timing:
        assert row.analytical_passed
        assert row.pex_passed, row.pex_errors
        assert row.pex_clk_q_rise_ps > 0 and row.pex_clk_q_fall_ps > 0
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{row.corner} {row.bank} way={row.mux_way}: "
            f"clk_q_delta_pct={row.clk_q_delta_pct:+.2f}% exceeds 5%"
        )
        # Slow corner must be slower than typical under extracted RC as well
    tt_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "typical"
    )
    ss_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "slow"
    )
    assert ss_max > tt_max


def test_pex_vs_analytical_spice_selective_precharge(
    tmp_path: Path, require_klayout, external_tool
):
    """Cross-branch post-layout PEX vs analytical BSIM-CMG 107 SPICE on
    ``64x16 f1 M=2 b=2 selective_precharge=True`` across TT & SS and both banks."""
    osdi = _require_spice(external_tool)
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    report = compare_macro_pex(
        spec,
        tmp_path / "cmp_m2_b2_sp",
        corners=("typical", "slow"),
        osdi=osdi,
        measure_min_period=False,
        check_both_banks=True,
        check_mux_ways=(0, 1),
    )
    assert report.lvs_matched
    assert len(report.timing) == 8
    assert {t.bank for t in report.timing} == {"bottom", "top"}
    assert {t.corner for t in report.timing} == {"typical", "slow"}
    assert {t.mux_way for t in report.timing} == {0, 1}
    for row in report.timing:
        assert row.analytical_passed
        assert row.pex_passed, row.pex_errors
        assert row.pex_clk_q_rise_ps > 0 and row.pex_clk_q_fall_ps > 0
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{row.corner} {row.bank} way={row.mux_way}: "
            f"clk_q_delta_pct={row.clk_q_delta_pct:+.2f}% exceeds 5%"
        )
    tt_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "typical"
    )
    ss_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "slow"
    )
    assert ss_max > tt_max


def test_array_subblock_full_open_pex_with_fastercap(
    tmp_path: Path, require_klayout, external_tool
):
    """Full unmodified ``verification.pex.run_open_pex`` (KLayout LVS + KPEX R +
    FasterCap 3-D Maxwell C) on a compact ``4x3 f1`` NOR ROM array sub-block."""
    _require_fastercap(external_tool)
    array_spec = RomArraySpec(4, 3, RomBitcellSpec(fins=1), strap_every=2)
    sites = {(0, 0), (1, 0), (3, 1), (2, 2)}
    res = extract_array_subblock_pex(
        array_spec,
        sites,
        tmp_path / "sub4x3",
        capacitance=True,
        capacitance_tolerance=0.10,
        capacitance_mesh_area_um2=0.5,
        fastercap_threads=4,
    )
    assert res.lvs.matched
    assert res.post_layout_netlist.is_file()
    assert res.capacitance_csv.is_file()
    assert len(res.resistance_csv.read_text().splitlines()) > 50
    cap_text = res.capacitance_csv.read_text()
    assert "BL<0>" in cap_text and "WL<0>" in cap_text


def test_ce_and_m5_mesh_classification_driver_sinks_deck_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Deterministic checks for ``CE`` regex/classification/port anchoring, ``VCE``
    emission in ``render_pex_deck``, and ``--chip-enable`` / ``--m5-mesh`` CLI flags."""
    spec_edge = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    spec_internal = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=False,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=False,
    )
    spec_no_ce = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )

    assert _ROUTED_NET_RE.match("CE")
    assert _classify_net("CE", spec_edge) == "input_pin"
    assert _classify_net("CE", spec_internal) == "input_pin"

    # With edge_pins=True, CE carries both a bottom-edge M5 pin label and an
    # internal controller M3 label; driver must anchor on the bottom-edge M5 port.
    edge_ports = [
        (10, 5200.0, 1450.0, "M3"),
        (11, 5180.0, 12.0, "M5"),
        (12, 5220.0, 1250.0, "Gate"),
        (13, 5300.0, 1250.0, "Gate"),
    ]
    src_e, dst_e, bot_e, top_e = _net_driver_and_sinks("CE", spec_edge, edge_ports)
    assert src_e == [11]
    assert dst_e == [12, 13]
    assert bot_e == [12, 13]
    assert top_e == []

    # With edge_pins=False, CE has only its internal controller M3 pin label.
    int_ports = [
        (20, 5200.0, 1450.0, "M3"),
        (21, 5220.0, 1250.0, "Gate"),
        (22, 5300.0, 1250.0, "Gate"),
    ]
    src_i, dst_i, bot_i, top_i = _net_driver_and_sinks("CE", spec_internal, int_ports)
    assert src_i == [20]
    assert dst_i == [21, 22]
    assert bot_i == [21, 22]
    assert top_i == []

    sites = read_sites(spec_edge)
    a, b = read_words(spec_edge)
    path_ce = read_path(spec_edge, sites, (a, b), (0,))
    fake_ce_pex = {
        "CE": NetParasitics(
            schematic_name="CE",
            layout_name="CE",
            net_class="input_pin",
            r_eff_ohm=380.0,
            r_bot_ohm=None,
            r_top_ohm=None,
            r_bridge_ohm=None,
            c_pex_ff=0.37,
            c_bot_ff=None,
            c_top_ff=None,
            c_bridge_ff=None,
            rext_count=21,
            layer_length_um={"M3": 0.9, "M4": 0.12, "M5": 1.45},
        )
    }
    rc, devs, _ = _pex_ladders(spec_edge, path_ce, fake_ce_pex)
    rc_nodes = {n for _, na, nb, _ in rc for n in (na, nb)}
    assert {"CE", "CE@1", "CE@2", "CE@3", "CE@4"} <= rc_nodes
    ce_gates = {d.gate for d in devs if d.gate.startswith("CE")}
    assert ce_gates == {"CE@4"}

    deck_ce, _ = render_pex_deck(
        spec_edge,
        path_ce,
        fake_ce_pex,
        Stimulus((a, b, a), edge=True),
        CORNERS["typical"],
        Path("bsim.osdi"),
        ["Q[0]"],
    )
    vce_lines = [ln for ln in deck_ce.splitlines() if ln.startswith("VCE ")]
    assert len(vce_lines) == 1
    assert f"{CORNERS['typical'].vdd:g}" in vce_lines[0]

    path_no_ce = read_path(spec_no_ce, read_sites(spec_no_ce), (a, b), (0,))
    deck_no_ce, _ = render_pex_deck(
        spec_no_ce,
        path_no_ce,
        {},
        Stimulus((a, b, a), edge=True),
        CORNERS["typical"],
        Path("bsim.osdi"),
        ["Q[0]"],
    )
    assert not any(ln.startswith("VCE ") for ln in deck_no_ce.splitlines())

    captured: dict[str, object] = {}

    class _DummyReport:
        def to_dict(self) -> dict[str, object]:
            return {"ok": True}

    def _fake_compare(spec: RomDecoderSpec, out_dir: Path, **kwargs: object) -> _DummyReport:
        captured["spec"] = spec
        captured["out_dir"] = out_dir
        captured["kwargs"] = kwargs
        return _DummyReport()

    monkeypatch.setattr("chipforge_asap7.devices.rom_extraction.compare_macro_pex", _fake_compare)
    rc_code = pex_main(
        [
            "--words",
            "64",
            "--bits",
            "16",
            "--mux",
            "2",
            "--banks",
            "2",
            "--selective-precharge",
            "--chip-enable",
            "--m5-mesh",
            "--m5-mesh-pitch-um",
            "8.0",
            "--no-min-period",
            "--out",
            str(tmp_path / "cli_pex"),
        ]
    )
    assert rc_code == 0
    cli_spec = captured["spec"]
    assert isinstance(cli_spec, RomDecoderSpec)
    assert cli_spec.chip_enable is True
    assert cli_spec.selective_precharge is True
    assert cli_spec.m5_mesh is True
    assert cli_spec.m5_mesh_pitch_um == pytest.approx(8.0)


def test_extract_macro_parasitics_ce_and_m5_mesh_with_fastercap(
    tmp_path: Path, require_klayout, external_tool
):
    """Flat KLayout LVS + KPEX ``RNetExtractor`` + FasterCap 3-D C extraction on
    ``64x16 f1 M=2 b=2`` with ``chip_enable=True, selective_precharge=True`` across
    internal M3 ``CE`` (`edge_pins=False`) and ``m5_mesh=True, edge_pins=True``."""
    fastercap_exe = _require_fastercap(external_tool)

    spec_int = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=False,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=False,
    )
    lvs_int, pex_int, _, fins_int, rext_int = extract_macro_parasitics(
        spec_int, tmp_path / "ce_internal_m3"
    )
    assert lvs_int.matched
    assert fins_int == rom_macro_reference(spec_int, read_sites(spec_int), name_floating=True).fins
    assert rext_int > 1000
    assert "CE" in pex_int
    ce_int = pex_int["CE"]
    assert ce_int.net_class == "input_pin"
    assert math.isfinite(ce_int.r_eff_ohm) and ce_int.r_eff_ohm > 0.0
    assert math.isfinite(ce_int.c_pex_ff) and ce_int.c_pex_ff > 0.0
    assert "M3" in ce_int.layer_length_um
    assert "M5" not in ce_int.layer_length_um

    spec_mesh = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    assert len(spec_mesh.vss_mesh_columns) >= 4
    lvs_m, pex_m, bridges_m, fins_m, rext_m = extract_macro_parasitics(
        spec_mesh, tmp_path / "ce_m5_mesh"
    )
    assert lvs_m.matched
    assert fins_m == rom_macro_reference(spec_mesh, read_sites(spec_mesh), name_floating=True).fins
    assert rext_m > 1000
    assert "VDD" not in pex_m and "VSS" not in pex_m
    assert "CE" in pex_m
    ce_m = pex_m["CE"]
    assert ce_m.net_class == "input_pin"
    assert {"M3", "M4", "M5"} <= set(ce_m.layer_length_um)
    # Bottom-edge M5 pin -> V4 -> M4 pad -> V3 -> controller M3 strictly adds R and C
    # KPEX rounds each resistance to 1 mΩ. Every corner adds < 50 Ω.
    extra = {"typical": 44.658, "roadmap": 45.840, "maximum": 48.542}[WIRE_CORNER]
    assert ce_m.r_eff_ohm - ce_int.r_eff_ohm == pytest.approx(extra, abs=0.002)
    assert ce_m.c_pex_ff > ce_int.c_pex_ff + 0.10

    # Zero misclassified routed signal nets (only async RESETN uses 'other').
    misclassified = {
        name: np_.net_class
        for name, np_ in pex_m.items()
        if np_.net_class == "other" and name != "RESETN"
    }
    assert misclassified == {}
    assert {b.net for b in bridges_m} == {"PRECH_SELN", "SAMPLE", "YSEL<0>", "YSEL<1>"}

    # Verify multi-strap VDD/VSS M5 + M3 VSS riser + WL M3 array coupon passes
    # KLayout flat LVS + KPEX extraction context + FasterCap 3-D BEM Maxwell solver.
    import gdspy
    import klayout.db as kdb
    from klayout_pex.fastercap.fastercap_input_builder import FasterCapInputBuilder
    from klayout_pex.fastercap.fastercap_runner import (
        fastercap_parse_capacitance_matrix,
    )
    from klayout_pex.klayout.lvsdb_extractor import KLayoutExtractionContext
    from klayout_pex.tech_info import TechInfo

    from chipforge_asap7.layout.layers import PIN_LAYERS, box
    from chipforge_asap7.verification.lvs import run_lvs
    from chipforge_asap7.verification.pex import _run_fastercap
    from chipforge_asap7.verification.stack import write_kpex_technology

    cdir = tmp_path / "m5_mesh_fc_coupon"
    cdir.mkdir(parents=True, exist_ok=True)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    cell = lib.new_cell("m5_mesh_coupon")
    box(cell, "BOUNDARY", -100, -100, 900, 1300)
    # Drawn NOR-array M2 VSS straps + tile S M3 VSS riser + WL<0>/WL<1> M3 + multi-port M5 VSS/VDD mesh
    for y_s in (100, 1100):
        box(cell, "M2", 0, y_s - 9, 800, y_s + 9)
    for idx, x_wl in enumerate((109, 199)):
        box(cell, "M3", x_wl - 9, 0, x_wl + 9, 1200)
        cell.add(gdspy.Label(f"WL_{idx}", (x_wl, 600), layer=PIN_LAYERS["M3"][0], texttype=PIN_LAYERS["M3"][1]))
    for x_s, x_m5_vss, x_m5_vdd in ((154, 156, 252), (478, 492, 588)):
        box(cell, "M3", x_s - 9, 86, x_s + 9, 1114)
        for y_s in (100, 1100):
            box(cell, "V2", x_s - 9, y_s - 9, x_s + 9, y_s + 9)
        box(cell, "V3", x_s - 9, 300 - 12, x_s + 9, 300 + 12)
        box(cell, "M4", min(x_s, x_m5_vss) - 24, 300 - 12, max(x_s, x_m5_vss) + 24, 300 + 12)
        box(cell, "V4", x_m5_vss - 12, 300 - 12, x_m5_vss + 12, 300 + 12)
        box(cell, "M5", x_m5_vss - 12, 0, x_m5_vss + 12, 1200)
        cell.add(gdspy.Label("VSS", (x_m5_vss, 12), layer=PIN_LAYERS["M5"][0], texttype=PIN_LAYERS["M5"][1]))
        box(cell, "V4", x_m5_vdd - 12, 700 - 12, x_m5_vdd + 12, 700 + 12)
        box(cell, "M5", x_m5_vdd - 12, 0, x_m5_vdd + 12, 1200)
        cell.add(gdspy.Label("VDD", (x_m5_vdd, 12), layer=PIN_LAYERS["M5"][0], texttype=PIN_LAYERS["M5"][1]))
    box(cell, "M4", 0, 700 - 12, 800, 700 + 12)

    gds = cdir / "m5_mesh_coupon.gds"
    lib.write_gds(str(gds))
    sch = cdir / "m5_mesh_coupon.sp"
    sch.write_text(".SUBCKT m5_mesh_coupon WL_0 WL_1 VDD VSS\n.ENDS m5_mesh_coupon\n.END\n")
    lvs_c = run_lvs(gds, sch, cdir / "lvs", cell_name="m5_mesh_coupon", compare=True, flat=True)
    assert lvs_c.matched, lvs_c.log.read_text()

    tech_path = write_kpex_technology(cdir / "tech.pb.json")
    tech = TechInfo.from_json(str(tech_path), dielectric_filter=None)
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(str(lvs_c.report))
    ctx = KLayoutExtractionContext.prepare_extraction(
        lvsdb=lvsdb, top_cell="m5_mesh_coupon", tech=tech, blackbox_devices=False
    )
    gen = FasterCapInputBuilder(
        pex_context=ctx, tech_info=tech, k_void=3.5, delaunay_amax=0.25, delaunay_b=1.0
    ).build()
    fc_dir = cdir / "fc"
    fc_dir.mkdir()
    inp = Path(gen.write_fastcap(output_dir_path=str(fc_dir), prefix="mesh_")).resolve()
    fc_log = fc_dir / "fastercap.log"
    _run_fastercap(
        fastercap_exe,
        inp,
        fc_log,
        tolerance=0.08,
        d_coeff=1.0,
        refinement=0.5,
        library_dir=None,
        threads=4,
        timeout=180.0,
    )
    mat = fastercap_parse_capacitance_matrix(str(fc_log)).averaged_off_diagonals()
    cond_names = {n.split("_", 1)[1] if "_" in n else n for n in mat.conductor_names}
    assert {"VDD", "VSS", "WL_0", "WL_1"} <= cond_names


def test_pex_vs_analytical_spice_ce_selective_precharge_m5_mesh(
    tmp_path: Path, require_klayout, external_tool
):
    """Post-layout PEX vs analytical BSIM-CMG 107 SPICE on ``64x16 f1 M=2 b=2``
    with ``chip_enable=True, selective_precharge=True, m5_mesh=True, edge_pins=True``
    across TT & SS, both banks, both mux ways, plus ``CE=0`` read-inhibit check."""
    osdi = _require_spice(external_tool)
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )
    report = compare_macro_pex(
        spec,
        tmp_path / "cmp_ce_sp_mesh",
        corners=("typical", "slow"),
        osdi=osdi,
        measure_min_period=False,
        check_both_banks=True,
        check_mux_ways=(0, 1),
    )
    assert report.lvs_matched
    assert "_ce" in report.macro and "_mesh" in report.macro
    assert "CE" in report.nets and report.nets["CE"].net_class == "input_pin"
    assert len(report.timing) == 8
    assert {t.bank for t in report.timing} == {"bottom", "top"}
    assert {t.corner for t in report.timing} == {"typical", "slow"}
    assert {t.mux_way for t in report.timing} == {0, 1}
    for row in report.timing:
        assert row.analytical_passed
        assert row.pex_passed, row.pex_errors
        assert row.pex_clk_q_rise_ps > 0 and row.pex_clk_q_fall_ps > 0
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{row.corner} {row.bank} way={row.mux_way}: "
            f"clk_q_delta_pct={row.clk_q_delta_pct:+.2f}% exceeds 5%"
        )
    tt_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "typical"
    )
    ss_max = max(
        max(r.pex_clk_q_rise_ps, r.pex_clk_q_fall_ps)
        for r in report.timing
        if r.corner == "slow"
    )
    assert ss_max > tt_max

    # Also verify post-layout extracted-RC SPICE honors CE: 1 -> 0 -> 1 read inhibit
    sites = read_sites(spec)
    w_one, w_zero = read_words(spec)
    path = _pex_read_path(spec, sites, (w_one, w_zero), (0,))
    stim_ce = Stimulus(
        (w_one, w_zero, w_zero),
        low=600.0,
        high=600.0,
        tail=600.0,
        edge=True,
        ce_reads=(1, 0, 1),
    )
    wf_ce = simulate_pex(
        spec,
        path,
        report.nets,
        stim_ce,
        CORNERS["typical"],
        osdi,
        ("Q[0]",),
        tmp_path / "cmp_ce_sp_mesh/spice/ce_inhibit",
    )
    # Read 0 (CE=1, w_one) drives Q[0]=1; Read 1 (CE=0, w_zero) is inhibited so Q[0]
    # holds 1; Read 2 (CE=1, w_zero) executes and discharges/drives Q[0]=0.
    assert wf_ce.at("Q[0]", stim_ce.rise(1)) > 0.8 * CORNERS["typical"].vdd
    assert wf_ce.at("Q[0]", stim_ce.rise(2)) > 0.8 * CORNERS["typical"].vdd
    assert wf_ce.at("Q[0]", stim_ce.stop) < 0.2 * CORNERS["typical"].vdd


def test_row0_replica_ready_ports_read_path_and_periph_vt_skew_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Deterministic checks for row-0 replica physical bit mapping, ``READY``
    driver/sink anchoring, ``_pex_read_path`` shifted bitlines, and
    ``--periph-vt`` / ``--skew-sense`` CLI flags."""
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    lane = spec.sense_lane
    assert lane.replica_row == lane.rows - 1
    assert spec.replica_bit == spec.bot_phys_data_bits
    assert lane.data_phys_offset == 0
    assert lane.phys_bit_of(0, 0) == 0
    assert lane.phys_bit_of(0, 1) == 1
    assert spec.top_sense_lane.phys_bit_of(0, 0) == 0

    # READY anchors driver on replica nSD/pSD (< cells.height) and sinks on
    # all controller Gate ports (>= cells.height - 50).
    ready_ports = [
        (1, 5100.0, float(spec.cells.height) - 420.0, "nSD"),
        (2, 5100.0, float(spec.cells.height) - 70.0, "pSD"),
        (3, 5100.0, float(spec.cells.height) - 200.0, "M3"),
        (4, 5300.0, float(spec.cells.height) + 150.0, "Gate"),
        (5, 5500.0, float(spec.cells.height) + 400.0, "Gate"),
    ]
    src, dst, bot, top = _net_driver_and_sinks("READY", spec, ready_ports)
    assert src == [1]
    assert dst == [4, 5]
    assert bot == [4, 5]
    assert top == []

    # _pex_read_path keeps physical bitlines 0 & 1 (and replica) for bit 0.
    sites = read_sites(spec)
    a, b = read_words(spec)
    path = _pex_read_path(spec, sites, (a, b), (0,))
    kept_bot_bits = {
        int(d.name.rsplit("_B", 1)[1])
        for d in path.devices
        if d.name.startswith(("MAL_W", "MAR_W"))
    }
    assert {0, 1, spec.replica_bit} <= kept_bot_bits
    models = {d.model for d in path.devices}
    assert {"nmos_rvt", "nmos_lvt", "pmos_lvt"} <= models

    captured: dict[str, object] = {}

    class _DummyReport:
        def to_dict(self) -> dict[str, object]:
            return {"ok": True}

    def _fake_compare(s: RomDecoderSpec, out_dir: Path, **kwargs: object) -> _DummyReport:
        captured["spec"] = s
        captured["out_dir"] = out_dir
        captured["kwargs"] = kwargs
        return _DummyReport()

    monkeypatch.setattr("chipforge_asap7.devices.rom_extraction.compare_macro_pex", _fake_compare)
    rc_code = pex_main(
        [
            "--words",
            "128",
            "--bits",
            "16",
            "--mux",
            "8",
            "--banks",
            "2",
            "--periph-vt",
            "lvt",
            "--skew-sense",
            "--no-min-period",
            "--out",
            str(tmp_path / "cli_lvt_sk"),
        ]
    )
    assert rc_code == 0
    cli_spec = captured["spec"]
    assert isinstance(cli_spec, RomDecoderSpec)
    assert cli_spec.periph_vt == "lvt"
    assert cli_spec.skew_sense is True
    assert "_plvt" in cli_spec.macro_name and "_sk" in cli_spec.macro_name


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "periph_vt", "selective_precharge"),
    [
        (64, 16, 2, 2, "lvt", False),
        (64, 16, 2, 2, "slvt", True),
        (128, 16, 8, 2, "lvt", False),
    ],
)
def test_extract_and_pex_spice_periph_vt_skew_sense_row0_replica(
    tmp_path: Path,
    require_klayout,
    external_tool,
    words: int,
    bits: int,
    mux: int,
    banks: int,
    periph_vt: str,
    selective_precharge: bool,
):
    """Flat KLayout LVS (mixed RVT/LVT/SLVT models) + KPEX 2.5-D R + FasterCap-
    calibrated C + BSIM-CMG 107 PEX SPICE on ``64x16 f1 M=2 b=2`` and
    ``128x16 f1 M=8 b=2`` with ``periph_vt`` and ``skew_sense=True``."""
    import klayout.db as kdb

    osdi = _require_spice(external_tool)
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1)),
        mux=mux,
        banks=banks,
        flow_through=True,
        edge_pins=True,
        selective_precharge=selective_precharge,
        periph_vt=periph_vt,  # type: ignore[arg-type]
        skew_sense=True,
    )
    assert spec.sense_lane.replica_row == spec.sense_lane.rows - 1
    assert spec.replica_bit == spec.bot_phys_data_bits

    tag = f"{words}x{bits}_m{mux}_b{banks}_{periph_vt}_sp{int(selective_precharge)}"
    out = tmp_path / tag
    lvs, pex, bridges, fins, rext = extract_macro_parasitics(spec, out / "pex")
    assert lvs.matched
    assert fins == rom_macro_reference(spec, read_sites(spec), name_floating=True).fins
    assert rext > 1000

    # Verify flat LVS extracted both RVT (array + skewed MNA/MNB) and peripheral VT models.
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(str(lvs.report))
    circ = lvsdb.netlist().circuit_by_name(spec.macro_name)
    dev_classes = {d.device_class().name for d in circ.each_device()}
    assert {"nmos_rvt", f"nmos_{periph_vt}", f"pmos_{periph_vt}"} <= dev_classes
    if selective_precharge:
        # Selective-precharge PL* delay chain remains pinned to RVT.
        assert "pmos_rvt" in dev_classes

    # Top-row replica READY riser (short M5 span), data BL<0..>, replica BL<replica_bit>.
    assert "READY" in pex and pex["READY"].net_class == "ready"
    assert pex["READY"].r_eff_ohm > 0.0 and pex["READY"].c_pex_ff > 0.0
    assert pex["READY"].layer_length_um.get("M5", 0.0) > 0.2
    for net_name in (
        "BLL<0>",
        "BLR<0>",
        f"BLL<{spec.replica_bit}>",
        f"BLR<{spec.replica_bit}>",
        "BLLT<0>",
    ):
        assert net_name in pex
        assert pex[net_name].r_eff_ohm > 0.0 and pex[net_name].c_pex_ff > 0.0
    misclassified = {
        name: np_.net_class
        for name, np_ in pex.items()
        if np_.net_class == "other" and name != "RESETN"
    }
    assert misclassified == {}
    assert len(bridges) >= mux + 2

    # Run PEX SPICE read verification on bottom bank (shifted phys_bit_of) and top bank.
    way_hi = mux - 1
    for bit, bank, way in ((0, "bottom", 0), (0, "bottom", way_hi), (spec.bot_bits, "top", 0)):
        wl_words = spec.wl_words
        w_one = (way << spec.wl_address_bits) | 0
        w_zero = (way << spec.wl_address_bits) | (wl_words - 1)
        sites = [
            (w, b)
            for w in range(spec.array.words)
            for b in range(spec.array.bits)
            if not (b == bit and w == w_zero)
        ]
        path = _pex_read_path(spec, sites, (w_one, w_zero), (bit,))
        q_net = f"Q[{bit}]"
        stim = Stimulus(
            (w_one, w_zero, w_one),
            low=600.0,
            high=600.0,
            tail=600.0,
            edge=True,
        )
        wf = simulate_pex(
            spec,
            path,
            pex,
            stim,
            CORNERS["typical"],
            osdi,
            (q_net,),
            out / "spice" / f"{bank}_b{bit}_w{way}",
        )
        assert wf.at(q_net, stim.rise(1)) > 0.8 * CORNERS["typical"].vdd
        assert wf.at(q_net, stim.rise(2)) < 0.2 * CORNERS["typical"].vdd
        assert wf.at(q_net, stim.stop) > 0.8 * CORNERS["typical"].vdd

