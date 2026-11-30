"""Post-layout GDS RC extraction (KPEX + FasterCap) and BSIM-CMG SPICE tests
for the NOR ROM macro.

Hardware/EDA tests run real KLayout flat LVS, KPEX 2.5-D resistance extraction,
FasterCap 3-D BEM capacitance extraction, and BSIM-CMG 107 ``ngspice`` read
simulations.  They skip when a required tool or model card is absent, and fail
instead under ``ASAP7_REQUIRE_TOOLS=1``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from chipforge_asap7.devices import RomArraySpec, RomBitcellSpec, RomDecoderSpec
from chipforge_asap7.devices.rom_extraction import (
    DEFAULT_STACK_CAP_FF_PER_UM,
    DISCREPANCY_THRESHOLD,
    NetParasitics,
    _effective_resistance,
    compare_macro_pex,
    extract_array_subblock_pex,
    extract_macro_parasitics,
    find_default_osdi,
    render_pex_deck,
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
