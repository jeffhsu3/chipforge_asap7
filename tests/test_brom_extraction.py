"""Post-layout GDS RC extraction (KPEX + FasterCap) and BSIM-CMG SPICE tests
for the ASAP7 blocked ROM (B-ROM).

Hardware/EDA tests run real KLayout flat LVS, ``lvsdb.xref()`` net resolution,
C++ ``klayout.pex.RNetExtractor``, FasterCap 3-D BEM capacitance coupons, and
BSIM-CMG 107 ``ngspice`` read simulations. They skip when a required external
tool or model card is absent, and fail instead under ``ASAP7_REQUIRE_TOOLS=1``.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest

from chipforge_asap7.brom import BromSpec, ReplicaSpec, self_timed_macro_circuit
from chipforge_asap7.brom.extraction import (
    BROM_NET_CLASSES,
    DEFAULT_BROM_STACK_CAP_FF_PER_UM,
    DISCREPANCY_THRESHOLD,
    BromCornerPexComparison,
    BromNetParasitics,
    _classify_brom_net,
    _effective_resistance,
    _effective_resistances,
    _find_model_card_for_corner,
    compare_brom_pex,
    extract_brom_macro,
    extract_brom_stack_capacitance_coupons,
    extract_brom_subblock_pex,
    find_default_osdi,
    render_brom_pex_deck,
    stack_cap_table,
)
from chipforge_asap7.brom.extraction import (
    main as brom_pex_main,
)
from chipforge_asap7.brom.package import words_from_pattern
from chipforge_asap7.verification.pex import find_fastercap


def _require_fastercap(external_tool) -> Path:
    try:
        exe = find_fastercap()
    except FileNotFoundError:
        exe = None
    external_tool(exe is not None, "FasterCap executable is missing")
    assert exe is not None
    return exe


def _require_spice(external_tool) -> Path:
    osdi = find_default_osdi()
    try:
        card = _find_model_card_for_corner("typical")
    except FileNotFoundError:
        card = None
    ok = bool(shutil.which("ngspice") and osdi.is_file() and card is not None)
    external_tool(
        ok, "ngspice, BSIM-CMG 107 OSDI binary, or ASAP7 model card is missing"
    )
    return osdi


# ── Fast deterministic unit tests ─────────────────────────────────────────────
def test_brom_stack_cap_defaults_and_net_classification():
    for layer in ("M2", "M3", "M3_gb", "M4", "M5", "M6"):
        assert 0.05 < DEFAULT_BROM_STACK_CAP_FF_PER_UM[layer] < 0.25
    # 48 nm GB/spine M3 risers have higher C/um than 108 nm vertical M3 bitlines.
    assert DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3_gb"] > DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3"]
    # 108 nm M3 bitlines are well below the legacy flat 0.2 fF/um estimate.
    assert DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3"] < 0.12
    assert DISCREPANCY_THRESHOLD == pytest.approx(0.10)
    assert set(BROM_NET_CLASSES) == {
        "bitline",
        "cgen_rail",
        "spine",
        "gb_riser",
        "ctrl",
        "clock",
        "supply",
    }

    expected = {
        "BL<0>": "bitline",
        "BL_BOT<15>": "bitline",
        "BL_TOP<15>": "bitline",
        "RBL": "bitline",
        "C<0,15>": "cgen_rail",
        "LC<3,7>": "cgen_rail",
        "RC<4,15>": "cgen_rail",
        "GB<1>": "gb_riser",
        "GB<14>": "gb_riser",
        "SELB<0>": "spine",
        "EVH<1>": "spine",
        "EVH_BOT<0>": "spine",
        "EVH_TOP<0>": "spine",
        "BLK_L<2>": "spine",
        "EVAL_BOT": "spine",
        "EVAL_TOP": "spine",
        "PRECHN": "ctrl",
        "SAMPLE": "ctrl",
        "READ_READY": "ctrl",
        "CSEL<0>": "ctrl",
        "A[0]": "ctrl",
        "Q[0]": "ctrl",
        "CLK": "clock",
        "REG_CLKB": "clock",
        "REG_M": "clock",
        "REG_MB": "clock",
        "REG_S": "clock",
        "REG_SB": "clock",
        "VDD": "supply",
        "VSS": "supply",
    }
    for net, cls in expected.items():
        assert _classify_brom_net(net) == cls, f"{net} classified as {_classify_brom_net(net)}"


def test_effective_resistance_exact_for_series_parallel_and_multi_dst():
    nodes = [
        (0, 0.0, 0.0, "M5"),
        (1, 100.0, 0.0, "M3"),
        (2, 200.0, 0.0, "M3"),
        (3, 300.0, 0.0, "M3"),
    ]
    # Pure series: 100 + 250 + 50 = 400 ohm
    edges_ser = [(0, 1, 100.0), (1, 2, 250.0), (2, 3, 50.0)]
    assert _effective_resistance(nodes, edges_ser, [0], [3]) == pytest.approx(400.0, rel=1e-6)
    r_map = _effective_resistances(nodes, edges_ser, [0], [1, 2, 3])
    assert r_map[1] == pytest.approx(100.0, rel=1e-6)
    assert r_map[2] == pytest.approx(350.0, rel=1e-6)
    assert r_map[3] == pytest.approx(400.0, rel=1e-6)

    # Parallel branch 350 || 700 = 233.333... ohm at node 2
    edges_par = [(0, 1, 100.0), (1, 2, 250.0), (0, 2, 700.0)]
    assert _effective_resistance(nodes[:3], edges_par, [0], [2]) == pytest.approx(
        350.0 * 700.0 / (350.0 + 700.0), rel=1e-6
    )


def test_render_brom_pex_deck_injects_ladders_for_single_and_dual_bank():
    for banks in (1, 2):
        spec = BromSpec(16, 4, ways=1, fins=2, banks=banks, registered_output=True)
        words = words_from_pattern(spec, "checker")
        circuit = self_timed_macro_circuit(spec, words, replica=ReplicaSpec())
        bl_name = "BL_BOT<0>" if banks == 2 else "BL<0>"
        fake_pex = {
            net: BromNetParasitics(
                schematic_name=net,
                layout_name=f"${idx}",
                net_class=_classify_brom_net(net),
                r_eff_ohm=320.0,
                r_bot_ohm=None,
                r_top_ohm=None,
                c_pex_ff=0.85,
                c_bot_ff=None,
                c_top_ff=None,
                rext_count=12,
                layer_length_um={"M3": 2.0},
                r_analytical_ohm=340.0,
                c_analytical_ff=0.80,
            )
            for idx, net in enumerate(
                (bl_name, "PRECHN", "SAMPLE", "CLK", "REG_M", "Q[0]", "SAMPLED<0>")
            )
        }
        deck, watched, seq = render_brom_pex_deck(
            spec,
            words,
            fake_pex,
            corner="typical",
            osdi=Path("bsim.osdi"),
            watch=("CLK", "Q[0]"),
            circuit=circuit,
        )
        assert watched == ["CLK", "Q[0]"]
        assert len(seq) == 3
        lines = deck.splitlines()
        assert any(ln.startswith("RW") for ln in lines)
        assert any(ln.startswith("CW") for ln in lines)
        # SAMPLED<0> is a TG-pass net -> receives shunt CWS without splitting TG loop
        assert any(ln.startswith("CWS") for ln in lines)
        assert any(ln.startswith("CQ0 ") for ln in lines)


def test_compare_brom_pex_hook_and_cli_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify the P1 ``reduced_timing_hook`` interface and ``brom-pex`` CLI args."""
    captured: dict[str, object] = {}

    class _FakeReport:
        lvs_matched = True
        unresolved_critical_nets = ()

        def to_dict(self) -> dict[str, object]:
            return {"lvs_matched": True, "unresolved_critical_nets": []}

    def _fake_extract(spec: BromSpec, words, out_dir: Path, **kwargs):
        captured["mode"] = "extract"
        captured["spec"] = spec
        captured["words_len"] = len(words)
        captured["out_dir"] = out_dir
        captured["kwargs"] = kwargs
        return _FakeReport()

    def _fake_compare(spec: BromSpec, words, out_dir: Path, **kwargs):
        captured["mode"] = "compare"
        captured["spec"] = spec
        captured["words_len"] = len(words)
        captured["out_dir"] = out_dir
        captured["kwargs"] = kwargs
        return _FakeReport()

    monkeypatch.setattr("chipforge_asap7.brom.extraction.extract_brom_macro", _fake_extract)
    monkeypatch.setattr("chipforge_asap7.brom.extraction.compare_brom_pex", _fake_compare)

    rc = brom_pex_main(
        [
            "--depth",
            "64",
            "--bits",
            "16",
            "--ways",
            "4",
            "--banks",
            "2",
            "--pattern",
            "checker",
            "--out",
            str(tmp_path / "cli_ext"),
        ]
    )
    assert rc == 0
    assert captured["mode"] == "extract"
    spec_cli = captured["spec"]
    assert isinstance(spec_cli, BromSpec)
    assert (spec_cli.depth, spec_cli.bits, spec_cli.ways, spec_cli.banks) == (64, 16, 4, 2)
    assert captured["words_len"] == 64

    rc_sp = brom_pex_main(
        [
            "--depth",
            "16",
            "--bits",
            "4",
            "--ways",
            "1",
            "--spice",
            "--corners",
            "typical",
            "slow",
            "--out",
            str(tmp_path / "cli_cmp"),
        ]
    )
    assert rc_sp == 0
    assert captured["mode"] == "compare"
    assert captured["kwargs"]["corners"] == ["typical", "slow"]


# ── Real FasterCap 3-D BEM B-ROM stack coupons test ──────────────────────────
def test_fastercap_brom_stack_capacitance_coupons(
    tmp_path: Path, require_klayout, external_tool
):
    """FasterCap 3-D BEM B-ROM stack coupons run cleanly and return physical
    fF/um values for M2, M3 (108 nm BL pitch), M3_gb (48 nm), M4, M5, and M6."""
    _require_fastercap(external_tool)
    coupons = extract_brom_stack_capacitance_coupons(
        tmp_path / "brom_coupons",
        length_nm=1000,
        tolerance=0.05,
        mesh_area_um2=0.2,
        threads=2,
        max_workers=6,
    )
    expected_pitches = {
        "M2": ("M2", 36),
        "M3": ("M3", 108),
        "M3_gb": ("M3", 48),
        "M4": ("M4", 48),
        "M5": ("M5", 48),
        "M6": ("M6", 64),
    }
    assert set(coupons) == set(expected_pitches)
    for key, (layer, pitch_nm) in expected_pitches.items():
        c = coupons[key]
        assert c.layer == layer
        assert c.pitch_nm == pitch_nm
        assert math.isfinite(c.total_ff_per_um)
        assert 0.05 < c.total_ff_per_um < 0.30, f"{key} total={c.total_ff_per_um} fF/um out of range"
        assert c.lateral_ff_per_um > 0.0
        assert c.ground_ff_per_um > 0.0
    # Tighter 48 nm M3 GB/spine risers exceed 108 nm vertical M3 bitline C/um
    assert coupons["M3_gb"].total_ff_per_um > coupons["M3"].total_ff_per_um
    merged = stack_cap_table(coupons)
    assert merged["M3"] == pytest.approx(coupons["M3"].total_ff_per_um)


# ── Real flat LVS + xref + C++ RNetExtractor + FasterCap C macro tests ───────
@pytest.mark.parametrize(
    ("label", "depth", "bits", "ways", "banks"),
    [
        ("16x4_m1", 16, 4, 1, 1),
        ("64x16_m4", 64, 16, 4, 1),
        ("64x16_m4_b2", 64, 16, 4, 2),
    ],
)
def test_extract_brom_macro_single_and_dual_bank(
    tmp_path: Path,
    require_klayout,
    label: str,
    depth: int,
    bits: int,
    ways: int,
    banks: int,
):
    """Flat KLayout LVS + ``lvsdb.xref()`` + C++ ``RNetExtractor`` + FasterCap C
    on ``16x4 m1``, ``64x16 m4``, and ``64x16 m4 b2``."""
    spec = BromSpec(
        depth=depth,
        bits=bits,
        ways=ways,
        fins=2,
        vt="rvt",
        registered_output=True,
        banks=banks,
    )
    words = words_from_pattern(spec, "checker")
    out_dir = tmp_path / label
    report = extract_brom_macro(spec, words, out_dir)

    assert report.lvs_matched is True
    assert report.unresolved_critical_nets == ()
    assert report.total_rext > 5000
    assert report.extracted_nets > 100
    assert (out_dir / "brom_pex.json").is_file()
    saved = json.loads((out_dir / "brom_pex.json").read_text())
    assert saved["macro"] == report.macro
    assert saved["unresolved_critical_nets"] == []

    # Zero $I-renamed schematic names among all extracted critical nets
    dollar_nets = [name for name in report.nets if name.startswith("$")]
    assert dollar_nets == []

    # Every critical net class must be populated with finite positive R and C
    for cls in BROM_NET_CLASSES:
        summary = report.class_summary(cls)
        assert summary is not None, f"{label}: missing net class {cls}"
        assert summary.count > 0, f"{label}: empty net class {cls}"
        assert math.isfinite(summary.pex_r_mean_ohm) and summary.pex_r_mean_ohm > 0.0
        assert math.isfinite(summary.pex_r_max_ohm) and summary.pex_r_max_ohm >= summary.pex_r_mean_ohm
        assert math.isfinite(summary.pex_c_mean_ff) and summary.pex_c_mean_ff > 0.0
        assert math.isfinite(summary.pex_c_max_ff) and summary.pex_c_max_ff >= summary.pex_c_mean_ff

    # Key named schematic nets across every class
    must_have = [
        "RBL",
        "C<0,15>",
        "GB<1>",
        "GB<14>",
        "SELB<0>",
        "PRECHN",
        "SAMPLE",
        "READ_READY",
        "CLK",
        "REG_M",
        "REG_MB",
        "REG_S",
        "REG_SB",
        "A[0]",
        "Q[0]",
        "VDD",
        "VSS",
    ]
    if banks == 2:
        must_have += ["BL_BOT<0>", "BL_TOP<0>", "EVAL_BOT", "EVAL_TOP"]
    else:
        must_have += ["BL<0>"]
    for net in must_have:
        assert net in report.nets, f"{label}: missing critical net {net}"
        p = report.nets[net]
        assert math.isfinite(p.r_eff_ohm) and p.r_eff_ohm > 0.0
        assert math.isfinite(p.c_pex_ff) and p.c_pex_ff > 0.0

    # Dual-bank GB risers split cleanly across both bottom and top arrays
    if banks == 2:
        gb1 = report.nets["GB<1>"]
        assert gb1.r_bot_ohm is not None and gb1.r_bot_ohm > 0.0
        assert gb1.r_top_ohm is not None and gb1.r_top_ohm > 0.0
        assert gb1.c_bot_ff is not None and gb1.c_bot_ff > 0.0
        assert gb1.c_top_ff is not None and gb1.c_top_ff > 0.0

    # Exact extracted VDD and VSS supply rail resistances
    for rail in (report.vdd_rail, report.vss_rail):
        assert rail.pin_count >= 1
        assert rail.terminal_count > 100
        assert math.isfinite(rail.r_max_ohm) and 100.0 < rail.r_max_ohm < 20_000.0
        assert math.isfinite(rail.r_mean_ohm) and 50.0 < rail.r_mean_ohm <= rail.r_max_ohm
        assert rail.r_periph_max_ohm is not None and rail.r_periph_max_ohm > 0.0
        assert rail.r_array_max_ohm is not None and rail.r_array_max_ohm > 0.0
        assert rail.c_pex_ff > 1.0
        assert rail.rext_count > 500


def test_brom_subblock_full_open_pex_with_fastercap(
    tmp_path: Path, require_klayout, external_tool
):
    """Unmodified ``verification.pex.run_open_pex`` (LVS + KPEX R + FasterCap
    3-D Maxwell C) on a compact ``1x2`` B-ROM selector array sub-block."""
    _require_fastercap(external_tool)
    mapping = ((1, 15),)
    res = extract_brom_subblock_pex(
        mapping,
        tmp_path / "sub1x2",
        fins=2,
        vt="rvt",
        capacitance=True,
        capacitance_tolerance=0.10,
        capacitance_mesh_area_um2=0.5,
        fastercap_threads=4,
    )
    assert res.lvs.matched
    assert res.post_layout_netlist.is_file()
    assert res.capacitance_csv.is_file()
    assert len(res.resistance_csv.read_text().splitlines()) > 10
    cap_text = res.capacitance_csv.read_text()
    assert "BL<0>" in cap_text and "BL<1>" in cap_text
    assert "C_0_1" in cap_text and "C_0_15" in cap_text


def test_compare_brom_pex_spice_tt_and_ss_and_reduced_hook(
    tmp_path: Path, require_klayout, external_tool
):
    """End-to-end extracted-RC vs analytical-RC BSIM-CMG 107 SPICE verification
    on ``4x2 m1`` across TT & SS (verifying <5% clk_q delta), plus P1 reduced-hook."""
    osdi = _require_spice(external_tool)
    spec = BromSpec(depth=4, bits=2, ways=1, fins=2, vt="rvt", registered_output=True)
    words = [3, 0, 2, 1]

    report = compare_brom_pex(
        spec,
        words,
        tmp_path / "cmp_4x2",
        corners=("typical", "slow"),
        osdi=osdi,
        run_spice=True,
        jobs=4,
    )
    assert report.lvs_matched
    assert report.unresolved_critical_nets == ()
    assert (tmp_path / "cmp_4x2/brom_pex_comparison.json").is_file()
    assert len(report.timing) == 2
    by_corner = {row.corner: row for row in report.timing}
    assert set(by_corner) == {"typical", "slow"}
    for corner, row in by_corner.items():
        assert row.analytical_passed, f"{corner} analytical failed"
        assert row.pex_passed, f"{corner} PEX failed: {row.pex_errors}"
        assert row.pex_clk_q_rise_ps > 0.0 and row.pex_clk_q_fall_ps > 0.0
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{corner} PEX vs analytical clk_q delta {row.clk_q_delta_pct:+.2f}% >= 5%"
        )
    tt_max = max(by_corner["typical"].pex_clk_q_rise_ps, by_corner["typical"].pex_clk_q_fall_ps)
    ss_max = max(by_corner["slow"].pex_clk_q_rise_ps, by_corner["slow"].pex_clk_q_fall_ps)
    assert ss_max > tt_max

    # Verify custom reduced_timing_hook integration path cleanly receives extracted parasitics
    hook_calls: list[dict[str, object]] = []

    def _custom_hook(s, w, pex_map, *, corners, out_dir, osdi, self_timed, replica):
        hook_calls.append({"nets": len(pex_map), "corners": corners, "has_vdd": "VDD" in pex_map})
        return [
            BromCornerPexComparison(
                corner=c,
                bit=0,
                bank="single",
                analytical_clk_q_rise_ps=80.0,
                analytical_clk_q_fall_ps=72.0,
                pex_clk_q_rise_ps=81.5,
                pex_clk_q_fall_ps=73.2,
                clk_q_delta_pct=1.88,
                analytical_passed=True,
                pex_passed=True,
                source="reduced_timing",
            )
            for c in corners
        ]

    hook_rep = compare_brom_pex(
        spec,
        words,
        tmp_path / "cmp_hook",
        corners=("typical",),
        osdi=osdi,
        run_spice=True,
        reduced_timing_hook=_custom_hook,
    )
    assert len(hook_calls) == 1
    assert hook_calls[0]["has_vdd"] is True
    assert len(hook_rep.timing) == 1
    assert hook_rep.timing[0].source == "reduced_timing"
    assert abs(hook_rep.timing[0].clk_q_delta_pct) < 5.0


@pytest.mark.parametrize(
    ("label", "depth", "bits", "ways", "banks"),
    [
        ("16x4_m1", 16, 4, 1, 1),
        ("64x16_m4", 64, 16, 4, 1),
        ("64x16_m4_b2", 64, 16, 4, 2),
    ],
)
def test_compare_brom_pex_reduced_timing_calibration(
    tmp_path: Path,
    require_klayout,
    external_tool,
    label: str,
    depth: int,
    bits: int,
    ways: int,
    banks: int,
):
    """End-to-end ``compare_brom_pex()`` wired to ``brom.reduced_timing.compare_pex_timing``
    must match post-layout KPEX+FasterCap PEX within ``<5%`` on ``clk_q`` across TT & SS."""
    osdi = _require_spice(external_tool)
    spec = BromSpec(
        depth=depth,
        bits=bits,
        ways=ways,
        fins=2,
        vt="rvt",
        registered_output=True,
        banks=banks,
    )
    words = words_from_pattern(spec, "checker")
    report = compare_brom_pex(
        spec,
        words,
        tmp_path / f"cal_{label}",
        corners=("typical", "slow"),
        osdi=osdi,
        run_spice=True,
        jobs=4,
    )
    assert report.lvs_matched is True
    assert report.unresolved_critical_nets == ()
    assert len(report.timing) == 2
    by_corner = {row.corner: row for row in report.timing}
    assert set(by_corner) == {"typical", "slow"}
    for corner, row in by_corner.items():
        assert row.source == "reduced_timing"
        assert row.analytical_passed, f"{label} {corner} analytical failed"
        assert row.pex_passed, f"{label} {corner} PEX failed: {row.pex_errors}"
        assert row.pex_clk_q_rise_ps > 0.0 and row.pex_clk_q_fall_ps > 0.0
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{label} {corner} PEX vs analytical clk_q delta {row.clk_q_delta_pct:+.2f}% >= 5%"
        )
    tt_max = max(by_corner["typical"].pex_clk_q_rise_ps, by_corner["typical"].pex_clk_q_fall_ps)
    ss_max = max(by_corner["slow"].pex_clk_q_rise_ps, by_corner["slow"].pex_clk_q_fall_ps)
    assert ss_max > tt_max
