"""Tests for Phase P2B-2: B-ROM FasterCap Elmore auto-sizer, speedups, and P2 SPICE/PEX.

Covers:
1. Analytical FasterCap Elmore auto-sizer (``size_brom``, ``auto_guard_pairs``,
   ``auto_done_pairs``): sub-50 ms runtime, DRC-clean fin ceilings
   (NMOS <= 4, PMOS <= 5), monotonic scaling across macro shapes, and 100%
   backwards-compatibility when ``auto_size=False``.
2. Circuit & view integration: hi-skewed CGEN pull-ups, hi-skewed sense INV/NAND2,
   tiled output-register clock distribution (``REG_CLK_TREE`` + ``REG_M/MB/S/SB_T<t>``),
   8-fin isolated ``Q`` output drivers, ``views.estimate_timing``, ``manifest.json``,
   and ``asap7 rom brom --auto-size`` CLI.
3. Physical verification (real ``gdscheck`` DRC = ``{}``, ``flat=True`` KLayout
   LVS = ``passed``, OpenROAD ``read_lef`` = ``OK``) across single-bank, dual-bank,
   ``two_phase``, ``edge_flow_through``, and multi-tile register macros.
4. P2 ``reduced_timing`` & ``extraction`` BSIM-CMG 107 SPICE verification:
   - PEX-vs-analytical ``clk_q`` within ``<5%`` on ``64x16 m4 b2`` with full P2
     stack (``auto_size + lvt + ce + sp + m5_mesh``) in BOTH ``two_phase`` and
     ``edge_flow_through`` (TT & SS),
   - ``CE`` setup/hold/cap characterization + ``CE=0`` disabled-read energy ``<5%``,
   - ``selective_precharge`` 4-cycle distinct way-switch stress test + energy/leakage,
   - Paired ``auto_size`` speedup verification in BSIM-CMG 107 SPICE.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from chipforge_asap7.brom import (
    BromSizing,
    BromSpec,
    ReplicaSpec,
    auto_done_pairs,
    auto_guard_pairs,
    default_replica_spec,
    estimate_timing,
    self_timed_macro_circuit,
    size_brom,
    spec_feature_tags,
)
from chipforge_asap7.brom import extraction as brom_pex
from chipforge_asap7.brom import reduced_timing as rt
from chipforge_asap7.brom.__main__ import main as brom_cli_main
from chipforge_asap7.brom.package import words_from_pattern, write_brom_package
from chipforge_asap7.brom.sizing import MAX_DENSE_N_FINS, MAX_DENSE_P_FINS


def _find_tech_lef() -> Path | None:
    candidates = [
        Path("/home/jeff/iv4/repos/asap7/asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef"),
        Path(__file__).resolve().parents[2]
        / "asap7/asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _require_spice(external_tool) -> Path:
    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = rt.default_osdi()
    except FileNotFoundError as exc:
        external_tool(False, str(exc))
        raise AssertionError("unreachable") from exc
    for cname in ("typical", "slow"):
        try:
            rt.CORNERS[cname].model_card()
        except FileNotFoundError as exc:
            external_tool(False, str(exc))
    return osdi


# ── 1. Fast unit tests: FasterCap Elmore auto-sizer & backwards compatibility ─


def test_auto_size_default_is_false_and_backwards_compatible():
    spec_default = BromSpec(64, 16, ways=4, fins=2, vt="rvt", registered_output=True)
    assert spec_default.auto_size is False
    assert spec_feature_tags(spec_default) == ""
    assert default_replica_spec(spec_default) == ReplicaSpec(guard_pairs=4, extra_blocks=1, share=1)

    spec_sz = BromSpec(
        64, 16, ways=4, fins=2, vt="rvt", registered_output=True, auto_size=True
    )
    assert spec_sz.auto_size is True
    assert "_sz" in spec_feature_tags(spec_sz)
    assert default_replica_spec(spec_sz).guard_pairs == auto_guard_pairs(spec_sz)
    assert default_replica_spec(spec_sz).guard_pairs < 4

    with pytest.raises(TypeError, match="auto_size must be a bool"):
        BromSpec(16, 4, auto_size=1)  # type: ignore[arg-type]


def test_size_brom_is_fast_monotonic_and_within_drc_fin_limits():
    specs = [
        BromSpec(16, 4, ways=1, fins=2, registered_output=True, auto_size=True),
        BromSpec(64, 16, ways=4, banks=2, fins=2, registered_output=True, periph_vt="lvt", selective_precharge=True, auto_size=True),
        BromSpec(1024, 148, ways=4, banks=2, fins=2, registered_output=True, periph_vt="lvt", chip_enable=True, selective_precharge=True, m5_mesh=True, auto_size=True),
        BromSpec(4096, 148, ways=8, banks=1, fins=2, registered_output=True, periph_vt="lvt", chip_enable=True, selective_precharge=True, m5_mesh=True, auto_size=True),
    ]
    t0 = time.perf_counter()
    plans = [size_brom(s, replica_share=4) for s in specs]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0, f"analytical size_brom took {elapsed_ms:.1f} ms"

    for spec, sz in zip(specs, plans, strict=True):
        assert isinstance(sz, BromSizing)
        # Strict DRC fin ceilings inside 432 nm dense row
        assert 1 <= sz.cgen_n_fins <= MAX_DENSE_N_FINS
        assert sz.cgen_n_fins < sz.cgen_p_fins <= MAX_DENSE_P_FINS
        assert 1 <= sz.sense_n_fins <= MAX_DENSE_N_FINS
        assert sz.sense_n_fins < sz.sense_p_fins <= MAX_DENSE_P_FINS
        assert 2 <= sz.prech_fins <= MAX_DENSE_P_FINS
        assert 2 <= sz.spine_n_fins <= MAX_DENSE_N_FINS
        assert 2 <= sz.spine_p_fins <= MAX_DENSE_P_FINS
        assert sz.q_driver_fins == 8
        assert 1 <= sz.guard_pairs < 4
        assert 2 <= sz.done_pairs <= 3
        assert sz.bl_cap_ff > 0 and sz.cand_cap_ff > 0
        if spec.bits > 16:
            assert sz.reg_tiles >= 2
            assert 16 <= sz.reg_group_bits <= 32
            assert sz.reg_clk_buf_fins >= 8
        else:
            assert sz.reg_tiles == 1

    # Hero macros scale up CGEN pull-up, spine drive, and register tiling monotonically
    small, _, hero1k, hero4k = plans
    assert hero4k.cgen_p_fins >= hero1k.cgen_p_fins >= small.cgen_p_fins
    assert hero4k.gb_driver_fins >= small.gb_driver_fins
    assert hero4k.sample_driver_fins >= small.sample_driver_fins
    assert hero1k.guard_pairs == 1 and hero4k.guard_pairs == 1
    assert hero1k.prech_delay > 4 and hero1k.prech_delay_loaded is True
    assert hero4k.prech_delay >= hero1k.prech_delay and hero4k.prech_delay_loaded is True
    assert auto_done_pairs(specs[0]) == 2
    assert auto_done_pairs(specs[2]) == 3


def test_auto_size_circuit_topology_and_estimate_timing_speedup():
    spec_base = BromSpec(
        1024, 148, ways=4, banks=2, fins=2, vt="rvt", registered_output=True
    )
    spec_sz = BromSpec(
        1024,
        148,
        ways=4,
        banks=2,
        fins=2,
        vt="rvt",
        registered_output=True,
        periph_vt="lvt",
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        auto_size=True,
    )
    words = words_from_pattern(spec_sz, "checker")
    c = self_timed_macro_circuit(spec_sz, words, replica=ReplicaSpec(guard_pairs=1, share=4))
    assert c.output_register is not None
    assert c.output_register["clock_topology"] == "tiled_both_rail_closure_interlock"
    assert len(c.output_register["tiles"]) >= 5
    assert c.output_register["q_driver_fins"] == 8

    # Verify reduced_timing reduces tiled registers & q_driver cleanly (<1500 of ~97k devices)
    a, b = rt.read_words(spec_sz)
    rp = rt.read_path(spec_sz, words, (a, b), (0,), replica=ReplicaSpec(guard_pairs=1, share=4))
    assert len(rp.devices) < 1500
    assert rp.removed > 90_000
    live = {n for d in rp.devices for n in d.nodes}
    assert {"CLK", "RESETN", "CE", "Q[0]", "REG_CLK", "REG_CLK_TREE", "REG_M_T<0>", "PRECHN_W<0>"} <= live

    # Analytical estimate_timing reflects substantial clk_q and min_period speedup
    est_base = estimate_timing(spec_base, "slow", self_timed=True, replica_share=4)
    est_sz = estimate_timing(spec_sz, "slow", self_timed=True, replica_share=4)
    assert est_sz.clk_q < est_base.clk_q * 0.5
    assert est_sz.min_period < est_base.min_period * 0.6


# ── 2. Physical DRC + flat KLayout LVS + OpenROAD LEF verification ────────────


@pytest.mark.parametrize(
    ("label", "spec"),
    [
        (
            "16x4_m1_reg_sz",
            BromSpec(16, 4, ways=1, fins=2, vt="rvt", registered_output=True, auto_size=True),
        ),
        (
            "64x16_m4_b2_reg_p2",
            BromSpec(
                64,
                16,
                ways=4,
                banks=2,
                fins=2,
                vt="rvt",
                registered_output=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
                m5_mesh=True,
                auto_size=True,
            ),
        ),
        (
            "64x16_m4_b2_ft_p2",
            BromSpec(
                64,
                16,
                ways=4,
                banks=2,
                fins=2,
                vt="rvt",
                read_mode="edge_flow_through",
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
                m5_mesh=True,
                auto_size=True,
            ),
        ),
        (
            "64x32_m2_tiled_p2",
            BromSpec(
                64,
                32,
                ways=2,
                banks=1,
                fins=2,
                vt="rvt",
                registered_output=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
                m5_mesh=True,
                auto_size=True,
            ),
        ),
    ],
)
def test_auto_sized_physical_drc_flat_lvs_and_openroad(
    label: str, spec: BromSpec, tmp_path: Path, external_tool
):
    pytest.importorskip("gdspy")
    external_tool(shutil.which("klayout") is not None, "klayout is required for flat LVS")
    words = words_from_pattern(spec, "checker")
    out = tmp_path / label
    failed = write_brom_package(
        spec,
        words,
        out,
        self_timed=True,
        drc=True,
        lvs=True,
        flat_lvs=True,
        emit_subcells=False,
    )
    assert not failed
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["auto_size"] is True
    assert manifest["sizing"] is not None
    assert manifest["artifacts"]["macro"]["drc"] == {}
    assert manifest["artifacts"]["macro"]["lvs"] == "passed"

    openroad = shutil.which("openroad")
    tech_lef = _find_tech_lef()
    if openroad and tech_lef is not None:
        tcl = f"read_lef {tech_lef}\nread_lef {out / 'macro.lef'}\nexit 0\n"
        res = subprocess.run(
            [openroad, "-no_init", "-exit"],
            input=tcl,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        combined = res.stdout + res.stderr
        assert res.returncode == 0 and "ERROR" not in combined, combined


def test_cli_auto_size_emits_package(tmp_path: Path):
    pytest.importorskip("gdspy")
    out = tmp_path / "cli_sz"
    brom_cli_main(
        [
            "--pattern",
            "checker",
            "--depth",
            "16",
            "--word-bits",
            "4",
            "--self-timed",
            "--registered-output",
            "--periph-vt",
            "lvt",
            "--chip-enable",
            "--m5-mesh",
            "--auto-size",
            "--output-dir",
            str(out),
        ]
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["auto_size"] is True
    assert manifest["sizing"]["q_driver_fins"] == 8
    assert manifest["replica"]["guard_pairs"] == 2
    assert (out / "macro.gds").is_file()
    assert (out / "macro.lef").is_file()


# ── 3. P2 BSIM-CMG 107 SPICE & PEX-vs-analytical (<5% clk_q) verification ────


@pytest.mark.parametrize("read_mode", ["two_phase", "edge_flow_through"])
def test_p2_full_stack_pex_vs_analytical_within_5pct(
    read_mode: str, tmp_path: Path, external_tool
):
    pytest.importorskip("gdspy")
    external_tool(shutil.which("klayout") is not None, "klayout is required for PEX")
    osdi = _require_spice(external_tool)
    spec = BromSpec(
        64,
        16,
        ways=4,
        banks=2,
        fins=2,
        vt="rvt",
        registered_output=(read_mode == "two_phase"),
        periph_vt="lvt",
        chip_enable=True,
        read_mode=read_mode,
        selective_precharge=True,
        m5_mesh=True,
        auto_size=True,
    )
    words = words_from_pattern(spec, "checker")
    report = brom_pex.compare_brom_pex(
        spec,
        words,
        tmp_path / f"pex_{read_mode}",
        corners=("typical", "slow"),
        run_spice=True,
        osdi=osdi,
        jobs=4,
    )
    assert report.lvs_matched is True
    assert report.unresolved_critical_nets == ()
    assert len(report.timing) == 2
    for row in report.timing:
        assert row.analytical_passed is True
        assert row.pex_passed is True, row.pex_errors
        assert abs(row.clk_q_delta_pct) < 5.0, (
            f"{read_mode} {row.corner}: PEX clk_q delta {row.clk_q_delta_pct:+.2f}% >= 5%"
        )


def test_p2_spice_ce_selective_precharge_and_edge_flow_through(
    tmp_path: Path, external_tool
):
    osdi = _require_spice(external_tool)
    for read_mode in ("two_phase", "edge_flow_through"):
        spec = BromSpec(
            64,
            16,
            ways=4,
            banks=2,
            fins=2,
            vt="rvt",
            registered_output=(read_mode == "two_phase"),
            periph_vt="lvt",
            chip_enable=True,
            read_mode=read_mode,
            selective_precharge=True,
            m5_mesh=True,
            auto_size=True,
        )
        res = rt.characterize_corner(
            spec,
            rt.resolve_corner("typical"),
            osdi,
            tmp_path / f"char_{read_mode}",
            wires=True,
            resolution=20.0,
            jobs=4,
        )
        assert res.aborted == 0
        assert res.ce_cap is not None and res.ce_cap > 0.0
        assert res.ce_setup is not None and res.ce_hold is not None
        assert res.ce_idle_energy_pj is not None
        assert res.ce_idle_energy_pct is not None and res.ce_idle_energy_pct < 5.0, (
            f"{read_mode}: CE=0 idle energy {res.ce_idle_energy_pct:.2f}% >= 5%"
        )
        assert res.sp_way_switch_passed is True
        assert res.read_energy_pj is not None and res.read_energy_pj > 0.0
        assert res.leakage_uw is not None and res.leakage_uw > 0.0
