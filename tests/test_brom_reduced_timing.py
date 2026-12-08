"""Tests for scalable reduced-netlist BSIM-CMG 107 B-ROM SPICE characterization.

Covers:
- Reduction scaling across all B-ROM configurations (``ways=1/2/4/8``,
  ``banks=1/2``, ``fins=1/2/3``, ``replica_share``, ``keeper_fins``,
  ``registered_output=True/False``, and hero ``1024x148 m4 b2`` / ``4096x148 m8``).
- FasterCap-calibrated distributed wire RC ladders and ``BROM_WIRE_C_FF_PER_UM`` override.
- Full address-bit toggle coverage (column mux, CGEN offset, spine, dual-bank MSB).
- Timing JSON round-trip with ``brom.package.load_timing_report`` & ``brom_macro_liberty``.
- ``asap7 rom brom --characterize`` CLI wiring.
- Real BSIM-CMG 107 SPICE verification:
  - Reduced vs full netlist timing accuracy (``<5%`` on ``16x4 m1`` TT & SS),
  - Reduced energy & Kirchhoff DC leakage vs full netlist (``<5%`` on ``16x4 m1``),
  - Full 3-corner (``TT/FF/SS``) characterization + energy + leakage on
    ``64x16 m4`` and dual-bank ``128x16 m8 b2`` -> ``write_brom_package`` ->
    OpenSTA ``report_checks`` + ``report_check_types`` + ``report_power`` with
    0 warnings / 0 errors,
  - Unregistered output, bitline keeper, and shared SAMPLE receivers in SPICE.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from chipforge_asap7.brom import BromSpec, ReplicaSpec
from chipforge_asap7.brom import reduced_timing as rt
from chipforge_asap7.brom.__main__ import main as brom_cli_main
from chipforge_asap7.brom.package import (
    load_timing_report,
    words_from_pattern,
    write_brom_package,
)
from chipforge_asap7.brom.views import brom_macro_liberty, normalize_corner


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def _require_spice_and_osdi(external_tool) -> Path:
    ngspice = shutil.which("ngspice")
    external_tool(ngspice is not None, "ngspice is not installed")
    try:
        osdi = rt.default_osdi()
    except FileNotFoundError as exc:
        external_tool(False, str(exc))
        raise AssertionError("unreachable") from exc
    for cname in ("typical", "fast", "slow"):
        try:
            rt.CORNERS[cname].model_card()
        except FileNotFoundError as exc:
            external_tool(False, str(exc))
    return osdi


def _assert_opensta_clean(lib_path: Path, cell: str, spec: BromSpec, tmp: Path) -> None:
    sta = _find_sta()
    if sta is None:
        return
    top_v = tmp / f"top_{lib_path.stem}.v"
    top_v.write_text(
        f"module top(input clk, input rn, input [{spec.address_bits - 1}:0] a, "
        f"output [{spec.bits - 1}:0] q);\n"
        f"  {cell} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\n"
        "endmodule\n"
    )
    script = tmp / f"check_{lib_path.stem}.tcl"
    script.write_text(
        f"read_liberty {lib_path}\n"
        f"read_verilog {top_v}\n"
        "link_design top\n"
        "create_clock -name c -period 10000 [get_ports clk]\n"
        "set_input_delay 20 -clock c -clock_fall [get_ports a]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_check_types -min_pulse_width -verbose\n"
        "report_check_types -min_period -verbose\n"
        "set_power_activity -input -activity 0.5\n"
        "report_power\n"
        "puts STA_CLEAN\n"
    )
    res = subprocess.run(
        [str(sta), "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "STA_CLEAN" in out, out
    assert "Warning" not in out and "Error" not in out, out
    assert "Endpoint: q[0]" in out, out
    assert "Startpoint: a[0]" in out, out
    assert "required pulse width" in out, out
    assert "min period" in out, out
    macro_line = next(line for line in out.splitlines() if line.startswith("Macro"))
    parts = macro_line.split()
    assert float(parts[1]) > 0 and float(parts[3]) > 0


# ── Pure structural / unit tests (fast, no ngspice) ───────────────────────────


@pytest.mark.parametrize(
    ("spec", "replica"),
    [
        (BromSpec(16, 4, 1, 1, "rvt", registered_output=True), ReplicaSpec()),
        (BromSpec(32, 8, 2, 2, "rvt", registered_output=True, banks=2), ReplicaSpec()),
        (BromSpec(64, 16, 4, 2, "lvt", keeper_fins=1, keeper_stack=2, registered_output=True), ReplicaSpec(share=4)),
        (BromSpec(64, 16, 4, 3, "rvt", registered_output=False), ReplicaSpec()),
        (BromSpec(128, 16, 8, 2, "rvt", registered_output=True, banks=2), ReplicaSpec(share=2)),
    ],
)
def test_read_path_supports_all_brom_configs(spec: BromSpec, replica: ReplicaSpec):
    a, b = rt.read_words(spec)
    words = rt.worst_words(spec, zero_word=b)
    rp = rt.read_path(spec, words, (a, b), (0,), replica=replica)
    assert len(rp.devices) > 0
    assert rp.removed > 0
    assert rp.watched_bits == (0,)
    # Must preserve Q[0], CLK, RESETN, and every address bit A[0..ab-1].
    live_nets = {n for d in rp.devices for n in d.nodes}
    assert {"CLK", "RESETN", "Q[0]", "RBL", "PRECHN", "EVAL", "SAMPLE", "SAMPLE_CLOSED"} <= live_nets
    for bit in range(spec.address_bits):
        assert f"A[{bit}]" in live_nets
    # Idle nodesets must settle cleanly with zero rail contention.
    ns = rt.idle_nodesets(spec, rp, resetn_init=0, addr_init=a, q_init=0)
    assert ns["SAMPLE"] == 0 and ns["PRECHN"] == 0 and ns["EVAL"] == 0
    assert ns["SAMPLE_CLOSED"] == 1


def test_hero_macros_reduce_to_under_1000_devices():
    for spec in (
        BromSpec(1024, 148, 4, 2, "rvt", registered_output=True, banks=2),
        BromSpec(4096, 148, 8, 2, "rvt", registered_output=True, banks=1),
    ):
        a, b = rt.read_words(spec)
        rp = rt.read_path(
            spec,
            rt.worst_words(spec, zero_word=b),
            (a, b),
            (0,),
            replica=ReplicaSpec(share=4),
        )
        assert len(rp.devices) < 1000
        assert rp.removed > 90_000


def test_wire_estimates_and_fastercap_cap_override():
    # Published B-ROM M3 bitline coupon baseline: ~80-98 aF/um
    # (docs/brom.md#extracted-rc-and-coupling).
    assert 0.06 <= rt.BROM_WIRE_C_FF_PER_UM["M3_bl"] <= 0.11

    spec = BromSpec(128, 16, 8, 2, "rvt", registered_output=True, banks=2)
    w_default = rt.wire_estimates(spec)
    assert r"BL_BOT<\d+>" in w_default and r"BL_TOP<\d+>" in w_default
    assert r"REG_(?:M|MB|S|SB)" in w_default
    assert r"RBL" in w_default

    w_double = rt.wire_estimates(spec, wire_cap_ff_per_um={"M3_bl": 2.0 * rt.BROM_WIRE_C_FF_PER_UM["M3_bl"]})
    assert w_double[r"BL_BOT<\d+>"][1] > 1.5 * w_default[r"BL_BOT<\d+>"][1]

    # Distributed ladders must split GB/BLK_L across banks on banks=2.
    a, b = rt.read_words(spec)
    rp = rt.read_path(spec, rt.worst_words(spec, zero_word=b), (a, b), (0,))
    rc, moved, loads = rt._ladders(spec, rp)
    assert any(name.startswith("RW") for name, _, _, _ in rc)
    assert any(name.startswith("RWT") for name, _, _, _ in rc)
    assert any(load.kind == "gate_lo" for load in loads)
    assert any(load.kind == "gate_hi" for load in loads)
    assert len(moved) == len(rp.devices)


def test_full_address_bit_coverage_and_worst_words():
    spec = BromSpec(128, 16, 8, 2, "rvt", registered_output=True, banks=2)
    a, b = rt.read_words(spec)
    # Complement pair toggles EVERY address bit A[0..6] simultaneously.
    assert a == 0 and b == spec.depth - 1
    assert (a ^ b) == (1 << spec.address_bits) - 1

    words = rt.worst_words(spec, zero_word=b, watched_bit=0)
    assert (words[b] & 1) == 0
    for bit in range(spec.address_bits):
        neighbor = b ^ (1 << bit)
        assert (words[neighbor] & 1) == 1

    pairs = rt.setup_hold_address_pairs(spec)
    assert len(pairs) == 2 * spec.address_bits


def test_render_deck_propagates_nodesets_and_ramped_startup(tmp_path):
    spec = BromSpec(32, 4, 2, 2, "rvt", registered_output=True, banks=2)
    a, b = rt.read_words(spec)
    rp = rt.read_path(spec, rt.worst_words(spec, zero_word=b), (a, b), (0,))
    ns = rt.idle_nodesets(spec, rp, resetn_init=0, addr_init=a, q_init=0)
    stim = rt.Stimulus((a, b, a), low=500.0, high=500.0)
    deck, _ = rt.render_deck(
        spec, rp, stim, rt.CORNERS["fast"], tmp_path / "BSIMCMG107.osdi", ("Q[0]",),
        wires=True, nodesets=ns, klu=True,
    )
    assert "klu" in deck
    assert ".nodeset" in deck
    assert "RW0_0" in deck

    ramped = rt.Stimulus((a, b, a), low=500.0, high=500.0, startup_offset=600.0, startup_ramp=40.0)
    deck_r, _ = rt.render_deck(
        spec, rp, ramped, rt.CORNERS["fast"], tmp_path / "BSIMCMG107.osdi", ("Q[0]",),
        wires=True, nodesets=None, klu=True,
    )
    assert "Vsupply vdd 0 PWL(0 0 40p 0.77)" in deck_r
    assert ".nodeset" not in deck_r


def test_report_roundtrip_into_package_and_liberty(tmp_path):
    spec = BromSpec(64, 16, 4, 2, "rvt", registered_output=True)
    corner_entry = {
        "clk_q_rise": [75.0, 82.0, 96.0],
        "clk_q_fall": [68.0, 74.0, 87.0],
        "q_rise_slew": [5.0, 8.0, 15.0],
        "q_fall_slew": [4.5, 7.0, 13.0],
        "loads_ff": [0.0, 1.0, 4.0],
        "setup": 22.0,
        "hold": 35.0,
        "min_low": 290.0,
        "min_high": 240.0,
        "min_period": 530.0,
        "droop": 0.0,
        "max_low": None,
        "aborted": 0,
        "read_energy_pj": 0.25,
        "read_energy_0_pj": 0.22,
        "read_energy_1_pj": 0.28,
        "bit_energy_fj": 15.625,
        "fj_per_bit": 15.625,
        "clk_energy_pj": 0.20,
        "q_rise_energy_fj": [0.8, 1.1, 1.5],
        "q_fall_energy_fj": [0.7, 0.9, 1.2],
        "leakage_uw": 0.045,
        "active_power_mw": 0.4717,
        "power_source": "measured",
    }
    report = {
        "format": rt.REPORT_FORMAT,
        "spec": {
            "depth": spec.depth,
            "bits": spec.bits,
            "ways": spec.ways,
            "fins": spec.fins,
            "vt": spec.vt,
            "keeper_fins": spec.keeper_fins,
            "keeper_stack": spec.keeper_stack,
            "registered_output": spec.registered_output,
            "banks": spec.banks,
        },
        "corners": {
            "typical": corner_entry,
            "fast": corner_entry,
            "slow": corner_entry,
        },
    }
    p = tmp_path / "timing.json"
    p.write_text(json.dumps(report))

    typed = rt.load_report(p, spec)
    assert set(typed) == {"typical", "fast", "slow"}
    assert typed["typical"].read_energy_pj == 0.25

    loaded = load_timing_report(p, spec)
    assert set(loaded) == {"typical", "fast", "slow"}
    lib_text = brom_macro_liberty(spec, "fast", timing=loaded["fast"], name="brom_test")
    assert "brom_q_load" in lib_text
    assert "brom_q_power" in lib_text
    assert "cell_leakage_power : 45.000;" in lib_text


def test_cli_brom_characterize_wires_measured_report_into_package(tmp_path, monkeypatch):
    spec = BromSpec(16, 4, 1, 2, "rvt", registered_output=True)
    fake_entry = {
        "clk_q_rise": [70.0, 78.0, 92.0],
        "clk_q_fall": [62.0, 69.0, 81.0],
        "q_rise_slew": [5.0, 7.5, 14.0],
        "q_fall_slew": [4.0, 6.2, 12.0],
        "loads_ff": [0.0, 1.0, 4.0],
        "setup": 18.0,
        "hold": 28.0,
        "min_low": 240.0,
        "min_high": 210.0,
        "min_period": 450.0,
        "droop": 0.0,
        "max_low": None,
        "aborted": 0,
        "read_energy_pj": 0.06,
        "bit_energy_fj": 15.0,
        "fj_per_bit": 15.0,
        "clk_energy_pj": 0.05,
        "q_rise_energy_fj": [0.5, 0.8, 1.2],
        "q_fall_energy_fj": [0.4, 0.6, 0.9],
        "leakage_uw": 0.015,
        "active_power_mw": 0.1333,
        "power_source": "measured",
    }

    def fake_characterize(s, *, corners, out, **kwargs):
        out.mkdir(parents=True, exist_ok=True)
        rep = {
            "format": rt.REPORT_FORMAT,
            "spec": {
                "depth": s.depth,
                "bits": s.bits,
                "ways": s.ways,
                "fins": s.fins,
                "vt": s.vt,
                "keeper_fins": s.keeper_fins,
                "keeper_stack": s.keeper_stack,
                "registered_output": s.registered_output,
                "banks": s.banks,
            },
            "corners": {c: fake_entry for c in corners},
            "failed": {},
        }
        (out / "timing.json").write_text(json.dumps(rep))
        return rep

    monkeypatch.setattr(rt, "characterize_brom", fake_characterize)
    out = tmp_path / "pkg"
    brom_cli_main(
        [
            "--pattern",
            "checker",
            "--depth",
            str(spec.depth),
            "--word-bits",
            str(spec.bits),
            "--self-timed",
            "--registered-output",
            "--characterize",
            "--out",
            str(out),
        ]
    )
    manifest = json.loads((out / "manifest.json").read_text())
    for c in ("typical", "fast", "slow"):
        assert manifest["timing"]["corners"][c]["source"] == "spice"
        assert manifest["power"]["corners"][c]["source"] == "measured"
    for sfx in ("tt", "ff", "ss"):
        assert (out / f"macro_{sfx}.lib").is_file()


# ── Real BSIM-CMG 107 SPICE + OpenSTA verification ────────────────────────────


def test_reduced_vs_full_spice_accuracy_16x4_tt_and_ss(tmp_path, external_tool):
    """Reduced netlist must match full transistor netlist within 5% on TT & SS (ideal wires)."""
    osdi = _require_spice_and_osdi(external_tool)
    spec = BromSpec(16, 4, 1, 2, "rvt", registered_output=True)
    a, b = rt.read_words(spec)
    words = rt.worst_words(spec, zero_word=b, watched_bit=0)
    c = rt.build_macro_circuit(spec, words)
    by_name = {d.name: d for d in c.devices}
    latch_triples = tuple(
        (by_name[ms[0]].nodes[0], by_name[ms[2]].nodes[0], by_name[ms[4]].nodes[0])
        for _, ms in c.placement_groups
        if len(ms) == 8
    )
    full_path = rt.ReadPath(
        devices=tuple(c.devices),
        loads=(),
        removed=0,
        watched_bits=(0,),
        kept_blocks=tuple(range(spec.blocks)),
        latch_triples=latch_triples,
        sample_enables=tuple(bk["enable"] for bk in c.sample_distribution["banks"]),
        array_block_of={},
        cgen_block_of={},
        spine_block_of={},
        device_group_of={},
        circuit_name=c.name,
    )
    red_path = rt._reduce_circuit(spec, c, (a, b), (0,))
    stim = rt.Stimulus((a, b, a), low=600.0, high=600.0, load_ff=1.0, max_step=1.0, tail=300.0)
    settle = stim.slew / 2.0

    for cname in ("typical", "slow"):
        corner = rt.CORNERS[cname]
        wf = rt.simulate(
            spec, full_path, stim, corner, osdi,
            ("Q[0]", "READ_READY", "SAMPLE", "SAMPLE_CLOSED"),
            tmp_path / f"full_{cname}", wires=False,
        )
        wr = rt.simulate(
            spec, red_path, stim, corner, osdi,
            ("Q[0]", "READ_READY", "SAMPLE", "SAMPLE_CLOSED"),
            tmp_path / f"red_{cname}", wires=False,
        )
        f_rise, _ = rt._edge(wf, stim.rise(2) + settle, stim.stop, rising=True)
        r_rise, _ = rt._edge(wr, stim.rise(2) + settle, stim.stop, rising=True)
        f_fall, _ = rt._edge(wf, stim.rise(1) + settle, stim.rise(2), rising=False)
        r_fall, _ = rt._edge(wr, stim.rise(1) + settle, stim.rise(2), rising=False)
        assert f_rise is not None and r_rise is not None
        assert f_fall is not None and r_fall is not None
        assert abs(r_rise - f_rise) / f_rise < 0.05
        assert abs(r_fall - f_fall) / f_fall < 0.05
        f_rdy = wf.crossing("READ_READY", stim.fall(0), stim.rise(0), rising=True)
        r_rdy = wr.crossing("READ_READY", stim.fall(0), stim.rise(0), rising=True)
        assert f_rdy is not None and r_rdy is not None
        assert abs((r_rdy - stim.fall(0)) - (f_rdy - stim.fall(0))) / (f_rdy - stim.fall(0)) < 0.05


def test_reduced_energy_and_kirchhoff_leakage_vs_full_16x4(tmp_path, external_tool):
    """Scaled dynamic energy and block-decomposed DC leakage must match full netlist within 5%."""
    osdi = _require_spice_and_osdi(external_tool)
    spec = BromSpec(16, 4, 1, 2, "rvt", registered_output=True)
    corner = rt.CORNERS["typical"]
    c = rt.build_macro_circuit(spec, rt._energy_words(spec))
    by_name = {d.name: d for d in c.devices}
    latch_triples = tuple(
        (by_name[ms[0]].nodes[0], by_name[ms[2]].nodes[0], by_name[ms[4]].nodes[0])
        for _, ms in c.placement_groups
        if len(ms) == 8
    )
    full_path = rt.ReadPath(
        devices=tuple(c.devices),
        loads=(),
        removed=0,
        watched_bits=tuple(range(spec.bits)),
        kept_blocks=tuple(range(spec.blocks)),
        latch_triples=latch_triples,
        sample_enables=tuple(bk["enable"] for bk in c.sample_distribution["banks"]),
        array_block_of={},
        cgen_block_of={},
        spine_block_of={},
        device_group_of={},
        circuit_name=c.name,
    )
    a, b = rt.read_words(spec)
    stim = rt.Stimulus((a, a, b, b, a), low=600.0, high=600.0, load_ff=1.0, max_step=1.5, tail=600.0)
    wf = rt.simulate(spec, full_path, stim, corner, osdi, ("Q[0]", "i(vsupply)"), tmp_path / "full_e", wires=False)
    full_e = sum(rt._cycle_energies_pj(wf, stim)[1:5]) / 4.0
    red_e = rt.measure_energy(spec, corner, osdi, tmp_path / "red_e", low=600.0, high=600.0, wires=False)
    assert abs(red_e.read_energy_pj - full_e) / full_e < 0.05

    ns_idle = rt.idle_nodesets(spec, full_path, resetn_init=1, addr_init=0, q_init=0)
    fix_full = {"CLK": 1.0, "RESETN": 1.0, **{f"A[{i}]": 0.0 for i in range(spec.address_bits)}}
    full_leak_uw = rt._op_block_nw(c.devices, fix_full, corner, osdi, tmp_path / "full_lk", nodesets=ns_idle) / 1000.0
    red_leak_uw = rt.measure_leakage(spec, corner, osdi, tmp_path / "red_lk", circuit=c)
    assert abs(red_leak_uw - full_leak_uw) / full_leak_uw < 0.05


def test_spice_unregistered_keeper_and_replica_share(tmp_path, external_tool):
    """Verify unregistered output, bitline keeper, and replica_share=4 in BSIM-CMG SPICE."""
    osdi = _require_spice_and_osdi(external_tool)
    corner = rt.CORNERS["typical"]

    # 1. Unregistered output + bitline keeper + replica_share=4 on 64x16 m4.
    spec = BromSpec(
        depth=64,
        bits=16,
        ways=4,
        fins=2,
        vt="rvt",
        keeper_fins=1,
        keeper_stack=2,
        registered_output=False,
    )
    rep = ReplicaSpec(share=4)
    a, b = rt.read_words(spec)
    rp = rt.read_path(spec, rt.worst_words(spec, zero_word=b), (a, b), (0,), replica=rep)
    stim = rt.Stimulus((a, b, a), low=700.0, high=700.0, max_step=1.5)
    w = rt.simulate(spec, rp, stim, corner, osdi, ("Q[0]",), tmp_path / "unreg", wires=True, replica=rep)
    assert rt.read_errors(w, stim, (1, 0, 1), registered_output=False) == []
    # Energy & leakage also work cleanly with replica_share=4 (p2 path) + keeper!
    en = rt.measure_energy(spec, corner, osdi, tmp_path / "en", replica=rep, low=700.0, high=700.0, wires=True)
    lk = rt.measure_leakage(spec, corner, osdi, tmp_path / "lk", replica=rep)
    assert en.read_energy_pj > 0 and en.bit_energy_fj > 0 and lk > 0


def test_characterize_3_corners_64x16_m4_and_opensta(tmp_path, external_tool):
    """Full 3-corner TT/FF/SS characterization on 64x16 m4 -> write_brom_package -> OpenSTA 0 warn/err."""
    osdi = _require_spice_and_osdi(external_tool)
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    spec = BromSpec(64, 16, 4, 2, "rvt", registered_output=True)
    jobs = min(12, os.cpu_count() or 6)
    report = rt.characterize_brom(
        spec, ("typical", "fast", "slow"), osdi, tmp_path / "char", wires=True, jobs=jobs, resolution=10.0
    )
    assert not report["failed"], report["failed"]
    tt, ff, ss = (report["corners"][c] for c in ("typical", "fast", "slow"))
    assert ff["clk_q_rise"][1] < tt["clk_q_rise"][1] < ss["clk_q_rise"][1]
    assert ff["clk_q_fall"][1] < tt["clk_q_fall"][1] < ss["clk_q_fall"][1]
    assert all(c["read_energy_pj"] > 0 and c["leakage_uw"] > 0 and c["active_power_mw"] > 0 for c in (tt, ff, ss))

    pkg = tmp_path / "pkg"
    write_brom_package(
        spec,
        words_from_pattern(spec, "checker"),
        pkg,
        self_timed=True,
        timing=tmp_path / "char" / "timing.json",
        write_abstract=False,
    )
    manifest = json.loads((pkg / "manifest.json").read_text())
    cell = manifest["top_cell"]
    for sfx in ("tt", "ff", "ss"):
        cname = normalize_corner(sfx)
        assert manifest["timing"]["corners"][cname]["source"] == "spice"
        assert manifest["power"]["corners"][cname]["source"] == "measured"
        _assert_opensta_clean(pkg / f"macro_{sfx}.lib", cell, spec, tmp_path)


def test_characterize_3_corners_128x16_m8_b2_dual_bank_and_opensta(tmp_path, external_tool):
    """Full 3-corner TT/FF/SS characterization on dual-bank mux-8 128x16 m8 b2 -> OpenSTA 0 warn/err."""
    osdi = _require_spice_and_osdi(external_tool)
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    spec = BromSpec(128, 16, 8, 2, "rvt", registered_output=True, banks=2)
    jobs = min(12, os.cpu_count() or 6)
    report = rt.characterize_brom(
        spec, ("typical", "fast", "slow"), osdi, tmp_path / "char", wires=True, jobs=jobs, resolution=10.0
    )
    assert not report["failed"], report["failed"]
    tt, ff, ss = (report["corners"][c] for c in ("typical", "fast", "slow"))
    assert ff["clk_q_rise"][1] < tt["clk_q_rise"][1] < ss["clk_q_rise"][1]
    assert all(c["read_energy_pj"] > 0 and c["leakage_uw"] > 0 and c["active_power_mw"] > 0 for c in (tt, ff, ss))

    loaded = load_timing_report(tmp_path / "char" / "timing.json", spec)
    cell = "brom_selftimed_128x16_m8_b2_f2_rvt_dense_posedge"
    for cname, sfx in (("typical", "tt"), ("fast", "ff"), ("slow", "ss")):
        lib_path = tmp_path / f"macro_{sfx}.lib"
        lib_path.write_text(brom_macro_liberty(spec, cname, timing=loaded[cname], name=cell))
        _assert_opensta_clean(lib_path, cell, spec, tmp_path)
