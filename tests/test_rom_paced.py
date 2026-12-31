"""A paced (``ce_paced``) NOR ROM: the flow-through circuit, clocked faster than
its read, with ``CE`` high only on edges a read interval apart.

The circuit is the chip-enabled flow-through macro's; what changes is the name,
the Liberty (no ``CLK`` ``min_period``, the read interval as an attribute), the
model's spacing check, the manifest and the clock-target rule.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from chipforge_asap7.devices import RomArraySpec, RomBitcellSpec, RomDecoderSpec
from chipforge_asap7.devices.rom_package import read_contract, write_rom_package
from chipforge_asap7.devices.rom_search import plan_rom_target, rom_timing
from chipforge_asap7.devices.rom_timing import CornerTiming, circuit_digest
from chipforge_asap7.devices.rom_views import (
    CORNERS,
    LibertyTiming,
    estimate_timing,
    liberty_timing,
    rom_macro_liberty,
    rom_macro_verilog,
)


def _spec(words: int = 64, bits: int = 16, **kw) -> RomDecoderSpec:
    return RomDecoderSpec(
        RomArraySpec(words, bits, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        **kw,
    )


# ── The spec ──────────────────────────────────────────────────────────────────
def test_pacing_turns_on_chip_enable_and_needs_a_flow_through_read():
    paced = _spec(ce_paced=True)
    assert paced.chip_enable and paced.edge_pins and paced.flow_through
    with pytest.raises(ValueError, match="needs flow_through"):
        RomDecoderSpec(RomArraySpec(64, 16), register=True, ce_paced=True)
    with pytest.raises(TypeError, match="ce_paced must be a bool"):
        _spec(ce_paced=1)


def test_a_paced_macro_is_the_same_circuit_under_another_name():
    plain, paced = _spec(chip_enable=True), _spec(ce_paced=True)
    assert paced.cell_name == plain.cell_name.replace("_ce_", "_ce_cp_")
    assert circuit_digest(paced) == circuit_digest(plain)


# ── Its limits ────────────────────────────────────────────────────────────────
def test_paced_limits_leave_the_read_interval_out_of_the_clock():
    t = LibertyTiming("slow", 900.0, 1200.0, 40.0, 60.0, "estimated", paced=True)
    assert t.edge_period == 120.0 and t.read_interval == 1200.0
    assert t.required_period == 120.0
    assert t.period_for(1) == 1200.0
    assert t.period_for(4) == 300.0
    assert t.period_for(20) == 120.0
    plain = replace(t, paced=False)
    assert plain.required_period == plain.period_for(1) == 1200.0
    with pytest.raises(ValueError, match="only a paced"):
        plain.period_for(2)
    with pytest.raises(ValueError, match="positive integer"):
        t.period_for(0)
    report = t.report()
    assert report["paced"] is True
    assert report["read_interval_ps"] == 1200.0 and report["edge_period_ps"] == 120.0
    assert "paced" not in plain.report()


def test_a_paced_estimate_matches_the_plain_one():
    plain, paced = _spec(chip_enable=True), _spec(ce_paced=True)
    for corner in CORNERS:
        a, b = liberty_timing(plain, corner), liberty_timing(paced, corner)
        assert (b.clk_q, b.min_period, b.min_low, b.min_high) == (
            a.clk_q,
            a.min_period,
            a.min_low,
            a.min_high,
        )
        assert b.paced and not a.paced


def _measured(read_interval: float | None) -> CornerTiming:
    loads = (10.0, 20.0, 30.0, 40.0, 50.0)
    return CornerTiming(
        clk_q_rise=loads,
        clk_q_fall=loads,
        q_rise_slew=loads,
        q_fall_slew=loads,
        setup=5.0,
        hold=5.0,
        min_low=50.0,
        min_high=60.0,
        droop=0.0,
        max_low=None,
        min_period=1000.0,
        read_interval=read_interval,
    )


def test_a_measured_read_interval_is_the_longer_of_the_two_searches():
    from chipforge_asap7.devices.rom_views import MEASURED_MARGIN

    paced = _spec(ce_paced=True)
    longer = liberty_timing(paced, "slow", measured=_measured(1100.0))
    assert longer.read_interval == pytest.approx(MEASURED_MARGIN * 1100.0)
    shorter = liberty_timing(paced, "slow", measured=_measured(900.0))
    assert shorter.read_interval == pytest.approx(MEASURED_MARGIN * 1000.0)
    old_report = liberty_timing(paced, "slow", measured=_measured(None))
    assert old_report.read_interval == pytest.approx(MEASURED_MARGIN * 1000.0)
    plain = liberty_timing(_spec(chip_enable=True), "slow", measured=_measured(1100.0))
    assert plain.min_period == pytest.approx(MEASURED_MARGIN * 1000.0)


# ── The Liberty ───────────────────────────────────────────────────────────────
def _without_header(text: str) -> str:
    return re.sub(r"/\*.*?\*/", "", text, count=1, flags=re.DOTALL)


@pytest.mark.parametrize("measured", [False, True], ids=["estimated", "measured"])
def test_a_paced_liberty_drops_min_period_and_names_the_read_interval(measured):
    plain, paced = _spec(chip_enable=True), _spec(ce_paced=True)
    m = _measured(1100.0) if measured else None
    for corner in CORNERS:
        p_text = rom_macro_liberty(paced, "m", corner, 10.0, measured=m)
        c_text = rom_macro_liberty(plain, "m", corner, 10.0, measured=m)
        interval = liberty_timing(paced, corner, measured=m).read_interval
        period = liberty_timing(plain, corner, measured=m).min_period
        assert "min_period" not in _without_header(p_text)
        assert "min_pulse_width_low" in p_text and "min_pulse_width_high" in p_text
        define = "  define (rom_read_interval, cell, float);\n"
        attr = f"    rom_read_interval : {interval:.2f};\n"
        assert define in p_text and attr in p_text
        # Otherwise it is the plain Liberty: CLK's min_period comes back.
        width = re.search(r"      min_pulse_width_high : [0-9.]+;\n", p_text)[0]
        restored = (
            p_text.replace(define, "")
            .replace(attr, "")
            .replace(width, width + f"      min_period : {period:.2f};\n")
        )
        assert _without_header(restored) == _without_header(c_text)


def test_opensta_reads_a_paced_liberty(tmp_path, external_tool):
    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = _spec(ce_paced=True)
    (tmp_path / "macro.lib").write_text(rom_macro_liberty(spec, "m", "typical", 10.0))
    ab, bits = spec.address_bits, spec.array.bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input ce, input [{ab - 1}:0] a,"
        f" output [{bits - 1}:0] q);\n"
        "  m u (.A(a), .CLK(clk), .RESETN(rn), .CE(ce), .Q(q));\nendmodule\n"
    )
    script = tmp_path / "s.tcl"
    script.write_text(
        f"read_liberty {tmp_path / 'macro.lib'}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 200 [get_ports clk]\n"
        "set_input_delay 20 -clock c [get_ports {a ce}]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_check_types -min_period -min_pulse_width -verbose\n"
    )
    out = subprocess.run(
        [sta, "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Warning" not in out and "Error" not in out
    assert "VIOLATED" not in out


# ── The model ─────────────────────────────────────────────────────────────────
def _simulate(
    tmp_path: Path, spec: RomDecoderSpec, sites, steps, defines=()
) -> tuple[list[str], str]:
    """``(address, ce)`` per clock edge through the paced model: Q after each
    rise, and what it printed."""
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    ab, bits = spec.address_bits, spec.array.bits
    stimulus = "\n".join(
        f"    A = {ab}'d{a}; CE = {ce}; CLK = 0; #10; CLK = 1; #10;\n"
        '    $display("Q=%b", Q);'
        for a, ce in steps
    )
    (tmp_path / "tb.v").write_text(
        "`timescale 1ps/1ps\nmodule tb;\n"
        f"  reg [{ab - 1}:0] A; reg CLK; reg RESETN; reg CE; wire [{bits - 1}:0] Q;\n"
        "  m dut (.A(A), .CLK(CLK), .RESETN(RESETN), .CE(CE), .Q(Q));\n"
        f"  initial begin\n    RESETN = 1;\n{stimulus}\n    $finish;\n  end\nendmodule\n"
    )
    (tmp_path / "model.v").write_text(rom_macro_verilog(spec, sites, "m"))
    run = tmp_path / "tb.vvp"
    subprocess.run(
        [iverilog, "-g2005", *(f"-D{d}" for d in defines), "-o", str(run),
         str(tmp_path / "tb.v"), str(tmp_path / "model.v")],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    out = subprocess.run([vvp, str(run)], check=True, capture_output=True, text=True)
    return re.findall(r"Q=([01xz]+)", out.stdout), out.stdout


def _word(sites, address, bits) -> str:
    return "".join(str(int((address, b) in sites)) for b in reversed(range(bits)))


def test_the_paced_model_checks_the_spacing_it_is_given(tmp_path, external_tool):
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec(ce_paced=True)
    sites = {
        (w, b) for w in range(spec.array.words) for b in range(16) if (w * 7 + b) % 3
    }
    w3, w9, w20 = (_word(sites, a, 16) for a in (3, 9, 20))
    # Reads on edges 0, 3 and 5: three apart, then two.
    steps = [(3, 1), (40, 0), (41, 0), (9, 1), (42, 0), (20, 1), (43, 0)]
    q, printed = _simulate(tmp_path, spec, sites, steps, ["ROM_READ_EDGES=3"])
    assert q[:5] == [w3, w3, w3, w9, w9]
    assert q[5:] == ["x" * 16] * 2
    assert "read 2 clock edges after the last, under 3" in printed
    # Unchecked, it is the chip-enabled model.
    q, printed = _simulate(tmp_path, spec, sites, steps)
    assert q == [w3, w3, w3, w9, w9, w20, w20] and "ERROR" not in printed
    model = rom_macro_verilog(spec, sites, "m")
    assert "chip-enabled, paced," in model.splitlines()[0]
    assert "`ifdef ROM_READ_EDGES" in model


# ── The package ───────────────────────────────────────────────────────────────
def test_the_read_contract_says_a_macro_is_paced():
    assert read_contract(_spec(ce_paced=True))["ce_paced"] is True
    assert "ce_paced" not in read_contract(_spec(chip_enable=True))


@pytest.fixture(scope="module")
def paced_package(tmp_path_factory):
    out = tmp_path_factory.mktemp("paced")
    spec = _spec(ce_paced=True)
    slow = rom_timing(spec)
    period = slow.read_interval / 4 + 1.0
    target = {
        "period_ps": period,
        "corner": "slow",
        "read_interval_cycles": 4,
        "capture_cycles": 8,
        "capture_margin_ps": 80.0,
    }
    failed = write_rom_package(spec, [], out, target=target)
    return failed, json.loads((out / "manifest.json").read_text()), period, out


def test_a_paced_package_records_its_read_interval_and_target(paced_package):
    failed, manifest, period, out = paced_package
    read = manifest["read"]
    assert read["ce_paced"] is True and read["chip_enable"]["pin"] == "CE"
    corners = manifest["timing"]["corners"]
    for corner, interval in read["read_interval_ps"].items():
        assert corners[corner]["read_interval_ps"] == interval
        assert corners[corner]["paced"] is True
    assert "paced: CE high only on edges a read interval apart" in manifest["interface"]
    target = manifest["target"]
    assert not failed and target["met"] is True
    assert target["read_interval_cycles"] == 4 and target["capture_cycles"] == 8
    assert target["required_period_ps"] == pytest.approx(
        read["read_interval_ps"]["slow"] / 4, abs=0.01
    )
    assert target["capture_slack_ps"] == pytest.approx(
        8 * period - target["clk_q_ps"] - 80.0, abs=0.01
    )
    lib = (out / "macro_ss.lib").read_text()
    assert f"rom_read_interval : {read['read_interval_ps']['slow']:.2f};" in lib


def test_a_paced_target_misses_on_its_read_interval_or_its_capture(tmp_path):
    spec = _spec(ce_paced=True)
    slow = rom_timing(spec)
    fast_clock = {"period_ps": slow.read_interval / 4 - 5.0, "read_interval_cycles": 4}
    assert write_rom_package(spec, [], tmp_path / "a", target=fast_clock)
    early = {
        "period_ps": slow.read_interval / 4 + 5.0,
        "read_interval_cycles": 4,
        "capture_cycles": 1,
    }
    assert write_rom_package(spec, [], tmp_path / "b", target=early)
    target = json.loads((tmp_path / "b" / "manifest.json").read_text())["target"]
    assert target["slack_ps"] > 0 and target["capture_slack_ps"] < 0
    assert target["met"] is False


def test_a_plain_macro_refuses_a_paced_target(tmp_path):
    with pytest.raises(ValueError, match="needs a ce_paced macro"):
        write_rom_package(
            _spec(chip_enable=True), [], tmp_path,
            target={"period_ps": 1e6, "read_interval_cycles": 2},
        )  # fmt: skip


# ── The search ────────────────────────────────────────────────────────────────
def test_pacing_meets_a_clock_no_plain_read_can():
    spec = _spec(256, 16, ce_paced=True)
    plain = plan_rom_target(replace(spec, ce_paced=False), 1e6)
    fastest = min(c.timing.required_period for c in plain.candidates)
    period = fastest / 3
    with pytest.raises(ValueError, match="needs a paced macro"):
        plan_rom_target(replace(spec, ce_paced=False), period, read_interval_cycles=4)
    plan = plan_rom_target(spec, period, read_interval_cycles=4)
    assert plan.met and plan.read_interval_cycles == 4
    t = plan.best.timing
    assert t.paced and t.read_interval <= 4 * period and t.edge_period <= period
    report = plan.report()
    assert report["read_interval_cycles"] == 4
    assert "read_interval / read_interval_cycles" in report["rule"]


def test_the_cli_plans_and_packages_a_paced_target(tmp_path, capsys):
    from chipforge_asap7.devices.rom_decoder import main

    spec = _spec(256, 16, ce_paced=True)
    period = rom_timing(spec).read_interval  # a 4-edge read fits with room
    out = tmp_path / "pkg"
    main([
        "--array.words", "256", "--array.bits", "16", "--array.strap-every", "64",
        "--array.bitcell.fins", "1", "--flow-through", "--ce-paced",
        "--target-period-ps", f"{period / 2:g}", "--read-interval-cycles", "4",
        "--capture-cycles", "4", "--capture-margin-ps", "80", "--package", str(out),
    ])  # fmt: skip
    target = json.loads((out / "manifest.json").read_text())["target"]
    assert target["met"] and target["read_interval_cycles"] == 4
    assert target["capture_cycles"] == 4 and target["capture_margin_ps"] == 80.0
    assert "read interval" in capsys.readouterr().out


def test_an_estimate_carries_no_pacing():
    assert estimate_timing(_spec(ce_paced=True)) == estimate_timing(
        _spec(chip_enable=True)
    )


# ── What a wide mux-1 bank needs ──────────────────────────────────────────────
def _wide(bits: int, banks: int, **kw) -> RomDecoderSpec:
    return _spec(1024, bits, banks=banks, **kw)


def test_a_paced_bank_reads_long_enough_for_its_width():
    from chipforge_asap7.devices.rom_control import auto_done_delay

    wide = _wide(592, 2, ce_paced=True)
    assert wide.done_delay == auto_done_delay(wide) >= 25
    assert _spec(ce_paced=True).done_delay == 15  # never under the default
    assert _wide(592, 2, ce_paced=True, done_delay=35).done_delay == 35
    assert _wide(592, 2, chip_enable=True).done_delay == 15  # plain: as given
    # The floor of this bank conceals an explicit count. It applies again
    # when copying the spec to a narrower bank with a lower floor.
    requested = replace(wide, done_delay=19)
    assert requested.done_delay == wide.done_delay
    assert replace(requested, array=_spec().array).done_delay == 19


def test_a_paced_plan_widens_to_two_banks_and_their_done_delay():
    spec = _wide(592, 1, ce_paced=True)
    plan = plan_rom_target(spec, 700.0, read_interval_cycles=4, muxes=(1,))
    best = plan.best.spec
    assert (best.mux, best.banks) == (1, 2)
    assert best.done_delay == _wide(592, 2, ce_paced=True).done_delay
    assert any("unbuffered PRECHN" in r.reason for r in plan.rejected)


# ── CE-conditional clock power ────────────────────────────────────────────────
def test_chip_enable_liberty_splits_clk_power_on_ce():
    plain = _spec(256, 64, chip_enable=False)
    paced = _spec(256, 64, ce_paced=True)
    est_plain, est_paced = estimate_timing(plain), estimate_timing(paced)
    assert est_plain.idle_clk_energy_pj == 0.0
    assert 0.0 < est_paced.idle_clk_energy_pj < est_paced.clk_energy_pj * 0.25

    lib_plain = rom_macro_liberty(plain, "m", "typical", 20.0, est_plain)
    lib_paced = rom_macro_liberty(paced, "m", "typical", 20.0, est_paced)
    assert 'when : "CE";' not in lib_plain and 'when : "!CE";' not in lib_plain
    assert 'when : "CE";' in lib_paced and 'when : "!CE";' in lib_paced

    # Measured corner honors explicit idle_clk_energy_pj and falls back when None.
    m_with_idle = replace(
        _measured(1100.0), clk_energy_pj=0.200, idle_clk_energy_pj=0.004
    )
    lib_meas = rom_macro_liberty(paced, "m", "typical", 20.0, est_paced, m_with_idle)
    assert 'when : "CE";' in lib_meas and 'when : "!CE";' in lib_meas
    assert 'values ("2.0000")' in lib_meas  # 0.004 pJ = 4 fJ split 50/50 rise/fall


def test_opensta_scales_paced_rom_power_with_ce_duty_cycle(tmp_path, external_tool):
    """OpenSTA charges full read energy only while CE=1, dropping macro power
    proportionally for 1/4-rate burst reads and to idle clock power at CE=0."""
    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = _spec(256, 64, ce_paced=True)
    est = estimate_timing(spec).at("typical")
    (tmp_path / "macro.lib").write_text(
        rom_macro_liberty(spec, "m", "typical", 20.0, est)
    )
    ab, bits = spec.address_bits, spec.array.bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input ce, input [{ab - 1}:0] a,"
        f" output [{bits - 1}:0] q);\n"
        "  m u (.A(a), .CLK(clk), .RESETN(rn), .CE(ce), .Q(q));\nendmodule\n"
    )

    def macro_internal_w(duty: float, act: float) -> float:
        script = tmp_path / f"p_{int(duty * 100)}.tcl"
        script.write_text(
            f"read_liberty {tmp_path / 'macro.lib'}\n"
            f"read_verilog {tmp_path / 'top.v'}\n"
            "link_design top\n"
            "create_clock -name c -period 1000 [get_ports clk]\n"
            "set_input_delay 20 -clock c [get_ports {a ce}]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "set_power_activity -input -activity 0.0 -duty 0.5\n"
            f"set_power_activity -input_ports ce -activity {act} -duty {duty}\n"
            "report_power\n"
        )
        out = subprocess.run(
            [sta, "-no_init", "-exit", str(script)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "Warning" not in out and "Error" not in out, out
        macro_line = next(line for line in out.splitlines() if line.startswith("Macro"))
        return float(macro_line.split()[1])

    p_active = macro_internal_w(1.0, 0.0)
    p_quarter = macro_internal_w(0.25, 0.5)
    p_idle = macro_internal_w(0.0, 0.0)

    # At 1 GHz, 1 pJ/cycle = 1 mW = 1e-3 W.
    assert p_active == pytest.approx(est.clk_energy_pj * 1e-3, rel=0.05)
    assert p_idle == pytest.approx(est.idle_clk_energy_pj * 1e-3, rel=0.05)
    expected_quarter = (0.25 * est.clk_energy_pj + 0.75 * est.idle_clk_energy_pj) * 1e-3
    assert p_quarter == pytest.approx(expected_quarter, rel=0.05)
    assert p_idle < p_quarter < p_active * 0.35


# ── Pacing around a sequential macro's coarse carry ──────────────────────────
def _seq(words: int = 64, **kw) -> RomDecoderSpec:
    return _spec(words, 16, sequential=True, ce_paced=True, **kw)


def test_a_sequential_limit_splits_the_read_that_carries_from_the_rest():
    """One read in ``interleave * mux`` carries; the others' interval is
    shorter, and a reader that waits longer after a carry needs only that."""
    t = liberty_timing(_seq(), "slow")
    assert t.carry_period == 8
    assert t.edge_period < t.normal_read_interval < t.read_interval
    assert t.period_for(2) == pytest.approx(t.read_interval / 2)
    assert t.period_for(2, carry_spacing_cycles=4) == pytest.approx(
        max(t.normal_read_interval / 2, t.read_interval / 4)
    )
    assert t.period_for(2, carry_spacing_cycles=2) == t.period_for(2)
    report = t.report()
    assert report["carry_period"] == 8
    assert report["normal_read_interval_ps"] == round(t.normal_read_interval, 2)
    assert liberty_timing(_seq(mux=2), "slow").carry_period == 16
    with pytest.raises(ValueError, match="carry_spacing_cycles must be an int >="):
        t.period_for(2, carry_spacing_cycles=1)
    plain = liberty_timing(_spec(ce_paced=True), "slow")
    assert plain.normal_read_interval is None and plain.carry_period is None
    assert plain.period_for(2, carry_spacing_cycles=4) == plain.period_for(2)
    unpaced = liberty_timing(_spec(sequential=True), "slow")
    with pytest.raises(ValueError, match="only a paced"):
        unpaced.period_for(1, carry_spacing_cycles=2)


def test_a_sequential_paced_liberty_names_both_intervals_and_the_carry_period():
    seq = _seq()
    for corner in CORNERS:
        t = liberty_timing(seq, corner)
        text = rom_macro_liberty(seq, "m", corner, 10.0)
        for name, value in (
            ("rom_read_interval", t.read_interval),
            ("rom_normal_read_interval", t.normal_read_interval),
            ("rom_carry_period", 8.0),
        ):
            assert f"  define ({name}, cell, float);\n" in text
            assert f"    {name} : {value:.2f};\n" in text
    plain = rom_macro_liberty(_spec(ce_paced=True), "m", "slow", 10.0)
    assert "rom_normal_read_interval" not in plain and "rom_carry_period" not in plain


def test_carry_spacing_meets_a_clock_the_carry_read_would_miss():
    from chipforge_asap7.devices.rom_search import RomTargetError

    spec = _seq()
    loose = plan_rom_target(spec, 1e6, read_interval_cycles=2)
    without = min(c.timing.period_for(2) for c in loose.candidates)
    paced = min(
        c.timing.period_for(2, carry_spacing_cycles=4) for c in loose.candidates
    )
    assert paced < without
    period = (paced + without) / 2
    with pytest.raises(RomTargetError):
        plan_rom_target(spec, period, read_interval_cycles=2)
    plan = plan_rom_target(spec, period, read_interval_cycles=2, carry_spacing_cycles=4)
    t = plan.best.timing
    assert plan.met and plan.carry_spacing_cycles == 4
    assert t.normal_read_interval <= 2 * period and t.read_interval <= 4 * period
    assert t.read_interval > 2 * period
    # The chosen mux sets how often a read carries.
    assert t.carry_period == plan.best.spec.interleave * plan.best.spec.mux
    with pytest.raises(ValueError, match="requires a paced sequential macro"):
        plan_rom_target(
            _spec(ce_paced=True), period, read_interval_cycles=2,
            carry_spacing_cycles=4,
        )  # fmt: skip
    with pytest.raises(ValueError, match="carry_spacing_cycles must be an integer"):
        plan_rom_target(spec, period, read_interval_cycles=2, carry_spacing_cycles=1)


def test_the_backend_plan_reports_the_carry_terms():
    from chipforge_asap7.chipforge_backend.nor_rom import plan_nor_rom

    kw = {
        "ce_paced": True,
        "sequential": True,
        "selective_precharge": False,
        "read_interval_cycles": 2,
    }
    loose = plan_nor_rom(64, 16, target_period_ps=1e6, **kw)
    assert loose.met and loose.carry_spacing_cycles is None
    assert loose.normal_read_interval_ps < loose.read_interval_ps
    fastest = plan_nor_rom(64, 16, target_period_ps=1.0, **kw)
    paced = plan_nor_rom(64, 16, target_period_ps=1.0, carry_spacing_cycles=4, **kw)
    assert not fastest.met and not paced.met
    assert paced.required_period_ps < fastest.required_period_ps
    period = (paced.required_period_ps + fastest.required_period_ps) / 2
    plan = plan_nor_rom(64, 16, target_period_ps=period, carry_spacing_cycles=4, **kw)
    assert plan.met and plan.carry_spacing_cycles == 4
    assert plan.required_period_ps <= period
    assert plan.carry_period == plan.spec.interleave * plan.spec.mux
    assert not plan_nor_rom(64, 16, target_period_ps=period, **kw).met


@pytest.fixture(scope="module")
def carry_package(tmp_path_factory):
    out = tmp_path_factory.mktemp("carry")
    spec = _seq()
    slow = rom_timing(spec)
    period = slow.period_for(2, carry_spacing_cycles=4) + 1.0
    target = {
        "period_ps": period,
        "corner": "slow",
        "read_interval_cycles": 2,
        "carry_spacing_cycles": 4,
    }
    failed = write_rom_package(spec, [], out, target=target)
    return failed, json.loads((out / "manifest.json").read_text()), slow, out


def test_a_package_records_the_carry_spacing_its_target_took(carry_package):
    failed, manifest, slow, out = carry_package
    read, target = manifest["read"], manifest["target"]
    assert not failed and target["met"] is True
    assert target["read_interval_cycles"] == 2 and target["carry_spacing_cycles"] == 4
    assert target["carry_period"] == read["carry_period"] == 8
    assert target["normal_read_interval_ps"] == round(slow.normal_read_interval, 2)
    assert target["required_period_ps"] == pytest.approx(
        slow.period_for(2, carry_spacing_cycles=4), abs=0.01
    )
    assert target["read_interval_ps"] > 2 * target["period_ps"]
    assert set(read["normal_read_interval_ps"]) == set(read["read_interval_ps"])
    for corner, normal in read["normal_read_interval_ps"].items():
        assert normal < read["read_interval_ps"][corner]
    lib = (out / "macro_ss.lib").read_text()
    assert f"rom_normal_read_interval : {slow.normal_read_interval:.2f};" in lib
    assert "rom_carry_period : 8.00;" in lib


def test_a_target_without_carry_spacing_still_takes_the_carry_read(
    carry_package, tmp_path
):
    _, manifest, _, _ = carry_package
    period = manifest["target"]["period_ps"]
    plain = {"period_ps": period, "read_interval_cycles": 2}
    assert write_rom_package(_seq(), [], tmp_path / "a", target=plain)
    missed = json.loads((tmp_path / "a" / "manifest.json").read_text())["target"]
    assert missed["met"] is False and "carry_spacing_cycles" not in missed
    with pytest.raises(ValueError, match="carry_spacing_cycles needs a sequential"):
        write_rom_package(
            _spec(ce_paced=True), [], tmp_path / "b",
            target={"period_ps": 1e6, "carry_spacing_cycles": 4},
        )  # fmt: skip
    with pytest.raises(ValueError, match="carry_spacing_cycles needs a ce_paced"):
        write_rom_package(
            _spec(sequential=True), [], tmp_path / "c",
            target={"period_ps": 1e6, "carry_spacing_cycles": 4},
        )  # fmt: skip


_SEQ_CLI = [
    "--array.words", "64", "--array.bits", "16", "--array.strap-every", "64",
    "--array.bitcell.fins", "1", "--sequential", "--flow-through", "--ce-paced",
]  # fmt: skip


def test_the_cli_plans_a_target_with_carry_spacing(capsys):
    from chipforge_asap7.devices.rom_decoder import main

    slow = rom_timing(_seq())
    period = slow.read_interval / 2 - 1.0  # a carry read misses two edges
    args = [
        *_SEQ_CLI, "--target-period-ps", f"{period:g}", "--read-interval-cycles", "2",
        "--plan-only",
    ]  # fmt: skip
    main([*args, "--carry-spacing-cycles", "4"])
    out, err = capsys.readouterr()
    assert json.loads(out)["met"] is True
    assert "after each carry, one read in" in err


def test_the_cli_checks_carry_pacing_at_each_corner(tmp_path, capsys, monkeypatch):
    import chipforge_asap7.devices.rom_self_timed as st
    import chipforge_asap7.devices.rom_timing as rt
    from chipforge_asap7.devices.rom_decoder import main
    from chipforge_asap7.verification.stack import WIRE_CORNER

    calls = []

    def fake(spec, osdi, out, *, period, every, carry_every, capture, corners, jobs):
        calls.append((tuple(corners), period, every, carry_every, capture, out))

        def walk(name):
            errors = ("read 8: late",) if name == "slow" and period < 500 else ()
            return rt.CarryPacing(
                period, every, carry_every, 10, 10, errors, (900.0,) * 10
            ).report()

        # The CLI must combine a carry miss with an independent weak-cell
        # failure, even when the latter belongs to a different wire group.
        groups = [
            {
                "wire_corner": WIRE_CORNER,
                "carry": {c: walk(c) for c in corners},
                "cases": [],
            }
        ]
        if WIRE_CORNER != "maximum":
            groups.append(
                {"wire_corner": "maximum", "carry": {"fast": walk("fast")}, "cases": []}
            )
        errors = ["late data"] if period < 1000 else []
        groups[-1]["cases"].append(
            {"corner": "fast", "sigma": 6, "passed": not errors, "errors": errors}
        )
        return {"groups": groups, "passed": not errors}

    monkeypatch.setattr(st, "check_self_timed", fake)
    monkeypatch.setattr(rt, "default_osdi", lambda build: Path("x.osdi"))
    report = tmp_path / "carry.json"
    args = [
        *_SEQ_CLI, "--check-carry-pacing", str(report), "--read-interval-cycles", "2",
        "--carry-spacing-cycles", "4", "--corners", "slow", "fast",
    ]  # fmt: skip
    main([*args, "--clock-period-ps", "2000"])
    written = json.loads(report.read_text())
    assert written["clock_period_ps"] == 2000.0 and written["carry_period"] == 8
    assert (written["read_interval_cycles"], written["carry_spacing_cycles"]) == (2, 4)
    assert written["macro"] == replace(_seq(), edge_pins=True).macro_name
    assert all(c["passed"] for c in written["corners"].values())
    assert written["corners"]["slow"]["late_after_carry_ps"] == 0.0
    assert calls == [(("slow", "fast"), 2000.0, 2, 4, 2, report.with_suffix(".work"))]
    assert "✓" in capsys.readouterr().out

    fast = "fast" if WIRE_CORNER == "maximum" else "fast_maximum"
    with pytest.raises(SystemExit):
        main([*args, "--clock-period-ps", "800", "--capture-cycles", "1"])
    written = json.loads(report.read_text())
    assert calls[-1][4] == 1
    assert not written["passed"] and written["corners"]["slow"]["passed"]
    assert not written["corners"][fast]["passed"]
    assert written["corners"][fast]["errors"] == ["6 sigma: late data"]
    assert written["corners"][fast]["wire_corner"] == "maximum"

    with pytest.raises(SystemExit, match="corners failed: slow"):
        main([*args, "--clock-period-ps", "400"])
    assert json.loads(report.read_text())["corners"]["slow"]["passed"] is False
    with pytest.raises(SystemExit) as missing:
        main(args)
    assert missing.value.code == 2
    assert "needs --clock-period-ps" in capsys.readouterr().err


def test_a_measured_limit_keeps_the_interval_of_a_read_that_does_not_carry():
    """`characterize` keeps the period before its carry walk; a report from
    before it did leaves every read on the carry's interval."""
    from chipforge_asap7.devices.rom_views import MEASURED_MARGIN

    seq = _seq()
    walked = replace(_measured(1100.0), min_period=3000.0, normal_min_period=1000.0)
    t = liberty_timing(seq, "slow", measured=walked)
    assert t.source == "spice" and t.carry_period == 8
    assert t.read_interval == pytest.approx(MEASURED_MARGIN * 3000.0)
    # The paced reads' interval is the longer of the two that do not carry.
    assert t.normal_read_interval == pytest.approx(MEASURED_MARGIN * 1100.0)
    assert t.period_for(2, carry_spacing_cycles=4) == pytest.approx(
        MEASURED_MARGIN * 3000.0 / 4
    )
    assert t.period_for(2, carry_spacing_cycles=8) == pytest.approx(
        MEASURED_MARGIN * 1100.0 / 2
    )
    quick = liberty_timing(seq, "slow", measured=replace(walked, read_interval=900.0))
    assert quick.normal_read_interval == pytest.approx(MEASURED_MARGIN * 1000.0)
    text = rom_macro_liberty(seq, "m", "slow", 10.0, measured=walked)
    assert f"    rom_normal_read_interval : {t.normal_read_interval:.2f};\n" in text
    old = liberty_timing(seq, "slow", measured=replace(walked, normal_min_period=None))
    assert old.normal_read_interval is None
    assert old.period_for(2, carry_spacing_cycles=4) == old.period_for(2)
    plain = liberty_timing(_spec(ce_paced=True), "slow", measured=walked)
    assert plain.normal_read_interval is None


def test_a_paced_sequential_limit_covers_the_time_the_carry_takes():
    """The carry walk passes on a period shorter than the carry, with the next
    read held back; a paced reader's gap after a carry read has to cover it."""
    from chipforge_asap7.devices.rom_views import MEASURED_MARGIN

    seq = _seq()
    walked = replace(
        _measured(1100.0), min_period=2200.0, normal_min_period=1000.0,
        carry_time=2900.0,
    )  # fmt: skip
    t = liberty_timing(seq, "slow", measured=walked)
    assert t.read_interval == pytest.approx(MEASURED_MARGIN * 2900.0)
    assert t.normal_read_interval == pytest.approx(MEASURED_MARGIN * 1100.0)
    covered = replace(walked, carry_time=2000.0)
    assert liberty_timing(seq, "slow", measured=covered).read_interval == (
        pytest.approx(MEASURED_MARGIN * 2200.0)
    )
    # A reader at every edge takes each word at the next one, as the walk did.
    unpaced = liberty_timing(_spec(sequential=True), "slow", measured=walked)
    assert unpaced.min_period == pytest.approx(MEASURED_MARGIN * 2200.0)


def test_wide_burst_sizes_recompute_for_a_new_bank_split():
    burst = _wide(592, 2, ce_paced=True)
    assert (burst.driver_fingers, burst.control_fingers, burst.done_delay) == (2, 8, 35)
    one = replace(burst, banks=1)
    assert (one.driver_fingers, one.control_fingers) == (4, 4)
    assert replace(one, banks=2) == burst
    fixed = replace(one, driver_fingers=4, control_fingers=4)
    manual = replace(fixed, banks=2)
    assert (manual.driver_fingers, manual.control_fingers) == (4, 4)
