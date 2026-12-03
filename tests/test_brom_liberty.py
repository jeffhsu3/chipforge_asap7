"""The BROM pilot Liberty view: emitter structure and OpenSTA parsing.

These tests exercise the emitter with synthetic measurements only; the
ngspice-dependent measurements live in ``liberty_characterization`` and are
run by the ``asap7-brom-liberty`` sweep, not by the suite. The OpenSTA test
skips when ``sta`` is unavailable (``ASAP7_REQUIRE_TOOLS=1`` fails it).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from chipforge_asap7.brom import BromSpec
from chipforge_asap7.brom import liberty_characterization as lc
from chipforge_asap7.brom.liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    ClkToQTable,
    CornerCharacterization,
    LibertyCorner,
    _missing,
    macro_liberty,
)
from chipforge_asap7.brom.liberty_characterization import (
    _characterization_from_report,
)


def _spec() -> BromSpec:
    return BromSpec(
        depth=4, bits=2, ways=1, fins=2, vt="rvt", registered_output=True
    )


def _characterization(**overrides) -> CornerCharacterization:
    cells = {
        (slew, load): {"rise": 60.0 + 5.0 * i + 20.0 * j, "fall": 55.0 + 5.0 * i + 20.0 * j}
        for i, slew in enumerate(INDEX_SLEWS_PS)
        for j, load in enumerate(INDEX_LOADS_FF)
    }
    kwargs = {
        "clk_to_q": ClkToQTable(cells),
        "setup_ps": 20.0,
        "hold_ps": 10.0,
        "mpw_high_ps": 320.0,
        "mpw_low_ps": 160.0,
        "leakage_nw": 9.07,
        "input_caps_ff": {"CLK": 0.42, "A[0]": 0.08, "A[1]": 0.08, "RESETN": 0.5},
        "constraint_qualified": False,
    }
    kwargs.update(overrides)
    return CornerCharacterization(**kwargs)


def _corner() -> LibertyCorner:
    return LibertyCorner("TT", 1.0, 0.7, 25.0, "7nm_TT_160803.pm")


def _render(characterization: CornerCharacterization) -> str:
    return macro_liberty(
        cell_name="brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1",
        area_um2=178.356,
        spec=_spec(),
        corner=_corner(),
        characterization=characterization,
        fingerprints={"circuit_sha256": "deadbeef", "physical_sha256": "cafebabe"},
        timestamp="2026-11-07 12:00:00",
        velocity={},
    )


def test_emitted_library_carries_arcs_and_honesty_markers():
    text = _render(_characterization())
    assert "NOT A SIGNOFF LIBRARY" in text
    assert "input_threshold_pct_rise : 50;" in text
    assert "input_threshold_pct_fall : 50;" in text
    assert "output_threshold_pct_rise : 50;" in text
    assert "output_threshold_pct_fall : 50;" in text
    assert "slew_lower_threshold_pct_rise : 20;" in text
    assert "slew_upper_threshold_pct_rise : 80;" in text
    assert "dont_touch : true;" in text
    assert "dont_use : true;" in text
    assert "interface_timing : true;" in text
    assert "bus (A)" in text and "bus (Q)" in text
    assert "timing_type : rising_edge" in text
    assert "rise_transition (clkq_template_3x3)" in text
    assert "fall_transition (clkq_template_3x3)" in text
    assert "timing_type : setup_falling" in text
    assert "timing_type : hold_falling" in text
    assert "timing_type : min_pulse_width" in text
    assert "min_pulse_width_low : 160;" in text
    assert "min_pulse_width_high : 320;" in text
    assert "min_period : 480;" in text
    assert "internal_power ()" in text
    assert "cell (brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1)" in text
    assert "pg_pin (VDD)" in text and "pg_pin (VSS)" in text
    assert "cell_leakage_power : 9.07" in text
    # The table carries the synthetic measurements, indexed as declared.
    assert 'index_1 ("2, 5, 10");' in text
    assert '"60, 80, 100",' in text  # first rise row, 0 fF load column included
    assert '"70, 90, 110"' in text  # last rise row, no trailing comma (Liberty)


def test_emitted_library_refuses_incomplete_characterization():
    cells = {
        (s, l): {"rise": 1.0, "fall": 1.0}
        for s in INDEX_SLEWS_PS
        for l in INDEX_LOADS_FF
    }
    broken = _characterization(
        clk_to_q=ClkToQTable(
            {k: v for k, v in cells.items() if k != (INDEX_SLEWS_PS[0], INDEX_LOADS_FF[0])}
        )
    )
    with pytest.raises(ValueError, match="clk_to_q 2ps/0fF rise"):
        _render(broken)
    assert _missing(_characterization(clk_to_q=ClkToQTable({}))) != []


def test_setup_and_hold_bounds_render_flat():
    text = _render(_characterization(setup_ps=33.0, hold_ps=12.5))
    assert '"33, 33, 33"' in text
    assert '"12.5, 12.5, 12.5"' in text


def test_default_schedule_structure():
    spec = _spec()
    conditions = lc.TimingConditions(
        vdd=0.7, temperature_c=25, output_load_ff=1.0, slew_ps=5.0
    )
    initial, stim, stop_ps, seq = lc.schedule_default(spec, conditions)
    assert initial == {"CLK": 1, "RESETN": 0, "A[0]": 0, "A[1]": 0}
    assert seq == [0, 1, 2, 3, 0]
    assert stop_ps == 5200.0
    clk = stim["CLK"]
    assert clk[:2] == [(200, 0), (750, 1)]
    # Cancel is 60 ps after the final falling edge.
    assert stim["RESETN"][-1] == ((4 * 1000 + 200) + 60, 0)


def test_setup_hold_schedule_moves_a_single_bit_at_the_edge():
    spec = _spec()
    conditions = lc.TimingConditions(
        vdd=0.7, temperature_c=25, output_load_ff=1.0, slew_ps=5.0
    )
    _initial, stim, _stop_ps, seq = lc.schedule_setup_hold(
        spec, conditions, test_case="rise_b1", offset_ps=-10
    )
    assert seq == [0, 0, 2, 2, 2]
    # The test cycle is the third cycle; A[1] moves at 2000 + 200 - 10 ps.
    transitions = [t for t, v in stim["A[1]"] if t == 2200 - 10]
    assert transitions == [2190]
    # Exactly one A[1] transition at the offset instant, and none elsewhere in
    # that cycle's second half.
    assert [t for t, v in stim["A[1]"] if 2190 - 1 <= t <= 2190 + 1] == [2190]


def test_pulse_width_schedule_spaces_falling_edges_by_phase_sum():
    spec = _spec()
    conditions = lc.TimingConditions(
        vdd=0.7, temperature_c=25, output_load_ff=1.0, slew_ps=5.0
    )
    _initial, stim, _stop_ps, _seq = lc.schedule_pulse_width(
        spec, conditions, kind="low", width_ps=100
    )
    falls = [t for t, v in stim["CLK"] if v == 0]
    rises = [t for t, v in stim["CLK"] if v == 1]
    assert len(falls) == len(rises) == 5
    # spacing = low + high = 100 + 450 = 550 ps between successive falling edges
    assert [falls[i + 1] - falls[i] for i in range(4)] == [550.0] * 4
    assert all(rises[i] - falls[i] == 100.0 for i in range(5))


def test_characterization_from_report_roundtrip_and_zero_setup():
    report = {
        "clk_to_q": {
            f"{slew:g}:{load:g}": {"worst_ps": {"rise": 60.0, "fall": 55.0}}
            for slew in INDEX_SLEWS_PS
            for load in INDEX_LOADS_FF
        },
        "setup_ps_bound": None,
        "hold_ps_bound": 80.0,
        "mpw_high_ps_bound": 320.0,
        "mpw_low_ps_bound": 160.0,
        "leakage_nw": 9.07,
        "input_caps_ff": {"CLK": 0.68},
    }
    # No failing sample and no poisoning: setup reported as 0, not missing.
    characterization = _characterization_from_report(report)
    assert characterization.setup_ps == 0.0
    assert characterization.hold_ps == 80.0
    assert _missing(characterization) == []
    # A poisoned report keeps setup inconclusive: the emitter must refuse it.
    poisoned = dict(report, inconclusive=True)
    assert _characterization_from_report(poisoned).setup_ps is None
    assert _missing(_characterization_from_report(poisoned)) != []


def test_offset_bound_returns_smallest_passing_suffix_past_all_failures():
    # Setup: -20 fails on rise_b0 (so 20 ps is a failing sample); 40 ps is the
    # smallest tested setup margin where every case passes and stays passing.
    setup_results = {
        "rise_b0": {-80: True, -40: True, -20: False, -10: False, 0: False},
        "fall_b0": {-80: True, -40: True, -20: True, -10: False, 0: False},
    }
    assert lc._offset_bound(setup_results, "setup") == 40.0

    # Hold: on the positive side of schedule_setup_hold, True means the latch
    # was still transparent (hold violated) and False means the latch closed
    # (old word held). rise_b0 closes by +40, fall_b0 by +80 -> worst case 80.
    hold_results = {
        "rise_b0": {0: True, 10: True, 20: True, 40: False, 80: False},
        "fall_b0": {0: True, 10: True, 20: True, 40: True, 80: False},
    }
    assert lc._offset_bound(hold_results, "hold") == 80.0
    assert lc._offset_bound({"rise_b0": hold_results["rise_b0"]}, "hold") == 40.0


def test_offset_bound_boundary_zero_all_pass_all_fail_and_nonmonotonic():
    # Boundary offset 0 failing on setup must step past 0 to 10 ps, never 0.0.
    zero_fail_setup = {
        "rise_b0": {-80: True, -40: True, -20: True, -10: True, 0: False},
        "fall_b0": {-80: True, -40: True, -20: True, -10: True, 0: True},
    }
    assert lc._offset_bound(zero_fail_setup, "setup") == 10.0

    # Boundary offset 0 still open on hold must step past 0 to 10 ps; if
    # already closed at 0 (positive-setup latch), hold bound is 0.0.
    assert lc._offset_bound(
        {"rise_b0": {0: True, 10: False, 20: False}}, "hold"
    ) == 10.0
    assert lc._offset_bound(
        {"rise_b0": {0: False, 10: False, 20: False}}, "hold"
    ) == 0.0

    # All-pass setup: 0.0 when 0 is tested, or smallest tested margin otherwise.
    assert lc._offset_bound(
        {"rise_b0": {-40: True, -20: True, -10: True, 0: True}}, "setup"
    ) == 0.0
    assert lc._offset_bound(
        {"rise_b0": {-40: True, -20: True, -10: True}}, "setup"
    ) == 10.0

    # All-fail / unbracketed sweeps must return None (never the failing edge).
    assert lc._offset_bound(
        {"rise_b0": {-80: False, -40: False, -20: False, -10: False, 0: False}},
        "setup",
    ) is None
    assert lc._offset_bound(
        {"rise_b0": {-80: False, -40: True, -20: True, -10: True, 0: True}},
        "setup",
    ) is None
    assert lc._offset_bound(
        {
            "rise_b0": {0: True, 10: True, 40: True, 80: False},
            "fall_b0": {0: True, 10: True, 40: True, 80: True},
        },
        "hold",
    ) is None

    # Non-monotonic sweeps (a smaller margin passes while a larger margin
    # fails) must be rejected as inconclusive even if another case masks it.
    assert lc._offset_bound(
        {
            "rise_b0": {-80: True, -40: True, -20: False, -10: True, 0: False},
            "fall_b0": {-80: True, -40: True, -20: False, -10: False, 0: False},
        },
        "setup",
    ) is None
    assert lc._offset_bound(
        {"rise_b0": {0: True, 10: False, 20: True, 40: False}}, "hold"
    ) is None

    # Empty / missing-side / invalid kind.
    assert lc._offset_bound({}, "setup") is None
    assert lc._offset_bound({"rise_b0": {10: False}}, "setup") is None
    assert lc._offset_bound({"rise_b0": {-10: True}}, "hold") is None
    with pytest.raises(ValueError, match="unknown offset-bound kind"):
        lc._offset_bound({"rise_b0": {0: True}}, "bogus")


def test_measure_corner_setup_bounds_never_fabricate_zero_on_failure(
    tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    card = tmp_path / "card.pm"
    card.write_text("* card\n")
    osdi = tmp_path / "bsimcmg.osdi"
    osdi.write_bytes(b"")

    monkeypatch.setattr(lc, "_prepare_models", lambda *args: card)
    monkeypatch.setattr(lc, "render_macro_bench", lambda *args, **kwargs: ("* deck\n", []))
    monkeypatch.setattr(lc, "measure_leakage", lambda *args, **kwargs: 9.0)
    monkeypatch.setattr(lc, "measure_pin_caps", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        lc,
        "_run_deck",
        lambda out_dir, name, *args, **kwargs: (np.array([0.0]), {"case": name}, "sha", False),
    )

    def run_with_failures(failing_offsets):
        def fake_check(_time, traces, *_args):
            name = traces["case"]
            offset = int(name.rsplit("_o", 1)[1])
            return ["fail"] if offset in failing_offsets else []

        monkeypatch.setattr(lc, "check_captures", fake_check)
        return lc.measure_corner(
            _spec(),
            [0, 1, 2, 3],
            _corner(),
            model_card=card,
            osdi=osdi,
            out=tmp_path / f"out_{len(failing_offsets)}_{sorted(failing_offsets)}",
            timeout_s=1,
            slews=(),
            loads=(),
            offsets=(-40, -20, -10, 0, 10, 40),
            widths=(),
        )

    # All-failing setup must stay None and set inconclusive (surviving round-trip).
    ch, rep = run_with_failures({-40, -20, -10, 0, 10, 40})
    assert ch.setup_ps is None
    assert rep["setup_ps_bound"] is None
    assert rep["inconclusive"] is True
    assert _characterization_from_report(rep).setup_ps is None

    # Failing at offset 0 only must report 10.0 ps (not 0.0).
    ch, rep = run_with_failures({0, 10, 40})
    assert ch.setup_ps == 10.0
    assert ch.hold_ps == 0.0
    assert not rep.get("inconclusive")

    # All setup offsets passing reports 0.0 with explicit basis.
    ch, rep = run_with_failures({40})
    assert ch.setup_ps == 0.0
    assert ch.hold_ps == 40.0
    assert rep["setup_ps_bound_basis"] == "no failing sample in [-40, 0] ps"


def test_pin_cap_never_reads_the_previous_pins_probe(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(lc, "_prepare_models", lambda *args: tmp_path / "models.pm")
    monkeypatch.setattr(lc, "render_cap_probe", lambda *args, **kwargs: "* deck\n")

    def ngspice(command, *, cwd, **kwargs):
        # CLK writes valid data; RESETN writes an empty file; A[0] writes
        # malformed data; A[1] exits clean writing nothing at all.
        probe = Path(cwd) / "cap_probe.dat"
        if command[-1] == "cap_CLK.sp":
            time = np.linspace(0, 1.4e-9, 141)
            current = np.where(time > 95e-12, 1e-6, 0.0)
            np.savetxt(
                probe,
                np.column_stack([time, time, current]),
                header="time v i",
                comments="",
            )
        elif command[-1] == "cap_RESETN.sp":
            probe.write_text("")
        elif command[-1] == "cap_A_0.sp":
            probe.write_text("time v i\nnot_a_number\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(lc.subprocess, "run", ngspice)
    caps = lc.measure_pin_caps(
        _spec(),
        corner=_corner(),
        model_card=tmp_path / "card.pm",
        osdi=tmp_path / "bsimcmg.osdi",
        timeout_s=1,
        out_dir=tmp_path / "caps",
    )
    # 1 uA over the 1 ns ramp at 0.7 V.
    assert caps["CLK"] == pytest.approx(1 / 0.7, rel=0.05)
    assert caps["RESETN"] is None
    assert caps["A[0]"] is None and caps["A[1]"] is None


def test_schedule_and_render_failures_are_recorded_as_case_errors(
    tmp_path, monkeypatch
):
    pytest.importorskip("numpy")
    card = tmp_path / "card.pm"
    card.write_text("* card\n")
    osdi = tmp_path / "bsimcmg.osdi"
    osdi.write_bytes(b"")

    def no_schedule(*args, **kwargs):
        raise ValueError("no schedule")

    monkeypatch.setattr(lc, "_prepare_models", lambda *args: card)
    monkeypatch.setattr(lc, "schedule_default", no_schedule)
    monkeypatch.setattr(lc, "measure_leakage", lambda *args, **kwargs: 9.0)
    monkeypatch.setattr(lc, "measure_pin_caps", lambda *args, **kwargs: {})
    _, report = lc.measure_corner(
        _spec(),
        [0, 1, 2, 3],
        _corner(),
        model_card=card,
        osdi=osdi,
        out=tmp_path / "out_sched",
        timeout_s=1,
        clkq_only=True,
    )
    assert len(report["cases"]) == len(INDEX_SLEWS_PS) * len(INDEX_LOADS_FF)
    assert all(case["error"] == "no schedule" for case in report["cases"])
    assert report["inconclusive"]

    # A render_macro_bench failure must also record the error cleanly without
    # attempting a timestep-too-small retry even if a stale log exists.
    out_render = tmp_path / "out_render"
    stale_log = out_render / "clkq_s2_l0" / "clkq_s2_l0.log"
    stale_log.parent.mkdir(parents=True)
    stale_log.write_text("Timestep too small\n")

    monkeypatch.setattr(lc, "schedule_default", lc.schedule_default)
    monkeypatch.undo()
    monkeypatch.setattr(lc, "_prepare_models", lambda *args: card)
    monkeypatch.setattr(lc, "measure_leakage", lambda *args, **kwargs: 9.0)
    monkeypatch.setattr(lc, "measure_pin_caps", lambda *args, **kwargs: {})

    def bad_render(*args, **kwargs):
        raise RuntimeError("render boom")

    monkeypatch.setattr(lc, "render_macro_bench", bad_render)
    _, report_render = lc.measure_corner(
        _spec(),
        [0, 1, 2, 3],
        _corner(),
        model_card=card,
        osdi=osdi,
        out=out_render,
        timeout_s=1,
        slews=(2.0,),
        loads=(0.0,),
        clkq_only=True,
    )
    assert report_render["cases"] == [{"case": "clkq_s2_l0", "error": "render boom"}]
    assert report_render["inconclusive"]


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def test_opensta_parses_emitted_library(tmp_path, external_tool):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")
    cell = "brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1"
    lib = tmp_path / "pilot.lib"
    lib.write_text(_render(_characterization()))
    top_v = tmp_path / "top.v"
    top_v.write_text(
        "module top(input clk, input rn, input [1:0] a, output [1:0] q);\n"
        f"  {cell} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    script = tmp_path / "check.tcl"
    script.write_text(
        f"read_liberty {lib}\n"
        f"read_verilog {top_v}\n"
        "link_design top\n"
        "create_clock -name c -period 2000 [get_ports clk]\n"
        "set_input_delay 20 -clock c -clock_fall [get_ports a]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_check_types -min_pulse_width -verbose\n"
        "report_check_types -min_period -verbose\n"
        "set_power_activity -input -activity 0.5\n"
        "report_power\n"
        "puts LIB_LOADED\n"
    )
    result = subprocess.run(
        [str(sta), "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    out = result.stdout + result.stderr
    assert result.returncode == 0, out
    assert "LIB_LOADED" in out, out
    assert "Warning" not in out and "Error" not in out, out
    assert "Endpoint: q[0]" in out
    assert "Startpoint: a[0]" in out
    assert "required pulse width" in out
    assert "min period" in out
    macro_line = next(line for line in out.splitlines() if line.startswith("Macro"))
    parts = macro_line.split()
    assert float(parts[1]) > 0 and float(parts[3]) > 0


def test_pilot_liberty_passes_chipforge_check_rom_liberty():
    rom_contract = pytest.importorskip("chipforge.memory.rom_contract")
    rom_interface = pytest.importorskip("chipforge.memory.rom_interface")

    iface = rom_interface.ROMMacroInterface(
        read="two_phase",
        addr_hold_edge="fall",
        reset=True,
        in_macro_mux=True,
        rows_per_bank=4,
    )
    text = _render(_characterization())
    assert (
        rom_contract.check_rom_liberty(iface, text, clock="CLK", addr="A", data="Q")
        == []
    )


def test_setup_hold_cases_cover_all_address_bits_including_mux_and_dual_bank():
    # Pilot 4x2 (2 bits) matches legacy TEST_CASES identically.
    assert lc.setup_hold_cases(_spec()) == lc.TEST_CASES

    # 128x16 m8 b2 has 7 address bits: A[0..2] column mux, A[3..4] CGEN offset,
    # A[5] local block, A[6] dual-bank select MSB.
    spec = BromSpec(
        depth=128, bits=16, ways=8, fins=2, vt="rvt", registered_output=True, banks=2
    )
    cases = lc.setup_hold_cases(spec)
    assert len(cases) == 2 * spec.address_bits == 14
    for bit in range(spec.address_bits):
        assert f"rise_b{bit}" in cases
        assert f"fall_b{bit}" in cases
        _, rseq = cases[f"rise_b{bit}"]
        _, fseq = cases[f"fall_b{bit}"]
        assert rseq[1] == 0 and rseq[2] == (1 << bit)
        assert fseq[1] == (1 << bit) and fseq[2] == 0

    cond = lc.TimingConditions(vdd=0.7, temperature_c=25, output_load_ff=1.0, slew_ps=5.0)
    _, stim, _, seq = lc.schedule_setup_hold(
        spec, cond, test_case="rise_b6", offset_ps=-15
    )
    assert seq == [0, 0, 64, 64, 64]
    assert [t for t, v in stim["A[6]"] if t == 2200 - 15 and v == 1] == [2185]


def test_render_macro_bench_supports_dual_bank_keeper_and_replica_share(tmp_path):
    from chipforge_asap7.brom import ReplicaSpec

    spec = BromSpec(
        depth=32,
        bits=4,
        ways=2,
        fins=2,
        vt="rvt",
        keeper_fins=1,
        keeper_stack=2,
        registered_output=True,
        banks=2,
    )
    words = [i % 16 for i in range(spec.depth)]
    cond = lc.TimingConditions(
        vdd=0.7, temperature_c=25, output_load_ff=1.0, bitline_load_ff=0.5, slew_ps=5.0
    )
    initial, stim, stop_ps, _ = lc.schedule_default(spec, cond, reads=[0, 31, 0])
    deck, signals = lc.render_macro_bench(
        spec,
        words,
        cond,
        str(tmp_path / "models.pm"),
        tmp_path / "BSIMCMG107.osdi",
        stim=stim,
        initial=initial,
        stop_ps=stop_ps,
        klu=True,
        replica=ReplicaSpec(share=2),
    )
    assert "BL_BOT<0>" in signals and "BL_TOP<0>" in signals
    assert "BL<0>" not in signals
    assert "CBLB0 " in deck and "CBLT0 " in deck
    assert "klu" in deck


def test_characterization_from_report_restores_energy_and_transitions():
    report = {
        "clk_to_q": {
            f"{slew:g}:{load:g}": {"worst_ps": {"rise": 80.0, "fall": 70.0}}
            for slew in INDEX_SLEWS_PS
            for load in INDEX_LOADS_FF
        },
        "q_transition": {
            f"{slew:g}:{load:g}": {"worst_ps": {"rise": 8.0, "fall": 6.5}}
            for slew in INDEX_SLEWS_PS
            for load in INDEX_LOADS_FF
        },
        "setup_ps_bound": 25.0,
        "hold_ps_bound": 30.0,
        "mpw_high_ps_bound": 280.0,
        "mpw_low_ps_bound": 260.0,
        "min_period_ps": 540.0,
        "leakage_nw": 42.5,
        "read_energy_pj": 0.18,
        "clk_energy_pj": 0.12,
        "q_toggle_energy_fj": 1.4,
        "input_caps_ff": {"CLK": 0.8, "RESETN": 0.3, "A[0]": 0.1, "A[1]": 0.1},
    }
    ch = _characterization_from_report(report)
    assert ch.q_transition is not None
    assert ch.q_transition.value(5.0, 1.0, "rise") == 8.0
    assert ch.min_period_ps == 540.0
    assert ch.read_energy_pj == 0.18
    assert ch.clk_energy_pj == 0.12
    assert ch.q_toggle_energy_fj == 1.4
    text = _render(ch)
    assert "Dynamic internal_power: measured." in text
    assert "Output transition tables: measured." in text


def test_asap7_rom_cli_registers_brom_subcommands(capsys):
    from chipforge_asap7 import cli

    rom_table = cli.GROUPS["rom"][1]
    assert isinstance(rom_table, dict)
    for sub in ("brom", "brom-timing", "brom-reduced-timing", "brom-liberty", "brom-search"):
        assert sub in rom_table
    # `asap7 rom brom-search` dispatches to brom.__main__ with --search.
    status = cli.main(["rom", "brom-search", "--depth", "64", "--word-bits", "16"])
    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "chipforge_asap7.brom_shape_search.v1"
    assert payload["selected"]
    assert payload["candidates"]

