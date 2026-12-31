"""The NOR ROM's read: the reduced netlist, the deck, and judging a simulation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
from chipforge_asap7.devices.rom_decoder import RomDecoderSpec
from chipforge_asap7.devices.rom_netlist import rom_macro_devices
from chipforge_asap7.devices.rom_timing import (
    CORNERS,
    LOADS_FF,
    OPERATING_POINT_FAILED,
    REPORT_FORMAT,
    CornerTiming,
    ReadPath,
    RomCorner,
    Stimulus,
    Waveforms,
    _chip_enable,
    _cycle_energies_pj,
    _droop,
    _edge,
    _ladders,
    _op_block_nw,
    carry_gaps,
    carry_walk,
    characterize_corner,
    check_carry_pacing,
    circuit_digest,
    find_read_interval,
    held_back,
    load_report,
    measure_energy,
    measure_idle_energy,
    measure_leakage,
    paced_read_errors,
    paced_stimulus,
    read_errors,
    read_path,
    read_sites,
    read_words,
    render_deck,
    rising_edges,
    sample_delays,
    search_limit,
    simulate,
    wire_estimates,
)
from chipforge_asap7.devices.rom_views import (
    MEASURED_MARGIN,
    estimate_timing,
    rom_macro_liberty,
)
from chipforge_asap7.devices.spice import find_default_model_card


def _find_osdi() -> Path:
    rel = Path("build/brom_timing/model/BSIMCMG107.osdi")
    if rel.is_file():
        return rel
    import subprocess

    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        candidate = Path(common).resolve().parent / rel
        if candidate.is_file():
            return candidate
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return rel


OSDI = _find_osdi()


def _macro(words: int = 16, bits: int = 6) -> RomDecoderSpec:
    return RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=True,
        edge_pins=True,
    )


def _measured(max_low: float | None = 18000.0) -> CornerTiming:
    return CornerTiming(
        clk_q_rise=(90.0, 100.0, 130.0),
        clk_q_fall=(80.0, 90.0, 120.0),
        q_rise_slew=(10.0, 20.0, 50.0),
        q_fall_slew=(9.0, 19.0, 49.0),
        setup=-40.0,
        hold=60.0,
        min_low=800.0,
        min_high=200.0,
        droop=1.5,
        max_low=max_low,
    )


def _spice() -> Path:
    if shutil.which("ngspice") is None or not OSDI.is_file():
        pytest.skip("needs ngspice and a compiled BSIM-CMG OSDI library")
    try:
        CORNERS["typical"].model_card()
    except FileNotFoundError:
        if find_default_model_card() is None:
            pytest.skip("needs the ASAP7 model cards: set ASAP7_MODEL_CARD")
    return OSDI.resolve()


# ── The circuit the race came from ────────────────────────────────────────────
def test_sample_column_drives_one_inverter_per_row():
    """Every latch on the column left SAMPLE too slow at 1024x148 to close the
    register before the sample latch opened, and Q changed before CLK rose."""
    spec = _macro(64, 16)
    lane = spec.sense_lane
    devices = rom_macro_devices(spec, ())
    leaves = [d for d in devices if d.name.startswith("MS_") and d.gate == "SAMPLE"]
    rows = [r for r in range(lane.rows) if lane.row_leaves(r)]
    assert {d.name for d in leaves} == {
        f"MS_{device}_R{r}" for r in rows for device in ("MPS", "MNS")
    }


def test_latches_clock_from_their_rows_buffers():
    spec = _macro(64, 16)
    by_name = {d.name: d for d in rom_macro_devices(spec, ())}
    row = spec.sense_lane.leaf_plan[0].row
    # The two latches conduct on opposite levels of the row's own clocks.
    assert by_name["MS_MNT_B0"].gate == f"S_SAMPLEL_R{row}"
    assert by_name["MS_MPT_B0"].gate == f"S_SAMPLEB_R{row}"
    assert by_name["MS_MRNT_B0"].gate == f"S_SAMPLEB_R{row}"
    assert by_name["MS_MRPT_B0"].gate == f"S_SAMPLEL_R{row}"
    assert by_name[f"MS_MNC_R{row}"].gate == f"S_SAMPLEB_R{row}"
    assert by_name[f"MS_MNC_R{row}"].drain == f"S_SAMPLEL_R{row}"


# ── The reduced netlist ───────────────────────────────────────────────────────
def test_reading_far_words_with_the_far_bit_cleared_in_one():
    spec = _macro()
    assert read_words(spec) == (0, 15)
    sites = read_sites(spec)
    assert (0, 0) in sites and (15, 0) not in sites
    assert len(sites) == 16 * 6 - 1


def test_reduction_keeps_the_read_and_every_removed_fin_on_a_kept_gate():
    spec = _macro(64, 16)
    sites = read_sites(spec)
    a, b = read_words(spec)
    path = read_path(spec, sites, (a, b), (0,))
    every = rom_macro_devices(spec, sites)
    assert len(path.devices) + path.removed == len(every)
    names = {d.name for d in path.devices}
    assert {"MS_MNT_B0", "MS_MRNT_B0"} <= names
    assert "MS_MNT_B1" not in names
    kept = {n for d in path.devices for n in (d.drain, d.gate, d.source)} - {
        "VDD",
        "VSS",
    }
    removed = [d for d in every if d.name not in names]
    assert {
        net: sum(x.fins for x in path.loads if x.net == net and x.kind == "gate")
        for net in kept
    } == {net: sum(d.fins for d in removed if d.gate == net) for net in kept}


def test_each_long_net_has_a_wire():
    spec = _macro(64, 16)
    wires = wire_estimates(spec)
    assert all(ohms > 0 and ff > 0 for ohms, ff in wires.values())
    assert any(pattern.startswith("S_SAMPLE[BL]") for pattern in wires)


def test_deck_names_each_device_once_and_drives_every_input():
    spec = _macro()
    path = read_path(spec, read_sites(spec), read_words(spec), (0,))
    stimulus = Stimulus(read_words(spec))
    deck, nodes = render_deck(
        spec, path, stimulus, CORNERS["typical"], Path("x.osdi"), ["Q[0]", "CLK"]
    )
    instances = [line.split()[0] for line in deck.splitlines() if line.startswith("N")]
    assert len(instances) == len(set(instances)) >= len(path.devices)
    for source in ("VCLK", "VRESETN", *(f"VA{i}" for i in range(spec.address_bits))):
        assert any(line.startswith(f"{source} ") for line in deck.splitlines())
    assert len(nodes) == 2
    # A zero load is no capacitor rather than a 0 F one.
    unloaded, _ = render_deck(
        spec, path, Stimulus(read_words(spec), load_ff=0.0), CORNERS["typical"],
        Path("x.osdi"), ["Q[0]"],
    )  # fmt: skip
    assert not any(line.startswith("CQ") for line in unloaded.splitlines())


def test_stimulus_address_can_arrive_after_the_clock_and_turn_after_hold():
    late = Stimulus((0, 1), setup=-30.0, hold=None, slew=4.0)
    assert late.first_fall == 2 * late.high + 100.0
    held = Stimulus((0, 1), setup=100.0, hold=40.0, tail=70.0)
    assert held.stop == held.fall(2) + held.high + 70.0


def test_a_flow_through_stimulus_holds_the_address_around_clk_rising():
    from chipforge_asap7.devices.rom_timing import _address

    s = Stimulus((0, 1), setup=30.0, hold=20.0, slew=4.0, edge=True)
    points = _address(s, 0)
    centre = s.rise(1) + s.slew / 2
    assert (centre - 30.0 - s.slew / 2, 1) in points  # read 1's address
    assert (centre + 20.0 - s.slew / 2, 0) in points  # then its complement
    assert not any(abs(t - s.fall(1)) < 30.0 for t, _ in points)


def test_deck_keeps_a_stop_time_of_any_length():
    """A rounded stop time made searched runs look unfinished, as false failures."""
    spec = _macro()
    path = read_path(spec, read_sites(spec), read_words(spec), (0,))
    stimulus = Stimulus(read_words(spec), low=343.5714285, high=400.0)
    deck, _ = render_deck(
        spec, path, stimulus, CORNERS["typical"], Path("x.osdi"), ["Q[0]"]
    )
    tran = next(line for line in deck.splitlines() if line.startswith("tran "))
    assert float(tran.split()[2].removesuffix("p")) == pytest.approx(
        stimulus.stop, abs=1e-3
    )


def test_deck_can_give_q_a_first_guess_for_the_operating_point():
    """Only with the retry asks for it: the guess must not touch a normal run."""
    spec = _macro()
    path = read_path(spec, read_sites(spec), read_words(spec), (0,))
    stimulus = Stimulus(read_words(spec))
    corner = CORNERS["fast"]
    plain, _ = render_deck(spec, path, stimulus, corner, Path("x.osdi"), ["Q[0]"])
    assert ".nodeset" not in plain
    guessed, _ = render_deck(
        spec, path, stimulus, corner, Path("x.osdi"), ["Q[0]"], q_nodeset=1.0
    )
    nodesets = [line for line in guessed.splitlines() if line.startswith(".nodeset")]
    assert nodesets and all(line.endswith(f"={corner.vdd:g}") for line in nodesets)
    assert OPERATING_POINT_FAILED.search(
        "Error: The operating point could not be simulated successfully."
    )


# ── Judging a read ────────────────────────────────────────────────────────────
def _waves(stimulus: Stimulus, values: list[tuple[float, float]]) -> Waveforms:
    time = np.array([t for t, _ in values])
    return Waveforms(time, {"Q[0]": np.array([v for _, v in values])}, 0.7)


def test_a_read_is_judged_when_the_next_clock_rises():
    s = Stimulus((0, 1, 0))
    right = [
        (0.0, 0.0),
        (s.rise(0) + 50, 0.0),
        (s.rise(0) + 90, 0.7),
        (s.rise(1) + 50, 0.7),
        (s.rise(1) + 90, 0.0),
        (s.rise(2) + 50, 0.0),
        (s.rise(2) + 90, 0.7),
        (s.stop, 0.7),
    ]
    assert read_errors(_waves(s, right), s, (1, 0, 1)) == []


def test_q_changing_before_the_clock_rises_is_an_error():
    """The race this module found: Q takes read 1's word while CLK is still low."""
    s = Stimulus((0, 1, 0))
    early = [
        (0.0, 0.0),
        (s.rise(0) + 50, 0.0),
        (s.rise(0) + 90, 0.7),
        (s.rise(1) - 100, 0.7),
        (s.rise(1) - 50, 0.0),
        (s.rise(2) + 50, 0.0),
        (s.rise(2) + 90, 0.7),
        (s.stop, 0.7),
    ]
    errors = read_errors(_waves(s, early), s, (1, 0, 1))
    assert len(errors) == 1 and errors[0].startswith("read 0:")


def test_q_keeping_the_old_word_is_an_error():
    s = Stimulus((0, 1))
    stuck = [(0.0, 0.7), (s.stop, 0.7)]
    assert [e[:6] for e in read_errors(_waves(s, stuck), s, (1, 0))] == ["read 1"]


def test_a_paced_stimulus_enables_one_edge_in_every_few():
    s = paced_stimulus((5, 9), (9, 5), 3, 300.0)
    assert s.reads == (5, 9, 9, 9, 5, 5)
    assert s.ce_reads == (1, 0, 0, 1, 0, 0)
    assert (s.low, s.high, s.setup, s.edge) == (150.0, 150.0, 150.0, True)
    assert paced_stimulus((5,), (9,), 1, 1000.0).setup == 200.0
    with pytest.raises(ValueError, match="every must be at least 1"):
        paced_stimulus((5,), (9,), 0, 300.0)


def test_a_paced_read_is_judged_at_the_next_reads_edge():
    """Late for the edge after its own is fine; late for the next read's isn't."""
    s = paced_stimulus((0, 1), (1, 0), 3, 300.0)
    right = [
        (0.0, 0.0),
        (s.rise(2) - 50, 0.0),
        (s.rise(2), 0.7),  # read 0's word, two edges after its own
        (s.rise(4), 0.7),
        (s.rise(4) + 40, 0.0),
        (s.stop, 0.0),
    ]
    assert paced_read_errors(_waves(s, right), s, (1, 0), 3) == []
    late = [(0.0, 0.0), (s.rise(3) + 40, 0.0), (s.rise(3) + 80, 0.7), (s.stop, 0.7)]
    errors = paced_read_errors(_waves(s, late), s, (1, 0), 3)
    assert [e[:6] for e in errors] == ["read 0", "read 1"]


def test_rising_edges_counts_each_pulse_once():
    w = Waveforms(
        np.array([0.0, 1, 2, 3, 4, 5, 6]),
        {"SAMPLE": np.array([0.0, 0.7, 0.7, 0.0, 0.3, 0.7, 0.0])},
        0.7,
    )
    assert rising_edges(w, "SAMPLE") == 2


# ── Pacing around a sequential macro's coarse carry ──────────────────────────
def _sequential(words: int = 64, mux: int = 1, **kw) -> RomDecoderSpec:
    return RomDecoderSpec(
        RomArraySpec(words, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=mux,
        sequential=True,
        edge_pins=True,
        **kw,
    )


def test_a_paced_stimulus_takes_a_gap_for_each_read():
    s = paced_stimulus((5, 6, 7), (1, 2, 3), 2, 300.0, gaps=(2, 4, 1))
    assert s.reads == (5, 1, 6, 2, 2, 2, 7)
    assert s.ce_reads == (1, 0, 1, 0, 0, 0, 1)
    assert paced_stimulus((5, 6), (1, 2), 2, 300.0, gaps=(2, 2)) == paced_stimulus(
        (5, 6), (1, 2), 2, 300.0
    )
    with pytest.raises(ValueError, match="gaps must be 2 edge counts"):
        paced_stimulus((5, 6), (1, 2), 2, 300.0, gaps=(2, 4, 2))
    with pytest.raises(ValueError, match="gaps must be 2 edge counts"):
        paced_stimulus((5, 6), (1, 2), 2, 300.0, gaps=(2, 0))


def test_the_read_that_carries_is_the_last_of_each_coarse_group():
    """Word interleave * mux - 1, counted from reset, and each that many on."""
    assert carry_gaps(_sequential(), 18, 2, 4) == (2,) * 7 + (4,) + (2,) * 7 + (4, 2, 2)
    muxed = carry_gaps(_sequential(128, mux=4), 34, 2, 4)
    assert [k for k, gap in enumerate(muxed) if gap == 4] == [31]
    assert carry_gaps(_sequential(), 10, 2, 2) == (2,) * 10
    with pytest.raises(ValueError, match="carry_every must be at least every"):
        carry_gaps(_sequential(), 10, 2, 1)
    with pytest.raises(ValueError, match="only a sequential macro"):
        carry_gaps(_macro(), 10, 2, 4)


def test_a_carry_walk_ends_on_words_the_first_group_reads_the_other_way():
    """And each of its last three reads differs from the one before, so a
    read the carry held back shows as the word before it."""
    expected, path = carry_walk(_sequential())
    assert expected == (1, 0, 1, 0, 1, 0, 0, 1, 0, 1)
    assert expected[-2:] != expected[:2]
    assert all(a != b for a, b in zip(expected[-4:], expected[-3:], strict=False))
    assert isinstance(path, ReadPath)
    assert len(carry_walk(_sequential(128, mux=4))[0]) == 34
    with pytest.raises(ValueError, match="only a sequential macro"):
        carry_walk(_macro())


def test_a_long_gap_is_judged_at_the_capture_edge_too():
    """Read 0 has four edges to the next read; its reader takes it after two."""
    s = paced_stimulus((0, 1), (0, 1), 2, 300.0, gaps=(4, 2))
    in_time = [
        (0.0, 0.0),
        (s.rise(2) - 50, 0.0),
        (s.rise(2), 0.7),
        (s.rise(4), 0.7),
        (s.rise(4) + 40, 0.0),
        (s.stop, 0.0),
    ]
    late = [
        (0.0, 0.0),
        (s.rise(3), 0.0),
        (s.rise(3) + 40, 0.7),
        (s.rise(4), 0.7),
        (s.rise(4) + 40, 0.0),
        (s.stop, 0.0),
    ]

    def judge(values, **kw):
        return paced_read_errors(_waves(s, values), s, (1, 0), 2, gaps=(4, 2), **kw)

    assert judge(in_time, capture=2) == []
    assert judge(late) == []  # there by the next read's edge
    assert [e[:6] for e in judge(late, capture=2)] == ["read 0"]


def test_a_held_read_samples_later_than_the_reads_before_the_carry():
    """Each read's SAMPLE is timed from its own edge; the carry kept the read
    after it for what that read's is over the median of those before."""
    time = np.arange(0.0, 4001.0, 1.0)
    sample = np.zeros_like(time)
    for rise in (100.0, 1105.0, 2100.0, 3460.0):  # reads at 0, 1000, 2000, 3000
        sample[(time >= rise) & (time < rise + 30)] = 0.7
    w = Waveforms(time, {"SAMPLE": sample}, 0.7)
    # Read 3 sampled after read 4's edge: read 4's window holds that pulse.
    delays = sample_delays(w, [0.0, 1000.0, 2000.0, 3000.0, 3400.0, 4000.0])
    assert delays[3] is None
    assert [delays[k] for k in (0, 1, 2, 4)] == pytest.approx(
        [99.5, 104.5, 99.5, 59.5], abs=1.0
    )
    assert held_back((100.0, 104.0, 100.0, 460.0, 100.0)) == pytest.approx(360.0)
    assert held_back((100.0, 104.0, 100.0, 96.0, 100.0)) == pytest.approx(-4.0)
    assert held_back((100.0, 100.0, None, 100.0)) is None
    assert held_back((None, None, 400.0, 100.0)) is None
    assert held_back(()) is None


def _carry_run(monkeypatch, spec: RomDecoderSpec, *, q, samples, ready_fall_ps=None):
    """`check_carry_pacing` over a transient that puts `q(stimulus)` on Q[0]
    and pulses SAMPLE `samples(stimulus)` times."""
    import chipforge_asap7.devices.rom_timing as rt

    seen = {}

    def fake(spec, path, stimulus, corner, osdi, watch, out, **kw):
        seen.update(stimulus=stimulus, watch=tuple(watch), kw=kw)
        time = np.arange(0.0, stimulus.stop + 1.0, 1.0)
        traces = {"Q[0]": q(stimulus, time), "SAMPLE": samples(stimulus, time)}
        if ready_fall_ps is not None:
            ready = np.zeros_like(time)
            for k, enabled in enumerate(stimulus.ce_reads):
                if enabled:
                    start = stimulus.rise(k)
                    ready[(time >= start + 40) & (time < start + ready_fall_ps)] = 0.7
            traces[rt.qualified_ready_node(spec)] = ready
        return Waveforms(time, traces, 0.7)

    monkeypatch.setattr(rt, "simulate", fake)
    result = check_carry_pacing(
        spec, CORNERS["slow"], Path("x.osdi"), Path("unused"),
        period=400.0, every=2, carry_every=4,
    )  # fmt: skip
    return result, seen


def _walked(late_ps: float = 100.0, spurious: bool = False, held_ps: float = 0.0):
    """Q[0] and SAMPLE of a carry walk whose words land `late_ps` after their
    read's edge; with `spurious`, an edge with CE low starts a read too.  The
    read after the carry, read 8, samples and lands `held_ps` later still."""

    def reads(stimulus):
        starts = [stimulus.rise(k) for k, on in enumerate(stimulus.ce_reads) if on]
        return [start + held_ps * (k == 8) for k, start in enumerate(starts)]

    def q(stimulus, time):
        if sum(stimulus.ce_reads) == 3:
            expected = (1, 0, 1)  # Period search before the first carry.
        else:
            expected, _ = carry_walk(_sequential())
        out = np.zeros_like(time)
        for start, want in zip(reads(stimulus), expected, strict=True):
            out[time >= start + late_ps] = 0.7 * want
        return out

    def samples(stimulus, time):
        out = np.zeros_like(time)
        starts = reads(stimulus) + ([stimulus.rise(1)] if spurious else [])
        for start in starts:
            out[(time >= start + 50) & (time < start + 80)] = 0.7
        return out

    return {"q": q, "samples": samples}


def test_a_carry_walk_reads_with_the_long_gap_after_the_carry_read(monkeypatch):
    spec = _sequential(ce_paced=True, flow_through=True)
    result, seen = _carry_run(monkeypatch, spec, **_walked())
    stimulus = seen["stimulus"]
    assert result.passed and result.reads == result.samples == 10
    assert (result.period_ps, result.every, result.carry_every) == (400.0, 2, 4)
    # Ten reads, two edges each, and two more after read 7, which carries.
    assert len(stimulus.reads) == 22 and sum(stimulus.ce_reads) == 10
    assert stimulus.ce_reads[14:20] == (1, 0, 0, 0, 1, 0)
    assert (stimulus.low, stimulus.high) == (200.0, 200.0)
    assert seen["watch"] == ("Q[0]", "SAMPLE")
    assert seen["kw"]["timeout_s"] == pytest.approx(3600 * 10 / 3)
    assert result.sample_delays_ps == pytest.approx([50.0] * 10, abs=1.0)
    assert result.late_after_carry_ps == pytest.approx(0.0, abs=1.0)
    report = result.report()
    assert report["passed"] is True and len(report["sample_delays_ps"]) == 10


def test_a_read_the_carry_holds_back_shows_late_and_fails_past_its_capture(
    monkeypatch,
):
    """A read whose edge comes during the carry is not lost: it samples when
    the carry ends.  The reader still takes it two edges after its own."""
    spec = _sequential(ce_paced=True, flow_through=True)
    held, _ = _carry_run(monkeypatch, spec, **_walked(held_ps=300.0))
    assert held.passed and held.late_after_carry_ps == pytest.approx(300.0, abs=1.0)
    assert held.sample_delays_ps[8] == pytest.approx(350.0, abs=1.0)
    late, _ = _carry_run(monkeypatch, spec, **_walked(held_ps=750.0))
    assert late.samples == late.reads and not late.passed
    assert [e[:7] for e in late.errors] == ["read 8:"]
    assert late.late_after_carry_ps == pytest.approx(750.0, abs=1.0)


def test_a_carry_walk_fails_on_a_late_word_or_a_read_ce_did_not_start(monkeypatch):
    spec = _sequential(ce_paced=True, flow_through=True)
    late, _ = _carry_run(monkeypatch, spec, **_walked(late_ps=900.0))
    assert not late.passed and late.samples == late.reads
    assert late.errors[0].startswith("read 0:")
    extra, _ = _carry_run(monkeypatch, spec, **_walked(spurious=True))
    assert extra.errors == () and extra.samples == 11 and not extra.passed
    # The output can look correct and SAMPLE can pulse once per read
    # while the delayed replica still overlaps the next enabled edge.
    delayed = _sequential(
        ce_paced=True, flow_through=True, far_replica=True, ready_delay=96
    )
    for fall, passed in ((780, True), (820, False)):
        walk, _ = _carry_run(monkeypatch, delayed, **_walked(), ready_fall_ps=fall)
        assert walk.samples == walk.reads and walk.passed is passed
        # The same simulated pulse must leave 30 ps of low time when
        # fitting the read interval. Sample times are quantized to 1 ps.
        fitted = find_read_interval(
            delayed,
            CORNERS["slow"],
            Path("x.osdi"),
            Path("unused"),
            every=2,
            resolution=1.0,
            jobs=2,
        )
        assert fall + 30 <= fitted.read_interval_ps < fall + 33
    with pytest.raises(ValueError, match="sequential flow-through macro"):
        check_carry_pacing(
            _macro(), CORNERS["slow"], Path("x.osdi"), Path("unused"),
            period=400.0, every=2, carry_every=4,
        )  # fmt: skip


# ── Searching for a limit ─────────────────────────────────────────────────────
def test_search_finds_the_limit_within_its_resolution():
    tried = []

    def passes(values):
        tried.append(len(values))
        return [v >= 123.0 for v in values]

    found = search_limit(passes, 0.0, 800.0, points=6, resolution=5.0)
    assert 123.0 <= found <= 128.0
    assert max(tried) == 6


def test_search_stays_above_a_failure_past_a_pass():
    """Passing at 100 but failing at 300 can't report anything under 300."""
    found = search_limit(
        lambda values: [v < 150.0 or v > 300.0 for v in values],
        0.0,
        800.0,
        points=6,
        resolution=5.0,
    )
    assert found > 300.0


# ── The report and its Liberty ────────────────────────────────────────────────
def _report(tmp_path: Path, spec: RomDecoderSpec, **changes) -> Path:
    from dataclasses import asdict

    report = {
        "format": REPORT_FORMAT,
        "macro": spec.macro_name,
        "circuit_sha256": circuit_digest(spec),
        "corners": {"typical": asdict(_measured())},
        "failed": {},
        **changes,
    }
    path = tmp_path / "timing.json"
    path.write_text(json.dumps(report))
    return path


def test_report_is_refused_for_another_shape(tmp_path: Path):
    spec = _macro()
    assert load_report(_report(tmp_path, spec), spec)["typical"] == _measured()
    with pytest.raises(ValueError, match="measured"):
        load_report(_report(tmp_path, spec), _macro(32, 6))
    with pytest.raises(ValueError, match="not a"):
        load_report(_report(tmp_path, spec, format="other"), spec)


def test_report_is_refused_once_the_circuit_has_changed(tmp_path: Path):
    """A shape's name doesn't change with its circuit: the buffer fix kept it."""
    spec = _macro()
    stale = _report(tmp_path, spec, circuit_sha256="0" * 64)
    with pytest.raises(ValueError, match="different circuit"):
        load_report(stale, spec)


def test_digest_tells_shapes_apart_but_not_contents():
    assert circuit_digest(_macro()) == circuit_digest(_macro())
    assert circuit_digest(_macro()) != circuit_digest(_macro(32, 6))


def test_mux2_report_from_before_the_select_buffers_moved_is_rejected(tmp_path: Path):
    from dataclasses import replace

    from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec

    spec = replace(nor_rom_spec(64, 32, column_mux=2, sequential=True), done_delay=15)
    # This layout had the same macro name and transistors, with 164 controller columns.
    legacy = "d6961b6bf99ee838bb8ce5cae5e071267701b67fdee78666e55f5fa50889d729"
    with pytest.raises(ValueError, match="different circuit"):
        load_report(_report(tmp_path, spec, circuit_sha256=legacy), spec)
    # Even a matching digest needs a closed-loop check for this flow-through ROM.
    with pytest.raises(ValueError, match="missing or failed self-timed check"):
        load_report(_report(tmp_path, spec), spec)


def test_sequential_fold_separates_layouts_with_the_same_gap(tmp_path, monkeypatch):
    def macro():
        return RomDecoderSpec(
            RomArraySpec(64, 32), sequential=True, edge_pins=True, gap=5400
        )

    with monkeypatch.context() as fixed:
        fixed.setattr(RomDecoderSpec, "_sequential_control_rows", (2,))
        previous = macro()
        report = _report(tmp_path, previous)
    current = macro()
    assert previous.effective_gap == current.effective_gap == 5400
    assert (previous.control_row.rows, current.control_row.rows) == (2, 3)
    assert previous.macro_name != current.macro_name
    assert circuit_digest(previous) != circuit_digest(current)
    with pytest.raises(ValueError, match="measured"):
        load_report(report, current)


def test_measured_liberty_carries_the_numbers_with_margin():
    spec = _macro()
    text = rom_macro_liberty(spec, "m", "typical", 1.0, None, _measured())
    assert "SIMULATED, NOT SIGN-OFF" in text and "ESTIMATED" not in text
    assert f'index_1 ("{", ".join(f"{x:g}" for x in LOADS_FF)}")' in text
    assert f"{90 * MEASURED_MARGIN:.2f}, {100 * MEASURED_MARGIN:.2f}" in text
    assert f"min_pulse_width_low : {800 * MEASURED_MARGIN:.2f}" in text
    assert "about 18000 ps" in text
    # A negative setup is floored, not made earlier by its margin.
    assert '"10.00"' in text
    assert f'"{60 * MEASURED_MARGIN:.2f}"' in text


def test_estimated_liberty_still_says_so():
    text = rom_macro_liberty(_macro(), "m", "typical", 1.0)
    assert "ESTIMATED, NOT CHARACTERIZED" in text and "rom_q_load" not in text


def test_no_droop_limit_is_said_plainly():
    text = rom_macro_liberty(_macro(), "m", "fast", 1.0, None, _measured(None))
    assert "no limit found" in text


# ── A real simulation ─────────────────────────────────────────────────────────
def test_reduced_read_agrees_with_the_flat_macro(tmp_path: Path):
    """Both read both ways, and the reduction moves no edge by more than 8%."""
    osdi = _spice()
    spec = _macro()
    sites = read_sites(spec)
    a, b = read_words(spec)
    stimulus = Stimulus((a, b, a), low=400.0, high=400.0)
    watch = ["Q[0]", f"WL<{b}>", "READY", "SAMPLE"]
    corner = CORNERS["typical"]
    flat = simulate(
        spec, ReadPath(rom_macro_devices(spec, sites), (), 0), stimulus, corner, osdi,
        watch, tmp_path / "flat", wires=False,
    )  # fmt: skip
    reduced = simulate(
        spec, read_path(spec, sites, (a, b), (0,)), stimulus, corner, osdi, watch,
        tmp_path / "reduced", wires=False,
    )  # fmt: skip
    assert read_errors(flat, stimulus, (1, 0, 1)) == []
    assert read_errors(reduced, stimulus, (1, 0, 1)) == []
    start = stimulus.fall(1)
    for net in watch[1:]:
        ours = reduced.crossing(net, start, stimulus.rise(1), rising=True) - start
        theirs = flat.crossing(net, start, stimulus.rise(1), rising=True) - start
        assert abs(ours - theirs) / theirs < 0.08, net


def test_wire_rc_read_holds_q_until_the_clock_rises(tmp_path: Path):
    osdi = _spice()
    spec = _macro(64, 16)
    a, b = read_words(spec)
    stimulus = Stimulus((a, b, a), low=500.0, high=500.0)
    path = read_path(spec, read_sites(spec), (a, b), (0,))
    w = simulate(
        spec, path, stimulus, CORNERS["typical"], osdi, ["Q[0]"], tmp_path / "rc"
    )
    assert read_errors(w, stimulus, (1, 0, 1)) == []
    assert w.at("Q[0]", stimulus.rise(1)) > 0.8 * w.vdd


@pytest.mark.parametrize("mux", [2, 4])
def test_mux_reduced_read_covers_every_way(mux: int, tmp_path: Path):
    """Reduced-netlist BSIM-CMG SPICE reads 0 and 1 across every mux way with
    unselected bitlines on the same wordline actively discharging."""
    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16),
        flow_through=True,
        edge_pins=True,
        mux=mux,
    )
    wl_words = spec.wl_words
    sites = [
        (w, b)
        for w in range(spec.array.words)
        for b in range(spec.array.bits)
        if b != 0
        or (
            ((w >> spec.wl_address_bits) % 2 == 0)
            if (w & (wl_words - 1)) == 0
            else (
                ((w >> spec.wl_address_bits) % 2 == 1)
                if (w & (wl_words - 1)) == wl_words - 1
                else True
            )
        )
    ]
    site_set = set(sites)
    reads = tuple(
        [(way << spec.wl_address_bits) | 0 for way in range(mux)]
        + [(way << spec.wl_address_bits) | (wl_words - 1) for way in range(mux)]
    )
    expected = tuple(int((w, 0) in site_set) for w in reads)
    path = read_path(spec, sites, reads, (0,))
    assert len(path.devices) + path.removed == len(rom_macro_devices(spec, sites))
    assert any("YSEL" in pat for pat in wire_estimates(spec))

    osdi = _spice()
    stimulus = Stimulus(reads=reads, low=700.0, high=700.0, setup=200.0, edge=True)
    w = simulate(
        spec, path, stimulus, CORNERS["typical"], osdi, ["Q[0]", "SAMPLE"], tmp_path / f"m{mux}"
    )
    assert read_errors(w, stimulus, expected) == []


def test_registered_droop_uses_selected_mux_way_and_first_threshold_crossing(
    monkeypatch, tmp_path
):
    spec = RomDecoderSpec(
        RomArraySpec(64, 16), control=True, register=True, edge_pins=True, mux=2
    )

    expected_pb = spec.sense_lane.phys_bit_of(0, 1)

    def simulate_droop(_spec, _path, stimulus, corner, osdi, nets, out, **kwargs):
        assert stimulus.reads == (63,)
        assert nets == (f"BLL<{expected_pb}>", f"BLR<{expected_pb}>")
        times = stimulus.fall(0) + np.array([0, 1000, 3000, 6000])
        return Waveforms(
            times,
            {nets[0]: np.array([0.7] * 4), nets[1]: np.array([0.7, 0.6, 0.4, 0.39])},
            0.7,
        )

    monkeypatch.setattr("chipforge_asap7.devices.rom_timing.simulate", simulate_droop)
    slope, limit = _droop(
        spec, ReadPath((), (), 0), CORNERS["typical"], OSDI, tmp_path, 10
    )
    assert slope == pytest.approx(10 / 3)
    assert limit == pytest.approx(1000 + (0.6 - 0.7 * 2 / 3) * 10000)


@pytest.mark.parametrize("stacked", [None, False], ids=["stacked", "inverters"])
def test_done_waits_for_far_sample_even_when_only_a_near_bit_is_probed(stacked):
    spec = RomDecoderSpec(
        RomArraySpec(64, 32), mux=4, flow_through=True, edge_pins=True, stacked_delay=stacked
    )
    assert spec.control_row.stacked_done == (stacked is None)
    lane = spec.sense_lane
    near = max(lane.data_bits, key=lambda bit: lane.leaf_plan[bit].row)
    assert lane.leaf_plan[near].row > lane.feedback_row
    path = read_path(spec, [(0, near)], (0,), (near,))
    rc, devices, _ = _ladders(spec, path)
    feedback = [element for element in rc if element[0].startswith("RACK")]
    assert feedback[0][1] == lane.feedback_net
    assert any(
        d.gate.startswith("SAMPLE@") and d.drain == lane.feedback_net for d in devices
    )
    # The DONE timer's first stage, an inverter or a stacked chain's, takes
    # the far end of the feedback ladder.
    first = ("MC_MP_DONE_", "MC_MN_DONE_") if stacked is None else ("MC_MP_DL0_", "MC_MN_DL0_")
    assert {
        d.gate for d in devices if d.name.startswith(first) and d.gate.startswith("SAMPLE_ACKB")
    } == {feedback[-1][2]}


def test_output_driver_and_pin_are_opposite_ends_of_the_ladder():
    spec = _macro()
    path = read_path(spec, read_sites(spec), read_words(spec), (0,))
    deck, (pin,) = render_deck(
        spec,
        path,
        Stimulus(read_words(spec)),
        CORNERS["typical"],
        Path("x.osdi"),
        ["Q[0]"],
    )
    driver = next(
        line.split()[1] for line in deck.splitlines() if line.startswith("NMS_MRPO_B0 ")
    )
    assert driver != pin
    assert f"CQ0 {pin} 0 1f" in deck


@pytest.mark.slow
@pytest.mark.parametrize("corner", ["typical", "fast", "slow"])
def test_4096x148_flow_through_captures_far_bit_at_published_period(tmp_path, corner):
    osdi = _spice()
    spec = RomDecoderSpec(
        RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64),
        mux=4,
        flow_through=True,
        edge_pins=True,
    )
    period = estimate_timing(spec).at(corner).min_period
    reads = (0, 4095, 0)
    path = read_path(spec, read_sites(spec), reads, (0,))
    stimulus = Stimulus(reads, high=period / 2, low=period / 2, edge=True)
    wave = simulate(
        spec, path, stimulus, CORNERS[corner], osdi, ["Q[0]", "SAMPLE@4"], tmp_path
    )
    assert read_errors(wave, stimulus, (1, 0, 1)) == []
    for k in range(len(reads)):
        assert (
            wave.crossing(
                "SAMPLE@4", stimulus.rise(k), stimulus.rise(k + 1), rising=True
            )
            is not None
        )


def test_dual_bank_mux8_read_path_and_parallel_wl_ladders():
    spec = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    sites = [(0, 0), (127, 8)]
    path = read_path(spec, sites, (0, 127), (0, 8))
    dev_names = {d.name for d in path.devices}
    assert any(n.startswith(f"MAL_W0_B{spec.replica_bit}") for n in dev_names)
    assert any(
        n.startswith(f"MAL_W0_B{spec.sense_lane.phys_bit_of(0, 0)}")
        for n in dev_names
    )
    assert any(
        n.startswith(f"MAL_W0_B{spec.sense_lane.phys_bit_of(0, 7)}")
        for n in dev_names
    )
    assert any(
        n.startswith(f"MATR_W7_B{spec.top_sense_lane.phys_bit_of(0, 7)}")
        for n in dev_names
    )
    assert any(n.startswith("MS_") for n in dev_names)
    assert any(n.startswith("MST_") for n in dev_names)
    rc, devices, _ = _ladders(spec, path)
    assert any(name.startswith("RWT") for name, _, _, _ in rc)
    assert any(
        d.name.startswith("MAT") and "@T" in d.gate for d in devices
    )
    # A branch's wire is ~half of banks=1's (and its RC ~quarter); its 150 ohm of vias stay.
    single = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=1,
        flow_through=True,
        edge_pins=True,
    )
    w_dual = wire_estimates(spec)[r"WL<\d+>"]
    w_single = wire_estimates(single)[r"WL<\d+>"]
    assert w_dual[0] - 150 < (w_single[0] - 150) * 0.6
    # Phase 2B: banks=2 M5 bridges and mux>1 S_SAL/S_SAR RC are explicitly modeled.
    assert any(name.startswith("RBR") for name, _, _, _ in rc)
    assert any(name.startswith("CBR") for name, _, _, _ in rc)
    assert any("SAL|SAR" in pat for pat in wire_estimates(spec))


def test_bridge_rc_accounts_for_parallel_bridge_m5_tracks():
    """2-track parallel `bridge_m5_tracks` lowers `_bridge_rc()` resistance vs
    single-track `bridge_m5_xs` fallback and scales M5 bridge capacitance."""
    from types import SimpleNamespace

    from chipforge_asap7.devices.rom_timing import _bridge_rc

    spec = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    par_rc = _bridge_rc(spec)

    # Emulate a single-track spec (no bridge_m5_tracks, only bridge_m5_xs).
    single_proxy = SimpleNamespace(
        banks=spec.banks,
        top_cells=spec.top_cells,
        top_array_y=spec.top_array_y,
        y0=spec.y0,
        sense=spec.sense,
        sense_lane=spec.sense_lane,
        top_sense_lane=spec.top_sense_lane,
        cells=spec.cells,
        effective_gap=spec.effective_gap,
        bridge_nets=spec.bridge_nets,
        lane_bridge_nets=spec.lane_bridge_nets,
        bridge_m5_xs=spec.bridge_m5_xs,
        control=spec.control,
        control_pin_x=spec.control_pin_x,
    )
    single_rc = _bridge_rc(single_proxy)

    for net in spec.bridge_nets:
        assert len(spec.bridge_m5_tracks[net]) == 2
        br_r_par, br_c_par, t_r_par, t_c_par = par_rc[net]
        br_r_1, br_c_1, t_r_1, t_c_1 = single_rc[net]
        assert br_r_par < br_r_1 * 0.85, (net, br_r_par, br_r_1)
        assert br_c_par > br_c_1, (net, br_c_par, br_c_1)
        assert (t_r_par, t_c_par) == (t_r_1, t_c_1)


def test_post_mux_keeper_holds_sal_20ns_at_ff_125c_without_eval_contention(
    tmp_path: Path,
):
    """1-fin 2-stack D/SAMPLEB-gated post-mux keeper on SAL/SAR holds 20 ns at
    FF 0.77V 125C under -240 mV outlier + 511 leaking cells + 7 discharged ways
    with <2 ps read impact."""
    import subprocess

    from chipforge_asap7.devices.rom_sense import RomSenseRowSpec
    from chipforge_asap7.devices.spice import _osdi_command_path, translate_asap7_model

    osdi = _spice()
    ng = shutil.which("ngspice")
    assert ng is not None

    def sn(n: str) -> str:
        return n.replace("<", "_").replace(">", "")

    def run_hold(keeper: bool) -> tuple[float, float]:
        rs = RomSenseRowSpec(leaves=1, sample=True, keeper=keeper, mux=8)
        out = tmp_path / f"hold_k{int(keeper)}"
        out.mkdir(exist_ok=True)
        card = CORNERS["fast"].model_card().read_text()
        nmos = translate_asap7_model(card, "nmos_rvt")
        pmos = translate_asap7_model(card, "pmos_rvt")
        nmos_leak = nmos.replace(".model nmos_rvt ", ".model nmos_leak ").replace(
            "phig=", "delvtrand=-0.24 phig="
        )
        (out / "models.pm").write_text(f"{nmos}\n{pmos}\n{nmos_leak}")
        vdd = 0.77
        lines = [
            ".include models.pm",
            ".temp 125",
            ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt=1e12",
            f"Vdd VDD 0 {vdd}",
            "Vvss VSS 0 0",
            f"Vpre PRECHN 0 PWL(0 0 0.5n 0 0.51n {vdd})",
            f"Vsmp SAMPLE 0 PWL(0 0 1.0n 0 1.01n {vdd})",
            f"Vys0 YSEL_0 0 {vdd}",
            *(f"Vys{w} YSEL_{w} 0 0" for w in range(1, 8)),
            *(f"VblL{w} BLL_0_{w} 0 0" for w in range(1, 8)),
            *(f"VblR{w} BLR_0_{w} 0 {vdd}" for w in range(1, 8)),
            "CblL0 BLL_0_0 0 15f",
            "CblR0 BLR_0_0 0 15f",
            "Nbc_nom BLL_0_0 0 0 0 nmos_rvt L=20n NFIN=1 NF=511",
            "Nbc_out BLL_0_0 0 0 0 nmos_leak L=20n NFIN=1 NF=1",
            "Nbc_r   BLR_0_0 0 0 0 nmos_rvt L=20n NFIN=1 NF=512",
            ".nodeset v(Q_0)=0",
        ]
        for dev, dr, gt, sr, fl, fins in rs.devices:
            mdl = "nmos_rvt" if fl == "n" else "pmos_rvt"
            bk = "VSS" if fl == "n" else "VDD"
            lines.append(
                f"N{dev} {sn(dr)} {sn(gt)} {sn(sr)} {bk} {mdl} L=20n NFIN={fins} NF=1"
            )
        lines += [
            ".control",
            "set num_threads=1",
            f"pre_osdi {_osdi_command_path(osdi)}",
            "set wr_singlescale",
            "set wr_vecnames",
            "save v(SAL0) v(D_0) v(Q_0)",
            "tran 20p 21n 0 20p",
            "wrdata wf.dat v(SAL0) v(D_0) v(Q_0)",
            "quit",
            ".endc",
            ".end",
        ]
        (out / "test.sp").write_text("\n".join(lines))
        res = subprocess.run(
            [ng, "-b", "test.sp"],
            cwd=out,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0
        data = np.loadtxt(out / "wf.dat", skiprows=1)
        t_ns = data[:, 0] * 1e9
        return float(np.interp(21.0, t_ns, data[:, 1])), float(
            np.interp(21.0, t_ns, data[:, 2])
        )

    v_sal_k, v_d_k = run_hold(True)
    assert v_sal_k > 0.72 and v_d_k < 0.05
    _, v_d_nk = run_hold(False)
    assert v_d_nk > 0.05


# ── Power & energy characterization ──────────────────────────────────────────
def test_render_deck_watches_supply_current():
    spec = _macro()
    path = read_path(spec, read_sites(spec), read_words(spec), (0,))
    deck, nodes = render_deck(
        spec,
        path,
        Stimulus(read_words(spec)),
        CORNERS["typical"],
        Path("x.osdi"),
        ["Q[0]", "i(vsupply)"],
    )
    assert nodes[1] == "i(vsupply)"
    save_line = next(line for line in deck.splitlines() if line.startswith("save "))
    wr_line = next(line for line in deck.splitlines() if line.startswith("wrdata "))
    assert " i(vsupply)" in save_line and " i(vsupply)" in wr_line


def test_power_report_round_trips_and_emits_liberty_power_tables(tmp_path: Path):
    spec = _macro()
    powered = CornerTiming(
        clk_q_rise=(90.0, 100.0, 130.0),
        clk_q_fall=(80.0, 90.0, 120.0),
        q_rise_slew=(10.0, 20.0, 50.0),
        q_fall_slew=(9.0, 19.0, 49.0),
        setup=-40.0,
        hold=60.0,
        min_low=800.0,
        min_high=200.0,
        droop=1.5,
        max_low=18000.0,
        read_energy_pj=0.125,
        read_energy_0_pj=0.100,
        read_energy_1_pj=0.150,
        fj_per_bit=20.833,
        clk_energy_pj=0.118,
        q_rise_energy_fj=(0.40, 0.42, 0.45),
        q_fall_energy_fj=(0.50, 0.52, 0.53),
        leakage_uw=0.045,
        active_power_mw=0.125,
        power_source="measured",
    )
    from dataclasses import asdict

    path = _report(tmp_path, spec, corners={"typical": asdict(powered)})
    loaded = load_report(path, spec)["typical"]
    assert loaded == powered
    lib = rom_macro_liberty(spec, "m", "typical", 1.0, None, loaded)
    assert 'leakage_power_unit : "1nW";' in lib
    assert "cell_leakage_power : 45.000;" in lib
    assert "power_lut_template (rom_q_power)" in lib
    assert "internal_power()" in lib
    assert "0.4000, 0.4200, 0.4500" in lib
    assert "Power/energy measured in BSIM-CMG SPICE" in lib


@pytest.mark.parametrize(
    ("words", "bits", "mux", "flow_through"),
    [
        (16, 4, 1, False),
        (16, 4, 1, True),
        (64, 16, 2, True),
    ],
    ids=["16x4_reg", "16x4_ft", "64x16_ft_m2"],
)
def test_reduced_dynamic_energy_matches_flat_macro(
    words: int, bits: int, mux: int, flow_through: bool, tmp_path: Path
):
    """Scaled reduced-netlist SPICE dynamic energy matches a full flat-macro
    50%-random transient within 10%."""
    import random

    osdi = _spice()
    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits),
        control=True,
        register=not flow_through,
        flow_through=flow_through,
        edge_pins=True,
        mux=mux,
    )
    corner = CORNERS["typical"]
    low = high = 800.0 if mux > 1 else 600.0
    measured = measure_energy(
        spec, corner, osdi, tmp_path / "reduced", low=low, high=high, jobs=4
    )
    assert measured.read_energy_0_pj < measured.read_energy_pj < measured.read_energy_1_pj
    assert measured.fj_per_bit == pytest.approx(measured.read_energy_pj * 1000.0 / bits)
    assert measured.clk_energy_pj > 0
    assert len(measured.q_rise_energy_fj) == len(LOADS_FF)
    assert len(measured.q_fall_energy_fj) == len(LOADS_FF)

    # Compare against a full flat-macro SPICE run with a 50%-ones random image.
    rng = random.Random(42)
    rand_sites = [
        (w, b) for w in range(words) for b in range(bits) if rng.random() < 0.5
    ]
    flat_devs = tuple(
        d
        for d in rom_macro_devices(spec, rand_sites)
        if not d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO"))
        and not d.gate.endswith("_EDGE_G")
    )
    flat_reads = (0, 1, words - 1, words // 2, 3)
    stim = Stimulus(flat_reads, low=low, high=high, tail=high, edge=flow_through)
    w_flat = simulate(
        spec,
        ReadPath(flat_devs, (), 0),
        stim,
        corner,
        osdi,
        ("Q[0]", "i(vsupply)"),
        tmp_path / "flat",
    )
    flat_avg = float(np.mean(_cycle_energies_pj(w_flat, stim)[1:5]))
    rel_err = abs(measured.read_energy_pj - flat_avg) / flat_avg
    assert rel_err < 0.10, (
        f"scaled={measured.read_energy_pj:.4f} pJ vs flat={flat_avg:.4f} pJ "
        f"({rel_err * 100:.2f}%)"
    )


def test_block_static_leakage_matches_flat_macro_and_scales_across_corners(
    tmp_path: Path,
):
    """Kirchhoff block-additive leakage matches flat DC OP within 10% at TT and
    SS, converges at FF -40C, and obeys FF < TT < SS."""
    osdi = _spice()
    spec = RomDecoderSpec(
        array=RomArraySpec(16, 4), flow_through=True, edge_pins=True
    )
    leaks = {
        cname: measure_leakage(spec, CORNERS[cname], osdi, tmp_path / cname, jobs=4)
        for cname in ("typical", "fast", "slow")
    }
    assert 0 < leaks["fast"] < leaks["typical"] < leaks["slow"]

    sites = [(w, b) for w in range(16) for b in range(4) if (w + b) % 2 == 0]
    flat_devs = [
        d
        for d in rom_macro_devices(spec, sites)
        if not d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO"))
        and not d.gate.endswith("_EDGE_G")
    ]
    fixed = {
        "CLK": 0.0,
        "RESETN": 1.0,
        **{f"A[{i}]": 0.0 for i in range(spec.address_bits)},
    }
    ns: dict[str, float] = {
        "PRECHN": 0.0,
        "EVAL": 0.0,
        "SAMPLE": 0.0,
        "READY": 0.0,
        "C_REQ": 0.0,
        "C_REQB": 1.0,
        "C_SET": 0.0,
        "C_ARMED": 1.0,
    }
    for b in range(4):
        v = float(b % 2)
        pb = spec.sense_lane.phys_bit_of(b)
        ns.update(
            {
                f"S_LX{b}": v,
                f"S_LY{b}": 1.0 - v,
                f"S_LQ{b}": v,
                f"Q[{b}]": v,
                f"D<{b}>": 0.0,
                f"BLL<{pb}>": 1.0,
                f"BLR<{pb}>": 1.0,
            }
        )
    rep = spec.sense_lane.replica_leaf
    ns.update(
        {
            f"S_LX{rep}": 0.0,
            f"S_LY{rep}": 1.0,
            "S_Q_REPLICA": 0.0,
            f"BLL<{spec.replica_bit}>": 1.0,
            f"BLR<{spec.replica_bit}>": 1.0,
        }
    )
    for cname in ("typical", "slow"):
        flat_uw = (
            _op_block_nw(
                flat_devs, fixed, CORNERS[cname], osdi, tmp_path / f"flat_{cname}", nodesets=ns
            )
            / 1000.0
        )
        rel_err = abs(leaks[cname] - flat_uw) / flat_uw
        assert rel_err < 0.10, (
            f"{cname}: block={leaks[cname]:.5f} uW vs flat={flat_uw:.5f} uW "
            f"({rel_err * 100:.2f}%)"
        )


# ── Phase 3: Selective precharge RC, way-switch SPICE & steady-state power ───
def test_selective_precharge_rc_ladders_and_global_invariance():
    """Selective precharge routes PRECH_SELN across the lane + 2-track M5 bridge,
    shortens PRECHN to local AL_HOLD M2, wires row PRECHNSA/PRECHNL*/PRECH_SELL,
    and leaves selective_precharge=False 100% unchanged."""
    from types import SimpleNamespace

    from chipforge_asap7.devices.rom_timing import _bridge_rc

    glob = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=False,
    )
    sel = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )

    w_glob = wire_estimates(glob)
    w_sel = wire_estimates(sel)
    br_glob = _bridge_rc(glob)
    br_sel = _bridge_rc(sel)

    # Global precharge remains completely free of selective-precharge nets.
    assert "PRECH_SELN" not in w_glob and "PRECH_SELN" not in br_glob
    assert "PRECHN" in w_glob and "PRECHN" in br_glob
    assert not any("PRECHNSA" in pat or "PRECH_SELL" in pat for pat in w_glob)

    # Selective precharge adds PRECH_SELN (lane + 2-track M5 bridge) and shortens PRECHN.
    assert "PRECH_SELN" in w_sel and "PRECH_SELN" in br_sel
    assert "PRECHN" in w_sel and "PRECHN" not in br_sel
    assert w_sel["PRECHN"][0] < w_glob["PRECHN"][0] * 0.60
    assert w_sel["PRECHN"][1] < w_glob["PRECHN"][1] * 0.65
    assert len(sel.bridge_m5_tracks["PRECH_SELN"]) == 2

    # 2-track parallel M5 bridge on PRECH_SELN lowers R vs 1-track fallback.
    single_proxy = SimpleNamespace(
        banks=sel.banks,
        top_cells=sel.top_cells,
        top_array_y=sel.top_array_y,
        y0=sel.y0,
        sense=sel.sense,
        sense_lane=sel.sense_lane,
        top_sense_lane=sel.top_sense_lane,
        cells=sel.cells,
        effective_gap=sel.effective_gap,
        bridge_nets=sel.bridge_nets,
        lane_bridge_nets=sel.lane_bridge_nets,
        bridge_m5_xs=sel.bridge_m5_xs,
        control=sel.control,
        control_pin_x=sel.control_pin_x,
    )
    br_sel_1 = _bridge_rc(single_proxy)
    assert br_sel["PRECH_SELN"][0] < br_sel_1["PRECH_SELN"][0] * 0.85

    # Check row-local selective precharge patterns and ladder node placement.
    assert any("ST?_PRECHNSA_R" in pat and "ST?_PRECHNL" in pat for pat in w_sel)
    assert any("ST?_PRECH_SELL_R" in pat for pat in w_sel)

    path = read_path(sel, [(0, 0), (127, 8)], (0, 127), (0, 8))
    rc, devices, _ = _ladders(sel, path)
    rc_nodes = {n for _, a, b, _ in rc for n in (a, b)}
    assert "PRECH_SELN@BR" in rc_nodes and "PRECH_SELN@T4" in rc_nodes
    assert "PRECHN@BR" not in rc_nodes and "PRECHN@T1" not in rc_nodes
    assert any(n.startswith("S_PRECHNSA_R") and "@4" in n for n in rc_nodes)
    assert any(n.startswith("S_PRECHNL0_R") and "@4" in n for n in rc_nodes)
    assert any(n.startswith("S_PRECH_SELL_R") and "@4" in n for n in rc_nodes)
    assert any(n.startswith("ST_PRECHNSA_R") and "@4" in n for n in rc_nodes)
    assert any(n.startswith("ST_PRECHNL0_R") and "@4" in n for n in rc_nodes)
    assert any(n.startswith("ST_PRECH_SELL_R") and "@4" in n for n in rc_nodes)

    # Address latches sit at the far end of local PRECHN (AL_HOLD); top lane sits on @T*.
    assert any(d.name.startswith("MLA_") and d.gate == "PRECHN@4" for d in devices)
    assert any(
        d.name.startswith("MST_MPPB_R") and "@T" in d.gate for d in devices
    )

    # _energy_paths maps logical leaf index (not physical bit) on dual-bank registered mode.
    from chipforge_asap7.devices.rom_timing import _energy_paths

    sel_reg = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=False,
        register=True,
        edge_pins=True,
        selective_precharge=True,
    )
    ep_reg = _energy_paths(sel_reg)
    assert 0 <= ep_reg.bit_same < sel_reg.bot_bits


@pytest.mark.parametrize(
    ("words", "bits", "mux", "flow_through"),
    [
        (64, 16, 2, True),
        (64, 16, 2, False),
        (128, 16, 8, True),
        (128, 16, 8, False),
    ],
    ids=["64x16_m2_ft", "64x16_m2_reg", "128x16_m8_ft", "128x16_m8_reg"],
)
def test_selective_precharge_four_cycle_way_switch_stress(
    words: int, bits: int, mux: int, flow_through: bool, tmp_path: Path
):
    """4-cycle way-switch stress test (`way 0[1] -> way 1[0] -> way M-1[0] -> way 0[1]`)
    across TT, FF, SS and both bottom & top banks."""
    from concurrent.futures import ThreadPoolExecutor

    osdi = _spice()
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1), strap_every=64),
        mux=mux,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
    )
    wl_bits = spec.wl_address_bits
    w0 = (0 << wl_bits) | 0
    w1 = (1 << wl_bits) | 0
    wm = ((mux - 1) << wl_bits) | (1 if mux > 2 else 0)
    reads = (w0, w1, wm, w0)
    wls = (0, 0, 1 if mux > 2 else 0, 0)
    ways_seq = (0, 1, mux - 1, 0)
    expected = (1, 0, 0, 1)
    top_bit = spec.bot_bits

    sites = [
        (w, b)
        for w in range(words)
        for b in range(bits)
        if not (b in (0, top_bit) and w in (w1, wm))
    ]
    path = read_path(spec, sites, reads, (0, top_bit))
    wl_nets = sorted({f"WL<{wl}>" for wl in wls}) + sorted(
        {f"WL<{wl}>@T4" for wl in wls}
    )
    bot_phys = [spec.sense_lane.phys_bit_of(0, w) for w in range(mux)]
    top_phys = [spec.top_sense_lane.phys_bit_of(0, w) for w in range(mux)]
    watch = [
        "Q[0]",
        f"Q[{top_bit}]",
        *wl_nets,
        *(f"BLL<{pb}>" for pb in bot_phys),
        *(f"BLLT<{pb}>" for pb in top_phys),
    ]

    def _check_corner(cname: str) -> None:
        corner = CORNERS[cname]
        half_p = 1200.0 if cname == "slow" else 900.0
        stim = Stimulus(reads, low=half_p, high=half_p, edge=flow_through)
        w = simulate(spec, path, stim, corner, osdi, watch, tmp_path / cname)

        for q_net in ("Q[0]", f"Q[{top_bit}]"):
            assert read_errors(w, stim, expected, net=q_net) == [], (cname, q_net)
            for k, want in enumerate(expected):
                when = stim.stop if k + 1 == len(expected) else stim.rise(k + 1)
                vq = w.at(q_net, when) / w.vdd
                if want:
                    assert vq >= 0.90, (cname, q_net, k, vq)
                else:
                    assert vq <= 0.10, (cname, q_net, k, vq)

        for k, (wk, wl) in enumerate(zip(ways_seq, wls, strict=True)):
            t0 = stim.rise(k) if flow_through else stim.fall(k)
            t1 = stim.rise(k + 1) if flow_through else stim.fall(k + 1)
            t_idle_end = (
                t1 - stim.setup - stim.slew if k + 1 < len(reads) else stim.stop
            )
            t_wl = w.crossing(f"WL<{wl}>", t0, t1, rising=True, level=0.5)
            t_wlt = w.crossing(f"WL<{wl}>@T4", t0, t1, rising=True, level=0.5)
            assert t_wl is not None and t_wlt is not None, (cname, k)

            # Selected BL<k> reaches >= 0.90 VDD before WL crosses 0.5 VDD.
            assert w.at(f"BLL<{bot_phys[wk]}>", t_wl) >= 0.90 * w.vdd, (cname, "bot", k)
            assert w.at(f"BLLT<{top_phys[wk]}>", t_wlt) >= 0.90 * w.vdd, (
                cname,
                "top",
                k,
            )

            # Steady-state discharged unselected BL<j!=k> stays < 0.10 VDD.
            mask = (w.time >= t0) & (w.time <= t_idle_end)
            for j in range(mux):
                if j == wk:
                    continue
                b_net = f"BLL<{bot_phys[j]}>"
                t_net = f"BLLT<{top_phys[j]}>"
                if w.at(b_net, t0) < 0.10 * w.vdd:
                    v_max = float(np.max(w.traces[b_net][mask])) / w.vdd
                    assert v_max < 0.10, (cname, "bot", k, j, v_max)
                if w.at(t_net, t0) < 0.10 * w.vdd:
                    vt_max = float(np.max(w.traces[t_net][mask])) / w.vdd
                    assert vt_max < 0.10, (cname, "top", k, j, vt_max)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_check_corner, c) for c in ("typical", "fast", "slow")]
        for f in futs:
            f.result()


def test_selective_precharge_steady_state_energy_leakage_and_droop(tmp_path: Path):
    """Steady-state `measure_energy` (with warm-up read), `measure_leakage`, and
    `_droop` reflect selective precharge across muxed NOR ROMs."""
    import random

    osdi = _spice()
    corner = CORNERS["typical"]

    # 1. Flat vs reduced steady-state dynamic energy agreement on 32x8 M=2.
    spec_m2 = RomDecoderSpec(
        RomArraySpec(32, 8),
        flow_through=True,
        edge_pins=True,
        mux=2,
        selective_precharge=True,
    )
    e_m2 = measure_energy(
        spec_m2,
        corner,
        osdi,
        tmp_path / "m2_red",
        low=800.0,
        high=800.0,
        loads_ff=(1.0,),
        jobs=4,
    )
    assert e_m2.read_energy_0_pj < e_m2.read_energy_pj < e_m2.read_energy_1_pj
    rng = random.Random(42)
    rand_sites = [(w, b) for w in range(32) for b in range(8) if rng.random() < 0.5]
    flat_devs = tuple(
        d
        for d in rom_macro_devices(spec_m2, rand_sites)
        if not d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO"))
        and not d.gate.endswith("_EDGE_G")
    )
    # Prepend warm-up read so flat macro also settles unselected ways before cycles 2..5.
    flat_reads = (31, 0, 1, 31, 16, 3)
    stim = Stimulus(
        flat_reads, low=800.0, high=800.0, tail=800.0, max_step=2.0, edge=True
    )
    w_flat = simulate(
        spec_m2,
        ReadPath(flat_devs, (), 0),
        stim,
        corner,
        osdi,
        ("Q[0]", "i(vsupply)"),
        tmp_path / "m2_flat",
    )
    flat_avg = float(np.mean(_cycle_energies_pj(w_flat, stim)[2:6]))
    assert abs(e_m2.read_energy_pj - flat_avg) / flat_avg < 0.12

    # 2. 128x16 f1 M=8 b=2 global vs selective steady-state energy & leakage.
    glob_m8 = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=False,
    )
    sel_m8 = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    e_glob = measure_energy(
        glob_m8,
        corner,
        osdi,
        tmp_path / "m8_glob_e",
        low=900.0,
        high=900.0,
        loads_ff=(1.0,),
        jobs=4,
    )
    e_sel = measure_energy(
        sel_m8,
        corner,
        osdi,
        tmp_path / "m8_sel_e",
        low=900.0,
        high=900.0,
        loads_ff=(1.0,),
        jobs=4,
    )
    assert e_sel.per_bit_energy_pj < e_glob.per_bit_energy_pj * 0.55
    assert e_sel.read_energy_1_pj < e_glob.read_energy_1_pj * 0.70
    assert e_sel.read_energy_pj < e_glob.read_energy_pj

    leaks_sel = {
        c: measure_leakage(sel_m8, CORNERS[c], osdi, tmp_path / f"lk_sel_{c}", jobs=4)
        for c in ("typical", "fast", "slow")
    }
    leak_glob_tt = measure_leakage(
        glob_m8, corner, osdi, tmp_path / "lk_glob_tt", jobs=4
    )
    assert 0 < leaks_sel["fast"] < leaks_sel["typical"] < leaks_sel["slow"]
    assert leaks_sel["typical"] < leak_glob_tt

    # 3. Registered selective-precharge _droop waits for precharge rise in CLK=0.
    spec_reg = RomDecoderSpec(
        RomArraySpec(64, 16),
        control=True,
        register=True,
        edge_pins=True,
        mux=2,
        selective_precharge=True,
    )
    a_r, b_r = read_words(spec_reg)
    path_reg = read_path(spec_reg, read_sites(spec_reg), (a_r, b_r), (0,))
    slope, limit = _droop(spec_reg, path_reg, corner, osdi, tmp_path / "droop_sp", 600)
    assert slope >= 0.0
    assert limit is None or limit > 6000.0


# ── Phase 4: Synchronous CE SPICE timing, setup/hold & disabled-read energy ──
def test_chip_enable_wire_rc_stimulus_deck_and_invariance(tmp_path: Path):
    """chip_enable=False stays 100% unchanged; chip_enable=True models CE wire RC
    for both edge_pins=False and edge_pins=True, aligns VCE to the sampling edge,
    and round-trips CornerTiming.{ce_cap,ce_setup,ce_hold}."""
    from dataclasses import asdict

    no_ce = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=True,
        chip_enable=False,
    )
    ce_internal = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=False,
        chip_enable=True,
    )
    ce_edge = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=True,
        chip_enable=True,
        m5_mesh=True,
    )
    ce_reg = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=False,
        register=True,
        selective_precharge=True,
        edge_pins=True,
        chip_enable=True,
        m5_mesh=True,
    )

    w_no_ce = wire_estimates(no_ce)
    w_ce_int = wire_estimates(ce_internal)
    w_ce_edge = wire_estimates(ce_edge)
    assert "CE" not in w_no_ce
    assert "CE" in w_ce_int and w_ce_int["CE"][0] > 0 and w_ce_int["CE"][1] > 0
    assert "CE" in w_ce_edge
    assert w_ce_edge["CE"][0] > w_ce_int["CE"][0]
    assert w_ce_edge["CE"][1] > w_ce_int["CE"][1]

    # Non-CE entries in wire_estimates remain identical on same-footprint geometry.
    for spec_c in (ce_internal, ce_edge):
        path_c = read_path(spec_c, [(0, 0)], (0, 63), (0,))
        rc_c, devs_c, _ = _ladders(spec_c, path_c)
        rc_nodes = {n for _, a, b, _ in rc_c for n in (a, b)}
        assert "CE@4" in rc_nodes
        assert any(
            d.name.startswith("MC_") and d.gate == "CE@4" for d in devs_c
        )

    # chip_enable=False deck omits VCE; chip_enable=True emits VCE defaulting to VDD.
    path_no = read_path(no_ce, [(0, 0)], (0, 63), (0,))
    deck_no, _ = render_deck(
        no_ce, path_no, Stimulus((0, 63)), CORNERS["typical"], Path("x.osdi"), ["Q[0]"]
    )
    assert not any(line.startswith("VCE ") for line in deck_no.splitlines())

    path_ft = read_path(ce_edge, [(0, 0)], (0, 63), (0,))
    deck_def, nodes_def = render_deck(
        ce_edge,
        path_ft,
        Stimulus((0, 63)),
        CORNERS["typical"],
        Path("x.osdi"),
        ["Q[0]", "i(vce)"],
    )
    vce_def = next(line for line in deck_def.splitlines() if line.startswith("VCE "))
    assert "PWL(0 0.7)" in vce_def
    assert nodes_def[1] == "i(vce)"

    # Sampling-edge alignment: CLK rising when flow_through=True, CLK falling when False.
    stim_ce = Stimulus(
        (0, 63), ce_reads=(1, 0), ce_setup=40.0, ce_hold=25.0, slew=4.0, edge=True
    )
    pts_ft = _chip_enable(stim_ce, edge=True)
    c_rise1 = stim_ce.rise(1) + stim_ce.slew / 2
    assert (c_rise1 - 40.0 - stim_ce.slew / 2, 0) in pts_ft
    assert (c_rise1 + 25.0 - stim_ce.slew / 2, 1) in pts_ft

    pts_reg = _chip_enable(stim_ce, edge=False)
    c_fall1 = stim_ce.fall(1) + stim_ce.slew / 2
    assert (c_fall1 - 40.0 - stim_ce.slew / 2, 0) in pts_reg
    assert (c_fall1 + 25.0 - stim_ce.slew / 2, 1) in pts_reg

    path_reg = read_path(ce_reg, [(0, 0)], (0, 63), (0,))
    deck_reg, _ = render_deck(
        ce_reg,
        path_reg,
        Stimulus((0, 63), ce_reads=(1, 0), ce_setup=40.0, slew=4.0),
        CORNERS["typical"],
        Path("x.osdi"),
        ["Q[0]"],
    )
    vce_reg = next(line for line in deck_reg.splitlines() if line.startswith("VCE "))
    assert f"{c_fall1 - 40.0 - stim_ce.slew / 2:.3f}p" in vce_reg

    with pytest.raises(ValueError, match="ce_reads length"):
        Stimulus((0, 1), ce_reads=(1, 0, 1))
    with pytest.raises(ValueError, match="chip_enable"):
        measure_energy(no_ce, CORNERS["typical"], Path("x.osdi"), tmp_path, enabled=False)

    assert _measured().ce_cap is None
    assert _measured().ce_setup is None
    assert _measured().ce_hold is None
    ce_measured = CornerTiming(
        clk_q_rise=(90.0, 100.0, 130.0),
        clk_q_fall=(80.0, 90.0, 120.0),
        q_rise_slew=(10.0, 20.0, 50.0),
        q_fall_slew=(9.0, 19.0, 49.0),
        setup=-40.0,
        hold=60.0,
        min_low=800.0,
        min_high=200.0,
        droop=1.5,
        max_low=18000.0,
        ce_cap=1.368,
        ce_setup=18.52,
        ce_hold=-9.72,
    )
    rep_path = _report(tmp_path, ce_reg, corners={"typical": asdict(ce_measured)})
    assert load_report(rep_path, ce_reg)["typical"] == ce_measured


def test_a_report_keeps_the_period_of_a_read_that_does_not_carry(tmp_path: Path):
    """A report from before the field reads back without it."""
    from dataclasses import asdict, replace

    spec = _macro()
    assert _measured().normal_min_period is None and _measured().carry_time is None
    old = asdict(_measured())
    del old["normal_min_period"], old["carry_time"]
    assert (
        load_report(_report(tmp_path, spec, corners={"typical": old}), spec)["typical"]
        == _measured()
    )
    split = replace(
        _measured(), min_period=900.0, normal_min_period=400.0, carry_time=1200.0
    )
    path = _report(tmp_path, spec, corners={"typical": asdict(split)})
    loaded = load_report(path, spec)["typical"]
    assert (loaded.normal_min_period, loaded.carry_time) == (400.0, 1200.0)


def test_idle_clock_energy_leaves_the_leakage_out(tmp_path: Path, monkeypatch):
    """A CE-low cycle's supply energy is its edges' plus leakage over the
    period: the run at twice the period takes the leakage back out."""
    from dataclasses import replace
    from types import SimpleNamespace

    import chipforge_asap7.devices.rom_timing as rt

    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        flow_through=True,
        edge_pins=True,
        ce_paced=True,
    )
    edges_pj, leakage_uw = 0.0009, 2.5
    runs = []

    def fake(spec, corner, osdi, out, *, low, high, enabled, **kw):
        runs.append((low, high, enabled, kw["loads_ff"]))
        leak_pj = leakage_uw * (low + high) * 1e-6
        return SimpleNamespace(read_energy_pj=edges_pj + leak_pj)

    monkeypatch.setattr(rt, "measure_energy", fake)
    monkeypatch.setattr(rt, "_energy_paths", lambda spec: None)
    idle = measure_idle_energy(spec, CORNERS["typical"], Path("x.osdi"), tmp_path,
                               low=500.0, high=400.0)  # fmt: skip
    assert idle == pytest.approx(edges_pj)
    assert runs == [(500.0, 400.0, False, (rt.NOMINAL_LOAD_FF,)),
                    (1000.0, 800.0, False, (rt.NOMINAL_LOAD_FF,))]  # fmt: skip
    with pytest.raises(ValueError, match="chip_enable"):
        measure_idle_energy(replace(spec, ce_paced=False, chip_enable=False),
                            CORNERS["typical"], Path("x.osdi"), tmp_path)  # fmt: skip


@pytest.mark.parametrize(
    ("words", "bits", "mux", "flow_through"),
    [
        (64, 16, 2, True),
        (64, 16, 2, False),
        (128, 16, 8, True),
        (128, 16, 8, False),
    ],
    ids=["64x16_m2_ft", "64x16_m2_reg", "128x16_m8_ft", "128x16_m8_reg"],
)
def test_chip_enable_three_cycle_read_inhibit_and_mid_phase_immunity(
    words: int, bits: int, mux: int, flow_through: bool, tmp_path: Path
):
    """BSIM-CMG 107 ngspice verification of CE: (1, 0, 1) across TT/FF/SS:
    - Cycle 0 (CE=1): reads word `a` (1), ignoring mid-phase CE falling after hold.
    - Cycle 1 (CE=0 with changing A + mid-phase CE 0->1 toggle after hold):
      inhibits PRECH_SELN/EVAL/SAMPLE and holds Q steady on both banks.
    - Cycle 2 (CE=1): reads word `b` (0) cleanly across TT/FF/SS."""
    from concurrent.futures import ThreadPoolExecutor

    osdi = _spice()
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1), strap_every=64),
        mux=mux,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    wl_bits = spec.wl_address_bits
    a = 0
    x = (1 << wl_bits) | max(0, spec.wl_words - 2)
    b = words - 1
    reads = (a, x, b)
    ce_reads = (1, 0, 1)
    expected = (1, 1, 0)
    top_bit = spec.bot_bits

    # Program bit 0 and top_bit to 1 in word `a`, and 0 in both `x` and `b`
    # so an uninhibited Cycle 1 would flip Q from 1 to 0!
    sites = [
        (w, bit)
        for w in range(words)
        for bit in range(bits)
        if not (bit in (0, top_bit) and w in (x, b))
    ]
    path = read_path(spec, sites, reads, (0, top_bit))
    watch = ["Q[0]", f"Q[{top_bit}]", "PRECH_SELN", "EVAL", "SAMPLE"]

    def _check_corner(cname: str) -> None:
        corner = CORNERS[cname]
        half_p = 1200.0 if cname == "slow" else 900.0
        # ce_hold=100 ps flips CE mid-phase in every cycle (including 0->1 during
        # Cycle 1 while CLK=1 in flow_through or CLK=0 in two-phase register mode).
        stim = Stimulus(
            reads,
            low=half_p,
            high=half_p,
            edge=flow_through,
            ce_reads=ce_reads,
            ce_hold=100.0,
        )
        w = simulate(spec, path, stim, corner, osdi, watch, tmp_path / cname)

        for q_net in ("Q[0]", f"Q[{top_bit}]"):
            assert read_errors(w, stim, expected, net=q_net) == [], (cname, q_net)
            for k, want in enumerate(expected):
                when = stim.stop if k + 1 == len(expected) else stim.rise(k + 1)
                vq = w.at(q_net, when) / w.vdd
                if want:
                    assert vq >= 0.90, (cname, q_net, k, vq)
                else:
                    assert vq <= 0.10, (cname, q_net, k, vq)

        # Cycle 0 and Cycle 2 fire PRECH_SELN↓, EVAL↑, SAMPLE↑; Cycle 1 is 100% quiet.
        edge_fn = stim.rise if flow_through else stim.fall
        for cyc in (0, 2):
            t0, t1 = edge_fn(cyc), edge_fn(cyc + 1)
            assert w.crossing("PRECH_SELN", t0, t1, rising=False) is not None, (cname, cyc)
            assert w.crossing("EVAL", t0, t1, rising=True) is not None, (cname, cyc)
            assert w.crossing("SAMPLE", t0, t1, rising=True) is not None, (cname, cyc)

        inh_t0 = edge_fn(1) - 40.0
        inh_t1 = edge_fn(2) - 40.0
        inh_mask = (w.time >= inh_t0) & (w.time <= inh_t1)
        assert float(np.min(w.traces["PRECH_SELN"][inh_mask])) > 0.90 * w.vdd, cname
        assert float(np.max(w.traces["EVAL"][inh_mask])) < 0.08 * w.vdd, cname
        assert float(np.max(w.traces["SAMPLE"][inh_mask])) < 0.08 * w.vdd, cname
        for q_net in ("Q[0]", f"Q[{top_bit}]"):
            assert float(np.min(w.traces[q_net][inh_mask])) >= 0.90 * w.vdd, (cname, q_net)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_check_corner, c) for c in ("typical", "fast", "slow")]
        for f in futs:
            f.result()


def test_chip_enable_characterize_corner_and_disabled_read_energy(tmp_path: Path):
    """characterize_corner extracts finite ce_setup, ce_hold, and ce_cap;
    measure_leakage biases CE=0 across TT/FF/SS; and disabled-read (CE=0) dynamic
    energy on selective_precharge=True is < 5% of an active (CE=1) read."""
    import math

    osdi = _spice()
    corner = CORNERS["typical"]

    for ft in (True, False):
        spec64 = RomDecoderSpec(
            RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
            mux=2,
            banks=2,
            flow_through=ft,
            register=not ft,
            edge_pins=True,
            selective_precharge=True,
            chip_enable=True,
            m5_mesh=True,
        )
        ct = characterize_corner(
            spec64,
            corner,
            osdi,
            tmp_path / f"char64_ft{int(ft)}",
            jobs=12,
            resolution=40.0,
        )
        assert ct.ce_cap is not None and math.isfinite(ct.ce_cap) and 0.2 < ct.ce_cap < 5.0
        # An edge with CE low switches CLKB and CR alone, leakage left out.
        assert ct.idle_clk_energy_pj is not None and ct.clk_energy_pj is not None
        assert 0.0 < ct.idle_clk_energy_pj < 0.05 * ct.clk_energy_pj
        assert ct.ce_setup is not None and math.isfinite(ct.ce_setup)
        assert ct.ce_hold is not None and math.isfinite(ct.ce_hold)
        assert -100.0 < ct.ce_setup < 150.0
        assert -80.0 < ct.ce_hold < 150.0
        assert ct.read_energy_pj is not None and ct.read_energy_pj > 0.05

        e_dis64 = measure_energy(
            spec64,
            corner,
            osdi,
            tmp_path / f"dis64_ft{int(ft)}",
            low=800.0,
            high=800.0,
            loads_ff=(1.0,),
            jobs=4,
            enabled=False,
        )
        ratio64 = e_dis64.read_energy_pj / ct.read_energy_pj
        assert ratio64 < 0.05, (
            f"64x16 ft={ft}: disabled={e_dis64.read_energy_pj:.5f} pJ vs "
            f"active={ct.read_energy_pj:.5f} pJ ({ratio64 * 100:.2f}%)"
        )

    # Verify 128x16 M=8 b=2 disabled-read (< 5% of active) and TT/FF/SS CE=0 leakage.
    for ft in (True, False):
        spec128 = RomDecoderSpec(
            RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
            mux=8,
            banks=2,
            flow_through=ft,
            register=not ft,
            edge_pins=True,
            selective_precharge=True,
            chip_enable=True,
            m5_mesh=True,
        )
        low_p = 1100.0 if not ft else 900.0
        e_act128 = measure_energy(
            spec128,
            corner,
            osdi,
            tmp_path / f"act128_ft{int(ft)}",
            low=low_p,
            high=900.0,
            loads_ff=(1.0,),
            jobs=4,
            enabled=True,
        )
        e_dis128 = measure_energy(
            spec128,
            corner,
            osdi,
            tmp_path / f"dis128_ft{int(ft)}",
            low=low_p,
            high=900.0,
            loads_ff=(1.0,),
            jobs=4,
            enabled=False,
        )
        ratio128 = e_dis128.read_energy_pj / e_act128.read_energy_pj
        assert ratio128 < 0.05, (
            f"128x16 M=8 ft={ft}: disabled={e_dis128.read_energy_pj:.5f} pJ vs "
            f"active={e_act128.read_energy_pj:.5f} pJ ({ratio128 * 100:.2f}%)"
        )

    spec128_ft = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    leaks_ce = {
        c: measure_leakage(spec128_ft, CORNERS[c], osdi, tmp_path / f"lk_ce_{c}", jobs=4)
        for c in ("typical", "fast", "slow")
    }
    assert 0 < leaks_ce["fast"] < leaks_ce["typical"] < leaks_ce["slow"]

    # Confirm chip_enable=False leaves CornerTiming CE fields None.
    spec_no_ce = RomDecoderSpec(
        RomArraySpec(16, 4),
        flow_through=True,
        edge_pins=True,
        chip_enable=False,
    )
    ct_no_ce = characterize_corner(
        spec_no_ce, corner, osdi, tmp_path / "char_no_ce", jobs=12, resolution=50.0
    )
    assert ct_no_ce.ce_cap is None
    assert ct_no_ce.ce_setup is None
    assert ct_no_ce.ce_hold is None
    assert ct_no_ce.idle_clk_energy_pj is None


def test_idle_clock_energy_matches_its_estimate_in_spice(tmp_path: Path):
    """A paced macro's CE-low clock cycle, leakage left out, is near the
    estimate's CLKB and CR charge and a sliver of a read's clock energy."""
    osdi = _spice()
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        flow_through=True,
        edge_pins=True,
        ce_paced=True,
    )
    est = estimate_timing(spec).at("typical")
    idle = measure_idle_energy(
        spec, CORNERS["typical"], osdi, tmp_path, low=400.0, high=400.0, jobs=6
    )
    # 64x16 TT: 0.60 fJ measured, 0.88 fJ estimated, 65 fJ a read's clock.
    assert 0.5 * est.idle_clk_energy_pj < idle < 2.0 * est.idle_clk_energy_pj
    assert idle < 0.02 * est.clk_energy_pj


# ── Wave 2A: Row-0 replica, periph_vt, and skew_sense SPICE verification ─────
def test_row0_replica_ready_ladder_and_periph_vt_models():
    """Lockstep verification of replica placement, READY M5 RC ladder,
    phys_bit_of indexing, mixed-Vt periphery/RVT-array/RVT-PL* models, and
    skew_sense NMOS tapering."""
    spec = RomDecoderSpec(
        RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    lane = spec.sense_lane
    top_lane = spec.top_sense_lane
    assert spec.replica_bit == spec.bot_phys_data_bits
    assert lane.replica_row == lane.rows - 1
    assert lane.data_phys_offset == 0
    assert lane.phys_bit_of(0, 0) == 0
    assert lane.phys_bit_of(0, 7) == 7
    assert top_lane.phys_bit_of(0, 0) == 0

    top_bit = spec.bot_bits
    sites = read_sites(spec)
    a, b = read_words(spec)
    path = read_path(spec, sites, (a, b), (0, top_bit))
    names = {d.name for d in path.devices}
    assert f"MAL_W0_B{spec.replica_bit}" in names
    for w in range(spec.mux):
        assert f"MAL_W0_B{lane.phys_bit_of(0, w)}" in names
        assert f"MATL_W0_B{top_lane.phys_bit_of(0, w)}" in names

    # READY ladder places replica leaf at step 0 ("READY") and controller at step 4 ("READY@4"),
    # and wire_estimates reflects the compact top-row-to-channel M5 riser height (~0.9 um).
    rc, devs, _ = _ladders(spec, path)
    rc_nodes = {n for _, na, nb, _ in rc for n in (na, nb)}
    assert "READY" in rc_nodes and "READY@4" in rc_nodes
    rep = lane.replica_leaf
    rep_ready_nets = {
        n
        for d in devs
        if d.name.endswith(f"_B{rep}") and d.name.startswith("MS_")
        for n in (d.drain, d.gate, d.source)
        if n.startswith("READY")
    }
    ctrl_ready_nets = {
        d.gate for d in devs if d.name.startswith("MC_") and d.gate.startswith("READY")
    }
    assert rep_ready_nets == {"READY"}
    assert ctrl_ready_nets == {"READY@4"}
    r_ready, _ = wire_estimates(spec)[r"READY"]
    assert 0 < r_ready < 2000.0

    # Mixed-Vt model integrity: bitcell array, PL* delay chain, and skewed sense
    # NAND2 NMOS stay strictly RVT while peripheral logic uses LVT.
    by_name = {d.name: d for d in path.devices}
    assert all(
        d.model == "nmos_rvt" for d in path.devices if d.name.startswith("MA")
    )
    pl_devs = [
        d for d in path.devices if d.name.startswith("MC_") and "_PL" in d.name
    ]
    assert pl_devs and all(d.model.endswith("_rvt") for d in pl_devs)
    assert by_name["MS_MNA_B0"].model == "nmos_rvt" and by_name["MS_MNA_B0"].fins == 4
    assert by_name["MS_MNB_B0"].model == "nmos_rvt" and by_name["MS_MNB_B0"].fins == 4
    assert by_name["MS_MPA_B0"].model == "pmos_lvt" and by_name["MS_MPA_B0"].fins == 12
    assert by_name["MS_MPB_B0"].model == "pmos_lvt" and by_name["MS_MPB_B0"].fins == 12
    assert any(
        d.name.startswith("MC_") and "_SAMPLE_" in d.name and d.model.endswith("_lvt")
        for d in path.devices
    )
    assert any(
        d.name.startswith("MDW0_") and d.model.endswith("_lvt") for d in path.devices
    )

    # circuit_digest distinguishes periph_vt and skew_sense variants.
    base_kw = {
        "array": RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        "mux": 2,
        "banks": 2,
        "flow_through": True,
        "edge_pins": True,
    }
    digests = {
        circuit_digest(RomDecoderSpec(**base_kw, periph_vt=pvt, skew_sense=sk))
        for pvt, sk in [(None, False), ("lvt", False), ("lvt", True), ("slvt", True)]
    }
    assert len(digests) == 4


@pytest.mark.parametrize(
    ("words", "bits", "mux", "periph_vt", "flow_through", "selective_precharge"),
    [
        (64, 16, 2, "lvt", True, False),
        (64, 16, 2, "slvt", True, True),
        (64, 16, 2, "lvt", False, False),
        (64, 16, 2, "slvt", False, True),
        (128, 16, 8, "lvt", True, False),
        (128, 16, 8, "slvt", True, True),
        (128, 16, 8, "lvt", False, False),
        (128, 16, 8, "slvt", False, True),
    ],
    ids=[
        "64x16_m2_lvt_sk_g_ft",
        "64x16_m2_slvt_sk_s_ft",
        "64x16_m2_lvt_sk_g_reg",
        "64x16_m2_slvt_sk_s_reg",
        "128x16_m8_lvt_sk_g_ft",
        "128x16_m8_slvt_sk_s_ft",
        "128x16_m8_lvt_sk_g_reg",
        "128x16_m8_slvt_sk_s_reg",
    ],
)
def test_periph_vt_and_skew_sense_reads_and_ff_125c_noise_margin(
    words: int,
    bits: int,
    mux: int,
    periph_vt: str,
    flow_through: bool,
    selective_precharge: bool,
    tmp_path: Path,
):
    """64x16 M=2 b=2 and 128x16 M=8 b=2 with periph_vt=lvt/slvt and skew_sense=True
    (flow_through and register+keeper, global and selective precharge) pass
    TT/FF/SS functional reads and FF 125C read-0 sense noise margin."""
    from concurrent.futures import ThreadPoolExecutor

    osdi = _spice()
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1), strap_every=64),
        mux=mux,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        keeper=not flow_through,
        selective_precharge=selective_precharge,
        edge_pins=True,
        periph_vt=periph_vt,
        skew_sense=True,
    )
    a, b = read_words(spec)
    reads = (a, b, a)
    expected = (1, 0, 1)
    top_bit = spec.bot_bits
    wl_b = b & (spec.wl_words - 1)
    sites = [
        (w, bit)
        for w in range(words)
        for bit in range(bits)
        if not (bit in (0, top_bit) and w == b)
    ]
    path = read_path(spec, sites, (a, b), (0, top_bit))
    watch = ["Q[0]", f"Q[{top_bit}]", "D<0>", f"WL<{wl_b}>", "SAMPLE@4"]
    corners = {
        "typical": CORNERS["typical"],
        "fast": CORNERS["fast"],
        "slow": CORNERS["slow"],
        "fast_hot": RomCorner("fast_hot", "7nm_FF_160803.pm", 0.77, 125.0),
    }

    def _check(cname: str) -> None:
        corner = corners[cname]
        half_p = 1200.0 if cname == "slow" else 900.0
        stim = Stimulus(reads, low=half_p, high=half_p, edge=flow_through)
        w = simulate(spec, path, stim, corner, osdi, watch, tmp_path / cname)
        for q_net in ("Q[0]", f"Q[{top_bit}]"):
            assert read_errors(w, stim, expected, net=q_net) == [], (cname, q_net)
            for k, want in enumerate(expected):
                when = stim.stop if k + 1 == len(expected) else stim.rise(k + 1)
                vq = w.at(q_net, when) / w.vdd
                if want:
                    assert vq >= 0.90, (cname, q_net, k, vq)
                else:
                    assert vq <= 0.10, (cname, q_net, k, vq)

        if cname == "fast_hot":
            # Verify skewed sense NAND2 read-0 noise margin at FF 0.77V 125C:
            # from WL<b> rising until SAMPLE opens the latch, D<0> stays well
            # below the sense trip point despite worst-case bitline leakage.
            t0 = stim.rise(1) if flow_through else stim.fall(1)
            t1 = stim.rise(2) if flow_through else stim.fall(2)
            t_wl = w.crossing(f"WL<{wl_b}>", t0, t1, rising=True, level=0.5)
            assert t_wl is not None, (cname, t0, t1)
            t_smp = w.crossing("SAMPLE@4", t_wl, t1, rising=True, level=0.5)
            assert t_smp is not None, (cname, t_wl, t1)
            mask = (w.time >= t_wl) & (w.time <= t_smp)
            d0_peak = float(np.max(w.traces["D<0>"][mask])) / w.vdd
            assert d0_peak < 0.15, (
                f"FF 125C read-0 D<0> noise peak {d0_peak:.3f} VDD >= 0.15"
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_check, c) for c in corners]
        for f in futs:
            f.result()


def test_periph_vt_skew_sense_ss_speedup_energy_leakage_and_characterize(
    tmp_path: Path,
):
    """periph_vt='lvt' + skew_sense=True is measurably faster than RVT baseline
    on 128x16 f1 M=8 b=2 in SS SPICE; leakage scales cleanly (RVT < LVT < SLVT)
    and matches flat DC OP; energy and characterize_corner complete cleanly."""
    from concurrent.futures import ThreadPoolExecutor

    osdi = _spice()
    ss = CORNERS["slow"]
    tt = CORNERS["typical"]
    ff_hot = RomCorner("fast_hot", "7nm_FF_160803.pm", 0.77, 125.0)

    def _spec128(pvt: str | None, sk: bool) -> RomDecoderSpec:
        return RomDecoderSpec(
            RomArraySpec(128, 16, RomBitcellSpec(fins=1), strap_every=64),
            mux=8,
            banks=2,
            flow_through=True,
            edge_pins=True,
            periph_vt=pvt,
            skew_sense=sk,
        )

    specs = {
        "rvt": _spec128(None, False),
        "lvt_sk": _spec128("lvt", True),
        "slvt_sk": _spec128("slvt", True),
    }

    def _measure_ss_clk_q(tag: str, sp: RomDecoderSpec) -> tuple[str, float, float]:
        a, b = read_words(sp)
        path = read_path(sp, read_sites(sp), (a, b), (0,))
        stim = Stimulus((a, b, a), low=1200.0, high=1200.0, tail=1200.0, edge=True)
        w = simulate(sp, path, stim, ss, osdi, ("Q[0]",), tmp_path / f"ss_{tag}")
        assert read_errors(w, stim, (1, 0, 1)) == [], tag
        settle = stim.slew / 2
        r_d, _ = _edge(w, stim.rise(2) + settle, stim.stop, rising=True)
        f_d, _ = _edge(w, stim.rise(1) + settle, stim.rise(2), rising=False)
        assert r_d is not None and f_d is not None
        return tag, r_d, f_d

    with ThreadPoolExecutor(max_workers=3) as pool:
        clkq_res = {
            tag: (r_d, f_d)
            for tag, r_d, f_d in pool.map(
                lambda kv: _measure_ss_clk_q(kv[0], kv[1]), specs.items()
            )
        }

    rvt_worst = max(clkq_res["rvt"])
    lvt_worst = max(clkq_res["lvt_sk"])
    slvt_worst = max(clkq_res["slvt_sk"])
    assert lvt_worst < rvt_worst * 0.90, (
        f"expected lvt+sk SS clk_q ({lvt_worst:.1f} ps) < 0.90 * rvt ({rvt_worst:.1f} ps)"
    )
    assert slvt_worst < lvt_worst, (
        f"expected slvt+sk SS clk_q ({slvt_worst:.1f} ps) < lvt+sk ({lvt_worst:.1f} ps)"
    )

    # Leakage ordering across periph_vt at TT 25C and FF 125C.
    for cname, corner in (("tt25", tt), ("ff125", ff_hot)):
        lks = {
            tag: measure_leakage(
                sp, corner, osdi, tmp_path / f"lk_{cname}_{tag}", jobs=4
            )
            for tag, sp in specs.items()
        }
        assert 0.0 < lks["rvt"] < lks["lvt_sk"] < lks["slvt_sk"], (cname, lks)

    # Block vs flat leakage agreement on 16x4 with periph_vt="lvt", skew_sense=True.
    sp16 = RomDecoderSpec(
        RomArraySpec(16, 4),
        flow_through=True,
        edge_pins=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    lk_blk = measure_leakage(sp16, tt, osdi, tmp_path / "lk16_blk", jobs=4)
    sites16 = [(w, b) for w in range(16) for b in range(4) if (w + b) % 2 == 0]
    flat16 = [
        d
        for d in rom_macro_devices(sp16, sites16)
        if not d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO"))
        and not d.gate.endswith("_EDGE_G")
    ]
    fixed16 = {
        "CLK": 0.0,
        "RESETN": 1.0,
        **{f"A[{i}]": 0.0 for i in range(sp16.address_bits)},
    }
    ns16: dict[str, float] = {
        "PRECHN": 0.0,
        "EVAL": 0.0,
        "SAMPLE": 0.0,
        "READY": 0.0,
        "C_REQ": 0.0,
        "C_REQB": 1.0,
        "C_SET": 0.0,
        "C_ARMED": 1.0,
        f"BLL<{sp16.replica_bit}>": 1.0,
        f"BLR<{sp16.replica_bit}>": 1.0,
    }
    for b in range(4):
        v = float(b % 2)
        pb = sp16.sense_lane.phys_bit_of(b)
        ns16.update(
            {
                f"S_LX{b}": v,
                f"S_LY{b}": 1.0 - v,
                f"S_LQ{b}": v,
                f"Q[{b}]": v,
                f"D<{b}>": 0.0,
                f"BLL<{pb}>": 1.0,
                f"BLR<{pb}>": 1.0,
            }
        )
    lk_flat = (
        _op_block_nw(flat16, fixed16, tt, osdi, tmp_path / "lk16_flat", nodesets=ns16)
        / 1000.0
    )
    assert abs(lk_blk - lk_flat) / lk_flat < 0.10, (lk_blk, lk_flat)

    # characterize_corner (including measure_energy + measure_leakage) on
    # 64x16 f1 M=2 b=2 with periph_vt="lvt", skew_sense=True, selective_precharge=True.
    sp64 = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    ct = characterize_corner(
        sp64, tt, osdi, tmp_path / "char64_lvt_sk", jobs=8, resolution=40.0
    )
    assert ct.clk_q_rise[0] > 0 and ct.clk_q_fall[0] > 0
    assert ct.min_period is not None and ct.min_period > 0
    assert ct.read_energy_pj is not None and ct.read_energy_pj > 0
    assert ct.leakage_uw is not None and ct.leakage_uw > 0


def test_report_rejects_other_wire_corner(tmp_path, monkeypatch):
    from chipforge_asap7.devices import rom_timing

    spec = _macro()
    report = _report(tmp_path, spec)
    monkeypatch.setitem(rom_timing.OHM_PER_UM, "M2", rom_timing.OHM_PER_UM["M2"] + 1)
    with pytest.raises(ValueError, match="different circuit"):
        load_report(report, spec)
