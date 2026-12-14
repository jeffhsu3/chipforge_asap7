"""The estimated Liberty calibrated to SPICE: `TimingCalibration`, its fit
(`rom_calibration`) and the anchors it is fitted to."""

from __future__ import annotations

from dataclasses import replace

import pytest

from chipforge_asap7.devices import (
    RomArraySpec,
    RomBitcellSpec,
    RomDecoderSpec,
    rom_views,
)
from chipforge_asap7.devices.rom_calibration import (
    ANCHORS_PATH,
    GUARD,
    anchor_spec,
    fit_calibration,
    format_calibration,
    load_anchors,
    measured_limits,
    raw_limits,
)
from chipforge_asap7.devices.rom_views import (
    CALIBRATED_DELAYS,
    CORNERS,
    MARGIN,
    TimingCalibration,
    calibration_family,
    estimate_timing,
    estimated_pin_columns,
    liberty_timing,
    rom_macro_liberty,
)

CAL = TimingCalibration(
    "test-cal",
    {
        ("edge_flow_through/mux1", "typical", "clk_q"): 1.4,
        ("edge_flow_through/mux1", "typical", "period"): 1.2,
        ("edge_flow_through/mux1", "slow", "clk_q"): 2.0,
        ("edge_flow_through/mux1", "slow", "period"): 1.8,
        ("two_phase/mux1", "typical", "clk_q"): 1.3,
        ("two_phase/mux1", "typical", "period"): 1.3,
    },
    sel_prech_scale=0.5,
    anchored={"edge_flow_through/mux1": (64, 512, 8, 16)},
)


def _spec(words: int = 64, bits: int = 8, **kw) -> RomDecoderSpec:
    kw.setdefault("flow_through", True)
    return RomDecoderSpec(
        RomArraySpec(words, bits, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        edge_pins=True,
        **kw,
    )


@pytest.fixture(scope="module")
def ft():
    return _spec()


@pytest.mark.parametrize("sequential", [False, True], ids=["addressed", "sequential"])
def test_a_calibration_replaces_the_margin_on_the_read_delays_only(sequential):
    spec = _spec(sequential=sequential)
    plain = estimate_timing(spec, calibration=None)
    cal = estimate_timing(spec, calibration=CAL)
    for key, scale in CALIBRATED_DELAYS.items():
        if key == "normal_min_period" and not sequential:
            # Only a sequential macro has a read that carries to tell it from.
            assert plain.normal_min_period is None and cal.normal_min_period is None
            continue
        want = {"clk_q": 1.4, "period": 1.2}[scale]
        assert getattr(cal, key) == pytest.approx(getattr(plain, key) / MARGIN * want)
    assert (cal.setup, cal.hold) == (plain.setup, plain.hold)
    assert (cal.calibration, cal.extrapolated) == ("test-cal", False)
    assert plain.calibration is None and plain.read_scales is None


def test_each_corner_takes_its_own_scale(ft):
    cal = estimate_timing(ft, calibration=CAL)
    raw, raw_q = cal.min_period / 1.2, cal.clk_q / 1.4
    assert cal.at("slow").min_period == pytest.approx(raw * 1.8)
    assert cal.at("slow").clk_q == pytest.approx(raw_q * 2.0)
    assert cal.at("slow").slew == pytest.approx(cal.slew / 1.4 * 2.0)
    # A corner the calibration has no scale for keeps `CORNERS`' ratio.
    assert cal.at("fast").min_period == pytest.approx(raw * 1.2 * CORNERS["fast"][1])
    assert cal.at("fast").clk_q == pytest.approx(raw_q * 1.4 * CORNERS["fast"][1])
    # Setup and hold still scale as before.
    assert cal.at("slow").setup == pytest.approx(max(cal.setup * CORNERS["slow"][1], 0))


def test_mux1_and_muxed_macros_take_their_own_scales(ft):
    """One scale doesn't fit both: SPICE has the estimate optimistic for a
    shallow mux-1 macro and pessimistic for a deep muxed one."""
    muxed = _spec(256, 16, mux=2)
    assert calibration_family(ft) == "edge_flow_through/mux1"
    assert calibration_family(muxed) == "edge_flow_through/muxed"
    assert calibration_family(_spec(flow_through=False, register=True)) == (
        "two_phase/mux1"
    )
    assert calibration_family(_spec(flow_through=False)) is None
    both = replace(
        CAL,
        delay_scale={
            **CAL.delay_scale,
            ("edge_flow_through/muxed", "typical", "clk_q"): 1.1,
            ("edge_flow_through/muxed", "typical", "period"): 1.0,
        },
        anchored={**CAL.anchored, "edge_flow_through/muxed": (256, 256, 16, 16)},
    )
    plain = estimate_timing(muxed, calibration=None)
    cal = estimate_timing(muxed, calibration=both)
    assert cal.min_period == pytest.approx(plain.min_period / MARGIN * 1.0)
    assert cal.clk_q == pytest.approx(plain.clk_q / MARGIN * 1.1)
    assert not cal.extrapolated
    # A family the calibration has no scale for keeps the margin.
    assert estimate_timing(muxed, calibration=CAL) == plain


def test_a_macro_outside_the_anchors_is_extrapolated(ft):
    inside = estimate_timing(ft, calibration=CAL)
    wide = _spec(bits=32)
    outside = estimate_timing(wide, calibration=CAL)
    assert outside.extrapolated and not inside.extrapolated
    plain = estimate_timing(wide, calibration=None)
    assert outside.min_period == pytest.approx(plain.min_period / MARGIN * 1.2 * 1.10)


def test_a_read_the_calibration_does_not_cover_keeps_the_margin():
    two_phase = _spec(flow_through=False, register=True, keeper=True)
    cal = estimate_timing(two_phase, calibration=CAL)
    assert cal.calibration == "test-cal"  # two_phase has a typical scale
    assert cal.extrapolated  # but no anchors
    other = replace(
        CAL,
        delay_scale={
            ("edge_flow_through/mux1", "typical", "clk_q"): 1.4,
            ("edge_flow_through/mux1", "typical", "period"): 1.2,
        },
    )
    assert estimate_timing(two_phase, calibration=other) == estimate_timing(
        two_phase, calibration=None
    )


def test_the_selective_precharge_pulse_scales_alone():
    sp = _spec(256, 16, mux=2, selective_precharge=True)
    unit = {("edge_flow_through/muxed", "typical", k): 1.0 for k in ("clk_q", "period")}
    period = {
        k: estimate_timing(
            sp, calibration=TimingCalibration("u", unit, sel_prech_scale=k)
        ).min_period
        for k in (0.0, 0.5, 1.0)
    }
    assert period[0.0] < period[0.5] < period[1.0]
    assert period[0.5] == pytest.approx((period[0.0] + period[1.0]) / 2)
    # Without selective precharge the pulse is not there to scale.
    plain = _spec(256, 16, mux=2)
    a, b = (
        estimate_timing(
            plain, calibration=TimingCalibration("u", unit, sel_prech_scale=k)
        )
        for k in (0.0, 1.0)
    )
    assert a.min_period == b.min_period


def test_the_liberty_and_its_limits_name_the_calibration(ft):
    est = estimate_timing(ft, calibration=CAL)
    limits = liberty_timing(ft, "slow", est)
    assert limits.source == "estimated" and limits.calibration == "test-cal"
    assert limits.report()["calibration"] == "test-cal"
    assert limits.report()["extrapolated"] is False
    text = rom_macro_liberty(ft, "ROM", "slow", 100.0, est)
    assert "calibrated to SPICE (test-cal)" in text
    assert f"min_period : {limits.min_period:.2f};" in text
    plain = liberty_timing(ft, "slow", estimate_timing(ft, calibration=None))
    assert "calibration" not in plain.report()


def test_the_default_calibration_is_the_modules(ft, monkeypatch):
    monkeypatch.setattr(rom_views, "ROM_TIMING_CALIBRATION", CAL)
    assert estimate_timing(ft) == estimate_timing(ft, calibration=CAL)
    monkeypatch.setattr(rom_views, "ROM_TIMING_CALIBRATION", None)
    assert estimate_timing(ft) == estimate_timing(ft, calibration=None)


def test_a_fit_covers_its_anchors_and_reads_back(ft):
    raw = raw_limits(ft)
    anchors = [
        {
            "name": "a",
            "argv": [
                "--array.words", "64", "--array.bits", "8", "--flow-through",
                "--array.bitcell.fins", "1", "--array.strap-every", "64",
            ],
            "macro": ft.macro_name,
            "circuit_sha256": "x",
            "corners": {
                "typical": {
                    "clk_q_ps": raw["clk_q"] * 0.8,
                    "min_period_ps": raw["period"] * 0.9,
                    "min_low_ps": 10.0,
                    "min_high_ps": 10.0,
                },
            },
        }
    ]  # fmt: skip
    assert anchor_spec(anchors[0]["argv"]) == ft
    cal = fit_calibration(anchors)
    # Each limit's measured ratio, the guard and rounding up on top.
    assert cal.delay_scale[
        ("edge_flow_through/mux1", "typical", "clk_q")
    ] == pytest.approx(0.8 * 1.25 * GUARD, abs=1e-3)
    assert cal.delay_scale[
        ("edge_flow_through/mux1", "typical", "period")
    ] == pytest.approx(0.9 * 1.25 * GUARD, abs=1e-3)
    assert cal.sel_prech_scale == 1.0 and cal.anchored == {
        "edge_flow_through/mux1": (64, 64, 8, 8)
    }
    namespace: dict = {"TimingCalibration": TimingCalibration}
    exec(format_calibration(cal), namespace)  # noqa: S102 - our own generated source
    assert namespace["ROM_TIMING_CALIBRATION"] == cal
    est = estimate_timing(ft, estimated_pin_columns(ft), calibration=cal)
    t = liberty_timing(ft, "typical", est)
    want = measured_limits(anchors[0]["corners"]["typical"])
    assert t.required_period >= GUARD * want["period"] - 1e-6
    assert t.clk_q >= GUARD * want["clk_q"] - 1e-6
    with pytest.raises(ValueError, match="builds"):
        fit_calibration([{**anchors[0], "macro": "other"}])


# ── The shipped calibration and its anchors ─────────────────────────────────
needs_anchors = pytest.mark.skipif(
    not ANCHORS_PATH.is_file(), reason="no SPICE anchors fitted yet"
)


@pytest.fixture(scope="module")
def anchors():
    return load_anchors()


@needs_anchors
def test_the_shipped_calibration_bounds_the_fit_of_its_anchors(anchors):
    """The anchors were simulated with M2 and M3 at 168 ohm/um and the estimate
    now takes 133 (`verification.stack.WIRE_OHM_PER_UM`), so a fit of the two
    asks for more than the new wires need.  Until the anchors are measured again
    the shipped scales stay those fitted at 168, up to 4% under that fit."""
    shipped, fit = rom_views.ROM_TIMING_CALIBRATION.delay_scale, fit_calibration(anchors).delay_scale
    assert shipped.keys() == fit.keys()
    for key, scale in shipped.items():
        assert 0.96 * fit[key] <= scale <= fit[key], key


@needs_anchors
def test_every_anchor_ships_a_liberty_at_least_its_measurements(anchors):
    for anchor in anchors["anchors"]:
        spec = anchor_spec(anchor["argv"])
        est = estimate_timing(spec, estimated_pin_columns(spec))
        for corner, measured in anchor["corners"].items():
            want = measured_limits(measured)
            got = liberty_timing(spec, corner, est)
            assert got.calibration == rom_views.ROM_TIMING_CALIBRATION.id
            for key, value in (("clk_q", got.clk_q), ("period", got.required_period)):
                assert value >= want[key], (anchor["name"], corner, key)
