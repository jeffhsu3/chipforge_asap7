"""Opt-in wide M3 on the sequential ROM's two branches and acknowledgement."""

from dataclasses import replace

import gdspy
import pytest

from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec
from chipforge_asap7.devices import rom_m3, rom_timing
from chipforge_asap7.devices.rom_bitcell import STRAP_WL_Y, RomArraySpec
from chipforge_asap7.devices.rom_decoder import build_rom
from chipforge_asap7.devices.rom_search import rom_metrics
from chipforge_asap7.devices.rom_search import rom_timing as timing


def macro(**options):
    return replace(
        nor_rom_spec(
            256,
            24,
            column_mux=4,
            banks=2,
            fins=1,
            strap_every=64,
            sequential=True,
            ce_paced=True,
            selective_precharge=False,
            control_inset_cpp=48,
            periph_vt="lvt",
            skew_sense=True,
            **options,
        ),
        driver_fins=(6, 6),
        driver_fingers=4,
    )


def test_wide_routes_are_opt_in_and_have_distinct_layout_and_timing_identities():
    base = macro()
    assert base == macro(wordline_m3=18, sample_m3=18)
    wl = macro(wordline_m3=36)
    sample = macro(sample_m3=36)
    wide = macro(wordline_m3=36, sample_m3=36)
    variants = [base, wl, sample, wide]
    assert len({s.macro_name for s in variants}) == 4
    assert "_wl36" in wl.macro_name and "_smp36" in sample.macro_name
    assert len({rom_timing.circuit_digest(s) for s in variants}) == 4
    assert rom_metrics(base).area_um2 == rom_metrics(wide).area_um2


@pytest.mark.slow
def test_wide_routes_shorten_the_large_sequential_read():
    small = macro()
    base = replace(
        small,
        array=replace(small.array, words=4096, bits=355),
        control_inset_cpp=57,
        shift_delay=None,
        done_delay=None,
    )
    wide = replace(base, array=replace(base.array, wordline_m3=36), sample_m3=36)
    assert rom_metrics(base).area_um2 == rom_metrics(wide).area_um2
    assert timing(wide).normal_read_interval < timing(base).normal_read_interval


def test_wordline_necks_at_every_strap_including_after_intermediate_taps():
    array = RomArraySpec(32, 710, strap_every=64, wordline_m3=36)
    assert array.mid_tap_ys
    spans = array.wide_wordline_spans
    assert len(spans) == array.straps
    assert all(
        lo == y + STRAP_WL_Y + 27
        for (lo, _), y in zip(spans, array.strap_ys, strict=True)
    )
    assert all(
        hi == y + STRAP_WL_Y - 27
        for (_, hi), y in zip(spans[:-1], array.strap_ys[1:], strict=True)
    )
    assert 0 < rom_m3.wordline_um(array) < array.height / 1000


def test_both_sample_branches_and_the_feedback_use_the_drawn_width(boxes_on):
    spec = macro(wordline_m3=36, sample_m3=36)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    cell = build_rom(spec, lib=lib)
    boxes = set(boxes_on(cell, "M3"))
    for lane in (spec.sense_lane, spec.top_sense_lane):
        spans = spec.wide_sample_spans(lane)
        assert spans
        for lo, hi in spans:
            assert (lane.sample_x - 18, lo, lane.sample_x + 18, hi) in boxes
    x = spec.sense_lane.sense_x
    lo, hi = spec.wide_ack_span
    assert (x - 18, lo, x + 18, hi) in boxes


def test_wide_rc_changes_both_branches_and_ack_only_where_drawn():
    base = macro()
    wide = macro(wordline_m3=36, sample_m3=36)
    narrow_rc, wide_rc = map(rom_timing.wire_estimates, (base, wide))
    for net in (r"WL<\d+>", "SAMPLE"):
        assert wide_rc[net][0] < narrow_rc[net][0]
        assert wide_rc[net][1] > narrow_rc[net][1]
    assert narrow_rc["PRECHN"] == wide_rc["PRECHN"]
    for net in ("WL", "SAMPLE"):
        old, new = (rom_timing._bridge_rc(s)[net] for s in (base, wide))
        assert old[:2] == new[:2]
        assert new[2] < old[2] and new[3] > old[3]

    def ack(s):
        path = rom_timing.read_path(s, rom_timing.read_sites(s), (0, 1, 2), (0,))
        rc, _, _ = rom_timing._ladders(s, path)
        return {
            k: float(v.removesuffix("f"))
            for k, _, _, v in rc
            if k in ("RACK0", "CACK0")
        }

    old, new = ack(base), ack(wide)
    assert new["RACK0"] < old["RACK0"] and new["CACK0"] > old["CACK0"]


def test_reject_unsupported_widths_and_missing_ack():
    with pytest.raises(ValueError, match="wordline_m3"):
        macro(wordline_m3=54)
    with pytest.raises(ValueError, match="sample_m3"):
        macro(sample_m3=27)
    with pytest.raises(ValueError, match="wide SAMPLE"):
        nor_rom_spec(64, 16, sequential=True, column_mux=1, sample_m3=36)


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "inset", "group"),
    [(4096, 355, 4, 2, 57, 32), (2048, 355, 2, 1, 50, 16), (4096, 532, 2, 1, 54, 16)],
)
def test_dense_walk_limits_reach_the_liberty(words, bits, mux, banks, inset, group):
    from chipforge_asap7.devices.rom_views import (
        estimate_timing,
        liberty_timing,
        rom_macro_liberty,
    )

    spec = nor_rom_spec(
        words,
        bits,
        column_mux=mux,
        banks=banks,
        fins=1,
        strap_every=256 if mux == 4 else 128,
        sequential=True,
        ce_paced=True,
        selective_precharge=False,
        control_inset_cpp=inset,
        wordline_m3=36,
        sample_m3=36,
    )
    estimate = estimate_timing(spec)
    assert estimate.walks
    slow = liberty_timing(spec, "slow", estimate)
    assert slow.carry_period == group
    assert slow.clk_q < slow.normal_read_interval < slow.read_interval
    assert slow.edge_period == slow.normal_read_interval
    if group == 32:
        assert slow.period_for(1, carry_spacing_cycles=3) <= 2000
    text = rom_macro_liberty(spec, "WALK", "slow", 100.0, estimate)
    assert f"rom_normal_read_interval : {slow.normal_read_interval:.2f};" in text
    assert f"rom_read_interval : {slow.read_interval:.2f};" in text
    assert f"rom_carry_period : {group:.2f};" in text
    assert f"min_pulse_width_high : {slow.min_high:.2f};" in text
    assert not estimate_timing(spec, calibration=None).walks
    assert not estimate_timing(replace(spec, done_delay=7)).walks
