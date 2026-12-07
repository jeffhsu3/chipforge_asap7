"""Choosing a NOR ROM shape for a clock period: `plan_rom_target`.

The plan's numbers are the Liberty the macro would ship (`rom_timing`), so a
plan is only as good as the estimate; these tests check the choice, not the
estimate.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from chipforge_asap7.devices import RomArraySpec, RomBitcellSpec, RomDecoderSpec
from chipforge_asap7.devices.rom_decoder import main
from chipforge_asap7.devices.rom_search import (
    PERIPHERY_UPGRADES,
    RomTargetError,
    max_words_for_target,
    plan_rom_target,
    rom_metrics,
    rom_timing,
)


def _spec(words: int = 256, bits: int = 16, **kw) -> RomDecoderSpec:
    return RomDecoderSpec(
        RomArraySpec(words, bits, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        **kw,
    )


@pytest.fixture(scope="module")
def loose():
    return plan_rom_target(_spec(), 1e6)


def _knobs(spec: RomDecoderSpec) -> tuple:
    return (spec.effective_periph_vt, spec.skew_sense)


def test_a_loose_target_keeps_the_smallest_shape_at_its_own_periphery(loose):
    best = loose.best
    assert best is not None and loose.met
    assert _knobs(best.spec) == ("rvt", False)
    areas = [c.metrics.area_um2 for c in loose.candidates]
    assert best.metrics.area_um2 == pytest.approx(min(areas))
    assert best.timing is not None and best.timing.corner == "slow"
    assert best.timing == rom_timing(best.spec, "slow")


def test_a_tighter_target_upgrades_the_periphery_before_the_shape(loose):
    base = loose.best.timing.required_period
    plan = plan_rom_target(_spec(), base - 1)
    best = plan.best
    assert best is not None
    assert best.timing.required_period <= base - 1
    assert _knobs(best.spec) != ("rvt", False)
    # Same shape if an upgrade of it is enough: upgrades don't change area.
    shape = (best.spec.mux, best.spec.banks, best.spec.array.bitcell.fins)
    if shape == (loose.best.spec.mux, loose.best.spec.banks, 1):
        assert best.metrics.area_um2 == pytest.approx(loose.best.metrics.area_um2)
    # The least upgrade that meets it: every lesser one at this shape misses.
    rank = PERIPHERY_UPGRADES.index(_knobs(best.spec))
    for c in plan.candidates:
        same = (c.spec.mux, c.spec.banks) == (best.spec.mux, best.spec.banks)
        if same and PERIPHERY_UPGRADES.index(_knobs(c.spec)) < rank:
            assert c.timing.required_period > base - 1


def test_an_impossible_target_says_how_close_it_got():
    with pytest.raises(RomTargetError, match="needs") as info:
        plan_rom_target(_spec(), 10.0)
    plan = info.value.plan
    assert not plan.met and plan.fastest is not None
    assert plan.fastest.timing.required_period == min(
        c.timing.required_period for c in plan.candidates
    )
    assert plan.report()["met"] is False


def test_the_plan_is_deterministic_and_parallel_agrees(loose):
    tight = loose.best.timing.required_period - 1
    one = plan_rom_target(_spec(), tight)
    again = plan_rom_target(_spec(), tight)
    pooled = plan_rom_target(_spec(), tight, jobs=4)
    assert one.best.spec == again.best.spec == pooled.best.spec


def test_interface_knobs_never_change():
    base = _spec(chip_enable=True, m5_mesh=True)
    plan = plan_rom_target(base, 1e6)
    for c in plan.candidates:
        s = c.spec
        assert (s.flow_through, s.register, s.keeper, s.chip_enable, s.m5_mesh) == (
            True, False, False, True, True,
        )  # fmt: skip
        assert (s.interleave, s.array.strap_every, s.array.words, s.array.bits) == (
            base.interleave, base.array.strap_every, 256, 16,
        )  # fmt: skip
        assert s.edge_pins


def test_choices_limit_the_shapes():
    plan = plan_rom_target(_spec(), 1e6, muxes=(1,), banks=(1,))
    assert {(c.spec.mux, c.spec.banks) for c in plan.candidates} == {(1, 1)}


def test_a_two_phase_target_counts_its_pulse_widths():
    spec = replace(_spec(), flow_through=False, register=True, keeper=True)
    plan = plan_rom_target(spec, 1e6, muxes=(1,), banks=(1,))
    t = plan.best.timing
    assert t.required_period == max(t.min_period, 2 * t.min_low, 2 * t.min_high)
    assert t.required_period > t.min_period  # 50% duty: the read sets it


def test_max_clk_q_is_a_second_limit(loose):
    t = loose.best.timing
    plan = plan_rom_target(_spec(), 1e6, max_clk_q_ps=t.clk_q - 1)
    assert plan.best.timing.clk_q <= t.clk_q - 1


def test_max_words_halves_until_the_target_is_met():
    spec = _spec(1024, 16)
    t256 = plan_rom_target(_spec(256, 16), 1e6).fastest.timing.required_period
    words = max_words_for_target(spec, t256 + 1)
    assert 256 <= words <= 1024
    assert max_words_for_target(spec, 10.0) == 0


def test_bad_targets_are_refused():
    for kwargs in ({"target_period_ps": 0}, {"target_period_ps": float("nan")}):
        with pytest.raises(ValueError):
            plan_rom_target(_spec(), **kwargs)
    with pytest.raises(ValueError, match="corner"):
        plan_rom_target(_spec(), 1e6, corner="nominal")
    with pytest.raises(ValueError, match="flow_through or register"):
        plan_rom_target(replace(_spec(), flow_through=False), 1e6)


def test_a_target_plan_reports_its_rule_and_geometry(loose):
    report = loose.report()
    assert report["format"] == "chipforge_asap7.rom_target_plan.v1"
    assert report["geometry"]["mux"] == loose.best.spec.mux
    assert "required_period" in report["rule"]
    chosen = [c for c in report["candidates"] if c["cell"] == report["selected"]]
    assert chosen and chosen[0]["timing"]["required_period_ps"] <= 1e6
    assert rom_metrics(loose.best.spec).area_um2 == pytest.approx(
        chosen[0]["envelope"]["area_um2"]
    )


# ── The command line ──────────────────────────────────────────────────────────
_ARGV = [
    "--array.words", "64", "--array.bits", "8", "--array.bitcell.fins", "1",
    "--array.strap-every", "64", "--flow-through", "--jobs", "1",
]  # fmt: skip


def test_plan_only_prints_the_plan_and_builds_nothing(tmp_path, capsys):
    report = tmp_path / "plan.json"
    main([*_ARGV, "--target-period-ps", "100000", "--plan-only",
          "--search-report", str(report)])  # fmt: skip
    out = json.loads(capsys.readouterr().out)
    assert out["met"] is True and out["selected"]
    assert json.loads(report.read_text())["selected"] == out["selected"]
    assert not list(tmp_path.glob("*.gds"))


def test_an_unmet_target_exits_1_with_a_hint(capsys):
    with pytest.raises(SystemExit) as info:
        main([*_ARGV, "--target-period-ps", "10", "--plan-only"])
    assert info.value.code == 1
    captured = capsys.readouterr()
    assert "needs" in captured.err and "words" in captured.err
    assert json.loads(captured.out)["met"] is False


@pytest.mark.parametrize("extra", [["--search"], ["--pack"], ["--auto-size"]])
def test_a_target_does_not_combine_with_search_or_sizing(extra, capsys):
    with pytest.raises(SystemExit) as info:
        main([*_ARGV, "--target-period-ps", "100000", *extra])
    assert info.value.code == 2
    assert "chooses the shape itself" in capsys.readouterr().err


def test_plan_only_needs_a_target(capsys):
    with pytest.raises(SystemExit):
        main([*_ARGV, "--plan-only"])
    assert "--plan-only needs --target-period-ps" in capsys.readouterr().err


def test_a_packaged_target_is_recorded_and_checked(tmp_path):
    out = tmp_path / "pkg"
    main([*_ARGV, "--target-period-ps", "100000", "--package", str(out)])
    manifest = json.loads((out / "manifest.json").read_text())
    target = manifest["target"]
    assert target["met"] is True and target["corner"] == "slow"
    assert target["required_period_ps"] == manifest["timing"]["corners"]["slow"][
        "required_period_ps"
    ]
    assert target["slack_ps"] == pytest.approx(100000 - target["required_period_ps"])
    plan = json.loads((out / "target.json").read_text())
    assert plan["met"] is True
    spec = manifest["spec"]
    assert plan["geometry"]["mux"] == spec["mux"]
    assert plan["geometry"]["banks"] == spec["banks"]
    assert plan["geometry"]["skew-sense"] == spec["skew_sense"]


def test_a_package_that_misses_its_target_fails_after_saving(tmp_path):
    from chipforge_asap7.devices.rom_package import write_rom_package

    out = tmp_path / "pkg"
    assert write_rom_package(_spec(64, 8), [], out, target={"period_ps": 10.0})
    target = json.loads((out / "manifest.json").read_text())["target"]
    assert target["met"] is False and target["slack_ps"] < 0


@pytest.mark.parametrize(
    ("met", "checks", "message"),
    [
        (False, {"drc": "not_run", "lvs": "not_run"}, "over its 100000 ps clock target"),
        (True, {"drc": {"M1.S.1": 2}, "lvs": "passed"}, "ROM physical checks failed"),
        (False, {"drc": {}, "lvs": "timed_out"}, "target; ROM physical checks failed"),
    ],
)
def test_the_exit_says_which_check_failed(tmp_path, monkeypatch, met, checks, message):
    from chipforge_asap7.devices import rom_package

    def fake(spec, sites, out, **kw):
        out.mkdir(parents=True, exist_ok=True)
        target = {"met": met, "required_period_ps": 123456.0, "corner": "slow",
                  "period_ps": 100000.0}  # fmt: skip
        manifest = {"target": target, "artifacts": {"macro": checks}}
        (out / "manifest.json").write_text(json.dumps(manifest))
        return True

    monkeypatch.setattr(rom_package, "write_rom_package", fake)
    with pytest.raises(SystemExit) as info:
        main([*_ARGV, "--target-period-ps", "100000", "--package", str(tmp_path / "p")])
    assert message in str(info.value.code)


def test_shapes_past_the_wordline_cap_are_skipped_unbuilt():
    plan = plan_rom_target(_spec(256, 16), 1e6, max_wordlines=64)
    assert all(256 // c.spec.mux <= 64 for c in plan.candidates)
    assert any("over 64" in r.reason for r in plan.rejected)
    every = plan_rom_target(_spec(256, 16), 1e6, max_wordlines=None)
    assert {c.spec.mux for c in every.candidates} == {1, 2, 4, 8}


def test_selective_precharge_applies_where_the_shape_allows_it():
    plan = plan_rom_target(_spec(256, 16), 1e6, selective_precharge=True, max_wordlines=None)
    by_mux = {c.spec.mux: c.spec.selective_precharge for c in plan.candidates}
    assert by_mux[1] is False  # needs a column mux
    assert any(by_mux[m] for m in (2, 4, 8) if m in by_mux)
