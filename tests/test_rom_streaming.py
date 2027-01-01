"""Physical checks for mixed-threshold, self-timed streaming NOR macros."""

import json
import shutil
from dataclasses import replace
from itertools import product

import pytest

from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
from chipforge_asap7.devices.rom_decoder import RomDecoderSpec
from chipforge_asap7.devices.rom_package import spec_from_record, spec_record
from chipforge_asap7.devices.rom_search import rom_timing
from chipforge_asap7.devices.rom_sequential_sizing import measured_walks, size_candidate
from chipforge_asap7.devices.rom_views import MEASURED_MARGIN


def _paced_bank(array, **options):
    return RomDecoderSpec(
        array,
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        sequential=True,
        ce_paced=True,
        **options,
    )


def test_muxed_rom_holds_evaluation_until_sample_returns():
    """Solve the generated CMOS handoff with independent near and far clocks."""
    for hold in (False, True):
        spec = _paced_bank(
            RomArraySpec(256, 32),
            mux=4,
            hold_eval=hold,
            taper_sample=True,
            compact_latch=hold,
            far_replica=True,
            ready_delay=24,
        )
        # Cut the request and sample latches at their outputs. Precharge
        # has finished and the second pointer clock has not yet started.
        stages = {"DONE", "ERN", "EV0", "EVB", "EVAL", "EN", "PRECHN"}
        devices = [
            (d, g, s, flavor)
            for name, d, g, s, flavor, _ in spec.control_row.devices
            if name.split("_")[1] in stages or name.split("_")[1].startswith("DL")
        ]
        for req, near, far in product((0, 1), repeat=3):
            v = {
                "VSS": 0,
                "VDD": 1,
                "REQ": req,
                "SAMPLE": near,
                "SAMPLE_ACKB": 1 - far,
                "PN": 0,
                "PHI2": 0,
            }
            while True:
                count = len(v)
                for d, g, s, flavor in devices:
                    if v.get(g) != (flavor == "n"):
                        continue
                    if s in v and d in v:
                        assert v[s] == v[d]
                    elif s in v:
                        v[d] = v[s]
                    elif d in v:
                        v[s] = v[d]
                if len(v) == count:
                    break
            expected = req or (far if hold else near)
            assert v["EVAL"] == v["PRECHN"] == expected


def test_guarded_paced_layout_replays_the_measured_walk():
    """Only the exact placements and fitted wire models have measured bounds."""
    for words, inset, slow_q, tt_q, fast_q in (
        (480, 48, 1700, 1300, 1100),
        (944, 50, 2550, 1850, 1500),
    ):
        base = _paced_bank(
            RomArraySpec(words, 532, RomBitcellSpec(fins=1), strap_every=64),
            control_inset_cpp=inset,
        )
        # The unguarded, unplanned macros already existed before the
        # tuned search. Rebuilding them must preserve their original timer.
        assert base.done_delay == 23
        spec = size_candidate(base)
        replayed = spec_from_record(json.loads(json.dumps(spec_record(spec))))
        assert replayed.macro_name == spec.macro_name
        walks = measured_walks(replayed, "roadmap")
        assert tuple(q for _, q, _, _ in walks) == (slow_q, tt_q, fast_q)
        assert measured_walks(replayed, "maximum") == walks
        assert measured_walks(replayed, "typical") == ()
        assert (
            measured_walks(replace(spec, ready_delay=spec.ready_delay + 2), "maximum")
            == ()
        )
        timing = rom_timing(replayed, "typical")
        assert timing.clk_q == tt_q * MEASURED_MARGIN
        assert timing.period_for(2, carry_spacing_cycles=3) == 2600 * MEASURED_MARGIN


@pytest.mark.slow
@pytest.mark.parametrize(
    "words,bits,mux,digest",
    [
        (
            1536,
            532,
            1,
            "15ba416c18408e8d1ac11c593a7b76a62ffa350436ec2e3fbf3e3c21b412140f",
        ),
        (
            3840,
            276,
            2,
            "8cfc13753e31b0c42296b78a9eefc6c32101898265938911bff051e1f4e0636d",
        ),
    ],
)
def test_isolated_bank_matches_verified_geometry(words, bits, mux, digest, monkeypatch):
    """Replay the planner and compare every fixed shape to the DRC/LVS layout."""
    gdspy = pytest.importorskip("gdspy")
    from chipforge_asap7.devices.rom_decoder import build_rom
    from chipforge_asap7.devices.rom_package import frozen_geometry_sha256
    from chipforge_asap7.devices.rom_search import plan_rom_target, rom_metrics

    base = _paced_bank(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1, vt="sram"), strap_every=64),
        control_inset_cpp=54,
    )
    plan = plan_rom_target(
        base,
        target_period_ps=10_000,
        max_clk_q_ps=19_920,
        read_interval_cycles=8 if mux == 1 else 2,
        carry_spacing_cycles=8 if mux == 1 else 3,
        carry_period=8 * mux,
    )
    assert plan.best is not None, plan.rejected
    spec = spec_from_record(json.loads(json.dumps(spec_record(plan.best.spec))))
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    monkeypatch.setattr(gdspy, "current_library", lib)
    top = build_rom(spec, name=spec.macro_name, lib=lib)
    assert frozen_geometry_sha256(spec, top) == digest
    (x0, y0), (x1, y1) = top.get_bounding_box()
    metrics = rom_metrics(spec)
    assert (metrics.width_nm, metrics.height_nm) == pytest.approx((x1 - x0, y1 - y0))


@pytest.mark.slow
def test_sramvt_package_requires_closed_loop_fast_maximum(tmp_path):
    """A TT-only request must exercise a weak bit against the real replica at FF."""
    from chipforge_asap7.devices import rom_signoff
    from chipforge_asap7.devices.rom_package import write_rom_package
    from chipforge_asap7.devices.rom_self_timed import require_self_timed

    if not shutil.which("ngspice"):
        pytest.skip("requires ngspice with BSIM-CMG 107")
    spec = _paced_bank(
        RomArraySpec(64, 32, RomBitcellSpec(fins=1, vt="sram"), strap_every=64),
        control_inset_cpp=0,
        far_replica=True,
        ready_delay=96,
        taper_sample=True,
    )
    assert not write_rom_package(spec, [(0, 0)], tmp_path)
    out = tmp_path / "check.json"
    status = rom_signoff.main(
        [
            "--analysis",
            "self-timed",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--osdi",
            str(rom_signoff.find_osdi(tmp_path)),
            "--out",
            str(out),
            "--clock-period-ps",
            "3500",
            "--read-interval-cycles",
            "2",
            "--capture-cycles",
            "1",
            "--corners",
            "typical",
            "--jobs",
            "3",
        ]
    )
    report = json.loads(out.read_text())
    assert status == 0
    require_self_timed(spec, report, ("typical",))
    maximum = next(g for g in report["groups"] if g["wire_corner"] == "maximum")
    # A correct final Q does not exclude a second, stale READY pulse.
    # Recovery at the next enabled edge is already too late.
    rearm = maximum["cases"][0]["ready_rearm_ps"]
    measured = rearm[0]
    rearm[0] = maximum["gaps"][0] * report["period_ps"]
    with pytest.raises(ValueError, match="READY recovery"):
        require_self_timed(spec, report, ("typical",))
    rearm[0] = measured
    maximum["cases"] = [
        run for run in maximum["cases"] if (run["corner"], run["sigma"]) != ("fast", 6)
    ]
    with pytest.raises(ValueError, match="missing self-timed cases"):
        require_self_timed(spec, report, ("typical",))
