"""Closed-loop replica race check for a sampled NOR ROM.

The data and replica share decoder, wordline and control loads. Only the
programmed data bitcell receives a series gate offset after the wire ladder.
Use the real local transmission-gate clocks and check the latched pin.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..verification.stack import WIRE_CORNER, WIRE_OHM_PER_UM
from . import rom_timing as timing
from .rom_decoder import RomDecoderSpec
from .rom_package import spec_from_record, spec_record
from .rom_wire import OHM_PER_UM

SIGMAS = (0, 5, 6)


def _corners() -> dict[str, timing.RomCorner]:
    """Include the hot FF and low-voltage SS corners of the mismatch bench."""
    from .rom_signoff import SIGNOFF_CORNERS

    return timing.CORNERS | {
        name: timing.RomCorner(name, c.card, c.vdd, c.temperature_c)
        for name, c in SIGNOFF_CORNERS.items()
    }


def _path(spec: RomDecoderSpec):
    # Use the same worst column as characterization. W0 is at the end of
    # the bitline as well as bit 0 being at the end of the wordline.
    one, zero = timing.read_words(spec)
    words = (one, zero, one)
    path = timing.read_path(spec, timing.read_sites(spec), words, (0,))
    bank, wl, bit = spec.map_bank_site(one, 0)
    if bank != 0 or bit == spec.replica_bit:
        raise ValueError("data and replica must occupy distinct bottom bitlines")

    def active(index):
        (cell,) = (
            d
            for d in path.devices
            if d.gate == f"WL<{wl}>" and d.drain == f"BLL<{index}>"
        )
        return cell

    return words, path, active(bit), active(spec.replica_bit)


def _stimulus(spec, words, every, period, max_step):
    # Insert a real, disabled REWIND edge. Q must transition from zero to
    # one on the second W0 read regardless of its power-up state.
    gaps = (every, every + int(spec.sequential), every)
    stim = timing.paced_stimulus(words, words, every, period, gaps=gaps)
    if spec.sequential:
        rewind = [0] * len(stim.reads)
        rewind[every * 2] = 1
        stim = replace(stim, rewind_reads=tuple(rewind))
    return replace(stim, max_step=min(max_step, period / 300)), gaps


def _sample_nodes(spec):
    """Both latch clocks and the actual replica input of the sample gate."""
    row = spec.sense_lane.leaf_plan[0].row
    clock, inverse = (
        timing._node(f"S_SAMPLE{pol}_R{row}", timing.LADDER) for pol in ("L", "B")
    )
    return clock, inverse, timing.qualified_ready_node(spec)


def _open_plateau(w, start, stop, local, inverse):
    """Longest observed interval with both sides of the switch fully driven."""
    swing = timing.LEVEL_TOLERANCE * w.vdd
    opened = (
        (w.time >= start)
        & (w.time < stop)
        & (w.traces[local] >= w.vdd - swing)
        & (w.traces[inverse] <= swing)
    )
    # A single saved sample is insufficient evidence of an interval.
    # Do not count the time between two disjoint excursions.
    changes = np.diff(opened.astype(int), prepend=0, append=0)
    begin = np.flatnonzero(changes == 1)
    end = np.flatnonzero(changes == -1) - 1
    return float(np.max(w.time[end] - w.time[begin], initial=0))


def _measure(w, stim, gaps, every, capture, ack, local, inverse, guard_ps):
    errors = timing.paced_read_errors(
        w, stim, (1, 0, 1), every, capture=capture, gaps=gaps
    )
    reads = (0, gaps[0], sum(gaps[:2]))
    edges = [stim.rise(i) + stim.slew / 2 for i in reads] + [stim.stop]
    rearm = timing.ready_rearm_times(w, ack, edges)
    plateaus = []
    for i, expected in enumerate((1, 0, 1)):
        if rearm[i] is None:
            errors.append(f"read {i}: missing pulse or incomplete recovery on {ack}")
        # Check idle clocks too. A late spurious write followed by a
        # recovery before the next CE edge would evade endpoint checks.
        due = stim.rise(reads[i] + capture)
        # A 50% crossing can hide an attenuated pulse at a remote latch.
        plateau = _open_plateau(w, edges[i], due, local, inverse)
        plateaus.append(plateau)
        if not plateau:
            errors.append(f"read {i}: no simultaneous 80/20% local sampling interval")
        hold = (w.time >= due) & (w.time < edges[i + 1] - stim.slew / 2)
        q = w.traces["Q[0]"][hold] / w.vdd
        if np.any(np.abs(q - expected) > timing.LEVEL_TOLERANCE):
            errors.append(f"read {i}: Q[0] unstable after capture")
    for key in ("SAMPLE", local, inverse):
        sign = -1 if key == inverse else 1
        high = sign * (w.traces[key] - w.vdd * 0.5) > 0
        changes = np.diff(high.astype(int))
        idle = (w.time[1:] >= stim.high + stim.slew) & (w.time[1:] < edges[0])
        if np.any(changes[idle]):
            errors.append(f"unexpected activity after reset on {key}")
        for i, (lo, hi) in enumerate(itertools.pairwise(edges)):
            window = changes[(w.time[1:] >= lo) & (w.time[1:] < hi)]
            if tuple(window[window != 0]) != (1, -1):
                errors.append(f"read {i}: expected one complete pulse on {key}")
    races = []
    for i in (0, 2):
        race = _race(
            w,
            edges[i],
            edges[i + 1],
            stim.rise(reads[i] + capture),
            ack,
            local,
            inverse,
            guard_ps,
            check_q=i == 2,
        )
        errors.extend(f"read {i}: {msg}" for msg in race.pop("errors"))
        races.append(race)
    samples = w.traces["SAMPLE"][w.time >= stim.high + stim.slew] >= 0.5 * w.vdd
    return dict(
        passed=not errors,
        errors=errors,
        first_read=races[0],
        ready_rearm_ps=rearm,
        open_plateau_ps=plateaus,
        samples=int(np.count_nonzero(samples[1:] & ~samples[:-1])),
        **races[1],
    )


def _race(w, start, stop, capture_time, ack, local, inverse, guard_ps, *, check_q):
    errors = []

    def crossing(net, rise, level=0.5):
        t = w.crossing(net, start, stop, rising=rise, level=level)
        if t is None:
            errors.append(f"missing {'rise' if rise else 'fall'} on {net}")
            return None
        return float(t - start)

    d = crossing("D<0>", True, 0.8)
    ready = crossing(timing._node("READY", timing.LADDER), True)
    qualified = (
        ready if ack == timing._node("READY", timing.LADDER) else crossing(ack, True)
    )
    op = [crossing(local, True), crossing(inverse, False)]
    cl = [crossing(local, False), crossing(inverse, True)]
    opened = min(op) if None not in op else None
    closed = min(cl) if None not in cl else None
    q = crossing("Q[0]", True, 0.8) if check_q else None

    def margin(t):
        return None if d is None or t is None else t - d

    lead = margin(qualified)
    sample_min = None
    if lead is not None and lead < guard_ps:
        errors.append(f"data before qualified READY {lead:.2f} ps < {guard_ps:g} ps")
    if opened is not None and closed is not None:
        if closed <= max(op):
            errors.append("invalid local sampling window")
        if d is not None and opened - d < guard_ps:
            errors.append("data late at local sample opening")
        # The first 80% crossing is a valid arrival only if D stays valid
        # through qualification and until both local latch clocks close.
        stable = opened if d is None else min(d, opened)
        mask = (w.time >= start + stable) & (w.time <= start + max(cl))
        transparent = mask & (w.time >= start + opened)
        if transparent.any():
            sample_min = float(np.min(w.traces["D<0>"][transparent]) / w.vdd)
        if sample_min is None or np.min(w.traces["D<0>"][mask]) < 0.8 * w.vdd:
            errors.append("data below 80% before or during local sampling")
    if q is not None and start + q > capture_time:
        errors.append("late Q[0] at capture")
    return {
        "errors": errors,
        "ready_ps": ready,
        "qualified_ready_ps": qualified,
        "data_80_ps": d,
        "lead_to_ready_ps": lead,
        "local_open_ps": opened,
        "local_close_ps": closed,
        "min_sample_d_fraction": sample_min,
        "lead_to_open_ps": margin(opened),
        "lead_to_close_ps": margin(closed),
        "q_80_ps": q,
        "capture_ps": capture_time - start,
        "q_capture_v": w.at("Q[0]", capture_time),
    }


def _run_wire(
    spec,
    osdi,
    out,
    corners,
    period,
    every,
    capture,
    guard_ps,
    jobs,
    timeout_s,
    carry_every,
    max_step,
):
    """One import-time wire corner. Only check_self_timed aggregates a pass."""
    from .rom_signoff import sigma_vt_mv

    models = _corners()
    words, path, cell, replica = _path(spec)
    clock, inv, ack = _sample_nodes(spec)
    ready = timing._node("READY", timing.LADDER)
    watch = tuple(
        dict.fromkeys(
            ("Q[0]", "D<0>", "READY", ready, ack, "SAMPLE", clock, inv, cell.drain)
        )
    )
    stim, gaps = _stimulus(spec, words, every, period, max_step)

    def one(pair):
        corner, k = pair
        delta = k * sigma_vt_mv(cell.fins)
        folder = out / WIRE_CORNER / corner / f"sigma{k}"
        run = {
            "corner": corner,
            "wire_corner": WIRE_CORNER,
            "sigma": k,
            "delta_vt_mv": delta,
            "cell": cell.name,
            "fins": cell.fins,
            "folder": str(folder),
            "model": asdict(models[corner]),
        }
        try:
            w = timing.simulate(
                spec,
                replace(path, gate_offsets_mv=((cell.name, delta),)),
                stim,
                models[corner],
                osdi,
                watch,
                folder,
                timeout_s=timeout_s,
            )
            if not all(
                np.isfinite(z).all() for z in (w.time, *w.traces.values())
            ) or np.any(np.diff(w.time) <= 0):
                raise RuntimeError("invalid SPICE waveform")
            run["reset_start"] = " uic" in (folder / "read.sp").read_text()
            run.update(
                _measure(w, stim, gaps, every, capture, ack, clock, inv, guard_ps)
            )
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            run.update(passed=False, errors=[str(e)])
        return run

    def carry(corner):
        try:
            return timing.check_carry_pacing(
                spec,
                models[corner],
                osdi,
                out / WIRE_CORNER / corner / "carry",
                period=period,
                every=every,
                carry_every=carry_every,
                capture=capture,
                timeout_s=timeout_s,
            ).report()
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            return {"passed": False, "errors": [str(exc)]}

    pairs = [(c, k) for c in corners for k in SIGMAS]
    with ThreadPoolExecutor(max_workers=min(len(pairs), max(1, jobs))) as pool:
        cases = list(pool.map(one, pairs))
        walks = (
            dict(zip(corners, pool.map(carry, corners), strict=True))
            if carry_every is not None
            else {}
        )
    return {
        "wire_corner": WIRE_CORNER,
        "ohm_per_um": OHM_PER_UM,
        "cell": cell.name,
        "physical_bit": spec.map_site(words[0], 0)[1],
        "replica_cell": replica.name,
        "carry": walks,
        "gaps": gaps,
        "watch": watch,
        "step_ps": stim.max_step,
        "load_ff": stim.load_ff,
        "slew_ps": stim.slew,
        "replica_bit": spec.replica_bit,
        "macro": spec.macro_name,
        "words": words,
        "local_sample": (clock, inv),
        "qualified_ready": ack,
        "cases": cases,
    }


def check_self_timed(
    spec: RomDecoderSpec,
    osdi: Path,
    out: Path,
    *,
    period: float,
    every: int = 1,
    capture: int = 1,
    corners: Sequence[str] = ("typical", "slow", "fast"),
    wires: Sequence[str] = (WIRE_CORNER,),
    guard_ps: float = 30.0,
    carry_every: int | None = None,
    max_step: float = 3.0,
    jobs: int = 1,
    timeout_s: float = 3600,
) -> dict[str, Any]:
    """Qualify bit 0 with the actual replica. FF on maximum wires is mandatory.

    The reported race lead is from D reaching 80% to the replica's qualified
    input at 50%. Require a simultaneous 80/20% interval on the two local
    latch clocks before every capture. Check the output separately.
    """
    if not (spec.control and spec.sample and spec.flow_through):
        raise ValueError("self-timed signoff requires a sampled flow-through ROM")
    if not 1 <= capture <= every or (every != 1 and not spec.chip_enable):
        raise ValueError("invalid self-timed capture or CE spacing")
    if (
        not math.isfinite(period)
        or period <= 0
        or not math.isfinite(guard_ps)
        or guard_ps < 0
    ):
        raise ValueError("invalid clock period or timing margin")
    if (
        not corners
        or not wires
        or set(corners) - _corners().keys()
        or set(wires) - WIRE_OHM_PER_UM.keys()
    ):
        raise ValueError("unknown or empty device or wire corner set")
    if carry_every is not None and (not spec.sequential or carry_every < every):
        raise ValueError("carry spacing must cover the normal sequential interval")
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be finite and positive")
    plan = {name: list(dict.fromkeys(corners)) for name in wires}
    # Cold FF is unconditional. Also repeat any requested hot FF corner on
    # maximum R, even when the caller selected only typical wires.
    for name in ("fast", *(c for c in corners if c.startswith("FF_"))):
        if name not in plan.setdefault("maximum", []):
            plan["maximum"].append(name)
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for wire, names in plan.items():
        args = {
            "corners": names,
            "period": period,
            "every": every,
            "capture": capture,
            "guard_ps": guard_ps,
            "jobs": jobs,
            "timeout_s": timeout_s,
            "carry_every": carry_every,
            "max_step": max_step,
        }
        if wire == WIRE_CORNER:
            group = _run_wire(spec, osdi.resolve(), out, **args)
        else:
            # All sheet resistances, even precomputed WL values, are fixed
            # when the stack is imported. Never mutate globals during a run.
            req = {
                "spec": spec_record(spec),
                "osdi": str(osdi.resolve()),
                "out": str(out),
                "args": args,
            }
            env = dict(
                os.environ,
                ASAP7_WIRE_CORNER=wire,
                PYTHONPATH=os.pathsep.join(str(x) for x in sys.path if x),
            )
            child = subprocess.run(
                [sys.executable, "-m", __name__],
                input=json.dumps(req),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if child.returncode:
                raise RuntimeError(f"wire worker {wire} failed: {child.stderr[-2000:]}")
            group = json.loads(child.stdout)
        if group["wire_corner"] != wire or group["macro"] != spec.macro_name:
            raise RuntimeError(
                "self-timed worker returned a different macro or wire corner"
            )
        groups.append(group)
    runs = [r for g in groups for r in g["cases"]]
    matrix = [(w, c, k) for w in plan for c in plan[w] for k in SIGMAS]
    if [(r["wire_corner"], r["corner"], r["sigma"]) for r in runs] != matrix:
        raise RuntimeError("incomplete self-timed signoff matrix")
    walks = [r for group in groups for r in group["carry"].values()]
    if carry_every is not None and len(walks) != sum(map(len, plan.values())):
        raise RuntimeError("incomplete carry walk matrix")
    report = {
        "macro": spec.macro_name,
        "period_ps": period,
        "every": every,
        "capture": capture,
        "guard_ps": guard_ps,
        "groups": groups,
        "carry_every": carry_every,
        "ready_delay": spec.ready_delay,
        "far_replica": spec.far_replica,
        "timing_qualified": False,
        "extracted": False,
        "passed": all(r["passed"] for r in runs + walks),
    }
    (out / "self_timed.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    return report


def require_self_timed(spec, report, corners):
    """Reject stale, partial and failed self-timed results on Liberty import."""
    from .rom_signoff import sigma_vt_mv

    required = {(WIRE_CORNER, name, k) for name in corners for k in SIGMAS}
    for name in ("fast", *(c for c in corners if c.startswith("FF_"))):
        required.update(("maximum", name, k) for k in SIGMAS)
    if not report or report.get("macro") != spec.macro_name or not report.get("passed"):
        raise ValueError(
            "missing or failed self-timed check; characterize the ROM again"
        )
    if (
        report.get("ready_delay") != spec.ready_delay
        or report.get("far_replica") != spec.far_replica
    ):
        raise ValueError("self-timed check used a different READY circuit")
    guard = report.get("guard_ps")
    if guard is None or not math.isfinite(guard) or guard < 0:
        raise ValueError("invalid self-timed guard")
    one, zero = timing.read_words(spec)
    clock, inv, ack = _sample_nodes(spec)
    every, capture = report.get("every", 0), report.get("capture", 0)
    period = report.get("period_ps", 0)
    if not 1 <= capture <= every or not math.isfinite(period) or period <= 0:
        raise ValueError("invalid self-timed capture interval")
    seen = set()
    models = _corners()
    _, wl, bit = spec.map_bank_site(one, 0)
    fins = spec.array.bitcell.fins
    for group in report["groups"]:
        wire = group["wire_corner"]
        if (
            group["macro"] != spec.macro_name
            or group["replica_bit"] != spec.replica_bit
            or group.get("physical_bit") != bit
            or tuple(group["words"]) != (one, zero, one)
            or group.get("qualified_ready") != ack
            or tuple(group.get("local_sample", ())) != (clock, inv)
            or tuple(group.get("gaps", ()))
            != (every, every + int(spec.sequential), every)
            or group.get("cell") != f"MAL_W{wl}_B{bit}"
            or group.get("replica_cell") != f"MAL_W{wl}_B{spec.replica_bit}"
            or bit == spec.replica_bit
        ):
            raise ValueError("self-timed check was for a different replica")
        if wire not in WIRE_OHM_PER_UM or any(
            not math.isclose(group["ohm_per_um"][m], WIRE_OHM_PER_UM[wire][m])
            for m in ("M3", "M4", "M5")
        ):
            raise ValueError("self-timed check used a different wire model")
        for run in group["cases"]:
            key = (wire, run["corner"], run["sigma"])
            rearm = run.get("ready_rearm_ps")
            if (
                not rearm
                or len(rearm) != 3
                or not all(
                    t is not None and math.isfinite(t) and 0 < t < period * gap
                    for t, gap in zip(rearm, group["gaps"], strict=True)
                )
            ):
                raise ValueError(f"missing or invalid READY recovery {key}")
            plateaus = run.get("open_plateau_ps")
            if (
                not plateaus
                or len(plateaus) != 3
                or not all(
                    math.isfinite(p) and 0 < p < period * capture for p in plateaus
                )
            ):
                raise ValueError(f"missing or invalid latch drive interval {key}")
            if (
                key in seen
                or run["wire_corner"] != wire
                or not run["passed"]
                or run["corner"] not in models
                or run["model"] != asdict(models[run["corner"]])
                or run["cell"] != group["cell"]
                or run["fins"] != fins
                or run["samples"] != 3
                or run["errors"]
                or run["sigma"] not in SIGMAS
                or not math.isclose(
                    run["delta_vt_mv"], run["sigma"] * sigma_vt_mv(fins)
                )
            ):
                raise ValueError(f"invalid self-timed case {key}")
            for i, event in ((0, run.get("first_read")), (2, run)):
                if not event or not all(
                    event.get(k) is not None
                    and math.isfinite(event[k])
                    and event[k] >= bound
                    for k, bound in (
                        ("lead_to_ready_ps", guard),
                        ("lead_to_open_ps", guard),
                        ("min_sample_d_fraction", 0.8),
                        ("q_capture_v", 0.8 * models[run["corner"]].vdd),
                    )
                ):
                    raise ValueError(f"missing or unsafe sampling evidence {key}")
                # Reject a stale positive margin if its actual crossing
                # times are absent or inconsistent with the claimed lead.
                d = event.get("data_80_ps")
                if d is None or not math.isfinite(d) or d <= 0:
                    raise ValueError(f"missing D80 crossing {key}")
                for edge, margin in (
                    ("qualified_ready_ps", "lead_to_ready_ps"),
                    ("local_open_ps", "lead_to_open_ps"),
                    ("local_close_ps", "lead_to_close_ps"),
                ):
                    if (
                        event.get(edge) is None
                        or event.get(margin) is None
                        or not math.isfinite(event[edge])
                        or not math.isclose(
                            event[edge] - d, event[margin], abs_tol=1e-6
                        )
                    ):
                        raise ValueError(f"inconsistent sampling time {key} {edge}")
                if rearm[i] <= event["qualified_ready_ps"]:
                    raise ValueError(f"inconsistent READY recovery {key}")
                if event["local_close_ps"] <= event[
                    "local_open_ps"
                ] or not math.isclose(
                    event.get("capture_ps", 0), period * capture - group["slew_ps"] / 2
                ):
                    raise ValueError(f"inconsistent capture or latch interval {key}")
            q = run.get("q_80_ps")
            if q is None or not 0 < q <= run["capture_ps"]:
                raise ValueError(f"late or missing Q transition {key}")
            seen.add(key)
    if required - seen:
        raise ValueError(f"missing self-timed cases {sorted(required - seen)}")


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(
        json.dumps(
            _run_wire(
                spec_from_record(request["spec"]),
                Path(request["osdi"]),
                Path(request["out"]),
                **request["args"],
            ),
            allow_nan=False,
        )
    )
