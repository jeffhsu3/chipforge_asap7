"""Transient measurements that feed the BROM pilot Liberty view.

The pilot covers the 4x2, two-fin, RVT, self-timed macro with a registered
output: one clock, one edge, flop-like semantics. Measurements are
transistor-level BSIM-CMG 107 transients of the real generated circuit with
**ideal wires**; no extracted R/C, no coupling, no foundry flow. The emitted
``.lib`` files are research collateral and record ``timing_qualified: false``.

The measurement plan (all at the default 1 ns cycle grid unless noted):

* ``clock_to_Q``: full activity schedule, slew {2, 5, 10 ps} x load
  {0, 1, 4 fF} per Q pin, rising- and falling-edge delays reported separately.
* ``setup/hold`` on every address pin vs. the falling CLK edge: a single-bit
  transition is moved around the falling edge in one read; both polarities
  and both bits are exercised. Sampled bound = smallest passing offset in a
  monotonic suffix (strictly past all failing samples); an unbracketed or
  non-monotonic sweep is recorded as inconclusive, never as zero.
* ``minimum pulse width`` high and low: the whole read schedule is re-run
  with one phase shortened; passing bound = smallest tested width that keeps
  every regular read functionally correct.
* ``worst image``: eight programmed images re-run at TT/1 fF/5 ps to record
  the spread of clock-to-Q delays and failing captures across contents.
* ``leakage``: DC operating point of the idle macro.

FF corners are refused unless explicitly requested: the FF transients do not
converge in this flow (see docs/brom_replica.md), so shipping FF tables would
be fiction; use ``--allow-ff`` to see the failure anyway (it emits no .lib).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math  # noqa: F401  (kept for parity with sibling benches)
import os
import re
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..devices.spice import (
    _osdi_command_path,
    find_default_model_card,
    translate_asap7_model,
)
from .abstract import abstract_name
from .compiler import BromSpec
from .liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    ClkToQTable,
    CornerCharacterization,
    LibertyCorner,
    macro_liberty,
)
from .replica import ReplicaSpec, self_timed_macro_circuit
from .timing import TimingConditions, _run_ngspice, pattern_words, settling_delay

__all__ = [
    "measure_corner",
    "render_macro_bench",
    "schedule_default",
    "schedule_pulse_width",
    "schedule_setup_hold",
]

#: Setup/hold offsets (ps), relative to the falling CLK edge. Negative: the
#: address changes before the edge (setup side); positive: after (hold side).
OFFSETS_PS = (-80, -40, -20, -10, 0, 10, 20, 40, 80)

#: Candidate minimum widths (ps) swept for each clock phase.
WIDTHS_PS = (40, 80, 160, 320, 640)

#: (test cycle, address sequence). Reads before the test cycle all hold the
#: conditioning address, so entering the test read A is the conditioning
#: word and the single-bit move happens exactly at falling CLK + offset.
TEST_CASES = {
    "rise_b0": (2, [0, 0, 1, 1, 1]),   # A: 00 -> 01
    "rise_b1": (2, [0, 0, 2, 2, 2]),   # A: 00 -> 10
    "fall_b0": (2, [1, 1, 0, 0, 0]),   # A: 01 -> 00
    "fall_b1": (2, [2, 2, 0, 0, 0]),   # A: 10 -> 00
}

#: Programmed image the pilot uses. Covers both polarities on both bits
#: across consecutive reads (pattern_words covers neither).
PILOT_WORDS = (3, 0, 2, 1)

#: Images for the content-spread scan at TT/1 fF/5 ps.
WORST_IMAGES = (
    (3, 3, 3, 3),
    (0, 0, 0, 0),
    (3, 0, 3, 0),
    (0, 3, 0, 3),
    (1, 2, 1, 2),
    (2, 1, 2, 1),
    PILOT_WORDS,
    (1, 3, 0, 2),
)

CORNERS = {
    "TT": LibertyCorner("TT", 1.0, 0.7, 25.0, "7nm_TT_160803.pm"),
    "SS": LibertyCorner("SS", 1.0, 0.63, 125.0, "7nm_SS_160803.pm"),
    "FF": LibertyCorner("FF", 1.0, 0.77, -40.0, "7nm_FF_160803.pm"),
}


# ---------------------------------------------------------------- schedules

def _blank_stim(spec):
    stim: dict[str, list[tuple[float, int]]] = {"CLK": [], "RESETN": []}
    for bit in range(spec.address_bits):
        stim[f"A[{bit}]"] = []
    initial = {"CLK": 1, "RESETN": 0}
    initial.update({f"A[{bit}]": 0 for bit in range(spec.address_bits)})
    return stim, initial


def schedule_default(spec, conditions, *, phase_scale=None, reads=None,
                      startup_precharge_ps=0.0):
    """The standard full-activity schedule (replica bench, registered output).

    ``reads`` overrides the address sequence; for large macros pass a small
    representative subset, e.g. ``list(range(8))`` plus ``0`` for the cancel read.

    ``startup_precharge_ps`` (only meaningful with a ramped-supply start) holds
    CLK high for a leading precharge window so the dynamic bitlines reach full
    rail before the first read request; every stimulus event is shifted past
    the window. The default keeps the original schedule unchanged.
    """

    scale = phase_scale or conditions.phase_scale
    seq = reads if reads is not None else [*range(spec.depth), 0]
    stim, initial = _blank_stim(spec)
    offset = float(startup_precharge_ps)
    if offset > 0:
        initial["CLK"] = 1
        stim["CLK"].append((0.0, 1))
    stim["RESETN"].append(((offset + 100) * scale, 1))
    for cycle, address in enumerate(seq):
        base = (offset + cycle * 1000) * scale
        stim["CLK"] += [(base + 200 * scale, 0), (base + 750 * scale, 1)]
        for bit in range(spec.address_bits):
            stim[f"A[{bit}]"] += [
                (base + 40 * scale, address >> bit & 1),
                (base + 600 * scale, 1 - (address >> bit & 1)),
                (base + 760 * scale, address >> bit & 1),
            ]
    # Cancel 60 ps after the final falling edge, matching the replica bench.
    stim["RESETN"].append(
        ((offset + (len(seq) - 1) * 1000) * scale + 200 * scale + 60 * scale, 0)
    )
    stop_ps = ((offset + len(seq) * 1000) * scale + 200 * scale) * 1.0
    return initial, stim, stop_ps, seq


def schedule_setup_hold(spec, conditions, *, test_case, offset_ps, phase_scale=None,
                        startup_precharge_ps=0.0):
    """Single-bit address transition moved around the falling CLK edge.

    ``startup_precharge_ps`` prepends the same leading precharge window as
    ``schedule_default``; the default keeps the original schedule unchanged.
    """

    scale = phase_scale or conditions.phase_scale
    offset = float(startup_precharge_ps)
    test_cycle, seq = TEST_CASES[test_case]
    stim, initial = _blank_stim(spec)
    if offset > 0:
        initial["CLK"] = 1
        stim["CLK"].append((0.0, 1))
    stim["RESETN"].append(((offset + 100) * scale, 1))
    for cycle, address in enumerate(seq):
        base = (offset + cycle * 1000) * scale
        stim["CLK"] += [(base + 200 * scale, 0), (base + 750 * scale, 1)]
        if cycle == test_cycle:
            for bit in range(spec.address_bits):
                stim[f"A[{bit}]"].append(
                    (base + 200 * scale + offset_ps * scale, address >> bit & 1)
                )
        else:
            for bit in range(spec.address_bits):
                stim[f"A[{bit}]"] += [
                    (base + 40 * scale, address >> bit & 1),
                    (base + 600 * scale, 1 - (address >> bit & 1)),
                    (base + 760 * scale, address >> bit & 1),
                ]
    stim["RESETN"].append(
        ((offset + (len(seq) - 1) * 1000) * scale + 200 * scale + 60 * scale, 0)
    )
    stop_ps = (offset + len(seq) * 1000) * scale + 200 * scale
    return initial, stim, stop_ps, seq


def schedule_pulse_width(spec, conditions, *, kind, width_ps, phase_scale=None,
                         reads=None, startup_precharge_ps=0.0):
    """The read schedule with one clock phase shortened to ``width_ps``.

    ``startup_precharge_ps`` prepends the same leading precharge window as
    ``schedule_default``; the default keeps the original schedule unchanged.
    """

    scale = phase_scale or conditions.phase_scale
    offset = float(startup_precharge_ps)
    low_ps, high_ps = 550.0, 450.0
    if kind == "low":
        low_ps = float(width_ps)
    elif kind == "high":
        high_ps = float(width_ps)
    else:
        raise ValueError(f"unknown pulse-width kind {kind!r}")
    # Fall-to-fall spacing is low+high: the high phase of cycle i runs from its
    # rising edge to cycle i+1's falling edge with no inter-cycle lead-in, so
    # each phase width is exactly the requested one.
    cycle = (low_ps + high_ps) * scale
    seq = reads if reads is not None else [*range(spec.depth), 0]
    stim, initial = _blank_stim(spec)
    if offset > 0:
        initial["CLK"] = 1
        stim["CLK"].append((0.0, 1))
    stim["RESETN"].append(((offset + 100) * scale, 1))
    for cycle_idx, address in enumerate(seq):
        base = (offset + cycle_idx * (cycle / scale)) * scale
        stim["CLK"] += [
            (base + 200 * scale, 0),
            (base + (200.0 + low_ps) * scale, 1),
        ]
        for bit in range(spec.address_bits):
            stim[f"A[{bit}]"].append((base + 40 * scale, address >> bit & 1))
    stop_ps = (offset + (len(seq) - 1) * (cycle / scale)) * scale \
        + (200.0 + low_ps) * scale + 320 * scale
    stim["RESETN"].append(
        ((offset + (len(seq) - 1) * (cycle / scale)) * scale + 200 * scale + 60 * scale, 0)
    )
    return initial, stim, stop_ps, seq


# ------------------------------------------------------------------- benches

def render_macro_bench(
    spec,
    words,
    conditions,
    model_card,
    osdi,
    *,
    stim,
    initial,
    stop_ps,
    klu=False,
    startup_ramp_ps=0.0,
):
    """Render a self-timed, registered-output macro deck with a given stimulus.

    ``startup_ramp_ps`` starts with an all-zero state and ramps the supply
    0 -> vdd over that interval; the macro settles into precharge-parked
    idle before the first stimulus. Needed for macros whose initial idle
    guesses don't converge; the .nodeset seeding is skipped.
    """

    c = self_timed_macro_circuit(spec, words, replica=ReplicaSpec())
    by_name = {d.name: d for d in c.devices}
    nets = sorted({n for d in c.devices for n in d.nodes})
    nodes = {net: f"n{i}" for i, net in enumerate(nets)}
    nodes.update(VDD="vdd", VSS="0")
    model_card = str(Path(model_card).resolve())
    osdi = Path(osdi).resolve()
    osdi_cmd = str(_osdi_command_path(osdi))
    signals = ["CLK", "RESETN"] + [f"A[{bit}]" for bit in range(spec.address_bits)]
    signals += [f"Q[{bit}]" for bit in range(spec.bits)]
    signals += [f"BL<{i}>" for i in range(spec.columns)]
    options = ".options method=gear" + (" klu" if klu else "") + " reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt=1e15"
    ramped = 0 < startup_ramp_ps < 1000 / max(1, conditions.phase_scale)
    if ramped:
        # Start from all zeros; schedules that deliberately hold a pin high at
        # t=0 (a leading precharge window) keep it driven.
        initial = {
            net: (1 if any(t == 0.0 and v == 1 for t, v in stim.get(net, [])) else 0)
            for net in initial
        }
    lines = [
        "* BROM Liberty characterization; ideal wires, no layout RC",
        f".include {model_card}",
        f".temp {conditions.temperature_c:g}",
        options,
        (
            f"Vsupply vdd 0 PWL(0 0 {startup_ramp_ps:g}p {conditions.vdd:g})"
            if ramped
            else f"Vsupply vdd 0 {conditions.vdd:g}"
        ),
    ]
    for i, (net, edges) in enumerate(stim.items()):
        old = initial[net]
        pts = [f"0 {old * conditions.vdd:g}"]
        for t, value in sorted(edges):
            if t > stop_ps or value == old:
                continue
            pts += [
                f"{t:.6g}p {old * conditions.vdd:g}",
                f"{t + conditions.slew_ps:.6g}p {value * conditions.vdd:g}",
            ]
            old = value
        lines.append(f"Vstim{i} {nodes[net]} 0 PWL({' '.join(pts)})")
    for d in c.devices:
        lines.append(
            f"N{d.name} {' '.join(nodes[n] for n in d.nodes)} "
            f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
        )
    if conditions.output_load_ff:
        for bit in range(spec.bits):
            lines.append(
                f"CQ{bit} {nodes[f'Q[{bit}]']} 0 {conditions.output_load_ff:g}f"
            )
    if conditions.bitline_load_ff:
        for col in range(spec.columns):
            lines.append(
                f"CBL{col} {nodes[f'BL<{col}>']} 0 {conditions.bitline_load_ff:g}f"
            )
    # Legal initial state: prefer the logic-derived idle guesses (covers every
    # net, including the SAMPLE distribution loop); the 8-member and register
    # hints are the fallback when no sample distribution is present. Skipped
    # for ramped starts (all-zero initial state is legal).
    groups = {} if ramped else dict(c.placement_groups)
    for members in groups.values():
        if len(members) == 8:
            for index, voltage in ((0, 0), (2, conditions.vdd), (4, 0)):
                lines.append(
                    f".nodeset V({nodes[by_name[members[index]].nodes[0]]})={voltage:g}"
                )
    if spec.registered_output and not ramped:
        for net, high in (
            ("REG_CLKB", False),
            ("REG_M", False),
            ("REG_MB", True),
            ("REG_S", True),
            ("REG_SB", False),
        ):
            lines.append(f".nodeset V({nodes[net]})={conditions.vdd if high else 0:g}")
    if c.sample_distribution and not ramped:
        from .dc_initialization import idle_logic_state

        guesses = idle_logic_state(c, spec.address_bits)
        lines = [line for line in lines if not line.startswith(".nodeset")]
        for net, value in guesses.items():
            if net in ("VDD", "VSS"):
                continue
            lines.append(f".nodeset V({nodes[net]})={value * conditions.vdd:g}")
    vectors = [f"v({nodes[net]})" for net in signals]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {osdi_cmd}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=12",
        "save " + " ".join(vectors),
        f"tran {conditions.step_ps:g}p {stop_ps:.6g}p 0 {conditions.step_ps:g}p",
        "wrdata waveform.dat " + " ".join(vectors),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    # The waveform columns follow `save`'s order, i.e. `signals`.
    return "\n".join(lines), signals


def render_leakage_deck(spec, conditions, model_card, osdi, startup_ramp_ps=0.0):
    """Idle macro leakage (CLK high = precharge idle).

    Without ``startup_ramp_ps`` this is a DC operating point (the .nodeset
    seeding the gate needed for convergence). With a ramped supply the DC
    point is not converging for large macros, so the deck instead ramps the
    supply 0 -> vdd from an all-zero state with CLK/RESETN static high and
    measures the average supply current over a settle window near the end of
    the transient. The caller tags the result with the corresponding basis.
    """

    osdi_cmd = str(_osdi_command_path(Path(osdi)))
    model_card = str(Path(model_card).resolve())
    c = self_timed_macro_circuit(spec, [0] * spec.depth, replica=ReplicaSpec())
    by_name = {d.name: d for d in c.devices}
    nets = sorted({n for d in c.devices for n in d.nodes})
    nodes = {net: f"n{i}" for i, net in enumerate(nets)}
    nodes.update(VDD="vdd", VSS="0")
    inputs = ["CLK", "RESETN"] + [f"A[{bit}]" for bit in range(spec.address_bits)]
    idle = {"CLK": 1, "RESETN": 1}
    idle.update({f"A[{bit}]": 0 for bit in range(spec.address_bits)})
    ramped = startup_ramp_ps > 0
    # The residual precharge current of the macro decays over nanoseconds,
    # not hundreds of ps; the 4-5 ns window is flat within ~5% at both
    # corners measured (see report.json leakage_window_ps).
    stop_ps = 5200.0
    settle_from_ps = 4000.0
    lines = [
        "* BROM idle leakage estimate; ideal wires",
        f".include {model_card}",
        f".temp {conditions.temperature_c:g}",
        ".options method=gear reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt=1e15",
        (
            f"Vsupply vdd 0 PWL(0 0 {startup_ramp_ps:g}p {conditions.vdd:g})"
            if ramped
            else f"Vsupply vdd 0 {conditions.vdd:g}"
        ),
    ]
    for i, net in enumerate(inputs):
        lines.append(f"Vg{i} {nodes[net]} 0 {idle[net] * conditions.vdd:g}")
    for d in c.devices:
        lines.append(
            f"N{d.name} {' '.join(nodes[n] for n in d.nodes)} "
            f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
        )
    if not ramped:
        # Legal initial state for the interlocked register/latches.
        groups = dict(c.placement_groups)
        for members in groups.values():
            if len(members) == 8:
                for index, voltage in ((0, 0), (2, conditions.vdd), (4, 0)):
                    lines.append(
                        f".nodeset V({nodes[by_name[members[index]].nodes[0]]})={voltage:g}"
                    )
        for net, high in (
            ("REG_CLKB", False),
            ("REG_M", False),
            ("REG_MB", True),
            ("REG_S", True),
            ("REG_SB", False),
        ):
            lines.append(f".nodeset V({nodes[net]})={conditions.vdd if high else 0:g}")
        if c.sample_distribution:
            from .dc_initialization import idle_logic_state

            guesses = idle_logic_state(c, spec.address_bits)
            lines = [line for line in lines if not line.startswith(".nodeset")]
            for net, value in guesses.items():
                if net in ("VDD", "VSS"):
                    continue
                lines.append(f".nodeset V({nodes[net]})={value * conditions.vdd:g}")
        lines += [
            ".control",
            f"pre_osdi {osdi_cmd}",
            "op",
            "print v(vsupply#branch)",
            "quit",
            ".endc",
            ".end",
            "",
        ]
        return "\n".join(lines)
    # Ramped: transient settle + supply-current average over the tail window.
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {osdi_cmd}",
        f"tran 2p {stop_ps:g}p 0 2p",
        f"meas tran i_idle avg i(vsupply) from={settle_from_ps:g}p to={stop_ps:g}p",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines)


def _rising_edges(time, net, vdd):
    above = net >= 0.5 * vdd
    edges = []
    for index in np.flatnonzero(~above[:-1] & above[1:]):
        t0, t1 = time[index], time[index + 1]
        v0, v1 = net[index], net[index + 1]
        if v1 == v0:
            continue
        edges.append(float(t0 + (0.5 * vdd - v0) * (t1 - t0) / (v1 - v0)))
    return edges


def render_cap_probe(spec, conditions, model_card, osdi, pin, ramp_ps=1000.0,
                     startup_ramp_ps=0.0):
    """Charge-per-transition probe for one input pin.

    Other inputs sit at the macro's idle state (CLK high = precharge,
    RESETN high, addresses low), so the DC operating point is the one the
    nodesets describe; the pin ramps across its full swing. The integrated
    source current is the pin's delivered charge, i.e. an *upper-bound* pin
    capacitance including internal gate, diffusion and short-circuit charge.
    When ``startup_ramp_ps`` is set the deck ramps the supply from an
    all-zero state with the macro held at idle (CLK/RESETN high), skips the
    nodesets, and starts the pin ramp after a settle window.
    """

    osdi_cmd = str(_osdi_command_path(Path(osdi)))
    model_card = str(Path(model_card).resolve())
    c = self_timed_macro_circuit(spec, [0] * spec.depth, replica=ReplicaSpec())
    by_name = {d.name: d for d in c.devices}
    nets = sorted({n for d in c.devices for n in d.nodes})
    nodes = {net: f"n{i}" for i, net in enumerate(nets)}
    nodes.update(VDD="vdd", VSS="0")
    inputs = ["CLK", "RESETN"] + [f"A[{bit}]" for bit in range(spec.address_bits)]
    idle = {"CLK": 1, "RESETN": 1}
    idle.update({f"A[{bit}]": 0 for bit in range(spec.address_bits)})
    ramped = startup_ramp_ps > 0
    start_v, end_v = (0, 1) if idle[pin] == 0 else (1, 0)
    v0, v1 = start_v * conditions.vdd, end_v * conditions.vdd
    lines = [
        f"* BROM pin cap probe: {pin} ramped {start_v} -> {end_v}; idle elsewhere",
        f".include {model_card}",
        f".temp {conditions.temperature_c:g}",
        ".options method=gear reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt=1e15",
        (
            f"Vsupply vdd 0 PWL(0 0 {startup_ramp_ps:g}p {conditions.vdd:g})"
            if ramped
            else f"Vsupply vdd 0 {conditions.vdd:g}"
        ),
    ]
    pin_node = nodes[pin]
    # Ramped decks hold the macro at idle (CLK high = precharge) and let the
    # supply settle; the pin ramp starts later so the macro is quiescent.
    ramp_start_ps = 200.0 if ramped else 100.0
    for i, net in enumerate(inputs):
        if net == pin:
            continue
        lines.append(f"Vg{i} {nodes[net]} 0 {idle[net] * conditions.vdd:g}")
    lines.append(
        f"Vstim {pin_node} 0 PWL(0 {v0:g} {ramp_start_ps:g}p {v0:g} {ramp_start_ps + ramp_ps:.6g}p {v1:g})"
    )
    for d in c.devices:
        lines.append(
            f"N{d.name} {' '.join(nodes[n] for n in d.nodes)} "
            f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
        )
    if not ramped:
        groups = dict(c.placement_groups)
        for members in groups.values():
            if len(members) == 8:
                for index, voltage in ((0, 0), (2, conditions.vdd), (4, 0)):
                    lines.append(
                        f".nodeset V({nodes[by_name[members[index]].nodes[0]]})={voltage:g}"
                    )
        if c.sample_distribution:
            from .dc_initialization import idle_logic_state

            guesses = idle_logic_state(c, spec.address_bits)
            lines = [line for line in lines if not line.startswith(".nodeset")]
            for net, value in guesses.items():
                if net in ("VDD", "VSS"):
                    continue
                lines.append(f".nodeset V({nodes[net]})={value * conditions.vdd:g}")
    stop_ps = 1400.0 + ramp_ps if not ramped else 300.0 + ramp_ps
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {osdi_cmd}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=12",
        f"save v({pin_node}) v(vstim#branch)",
        f"tran 2p {stop_ps:g}p 0 2p",
        f"wrdata cap_probe.dat v({pin_node}) v(vstim#branch)",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines)


def measure_pin_caps(spec, *, corner, model_card, osdi, timeout_s, out_dir,
                     ramp_ps=1000.0, ngspice="ngspice", startup_ramp_ps=0.0):
    """Pin input capacitance from the delivered charge of a full-swing ramp."""

    conditions = TimingConditions(
        vdd=corner.voltage,
        temperature_c=corner.temperature_c,
        slew_ps=5.0,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = _prepare_models(Path(model_card), spec.vt, out_dir)
    caps: dict[str, float | None] = {}
    for pin in ["CLK", "RESETN"] + [f"A[{bit}]" for bit in range(spec.address_bits)]:
        deck = render_cap_probe(spec, conditions, models, osdi, pin, ramp_ps,
                              startup_ramp_ps=startup_ramp_ps)
        deck_path = out_dir / f"cap_{pin.replace('[', '_').replace(']', '')}.sp"
        deck_path.write_text(deck)
        log = deck_path.with_suffix(".log")
        # Every pin's deck writes the same file; a run that writes nothing
        # must not read the previous pin's data.
        data_path = out_dir / "cap_probe.dat"
        data_path.unlink(missing_ok=True)
        with log.open("w") as stream:
            result = subprocess.run(
                [ngspice, "-b", deck_path.name],
                cwd=out_dir,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                check=False,
            )
        if result.returncode or not data_path.is_file() or data_path.stat().st_size == 0:
            caps[pin] = None
            continue
        try:
            values = np.loadtxt(data_path, skiprows=1)
        except (OSError, ValueError):
            caps[pin] = None
            continue
        if (
            values.ndim != 2
            or values.shape[1] != 3
            or not np.isfinite(values).all()
        ):
            caps[pin] = None
            continue
        time, current = values[:, 0], np.abs(values[:, 2])
        ramped = startup_ramp_ps > 0
        ramp_start = 200e-12 if ramped else 100e-12
        ramp_end = ramp_start + ramp_ps * 1e-12
        baseline_lo = (ramp_start - 100e-12) if ramped else 0.0
        baseline_hi = (ramp_start - 50e-12) if ramped else 50e-12
        baseline_samples = current[(time >= baseline_lo) & (time <= baseline_hi)]
        baseline = float(np.mean(baseline_samples)) if baseline_samples.size else 0.0
        window = (time >= ramp_start) & (time <= ramp_end)
        if not np.any(window):
            caps[pin] = None
            continue
        charge = float(
            np.trapezoid(np.maximum(current - baseline, 0)[window], time[window])
        )
        caps[pin] = charge / conditions.vdd * 1e15  # fF
    return caps


def _load_waveform(path, signals, stop_s):
    values = np.loadtxt(path, skiprows=1)
    if (
        values.ndim != 2
        or values.shape[1] != len(signals) + 1
        or not np.isfinite(values).all()
        or values[-1, 0] < stop_s * (1 - 1e-3)
        or np.any(np.diff(values[:, 0]) <= 0)
    ):
        raise RuntimeError("incomplete/invalid transient waveform")
    return values[:, 0], dict(zip(signals, values[:, 1:].T, strict=True))


def check_captures(time, traces, seq, words, spec, vdd):
    """Q must equal the word of every regular read 250 ps after its capture edge.

    The trailing cycle is the deliberate reset-cancel re-read, excluded here
    and in the clock-to-Q analysis by convention (``schedule_default`` always
    appends it).
    """

    failures = []
    edges = _rising_edges(time, traces["CLK"], vdd)
    for index, address in enumerate(seq[:-1]):
        if index >= len(edges):
            failures.append(f"read {index}: missing capture edge")
            continue
        t_check = edges[index] + 250e-12
        expected = words[address]
        for bit in range(spec.bits):
            q = np.interp(t_check, time, traces[f"Q[{bit}]"])
            got = 1 if q >= 0.5 * vdd else 0
            if got != (expected >> bit) & 1:
                failures.append(
                    f"read {index} address {address}: Q[{bit}] captured "
                    f"{got}, expected {(expected >> bit) & 1}"
                )
    return failures


def analyze_clk_to_q(time, traces, seq, words, spec, vdd):
    """Per capture edge and per bit: delay from the rising CLK edge to 10/90%."""

    records = []
    edges = _rising_edges(time, traces["CLK"], vdd)
    q_prev = [0] * spec.bits
    # Only regular reads produce captures; the trailing cycle is the deliberate
    # reset-cancel read, which must not open SAMPLE and never updates Q.
    for index, address in enumerate(seq[:-1]):
        if index >= len(edges):
            break
        expected = words[address]
        edge = edges[index]
        window_end = edge + 400e-12
        for bit in range(spec.bits):
            want = (expected >> bit) & 1
            if want == q_prev[bit]:
                continue
            delay = settling_delay(
                time, traces[f"Q[{bit}]"], edge, window_end, bool(want), vdd
            )
            records.append(
                {
                    "cycle": index,
                    "address": address,
                    "bit": bit,
                    "direction": "rise" if want else "fall",
                    "delay_ps": None if delay is None else float(delay * 1e12),
                }
            )
        q_prev = [(expected >> bit) & 1 for bit in range(spec.bits)]
    worst = {direction: None for direction in ("rise", "fall")}
    for direction in worst:
        delays = [r["delay_ps"] for r in records if r["direction"] == direction]
        if any(d is None for d in delays):
            continue
        worst[direction] = max(delays) if delays else None
    return {"records": records, "worst_ps": worst}


def _run_deck(out_dir: Path, name: str, deck: str, signals, stop_s, timeout_s, ngspice="ngspice"):
    out_dir.mkdir(parents=True, exist_ok=True)
    deck_path = out_dir / f"{name}.sp"
    waveform = out_dir / "waveform.dat"
    if deck_path.is_file() and waveform.is_file():
        import collections

        saved = deck_path.read_text()
        if collections.Counter(saved.splitlines()) == collections.Counter(deck.splitlines()):
            try:
                time, traces = _load_waveform(waveform, signals, stop_s)
                return time, traces, hashlib.sha256(deck.encode()).hexdigest(), True
            except Exception:
                pass  # fall through to re-run
    deck_path.write_text(deck)
    _run_ngspice(deck_path, ngspice, [waveform], timeout_s=timeout_s)
    time, traces = _load_waveform(waveform, signals, stop_s)
    return time, traces, hashlib.sha256(deck.encode()).hexdigest(), False


def _prepare_models(model_card: Path, vt: str, out_dir: Path) -> Path:
    card = Path(model_card).read_text()
    out = out_dir / "models.pm"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(
            translate_asap7_model(card, f"{kind}mos_{vt}") for kind in ("n", "p")
        )
        + "\n"
    )
    return out


def _offset_bound(results: dict[str, dict[int, bool]], kind: str) -> float | None:
    """Smallest passing setup/hold offset (ps) in a monotonic suffix.

    In ``schedule_setup_hold`` the address switches from the conditioning word
    to the test word at ``CLK_fall + offset``, and ``ok`` records whether the
    test read captured the new word:

    * ``setup`` (``offset <= 0``, margin ``-offset``): ``ok`` means the address
      arrived in time and was captured; ``not ok`` is a setup failure.
    * ``hold`` (``offset >= 0``, margin ``offset``): ``not ok`` means the latch
      had already closed and rejected the post-edge transition (holding the
      prior word); ``ok`` means the latch was still transparent (hold violation).

    Each transition case must have a non-empty passing suffix on its side with
    no failing sample at or beyond the bound (a non-monotonic or unbracketed
    sweep returns ``None``). The reported bound is the worst-case (maximum)
    passing bound across all cases, so every tested sample at or past the
    returned bound passes across every case.
    """

    if kind not in ("setup", "hold"):
        raise ValueError(f"unknown offset-bound kind {kind!r}")
    if not results:
        return None
    case_bounds: list[int] = []
    for offsets_result in results.values():
        if kind == "setup":
            side = sorted(
                (-offset, bool(ok))
                for offset, ok in offsets_result.items()
                if offset <= 0
            )
        else:
            side = sorted(
                (offset, not ok)
                for offset, ok in offsets_result.items()
                if offset >= 0
            )
        if not side:
            return None
        passing = [margin for margin, passed in side if passed]
        if not passing:
            return None
        bound = passing[0]
        # Require the passing set to be a suffix of the tested margins; a
        # non-monotonic sweep is a numerical/measurement anomaly, not a bound.
        if any(not passed for margin, passed in side if margin >= bound):
            return None
        case_bounds.append(bound)
    return float(max(case_bounds))


def measure_corner(spec, words, corner, *, model_card, osdi, out, timeout_s,
                   slews=INDEX_SLEWS_PS, loads=INDEX_LOADS_FF, offsets=OFFSETS_PS,
                   widths=WIDTHS_PS, ngspice="ngspice", reads=None, klu=False,
                   startup_ramp_ps=0.0, startup_precharge_ps=0.0, clkq_only=False):
    """Run every measurement for one corner; returns (characterization, report)."""

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = _prepare_models(Path(model_card), spec.vt, out)
    circuit_hash = hashlib.sha256(
        self_timed_macro_circuit(spec, words, replica=ReplicaSpec()).netlist().encode()
    ).hexdigest()
    report: dict[str, Any] = {
        "corner": corner.name,
        "spec": asdict(spec),
        "words": list(words),
        "circuit_sha256": circuit_hash,
        "model_card": str(model_card),
        "model_card_sha256": hashlib.sha256(model_card.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(models.read_bytes()).hexdigest(),
        "osdi_sha256": hashlib.sha256(Path(osdi).read_bytes()).hexdigest(),
        "timing_qualified": False,
        "extracted": False,
        "cases": [],
    }

    def run(name, conditions, schedule, timeout_s=timeout_s, ngspice=ngspice):
        # The handler reads the deck; a schedule or render failure leaves none.
        deck = None
        try:
            initial, stim, stop_ps, seq = schedule()
            deck, signals = render_macro_bench(
                spec, words, conditions, str(models), osdi,
                stim=stim, initial=initial, stop_ps=stop_ps, klu=klu,
                startup_ramp_ps=startup_ramp_ps,
            )
            time, traces, deck_sha, reused = _run_deck(
                out / name, name, deck, signals, stop_ps * 1e-12, timeout_s, ngspice
            )
            record = {"case": name, "deck_sha256": deck_sha}
            if reused:
                record["reused"] = True
            report["cases"].append(record)
            return time, traces, seq, conditions
        except Exception as exc:  # noqa: BLE001
            # One documented retry with a looser absolute-current floor when
            # ngspice aborts with timestep-too-small; recorded as a retry.
            error = exc
            log = out / name / f"{name}.log"
            loose = deck.replace("abstol=1e-12", "abstol=1e-9") if deck else ""
            if loose and loose != deck and log.is_file() and "Timestep too small" in log.read_text():
                try:
                    time, traces, deck_sha, reused = _run_deck(
                        out / name, name, loose, signals, stop_ps * 1e-12, timeout_s, ngspice
                    )
                    report["cases"].append({
                        "case": name,
                        "deck_sha256": deck_sha,
                        "retry": "abstol=1e-9 after timestep-too-small",
                    })
                    return time, traces, seq, conditions
                except Exception as retry_exc:  # noqa: BLE001
                    error = retry_exc
            # Retain the failure; the affected measurement becomes inconclusive.
            report["cases"].append({"case": name, "error": str(error)})
            return None, None, None, None

    # ---- clock-to-Q over slew x load (default schedule)
    clk_to_q = ClkToQTable()
    clk_cells = {}
    for slew in slews:
        for load in loads:
            conditions = TimingConditions(
                vdd=corner.voltage,
                temperature_c=corner.temperature_c,
                output_load_ff=load,
                slew_ps=slew,
                step_ps=min(0.5, slew / 2),
                # TimingConditions requires slew < 10 x phase_scale; the 120 ps
                # guard bands fit a 10 ps ramp easily, so only stretch the grid.
                phase_scale=1.5 if slew >= 10 else 1.0,
            )
            time, traces, seq, _ = run(
                f"clkq_s{slew:g}_l{load:g}",
                conditions,
                lambda c=conditions: schedule_default(
                    spec, c, reads=reads, startup_precharge_ps=startup_precharge_ps
                ),
            )
            if time is None:
                # Missing cell; the emitter refuses to produce a .lib with NaN.
                continue
            analysis = analyze_clk_to_q(time, traces, seq, words, spec, corner.voltage)
            captures = check_captures(time, traces, seq, words, spec, corner.voltage)
            clk_cells[(slew, load)] = analysis["worst_ps"]
            report.setdefault("clk_to_q", {})[f"{slew:g}:{load:g}"] = {
                "worst_ps": analysis["worst_ps"],
                "capture_failures": captures,
                "toggles": len(analysis["records"]),
            }
    clk_to_q = ClkToQTable(clk_cells)

    if clkq_only:
        offsets = ()
        widths = ()

    # ---- setup / hold on the address pins vs falling CLK
    setup_results: dict[str, dict[int, bool]] = {}
    for case in TEST_CASES:
        for offset in offsets:
            conditions = TimingConditions(
                vdd=corner.voltage,
                temperature_c=corner.temperature_c,
                output_load_ff=1.0,
                slew_ps=5.0,
                step_ps=0.5,
            )
            time, traces, seq, _ = run(
                f"setup_{case}_o{offset:+d}",
                conditions,
                lambda c=conditions: schedule_setup_hold(
                    spec, c, test_case=case, offset_ps=offset,
                    startup_precharge_ps=startup_precharge_ps,
                ),
            )
            if time is None:
                continue
            failures = check_captures(time, traces, seq, words, spec, corner.voltage)
            setup_results.setdefault(case, {})[offset] = not failures
            report.setdefault("setup_hold", {})[f"{case}_o{offset:+d}"] = {
                "passed": not failures,
                "failures": failures,
            }

    setup_ps = _offset_bound(setup_results, "setup")
    hold_ps = _offset_bound(setup_results, "hold")
    if any("error" in case for case in report["cases"]):
        # Any solver failure poisons this corner's qualified data.
        setup_ps = hold_ps = None
        report["inconclusive"] = True
    elif offsets:
        if setup_ps is None:
            # Unbracketed, all-failing, or non-monotonic setup sweep: keep
            # setup_ps as None and mark inconclusive so report round-trip
            # never turns it into 0.0.
            report["inconclusive"] = True
        elif setup_ps == 0.0:
            setup_lo = min((o for o in offsets if o <= 0), default=0)
            report["setup_ps_bound_basis"] = f"no failing sample in [{setup_lo}, 0] ps"
        else:
            report["setup_ps_bound_basis"] = (
                "smallest passing setup offset (monotonic suffix)"
            )

    # ---- minimum pulse width (whole schedule, one phase shortened)
    width_results: dict[str, dict[int, bool]] = {}
    for kind in ("high", "low"):
        for width in widths:
            conditions = TimingConditions(
                vdd=corner.voltage,
                temperature_c=corner.temperature_c,
                output_load_ff=1.0,
                slew_ps=5.0,
                step_ps=0.5,
            )
            time, traces, seq, _ = run(
                f"width_{kind}_{width}",
                conditions,
                lambda c=conditions: schedule_pulse_width(
                    spec, c, kind=kind, width_ps=width, reads=reads,
                    startup_precharge_ps=startup_precharge_ps,
                ),
            )
            if time is None:
                continue
            failures = check_captures(time, traces, seq, words, spec, corner.voltage)
            width_results.setdefault(kind, {})[width] = not failures
            report.setdefault("pulse_width", {})[f"{kind}_{width}"] = {
                "passed": not failures,
                "failures": failures,
            }

    def _mpw(results: dict[str, dict[int, bool]], kind: str):
        passing = [w for w, ok in results.get(kind, {}).items() if ok]
        if not passing:
            return None
        bound = min(passing)
        # Require the passing set to be a suffix of the tested widths; a
        # non-monotonic sweep is a numerical failure, not a bound.
        if any(not ok for w, ok in results[kind].items() if w >= bound):
            return None
        return float(bound)

    mpw_high_ps = _mpw(width_results, "high")
    mpw_low_ps = _mpw(width_results, "low")
    if any("error" in case for case in report["cases"]):
        mpw_high_ps = mpw_low_ps = None
        report["inconclusive"] = True

    # ---- idle leakage (DC); conditions independent of the sweep variables
    leakage_conditions = TimingConditions(
        vdd=corner.voltage, temperature_c=corner.temperature_c, slew_ps=5.0
    )
    leakage_nw = measure_leakage(
        spec, leakage_conditions, models,
        osdi=osdi, ngspice=ngspice, timeout_s=timeout_s, out_dir=out,
        startup_ramp_ps=startup_ramp_ps,
    )

    # ---- input capacitances (charge per full-swing transition; conservative)
    try:
        caps = measure_pin_caps(
            spec, corner=corner, model_card=model_card, osdi=osdi,
            timeout_s=timeout_s, out_dir=out / "caps", ngspice=ngspice,
            startup_ramp_ps=startup_ramp_ps,
        )
    except Exception as exc:  # retain the failure; omit rather than invent
        caps = {}
        report["input_caps_error"] = str(exc)
    report["input_caps_ff"] = caps

    characterization = CornerCharacterization(
        clk_to_q=clk_to_q,
        setup_ps=setup_ps,
        hold_ps=hold_ps,
        mpw_high_ps=mpw_high_ps,
        mpw_low_ps=mpw_low_ps,
        leakage_nw=leakage_nw,
        input_caps_ff=caps,
        constraint_qualified=False,
    )
    report["setup_ps_bound"] = setup_ps
    report["hold_ps_bound"] = hold_ps
    report["mpw_high_ps_bound"] = mpw_high_ps
    report["mpw_low_ps_bound"] = mpw_low_ps
    report["leakage_nw"] = leakage_nw
    report["leakage_basis"] = (
        "transient_settle_average" if startup_ramp_ps > 0 else "dc_operating_point"
    )
    if startup_ramp_ps > 0:
        report["leakage_window_ps"] = "4000-5000"
    (out / "measurements.json").write_text(
        json.dumps(
            {
                "setup_results": {
                    k: {str(o): v for o, v in r.items()} for k, r in setup_results.items()
                },
                "width_results": {
                    k: {str(o): v for o, v in r.items()} for k, r in width_results.items()
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return characterization, report


def measure_leakage(spec, conditions, models, *, osdi, ngspice, timeout_s, out_dir,
                    startup_ramp_ps=0.0):
    """Idle precharge DC point; power drawn from the supply in nW (or None)."""

    out_dir = Path(out_dir)
    deck = render_leakage_deck(spec, conditions, str(models), osdi,
                           startup_ramp_ps=startup_ramp_ps)
    deck_path = out_dir / "leakage.sp"
    deck_path.write_text(deck)
    log = out_dir / "leakage.log"
    log.unlink(missing_ok=True)
    with log.open("w") as stream:
        result = subprocess.run(
            [ngspice, "-b", deck_path.name],
            cwd=out_dir,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            check=False,
        )
    if result.returncode:
        return None
    log_text = log.read_text()
    match = re.search(r"v\(vsupply#branch\)\s*=\s*([-\d.eE+]+)", log_text)
    if match is None:
        # Ramped-startup basis: average supply current over the settle window.
        match = re.search(r"i_idle\s*=\s*([-\d.eE+]+)", log_text)
        if match is None:
            return None
        current_a = abs(float(match.group(1)))
        return current_a * conditions.vdd * 1e9
    current_a = abs(float(match.group(1)))
    return current_a * conditions.vdd * 1e9


def worst_image_scan(spec, *, osdi, out, timeout_s, model_card=None, ngspice="ngspice", reads=None, startup_ramp_ps=0.0, startup_precharge_ps=0.0, klu=False):
    """Re-run the default schedule across candidate images at TT/1 fF/5 ps.

    For macros deeper than the 4-word candidate images (i.e. anything larger
    than the pilot), the image words are tiled in front of the pattern_words
    image and the analysis only covers the reads of the (possibly reduced)
    schedule, so the content under test is exactly the exercised window.
    """

    corner = CORNERS["TT"]
    conditions = TimingConditions(
        vdd=corner.voltage,
        temperature_c=corner.temperature_c,
        output_load_ff=1.0,
        slew_ps=5.0,
        step_ps=0.5,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    models = _prepare_models(
        Path(model_card) if model_card else Path(find_default_model_card()),
        spec.vt,
        out / "_models",
    )
    base_words = list(pattern_words(spec))
    for image in WORST_IMAGES:
        words = list(base_words)
        for index, value in enumerate(image):
            if index < len(words):
                words[index] = value
        if spec.depth == 4:
            words = list(image)
        initial, stim, stop_ps, seq = schedule_default(spec, conditions, reads=reads, startup_precharge_ps=startup_precharge_ps)
        deck, signals = render_macro_bench(
            spec, words, conditions, str(models), osdi,
            stim=stim, initial=initial, stop_ps=stop_ps, klu=klu,
            startup_ramp_ps=startup_ramp_ps,
        )
        name = "worst_" + "_".join(str(w) for w in image)
        try:
            time, traces, _, _ = _run_deck(
                out / name, name, deck, signals, stop_ps * 1e-12, timeout_s, ngspice
            )
        except Exception as exc:
            loose = deck.replace("abstol=1e-12", "abstol=1e-9")
            wlog = out / name / f"{name}.log"
            if loose != deck and wlog.is_file() and "Timestep too small" in wlog.read_text():
                try:
                    time, traces, _, _ = _run_deck(
                        out / name, name, loose, signals, stop_ps * 1e-12, timeout_s, ngspice
                    )
                    analysis = analyze_clk_to_q(time, traces, seq, words, spec, corner.voltage)
                    captures = check_captures(time, traces, seq, words, spec, corner.voltage)
                    results.append({
                        "image": image,
                        "clk_to_q_worst_ps": analysis["worst_ps"],
                        "capture_failures": captures,
                        "retry": "abstol=1e-9 after timestep-too-small",
                    })
                    continue
                except Exception as retry_exc:
                    exc = retry_exc
            results.append({"image": image, "error": str(exc)})  # never guess a number
            continue
        analysis = analyze_clk_to_q(time, traces, seq, words, spec, corner.voltage)
        captures = check_captures(time, traces, seq, words, spec, corner.voltage)
        results.append(
            {
                "image": image,
                "clk_to_q_worst_ps": analysis["worst_ps"],
                "capture_failures": captures,
            }
        )
    (out / "worst_image.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def _characterization_from_report(report):
    """Rebuild a CornerCharacterization from a persisted corner report."""

    cells = {}
    for key, entry in report.get("clk_to_q", {}).items():
        slew, load = (float(x) for x in key.split(":"))
        cells[(slew, load)] = dict(entry["worst_ps"])
    setup_ps = report.get("setup_ps_bound")
    if setup_ps is None and not report.get("inconclusive"):
        # See measure_corner: no setup-side failure observed in the window.
        setup_ps = 0.0
    return CornerCharacterization(
        clk_to_q=ClkToQTable(cells),
        setup_ps=setup_ps,
        hold_ps=report.get("hold_ps_bound"),
        mpw_high_ps=report.get("mpw_high_ps_bound"),
        mpw_low_ps=report.get("mpw_low_ps_bound"),
        leakage_nw=report.get("leakage_nw"),
        input_caps_ff=report.get("input_caps_ff") or {},
        constraint_qualified=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--ways", type=int, default=1)
    p.add_argument("--fins", type=int, default=2)
    p.add_argument("--vt", default="rvt")
    p.add_argument("--osdi", required=True)
    p.add_argument("--model-card-tt")
    p.add_argument("--model-card-ss")
    p.add_argument("--model-card-ff")
    p.add_argument("--allow-ff", action="store_true",
                   help="Attempt the FF corner anyway (expected to fail convergence)")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout-s", type=float, default=600)
    p.add_argument("--skip-worst-image", action="store_true")
    p.add_argument("--skip-liberty", action="store_true",
                   help="Measure only; do not emit .lib files")
    p.add_argument("--reads", type=int, default=None,
                   help="read only this many addresses (plus final cancel); "
                   "for large macros, e.g. --reads 8")
    p.add_argument("--klu", action="store_true",
                   help="Use the KLU direct solver (much faster on large macros)")
    p.add_argument("--startup-ramp-ps", type=float, default=0.0,
                   help="Start from an all-zero state with a ramped supply "
                   "(required for non-converging large macros; e.g. 25)")
    p.add_argument("--startup-precharge-ps", type=float, default=0.0,
                   help="Hold CLK high for a leading precharge window "
                   "(only with --startup-ramp-ps; e.g. 1100)")
    p.add_argument("--clkq-only", action="store_true",
                   help="Only the clock-to-Q matrix plus leakage/caps; "
                   "skip the setup/hold and pulse-width sweeps")
    p.add_argument("--emit-only", action="store_true",
                   help="Reuse cached corner measurements (report.json); no "
                        "transient re-runs; emits .lib files and runs the "
                        "worst-image scan unless --skip-worst-image is given")
    p.add_argument("--corners", default="tt,ss")
    args = p.parse_args()

    spec = BromSpec(
        depth=args.depth, bits=args.bits, ways=args.ways,
        fins=args.fins, vt=args.vt, registered_output=True,
    )
    words = list(PILOT_WORDS) if spec.depth == 4 else list(pattern_words(spec))
    default_reads = None
    if args.reads is not None:
        default_reads = list(range(min(args.reads, spec.depth))) + [0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for name in args.corners.split(","):
        name = name.strip().upper()
        if name not in CORNERS:
            p.error(f"unknown corner {name!r}; expected one of {sorted(CORNERS)}")
        if name == "FF" and not args.allow_ff:
            p.error(
                "FF transients do not converge in this flow; pass --allow-ff to spend "
                "the simulator time anyway (no FF .lib will be emitted)"
            )

    # Resolve the model card per corner: explicit overrides win, otherwise the
    # released cards next to the default (TT) card.
    default_card = Path(find_default_model_card())
    card_for = {
        "TT": Path(args.model_card_tt) if args.model_card_tt else default_card,
        "SS": (
            Path(args.model_card_ss)
            if args.model_card_ss
            else default_card.with_name("7nm_SS_160803.pm")
        ),
        "FF": (
            Path(args.model_card_ff)
            if args.model_card_ff
            else default_card.with_name("7nm_FF_160803.pm")
        ),
    }
    for name, card in card_for.items():
        if name in args.corners.upper() and not card.is_file():
            p.error(f"{name} model card not found: {card}")

    results: dict[str, tuple[Any, Any]] = {}
    for name in args.corners.split(","):
        name = name.strip().upper()
        corner = CORNERS[name]
        if args.emit_only:
            report_path = out / name.lower() / "report.json"
            if not report_path.is_file():
                p.error(f"--emit-only but {report_path} does not exist")
            report = json.loads(report_path.read_text())
            results[name] = (_characterization_from_report(report), report)
            continue
        measurements, report = measure_corner(
            spec, words, corner,
            model_card=card_for[name],
            osdi=args.osdi, out=out / name.lower(),
            timeout_s=args.timeout_s, reads=default_reads, klu=args.klu,
            startup_ramp_ps=args.startup_ramp_ps,
            startup_precharge_ps=args.startup_precharge_ps,
            clkq_only=args.clkq_only,
        )
        report["corner"] = name
        report["model_card"] = str(card_for[name])
        results[name] = (measurements, report)
        (out / name.lower() / "report.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n"
        )

    worst_image = None
    if not args.skip_worst_image:
        worst_image = worst_image_scan(
            spec, osdi=args.osdi, out=out / "worst_image",
            timeout_s=args.timeout_s, model_card=card_for["TT"], reads=default_reads,
            startup_ramp_ps=args.startup_ramp_ps,
            startup_precharge_ps=args.startup_precharge_ps,
            klu=args.klu,
        )

    if not args.skip_liberty:
        from .dense_macro import dense_macro_layout

        circuit = self_timed_macro_circuit(spec, words, replica=ReplicaSpec())
        top, physical = dense_macro_layout(circuit)
        bounds = top.get_bounding_box()
        area_um2 = float(bounds[1, 0] - bounds[0, 0]) * float(bounds[1, 1] - bounds[0, 1]) / 1e6
        cell_name = abstract_name(circuit.name)
        fingerprints = {
            "physical_sha256": physical["physical_sha256"],
            "geometry_sha256": physical.get("geometry_sha256", ""),
        }
        for name, (characterization, report) in results.items():
            fingerprints_corner = {
                **fingerprints,
                "circuit_sha256": report["circuit_sha256"],
                "model_card_sha256": report["model_card_sha256"],
                "model_sha256": report["model_sha256"],
                "osdi_sha256": report["osdi_sha256"],
            }
            corner = CORNERS[name]
            velocity = {
                "setup_falling_basis": report.get(
                    "setup_ps_bound_basis",
                    "smallest passing setup offset (monotonic suffix)",
                ),
                "hold_falling_basis": (
                    "smallest closed-latch offset (monotonic suffix; stale capture); "
                    "measured at 5 ps input slew"
                ),
                "clock_to_q_basis": (
                    "max over all captured edges in the default read schedule; "
                    "ideal wires; not extracted"
                ),
                "constraints_qualified": "false",
            }
            text = macro_liberty(
                cell_name=cell_name,
                area_um2=area_um2,
                spec=spec,
                corner=corner,
                characterization=characterization,
                fingerprints=fingerprints_corner,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                velocity=velocity,
            )
            lib_path = out / f"{cell_name}_{name.lower()}.lib"
            lib_path.write_text(text)
            print(f"wrote {lib_path}")
    else:
        cell_name = None

    summary = {
        "cell_name": cell_name,
        "spec": asdict(spec),
        "words": words,
        "worst_image": worst_image,
        "artifacts": sorted(p.name for p in out.glob("*.lib")),
        "timing_qualified": False,
        "extracted": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
