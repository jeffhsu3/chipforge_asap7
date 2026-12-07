"""Transient measurements that feed the BROM Liberty views (full pilot & scalable reduced).

Supports two characterization modes:
* ``full``: full-transistor-netlist BSIM-CMG 107 transients (ideal wires,
  default for the 4x2..16x* pilot macros).
* ``reduced``: scalable reduced-netlist BSIM-CMG 107 characterization via
  :mod:`chipforge_asap7.brom.reduced_timing` (1 watched bit + replica + merged
  passive loads + FasterCap-calibrated distributed RC ladders, covering
  ``TT/FF/SS``, ``ways in {1,2,4,8}``, ``banks in {1,2}``, full address-bit
  setup/hold sweeps, dynamic read energy, and Kirchhoff static DC leakage in
  seconds per corner up through ``4096x148`` / ``16384x148``).

All emitted ``.lib`` files record ``timing_qualified: false`` (research
collateral, not foundry sign-off).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math  # noqa: F401  (kept for parity with sibling benches)
import os
import re
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..devices.spice import (
    _osdi_command_path,
    find_default_model_card,
    translate_asap7_model,
)
from .abstract import abstract_name
from .compiler import BromSpec
from .distribution import size_control_distribution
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
from .wire_rc import size_wire_rc_distribution

__all__ = [
    "measure_corner",
    "measure_corner_reduced",
    "render_macro_bench",
    "schedule_default",
    "schedule_pulse_width",
    "schedule_setup_hold",
    "setup_hold_cases",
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


def setup_hold_cases(spec: BromSpec) -> dict[str, tuple[int, list[int]]]:
    """Single-bit setup/hold transition cases covering ALL ``A[0..ab-1]``.

    Covers column-mux bits (``0..column_bits-1``), CGEN offset bits
    (``column_bits..column_bits+1``), block low/high spine bits, and the
    ``banks == 2`` bank-select MSB in both rising and falling polarities.
    For ``address_bits == 2``, matches :data:`TEST_CASES` identically.
    """
    cases: dict[str, tuple[int, list[int]]] = {}
    for bit in range(spec.address_bits):
        other = 1 << bit
        if other >= spec.depth:
            continue
        cases[f"rise_b{bit}"] = (2, [0, 0, other, other, other])
    for bit in range(spec.address_bits):
        other = 1 << bit
        if other >= spec.depth:
            continue
        cases[f"fall_b{bit}"] = (2, [other, other, 0, 0, 0])
    return cases


def _build_circuit(
    spec: BromSpec,
    words: Sequence[int],
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
    c = self_timed_macro_circuit(spec, words, replica=replica or ReplicaSpec())
    if wire_rc_controls:
        size_wire_rc_distribution(c)
    elif sized_controls:
        size_control_distribution(c)
    return c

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

    ``test_case`` may be a case name in :func:`setup_hold_cases` (covering every
    address bit ``A[0..ab-1]``), a key in :data:`TEST_CASES`, or an explicit
    ``(test_cycle, seq)`` tuple.

    ``startup_precharge_ps`` prepends the same leading precharge window as
    ``schedule_default``; the default keeps the original schedule unchanged.
    """

    scale = phase_scale or conditions.phase_scale
    offset = float(startup_precharge_ps)
    if isinstance(test_case, tuple):
        test_cycle, seq = test_case
    else:
        cases = setup_hold_cases(spec)
        if test_case in cases:
            test_cycle, seq = cases[test_case]
        else:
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
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
    """Render a self-timed, registered-output macro deck with a given stimulus.

    Supports single- and dual-bank macros (``BL<*>`` vs ``BL_BOT<*>/BL_TOP<*>``),
    custom ``replica``, bitline keepers, and sized/wire-RC control distribution.

    ``startup_ramp_ps`` starts with an all-zero state and ramps the supply
    0 -> vdd over that interval; the macro settles into precharge-parked
    idle before the first stimulus. Needed for macros whose initial idle
    guesses don't converge; the .nodeset seeding is skipped.
    """

    c = _build_circuit(
        spec,
        words,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    by_name = {d.name: d for d in c.devices}
    nets = sorted({n for d in c.devices for n in d.nodes})
    nodes = {net: f"n{i}" for i, net in enumerate(nets)}
    nodes.update(VDD="vdd", VSS="0")
    model_card = str(Path(model_card).resolve())
    osdi = Path(osdi).resolve()
    osdi_cmd = str(_osdi_command_path(osdi))
    signals = ["CLK", "RESETN"] + [f"A[{bit}]" for bit in range(spec.address_bits)]
    signals += [f"Q[{bit}]" for bit in range(spec.bits)]
    if spec.banks == 2:
        signals += [f"BL_BOT<{i}>" for i in range(spec.columns)]
        signals += [f"BL_TOP<{i}>" for i in range(spec.columns)]
    else:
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
        if spec.banks == 2:
            for col in range(spec.columns):
                lines.append(
                    f"CBLB{col} {nodes[f'BL_BOT<{col}>']} 0 {conditions.bitline_load_ff:g}f"
                )
                lines.append(
                    f"CBLT{col} {nodes[f'BL_TOP<{col}>']} 0 {conditions.bitline_load_ff:g}f"
                )
        else:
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


def render_leakage_deck(
    spec,
    conditions,
    model_card,
    osdi,
    startup_ramp_ps=0.0,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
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
    c = _build_circuit(
        spec,
        [0] * spec.depth,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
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


def render_cap_probe(
    spec,
    conditions,
    model_card,
    osdi,
    pin,
    ramp_ps=1000.0,
    startup_ramp_ps=0.0,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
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
    c = _build_circuit(
        spec,
        [0] * spec.depth,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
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


def measure_pin_caps(
    spec,
    *,
    corner,
    model_card,
    osdi,
    timeout_s,
    out_dir,
    ramp_ps=1000.0,
    ngspice="ngspice",
    startup_ramp_ps=0.0,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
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
        deck = render_cap_probe(
            spec,
            conditions,
            models,
            osdi,
            pin,
            ramp_ps,
            startup_ramp_ps=startup_ramp_ps,
            replica=replica,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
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
            except (OSError, RuntimeError, ValueError):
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


def measure_corner(
    spec,
    words,
    corner,
    *,
    model_card,
    osdi,
    out,
    timeout_s,
    slews=INDEX_SLEWS_PS,
    loads=INDEX_LOADS_FF,
    offsets=OFFSETS_PS,
    widths=WIDTHS_PS,
    ngspice="ngspice",
    reads=None,
    klu=False,
    startup_ramp_ps=0.0,
    startup_precharge_ps=0.0,
    clkq_only=False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
    """Run every measurement for one corner (full netlist); returns (characterization, report)."""

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    models = _prepare_models(Path(model_card), spec.vt, out)
    rep = replica or ReplicaSpec()
    circuit_hash = hashlib.sha256(
        _build_circuit(
            spec,
            words,
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
        .netlist()
        .encode()
    ).hexdigest()
    report: dict[str, Any] = {
        "corner": corner.name,
        "mode": "full",
        "spec": asdict(spec),
        "replica": asdict(rep),
        "words": list(words),
        "circuit_sha256": circuit_hash,
        "model_card": str(model_card),
        "model_card_sha256": hashlib.sha256(Path(model_card).read_bytes()).hexdigest(),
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
                spec,
                words,
                conditions,
                str(models),
                osdi,
                stim=stim,
                initial=initial,
                stop_ps=stop_ps,
                klu=klu,
                startup_ramp_ps=startup_ramp_ps,
                replica=rep,
                sized_controls=sized_controls,
                wire_rc_controls=wire_rc_controls,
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

    # ---- setup / hold on EVERY address pin A[0..ab-1] vs falling CLK
    setup_results: dict[str, dict[int, bool]] = {}
    sh_cases = setup_hold_cases(spec)
    for case in sh_cases:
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
                lambda c=conditions, cs=case, of=offset: schedule_setup_hold(
                    spec,
                    c,
                    test_case=cs,
                    offset_ps=of,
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
                lambda c=conditions, kd=kind, wd=width: schedule_pulse_width(
                    spec,
                    c,
                    kind=kd,
                    width_ps=wd,
                    reads=reads,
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
        spec,
        leakage_conditions,
        models,
        osdi=osdi,
        ngspice=ngspice,
        timeout_s=timeout_s,
        out_dir=out,
        startup_ramp_ps=startup_ramp_ps,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )

    # ---- input capacitances (charge per full-swing transition; conservative)
    try:
        caps = measure_pin_caps(
            spec,
            corner=corner,
            model_card=model_card,
            osdi=osdi,
            timeout_s=timeout_s,
            out_dir=out / "caps",
            ngspice=ngspice,
            startup_ramp_ps=startup_ramp_ps,
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
    except Exception as exc:  # noqa: BLE001  # retain the failure; omit rather than invent
        caps = {}
        report["input_caps_error"] = str(exc)
    report["input_caps_ff"] = caps

    min_period_ps = (
        float(mpw_low_ps + mpw_high_ps)
        if mpw_low_ps is not None and mpw_high_ps is not None
        else None
    )
    characterization = CornerCharacterization(
        clk_to_q=clk_to_q,
        setup_ps=setup_ps,
        hold_ps=hold_ps,
        mpw_high_ps=mpw_high_ps,
        mpw_low_ps=mpw_low_ps,
        leakage_nw=leakage_nw,
        input_caps_ff=caps,
        constraint_qualified=False,
        min_period_ps=min_period_ps,
    )
    report["setup_ps_bound"] = setup_ps
    report["hold_ps_bound"] = hold_ps
    report["mpw_high_ps_bound"] = mpw_high_ps
    report["mpw_low_ps_bound"] = mpw_low_ps
    report["min_period_ps"] = min_period_ps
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


def measure_corner_reduced(
    spec: BromSpec,
    corner: LibertyCorner,
    *,
    model_card: Path | None = None,
    osdi: Path,
    out: Path,
    timeout_s: float = 600.0,
    slews: Sequence[float] = INDEX_SLEWS_PS,
    loads: Sequence[float] = INDEX_LOADS_FF,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    wires: bool = True,
    jobs: int = 6,
    resolution: float = 10.0,
) -> tuple[CornerCharacterization, dict[str, Any]]:
    """Scalable reduced-netlist characterization (TT/FF/SS, energy, leakage, 3x3 NLDM)."""
    from . import reduced_timing as rt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rep = replica or ReplicaSpec()
    brom_corner = rt.BromCorner(
        name=rt.normalize_corner(corner.name),
        card=Path(model_card).name if model_card is not None else corner.model_card,
        vdd=corner.voltage,
        temperature_c=corner.temperature_c,
    )
    card_path = Path(model_card) if model_card is not None else brom_corner.model_card()

    a, b = rt.read_words(spec)
    c_rise = rt.build_macro_circuit(
        spec,
        rt.worst_words(spec, zero_word=b, watched_bit=0),
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    c_fall = rt.build_macro_circuit(
        spec,
        rt.worst_words(spec, zero_word=a, watched_bit=0),
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    path_rise = rt._reduce_circuit(spec, c_rise, (a, b), (0,))
    path_fall = rt._reduce_circuit(spec, c_fall, (a, b), (0,))
    ep = rt._build_energy_paths(
        spec,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )

    ct = rt.characterize_corner(
        spec,
        brom_corner,
        Path(osdi),
        out / "reduced",
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
        wires=wires,
        jobs=jobs,
        resolution=resolution,
        timeout_s=timeout_s,
        path_rise=path_rise,
        path_fall=path_fall,
        energy_paths=ep,
        circuit_for_leakage=c_rise,
    )

    # Measure full 2-D (slew x load) clk_to_q and q_transition tables on reduced netlist.
    low = max(400.0, round(ct.min_low * 1.35))
    high = max(400.0, round(ct.min_high * 1.35))
    clk_cells: dict[tuple[float, float], dict[str, float | None]] = {}
    tr_cells: dict[tuple[float, float], dict[str, float | None]] = {}
    clk_report: dict[str, Any] = {}
    tr_report: dict[str, Any] = {}

    def _run_cell(item: tuple[float, float]) -> tuple[float, float, dict[str, float], dict[str, float]]:
        slew, load = item
        if slew == 5.0 and load in ct.loads_ff:
            idx = ct.loads_ff.index(load)
            return (
                slew,
                load,
                {"rise": float(ct.clk_q_rise[idx]), "fall": float(ct.clk_q_fall[idx])},
                {"rise": float(ct.q_rise_slew[idx]), "fall": float(ct.q_fall_slew[idx])},
            )
        stim = rt.Stimulus(
            (a, b, a),
            low=low,
            high=high,
            slew=slew,
            load_ff=load,
            max_step=min(1.0, slew / 2.0),
            tail=high,
        )
        w = rt.simulate(
            spec,
            path_rise,
            stim,
            brom_corner,
            Path(osdi),
            ("Q[0]",),
            out / "grid" / f"s{slew:g}_l{load:g}",
            wires=wires,
            replica=rep,
            timeout_s=timeout_s,
        )
        settle = slew / 2.0
        if spec.registered_output:
            fall = rt._edge(w, stim.rise(1) + settle, stim.rise(2), rising=False)
            rise = rt._edge(w, stim.rise(2) + settle, stim.stop, rising=True)
        else:
            fall = rt._edge(w, stim.fall(1) + settle, stim.rise(1), rising=False)
            rise = rt._edge(w, stim.fall(2) + settle, stim.rise(2), rising=True)
        return (
            slew,
            load,
            {"rise": round(float(rise[0]), 2), "fall": round(float(fall[0]), 2)},
            {"rise": round(float(rise[1]), 2), "fall": round(float(fall[1]), 2)},
        )

    grid_pairs = [(s, ld) for s in slews for ld in loads]
    with ThreadPoolExecutor(max_workers=min(jobs, max(len(grid_pairs), 1))) as pool:
        for slew, load, c2q_d, tr_d in pool.map(_run_cell, grid_pairs):
            clk_cells[(slew, load)] = c2q_d
            tr_cells[(slew, load)] = tr_d
            clk_report[f"{slew:g}:{load:g}"] = {"worst_ps": c2q_d, "capture_failures": []}
            tr_report[f"{slew:g}:{load:g}"] = {"worst_ps": tr_d}

    caps: dict[str, float] = {}
    if ct.clk_cap is not None:
        caps["CLK"] = ct.clk_cap
    if ct.resetn_cap is not None:
        caps["RESETN"] = ct.resetn_cap
    if ct.address_cap is not None:
        for bit in range(spec.address_bits):
            caps[f"A[{bit}]"] = ct.address_cap

    leakage_nw = None if ct.leakage_uw is None else round(ct.leakage_uw * 1000.0, 4)
    q_toggle_fj: float | None = None
    if ct.q_rise_energy_fj and ct.q_fall_energy_fj:
        nom_i = 1 if len(ct.q_rise_energy_fj) > 1 else 0
        q_toggle_fj = round(
            0.5 * (ct.q_rise_energy_fj[nom_i] + ct.q_fall_energy_fj[nom_i]), 4
        )

    characterization = CornerCharacterization(
        clk_to_q=ClkToQTable(clk_cells),
        setup_ps=max(0.0, ct.setup),
        hold_ps=max(0.0, ct.hold),
        mpw_high_ps=ct.min_high,
        mpw_low_ps=ct.min_low,
        leakage_nw=leakage_nw,
        input_caps_ff=caps,
        constraint_qualified=False,
        q_transition=ClkToQTable(tr_cells),
        min_period_ps=ct.min_period,
        clk_energy_pj=ct.clk_energy_pj,
        q_toggle_energy_fj=q_toggle_fj,
        read_energy_pj=ct.read_energy_pj,
    )
    models = _prepare_models(card_path, spec.vt, out)
    report: dict[str, Any] = {
        "corner": corner.name,
        "mode": "reduced",
        "wires": "estimated" if wires else "ideal",
        "spec": asdict(spec),
        "replica": asdict(rep),
        "circuit_sha256": rt.circuit_digest(
            spec,
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
            path=path_rise,
        ),
        "model_card": str(card_path),
        "model_card_sha256": hashlib.sha256(card_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(models.read_bytes()).hexdigest(),
        "osdi_sha256": hashlib.sha256(Path(osdi).read_bytes()).hexdigest(),
        "devices_simulated": len(path_rise.devices),
        "devices_removed": path_rise.removed,
        "address_bits_toggled": list(range(spec.address_bits)),
        "clk_to_q": clk_report,
        "q_transition": tr_report,
        "setup_ps_bound": max(0.0, ct.setup),
        "hold_ps_bound": max(0.0, ct.hold),
        "setup_ps_raw": ct.setup,
        "hold_ps_raw": ct.hold,
        "mpw_high_ps_bound": ct.min_high,
        "mpw_low_ps_bound": ct.min_low,
        "min_period_ps": ct.min_period,
        "leakage_nw": leakage_nw,
        "leakage_uw": ct.leakage_uw,
        "leakage_basis": "kirchhoff_dc_operating_point",
        "read_energy_pj": ct.read_energy_pj,
        "bit_energy_fj": ct.bit_energy_fj,
        "clk_energy_pj": ct.clk_energy_pj,
        "q_rise_energy_fj": list(ct.q_rise_energy_fj or ()),
        "q_fall_energy_fj": list(ct.q_fall_energy_fj or ()),
        "q_toggle_energy_fj": q_toggle_fj,
        "active_power_mw": ct.active_power_mw,
        "input_caps_ff": caps,
        "corner_timing": {
            k: list(v) if isinstance(v, tuple) else v for k, v in asdict(ct).items()
        },
        "timing_qualified": False,
        "extracted": False,
        "power_source": "measured",
    }
    return characterization, report


def measure_leakage(
    spec,
    conditions,
    models,
    *,
    osdi,
    ngspice,
    timeout_s,
    out_dir,
    startup_ramp_ps=0.0,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
    """Idle precharge DC point; power drawn from the supply in nW (or None)."""

    out_dir = Path(out_dir)
    deck = render_leakage_deck(
        spec,
        conditions,
        str(models),
        osdi,
        startup_ramp_ps=startup_ramp_ps,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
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


def worst_image_scan(
    spec,
    *,
    osdi,
    out,
    timeout_s,
    model_card=None,
    ngspice="ngspice",
    reads=None,
    startup_ramp_ps=0.0,
    startup_precharge_ps=0.0,
    klu=False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
):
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
            spec,
            words,
            conditions,
            str(models),
            osdi,
            stim=stim,
            initial=initial,
            stop_ps=stop_ps,
            klu=klu,
            startup_ramp_ps=startup_ramp_ps,
            replica=replica,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
        name = "worst_" + "_".join(str(w) for w in image)
        try:
            time, traces, _, _ = _run_deck(
                out / name, name, deck, signals, stop_ps * 1e-12, timeout_s, ngspice
            )
        except Exception as exc:  # noqa: BLE001
            err: Exception = exc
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
                except Exception as retry_exc:  # noqa: BLE001
                    err = retry_exc
            results.append({"image": image, "error": str(err)})  # never guess a number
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
    tr_cells = {}
    for key, entry in report.get("q_transition", {}).items():
        slew, load = (float(x) for x in key.split(":"))
        tr_cells[(slew, load)] = dict(entry["worst_ps"])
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
        q_transition=ClkToQTable(tr_cells) if tr_cells else None,
        min_period_ps=report.get("min_period_ps"),
        clk_energy_pj=report.get("clk_energy_pj"),
        q_toggle_energy_fj=report.get("q_toggle_energy_fj"),
        read_energy_pj=report.get("read_energy_pj"),
    )


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--word-bits", "--bits", dest="bits", type=int, default=2)
    p.add_argument("--column-mux", "--ways", dest="ways", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--banks", type=int, choices=(1, 2), default=1)
    p.add_argument("--fins", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--vt", choices=("rvt", "lvt", "slvt", "sram"), default="rvt")
    p.add_argument("--keeper-fins", type=int, choices=(0, 1, 2, 3), default=0)
    p.add_argument("--keeper-stack", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--replica-guard-pairs", type=int, default=4)
    p.add_argument("--replica-extra-blocks", type=int, default=1)
    p.add_argument("--replica-share", type=int, default=1)
    p.add_argument("--sized-controls", action="store_true")
    p.add_argument("--wire-rc-controls", action="store_true")
    p.add_argument(
        "--mode",
        choices=("auto", "reduced", "full"),
        default="auto",
        help="Characterization engine: 'reduced' (scalable, TT/FF/SS), 'full' "
        "(full-netlist pilot), or 'auto' ('reduced' for depth > 16 or banks == 2)",
    )
    p.add_argument(
        "--no-wires",
        action="store_true",
        help="Disable FasterCap-calibrated distributed wire RC ladders in reduced mode",
    )
    p.add_argument("--jobs", type=int, default=6, help="Parallel ngspice workers (reduced mode)")
    p.add_argument("--resolution", type=float, default=10.0, help="Search resolution in ps (reduced mode)")
    p.add_argument("--osdi", default=None, help="Path to BSIMCMG107.osdi (auto-discovered if omitted)")
    p.add_argument("--model-card-tt")
    p.add_argument("--model-card-ss")
    p.add_argument("--model-card-ff")
    p.add_argument("--allow-ff", action="store_true",
                   help="Deprecated compatibility flag (FF is now enabled natively)")
    p.add_argument("--out", "--output-dir", dest="out", required=True)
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
                   "(required for non-converging large full-netlist macros; e.g. 25)")
    p.add_argument("--startup-precharge-ps", type=float, default=0.0,
                   help="Hold CLK high for a leading precharge window "
                   "(only with --startup-ramp-ps; e.g. 1100)")
    p.add_argument("--clkq-only", action="store_true",
                   help="Only the clock-to-Q matrix plus leakage/caps; "
                   "skip the setup/hold and pulse-width sweeps (full mode)")
    p.add_argument("--emit-only", action="store_true",
                   help="Reuse cached corner measurements (report.json); no "
                        "transient re-runs; emits .lib files and runs the "
                        "worst-image scan unless --skip-worst-image is given")
    p.add_argument("--corners", default="tt,ff,ss")
    args = p.parse_args(argv)

    from . import reduced_timing as rt

    spec = BromSpec(
        depth=args.depth,
        bits=args.bits,
        ways=args.ways,
        fins=args.fins,
        vt=args.vt,
        keeper_fins=args.keeper_fins,
        keeper_stack=args.keeper_stack,
        registered_output=True,
        banks=args.banks,
    )
    rep = ReplicaSpec(
        guard_pairs=args.replica_guard_pairs,
        extra_blocks=args.replica_extra_blocks,
        share=args.replica_share,
    )
    effective_mode = (
        ("reduced" if (spec.depth > 16 or spec.banks == 2) else "full")
        if args.mode == "auto"
        else args.mode
    )
    words = list(PILOT_WORDS) if spec.depth == 4 else list(pattern_words(spec))
    default_reads = None
    if args.reads is not None:
        default_reads = list(range(min(args.reads, spec.depth))) + [0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    osdi_path = Path(args.osdi) if args.osdi else rt.default_osdi(out / "_osdi")

    corner_names: list[str] = []
    for raw_name in args.corners.split(","):
        tok = raw_name.strip().upper()
        if not tok:
            continue
        alias = {"TYPICAL": "TT", "FAST": "FF", "SLOW": "SS"}.get(tok, tok)
        if alias not in CORNERS:
            p.error(f"unknown corner {raw_name!r}; expected one of {sorted(CORNERS)}")
        if alias not in corner_names:
            corner_names.append(alias)
    if not corner_names:
        p.error("at least one corner is required")

    # Resolve model cards per corner (worktree-aware via reduced_timing.CORNERS).
    card_override = {"TT": args.model_card_tt, "SS": args.model_card_ss, "FF": args.model_card_ff}
    card_for: dict[str, Path] = {}
    for name in corner_names:
        if card_override[name]:
            card_for[name] = Path(card_override[name])
        else:
            card_for[name] = rt.resolve_corner(name).model_card()
        if not card_for[name].is_file():
            p.error(f"{name} model card not found: {card_for[name]}")

    results: dict[str, tuple[Any, Any]] = {}
    for name in corner_names:
        corner = CORNERS[name]
        if args.emit_only:
            report_path = out / name.lower() / "report.json"
            if not report_path.is_file():
                p.error(f"--emit-only but {report_path} does not exist")
            report = json.loads(report_path.read_text())
            results[name] = (_characterization_from_report(report), report)
            continue
        if effective_mode == "reduced":
            measurements, report = measure_corner_reduced(
                spec,
                corner,
                model_card=card_for[name],
                osdi=osdi_path,
                out=out / name.lower(),
                timeout_s=args.timeout_s,
                replica=rep,
                sized_controls=args.sized_controls,
                wire_rc_controls=args.wire_rc_controls,
                wires=not args.no_wires,
                jobs=args.jobs,
                resolution=args.resolution,
            )
        else:
            # In full mode on FF, default to KLU + ramped startup if not explicitly given.
            use_klu = args.klu or (name == "FF")
            ramp = args.startup_ramp_ps if args.startup_ramp_ps > 0 else (40.0 if name == "FF" else 0.0)
            prech = args.startup_precharge_ps if args.startup_precharge_ps > 0 else (600.0 if ramp > 0 else 0.0)
            measurements, report = measure_corner(
                spec,
                words,
                corner,
                model_card=card_for[name],
                osdi=osdi_path,
                out=out / name.lower(),
                timeout_s=args.timeout_s,
                reads=default_reads,
                klu=use_klu,
                startup_ramp_ps=ramp,
                startup_precharge_ps=prech,
                clkq_only=args.clkq_only,
                replica=rep,
                sized_controls=args.sized_controls,
                wire_rc_controls=args.wire_rc_controls,
            )
        report["corner"] = name
        report["model_card"] = str(card_for[name])
        results[name] = (measurements, report)
        (out / name.lower() / "report.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n"
        )

    # Also write multi-corner timing.json consumable directly by brom.package.load_timing_report!
    timing_bundle: dict[str, Any] = {
        "format": rt.REPORT_FORMAT if effective_mode == "reduced" else "chipforge-asap7-brom-liberty/1",
        "mode": effective_mode,
        "spec": asdict(spec),
        "replica": asdict(rep),
        "corners": {
            rt.normalize_corner(name): rep_dict.get("corner_timing", rep_dict)
            for name, (_, rep_dict) in results.items()
        },
    }
    (out / "timing.json").write_text(json.dumps(timing_bundle, indent=2, default=str) + "\n")

    worst_image = None
    if not args.skip_worst_image and effective_mode == "full":
        tt_card = card_for.get("TT") or rt.resolve_corner("TT").model_card()
        worst_image = worst_image_scan(
            spec,
            osdi=osdi_path,
            out=out / "worst_image",
            timeout_s=args.timeout_s,
            model_card=tt_card,
            reads=default_reads,
            startup_ramp_ps=args.startup_ramp_ps,
            startup_precharge_ps=args.startup_precharge_ps,
            klu=args.klu,
            replica=rep,
            sized_controls=args.sized_controls,
            wire_rc_controls=args.wire_rc_controls,
        )

    if not args.skip_liberty:
        from .views import _default_macro_name, _estimated_geometry_um

        if effective_mode == "full" and spec.depth <= 64:
            from .dense_macro import dense_macro_layout

            circuit = _build_circuit(
                spec,
                words,
                replica=rep,
                sized_controls=args.sized_controls,
                wire_rc_controls=args.wire_rc_controls,
            )
            top, physical = dense_macro_layout(circuit)
            bounds = top.get_bounding_box()
            area_um2 = float(bounds[1, 0] - bounds[0, 0]) * float(bounds[1, 1] - bounds[0, 1]) / 1e6
            cell_name = abstract_name(circuit.name)
            fingerprints = {
                "physical_sha256": physical["physical_sha256"],
                "geometry_sha256": physical.get("geometry_sha256", ""),
            }
        else:
            _, _, _, _, area_um2 = _estimated_geometry_um(
                spec,
                self_timed=True,
                registered_output=True,
                replica_share=rep.share,
                extra_blocks=rep.extra_blocks,
            )
            cell_name = _default_macro_name(spec, self_timed=True, replica=rep)
            fingerprints = {}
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
                "characterization_mode": effective_mode,
                "wires": report.get("wires", "ideal"),
                "setup_falling_basis": report.get(
                    "setup_ps_bound_basis",
                    "all-bit complement bisection" if effective_mode == "reduced"
                    else "smallest passing setup offset (monotonic suffix)",
                ),
                "hold_falling_basis": (
                    "all-bit complement bisection" if effective_mode == "reduced"
                    else "smallest closed-latch offset (monotonic suffix; stale capture); measured at 5 ps input slew"
                ),
                "clock_to_q_basis": (
                    "reduced-netlist BSIM-CMG 107 with FasterCap-calibrated RC ladders"
                    if effective_mode == "reduced" and not args.no_wires
                    else "BSIM-CMG 107; ideal wires; not extracted"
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
                timestamp=datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                velocity=velocity,
            )
            lib_path = out / f"{cell_name}_{name.lower()}.lib"
            lib_path.write_text(text)
            print(f"wrote {lib_path}")
    else:
        cell_name = None

    summary = {
        "cell_name": cell_name,
        "mode": effective_mode,
        "spec": asdict(spec),
        "replica": asdict(rep),
        "words": words if len(words) <= 64 else f"<{len(words)} words>",
        "worst_image": worst_image,
        "timing_report": "timing.json",
        "artifacts": sorted(p.name for p in out.glob("*.lib")),
        "timing_qualified": False,
        "extracted": False,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
