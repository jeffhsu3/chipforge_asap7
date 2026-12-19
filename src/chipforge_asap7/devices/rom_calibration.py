"""Fit the NOR ROM's estimated Liberty to SPICE: `TimingCalibration`.

An anchor is one macro the compiler built and `rom_timing` characterized: the
command line that builds it, its macro name and circuit digest, and per corner
the bare measurement (``clk_q_ps``, ``min_period_ps``, ``min_low_ps``,
``min_high_ps``).  ``tests/data/rom_timing_anchors.json`` holds them and
``scripts/fit_rom_timing_calibration.py`` collects them from reports and writes
the fitted constant into `rom_views`.

The fit is a conservative envelope.  For each family (`calibration_family`:
the read, and mux-1 or muxed), measured corner and limit (``clk_q``, which also
scales ``Q``'s slew, and the 50%-duty period, which scales ``min_period`` and
the pulse widths), the scale is the largest ratio, over the family's anchors
without selective precharge, of the Liberty a measurement would ship
(``MEASURED_MARGIN`` times it) to the raw estimate, times `GUARD`.  One scale
for every shape won't do: on the first eight anchors a 256x148 mux-1 macro
needed 1.7 at typical where the deep muxed ones needed 1.1-1.3, so one
envelope left the deep macros slower than ``MARGIN`` had them.
The selective-precharge pulse then gets the smallest scale that keeps every
selective-precharge anchor covered by the same guard.  A corner nobody
measured gets typical's scale times its ratio in `UNMEASURED_CORNER_RATIO`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .rom_decoder import CLI_DERIVED, RomDecoderSpec
from .rom_views import (
    CALIBRATED_LIMITS,
    CORNERS,
    MEASURED_MARGIN,
    TimingCalibration,
    calibration_family,
    estimate_timing,
    estimated_pin_columns,
)

__all__ = [
    "ANCHORS_FORMAT",
    "ANCHORS_PATH",
    "GUARD",
    "UNMEASURED_CORNER_RATIO",
    "anchor_spec",
    "collect_anchor",
    "fit_calibration",
    "format_calibration",
    "load_anchors",
    "measured_limits",
    "raw_limits",
]

ANCHORS_FORMAT = "chipforge_asap7.rom_timing_anchors.v1"
#: Where the anchors live in a checkout.
ANCHORS_PATH = (
    Path(__file__).resolve().parents[3] / "tests/data/rom_timing_anchors.json"
)
#: Every anchor's calibrated Liberty is at least this times the Liberty its
#: measurement would ship.
GUARD = 1.05
#: A corner without anchors: its scale relative to typical's.  The fast
#: corner measured 0.78-0.79 of typical on 4096x72 and 8192x72 SPICE runs
#: (above the 0.75 of `CORNERS`).
UNMEASURED_CORNER_RATIO = {"fast": 0.80, "slow": 1.44}


def _family(spec: RomDecoderSpec) -> str:
    family = calibration_family(spec)
    if family is None:
        raise ValueError("only a flow-through or two-phase read ships a Liberty")
    return family


def anchor_spec(argv: Sequence[str]) -> RomDecoderSpec:
    """The spec ``asap7-rom argv --characterize ...`` simulates: its pins at
    the edge.

    An address-decoded macro chooses how its latches fold and whether its
    ``DONE`` timer is a stacked chain (`RomDecoderSpec.latch_fold`). The
    shipped anchors were measured before it did, with one latch row and an
    inverter chain: an anchor that gives neither ``--latch-rows`` nor
    ``--stacked-delay`` is that layout, and one measured on a newer macro
    names its choices.
    """
    from .cli import parse_spec

    args = parse_spec(
        RomDecoderSpec, list(argv), description="ROM timing anchor", derived=CLI_DERIVED
    )
    spec = args.spec
    measured: dict[str, Any] = {}
    if not spec.sequential:
        if spec.latch_rows is None:
            measured["latch_rows"] = 1
        if spec.stacked_delay is None:
            measured["stacked_delay"] = False
    return replace(spec, edge_pins=True, **measured)


def measured_limits(corner: dict[str, Any]) -> dict[str, float]:
    """The ``clk_q`` and 50%-duty period the measured Liberty ships, margin in."""
    low, high = corner["min_low_ps"], corner["min_high_ps"]
    period = corner.get("min_period_ps")
    period = low + high if period is None else period
    return {
        "clk_q": MEASURED_MARGIN * corner["clk_q_ps"],
        "period": MEASURED_MARGIN * max(period, 2 * low, 2 * high),
    }


def raw_limits(spec: RomDecoderSpec, sel_prech_scale: float = 1.0) -> dict[str, float]:
    """The estimate's typical ``clk_q`` and 50%-duty period with no margin."""
    unit = TimingCalibration(
        "raw",
        {(_family(spec), "typical", limit): 1.0 for limit in CALIBRATED_LIMITS},
        sel_prech_scale=sel_prech_scale,
        extrapolation_guard=1.0,
    )
    t = estimate_timing(spec, estimated_pin_columns(spec), calibration=unit)
    return {
        "clk_q": t.clk_q,
        "period": max(t.min_period, 2 * t.min_low, 2 * t.min_high),
    }


def load_anchors(path: Path | None = None) -> dict[str, Any]:
    data = json.loads(Path(path or ANCHORS_PATH).read_text())
    if data.get("format") != ANCHORS_FORMAT:
        raise ValueError(f"{path} is not a {ANCHORS_FORMAT} file")
    return data


def collect_anchor(
    name: str, argv: Sequence[str], report: Path, *, compiler: str | None = None
) -> dict[str, Any]:
    """An anchor from a ``--characterize`` report of ``asap7-rom argv``; the
    report must be of the circuit `argv` builds now."""
    from .rom_timing import load_report

    spec = anchor_spec(argv)
    measured = load_report(report, spec)
    if not measured:
        raise ValueError(f"{report} measured no corner")
    raw = json.loads(Path(report).read_text())
    load = raw["loads_ff"].index(raw["nominal_load_ff"])
    corners = {
        corner: {
            "clk_q_ps": max(m.clk_q_rise[load], m.clk_q_fall[load]),
            "min_period_ps": m.min_period,
            "min_low_ps": m.min_low,
            "min_high_ps": m.min_high,
        }
        for corner, m in sorted(measured.items())
    }
    return {
        "name": name,
        "argv": list(argv),
        "macro": spec.macro_name,
        "circuit_sha256": raw["circuit_sha256"],
        **({"compiler": compiler} if compiler else {}),
        "corners": corners,
    }


def _ceil(value: float, digits: int = 3) -> float:
    return math.ceil(value * 10**digits - 1e-9) / 10**digits


def fit_calibration(
    anchors: dict[str, Any] | Iterable[dict[str, Any]],
    *,
    guard: float = GUARD,
    extrapolation_guard: float = 1.10,
) -> TimingCalibration:
    """The envelope calibration of `anchors` (a loaded anchors file or its
    ``anchors`` list); see the module's docstring."""
    items = list(anchors["anchors"] if isinstance(anchors, dict) else anchors)
    if not items:
        raise ValueError("no anchors to fit")
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:8]
    rows = []
    for anchor in items:
        spec = anchor_spec(anchor["argv"])
        if spec.macro_name != anchor["macro"]:
            raise ValueError(
                f"anchor {anchor['name']} builds {spec.macro_name}, "
                f"not the {anchor['macro']} it measured"
            )
        measured = {c: measured_limits(v) for c, v in anchor["corners"].items()}
        rows.append((anchor, spec, measured))

    scale: dict[tuple[str, str, str], float] = {}
    for family in sorted({_family(spec) for _, spec, _ in rows}):
        base = [
            (spec, measured)
            for _, spec, measured in rows
            if _family(spec) == family and not spec.selective_precharge
        ]
        if not base:
            raise ValueError(f"no {family} anchor without selective precharge")
        raws = [(raw_limits(spec), measured) for spec, measured in base]
        for corner in CORNERS:
            for k in CALIBRATED_LIMITS:
                ratios = [
                    measured[corner][k] / raw[k]
                    for raw, measured in raws
                    if corner in measured
                ]
                if ratios:
                    scale[(family, corner, k)] = _ceil(guard * max(ratios))
        for k in CALIBRATED_LIMITS:
            typical = scale.get((family, "typical", k))
            if typical is None:
                raise ValueError(f"no {family} anchor measured the typical corner")
            for corner, ratio in UNMEASURED_CORNER_RATIO.items():
                scale.setdefault((family, corner, k), _ceil(typical * ratio))

    # The pulse's scale: the least that keeps each selective-precharge anchor
    # `guard` over its measurement.
    needs = []
    for _, spec, measured in rows:
        if not spec.selective_precharge:
            continue
        without, with_ = raw_limits(spec, 0.0), raw_limits(spec, 1.0)
        for corner, limits in measured.items():
            for k in CALIBRATED_LIMITS:
                s = scale[(_family(spec), corner, k)]
                pulse = with_[k] - without[k]
                if pulse > 0:
                    needs.append((guard * limits[k] / s - without[k]) / pulse)
    sel = _ceil(max([0.0, *needs])) if needs else 1.0

    anchored: dict[str, tuple[int, int, int, int]] = {}
    for family in sorted({_family(spec) for _, spec, _ in rows}):
        group = [spec for _, spec, _ in rows if _family(spec) == family]
        anchored[family] = (
            min(s.array.words for s in group),
            max(s.array.words for s in group),
            min(s.array.bits for s in group),
            max(s.array.bits for s in group),
        )
    return TimingCalibration(
        id=f"spice-{digest}",
        delay_scale=dict(sorted(scale.items())),
        sel_prech_scale=sel,
        anchored=anchored,
        extrapolation_guard=extrapolation_guard,
    )


def format_calibration(cal: TimingCalibration) -> str:
    """`cal` as the Python that defines ``ROM_TIMING_CALIBRATION``."""
    scales = "".join(
        f"        ({family!r}, {corner!r}, {limit!r}): {value!r},\n"
        for (family, corner, limit), value in sorted(cal.delay_scale.items())
    )
    anchored = "".join(
        f"        {family!r}: {bounds!r},\n"
        for family, bounds in sorted((cal.anchored or {}).items())
    )
    return (
        "ROM_TIMING_CALIBRATION: TimingCalibration | None = TimingCalibration(\n"
        f"    id={cal.id!r},\n"
        f"    delay_scale={{\n{scales}    }},\n"
        f"    sel_prech_scale={cal.sel_prech_scale!r},\n"
        f"    anchored={{\n{anchored}    }},\n"
        f"    extrapolation_guard={cal.extrapolation_guard!r},\n"
        ")\n"
    ).replace("'", '"')
