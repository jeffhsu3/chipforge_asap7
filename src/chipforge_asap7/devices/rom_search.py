"""Geometry search for the transposed NOR-ROM, with an optional sizing model.

The shared optimizer knows only states and costs. This adapter keeps PA gates
in their wordline pair, fills both rows of every predecoder column, and scores
the actual ASAP7 M3/M4 routing plan. No GDS library or electrical simulator is
needed to search. Search feasibility does not imply DRC or timing signoff.
"""

from __future__ import annotations

import math
import random
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

from ..brom.views import normalize_corner
from ..layout.grid import FIN_PITCH, GATE_PITCH
from ..optimization import bounded_search, pareto_front
from .finfet import DEVICE_GATE_CUT_HEIGHT
from .rom_control import RomControlSpec, auto_shift_delay
from .rom_decoder import (
    _HALF_M4,
    _HALF_M6,
    COARSE_CLOCK_NETS,
    END_CPP,
    M5_PITCH,
    SEGMENT_END,
    SEGMENT_GRID,
    TRACK_PITCH,
    RomDecoderSpec,
)
from .rom_predecoder import Placement, network
from .rom_sequential_sizing import isolated_layout, size_candidate, size_sample_window
from .rom_sizing import RomDecoderSizing, _wire_lengths, size_rom_decoder
from .rom_views import (
    LibertyTiming,
    estimate_timing,
    estimated_pin_columns,
    liberty_timing,
)

__all__ = [
    "MAX_TARGET_WORDLINES",
    "PERIPHERY_UPGRADES",
    "RomCandidate",
    "RomMetrics",
    "RomPackingResult",
    "RomRejectedShape",
    "RomShapeSearch",
    "RomTargetError",
    "RomTargetPlan",
    "max_words_for_target",
    "optimize_rom_packing",
    "plan_rom_target",
    "rom_metrics",
    "rom_timing",
    "search_rom_shapes",
]

# One ordered list per pair. Parallel fill copies are materialized separately.
PlacementState = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class RomMetrics:
    """Full NOR-ROM macro envelope and estimated M3/M4 predecode wire length.

    The envelope covers the array (including its bottom PSELECT frame), center
    sense lane, address-latch / controller gap, decoder rows, M4/M6 routing
    overhangs, and minimum M5 pin-column width when ``edge_pins`` is enabled.
    Wire length follows the sizing model, including merged shared stubs.
    """

    width_nm: int
    height_nm: int
    wire_length_um: float
    bits: int = 0

    @property
    def area_um2(self) -> float:
        return self.width_nm * self.height_nm / 1e6

    @property
    def density_mb_per_mm2(self) -> float:
        return self.bits / self.area_um2 if self.area_um2 > 0 else 0.0

    @property
    def cost(self) -> tuple[float, float]:
        return self.area_um2, self.wire_length_um


def _macro_dimensions(spec: RomDecoderSpec) -> tuple[int, int]:
    """Width and height of the routed macro envelope in nm."""
    x_lo, x_hi = spec.rows_span
    x_lo = min(x_lo, 0)
    x_hi = max(x_hi, spec.half_xs[-1] + spec.half.width)
    y_lo = -FIN_PITCH
    y_hi = (
        spec.top_array_y + spec.top_cells.height + FIN_PITCH
        if spec.banks == 2
        else spec.y0 + spec.height
    )

    layers = spec.segment_layers
    for key, (y, sx0, sx1) in spec.segments.items():
        half_w = _HALF_M6 if layers[key] == "M6" else _HALF_M4
        x_lo = min(x_lo, sx0)
        x_hi = max(x_hi, sx1)
        y_hi = max(y_hi, y + half_w)

    if spec.sense:
        lane = spec.sense_lane
        y_hi = max(y_hi, lane.height)
        vdd_xs = [*spec.strap_xs["VDD"], lane.strap_xs["VDD"]]
        if spec.banks == 2:
            top_lane = spec.top_sense_lane
            y_hi = max(y_hi, top_lane.y_origin + top_lane.height)
            vdd_xs.append(top_lane.strap_xs["VDD"])
        vx0 = min(vdd_xs) - SEGMENT_END
        vx1 = max(vdd_xs) + SEGMENT_END
        vx0 -= vx0 % SEGMENT_GRID
        vx1 += -vx1 % SEGMENT_GRID
        x_lo = min(x_lo, vx0)
        x_hi = max(x_hi, vx1)

    if spec.latch or spec.sequential:
        lx0, lx1 = spec.latch_ends
        x_lo = min(x_lo, lx0)
        x_hi = max(x_hi, lx1)
    if spec.sequential:
        x_lo = min(x_lo, spec.coarse_x0, spec.fine_x)
        x_hi = max(
            x_hi,
            spec.coarse_x0 + spec.coarse_row.width,
            spec.fine_x + spec.fine_row.width,
            (spec.ysel_x + spec.ysel_row.width) if spec.ysel_row is not None else 0,
        )
        # The uppermost coarse-row gate cut straddles the top rail.
        y_hi = max(
            y_hi, spec.coarse_y + spec.coarse_row.height + DEVICE_GATE_CUT_HEIGHT // 2
        )
    if spec.control:
        x_hi = max(x_hi, spec.control_x + spec.control_row.width)

    if spec.edge_pins and spec.bitline_isolation:
        # On the isolated mux-one master the rightmost VSS escape
        # extends 6 nm beyond the decoder after M4 track rounding.
        from .rom_pins import M5_WIDTH, _pad, _tracks

        tracks = _tracks(x_lo + M5_WIDTH, x_hi - M5_WIDTH)
        for x in spec.strap_xs["VSS"]:
            lo, hi = _pad(x, min(tracks, key=lambda cx: abs(cx - x)))
            x_lo, x_hi = min(x_lo, lo), max(x_hi, hi)
    width_nm = x_hi - x_lo
    if spec.edge_pins:
        n_pins = (
            len(spec.interface_points)
            + len(spec.vss_strap_points)
            + len(spec.vdd_strap_xs)
        )
        width_nm = max(width_nm, n_pins * M5_PITCH)

    return width_nm, y_hi - y_lo


def rom_metrics(spec: RomDecoderSpec) -> RomMetrics:
    width_nm, height_nm = _macro_dimensions(spec)
    bits = spec.array.words * spec.array.bits
    return RomMetrics(width_nm, height_nm, sum(_wire_lengths(spec).values()), bits)


# Automatic controller offsets, keyed by the spec's field values and its
# side-by-side controller. Specs rebuilt by replace() without a geometry
# change, such as the CLI's timer pass, reuse the search.
_CONTROL_INSETS: OrderedDict[tuple[Any, ...], int | None] = OrderedDict()
_CONTROL_INSETS_KEPT = 64


def _choose_control_inset(spec: RomDecoderSpec) -> int | None:
    """Find a smaller sequential layout that fits within the ordinary spine."""
    ordinary = replace(spec, control_inset_cpp=0)
    key = (*(getattr(spec, f.name) for f in fields(spec)), ordinary.control_row)
    if key in _CONTROL_INSETS:
        _CONTROL_INSETS.move_to_end(key)
        return _CONTROL_INSETS[key]
    best = _search_control_inset(spec, ordinary)
    _CONTROL_INSETS[key] = best
    if len(_CONTROL_INSETS) > _CONTROL_INSETS_KEPT:
        _CONTROL_INSETS.popitem(last=False)
    return best


def _search_control_inset(spec: RomDecoderSpec, ordinary: RomDecoderSpec) -> int | None:
    width, height = _macro_dimensions(ordinary)
    best_area = width * height
    best = None
    pitch = GATE_PITCH
    end = END_CPP * pitch
    origin = ordinary.half.width
    # Preserve the ordinary riser corridor to the left. On the right reserve
    # the four end cells of the window plus the decoder tap and its filler.
    risers = (
        *ordinary.joins.values(),
        *(ordinary.coarse_clk_x(net) for net in COARSE_CLOCK_NETS),
    )
    first = (max(risers) + TRACK_PITCH + 2 * end - origin) // pitch + 1
    last = (ordinary.side_span(1)[0] - 6 * end - ordinary.control_row.width - origin) // pitch

    # inset_cpp is being resolved for the first time. No cached property of
    # spec can yet depend on its value. Share the fixed controller and lane
    # plans, then give each trial its own gap, decoder and bridge routing.
    template = copy(spec)
    object.__setattr__(template, "control_row", ordinary.control_row)
    object.__setattr__(template, "_min_lane", ordinary._min_lane)
    if ordinary.banks == 2:
        object.__setattr__(template, "_top_min_lane", ordinary._top_min_lane)
    for cpp in range(max(1, first), last + 1):
        trial = copy(template)
        object.__setattr__(trial, "control_inset_cpp", cpp)
        try:
            w, h = _macro_dimensions(trial)
            if w > width or h > height or w * h >= best_area:
                continue
            trial._check_inset_window()
            trial._check_decoder_taps()
            if trial.banks == 2:
                _ = trial.coarse_m5_xs  # Each coarse output needs a clear upper-bank crossing.
        except ValueError:
            continue
        best_area, best = w * h, cpp
    return best


def _select_sequential_control(
    spec: RomDecoderSpec, folds: Sequence[Sequence[RomControlSpec]]
) -> RomControlSpec:
    """Pick the smaller routed macro if it meets the original fold's clock period."""
    layouts: list[tuple[int, RomDecoderSpec]] = []
    last_error: ValueError | None = None
    for variants in folds:
        for control in variants:
            # control_row is being resolved on spec. Each trial pins that cached
            # property before computing its own channel, row ends and clock wires.
            trial = copy(spec)
            object.__setattr__(trial, "control_row", control)
            try:
                width, height = _macro_dimensions(trial)
            except ValueError as exc:
                last_error = exc
                continue
            # First (narrowest) controller of this row count that routes in the macro.
            layouts.append((width * height, trial))
            break
    if not layouts:
        assert last_error is not None
        raise last_error
    baseline = layouts[0][1]
    _, compact = min(layouts, key=lambda layout: layout[0])
    if compact is baseline:
        return baseline.control_row

    def read_period(layout: RomDecoderSpec) -> float:
        try:
            timing = rom_timing(layout, "typical")
        except ValueError:
            # Some drawable macros exceed the mux-1 precharge RC limit.
            return math.inf
        # A paced macro's clock limit leaves out min_period, its read interval.
        return max(timing.min_period, timing.edge_period)

    compact_period = read_period(compact)
    if math.isfinite(compact_period) and compact_period <= read_period(baseline):
        return compact.control_row
    return baseline.control_row


# Address-decoded folds, keyed by the spec's field values. Specs rebuilt by
# replace() without a geometry change, such as the CLI's timer pass, reuse them.
_ADDRESSED_FOLDS: OrderedDict[tuple[Any, ...], tuple[int, int, bool]] = OrderedDict()
_ADDRESSED_FOLDS_KEPT = 64


def _choose_addressed_fold(spec: RomDecoderSpec) -> tuple[int, int, bool]:
    """``(latch rows, controller rows, stacked DONE)`` for an address-decoded
    macro whose `latch_rows` is ``None`` (`RomDecoderSpec.latch_fold`).

    Every legal pair is laid out: one or two latch rows (two needs two
    latches) and each controller fold that builds beside them, or the given
    `control_rows`. A fold takes its narrowest controller that routes, with
    the ``DONE`` timer a stacked chain where that narrows it and
    `stacked_delay` allows. The smallest routed macro is kept if its typical
    read is no slower than the default's, which is the first pair: one latch
    row and the first controller fold that builds. Ties keep the default.
    This is the sequential fold's rule (`_select_sequential_control`). Each
    pair is judged on the macro with its edge pins, the one that ships, so a
    twin without them (built to check the core or to plan its pins) has the
    same fold.
    """
    key = tuple(
        True if f.name == "edge_pins" else getattr(spec, f.name) for f in fields(spec)
    )
    if key in _ADDRESSED_FOLDS:
        _ADDRESSED_FOLDS.move_to_end(key)
        return _ADDRESSED_FOLDS[key]
    latch_choices = (1, 2) if spec.address_bits >= 2 else (1,)
    layouts: list[tuple[int, tuple[int, int, bool], RomDecoderSpec]] = []
    last_error: ValueError | None = None
    for latch_rows in latch_choices:
        rows = (
            (spec.control_rows,)
            if spec.control_rows is not None
            else spec._plain_control_row_choices(latch_rows)
        )
        for ctrl_rows in rows:
            if ctrl_rows < latch_rows:
                continue
            variants: list[tuple[int, bool, RomDecoderSpec]] = []
            for stacked in spec._done_stack_choices:
                try:
                    trial = replace(
                        spec,
                        latch_rows=latch_rows,
                        control_rows=ctrl_rows,
                        stacked_delay=stacked,
                        edge_pins=True,
                    )
                    variants.append((trial.control_row.columns, stacked, trial))
                except ValueError as exc:
                    last_error = exc
            # The narrowest controller of this fold that routes in the macro;
            # an equal width keeps the inverters.
            for _, stacked, trial in sorted(variants, key=lambda v: (v[0], v[1])):
                try:
                    width, height = _macro_dimensions(trial)
                except ValueError as exc:
                    last_error = exc
                    continue
                layouts.append(
                    (width * height, (latch_rows, ctrl_rows, trial.control_row.stacked_done), trial)
                )
                break
    if not layouts:
        assert last_error is not None
        raise last_error
    _, fold, baseline = layouts[0]
    _, compact_fold, compact = min(layouts, key=lambda layout: layout[0])
    if compact is not baseline:

        def read_period(layout: RomDecoderSpec) -> float:
            try:
                timing = rom_timing(layout, "typical")
            except ValueError:
                return math.inf
            return max(timing.min_period, timing.edge_period)

        compact_period = read_period(compact)
        if math.isfinite(compact_period) and compact_period <= read_period(baseline):
            fold = compact_fold
    _ADDRESSED_FOLDS[key] = fold
    if len(_ADDRESSED_FOLDS) > _ADDRESSED_FOLDS_KEPT:
        _ADDRESSED_FOLDS.popitem(last=False)
    return fold


@dataclass(frozen=True)
class RomCandidate:
    spec: RomDecoderSpec
    metrics: RomMetrics
    sizing: RomDecoderSizing | None = None
    packing_evaluations: int = 0
    timing: LibertyTiming | None = None

    def report(self) -> dict[str, Any]:
        out = {
            "cell": self.spec.cell_name,
            "parameters": asdict(self.spec),
            "envelope": {
                **asdict(self.metrics),
                "area_um2": self.metrics.area_um2,
                "density_mb_per_mm2": self.metrics.density_mb_per_mm2,
            },
            "packing_evaluations": self.packing_evaluations,
            "gate_delay_estimate_ps": self.sizing.gate_delay_ps
            if self.sizing
            else None,
            "wordline_load_fF": self.sizing.wl_load_fF if self.sizing else None,
        }
        if self.timing is not None:
            out["timing"] = {"corner": self.timing.corner, **self.timing.report()}
        return out


def _evaluate(spec: RomDecoderSpec, sizing: Mapping[str, Any] | None) -> RomCandidate:
    # Re-size every placement: moving gates changes wire loads and fill copies.
    sized = size_rom_decoder(spec, **sizing) if sizing is not None else None
    spec = sized.spec if sized else spec
    return RomCandidate(spec, rom_metrics(spec), sized)


@dataclass(frozen=True)
class RomPackingResult:
    initial: RomCandidate
    selected: RomCandidate
    evaluations: int

    @property
    def spec(self) -> RomDecoderSpec:
        return self.selected.spec


def optimize_rom_packing(
    spec: RomDecoderSpec,
    *,
    evaluations: int = 64,
    seed: int = 0,
    sizing: Mapping[str, Any] | None = None,
) -> RomPackingResult:
    """Search gate order and pair assignment using routed area, then wire length.

    PA gates stay in their required pair. Other gates may move between pairs;
    odd counts get a parallel copy as in the original placer. The existing
    placement is the incumbent, so a search cannot worsen its geometry cost.
    ``sizing=None`` preserves explicit cell sizes; a mapping (including ``{}``)
    supplies keyword arguments to ``size_rom_decoder`` for every trial.
    """
    if (
        isinstance(evaluations, bool)
        or not isinstance(evaluations, int)
        or evaluations < 1
    ):
        raise ValueError("evaluations must be a positive integer")
    baseline = _evaluate(spec, sizing)
    if not spec.predecode:
        return RomPackingResult(baseline, baseline, 1)
    gates = network(
        spec.wl_address_bits,
        spec.pa_bits,
        spec.row_bits,
        spec.enable_line,
        address=spec.address_line,
        pb_count=spec.pb_count,
        address_offset=spec.wl_bit_offset,
    )
    fanout = Counter(line for gate in gates.values() for line in set(gate.ins))
    groups: list[list[str]] = [[] for _ in range(spec.pairs)]
    seen = set()
    for p in sorted(spec.predecoder, key=lambda p: (p.pair, p.column, p.row)):
        if p.gate.out not in seen:
            groups[p.pair].append(p.gate.out)
            seen.add(p.gate.out)
    initial = tuple(tuple(group) for group in groups)
    candidates: dict[PlacementState, RomCandidate] = {initial: baseline}

    def materialize(state: PlacementState) -> tuple[Placement, ...]:
        placements = []
        for pair, group in enumerate(state):
            names = list(group)
            if len(names) % 2:
                names.append(max(names, key=lambda name: fanout[name]))
            placements.extend(
                Placement(gates[name], pair, i % 2, i // 2)
                for i, name in enumerate(names)
            )
        return tuple(placements)

    def mutate(state: PlacementState, rng: random.Random) -> PlacementState:
        groups = [list(group) for group in state]
        movable = [
            (p, i)
            for p, group in enumerate(groups)
            for i, name in enumerate(group)
            if not name.startswith("PA<")
        ]
        reorder = [p for p, group in enumerate(groups) if len(group) > 1]
        if reorder and (not movable or rng.random() < 0.6):
            group = groups[rng.choice(reorder)]
            a, b = rng.sample(range(len(group)), 2)
            if rng.random() < 0.5:
                group[a], group[b] = group[b], group[a]
            else:
                group.insert(b, group.pop(a))
        elif movable:
            p, i = rng.choice(movable)
            name = groups[p].pop(i)
            destination = rng.randrange(len(groups))
            groups[destination].insert(
                rng.randrange(len(groups[destination]) + 1), name
            )
        return tuple(tuple(group) for group in groups)

    def score(state: PlacementState) -> tuple[float, float] | None:
        if state not in candidates:
            try:
                trial = replace(spec, predecoder_placement=materialize(state))
                candidates[state] = _evaluate(trial, sizing)
            except ValueError:
                return None
        return candidates[state].metrics.cost

    result = bounded_search(initial, mutate, score, evaluations=evaluations, seed=seed)
    selected = replace(candidates[result.state], packing_evaluations=result.evaluations)
    return RomPackingResult(baseline, selected, result.evaluations)


@dataclass(frozen=True)
class RomRejectedShape:
    interleave: int
    split: int | None
    strap_every: int
    reason: str
    fins: int | None = None
    mux: int | None = None
    banks: int | None = None


@dataclass(frozen=True)
class RomShapeSearch:
    candidates: tuple[RomCandidate, ...]
    rejected: tuple[RomRejectedShape, ...]
    seed: int
    packing_budget: int

    @property
    def best(self) -> RomCandidate:
        if not self.candidates:
            reasons = "; ".join(dict.fromkeys(r.reason for r in self.rejected))
            raise ValueError(f"no feasible ROM shapes: {reasons}")
        return min(self.candidates, key=lambda c: c.metrics.cost)

    @property
    def pareto(self) -> list[RomCandidate]:
        def cost(c: RomCandidate) -> tuple[float, ...]:
            return (
                (*c.metrics.cost, c.sizing.gate_delay_ps)
                if c.sizing
                else c.metrics.cost
            )

        return pareto_front(self.candidates, cost)

    def report(self) -> dict[str, Any]:
        return {
            "format": "chipforge_asap7.rom_shape_search.v1",
            "objective": "minimize full macro envelope area (maximize density), then predecode wire length",
            "limits": [
                "Envelope models drawn macro bounds without building GDS; edge_pins checks minimum pin-column width.",
                "Gate-delay estimates exclude distributed wire resistance.",
                "Candidates require gdscheck and extracted electrical validation.",
            ],
            "seed": self.seed,
            "packing_budget_per_shape": self.packing_budget,
            "selected": self.best.spec.cell_name if self.candidates else None,
            "pareto": [c.spec.cell_name for c in self.pareto],
            "candidates": [c.report() for c in self.candidates],
            "rejected": [asdict(r) for r in self.rejected],
        }


def search_rom_shapes(
    spec: RomDecoderSpec,
    *,
    interleaves: Sequence[int] | None = None,
    splits: Sequence[int] | None = None,
    strap_intervals: Sequence[int] | None = None,
    fins: Sequence[int] | None = None,
    muxes: Sequence[int] | None = None,
    banks: Sequence[int] | None = None,
    packing_evaluations: int = 64,
    seed: int = 0,
    sizing: Mapping[str, Any] | None = None,
) -> RomShapeSearch:
    """Enumerate split/interleave/strap/fin/mux/bank choices at fixed word count and width.

    Defaults retain the caller's strap interval, bitcell fins, column mux, and
    bank count, and try its interleave plus 8 and 16. An explicit ``spec.split``
    restricts the split unless ``splits`` is supplied. Every candidate is
    packed; a budget of 1 keeps its existing greedy placement. Invalid physical
    combinations are reported, not clipped.
    """
    if (
        isinstance(packing_evaluations, bool)
        or not isinstance(packing_evaluations, int)
        or packing_evaluations < 1
    ):
        raise ValueError("packing_evaluations must be a positive integer")
    interleaves = tuple(
        dict.fromkeys(
            interleaves if interleaves is not None else (spec.interleave, 8, 16)
        )
    )
    straps = tuple(
        dict.fromkeys(
            strap_intervals
            if strap_intervals is not None
            else (spec.array.strap_every,)
        )
    )
    fin_choices = tuple(
        dict.fromkeys(fins if fins is not None else (spec.cells.bitcell.fins,))
    )
    mux_choices = tuple(
        dict.fromkeys(muxes if muxes is not None else (spec.mux,))
    )
    bank_choices = tuple(
        dict.fromkeys(banks if banks is not None else (spec.banks,))
    )
    if splits is not None:
        splits = tuple(dict.fromkeys(splits))
    for name, values in (
        ("interleaves", interleaves),
        ("strap_intervals", straps),
        ("splits", splits),
        ("fins", fin_choices),
        ("muxes", mux_choices),
        ("banks", bank_choices),
    ):
        if values is not None and (
            not values
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values
            )
        ):
            raise ValueError(f"{name} must contain positive integers")
    scaled = _shape_scaled(spec)
    candidates, rejected = [], []
    for fin in fin_choices:
        for bank in bank_choices:
            for mux in mux_choices:
                for interleave in interleaves:
                    for strap in straps:
                        try:
                            bitcell = replace(spec.array.bitcell, fins=fin)
                            array = replace(
                                spec.array, bitcell=bitcell, strap_every=strap
                            )
                            shape = replace(
                                spec,
                                interleave=interleave,
                                split=None,
                                predecoder_placement=None,
                                array=array,
                                mux=mux,
                                banks=bank,
                                **scaled,
                            )
                        except ValueError as exc:
                            rejected.append(
                                RomRejectedShape(
                                    interleave,
                                    None,
                                    strap,
                                    str(exc),
                                    fins=fin,
                                    mux=mux,
                                    banks=bank,
                                )
                            )
                            continue
                        if splits is not None:
                            choices: Sequence[int] = splits
                        elif spec.split is not None:
                            choices = (spec.split,)
                        else:
                            all_splits = range(shape.row_bits, shape._max_pa_bits + 1)
                            base = min(
                                all_splits, key=lambda a: (shape._pair_rails(a), a)
                            )
                            choices = [
                                a for a in all_splits if base - 2 <= a <= base + 1
                            ]
                        for split in choices:
                            try:
                                trial = replace(shape, split=split)
                                if (interleave, split, strap, fin, mux, bank) == (
                                    spec.interleave,
                                    spec.pa_bits,
                                    spec.array.strap_every,
                                    spec.array.bitcell.fins,
                                    spec.mux,
                                    spec.banks,
                                ):
                                    trial = replace(
                                        trial,
                                        predecoder_placement=spec.predecoder_placement,
                                    )
                                result = optimize_rom_packing(
                                    trial,
                                    evaluations=packing_evaluations,
                                    seed=seed,
                                    sizing=sizing,
                                )
                                candidates.append(result.selected)
                            except ValueError as exc:
                                rejected.append(
                                    RomRejectedShape(
                                        interleave,
                                        split,
                                        strap,
                                        str(exc),
                                        fins=fin,
                                        mux=mux,
                                        banks=bank,
                                    )
                                )
    return RomShapeSearch(
        tuple(candidates), tuple(rejected), seed, packing_evaluations
    )


# ── Meeting a clock period ────────────────────────────────────────────────────
#: Peripheral threshold flavour and sense skew, slowest and smallest-leakage
#: first: what `plan_rom_target` may raise without changing the macro's area.
PERIPHERY_UPGRADES: tuple[tuple[str, bool], ...] = (
    ("rvt", False),
    ("rvt", True),
    ("lvt", False),
    ("lvt", True),
    ("slvt", False),
    ("slvt", True),
)
_MUXES = (1, 2, 4, 8)
_BANKS = (1, 2)
#: `plan_rom_target` skips shapes with more wordlines than this unless told
#: otherwise: past 2048 a shape is both larger and slower than a muxed one
#: (4096x148 SS: m1 4483 ps / 5633 um2 vs m4 2345 ps / 3778 um2), and planning
#: one takes minutes (16384x72 m1: 560 s).
MAX_TARGET_WORDLINES = 2048


def rom_timing(spec: RomDecoderSpec, corner: str = "slow") -> LibertyTiming:
    """`spec`'s estimated Liberty clock limits at `corner`, without drawing it.

    The same numbers `rom_macro_views` ships for an unmeasured corner, with
    the pin columns estimated rather than drawn (within about 1 ps). A
    sequential layout without edge pins has no M5 pin-column load.
    """
    corner = normalize_corner(corner)
    columns = estimated_pin_columns(spec) if spec.edge_pins else None
    return liberty_timing(spec, corner, estimate_timing(spec, columns))


class RomTargetError(ValueError):
    """No shape `plan_rom_target` may choose meets the target; `plan` says why
    and holds the fastest one it found."""

    def __init__(self, message: str, plan: RomTargetPlan) -> None:
        super().__init__(message)
        self.plan = plan


@dataclass(frozen=True)
class RomTargetPlan:
    """What `plan_rom_target` tried, and the macro it chose (``best``)."""

    target_period_ps: float
    corner: str
    max_clk_q_ps: float | None
    best: RomCandidate | None
    candidates: tuple[RomCandidate, ...]
    rejected: tuple[RomRejectedShape, ...]
    fastest: RomCandidate | None
    notes: tuple[str, ...] = ()
    #: Clock edges between reads (S): more than one only for a paced macro.
    read_interval_cycles: int = 1
    #: Optional carry-aware spacing (S_carry >= S) after each 1/K coarse carry.
    carry_spacing_cycles: int | None = None

    @property
    def met(self) -> bool:
        return self.best is not None

    def meets(self, timing: LibertyTiming) -> bool:
        return _meets(
            timing,
            self.target_period_ps,
            self.max_clk_q_ps,
            self.read_interval_cycles,
            self.carry_spacing_cycles,
        )

    def report(self) -> dict[str, Any]:
        best = self.best
        return {
            "format": "chipforge_asap7.rom_target_plan.v1",
            "objective": "smallest macro envelope whose shipped Liberty meets the "
            "target period at the target corner; then the least peripheral VT "
            "upgrade",
            "rule": (
                "max(2*min_pulse_width_low, 2*min_pulse_width_high, "
                "read_interval / read_interval_cycles) <= target_period_ps"
                if self.read_interval_cycles > 1
                else "required_period = max(min_period, 2*min_pulse_width_low, "
                "2*min_pulse_width_high) <= target_period_ps"
            )
            + ("; clk_q <= max_clk_q_ps" if self.max_clk_q_ps is not None else ""),
            "target_period_ps": self.target_period_ps,
            "corner": self.corner,
            "max_clk_q_ps": self.max_clk_q_ps,
            **(
                {"read_interval_cycles": self.read_interval_cycles}
                if self.read_interval_cycles > 1
                else {}
            ),
            "met": self.met,
            "selected": best.spec.cell_name if best else None,
            "geometry": target_geometry(best.spec) if best else None,
            "fastest": self.fastest.report() if self.fastest else None,
            "notes": list(self.notes),
            "candidates": [c.report() for c in self.candidates],
            "rejected": [asdict(r) for r in self.rejected],
        }


def sequential_options(spec: RomDecoderSpec) -> dict[str, Any]:
    """Resolved controls shared by the planner, backend and CLI replay."""
    if not spec.sequential:
        return {}
    options: dict[str, Any] = {}
    if spec.control_inset_cpp is not None:
        options["control_inset_cpp"] = spec.inset_cpp or 0
    if spec.seq_drive_fingers is not None:
        options["seq_drive_fingers"] = spec.seq_drive_fingers
    if spec.far_replica:
        options.update(far_replica=True, ready_delay=spec.ready_delay)
    # Pulse width and replica delay are independent. Preserve an explicitly
    # selected pulse width even when the original replica is used.
    if spec.far_replica or type(spec.done_delay) is int:
        options["done_delay"] = int(spec.done_delay)
    for key in ("taper_sample", "hold_eval", "compact_latch", "bitline_isolation"):
        if getattr(spec, key):
            options[key] = True
    return options


def target_geometry(spec: RomDecoderSpec) -> dict[str, Any]:
    """The knobs `plan_rom_target` chooses, by their ``asap7-rom`` flag name."""
    out: dict[str, Any] = {
        "mux": spec.mux,
        "banks": spec.banks,
        "array.bitcell.fins": spec.array.bitcell.fins,
        "periph-vt": spec.effective_periph_vt,
        "skew-sense": spec.skew_sense,
        **{k.replace("_", "-"): v for k, v in sequential_options(spec).items()},
        "selective-precharge": spec.selective_precharge,
    }
    if spec.array.bitcell.vt != "rvt":
        out["array.bitcell.vt"] = spec.array.bitcell.vt
    if spec.precharge_fingers is not None:
        out["precharge-fingers"] = spec.precharge_fingers
    if spec.latch_rows is not None:
        out["latch-rows"] = spec.latch_rows
    if spec.control_rows is not None:
        out["control-rows"] = spec.control_rows
    return out


def _label(spec: RomDecoderSpec) -> str:
    return (
        f"m{spec.mux} b{spec.banks} f{spec.array.bitcell.fins} "
        f"{spec.effective_periph_vt}{'+skew' if spec.skew_sense else ''}"
        f"{' sp' if spec.selective_precharge else ''}"
    )


def _meets(
    t: LibertyTiming,
    period: float,
    max_clk_q: float | None,
    every: int = 1,
    carry_every: int | None = None,
) -> bool:
    return t.period_for(every, carry_spacing_cycles=carry_every) <= period and (
        max_clk_q is None or t.clk_q <= max_clk_q
    )


def _shape_scaled(spec: RomDecoderSpec) -> dict[str, Any]:
    """Replacements for the fields that scale with a shape: each one at this
    spec's auto value goes back to ``None`` so a new shape re-derives it, and a
    value set away from auto is kept as given."""
    auto_sd = spec.sequential and spec.shift_delay == auto_shift_delay(spec)
    return {
        "driver_fingers": (
            None if spec.driver_fingers == spec._default_driver_fingers() else spec.driver_fingers
        ),
        "predecoder_driver_fingers": (
            None
            if spec.predecoder_driver_fingers == spec._default_predecoder_driver_fingers()
            else spec.predecoder_driver_fingers
        ),
        "shift_delay": None if auto_sd else spec.shift_delay,
    }


def _isolate_streaming_bank(
    spec: RomDecoderSpec, carry_period: int | None, choices: dict[str, tuple[int, ...]]
) -> RomDecoderSpec:
    """Choose the physical isolation recipe before screening the clock.

    Explicitly different mux schedules and custom layout experiments are
    separate banks. Never retry the same recipe without guards on a miss.
    Raw spec construction and replay of existing packages bypass sizing.
    """
    layout = isolated_layout(spec)
    if spec.bitline_isolation or layout is None:
        return spec
    muxed = layout.mux == 2
    if (
        carry_period not in (None, spec.interleave * layout.mux)
        or layout.mux not in choices["muxes"]
        or 2 not in choices["banks"]
        or 1 not in choices["fins"]
        or spec.m5_mesh
        or spec.control_inset_cpp not in (None, "auto", 54)
        or spec.control_rows not in (None, 3)
        or spec.precharge_fingers not in ((None, 1) if muxed else (None,))
        or (spec.far_replica and spec.ready_delay != layout.ready)
        or (type(spec.done_delay) is int and spec.done_delay != layout.done)
        or spec.array.wordline_m3 != 18
        or spec.sample_m3 != 18
    ):
        return spec
    return replace(
        spec,
        banks=2,
        mux=layout.mux,
        control_inset_cpp=54,
        control_rows=3,
        precharge_fingers=1 if muxed else None,
        skew_sense=True,
        far_replica=True,
        ready_delay=layout.ready,
        done_delay=layout.done,
        taper_sample=True,
        hold_eval=muxed,
        compact_latch=muxed,
        bitline_isolation=True,
        **_shape_scaled(spec),
    )


def _trial(
    spec: RomDecoderSpec,
    fins: int,
    banks: int,
    mux: int,
    sp: bool,
    vt: str,
    skew: bool,
) -> RomDecoderSpec:
    """`spec` at one shape and periphery, built (and checked) once: a spec's
    checks plan its lane, which is most of an evaluation at 4096 words."""
    bitcell = replace(spec.array.bitcell, fins=fins)
    trial = replace(
        spec,
        array=replace(spec.array, bitcell=bitcell),
        mux=mux,
        banks=banks,
        selective_precharge=sp,
        prech_delay=spec.prech_delay if sp and sp == spec.selective_precharge else None,
        split=None,
        predecoder_placement=None,
        periph_vt=None if vt == spec.array.bitcell.vt else vt,
        skew_sense=skew,
        **_shape_scaled(spec),
    )
    return size_sample_window(trial)


def _evaluate_trial(
    spec: RomDecoderSpec, shape: tuple[int, int, int, bool, str, bool], corner: str
) -> RomCandidate | str:
    """A candidate, or why the shape is illegal; module-level for a process pool.

    Some shapes pass the spec's own checks and only fail when their lanes are
    planned (a dual bank's top lane, for one), so planning counts as checking.
    Selective precharge applies where the shape allows it (``mux > 1`` and a
    short enough half bitline); a shape that cannot take it is tried without.
    """
    f, b, m, sp, vt, skew = shape
    first: str | None = None
    for precharge in (sp, False) if sp else (False,):
        try:
            trial = _trial(spec, f, b, m, precharge, vt, skew)
            return RomCandidate(
                trial, rom_metrics(trial), timing=rom_timing(trial, corner)
            )
        except ValueError as exc:
            first = first or str(exc)
    assert first is not None
    return first


def plan_rom_target(
    spec: RomDecoderSpec,
    target_period_ps: float,
    *,
    corner: str = "slow",
    max_clk_q_ps: float | None = None,
    muxes: Sequence[int] | None = None,
    banks: Sequence[int] | None = None,
    fins: Sequence[int] | None = None,
    selective_precharge: bool | None = None,
    max_wordlines: int | None = MAX_TARGET_WORDLINES,
    packing_evaluations: int = 0,
    seed: int = 0,
    jobs: int = 1,
    read_interval_cycles: int = 1,
    carry_spacing_cycles: int | None = None,
    carry_period: int | None = None,
) -> RomTargetPlan:
    """The smallest macro like `spec` whose Liberty meets `target_period_ps`.

    Only knobs that leave the macro's pins and read contract alone change:
    column mux and banks (default: every legal value), bitcell fins (default:
    `spec`'s), the periphery's threshold flavour and sense skew
    (`PERIPHERY_UPGRADES`, from `spec`'s own upward), and, only if nothing
    meets the target with it, selective precharge off (`selective_precharge`,
    default `spec`'s, is the setting to start from; it applies to each shape
    that allows it).  The read mode, chip
    enable, M5 mesh, interleave, strap interval and depth stay.  Shapes with
    more than `max_wordlines` wordlines (``words // mux``) are skipped
    unbuilt; ``None`` tries them all.

    A macro meets the target when its shipped `LibertyTiming` at `corner`
    has ``required_period <= target_period_ps`` (and ``clk_q <=
    max_clk_q_ps`` if given).  A ``ce_paced`` macro read every
    `read_interval_cycles` (S) edges needs only its pulse widths to fit the
    period and its read interval to fit S periods
    (`LibertyTiming.period_for`).  Each shape is screened by its fastest
    periphery, `jobs` at a time; then shapes go smallest envelope first, each
    trying upgrades in order until one meets the target.  Ties go to fewer
    fins, then lower mux, then fewer banks.  ``packing_evaluations > 0`` packs
    the chosen shape's predecoders (`optimize_rom_packing`) and checks it
    again.  Raises `RomTargetError` when nothing meets the target.
    """
    if not (math.isfinite(target_period_ps) and target_period_ps > 0):
        raise ValueError("target_period_ps must be a positive number of ps")
    if max_clk_q_ps is not None and not (
        math.isfinite(max_clk_q_ps) and max_clk_q_ps > 0
    ):
        raise ValueError("max_clk_q_ps must be a positive number of ps")
    if not (spec.flow_through or spec.register):
        raise ValueError("a clock target needs flow_through or register")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    every = read_interval_cycles
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError("read_interval_cycles must be a positive integer")
    if every > 1 and not spec.ce_paced:
        raise ValueError(
            "read_interval_cycles > 1 needs a paced macro (ce_paced): a plain "
            "one reads on every enabled edge"
        )
    carry_every = carry_spacing_cycles
    if carry_every is not None:
        if (
            isinstance(carry_every, bool)
            or not isinstance(carry_every, int)
            or carry_every < every
        ):
            raise ValueError(
                f"carry_spacing_cycles must be an integer >= read_interval_cycles "
                f"({every}), got {carry_every!r}"
            )
        if not (spec.ce_paced and spec.sequential):
            raise ValueError(
                "carry_spacing_cycles requires a paced sequential macro "
                "(ce_paced=True, sequential=True)"
            )
    if carry_period is not None and (
        isinstance(carry_period, bool)
        or not isinstance(carry_period, int)
        or carry_period < 1
    ):
        raise ValueError(f"carry_period must be a positive integer, got {carry_period!r}")
    corner = normalize_corner(corner)
    spec = replace(spec, edge_pins=True)
    choices = {
        "muxes": tuple(dict.fromkeys(muxes if muxes is not None else _MUXES)),
        "banks": tuple(dict.fromkeys(banks if banks is not None else _BANKS)),
        "fins": tuple(
            dict.fromkeys(fins if fins is not None else (spec.array.bitcell.fins,))
        ),
    }
    for name, values in choices.items():
        if not values or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values
        ):
            raise ValueError(f"{name} must contain positive integers")
    spec = _isolate_streaming_bank(spec, carry_period, choices)
    vt = spec.effective_periph_vt
    upgrades = PERIPHERY_UPGRADES[
        PERIPHERY_UPGRADES.index(("rvt" if vt == "sram" else vt, spec.skew_sense)) :
    ]
    candidates: list[RomCandidate] = []
    rejected: list[RomRejectedShape] = []
    notes: list[str] = []

    if spec.bitline_isolation:
        # Only screen the implemented geometry. The default search starts
        # with SLVT, which is not a valid periphery for the isolation cell.
        upgrades = ((vt, spec.skew_sense),)
        for key, value in (("banks", spec.banks), ("muxes", spec.mux), ("fins", 1)):
            if value not in choices[key]:
                raise ValueError(
                    f"Selected bitline isolation requires {key} to include {value}"
                )
            choices[key] = (value,)
        notes.append(
            "SRAMVT bitline isolation uses estimated timing pending qualification"
        )

    def reject(f: int, b: int, m: int, reason: str) -> None:
        rejected.append(
            RomRejectedShape(
                spec.interleave, None, spec.array.strap_every, reason,
                fins=f, mux=m, banks=b,
            )
        )  # fmt: skip

    def search(sp: bool) -> RomCandidate | None:
        shapes = []
        for f in choices["fins"]:
            for b in choices["banks"]:
                for m in choices["muxes"]:
                    if (
                        carry_period is not None
                        and spec.interleave * m != carry_period
                    ):
                        reject(
                            f,
                            b,
                            m,
                            f"carry period {spec.interleave * m} != {carry_period}",
                        )
                        continue
                    lines = spec.array.words // m
                    if max_wordlines is not None and lines > max_wordlines:
                        reject(f, b, m, f"{lines} wordlines, over {max_wordlines}")
                    else:
                        shapes.append((f, b, m))
        trials = [(f, b, m, sp, *upgrades[-1]) for f, b, m in shapes]
        if jobs > 1 and len(trials) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(min(jobs, len(trials))) as pool:
                results = list(
                    pool.map(
                        _evaluate_trial,
                        [spec] * len(trials),
                        trials,
                        [corner] * len(trials),
                    )
                )
        else:
            results = [_evaluate_trial(spec, t, corner) for t in trials]
        screened: list[RomCandidate] = []
        for (f, b, m), result in zip(shapes, results, strict=True):
            if isinstance(result, str):
                reject(f, b, m, result)
                continue
            candidates.append(result)
            assert result.timing is not None
            if _meets(result.timing, target_period_ps, max_clk_q_ps, every, carry_every):
                screened.append(result)
            else:
                req_ps = result.timing.period_for(
                    every, carry_spacing_cycles=carry_every
                )
                reject(
                    f, b, m,
                    f"fastest periphery needs {req_ps:.0f} ps"
                    f" (clk_q {result.timing.clk_q:.0f} ps) at {corner}",
                )  # fmt: skip
        screened.sort(
            key=lambda c: (
                c.metrics.area_um2,
                c.spec.array.bitcell.fins,
                c.spec.mux,
                c.spec.banks,
            )
        )
        for fastest in screened:
            f, b, m = fastest.spec.array.bitcell.fins, fastest.spec.banks, fastest.spec.mux
            for vt, skew in upgrades[:-1]:
                result = _evaluate_trial(spec, (f, b, m, sp, vt, skew), corner)
                if isinstance(result, str):
                    continue
                candidates.append(result)
                assert result.timing is not None
                if _meets(
                    result.timing, target_period_ps, max_clk_q_ps, every, carry_every
                ):
                    return result
            return fastest
        return None

    sp = spec.selective_precharge if selective_precharge is None else selective_precharge
    if spec.bitline_isolation and sp:
        # Both fixed layouts are outside the selective precharge envelope.
        sp = False
        notes.append("bitline isolation uses global precharge")
    best = search(sp)
    if best is None and sp:
        best = search(False)
        if best is not None:
            notes.append(
                "selective precharge turned off: no shape met the target with it "
                "(read energy and leakage rise)"
            )
    if best is not None and spec.sequential and spec.control_inset_cpp:
        # Recheck the exact inset layout before promoting stronger drivers.
        sized = size_candidate(best.spec)
        if sized is not best.spec:
            timing = rom_timing(sized, corner)
            candidate = RomCandidate(sized, rom_metrics(sized), timing=timing)
            candidates.append(candidate)
            if _meets(timing, target_period_ps, max_clk_q_ps, every, carry_every):
                best = candidate
            else:
                # Never fall back to an unguarded replica on a missed target.
                notes.append("the guarded sequential ROM missed the timing target")
                best = None
    if best is not None and packing_evaluations > 0 and not spec.bitline_isolation:
        packed = optimize_rom_packing(
            best.spec, evaluations=packing_evaluations, seed=seed
        ).selected
        timing = rom_timing(packed.spec, corner)
        if _meets(timing, target_period_ps, max_clk_q_ps, every, carry_every):
            best = replace(packed, timing=timing)
        else:
            notes.append(
                "packing slowed the chosen shape past the target; kept it unpacked"
            )
    fastest = min(
        candidates,
        key=lambda c: (
            c.timing.period_for(every, carry_spacing_cycles=carry_every),  # type: ignore[union-attr]
            c.metrics.area_um2,
        ),
        default=None,
    )
    plan = RomTargetPlan(
        float(target_period_ps),
        corner,
        max_clk_q_ps,
        best,
        tuple(candidates),
        tuple(rejected),
        fastest,
        tuple(notes),
        every,
        carry_every,
    )
    if best is None:
        if fastest is None:
            reasons = "; ".join(dict.fromkeys(r.reason for r in rejected))
            raise RomTargetError(
                f"no legal shape for {spec.array.words} words: {reasons}", plan
            )
        assert fastest.timing is not None
        req_ps = fastest.timing.period_for(every, carry_spacing_cycles=carry_every)
        raise RomTargetError(
            f"no {spec.array.words}x{spec.array.bits} shape meets "
            f"{target_period_ps:g} ps at {corner}: the fastest, "
            f"{_label(fastest.spec)}, needs {req_ps:.0f} ps"
            + (
                f" with clk_q {fastest.timing.clk_q:.0f} ps"
                if max_clk_q_ps is not None
                else ""
            ),
            plan,
        )
    return plan


def max_words_for_target(
    spec: RomDecoderSpec,
    target_period_ps: float,
    *,
    corner: str = "slow",
    max_clk_q_ps: float | None = None,
    min_words: int = 16,
    **choices: Any,
) -> int:
    """The most words, halving from `spec`'s, at which a macro like `spec`
    meets the target by `plan_rom_target`; 0 if not even `min_words` does."""
    words = spec.array.words
    while words >= min_words:
        try:
            plan_rom_target(
                replace(spec, array=replace(spec.array, words=words)),
                target_period_ps,
                corner=corner,
                max_clk_q_ps=max_clk_q_ps,
                **choices,
            )
            return words
        except RomTargetError:
            words //= 2
    return 0
