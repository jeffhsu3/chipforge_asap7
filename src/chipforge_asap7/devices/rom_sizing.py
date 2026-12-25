"""Routed-RC and load-based sizing for the transposed NOR-ROM's PA/PB network.

Four cell roles are independently sized: the wordline inverter, its NAND,
the predecoder NANDs and the predecoder output/address-complement inverters.
Each predecoder role uses a single cell size so cells remain interchangeable in
the existing placement.

By default (`routed_rc=True` when no explicit `wl_load_fF` overrides the
estimate and wire capacitance is non-zero), sizing minimizes the Elmore
routed-RC path delay from upstream address/EVAL drivers through the predecoder
and M4/M6 rails to the far end of the M3 wordline:

- Wire capacitance uses FasterCap 3-D BEM per-layer coefficients for the ASAP7
  BEOL stack (``M2=0.116``, ``M3=0.105``, ``M4=0.159``, ``M5=0.135``,
  ``M6=0.149`` fF/um).
- Wire resistance uses the drawn M3/M4/M5/M6 sheet/width resistances plus
  V3/V4/V5 via staircase and wordline strap-via resistances.
- Finger counts and fin heights are capped cleanly within the physical slot,
  center-lane, and row-pair height budgets so ``--auto-size`` converges on all
  macro sizes (including 16K-word dual-bank mux-8 macros) with zero or minimal
  area overhead and strictly faster BSIM-CMG 107 SPICE timing.

When ``wl_load_fF`` is explicitly supplied, wire capacitance is zeroed, or
``routed_rc=False`` is requested, sizing falls back to pure capacitance
logical-effort iteration.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..layout.grid import GATE_PITCH
from .finfet import MAX_FINS
from .inverter import InverterSpec
from .nand import NandSpec
from .rom_decoder import (
    END_CPP,
    IN_SLOT_TAP_MIN_FILLER_CPP,
    PAIR_GAP,
    RomDecoderSpec,
    _stub_span,
)
from .rom_predecoder import network
from .rom_wire import FITTED_OHM_PER_UM as OHM_PER_UM  # what its SPICE checks had
from .row import RowStack
from .sizing import LogicalEffortModel, Stage

__all__ = ["FASTERCAP_FF_PER_UM", "RomDecoderSizing", "size_rom_decoder"]


#: Far past any converging case in unconstrained capacitance mode, so it only
#: stops a runaway at its first step.
MAX_FINGERS = 1024

#: FasterCap 3-D BEM ASAP7 BEOL wire capacitance (fF/um), calibrated on 2.0 um
#: stack coupons (Phase 1A PEX).
FASTERCAP_FF_PER_UM: dict[str, float] = {
    "M2": 0.116,
    "M3": 0.105,
    "M4": 0.159,
    "M5": 0.135,
    "M6": 0.149,
}

#: Via resistances (ohm) from the ASAP7 BEOL extraction stack.
VIA_OHM: dict[str, float] = {
    "V3": 19.53,
    "V4": 17.0,
    "V5": 17.0,
}

#: Wordline strap via-stack + poly transition resistance (ohm) from KPEX.
WL_STRAP_VIA_OHM = 68.0


def _number(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def _cell_size(drive: float, inputs: int) -> tuple[tuple[int, int], int]:
    """Round UP to legal fins/fingers; NAND n:p is 2:1, inverter 1:1.

    Fins grow first, then fold into more even fingers. The minima preserve
    the NAND contact space and the driver's M2 access in the ROM slots.
    """
    minimum = 2 if inputs == 2 else 3
    _number("required drive", drive, positive=True)
    fingers = 2 * max(1, math.ceil(drive / (2 * (MAX_FINS // inputs))))
    p = max(minimum, math.ceil(drive / fingers))
    return (inputs * p, p), fingers


def _input_cap(cell: NandSpec | InverterSpec, model: LogicalEffortModel) -> float:
    return sum(cell.rows[0]) * cell.fingers * model.c_fin_fF


def _layer_wire_lengths(spec: RomDecoderSpec) -> dict[str, dict[str, float]]:
    """Per-layer routed M3 through M6 lengths per predecode/address net (um).

    Unions co-linear M3 stubs so the two postdecode B pins' shared stub is
    counted once. M4/M6 segment endpoints already include their end-caps.
    """
    per_layer: dict[str, dict[str, float]] = defaultdict(
        lambda: {"M3": 0.0, "M4": 0.0, "M5": 0.0, "M6": 0.0}
    )
    vertical: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    layers = spec.segment_layers
    for key, (_, x0, x1) in spec.segments.items():
        _, line = key
        per_layer[line][layers[key]] += (x1 - x0) / 1000.0
    for (_, line), drops in spec.m6_drops.items():
        for _, _, pad_x0, pad_x1, _, m5_y0, m5_y1 in drops:
            per_layer[line]["M4"] += (pad_x1 - pad_x0) / 1000.0
            per_layer[line]["M5"] += (m5_y1 - m5_y0) / 1000.0
    for line, x in spec.joins.items():
        ys = [spec.pin_v3_y(pair, line, x) for pair in spec.presence[line]]
        vertical[line, x].append((min(ys), max(ys)))
    for word in range(spec.wl_words):
        row = spec.row_of(word)
        for pin, line in zip(("A", "B"), spec.lines(word)):
            if spec.sequential and pin == "B" and row // 2 == 2:
                continue
            x = spec.slot_x(word) + spec.stubs(word % 2)[pin]
            vertical[line, x].append(
                _stub_span(spec.pin_y(row, pin), spec.pin_v3_y(row // 2, line, x))
            )
    if spec.sequential:
        for g in range(spec.coarse_stages):
            line = f"COARSE<{g}>"
            xc = spec.x_coarse(g)
            y_lo = min(
                spec.segments[0, line][0],
                spec.pin_y(4, "B"),
            )
            vertical[line, xc].append((y_lo, spec.coarse_drop_y))
            if spec.banks == 2:
                per_layer[line]["M5"] += (
                    spec.top_coarse_jog_y - spec.coarse_drop_y
                ) / 1000.0
                per_layer[line]["M4"] += (
                    abs(spec.coarse_q_bot_x(g) - spec.coarse_m5_xs[g])
                    + abs(xc - spec.coarse_m5_xs[g])
                ) / 1000.0
            else:
                per_layer[line]["M4"] += (
                    abs(spec.coarse_q_bot_x(g) - xc) / 1000.0
                )
    for placed in spec.predecoder:
        row = 2 * placed.pair + placed.row
        for pin, line in spec.pre_pins(placed.gate):
            x = spec.pre_x(placed.column) + spec.pre_tracks[placed.row][pin]
            vertical[line, x].append(
                _stub_span(
                    spec.pin_y(row, pin, predecode=True),
                    spec.pin_v3_y(placed.pair, line, x),
                )
            )
    for (line, _), spans in vertical.items():
        end = -math.inf
        for lo, hi in sorted(spans):
            per_layer[line]["M3"] += max(0, hi - max(lo, end)) / 1000.0
            end = max(end, hi)
    return dict(per_layer)


def _wire_lengths(spec: RomDecoderSpec) -> dict[str, float]:
    """Total routed M3 through M6 length per predecode/address net, in um."""
    return {
        line: sum(layers.values())
        for line, layers in _layer_wire_lengths(spec).items()
    }


def _net_wire_resistance(
    spec: RomDecoderSpec,
) -> tuple[dict[str, float], dict[str, float]]:
    """Worst driver-to-far-sink distributed rail R and lumped via R (ohm) per net."""
    drv_xs_by_pair: dict[tuple[int, str], list[int]] = defaultdict(list)
    for placed in spec.predecoder:
        x = spec.pre_x(placed.column) + spec.pre_tracks[placed.row]["Y"]
        drv_xs_by_pair[placed.pair, placed.gate.out].append(x)

    rail_ohm: dict[str, float] = defaultdict(float)
    via_ohm: dict[str, float] = defaultdict(float)
    layers = spec.segment_layers
    for (pair, line), (_, x0, x1) in spec.segments.items():
        layer = layers[pair, line]
        srcs = drv_xs_by_pair.get((pair, line))
        if srcs:
            x_src = sum(srcs) / len(srcs)
        elif line in spec.joins:
            x_src = float(spec.joins[line])
        else:
            x_src = float(x0)
        branch_um = max(abs(x1 - x_src), abs(x_src - x0)) / 1000.0
        r_branch = branch_um * OHM_PER_UM[layer]
        if layer == "M6":
            # M3 -> V3 -> M4 pad -> V4 -> M5 -> V5 -> M6 at both driver & sink.
            r_via = 2.0 * (VIA_OHM["V3"] + VIA_OHM["V4"] + VIA_OHM["V5"]) + 24.0
        else:
            r_via = 2.0 * VIA_OHM["V3"]
        if r_branch + r_via > rail_ohm[line] + via_ohm[line]:
            rail_ohm[line] = r_branch
            via_ohm[line] = r_via

    for line, x in spec.joins.items():
        ys = [spec.pin_v3_y(pair, line, x) for pair in spec.presence[line]]
        join_um = (max(ys) - min(ys)) / 1000.0
        rail_ohm[line] += join_um * OHM_PER_UM["M3"]
        if spec.latch and line in spec.channel_lines:
            hop_um = abs(spec.channel_source_x(line) - x) / 1000.0
            rail_ohm[line] += hop_um * OHM_PER_UM["M4"]
            via_ohm[line] += 2.0 * VIA_OHM["V3"]

    return dict(rail_ohm), dict(via_ohm)


def _loads(
    spec: RomDecoderSpec,
    model: LogicalEffortModel,
    overrides: Mapping[str, float],
    *,
    use_fastercap: bool = False,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    layer_lengths = _layer_wire_lengths(spec)
    if use_fastercap and model.wire_cap_fF_per_um > 0:
        wire = {
            line: sum(
                um * FASTERCAP_FF_PER_UM[layer] for layer, um in layers.items()
            )
            for line, layers in layer_lengths.items()
        }
        m2_cap = FASTERCAP_FF_PER_UM["M2"]
    else:
        wire = {
            line: sum(layers.values()) * model.wire_cap_fF_per_um
            for line, layers in layer_lengths.items()
        }
        m2_cap = model.wire_cap_fF_per_um
    # The private NAND->inverter M2 link is absent from the named rails.
    slots = {"post_nand": spec.word_slot}
    if spec.predecode:
        slots["pre_nand"] = spec.pre_slot
    for name, slot in slots.items():
        length = abs(slot.inverter_x + slot.inverter.input_gate_x - slot.nand_y_x)
        wire[name] = length / 1000 * m2_cap
    unknown = overrides.keys() - wire.keys()
    if unknown:
        raise ValueError(f"unknown ROM wire-load nets: {sorted(unknown)}")
    wire.update(overrides)
    load = dict(wire)
    fanout: Counter[str] = Counter()
    for word in range(spec.wl_words):
        for line in spec.lines(word):
            load[line] += _input_cap(spec.nand, model)
            fanout[line] += 1
    for placed in spec.predecoder:
        gate = placed.gate
        cell = spec.pre_slot.nand if gate.kind == "and" else spec.pre_slot.inverter
        # Keep repeated inputs: AND(x, x) presents TWO NAND input loads.
        for line in gate.ins:
            load[line] += _input_cap(cell, model)
            fanout[line] += 1
    load["post_nand"] += _input_cap(spec.inverter, model)
    if spec.predecode:
        load["pre_nand"] += _input_cap(spec.pre_slot.inverter, model)
    return load, wire, dict(fanout)


def _stage(
    name: str,
    cell: NandSpec | InverterSpec,
    inputs: int,
    load: float,
    model: LogicalEffortModel,
) -> Stage:
    return Stage(name, inputs, cell.rows[0][1] * cell.fingers, load, model)


@dataclass(frozen=True)
class RomDecoderSizing:
    """A buildable spec, its actual quantized sizes, and auditable loads.

    ``stages`` reports worst loads for the four roles. ``line_load_fF`` and
    ``fanout`` include actual placement copies and tied inputs. Predecoder
    cells share a size per role, not with the wordline cells. ``gate_delay_ps``
    excludes distributed wire resistance. ``wl_wire_delay_ps`` may carry a
    separately extracted/modelled contribution; ``routed_elmore_delay_ps``
    carries the full routed-RC Elmore path delay when sized with ``routed_rc``.
    """

    spec: RomDecoderSpec
    stages: dict[str, Stage]
    line_load_fF: dict[str, float]
    wire_load_fF: dict[str, float]
    fanout: dict[str, int]
    wl_gate_load_fF: float
    wl_load_fF: float
    supplied_wire_nets: tuple[str, ...]
    supplied_wl_load: bool
    wl_wire_delay_ps: float | None
    gate_delay_ps: float
    iterations: int
    routed_elmore_delay_ps: float | None = None

    @property
    def address_input_cap_fF(self) -> dict[str, float]:
        return {
            line: load
            for line, load in self.line_load_fF.items()
            if line.startswith(("A<", "AL<"))
        }

    @property
    def delay_ps(self) -> float:
        return self.gate_delay_ps + (self.wl_wire_delay_ps or 0.0)

    def summary(self) -> str:
        source = "supplied total" if self.supplied_wl_load else "estimated gates + wire"
        lines = [
            f"ROM sizing: WL {self.wl_load_fF:.3f} fF ({source}); {self.iterations} iterations"
        ]
        for name, stage in self.stages.items():
            lines.append(
                f"  {name:12s} n={stage.n_fins:3d} p={stage.p_fins:3d} total fins/input; "
                f"load {stage.load_fF:.3f} fF, effort {stage.effort:.2f}"
            )
        if self.routed_elmore_delay_ps is not None:
            lines.append(
                f"  gate-delay estimate {self.gate_delay_ps:.2f} ps; "
                f"routed-RC Elmore delay {self.routed_elmore_delay_ps:.2f} ps"
            )
        else:
            lines.append(
                f"  gate-delay estimate {self.gate_delay_ps:.2f} ps; "
                + (
                    "distributed wire delay not included"
                    if self.wl_wire_delay_ps is None
                    else f"supplied WL wire delay {self.wl_wire_delay_ps:.2f} ps"
                )
            )
        return "\n".join(lines)


def _wl_total_and_rc(
    spec: RomDecoderSpec,
    gate_load: float,
    model: LogicalEffortModel,
    poly_cap_fF_per_um: float,
    wl_load_fF: float | None,
    *,
    use_fastercap: bool,
) -> tuple[float, float, float]:
    """Return ``(wl_total_fF, wl_branch_ohm, wl_branch_cap_fF)``."""
    longest = max(spec.pin_y(row, "Y") for row in range(spec.interleave))
    array_h = spec.cells.height + (spec.top_cells.height if spec.banks == 2 else 0)
    m3_len = (
        spec.top_array_y + spec.top_cells.height if spec.banks == 2 else longest
    )
    m3_ff_per_um = (
        FASTERCAP_FF_PER_UM["M3"]
        if (use_fastercap and model.wire_cap_fF_per_um > 0)
        else model.wire_cap_fF_per_um
    )
    wl_total = (
        wl_load_fF
        if wl_load_fF is not None
        else (
            gate_load
            + array_h / 1000.0 * poly_cap_fF_per_um
            + m3_len / 1000.0 * m3_ff_per_um
        )
    )
    branch_um = (
        max(spec.cells.height, spec.top_cells.height) / 1000.0
        if spec.banks == 2
        else spec.cells.height / 1000.0
    )
    wl_branch_ohm = branch_um * OHM_PER_UM["M3"] + WL_STRAP_VIA_OHM
    wl_branch_cap = wl_total / spec.banks
    return wl_total, wl_branch_ohm, wl_branch_cap


def _build_sizing_report(
    current: RomDecoderSpec,
    model: LogicalEffortModel,
    overrides: Mapping[str, float],
    gate_load: float,
    poly_cap_fF_per_um: float,
    wl_load_fF: float | None,
    wl_wire_delay_ps: float | None,
    iterations: int,
    *,
    use_fastercap: bool,
    routed_elmore_delay_ps: float | None = None,
) -> RomDecoderSizing:
    load, wire, fanout = _loads(current, model, overrides, use_fastercap=use_fastercap)
    wl_total, _, _ = _wl_total_and_rc(
        current,
        gate_load,
        model,
        poly_cap_fF_per_um,
        wl_load_fF,
        use_fastercap=use_fastercap,
    )
    outputs = {p.gate.out for p in current.predecoder}
    pre_drv_load = max((load[line] for line in outputs), default=0.0)
    stages = {
        "driver": _stage("driver", current.inverter, 1, wl_total, model),
        "post_nand": _stage("post_nand", current.nand, 2, load["post_nand"], model),
    }
    arrival: dict[str, float] = {}
    if current.predecode:
        stages["pre_nand"] = _stage(
            "pre_nand", current.pre_slot.nand, 2, load["pre_nand"], model
        )
        stages["pre_driver"] = _stage(
            "pre_driver", current.pre_slot.inverter, 1, pre_drv_load, model
        )
        gates = network(
            current.wl_address_bits,
            current.pa_bits,
            current.row_bits,
            current.enable_line,
            address=current.address_line,
            pb_count=current.pb_count,
            address_offset=current.wl_bit_offset,
        )

        def time(line: str) -> float:
            if line not in arrival:
                gate = gates.get(line)
                if gate is None:
                    arrival[line] = 0.0
                else:
                    delay = _stage(
                        line, current.pre_slot.inverter, 1, load[line], model
                    ).delay_ps
                    if gate.kind == "and":
                        delay += stages["pre_nand"].delay_ps
                    arrival[line] = max(time(i) for i in gate.ins) + delay
            return arrival[line]

        for word in range(current.wl_words):
            for line in current.lines(word):
                time(line)
    delay = (
        max(arrival.values(), default=0.0)
        + stages["post_nand"].delay_ps
        + stages["driver"].delay_ps
    )
    return RomDecoderSizing(
        current,
        stages,
        load,
        wire,
        fanout,
        gate_load,
        wl_total,
        tuple(sorted(overrides)),
        wl_load_fF is not None,
        wl_wire_delay_ps,
        delay,
        iterations,
        routed_elmore_delay_ps=routed_elmore_delay_ps,
    )


def _max_free_fins(spec: RomDecoderSpec, base_pair_h: int) -> int:
    """Largest symmetric fin count (f, f) fitting inside `base_pair_h` at 0 nm cost."""
    vt = spec.array.bitcell.vt
    best = 3
    for f in range(3, MAX_FINS + 1):
        row_h = RowStack(((f, f),), vt=vt).height
        if 2 * row_h + PAIR_GAP <= base_pair_h:
            best = f
        else:
            break
    return best


def _nand_fin_candidates(max_fins: int) -> list[tuple[int, int]]:
    """Legal post/pre NAND (n_fins, p_fins) shapes staying within `max_fins`."""
    cands: list[tuple[int, int]] = [(3, 3)]
    for p in range(2, max_fins // 2 + 1):
        pair = (2 * p, p)
        if pair not in cands:
            cands.append(pair)
    if max_fins >= 5:
        # Include (max_fins, (max_fins + 1) // 2) for odd max_fins like (5, 3).
        odd_pair = (max_fins, (max_fins + 1) // 2)
        if odd_pair not in cands and odd_pair[1] >= 2:
            cands.append(odd_pair)
    return sorted(set(cands))


def _size_routed_rc(
    spec: RomDecoderSpec,
    model: LogicalEffortModel,
    overrides: Mapping[str, float],
    gate_load: float,
    poly_cap_fF_per_um: float,
    wl_wire_delay_ps: float | None,
    tune_done_delay: bool,
) -> RomDecoderSizing:
    """Elmore routed-RC-aware sizing bounded by slot, lane, and pair-height budgets."""
    base = replace(
        spec,
        driver_fins=(3, 3),
        nand_fins=(3, 3),
        predecoder_driver_fins=(3, 3),
        predecoder_nand_fins=(3, 3),
        driver_fingers=2,
        nand_fingers=2,
        # A sequential macro's FE gates keep their shape-scaled auto fingers.
        predecoder_driver_fingers=None if spec.sequential else 2,
        predecoder_nand_fingers=2,
    )
    # Pin the selected split during trial sizing so pa_bits is not re-searched.
    base_pa = base.pa_bits
    base_pinned = replace(base, split=base_pa)
    base_pair_h = base_pinned.pair_height
    base_width = base_pinned.rows_span[1] - base_pinned.rows_span[0]
    base_right_x = base_pinned.right_x if base_pinned.lane else None

    # 1. Slot finger budget (hard physical + N-well tap constraint).
    slot_cpp = base_pinned.slot_width // GATE_PITCH
    req_filler = (
        IN_SLOT_TAP_MIN_FILLER_CPP if base_pinned._needs_in_slot_taps() else END_CPP
    )
    driver_f_choices = [
        f for f in (2, 4, 6, 8) if slot_cpp - 4 - (f + 1) >= req_filler
    ] or [2]

    # 2. Row-height fin budget: use all free pair_height slack (0 nm area cost!).
    free_fins = _max_free_fins(base_pinned, base_pair_h)
    # On small macros with compact pairs (free_fins == 3), allow modest growth
    # up to 4 fins if Elmore delay benefits; on tall-pair macros (free_fins >= 4)
    # stay strictly within free_fins for 0% area penalty.
    max_fins = max(free_fins, 4) if free_fins < 4 else free_fins

    # 3. Predecoder finger budget: keep pre_nand at 2f (protects fixed-drive
    # address latches & EVAL), allow pre_driver 4f/6f whenever it fits inside
    # the existing lane width without widening the macro.
    pre_drv_f_choices = [base_pinned.predecoder_driver_fingers]
    if base_pinned.predecode:
        for pf in (4, 6):
            try:
                trial = replace(base_pinned, predecoder_driver_fingers=pf)
            except ValueError:
                continue
            if base_pinned.lane and base_pinned.sense:
                if trial.right_x <= (base_right_x or 0):
                    pre_drv_f_choices.append(pf)
            else:
                trial_w = trial.rows_span[1] - trial.rows_span[0]
                if pf <= 4 and trial_w <= base_width * 1.04:
                    pre_drv_f_choices.append(pf)

    # Effective 1-fin unit inverter resistance (kOhm * fF == ps, so ohm -> kOhm = /1000).
    c_fin = model.c_fin_fF
    r1_kohm = model.tau_ps / (2.0 * c_fin)  # ~21.10 kOhm for ASAP7 TT RVT
    tau_p_inv = model.tau_ps * model.p(1)
    tau_p_nand = model.tau_ps * model.p(2)

    # Upstream drive strengths (total equal-drive fins) on primary decoder inputs.
    if base.control:
        eval_drive = float(base.control_fingers * base.latch_row.n_fins)
        addr_drive = float(base.latch_row.n_fins)
    elif base.latch:
        eval_drive = float(base.latch_row.n_fins)
        addr_drive = float(base.latch_row.n_fins)
    else:
        eval_drive = 12.0
        addr_drive = 12.0

    # Predecoder graph topology (independent of sizing).
    gates = (
        network(
            base.wl_address_bits,
            base.pa_bits,
            base.row_bits,
            base.enable_line,
            address=base.address_line,
            pb_count=base.pb_count,
            address_offset=base.wl_bit_offset,
        )
        if base.predecode
        else {}
    )
    # Count post-decode fanouts per PA/PB line and predecoder fanouts per line.
    wl_fanout: Counter[str] = Counter()
    for word in range(base.wl_words):
        for line in base.lines(word):
            wl_fanout[line] += 1
    pre_and_fanout: Counter[str] = Counter()
    pre_inv_fanout: Counter[str] = Counter()
    pre_copies: Counter[str] = Counter()
    for placed in base.predecoder:
        gate = placed.gate
        pre_copies[gate.out] += 1
        target = pre_and_fanout if gate.kind == "and" else pre_inv_fanout
        for line in gate.ins:
            target[line] += 1
    wl_lines = {line for word in range(base.wl_words) for line in base.lines(word)}
    nand_cands = _nand_fin_candidates(max_fins)
    inv_cands = [(f, f) for f in range(3, max_fins + 1)]

    # Evaluate exact Elmore delay across all legal (driver_f, pre_drv_f) layouts.
    best_cost = math.inf
    best_cfg: tuple[
        tuple[int, int],
        int,
        tuple[int, int],
        tuple[int, int],
        int,
        tuple[int, int],
        float,
    ] | None = None
    eval_count = 0

    for df in driver_f_choices:
        for pf in pre_drv_f_choices:
            try:
                geom = replace(base_pinned, driver_fingers=df, predecoder_driver_fingers=pf)
            except ValueError:
                continue
            _, wire_cap, _ = _loads(geom, model, overrides, use_fastercap=True)
            rail_ohm, via_ohm = _net_wire_resistance(geom)
            wl_total, wl_branch_ohm, wl_branch_cap = _wl_total_and_rc(
                geom, gate_load, model, poly_cap_fF_per_um, None, use_fastercap=True
            )
            wl_wire_elmore = (
                (WL_STRAP_VIA_OHM + 0.5 * (wl_branch_ohm - WL_STRAP_VIA_OHM))
                / 1000.0
                * wl_branch_cap
            )
            c_m2_post = wire_cap["post_nand"]
            c_m2_pre = wire_cap.get("pre_nand", 0.0)

            for nand_fins in nand_cands:
                # 1. Optimal WL driver fins given (nand_fins, df).
                n_drive = float(min(nand_fins[0] / 2.0, nand_fins[1]) * 2)
                c_in_post_nand = (nand_fins[0] + nand_fins[1]) * 2 * c_fin
                r_post_nand = r1_kohm / n_drive

                best_post = math.inf
                best_drv_fins = inv_cands[0]
                for drv_fins in inv_cands:
                    c_in_drv = (drv_fins[0] + drv_fins[1]) * df * c_fin
                    d_drive = float(drv_fins[1] * df)
                    t_pn = tau_p_nand + r_post_nand * (c_m2_post + c_in_drv)
                    t_wl = (
                        tau_p_inv
                        + (r1_kohm / d_drive) * wl_total
                        + wl_wire_elmore
                    )
                    # Tiny fin penalty avoids wasteful tie-ups for < 0.05 ps gain.
                    cost_post = t_pn + t_wl + 0.05 * drv_fins[1] * df
                    if cost_post < best_post:
                        best_post = cost_post
                        best_drv_fins = drv_fins
                # Pure delay of best post-decode pair (without tie-breaker).
                c_in_best_drv = (best_drv_fins[0] + best_drv_fins[1]) * df * c_fin
                t_post_pure = (
                    tau_p_nand
                    + r_post_nand * (c_m2_post + c_in_best_drv)
                    + tau_p_inv
                    + (r1_kohm / float(best_drv_fins[1] * df)) * wl_total
                    + wl_wire_elmore
                )

                # 2. Optimal predecoder (pre_nand_fins, pre_drv_fins) given nand_fins.
                if not geom.predecode:
                    eval_count += 1
                    total_elmore = t_post_pure
                    height_pen = (
                        0.0
                        if max(best_drv_fins[1], nand_fins[0]) <= free_fins
                        else 2.0 * (max(best_drv_fins[1], nand_fins[0]) - free_fins)
                    )
                    cost = total_elmore + 0.05 * (
                        best_drv_fins[1] * df + sum(nand_fins)
                    ) + height_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_cfg = (
                            best_drv_fins,
                            df,
                            nand_fins,
                            (3, 3),
                            # The spec's own: 2, or a sequential macro's
                            # FE drivers, scaled to its wordlines.
                            pf,
                            (3, 3),
                            total_elmore,
                        )
                    continue

                for pre_nand_fins in nand_cands:
                    pn_drive = float(min(pre_nand_fins[0] / 2.0, pre_nand_fins[1]) * 2)
                    r_pre_nand = r1_kohm / pn_drive
                    c_in_pre_nand = (pre_nand_fins[0] + pre_nand_fins[1]) * 2 * c_fin

                    for pre_drv_fins in inv_cands:
                        eval_count += 1
                        pd_drive = float(pre_drv_fins[1] * pf)
                        c_in_pre_drv = (pre_drv_fins[0] + pre_drv_fins[1]) * pf * c_fin
                        t_pre_nand = tau_p_nand + r_pre_nand * (c_m2_pre + c_in_pre_drv)

                        arrival: dict[str, float] = {}

                        def arrive(
                            line: str,
                            _arr: dict[str, float] = arrival,
                            _c_post: float = c_in_post_nand,
                            _c_prn: float = c_in_pre_nand,
                            _c_pd: float = c_in_pre_drv,
                            _pd_d: float = pd_drive,
                            _t_prn: float = t_pre_nand,
                            _wire_cap: dict[str, float] = wire_cap,
                            _rail_ohm: dict[str, float] = rail_ohm,
                            _via_ohm: dict[str, float] = via_ohm,
                        ) -> float:
                            if line in _arr:
                                return _arr[line]
                            c_w = _wire_cap.get(line, 0.0)
                            c_sink = (
                                wl_fanout[line] * _c_post
                                + pre_and_fanout[line] * _c_prn
                                + pre_inv_fanout[line] * _c_pd
                            )
                            r_rail_k = _rail_ohm.get(line, 0.0) / 1000.0
                            r_via_k = _via_ohm.get(line, 0.0) / 1000.0
                            gate = gates.get(line)
                            if gate is None:
                                src_d = eval_drive if line == "EVAL" else addr_drive
                                r_src = r1_kohm / src_d
                                t = (
                                    r_src * (c_w + c_sink)
                                    + r_via_k * c_sink
                                    + 0.5 * r_rail_k * (c_w + c_sink)
                                )
                                _arr[line] = t
                                return t
                            t_in = max(arrive(inp) for inp in gate.ins)
                            if gate.kind == "and":
                                t_in += _t_prn
                            # Conservative: single copy drives the net.
                            r_drv = r1_kohm / _pd_d
                            t_net = (
                                tau_p_inv
                                + r_drv * (c_w + c_sink)
                                + r_via_k * c_sink
                                + 0.5 * r_rail_k * (c_w + c_sink)
                            )
                            _arr[line] = t_in + t_net
                            return _arr[line]

                        t_pre = max(arrive(line) for line in wl_lines)
                        total_elmore = t_pre + t_post_pure
                        max_used_fin = max(
                            best_drv_fins[1],
                            nand_fins[0],
                            pre_drv_fins[1],
                            pre_nand_fins[0],
                        )
                        height_pen = (
                            0.0
                            if max_used_fin <= free_fins
                            else 2.0 * (max_used_fin - free_fins)
                        )
                        # Mild fin/area tie-breaker (keeps designs lean).
                        fin_pen = 0.05 * (
                            best_drv_fins[1] * df
                            + sum(nand_fins)
                            + 0.25 * (pre_drv_fins[1] * pf + sum(pre_nand_fins))
                        )
                        cost = total_elmore + fin_pen + height_pen
                        if cost < best_cost:
                            best_cost = cost
                            best_cfg = (
                                best_drv_fins,
                                df,
                                nand_fins,
                                pre_drv_fins,
                                pf,
                                pre_nand_fins,
                                total_elmore,
                            )

    assert best_cfg is not None
    drv_fins, df, nand_fins, pre_drv_fins, pf, pre_nand_fins, elmore_ps = best_cfg
    updates: dict[str, object] = {
        "driver_fins": drv_fins,
        "driver_fingers": df,
        "nand_fins": nand_fins,
        "nand_fingers": 2,
        "predecoder_driver_fins": pre_drv_fins,
        "predecoder_driver_fingers": pf,
        "predecoder_nand_fins": pre_nand_fins,
        "predecoder_nand_fingers": 2,
    }
    if tune_done_delay and spec.flow_through:
        updates["done_delay"] = None
    current = replace(spec, **updates)
    return _build_sizing_report(
        current,
        model,
        overrides,
        gate_load,
        poly_cap_fF_per_um,
        None,
        wl_wire_delay_ps,
        max(1, eval_count),
        use_fastercap=True,
        routed_elmore_delay_ps=elmore_ps,
    )


def _size_capacitance_only(
    spec: RomDecoderSpec,
    model: LogicalEffortModel,
    overrides: Mapping[str, float],
    gate_load: float,
    poly_cap_fF_per_um: float,
    wl_load_fF: float | None,
    wl_wire_delay_ps: float | None,
    stage_effort: float,
) -> RomDecoderSizing:
    """Legacy uniform capacitance-only logical-effort fixed-point iteration."""
    current = replace(
        spec,
        driver_fins=(3, 3),
        nand_fins=(4, 2),
        predecoder_driver_fins=(3, 3),
        predecoder_nand_fins=(4, 2),
        driver_fingers=2,
        nand_fingers=2,
        predecoder_driver_fingers=None if spec.sequential else 2,
        predecoder_nand_fingers=2,
    )
    roles = (
        ("driver", 1),
        ("nand", 2),
        ("predecoder_driver", 1),
        ("predecoder_nand", 2),
    )
    for iteration in range(1, 65):
        load, _, _ = _loads(current, model, overrides, use_fastercap=False)
        wl_total, _, _ = _wl_total_and_rc(
            current,
            gate_load,
            model,
            poly_cap_fF_per_um,
            wl_load_fF,
            use_fastercap=False,
        )
        outputs = {p.gate.out for p in current.predecoder}
        loads = (
            wl_total,
            load["post_nand"],
            max((load[line] for line in outputs), default=0.0),
            load.get("pre_nand", 0.0),
        )
        changed = {}
        for (role, inputs), out_load in zip(roles, loads):
            if role.startswith("predecoder") and not current.predecode:
                continue
            old_fins = getattr(current, f"{role}_fins")
            old_fingers = getattr(current, f"{role}_fingers")
            required = (
                model.g(inputs)
                * out_load
                / (stage_effort * (inputs + 1) * model.c_fin_fF)
            )
            fins, fingers = _cell_size(max(required, old_fins[1] * old_fingers), inputs)
            if fingers > MAX_FINGERS:
                raise ValueError(
                    f"ROM sizing diverges: the {role.replace('_', ' ')} needs "
                    f"{fingers} fingers (limit {MAX_FINGERS}) at iteration "
                    f"{iteration}; reduce the interleave or fanout, or bank the ROM"
                )
            changed[f"{role}_fins"] = fins
            changed[f"{role}_fingers"] = fingers
        if all(getattr(current, name) == value for name, value in changed.items()):
            break
        current = replace(current, **changed)
    else:
        raise ValueError(
            "ROM sizing did not converge in 64 iterations; reduce fanout or bank the ROM"
        )
    return _build_sizing_report(
        current,
        model,
        overrides,
        gate_load,
        poly_cap_fF_per_um,
        wl_load_fF,
        wl_wire_delay_ps,
        iteration,
        use_fastercap=False,
    )


def size_rom_decoder(
    spec: RomDecoderSpec,
    *,
    wl_load_fF: float | None = None,
    wire_load_fF: Mapping[str, float] | None = None,
    wl_wire_delay_ps: float | None = None,
    stage_effort: float = 4.0,
    model: LogicalEffortModel | None = None,
    poly_cap_fF_per_um: float = 0.2,
    routed_rc: bool | None = None,
    tune_done_delay: bool | None = None,
) -> RomDecoderSizing:
    """Size this ROM's four roles, preserving its address split and interleave.

    Args:
        spec: array and placement to size. Explicit role sizes are replaced;
            ``rows`` remains the minimum physical row stack.
        wl_load_fF: supplied worst wordline TOTAL capacitance, including
            transistor gates, e.g. from extracted parasitics plus device caps.
        wire_load_fF: supplied WIRE-only capacitance by named predecode/address
            net. Partial overrides are allowed; missing nets are estimated.
            ``post_nand``/``pre_nand`` override the private NAND-output wires.
        wl_wire_delay_ps: optional separately measured/modelled WL wire delay.
        stage_effort: maximum target logical effort for capacitance-only mode.
        model: technology calibration, default ASAP7 TT/RVT at 0.7 V. Supply
            a calibrated model explicitly for another VT or corner.
        poly_cap_fF_per_um: estimated poly wire capacitance, excluding gates.
        routed_rc: use Elmore routed-RC-aware sizing with FasterCap per-layer
            C/um and drawn M4/M6 rail + via R capped within physical slot/lane
            budgets. Defaults to True when ``wl_load_fF is None`` and wire
            capacitance is non-zero, else False.
        tune_done_delay: when True, also select automatic read-timer sizing.
            Routed-RC sizing defaults to this for addressed flow-through
            macros. Sequential macros retain their geometry sizing or override.
    """
    if model is None and spec.array.bitcell.vt != "rvt":
        raise ValueError("non-RVT ROM sizing needs an explicit calibrated model")
    model_supplied = model is not None
    model = model or LogicalEffortModel()
    _number("stage_effort", stage_effort, positive=True)
    if stage_effort <= 1:
        raise ValueError("stage_effort must exceed 1")
    for name in ("tau_ps", "gate_cap_aF_per_fin"):
        _number(name, getattr(model, name), positive=True)
    for name in ("p_inv", "wire_cap_fF_per_um"):
        _number(name, getattr(model, name))
    _number("poly_cap_fF_per_um", poly_cap_fF_per_um)
    if wl_load_fF is not None:
        _number("wl_load_fF", wl_load_fF, positive=True)
    if wl_wire_delay_ps is not None:
        _number("wl_wire_delay_ps", wl_wire_delay_ps)
    overrides = dict(wire_load_fF or {})
    for name, value in overrides.items():
        _number(f"wire_load_fF[{name!r}]", value)

    total_bits = spec.cells.bits + (spec.top_cells.bits if spec.banks == 2 else 0)
    gate_load = total_bits * spec.cells.bitcell.fins * model.c_fin_fF

    use_routed_rc = (
        routed_rc
        if routed_rc is not None
        else (wl_load_fF is None and (not model_supplied or model.wire_cap_fF_per_um > 0))
    )
    if use_routed_rc and wl_load_fF is not None:
        use_routed_rc = False

    if use_routed_rc:
        if tune_done_delay is None:
            tune_done_delay = spec.flow_through and not spec.sequential
        return _size_routed_rc(
            spec,
            model,
            overrides,
            gate_load,
            poly_cap_fF_per_um,
            wl_wire_delay_ps,
            tune_done_delay,
        )
    return _size_capacitance_only(
        spec,
        model,
        overrides,
        gate_load,
        poly_cap_fF_per_um,
        wl_load_fF,
        wl_wire_delay_ps,
        stage_effort,
    )
