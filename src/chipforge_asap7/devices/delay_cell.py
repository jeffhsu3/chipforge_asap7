"""Stacked delay cells: the ROM controller's inverter timers, fused and stacked.

A stage of height ``h`` is ``h`` series pFETs over ``h`` series nFETs on one
gate net, an inverter ``h`` times as resistive with ``h`` times the input
capacitance.  One stage driving another takes ``h * (ALPHA * h' + BETA)``
plain inverter delays, ``h'`` the next stage's height: a fit to BSIM-CMG 107
chains (4 fins, RVT, no wire) that does not undershoot TT, SS or FF, where
chains of 2, 3 and 4 high stages measure 3.4, 7.2 and 12.5 inverters a
stage.  A stage takes ``h + 1``
columns, and two stages share a supply column, so a 3-high stage does the
work of seven inverters in four columns where the inverters took fourteen.

A chain is one controller gate (`chipforge_asap7.devices.rom_control`, kind
``"dly"``) from its input ``A`` to its output ``Y``.  Its internal nets never
reach the controller's M2 tracks or M3 columns: each stage's drains rise on
one M1 column, jog along the seam, and land a V0 on the LIG strap over the
next stage's gates.  A LIG strap may run across an output column and over
the dummy gates of a diffusion break, which is what lets a stage whose
output sits on its left take its input from the left as well.

Two CP-SAT solves make a chain:

* `compose` (OR-tools) picks the stage heights, which stages face left and
  so share a supply column with the next, for the least width that meets a
  delay in inverters with the right polarity;
* `route` wires every internal net with CPCell's `BandRouter`
  (``cpcell.core.band_router``) on candidate LIG, V0 and M1 shapes, against
  the ASAP7 spacings, the rails and the controller's own input and output
  contacts.  A placement that cannot be routed is cut from `compose`'s
  model and the next best solved.

The solved chains are checked in (``delay_cells.json``), so building a
macro needs neither OR-tools nor CPCell.  ``python -m
chipforge_asap7.devices.delay_cell`` solves them again; it needs the
``cpcell`` extra.

All units are nanometres, in a chain's own frame: column ``i`` at
``x = 54 * i``, its row's lower rail at ``y = 0``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..layout.grid import GATE_PITCH
from .rowcell import CAP, HALF, HALF_GATE, HALF_LIG, LIG_PAST_GATE

__all__ = [
    "ALPHA",
    "BETA",
    "MAX_STACK",
    "OUT_STACK",
    "ADDRESSED_FRAME",
    "ADDRESSED_TARGETS",
    "FRAMES",
    "SITES",
    "DelayChain",
    "MissingDelayChain",
    "DelayFrame",
    "DelaySite",
    "chain",
    "checked_in_chain",
    "compose",
    "plain_units",
    "route",
    "stage_units",
]

#: Delay of a stage of height ``h`` driving one of height ``h'``, in plain
#: inverters: ``h * (ALPHA * h' + BETA)``.  Fitted to BSIM-CMG 107 chains of
#: 1-4 high stages at TT, SS and FF and rounded down: every corner is at
#: least this slow.
ALPHA = 0.69
BETA = 0.30
#: The tallest stack: four series fins in a 0.7 V supply already make a
#: 43 ps rising edge at SS.
MAX_STACK = 4
#: The last stage drives a controller gate; at most two high keeps that edge
#: as sharp as a plain inverter's two stages would.
OUT_STACK = 2
#: The most stages a chain may have.
MAX_STAGES = 12
#: Scale of `compose`'s integer delays.
SCALE = 1000

HALF_LIG_X = HALF_GATE + LIG_PAST_GATE  # 11: a LIG strap's end past its gate's centre
DATA = Path(__file__).with_name("delay_cells.json")


@dataclass(frozen=True)
class DelayFrame:
    """Where a controller row puts what a chain must route around.

    ``lo_via``/``hi_via`` are the via rows of the lower and upper band,
    ``seam`` the gate-contact row, ``height`` the upper rail, and
    ``bar_lo``/``bar_hi`` how far the M1 bar of a gate contact on the seam
    may reach toward any M2 level.  All are above the row's lower rail.
    """

    lo_via: int = 90
    seam: int = 270
    hi_via: int = 450
    height: int = 540
    bar_lo: int = 127
    bar_hi: int = 407

    def key(self) -> str:
        return ",".join(
            str(v)
            for v in (
                self.lo_via,
                self.seam,
                self.hi_via,
                self.height,
                self.bar_lo,
                self.bar_hi,
            )
        )


#: The address-decoded controller's rows, which share the address latches'
#: 243 nm bands (`RomControlSpec.delay_frame`). `DelayFrame()` is the
#: sequential controller's, on 270 nm bands.
ADDRESSED_FRAME = DelayFrame(lo_via=63, seam=243, hi_via=396, height=486, bar_lo=100, bar_hi=344)
#: The solver's frames by name (``--frame``).
FRAMES: dict[str, DelayFrame] = {"sequential": DelayFrame(), "addressed": ADDRESSED_FRAME}


class MissingDelayChain(LookupError):
    """No chain is checked in for a delay, and it cannot be solved here.

    Not a `ValueError`, so a caller trying layouts until one fits does not
    take it for a layout that does not fit.
    """


@dataclass(frozen=True)
class DelaySite:
    """What a chain drives and what drives it, fitted in its controller.

    ``drive`` is the delay, in `stage_units`, the chain's driver adds for
    each inverter of input load past one: a stage ``h`` high loads it ``h``
    times as much as an inverter.  ``load`` is the chain's output load in
    inverter inputs.
    """

    drive: float = 0.0
    load: float = 1.0

    def key(self) -> str:
        return f"d{self.drive:g}L{self.load:g}"


#: Where the sequential controller puts a chain, by its input net.  ``sn`` is
#: fitted to BSIM-CMG 107 runs of four plain and fifteen stacked chains
#: between the controller's own driver and load, on the edge that ends the
#: timer, with a delay ``c0 + tau * units`` per corner: within 0.9% RMS and
#: 1.8% at worst at TT, SS and FF (`docs/delay_cells.md`).
SN_DRIVE, SN_LOAD = 2.5, 0.75
#: Margin over the plain chain in the calibrated site model.
DELAY_MARGIN = 0.03
SITES: dict[str, DelaySite] = {
    # One inverter driving one: the fit's own setting.
    "fo1": DelaySite(),
    # DONE in a mux-1 macro: SN, a 1-finger NAND3 that also drives the
    # 4-finger SAMPLE inverter, to REQ's 1-finger NOR3.  A tall first stage
    # loads SN, so it pays ``drive`` per extra height.
    "sn": DelaySite(drive=SN_DRIVE, load=SN_LOAD),
    # DONE behind the far-row handshake: SAMPLE_ACKB comes from the sense
    # lane over a long wire.  Its driver's share is not fitted, so it is
    # taken as none, which can only make the chain slower than its target.
    "ack": DelaySite(drive=0.0, load=SN_LOAD),
    # P2DONE: S2, a 1-finger NOR2 that drives only the chain, to SARM's
    # 1-finger NOR3.  Its driver's share is not fitted yet, so it is taken as
    # none.
    "s2": DelaySite(drive=0.0, load=1.0),
}


@dataclass(frozen=True)
class DelayChain:
    """A placed and routed chain of stacked inverters, ``A`` to ``Y``.

    Stage ``k`` has ``stages[k]`` series devices in each band and starts at
    column ``starts[k]``; a ``flipped`` stage has its output on its left and
    its supply on its right.  Stage ``k``'s output is ``Y<k>`` inside the
    chain and ``Y`` for the last.  ``shapes`` are the internal nets' LIG, V0
    and M1 as ``(net, layer, x0, y0, x1, y1)``; the controller draws ``A``'s
    gate contact and ``Y``'s drains as for any gate.
    """

    stages: tuple[int, ...]
    flipped: tuple[bool, ...]
    starts: tuple[int, ...]
    columns: int
    shapes: tuple[tuple[str, str, int, int, int, int], ...]
    status: str
    site: DelaySite = DelaySite()

    @property
    def units(self) -> float:
        """The chain's delay at its site, in `stage_units`."""
        return stage_units(self.stages, self.site)

    def output_column(self, k: int) -> int:
        h, start = self.stages[k], self.starts[k]
        return start if self.flipped[k] else start + h

    @property
    def bands(self) -> tuple[str | None, ...]:
        """Each column's net, the same in both bands: ``"S"`` a supply,
        ``"Y"`` the output, ``"Y<k>"`` an internal output, ``None`` a series
        node and ``"-"`` no diffusion (a break between two stages)."""
        cols: list[str | None] = ["-"] * self.columns
        for k, (h, start, flip) in enumerate(
            zip(self.stages, self.starts, self.flipped, strict=True)
        ):
            out = "Y" if k == len(self.stages) - 1 else f"Y{k}"
            cols[start + 1 : start + h] = [None] * (h - 1)
            ends = (out, "S") if flip else ("S", out)
            cols[start], cols[start + h] = ends
        return tuple(cols)

    @property
    def stripes(self) -> tuple[str | None, ...]:
        """The gate net on each stripe: ``"A"``, ``"Y<k>"``, or ``None`` over a
        diffusion break."""
        out: list[str | None] = [None] * (self.columns - 1)
        for k, (h, start) in enumerate(zip(self.stages, self.starts, strict=True)):
            for j in range(h):
                out[start + j] = "A" if k == 0 else f"Y{k - 1}"
        return tuple(out)

    @property
    def input_stripe(self) -> int:
        """The stripe whose gate contact takes ``A``: the one beside stage 0's
        supply, away from its output column."""
        return self.starts[0] + (self.stages[0] - 1 if self.flipped[0] else 0)


def stage_units(stages: tuple[int, ...], site: DelaySite = DelaySite()) -> float:
    """A chain's delay at `site`, counting its driver's slowdown: ``ALPHA +
    BETA`` is one inverter driving its twin."""
    loads = (*stages[1:], site.load)
    own = sum(h * (ALPHA * g + BETA) for h, g in zip(stages, loads, strict=True))
    return own + site.drive * (stages[0] - 1)


def plain_units(inverters: int, site: DelaySite = DelaySite()) -> float:
    """`inverters` plain inverters' delay at `site`, in `stage_units`."""
    return stage_units((1,) * inverters, site)


def _layout(stages: tuple[int, ...], flipped: tuple[bool, ...]) -> tuple[list[int], int]:
    """Each stage's first column and the chain's width in columns.

    A stage facing left after one facing right shares its supply column;
    any other pair keeps one empty column, the 92 nm diffusion break.
    """
    starts, col = [], 0
    for k, h in enumerate(stages):
        if k:
            shared = flipped[k - 1] and not flipped[k]
            col += 0 if shared else 2
        starts.append(col)
        col += h
    return starts, col + 1


def compose(
    units: int,
    inverting: bool,
    *,
    site: DelaySite = DelaySite(),
    exclude: tuple[tuple[tuple[int, ...], tuple[bool, ...]], ...] = (),
    max_stack: int = MAX_STACK,
    out_stack: int = OUT_STACK,
    seconds: float = 10.0,
) -> tuple[tuple[int, ...], tuple[bool, ...]]:
    """The narrowest chain at least as slow at `site` as `units` plain
    inverters there, as stage heights and orientations (OR-tools CP-SAT).

    An odd number of stages inverts.  Stage 0 faces right, so the input's
    gate contact keeps clear of its output.  Each shared supply column saves
    two columns; an output edge that is not a supply costs the controller a
    diffusion break, so it counts one column.  Ties go to the least excess
    delay.  `exclude` lists placements already found unroutable.
    """
    from ortools.sat.python import cp_model

    if units <= 0:
        raise ValueError(f"units must be positive, got {units}")
    heights = range(1, max_stack + 1)
    target = int(round(plain_units(units, site) * (1 + DELAY_MARGIN) * SCALE))
    weight = SCALE * (MAX_STAGES + 2)
    best: tuple[int, tuple[int, ...], tuple[bool, ...]] | None = None
    for n in range(1 if inverting else 2, MAX_STAGES + 1, 2):
        # n stages take at least 2n + 1 columns less two per shared supply.
        least = (n + 1) + (2 * n - 1) - 2 * ((n - 1) // 2)
        if best is not None and weight * least + target > best[0]:
            break
        m = cp_model.CpModel()
        x = [[m.new_bool_var(f"h{k}_{h}") for h in heights] for k in range(n)]
        for row in x:
            m.add_exactly_one(row)
        flip = [m.new_bool_var(f"f{k}") for k in range(n)]
        m.add(flip[0] == 0)
        m.add(x[0][0] == 0)  # one stripe sits next to its own output
        for h in heights:
            if h > out_stack:
                m.add(x[n - 1][h - 1] == 0)
        # The driver pays for stage 0's height.
        delay = [
            int(round(SCALE * site.drive * (h - 1))) * x[0][h - 1] for h in heights
        ]
        for k in range(n):
            if k == n - 1:
                delay += [
                    int(round(SCALE * h * (ALPHA * site.load + BETA))) * x[k][h - 1]
                    for h in heights
                ]
                continue
            for a in heights:
                for b in heights:
                    both = m.new_bool_var(f"p{k}_{a}_{b}")
                    m.add_bool_and([x[k][a - 1], x[k + 1][b - 1]]).only_enforce_if(both)
                    m.add_bool_or([x[k][a - 1].Not(), x[k + 1][b - 1].Not(), both])
                    delay.append(int(round(SCALE * a * (ALPHA * b + BETA))) * both)
        m.add(sum(delay) >= target)
        share = []
        for k in range(n - 1):
            s = m.new_bool_var(f"s{k}")
            m.add_bool_and([flip[k], flip[k + 1].Not()]).only_enforce_if(s)
            m.add_bool_or([flip[k].Not(), flip[k + 1], s])
            share.append(s)
        width = sum(h * x[k][h - 1] for k in range(n) for h in heights)
        width += n + (n - 1) - 2 * sum(share) + (1 - flip[n - 1])
        for stages, flips in exclude:
            if len(stages) != n:
                continue
            lits = [x[k][h - 1] for k, h in enumerate(stages)]
            lits += [flip[k] if f else flip[k].Not() for k, f in enumerate(flips)]
            m.add_bool_or([lit.Not() for lit in lits])
        m.minimize(weight * width + sum(delay))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        solver.parameters.max_time_in_seconds = seconds
        status = solver.solve(m)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            continue
        value = int(solver.objective_value)
        stages = tuple(
            next(h for h in heights if solver.value(x[k][h - 1])) for k in range(n)
        )
        flips = tuple(bool(solver.value(f)) for f in flip)
        if best is None or value < best[0]:
            best = (value, stages, flips)
    if best is None:
        raise ValueError(f"no chain of at most {MAX_STAGES} stages makes {units} inverters")
    return best[1], best[2]


def _box(layer: str, x0: int, y0: int, x1: int, y1: int) -> tuple[str, tuple[int, int, int, int]]:
    return layer, (x0, y0, x1, y1)


def _close(a: tuple[int, int, int, int], b: tuple[int, int, int, int], space: int) -> bool:
    dx = max(a[0] - b[2], b[0] - a[2])
    dy = max(a[1] - b[3], b[1] - a[3])
    return (dx <= 0 and dy <= 0) or (dx < space and dy < space)


#: Different-net spacing per layer, the strictest of each layer's end and
#: side rules where they differ: LIG tip to tip (LIG.S.4), M1 tip to tip
#: (M1.S.4) along a track and a short edge's 25 nm (M1.S.2) across it.
SPACING = {
    "LIG": {"horizontal": 31, "vertical": 31, "corner": 31},
    "M1": {"horizontal": 25, "vertical": 31, "corner": 20},
    "V0": 25,
}


def _obstacle_space(layer: str) -> int:
    rule = SPACING[layer]
    return max(rule.values()) if isinstance(rule, dict) else rule


def _check_same_net(shapes: tuple[tuple[Any, ...], ...]) -> None:
    """Raise if two separate pieces of one net's M1 stand closer than M1 allows."""
    by_net: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for net, layer, *b in shapes:
        if layer == "M1":
            by_net[net].append(tuple(b))
    space = _obstacle_space("M1")
    for net, boxes in by_net.items():
        parent = list(range(len(boxes)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, a in enumerate(boxes):
            for j in range(i):
                if _close(a, boxes[j], 0) or (
                    max(a[0] - boxes[j][2], boxes[j][0] - a[2]) <= 0
                    and max(a[1] - boxes[j][3], boxes[j][1] - a[3]) <= 0
                ):
                    parent[find(i)] = find(j)
        for i, a in enumerate(boxes):
            for j in range(i):
                if find(i) != find(j) and _close(a, boxes[j], space):
                    raise ValueError(f"{net}: two M1 pieces closer than {space} nm")


def route(
    stages: tuple[int, ...],
    flipped: tuple[bool, ...],
    frame: DelayFrame = DelayFrame(),
    *,
    seconds: float = 30.0,
) -> DelayChain:
    """Route a placed chain's internal nets with CPCell's `BandRouter`.

    Candidates: a LIG strap between any two neighbouring stripes on the seam
    (over a gate it is that gate's net's), a V0 from the strap to M1 on any
    stripe, M1 columns on the 27 nm grid from either via row to the seam,
    and M1 along the seam.  The rails, ``A``'s gate contact with a bar that
    may reach any M2 level, and ``Y``'s drain pads are obstacles.
    """
    from cpcell.core.band_router import BandRouter, RouteEdge, Shape

    starts, columns = _layout(stages, flipped)
    placed = DelayChain(tuple(stages), tuple(flipped), tuple(starts), columns, (), "")
    stripes = placed.stripes
    n = len(stages)
    if n == 1:
        return DelayChain(tuple(stages), tuple(flipped), tuple(starts), columns, (), "OPTIMAL")
    seam, lo, hi, top = frame.seam, frame.lo_via, frame.hi_via, frame.height
    gx = [GATE_PITCH * i + GATE_PITCH // 2 for i in range(columns - 1)]
    a_xs = [x for x, net in zip(gx, stripes, strict=True) if net == "A"]
    x_in = gx[placed.input_stripe]
    x_out = GATE_PITCH * placed.output_column(n - 1)
    obstacles = [
        _box("M1", -(10**6), -HALF, 10**6, HALF),
        _box("M1", -(10**6), top - HALF, 10**6, top + HALF),
        _box("LIG", a_xs[0] - HALF_LIG_X, seam - HALF_LIG, a_xs[-1] + HALF_LIG_X, seam + HALF_LIG),
        _box("V0", x_in - HALF, seam - HALF, x_in + HALF, seam + HALF),
        _box("M1", x_in - HALF, min(frame.bar_lo, seam - CAP), x_in + HALF, max(frame.bar_hi, seam + CAP)),
    ]
    for y in (lo, hi):
        obstacles += [
            _box("V0", x_out - HALF, y - HALF, x_out + HALF, y + HALF),
            _box("M1", x_out - HALF, y - CAP, x_out + HALF, y + CAP),
        ]

    edges: list[Any] = []
    terminals: dict[str, list[tuple[str, str]]] = defaultdict(list)

    def add(
        u: Any,
        v: Any,
        shapes: list[tuple[str, tuple[int, int, int, int]]],
        cost: int,
        owner: str | None = None,
    ) -> None:
        for layer, b in shapes:
            if any(
                layer == ol and _close(b, ob, _obstacle_space(layer))
                for ol, ob in obstacles
            ):
                return
        edges.append(RouteEdge(u, v, tuple(Shape(lay, b) for lay, b in shapes), cost, owner))

    lig = {x: net for x, net in zip(gx, stripes, strict=True)}
    for x, net in lig.items():
        if net is None or net == "A":
            continue
        t = ("T", f"g{x}")
        terminals[net].append(t)
        add(t, ("LIG", x, seam), [_box("LIG", x - HALF_LIG_X, seam - HALF_LIG, x + HALF_LIG_X, seam + HALF_LIG)], 0, net)
    for a, b in pairwise(gx):
        na, nb = lig[a], lig[b]
        if "A" in (na, nb) or (na and nb and na != nb):
            continue
        add(("LIG", a, seam), ("LIG", b, seam), [_box("LIG", a - HALF_LIG_X, seam - HALF_LIG, b + HALF_LIG_X, seam + HALF_LIG)], 2 * (b - a), na or nb)
    for x, net in lig.items():
        if net == "A":
            continue
        add(
            ("LIG", x, seam),
            ("M1", x, seam),
            [
                _box("V0", x - HALF, seam - HALF, x + HALF, seam + HALF),
                _box("M1", x - CAP, seam - HALF, x + CAP, seam + HALF),
            ],
            50,
            net,
        )
    xs = range(GATE_PITCH // 2, GATE_PITCH * (columns - 1) - GATE_PITCH // 2 + 1, GATE_PITCH // 2)
    for x in xs:
        add(("M1", x, lo), ("M1", x, seam), [_box("M1", x - HALF, lo - HALF, x + HALF, seam + HALF)], seam - lo)
        add(("M1", x, seam), ("M1", x, hi), [_box("M1", x - HALF, seam - HALF, x + HALF, hi + HALF)], hi - seam)
    for a, b in pairwise(xs):
        add(("M1", a, seam), ("M1", b, seam), [_box("M1", a - HALF, seam - HALF, b + HALF, seam + HALF)], b - a)
    for k in range(n - 1):
        x = GATE_PITCH * placed.output_column(k)
        for y in (lo, hi):
            t = ("T", f"d{k}_{y}")
            terminals[f"Y{k}"].append(t)
            add(
                t,
                ("M1", x, y),
                [
                    _box("V0", x - HALF, y - HALF, x + HALF, y + HALF),
                    _box("M1", x - HALF, y - CAP, x + HALF, y + CAP),
                ],
                50,
                f"Y{k}",
            )
    # A V0's pad stands 4 nm from an M1 column one stripe over, which the
    # router's same-net rule (fill the pair's whole bounding box) rejects even
    # where a seam jog joins them.  `_check_same_net` checks the union instead.
    router = BandRouter(edges, dict(terminals), {}, spacing=SPACING, same_net_spacing={})
    result = router.solve_result(round(seconds))
    if result["status"] not in ("OPTIMAL", "FEASIBLE"):
        raise ValueError(f"delay chain {stages} {flipped}: routing {result['status']}")
    shapes = tuple(
        (net, layer, *b)
        for net, layer, boxes in router.merged_geometry(result["routes"])
        for b in boxes
    )
    _check_same_net(shapes)
    return DelayChain(
        tuple(stages), tuple(flipped), tuple(starts), columns, shapes, result["status"]
    )


def _solve(units: int, inverting: bool, site: DelaySite, frame: DelayFrame) -> DelayChain:
    tried: list[tuple[tuple[int, ...], tuple[bool, ...]]] = []
    for _ in range(32):
        stages, flips = compose(units, inverting, site=site, exclude=tuple(tried))
        try:
            return replace(route(stages, flips, frame), site=site)
        except ValueError:
            tried.append((stages, flips))
    raise ValueError(f"no routable chain makes {units} inverters")


def _key(units: int, inverting: bool, site: DelaySite, frame: DelayFrame) -> str:
    return f"{units}{'i' if inverting else 'n'}@{site.key()}@{frame.key()}"


@cache
def _table() -> dict[str, Any]:
    return json.loads(DATA.read_text()) if DATA.is_file() else {}


def _from_json(entry: dict[str, Any], site: DelaySite) -> DelayChain:
    return DelayChain(
        tuple(entry["stages"]),
        tuple(entry["flipped"]),
        tuple(entry["starts"]),
        entry["columns"],
        tuple((s[0], s[1], s[2], s[3], s[4], s[5]) for s in entry["shapes"]),
        entry["status"],
        site,
    )


def _to_json(c: DelayChain) -> dict[str, Any]:
    return {
        "stages": list(c.stages),
        "flipped": list(c.flipped),
        "starts": list(c.starts),
        "columns": c.columns,
        "units": round(c.units, 3),
        "status": c.status,
        "shapes": [list(s) for s in c.shapes],
    }


def checked_in_chain(
    units: int, inverting: bool, site: str = "fo1", frame: DelayFrame = DelayFrame()
) -> DelayChain | None:
    """Look up a routed chain without invoking the optional solver."""
    where = SITES[site]
    entry = _table().get(_key(units, inverting, where, frame))
    return _from_json(entry, where) if entry is not None else None


@cache
def chain(
    units: int, inverting: bool, site: str = "fo1", frame: DelayFrame = DelayFrame()
) -> DelayChain:
    """A routed chain targeting `units` plain inverters at the modeled `site`.

    A missing table entry can be solved here with OR-tools and CPCell.
    """
    routed = checked_in_chain(units, inverting, site, frame)
    if routed is not None:
        return routed
    try:
        return _solve(units, inverting, SITES[site], frame)
    except ImportError as exc:
        raise MissingDelayChain(
            f"no checked-in delay chain for {units} inverters "
            f"({'inverting' if inverting else 'non-inverting'}, site {site}, "
            f"frame {frame.key()}); solve it with `python -m "
            "chipforge_asap7.devices.delay_cell` (needs the cpcell extra)"
        ) from exc


#: The delays solved by default: DONE timers (odd, inverting) behind SN and
#: behind the far-row handshake, and shift timers (even) behind S2.
DEFAULT_TARGETS: tuple[tuple[int, bool, str], ...] = (
    tuple((u, True, "sn") for u in range(3, 52, 2))
    + tuple((u, True, "ack") for u in range(3, 52, 2))
    + tuple((u, False, "s2") for u in range(2, 25, 2))
)
#: The address-decoded controller's DONE timers, solved in `ADDRESSED_FRAME`.
ADDRESSED_TARGETS: tuple[tuple[int, bool, str], ...] = tuple(
    (u, True, site) for site in ("sn", "ack") for u in range(3, 52, 2)
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--units", type=int, nargs="*", help="delays to solve, in inverters")
    parser.add_argument("--inverting", action="store_true")
    parser.add_argument("--site", choices=sorted(SITES), default="fo1")
    parser.add_argument(
        "--frame", choices=sorted(FRAMES), default="sequential",
        help="the controller rows the chain is drawn in (with --units)",
    )
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args(argv)
    targets = (
        [(u, args.inverting, args.site, FRAMES[args.frame]) for u in args.units]
        if args.units
        else [(*t, DelayFrame()) for t in DEFAULT_TARGETS]
        + [(*t, ADDRESSED_FRAME) for t in ADDRESSED_TARGETS]
    )
    table = dict(_table()) if args.out == DATA and args.units else {}
    for units, inverting, site, frame in targets:
        where = SITES[site]
        c = _solve(units, inverting, where, frame)
        table[_key(units, inverting, where, frame)] = _to_json(c)
        print(
            f"{units:3d} {'inv' if inverting else 'buf'} @{site} in {frame.height} nm rows: "
            f"stages {c.stages} "
            f"flipped {tuple(int(f) for f in c.flipped)} {c.columns} columns, "
            f"{c.units:.2f} against {plain_units(units, where):.2f}, route {c.status}"
        )
    args.out.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
