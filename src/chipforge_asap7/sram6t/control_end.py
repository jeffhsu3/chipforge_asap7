"""The 6T macro band's control end: its latches and gates in rows, and their wiring.

Everything the macro's centre band holds besides the rank and the strips
(`chipforge_asap7.sram6t.periphery`): the enable and access latches, the
controller, the mode gates, the literal inverters and the select row.  The
gates are packed into `GateRowSpec` rows no wider than the macro, in their
order (the controller's ring, then the rest), and the access latches cut
into `RomAddressLatchRowSpec` rows the same way.  A row wires its own gates on
M1 to M3 (`chipforge_asap7.devices.gate_row`); every net it shares is an M3
pin at its top edge.

The rows stand in pairs, the lower upright and the upper turned over, so
both rows' pins face the channel between them::

    ── row 3, turned over ──────────────────────────  (VSS)
       channel 1: M4 trunks, M3 stubs up and down       (VDD rails face it)
    ── row 2 ───────────────────────────────────────
    ── row 1, turned over ──────────────────────────  (VSS, shared)
       channel 0
    ── row 0 ───────────────────────────────────────  (VSS)

In a channel each net is a trunk on an M4 track (12 nm past a multiple of
48 in the block's frame), and each of its pins an M3 stub from the row's
edge to the trunk, through a V3.  The tracks are given by the left edge
algorithm under vertical constraints: where a pin of one net faces a pin of
another across the channel, the lower row's net takes a track at least two
below the upper row's, so their stubs' ends keep a track between them.

A net in more than one channel, or one the core takes, is an M5 riser on a
track (12 nm past a multiple of 48), which crosses the rows (they have no M5)
and lands on the net's trunk in each channel it crosses through a V4.  A
`Target` names where the core takes a net: an x, and the block's top edge,
its bottom edge, or both; its riser stands on the free M5 track nearest that
x and runs on to the edge.  A net driven from outside the macro is an M4
trunk run on to the block's right edge.

Units: the router works in nm; the cell it draws is in um, in the frame its
caller gives (x from `x0`, y from 0).
"""

from __future__ import annotations

import tempfile
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any

from ..devices.gate_row import Gate, GateRowSpec, build_gate_row
from ..devices.rom_latch import (
    M3_EDGE,
    RomAddressLatchRowSpec,
    build_rom_address_latch_row,
)
from ..devices.row_support import RowSupportSpec, build_row_support
from ..layout.layers import LAYERS
from ..layout.transform import rect, require_gdstk
from ..sram1r1w.band import _row_cdl
from ..sram1r1w.strips import _via_cells
from .periphery import (
    GATE_PITCH_NM,
    LATCH_TAP_NM,
    ROW_TAP_REACH_NM,
    MacroSpec,
    b_driver_rows,
    controller_nets,
    driver_row_nets,
    split_replica_row,
)

__all__ = ["ControlEnd", "Item", "Target", "build_control_end", "control_gates", "control_items", "route_control_end"]

M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
GATE_PITCH = GATE_PITCH_NM
TRACK = 48
TRACK_OFFSET = 12
FIN = 27
#: A trunk's first track from the row edge below, and its last from the row
#: edge above: the V3's M3 (17 nm) and the M4 (12 nm) clear the row's M3 pin ends.
CHANNEL_MARGIN = 30
#: The least height of a channel (nm, four fins).  The rows on its two sides
#: turn their N-wells to it, each to its row's edge, and WELL.S.1 asks 108 nm
#: between them.  A channel of one track is 81 or 108 nm by its track's
#: phase, so without this floor it is a finding half the time.
CHANNEL_MIN = 108
#: A trunk's ends: half a column past a pin column (the columns are on the
#: block's 54 nm grid), and its vias' pads inside.  Ends on one 54 nm grid keep
#: M4's rules for neighbouring tracks (M4.S.4: tips aligned or 40 nm apart;
#: M4.S.5: runs of 0 or 44 nm) and its 44 nm length (M4.W.5); `_assign_tracks`
#: keeps the corners (M4.S.3: no end on one track where a neighbour's begins).
TRUNK_END = GATE_PITCH // 2
#: Trunks on one track: a column between one's end and the next one's start.
TRUNK_GAP = GATE_PITCH
#: Tracks between two nets whose stubs face each other on one column.
FACING_TRACKS = 2
#: A latch row's well and substrate tap past its end, the gate rows' 2 CPP
#: tap.  The NOR ROM's latches take theirs from the lane beside them.
LATCH_TAP_CPP = LATCH_TAP_NM // GATE_PITCH


@dataclass(frozen=True)
class Target:
    """Where the core takes `net`: at `x` (um, the block's frame), on the `edges`."""

    net: str
    x: float
    edges: tuple[str, ...] = ("top", "bottom")
    #: Keep the neighbouring tracks free: the core lands a via stack on the
    #: riser, whose M4 pad a riser beside it would meet.
    pad: bool = False
    #: Search for a free track on one side of `x` only: +1 right, -1 left.
    direction: int = 0
    #: Take a track before the other targets, whose order is the block's pin
    #: order: for a riser that must land on one place, beside others that may
    #: go anywhere.
    first: bool = False


@dataclass(frozen=True)
class Item:
    """One row cell: `spec`, and the block net on each of its pins.

    Its left edge is `x` nm from the block's; with `beside` it stands in the
    row of the item before it."""

    name: str
    spec: GateRowSpec | RomAddressLatchRowSpec
    nets: dict[str, str]
    x: int = 0
    beside: bool = False

    @property
    def latch(self) -> bool:
        return isinstance(self.spec, RomAddressLatchRowSpec)

    @property
    def width(self) -> int:
        if self.latch:
            return self.spec.width + LATCH_TAP_CPP * GATE_PITCH
        return (self.spec.columns + 1) * GATE_PITCH

    @property
    def height(self) -> int:
        return self.spec.height

    def pins(self) -> list[tuple[str, tuple[int, int]]]:
        """``(block net, (x, y))`` of each shared pin's M3, nm, cell frame."""
        return [(self.nets[pin], (round(x), round(y)))
                for pin, (layer, (x, y)) in self.spec.pin_positions.items()
                if layer == "M3" and pin in self.nets]  # fmt: skip

    def taps(self) -> list[tuple[str, tuple[int, int]]]:
        """``(block net, (x, y))`` of each further M3 column of an output pin
        (`GateRowSpec.tap_positions`): the same net, to the same trunk."""
        if self.latch:
            return []
        return [(self.nets[pin], (round(x), round(y)))
                for pin, places in self.spec.tap_positions.items() if pin in self.nets
                for x, y in places]  # fmt: skip


# ── The rows ──────────────────────────────────────────────────────────────────
def _renamed(row: GateRowSpec, tag: str, rename: dict[str, str]) -> list[Gate]:
    local = set(row.local_nets) - set(rename)

    def net(n: str) -> str:
        if n in rename:
            return rename[n]
        return f"{tag}{n}" if n in local else n

    return [replace(g, out=net(g.out), ins=tuple(net(i) for i in g.ins)) for g in row.gates]


def control_gates(spec: MacroSpec) -> list[Gate]:
    """Every band gate outside the rank, on the macro's nets: the controller (its
    own nets ``C_``), the mode gates (``W_``), the literals, the select row
    (``S_``) and the replica wordline's driver (``R_``)."""
    gates = _renamed(spec.controller, "C_", controller_nets(spec))
    gates += _renamed(spec.mode, "W_", {})
    gates += _renamed(spec.literals, "N_", {})
    gates += _renamed(spec.select, "S_", {})
    if not spec.b_split:  # else a row of its own (`_replica_items`)
        gates += _renamed(spec.replica, "R_", {})
    return gates


def _b_items(spec: MacroSpec, name: str) -> list[Item]:
    """The ``B`` lines' driver rows by one half's strips (`periphery.b_driver_rows`)."""
    return [Item(f"{name}_b{r}{side}", replace(row, name=f"{name}_b{r}{side}"), nets, x, side == "r")
            for r, cells in enumerate(b_driver_rows(spec))
            for side, (x, row, nets) in zip("lr", cells, strict=True)]  # fmt: skip


def _replica_items(spec: MacroSpec, name: str) -> list[Item]:
    """The replica of a ``B`` line's unit and rail (`periphery.split_replica_row`)."""
    if not spec.b_split:
        return []
    return [Item(f"{name}_r{k}", replace(row, name=f"{name}_r{k}"),
                 {p: p for p in (*row.inputs, *row.outputs, "RB") if p in row.pins}, x, k > 0)
            for k, (x, row) in enumerate(split_replica_row(spec))]  # fmt: skip


def _gate_row(gates: list[Gate], outside: set[str], name: str) -> GateRowSpec:
    driven = {g.out for g in gates}
    inputs = list(dict.fromkeys(i for g in gates for i in g.ins if i not in driven))
    outputs = [g.out for g in gates if g.out in outside]
    return GateRowSpec(tuple(gates), inputs=tuple(inputs), outputs=tuple(outputs), tap=True, name=name)


def _pack(gates: list[Gate], exported: set[str], max_width: int, name: str) -> list[GateRowSpec]:
    """`gates` in order, in rows of at most `max_width` nm."""
    rows: list[list[Gate]] = []
    current: list[Gate] = []

    def outside(row: list[Gate]) -> set[str]:
        ins = {i for g in gates if g not in row for i in g.ins}
        return ins | exported

    def fits(row: GateRowSpec) -> bool:
        if (row.columns + 1) * GATE_PITCH > max_width:
            return False
        try:
            _ = row.net_levels  # every net on one of the row's M2 levels
        except (KeyError, ValueError):
            return False
        return True

    for gate in gates:
        trial = _gate_row([*current, gate], outside([*current, gate]), "trial")
        if current and not fits(trial):
            rows.append(current)
            current = [gate]
        else:
            current.append(gate)
    rows.append(current)
    specs = [_gate_row(r, outside(r), f"{name}_g{k}") for k, r in enumerate(rows)]
    for s in specs:
        if not fits(s):
            raise ValueError(f"{s.name}: one gate does not fit a row {max_width} nm wide")
    return specs


def _latch_items(spec: MacroSpec, max_width: int, name: str) -> list[Item]:
    """The enable latch on ``CLK``, then the access latches on ``LCK``, in
    the rows `MacroSpec.access_latches` cuts them into (`MacroSpec.latch_rows`)."""
    items = [Item(f"{name}_le", RomAddressLatchRowSpec(latches=1), {"PRECHN": "CLK", "D<0>": "CEB", "Q<0>": "CEBL"})]
    for c, (chunk, row) in enumerate(zip(spec.access_latches, spec.latch_rows, strict=True)):
        nets = {"PRECHN": "LCK"}
        for k, (d, q) in enumerate(chunk):
            nets |= {f"D<{k}>": d, f"Q<{k}>": q}
        items.append(Item(f"{name}_la{c}", row, nets))
    for it in items:
        if it.width > max_width:
            raise ValueError(f"{it.name}: {it.width} nm of latches in a control end {max_width} nm wide")
    return items


def _precharge_row(spec: MacroSpec, max_width: int, spine: int | None, name: str) -> Item | None:
    """One of the driver rows (`MacroSpec.driver_row`), the gap between its
    ``PRECHN`` and its ``SAE`` gate on `spine` (nm from the control end's
    left; where it falls after the others if None), or ``PRECHN``'s centred
    there where the row has no ``SAE``.  None for a macro without such rows.

    The row may be wider than `max_width`, the other rows' reach from their
    taps, as its gates are not: they stand together at its end, by its tap."""
    row = spec.driver_row
    if row is None:
        return None
    if spine is not None:
        last = next(k for k, g in enumerate(row.gates) if g.out == "PRECHN")
        columns = row.gates[last].columns
        first = [spine // GATE_PITCH - 1 - (columns if spec.sae_link else columns // 2)]
        for g in reversed(row.gates[:last]):
            first.insert(0, first[0] - g.columns - 1)
        for before, gate in zip(row.gates[last:], row.gates[last + 1 :]):
            pin = spec.sae_link in gate.ins  # a column of its own, beside the gate
            first.append(first[-1] + before.columns + 1 + pin)
        if first[0] < 1:
            raise ValueError(f"{name}: no room left of the spine for the PRECHN rows' first stages")
        row = replace(row, at=tuple(first))
    row = replace(row, name=f"{name}_pd")
    start = row.placement[0][row.gates[0].out]
    if (row.columns - start) * GATE_PITCH > max_width:
        raise ValueError(f"{name}: the PRECHN row's gates span {row.columns - start} columns, "
                         f"past a tap's reach of {max_width} nm")  # fmt: skip
    return Item(row.name, row, driver_row_nets(spec))


def control_items(spec: MacroSpec, max_width: int, exported: set[str], spine: int | None = None) -> list[Item]:
    """The control end's row cells, bottom to top: latch rows, then gate rows.

    With `MacroSpec.prechn_rows`, a row of ``PRECHN``'s and ``SAE``'s last
    stages (`_precharge_row`) stands over the enable latch's row and another above the gate rows, each
    beside the stack it drives; `spine` is the spine's centre, nm from the
    control end's left.  The enable latch stays at the foot: its row's clock
    column (``CLK``) reaches the row's far edge, where only a row on the
    same clock could stand back to back with it.  The access latches' rows
    (`access_latch_row`) take ``LCK`` on a column at their middle that stops
    at their own track.

    With `MacroSpec.b_split`, the ``B`` lines' driver rows (`_b_items`) stand
    next to those, inside them, at the foot and at the top, and the replica's
    row (`_replica_items`) over the gate rows.  The latch and gate rows start
    at `MacroSpec.row_x_nm`, the others at the left end."""
    name = f"sram6t_ctl_{spec.words}x{spec.bits}"
    latches = _latch_items(spec, max_width, name)
    latch_ins = {n for item in latches for pin, n in item.nets.items() if pin == "PRECHN" or pin.startswith("D<")}
    driver = _precharge_row(spec, max_width, spine, name)
    driver_ins = set(driver.nets.values()) if driver else set()
    units, replica = _b_items(spec, name), _replica_items(spec, name)
    driver_ins |= {it.nets[p] for it in [*units, *replica] for p in it.spec.inputs}
    rows = _pack(control_gates(spec), exported | latch_ins | driver_ins, max_width, name)
    gates = []
    for row in rows:
        nets = {p: p for p in [*row.inputs, *row.outputs]}
        gates.append(Item(row.name, row, nets))
    foot, top = ([driver], [driver]) if driver else ([], [])
    # Under the spine, in a control end wider than a row may be.
    latches = [replace(it, x=spec.row_x_nm) for it in latches]
    gates = [replace(it, x=spec.row_x_nm) for it in gates]
    return [latches[0], *foot, *units, *latches[1:], *gates, *replica, *units, *top]


# ── Routing ───────────────────────────────────────────────────────────────────
@dataclass
class _Channel:
    pins: dict[str, list[tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))  # net -> [(x, "lo"|"hi")]
    tracks: dict[str, int] = field(default_factory=dict)
    spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    y0: int = 0  # the first track's y
    bottom: int = 0
    top: int = 0


def _end(v: float, direction: int) -> int:
    """The trunk end grid point (half a column past a column) at or beyond `v`."""
    k = (v - TRUNK_END) / GATE_PITCH
    k = int(-(-k // 1)) if direction > 0 else int(k // 1)
    return k * GATE_PITCH + TRUNK_END


def _snap_track(v: float) -> int:
    return round((v - TRACK_OFFSET) / TRACK) * TRACK + TRACK_OFFSET


def _assign_tracks(
    ch: _Channel, spans: dict[str, tuple[int, int]], edge: frozenset[str] = frozenset(), edge_pitch: int = 1
) -> None:
    """Left edge under vertical constraints: a net facing another from below on a
    column sits `FACING_TRACKS` or more below it, and the trunks run out to
    the right edge (`edge`) sit `edge_pitch` or more tracks apart, so their
    pins there do too."""
    edge_tracks: list[int] = []
    below: dict[str, set[str]] = defaultdict(set)  # net -> nets that must be lower
    by_x: dict[int, dict[str, str]] = defaultdict(dict)
    for net, pins in ch.pins.items():
        for x, side in pins:
            by_x[x][side] = net
    for faces in by_x.values():
        lo, hi = faces.get("lo"), faces.get("hi")
        if lo and hi and lo != hi:
            below[hi].add(lo)
    left = set(spans)
    track = 0
    while left:
        ready = sorted(
            (n for n in left if all(m in ch.tracks and ch.tracks[m] <= track - FACING_TRACKS for m in below[n])),
            key=lambda n: (spans[n][0], n),  # by name on a tie: `left` is a set
        )
        end = None
        under = [spans[m] for m, t in ch.tracks.items() if t == track - 1]
        for net in ready:
            lo, hi = spans[net]
            if any(lo == b or hi == a for a, b in under):
                continue
            if net in edge and any(track - t < edge_pitch for t in edge_tracks):
                continue
            if end is None or lo - end >= TRUNK_GAP:
                ch.tracks[net] = track
                left.discard(net)
                end = hi
                if net in edge:
                    edge_tracks.append(track)
        track += 1
        if track > 4 * len(spans) + 8:
            raise RuntimeError(f"no track order meets the facing pins: {sorted(left)}")


@dataclass(frozen=True)
class ControlEnd:
    cell: Any
    items: list[Item]
    height: float
    netlist: str
    pins: tuple[str, ...]
    #: Each target and the x (um) its riser stands on.
    risers: list[tuple[Target, float]] = field(default_factory=list)
    #: Each net's M4 trunks, ``(y, left end, right end)`` bottom up, and the x
    #: of its M5 risers, um in the cell's frame: what the timing model's wire
    #: lengths are checked against.
    trunks: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    riser_xs: dict[str, list[float]] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        """Rows of cells: an item `Item.beside` another is in its row."""
        return sum(not it.beside for it in self.items)


def build_control_end(
    spec: MacroSpec,
    library: Any,
    x0: float,
    x1: float,
    targets: list[Target],
    edge: set[str],
    blocked: tuple[float, ...] = (),
    y_track: int = TRACK_OFFSET,
) -> ControlEnd:
    """The control end from `x0` to `x1` (um): its rows, channels and risers.

    `targets` are the nets the core takes; `edge` the nets run out to the
    right edge on M4 (the macro's inputs, and the replica's for now);
    `blocked` M5 x (um) whose track and its neighbours the risers keep off
    (lines that cross the block on M5); `y_track` the y (nm, the block's
    frame) of an M4 track.

    Every riser runs the block's full height, so the ends of risers on
    neighbouring tracks meet the M5 tip rules (M5.S.3 to M5.S.5) by being
    aligned at its edges.
    """
    width_nm = round((x1 - x0) * 1000)
    exported = {t.net for t in targets} | edge
    # Every row within its one tap's reach (ACTIVE.LUP.1), however wide the end.
    spine = [t.x for t in targets if t.net == "PRECHN"]
    items = control_items(spec, min(width_nm - GATE_PITCH, ROW_TAP_REACH_NM), exported,
                          spine=round((sum(spine) / len(spine) - x0) * 1000) if spine else None)  # fmt: skip
    if wide := [it.name for it in items if it.x + it.width > width_nm]:
        raise ValueError(f"rows wider than the control end's {width_nm} nm: {wide}")
    name = f"sram6t_ctl_{spec.words}x{spec.bits}"
    return route_control_end(items, name, library, x0, x1, targets, edge, blocked, y_track)


def route_control_end(
    items: list[Item],
    name: str,
    library: Any,
    x0: float,
    x1: float,
    targets: list[Target],
    edge: set[str],
    blocked: tuple[float, ...] = (),
    y_track: int = TRACK_OFFSET,
    partial: bool = False,
    edge_pitch: int = 1,
) -> ControlEnd:
    """`items`, a row each but for those `Item.beside` another, stacked bottom up in pairs, with their channels and risers (see
    `build_control_end`, which gives the 6T macro's items).

    With `partial`, a target on one edge only gets a riser from its net's
    channels to that edge, not the block's full height, so two such risers
    (one up, one down) may share a track.  `edge_pitch` is the least number of
    tracks between two of a channel's trunks run out to the right edge: the
    macro's input pins."""
    gdstk = require_gdstk()
    inputs = edge
    cells = {it.name: _to_um(it, library) for it in items}
    rows: list[list[Item]] = []
    for it in items:
        if it.beside:
            rows[-1].append(it)
        else:
            rows.append([it])
    channels = [_Channel() for _ in range((len(rows) + 1) // 2)]
    for s, row in enumerate(rows):
        for it in row:
            for net, (x, _) in [*it.pins(), *it.taps()]:
                channels[s // 2].pins[net].append((round(x0 * 1000) + it.x + x, "lo" if s % 2 == 0 else "hi"))
    # Each net's channels; the nets every row cell shares.
    where: dict[str, list[int]] = defaultdict(list)
    for c, ch in enumerate(channels):
        for net in ch.pins:
            where[net].append(c)
    driven = set()
    for it in items:
        if it.latch:
            driven |= {n for p, n in it.nets.items() if p.startswith("Q<")}
        else:  # a gate's output reaches the channels only through a pin
            driven |= {it.nets[g.out] for g in it.spec.gates if g.out in it.nets}
    # A target may also be driven from the core (the replica's RBLR).
    missing = {n for n in where if n not in driven} - inputs - {t.net for t in targets}
    if missing:
        raise RuntimeError(f"nets with no driver and no input pin: {sorted(missing)}")
    # Risers: (net, x nm, lowest channel or -1 for the bottom edge, highest or len for the top).
    top_edge = len(channels)
    risers: list[tuple[str, int, int, int]] = []
    placed_targets: list[tuple[Target, float]] = []
    used: dict[int, list[tuple[int, int]]] = defaultdict(list)
    blocked_nm = [round(b * 1000) for b in blocked]

    # Risers stay a track inside the block's sides.
    x_lo, x_hi = round(x0 * 1000) + TRACK // 2, round(x1 * 1000) - TRACK // 2

    def free(x: int, lo: int, hi: int) -> bool:
        if not x_lo <= x <= x_hi or any(abs(x - b) <= TRACK for b in blocked_nm):
            return False
        if not all(hi < a or lo > b for a, b in used[x]):
            return False
        # A partial riser ending in the channel where one beside it starts:
        # on adjacent trunks their ends meet corner to corner, 2 nm apart in
        # y (M5.S.3).  Trunks are not assigned yet, so keep them a track apart.
        return not any((lo >= 0 and b == lo) or (hi < top_edge and a == hi)
                       for n in (x - TRACK, x + TRACK) for a, b in used[n])  # fmt: skip

    padded: set[int] = set()

    def place(net: str, x_want: float, lo: int, hi: int, pad: bool = False, direction: int = 0) -> int:
        x = _snap_track(x_want)
        if direction and (x - x_want) * direction < 0:
            x += direction * TRACK
        for step in range(400):
            cands = (x + step * TRACK, x - step * TRACK) if not direction else (x + direction * step * TRACK,)
            for cand in cands:
                near = (cand - TRACK, cand + TRACK)
                if not free(cand, lo, hi) or any(n in padded for n in near):
                    continue
                if pad and not all(free(n, lo, hi) for n in near):
                    continue
                # Two risers of the same net overlapping a channel drop V4s on
                # the same M4 trunk (dy = 0): adjacent tracks (48 nm pitch,
                # 24 nm V4 cut) leave 24 nm < 33 nm (V4.S.2), so keep them at
                # least two tracks apart.
                if any(
                    n == net and abs(cand - rx) < 2 * TRACK and not (hi < rlo or lo > rhi)
                    for n, rx, rlo, rhi in risers
                ):
                    continue
                used[cand].append((lo, hi))
                risers.append((net, cand, lo, hi))
                if pad:
                    padded.add(cand)
                return cand
        raise RuntimeError(f"no M5 track for {net}")

    by_net: dict[str, list[Target]] = defaultdict(list)
    for t in targets:
        by_net[t.net].append(t)
    # Nets with a `first` target take their tracks first; the block's pins
    # and `placed_targets` keep the targets' order.
    placed: dict[int, tuple[Target, float]] = {}
    riser_of: dict[int, tuple[str, int, int, int]] = {}
    for net in sorted(by_net, key=lambda n: not any(t.first for t in by_net[n])):
        if net not in where:
            raise RuntimeError(f"target {net} is on no row")
        cs = where[net]
        for t in by_net[net]:
            lo, hi = -1, top_edge
            if partial and t.edges == ("top",):
                lo = min(cs)
            elif partial and t.edges == ("bottom",):
                hi = max(cs)
            placed[id(t)] = (t, place(net, t.x * 1000, lo, hi, t.pad, t.direction) / 1000)
            riser_of[id(t)] = risers[-1]
    in_order = [t for ts in by_net.values() for t in ts]
    placed_targets += [placed[id(t)] for t in in_order]
    # The trunks are assigned in riser order: keep it the targets' order too.
    risers[:] = [riser_of[id(t)] for t in in_order]

    def internal_risers(compact: bool) -> None:
        for net, cs in where.items():
            if len(cs) > 1 and net not in by_net:
                xs = [x for c in cs for x, _ in channels[c].pins[net]]
                lo, hi = (min(cs), max(cs)) if compact else (-1, top_edge)
                place(net, median(xs), lo, hi)

    try:
        internal_risers(False)
    except RuntimeError:
        if not partial:
            raise
        # In a narrow 1R1W band the data risers can consume the last
        # full-height track. Repack internal buses over just their pins.
        while len(risers) > len(in_order):
            _, x, _, _ = risers.pop()
            used[x].pop()
        internal_risers(True)
    # Trunk spans per channel: pins, the risers landing there, and the right edge.
    right_nm = round(x1 * 1000)
    edge_channel = {n: where[n][0] for n in inputs if n in where}
    for c, ch in enumerate(channels):
        for net, pins in ch.pins.items():
            xs = [x for x, _ in pins]
            xs += [x for n, x, lo, hi in risers if n == net and lo <= c <= hi]
            if edge_channel.get(net) == c:
                xs.append(right_nm - 2 * TRUNK_END)
            ch.spans[net] = (_end(min(xs) - 24, -1), _end(max(xs) + 24, 1))
        here = frozenset(n for n, c2 in edge_channel.items() if c2 == c)
        _assign_tracks(ch, ch.spans, here, edge_pitch)
    # Stack the rows and channels, bottom up, on the fin grid.
    y = 0
    placed: list[tuple[Item, int, bool]] = []
    for s, row in enumerate(rows):
        flipped = s % 2 == 1
        if len({it.height for it in row}) > 1:
            raise ValueError(f"rows of two heights side by side: {[it.name for it in row]}")
        if flipped:
            ch = channels[s // 2]
            last = max(ch.tracks.values(), default=0)
            top = max(ch.y0 + last * TRACK + CHANNEL_MARGIN, ch.bottom + CHANNEL_MIN)
            y = -(-top // FIN) * FIN
            ch.top = y
        placed += [(it, y, flipped) for it in row]
        y += row[0].height
        if not flipped:
            ch = channels[s // 2]
            ch.bottom = y
            ch.y0 = y + CHANNEL_MARGIN + (y_track - y - CHANNEL_MARGIN) % TRACK
            while ch.y0 < y + CHANNEL_MARGIN:
                ch.y0 += TRACK
            if s == len(rows) - 1:  # no row above: the channel closes the block
                last = max(ch.tracks.values(), default=0)
                y = -(-(ch.y0 + last * TRACK + CHANNEL_MARGIN) // FIN) * FIN
                ch.top = y
    height = y

    def um(v: float) -> float:
        return v / 1000

    block = library.new_cell(name)
    via34, via45 = _via_cells(library)
    x0_nm = round(x0 * 1000)
    for it, ry, flipped in placed:
        cell = cells[it.name]
        left = um(x0_nm + it.x)
        if flipped:
            block.add(gdstk.Reference(cell, (left, um(ry + it.height)), x_reflection=True))
        else:
            block.add(gdstk.Reference(cell, (left, um(ry))))
        facing = it.height - M3_EDGE
        for _, (px, py) in it.pins():
            x = x0_nm + it.x + px
            # A latch's D and PRECHN stop inside the row: their columns are free to its edge.
            if py < facing - 20:
                lo, hi = py, facing
                if flipped:
                    lo, hi = it.height - hi, it.height - lo
                rect(block, (um(x - 9), um(ry + lo), um(x + 9), um(ry + hi)), M3)
    for c, ch in enumerate(channels):
        for net, track in ch.tracks.items():
            ty = ch.y0 + track * TRACK
            lo, hi = ch.spans[net]
            rect(block, (um(lo), um(ty - 12), um(hi), um(ty + 12)), M4)
            for x, side in ch.pins[net]:
                if side == "lo":
                    rect(block, (um(x - 9), um(ch.bottom - M3_EDGE - 10), um(x + 9), um(ty)), M3)
                else:
                    rect(block, (um(x - 9), um(ty), um(x + 9), um(ch.top + M3_EDGE + 10)), M3)
                block.add(gdstk.Reference(via34, (um(x), um(ty))))
            if edge_channel.get(net) == c:
                block.add(gdstk.Label(net, (um(hi - 10), um(ty)), layer=M4, texttype=PIN_TEXTTYPE))
    for net, x, lo, hi in risers:
        ys = [channels[c].y0 + channels[c].tracks[net] * TRACK for c in range(max(lo, 0), min(hi, top_edge - 1) + 1)
              if net in channels[c].tracks]  # fmt: skip
        for ty in ys:
            block.add(gdstk.Reference(via45, (um(x), um(ty))))
        y_lo = 0 if lo < 0 else min(ys) - 23
        y_hi = height if hi >= top_edge else max(ys) + 23
        rect(block, (um(x - 12), um(y_lo), um(x + 12), um(y_hi)), M5)
    for t, x in placed_targets:
        if "bottom" in t.edges:
            block.add(gdstk.Label(t.net, (x, um(5)), layer=M5, texttype=PIN_TEXTTYPE))
        if "top" in t.edges:
            block.add(gdstk.Label(t.net, (x, um(height - 5)), layer=M5, texttype=PIN_TEXTTYPE))
    rect(block, (x0, 0, x1, um(height)), BOUNDARY)

    pins = tuple(dict.fromkeys([*sorted(edge_channel), *by_net, "VDD", "VSS"]))
    lines = []
    seen = set()
    for it in items:
        if it.name in seen:
            continue
        seen.add(it.name)
        if it.latch:
            lines.append(it.spec.netlist(it.name).replace("\n.END\n", "\n").rstrip())
        else:
            lines += _row_cdl(replace(it.spec, name=it.name))
    lines.append(f".SUBCKT {name} {' '.join(pins)}")
    for k, it in enumerate(items):
        nets = " ".join(it.nets.get(p, p) for p in it.spec.pins)
        lines.append(f"X{k} {nets} {it.name}")
    lines += [f".ENDS {name}", ".END", ""]
    trunks: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for ch in channels:
        for net, track in ch.tracks.items():
            trunks[net].append((um(ch.y0 + track * TRACK), *(um(v) for v in ch.spans[net])))
    riser_xs: dict[str, list[float]] = defaultdict(list)
    for net, x, _, _ in risers:
        riser_xs[net].append(um(x))
    return ControlEnd(block, items, um(height), "\n".join(lines), pins, placed_targets, dict(trunks), dict(riser_xs))


def _to_um(item: Item, library: Any) -> Any:
    """`item`'s row, drawn in nm by its builder and read back into `library` in um."""
    import gdspy

    gdstk = require_gdstk()
    for cell in library.cells:
        if cell.name == item.name:
            return cell
    nm = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    previous = gdspy.current_library
    gdspy.current_library = nm
    try:
        if item.latch:
            core = build_rom_address_latch_row(item.spec, name=f"{item.name}_core", lib=nm)
            cell = nm.new_cell(item.name)
            cell.add(gdspy.CellReference(core))
            # The pins on the row's own cell: LVS flattens the core, and its
            # latches, all alike, are told apart only by their pins' names.
            for lb in core.labels:
                cell.add(gdspy.Label(lb.text, lb.position, layer=lb.layer, texttype=lb.texttype))
            x = item.spec.width
            for kind, cpp in (("tap", LATCH_TAP_CPP),):
                support = build_row_support(RowSupportSpec(stack=item.spec.stack, kind=kind, width_cpp=cpp),
                                            draw_pin_labels=False)  # fmt: skip
                for (layer, datatype), shapes in support.get_polygons(by_spec=True).items():
                    for points in shapes:
                        cell.add(gdspy.Polygon(points + (x, 0), layer=layer, datatype=datatype))
                x += cpp * GATE_PITCH
        else:
            build_gate_row(item.spec, name=item.name, lib=nm)
    finally:
        gdspy.current_library = previous
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "row.gds"
        nm.write_gds(str(path))
        um = gdstk.read_gds(str(path), unit=1e-6)
    have = {c.name for c in library.cells}
    for cell in um.cells:
        if cell.name not in have:
            library.add(cell)
    return next(c for c in library.cells if c.name == item.name)
