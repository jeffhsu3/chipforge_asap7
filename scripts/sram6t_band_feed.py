"""Resistance of a 6T macro's centre-band wiring on one net, from its drivers to the stacks.

    python scripts/sram6t_band_feed.py MACRO.gds [NET] [--source X,Y]

The net (``PRECHN`` by default) is traced over M2 to M5 in the macro's centre
band from the band's own labels on it, which are the pins the stacks take it
from.  Every wire is cut where a via or another wire of its layer meets it; a
piece between two cuts is the layer's sheet resistance times its length over
its width, and a via is the stack's figure (`verification/stack.py`).  The
network is solved for the drop from the drivers to the pins of the stack on
each side, the current shared equally among the pins.

The drivers are the net's M2 bars at least 1 um long that M3 columns tap in
three places or more: the output bars of a ``PRECHN`` driver row
(`sram6t.periphery.driver_row`; `MacroSpec.prechn_feed_ohm`,
`PRECHN_FEED_OHM`).  A macro without such rows has one driver among the
controller's gates, found as the net's M2 bars over three V1 or more, a
gate's drain bar; ``--source`` names an M3 column instead, um in the band's
frame.

Wires are taken as their bounding boxes, so this is for the band's Manhattan
metal, and it stops at the band: the lines up the stacks are the timing
model's ladders.
"""

from __future__ import annotations

import bisect
import sys
from itertools import pairwise

import gdstk
import numpy as np

from chipforge_asap7.layout.layers import LAYERS
from chipforge_asap7.verification.stack import STACK_CONDUCTORS, wire_ohm_per_um

METALS = ("M2", "M3", "M4", "M5")
VIAS = {"V2": ("M2", "M3"), "V3": ("M3", "M4"), "V4": ("M4", "M5")}
BAR_NM, BAR_TAPS = 1000, 3
DRAIN_V1 = 3  # V1 under a gate's output bar; an input track has one a gate
JOIN_OHM = 1e-3  # two shapes of one layer that touch


def main(argv: list[str]) -> None:
    args = [a for a in argv if not a.startswith("--")]
    source = None
    if "--source" in argv:
        source = tuple(1000 * float(v) for v in argv[argv.index("--source") + 1].split(","))
        args.remove(argv[argv.index("--source") + 1])
    name = args[1] if len(args) > 1 else "PRECHN"
    library = gdstk.read_gds(args[0])
    top = next(c for c in library.top_level() if isinstance(c, gdstk.Cell) and c.name.startswith("sram6t_"))
    band = next(r.cell for r in top.references if r.cell.name.startswith("sram6t_centre"))

    shapes: dict[str, list[tuple[float, ...]]] = {}  # each a box, nm: x0, y0, x1, y1
    for key in (*METALS, *VIAS, "V1"):
        spec = (LAYERS[key]["layer"], LAYERS[key]["datatype"])
        polygons = band.get_polygons(apply_repetitions=True, include_paths=True, depth=None, layer=spec[0], datatype=spec[1])
        shapes[key] = [tuple(round(1000 * v, 1) for v in (*p.bounding_box()[0], *p.bounding_box()[1])) for p in polygons]
    index = {}
    for key, boxes in shapes.items():
        order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
        index[key] = (order, [boxes[i][0] for i in order], max((b[2] - b[0] for b in boxes), default=0))

    def touching(key, box):
        order, lefts, widest = index[key]
        for j in range(bisect.bisect_left(lefts, box[0] - widest - 0.1), bisect.bisect_right(lefts, box[2] + 0.1)):
            b = shapes[key][order[j]]
            if b[0] <= box[2] and b[2] >= box[0] and b[1] <= box[3] and b[3] >= box[1]:
                yield order[j]

    # The net: flood from the band's labels over touching metal and through vias.
    layer_of = {LAYERS[k]["layer"]: k for k in METALS}
    pins = [(1000 * t.origin[0], 1000 * t.origin[1], layer_of[t.layer]) for t in band.labels if t.text == name]
    if not pins:
        raise SystemExit(f"the band has no label {name}")
    up = {lower: (via, upper) for via, (lower, upper) in VIAS.items()}
    down = {upper: (via, lower) for via, (lower, upper) in VIAS.items()}
    net, todo = set(), [(k, i) for x, y, k in pins for i in touching(k, (x, y, x, y))]
    while todo:
        key, i = at = todo.pop()
        if at in net:
            continue
        net.add(at)
        todo += [(key, j) for j in touching(key, shapes[key][i]) if (key, j) not in net]
        for table in (up, down):
            if key in table:
                via, other = table[key]
                for v in touching(via, shapes[key][i]):
                    net.add((via, v))
                    todo += [(other, j) for j in touching(other, shapes[via][v]) if (other, j) not in net]

    # The network: a node wherever something meets a wire, along its long axis.
    cuts: dict[tuple[str, int], list[tuple[float, int]]] = {at: [] for at in net if at[0] in METALS}
    count = 0

    def axis(box):
        return 0 if box[2] - box[0] >= box[3] - box[1] else 1

    def node(at, where):
        nonlocal count
        along = where[axis(shapes[at[0]][at[1]])]
        for c, n in cuts[at]:
            if abs(c - along) < 0.5:
                return n
        cuts[at].append((along, count))
        count += 1
        return count - 1

    def node_at(key, x, y):
        for i in touching(key, (x, y, x, y)):
            if (key, i) in net:
                return node((key, i), (x, y))
        raise SystemExit(f"{name} has no {key} at ({x / 1000:.3f}, {y / 1000:.3f})")

    edges = []
    for key, i in list(cuts):
        a = shapes[key][i]
        for j in touching(key, a):
            if j > i and (key, j) in net:
                b = shapes[key][j]
                mid = ((max(a[0], b[0]) + min(a[2], b[2])) / 2, (max(a[1], b[1]) + min(a[3], b[3])) / 2)
                edges.append((node((key, i), mid), node((key, j), mid), JOIN_OHM))
    ohm = {c.name: c for c in STACK_CONDUCTORS}
    bars: dict[tuple[str, int], list[int]] = {}
    drains: dict[tuple[str, int], list[int]] = {}  # an output bar's nodes at its V2s
    for via, (lower, upper) in VIAS.items():
        for _, v in [at for at in net if at[0] == via]:
            box = shapes[via][v]
            lows = [(lower, j) for j in touching(lower, box) if (lower, j) in net]
            ups = [(upper, j) for j in touching(upper, box) if (upper, j) in net]
            if lows and ups:
                mid = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                low = node(lows[0], mid)
                edges.append((low, node(ups[0], mid), ohm[lower].via_resistance_ohm))
                bar = shapes[lower][lows[0][1]]
                if via == "V2" and bar[2] - bar[0] >= BAR_NM:
                    bars.setdefault(lows[0], []).append(low)
                if via == "V2" and sum(1 for _ in touching("V1", bar)) >= DRAIN_V1:
                    drains.setdefault(lows[0], []).append(low)
    sinks = {(x, y): node_at(k, x, y) for x, y, k in pins}
    drivers = [(f"the M3 column at ({source[0] / 1000:.3f}, {source[1] / 1000:.3f})", None, [node_at("M3", *source)])] if source else [
        (f"the row at y {shapes['M2'][at[1]][1] / 1000:.3f} um ({len(taps)} taps)", (shapes["M2"][at[1]][1] + shapes["M2"][at[1]][3]) / 2, taps)
        for at, taps in sorted(bars.items(), key=lambda kv: shapes["M2"][kv[0][1]][1]) if len(taps) >= BAR_TAPS
    ]  # fmt: skip
    if not drivers:  # no rows: the gates whose output bars the net holds
        drivers = [
            (f"the gate at ({(shapes['M2'][at[1]][0] + shapes['M2'][at[1]][2]) / 2000:.3f}, {shapes['M2'][at[1]][1] / 1000:.3f}) um", None, on)
            for at, on in sorted(drains.items(), key=lambda kv: shapes["M2"][kv[0][1]][1])
        ]  # fmt: skip
    if not drivers:
        raise SystemExit(f"{name}: no driver found in the band: give its M3 output column with --source X,Y")
    for (key, i), on in cuts.items():
        box = shapes[key][i]
        width = min(box[2] - box[0], box[3] - box[1])
        on.sort()
        edges += [(a, b, max(wire_ohm_per_um(key, width) * (cb - ca) / 1000, JOIN_OHM)) for (ca, a), (cb, b) in pairwise(on)]
    conductance = np.zeros((count, count))
    for a, b, r in edges:
        conductance[a, a] += 1 / r
        conductance[b, b] += 1 / r
        conductance[a, b] -= 1 / r
        conductance[b, a] -= 1 / r

    def drop(sources: list[int], to: list[int]) -> float:
        """Ohms from `sources` to `to`, each set sharing the current equally."""
        current = np.zeros(count)
        for n in sources:
            current[n] += 1 / len(sources)
        for n in to:
            current[n] -= 1 / len(to)
        keep = [n for n in range(count) if n != to[0]]
        volts = np.zeros(count)
        volts[keep] = np.linalg.lstsq(conductance[np.ix_(keep, keep)], current[keep], rcond=None)[0]
        return float(np.mean(volts[sources]) - np.mean(volts[to]))

    middle = (min(y for _, y in sinks) + max(y for _, y in sinks)) / 2
    print(f"{top.name} {name}: {len(net)} shapes, {count} nodes, {len(edges)} resistors")
    for label, y, taps in drivers:
        for side in ("upper", "lower"):
            if y is not None and (y > middle) != (side == "upper"):
                continue  # a row feeds the stack on its own side
            to = [n for (_, py), n in sinks.items() if (py > middle) == (side == "upper")]
            print(f"  {label} to the {side} stack's {len(to)} pins: {drop(taps, to):.0f} ohm")


if __name__ == "__main__":
    main(sys.argv[1:])
