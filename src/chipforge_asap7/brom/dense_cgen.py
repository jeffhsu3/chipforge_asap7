"""Dense 432 nm-high CGEN lane with sixteen six-transistor AND2 units.

Two candidate tracks use M2, eight M4 and six M6 over the lane. The M6
candidates descend outside the selector half, joining its unchanged M2 tracks.
This avoids running global candidates through the cells' local M2 wiring.

Every candidate trunk runs outward, from its cell to the selector half, so
each M4 and M6 track is free from the lane's inner end up to the cell it
serves. The parent runs the ``G<k>`` inputs inward on those free stretches
(`DenseLane.m4_free`, `m6_free`); the lifts' M4 jogs all sit on the first M4
track to keep the others clear.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256

from ..devices.row import RowStack
from ..devices.row_support import RowSupportSpec, build_row_support
from ..devices.rowcell import box, draw_frame, draw_rails, label, square
from ..layout.layers import require_gdspy
from .circuit import Circuit
from .dense_bank import ceil_grid
from .dense_cell import build_dense_cell, cell_routes, edge_gap, wall_gap
from .selector import default_selector_plan

#: Reserved M2 input heights (nm from block bottom) for the pitch-matched
#: center-spine block decoder NAND2 (`A` = high predecode, `B` = low predecode).
SPINE_YA = 144
SPINE_YB = 288


@dataclass
class DenseLane:
    cell: object
    width: int
    array_x: int
    outputs: dict
    inputs: dict
    routes: list
    certificates: list = field(default_factory=list)
    #: M4 track index -> largest x an inward trunk on it may reach.
    m4_free: dict = field(default_factory=dict)
    #: M6 track index -> (y, largest x an inward trunk on it may reach).
    m6_free: dict = field(default_factory=dict)
    #: x of every M5 column the lane draws over its row.
    columns: tuple = ()
    #: Slot order of the sixteen candidate cells, by k.
    order: tuple = ()
    #: x of every M4 line end the lane draws on its first track.
    tips: tuple = ()


def lane_order(fins):
    """Cell order along a lane: M2-direct candidates first, then M6, then M4."""
    direct = (0 if fins < 3 else 1, 6)
    upper = [k for k in range(8) if k not in direct]
    return tuple(list(direct) + upper + list(range(8, 16)))


def m4(top, x0, x1, y):
    box(top, "M4", min(x0, x1) - 24, y - 12, max(x0, x1) + 24, y + 12)


def v3(top, x, y):
    box(top, "V3", x - 9, y - 12, x + 9, y + 12)


def v4(top, x, y):
    box(top, "V4", x - 12, y - 12, x + 12, y + 12)


def lift6(top, cx, y4, sx, y6):
    v3(top, cx, y4)
    m4(top, cx, sx, y4)
    v4(top, sx, y4)
    box(top, "M5", sx - 12, min(y4 - 24, y6 - 27), sx + 12, max(y4 + 24, y6 + 27))
    box(top, "V5", sx - 12, y6 - 16, sx + 12, y6 + 16)


def lane_aliases(circuit, members):
    """Canonical candidate cell, including any parallel output fingers."""
    by_name = {d.name: d for d in circuit.devices}
    ds = [by_name[n] for n in members]
    names = {
        "VDD": "VDD",
        "VSS": "VSS",
        ds[0].nodes[1]: "G",
        ds[1].nodes[1]: "SEL",
        ds[4].nodes[0]: "C",
    }
    for d in ds:
        for n in d.nodes:
            if n not in names:
                names[n] = f"n{len(names)}"
    return names


def lane_devices(circuit, members):
    names = lane_aliases(circuit, members)
    ds = {d.name: d for d in circuit.devices}
    return tuple(
        (ds[n].spec.flavor, ds[n].spec.fins, *(names[v] for v in ds[n].nodes[:3]))
        for n in members
    )


def lane_cell(devices, vt, fins, flip):
    tracks = default_selector_plan(fins, vt).tracks
    direct = (0 if fins < 3 else 1, 6)
    select_y = 414 if flip else 18
    reserved = (
        select_y,
        *(432 - tracks[k][1] if flip else tracks[k][1] for k in direct),
    )
    unit, plan = build_dense_cell(
        devices,
        ("G", "SEL", "C"),
        vt=vt,
        reserved_m2=reserved,
        fixed_trunks=(("G", 243),),
    )
    unit.labels.clear()
    tx = dict(plan.trunks)["SEL"]
    cx = dict(plan.trunks)["C"]
    unit.remove_polygons(
        lambda p, l, d: (
            l == 30
            and d == 0
            and (min(p[:, 0]), max(p[:, 0])) in ((tx - 9, tx + 9), (cx - 9, cx + 9))
        )
    )
    for polygon in unit.polygons:
        polygon.polygons = list(polygon.polygons)
    ys = [ty for n, _, _, ty in plan.contacts if n == "SEL"]
    box(unit, "M3", tx - 9, min(select_y, *ys) - 14, tx + 9, max(select_y, *ys) + 14)
    box(unit, "M3", cx - 9, 16, cx + 9, 416)
    unit.name += "_lane_hi" if flip else "_lane_lo"
    return unit, plan


def build_dense_lane(
    fins=2, vt="rvt", *, block=0, columns=0, y_offset=0, cells=None, cell_width=None
):
    """Right-facing lane; mirror the complete half for the left side."""
    gdspy = require_gdspy()
    tracks = default_selector_plan(fins, vt).tracks
    direct = (0 if fins < 3 else 1, 6)
    upper = [k for k in range(8) if k not in direct]
    order = lane_order(fins)
    flip = bool(block % 2)
    c = Circuit("and2", (), fins, vt)
    c.and2("G", "SEL", "C")
    default = tuple((d.spec.flavor, d.spec.fins, *d.nodes[:3]) for d in c.devices)
    cells = cells or (default,) * 16
    cache = {d: lane_cell(d, vt, fins, flip) for d in set(cells)}
    unit_width = (
        max(plan.width for _, plan in cache.values())
        if cell_width is None
        else cell_width
    )
    if any(plan.width > unit_width for _, plan in cache.values()):
        raise ValueError("CGEN cell exceeds assigned lane pitch")
    origin = 432 * block
    lane_width = 16 * unit_width + 324
    array_x = lane_width + 108
    end = array_x + 108 * columns
    from hashlib import sha256

    digest = sha256(repr((cells, unit_width)).encode()).hexdigest()[:8]
    top = gdspy.Cell(
        f"brom_lane_{digest}_{vt}_{block}_{columns}_{y_offset % 64}",
        exclude_from_current=True,
    )
    outputs, inputs, routes = {}, {}, []
    certificates = []
    m4_free, m6_free, columns, tips = {}, {}, [], []
    stack = RowStack(((fins, fins),), vt=vt, band_height=216)
    filler = build_row_support(RowSupportSpec(stack, "filler"), draw_pin_labels=False)
    for slot, k in enumerate(order):
        x = slot * unit_width
        unit, plan = cache[cells[k]]
        certificates.append(
            {
                "unit": f"candidate_{k}",
                "candidate": k,
                "status": plan.placement_status,
                "gate_slot_lower_bound": plan.placement_bound,
                "width_nm": plan.width,
                "slot_width_nm": unit_width,
                "height_nm": 432,
                "devices": cells[k],
                "placement": plan.devices,
                "origin_nm": (x, origin + 432 if flip else origin),
                "mirror_y": flip,
            }
        )
        tx = dict(plan.trunks)["SEL"]
        top.add(
            gdspy.CellReference(
                unit, (x, origin + 432 if flip else origin), x_reflection=flip
            )
        )
        for pad in range(plan.width, unit_width, 108):
            top.add(
                gdspy.CellReference(
                    filler,
                    (x + pad, origin + 432 if flip else origin),
                    x_reflection=flip,
                )
            )

        def transform(p, x=x):
            return x + p[0], origin + 432 - p[1] if flip else origin + p[1]

        for n, metal, a, b in cell_routes(plan, ("G", "SEL", "C")):
            if metal == "M3" and n == "SEL":
                ys = [ty for net, _, _, ty in plan.contacts if net == "SEL"]
                select_y = 414 if flip else 18
                a = (a[0], min(select_y, *ys) - 14)
                b = (b[0], max(select_y, *ys) + 14)
            elif metal == "M3" and n == "C":
                a = (a[0], 16)
                b = (b[0], 416)
            routes.append((f"cell{k}:{n}", metal, transform(a), transform(b)))
        gx = x + 243
        inputs[f"G<{k}>"] = ("M3", gx, origin + 216)
        # Legal join of identical G rails across independently cut logic rows.
        box(top, "M3", gx - 9, origin - 14, gx + 9, origin + 446)
        routes.append((f"cell{k}:G", "M3", (gx, origin - 14), (gx, origin + 446)))
        sx = x + tx
        sy = origin + 18
        square(top, "V2", sx, sy)
        routes.append((f"cell{k}:SEL", "V2", (sx, sy), (sx, sy)))
        cx = x + dict(plan.trunks)["C"]
        _native, y = tracks[k]
        y += origin
        if k in direct:
            square(top, "V2", cx, y)
            box(top, "M2", cx - 19, y - 9, end + 24, y + 9)
            routes.extend(
                [
                    (f"C<{k}>", "M2", (cx, y), (end, y)),
                    (f"C<{k}>", "V2", (cx, y), (cx, y)),
                ]
            )
            outputs[f"C<{k}>"] = ("M2", end, y)
        elif k >= 8:
            v3(top, cx, y)
            m4(top, cx, end, y)
            routes.extend(
                [
                    (f"C<{k}>", "M4", (cx, y), (end, y)),
                    (f"C<{k}>", "V3", (cx, y), (cx, y)),
                ]
            )
            outputs[f"C<{k}>"] = ("M4", end, y)
            # An inward trunk ends a lattice step short of this candidate.
            m4_free[k - 8] = cx - 72
        else:
            j = upper.index(k)
            y6 = 16 + ceil_grid(origin + y_offset, 64) - y_offset + 64 * j
            y4 = origin + 60
            sx = ceil_grid(cx - 12, 48) + 12
            lift6(top, cx, y4, sx, y6)
            rx = ceil_grid(end + 120, 48) + 12 + 96 * j
            box(top, "M6", sx - 24, y6 - 16, rx + 24, y6 + 16)
            lift6(top, rx, y4, rx, y6)
            m6_free[j] = (y6, sx - 72)
            columns += [sx, rx]
            tips += [min(cx, sx) - 24, max(cx, sx) + 24, rx - 24, rx + 24]
            box(top, "M3", rx - 9, min(y, y4) - 17, rx + 9, max(y, y4) + 17)
            square(top, "V2", rx, y)
            box(top, "M2", end - 24, y - 9, rx + 19, y + 9)
            routes += [
                (f"C<{k}>", "M6", (sx, y6), (rx, y6)),
                (f"C<{k}>", "M2", (end, y), (rx, y)),
            ]
            for a, b, z in ((cx, sx, y4), (rx, rx, y4)):
                routes += [
                    (f"C<{k}>", "V3", (a, z), (a, z)),
                    (f"C<{k}>", "M4", (a, z), (b, z)),
                    (f"C<{k}>", "V4", (b, z), (b, z)),
                    (f"C<{k}>", "M5", (b, z), (b, y6)),
                    (f"C<{k}>", "V5", (b, y6), (b, y6)),
                ]
            routes += [
                (f"C<{k}>", "M3", (rx, y4), (rx, y)),
                (f"C<{k}>", "V2", (rx, y), (rx, y)),
            ]
            outputs[f"C<{k}>"] = ("M2", end, y)
    sy = origin + 18
    box(top, "M2", 0, sy - 9, 16 * unit_width, sy + 9)
    inputs["SEL"] = ("M2", 24, sy)
    routes.append(("SEL", "M2", (0, sy), (16 * unit_width, sy)))
    cache = {}
    stack = RowStack(((fins, fins),), vt=vt, band_height=216)
    for i, kind in enumerate(("filler", "tap", "filler")):
        if kind not in cache:
            cache[kind] = build_row_support(
                RowSupportSpec(stack, kind), draw_pin_labels=False
            )
        top.add(
            gdspy.CellReference(
                cache[kind],
                (16 * unit_width + 108 * i, origin + 432 if flip else origin),
                x_reflection=flip,
            )
        )
    inputs["VSS"] = ("M1", lane_width - 54, origin + 432 if flip else origin)
    inputs["VDD"] = ("M1", lane_width - 54, origin if flip else origin + 432)
    for net, (metal, x, y) in {**inputs, **outputs}.items():
        label(top, net, metal, (x, y))
    width = ceil_grid(end + 768, 108)
    box(top, "BOUNDARY", 0, origin - 27, width, origin + 459)
    return DenseLane(
        top,
        width,
        array_x,
        outputs,
        inputs,
        routes,
        certificates,
        m4_free,
        m6_free,
        tuple(columns),
        order,
        tuple(tips),
    )


def dual_lane_slots(fins):
    """Return ``(direct_m2, upper_m6, pairs)`` for the compact dual-NOR2 lane.

    ``k = 0`` is hardwired to ``VSS`` at the array's source rail (0 devices).
    ``k = 1..14`` are paired into seven ``324 nm`` shared-``SELB`` dual-NOR2
    cells, and ``k = 15`` is a ``2T`` inverter at the outer end. Every M6-lifted
    candidate sits in its own slot strictly left of ``k = 8``/``k = 9`` so
    ``lift6`` jogs on ``y4 = 60`` never collide with outward M4 trunks.
    """
    if fins < 3:
        direct = (6, 7)
        upper = (1, 2, 3, 4, 5)
        pairs = ((6, 1), (7, 2), (3, 10), (4, 11), (5, 12), (9, 8), (13, 14))
    else:
        direct = (1, 7)
        upper = (2, 3, 4, 5, 6)
        pairs = ((1, 2), (7, 3), (4, 10), (5, 11), (6, 12), (9, 8), (13, 14))
    return direct, upper, pairs


def dual_pair_devices(fins, *, p_fins=None, n_fins=None):
    """Canonical 8-transistor shared-``SELB`` dual-NOR2 device tuple."""
    pf = fins if p_fins is None else p_fins
    nf = fins if n_fins is None else n_fins
    return (
        ("p", pf, "m1", "GL", "VDD"),
        ("p", pf, "CL", "SELB", "m1"),
        ("n", nf, "CL", "SELB", "VSS"),
        ("n", nf, "CL", "GL", "VSS"),
        ("p", pf, "m2", "GR", "VDD"),
        ("p", pf, "CR", "SELB", "m2"),
        ("n", nf, "CR", "SELB", "VSS"),
        ("n", nf, "CR", "GR", "VSS"),
    )


def dual_pair_devices_from_circuit(circuit, members, *, by_name=None):
    """Canonical device tuple for a dual-NOR2 pair read directly from ``circuit``."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    names = dual_pair_aliases(circuit, members, by_name=by_name)
    return tuple(
        (
            by_name[n].spec.flavor,
            by_name[n].spec.fins,
            *(names[v] for v in by_name[n].nodes[:3]),
        )
        for n in members
    )


def dual_pair_aliases(circuit, members, *, by_name=None):
    """Map circuit net names of a dual-NOR2 pair group to canonical names."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    ds = [by_name[n] for n in members]
    names = {
        "VDD": "VDD",
        "VSS": "VSS",
        ds[0].nodes[1]: "GL",
        ds[1].nodes[1]: "SELB",
        ds[1].nodes[0]: "CL",
        ds[0].nodes[0]: "m1",
        ds[4].nodes[1]: "GR",
        ds[5].nodes[0]: "CR",
        ds[4].nodes[0]: "m2",
    }
    for d in ds:
        for n in d.nodes:
            if n not in names:
                names[n] = f"n{len(names)}"
    return names


def dual_inv_aliases(circuit, members, *, by_name=None):
    """Map circuit net names of a ``k = 15`` inverter (1+ fingers) to canonical."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    ds = [by_name[n] for n in members]
    return {
        "VDD": "VDD",
        "VSS": "VSS",
        ds[0].nodes[1]: "SELB",
        ds[0].nodes[0]: "C",
    }


def dual_inv_devices(circuit, members, *, by_name=None):
    """Canonical device tuple for a ``k = 15`` inverter, including parallel fingers."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    names = dual_inv_aliases(circuit, members, by_name=by_name)
    return tuple(
        (
            by_name[n].spec.flavor,
            by_name[n].spec.fins,
            *(names[v] for v in by_name[n].nodes[:3]),
        )
        for n in members
    )


def spine_nand_aliases(circuit, members, *, by_name=None):
    """Map circuit net names of a center-spine ``NAND2`` (1x or 2x) to canonical."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    ds = [by_name[n] for n in members]
    names = {
        "VDD": "VDD",
        "VSS": "VSS",
        ds[0].nodes[1]: "A",
        ds[1].nodes[1]: "B",
        ds[0].nodes[0]: "Y",
    }
    for i in range(0, len(ds), 4):
        mid = ds[i + 2].nodes[2]
        if mid not in names:
            names[mid] = f"m{len(names) - 5}"
    return names


def spine_nand_devices(circuit, members, *, by_name=None):
    """Canonical device tuple for a center-spine ``NAND2`` (1x or 2x)."""
    if by_name is None:
        by_name = {d.name: d for d in circuit.devices}
    names = spine_nand_aliases(circuit, members, by_name=by_name)
    return tuple(
        (
            by_name[n].spec.flavor,
            by_name[n].spec.fins,
            *(names[v] for v in by_name[n].nodes[:3]),
        )
        for n in members
    )


@lru_cache(maxsize=32)
def _spacer54(fins, vt):
    gdspy = require_gdspy()
    stack = RowStack(((fins, fins),), vt=vt, band_height=216)
    cell = gdspy.Cell(f"brom_cgen_sp54_f{fins}_{vt}", exclude_from_current=True)
    draw_frame(cell, stack, 54, vt)
    draw_rails(cell, stack, 54)
    return cell


@lru_cache(maxsize=64)
def dual_pair_cell(fins, vt, flip, pair_devices=None):
    """Reusable ``324 nm`` shared-``SELB`` dual-NOR2 CGEN cell."""
    tracks = default_selector_plan(fins, vt).tracks
    direct = dual_lane_slots(fins)[0]
    select_y = 414 if flip else 18
    reserved = (
        select_y,
        *(432 - tracks[k][1] if flip else tracks[k][1] for k in direct),
    )
    devices = dual_pair_devices(fins) if pair_devices is None else pair_devices
    unit, plan = build_dense_cell(
        devices,
        ("GL", "GR", "SELB", "CL", "CR"),
        vt=vt,
        reserved_m2=reserved,
        fixed_trunks=(("GL", 81), ("GR", 189)),
        share=True,
        abut_y=True,
    )
    unit.labels.clear()
    tr = dict(plan.trunks)
    tx = tr["SELB"]
    cxs = (tr["CL"], tr["CR"])
    spans = {(tx - 9, tx + 9), *((cx - 9, cx + 9) for cx in cxs)}
    unit.remove_polygons(
        lambda p, l, d, spans=spans: l == 30
        and d == 0
        and (min(p[:, 0]), max(p[:, 0])) in spans
    )
    for polygon in unit.polygons:
        polygon.polygons = list(polygon.polygons)
    ys = [ty for n, _, _, ty in plan.contacts if n == "SELB"]
    box(unit, "M3", tx - 9, min(select_y, *ys) - 14, tx + 9, max(select_y, *ys) + 14)
    for cx in cxs:
        box(unit, "M3", cx - 9, 16, cx + 9, 416)
    unit.name += "_dual_hi" if flip else "_dual_lo"
    return unit, plan


@lru_cache(maxsize=64)
def dual_inv_cell(devices, fins, vt, flip):
    """Reusable ``k = 15`` CGEN inverter cell (``162 nm`` 1x or wider resized)."""
    tracks = default_selector_plan(fins, vt).tracks
    direct = dual_lane_slots(fins)[0]
    select_y = 414 if flip else 18
    reserved = (
        select_y,
        *(432 - tracks[k][1] if flip else tracks[k][1] for k in direct),
    )
    unit, plan = build_dense_cell(
        devices,
        ("SELB", "C"),
        vt=vt,
        reserved_m2=reserved,
        share=True,
        abut_y=True,
    )
    unit.labels.clear()
    tr = dict(plan.trunks)
    tx, cx = tr["SELB"], tr["C"]
    spans = {(tx - 9, tx + 9), (cx - 9, cx + 9)}
    unit.remove_polygons(
        lambda p, l, d, spans=spans: l == 30
        and d == 0
        and (min(p[:, 0]), max(p[:, 0])) in spans
    )
    for polygon in unit.polygons:
        polygon.polygons = list(polygon.polygons)
    ys = [ty for n, _, _, ty in plan.contacts if n == "SELB"]
    box(unit, "M3", tx - 9, min(select_y, *ys) - 14, tx + 9, max(select_y, *ys) + 14)
    box(unit, "M3", cx - 9, 16, cx + 9, 416)
    unit.name += "_dinv_hi" if flip else "_dinv_lo"
    return unit, plan


@lru_cache(maxsize=64)
def spine_nand_cell(devices, fins, vt, flip):
    """Pitch-matched center-spine block decoder ``NAND2`` (``162 nm`` 1x / ``270 nm`` 2x)."""
    select_y = 414 if flip else 18
    reserved = (
        select_y,
        432 - SPINE_YA if flip else SPINE_YA,
        432 - SPINE_YB if flip else SPINE_YB,
    )
    unit, plan = build_dense_cell(
        devices,
        ("A", "B", "Y"),
        vt=vt,
        reserved_m2=reserved,
        fixed_trunks=(("A", 81), ("B", 27)),
        share=True,
        abut_y=True,
    )
    unit.labels.clear()
    tr = dict(plan.trunks)
    ty, ta, tb = tr["Y"], tr["A"], tr["B"]
    spans = {(ty - 9, ty + 9), (ta - 9, ta + 9), (tb - 9, tb + 9)}
    unit.remove_polygons(
        lambda p, l, d, spans=spans: l == 30
        and d == 0
        and (min(p[:, 0]), max(p[:, 0])) in spans
    )
    for polygon in unit.polygons:
        polygon.polygons = list(polygon.polygons)
    ys = [cy for n, _, _, cy in plan.contacts if n == "Y"]
    box(unit, "M3", ty - 9, min(select_y, *ys) - 14, ty + 9, max(select_y, *ys) + 14)
    for ax in (ta, tb):
        box(unit, "M3", ax - 9, 16, ax + 9, 416)
    unit.name += "_spine_hi" if flip else "_spine_lo"
    return unit, plan


def dual_inv_slot_width(inv_variants, fins, vt, blocks, *, pair_devices=None):
    """Uniform 108 nm-aligned slot width for ``k = 15`` across all blocks/sides."""
    need = 216
    for flip in range(min(blocks, 2)):
        _, pp = dual_pair_cell(fins, vt, bool(flip), pair_devices)
        for ds in inv_variants:
            _, pi = dual_inv_cell(ds, fins, vt, bool(flip))
            lp = edge_gap(pp.edges[1], pi.edges[0])[0]
            rp = wall_gap(pi.edges[1])
            need = max(need, ceil_grid(lp + pi.width + rp, 108))
    return need


def build_dual_dense_lane(
    fins=2,
    vt="rvt",
    *,
    block=0,
    columns=0,
    y_offset=0,
    inv_devices=None,
    inv_slot_width=None,
    origin=None,
    pair_devices=None,
):
    """Compact shared-abstract dual-NOR2 CGEN lane (right-facing; mirror for left)."""
    gdspy = require_gdspy()
    tracks = default_selector_plan(fins, vt).tracks
    direct, upper, pairs = dual_lane_slots(fins)
    origin = 432 * block if origin is None else origin
    if origin % 432:
        raise ValueError("CGEN lane origin must be a 432 nm multiple")
    flip = bool((origin // 432) % 2)
    eff_pair_devices = dual_pair_devices(fins) if pair_devices is None else pair_devices
    pair_unit, pair_plan = dual_pair_cell(fins, vt, flip, pair_devices)
    if inv_devices is None:
        inv_devices = (
            ("p", fins, "C", "SELB", "VDD"),
            ("n", fins, "C", "SELB", "VSS"),
        )
    inv_unit, inv_plan = dual_inv_cell(inv_devices, fins, vt, flip)
    lp = edge_gap(pair_plan.edges[1], inv_plan.edges[0])[0]
    rp = wall_gap(inv_plan.edges[1])
    if inv_slot_width is None:
        inv_slot_width = ceil_grid(lp + inv_plan.width + rp, 108)
    if lp + inv_plan.width + rp > inv_slot_width:
        raise ValueError("k=15 CGEN inverter exceeds assigned slot width")
    pair_width = pair_plan.width
    cells_width = len(pairs) * pair_width + inv_slot_width
    lane_width = cells_width + 324
    array_x = lane_width + 108
    end = array_x + 108 * columns
    digest_base = (
        (fins, vt, inv_devices, inv_slot_width)
        if pair_devices is None
        else (fins, vt, inv_devices, inv_slot_width, pair_devices)
    )
    digest_key = (
        digest_base
        if origin == 432 * block
        else (*digest_base, origin)
    )
    digest = sha256(repr(digest_key).encode()).hexdigest()[:8]
    top = gdspy.Cell(
        f"brom_dlane_{digest}_{vt}_{block}_{columns}_{y_offset % 64}",
        exclude_from_current=True,
    )
    outputs, inputs, routes = {}, {}, []
    certificates = []
    m4_free, m6_free, cols, tips = {}, {}, [], []
    stack = RowStack(((fins, fins),), vt=vt, band_height=216)
    filler = build_row_support(RowSupportSpec(stack, "filler"), draw_pin_labels=False)
    spacer = _spacer54(fins, vt)
    sy = origin + 18

    def route_candidate(k, cx):
        _native, y = tracks[k]
        y += origin
        if k in direct:
            square(top, "V2", cx, y)
            box(top, "M2", cx - 19, y - 9, end + 24, y + 9)
            routes.extend(
                [
                    (f"C<{k}>", "M2", (cx, y), (end, y)),
                    (f"C<{k}>", "V2", (cx, y), (cx, y)),
                ]
            )
            outputs[f"C<{k}>"] = ("M2", end, y)
        elif k >= 8:
            v3(top, cx, y)
            m4(top, cx, end, y)
            routes.extend(
                [
                    (f"C<{k}>", "M4", (cx, y), (end, y)),
                    (f"C<{k}>", "V3", (cx, y), (cx, y)),
                ]
            )
            outputs[f"C<{k}>"] = ("M4", end, y)
            m4_free[k - 8] = cx - 72
        else:
            j = upper.index(k)
            y6 = 16 + ceil_grid(origin + y_offset, 64) - y_offset + 64 * j
            y4 = origin + 60
            sx = ceil_grid(cx - 12, 48) + 12
            lift6(top, cx, y4, sx, y6)
            rx = ceil_grid(end + 120, 48) + 12 + 96 * j
            box(top, "M6", sx - 24, y6 - 16, rx + 24, y6 + 16)
            lift6(top, rx, y4, rx, y6)
            m6_free[j] = (y6, sx - 72)
            cols.extend((sx, rx))
            tips.extend((min(cx, sx) - 24, max(cx, sx) + 24, rx - 24, rx + 24))
            box(top, "M3", rx - 9, min(y, y4) - 17, rx + 9, max(y, y4) + 17)
            square(top, "V2", rx, y)
            box(top, "M2", end - 24, y - 9, rx + 19, y + 9)
            routes.extend(
                [
                    (f"C<{k}>", "M6", (sx, y6), (rx, y6)),
                    (f"C<{k}>", "M2", (end, y), (rx, y)),
                ]
            )
            for a, b, z in ((cx, sx, y4), (rx, rx, y4)):
                routes.extend(
                    [
                        (f"C<{k}>", "V3", (a, z), (a, z)),
                        (f"C<{k}>", "M4", (a, z), (b, z)),
                        (f"C<{k}>", "V4", (b, z), (b, z)),
                        (f"C<{k}>", "M5", (b, z), (b, y6)),
                        (f"C<{k}>", "V5", (b, y6), (b, y6)),
                    ]
                )
            routes.extend(
                [
                    (f"C<{k}>", "M3", (rx, y4), (rx, y)),
                    (f"C<{k}>", "V2", (rx, y), (rx, y)),
                ]
            )
            outputs[f"C<{k}>"] = ("M2", end, y)

    pair_trunks = dict(pair_plan.trunks)
    pair_sel_ys = [ty for n, _, _, ty in pair_plan.contacts if n == "SELB"]
    pair_sel_y = 414 if flip else 18
    for slot, (kl, kr) in enumerate(pairs):
        x = slot * pair_width
        certificates.append(
            {
                "unit": f"pair_{slot}",
                "slot": slot,
                "candidates": (kl, kr),
                "status": pair_plan.placement_status,
                "gate_slot_lower_bound": pair_plan.placement_bound,
                "width_nm": pair_plan.width,
                "slot_width_nm": pair_width,
                "height_nm": 432,
                "devices": eff_pair_devices,
                "placement": pair_plan.devices,
                "origin_nm": (x, origin + 432 if flip else origin),
                "mirror_y": flip,
            }
        )
        top.add(
            gdspy.CellReference(
                pair_unit, (x, origin + 432 if flip else origin), x_reflection=flip
            )
        )

        def transform(p, x=x):
            return x + p[0], origin + 432 - p[1] if flip else origin + p[1]

        for n, metal, a, b in cell_routes(
            pair_plan, ("GL", "GR", "SELB", "CL", "CR")
        ):
            if metal == "M3" and n == "SELB":
                a = (a[0], min(pair_sel_y, *pair_sel_ys) - 14)
                b = (b[0], max(pair_sel_y, *pair_sel_ys) + 14)
            elif metal == "M3" and n in ("CL", "CR"):
                a = (a[0], 16)
                b = (b[0], 416)
            routes.append((f"pair{slot}:{n}", metal, transform(a), transform(b)))
        for k, canon, gx in ((kl, "GL", x + 81), (kr, "GR", x + 189)):
            inputs[f"GB<{k}>"] = ("M3", gx, origin + 216)
            box(top, "M3", gx - 9, origin - 14, gx + 9, origin + 446)
            routes.append(
                (f"pair{slot}:{canon}", "M3", (gx, origin - 14), (gx, origin + 446))
            )
        sx = x + pair_trunks["SELB"]
        square(top, "V2", sx, sy)
        routes.append((f"pair{slot}:SELB", "V2", (sx, sy), (sx, sy)))
        route_candidate(kl, x + pair_trunks["CL"])
        route_candidate(kr, x + pair_trunks["CR"])

    # Slot 7: k = 15 inverter with legal edge spacers up to inv_slot_width.
    slot_x = len(pairs) * pair_width
    for dx in range(0, lp, 54):
        top.add(
            gdspy.CellReference(
                spacer,
                (slot_x + dx, origin + 432 if flip else origin),
                x_reflection=flip,
            )
        )
    inv_x = slot_x + lp
    certificates.append(
        {
            "unit": "candidate_15",
            "candidate": 15,
            "status": inv_plan.placement_status,
            "gate_slot_lower_bound": inv_plan.placement_bound,
            "width_nm": inv_plan.width,
            "slot_width_nm": inv_slot_width,
            "height_nm": 432,
            "devices": inv_devices,
            "placement": inv_plan.devices,
            "origin_nm": (inv_x, origin + 432 if flip else origin),
            "mirror_y": flip,
        }
    )
    top.add(
        gdspy.CellReference(
            inv_unit, (inv_x, origin + 432 if flip else origin), x_reflection=flip
        )
    )
    pad_x = inv_x + inv_plan.width
    while pad_x + 108 <= cells_width:
        top.add(
            gdspy.CellReference(
                filler,
                (pad_x, origin + 432 if flip else origin),
                x_reflection=flip,
            )
        )
        pad_x += 108
    while pad_x < cells_width:
        top.add(
            gdspy.CellReference(
                spacer,
                (pad_x, origin + 432 if flip else origin),
                x_reflection=flip,
            )
        )
        pad_x += 54

    inv_trunks = dict(inv_plan.trunks)
    inv_sel_ys = [ty for n, _, _, ty in inv_plan.contacts if n == "SELB"]
    for n, metal, a, b in cell_routes(inv_plan, ("SELB", "C")):
        if metal == "M3" and n == "SELB":
            a = (a[0], min(pair_sel_y, *inv_sel_ys) - 14)
            b = (b[0], max(pair_sel_y, *inv_sel_ys) + 14)
        elif metal == "M3" and n == "C":
            a = (a[0], 16)
            b = (b[0], 416)
        pa = (inv_x + a[0], origin + 432 - a[1] if flip else origin + a[1])
        pb = (inv_x + b[0], origin + 432 - b[1] if flip else origin + b[1])
        routes.append((f"inv15:{n}", metal, pa, pb))
    sx = inv_x + inv_trunks["SELB"]
    square(top, "V2", sx, sy)
    routes.append(("inv15:SELB", "V2", (sx, sy), (sx, sy)))
    route_candidate(15, inv_x + inv_trunks["C"])

    # Sixth M6 track is completely free across the lane (only 5 upper M6 tracks).
    y6_free = 16 + ceil_grid(origin + y_offset, 64) - y_offset + 64 * 5
    m6_free[5] = (y6_free, cells_width)

    # Hardwire k = 0 selector M2 track to the array's col=0 VSS M1 rail via V1.
    y0 = origin + tracks[0][1]
    square(top, "V1", array_x, y0)
    routes.append(("VSS", "V1", (array_x, y0), (array_x, y0)))

    # Shared SELB M2 rail across the lane.
    box(top, "M2", 0, sy - 9, cells_width, sy + 9)
    inputs["SELB"] = ("M2", 24, sy)
    routes.append(("SELB", "M2", (0, sy), (cells_width, sy)))

    support_cache = {}
    for i, kind in enumerate(("filler", "tap", "filler")):
        if kind not in support_cache:
            support_cache[kind] = build_row_support(
                RowSupportSpec(stack, kind), draw_pin_labels=False
            )
        top.add(
            gdspy.CellReference(
                support_cache[kind],
                (cells_width + 108 * i, origin + 432 if flip else origin),
                x_reflection=flip,
            )
        )
    inputs["VSS"] = ("M1", lane_width - 54, origin + 432 if flip else origin)
    inputs["VDD"] = ("M1", lane_width - 54, origin if flip else origin + 432)
    for net, (metal, x, y) in {**inputs, **outputs}.items():
        label(top, net, metal, (x, y))
    width = ceil_grid(end + 660, 108)
    box(top, "BOUNDARY", 0, origin - 27, width, origin + 459)
    gb_order = tuple(k for pair in pairs for k in pair)
    return DenseLane(
        top,
        width,
        array_x,
        outputs,
        inputs,
        routes,
        certificates,
        m4_free,
        m6_free,
        tuple(cols),
        gb_order,
        tuple(tips),
    )


def build_dual_dense_mid_tap_row(fins, vt, *, origin, cells_width, gb_xs):
    """432 nm filler+tap pass-through row aligning a CGEN lane with an array mid-tap."""
    if origin % 432:
        raise ValueError("mid-tap row origin must be a 432 nm multiple")
    gdspy = require_gdspy()
    flip = bool((origin // 432) % 2)
    digest = sha256(repr((fins, vt, origin, cells_width, gb_xs)).encode()).hexdigest()[
        :8
    ]
    top = gdspy.Cell(f"brom_dlane_tap_{digest}_{vt}", exclude_from_current=True)
    stack = RowStack(((fins, fins),), vt=vt, band_height=216)
    filler = build_row_support(RowSupportSpec(stack, "filler"), draw_pin_labels=False)
    tap = build_row_support(RowSupportSpec(stack, "tap"), draw_pin_labels=False)
    y_ref = origin + 432 if flip else origin
    for x in range(0, cells_width, 108):
        top.add(gdspy.CellReference(filler, (x, y_ref), x_reflection=flip))
    for i, cell in enumerate((filler, tap, filler)):
        top.add(
            gdspy.CellReference(cell, (cells_width + 108 * i, y_ref), x_reflection=flip)
        )
    routes = []
    for k, gx in gb_xs:
        box(top, "M3", gx - 9, origin - 14, gx + 9, origin + 446)
        routes.append((f"GB<{k}>", "M3", (gx, origin - 14), (gx, origin + 446)))
    return top, routes
