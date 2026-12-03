"""Abutting, alternating CMOS rows with M4-M6 routing over their cells."""

from dataclasses import dataclass, field

from ..devices.finfet import VT_LAYERS
from ..devices.row import RowStack
from ..devices.row_support import RowSupportSpec, build_row_support
from ..devices.rowcell import box, draw_frame, draw_rails, label, square
from ..layout.layers import require_gdspy
from .dense_bank_router import BOTTOM, route_bank, route_header
from .dense_cell import cell_routes, wall_gap
from .dense_place import TAP_PERIOD, TAP_SEGMENT, anchored_rows, unit_gap
from .dense_slices import banded_min_rows, banded_rows, sliced_rows
from .dense_units import dense_units

#: Placement spreads tried in turn for each row count; see `anchored_rows`.
SPREAD = (0.0, 0.5)
#: Row fills tried in turn by the electrical-order fallback at each width.
FILL = (1.0, 0.75, 0.5)
#: Prefer local bit tiles once flat placement has a wide parallel datapath.
SLICE_FIRST_BITS = 64
#: Band fills, and spare rows below the bands, that `banded_rows` tries.
BAND_FILL = (1.0, 0.85, 0.7, 0.55)
BAND_SPARE = 6


def ceil_grid(n, grid):
    return ((int(n) + grid - 1) // grid) * grid


@dataclass
class DenseBank:
    cell: object
    pins: dict
    width: int
    height: int
    units: list
    routes: list
    checkpoints: list
    certificates: list = field(default_factory=list)
    # Port tracks: net -> (y, left end, right end)
    header: dict = field(default_factory=dict)
    # Anchored ports: net -> x of the column the parent joins above the bank
    anchored: dict = field(default_factory=dict)
    routing_certificates: list = field(default_factory=list)
    joint_optimization: list = field(default_factory=list)


def _layout(units, width=None, pad=0):
    """Lay ``units`` out left to right with legal edge spacers and tap gaps.

    ``pad`` (a multiple of 108 nm, which keeps every spacer legal) is added
    between neighbours. With ``width``, stop before the first unit that
    would end past it and return (row, units left over).
    """
    row, end = [], 0
    for k, unit in enumerate(units):
        w = unit.plan.width
        if row:
            x = end + unit_gap(row[-1][0], unit)[0] + pad
        else:
            x = wall_gap(unit.plan.edges[0])
        # Filler/tap/filler slots keep every transistor within 30 um of a
        # body contact even if pin congestion widens a bank substantially.
        if x % TAP_PERIOD + w > TAP_SEGMENT:
            x = ceil_grid(x + 1, TAP_PERIOD)
        if width is not None and row and x + w > width:
            return row, units[k:]
        row.append((unit, x))
        end = x + w
    return row, []


def _pack(units, width, fill=1.0):
    """Fill rows to ``fill`` of ``width`` in order, then spread each across it."""
    packed, rest = [], list(units)
    while rest:
        row, rest = _layout(rest, ceil_grid(width * fill, 108))
        order = [u for u, _ in row]
        # Alternate rows run right to left, so electrical neighbours stay
        # close across a row end.
        if len(packed) % 2:
            order.reverse()
        row = _layout(order)[0]
        if fill < 1 and len(order) > 1:
            end = row[-1][1] + order[-1].plan.width
            pad = (width - end) // (len(order) - 1) // 108 * 108
            while pad > 0:
                spread = _layout(order, pad=pad)[0]
                if spread[-1][1] + order[-1].plan.width <= width:
                    row = spread
                    break
                pad -= 108
        packed.append(row)
    return packed


def _accesses(packed, row_width):
    points = []
    for index, row in enumerate(packed):
        y, flip = index * 432, bool(index % 2)
        for unit, x in row:
            mapping = dict(unit.nets)
            for port, tx in unit.plan.trunks:
                if port in (*unit.ports, "VDD", "VSS"):
                    points.append((mapping[port], index, x + tx, y + 216))
        for net, x, rail in (("VSS", row_width + 54, 0), ("VDD", row_width + 270, 432)):
            points.append((net, index, x, y + (432 - rail if flip else rail)))
    return tuple(points)


def _route_plan(
    points,
    pins,
    row_width,
    rows,
    width,
    spans,
    windows,
    bottom,
    blocked,
    external,
    *,
    diagnostics=False,
    bottom_windows=None,
    blocked_bottom=(),
):
    """`route_bank` with the port classes the parent's drops imply."""
    edges = set(pins if external is None else external) - set(bottom)
    bottom_windows = bottom_windows or {}
    return route_bank(
        points,
        tuple(pins),
        row_width,
        rows,
        width,
        anchors=tuple(sorted((n, *window) for n, window in windows.items())),
        bottom=tuple(sorted(bottom)),
        spans=tuple(sorted((n, tuple(xs)) for n, xs in spans.items() if xs)),
        edges=tuple(sorted(edges)),
        blocked=tuple(sorted(blocked)),
        diagnostics=diagnostics,
        # Supply pins sit at the row ends, beside each row's tap drops.
        right=tuple(sorted({"VDD", "VSS"} & set(bottom))),
        bottom_anchors=tuple(
            sorted((n, *window) for n, window in bottom_windows.items())
        ),
        blocked_bottom=tuple(sorted(blocked_bottom)),
    )


def _anchored(
    units,
    pins,
    spans,
    external,
    width,
    extra_rows=6,
    cost=None,
    windows=None,
    bottom=(),
    blocked=(),
    bottom_windows=None,
    blocked_bottom=(),
):
    """Route function bands, else local bit tiles or an anchor-driven flat bank.

    ``cost(header_top, height)`` ranks candidates; by default the bank
    height. A parent whose array origin rounds up to a grid passes its own.

    Rows stay within ``width`` less the end tap, so the bank keeps the
    parent's width and the drop positions remain valid. Each candidate row
    count is fully routed. If a placement crowds more escapes into a row
    than its M4 tracks hold, it is retried with its cells spread toward
    uniform density. A wide word keeps the cheaper of function bands
    (`banded_rows`) and bit tiles, else flat rows. A smaller bank keeps the
    cheaper of bands and flat rows, and tries bit tiles only if neither
    routes. Return None if no placement routes.
    """
    usable = width - 324
    anchors = spans(width) or {}
    windows = (windows(width) if callable(windows) else windows) or {}
    bottom_windows = (
        bottom_windows(width) if callable(bottom_windows) else bottom_windows
    ) or {}
    total = sum(u.plan.width for u in units)
    first = max(1, -(-total // usable))

    def routed(packed, joint=False, repair=True):
        if packed is None:
            return None
        occupied = max((x + u.plan.width for row in packed for u, x in row), default=0)
        row_width = ceil_grid(occupied, 108)
        plan = _route_plan(
            _accesses(packed, row_width),
            pins,
            row_width,
            len(packed),
            width,
            anchors,
            windows,
            bottom,
            blocked,
            external,
            diagnostics=joint,
            bottom_windows=bottom_windows,
            blocked_bottom=blocked_bottom,
        )
        if plan is not None and "overfull" in plan:
            if not repair:
                return None
            from .dense_joint import refine_route

            repaired = refine_route(packed, plan)
            if repaired is None:
                return None
            packed, plan = repaired
        if plan is None or plan["width"] != width:
            return None
        header, height, certificate = route_header(plan)
        return packed, row_width, plan, header, height, certificate

    def price(result):
        _, _, _, header, height, _ = result
        header_top = max((y for y, _, _ in header.values()), default=0)
        return (cost or (lambda _top, h: h))(header_top, height), height

    def min_price(rows):
        min_height = ceil_grid(rows * 432 + 60, 54)
        return (cost or (lambda _top, h: h))(0, min_height), min_height

    def slices(limit_price=None):
        readout_extra = 4 if any(u.name.startswith("output_mux_") for u in units) else 0
        if limit_price is not None and min_price(first + 4 + readout_extra) >= limit_price:
            return None
        packed = sliced_rows(units, anchors, usable, first + 4, sinks=bottom)
        if packed is not None and (
            limit_price is None or min_price(len(packed)) < limit_price
        ):
            result = routed(packed)
            if result is not None:
                return result
        # A larger decoder needs vertical room before its columns and cells
        # can be optimized together. Row counts scale with the cell area.
        for rows in (2 * first + 2, 3 * first + 3):
            if limit_price is not None and min_price(rows + readout_extra) >= limit_price:
                break
            packed = sliced_rows(
                units, anchors, usable, rows, sinks=bottom, spread_decoder=True
            )
            if packed is not None and (
                limit_price is None or min_price(len(packed)) < limit_price
            ):
                result = routed(packed, joint=True)
                if result is not None:
                    return result
        return None

    def bands():
        """Each distinct function-band placement, fewest rows first.

        The first that routes without joint repair wins: repair can take
        minutes, while a band placement with one more row routes in seconds.
        Candidates are materialized lazily per fill so looser fills and larger
        spare counts are skipped once a tighter placement routes cleanly.
        """
        unfetched = object()
        lower_bounds = [
            banded_min_rows(units, anchors, usable, fill=fill, sinks=bottom)
            for fill in BAND_FILL
        ]
        if all(lb is None for lb in lower_bounds):
            return None
        next_spare = [0] * len(BAND_FILL)
        pending: list[object] = [
            unfetched if lb is not None else None for lb in lower_bounds
        ]
        seen = set()
        near_miss = None
        while True:
            best_idx = None
            best_rows = None
            for idx, item in enumerate(pending):
                if item is None:
                    continue
                rows_est = lower_bounds[idx] if item is unfetched else len(item)
                if best_rows is None or rows_est < best_rows:
                    best_rows = rows_est
                    best_idx = idx
            if best_idx is None:
                if near_miss is not None:
                    _, _, packed_nm, _row_width_nm, plan_nm = near_miss
                    from .dense_joint import refine_route

                    repaired = refine_route(packed_nm, plan_nm)
                    if repaired is not None:
                        packed_r, plan_r = repaired
                        if plan_r["width"] == width:
                            occ_r = max(
                                (x + u.plan.width for row in packed_r for u, x in row),
                                default=0,
                            )
                            rw_r = ceil_grid(occ_r, 108)
                            header, height, certificate = route_header(plan_r)
                            return packed_r, rw_r, plan_r, header, height, certificate
                return None
            if pending[best_idx] is unfetched:
                spare = next_spare[best_idx]
                next_spare[best_idx] = spare + 1
                packed = banded_rows(
                    units,
                    anchors,
                    usable,
                    fill=BAND_FILL[best_idx],
                    spare=spare,
                    sinks=bottom,
                )
                pending[best_idx] = (
                    packed
                    if packed is not None
                    else (unfetched if next_spare[best_idx] < BAND_SPARE else None)
                )
                continue
            packed = pending[best_idx]
            pending[best_idx] = (
                unfetched if next_spare[best_idx] < BAND_SPARE else None
            )
            key = tuple(tuple((u.name, x) for u, x in row) for row in packed)
            if key in seen:
                continue
            seen.add(key)
            occupied = max(
                (x + u.plan.width for row in packed for u, x in row), default=0
            )
            row_width = ceil_grid(occupied, 108)
            plan = _route_plan(
                _accesses(packed, row_width),
                pins,
                row_width,
                len(packed),
                width,
                anchors,
                windows,
                bottom,
                blocked,
                external,
                diagnostics=True,
                bottom_windows=bottom_windows,
                blocked_bottom=blocked_bottom,
            )
            if plan is None:
                continue
            if "overfull" in plan:
                cand_key = (len(plan["overfull"][0]), len(packed))
                if near_miss is None or cand_key < near_miss[:2]:
                    near_miss = (*cand_key, packed, row_width, plan)
                continue
            if plan["width"] != width:
                continue
            header, height, certificate = route_header(plan)
            return packed, row_width, plan, header, height, certificate

    # Pitch-matched function bands: each bit's cells stack under its
    # bitlines, so the bank needs few rows and its columns stay short.
    banded = bands()
    wide = sum(u.name.startswith("output_latch_") for u in units) >= SLICE_FIRST_BITS
    if wide:
        # Bands leave rows part-empty when bits are sparse across the
        # array; bit tiles pack them. Keep the cheaper, skipping bit tiles when
        # their minimum feasible height already exceeds the routed band bank.
        limit_price = None if banded is None else price(banded)
        sliced = slices(limit_price=limit_price)
        found = [r for r in (banded, sliced) if r is not None]
        if found:
            return min(found, key=price)
    best = None if banded is None else (price(banded), banded)
    if best is None or min_price(first) < best[0]:
        for rows in range(first, first + 1 + extra_rows):
            if best is not None and min_price(rows) >= best[0]:
                break
            for spread in SPREAD:
                packed = anchored_rows(
                    units, anchors, usable, rows, pins, spread=spread, sinks=bottom
                )
                if packed is None:
                    continue
                packed = [row for row in packed if row]
                if best is not None and min_price(len(packed)) >= best[0]:
                    continue
                result = routed(packed)
                if result is None:
                    continue
                if best is None or price(result) < best[0]:
                    best = price(result), result
                break
    if best is not None:
        return best[1]
    return None if wide else slices()


def build_dense_bank(
    circuit,
    *,
    width=5184,
    exclude=(),
    units=None,
    name=None,
    pin_width=0,
    header_spans=None,
    external=None,
    cost=None,
    anchors=None,
    bottom=(),
    blocked=(),
    bottom_anchors=None,
    blocked_bottom=(),
):
    """Place and route a bank; only ``external`` pins (default all) get edge ports.

    ``header_spans`` maps other pins to the x positions where a parent drops
    onto them. It may be a callable of the final bank width. ``cost`` ranks
    anchored candidates; see `_anchored`. ``anchors`` maps ports to the
    (x lo, x hi, kind) window a column must sit in for the parent to join it
    directly, with ``blocked`` the x positions such a column may not take;
    columns of different kinds never sit on adjacent lattice slots.
    ``bottom`` names the external pins placed on the lower edge.
    ``bottom_anchors`` optionally provides column windows for lower-edge ports
    without pulling them up to the top header, and ``blocked_bottom`` forbids
    lower-edge columns from taking those x positions.
    """
    gdspy = require_gdspy()
    units = dense_units(circuit, exclude=exclude) if units is None else units
    spans = header_spans if callable(header_spans) else lambda _: header_spans
    windows = anchors if callable(anchors) else lambda _: anchors or {}
    bot_windows = (
        bottom_anchors
        if callable(bottom_anchors)
        else lambda _: bottom_anchors or {}
    )
    bottom = set(bottom) & set(circuit.pins)
    result = None
    if header_spans is not None and pin_width:
        result = _anchored(
            units,
            circuit.pins,
            spans,
            external,
            pin_width,
            cost=cost,
            windows=windows,
            bottom=bottom,
            blocked=blocked,
            bottom_windows=bot_windows,
            blocked_bottom=blocked_bottom,
        )
    if result is None:
        # Preserve the electrical placement order. When the escapes do not
        # fit in the eight M4 tracks of each row, first trade rows for
        # whitespace, then widen.
        while True:
            for fill in FILL:
                packed = _pack(units, width, fill)
                occupied = max(
                    (x + u.plan.width for row in packed for u, x in row), default=0
                )
                row_width = ceil_grid(occupied, 108)
                bank_width = ceil_grid(max(pin_width, row_width + 324), 432)
                points = _accesses(packed, row_width)
                plan = _route_plan(
                    points,
                    circuit.pins,
                    row_width,
                    len(packed),
                    pin_width,
                    spans(bank_width) or {},
                    windows(bank_width) or {},
                    bottom,
                    blocked,
                    external,
                    bottom_windows=bot_windows(bank_width) or {},
                    blocked_bottom=blocked_bottom,
                )
                if plan is not None:
                    break
            if plan is not None:
                break
            if width > 16 * max(pin_width, sum(u.plan.width for u in units)):
                raise ValueError(f"dense bank {circuit.name} does not route")
            width = ceil_grid(max(width + 108, width * 1.1), 108)
        header, height, header_certificate = route_header(plan)
    else:
        packed, row_width, plan, header, height, header_certificate = result
    top = gdspy.Cell(name or circuit.name + "_dense", exclude_from_current=True)
    pins, placed, routes, checkpoints, certificates = {}, [], [], [], []
    cache = {}
    unit_vts = {u.vt for u in units}
    support_vt = (
        circuit.n.vt
        if len(unit_vts) <= 1 and (not unit_vts or circuit.n.vt in unit_vts)
        else "rvt"
    )
    stack = RowStack(
        ((circuit.n.fins, circuit.p.fins),), vt=support_vt, band_height=216
    )
    support = {
        kind: build_row_support(RowSupportSpec(stack, kind), draw_pin_labels=False)
        for kind in ("filler", "tap")
    }
    # One empty gate pitch: frame and rails only.
    spacer = gdspy.Cell(f"{top.name}_spacer", exclude_from_current=True)
    draw_frame(spacer, stack, 54, support_vt)
    draw_rails(spacer, stack, 54)
    box(spacer, "BOUNDARY", 0, 0, 54, 432)
    for index, row in enumerate(packed):
        y, flip = index * 432, bool(index % 2)
        origin = y + 432 if flip else y
        transform = lambda v, y=y, flip=flip: y + (432 - v if flip else v)
        for unit, x in row:
            key = (unit.devices, unit.ports, unit.vt)
            if key not in cache:
                cache[key] = unit.build(abut_y=True)
                cache[key].labels.clear()
            top.add(gdspy.CellReference(cache[key], (x, origin), x_reflection=flip))
            record = {
                "unit": unit.name,
                "members": unit.members,
                "origin_nm": (x, origin),
                "mirror_y": flip,
                "width_nm": unit.plan.width,
                "height_nm": 432,
            }
            placed.append(record)
            certificates.append(
                {
                    **record,
                    "status": unit.plan.placement_status,
                    "gate_slot_lower_bound": unit.plan.placement_bound,
                    "devices": unit.devices,
                    "placement": unit.plan.devices,
                }
            )
            mapping = dict(unit.nets)
            routes += [
                (
                    mapping[n],
                    metal,
                    (a[0] + x, transform(a[1])),
                    (b[0] + x, transform(b[1])),
                )
                for n, metal, a, b in cell_routes(unit.plan, unit.ports, abut_y=True)
            ]
            for port, tx in unit.plan.trunks:
                if port in (*unit.ports, "VDD", "VSS"):
                    checkpoints.append((mapping[port], "M3", x + tx, y + 216))
        # Fill every gap: a 54 nm spacer beside a cell when the gap is an
        # odd number of gate pitches, then 108 nm fillers. A tap needs a
        # filler on either side to enclose the adjacent logic diffusion with
        # the correct implant polarity.
        ordered_row = sorted(row, key=lambda item: item[1])
        cursor, gaps = 0, []
        for u, a in ordered_row:
            b = a + u.plan.width
            if a > cursor:
                gaps.append((cursor, a))
            cursor = max(cursor, b)
        gaps.append((cursor, row_width + 108))
        # When a bank mixes Vt flavors (e.g., periph_vt="lvt"/"slvt" with an
        # "rvt" selective-precharge delay chain), extend non-RVT VT implant
        # boxes by 54 nm into any adjacent gap beside a shareable diffusion
        # edge (e < 54) so LVT/SLVT.ACTIVE.EN.1 (46 nm past ±8 nm ACTIVE) holds.
        if len(unit_vts) > 1:
            for idx_u, (unit, ux) in enumerate(ordered_row):
                vt_layer = VT_LAYERS.get(unit.vt)
                if not vt_layer or unit.vt == support_vt:
                    continue
                uw = unit.plan.width
                if any(e < 54 for _, e, _, _ in unit.plan.edges[0]):
                    prev_same = (
                        idx_u > 0
                        and ordered_row[idx_u - 1][1]
                        + ordered_row[idx_u - 1][0].plan.width
                        == ux
                        and ordered_row[idx_u - 1][0].vt == unit.vt
                    )
                    if not prev_same and ux >= 54:
                        box(top, vt_layer, ux - 54, y, ux, y + 432)
                if any(e < 54 for _, e, _, _ in unit.plan.edges[1]):
                    next_same = (
                        idx_u + 1 < len(ordered_row)
                        and ordered_row[idx_u + 1][1] == ux + uw
                        and ordered_row[idx_u + 1][0].vt == unit.vt
                    )
                    if not next_same:
                        box(top, vt_layer, ux + uw, y, ux + uw + 54, y + 432)
        for a, b in gaps:
            if (b - a) % 108:
                top.add(gdspy.CellReference(spacer, (a, origin), x_reflection=flip))
                a += 54
            taps = set(range(a + 108, b - 215, TAP_PERIOD)) if b - a >= 324 else ()
            for x in range(a, b, 108):
                top.add(
                    gdspy.CellReference(
                        support["tap" if x in taps else "filler"],
                        (x, origin),
                        x_reflection=flip,
                    )
                )
        for kind, x in (("tap", row_width + 108), ("filler", row_width + 216)):
            top.add(gdspy.CellReference(support[kind], (x, origin), x_reflection=flip))
        for net, x, rail in (
            ("VSS", row_width + 54, transform(0)),
            ("VDD", row_width + 270, transform(432)),
        ):
            square(top, "V1", x, rail)
            square(top, "V2", x, rail)
            box(top, "M2", x - 19, rail - 9, x + 19, rail + 9)
            checkpoints.append((net, "M1", x, rail))
    for i, by, accesses, lo, hi in plan["escapes"]:
        net = plan["groups"][i][0]
        sx = plan["columns"][i]
        for x, sy in accesses:
            box(top, "M3", x - 9, min(sy, by) - 17, x + 9, max(sy, by) + 17)
            box(top, "V3", x - 9, by - 12, x + 9, by + 12)
            routes += [(net, "M3", (x, sy), (x, by)), (net, "V3", (x, by), (x, by))]
        box(top, "M4", lo, by - 12, hi, by + 12)
        routes.append((net, "M4", (lo, by), (hi, by)))
        if sx is not None:
            box(top, "V4", sx - 12, by - 12, sx + 12, by + 12)
            routes.append((net, "V4", (sx, by), (sx, by)))
    for net, by, lo, hi, columns in plan["jogs"]:
        box(top, "M4", lo, by - 12, hi, by + 12)
        routes.append((net, "M4", (lo, by), (hi, by)))
        for x in columns:
            box(top, "V4", x - 12, by - 12, x + 12, by + 12)
            routes.append((net, "V4", (x, by), (x, by)))
    # Columns span only their rows; port spines end together above the
    # header, bottom pins at the lower boundary. These real wire lengths are
    # included in the physical RC record.
    row_top = len(packed) * 432
    bus_top = {
        (net, x): (y + 38) // 48 * 48 + 36
        for net, y, _, _, columns in plan["buses"]
        for x in columns
    }
    for net, x, low, high in plan["column_shapes"]:
        if high > height + 24:
            high = max(
                row_top + 36
                if net in plan["anchored"] and x == plan["anchored"][net]
                else 0,
                header[net][0] + 24 if net in header else 0,
                bus_top.get((net, x), 0),
            ) or (height + 24)
        low, high = max(low, BOTTOM), min(high, height + 24)
        box(top, "M5", x - 12, low, x + 12, high)
        routes.append((net, "M5", (x, low), (x, high)))
    for net, y, lo, hi, columns in plan["buses"]:
        box(top, "M6", lo, y - 16, hi, y + 16)
        routes.append((net, "M6", (lo, y), (hi, y)))
        for x in columns:
            box(top, "V5", x - 12, y - 16, x + 12, y + 16)
            routes.append((net, "V5", (x, y), (x, y)))
    edge = circuit.pins if external is None else external
    for net, (by, lo, hi) in header.items():
        columns = plan["port_columns"].get(net) or plan["m4_buses"][net][2]
        for x in columns:
            box(top, "V4", x - 12, by - 12, x + 12, by + 12)
            routes.append((net, "V4", (x, by), (x, by)))
        box(top, "M4", lo, by - 12, hi, by + 12)
        routes.append((net, "M4", (lo, by), (hi, by)))
        if net in bottom or net not in circuit.pins:
            continue
        # An external pin sits at the bank edge its track reaches.
        if net not in edge:
            x = lo + 24
        else:
            x = 24 if lo < 0 else plan["width"] - 24
        pins[net] = ("M4", x, by)
        label(top, net, "M4", pins[net][1:])
    # A bottom pin is its column, which reaches the lower boundary.
    for net, x in plan["bottom"].items():
        pins[net] = ("M5", x, BOTTOM // 2)
        label(top, net, "M5", pins[net][1:])
    box(top, "BOUNDARY", 0, BOTTOM, plan["width"], height)
    checkpoints += [(n, *point) for n, point in pins.items()]
    checkpoints += [(n, "M5", x, row_top) for n, x in plan["anchored"].items()]
    return DenseBank(
        top,
        pins,
        plan["width"],
        height,
        placed,
        routes,
        checkpoints,
        certificates,
        header,
        dict(plan["anchored"]),
        list(plan["routing_certificates"])
        + ([header_certificate] if header_certificate is not None else []),
        list(plan.get("joint_optimization", ())),
    )
