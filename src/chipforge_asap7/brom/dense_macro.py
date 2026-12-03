"""Central-CGEN/bottom-decoder assembly using dense CMOS cells."""

import math
from collections import defaultdict
from dataclasses import replace

from ..devices.row import RowStack
from ..devices.row_support import RowSupportSpec, build_row_support
from ..devices.rowcell import box, label, square
from ..layout.layers import require_gdspy
from .circuit import Circuit
from .compact import assign_tracks
from .dense_bank import build_dense_bank, ceil_grid
from .dense_bank_router import BOTTOM
from .dense_cell import cell_routes, edge_gap, wall_gap
from .dense_cgen import (
    SPINE_YA,
    SPINE_YB,
    _spacer54,
    build_dual_dense_lane,
    build_dual_dense_mid_tap_row,
    dual_inv_aliases,
    dual_inv_devices,
    dual_inv_slot_width,
    dual_lane_slots,
    dual_pair_aliases,
    dual_pair_cell,
    dual_pair_devices_from_circuit,
    m4,
    spine_nand_aliases,
    spine_nand_cell,
    spine_nand_devices,
    v3,
    v4,
)
from .selector import array_height, block_y, build_selector_array, mid_tap_ys


def lane_trunks(lanes):
    """Give each ``GB<k>`` an inward lane track shared with the outward C trunks.

    ``lanes`` holds the block-0 lane of each side; both have the same cell
    order and pitch. A trunk on M4 track ``i`` (``i >= 1``) may run from the
    centre up to the cell it serves as long as it ends a lattice step before
    candidate ``8 + i``'s own trunk; M4 track 0 carries the ``lift6`` jogs.
    An M6 track likewise serves cells inside both its own outward lift and
    candidate ``8``'s M4 track 0 trunk, reached from the cell's ``GB`` rail by
    a jog on track 0 and an M5 stub that clears all existing track-0 jogs and
    M5 columns. Return ``{k: (layer, track, x)}`` in lane coordinates, where
    ``x`` is the ``GB`` rail for M4 and the stub column for M6.
    """
    order = next(iter(lanes.values())).order
    m4_lim = {i: min(lane.m4_free[i] for lane in lanes.values()) for i in range(1, 8)}
    m4_0_lim = min(lane.m4_free[0] for lane in lanes.values())
    m6_tracks = sorted(next(iter(lanes.values())).m6_free)
    m6_lim = {
        j: min(lane.m6_free[j][1] for lane in lanes.values()) for j in m6_tracks
    }
    tips4 = {i: {lane.m4_free[i] + 48 for lane in lanes.values()} for i in range(8)}
    tips4[0].update(t for lane in lanes.values() for t in lane.tips)
    tips6 = {
        j: {lane.m6_free[j][1] + 48 for lane in lanes.values()} for j in m6_tracks
    }
    # Track-0 jog spans and M5 columns already used by the lane's M6 lifts.
    used_y4_spans = []
    used_m5_cols = set()
    for lane in lanes.values():
        ts = lane.tips
        for i in range(0, len(ts), 2):
            used_y4_spans.append((ts[i], ts[i + 1]))
        used_m5_cols.update(lane.columns)

    def clear(tips, track, end):
        """No tip on the next track within a corner spacing of ``end``."""
        return all(
            abs(end - tip) >= 40
            for near in (track - 1, track + 1)
            for tip in tips.get(near, ())
        )

    plan = {}
    for k in reversed(order):
        rails = {lane.inputs[f"GB<{k}>"][1] for lane in lanes.values()}
        if len(rails) != 1:
            continue
        gx = rails.pop()
        end = ceil_grid(gx + 24, 48)
        fits = sorted(
            (limit, i)
            for i, limit in m4_lim.items()
            if end <= limit and clear(tips4, i, end)
        )
        if fits:
            _, i = fits[0]
            del m4_lim[i]
            tips4[i].add(end)
            plan[k] = ("M4", i, gx)
            continue
        sx = ceil_grid(gx - 12, 48) + 12
        jlo, jhi = min(gx, sx) - 24, max(gx, sx) + 24
        if jhi > m4_0_lim:
            continue
        if any(not (jhi + 24 <= a or b + 24 <= jlo) for a, b in used_y4_spans):
            continue
        if any(abs(sx - col) < 48 for col in used_m5_cols):
            continue
        if not (clear(tips4, 0, jlo) and clear(tips4, 0, jhi)):
            continue
        fits = sorted(
            (limit, j)
            for j, limit in m6_lim.items()
            if sx + 24 <= limit and clear(tips6, j, sx + 24)
        )
        if fits:
            _, j = fits[0]
            del m6_lim[j]
            tips6[j].add(sx + 24)
            tips4[0].update((jlo, jhi))
            used_y4_spans.append((jlo, jhi))
            used_m5_cols.add(sx)
            plan[k] = ("M6", j, sx)
    return plan


def _add_predecode_raw(c, bits, count):
    """Active-high binary prefix tree returning ``count`` unbuffered raw nets."""
    n = len(bits)
    if n == 0:
        return ["VDD"]
    complements = []
    for a in bits:
        an = c.node()
        c.inv(a, an)
        complements.append(an)
    if n == 1:
        return [complements[0], bits[0]][:count]
    cache = {}

    def term(width, value):
        key = (width, value)
        if key not in cache:
            lit = (
                bits[width - 1]
                if (value >> (width - 1)) & 1
                else complements[width - 1]
            )
            if width == 1:
                cache[key] = lit
            else:
                out = c.node()
                c.and2(term(width - 1, value & ((1 << (width - 1)) - 1)), lit, out)
                cache[key] = out
        return cache[key]

    return [term(n, v) for v in range(count)]


def _add_gb_generator(c, a0, a1, *, gb_fins=None):
    """Compact active-low ``GB<1..14> = ~G<1..14>`` generator in the bottom bank."""
    n0, n1 = c.node(), c.node()
    c.inv(a0, n0)
    c.inv(a1, n1)
    if gb_fins is None or gb_fins <= c.n.fins:
        c.nand(n1, n0, "GB<1>")
        c.nand(n1, a0, "GB<2>")
        c.inv(n1, "GB<3>")
        c.nand(a1, n0, "GB<4>")
        c.inv(n0, "GB<5>")
        c.aoi22(a1, n0, n1, a0, "GB<6>")
        c.nor(n1, n0, "GB<7>")
        c.or2(n1, n0, "GB<8>")
        c.inv("GB<6>", "GB<9>")
        c.inv(a0, "GB<10>")
        c.nor(n1, a0, "GB<11>")
        c.inv(a1, "GB<12>")
        c.nor(a1, n0, "GB<13>")
        c.and2(n1, n0, "GB<14>")
        return

    from .sizing import add_sized_and2, add_sized_inv, add_sized_or2

    pre_f = min(4, max(c.n.fins, gb_fins // 2))

    def buf_gb(raw_net, k):
        mid = c.node()
        add_sized_inv(c, raw_net, mid, pre_f, f"gb_pre_{k}")
        add_sized_inv(c, mid, f"GB<{k}>", gb_fins, f"gb_drv_{k}")

    # Direct single-stage or 2-stage outputs: upsize their final inverter directly.
    add_sized_inv(c, n1, "GB<3>", gb_fins, "gb_drv_3")
    add_sized_inv(c, n0, "GB<5>", gb_fins, "gb_drv_5")
    add_sized_inv(c, a0, "GB<10>", gb_fins, "gb_drv_10")
    add_sized_inv(c, a1, "GB<12>", gb_fins, "gb_drv_12")
    add_sized_or2(c, n1, n0, "GB<8>", gb_fins, "gb_drv_8")
    add_sized_and2(c, n1, n0, "GB<14>", gb_fins, "gb_drv_14")

    # Inverting complex gates: buffer cleanly with a 2-inverter tapered driver;
    # drive GB<9> directly from raw GB<6> to avoid adding buffer stages in series.
    for k, kind, args in (
        (1, "nand", (n1, n0)),
        (2, "nand", (n1, a0)),
        (4, "nand", (a1, n0)),
        (6, "aoi22", (a1, n0, n1, a0)),
        (7, "nor", (n1, n0)),
        (11, "nor", (n1, a0)),
        (13, "nor", (a1, n0)),
    ):
        raw = c.node()
        getattr(c, kind)(*args, raw)
        buf_gb(raw, k)
        if k == 6:
            add_sized_inv(c, raw, "GB<9>", gb_fins, "gb_drv_9")


def _add_dual_nor2_pair(c, gl, gr, selb, cl, cr, *, p_fins=None, n_fins=None):
    """Emit an 8-transistor shared-``SELB`` dual-NOR2 CGEN pair."""
    m1, m2 = c.node(), c.node()
    c.fet(True, m1, gl, "VDD", fins=p_fins)
    c.fet(True, cl, selb, m1, fins=p_fins)
    c.fet(False, cl, selb, "VSS", fins=n_fins)
    c.fet(False, cl, gl, "VSS", fins=n_fins)
    c.fet(True, m2, gr, "VDD", fins=p_fins)
    c.fet(True, cr, selb, m2, fins=p_fins)
    c.fet(False, cr, selb, "VSS", fins=n_fins)
    c.fet(False, cr, gr, "VSS", fins=n_fins)


def _add_spine_nand(c, a, b, y, fingers=1, *, p_fins=None, n_fins=None):
    """Emit a 1x (4T) or 2x (8T) ``NAND2`` for ``SELB<b>`` with shared series node."""
    mid = c.node()
    for _ in range(fingers):
        c.fet(True, y, a, "VDD", fins=p_fins)
        c.fet(True, y, b, "VDD", fins=p_fins)
        c.fet(False, y, a, mid, fins=n_fins)
        c.fet(False, mid, b, "VSS", fins=n_fins)


def _strip_legacy_decoder_and_cgen(c, spec):
    """Remove legacy ``G``, ``BLOCK``, ``evaluate``, ``SEL`` and ``AND2`` CGEN devices."""
    removed = {
        n for role, ns in c.placement_groups if role.startswith("cgen_") for n in ns
    }
    unit_by_dev = {}
    for _, members in c.logic_units:
        for n in members:
            unit_by_dev[n] = members
    stops = {
        "VDD",
        "VSS",
        "EVAL",
        "PRECHN",
        *(f"ADDR<{i}>" for i in range(spec.address_bits)),
    }
    dead = (
        {f"G<{k}>" for k in range(16)}
        | {f"BLOCK<{b}>" for b in range(spec.blocks)}
        | {f"SEL<{b}>" for b in range(spec.blocks)}
        | {"evaluate"}
    )
    by_name = {d.name: d for d in c.devices}
    array_names = c.array.device_names
    changed = True
    while changed:
        changed = False
        for d in c.devices:
            if d.name in removed or d.name in array_names:
                continue
            if d.nodes[0] in dead:
                group = unit_by_dev.get(d.name, (d.name,))
                for m in group:
                    if m not in removed:
                        removed.add(m)
                        changed = True
                        for net in by_name[m].nodes[:3]:
                            if net not in stops:
                                dead.add(net)
    kept = [d for d in c.devices if d.name not in removed]
    rename = {d.name: f"M{i}" for i, d in enumerate(kept)}
    c.devices = [replace(d, name=rename[d.name]) for d in kept]
    c.array = replace(
        c.array, device_names=frozenset(rename[n] for n in c.array.device_names)
    )
    c.placement_groups = [
        (role, tuple(rename[n] for n in ns))
        for role, ns in c.placement_groups
        if all(n in rename for n in ns)
    ]
    c.logic_units = [
        (kind, tuple(rename[n] for n in ns))
        for kind, ns in c.logic_units
        if all(n in rename for n in ns)
    ]


def prepare_dense_macro(c, spec):
    """Upgrade schematic to dual-NOR2 CGEN + pitch-matched center-spine block decode."""
    if getattr(c, "dense_spec", None) is not None:
        return c
    if c.distribution is not None:
        raise ValueError("dense floorplan must be selected before control sizing")
    c.dense_spec = spec
    left = spec.left_columns
    c.dense_left_columns = left

    _strip_legacy_decoder_and_cgen(c, spec)

    sz = None
    if spec.auto_size:
        sz = getattr(c, "brom_sizing", None)
        if sz is None:
            from .sizing import size_brom

            sz = size_brom(spec)
            c.brom_sizing = sz

    shift = spec.column_bits
    _add_gb_generator(
        c,
        f"ADDR<{shift}>",
        f"ADDR<{shift + 1}>",
        gb_fins=(sz.gb_driver_fins if sz is not None else None),
    )

    row_bits = [f"ADDR<{i}>" for i in range(shift + 2, spec.address_bits)]
    n_row = len(row_bits)
    fingers = 2 if left else 1
    sp_p = sz.spine_p_fins if sz is not None else None
    sp_n = sz.spine_n_fins if sz is not None else None

    def _sized_and2(a, b, y, out_fins, tag):
        if out_fins is not None and out_fins > c.n.fins:
            from .sizing import add_sized_and2

            add_sized_and2(c, a, b, y, out_fins, tag)
        else:
            c.and2(a, b, y)

    if spec.banks == 2:
        bank_sel = row_bits[-1]
        local_bits = row_bits[:-1]
        n_local = len(local_bits)
        bot_blocks = spec.bottom_blocks
        top_blocks = spec.top_blocks
        bank_selb = c.node()
        c.inv(bank_sel, bank_selb)
        # Combine EVAL & PRECHN before bank gating so simultaneous PRECHN/EVAL
        # transitions cannot glitch SELB low on either half-bank.
        c.and2("EVAL", "PRECHN", "evaluate")
        _sized_and2(
            "evaluate",
            bank_selb,
            "EVAL_BOT",
            sz.eval_driver_fins if sz is not None else None,
            "eval_bot_drv",
        )
        _sized_and2(
            "evaluate",
            bank_sel,
            "EVAL_TOP",
            sz.eval_driver_fins if sz is not None else None,
            "eval_top_drv",
        )
        if bot_blocks == 1:
            for b, ev in ((0, "EVAL_BOT"), (1, "EVAL_TOP")):
                start = len(c.devices)
                _add_spine_nand(
                    c, ev, ev, f"SELB<{b}>", fingers=fingers, p_fins=sp_p, n_fins=sp_n
                )
                c.logic_units.append(
                    ("selb_nand", tuple(d.name for d in c.devices[start:]))
                )
        elif bot_blocks == 2:
            hi_raw = _add_predecode_raw(c, local_bits, 2)
            for lb in range(bot_blocks):
                start = len(c.devices)
                _add_spine_nand(
                    c,
                    "EVAL_BOT",
                    hi_raw[lb],
                    f"SELB<{lb}>",
                    fingers=fingers,
                    p_fins=sp_p,
                    n_fins=sp_n,
                )
                c.logic_units.append(
                    ("selb_nand", tuple(d.name for d in c.devices[start:]))
                )
            for lb in range(top_blocks):
                start = len(c.devices)
                _add_spine_nand(
                    c,
                    "EVAL_TOP",
                    hi_raw[lb],
                    f"SELB<{bot_blocks + lb}>",
                    fingers=fingers,
                    p_fins=sp_p,
                    n_fins=sp_n,
                )
                c.logic_units.append(
                    ("selb_nand", tuple(d.name for d in c.devices[start:]))
                )
        else:
            lo_bits = n_local // 2
            lo_count = 1 << lo_bits
            lo_mask = lo_count - 1
            hi_bot = (bot_blocks + lo_count - 1) >> lo_bits
            hi_top = (top_blocks + lo_count - 1) >> lo_bits
            lo_raw = _add_predecode_raw(c, local_bits[:lo_bits], lo_count)
            hi_raw = _add_predecode_raw(c, local_bits[lo_bits:], max(hi_bot, hi_top))
            evh_f = sz.evh_driver_fins if sz is not None else None
            for lo in range(lo_count):
                _sized_and2("PRECHN", lo_raw[lo], f"BLK_L<{lo}>", evh_f, f"blk_l_drv_{lo}")
            for hi in range(hi_bot):
                _sized_and2(
                    "EVAL_BOT", hi_raw[hi], f"EVH_BOT<{hi}>", evh_f, f"evh_bot_drv_{hi}"
                )
            for hi in range(hi_top):
                _sized_and2(
                    "EVAL_TOP", hi_raw[hi], f"EVH_TOP<{hi}>", evh_f, f"evh_top_drv_{hi}"
                )
            for lb in range(bot_blocks):
                start = len(c.devices)
                _add_spine_nand(
                    c,
                    f"EVH_BOT<{lb >> lo_bits}>",
                    f"BLK_L<{lb & lo_mask}>",
                    f"SELB<{lb}>",
                    fingers=fingers,
                    p_fins=sp_p,
                    n_fins=sp_n,
                )
                c.group_since(f"cgen_spine_{lb}", start)
            for lb in range(top_blocks):
                b = bot_blocks + lb
                start = len(c.devices)
                _add_spine_nand(
                    c,
                    f"EVH_TOP<{lb >> lo_bits}>",
                    f"BLK_L<{lb & lo_mask}>",
                    f"SELB<{b}>",
                    fingers=fingers,
                    p_fins=sp_p,
                    n_fins=sp_n,
                )
                c.group_since(f"cgen_spine_{b}", start)
    elif spec.blocks == 1:
        # Single block: keep SELB<0> = NAND2(EVAL, PRECHN) in bottom bank (1 riser).
        start = len(c.devices)
        _add_spine_nand(
            c, "EVAL", "PRECHN", "SELB<0>", fingers=fingers, p_fins=sp_p, n_fins=sp_n
        )
        c.logic_units.append(
            ("selb_nand", tuple(d.name for d in c.devices[start:]))
        )
    elif spec.blocks == 2:
        # Two blocks: combine EVAL & PRECHN before gating so PRECHN/EVAL edges
        # never glitch SELB<b>, and keep SELB<0..1> in the bank (2 risers).
        hi_raw = _add_predecode_raw(c, row_bits, 2)
        c.and2("EVAL", "PRECHN", "evaluate")
        for b in range(2):
            start = len(c.devices)
            _add_spine_nand(
                c,
                "evaluate",
                hi_raw[b],
                f"SELB<{b}>",
                fingers=fingers,
                p_fins=sp_p,
                n_fins=sp_n,
            )
            c.logic_units.append(
                ("selb_nand", tuple(d.name for d in c.devices[start:]))
            )
    else:
        # >=3 blocks: O(sqrt(blocks)) predecode in bottom bank + pitch-matched
        # NAND2(EVH<hi>, BLK_L<lo>, SELB<b>) in the central spine.
        lo_bits = n_row // 2
        lo_count = 1 << lo_bits
        lo_mask = lo_count - 1
        hi_count = (spec.blocks + lo_count - 1) >> lo_bits
        lo_raw = _add_predecode_raw(c, row_bits[:lo_bits], lo_count)
        hi_raw = _add_predecode_raw(c, row_bits[lo_bits:], hi_count)
        evh_f = sz.evh_driver_fins if sz is not None else None
        for lo in range(lo_count):
            _sized_and2("PRECHN", lo_raw[lo], f"BLK_L<{lo}>", evh_f, f"blk_l_drv_{lo}")
        for hi in range(hi_count):
            _sized_and2("EVAL", hi_raw[hi], f"EVH<{hi}>", evh_f, f"evh_drv_{hi}")
        for b in range(spec.blocks):
            start = len(c.devices)
            _add_spine_nand(
                c,
                f"EVH<{b >> lo_bits}>",
                f"BLK_L<{b & lo_mask}>",
                f"SELB<{b}>",
                fingers=fingers,
                p_fins=sp_p,
                n_fins=sp_n,
            )
            c.group_since(f"cgen_spine_{b}", start)

    # Compact shared-abstract dual-NOR2 CGEN (k=1..14) + 2T/4T INV (k=15).
    # k=0 is hardwired to VSS (0 CGEN transistors).
    _, _, pairs = dual_lane_slots(spec.fins)
    prefixes = (("cgen_", "C"), ("left_cgen_", "LC")) if left else (("cgen_", "C"),)
    cg_p = sz.cgen_p_fins if sz is not None else None
    cg_n = sz.cgen_n_fins if sz is not None else None
    for b in range(spec.blocks):
        selb = f"SELB<{b}>"
        for group_prefix, net_prefix in prefixes:
            for slot, (kl, kr) in enumerate(pairs):
                start = len(c.devices)
                _add_dual_nor2_pair(
                    c,
                    f"GB<{kl}>",
                    f"GB<{kr}>",
                    selb,
                    f"{net_prefix}<{b},{kl}>",
                    f"{net_prefix}<{b},{kr}>",
                    p_fins=cg_p,
                    n_fins=cg_n,
                )
                c.group_since(f"{group_prefix}{b}_p{slot}", start)
            start = len(c.devices)
            if sz is not None:
                for _ in range(sz.cgen_inv_fingers):
                    c.fet(False, f"{net_prefix}<{b},15>", selb, "VSS", fins=sz.cgen_inv_n_fins)
                    c.fet(True, f"{net_prefix}<{b},15>", selb, "VDD", fins=sz.cgen_inv_p_fins)
            else:
                c.inv(selb, f"{net_prefix}<{b},15>")
            c.group_since(f"{group_prefix}{b}_15", start)

    def retarget(d):
        if d.name in c.array.device_names and d.nodes[0].startswith(
            ("BL<", "BL_BOT<", "BL_TOP<")
        ):
            gate = d.nodes[1]
            if gate.startswith("C<"):
                k = int(gate.split(",")[1][:-1])
                if k == 0:
                    return replace(d, nodes=(d.nodes[0], "VSS", *d.nodes[2:]))
                col = int(d.nodes[0].split("<", 1)[1][:-1])
                if col < left:
                    return replace(d, nodes=(d.nodes[0], "L" + gate, *d.nodes[2:]))
        return d

    c.devices = [retarget(d) for d in c.devices]
    c.name += "_dense"
    return c


def bank_circuit(c):
    """The bottom bank: every device but the selector arrays, CGEN lanes, and spine."""
    if c.array is None:
        raise ValueError("requires a macro_circuit")
    excluded = set(c.array.device_names)
    if c.replica:
        excluded.update(c.replica.selector.device_names)
    excluded.update(
        n
        for role, ns in c.placement_groups
        if role.startswith(("cgen_", "left_cgen_"))
        for n in ns
    )
    remaining = [d for d in c.devices if d.name not in excluded]
    used = {n for d in remaining for n in d.nodes}
    boundary = {n for d in c.devices if d.name in excluded for n in d.nodes} & used
    bank = Circuit(
        c.name + "_bottom",
        tuple(dict.fromkeys([*c.pins, *sorted(boundary)])),
        c.n.fins,
        c.n.vt,
    )
    bank.devices = remaining
    bank.logic_units = c.logic_units
    bank.placement_groups = c.placement_groups
    return bank


def build_dense_macro(c, spec=None):
    if spec is not None:
        prepare_dense_macro(c, spec)
    spec = c.dense_spec
    gdspy = require_gdspy()
    left = c.dense_left_columns
    right = spec.columns - left
    groups = dict(c.placement_groups)

    by_name = {d.name: d for d in c.devices}
    inv_cells = {
        role: dual_inv_devices(c, members, by_name=by_name)
        for role, members in c.placement_groups
        if role.startswith(("cgen_", "left_cgen_"))
        and not role.startswith("cgen_spine_")
        and role.endswith("_15")
    }
    inv_nets = {
        role: {v: k for k, v in dual_inv_aliases(c, members, by_name=by_name).items()}
        for role, members in c.placement_groups
        if role in inv_cells
    }
    pair_nets = {
        role: {v: k for k, v in dual_pair_aliases(c, members, by_name=by_name).items()}
        for role, members in c.placement_groups
        if role.startswith(("cgen_", "left_cgen_")) and "_p" in role
    }
    spine_cells = {
        role: spine_nand_devices(c, members, by_name=by_name)
        for role, members in c.placement_groups
        if role.startswith("cgen_spine_")
    }
    spine_nets = {
        role: {v: k for k, v in spine_nand_aliases(c, members, by_name=by_name).items()}
        for role, members in c.placement_groups
        if role in spine_cells
    }
    use_spine = bool(spine_cells)

    dual = spec.banks == 2
    pvt = spec.effective_periph_vt
    bot_blocks = spec.bottom_blocks
    top_blocks = spec.top_blocks
    top_bl = "BL_TOP" if dual else "BL"
    top_block_ids = range(bot_blocks, spec.blocks)
    bot_block_ids = range(bot_blocks)

    pair_devs0 = dual_pair_devices_from_circuit(
        c, groups[f"cgen_{bot_blocks}_p0"], by_name=by_name
    )
    inv_slot_w = dual_inv_slot_width(
        set(inv_cells.values()), spec.fins, pvt, spec.blocks, pair_devices=pair_devs0
    )
    lane0 = build_dual_dense_lane(
        spec.fins,
        pvt,
        columns=max(left, right),
        inv_devices=inv_cells[f"cgen_{bot_blocks}_15"],
        inv_slot_width=inv_slot_w,
        pair_devices=pair_devs0,
    )

    if use_spine:
        spine_devs0 = spine_cells[f"cgen_spine_{bot_blocks}"]
        _, pp0 = dual_pair_cell(spec.fins, pvt, False, pair_devs0)
        _, sp0 = spine_nand_cell(spine_devs0, spec.fins, pvt, False)
        spine_left_pad = wall_gap(sp0.edges[0])
        spine_right_pad = edge_gap(sp0.edges[1], pp0.edges[0])[0]
        spine_slot_w = ceil_grid(spine_left_pad + sp0.width + spine_right_pad, 108)
        # Preserve deterministic riser order: low predecodes (B), then high (A).
        b_nets = list(
            dict.fromkeys(
                spine_nets[f"cgen_spine_{b}"]["B"] for b in top_block_ids
            )
        )
        a_nets = list(
            dict.fromkeys(
                spine_nets[f"cgen_spine_{b}"]["A"] for b in top_block_ids
            )
        )
        riser_nets = list(dict.fromkeys([*b_nets, *a_nets]))
        if dual:
            b_bot = list(
                dict.fromkeys(
                    spine_nets[f"cgen_spine_{b}"]["B"] for b in bot_block_ids
                )
            )
            a_bot = list(
                dict.fromkeys(
                    spine_nets[f"cgen_spine_{b}"]["A"] for b in bot_block_ids
                )
            )
            bot_riser_nets = list(dict.fromkeys([*b_bot, *a_bot]))
        else:
            bot_riser_nets = []
    else:
        spine_left_pad = 0
        spine_slot_w = 0
        riser_nets = [f"SELB<{b}>" for b in top_block_ids]
        bot_riser_nets = [f"SELB<{b}>" for b in bot_block_ids] if dual else []

    half_width = ceil_grid(lane0.width + 432, 432)
    max_risers = max(len(riser_nets), len(bot_riser_nets))
    middle = ceil_grid(spine_slot_w + (max_risers + 4) * 48, 432)
    center = half_width + 216 if left else 0
    right_origin = ceil_grid(center + middle, 432)
    spine_x = right_origin - spine_slot_w
    riser_x0 = ceil_grid(center + 24, 48) + 12
    riser_x = {net: riser_x0 + 48 * i for i, net in enumerate(riser_nets)}
    bot_riser_x = {net: riser_x0 + 48 * i for i, net in enumerate(bot_riser_nets)}
    footprint = right_origin + half_width
    bank_c = bank_circuit(c)
    sides = [
        (side, lo, hi, origin, mirror)
        for side, lo, hi, origin, mirror in (
            ("L", 0, left, center, True),
            ("R", left, spec.columns, right_origin, False),
        )
        if lo != hi
    ]

    # The replica strip: one column, the observed bitline RBL.
    replica_columns = len(c.replica.selector.mapping[0]) if c.replica else 0
    replica_bitlines = [
        c.replica.port_nets[f"BL<{col}>"] for col in range(replica_columns)
    ]
    replica_origin = ceil_grid(right_origin + lane0.width + 540, 432)
    bank_footprint = (
        ceil_grid(replica_origin + 108 * replica_columns + 324, 432)
        if c.replica
        else footprint
    )

    def replica_x(bank_width):
        if bank_width <= bank_footprint:
            return replica_origin
        return ceil_grid(max(footprint, bank_width) + 432, 432)

    def side_transform(origin, mirror):
        return lambda x: origin - x if mirror else origin + x

    def lattice(x):
        """A lane supply drop's x on the 48 nm lattice, clearing bank end-tap
        M3 columns (54 mod 108) by at least 36 nm center-to-center."""
        lx = ceil_grid(x - 12, 48) + 12
        for d in (0, 48, -48, 96, -96):
            if abs(((lx + d) % 108) - 54) >= 36:
                return lx + d
        return lx

    lanes0 = {
        side: build_dual_dense_lane(
            spec.fins,
            pvt,
            columns=hi - lo,
            inv_devices=inv_cells[f"{'left_' if mirror else ''}cgen_{bot_blocks}_15"],
            inv_slot_width=inv_slot_w,
            pair_devices=pair_devs0,
        )
        for side, lo, hi, _origin, mirror in sides
    }
    trunks = lane_trunks(lanes0)

    def header_spans(bank_width):
        """Every x where join() below drops onto a bank port track."""
        spans = defaultdict(list)
        ax = lane0.array_x
        for side, lo, hi, origin, mirror in sides:
            transform = side_transform(origin, mirror)
            lane = lanes0[side]
            for k in range(1, 15):
                spans[f"GB<{k}>"].append(transform(lane.inputs[f"GB<{k}>"][1]))
            for net, dx in (("VDD", 96), ("VSS", 288)):
                out = transform(lane.width + dx)
                spans[net].append(lattice(out))
            for col in range(hi - lo):
                spans[f"{top_bl}<{lo + col}>"].append(transform(ax + 108 * col + 81))
            spans["VSS"].append(lattice(transform(lane0.width + 288)))
        for net in riser_nets:
            spans[net].append(riser_x[net])
        if c.replica:
            ox = replica_x(bank_width)
            nets = {
                c.replica.port_nets[f"C<{b},{k}>"]
                for b, row in enumerate(c.replica.selector.mapping)
                for k in row
            }
            for net in sorted(nets - {"VSS"}):
                spans[net].append(ox - 132)
            for col, net in enumerate(replica_bitlines):
                if net != "VSS":
                    spans[net].append(ox + 108 * col + 81)
            spans["VSS"].append(ox + 108 * replica_columns + 228)
        return spans

    def array_base(header_top, height):
        """Array origin over a bank: join stubs reach down to base - 132 on M4."""
        return ceil_grid(max(header_top + 228, height), 432)

    anchors = {}
    for _side, lo, hi, origin, mirror in sides:
        for col in range(hi - lo):
            dx = lane0.array_x + 108 * col + 81
            x = origin - dx if mirror else origin + dx
            anchors[f"{top_bl}<{lo + col}>"] = (x - 24, x + 24, None)
    for net in riser_nets:
        rx = riser_x[net]
        anchors[net] = (rx, rx, None)
    blocked = set()
    for side, _lo, _hi, origin, mirror in sides:
        transform = side_transform(origin, mirror)
        stubs = [x for layer, _, x in trunks.values() if layer == "M6"]
        for x in (*lanes0[side].columns, *stubs):
            blocked.update(transform(x) + d for d in (-48, 0, 48))
    for k, (layer, _track, x) in trunks.items():
        ends = [side_transform(origin, mirror)(x) for _, _, _, origin, mirror in sides]
        lo = (min(ends) - 24) // 48 * 48 + 24 if len(ends) > 1 else 12
        anchors[f"GB<{k}>"] = (lo, ceil_grid(max(ends) + 24, 48) - 24, layer)

    if dual:
        bank_bottom = (
            set(c.pins)
            | {f"BL_BOT<{col}>" for col in range(spec.columns)}
            | set(bot_riser_nets)
            | {f"GB<{k}>" for k in range(1, 15)}
        )
        # Keep BL_BOT M5 columns free to land right on each readout cell's trunk
        # (zero horizontal M4 escape inside the dense readout rows); the bottom
        # gap channel absorbs the short offset to the mirrored array bitlines.
        bot_anchors = {
            net: (bot_riser_x[net], bot_riser_x[net], None)
            for net in bot_riser_nets
            if net not in anchors
        }
        blocked_bottom = blocked
    else:
        bank_bottom = c.pins
        bot_anchors = None
        blocked_bottom = ()

    def anchor_windows(bank_width):
        windows = dict(anchors)
        if c.replica and bank_width <= bank_footprint:
            ox = replica_x(bank_width)
            for col, net in enumerate(replica_bitlines):
                if net != "VSS":
                    x = ox + 108 * col + 81
                    windows[net] = (x - 24, x + 24, None)
        return windows

    bank = build_dense_bank(
        bank_c,
        width=bank_footprint,
        pin_width=bank_footprint,
        header_spans=header_spans,
        external=c.pins,
        cost=array_base,
        anchors=anchor_windows,
        bottom=bank_bottom,
        blocked=blocked,
        bottom_anchors=bot_anchors,
        blocked_bottom=blocked_bottom,
    )
    top = gdspy.Cell(c.name, exclude_from_current=True)
    bank.cell.labels.clear()
    top.add(gdspy.CellReference(bank.cell))
    base = array_base(
        max((y for y, _, _ in bank.header.values()), default=0), bank.height
    )
    routes = list(bank.routes)
    checkpoints = list(bank.checkpoints)
    certificates = list(bank.certificates)
    ports = {}
    arrays = []

    tips0 = []
    for side, _lo, _hi, origin, mirror in sides:
        tips0 += [side_transform(origin, mirror)(x) for x in lanes0[side].tips]

    row_top = max(
        (
            u["origin_nm"][1] if u["mirror_y"] else u["origin_nm"][1] + 432
            for u in bank.units
        ),
        default=432,
    )

    def rise(net, x, y):
        """Join the M3 drop at ``x`` to the port's anchored column on an M4 stub."""
        cx = bank.anchored[net]
        v3(top, x, y)
        lo = (min(x, cx) - 24) // 48 * 48
        hi = ceil_grid(max(x, cx) + 24, 48)
        box(top, "M4", lo, y - 12, hi, y + 12)
        box(top, "V4", cx - 12, y - 12, cx + 12, y + 12)
        box(top, "M5", cx - 12, row_top - 24, cx + 12, y + 24)
        routes.extend(
            [
                (net, "V3", (x, y), (x, y)),
                (net, "M4", (x, y), (cx, y)),
                (net, "V4", (cx, y), (cx, y)),
                (net, "M5", (cx, row_top - 24), (cx, y)),
            ]
        )

    def join(net, x, y, *, source="M3", local_x=None):
        """Connect an M4 bank header through the clear M3 space above the cells."""
        if net in bank.anchored:
            rise(net, x, y)
            return
        bx = x if local_x is None else local_x
        by, left_end, right_end = bank.header[net]
        if not (left_end <= bx - 24 and bx + 24 <= right_end):
            raise ValueError(f"bank port track {net} does not reach x={bx}")
        if bx == x and source == "M3":
            v3(top, bx, by)
            box(top, "M3", bx - 9, min(y, by) - 17, bx + 9, max(y, by) + 17)
            routes.extend(
                [
                    (net, "M3", (bx, by), (bx, y)),
                    (net, "V3", (bx, by), (bx, by)),
                ]
            )
            return
        if source == "M3":
            v3(top, x, y)
        elif source == "M2":
            square(top, "V2", x, y)
        lo = (min(x, bx) - 24) // 48 * 48
        hi = ceil_grid(max(x, bx) + 24, 48)
        box(top, "M4", lo, y - 12, hi, y + 12)
        v3(top, bx, y)
        v3(top, bx, by)
        box(top, "M3", bx - 9, min(y, by) - 17, bx + 9, max(y, by) + 17)
        routes.extend([(net, "M4", (x, y), (bx, y)), (net, "M3", (bx, by), (bx, y))])
        routes.extend(
            [
                (net, "V3", (bx, by), (bx, by)),
                (net, "V3", (bx, y), (bx, y)),
            ]
        )
        if source == "M3":
            routes.append((net, "V3", (x, y), (x, y)))

    array_h = array_height(c.array.plan, top_blocks)
    tap_ys = mid_tap_ys(c.array.plan, top_blocks)
    cells_width = lane0.array_x - 432

    for side, lo, hi, origin, mirror in sides:
        columns = hi - lo
        mapping = tuple(tuple(row[lo:hi]) for row in c.array.mapping[bot_blocks:])
        array = build_selector_array(c.array.plan, mapping)
        array.labels.clear()
        array.name += "_dense_" + side
        ax = lane0.array_x
        transform = lambda x, origin=origin, mirror=mirror: (
            origin - x if mirror else origin + x
        )
        top.add(
            gdspy.CellReference(
                array,
                (transform(ax), base),
                rotation=180 if mirror else None,
                x_reflection=mirror,
            )
        )
        arrays.append(
            {
                "side": side,
                "half": "top" if dual else "single",
                "columns": (lo, hi),
                "origin_nm": (transform(ax), base),
                "mirror_x": mirror,
            }
        )
        routes += selector_routes(
            c.array.plan,
            mapping,
            transform,
            ax,
            base,
            lambda b, k, mirror=mirror, offset=bot_blocks: (
                "VSS" if k == 0 else f"{'LC' if mirror else 'C'}<{offset + b},{k}>"
            ),
            lambda col, lo=lo: f"{top_bl}<{lo + col}>",
        )
        for lb, block in enumerate(top_block_ids):
            by = block_y(c.array.plan, lb, top_blocks)
            inv_role = f"{'left_' if mirror else ''}cgen_{block}_15"
            lane = build_dual_dense_lane(
                spec.fins,
                pvt,
                block=block,
                columns=columns,
                y_offset=base,
                inv_devices=inv_cells[inv_role],
                inv_slot_width=inv_slot_w,
                origin=by,
                pair_devices=pair_devs0,
            )
            lane.cell.labels.clear()
            top.add(
                gdspy.CellReference(
                    lane.cell,
                    (origin, base),
                    rotation=180 if mirror else None,
                    x_reflection=mirror,
                )
            )
            for cert in lane.certificates:
                if "slot" in cert:
                    role = f"{'left_' if mirror else ''}cgen_{block}_p{cert['slot']}"
                else:
                    role = inv_role
                certificates.append(
                    {
                        **cert,
                        "unit": role,
                        "members": groups[role],
                        "origin_nm": (
                            transform(cert["origin_nm"][0]),
                            base + cert["origin_nm"][1],
                        ),
                        "mirror_x": mirror,
                    }
                )
            for net, layer, a, b in lane.routes:
                if net.startswith("pair"):
                    tag, canonical = net.split(":")
                    slot = int(tag[4:])
                    role = f"{'left_' if mirror else ''}cgen_{block}_p{slot}"
                    name = pair_nets[role][canonical]
                elif net.startswith("inv15:"):
                    canonical = net.split(":")[1]
                    name = inv_nets[inv_role][canonical]
                elif net == "SELB":
                    name = f"SELB<{block}>"
                elif net == "VSS":
                    name = "VSS"
                else:
                    k = int(net[2:-1])
                    name = f"{'LC' if mirror else 'C'}<{block},{k}>"
                routes.append(
                    (
                        name,
                        layer,
                        (transform(a[0]), base + a[1]),
                        (transform(b[0]), base + b[1]),
                    )
                )
                if (
                    layer == "M3"
                    and (
                        (
                            net.startswith("pair")
                            and net.split(":")[1] in ("GL", "GR", "SELB", "CL", "CR")
                        )
                        or (
                            net.startswith("inv15:")
                            and net.split(":")[1] in ("SELB", "C")
                        )
                    )
                ):
                    checkpoints.append(
                        (name, layer, transform(a[0]), base + (a[1] + b[1]) / 2)
                    )
            for net, (metal, x, y) in lane.outputs.items():
                k = int(net[2:-1])
                checkpoints.append(
                    (
                        f"{'LC' if mirror else 'C'}<{block},{k}>",
                        metal,
                        transform(x),
                        base + y,
                    )
                )
            for net, (metal, x, y) in lane.inputs.items():
                checkpoints.append(
                    (
                        f"SELB<{block}>" if net == "SELB" else net,
                        metal,
                        transform(x),
                        base + y,
                    )
                )
            # Check hardwired k=0 selector M2 track is tied to VSS.
            y0 = base + by + c.array.plan.tracks[0][1]
            checkpoints.append(("VSS", "M2", transform(ax), y0))
            if lb == 0:
                for k in range(1, 15):
                    net = f"GB<{k}>"
                    _, gx, _ = lane.inputs[net]
                    gx = transform(gx)
                    if k in trunks and net in bank.anchored:
                        layer, track, x = trunks[k]
                        if layer == "M4":
                            y = base + 60 + 48 * track
                            v3(top, gx, y)
                            routes.append((net, "V3", (gx, y), (gx, y)))
                            continue
                        y4 = base + 60
                        y6 = 16 + ceil_grid(base, 64) + 64 * track
                        sx = transform(x)
                        v3(top, gx, y4)
                        m4(top, gx, sx, y4)
                        tips0 += [min(gx, sx) - 24, max(gx, sx) + 24]
                        v4(top, sx, y4)
                        box(
                            top,
                            "M5",
                            sx - 12,
                            min(y4 - 24, y6 - 27),
                            sx + 12,
                            max(y4 + 24, y6 + 27),
                        )
                        box(top, "V5", sx - 12, y6 - 16, sx + 12, y6 + 16)
                        routes += [
                            (net, "V3", (gx, y4), (gx, y4)),
                            (net, "M4", (gx, y4), (sx, y4)),
                            (net, "V4", (sx, y4), (sx, y4)),
                            (net, "M5", (sx, y4), (sx, y6)),
                            (net, "V5", (sx, y6), (sx, y6)),
                        ]
                        continue
                    py = base - 36
                    box(top, "M3", gx - 9, py - 17, gx + 9, base + 14)
                    routes.append((net, "M3", (gx, py), (gx, base + 14)))
                    join(net, gx, py)
            for net in ("VDD", "VSS"):
                _, px, ry = lane.inputs[net]
                px = transform(px)
                ry += base
                out = transform(lane.width + (96 if net == "VDD" else 288))
                square(top, "V1", px, ry)
                box(top, "M2", px - 19, ry - 9, px + 19, ry + 9)
                square(top, "V2", px, ry)
                py = ry + 12
                box(top, "M3", px - 9, ry - 17, px + 9, py + 17)
                join(net, px, py, local_x=lattice(out))
        if tap_ys:
            gb_xs = tuple(
                (k, lanes0[side].inputs[f"GB<{k}>"][1]) for k in range(1, 15)
            )
            for ty in tap_ys:
                tap_cell, tap_routes = build_dual_dense_mid_tap_row(
                    spec.fins,
                    pvt,
                    origin=ty,
                    cells_width=cells_width,
                    gb_xs=gb_xs,
                )
                top.add(
                    gdspy.CellReference(
                        tap_cell,
                        (origin, base),
                        rotation=180 if mirror else None,
                        x_reflection=mirror,
                    )
                )
                for net, layer, a, b in tap_routes:
                    routes.append(
                        (
                            net,
                            layer,
                            (transform(a[0]), base + a[1]),
                            (transform(b[0]), base + b[1]),
                        )
                    )
        for col in range(columns):
            x = transform(ax + 108 * col + 81)
            y = base - 36 - 96 * (col % 2)
            box(top, "M3", x - 9, y - 17, x + 9, base + 14)
            routes.append((f"{top_bl}<{lo + col}>", "M3", (x, y), (x, base + array_h)))
            join(f"{top_bl}<{lo + col}>", x, y)
            checkpoints.append((f"{top_bl}<{lo + col}>", "M3", x, base + 216))
        x = transform(ax)
        target = lattice(transform(lane0.width + 288))
        for ty in (*tap_ys, array_h):
            sy = base + ty + 81
            box(top, "M2", min(x, target) - 19, sy - 9, max(x, target) + 19, sy + 9)
            square(top, "V2", target, sy)
            py = base + ty + 108
            box(top, "M3", target - 9, min(py, sy) - 17, target + 9, max(py, sy) + 17)
            join("VSS", target, py)
            checkpoints.append(("VSS", "M2", x, sy))

    # Central spine block decoder & predecode risers (top half / single bank).
    if use_spine:
        stack = RowStack(((spec.fins, spec.fins),), vt=pvt, band_height=216)
        filler = build_row_support(
            RowSupportSpec(stack, "filler"), draw_pin_labels=False
        )
        spacer = _spacer54(spec.fins, pvt)
        riser_taps = defaultdict(list)
        for lb, block in enumerate(top_block_ids):
            role = f"cgen_spine_{block}"
            by = block_y(c.array.plan, lb, top_blocks)
            oy = base + by
            flip = bool((by // 432) % 2)
            s_unit, s_plan = spine_nand_cell(
                spine_cells[role], spec.fins, pvt, flip
            )
            for dx in range(0, spine_left_pad, 54):
                top.add(
                    gdspy.CellReference(
                        spacer,
                        (spine_x + dx, oy + 432 if flip else oy),
                        x_reflection=flip,
                    )
                )
            ux = spine_x + spine_left_pad
            top.add(
                gdspy.CellReference(
                    s_unit, (ux, oy + 432 if flip else oy), x_reflection=flip
                )
            )
            pad_x = ux + s_plan.width
            while pad_x + 108 <= right_origin:
                top.add(
                    gdspy.CellReference(
                        filler,
                        (pad_x, oy + 432 if flip else oy),
                        x_reflection=flip,
                    )
                )
                pad_x += 108
            while pad_x < right_origin:
                top.add(
                    gdspy.CellReference(
                        spacer,
                        (pad_x, oy + 432 if flip else oy),
                        x_reflection=flip,
                    )
                )
                pad_x += 54
            certificates.append(
                {
                    "unit": role,
                    "members": groups[role],
                    "status": s_plan.placement_status,
                    "gate_slot_lower_bound": s_plan.placement_bound,
                    "width_nm": s_plan.width,
                    "slot_width_nm": spine_slot_w,
                    "height_nm": 432,
                    "devices": spine_cells[role],
                    "placement": s_plan.devices,
                    "origin_nm": (ux, oy + 432 if flip else oy),
                    "mirror_y": flip,
                    "mirror_x": False,
                }
            )
            s_map = spine_nets[role]
            sel_y_local = 414 if flip else 18
            s_ys = [ty for n, _, _, ty in s_plan.contacts if n == "Y"]
            for n, metal, a, b in cell_routes(s_plan, ("A", "B", "Y")):
                if metal == "M3" and n == "Y":
                    a = (a[0], min(sel_y_local, *s_ys) - 14)
                    b = (b[0], max(sel_y_local, *s_ys) + 14)
                elif metal == "M3" and n in ("A", "B"):
                    a = (a[0], 16)
                    b = (b[0], 416)
                pa = (ux + a[0], oy + 432 - a[1] if flip else oy + a[1])
                pb = (ux + b[0], oy + 432 - b[1] if flip else oy + b[1])
                name = s_map[n]
                routes.append((name, metal, pa, pb))
                if metal == "M3" and n in ("A", "B", "Y"):
                    checkpoints.append((name, metal, pa[0], (pa[1] + pb[1]) / 2))
            tr = dict(s_plan.trunks)
            # Connect SELB<b> from spine NAND2 Y trunk to right (and left) CGEN lanes.
            selb = s_map["Y"]
            sy = oy + 18
            ty_x = ux + tr["Y"]
            square(top, "V2", ty_x, sy)
            m2_lo = center - 19 if left else ty_x - 19
            m2_hi = right_origin + 19
            box(top, "M2", m2_lo, sy - 9, m2_hi, sy + 9)
            routes.extend(
                [
                    (selb, "V2", (ty_x, sy), (ty_x, sy)),
                    (
                        selb,
                        "M2",
                        (center if left else ty_x, sy),
                        (right_origin, sy),
                    ),
                ]
            )
            # Tap A (high predecode) and B (low predecode) from center channel risers.
            for port, dy in (("A", SPINE_YA), ("B", SPINE_YB)):
                net = s_map[port]
                rx = riser_x[net]
                tx = ux + tr[port]
                y = oy + dy
                square(top, "V2", rx, y)
                square(top, "V2", tx, y)
                box(top, "M2", rx - 19, y - 9, tx + 19, y + 9)
                routes.extend(
                    [
                        (net, "V2", (rx, y), (rx, y)),
                        (net, "M2", (rx, y), (tx, y)),
                        (net, "V2", (tx, y), (tx, y)),
                    ]
                )
                checkpoints.append((net, "M2", (rx + tx) / 2, y))
                riser_taps[net].append(y)
        for ty in tap_ys:
            oy = base + ty
            flip = bool((ty // 432) % 2)
            pad_x = spine_x
            while pad_x + 108 <= right_origin:
                top.add(
                    gdspy.CellReference(
                        filler,
                        (pad_x, oy + 432 if flip else oy),
                        x_reflection=flip,
                    )
                )
                pad_x += 108
            while pad_x < right_origin:
                top.add(
                    gdspy.CellReference(
                        spacer,
                        (pad_x, oy + 432 if flip else oy),
                        x_reflection=flip,
                    )
                )
                pad_x += 54
        spine_pys = (base - 36, base - 132, base + 432 + 60)
        for idx, net in enumerate(riser_nets):
            rx = riser_x[net]
            py = spine_pys[idx % 3]
            ys = riser_taps[net]
            y_lo, y_hi = min(py, *ys), max(py, *ys)
            box(top, "M3", rx - 9, y_lo - 17, rx + 9, y_hi + 17)
            routes.append((net, "M3", (rx, y_lo), (rx, y_hi)))
            checkpoints.append((net, "M3", rx, (y_lo + y_hi) / 2))
            join(net, rx, py, local_x=rx)
    else:
        for lb, block in enumerate(top_block_ids):
            net = f"SELB<{block}>"
            sx = riser_x[net]
            sy = base + lb * 432 + 18
            m2_lo = center - 19 if left else sx - 19
            m2_hi = right_origin + 19
            box(top, "M2", m2_lo, sy - 9, m2_hi, sy + 9)
            square(top, "V2", sx, sy)
            py = base - 36 - 96 * (lb % 2)
            box(top, "M3", sx - 9, min(py, sy) - 17, sx + 9, max(py, sy) + 17)
            routes.extend(
                [
                    (net, "M2", (center if left else sx, sy), (right_origin, sy)),
                    (net, "V2", (sx, sy), (sx, sy)),
                    (net, "M3", (sx, py), (sx, sy)),
                ]
            )
            join(net, sx, py, local_x=sx)

    # Inward GB trunks on the block-0 lane tracks, from one lane's rail or
    # stub to the other's, with the bank's riser joining in between.
    drawn = defaultdict(list)
    for k, (layer, track, x) in sorted(trunks.items(), key=lambda t: t[1][1]):
        net = f"GB<{k}>"
        if net not in bank.anchored:
            continue
        cx = bank.anchored[net]
        ends = [cx, *(side_transform(o, m)(x) for _, _, _, o, m in sides)]
        if layer == "M4":
            y = base + 60 + 48 * track
            lo = (min(ends) - 24) // 48 * 48
            hi = ceil_grid(max(ends) + 24, 48)
            near = [
                t for tk in (track - 1, track + 1) for tips in drawn[tk] for t in tips
            ]
            if track == 1:
                near += tips0
            near += [
                t
                for _, metal, (ax_, ay), (bx, by) in routes
                if metal == "M4" and ay == by and abs(ay - y) == 48
                for e in (min(ax_, bx), max(ax_, bx))
                for t in (e - 24, e, e + 24)
            ]
            while len(ends) == 2 and lo > 0 and any(abs(lo - t) < 40 for t in near):
                lo -= 48
            drawn[track].append({lo, hi})
            box(top, "M4", lo, y - 12, hi, y + 12)
            v4(top, cx, y)
            box(top, "M5", cx - 12, row_top - 24, cx + 12, y + 24)
            routes += [
                (net, "M4", (lo, y), (hi, y)),
                (net, "V4", (cx, y), (cx, y)),
                (net, "M5", (cx, row_top - 24), (cx, y)),
            ]
        else:
            y6 = 16 + ceil_grid(base, 64) + 64 * track
            lo, hi = min(ends) - 24, max(ends) + 24
            box(top, "M6", lo, y6 - 16, hi, y6 + 16)
            box(top, "V5", cx - 12, y6 - 16, cx + 12, y6 + 16)
            box(top, "M5", cx - 12, row_top - 24, cx + 12, y6 + 27)
            routes += [
                (net, "M6", (lo, y6), (hi, y6)),
                (net, "V5", (cx, y6), (cx, y6)),
                (net, "M5", (cx, row_top - 24), (cx, y6)),
            ]

    # The replica strip occupies the far edge.
    if c.replica:
        inst = c.replica.selector
        array = build_selector_array(inst.plan, inst.mapping)
        array.labels.clear()
        array.name += "_dense_replica"
        ox = replica_x(bank.width)
        oy = base
        right_edge = ox + 108 * replica_columns
        rep_blocks = len(inst.mapping)
        rep_h = array_height(inst.plan, rep_blocks)
        rep_tap_ys = mid_tap_ys(inst.plan, rep_blocks)
        top.add(gdspy.CellReference(array, (ox, oy)))
        routes += selector_routes(
            inst.plan,
            inst.mapping,
            lambda x: x,
            ox,
            oy,
            lambda b, k: c.replica.port_nets[f"C<{b},{k}>"],
            lambda col: replica_bitlines[col],
        )
        driven = defaultdict(list)
        for b, row in enumerate(inst.mapping):
            by = block_y(inst.plan, b, rep_blocks)
            for k in sorted(set(row)):
                layer, dy = inst.plan.tracks[k]
                net = c.replica.port_nets[f"C<{b},{k}>"]
                y = oy + by + dy
                checkpoints.append((net, layer, ox, y))
                if net != "VSS":
                    driven[net].append((b, layer, y))
                    continue
                x = right_edge + 228
                if layer == "M2":
                    box(top, "M2", ox - 24, y - 9, x + 19, y + 9)
                    square(top, "V2", x, y)
                    py = oy + by + 60
                    box(top, "M3", x - 9, min(y, py) - 17, x + 9, max(y, py) + 17)
                    routes += [
                        (net, "M2", (ox - 24, y), (x, y)),
                        (net, "V2", (x, y), (x, y)),
                        (net, "M3", (x, y), (x, py)),
                    ]
                    join(net, x, py)
                else:
                    m4(top, x, ox, y)
                    routes.append((net, "M4", (x, y), (ox, y)))
                    join(net, x, y, source="M4", local_x=x)
        x = ox - 132
        for net, rows in driven.items():
            for b, layer, y in rows:
                if layer == "M2":
                    box(top, "M2", x - 19, y - 9, right_edge + 24, y + 9)
                    square(top, "V2", x, y)
                    routes += [
                        (net, "M2", (x, y), (ox - 24, y)),
                        (net, "V2", (x, y), (x, y)),
                    ]
                else:
                    m4(top, x, ox, y)
                    routes.append((net, "M4", (x, y), (ox, y)))
            b, layer, y = rows[0]
            py = oy + block_y(inst.plan, b, rep_blocks) + 60 if layer == "M2" else y
            top_y = rows[-1][2]
            if top_y != py:
                box(top, "M3", x - 9, min(py, top_y) - 17, x + 9, top_y + 17)
                routes.append((net, "M3", (x, py), (x, top_y)))
            for i, (b, layer, y) in enumerate(rows):
                if layer == "M4" and i:
                    v3(top, x, y)
                    routes.append((net, "V3", (x, y), (x, y)))
            if layer == "M2":
                join(net, x, py)
            else:
                join(net, x, py, source="M4", local_x=x)
        for col, net in enumerate(replica_bitlines):
            x = ox + 108 * col + 81
            py = oy - 36 - 96 * (col % 2)
            box(top, "M3", x - 9, py - 17, x + 9, oy + 14)
            routes.append((net, "M3", (x, py), (x, oy + 14)))
            join(net, x, py)
            checkpoints.append((net, "M3", x, oy + 216))
        x = right_edge + 228
        for ty in (*rep_tap_ys, rep_h):
            sy = oy + ty + 81
            box(top, "M2", ox - 24, sy - 9, x + 19, sy + 9)
            square(top, "V2", x, sy)
            py = sy + 27
            box(top, "M3", x - 9, sy - 17, x + 9, py + 17)
            join("VSS", x, py)
            checkpoints.append(("VSS", "M2", ox, sy))

    # Mirrored lower half-bank (banks == 2) below the shared central periphery.
    bot_base = None
    bot_array_h = 0
    bot_tap_ys: tuple[int, ...] = ()
    bot_edge = BOTTOM
    if dual:
        bot_array_h = array_height(c.array.plan, bot_blocks)
        bot_tap_ys = mid_tap_ys(c.array.plan, bot_blocks)
        lanes_bot0 = {
            side: build_dual_dense_lane(
                spec.fins,
                pvt,
                columns=hi - lo,
                y_offset=0,
                inv_devices=inv_cells[f"{'left_' if mirror else ''}cgen_0_15"],
                inv_slot_width=inv_slot_w,
                pair_devices=pair_devs0,
            )
            for side, lo, hi, _origin, mirror in sides
        }
        bot_gb_direct = set()
        for k in trunks:
            net = f"GB<{k}>"
            if net in bank.anchored and net in bank.pins and bank.pins[net][1] == bank.anchored[net]:
                bot_gb_direct.add(k)

        # Collect every lower-interface M4 jog in the bottom gap (below y = 0).
        bot_items = []
        ax = lane0.array_x
        for side, lo, hi, origin, mirror in sides:
            transform = side_transform(origin, mirror)
            for col in range(hi - lo):
                net = f"BL_BOT<{lo + col}>"
                cx = bank.pins[net][1]
                x_arr = transform(ax + 108 * col + 81)
                bot_items.append((net, cx, (x_arr,), False))
        for net in bot_riser_nets:
            cx = bank.pins[net][1]
            bot_items.append((net, cx, (bot_riser_x[net],), False))
        for k in range(1, 15):
            if k in bot_gb_direct:
                continue
            net = f"GB<{k}>"
            cx = bank.pins[net][1]
            drops = tuple(
                side_transform(o, m)(lanes_bot0[s].inputs[net][1])
                for s, _, _, o, m in sides
            )
            bot_items.append((net, cx, drops, False))
        for net, dx in (("VDD", 96), ("VSS", 288)):
            cx = bank.pins[net][1]
            drops = tuple(
                lattice(side_transform(o, m)(lanes_bot0[s].width + dx))
                for s, _, _, o, m in sides
            )
            bot_items.append((net, cx, drops, True))

        bot_spans = []
        for _net, cx, drops, _is_supply in bot_items:
            xs = (cx, *drops)
            lo_m4 = (min(xs) - 24) // 48 * 48
            hi_m4 = ceil_grid(max(xs) + 24, 48)
            bot_spans.append((lo_m4, hi_m4))
        bot_assign = assign_tracks(
            tuple((lo, hi + 40) for lo, hi in bot_spans), end_space=40
        )
        y_last = -84 - 48 * max(bot_assign.track_count - 1, 0)
        # bot_base == 216 (mod 432) simultaneously preserves the 27 nm FIN,
        # 36 nm M2, and 48 nm (offset 12 nm, M4.AUX.2) M4 grids under y-reflection;
        # bot_y_offset aligns mirrored M6 tracks to 16 (mod 64) (M6.AUX.2).
        bot_base = -(216 + ceil_grid(max(0, -y_last + 108 - 216), 432))
        bot_y_offset = (32 - bot_base) % 64
        lanes_bot0 = {
            side: build_dual_dense_lane(
                spec.fins,
                pvt,
                columns=hi - lo,
                y_offset=bot_y_offset,
                inv_devices=inv_cells[f"{'left_' if mirror else ''}cgen_0_15"],
                inv_slot_width=inv_slot_w,
                pair_devices=pair_devs0,
            )
            for side, lo, hi, _origin, mirror in sides
        }
        bot_edge = bot_base - (bot_array_h + 108)

        for (net, cx, drops, is_supply), (lo_m4, hi_m4), track in zip(
            bot_items, bot_spans, bot_assign.tracks
        ):
            yt = -84 - 48 * track
            box(top, "M4", lo_m4, yt - 12, hi_m4, yt + 12)
            v4(top, cx, yt)
            routes.extend(
                [
                    (net, "M4", (lo_m4, yt), (hi_m4, yt)),
                    (net, "V4", (cx, yt), (cx, yt)),
                ]
            )
            if not is_supply:
                box(top, "M5", cx - 12, yt - 24, cx + 12, BOTTOM + 24)
                routes.append((net, "M5", (cx, yt), (cx, BOTTOM)))
            for dx in drops:
                v3(top, dx, yt)
                box(top, "M3", dx - 9, bot_base - 17, dx + 9, yt + 17)
                routes.extend(
                    [
                        (net, "V3", (dx, yt), (dx, yt)),
                        (net, "M3", (dx, bot_base), (dx, yt)),
                    ]
                )

        tips0_bot = []
        for side, _lo, _hi, origin, mirror in sides:
            tips0_bot += [
                side_transform(origin, mirror)(x) for x in lanes_bot0[side].tips
            ]

        for side, lo, hi, origin, mirror in sides:
            columns = hi - lo
            mapping_bot = tuple(tuple(row[lo:hi]) for row in c.array.mapping[:bot_blocks])
            array_bot = build_selector_array(c.array.plan, mapping_bot)
            array_bot.labels.clear()
            array_bot.name += "_dense_bot_" + side
            transform = lambda x, origin=origin, mirror=mirror: (
                origin - x if mirror else origin + x
            )
            top.add(
                gdspy.CellReference(
                    array_bot,
                    (transform(ax), bot_base),
                    rotation=180 if mirror else None,
                    x_reflection=not mirror,
                )
            )
            arrays.append(
                {
                    "side": side,
                    "half": "bottom",
                    "columns": (lo, hi),
                    "origin_nm": (transform(ax), bot_base),
                    "mirror_x": mirror,
                    "mirror_y": True,
                }
            )
            routes += selector_routes(
                c.array.plan,
                mapping_bot,
                transform,
                ax,
                bot_base,
                lambda b, k, mirror=mirror: (
                    "VSS" if k == 0 else f"{'LC' if mirror else 'C'}<{b},{k}>"
                ),
                lambda col, lo=lo: f"BL_BOT<{lo + col}>",
                mirror_y=True,
            )
            vdd_out = lattice(transform(lanes_bot0[side].width + 96))
            vss_out = lattice(transform(lanes_bot0[side].width + 288))
            vdd_min_y = bot_base
            vss_min_y = bot_base
            for lb in range(bot_blocks):
                block = lb
                by = block_y(c.array.plan, lb, bot_blocks)
                inv_role = f"{'left_' if mirror else ''}cgen_{block}_15"
                lane = build_dual_dense_lane(
                    spec.fins,
                    pvt,
                    block=block,
                    columns=columns,
                    y_offset=bot_y_offset,
                    inv_devices=inv_cells[inv_role],
                    inv_slot_width=inv_slot_w,
                    origin=by,
                    pair_devices=pair_devs0,
                )
                lane.cell.labels.clear()
                top.add(
                    gdspy.CellReference(
                        lane.cell,
                        (origin, bot_base),
                        rotation=180 if mirror else None,
                        x_reflection=not mirror,
                    )
                )
                for cert in lane.certificates:
                    if "slot" in cert:
                        role = f"{'left_' if mirror else ''}cgen_{block}_p{cert['slot']}"
                    else:
                        role = inv_role
                    certificates.append(
                        {
                            **cert,
                            "unit": role,
                            "members": groups[role],
                            "origin_nm": (
                                transform(cert["origin_nm"][0]),
                                bot_base - cert["origin_nm"][1],
                            ),
                            "mirror_x": mirror,
                            "mirror_y": not cert["mirror_y"],
                        }
                    )
                for net, layer, a, b in lane.routes:
                    if net.startswith("pair"):
                        tag, canonical = net.split(":")
                        slot = int(tag[4:])
                        role = f"{'left_' if mirror else ''}cgen_{block}_p{slot}"
                        name = pair_nets[role][canonical]
                    elif net.startswith("inv15:"):
                        canonical = net.split(":")[1]
                        name = inv_nets[inv_role][canonical]
                    elif net == "SELB":
                        name = f"SELB<{block}>"
                    elif net == "VSS":
                        name = "VSS"
                    else:
                        k = int(net[2:-1])
                        name = f"{'LC' if mirror else 'C'}<{block},{k}>"
                    routes.append(
                        (
                            name,
                            layer,
                            (transform(a[0]), bot_base - a[1]),
                            (transform(b[0]), bot_base - b[1]),
                        )
                    )
                    if (
                        layer == "M3"
                        and (
                            (
                                net.startswith("pair")
                                and net.split(":")[1] in ("GL", "GR", "SELB", "CL", "CR")
                            )
                            or (
                                net.startswith("inv15:")
                                and net.split(":")[1] in ("SELB", "C")
                            )
                        )
                    ):
                        checkpoints.append(
                            (name, layer, transform(a[0]), bot_base - (a[1] + b[1]) / 2)
                        )
                for net, (metal, x, y) in lane.outputs.items():
                    k = int(net[2:-1])
                    checkpoints.append(
                        (
                            f"{'LC' if mirror else 'C'}<{block},{k}>",
                            metal,
                            transform(x),
                            bot_base - y,
                        )
                    )
                for net, (metal, x, y) in lane.inputs.items():
                    checkpoints.append(
                        (
                            f"SELB<{block}>" if net == "SELB" else net,
                            metal,
                            transform(x),
                            bot_base - y,
                        )
                    )
                y0 = bot_base - (by + c.array.plan.tracks[0][1])
                checkpoints.append(("VSS", "M2", transform(ax), y0))
                if lb == 0:
                    for k in bot_gb_direct:
                        net = f"GB<{k}>"
                        _, gx, _ = lane.inputs[net]
                        gx = transform(gx)
                        layer, track, x = trunks[k]
                        if layer == "M4":
                            y = bot_base - (60 + 48 * track)
                            v3(top, gx, y)
                            routes.append((net, "V3", (gx, y), (gx, y)))
                            continue
                        y4 = bot_base - 60
                        y6 = bot_base - lane.m6_free[track][0]
                        sx = transform(x)
                        v3(top, gx, y4)
                        m4(top, gx, sx, y4)
                        tips0_bot += [min(gx, sx) - 24, max(gx, sx) + 24]
                        v4(top, sx, y4)
                        box(
                            top,
                            "M5",
                            sx - 12,
                            min(y4 - 24, y6 - 27),
                            sx + 12,
                            max(y4 + 24, y6 + 27),
                        )
                        box(top, "V5", sx - 12, y6 - 16, sx + 12, y6 + 16)
                        routes += [
                            (net, "V3", (gx, y4), (gx, y4)),
                            (net, "M4", (gx, y4), (sx, y4)),
                            (net, "V4", (sx, y4), (sx, y4)),
                            (net, "M5", (sx, y4), (sx, y6)),
                            (net, "V5", (sx, y6), (sx, y6)),
                        ]
                for net, out_x in (("VDD", vdd_out), ("VSS", vss_out)):
                    _, px, ry = lane.inputs[net]
                    px = transform(px)
                    ry = bot_base - ry
                    py = ry - 12
                    square(top, "V1", px, ry)
                    box(top, "M2", px - 19, ry - 9, px + 19, ry + 9)
                    square(top, "V2", px, ry)
                    box(top, "M3", px - 9, min(ry, py) - 17, px + 9, max(ry, py) + 17)
                    v3(top, px, py)
                    lo4 = (min(px, out_x) - 24) // 48 * 48
                    hi4 = ceil_grid(max(px, out_x) + 24, 48)
                    box(top, "M4", lo4, py - 12, hi4, py + 12)
                    v3(top, out_x, py)
                    routes.extend(
                        [
                            (net, "V3", (px, py), (px, py)),
                            (net, "M4", (px, py), (out_x, py)),
                            (net, "V3", (out_x, py), (out_x, py)),
                        ]
                    )
                    if net == "VDD":
                        vdd_min_y = min(vdd_min_y, py)
                    else:
                        vss_min_y = min(vss_min_y, py)
            if bot_tap_ys:
                gb_xs = tuple(
                    (k, lanes_bot0[side].inputs[f"GB<{k}>"][1]) for k in range(1, 15)
                )
                for ty in bot_tap_ys:
                    tap_cell, tap_routes = build_dual_dense_mid_tap_row(
                        spec.fins,
                        pvt,
                        origin=ty,
                        cells_width=cells_width,
                        gb_xs=gb_xs,
                    )
                    top.add(
                        gdspy.CellReference(
                            tap_cell,
                            (origin, bot_base),
                            rotation=180 if mirror else None,
                            x_reflection=not mirror,
                        )
                    )
                    for net, layer, a, b in tap_routes:
                        routes.append(
                            (
                                net,
                                layer,
                                (transform(a[0]), bot_base - a[1]),
                                (transform(b[0]), bot_base - b[1]),
                            )
                        )
            for col in range(columns):
                x = transform(ax + 108 * col + 81)
                checkpoints.append((f"BL_BOT<{lo + col}>", "M3", x, bot_base - 216))
            x_arr = transform(ax)
            for ty in (*bot_tap_ys, bot_array_h):
                sy = bot_base - (ty + 81)
                box(
                    top,
                    "M2",
                    min(x_arr, vss_out) - 19,
                    sy - 9,
                    max(x_arr, vss_out) + 19,
                    sy + 9,
                )
                square(top, "V2", vss_out, sy)
                vss_min_y = min(vss_min_y, sy)
                routes.extend(
                    [
                        ("VSS", "M2", (x_arr, sy), (vss_out, sy)),
                        ("VSS", "V2", (vss_out, sy), (vss_out, sy)),
                    ]
                )
                checkpoints.append(("VSS", "M2", x_arr, sy))
            for net, out_x, min_y in (
                ("VDD", vdd_out, vdd_min_y),
                ("VSS", vss_out, vss_min_y),
            ):
                box(top, "M3", out_x - 9, min_y - 17, out_x + 9, bot_base + 17)
                routes.append((net, "M3", (out_x, min_y), (out_x, bot_base)))

        # Bottom half center spine (mirrored vertically around bot_base).
        if use_spine:
            stack = RowStack(((spec.fins, spec.fins),), vt=pvt, band_height=216)
            filler = build_row_support(
                RowSupportSpec(stack, "filler"), draw_pin_labels=False
            )
            spacer = _spacer54(spec.fins, pvt)
            bot_riser_taps = defaultdict(list)
            for lb in range(bot_blocks):
                block = lb
                role = f"cgen_spine_{block}"
                by = block_y(c.array.plan, lb, bot_blocks)
                flip = bool((by // 432) % 2)
                s_unit, s_plan = spine_nand_cell(
                    spine_cells[role], spec.fins, pvt, flip
                )
                ref_y = bot_base - by - 432 if flip else bot_base - by
                ref_xref = not flip
                for dx in range(0, spine_left_pad, 54):
                    top.add(
                        gdspy.CellReference(
                            spacer, (spine_x + dx, ref_y), x_reflection=ref_xref
                        )
                    )
                ux = spine_x + spine_left_pad
                top.add(
                    gdspy.CellReference(s_unit, (ux, ref_y), x_reflection=ref_xref)
                )
                pad_x = ux + s_plan.width
                while pad_x + 108 <= right_origin:
                    top.add(
                        gdspy.CellReference(
                            filler, (pad_x, ref_y), x_reflection=ref_xref
                        )
                    )
                    pad_x += 108
                while pad_x < right_origin:
                    top.add(
                        gdspy.CellReference(
                            spacer, (pad_x, ref_y), x_reflection=ref_xref
                        )
                    )
                    pad_x += 54
                certificates.append(
                    {
                        "unit": role,
                        "members": groups[role],
                        "status": s_plan.placement_status,
                        "gate_slot_lower_bound": s_plan.placement_bound,
                        "width_nm": s_plan.width,
                        "slot_width_nm": spine_slot_w,
                        "height_nm": 432,
                        "devices": spine_cells[role],
                        "placement": s_plan.devices,
                        "origin_nm": (ux, ref_y),
                        "mirror_y": ref_xref,
                        "mirror_x": False,
                    }
                )
                s_map = spine_nets[role]
                sel_y_local = 414 if flip else 18
                s_ys = [ty for n, _, _, ty in s_plan.contacts if n == "Y"]
                for n, metal, a, b in cell_routes(s_plan, ("A", "B", "Y")):
                    if metal == "M3" and n == "Y":
                        a = (a[0], min(sel_y_local, *s_ys) - 14)
                        b = (b[0], max(sel_y_local, *s_ys) + 14)
                    elif metal == "M3" and n in ("A", "B"):
                        a = (a[0], 16)
                        b = (b[0], 416)
                    ya = bot_base - (by + (432 - a[1] if flip else a[1]))
                    yb = bot_base - (by + (432 - b[1] if flip else b[1]))
                    pa, pb = (ux + a[0], ya), (ux + b[0], yb)
                    name = s_map[n]
                    routes.append((name, metal, pa, pb))
                    if metal == "M3" and n in ("A", "B", "Y"):
                        checkpoints.append((name, metal, pa[0], (pa[1] + pb[1]) / 2))
                tr = dict(s_plan.trunks)
                selb = s_map["Y"]
                sy = bot_base - (by + 18)
                ty_x = ux + tr["Y"]
                square(top, "V2", ty_x, sy)
                m2_lo = center - 19 if left else ty_x - 19
                m2_hi = right_origin + 19
                box(top, "M2", m2_lo, sy - 9, m2_hi, sy + 9)
                routes.extend(
                    [
                        (selb, "V2", (ty_x, sy), (ty_x, sy)),
                        (
                            selb,
                            "M2",
                            (center if left else ty_x, sy),
                            (right_origin, sy),
                        ),
                    ]
                )
                for port, dy in (("A", SPINE_YA), ("B", SPINE_YB)):
                    net = s_map[port]
                    rx = bot_riser_x[net]
                    tx = ux + tr[port]
                    y = bot_base - (by + dy)
                    square(top, "V2", rx, y)
                    square(top, "V2", tx, y)
                    box(top, "M2", rx - 19, y - 9, tx + 19, y + 9)
                    routes.extend(
                        [
                            (net, "V2", (rx, y), (rx, y)),
                            (net, "M2", (rx, y), (tx, y)),
                            (net, "V2", (tx, y), (tx, y)),
                        ]
                    )
                    checkpoints.append((net, "M2", (rx + tx) / 2, y))
                    bot_riser_taps[net].append(y)
            for ty in bot_tap_ys:
                flip = bool((ty // 432) % 2)
                ref_y = bot_base - ty - 432 if flip else bot_base - ty
                ref_xref = not flip
                pad_x = spine_x
                while pad_x + 108 <= right_origin:
                    top.add(
                        gdspy.CellReference(
                            filler, (pad_x, ref_y), x_reflection=ref_xref
                        )
                    )
                    pad_x += 108
                while pad_x < right_origin:
                    top.add(
                        gdspy.CellReference(
                            spacer, (pad_x, ref_y), x_reflection=ref_xref
                        )
                    )
                    pad_x += 54
            for net in bot_riser_nets:
                rx = bot_riser_x[net]
                ys = bot_riser_taps[net]
                y_lo = min(ys)
                box(top, "M3", rx - 9, y_lo - 17, rx + 9, bot_base + 17)
                routes.append((net, "M3", (rx, y_lo), (rx, bot_base)))
                checkpoints.append((net, "M3", rx, (y_lo + bot_base) / 2))
        else:
            for lb in range(bot_blocks):
                net = f"SELB<{lb}>"
                sx = bot_riser_x[net]
                sy = bot_base - (lb * 432 + 18)
                m2_lo = center - 19 if left else sx - 19
                m2_hi = right_origin + 19
                box(top, "M2", m2_lo, sy - 9, m2_hi, sy + 9)
                square(top, "V2", sx, sy)
                box(top, "M3", sx - 9, sy - 17, sx + 9, bot_base + 17)
                routes.extend(
                    [
                        (net, "M2", (center if left else sx, sy), (right_origin, sy)),
                        (net, "V2", (sx, sy), (sx, sy)),
                        (net, "M3", (sx, sy), (sx, bot_base)),
                    ]
                )

        # Mirrored inward GB trunks on bottom block-0 lane tracks.
        drawn_bot = defaultdict(list)
        first_bot_lane = next(iter(lanes_bot0.values()))
        for k, (layer, track, x) in sorted(trunks.items(), key=lambda t: t[1][1]):
            if k not in bot_gb_direct:
                continue
            net = f"GB<{k}>"
            cx = bank.pins[net][1]
            ends = [cx, *(side_transform(o, m)(x) for _, _, _, o, m in sides)]
            if layer == "M4":
                y = bot_base - (60 + 48 * track)
                lo = (min(ends) - 24) // 48 * 48
                hi = ceil_grid(max(ends) + 24, 48)
                near = [
                    t
                    for tk in (track - 1, track + 1)
                    for tips in drawn_bot[tk]
                    for t in tips
                ]
                if track == 1:
                    near += tips0_bot
                near += [
                    t
                    for _, metal, (ax_, ay), (bx, by) in routes
                    if metal == "M4" and ay == by and abs(ay - y) == 48
                    for e in (min(ax_, bx), max(ax_, bx))
                    for t in (e - 24, e, e + 24)
                ]
                while len(ends) == 2 and lo > 0 and any(abs(lo - t) < 40 for t in near):
                    lo -= 48
                drawn_bot[track].append({lo, hi})
                box(top, "M4", lo, y - 12, hi, y + 12)
                v4(top, cx, y)
                box(top, "M5", cx - 12, y - 24, cx + 12, BOTTOM + 24)
                routes += [
                    (net, "M4", (lo, y), (hi, y)),
                    (net, "V4", (cx, y), (cx, y)),
                    (net, "M5", (cx, y), (cx, BOTTOM)),
                ]
            else:
                y6 = bot_base - first_bot_lane.m6_free[track][0]
                lo, hi = min(ends) - 24, max(ends) + 24
                box(top, "M6", lo, y6 - 16, hi, y6 + 16)
                box(top, "V5", cx - 12, y6 - 16, cx + 12, y6 + 16)
                box(top, "M5", cx - 12, y6 - 27, cx + 12, BOTTOM + 24)
                routes += [
                    (net, "M6", (lo, y6), (hi, y6)),
                    (net, "V5", (cx, y6), (cx, y6)),
                    (net, "M5", (cx, y6), (cx, BOTTOM)),
                ]

    for net, metal, a, b in routes:
        if metal == "M3" and net.startswith(("C<", "LC<", "RC<")):
            checkpoints.append((net, metal, a[0], (a[1] + b[1]) / 2))
    for net in c.pins:
        metal, x, y = bank.pins[net]
        if dual:
            # Extend every external pin's M5 column straight over the lower
            # selector array to the macro's bottom boundary (abutting at BOTTOM
            # so LEF PIN and bank OBS rects do not overlap).
            box(top, "M5", x - 12, bot_edge, x + 12, BOTTOM)
            routes.append((net, "M5", (x, bot_edge), (x, BOTTOM)))
            pin_y = bot_edge + 27
            label(top, net, "M5", (x, pin_y))
            ports[net] = ("M5", x, pin_y)
            checkpoints.append((net, "M5", x, pin_y))
        else:
            label(top, net, metal, (x, y))
            ports[net] = (metal, x, y)
    bounds = top.get_bounding_box()
    supply_ports = {
        net: [ports[net]] for net in ("VDD", "VSS") if net in ports
    }
    m5_mesh_meta = None
    if spec.m5_mesh:
        m5_mesh_meta = _add_m5_mesh(
            top,
            spec,
            sides,
            lane0.array_x,
            base,
            array_h,
            tap_ys,
            dual=dual,
            bot_base=bot_base,
            bot_array_h=bot_array_h,
            bot_tap_ys=bot_tap_ys,
            bot_edge=bot_edge,
            bounds=bounds,
            routes=routes,
            checkpoints=checkpoints,
            supply_ports=supply_ports,
        )
    box(top, "BOUNDARY", *bounds[0], *bounds[1])
    meta = {
        "certificates": certificates,
        "routing_certificates": bank.routing_certificates,
        "joint_optimization": bank.joint_optimization,
        "ports": ports,
        "arrays": arrays,
        "bottom_units": bank.units,
        "routes": routes,
        "checkpoints": checkpoints,
        "array_y_nm": base,
        "bottom_array_y_nm": bot_base,
        "banks": spec.banks,
        "periph_vt": pvt,
        "center_nm": (center, right_origin),
        "timing_qualified": False,
    }
    if m5_mesh_meta is not None:
        meta["supply_ports"] = supply_ports
        meta["m5_mesh"] = m5_mesh_meta
    return top, meta


def _mesh_gap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(b0 - a1, a0 - b1)


def _mesh_beside(a0: float, a1: float, b0: float, b1: float) -> bool:
    """ASAP7 M4/M5 adjacent-track corner/parallel-run/tip-stagger clearance."""
    g = _mesh_gap(a0, a1, b0, b1)
    if g >= 0:
        return g >= 48
    run = min(a1, b1) - max(a0, b0)
    return run >= 48 and (a0 == b0 or abs(a0 - b0) >= 48) and (a1 == b1 or abs(a1 - b1) >= 48)


def _mesh_m5_clear(col: tuple[float, float, float, float], m5_rects) -> bool:
    for r in m5_rects:
        gx = _mesh_gap(col[0], col[2], r[0], r[2])
        if gx >= 72:
            continue
        if gx < 24:
            if _mesh_gap(col[1], col[3], r[1], r[3]) < (48 if gx < 0 else 24):
                return False
        elif not _mesh_beside(col[1], col[3], r[1], r[3]):
            return False
    return True


def _mesh_m4_clear(pad: tuple[int, int], yt: int, m4_rects) -> bool:
    x0, x1 = pad
    y0, y1 = yt - 12, yt + 12
    for r in m4_rects:
        gy = _mesh_gap(y0, y1, r[1], r[3])
        if gy >= 72:
            continue
        if gy < 24:
            if _mesh_gap(x0, x1, r[0], r[2]) < (48 if gy < 0 else 24):
                return False
        elif not _mesh_beside(x0, x1, r[0], r[2]):
            return False
    return True


def _mesh_m3_clear(rect: tuple[float, float, float, float], m3_rects) -> bool:
    for r in m3_rects:
        gx = _mesh_gap(rect[0], rect[2], r[0], r[2])
        if gx >= 36:
            continue
        gy = _mesh_gap(rect[1], rect[3], r[1], r[3])
        if gx < 18:
            if gy < 32:
                return False
        elif gy >= 0 and math.hypot(gx, gy) < 22:
            return False
    return True


def _mesh_via_clear(
    x: float, y: float, hx: float, hy: float, space: float, via_rects
) -> bool:
    x0, y0, x1, y1 = x - hx, y - hy, x + hx, y + hy
    for r in via_rects:
        gx = max(_mesh_gap(x0, x1, r[0], r[2]), 0.0)
        gy = max(_mesh_gap(y0, y1, r[1], r[3]), 0.0)
        if math.hypot(gx, gy) < space:
            return False
    return True


def _mesh_tracks(lo: float, hi: float) -> range:
    start = math.ceil(lo)
    first = start + (12 - start) % 48
    return range(first, int(hi) + 1, 48)


def _add_m5_mesh(
    top,
    spec,
    sides,
    ax: int,
    base: int,
    array_h: int,
    tap_ys: tuple[int, ...],
    *,
    dual: bool,
    bot_base: int | None,
    bot_array_h: int,
    bot_tap_ys: tuple[int, ...],
    bot_edge: int,
    bounds,
    routes: list,
    checkpoints: list,
    supply_ports: dict,
) -> dict:
    """Add periodic full-height over-array M5 VDD & VSS supply straps.

    Each strap spans the full macro height on a free 48 nm M5 track (sidestepping
    every signal M5 route and pin), taps all crossed horizontal M4 supply rails
    (bank header, bottom gap, and per-block CGEN/array M4 VDD/VSS bars) via V4,
    and each VSS strap additionally taps every horizontal M2 array substrate tap
    bar (mid-taps + top/bottom taps) via obstacle-clear V2/M3/V3/M4/V4.
    """
    from .views import _rects_by_layer

    drawn = _rects_by_layer(top, ("M3", "M4", "M5", "V2", "V3", "V4"))
    y_bot = int(bot_edge if dual else BOTTOM)
    y_top = round(float(bounds[1][1]))
    x_min_bound = float(bounds[0][0]) + 48.0
    x_max_bound = float(bounds[1][0]) - 48.0
    pin_y = y_bot + 27

    # Spatial buckets for fast DRC-exact obstacle lookups.
    m5_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["M5"]:
        for b in range(int(r[0]) // 48 - 1, int(r[2]) // 48 + 2):
            m5_buckets[b].append(r)

    m4_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["M4"]:
        for b in range(int(r[1]) // 48 - 1, int(r[3]) // 48 + 2):
            m4_buckets[b].append(r)

    m3_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["M3"]:
        for b in range(int(r[0]) // 36 - 1, int(r[2]) // 36 + 2):
            m3_buckets[b].append(r)

    v2_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["V2"]:
        v2_buckets[int((r[0] + r[2]) / 2) // 36].append(r)

    v3_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["V3"]:
        v3_buckets[int((r[0] + r[2]) / 2) // 48].append(r)

    v4_buckets: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    for r in drawn["V4"]:
        v4_buckets[int((r[0] + r[2]) / 2) // 48].append(r)

    def near_m5(cx: int):
        b = cx // 48
        out = []
        for k in range(b - 2, b + 3):
            out.extend(m5_buckets.get(k, ()))
        return out

    def near_m4(yt: int):
        b = yt // 48
        out = []
        for k in range(b - 2, b + 3):
            out.extend(m4_buckets.get(k, ()))
        return out

    def near_m3(x: int):
        b = x // 36
        out = []
        for k in range(b - 2, b + 3):
            out.extend(m3_buckets.get(k, ()))
        return out

    def near_v2(x: int):
        b = x // 36
        out = []
        for k in range(b - 2, b + 3):
            out.extend(v2_buckets.get(k, ()))
        return out

    def near_v3(x: int):
        b = x // 48
        out = []
        for k in range(b - 2, b + 3):
            out.extend(v3_buckets.get(k, ()))
        return out

    def near_v4(x: int):
        b = x // 48
        out = []
        for k in range(b - 2, b + 3):
            out.extend(v4_buckets.get(k, ()))
        return out

    def add_m5_rect(r):
        for b in range(int(r[0]) // 48 - 1, int(r[2]) // 48 + 2):
            m5_buckets[b].append(r)

    def add_m4_rect(r):
        for b in range(int(r[1]) // 48 - 1, int(r[3]) // 48 + 2):
            m4_buckets[b].append(r)

    def add_m3_rect(r):
        for b in range(int(r[0]) // 36 - 1, int(r[2]) // 36 + 2):
            m3_buckets[b].append(r)

    def add_v2_rect(r):
        v2_buckets[int((r[0] + r[2]) / 2) // 36].append(r)

    def add_v3_rect(r):
        v3_buckets[int((r[0] + r[2]) / 2) // 48].append(r)

    def add_v4_rect(r):
        v4_buckets[int((r[0] + r[2]) / 2) // 48].append(r)

    # Index existing drawn horizontal M4 supply bars by net and track Y.
    # Require an actual drawn M4 rect covering [cx - 24, cx + 24] so V4.M4.EN.1 holds.
    supply_m4: dict[str, dict[int, list[tuple[float, float]]]] = {
        "VDD": defaultdict(list),
        "VSS": defaultdict(list),
    }
    for net, layer, a, b in routes:
        if net in ("VDD", "VSS") and layer == "M4" and a[1] == b[1]:
            yt = round(float(a[1]))
            lo_x, hi_x = min(a[0], b[0]), max(a[0], b[0])
            # Match against drawn M4 rectangles on track yt to capture full end-cap span.
            matched = [
                (r[0], r[2])
                for r in m4_buckets.get(yt // 48, ())
                if abs((r[1] + r[3]) / 2.0 - yt) < 1.0
                and r[0] <= hi_x
                and r[2] >= lo_x
            ]
            if matched:
                for rx0, rx1 in matched:
                    supply_m4[net][yt].append((rx0, rx1))
            else:
                supply_m4[net][yt].append((lo_x, hi_x))

    def m4_rail_hits(net: str, cx: int) -> list[int]:
        v4_near = near_v4(cx)
        hits: list[int] = []
        for yt in sorted(supply_m4[net]):
            if not (y_bot + 24 <= yt <= y_top - 24):
                continue
            if not any(
                lo_x + 24 <= cx <= hi_x - 24 for lo_x, hi_x in supply_m4[net][yt]
            ):
                continue
            if not _mesh_via_clear(cx, yt, 12, 12, 34, v4_near):
                continue
            if any(abs(yt - prev) < 60 for prev in hits):
                continue
            hits.append(yt)
        return hits

    pitch_nm = max(480, round(spec.m5_mesh_pitch_um * 1000.0))
    vss_xs: list[int] = []
    vdd_xs: list[int] = []
    n_vdd_taps = 0
    n_vss_taps = 0
    n_m2_taps = 0

    halves = [(base, array_h, (*tap_ys, array_h), False)]
    if dual and bot_base is not None:
        halves.append((bot_base, bot_array_h, (*bot_tap_ys, bot_array_h), True))

    for _side, lo, hi, origin, mirror in sides:
        transform = lambda x, o=origin, m=mirror: o - x if m else o + x
        cols = hi - lo
        x_a = min(transform(ax), transform(ax + 108 * cols))
        x_b = max(transform(ax), transform(ax + 108 * cols))
        n_pairs = max(1, math.ceil(max(x_b - x_a, 1) / pitch_nm))
        step = (x_b - x_a) / n_pairs
        targets = [x_a + (i + 0.5) * step for i in range(n_pairs)]
        search_reach = max(pitch_nm // 2, 2400)
        col_m3_xs = [transform(ax + 108 * col + 27) for col in range(cols)]

        for target_x in targets:
            lo_search = max(x_min_bound, target_x - search_reach)
            hi_search = min(x_max_bound, target_x + search_reach)

            # 1. Place full-height M5 VSS strap tapping horizontal M4 VSS rails
            #    AND every horizontal M2 array substrate tap bar.
            chosen_vss = None
            for cx in sorted(
                _mesh_tracks(lo_search, hi_search),
                key=lambda c: (abs(c - target_x), c),
            ):
                col_rect = (cx - 12, y_bot, cx + 12, y_top)
                if not _mesh_m5_clear(col_rect, near_m5(cx)):
                    continue
                rail_ys = m4_rail_hits("VSS", cx)
                m2_plans = []
                cand_cols = sorted(col_m3_xs, key=lambda mx: (abs(mx - cx), mx))[:8]
                for base_y, arr_h, taps_list, is_bot in halves:
                    for ty in taps_list:
                        sy = (base_y - (ty + 81)) if is_bot else (base_y + ty + 81)
                        dys = (60,) if ty == arr_h else (60, 108, 156, 204, 252, 300)
                        found_tap = None
                        for x_m3 in cand_cols:
                            if not _mesh_via_clear(x_m3, sy, 9, 9, 27, near_v2(x_m3)):
                                continue
                            m3_near = near_m3(x_m3)
                            v3_near = near_v3(x_m3)
                            for dy in dys:
                                yt = (
                                    (base_y - (ty + dy))
                                    if is_bot
                                    else (base_y + ty + dy)
                                )
                                if not (y_bot + 24 <= yt <= y_top - 24):
                                    continue
                                if any(abs(yt - ry) < 60 for ry in rail_ys):
                                    continue
                                m3_rect = (
                                    x_m3 - 9,
                                    min(sy, yt) - 17,
                                    x_m3 + 9,
                                    max(sy, yt) + 17,
                                )
                                if not _mesh_m3_clear(m3_rect, m3_near):
                                    continue
                                if not _mesh_via_clear(x_m3, yt, 9, 12, 27, v3_near):
                                    continue
                                pad = (
                                    (min(x_m3, cx) - 24) // 48 * 48,
                                    ceil_grid(max(x_m3, cx) + 24, 48),
                                )
                                if not _mesh_m4_clear(pad, yt, near_m4(yt)):
                                    continue
                                if not _mesh_via_clear(cx, yt, 12, 12, 34, near_v4(cx)):
                                    continue
                                found_tap = (x_m3, sy, yt, pad, m3_rect)
                                break
                            if found_tap is not None:
                                break
                        if found_tap is not None:
                            m2_plans.append(found_tap)
                if rail_ys or m2_plans:
                    # Prefer candidates that tap all array M2 tap bars AND M4 rails.
                    if rail_ys and len(m2_plans) == sum(len(h[2]) for h in halves):
                        chosen_vss = (cx, rail_ys, m2_plans)
                        break
                    if chosen_vss is None:
                        chosen_vss = (cx, rail_ys, m2_plans)
            if chosen_vss is None:
                raise ValueError(
                    f"m5_mesh: no obstacle-free M5 VSS track near x={target_x:.0f}"
                )
            cx_vss, rail_ys, m2_plans = chosen_vss
            col_rect = (cx_vss - 12, y_bot, cx_vss + 12, y_top)
            box(top, "M5", *col_rect)
            add_m5_rect(col_rect)
            routes.append(("VSS", "M5", (cx_vss, y_bot), (cx_vss, y_top)))
            for yt in rail_ys:
                v4(top, cx_vss, yt)
                add_v4_rect((cx_vss - 12, yt - 12, cx_vss + 12, yt + 12))
                routes.append(("VSS", "V4", (cx_vss, yt), (cx_vss, yt)))
                n_vss_taps += 1
            for x_m3, sy, yt, pad, m3_rect in m2_plans:
                square(top, "V2", x_m3, sy)
                add_v2_rect((x_m3 - 9, sy - 9, x_m3 + 9, sy + 9))
                box(top, "M3", *m3_rect)
                add_m3_rect(m3_rect)
                v3(top, x_m3, yt)
                add_v3_rect((x_m3 - 9, yt - 12, x_m3 + 9, yt + 12))
                box(top, "M4", pad[0], yt - 12, pad[1], yt + 12)
                add_m4_rect((pad[0], yt - 12, pad[1], yt + 12))
                v4(top, cx_vss, yt)
                add_v4_rect((cx_vss - 12, yt - 12, cx_vss + 12, yt + 12))
                routes.extend(
                    [
                        ("VSS", "V2", (x_m3, sy), (x_m3, sy)),
                        ("VSS", "M3", (x_m3, sy), (x_m3, yt)),
                        ("VSS", "V3", (x_m3, yt), (x_m3, yt)),
                        ("VSS", "M4", (pad[0], yt), (pad[1], yt)),
                        ("VSS", "V4", (cx_vss, yt), (cx_vss, yt)),
                    ]
                )
                n_m2_taps += 1
            label(top, "VSS", "M5", (cx_vss, pin_y))
            checkpoints.append(("VSS", "M5", cx_vss, pin_y))
            supply_ports.setdefault("VSS", []).append(("M5", cx_vss, pin_y))
            vss_xs.append(cx_vss)

            # 2. Place paired full-height M5 VDD strap tapping horizontal M4 VDD rails.
            vdd_target = cx_vss + 96
            lo_vdd = max(x_min_bound, vdd_target - search_reach)
            hi_vdd = min(x_max_bound, vdd_target + search_reach)
            chosen_vdd = None
            for cx in sorted(
                _mesh_tracks(lo_vdd, hi_vdd),
                key=lambda c: (abs(c - cx_vss) < 96, abs(c - vdd_target), c),
            ):
                col_rect = (cx - 12, y_bot, cx + 12, y_top)
                if not _mesh_m5_clear(col_rect, near_m5(cx)):
                    continue
                vdd_rail_ys = m4_rail_hits("VDD", cx)
                if vdd_rail_ys:
                    chosen_vdd = (cx, vdd_rail_ys)
                    break
            if chosen_vdd is None:
                raise ValueError(
                    f"m5_mesh: no obstacle-free M5 VDD track near x={vdd_target:.0f}"
                )
            cx_vdd, vdd_rail_ys = chosen_vdd
            col_rect = (cx_vdd - 12, y_bot, cx_vdd + 12, y_top)
            box(top, "M5", *col_rect)
            add_m5_rect(col_rect)
            routes.append(("VDD", "M5", (cx_vdd, y_bot), (cx_vdd, y_top)))
            for yt in vdd_rail_ys:
                v4(top, cx_vdd, yt)
                add_v4_rect((cx_vdd - 12, yt - 12, cx_vdd + 12, yt + 12))
                routes.append(("VDD", "V4", (cx_vdd, yt), (cx_vdd, yt)))
                n_vdd_taps += 1
            label(top, "VDD", "M5", (cx_vdd, pin_y))
            checkpoints.append(("VDD", "M5", cx_vdd, pin_y))
            supply_ports.setdefault("VDD", []).append(("M5", cx_vdd, pin_y))
            vdd_xs.append(cx_vdd)

    return {
        "pitch_um": float(spec.m5_mesh_pitch_um),
        "vdd_xs_nm": sorted(vdd_xs),
        "vss_xs_nm": sorted(vss_xs),
        "y_span_nm": [y_bot, y_top],
        "vdd_v4_taps": n_vdd_taps,
        "vss_v4_taps": n_vss_taps,
        "vss_array_m2_taps": n_m2_taps,
    }


def canonicalize_cells(top):
    """Intern equal named cells so repeated rows remain hierarchical in GDS."""
    cells = {}
    digests = {}

    def digest(cell):
        from hashlib import sha256

        if id(cell) not in digests:
            h = sha256()
            for layer, polygons in sorted(cell.get_polygons(by_spec=True).items()):
                h.update(repr(layer).encode())
                for polygon in polygons:
                    h.update(polygon.tobytes())
            digests[id(cell)] = h.digest()
        return digests[id(cell)]

    def visit(cell):
        for ref in cell.references:
            child = ref.ref_cell
            if child.name in cells:
                if digest(child) != digest(cells[child.name]):
                    raise ValueError(f"conflicting dense cell geometry: {child.name}")
                ref.ref_cell = cells[child.name]
            else:
                cells[child.name] = child
                visit(child)

    visit(top)


def dense_macro_layout(c):
    """One physical result shared by GDS, LEF, RC and report provenance."""
    from copy import deepcopy
    from hashlib import sha256

    if getattr(c, "pruned_spec", None) is not None:
        from .pruned_macro import pruned_macro_layout

        return pruned_macro_layout(c)
    if c.array is None or getattr(c, "dense_spec", None) is None:
        raise ValueError("dense layout requires a macro_circuit")
    key = sha256(
        repr(
            (
                c.devices,
                c.pins,
                c.placement_groups,
                c.dense_spec,
                c.array.plan,
                c.array.mapping,
                sorted(c.array.device_names),
                (c.replica.selector.mapping, sorted(c.replica.port_nets.items()))
                if c.replica
                else None,
            )
        ).encode()
    ).hexdigest()
    cached = getattr(c, "_dense_layout", None)
    if cached is None or cached[0] != key:
        top, meta = build_dense_macro(c)
        canonicalize_cells(top)
        certificates = meta.pop("certificates")
        routing_certificates = meta.pop("routing_certificates")
        joint_optimization = meta.pop("joint_optimization")
        meta["schema"] = "brom_dense_physical_v1"
        geometry = sha256()
        for layer, polygons in sorted(top.get_polygons(by_spec=True).items()):
            geometry.update(repr(layer).encode())
            for polygon in polygons:
                geometry.update(polygon.tobytes())
        meta["geometry_sha256"] = geometry.hexdigest()
        meta["physical_sha256"] = sha256(repr((key, meta)).encode()).hexdigest()
        meta["placement_certificates"] = certificates
        meta["routing_certificates"] = routing_certificates
        meta["joint_optimization"] = joint_optimization
        c._dense_layout = (key, top, meta)
    _, top, meta = c._dense_layout
    result = deepcopy(top)
    result.name = c.name
    return result, meta


def build_macro(circuit, *, lib=None):
    """The macro's GDS cell, with its routes checked; optionally added to lib."""
    top, plan = dense_macro_layout(circuit)
    verify_dense_routes(top, plan["checkpoints"])
    if lib is not None:
        if lib.unit != 1e-9:
            raise ValueError("BROM layout requires lib.unit=1e-9")
        lib.add(top)
    return top


def selector_routes(
    plan, mapping, transform, ox, oy, candidate, bitline, *, mirror_y=False
):
    routes = []

    def add(net, metal, a, b):
        ya = oy - a[1] if mirror_y else oy + a[1]
        yb = oy - b[1] if mirror_y else oy + b[1]
        routes.append(
            (
                net,
                metal,
                (transform(ox + a[0]), ya),
                (transform(ox + b[0]), yb),
            )
        )

    blocks = len(mapping)
    h = array_height(plan, blocks)
    w = len(mapping[0]) * 108
    for col in range(len(mapping[0])):
        add(bitline(col), "M3", (108 * col + 81, 0), (108 * col + 81, h))
    for b, row in enumerate(mapping):
        by = block_y(plan, b, blocks)
        for k, (metal, y) in enumerate(plan.tracks):
            add(candidate(b, k), metal, (-48, by + y), (w + 48, by + y))
        for col, k in enumerate(row):
            x = 108 * col
            y = by
            net = candidate(b, k)
            gy = y + plan.gate_y
            dy = y + plan.drain_y
            add(net, "V1", (x + 45, gy), (x + 45, gy))
            add(net, "M2", (x + 10, gy), (x + 62, gy))
            add(net, "V2", (x + 27, gy), (x + 27, gy))
            add(
                net,
                "M3",
                (x + 27, y + plan.stem_span[0]),
                (x + 27, y + plan.stem_span[1]),
            )
            metal, ty = plan.tracks[k]
            add(
                net, "V2" if metal == "M2" else "V3", (x + 27, y + ty), (x + 27, y + ty)
            )
            add(bitline(col), "V1", (x + 54, dy), (x + 54, dy))
            add(bitline(col), "M2", (x + 37, dy), (x + 98, dy))
            add(bitline(col), "V2", (x + 81, dy), (x + 81, dy))
    return routes


def verify_dense_routes(top, checkpoints):
    """Audit actual hierarchical metal, including power and M6 candidates."""
    from .routing import metal_components

    component = metal_components(top, recursive=True)
    nets = {}
    owners = {}
    for net, metal, x, y in checkpoints:
        node = component(metal, x, y)
        if net in nets and nets[net] != node:
            raise ValueError(f"disconnected dense route: {net}")
        if node in owners and owners[node] != net:
            raise ValueError(f"shorted dense routes: {owners[node]} and {net}")
        nets[net] = node
        owners[node] = net
