"""Compacted control end for the 6T 1:1:1 HD SRAM macro's centre band.

Packs the non-DIN periphery rows (`le`, `la0`, `controller`, `mode` including
`DLCK`/`DLCKB`, `literals`, `select`, `b_driver_rows`, `prechn` driver rows,
and `split_replica_row`) into 4-6 tight rows (2-3 M4 channels) while:

* keeping every sub-cell `<= ROW_TAP_REACH_NM` (28 um) with its own 2-CPP body
  tap (`ACTIVE.LUP.1`), abutted at 0 nm or spaced `>= 108 nm` (`WELL.S.1`),
* eliminating leading empty row frames on `pd`, `b_driver_rows`, and `la0` and
  folding compatible central blocks into the open central slot between `b*l`
  and `b*r`,
* keeping `b_rows=2` on 64 KiB `4096x128` (zero B-rail RC regression; only a
  `+-648 nm` symmetric nudge to open clean 378 nm vertical flanking supply
  corridors),
* reserving clean, `27 nm` fin-grid / `54 nm` CPP snapped open wing pockets
  (`WingBox`) for :mod:`chipforge_asap7.sram6t_hd.wing_blocks` MOSCAP decap
  arrays without obstructing `PS` M5 lines, `B` risers, or right-edge M4 inputs,
* leaving :mod:`chipforge_asap7.sram6t.control_end` 100% untouched for 1:2:2
  backwards compatibility (reusing its `route_control_end`, `Item`, `Target`,
  `_pack`, and `_renamed` primitives read-only).

All internal layout arithmetic is in integer nanometres unless suffixed `_um`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median
from typing import Any

from ..devices.gate_row import Gate, GateRowSpec
from ..sram6t.control_end import (
    CHANNEL_MARGIN,
    CHANNEL_MIN,
    FIN,
    GATE_PITCH,
    TRACK,
    TRUNK_END,
    ControlEnd,
    Item,
    Target,
    _assign_tracks,
    _Channel,
    _end,
    _latch_items,
    _pack,
    _renamed,
    _replica_items,
    _snap_track,
    control_gates,
    route_control_end,
)
from ..sram6t.periphery import (
    GATE_TAPS,
    ROW_TAP_REACH_NM,
    SIDES,
    controller_nets,
    driver_row_nets,
)
from .periphery import MacroSpec
from .wing_blocks import (
    DEFAULT_DECAP_FINGERS,
    DEFAULT_DECAP_FINS,
    DecapCellSpec,
    decap_netlist,
)

__all__ = [
    "B_NUDGE_NM",
    "CONTROL_GAP_CLEAR",
    "FLANK_CORRIDOR_NM",
    "ROW_HEIGHT_NM",
    "Corridors",
    "WingBox",
    "b_riser_nm",
    "build_control_end",
    "compact_b_rows",
    "compact_pd_item",
    "control_items",
    "control_rows",
    "extract_wing_boxes",
    "find_inner_straps",
    "plan_row_ys",
    "wing_decap_cdl",
    "wing_decap_counts",
]

#: Standard cell row height of every control-end row cell (`(243, 243)` bands).
ROW_HEIGHT_NM = 486
#: Minimum Y clearance (nm) from gap-2 M4 track `t2` (whose `wl_via34` reaches
#: `t2 + 17 nm`) to `control_end` Row 0 M3 (`block_y`) so `M3.S.4 >= 31 nm`
#: holds for every `(wordlines, bits)` phase (17 + 31 = 48 nm).
CONTROL_GAP_CLEAR = 48
#: Symmetric outward nudge (nm, 12 CPP) applied to `b*l`/`b*r` when `b_rows == 2`
#: (`4096x128`) so the 378 nm flanking supply corridors clear every central row.
B_NUDGE_NM = 648
#: Width (nm, 7 CPP) reserved on each side of the central block for flanking
#: inner M3+M5 VDD/VSS supply strap pairs when the central gap is >= 20 um.
FLANK_CORRIDOR_NM = 378
#: Minimum central gap between `b*l` and `b*r` (nm) to insert flanking corridors.
_MIN_CORRIDOR_GAP_NM = 20_000
#: Minimum vertical / horizontal NWELL clearance (`WELL.S.1`, nm).
_WELL_SPACE_NM = 108
#: Minimum rail-to-rail Y clearance (nm, 2 fin pitches) between wing decap rails
#: and `control_end` rails sharing the same vertical M3 supply strap.
_RAIL_CLEAR_NM = 54
#: Minimum horizontal setback (nm) from an edge/inner M3 strap to a wing cell.
_STRAP_CLEAR_NM = 150


@dataclass(frozen=True)
class Corridors:
    """Two vertical supply-strap corridors flanking the central control block (nm)."""

    left_lo: int   # right edge of b*l (outer boundary of left corridor)
    left_hi: int   # left edge of central core (inner boundary of left corridor)
    right_lo: int  # right edge of central core (inner boundary of right corridor)
    right_hi: int  # left edge of b*r (outer boundary of right corridor)


@dataclass(frozen=True)
class WingBox:
    """One DRC-clean open wing rectangle (band frame, nm) for MOSCAP decap tiling."""

    name: str
    x0: int
    y0: int
    x1: int
    y1: int
    #: Which supply strap pair ties this wing: ``"outer_left"``, ``"outer_right"``,
    #: ``"inner_left"``, or ``"inner_right"``.
    strap_side: str
    cols: int
    rows: int

    @property
    def width_nm(self) -> int:
        return self.x1 - self.x0

    @property
    def height_nm(self) -> int:
        return self.y1 - self.y0

    @property
    def tiles(self) -> int:
        return self.cols * self.rows

    @property
    def area_um2(self) -> float:
        return (self.width_nm * self.height_nm) / 1e6


def _b_nudge_nm(spec: MacroSpec) -> int:
    return B_NUDGE_NM if spec.b_rows == 2 else 0


def compact_pd_item(
    spec: MacroSpec, spine_nm: int, width_nm: int, name: str
) -> Item | None:
    """Compact `PRECHN`/`SAE` driver row positioned via `Item.x` (no leading filler)."""
    row = spec.driver_row
    if row is None:
        return None
    row = replace(row, name=f"{name}_pd")
    last = next(k for k, g in enumerate(row.gates) if g.out == "PRECHN")
    pre_end_col = row.placement[0][row.gates[last].out] + row.gates[last].columns
    if spec.sae_link:
        x_nm = round((spine_nm - (pre_end_col + 1) * GATE_PITCH) / GATE_PITCH) * GATE_PITCH
    else:
        mid_col = row.placement[0][row.gates[last].out] + row.gates[last].columns // 2
        x_nm = round((spine_nm - mid_col * GATE_PITCH) / GATE_PITCH) * GATE_PITCH
    x_nm = max(0, min(width_nm - row.width, x_nm))
    return Item(row.name, row, driver_row_nets(spec), x=x_nm)


def compact_b_rows(
    spec: MacroSpec, name: str, width_nm: int | None = None
) -> list[list[Item]]:
    """Compact `b_driver_rows` cells positioned over their strip middles via `Item.x`.

    Preserves `spec.b_rows` and identical transistor sizing while stripping the
    up to 19 um of empty leading row frame that blocked central-slot folding and
    outer wing decap pockets.
    """
    if not spec.b_split:
        return []
    limit_nm = spec.control_width_nm if width_nm is None else width_nm
    nudge = _b_nudge_nm(spec)
    arm, pre = spec.b_unit
    per_row = 4 // spec.b_rows
    taps = {n: GATE_TAPS if n > GATE_TAPS else 0 for n in (arm, pre)}
    row_groups: list[list[Item]] = []
    for r in range(spec.b_rows):
        lines = range(r * per_row, (r + 1) * per_row)
        row_items: list[Item] = []
        for si, (side, middle) in enumerate(zip(SIDES, spec.strip_middles_nm, strict=True)):
            gates: list[Gate] = []
            nets: dict[str, str] = {}
            for j in lines:
                gates += [
                    Gate(f"BL{j}", "inv", (f"BM{j}",), arm, taps=taps[arm]),
                    Gate(f"BM{j}", "inv", (f"BT{j}",), pre, taps=taps[pre]),
                    Gate(f"BR{j}", "inv", (f"BM{j}",), arm, taps=taps[arm]),
                ]
                nets |= {
                    f"BT{j}": f"B[{j}]_T{len(spec.b_fingers) - 3}",
                    f"BL{j}": f"B[{j}]",
                    f"BR{j}": f"B[{j}]",
                }
            row = GateRowSpec(
                tuple(gates),
                inputs=tuple(f"BT{j}" for j in lines),
                outputs=tuple(f"B{e}{j}" for j in lines for e in "LR"),
                tap=True,
                name=f"{name}_b{r}{side.lower()}",
            )
            adj = -nudge if si == 0 else nudge
            x_nm = round((middle + adj - row.width / 2) / GATE_PITCH) * GATE_PITCH
            x_nm = max(0, min(limit_nm - row.width, x_nm))
            row_items.append(Item(row.name, row, nets, x=x_nm, beside=False))
        row_groups.append(row_items)
    return row_groups


def b_riser_nm(spec: MacroSpec) -> dict[int, tuple[int, int]]:
    """Actual `(left_x, right_x)` (nm, control-end frame) of each `B[j]` unit's
    middle in the compacted HD control end (including any `B_NUDGE_NM` shift)."""
    name = f"sram6t_hd_ctl_{spec.words}x{spec.bits}"
    out: dict[int, list[int]] = {j: [] for j in range(4)}
    for grp in compact_b_rows(spec, name):
        for it in grp:
            for gate in it.spec.gates:
                if gate.out.startswith("BM"):
                    net = it.nets[gate.ins[0]]
                    middle = (
                        it.spec.placement[0][gate.out] + (gate.columns + 1) / 2
                    ) * GATE_PITCH
                    out[int(net[2])].append(round(it.x + middle))
    return {j: (xs[0], xs[1]) for j, xs in out.items()}


def _make_row(items_in_row: list[Item]) -> list[Item]:
    ordered = sorted(items_in_row, key=lambda it: it.x)
    for a, b in pairwise(ordered):
        gap = b.x - (a.x + a.width)
        if gap < 0 or 0 < gap < _WELL_SPACE_NM:
            raise ValueError(
                f"invalid horizontal gap {gap} nm between {a.name} ({a.x}..{a.x + a.width}) "
                f"and {b.name} ({b.x}..{b.x + b.width}); must be 0 or >= {_WELL_SPACE_NM} nm"
            )
    return [replace(it, beside=(k > 0)) for k, it in enumerate(ordered)]


def _place_in(
    items_list: list[Item],
    lo: int,
    hi: int,
    anchor: int | None = None,
    align: str = "center",
) -> list[Item] | None:
    tot = sum(it.width for it in items_list)
    if tot > hi - lo:
        return None
    if align == "left":
        x = lo
    elif align == "right":
        x = hi - tot
    else:
        mid = anchor if anchor is not None else (lo + hi) // 2
        x = round((mid - tot / 2) / GATE_PITCH) * GATE_PITCH
        x = max(lo, min(hi - tot, x))
    out: list[Item] = []
    for it in items_list:
        out.append(replace(it, x=x))
        x += it.width
    return out


def _has_facing_cycle(rows: list[list[Item]], channel: int) -> bool:
    """Return True if exact-X facing pins across `channel` form a directed cycle."""
    if 2 * channel + 1 >= len(rows):
        return False
    by_x: dict[int, dict[str, str]] = defaultdict(dict)
    for side, s in (("lo", 2 * channel), ("hi", 2 * channel + 1)):
        for it in rows[s]:
            for net, (px, _) in [*it.pins(), *it.taps()]:
                by_x[it.x + px][side] = net
    below: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for faces in by_x.values():
        lo, hi = faces.get("lo"), faces.get("hi")
        if lo and hi and lo != hi:
            below[hi].add(lo)
            nodes.add(lo)
            nodes.add(hi)
    # Kahn's algorithm on the facing-pin constraint graph.
    indeg = {n: 0 for n in nodes}
    adj: dict[str, set[str]] = defaultdict(set)
    for hi, los in below.items():
        for lo in los:
            adj[lo].add(hi)
            indeg[hi] += 1
    ready = [n for n, d in indeg.items() if d == 0]
    visited = 0
    while ready:
        cur = ready.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return visited < len(nodes)


def _break_facing_cycles(
    rows: list[list[Item]],
    width_nm: int,
    corridors: Corridors | None = None,
) -> list[list[Item]]:
    """Eliminate rare exact-column facing-pin vertical constraint cycles (e.g.
    `32x7`, `32x100`, `64x120`) by shifting an offending row by the minimum
    `+-k * GATE_PITCH` that stays within `[0, width_nm]` and preserves `corridors`."""
    n_ch = len(rows) // 2
    if not any(_has_facing_cycle(rows, c) for c in range(n_ch)):
        return rows
    out = [list(r) for r in rows]

    def _valid_shift(row: list[Item], delta: int) -> list[Item] | None:
        if any("_r0" in it.name or "_r1" in it.name for it in row):
            return None
        shifted = [replace(it, x=it.x + delta) for it in row]
        if any(it.x < 0 or it.x + it.width > width_nm for it in shifted):
            return None
        if corridors is not None:
            for it in shifted:
                x0, x1 = it.x, it.x + it.width
                if not (x1 <= corridors.left_lo or x0 >= corridors.left_hi):
                    return None
                if not (x1 <= corridors.right_lo or x0 >= corridors.right_hi):
                    return None
        return _make_row(shifted)

    for c in range(n_ch):
        if not _has_facing_cycle(out, c):
            continue
        solved = False
        for step in range(1, 32):
            for sign in (1, -1):
                delta = sign * step * GATE_PITCH
                for row_idx in (2 * c + 1, 2 * c):
                    cand = _valid_shift(out[row_idx], delta)
                    if cand is None:
                        continue
                    prev = out[row_idx]
                    out[row_idx] = cand
                    if not any(_has_facing_cycle(out, k) for k in range(n_ch)):
                        solved = True
                        break
                    out[row_idx] = prev
                if solved:
                    break
            if solved:
                break
        if not solved:
            # Fallback: try shifting individual non-abutting items inside the row.
            for row_idx in (2 * c + 1, 2 * c):
                if len(out[row_idx]) <= 1:
                    continue
                for idx_it in range(len(out[row_idx])):
                    for step in range(1, 32):
                        for sign in (1, -1):
                            delta = sign * step * GATE_PITCH
                            trial = list(out[row_idx])
                            it = trial[idx_it]
                            nx = it.x + delta
                            if nx < 0 or nx + it.width > width_nm:
                                continue
                            trial[idx_it] = replace(it, x=nx)
                            try:
                                cand = _make_row(trial)
                            except ValueError:
                                continue
                            prev = out[row_idx]
                            out[row_idx] = cand
                            if not any(_has_facing_cycle(out, k) for k in range(n_ch)):
                                solved = True
                                break
                            out[row_idx] = prev
                        if solved:
                            break
                    if solved:
                        break
                if solved:
                    break
    return out


def _compact_latch_items(spec: MacroSpec, max_cell: int, name: str) -> list[Item]:
    """Enable latch (`CLK`) and zero-offset access latches (`LCK`), positioned via `Item.x`."""
    raw = _latch_items(spec, max_cell, name)  # type: ignore[arg-type]
    # Strip any left-padding `offset` on single access-latch rows so `Item.x` controls placement.
    if len(raw) == 2 and getattr(raw[1].spec, "offset", 0):
        row = replace(raw[1].spec, offset=0)
        return [raw[0], replace(raw[1], spec=row)]
    return raw


def control_rows(
    spec: MacroSpec,
    width_nm: int,
    exported: set[str],
    spine_nm: int | None = None,
) -> tuple[list[list[Item]], Corridors | None]:
    """Pack `spec`'s HD control end into horizontal rows `(rows, corridors)`.

    Every sub-cell stays within `ROW_TAP_REACH_NM` (28 um) with its own 2-CPP
    tap (`ACTIVE.LUP.1`), and adjacent items in a row either abut (`0 nm`) or
    keep `>= 108 nm` (`WELL.S.1`).  `le` always stands in Row 0 (bottom edge)
    so its `CLK` M3 stub faces gap 2 rather than another row.
    """
    name = f"sram6t_hd_ctl_{spec.words}x{spec.bits}"
    spine = width_nm // 2 if spine_nm is None else spine_nm
    max_cell = min(width_nm - GATE_PITCH, ROW_TAP_REACH_NM)
    latches = _compact_latch_items(spec, max_cell, name)
    le = latches[0]
    la_rows = latches[1:]
    latch_ins = {
        n
        for it in latches
        for p, n in it.nets.items()
        if p == "PRECHN" or p.startswith("D<")
    }
    pd = compact_pd_item(spec, spine, width_nm, name)
    b_groups = compact_b_rows(spec, name, width_nm)
    all_b = [it for grp in b_groups for it in grp]
    replica = _replica_items(spec, name)  # type: ignore[arg-type]
    driver_ins = (set(pd.nets.values()) if pd else set()) | {
        it.nets[p] for it in [*all_b, *replica] for p in it.spec.inputs
    }

    # Small / non-b_split macros (or multi-latch-row fallback if DIN ever remained in band).
    if not spec.b_split or len(la_rows) > 1:
        g_rows = _pack(control_gates(spec), exported | latch_ins | driver_ins, max_cell, name)  # type: ignore[arg-type]
        g_items = [Item(r.name, r, {p: p for p in [*r.inputs, *r.outputs]}) for r in g_rows]
        rows: list[list[Item]] = []
        if pd is not None:
            if pd.x + pd.width + le.width <= width_nm:
                r0 = [pd, replace(le, x=pd.x + pd.width)]
                if len(la_rows) == 1 and r0[-1].x + r0[-1].width + la_rows[0].width <= width_nm:
                    r0.append(replace(la_rows[0], x=r0[-1].x + r0[-1].width))
                    la_rows = []
                rows.append(r0)
            elif le.width <= pd.x:
                rows.append([replace(le, x=pd.x - le.width), pd])
            else:
                rows.append([replace(le, x=0)])
                rows.append([pd])
        else:
            if len(la_rows) == 1 and le.width + la_rows[0].width <= width_nm:
                p = _place_in([le, la_rows[0]], 0, width_nm, spine)
                assert p is not None
                rows.append(p)
                la_rows = []
            else:
                rows.append([replace(le, x=0)])
        for grp in b_groups:
            rows.append(list(grp))
        for la in la_rows:
            p = _place_in([la], 0, width_nm, spine)
            assert p is not None
            rows.append(p)
        cur: list[Item] = []
        cw = 0
        for g in g_items:
            if cur and cw + g.width > width_nm - 2 * GATE_PITCH:
                p = _place_in(cur, 0, width_nm, spine)
                assert p is not None
                rows.append(p)
                cur, cw = [g], g.width
            else:
                cur.append(g)
                cw += g.width
        if cur:
            p = _place_in(cur, 0, width_nm, spine)
            assert p is not None
            rows.append(p)
        if replica:
            rows.append(list(replica))
        for grp in b_groups:
            rows.append(list(grp))
        if pd is not None:
            rows.append([pd])
        return _break_facing_cycles([_make_row(r) for r in rows], width_nm, None), None

    # Large `b_split` macros (>= 1024 words or wide 512 words): partition gates
    # into disjoint functional subsystems to minimize channel track counts.
    lit_gates = _renamed(spec.literals, "N_", {})
    lit_ctrl = [g for g in lit_gates if g.out in ("CE", "WE")]
    lit_addr = [g for g in lit_gates if g.out.startswith("ALN<")]
    ctl_gates = (
        lit_ctrl
        + _renamed(spec.controller, "C_", controller_nets(spec))  # type: ignore[arg-type]
        + _renamed(spec.mode, "W_", {})
    )
    sel_gates = _renamed(spec.select, "S_", {})
    ysel_gates = [g for g in sel_gates if "YB" in g.out or "YSEL" in g.out]
    b_head_gates = [g for g in sel_gates if g.out.startswith(("B[", "S_B", "S_RB", "RB"))]
    g2_gates = [g for g in sel_gates if g.out.startswith(("G2", "S_G2"))]
    g01_gates = [g for g in sel_gates if g.out.startswith(("G0", "S_G0", "G1", "S_G1"))]
    groups_map = {
        "ctl": ctl_gates,
        "lita": lit_addr,
        "ysel": ysel_gates,
        "b": b_head_gates,
        "g2": g2_gates,
        "g01": g01_gates,
    }
    pg: dict[str, list[Item]] = {}
    for tag, gs in groups_map.items():
        if not gs:
            pg[tag] = []
            continue
        others = [g for k, lst in groups_map.items() if k != tag for g in lst]
        other_ins = {i for g in others for i in g.ins}
        rs = _pack(gs, exported | latch_ins | driver_ins | other_ins, max_cell, f"{name}_{tag}")
        pg[tag] = [Item(r.name, r, {p: p for p in [*r.inputs, *r.outputs]}) for r in rs]

    raw_gap_lo = max(grp[0].x + grp[0].width for grp in b_groups)
    raw_gap_hi = min(grp[1].x for grp in b_groups)
    use_corridors = (raw_gap_hi - raw_gap_lo) >= _MIN_CORRIDOR_GAP_NM
    strap_margin = FLANK_CORRIDOR_NM if use_corridors else 0
    gap_lo = raw_gap_lo + strap_margin
    gap_hi = raw_gap_hi - strap_margin
    gap_w = gap_hi - gap_lo
    la0 = la_rows[0]

    # Row 0 (bottom): try folding pd_bot + le (+ la0) into the central gap of b_groups[0].
    r0_mid: list[Item] = []
    le_placed = la0_placed = False
    if pd is not None and pd.x >= gap_lo and pd.x + pd.width <= gap_hi:
        # Ensure pd keeps either 0 nm (abut) or >= 108 nm (WELL.S.1) from bL/bR.
        ok_lo = (pd.x == raw_gap_lo) or (pd.x >= gap_lo and pd.x - raw_gap_lo >= _WELL_SPACE_NM)
        ok_hi = (pd.x + pd.width == raw_gap_hi) or (
            pd.x + pd.width <= gap_hi and raw_gap_hi - (pd.x + pd.width) >= _WELL_SPACE_NM
        )
        if ok_lo and ok_hi:
            r0_mid.append(pd)
            # Check room for le (+ la0) right of pd, or le left of pd.
            end_le_la = pd.x + pd.width + le.width + la0.width
            end_le = pd.x + pd.width + le.width
            start_le = pd.x - le.width
            if end_le_la <= gap_hi and (
                end_le_la == raw_gap_hi or raw_gap_hi - end_le_la >= _WELL_SPACE_NM
            ):
                r0_mid += [
                    replace(le, x=pd.x + pd.width),
                    replace(la0, x=pd.x + pd.width + le.width),
                ]
                le_placed = la0_placed = True
            elif end_le <= gap_hi and (
                end_le == raw_gap_hi or raw_gap_hi - end_le >= _WELL_SPACE_NM
            ):
                r0_mid.append(replace(le, x=pd.x + pd.width))
                le_placed = True
            elif start_le >= gap_lo and (
                start_le == raw_gap_lo or start_le - raw_gap_lo >= _WELL_SPACE_NM
            ):
                r0_mid.insert(0, replace(le, x=start_le))
                le_placed = True
    elif pd is None:
        p = _place_in([le, la0], gap_lo, gap_hi, spine)
        if p is not None and (
            use_corridors
            or (
                (p[0].x == raw_gap_lo or p[0].x - raw_gap_lo >= _WELL_SPACE_NM)
                and (p[-1].x + p[-1].width == raw_gap_hi or raw_gap_hi - (p[-1].x + p[-1].width) >= _WELL_SPACE_NM)
            )
        ):
            r0_mid = p
            le_placed = la0_placed = True

    if not le_placed:
        # Tight central gap fallback (e.g. narrow wide macros where bL and bR nearly touch):
        # keep le in Row 0 with pd, then b_groups below/above compacted middle rows.
        rows_fb: list[list[Item]] = []
        if pd is not None and pd.x + pd.width + le.width <= width_nm:
            rows_fb.append([pd, replace(le, x=pd.x + pd.width)])
        elif pd is not None and le.width <= pd.x:
            rows_fb.append([replace(le, x=pd.x - le.width), pd])
        else:
            rows_fb.append([replace(le, x=0)])
            if pd is not None:
                rows_fb.append([pd])
        for grp in b_groups:
            rows_fb.append(list(grp))
        pool = [la0, *pg["ctl"], *pg["lita"], *pg["ysel"], *pg["b"], *pg["g2"], *pg["g01"]]
        cur, cw = [], 0
        for it in pool:
            if cur and cw + it.width > width_nm - 2 * GATE_PITCH:
                p = _place_in(cur, 0, width_nm, spine)
                assert p is not None
                rows_fb.append(p)
                cur, cw = [it], it.width
            else:
                cur.append(it)
                cw += it.width
        rep_end = replica[-1].x + replica[-1].width + _WELL_SPACE_NM
        if cur:
            if sum(it.width for it in cur) <= width_nm - rep_end:
                p = _place_in(cur, rep_end, width_nm, spine)
                assert p is not None
                rows_fb.append([*replica, *p])
            else:
                p = _place_in(cur, 0, width_nm, spine)
                assert p is not None
                rows_fb.append(p)
                rows_fb.append(list(replica))
        else:
            rows_fb.append(list(replica))
        for grp in b_groups:
            rows_fb.append(list(grp))
        if pd is not None:
            rows_fb.append([pd])
        return _break_facing_cycles([_make_row(r) for r in rows_fb], width_nm, None), None

    rows_out: list[list[Item]] = [[*b_groups[0], *r0_mid]]
    rem_ctl = list(pg["ctl"])
    rem_lita = list(pg["lita"])
    rem_ysel = list(pg["ysel"])
    rem_b = list(pg["b"])
    rem_gp = [*pg["g2"], *pg["g01"]]
    if not la0_placed:
        rem_ctl = [la0, *rem_ctl]

    # Row 1 (when b_rows == 2, i.e. 4096x128): place ctl left-aligned in central gap so
    # all 13 ADDR/WEB right-edge trunks (from la0 at x>=62 um) share tracks with ctl!
    if spec.b_rows == 2:
        if rem_ctl and sum(it.width for it in rem_ctl) <= gap_w:
            p = _place_in(rem_ctl, gap_lo, gap_hi, align="left")
            assert p is not None
            rows_out.append([*b_groups[1], *p])
            rem_ctl = []
        else:
            rows_out.append(list(b_groups[1]))

    # Upper B rows + pd_top (+ ysel in upper b_groups[0] gap when b_rows == 2).
    top_rows: list[list[Item]] = []
    if spec.b_rows == 2:
        if rem_ysel and sum(it.width for it in rem_ysel) <= gap_w:
            p = _place_in(rem_ysel, gap_lo, gap_hi, spine + 486)
            assert p is not None
            top_rows.append([*b_groups[0], *p])
            rem_ysel = []
        else:
            top_rows.append(list(b_groups[0]))
        top_rows.append([*b_groups[1], *([pd] if pd else [])])
    else:
        top_rows.append([*b_groups[0], *([pd] if pd else [])])

    rep_end = replica[-1].x + replica[-1].width + _WELL_SPACE_NM
    mid_rows: list[list[Item]] = []
    if spec.b_rows == 2:
        # Row 2 (BOT, Ch 1): predecode groups [g2 | g01] strictly inside [gap_lo .. gap_hi].
        if rem_gp:
            p = _place_in(rem_gp, gap_lo, gap_hi, spine)
            if p is None:
                p = _place_in(rem_gp, 0, width_nm, spine)
            assert p is not None
            mid_rows.append(p)
            rem_gp = []
        # Row 3 (TOP, Ch 1): replica + lita (left of b_head, aligned to gap_lo) + b_head
        # shifted slightly right of center (~50.2 um) to minimize Ch 1 congestion -> 15.768 um!
        r3_lo = max(gap_lo, rep_end)
        if rem_lita and rem_b and not rem_ctl and not rem_ysel:
            lita_p = _place_in(rem_lita, r3_lo, gap_hi, align="left")
            assert lita_p is not None
            b_min = lita_p[-1].x + lita_p[-1].width + _WELL_SPACE_NM
            b_w = sum(it.width for it in rem_b)
            # Bias b_head slightly right of spine (+4.3 um) to separate AL/ALN trunks from G2.
            b_want = round((spine - b_w / 2 + 4320) / GATE_PITCH) * GATE_PITCH
            b_x = max(b_min, min(gap_hi - b_w, b_want))
            if b_x >= b_min and b_x + b_w <= gap_hi:
                b_p = _place_in(rem_b, b_x, gap_hi, align="left")
                assert b_p is not None
                mid_rows.append([*replica, *lita_p, *b_p])
                rem_lita = rem_b = []
        right_of_rep = [*rem_lita, *rem_b, *rem_ctl, *rem_ysel]
        if right_of_rep:
            p = _place_in(right_of_rep, r3_lo, gap_hi, spine) or _place_in(
                right_of_rep, rep_end, width_nm, spine
            )
            if p is not None:
                mid_rows.append([*replica, *p])
            else:
                mid_rows.append(list(replica))
                for left in (rem_lita, rem_b, rem_ctl, rem_ysel):
                    if left:
                        pl = _place_in(left, 0, width_nm, spine)
                        assert pl is not None
                        mid_rows.append(pl)
            rem_lita = rem_b = rem_ctl = rem_ysel = []
    else:
        # b_rows == 1 (e.g., 4096x64, 4096x2, 2048x128, 2048x64, 1024x128, 1024x64):
        row_a = [*rem_ctl, *rem_ysel]
        row_b = [*rem_gp, *rem_b, *rem_lita]
        # When flanking corridors exist (`>= 20 um` central gap, e.g. 4096x64/2, 2048x64),
        # keep all non-replica middle cells inside [gap_lo .. gap_hi] when they fit so the
        # outer wings stay 100% open; fall back to up to 56 um on narrower macros (2048x128).
        mid_lo, mid_hi = (gap_lo, gap_hi) if use_corridors else (0, width_nm)
        core_lim = min(mid_hi - mid_lo, 56_000)
        if (
            sum(it.width for it in row_a) <= core_lim
            and sum(it.width for it in row_b) <= min(core_lim, mid_hi - max(mid_lo, rep_end))
        ):
            pa = _place_in(row_a, mid_lo, mid_hi, spine)
            pb = _place_in(row_b, max(mid_lo, rep_end), mid_hi, spine)
            assert pa is not None and pb is not None
            mid_rows.append(pa)
            mid_rows.append([*replica, *pb])
            rem_ctl = rem_ysel = rem_gp = rem_b = rem_lita = []
        else:
            pool = [*rem_ctl, *rem_ysel, *rem_b, *rem_lita, *rem_gp]
            cap = min(mid_hi - mid_lo, max(ROW_TAP_REACH_NM, min(46_000, gap_w)))
            cur, cw = [], 0
            for it in pool:
                if cur and cw + it.width > cap:
                    p = _place_in(cur, mid_lo, mid_hi, spine) or _place_in(cur, 0, width_nm, spine)
                    assert p is not None
                    mid_rows.append(p)
                    cur, cw = [it], it.width
                else:
                    cur.append(it)
                    cw += it.width
            if cur:
                r_lo = max(mid_lo, rep_end) if use_corridors else rep_end
                if sum(it.width for it in cur) <= mid_hi - r_lo:
                    p = _place_in(cur, r_lo, mid_hi, spine)
                    assert p is not None
                    mid_rows.append([*replica, *p])
                elif sum(it.width for it in cur) <= width_nm - rep_end:
                    p = _place_in(cur, rep_end, width_nm, spine)
                    assert p is not None
                    mid_rows.append([*replica, *p])
                else:
                    p = _place_in(cur, mid_lo, mid_hi, spine) or _place_in(cur, 0, width_nm, spine)
                    assert p is not None
                    mid_rows.append(p)
                    mid_rows.append(list(replica))
            else:
                mid_rows.append(list(replica))
            rem_ctl = rem_ysel = rem_gp = rem_b = rem_lita = []

    rows_out = [*rows_out, *mid_rows, *top_rows]
    final_rows = [_make_row(r) for r in rows_out]

    # Verify corridors are truly clear of EVERY cell across all rows (incl. replica).
    corridors: Corridors | None = None
    if use_corridors:
        def _clear(x_lo: int, x_hi: int) -> bool:
            return all(
                it.x + it.width <= x_lo or it.x >= x_hi
                for r in final_rows
                for it in r
            )

        if _clear(raw_gap_lo, gap_lo) and _clear(gap_hi, raw_gap_hi):
            corridors = Corridors(raw_gap_lo, gap_lo, gap_hi, raw_gap_hi)

    final_rows = _break_facing_cycles(final_rows, width_nm, corridors)
    return final_rows, corridors


def control_items(
    spec: MacroSpec,
    max_width: int,
    exported: set[str],
    spine: int | None = None,
) -> list[Item]:
    """Flat list of `Item`s for `spec`'s compacted HD control end (API-compatible
    with :func:`chipforge_asap7.sram6t.control_end.control_items`)."""
    width_nm = spec.control_width_nm
    rows, _ = control_rows(spec, width_nm, exported, spine)
    return [it for r in rows for it in r]


def find_inner_straps(
    corridors: Corridors | None,
    ps_m5_um: tuple[float, ...],
    x0_nm: int = 0,
) -> dict[str, dict[str, int]]:
    """Find two adjacent free M5 tracks (`VSS`, `VDD`, 48 nm apart, >= 96 nm clear
    of every `PS` line) inside each flanking corridor (returned in band frame).

    Returns ``{"left": {"VSS": x0, "VDD": x1}, "right": {"VDD": x2, "VSS": x3}}``
    (symmetric: VSS outer, VDD inner) or ``{}`` when no corridors are present.
    """
    if corridors is None:
        return {}
    ps_nm = sorted(round(x * 1000) for x in ps_m5_um)

    def pick_pair(lo_nm: int, hi_nm: int) -> tuple[int, int] | None:
        start = -(-(lo_nm + 48 - 12) // TRACK) * TRACK + 12
        for x in range(start, hi_nm - TRACK - 36, TRACK):
            if all(abs(x - p) >= 2 * TRACK and abs(x + TRACK - p) >= 2 * TRACK for p in ps_nm):
                return (x, x + TRACK)
        return None

    left = pick_pair(x0_nm + corridors.left_lo, x0_nm + corridors.left_hi)
    right = pick_pair(x0_nm + corridors.right_lo, x0_nm + corridors.right_hi)
    if left is None or right is None:
        return {}
    return {
        "left": {"VSS": left[0], "VDD": left[1]},
        "right": {"VDD": right[0], "VSS": right[1]},
    }


def plan_row_ys(
    rows: list[list[Item]],
    x0: float,
    x1: float,
    targets: list[Target],
    edge: set[str],
    blocked: tuple[float, ...] = (),
    y_track: int = 12,
) -> tuple[list[tuple[int, int]], int]:
    """Pure-Python (gdstk-free) channel routing matching `route_control_end` to
    return exact ``(row_ys, height_nm)`` in control-end frame."""
    channels = [_Channel() for _ in range((len(rows) + 1) // 2)]
    x0_nm = round(x0 * 1000)
    for s, row in enumerate(rows):
        for it in row:
            for net, (x, _) in [*it.pins(), *it.taps()]:
                channels[s // 2].pins[net].append((x0_nm + it.x + x, "lo" if s % 2 == 0 else "hi"))
    where: dict[str, list[int]] = defaultdict(list)
    for c, ch in enumerate(channels):
        for net in ch.pins:
            where[net].append(c)
    top_edge = len(channels)
    risers: list[tuple[str, int, int, int]] = []
    used: dict[int, list[tuple[int, int]]] = defaultdict(list)
    blocked_nm = [round(b * 1000) for b in blocked]
    x_lo, x_hi = x0_nm + TRACK // 2, round(x1 * 1000) - TRACK // 2
    padded: set[int] = set()

    def free(x: int, lo: int, hi: int) -> bool:
        if not x_lo <= x <= x_hi or any(abs(x - b) <= TRACK for b in blocked_nm):
            return False
        if not all(hi < a or lo > b for a, b in used[x]):
            return False
        return not any(
            (lo >= 0 and b == lo) or (hi < top_edge and a == hi)
            for n in (x - TRACK, x + TRACK)
            for a, b in used[n]
        )

    def place(net: str, x_want: float, lo: int, hi: int, pad: bool = False, direction: int = 0) -> int:
        x = _snap_track(x_want)
        if direction and (x - x_want) * direction < 0:
            x += direction * TRACK
        for step in range(400):
            cands = (
                (x + step * TRACK, x - step * TRACK)
                if not direction
                else (x + direction * step * TRACK,)
            )
            for cand in cands:
                near = (cand - TRACK, cand + TRACK)
                if not free(cand, lo, hi) or any(n in padded for n in near):
                    continue
                if pad and not all(free(n, lo, hi) for n in near):
                    continue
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
    riser_of: dict[int, tuple[str, int, int, int]] = {}
    for net in sorted(by_net, key=lambda n: not any(t.first for t in by_net[n])):
        for t in by_net[net]:
            place(net, t.x * 1000, -1, top_edge, t.pad, t.direction)
            riser_of[id(t)] = risers[-1]
    in_order = [t for ts in by_net.values() for t in ts]
    risers[:] = [riser_of[id(t)] for t in in_order]
    for net, cs in where.items():
        if len(cs) > 1 and net not in by_net:
            xs = [x for c in cs for x, _ in channels[c].pins[net]]
            place(net, median(xs), -1, top_edge)

    right_nm = round(x1 * 1000)
    edge_channel = {n: where[n][0] for n in edge if n in where}
    for c, ch in enumerate(channels):
        for net, pins in ch.pins.items():
            xs = [x for x, _ in pins]
            xs += [x for n, x, lo, hi in risers if n == net and lo <= c <= hi]
            if edge_channel.get(net) == c:
                xs.append(right_nm - 2 * TRUNK_END)
            ch.spans[net] = (_end(min(xs) - 24, -1), _end(max(xs) + 24, 1))
        here = frozenset(n for n, c2 in edge_channel.items() if c2 == c)
        _assign_tracks(ch, ch.spans, here, 1)

    y = 0
    row_ys: list[tuple[int, int]] = []
    for s, row in enumerate(rows):
        flipped = s % 2 == 1
        if flipped:
            ch = channels[s // 2]
            last = max(ch.tracks.values(), default=0)
            top = max(ch.y0 + last * TRACK + CHANNEL_MARGIN, ch.bottom + CHANNEL_MIN)
            y = -(-top // FIN) * FIN
            ch.top = y
        h = row[0].height
        row_ys.append((y, y + h))
        y += h
        if not flipped:
            ch = channels[s // 2]
            ch.bottom = y
            ch.y0 = y + CHANNEL_MARGIN + (y_track - y - CHANNEL_MARGIN) % TRACK
            while ch.y0 < y + CHANNEL_MARGIN:
                ch.y0 += TRACK
            if s == len(rows) - 1:
                last = max(ch.tracks.values(), default=0)
                y = -(-(ch.y0 + last * TRACK + CHANNEL_MARGIN) // FIN) * FIN
                ch.top = y
    return row_ys, y


def _subtract_intervals(
    lo: int, hi: int, blocked: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Return open sub-intervals of `[lo, hi]` after subtracting `blocked`."""
    open_spans = [(lo, hi)]
    for b0, b1 in sorted(blocked):
        next_spans: list[tuple[int, int]] = []
        for s0, s1 in open_spans:
            if b1 <= s0 or b0 >= s1:
                next_spans.append((s0, s1))
            else:
                if b0 > s0:
                    next_spans.append((s0, b0))
                if b1 < s1:
                    next_spans.append((b1, s1))
        open_spans = next_spans
    return open_spans


def extract_wing_boxes(
    rows: list[list[Item]],
    row_ys: list[tuple[int, int]],
    block_y: int,
    supply: dict[str, dict[str, int]],
    corridors: Corridors | None = None,
    inner_straps: dict[str, dict[str, int]] | None = None,
    cell_spec: DecapCellSpec | None = None,
    x0_nm: int = 0,
    min_y_nm: int | None = None,
    max_y_nm: int | None = None,
) -> tuple[WingBox, ...]:
    """Compute maximal, DRC-clean `WingBox` rectangles inside `control_end` (band frame).

    Guarantees:
    * `>= 108 nm` (`WELL.S.1`) clearance from every `control_end` row cell,
    * `27 nm` fin-grid aligned Y and `54 nm` CPP aligned X,
    * `>= 54 nm` rail-to-rail Y clearance on every shared vertical M3 supply strap
      (Guardrail #2),
    * zero M1 rail overlap with `control_end` rows (when `inner_straps` are
      present, outer wings are 100% clear of `control_end` M1; when absent,
      only inter-row channel gaps are used),
    * exact horizontal alignment to the adjacent supply strap (`~126..300 nm`).
    """
    tile = cell_spec or DecapCellSpec(fins=DEFAULT_DECAP_FINS, fingers=DEFAULT_DECAP_FINGERS)
    tw, th = tile.width_nm, tile.height_nm
    y_bot = block_y + row_ys[0][0]
    y_top = block_y + row_ys[-1][1]
    if min_y_nm is not None:
        y_bot = max(y_bot, min_y_nm)
    if max_y_nm is not None:
        y_top = min(y_top, max_y_nm)

    # Outer X limits clear of edge M3 straps (and snapped to 54 nm CPP grid).
    outer_l_x = max(supply["left"].values())
    outer_r_x = min(supply["right"].values())
    x_safe_lo = -(-(outer_l_x + _STRAP_CLEAR_NM) // GATE_PITCH) * GATE_PITCH
    x_safe_hi = ((outer_r_x - _STRAP_CLEAR_NM) // GATE_PITCH) * GATE_PITCH

    # Control-end rail Ys attached to each vertical strap pair (for >= 54 nm guard).
    strap_ctrl_ys: dict[str, set[int]] = {
        "outer_left": set(),
        "outer_right": set(),
        "inner_left": set(),
        "inner_right": set(),
    }
    has_inner = bool(corridors and inner_straps)
    for (ry0, ry1), row in zip(row_ys, rows, strict=True):
        yb0, yb1 = block_y + ry0, block_y + ry1
        if has_inner:
            assert corridors is not None
            for it in row:
                if it.x == 0:
                    strap_ctrl_ys["outer_left"].update((yb0, yb1))
                if it.x + it.width <= corridors.left_lo:
                    strap_ctrl_ys["inner_left"].update((yb0, yb1))
                elif it.x >= corridors.right_hi:
                    strap_ctrl_ys["inner_right"].update((yb0, yb1))
                else:
                    strap_ctrl_ys["inner_left"].update((yb0, yb1))
                    strap_ctrl_ys["inner_right"].update((yb0, yb1))
        else:
            strap_ctrl_ys["outer_left"].update((yb0, yb1))
            strap_ctrl_ys["outer_right"].update((yb0, yb1))

    # Candidate X zones in band frame: (base_name, zx0, zx1, strap_side, align_to_right)
    zones: list[tuple[str, int, int, str, bool]] = []
    if has_inner:
        assert corridors is not None and inner_straps is not None
        b_left_xs = [
            x0_nm + it.x for r in rows for it in r if it.x > 0 and it.x + it.width <= corridors.left_lo
        ]
        b_right_x1s = [
            x0_nm + it.x + it.width for r in rows for it in r if it.x >= corridors.right_hi
        ]
        if b_left_xs and b_right_x1s:
            bL_x0 = min(b_left_xs)
            bR_x1 = max(b_right_x1s)
            il_min = min(inner_straps["left"].values())
            ir_max = max(inner_straps["right"].values())
            zones.append(("W_R_outer", -(-(bR_x1 + _WELL_SPACE_NM) // GATE_PITCH) * GATE_PITCH, x_safe_hi, "outer_right", True))
            zones.append(("W_L_outer", x_safe_lo, ((bL_x0 - _WELL_SPACE_NM) // GATE_PITCH) * GATE_PITCH, "outer_left", False))
            r_in_lo = -(-(max(x0_nm + corridors.right_lo + _WELL_SPACE_NM, ir_max + _STRAP_CLEAR_NM)) // GATE_PITCH) * GATE_PITCH
            zones.append(("W_R_inner", r_in_lo, (bR_x1 // GATE_PITCH) * GATE_PITCH, "inner_right", False))
            l_in_hi = (min(x0_nm + corridors.left_hi - _WELL_SPACE_NM, il_min - _STRAP_CLEAR_NM) // GATE_PITCH) * GATE_PITCH
            zones.append(("W_L_inner", -(-bL_x0 // GATE_PITCH) * GATE_PITCH, l_in_hi, "inner_left", True))
    else:
        non_rep = [it for r in rows for it in r if "_r0" not in it.name and "_r1" not in it.name]
        if non_rep:
            min_x = min(x0_nm + it.x for it in non_rep)
            max_x = max(x0_nm + it.x + it.width for it in non_rep)
            zones.append(("W_L_outer", x_safe_lo, ((min_x - _WELL_SPACE_NM) // GATE_PITCH) * GATE_PITCH, "outer_left", False))
            zones.append(("W_R_outer", -(-(max_x + _WELL_SPACE_NM) // GATE_PITCH) * GATE_PITCH, x_safe_hi, "outer_right", True))

    # Collect channel M3 pin Xs per channel so wing decap internal M3 straps NEVER
    # cross a control_end channel M3 pin stub.
    n_channels = len(rows) // 2
    ch_pin_xs: list[list[int]] = []
    for c in range(n_channels):
        xs_c = [
            x0_nm + it.x + px
            for s in (2 * c, 2 * c + 1)
            for it in rows[s]
            for _, (px, _) in [*it.pins(), *it.taps()]
        ]
        ch_pin_xs.append(sorted(xs_c))

    boxes: list[WingBox] = []
    for base_name, zx0, zx1, strap_side, align_right in zones:
        if zx1 - zx0 < tw:
            continue
        # If a zone is left-aligned (or inner-left) and has 1-2 stray replica pins
        # near its left edge (e.g. RWLR at 162 nm, RB_T* at ~20.4 um), trim zx0 past
        # them so the open channel stays usable without any M3 stub overlap.
        if base_name in ("W_L_outer", "W_L_inner"):
            for xs_c in ch_pin_xs:
                near_left = [px for px in xs_c if zx0 - 36 <= px <= zx0 + 2 * tw]
                in_rest = [px for px in xs_c if zx0 + 2 * tw < px <= zx1 + 36]
                if near_left and not in_rest:
                    trimmed = -(-(max(near_left) + 54) // GATE_PITCH) * GATE_PITCH
                    if zx1 - trimmed >= tw:
                        zx0 = trimmed
        cols = (zx1 - zx0) // tw
        actual_w = cols * tw
        ax0 = (zx1 - actual_w) if align_right else zx0
        ax1 = ax0 + actual_w

        # Subtract every row whose cells OR drawn M1 rail bridge (matching
        # `centre._tie_control_and_inner_straps`) overlap [ax0, ax1], AND every
        # channel that carries any control_end M3 pin stub inside [ax0-36, ax1+36].
        blocked_y: list[tuple[int, int]] = []
        for (ry0, ry1), row in zip(row_ys, rows, strict=True):
            yb0, yb1 = block_y + ry0, block_y + ry1
            row_hits = not has_inner or any(
                x0_nm + it.x < ax1 + _WELL_SPACE_NM and x0_nm + it.x + it.width > ax0 - _WELL_SPACE_NM
                for it in row
            )
            if not row_hits and has_inner:
                assert corridors is not None and inner_straps is not None
                il_min = min(inner_straps["left"].values()) - 15
                il_max = max(inner_straps["left"].values()) + 15
                ir_min = min(inner_straps["right"].values()) - 15
                ir_max = max(inner_straps["right"].values()) + 15
                left_its = [it for it in row if it.x + it.width <= corridors.left_lo]
                mid_its = [
                    it
                    for it in row
                    if it.x >= corridors.left_hi and it.x + it.width <= corridors.right_lo
                ]
                right_its = [it for it in row if it.x >= corridors.right_hi]
                m1_spans: list[tuple[int, int]] = []
                if left_its:
                    lo_x = min(x0_nm + it.x for it in left_its)
                    m1_spans.append((min(supply["left"].values()) - 15 if lo_x == x0_nm else lo_x, il_max))
                if mid_its:
                    m1_spans.append((il_min, ir_max))
                if right_its:
                    hi_x = max(x0_nm + it.x + it.width for it in right_its)
                    m1_spans.append((ir_min, hi_x))
                row_hits = any(sx0 < ax1 + 36 and sx1 > ax0 - 36 for sx0, sx1 in m1_spans)
            if row_hits:
                blocked_y.append((yb0 - _WELL_SPACE_NM, yb1 + _WELL_SPACE_NM))
        for c, xs_c in enumerate(ch_pin_xs):
            if any(ax0 - 36 <= px <= ax1 + 36 for px in xs_c):
                ch_y0 = block_y + row_ys[2 * c][1]
                ch_y1 = block_y + row_ys[2 * c + 1][0]
                blocked_y.append((ch_y0, ch_y1))

        spans = _subtract_intervals(y_bot, y_top, blocked_y)
        ctrl_ys = strap_ctrl_ys[strap_side]
        placed_spans: list[tuple[int, int]] = []
        for s0, s1 in spans:
            wy0 = -(-s0 // FIN) * FIN
            wy1 = (s1 // FIN) * FIN
            if wy1 - wy0 < th:
                continue
            # Ensure every decap rail `wy0 + k * th` clears `ctrl_ys` on the shared strap by >= 54 nm.
            chosen: tuple[int, int] | None = None
            for shift in (0, FIN, 2 * FIN, 3 * FIN):
                y_try = wy0 + shift
                max_r = (wy1 - y_try) // th
                for nr in range(max_r, 0, -1):
                    rails = [y_try + k * th for k in range(nr + 1)]
                    if all(abs(ry - cy) >= _RAIL_CLEAR_NM for ry in rails for cy in ctrl_ys):
                        if chosen is None or nr > chosen[1]:
                            chosen = (y_try, nr)
                        break
            if chosen is not None:
                placed_spans.append(chosen)
        n_placed = len(placed_spans)
        for idx, (y_start, n_rows) in enumerate(placed_spans):
            if n_placed == 1:
                suffix = ""
            elif n_placed == 2:
                suffix = ("_bot", "_top")[idx]
            elif n_placed == 3:
                suffix = ("_bot", "_mid", "_top")[idx]
            else:
                suffix = f"_{idx}"
            boxes.append(
                WingBox(
                    name=f"{base_name}{suffix}",
                    x0=ax0,
                    y0=y_start,
                    x1=ax1,
                    y1=y_start + n_rows * th,
                    strap_side=strap_side,
                    cols=cols,
                    rows=n_rows,
                )
            )
    return tuple(boxes)


def build_control_end(
    spec: MacroSpec,
    library: Any,
    x0: float,
    x1: float,
    targets: list[Target],
    edge: set[str],
    blocked: tuple[float, ...] = (),
    y_track: int = 12,
    ps_m5: tuple[float, ...] = (),
) -> tuple[ControlEnd, list[list[Item]], list[tuple[int, int]], Corridors | None, dict[str, dict[str, int]]]:
    """Build `spec`'s compacted HD control end and return
    ``(control, rows, row_ys, corridors, inner_straps)``."""
    x0_nm = round(x0 * 1000)
    width_nm = round((x1 - x0) * 1000)
    exported = {t.net for t in targets} | edge
    spine_xs = [t.x for t in targets if t.net == "PRECHN"]
    spine_nm = round((sum(spine_xs) / len(spine_xs) - x0) * 1000) if spine_xs else width_nm // 2
    rows, corridors = control_rows(spec, width_nm, exported, spine_nm)
    inner_straps = find_inner_straps(corridors, ps_m5, x0_nm=x0_nm)
    inner_blocked = tuple(x / 1000.0 for side in inner_straps.values() for x in side.values())
    items = [it for r in rows for it in r]
    if wide := [it.name for it in items if it.x + it.width > width_nm]:
        raise ValueError(f"rows wider than the control end's {width_nm} nm: {wide}")
    name = f"sram6t_hd_ctl_{spec.words}x{spec.bits}"
    all_blocked = blocked + inner_blocked
    control = route_control_end(items, name, library, x0, x1, targets, edge, all_blocked, y_track)
    row_ys, planned_h = plan_row_ys(rows, x0, x1, targets, edge, all_blocked, y_track)
    if planned_h != round(control.height * 1000):
        raise RuntimeError(
            f"planned control height {planned_h} nm != drawn {round(control.height * 1000)} nm"
        )
    return control, rows, row_ys, corridors, inner_straps


def wing_decap_counts(spec: MacroSpec) -> tuple[tuple[str, int, int], ...]:
    """Pure-Python (gdstk-free) wing decap `(name, cols, rows)` list for `spec`,
    guaranteed identical to `build_centre_band` so flat `macro_cdl(spec)` matches
    drawn `CentreBand.netlist` device-for-device in `gdsbend` LVS."""
    if not getattr(spec, "decap", True):
        return ()
    from ..sram1r1w.band import band_foot
    from ..sram6t.band import rank_band_height, rank_layout_row
    from ..sram6t.centre import (
        GAP_CLEAR,
        LITERAL_PITCH,
        SPINE_NETS,
        SUPPLY_MARGIN,
        _fin_up,
        _gap_track,
    )
    from ..sram6t.periphery import BITCELL_NM, STRIP_OVERHANG_NM
    from .column import io_spec
    from .strips import ONE_TAP_STRIP_UM
    from .supply import straps

    io = io_spec()
    half_w_nm = spec.half_end_nm + (spec.wordlines + 2) * BITCELL_NM
    col_w_nm = 2 * half_w_nm + io.width
    x_left_nm = -STRIP_OVERHANG_NM
    x_right_nm = col_w_nm + STRIP_OVERHANG_NM
    x_left, x_right, width = x_left_nm / 1000.0, x_right_nm / 1000.0, col_w_nm / 1000.0
    centre = width / 2.0

    # Reconstruct slice SEL Xs (pure arithmetic matching strips.py + array.py).
    array_x_nm = spec.half_end_nm
    two_tap = (array_x_nm + spec.wordlines * BITCELL_NM + STRIP_OVERHANG_NM) / 1000.0 > ONE_TAP_STRIP_UM
    strip_end_nm = half_w_nm + (BITCELL_NM if two_tap else 0)
    strip_end = strip_end_nm / 1000.0
    sel_offset_nm = round(spec.slice.pin_positions["SEL"][1][0])
    xs = [(array_x_nm + 4 * k * BITCELL_NM + sel_offset_nm) / 1000.0 for k in range(spec.slices)]
    sel_r = [width - x for x in xs]

    ph_nm = spec.slice.height
    ph = ph_nm / 1000.0
    outer = "n" if spec.slice.rails[0][1] == "VSS" else "p"
    bands = rank_band_height(spec)  # type: ignore[arg-type]
    rows_rank = {
        side: rank_layout_row(spec, side, xs, x_left, centre - 0.027, outer, bands, strip_end)  # type: ignore[arg-type]
        for side in SIDES
    }
    h = rows_rank["L"].height
    foot = round(band_foot(ph) * 1000)
    y_track = 12
    t2 = _gap_track(foot + h + GAP_CLEAR, y_track)
    block_y = round(_fin_up(t2 + CONTROL_GAP_CLEAR, foot))
    ps_m5 = tuple(_snap_track(x * 1000) / 1000.0 for x in [*xs, *sel_r])
    supply = straps(x_left_nm, x_right_nm)
    strap_m5 = tuple(x / 1000.0 for side in supply.values() for x in side.values())

    # Reconstruct exact targets matching sram6t_hd/centre.py:centre_targets.
    io_x = half_w_nm / 1000.0
    pins = io.pin_positions
    has_dlck = "DLCK" in pins and "DLCKB" in pins and getattr(spec, "dlck_m5_tracks", 0) > 0
    spine_nets = {**SPINE_NETS, **({"DLCK": "DLCK", "DLCKB": "DLCKB"} if has_dlck else {})}
    targets = [Target(net, io_x + pins[pin][1][0] / 1000.0) for pin, net in spine_nets.items()]
    for _ in range(spec.sae_m5_tracks - 1):
        targets.append(Target("SAE", io_x + pins["SAE"][1][0] / 1000.0))
    for net, pin in (("wrena", "WRENA"), ("wrenan", "WRENAN")):
        for _ in range(spec.wrena_m5_tracks - 1):
            targets.append(Target(net, io_x + pins[pin][1][0] / 1000.0))
    if has_dlck:
        for net, pin in (("DLCK", "DLCK"), ("DLCKB", "DLCKB")):
            for _ in range(spec.dlck_m5_tracks - 1):
                targets.append(Target(net, io_x + pins[pin][1][0] / 1000.0))
    for pin in ("PRECHN", "PRECHN_R"):
        x = io_x + pins[pin][1][0] / 1000.0
        for _ in range(spec.prechn_m5_tracks - 1):
            targets.append(Target("PRECHN", x, direction=1 if x > centre else -1))
    # Only emit DL<*> targets if DIN latches are still in control_end (backwards safety).
    has_din_in_band = any(d.startswith("DIN<") for chunk in spec.access_latches for d, _ in chunk)
    if has_din_in_band:
        for i in range(spec.bits):
            edge_side = "top" if spec.half_of(i) == "U" else "bottom"
            targets.append(Target(f"DL<{i}>", io_x + pins["D"][1][0] / 1000.0, (edge_side,), direction=1))
    x0 = x_left + SUPPLY_MARGIN
    x1 = x_right
    x0_nm = round(x0 * 1000)
    b_xs = b_riser_nm(spec) if spec.b_split else {}
    for j in range(4):
        inset = 0.048 + j * TRACK / 1000.0
        b_pair = (strip_end - inset, width - strip_end + inset)
        if spec.b_split:
            b_pair = tuple(x0 + bx / 1000.0 for bx in b_xs[j])
        targets += [Target(f"B[{j}]", bx, first=True) for bx in b_pair]
    for i, net in enumerate(rows_rank["L"].right):
        targets.append(Target(net, centre + 0.15 + i * LITERAL_PITCH, ("top",), pad=True, direction=1))
    for net in rows_rank["L"].inputs:
        if net not in rows_rank["L"].right:
            _, (px, _) = rows_rank["L"].pin_positions[net]
            targets.append(Target(net, x_left + px / 1000.0, ("top",), pad=True, first=True))
    # Replica targets (matching replica.py: TAP_FROM_SPINE = 0.120, array_x + 0.054).
    targets.append(Target("RBLR", io_x + 0.120, ("top",)))
    targets.append(Target("RWLR", (array_x_nm + 54) / 1000.0, ("top",)))
    for i, net in enumerate(rows_rank["R"].right):
        targets.append(Target(net, centre - 0.15 - i * LITERAL_PITCH, ("bottom",), pad=True, direction=-1))
    for net in rows_rank["R"].inputs:
        if net not in rows_rank["R"].right:
            _, (px, _) = rows_rank["R"].pin_positions[net]
            targets.append(Target(net, 2 * centre - (x_left + px / 1000.0), ("bottom",), pad=True, first=True))

    edge = {"CLK", "CEB", "WEB", *(f"ADDR<{k}>" for k in range(spec.address_bits))}
    if has_din_in_band:
        edge |= {f"DIN<{i}>" for i in range(spec.bits)}

    width_nm = round((x1 - x0) * 1000)
    exported = {t.net for t in targets} | edge
    spine_xs = [t.x for t in targets if t.net == "PRECHN"]
    spine_nm = round((sum(spine_xs) / len(spine_xs) - x0) * 1000) if spine_xs else width_nm // 2
    rows, corridors = control_rows(spec, width_nm, exported, spine_nm)
    inner_straps = find_inner_straps(corridors, ps_m5, x0_nm=x0_nm)
    inner_blocked = tuple(x / 1000.0 for side in inner_straps.values() for x in side.values())
    row_ys, _ = plan_row_ys(
        rows, x0, x1, targets, edge, ps_m5 + strap_m5 + inner_blocked, round((y_track - block_y) % TRACK)
    )
    boxes = extract_wing_boxes(
        rows,
        row_ys,
        block_y,
        supply,
        corridors,
        inner_straps,
        x0_nm=x0_nm,
        min_y_nm=round(t2) + 66,
    )
    return tuple((wb.name, wb.cols, wb.rows) for wb in boxes)


def wing_decap_cdl(spec: MacroSpec) -> tuple[str, list[str]]:
    """Pure-Python (gdstk-free) wing decap CDL ``(subckts_cdl, instance_lines)``
    for :func:`chipforge_asap7.sram6t_hd.periphery.macro_cdl`, matching the
    drawn :class:`~chipforge_asap7.sram6t_hd.centre.CentreBand` device-for-device."""
    counts = wing_decap_counts(spec)
    if not counts:
        return "", []
    tile = DecapCellSpec(fins=DEFAULT_DECAP_FINS, fingers=DEFAULT_DECAP_FINGERS)
    blocks = [decap_netlist(tile, include_end=False).rstrip()]
    insts: list[str] = []
    prefix = f"sram6t_hd_centre_{spec.words}x{spec.bits}"
    for wb_name, cols, rows in counts:
        subckt = f"{prefix}_{wb_name}"
        body = [f"XD_{r}_{c} VDD VSS {tile.name}" for r in range(rows) for c in range(cols)]
        blocks.append("\n".join([f".SUBCKT {subckt} VDD VSS", *body, f".ENDS {subckt}"]))
        insts.append(f"XW_{wb_name} VDD VSS {subckt}")
    return "\n".join(blocks) + "\n", insts
