"""The 6T 1:1:1 HD macro's compacted centre band: wordline strips, rank, control end,
wing MOSCAP decap arrays, and replica column.

Compacts :mod:`chipforge_asap7.sram6t_hd.control_end` into 4-6 tight rows (2-3 M4
channels, shrinking 64 KiB ``4096x128`` centre band height from 30.024 um to
15.768 um once ``DIN`` latches move into the column IO spine), routes ``DLCK``/
``DLCKB`` when present on the spine, places flanking inner M3+M5 supply straps
inside open vertical corridors (stopping inner M3 strictly at ``block_top`` and
tying inner M5 up to the replica column's exact M4 supply bars), and tiles
DRC/LVS-clean :mod:`chipforge_asap7.sram6t_hd.wing_blocks` MOSCAP decap arrays
into the open wing pockets when ``spec.decap`` is enabled.

Leaves :mod:`chipforge_asap7.sram6t` (1:2:2) 100% untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from ..devices.gate_row import GateRowSpec
from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.band import _row_cdl, _to_um, band_foot
from ..sram1r1w.strips import _via_cells
from ..sram6t.band import SIDES, _labels, _strip_net, rank_band_height, rank_layout_row
from ..sram6t.centre import (
    END_ABOVE,
    END_BELOW,
    FIN,
    GAP_CLEAR,
    LITERAL_PITCH,
    REPLICA_CLEAR,
    SPINE_NETS,
    SUPPLY_MARGIN,
    THROUGH_NETS,
    TRACK,
    TRUNK_CLEAR,
    _fin_up,
    _gap_track,
    _shape,
)
from ..sram6t.control_end import ControlEnd, Item, Target, _snap_track
from ..sram6t.jogs import Shape, conflict, pack_jogs, span
from ..sram6t.periphery import SUPPLY_MARGIN_NM
from ..sram6t.stack import _cdl_blocks
from ..sram6t.supply import (
    DROP_PITCH,
    GRID_PAD,
    GRID_X,
    M2_SPACE,
    M3_SPACE,
    PAD,
    TRACK_OFFSET,
    VIA_SPACE,
    _box,
    _near,
)
from .array import half_geometry
from .cells import CellLibrary
from .column import M3_SPACE as COL_M3_SPACE
from .column import ColumnSpec, build_column, column_pins, io_spec
from .control_end import (
    CONTROL_GAP_CLEAR,
    Corridors,
    WingBox,
    b_riser_nm,
    build_control_end,
    extract_wing_boxes,
)
from .periphery import MacroSpec, wordline_net
from .replica import (
    END,
    build_replica_column,
    replica_column_netlist,
    replica_nets,
    replica_targets,
)
from .replica import _name as replica_name
from .strips import build_strips, strips_netlist, strips_pins
from .supply import straps, tie_band
from .wing_blocks import WingDecapArray, build_wing_decap_array

__all__ = ["CentreBand", "build_centre_band", "centre_targets"]

M1 = LAYERS["M1"]["layer"]
M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
V1 = LAYERS["V1"]["layer"]
V2 = LAYERS["V2"]["layer"]
V3 = LAYERS["V3"]["layer"]
V4 = LAYERS["V4"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
#: M3 endcap past outer V2 on inner vertical supply straps (nm, matches wing_blocks).
_INNER_M3_END_CAP = 17
#: M1/M2 horizontal overhang past strap center for V1/V2 pads (nm).
_STRAP_M1_ENC = 15
#: Periodic vertical M5 strap pitch across wide wing decap pockets (nm = 4 tiles).
_WING_M5_PITCH_NM = 4_320
#: Minimum edge-to-edge M5 spacing (nm) from wing M5 straps to existing M5 (96 nm c-to-c).
_WING_M5_EDGE_SPACE = 72
#: Minimum edge-to-edge V3/V4 cut clearances (nm) when dropping supply-bridge vias.
_V3_SPACE = 36
_V4_SPACE = 48


def _has_din_in_band(spec: MacroSpec) -> bool:
    """Whether `spec.access_latches` still carries `DIN<*>` latches in the centre band."""
    return any(d.startswith("DIN<") for chunk in spec.access_latches for d, _ in chunk)


def _hd_spine_nets(spec: MacroSpec) -> dict[str, str]:
    """Spine pin -> macro net mapping, adding `DLCK`/`DLCKB` when present on the spine."""
    pins = io_spec().pin_positions
    has_dlck = (
        "DLCK" in pins
        and "DLCKB" in pins
        and getattr(spec, "dlck_m5_tracks", 0) > 0
    )
    if not has_dlck:
        return dict(SPINE_NETS)
    return {**SPINE_NETS, "DLCK": "DLCK", "DLCKB": "DLCKB"}


def _hd_edge_nets(spec: MacroSpec) -> set[str]:
    """Right-edge M4 input pins of the HD centre band (omits `DIN<*>` once in spine)."""
    nets = {"CLK", "CEB", "WEB", *(f"ADDR<{k}>" for k in range(spec.address_bits))}
    if _has_din_in_band(spec):
        nets |= {f"DIN<{i}>" for i in range(spec.bits)}
    return nets


@dataclass(frozen=True)
class CentreBand:
    cell: Any
    column: Any
    strips: Any
    rows: dict[str, GateRowSpec]
    control: ControlEnd
    bottom: float
    top: float
    netlist: str
    pins: tuple[str, ...]
    replica: tuple[float, float] = (0.0, 0.0)
    straps: dict[str, dict[str, int]] = field(default_factory=dict)
    wing_boxes: tuple[WingBox, ...] = ()
    inner_straps: dict[str, dict[str, int]] = field(default_factory=dict)
    decap_tiles: int = 0
    decap_cap_fF: float = 0.0


def centre_targets(
    spec: MacroSpec,
    cells: CellLibrary,
    strips: Any,
    rows: dict[str, GateRowSpec],
    width: float,
) -> list[Target]:
    """Where the HD centre band takes each control/decode/data net off the control end."""
    io_x = half_geometry(cells, spec.wordlines)["width"]
    pins = io_spec().pin_positions
    centre = width / 2
    spine_nets = _hd_spine_nets(spec)
    targets = [Target(net, io_x + pins[pin][1][0] / 1000) for pin, net in spine_nets.items()]
    for _ in range(spec.sae_m5_tracks - 1):
        targets.append(Target("SAE", io_x + pins["SAE"][1][0] / 1000))
    for net, pin in (("wrena", "WRENA"), ("wrenan", "WRENAN")):
        for _ in range(spec.wrena_m5_tracks - 1):
            targets.append(Target(net, io_x + pins[pin][1][0] / 1000))
    if "DLCK" in spine_nets:
        dlck_tracks = getattr(spec, "dlck_m5_tracks", 1)
        for net, pin in (("DLCK", "DLCK"), ("DLCKB", "DLCKB")):
            for _ in range(dlck_tracks - 1):
                targets.append(Target(net, io_x + pins[pin][1][0] / 1000))
    for pin in ("PRECHN", "PRECHN_R"):
        x = io_x + pins[pin][1][0] / 1000
        for _ in range(spec.prechn_m5_tracks - 1):
            targets.append(Target("PRECHN", x, direction=1 if x > centre else -1))
    if _has_din_in_band(spec):
        for i in range(spec.bits):
            edge = "top" if spec.half_of(i) == "U" else "bottom"
            targets.append(
                Target(f"DL<{i}>", io_x + pins["D"][1][0] / 1000, (edge,), direction=1)
            )
    _, _, strip_end, _ = edge_boundary(next(r.cell for r in strips.references))
    control_x0 = (
        width / 2 - (spec.control_width_nm + SUPPLY_MARGIN_NM) / 2000 + SUPPLY_MARGIN
    )
    b_xs = b_riser_nm(spec) if spec.b_split else {}
    for j in range(4):
        inset = 0.048 + j * TRACK / 1000
        xs = (strip_end - inset, width - strip_end + inset)
        if spec.b_split:
            xs = tuple(control_x0 + x / 1000 for x in b_xs[j])
        targets += [Target(f"B[{j}]", x, first=True) for x in xs]
    x_left, _, _, _ = edge_boundary(strips)
    for i, net in enumerate(rows["L"].right):
        targets.append(
            Target(net, centre + 0.15 + i * LITERAL_PITCH, ("top",), pad=True, direction=1)
        )
    for net in rows["L"].inputs:
        if net not in rows["L"].right:
            _, (px, _) = rows["L"].pin_positions[net]
            targets.append(Target(net, x_left + px / 1000, ("top",), pad=True, first=True))
    for net, x in replica_targets(spec, cells).items():
        targets.append(Target(net, x, ("top",)))
    for i, net in enumerate(rows["R"].right):
        targets.append(
            Target(
                net, centre - 0.15 - i * LITERAL_PITCH, ("bottom",), pad=True, direction=-1
            )
        )
    for net in rows["R"].inputs:
        if net not in rows["R"].right:
            _, (px, _) = rows["R"].pin_positions[net]
            targets.append(
                Target(
                    net, 2 * centre - (x_left + px / 1000), ("bottom",), pad=True, first=True
                )
            )
    return targets


def _replica_supply_tie_ys(
    replica_cell: Any,
    rep_y: int,
    supply: dict[str, dict[str, int]],
) -> dict[str, int]:
    """Read the replica column's exact full-width M4 `VSS` and `VDD` tie Ys
    (band frame, nm) directly from `replica_cell` (never hardcoding `TIE_Y`)."""
    vss_l = supply["left"]["VSS"] - PAD
    vdd_l = supply["left"]["VDD"] - PAD
    vss_r = supply["right"]["VSS"] + PAD
    vdd_r = supply["right"]["VDD"] + PAD
    tie_ys: dict[str, int] = {}
    for p in replica_cell.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.layer != M4 or p.datatype != 0:
            continue
        x0, y0, x1, y1 = _box(p)
        if y1 - y0 != 24:
            continue
        if x0 <= vss_l and x1 >= vss_r:
            tie_ys["VSS"] = rep_y + (y0 + y1) // 2
        elif vss_l < x0 <= vdd_l and vdd_r <= x1 < vss_r:
            tie_ys["VDD"] = rep_y + (y0 + y1) // 2
    if set(tie_ys) != {"VSS", "VDD"}:
        raise RuntimeError(
            f"could not locate replica column's full-width M4 VSS/VDD ties (found {tie_ys})"
        )
    return tie_ys


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _tie_control_and_inner_straps(
    cell: Any,
    library: Any,
    rows: list[list[Item]],
    row_ys: list[tuple[int, int]],
    block_y: int,
    block_top: int,
    x0_nm: int,
    supply: dict[str, dict[str, int]],
    corridors: Corridors | None,
    inner_straps: dict[str, dict[str, int]],
    replica_cell: Any,
    rep_y: int,
    wing_arrays: list[tuple[WingBox, WingDecapArray]] = [],
) -> None:
    """Tie all `control_end` rows, flanking inner M3+M5 straps, wing M5 straps,
    and dense horizontal M4 supply bridges across the control end and wing decap.

    Enforces Guardrails #1 and #2 while solving H1 (low-R inner straps) & H2 (low-RC decap):
    * Inner M3 straps stop strictly at `block_top + 17` nm (never entering `rep_y`).
    * Inner M5 straps and periodic wing M5 strap pairs (~4.32 um pitch over wide
      wings, >= 96 nm c-to-c clear of all existing M5) run `m5_bot .. max(rep_tie_ys) + END_ABOVE`
      with aligned pair ends (`M5.S.4`) and drop `via45` onto the replica column's
      full-width M4 supply ties.
    * Dense alternating-net horizontal M4 supply bridges span `outer <-> inner`
      (and `inner <-> inner` / wing spans where clear) on every conflict-free M4 track,
      dropping `via34` onto outer/inner/wing M3 straps and `via45` onto outer/inner/wing
      M5 straps.
    * When `inner_straps` are present, `control_end` M1 rails never enter the
      outer wing pockets (`b*l` ties right to `inner_left`, `b*r` ties left to
      `inner_right`, central rows tie between `inner_left` and `inner_right`,
      `r0+r1` starting at `x=0` ties to both `outer_left` and `inner_left`).
    * Back-to-back shared rails deduplicate `(x_strap, y_rail)` V1/M2/V2 vias.
    """
    gdstk = require_gdstk()
    via34, via45 = _via_cells(library)
    polys = [(p.layer, _box(p)) for p in cell.get_polygons(depth=None) if p.datatype == 0]
    on = {
        layer: [b for lay, b in polys if lay == layer]
        for layer in (M1, M2, M3, M4, M5, V1, V2, V3, V4)
    }

    has_inner = bool(corridors and inner_straps)
    need_m5_mesh = has_inner or any(wb.cols >= 4 for wb, _ in wing_arrays)
    rep_tie_ys = _replica_supply_tie_ys(replica_cell, rep_y, supply) if need_m5_mesh else {}
    m5_bot = (block_y // TRACK) * TRACK
    m5_top = (max(rep_tie_ys.values()) + END_ABOVE) if rep_tie_ys else block_top
    m3_bot = block_y - _INNER_M3_END_CAP
    m3_top = block_top + _INNER_M3_END_CAP

    # Seed outer macro M5 straps (drawn in macro.py) into `on[M5]` so wing M5 straps stay clear.
    for side in ("left", "right"):
        for net in ("VSS", "VDD"):
            ox = supply[side][net]
            on[M5].append((ox - 12, m5_bot, ox + 12, m5_top))

    # 1. Flanking inner M3 straps (block_y-17 .. block_top+17 ONLY) and inner M5 straps
    #    up to the replica column's exact full-width M4 supply ties.
    if has_inner:
        for side in ("left", "right"):
            for net in ("VSS", "VDD"):
                x = inner_straps[side][net]
                m5_box = (x - 12, m5_bot, x + 12, m5_top)
                rect(cell, tuple(v / 1000 for v in m5_box), M5)
                on[M5].append(m5_box)
                ry = rep_tie_ys[net]
                cell.add(gdstk.Reference(via45, (x / 1000, ry / 1000)))
                on[V4].append((x - 12, ry - 12, x + 12, ry + 12))
                strap_m3 = (x - 9, m3_bot, x + 9, m3_top)
                if _near(on[M3], strap_m3, M3_SPACE):
                    raise RuntimeError(
                        f"inner {side} {net} M3 strap at x={x} nm conflicts with existing M3"
                    )
                rect(cell, tuple(v / 1000 for v in strap_m3), M3)
                on[M3].append(strap_m3)

    # 2. Periodic intermediate vertical M5 supply strap pairs over wide wing decap pockets.
    wing_m5_xs: dict[str, list[int]] = {"VSS": [], "VDD": []}
    if wing_arrays and rep_tie_ys:
        placed_m5_centers: list[int] = [
            x for side in supply.values() for x in side.values()
        ] + [x for side in inner_straps.values() for x in side.values()]

        # Compute union of wide-wing X intervals so stacked top/bot wings share vertical M5 straps.
        wide_x_spans = _merge_intervals(
            [(wb.x0, wb.x1) for wb, _ in wing_arrays if wb.cols >= 4]
        )
        for sx0, sx1 in wide_x_spans:
            span_w = sx1 - sx0
            n_pairs = max(1, round(span_w / _WING_M5_PITCH_NM) - 1)
            if span_w >= _WING_M5_PITCH_NM and n_pairs == 0:
                n_pairs = 1
            for k in range(1, n_pairs + 1):
                target_x = sx0 + (k * span_w) // (n_pairs + 1)
                base_x = _snap_track(target_x)
                found_x: int | None = None
                for step in range(24):
                    cands = (base_x,) if step == 0 else (base_x + step * TRACK, base_x - step * TRACK)
                    for cx in cands:
                        xvss, xvdd = cx, cx + TRACK
                        if xvss < sx0 + 144 or xvdd > sx1 - 144:
                            continue
                        if any(abs(xvss - px) < 1_800 or abs(xvdd - px) < 1_800 for px in placed_m5_centers):
                            continue
                        b_vss = (xvss - 12, m5_bot, xvss + 12, m5_top)
                        b_vdd = (xvdd - 12, m5_bot, xvdd + 12, m5_top)
                        if _near(on[M5], b_vss, _WING_M5_EDGE_SPACE) or _near(on[M5], b_vdd, _WING_M5_EDGE_SPACE):
                            continue
                        v4_vss = (xvss - 12, rep_tie_ys["VSS"] - 12, xvss + 12, rep_tie_ys["VSS"] + 12)
                        v4_vdd = (xvdd - 12, rep_tie_ys["VDD"] - 12, xvdd + 12, rep_tie_ys["VDD"] + 12)
                        if _near(on[V4], v4_vss, _V4_SPACE) or _near(on[V4], v4_vdd, _V4_SPACE):
                            continue
                        found_x = cx
                        break
                    if found_x is not None:
                        break
                if found_x is not None:
                    for net, xm5 in (("VSS", found_x), ("VDD", found_x + TRACK)):
                        box5 = (xm5 - 12, m5_bot, xm5 + 12, m5_top)
                        rect(cell, tuple(v / 1000 for v in box5), M5)
                        on[M5].append(box5)
                        ry = rep_tie_ys[net]
                        cell.add(gdstk.Reference(via45, (xm5 / 1000, ry / 1000)))
                        on[V4].append((xm5 - 12, ry - 12, xm5 + 12, ry + 12))
                        wing_m5_xs[net].append(xm5)
                        placed_m5_centers.append(xm5)

    # 3. Dense horizontal M4 supply bridges across control_end and wing decap pockets:
    #    stitches outer <-> wing M3/M5 <-> inner straps into a low-impedance 2D PDN.
    m3_straps_by_net: dict[str, list[tuple[int, int, int]]] = {"VSS": [], "VDD": []}
    m5_straps_by_net: dict[str, list[tuple[int, int, int]]] = {"VSS": [], "VDD": []}
    for net in ("VSS", "VDD"):
        for side in ("left", "right"):
            ox = supply[side][net]
            m3_straps_by_net[net].append((ox, m3_bot, m3_top))
            m5_straps_by_net[net].append((ox, m5_bot, m5_top))
        if has_inner:
            for side in ("left", "right"):
                ix = inner_straps[side][net]
                m3_straps_by_net[net].append((ix, m3_bot, m3_top))
                m5_straps_by_net[net].append((ix, m5_bot, m5_top))
        for xm5 in wing_m5_xs[net]:
            m5_straps_by_net[net].append((xm5, m5_bot, m5_top))
        for wb, arr in wing_arrays:
            for lx in arr.m3_strap_xs[net]:
                m3_straps_by_net[net].append((wb.x0 + lx, wb.y0 - _INNER_M3_END_CAP, wb.y1 + _INNER_M3_END_CAP))

    inner_drop_counts: dict[tuple[str, str], int] = {
        (side, net): 0 for side in ("left", "right") for net in ("VSS", "VDD")
    }

    def _try_m4_bridge(net: str, x_a: int, x_b: int, y: int) -> bool:
        span_lo, span_hi = (x_a, x_b) if x_a <= x_b else (x_b, x_a)
        lo = (span_lo - PAD) // GRID_X * GRID_X
        hi = -(-(span_hi + PAD) // GRID_X) * GRID_X
        bar = Shape(lo, y - 12, hi, y + 12)
        if any(conflict(bar, Shape(*b)) for b in on[M4]):
            return False

        m3_hits: list[int] = []
        seen_m3: set[int] = set()
        for xm3, ylo, yhi in m3_straps_by_net[net]:
            if span_lo <= xm3 <= span_hi and ylo + 17 <= y <= yhi - 17 and xm3 not in seen_m3:
                v3_cut = (xm3 - 9, y - 9, xm3 + 9, y + 9)
                if not _near(on[V3], v3_cut, _V3_SPACE):
                    m3_hits.append(xm3)
                    seen_m3.add(xm3)

        m5_hits: list[int] = []
        seen_m5: set[int] = set()
        for xm5, ylo, yhi in m5_straps_by_net[net]:
            if span_lo <= xm5 <= span_hi and ylo + 23 <= y <= yhi - 23 and xm5 not in seen_m5:
                v4_cut = (xm5 - 12, y - 12, xm5 + 12, y + 12)
                if not _near(on[V4], v4_cut, _V4_SPACE):
                    m5_hits.append(xm5)
                    seen_m5.add(xm5)

        if len(seen_m3 | seen_m5) < 2:
            return False

        rect(cell, (lo / 1000, (y - 12) / 1000, hi / 1000, (y + 12) / 1000), M4)
        on[M4].append((lo, y - 12, hi, y + 12))
        for xm3 in m3_hits:
            cell.add(gdstk.Reference(via34, (xm3 / 1000, y / 1000)))
            on[V3].append((xm3 - 9, y - 9, xm3 + 9, y + 9))
        for xm5 in m5_hits:
            cell.add(gdstk.Reference(via45, (xm5 / 1000, y / 1000)))
            on[V4].append((xm5 - 12, y - 12, xm5 + 12, y + 12))
        if has_inner:
            for side in ("left", "right"):
                ix = inner_straps[side][net]
                if ix in seen_m3 and ix in seen_m5:
                    inner_drop_counts[side, net] += 1
        return True

    first_y = block_y + TRACK + (TRACK_OFFSET - (block_y + TRACK)) % TRACK
    if has_inner or wing_arrays:
        side_counts: dict[tuple[str, str], int] = {
            (side, net): 0 for side in ("left", "right", "mid") for net in ("VSS", "VDD")
        }
        for idx_y, y in enumerate(range(first_y, block_top - TRACK + 1, TRACK)):
            alt_net = "VSS" if idx_y % 2 == 0 else "VDD"
            covered_spans: list[tuple[int, int]] = []
            if has_inner:
                zone_specs = [
                    ("left", lambda n: (supply["left"][n], inner_straps["left"][n])),
                    ("right", lambda n: (inner_straps["right"][n], supply["right"][n])),
                    ("mid", lambda n: (inner_straps["left"][n], inner_straps["right"][n])),
                ]
            else:
                zone_specs = [("mid", lambda n: (supply["left"][n], supply["right"][n]))]

            for zkey, span_fn in zone_specs:
                other = "VDD" if alt_net == "VSS" else "VSS"
                # Prefer whichever net has fewer bridges on this zone so VDD and VSS stay balanced.
                order = (
                    (alt_net, other)
                    if side_counts[zkey, alt_net] <= side_counts[zkey, other]
                    else (other, alt_net)
                )
                for try_net in order:
                    xa, xb = span_fn(try_net)
                    if _try_m4_bridge(try_net, xa, xb, y):
                        side_counts[zkey, try_net] += 1
                        covered_spans.append((min(xa, xb), max(xa, xb)))
                        break

            # Local fallback spans over individual wings when full bridge was blocked by signal M4.
            for wb, arr in wing_arrays:
                if not (wb.y0 <= y <= wb.y1):
                    continue
                if any(cs0 <= wb.x0 and wb.x1 <= cs1 for cs0, cs1 in covered_spans):
                    continue
                other = "VDD" if alt_net == "VSS" else "VSS"
                for try_net in (alt_net, other):
                    strap_xs = [wb.x0 + lx for lx in arr.m3_strap_xs[try_net]]
                    if not strap_xs:
                        continue
                    if wb.strap_side == "outer_left":
                        strap_xs.append(supply["left"][try_net])
                    elif wb.strap_side == "outer_right":
                        strap_xs.append(supply["right"][try_net])
                    elif wb.strap_side == "inner_left" and has_inner:
                        strap_xs.append(inner_straps["left"][try_net])
                    elif wb.strap_side == "inner_right" and has_inner:
                        strap_xs.append(inner_straps["right"][try_net])
                    if _try_m4_bridge(try_net, min(strap_xs), max(strap_xs), y):
                        break

    # 4. Fallback isolated V3+M4+V4 drops on any inner strap with < 2 M4 bridge ties.
    if has_inner:
        for side in ("left", "right"):
            for net in ("VSS", "VDD"):
                if inner_drop_counts[side, net] >= 2:
                    continue
                x = inner_straps[side][net]
                last_drop: int | None = None
                for y in range(first_y, block_top - TRACK + 1, TRACK):
                    if last_drop is not None and y - last_drop < DROP_PITCH:
                        continue
                    pad = Shape(x - GRID_PAD, y - 12, x + GRID_PAD, y + 12)
                    if any(conflict(pad, Shape(*b)) for b in on[M4]):
                        continue
                    v3_cut = (x - 9, y - 9, x + 9, y + 9)
                    v4_cut = (x - 12, y - 12, x + 12, y + 12)
                    if _near(on[V3], v3_cut, _V3_SPACE) or _near(on[V4], v4_cut, _V4_SPACE):
                        continue
                    rect(cell, (pad.x0 / 1000, pad.y0 / 1000, pad.x1 / 1000, pad.y1 / 1000), M4)
                    cell.add(
                        gdstk.Reference(via34, (x / 1000, y / 1000)),
                        gdstk.Reference(via45, (x / 1000, y / 1000)),
                    )
                    on[M4].append((pad.x0, pad.y0, pad.x1, pad.y1))
                    on[V3].append(v3_cut)
                    on[V4].append(v4_cut)
                    inner_drop_counts[side, net] += 1
                    last_drop = y
                if inner_drop_counts[side, net] == 0:
                    raise RuntimeError(
                        f"no clear M4 track for inner {side} {net} strap drop at x={x} nm"
                    )

    # 2. Structured M1 rail extensions and deduplicated V1/M2/V2 strap ties per row.
    m1_spans: dict[tuple[int, str], list[tuple[int, int]]] = {}
    via_targets: dict[tuple[int, str], set[int]] = {}

    outer_l_min = min(supply["left"].values()) - _STRAP_M1_ENC
    outer_r_max = max(supply["right"].values()) + _STRAP_M1_ENC
    if has_inner:
        il_min = min(inner_straps["left"].values()) - _STRAP_M1_ENC
        il_max = max(inner_straps["left"].values()) + _STRAP_M1_ENC
        ir_min = min(inner_straps["right"].values()) - _STRAP_M1_ENC
        ir_max = max(inner_straps["right"].values()) + _STRAP_M1_ENC

    for s, (row, (ry0, ry1)) in enumerate(zip(rows, row_ys, strict=True)):
        flipped = s % 2 == 1
        rails = (
            (block_y + ry0, "VDD" if flipped else "VSS"),
            (block_y + ry1, "VSS" if flipped else "VDD"),
        )
        if has_inner:
            assert corridors is not None
            left_items = [it for it in row if it.x + it.width <= corridors.left_lo]
            mid_items = [
                it
                for it in row
                if it.x >= corridors.left_hi and it.x + it.width <= corridors.right_lo
            ]
            right_items = [it for it in row if it.x >= corridors.right_hi]
            groups: list[tuple[list[Item], int, int, list[dict[str, int]]]] = []
            if left_items:
                lo_x = min(x0_nm + it.x for it in left_items)
                if lo_x == x0_nm:
                    groups.append(
                        (left_items, outer_l_min, il_max, [supply["left"], inner_straps["left"]])
                    )
                else:
                    groups.append((left_items, lo_x, il_max, [inner_straps["left"]]))
            if mid_items:
                groups.append(
                    (mid_items, il_min, ir_max, [inner_straps["left"], inner_straps["right"]])
                )
            if right_items:
                hi_x = max(x0_nm + it.x + it.width for it in right_items)
                groups.append((right_items, ir_min, hi_x, [inner_straps["right"]]))
        else:
            groups = [(row, outer_l_min, outer_r_max, [supply["left"], supply["right"]])]

        for items_grp, span_lo, span_hi, target_straps in groups:
            if not items_grp:
                continue
            for y_rail, net in rails:
                key = (y_rail, net)
                m1_spans.setdefault(key, []).append((span_lo, span_hi))
                vt = via_targets.setdefault(key, set())
                for st in target_straps:
                    vt.add(st[net])

    # Draw merged M1 bridges cleanly without duplicates.
    for (y_rail, _net), spans in sorted(m1_spans.items()):
        for xa, xb in _merge_intervals(spans):
            rect(cell, (xa / 1000, (y_rail - 9) / 1000, xb / 1000, (y_rail + 9) / 1000), M1)

    # Drop deduplicated V1 + M2 pad + V2 at each (x_strap, y_rail).
    placed_vias: set[tuple[int, int]] = set()
    for (y_rail, net), xs in sorted(via_targets.items()):
        for x in sorted(xs):
            if (x, y_rail) in placed_vias:
                continue
            pad = (x - 15, y_rail - 9, x + 15, y_rail + 9)
            cut = (x - 9, y_rail - 9, x + 9, y_rail + 9)
            if _near(on[M2], pad, M2_SPACE) or _near(on[V1] + on[V2], cut, VIA_SPACE):
                raise RuntimeError(
                    f"blocked V1/M2/V2 strap tie for {net} at x={x} nm, y={y_rail} nm"
                )
            rect(cell, tuple(v / 1000 for v in cut), V1)
            rect(cell, tuple(v / 1000 for v in pad), M2)
            rect(cell, tuple(v / 1000 for v in cut), V2)
            on[M2].append(pad)
            on[V1].append(cut)
            on[V2].append(cut)
            placed_vias.add((x, y_rail))


def build_centre_band(spec: MacroSpec, cells: CellLibrary) -> CentreBand:
    """Build the compacted 1:1:1 HD centre band: strips, rank rows, compacted
    control end, wing MOSCAP decap arrays (when `spec.decap` is True), and replica."""
    gdstk = require_gdstk()
    library = cells.library
    column = build_column(cells, ColumnSpec(spec.wordlines))
    strips = build_strips(cells, column, spec.slice, spec.wordlines)
    x_left, _, x_right, ph = edge_boundary(strips)
    _, _, width, _ = edge_boundary(column)
    centre = width / 2
    p_nm = round(ph * 1000)
    outer = "n" if spec.slice.rails[0][1] == "VSS" else "p"
    sel, sel_r = _labels(strips, "SEL"), _labels(strips, "SEL_R")
    xs = [sel[k] for k in sorted(sel)]
    _, _, strip_end, _ = edge_boundary(next(r.cell for r in strips.references))
    bands = rank_band_height(spec)  # type: ignore[arg-type]
    rows = {
        side: rank_layout_row(
            spec, side, xs, x_left, centre - 0.027, outer, bands, strip_end  # type: ignore[arg-type]
        )
        for side in SIDES
    }
    row_cells = {side: _to_um(r, library, r.name) for side, r in rows.items()}
    h = rows["L"].height
    flip = outer == "n"
    name = (
        f"sram6t_hd_centre_{spec.words}x{spec.bits}"
        if spec.decap
        else f"sram6t_hd_centre_{spec.words}x{spec.bits}_nodecap"
    )

    foot = round(band_foot(ph) * 1000)
    bottom = foot - p_nm
    y_track = 12
    r2_top = foot + h
    t2 = _gap_track(r2_top + GAP_CLEAR, y_track)
    block_y = round(_fin_up(t2 + CONTROL_GAP_CLEAR, foot))
    ps_m5 = tuple(
        _snap_track(x * 1000) / 1000 for x in [*xs, *(sel_r[k] for k in sorted(sel_r))]
    )
    targets = centre_targets(spec, cells, strips, rows, width)
    supply = straps(round(x_left * 1000), round(x_right * 1000))
    strap_m5 = tuple(x / 1000 for side in supply.values() for x in side.values())
    if any(abs(a - b) < 0.048 for a in ps_m5 for b in strap_m5):
        raise RuntimeError("a PS line falls on a supply strap's track")
    if round((x_right - x_left - SUPPLY_MARGIN) * 1000) != spec.control_width_nm:
        raise RuntimeError(
            f"the control end is {(x_right - x_left - SUPPLY_MARGIN) * 1000:.0f} nm wide, "
            f"the netlist's latch rows assume {spec.control_width_nm}"
        )

    x0_ctrl = x_left + SUPPLY_MARGIN
    x0_nm = round(x0_ctrl * 1000)
    edge_nets = _hd_edge_nets(spec)
    control, ctrl_rows, row_ys, corridors, inner_straps = build_control_end(
        spec,
        library,
        x0_ctrl,
        x_right,
        targets,
        edge_nets,
        ps_m5 + strap_m5,
        y_track=round((y_track - block_y) % TRACK),
        ps_m5=ps_m5,
    )
    block_h = round(control.height * 1000)
    block_top = block_y + block_h
    top_is_channel = control.rows % 2 == 1

    # Extract DRC-clean open wing boxes inside control_end and optionally tile decap.
    all_wing_boxes = extract_wing_boxes(
        ctrl_rows,
        row_ys,
        block_y,
        supply,
        corridors,
        inner_straps,
        x0_nm=x0_nm,
        min_y_nm=round(t2) + 66,
    )
    decap_enabled = bool(getattr(spec, "decap", True))
    wing_boxes = all_wing_boxes if decap_enabled else ()

    rep_y = round(block_top + (TRUNK_CLEAR - 30 if top_is_channel else REPLICA_CLEAR))
    fin_phase = (foot + h + p_nm + END) % FIN
    while (rep_y + END) % TRACK or (rep_y + END - fin_phase) % FIN:
        rep_y += 1
    rep_risers = {t.net: x for t, x in control.risers if t.net in ("RWLR", "RBLR")}
    rep_risers["PRECHN"] = min(x for t, x in control.risers if t.net == "PRECHN")
    replica = build_replica_column(cells, spec, rep_risers, supply)
    rep_top = rep_y + round(replica.height * 1000)
    t1 = _gap_track(rep_top + REPLICA_CLEAR, y_track)
    r1 = _fin_up(t1 + GAP_CLEAR, foot)
    while (r1 + h + p_nm) % TRACK:
        r1 += FIN
    band_top = r1 + h
    top = band_top + p_nm

    def um(v: float) -> float:
        return v / 1000.0

    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    cell.add(
        gdstk.Reference(strips, (0.0, um(band_top))),
        gdstk.Reference(strips, (0.0, um(foot)), x_reflection=True),
    )
    cell.add(
        gdstk.Reference(row_cells["L"], (x_left, um(r1 + (h if flip else 0))), x_reflection=flip)
    )
    cell.add(
        gdstk.Reference(
            row_cells["R"],
            (2 * centre - x_left, um(foot + (0 if flip else h))),
            rotation=3.141592653589793,
            x_reflection=flip,
        )
    )
    cell.add(gdstk.Reference(control.cell, (0.0, um(block_y))))
    cell.add(gdstk.Reference(replica.cell, (0.0, um(rep_y))))

    # Tile MOSCAP wing decap arrays into open pockets (M1-M3 only; draw_strap_m3=False).
    strap_lookup: dict[str, dict[str, int]] = {
        "outer_left": supply["left"],
        "outer_right": supply["right"],
    }
    if inner_straps:
        strap_lookup["inner_left"] = inner_straps["left"]
        strap_lookup["inner_right"] = inner_straps["right"]
    wing_arrays: list[tuple[WingBox, WingDecapArray]] = []
    for wb in wing_boxes:
        arr = build_wing_decap_array(
            library,
            wb.width_nm,
            wb.height_nm,
            name=f"{name}_{wb.name}",
            m3_strap_pitch_cols=2,
            supply_straps=strap_lookup[wb.strap_side],
            origin_x_nm=wb.x0,
            draw_strap_m3=False,
        )
        cell.add(gdstk.Reference(arr.cell, (um(wb.x0), um(wb.y0))))
        wing_arrays.append((wb, arr))

    for lb in replica.cell.labels:
        cell.add(
            gdstk.Label(
                lb.text, (lb.origin[0], lb.origin[1] + um(rep_y)), layer=lb.layer, texttype=PIN_TEXTTYPE
            )
        )
    for x in (rep_risers["RWLR"], rep_risers["RBLR"]):
        rect(cell, (x - 0.012, um(block_top), x + 0.012, um(rep_y)), M5)

    def row_y(side: str, y_row: float) -> float:
        if side == "L":
            return r1 + (h - y_row if flip else y_row)
        return foot + (y_row if flip else h - y_row)

    # ── PS lines ─────────────────────────────────────────────────────────────
    def jog(x: float, x5: float, y: float) -> None:
        cell.add(gdstk.Reference(via34, (x, um(y))), gdstk.Reference(via45, (x5, um(y))))
        rect(cell, (min(x, x5) - 0.024, um(y - 12), max(x, x5) + 0.024, um(y + 12)), M4)

    for x in xs:
        x5 = _snap_track(x * 1000) / 1000
        rect(cell, (x - 0.009, um(t1), x + 0.009, um(band_top)), M3)
        jog(x, x5, t1)
        rect(cell, (x5 - 0.012, um(t2 - END_BELOW), x5 + 0.012, um(t1 + END_ABOVE)), M5)
        jog(x, x5, t2)
        rect(cell, (x - 0.009, um(foot), x + 0.009, um(t2)), M3)
    for k in sorted(sel_r):
        x = sel_r[k]
        x5 = _snap_track(x * 1000) / 1000
        rect(cell, (x - 0.009, um(foot), x + 0.009, um(t2)), M3)
        jog(x, x5, t2)
        rect(cell, (x5 - 0.012, um(t2 - END_BELOW), x5 + 0.012, um(t1 + END_ABOVE)), M5)
        jog(x, x5, t1)
        rect(cell, (x - 0.009, um(t1), x + 0.009, um(band_top)), M3)

    # ── Risers out of the control end ────────────────────────────────────────
    spine_nets = _hd_spine_nets(spec)
    spine_net_values = set(spine_nets.values())
    b_rails = {lb.text: float(lb.origin[1]) for lb in strips.labels if lb.text.startswith("B")}
    literal_x: dict[str, list[float]] = {"L": [], "R": []}
    labels: list[tuple[str, float, float, int]] = []
    strip_m4 = [
        _shape(p)
        for p in strips.get_polygons(apply_repetitions=True, include_paths=True, depth=None)
        if p.layer == M4
    ]
    drops: dict[str, list[tuple[Target, float]]] = {"top": [], "bottom": []}
    for t, x in control.risers:
        up, down = "top" in t.edges, "bottom" in t.edges
        if t.net in THROUGH_NETS:
            drops["top"].append((t, x))
            drops["bottom"].append((t, x))
        elif t.net in spine_net_values or t.net.startswith("DL<"):
            if up:
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(top)), M5)
                labels.append((t.net, x, um(top - 5), M5))
            if down:
                rect(cell, (x - 0.012, um(bottom), x + 0.012, um(block_y)), M5)
                labels.append((t.net, x, um(bottom + 5), M5))
        elif t.net in ("RWLR", "RBLR"):
            continue
        elif t.net.startswith("B["):
            right = t.x > centre
            if (x < width - strip_end) if right else (x > strip_end):
                raise RuntimeError(
                    f"{t.net}'s {'right' if right else 'left'} riser at {x:.3f} um is off its strip"
                )
            rail = b_rails[t.net.replace("B[", "B_R[") if right else t.net] * 1000
            for y in (band_top + rail, foot - rail):
                cell.add(gdstk.Reference(via45, (x, um(y))))
            rect(cell, (x - 0.012, um(block_top), x + 0.012, um(band_top + rail + END_ABOVE)), M5)
            rect(cell, (x - 0.012, um(foot - rail - END_BELOW), x + 0.012, um(block_y)), M5)
        else:
            side = "L" if up else "R"
            literal_x[side].append(x)
            row = rows[side]
            metal, (px, py) = row.pin_positions[t.net]
            y = row_y(side, py)
            gx = x_left + px / 1000
            edge = gx if side == "L" else 2 * centre - gx
            t_gap = t1 if side == "L" else t2
            if metal == "M3":
                lo, hi = sorted((y, t_gap))
                rect(cell, (edge - 0.009, um(lo - 17), edge + 0.009, um(hi + 17)), M3)
                jog(edge, x, t_gap)
            else:
                rect(
                    cell,
                    (min(edge, x) - 0.001, um(y - 9), max(edge, x) + 0.020, um(y + 9))
                    if side == "L"
                    else (min(edge, x) - 0.020, um(y - 9), max(edge, x) + 0.001, um(y + 9)),
                    M2,
                )
                rect(cell, (x - 0.009, um(y - 9), x + 0.009, um(y + 9)), V2)
                lo, hi = sorted((y, t_gap))
                rect(cell, (x - 0.009, um(lo - 17), x + 0.009, um(hi + 17)), M3)
                cell.add(
                    gdstk.Reference(via34, (x, um(t_gap))), gdstk.Reference(via45, (x, um(t_gap)))
                )
                rect(cell, (x - 0.024, um(t_gap - 12), x + 0.024, um(t_gap + 12)), M4)
            if side == "L":
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(t1 + END_ABOVE)), M5)
            else:
                rect(cell, (x - 0.012, um(t2 - END_BELOW), x + 0.012, um(block_y)), M5)

    for edge, items in drops.items():
        upper = edge == "top"
        if upper:
            ys = list(range(round(_gap_track(band_top + TRACK, 12)), round(top) - TRACK + 1, TRACK))
            obstacles = [Shape(s.x0, s.y0 + band_top, s.x1, s.y1 + band_top) for s in strip_m4]
        else:
            ys = list(
                range(round(foot - TRACK - (foot - TRACK - 12) % TRACK), round(bottom) + TRACK - 1, -TRACK)
            )
            obstacles = [Shape(s.x0, foot - s.y1, s.x1, foot - s.y0) for s in strip_m4]
        wanted = [
            (f"{t.net}@{x}", span(t.x * 1000, x * 1000), ys)
            for t, x in sorted(items, key=lambda tx: abs(tx[0].x - tx[1]))
        ]
        placed = pack_jogs(wanted, obstacles)
        for t, x in items:
            jog_p = placed[f"{t.net}@{x}"]
            px = t.x
            m3 = [px - 0.009, px + 0.009]
            if spec.prechn_strap_nm and t.net == "PRECHN":
                m3.append(
                    px + (1 if px > centre else -1) * um(9 + COL_M3_SPACE + spec.prechn_strap_nm)
                )
            rect(cell, (um(jog_p.lo), um(jog_p.y - 12), um(jog_p.hi), um(jog_p.y + 12)), M4)
            cell.add(
                gdstk.Reference(via34, (px, um(jog_p.y))), gdstk.Reference(via45, (x, um(jog_p.y)))
            )
            if upper:
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(jog_p.y + END_ABOVE)), M5)
                rect(cell, (min(m3), um(jog_p.y - 17), max(m3), um(top)), M3)
                labels.append((t.net, px, um(top - 5), M3))
            else:
                rect(cell, (x - 0.012, um(jog_p.y - END_BELOW), x + 0.012, um(block_y)), M5)
                rect(cell, (min(m3), um(bottom), max(m3), um(jog_p.y + 17)), M3)
                labels.append((t.net, px, um(bottom + 5), M3))

    for side, found in literal_x.items():
        found.sort()
        if any(b - a < 2 * TRACK / 1000 - 1e-6 for a, b in pairwise(found)):
            raise RuntimeError(f"two of the {side} rank row's literal risers are on neighbouring tracks")
    for lb in control.cell.labels:
        if lb.layer == M4:
            labels.append((lb.text, float(lb.origin[0]), float(lb.origin[1]) + um(block_y), M4))
    for net, x, y, layer in dict.fromkeys(labels):
        cell.add(gdstk.Label(net, (x, y), layer=layer, texttype=PIN_TEXTTYPE))
    for half, flipped in (("U", False), ("L", True)):
        for lb in strips.labels:
            if not lb.text.startswith("WL"):
                continue
            x, y = lb.origin
            origin = (x, um(foot) - y if flipped else um(band_top) + y)
            cell.add(
                gdstk.Label(_strip_net(lb.text, half, spec), origin, layer=lb.layer, texttype=PIN_TEXTTYPE)  # type: ignore[arg-type]
            )

    # ── Supply tying: strips & rank via tie_band; control_end & inner straps here ──
    untied = tie_band(
        cell,
        library,
        supply,
        (round(x_left * 1000), bottom, round(x_right * 1000), top),
        skip=(block_y - 20, rep_top),
    )
    if untied:
        raise RuntimeError(f"supply rails that reach no strap: {untied}")
    _tie_control_and_inner_straps(
        cell,
        library,
        ctrl_rows,
        row_ys,
        block_y,
        block_top,
        x0_nm,
        supply,
        corridors,
        inner_straps,
        replica.cell,
        rep_y,
        wing_arrays,
    )
    rect(cell, (x_left, um(bottom), x_right, um(top)), BOUNDARY)

    # ── Netlist (including hierarchical wing decap arrays for LVS parity) ────
    def strip_net(pin: str, half: str) -> str:
        if pin.startswith("B"):
            return f"B{pin[pin.index('['):]}"
        return _strip_net(pin, half, spec)  # type: ignore[arg-type]

    spine = sorted(spine_net_values) + (
        [f"DL<{i}>" for i in range(spec.bits)] if _has_din_in_band(spec) else []
    )
    edge = sorted(edge_nets)
    wordlines = [wordline_net(hf, sd, i) for hf in "UL" for sd in SIDES for i in range(spec.wordlines)]
    pins = (*wordlines, *edge, *spine, "VDD", "VSS")
    lines = [strips_netlist(spec.slice, spec.wordlines, strips.name).replace("\n.END\n", "\n")]
    for row in rows.values():
        lines += _row_cdl(row)
    lines.append(control.netlist.replace("\n.END\n", "\n"))
    lines.append(replica_column_netlist(spec))
    if wing_arrays:
        decap_blocks: dict[str, str] = {}
        for _, arr in wing_arrays:
            for key, text in _cdl_blocks(arr.netlist).items():
                decap_blocks.setdefault(key, text)
        lines.extend(decap_blocks.values())
    lines.append(f".SUBCKT {name} {' '.join(pins)}")
    spins = strips_pins(spec.slices, spec.wordlines)
    for half in "UL":
        lines.append(f"X{half} {' '.join(strip_net(p, half) for p in spins)} {strips.name}")
    for side, row in rows.items():
        lines.append(f"XR{side} {' '.join(row.pins)} {row.name}")
    lines.append(f"XC {' '.join(control.pins)} {control.cell.name}")
    rep_nets = replica_nets(spec)
    rep_pins = [*column_pins(ColumnSpec(spec.wordlines)), "RBL"]
    lines.append(f"XREP {' '.join(rep_nets[p] for p in rep_pins)} {replica_name(spec)}")
    for wb, arr in wing_arrays:
        lines.append(f"XW_{wb.name} VDD VSS {arr.cell.name}")
    lines += [f".ENDS {name}", ".END", ""]

    total_tiles = sum(arr.cols * arr.rows for _, arr in wing_arrays)
    total_cap_ff = sum(arr.cap_fF for _, arr in wing_arrays)
    return CentreBand(
        cell,
        column,
        strips,
        rows,
        control,
        um(bottom),
        um(top),
        "\n".join(lines),
        pins,
        (um(rep_y), um(rep_top)),
        supply,
        wing_boxes,
        inner_straps,
        total_tiles,
        total_cap_ff,
    )
