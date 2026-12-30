"""Extracted-polygon PDN resistance and wing-decap RC solver for `sram6t_hd` centre bands.

Builds an exact resistor + via nodal network directly from the drawn GDS polygons
(`M1`..`M5`, `V1`..`V4`) of a :class:`~chipforge_asap7.sram6t_hd.centre.CentreBand`
(with the 4 macro outer M5 supply straps treated as ideal boundary nodes), and solves:

1. **Inner supply strap resistance (H1):** effective resistance (ohm) from each
   flanking inner M5 strap (`left`/`right`, `VSS`/`VDD`) to the ideal outer M5
   straps, plus the parallel `VDD + VSS` central-logic loop resistance.
2. **Wing MOSCAP decap ESR & frequency response (H2):** exact Elmore series
   resistance ``R_series``, dominant time constant ``RC = R_series * C_total``,
   and exact complex-AC usable capacitance fraction at 1 GHz and 5 GHz for each
   wing decap array (and total across all wings) with per-tile BSIM-CMG 107
   capacitance distributed across every ``(col, row)`` tile rail tap.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..layout.layers import LAYERS
from ..verification.stack import WIRE_OHM_PER_UM
from .centre import CentreBand
from .wing_blocks import DEFAULT_DECAP_FINGERS, DEFAULT_DECAP_FINS, DecapCellSpec

__all__ = [
    "BandPdnReport",
    "WingRcResult",
    "solve_band_pdn",
]

_LAYER_IDS = {name: LAYERS[name]["layer"] for name in ("M1", "M2", "M3", "M4", "M5", "V1", "V2", "V3", "V4")}
_METAL_ORIENT = {"M1": "h", "M2": "h", "M3": "v", "M4": "h", "M5": "v"}
_METAL_MIN_W_NM = {"M1": 18, "M2": 18, "M3": 18, "M4": 24, "M5": 24}
_VIA_PAIR = {
    "V1": ("M1", "M2"),
    "V2": ("M2", "M3"),
    "V3": ("M3", "M4"),
    "V4": ("M4", "M5"),
}


@dataclass(frozen=True)
class WingRcResult:
    """Extracted PDN series resistance and AC effectiveness for one wing decap array."""

    name: str
    cols: int
    rows: int
    tiles: int
    cap_pf: float
    series_ohm: float
    rc_ps: float
    usable_1ghz: float
    usable_5ghz: float


@dataclass(frozen=True)
class BandPdnReport:
    """Solved PDN metrics for a drawn `CentreBand`."""

    macro_name: str
    wire_corner: str
    via_ohm: float
    #: ``{(side, net): ohm}`` from each inner strap to ideal outer M5 straps.
    inner_strap_ohm: dict[tuple[str, str], float]
    #: Parallel left||right ``VDD + VSS`` loop resistance seen by central logic (ohm).
    central_loop_ohm: float
    wings: tuple[WingRcResult, ...]
    total_decap_pf: float
    effective_decap_1ghz_pf: float
    effective_decap_5ghz_pf: float


def _box_nm(poly: Any) -> tuple[int, int, int, int]:
    (x0, y0), (x1, y1) = poly.bounding_box()
    return round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _merge_rects(
    rects: list[tuple[int, int, int, int]], orient: str
) -> list[tuple[int, int, int, int]]:
    """Merge collinear touching/overlapping metal rectangles along `orient` ('h' or 'v')."""
    if not rects:
        return []
    groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    if orient == "h":
        for x0, y0, x1, y1 in rects:
            groups[(y0, y1)].append((x0, x1))
    else:
        for x0, y0, x1, y1 in rects:
            groups[(x0, x1)].append((y0, y1))

    merged: list[tuple[int, int, int, int]] = []
    for (a0, a1), spans in groups.items():
        spans.sort()
        cur0, cur1 = spans[0]
        for s0, s1 in spans[1:]:
            if s0 <= cur1:
                cur1 = max(cur1, s1)
            else:
                merged.append((cur0, a0, cur1, a1) if orient == "h" else (a0, cur0, a1, cur1))
                cur0, cur1 = s0, s1
        merged.append((cur0, a0, cur1, a1) if orient == "h" else (a0, cur0, a1, cur1))
    return merged


def _solve_sparse(n: int, rows: list[int], cols: list[int], vals: list[float], rhs: np.ndarray) -> np.ndarray:
    try:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import spsolve

        mat = csc_matrix((vals, (rows, cols)), shape=(n, n))
        return np.asarray(spsolve(mat, rhs))
    except ImportError:
        mat = np.zeros((n, n), dtype=rhs.dtype)
        for r, c, v in zip(rows, cols, vals, strict=True):
            mat[r, c] += v
        return np.linalg.solve(mat, rhs)


def _solve_sparse_complex(
    n: int, rows: list[int], cols: list[int], vals: list[complex], rhs: np.ndarray
) -> np.ndarray:
    try:
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import spsolve

        mat = csc_matrix((vals, (rows, cols)), shape=(n, n))
        return np.asarray(spsolve(mat, rhs))
    except ImportError:
        mat = np.zeros((n, n), dtype=np.complex128)
        for r, c, v in zip(rows, cols, vals, strict=True):
            mat[r, c] += v
        return np.linalg.solve(mat, rhs)


def solve_band_pdn(
    band: CentreBand,
    *,
    wire_corner: str = "typical",
    via_ohm: float = 17.0,
    cap_corner: str = "tt",
) -> BandPdnReport:
    """Extract and solve the physical supply RC network of ``band``."""
    ohm_per_um = WIRE_OHM_PER_UM[wire_corner]
    tile_spec = DecapCellSpec(fins=DEFAULT_DECAP_FINS, fingers=DEFAULT_DECAP_FINGERS)
    c_tile_f = tile_spec.capacitance_fF(corner=cap_corner) * 1e-15  # Farads/tile

    # 1. Extract all M1..M5 and V1..V4 polygons inside the control_end + replica zone
    #    (plus a small margin for outer M5 straps & replica ties).
    y_bot_nm = round(band.bottom * 1000)
    y_top_nm = round(band.top * 1000)
    rep_y1_nm = round(band.replica[1] * 1000) + 100
    ctl_ref = next(r for r in band.cell.references if r.cell is band.control.cell)
    ctl_y0_nm = round(ctl_ref.origin[1] * 1000) - 100
    y_clip_lo = min(ctl_y0_nm, y_bot_nm)
    y_clip_hi = max(rep_y1_nm, y_top_nm)

    raw: dict[str, list[tuple[int, int, int, int]]] = {k: [] for k in _LAYER_IDS}
    id_to_name = {v: k for k, v in _LAYER_IDS.items()}
    for p in band.cell.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.datatype != 0:
            continue
        lname = id_to_name.get(p.layer)
        if lname is None:
            continue
        b = _box_nm(p)
        if b[3] < y_clip_lo or b[1] > y_clip_hi:
            continue
        raw[lname].append(b)

    # Add the 4 macro outer M5 straps (drawn in macro.py) as explicit M5 conductors.
    outer_m5_idx: dict[tuple[str, str], int] = {}
    for side in ("left", "right"):
        for net in ("VSS", "VDD"):
            x = band.straps[side][net]
            raw["M5"].append((x - 12, y_bot_nm, x + 12, y_top_nm))

    # Merge collinear strips on each metal layer.
    strips: dict[str, list[tuple[int, int, int, int]]] = {}
    for layer, orient in _METAL_ORIENT.items():
        # Filter M1/M2/M3 to supply-relevant strips (horizontal rails or vertical straps)
        # while keeping ALL M4/M5 and ALL M1..M3 polygons that could participate in flood-fill.
        strips[layer] = _merge_rects(raw[layer], orient)

    # Locate the 4 ideal outer M5 strip indices.
    for side in ("left", "right"):
        for net in ("VSS", "VDD"):
            x = band.straps[side][net]
            idx = next(
                i
                for i, b in enumerate(strips["M5"])
                if b[0] <= x <= b[2] and b[1] <= y_bot_nm + 100 and b[3] >= y_top_nm - 100
            )
            outer_m5_idx[(side, net)] = idx

    # Build spatial bins (1 um pitch) for fast via-to-metal and same-layer overlap queries.
    BIN = 1000
    metal_bins: dict[str, dict[tuple[int, int], list[int]]] = {}
    for layer, rects in strips.items():
        bmap: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, (x0, y0, x1, y1) in enumerate(rects):
            for bx in range(x0 // BIN, x1 // BIN + 1):
                for by in range(y0 // BIN, y1 // BIN + 1):
                    bmap[(bx, by)].append(i)
        metal_bins[layer] = bmap

    def _hit_strips(layer: str, box: tuple[int, int, int, int]) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        bmap = metal_bins[layer]
        for bx in range(box[0] // BIN, box[2] // BIN + 1):
            for by in range(box[1] // BIN, box[3] // BIN + 1):
                for i in bmap.get((bx, by), ()):
                    if i not in seen and _overlaps(strips[layer][i], box):
                        seen.add(i)
                        out.append(i)
        return out

    # 2. Flood-fill from outer M5 straps to identify all VSS and VDD metal strips and vias.
    via_links: list[tuple[str, tuple[int, int], str, int, str, int]] = []
    strip_adj: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)

    # Same-layer touching/crossing metal strips (e.g. orthogonal M1/M2/M3 pads touching rails).
    for layer, rects in strips.items():
        for i, b in enumerate(rects):
            for j in _hit_strips(layer, b):
                if j > i:
                    strip_adj[(layer, i)].append((layer, j))
                    strip_adj[(layer, j)].append((layer, i))

    for vname, (lo_l, hi_l) in _VIA_PAIR.items():
        for vb in raw[vname]:
            lo_hits = _hit_strips(lo_l, vb)
            hi_hits = _hit_strips(hi_l, vb)
            if not lo_hits or not hi_hits:
                continue
            vc = ((vb[0] + vb[2]) // 2, (vb[1] + vb[3]) // 2)
            # Connect first hit on lo to first hit on hi (and same-layer hits are already linked).
            li, hi = lo_hits[0], hi_hits[0]
            via_links.append((vname, vc, lo_l, li, hi_l, hi))
            strip_adj[(lo_l, li)].append((hi_l, hi))
            strip_adj[(hi_l, hi)].append((lo_l, li))

    strip_net: dict[tuple[str, int], str] = {}
    for net in ("VSS", "VDD"):
        queue = [("M5", outer_m5_idx[("left", net)]), ("M5", outer_m5_idx[("right", net)])]
        for item in queue:
            strip_net[item] = net
        while queue:
            cur = queue.pop()
            for nxt in strip_adj[cur]:
                prev = strip_net.get(nxt)
                if prev is None:
                    strip_net[nxt] = net
                    queue.append(nxt)
                elif prev != net:
                    raise RuntimeError(f"VDD-VSS short detected in PDN flood-fill at {nxt}")

    # 3. Build resistive graph for each supply net (M1..M5 strips + V1..V4 vias).
    #    Each strip gets nodes at every via landing, same-layer crossing, inner-strap tap,
    #    and wing decap tile tap; consecutive nodes along a strip are joined by wire R.
    net_data: dict[str, dict[str, Any]] = {}
    for net in ("VSS", "VDD"):
        strip_taps: dict[tuple[str, int], set[int]] = defaultdict(set)

        def _pos(layer: str, xy: tuple[int, int]) -> int:
            return xy[0] if _METAL_ORIENT[layer] == "h" else xy[1]

        # Seed via taps.
        active_vias: list[tuple[str, tuple[int, int], tuple[str, int], tuple[str, int]]] = []
        for vname, vc, lo_l, li, hi_l, hi in via_links:
            k_lo, k_hi = (lo_l, li), (hi_l, hi)
            if strip_net.get(k_lo) == net and strip_net.get(k_hi) == net:
                strip_taps[k_lo].add(_pos(lo_l, vc))
                strip_taps[k_hi].add(_pos(hi_l, vc))
                active_vias.append((vname, vc, k_lo, k_hi))

        # Seed same-layer crossing taps.
        same_links: list[tuple[tuple[str, int], int, tuple[str, int], int]] = []
        for layer, rects in strips.items():
            for i, b in enumerate(rects):
                if strip_net.get((layer, i)) != net:
                    continue
                for j in _hit_strips(layer, b):
                    if j <= i or strip_net.get((layer, j)) != net:
                        continue
                    b2 = strips[layer][j]
                    ox = (max(b[0], b2[0]) + min(b[2], b2[2])) // 2
                    oy = (max(b[1], b2[1]) + min(b[3], b2[3])) // 2
                    p1, p2 = _pos(layer, (ox, oy)), _pos(layer, (ox, oy))
                    strip_taps[(layer, i)].add(p1)
                    strip_taps[(layer, j)].add(p2)
                    same_links.append(((layer, i), p1, (layer, j), p2))

        # Locate inner-strap M5 strips & seed midpoint tap nodes.
        inner_nodes_key: dict[str, list[tuple[tuple[str, int], int]]] = {}
        ctl_mid_y = round((ctl_ref.origin[1] + band.control.height / 2.0) * 1000)
        ctl_y_lo = round(ctl_ref.origin[1] * 1000) + 200
        ctl_y_hi = round((ctl_ref.origin[1] + band.control.height) * 1000) - 200
        for side in ("left", "right"):
            if side not in band.inner_straps:
                continue
            ix = band.inner_straps[side][net]
            hits = _hit_strips("M5", (ix - 12, ctl_mid_y - 10, ix + 12, ctl_mid_y + 10))
            m5_i = next(i for i in hits if strip_net.get(("M5", i)) == net)
            taps_y = sorted({ctl_y_lo, ctl_mid_y, ctl_y_hi})
            inner_nodes_key[side] = []
            for ty in taps_y:
                strip_taps[("M5", m5_i)].add(ty)
                inner_nodes_key[side].append((("M5", m5_i), ty))

        # Locate wing decap tile rail taps on M1/M2 for each (wb, col, row).
        tile_w, tile_h = tile_spec.width_nm, tile_spec.height_nm
        wing_tile_taps: dict[str, list[tuple[tuple[str, int], int]]] = defaultdict(list)
        for wb in band.wing_boxes:
            for r in range(wb.rows):
                # In alternating flipped rows:
                # row r even (upright): VSS at y=r*th, VDD at y=(r+1)*th
                # row r odd  (flipped): VDD at y=r*th, VSS at y=(r+1)*th
                is_vss_bot = (r % 2 == 0)
                if net == "VSS":
                    y_rail = wb.y0 + (r * tile_h if is_vss_bot else (r + 1) * tile_h)
                else:
                    y_rail = wb.y0 + ((r + 1) * tile_h if is_vss_bot else r * tile_h)
                for c in range(wb.cols):
                    x_mid = wb.x0 + c * tile_w + tile_w // 2
                    # Prefer M1 (where V0 lands directly), fall back to M2.
                    found: tuple[str, int] | None = None
                    for lay in ("M1", "M2"):
                        for idx in _hit_strips(lay, (x_mid - 5, y_rail - 5, x_mid + 5, y_rail + 5)):
                            if strip_net.get((lay, idx)) == net:
                                found = (lay, idx)
                                break
                        if found is not None:
                            break
                    if found is None:
                        raise RuntimeError(
                            f"could not locate {net} rail tap for wing {wb.name} tile ({c},{r}) at ({x_mid},{y_rail})"
                        )
                    strip_taps[found].add(x_mid)
                    wing_tile_taps[wb.name].append((found, x_mid))

        # Assign compact node indices (excluding fixed ideal outer M5 strap nodes).
        ideal_keys = {
            ("M5", outer_m5_idx[("left", net)]),
            ("M5", outer_m5_idx[("right", net)]),
        }
        node_id: dict[tuple[tuple[str, int], int], int] = {}
        for skey, coords in strip_taps.items():
            if skey in ideal_keys:
                continue
            for p in sorted(coords):
                node_id[(skey, p)] = len(node_id)

        n_nodes = len(node_id)
        rows_g: list[int] = []
        cols_g: list[int] = []
        vals_g: list[float] = []

        def _add_res(u: int | None, v: int | None, r_ohm: float) -> None:
            if u == v:
                return
            g = 1.0 / max(r_ohm, 1e-6)
            if u is not None and v is not None:
                rows_g.extend((u, v, u, v))
                cols_g.extend((u, v, v, u))
                vals_g.extend((g, g, -g, -g))
            elif u is not None:
                rows_g.append(u)
                cols_g.append(u)
                vals_g.append(g)
            elif v is not None:
                rows_g.append(v)
                cols_g.append(v)
                vals_g.append(g)

        # Metal strip wire segments.
        for (layer, idx), coords in strip_taps.items():
            skey = (layer, idx)
            if skey in ideal_keys:
                continue
            pts = sorted(coords)
            if len(pts) < 2:
                continue
            x0, y0, x1, y1 = strips[layer][idx]
            w_nm = (y1 - y0) if _METAL_ORIENT[layer] == "h" else (x1 - x0)
            r_um = ohm_per_um[layer] * (_METAL_MIN_W_NM[layer] / max(w_nm, 1))
            for a, b in zip(pts, pts[1:], strict=False):
                u = node_id[(skey, a)]
                v = node_id[(skey, b)]
                _add_res(u, v, max(b - a, 1) / 1000.0 * r_um)

        # Same-layer overlaps (near-zero contact resistance = 0.1 ohm).
        for k1, p1, k2, p2 in same_links:
            u = None if k1 in ideal_keys else node_id[(k1, p1)]
            v = None if k2 in ideal_keys else node_id[(k2, p2)]
            _add_res(u, v, 0.1)

        # Via links (`via_ohm` each).
        for _vname, vc, k_lo, k_hi in active_vias:
            u = None if k_lo in ideal_keys else node_id[(k_lo, _pos(k_lo[0], vc))]
            v = None if k_hi in ideal_keys else node_id[(k_hi, _pos(k_hi[0], vc))]
            _add_res(u, v, via_ohm)

        # Tiny diagonal leak to guarantee nonsingularity on any floating sub-fragment.
        for u in range(n_nodes):
            rows_g.append(u)
            cols_g.append(u)
            vals_g.append(1e-12)

        net_data[net] = {
            "n": n_nodes,
            "rows": rows_g,
            "cols": cols_g,
            "vals": vals_g,
            "node_id": node_id,
            "inner_nodes": {
                side: [node_id[k] for k in keys] for side, keys in inner_nodes_key.items()
            },
            "wing_nodes": {
                wname: [node_id[k] for k in keys] for wname, keys in wing_tile_taps.items()
            },
        }

    # 4. Solve H1: Inner supply strap resistance to ideal outer M5 straps.
    inner_strap_ohm: dict[tuple[str, str], float] = {}
    for net in ("VSS", "VDD"):
        nd = net_data[net]
        for side, nodes in nd["inner_nodes"].items():
            rhs = np.zeros(nd["n"], dtype=np.float64)
            for u in nodes:
                rhs[u] += 1.0 / len(nodes)
            v_sol = _solve_sparse(nd["n"], nd["rows"], nd["cols"], nd["vals"], rhs)
            inner_strap_ohm[(side, net)] = float(np.mean([v_sol[u] for u in nodes]))

    central_loop_ohm = 0.0
    if band.inner_straps:
        for net in ("VSS", "VDD"):
            nd = net_data[net]
            all_inner = [u for nodes in nd["inner_nodes"].values() for u in nodes]
            rhs = np.zeros(nd["n"], dtype=np.float64)
            for u in all_inner:
                rhs[u] += 1.0 / len(all_inner)
            v_sol = _solve_sparse(nd["n"], nd["rows"], nd["cols"], nd["vals"], rhs)
            central_loop_ohm += float(np.mean([v_sol[u] for u in all_inner]))

    # 5. Solve H2: Coupled VDD + VSS + distributed MOSCAP AC admittance & Elmore RC per wing.
    wing_results: list[WingRcResult] = []
    n_vdd = net_data["VDD"]["n"]
    n_vss = net_data["VSS"]["n"]
    n_tot = n_vdd + n_vss

    # Base DC conductance matrix of coupled (VDD, VSS) network with VDD outer pinned to V_ac=1
    # and VSS outer pinned to 0.
    # For AC admittance of wing W alone (with all other wings' caps excluded so per-wing RC is
    # isolated, matching individual wing measurement):
    #   (G_vdd + j*w*C_wing) V_vdd - j*w*C_wing V_vss = G_vdd_boundary * 1
    #   -j*w*C_wing V_vdd + (G_vss + j*w*C_wing) V_vss = 0
    # And Elmore series resistance for wing W:
    #   R_series = (V_vdd_avg_at_1A_uniform + V_vss_avg_at_1A_uniform)
    #   where 1 A is distributed uniformly across all tiles of wing W!
    for wb in band.wing_boxes:
        tiles = wb.tiles
        c_wing_f = tiles * c_tile_f
        u_vdd = net_data["VDD"]["wing_nodes"][wb.name]
        u_vss = net_data["VSS"]["wing_nodes"][wb.name]

        # Exact Elmore series resistance (VDD path + VSS path) under uniform tile current.
        r_series = 0.0
        for net, u_list in (("VDD", u_vdd), ("VSS", u_vss)):
            nd = net_data[net]
            rhs = np.zeros(nd["n"], dtype=np.float64)
            for u in u_list:
                rhs[u] += 1.0 / len(u_list)
            v_sol = _solve_sparse(nd["n"], nd["rows"], nd["cols"], nd["vals"], rhs)
            r_series += float(np.mean([v_sol[u] for u in u_list]))

        rc_ps = r_series * c_wing_f * 1e12

        # Exact complex AC admittance Y(w) = I(w) / V_0 at 1 GHz and 5 GHz.
        usable: dict[float, float] = {}
        for freq_ghz in (1.0, 5.0):
            omega = 2.0 * math.pi * freq_ghz * 1e9
            jw_c = 1j * omega * c_tile_f
            c_rows: list[int] = [
                *net_data["VDD"]["rows"],
                *(r + n_vdd for r in net_data["VSS"]["rows"]),
            ]
            c_cols: list[int] = [
                *net_data["VDD"]["cols"],
                *(c + n_vdd for c in net_data["VSS"]["cols"]),
            ]
            c_vals: list[complex] = [
                *[complex(v) for v in net_data["VDD"]["vals"]],
                *[complex(v) for v in net_data["VSS"]["vals"]],
            ]
            # Drive VDD outer boundary to V_0 = 1 V via equivalent Norton current G_b * 1.
            # Notice G_b[u] = sum of row u in G_vdd (since interior links cancel to 0!).
            g_vdd_row_sum = np.zeros(n_vdd, dtype=np.float64)
            for r_i, v_i in zip(net_data["VDD"]["rows"], net_data["VDD"]["vals"], strict=True):
                g_vdd_row_sum[r_i] += v_i
            rhs_c = np.zeros(n_tot, dtype=np.complex128)
            rhs_c[:n_vdd] = g_vdd_row_sum

            for a, b in zip(u_vdd, u_vss, strict=True):
                bv = b + n_vdd
                c_rows.extend((a, bv, a, bv))
                c_cols.extend((a, bv, bv, a))
                c_vals.extend((jw_c, jw_c, -jw_c, -jw_c))

            v_ac = _solve_sparse_complex(n_tot, c_rows, c_cols, c_vals, rhs_c)
            # Total capacitive current flowing across all tiles of this wing:
            i_cap = sum(jw_c * (v_ac[a] - v_ac[b + n_vdd]) for a, b in zip(u_vdd, u_vss, strict=True))
            # Usable capacitance ratio = Im(Y_wing) / (omega * C_wing) = C_eff / C_wing.
            usable[freq_ghz] = float(i_cap.imag / (omega * c_wing_f))

        wing_results.append(
            WingRcResult(
                name=wb.name,
                cols=wb.cols,
                rows=wb.rows,
                tiles=tiles,
                cap_pf=c_wing_f * 1e12,
                series_ohm=r_series,
                rc_ps=rc_ps,
                usable_1ghz=usable[1.0],
                usable_5ghz=usable[5.0],
            )
        )

    tot_pf = sum(w.cap_pf for w in wing_results)
    eff_1 = sum(w.cap_pf * w.usable_1ghz for w in wing_results)
    eff_5 = sum(w.cap_pf * w.usable_5ghz for w in wing_results)
    return BandPdnReport(
        macro_name=band.cell.name,
        wire_corner=wire_corner,
        via_ohm=via_ohm,
        inner_strap_ohm=inner_strap_ohm,
        central_loop_ohm=central_loop_ohm,
        wings=tuple(wing_results),
        total_decap_pf=tot_pf,
        effective_decap_1ghz_pf=eff_1,
        effective_decap_5ghz_pf=eff_5,
    )
