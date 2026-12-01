"""Metal-only connectivity for the rectangular peripheral and macro routes."""

import math
from collections import defaultdict
from math import floor
from typing import Any

from ..layout.layers import LAYERS

_METALS = ("M1", "V1", "M2", "V2", "M3", "V3", "M4", "V4", "M5", "V5", "M6")
_METAL_INDEX = {name: i for i, name in enumerate(_METALS)}
# Odd metals (M1, M3, M5) run mostly vertically: bin by X and sweep by Y.
# Even metals (M2, M4, M6) run mostly horizontally: bin by Y and sweep by X.
_VERTICAL = frozenset((0, 4, 8))
_IDENTITY = ((1.0, 0.0), (0.0, 1.0))


def _ref_matrix(
    rotation: float | None, magnification: float | None, x_reflection: bool
) -> tuple[tuple[float, float], tuple[float, float]]:
    mag = 1.0 if magnification is None else float(magnification)
    sx, sy = mag, (-mag if x_reflection else mag)
    if not rotation:
        return ((sx, 0.0), (0.0, sy))
    rad = math.radians(float(rotation))
    c, s = math.cos(rad), math.sin(rad)
    return ((c * sx, -s * sy), (s * sx, c * sy))


def _matmul(
    a: tuple[tuple[float, float], tuple[float, float]],
    b: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
        (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]),
    )


def _extract_metal_rects(
    top: Any, numbers: dict[int, int], *, recursive: bool
) -> tuple[list[list[tuple[float, float, float, float, int]]], int]:
    """Collect ``(x0, y0, x1, y1, gid)`` metal/via bboxes grouped by layer index."""
    by_layer: list[list[tuple[float, float, float, float, int]]] = [
        [] for _ in range(len(_METALS))
    ]
    gid = 0
    if not recursive:
        for polygon in top.polygons:
            for points, layer, datatype in zip(
                polygon.polygons, polygon.layers, polygon.datatypes, strict=True
            ):
                if datatype == 0 and layer in numbers:
                    lo, hi = points.min(axis=0), points.max(axis=0)
                    by_layer[numbers[layer]].append(
                        (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]), gid)
                    )
                    gid += 1
        return by_layer, gid

    own_cache: dict[int, list[tuple[int, float, float, float, float]]] = {}

    def own_rects(cell: Any) -> list[tuple[int, float, float, float, float]]:
        cid = id(cell)
        cached = own_cache.get(cid)
        if cached is not None:
            return cached
        items: list[tuple[int, float, float, float, float]] = []
        for collection in (cell.polygons, cell.paths):
            for ps in collection:
                for points, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
                    if dt == 0 and layer in numbers:
                        lo, hi = points.min(axis=0), points.max(axis=0)
                        items.append(
                            (
                                numbers[layer],
                                float(lo[0]),
                                float(lo[1]),
                                float(hi[0]),
                                float(hi[1]),
                            )
                        )
        own_cache[cid] = items
        return items

    def walk(
        cell: Any,
        mat: tuple[tuple[float, float], tuple[float, float]],
        offset: tuple[float, float],
    ) -> None:
        nonlocal gid
        tx, ty = offset
        if cell.polygons or cell.paths:
            if mat == _IDENTITY:
                for idx, x0, y0, x1, y1 in own_rects(cell):
                    by_layer[idx].append((x0 + tx, y0 + ty, x1 + tx, y1 + ty, gid))
                    gid += 1
            elif mat[0][1] == 0.0 and mat[1][0] == 0.0:
                sx, sy = mat[0][0], mat[1][1]
                for idx, x0, y0, x1, y1 in own_rects(cell):
                    ax0, ax1 = sx * x0 + tx, sx * x1 + tx
                    ay0, ay1 = sy * y0 + ty, sy * y1 + ty
                    by_layer[idx].append(
                        (
                            min(ax0, ax1),
                            min(ay0, ay1),
                            max(ax1, ax0),
                            max(ay1, ay0),
                            gid,
                        )
                    )
                    gid += 1
            else:
                for collection in (cell.polygons, cell.paths):
                    for ps in collection:
                        for points, layer, dt in zip(
                            ps.polygons, ps.layers, ps.datatypes
                        ):
                            if dt == 0 and layer in numbers:
                                xs = points[:, 0]
                                ys = points[:, 1]
                                nx = mat[0][0] * xs + mat[0][1] * ys + tx
                                ny = mat[1][0] * xs + mat[1][1] * ys + ty
                                by_layer[numbers[layer]].append(
                                    (
                                        float(nx.min()),
                                        float(ny.min()),
                                        float(nx.max()),
                                        float(ny.max()),
                                        gid,
                                    )
                                )
                                gid += 1
        for ref in cell.references:
            if hasattr(ref, "columns"):
                for (layer, dt), ps in ref.get_polygons(by_spec=True).items():
                    if dt != 0 or layer not in numbers:
                        continue
                    idx = numbers[layer]
                    for points in ps:
                        if mat == _IDENTITY:
                            lo, hi = points.min(axis=0), points.max(axis=0)
                            by_layer[idx].append(
                                (
                                    float(lo[0]) + tx,
                                    float(lo[1]) + ty,
                                    float(hi[0]) + tx,
                                    float(hi[1]) + ty,
                                    gid,
                                )
                            )
                        else:
                            xs = points[:, 0]
                            ys = points[:, 1]
                            nx = mat[0][0] * xs + mat[0][1] * ys + tx
                            ny = mat[1][0] * xs + mat[1][1] * ys + ty
                            by_layer[idx].append(
                                (
                                    float(nx.min()),
                                    float(ny.min()),
                                    float(nx.max()),
                                    float(ny.max()),
                                    gid,
                                )
                            )
                        gid += 1
                continue
            ox, oy = float(ref.origin[0]), float(ref.origin[1])
            cx = mat[0][0] * ox + mat[0][1] * oy + tx
            cy = mat[1][0] * ox + mat[1][1] * oy + ty
            local = _ref_matrix(
                ref.rotation, ref.magnification, bool(ref.x_reflection)
            )
            child_mat = mat if local == _IDENTITY else _matmul(mat, local)
            walk(ref.ref_cell, child_mat, (cx, cy))

    walk(top, _IDENTITY, (0.0, 0.0))
    return by_layer, gid


def metal_components(top: Any, *, recursive=False):
    """Return a point-to-component lookup; ignore child FEOL and substrate."""
    numbers = {LAYERS[name]["layer"]: i for i, name in enumerate(_METALS)}
    by_layer, total = _extract_metal_rects(top, numbers, recursive=recursive)
    parents = list(range(total))

    def root(i: int) -> int:
        r = i
        while parents[r] != r:
            r = parents[r]
        while parents[i] != r:
            nxt = parents[i]
            parents[i] = r
            i = nxt
        return r

    # Bin each layer along its narrow axis (X for vertical metals M1/M3/M5,
    # Y for horizontal metals M2/M4/M6) and sweep along the long axis.
    # This avoids blowing up tile counts on long bitlines and candidate tracks
    # while preserving exact same-layer edge abutment and cross-layer overlap.
    grid = 108.0
    inv_grid = 1.0 / grid

    def bin_layer(
        rects: list[tuple[float, float, float, float, int]], vertical: bool
    ) -> dict[int, list[tuple[float, float, float, float, int]]]:
        bins: dict[int, list[tuple[float, float, float, float, int]]] = defaultdict(
            list
        )
        if vertical:
            for x0, y0, x1, y1, gid in rects:
                entry = (y0, y1, x0, x1, gid)
                for b in range(floor(x0 * inv_grid), floor(x1 * inv_grid) + 1):
                    bins[b].append(entry)
        else:
            for x0, y0, x1, y1, gid in rects:
                entry = (x0, x1, y0, y1, gid)
                for b in range(floor(y0 * inv_grid), floor(y1 * inv_grid) + 1):
                    bins[b].append(entry)
        for entries in bins.values():
            entries.sort()
        return bins

    layer_bins: list[dict[int, list[tuple[float, float, float, float, int]]]] = []
    for layer_idx, rects in enumerate(by_layer):
        bins = bin_layer(rects, layer_idx in _VERTICAL)
        layer_bins.append(bins)
        # Same-layer connectivity: overlap or positive-length edge abutment.
        for entries in bins.values():
            if len(entries) < 2:
                continue
            active: list[tuple[float, float, float, int]] = []
            for s0, s1, o0, o1, gid in entries:
                if active:
                    active = [a for a in active if a[0] >= s0]
                    for a_s1, a_o0, a_o1, a_gid in active:
                        ds = (min(a_s1, s1)) - s0
                        lo = max(a_o0, o0)
                        hi = min(a_o1, o1)
                        do = hi - lo
                        if do >= 0.0 and (ds > 0.0 or do > 0.0):
                            ra, rb = root(gid), root(a_gid)
                            if ra != rb:
                                parents[ra] = rb
                active.append((s1, o0, o1, gid))

    # Adjacent-layer connectivity (metal <-> via): strict interior overlap.
    for via_idx in (1, 3, 5, 7, 9):
        vias = by_layer[via_idx]
        if not vias:
            continue
        for metal_idx in (via_idx - 1, via_idx + 1):
            m_bins = layer_bins[metal_idx]
            if not m_bins:
                continue
            v_bins = (
                layer_bins[via_idx]
                if (via_idx in _VERTICAL) == (metal_idx in _VERTICAL)
                else bin_layer(vias, metal_idx in _VERTICAL)
            )
            for b, v_entries in v_bins.items():
                m_entries = m_bins.get(b)
                if not m_entries:
                    continue
                im = iv = 0
                nm, nv = len(m_entries), len(v_entries)
                active_m: list[tuple[float, float, float, int]] = []
                active_v: list[tuple[float, float, float, int]] = []
                while im < nm and iv < nv:
                    m_cur = m_entries[im]
                    v_cur = v_entries[iv]
                    if m_cur[0] <= v_cur[0]:
                        s0, s1, o0, o1, gid = m_cur
                        im += 1
                        if active_v:
                            active_v = [a for a in active_v if a[0] > s0]
                            for _a_s1, a_o0, a_o1, a_gid in active_v:
                                if (min(a_o1, o1)) > (
                                    max(a_o0, o0)
                                ):
                                    ra, rb = root(gid), root(a_gid)
                                    if ra != rb:
                                        parents[ra] = rb
                        active_m.append((s1, o0, o1, gid))
                    else:
                        s0, s1, o0, o1, gid = v_cur
                        iv += 1
                        if active_m:
                            active_m = [a for a in active_m if a[0] > s0]
                            for _a_s1, a_o0, a_o1, a_gid in active_m:
                                if (min(a_o1, o1)) > (
                                    max(a_o0, o0)
                                ):
                                    ra, rb = root(gid), root(a_gid)
                                    if ra != rb:
                                        parents[ra] = rb
                        active_v.append((s1, o0, o1, gid))
                while im < nm and active_v:
                    s0, s1, o0, o1, gid = m_entries[im]
                    im += 1
                    active_v = [a for a in active_v if a[0] > s0]
                    for _a_s1, a_o0, a_o1, a_gid in active_v:
                        if (min(a_o1, o1)) > (max(a_o0, o0)):
                            ra, rb = root(gid), root(a_gid)
                            if ra != rb:
                                parents[ra] = rb
                while iv < nv and active_m:
                    s0, s1, o0, o1, gid = v_entries[iv]
                    iv += 1
                    active_m = [a for a in active_m if a[0] > s0]
                    for _a_s1, a_o0, a_o1, a_gid in active_m:
                        if (min(a_o1, o1)) > (max(a_o0, o0)):
                            ra, rb = root(gid), root(a_gid)
                            if ra != rb:
                                parents[ra] = rb

    def component(metal: str, x: float, y: float) -> int:
        target = _METAL_INDEX[metal]
        if target in _VERTICAL:
            s, o = y, x
        else:
            s, o = x, y
        entries = layer_bins[target].get(floor(o * inv_grid), ())
        roots = set()
        for s0, s1, o0, o1, gid in entries:
            if s0 >= s:
                break
            if s < s1 and o0 < o < o1:
                roots.add(root(gid))
        if len(roots) != 1:
            raise ValueError(f"missing or ambiguous metal route at {metal} ({x}, {y})")
        return roots.pop()

    return component
