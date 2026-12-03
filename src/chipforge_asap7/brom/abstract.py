"""The part of a BROM macro that does not depend on its ROM contents.

Programming only moves V2 and V3 cuts at selector-array data sites, so every
image of one macro shape has the same footprint, pins, periphery routing, and
replica geometry. A flow can therefore harden against one stable-named abstract
and swap each unit's programmed macro in afterwards. The fingerprints here
leave out ONLY selector-array data-site V2/V3 via bounding boxes: any V2/V3
edit in the periphery, CGEN, spine, replica strip, or fixed selector gate/drain
contacts changes ``frozen_geometry_sha256``.
"""

from __future__ import annotations

import re
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import numpy as np

from ..layout.layers import LAYERS, require_gdspy
from .selector import SelectorPlan, array_height, block_y, default_selector_plan

if TYPE_CHECKING:
    from .compiler import BromSpec

__all__ = [
    "PROGRAMMING_LAYERS",
    "abstract_name",
    "data_site_axes",
    "frozen_geometry_sha256",
    "is_data_selector_cell",
    "is_data_via",
    "programming_sites",
    "strip_data_vias",
]

#: The only layers that differ between two images of one macro shape.
PROGRAMMING_LAYERS = ("V2", "V3")

#: The programming digest in a macro name.
_DIGEST = re.compile(r"_[0-9a-f]{12}(?=_|$)")

#: Matches dense data selector array child cells (never the replica strip).
_DATA_SELECTOR_SUFFIX = re.compile(r"_(?:dense|selector)_(bot_)?([LR])$")

#: Exact programming via sizes in nm from ``selector.build_selector_array``.
_V2_SIZE_NM = (18.0, 18.0)
_V3_SIZE_NM = (18.0, 24.0)


def abstract_name(name: str) -> str:
    """The macro name `name` without its programming digest."""
    stable, count = _DIGEST.subn("", name)
    if count != 1:
        raise ValueError(f"expected one programming digest in {name!r}, found {count}")
    return stable


def is_data_selector_cell(name: str) -> str | None:
    """Return ``'L'``, ``'R'``, ``'bot_L'``, or ``'bot_R'`` if `name` is a
    data selector array child cell; ``None`` for replica and periphery cells."""
    match = _DATA_SELECTOR_SUFFIX.search(name)
    if match is None:
        return None
    if not (name.startswith("brom_selector_") or "_selector_" in name):
        return None
    bot = match.group(1) or ""
    return f"{bot}{match.group(2)}"


def data_site_axes(
    plan: SelectorPlan, blocks: int, columns: int
) -> tuple[frozenset[float], frozenset[float], frozenset[float]]:
    """Array-local ``(xs, v2_ys, v3_ys)`` centres of every data programming via.

    Excludes the fixed drain V2 at ``ox + 81`` and the fixed live-gate access V2
    at ``(ox + 27, oy + plan.gate_y)`` (``M2`` candidate tracks never overlap
    ``plan.gate_y``, and ``M4`` tracks only accept ``V3`` cuts).
    """
    xs = frozenset(round(col * plan.width + 27.0, 1) for col in range(columns))
    block_ys = tuple(block_y(plan, b, blocks) for b in range(blocks))
    v2_ys = frozenset(
        round(oy + y, 1)
        for oy in block_ys
        for metal, y in plan.tracks
        if metal == "M2"
    )
    v3_ys = frozenset(
        round(oy + y, 1)
        for oy in block_ys
        for metal, y in plan.tracks
        if metal == "M4"
    )
    return xs, v2_ys, v3_ys


def is_data_via(
    polygon: Any,
    layer_name: str,
    xs: frozenset[float],
    v2_ys: frozenset[float],
    v3_ys: frozenset[float],
) -> bool:
    """True iff `polygon` on `layer_name` (``'V2'`` or ``'V3'``) is an exact
    data-site programming via in array-local coordinates."""
    if len(polygon) != 4:
        return False
    lo = polygon.min(axis=0)
    hi = polygon.max(axis=0)
    w = round(float(hi[0] - lo[0]), 1)
    h = round(float(hi[1] - lo[1]), 1)
    cx = round(float(lo[0] + hi[0]) / 2.0, 1)
    cy = round(float(lo[1] + hi[1]) / 2.0, 1)
    if layer_name == "V2":
        return (w, h) == _V2_SIZE_NM and cx in xs and cy in v2_ys
    if layer_name == "V3":
        return (w, h) == _V3_SIZE_NM and cx in xs and cy in v3_ys
    return False


def _infer_selector_geometry(cell: Any) -> tuple[SelectorPlan, int, int]:
    """Infer ``(SelectorPlan, blocks, columns)`` from a data selector cell."""
    bnd_spec = (LAYERS["BOUNDARY"]["layer"], LAYERS["BOUNDARY"]["datatype"])
    act_spec = (LAYERS["ACTIVE"]["layer"], LAYERS["ACTIVE"]["datatype"])
    boundary_box: tuple[float, float, float, float] | None = None
    row_active_h: float | None = None
    for ps in cell.polygons:
        for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
            key = (int(layer), int(dt))
            if key == bnd_spec:
                lo, hi = poly.min(axis=0), poly.max(axis=0)
                boundary_box = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
            elif key == act_spec and row_active_h is None:
                lo, hi = poly.min(axis=0), poly.max(axis=0)
                # Row active spans all columns (width >= 124 nm); tap active is 16 nm wide.
                if float(hi[0] - lo[0]) > 50.0:
                    row_active_h = float(hi[1] - lo[1])
    if boundary_box is None or row_active_h is None:
        raise ValueError(
            f"cannot infer selector geometry from cell {cell.name!r}: missing BOUNDARY/ACTIVE"
        )
    bx0, _by0, bx1, by1 = boundary_box
    columns = round((bx1 - bx0 - 108.0) / 108.0)
    h = round(by1 - 108.0)
    fins = round(row_active_h / 27.0)
    plan = default_selector_plan(fins)
    lo_b, hi_b = 1, max(1, h // plan.height)
    blocks: int | None = None
    while lo_b <= hi_b:
        mid = (lo_b + hi_b) // 2
        mh = array_height(plan, mid)
        if mh == h:
            blocks = mid
            break
        if mh < h:
            lo_b = mid + 1
        else:
            hi_b = mid - 1
    if blocks is None or columns < 1:
        raise ValueError(
            f"cannot match selector height {h} nm / columns {columns} in {cell.name!r}"
        )
    return plan, blocks, columns


def _selector_geometry_for_cell(
    cell: Any, suffix: str, spec: BromSpec | None
) -> tuple[SelectorPlan, int, int]:
    if spec is None:
        return _infer_selector_geometry(cell)
    plan = default_selector_plan(spec.fins, spec.vt)
    is_bot = suffix.startswith("bot_")
    side = suffix[-1]
    blocks = spec.bottom_blocks if is_bot else spec.top_blocks
    columns = spec.left_columns if side == "L" else (spec.columns - spec.left_columns)
    return plan, blocks, columns


def programming_sites(
    spec: BromSpec, physical: dict[str, Any]
) -> dict[str, set[tuple[float, float, float, float]]]:
    """Macro-coordinate bounding boxes ``(x0, y0, x1, y1)`` of every data-site
    programming ``V2`` and ``V3`` across all selector arrays in `physical`."""
    plan = default_selector_plan(spec.fins, spec.vt)
    out: dict[str, set[tuple[float, float, float, float]]] = {"V2": set(), "V3": set()}
    for entry in physical.get("arrays", ()):
        half = entry.get("half", "single")
        blocks = spec.bottom_blocks if half == "bottom" else spec.top_blocks
        lo, hi = entry["columns"]
        columns = hi - lo
        ox, oy = float(entry["origin_nm"][0]), float(entry["origin_nm"][1])
        mx = bool(entry.get("mirror_x", False))
        my = bool(entry.get("mirror_y", False))
        xs, v2_ys, v3_ys = data_site_axes(plan, blocks, columns)
        for layer_name, ys, (vw, vh) in (
            ("V2", v2_ys, _V2_SIZE_NM),
            ("V3", v3_ys, _V3_SIZE_NM),
        ):
            hw, hh = vw / 2.0, vh / 2.0
            for lx in xs:
                cx = ox - lx if mx else ox + lx
                for ly in ys:
                    cy = oy - ly if my else oy + ly
                    out[layer_name].add(
                        (
                            round(cx - hw, 1),
                            round(cy - hh, 1),
                            round(cx + hw, 1),
                            round(cy + hh, 1),
                        )
                    )
    return out


def strip_data_vias(
    cell: Any, plan: SelectorPlan, blocks: int, columns: int
) -> int:
    """Remove only selector-array data-site V2/V3 polygons from `cell` in place.

    Fixed drain/gate V2 vias and all other layers stay intact. Returns the
    number of stripped programming via polygons.
    """
    v2_key = (LAYERS["V2"]["layer"], LAYERS["V2"]["datatype"])
    v3_key = (LAYERS["V3"]["layer"], LAYERS["V3"]["datatype"])
    via_layer = {v2_key: "V2", v3_key: "V3"}
    xs, v2_ys, v3_ys = data_site_axes(plan, blocks, columns)
    gdspy = require_gdspy()
    kept = []
    removed = 0
    for ps in cell.polygons:
        if len(ps.polygons) == 1:
            lname = via_layer.get((int(ps.layers[0]), int(ps.datatypes[0])))
            if lname is not None and is_data_via(
                ps.polygons[0], lname, xs, v2_ys, v3_ys
            ):
                removed += 1
                continue
            kept.append(ps)
            continue
        sub = []
        changed = False
        for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
            lname = via_layer.get((int(layer), int(dt)))
            if lname is not None and is_data_via(poly, lname, xs, v2_ys, v3_ys):
                removed += 1
                changed = True
                continue
            sub.append((poly, layer, dt))
        if not changed:
            kept.append(ps)
        else:
            for poly, layer, dt in sub:
                kept.append(gdspy.Polygon(poly, layer=layer, datatype=dt))
    cell.polygons = kept
    return removed


def _own_polygons_by_spec(
    cell: Any,
    via_filter: tuple[
        dict[tuple[int, int], str],
        frozenset[float],
        frozenset[float],
        frozenset[float],
    ]
    | None = None,
) -> dict[tuple[int, int], list[Any]]:
    """Group `cell`'s own polygons and path polygons by ``(layer, datatype)``,
    omitting data-site programming V2/V3 polygons when `via_filter` is set."""
    by_spec: dict[tuple[int, int], list[Any]] = {}
    for collection in (cell.polygons, cell.paths):
        for ps in collection:
            for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
                key = (int(layer), int(dt))
                if via_filter is not None:
                    via_layer, xs, v2_ys, v3_ys = via_filter
                    lname = via_layer.get(key)
                    if lname is not None and is_data_via(poly, lname, xs, v2_ys, v3_ys):
                        continue
                by_spec.setdefault(key, []).append(poly)
    return by_spec


def _hash_polygons(digest: Any, polygons: list[Any]) -> None:
    """Update `digest` with canonically sorted rounded polygon bytes."""
    first_shape = polygons[0].shape
    if len(polygons) > 1 and all(p.shape == first_shape for p in polygons):
        arr = np.ascontiguousarray(
            np.round(np.asarray(polygons, dtype=np.float64), 1) + 0.0
        )
        row_bytes = arr.shape[1] * arr.shape[2] * 8
        flat = np.sort(
            arr.reshape(len(polygons), -1)
            .view(np.dtype((np.void, row_bytes)))
            .ravel()
        )
        digest.update(flat.tobytes())
        return
    for blob in sorted(
        (np.round(p, 1) + 0.0).astype(np.float64, copy=False).tobytes()
        for p in polygons
    ):
        digest.update(blob)


def frozen_geometry_sha256(top: Any, spec: BromSpec | None = None) -> str:
    """Hierarchical hash of `top`'s shapes and labels, leaving out ONLY
    selector-array data-site V2/V3 programming vias.

    Every V2/V3 outside selector-array data sites — including periphery routes,
    CGEN lanes, spine routes, replica strip vias, and fixed selector gate/drain
    vias — IS hashed so periphery or replica regressions are never masked.
    Cell names are not hashed, and every cell's own polygons, labels, and child
    references are canonically sorted and memoized by cell object so two images
    of one macro shape hash identically without flattening the GDS hierarchy.
    """
    via_layer = {
        (LAYERS["V2"]["layer"], LAYERS["V2"]["datatype"]): "V2",
        (LAYERS["V3"]["layer"], LAYERS["V3"]["datatype"]): "V3",
    }
    memo: dict[int, bytes] = {}

    def hash_cell(cell: Any, data_suffix: str | None) -> bytes:
        cid = id(cell)
        if data_suffix is None:
            cached = memo.get(cid)
            if cached is not None:
                return cached

        via_filter = None
        if data_suffix is not None:
            plan, blocks, columns = _selector_geometry_for_cell(cell, data_suffix, spec)
            xs, v2_ys, v3_ys = data_site_axes(plan, blocks, columns)
            via_filter = (via_layer, xs, v2_ys, v3_ys)

        digest = sha256(b"brom_frozen_hier_v2\0")
        own_polys = _own_polygons_by_spec(cell, via_filter)
        for layer, polygons in sorted(own_polys.items()):
            digest.update(b"P")
            digest.update(repr((layer, len(polygons))).encode())
            _hash_polygons(digest, polygons)

        labels = sorted(
            (
                label.text,
                int(label.layer),
                int(label.texttype),
                (
                    round(float(label.position[0]), 1) + 0.0,
                    round(float(label.position[1]), 1) + 0.0,
                ),
            )
            for label in cell.labels
        )
        digest.update(b"L")
        digest.update(repr(labels).encode())

        refs: list[tuple[Any, ...]] = []
        for ref in cell.references:
            ox = round(float(ref.origin[0]), 1) + 0.0
            oy = round(float(ref.origin[1]), 1) + 0.0
            rot = round(float(ref.rotation or 0.0), 3) + 0.0
            mag = (
                round(
                    float(1.0 if ref.magnification is None else ref.magnification), 6
                )
                + 0.0
            )
            xref = bool(ref.x_reflection)
            is_array = hasattr(ref, "columns")
            arr_info = (
                (
                    int(ref.columns),
                    int(ref.rows),
                    round(float(ref.spacing[0]), 1) + 0.0,
                    round(float(ref.spacing[1]), 1) + 0.0,
                )
                if is_array
                else None
            )
            child_suffix = (
                is_data_selector_cell(ref.ref_cell.name)
                if cell is top and not is_array
                else None
            )
            refs.append(
                (hash_cell(ref.ref_cell, child_suffix), ox, oy, rot, mag, xref, arr_info)
            )
        refs.sort()
        digest.update(b"R")
        for entry in refs:
            digest.update(entry[0])
            digest.update(repr(entry[1:]).encode())

        out = digest.digest()
        if data_suffix is None:
            memo[cid] = out
        return out

    return hash_cell(top, None).hex()
