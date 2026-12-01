"""The part of a BROM macro that does not depend on its ROM contents.

Programming only moves V2 and V3 cuts, so every image of one macro shape has the
same footprint, pins and other layers. A flow can therefore harden against one
stable-named abstract and swap each unit's programmed macro in afterwards. The
fingerprints here let it refuse a macro for which that does not hold.
"""

from __future__ import annotations

import re
from hashlib import sha256
from typing import Any

import numpy as np

from ..layout.layers import LAYERS

__all__ = ["PROGRAMMING_LAYERS", "abstract_name", "frozen_geometry_sha256"]

#: The only layers that differ between two images of one macro shape.
PROGRAMMING_LAYERS = ("V2", "V3")

#: The programming digest in a macro name.
_DIGEST = re.compile(r"_[0-9a-f]{12}(?=_|$)")


def abstract_name(name: str) -> str:
    """The macro name `name` without its programming digest."""
    stable, count = _DIGEST.subn("", name)
    if count != 1:
        raise ValueError(f"expected one programming digest in {name!r}, found {count}")
    return stable


def _own_polygons_by_spec(
    cell: Any, skipped: set[tuple[int, int]]
) -> dict[tuple[int, int], list[Any]]:
    """Group `cell`'s own polygons and path polygons by ``(layer, datatype)``."""
    by_spec: dict[tuple[int, int], list[Any]] = {}
    for collection in (cell.polygons, cell.paths):
        for ps in collection:
            for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
                key = (int(layer), int(dt))
                if key not in skipped:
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
    for blob in sorted((np.round(p, 1) + 0.0).astype(np.float64, copy=False).tobytes() for p in polygons):
        digest.update(blob)


def frozen_geometry_sha256(top: Any) -> str:
    """Hierarchical hash of `top`'s shapes and labels, leaving out V2 and V3.

    Cell names are not hashed, and every cell's own polygons, labels and child
    references are canonically sorted and memoized by cell object so two images
    of one macro shape hash identically without flattening the GDS hierarchy.
    """
    skipped = {
        (LAYERS[layer]["layer"], LAYERS[layer]["datatype"])
        for layer in PROGRAMMING_LAYERS
    }
    memo: dict[int, bytes] = {}

    def hash_cell(cell: Any) -> bytes:
        cid = id(cell)
        cached = memo.get(cid)
        if cached is not None:
            return cached

        digest = sha256(b"brom_frozen_hier_v1\0")
        own_polys = _own_polygons_by_spec(cell, skipped)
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
            refs.append((hash_cell(ref.ref_cell), ox, oy, rot, mag, xref, arr_info))
        refs.sort()
        digest.update(b"R")
        for entry in refs:
            digest.update(entry[0])
            digest.update(repr(entry[1:]).encode())

        out = digest.digest()
        memo[cid] = out
        return out

    return hash_cell(top).hex()
