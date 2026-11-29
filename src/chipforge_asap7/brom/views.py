"""LEF abstract and Verilog model of a compiled BROM macro.

Both views are derived from what the compiler already built: the LEF from the
macro's flattened GDS and pin labels, the Verilog from the circuit's pins and
the programmed words. Neither carries timing; Liberty waits on characterized,
extracted timing.

The macro's bus pins are already named ``A[3]``, as a gate netlist and DEF
name them, so GDS labels, CDL, LEF and Verilog all agree.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

from ..layout.layers import LAYERS
from .compiler import BromSpec, selector_map

__all__ = ["macro_lef", "macro_verilog", "rename_lef_macro"]

_BUS = re.compile(r"^(\w+)\[(\d+)\]$")
#: Layers the router must treat as fully blocked over the macro.
COVERED = ("M1", "M2", "M3")
#: Layers whose drawn shapes are emitted exactly, so pins on M4 stay reachable.
EXACT = ("M4", "M5", "M6")
_IDENTITY = ((1.0, 0.0), (0.0, 1.0))


def _direction(pin: str) -> tuple[str, str]:
    if pin == "VDD":
        return "INOUT", "POWER"
    if pin == "VSS":
        return "INOUT", "GROUND"
    if pin.startswith("Q["):
        return "OUTPUT", "SIGNAL"
    return "INPUT", "SIGNAL"


def _um(nm: float) -> str:
    return f"{nm / 1000:.3f}"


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


def _apply_bbox(
    points: Any,
    mat: tuple[tuple[float, float], tuple[float, float]],
    offset: tuple[float, float],
) -> tuple[float, float, float, float]:
    tx, ty = offset
    if mat == _IDENTITY:
        lo, hi = points.min(axis=0), points.max(axis=0)
        return (
            float(lo[0]) + tx,
            float(lo[1]) + ty,
            float(hi[0]) + tx,
            float(hi[1]) + ty,
        )
    xs = points[:, 0]
    ys = points[:, 1]
    nx = mat[0][0] * xs + mat[0][1] * ys + tx
    ny = mat[1][0] * xs + mat[1][1] * ys + ty
    return (float(nx.min()), float(ny.min()), float(nx.max()), float(ny.max()))


def _rects_by_layer(
    top: Any, layers: Iterable[str]
) -> dict[str, list[tuple[float, float, float, float]]]:
    """Extract rectangular shapes on `layers` in one hierarchical pass.

    Subtrees that contain none of `layers` (for instance dense CMOS cells,
    fillers, taps and spacers) are skipped without flattening.
    """
    layer_list = tuple(layers)
    target = {
        (LAYERS[layer]["layer"], LAYERS[layer]["datatype"]): layer
        for layer in layer_list
    }
    has_cache: dict[int, bool] = {}

    def has_target(cell: Any) -> bool:
        cid = id(cell)
        cached = has_cache.get(cid)
        if cached is not None:
            return cached
        found = any(
            (layer, dt) in target
            for ps in cell.polygons
            for layer, dt in zip(ps.layers, ps.datatypes)
        )
        if not found and cell.paths:
            found = any(
                (layer, dt) in target
                for path in cell.paths
                for layer, dt in zip(path.layers, path.datatypes)
            )
        if not found:
            found = any(has_target(ref.ref_cell) for ref in cell.references)
        has_cache[cid] = found
        return found

    own_cache: dict[int, list[tuple[str, float, float, float, float]]] = {}

    def own_rects(cell: Any) -> list[tuple[str, float, float, float, float]]:
        cid = id(cell)
        cached = own_cache.get(cid)
        if cached is not None:
            return cached
        items: list[tuple[str, float, float, float, float]] = []
        for collection in (cell.polygons, cell.paths):
            for ps in collection:
                for points, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
                    layer_name = target.get((int(layer), int(dt)))
                    if layer_name is None:
                        continue
                    if len(points) != 4:
                        raise ValueError(
                            f"non-rectangular {layer_name} shape in BROM macro"
                        )
                    lo, hi = points.min(axis=0), points.max(axis=0)
                    items.append(
                        (layer_name, float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
                    )
        own_cache[cid] = items
        return items

    rects: dict[str, set[tuple[float, float, float, float]]] = {
        layer: set() for layer in layer_list
    }

    def add_polygons(
        by_spec: dict[tuple[int, int], list[Any]],
        mat: tuple[tuple[float, float], tuple[float, float]],
        offset: tuple[float, float],
    ) -> None:
        for spec_key, layer_name in target.items():
            for points in by_spec.get(spec_key, ()):
                if len(points) != 4:
                    raise ValueError(
                        f"non-rectangular {layer_name} shape in BROM macro"
                    )
                rects[layer_name].add(_apply_bbox(points, mat, offset))

    def walk(
        cell: Any,
        mat: tuple[tuple[float, float], tuple[float, float]],
        offset: tuple[float, float],
    ) -> None:
        if not has_target(cell):
            return
        if cell.polygons or cell.paths:
            tx, ty = offset
            if mat == _IDENTITY:
                for layer_name, x0, y0, x1, y1 in own_rects(cell):
                    rects[layer_name].add((x0 + tx, y0 + ty, x1 + tx, y1 + ty))
            elif mat[0][1] == 0.0 and mat[1][0] == 0.0:
                sx, sy = mat[0][0], mat[1][1]
                for layer_name, x0, y0, x1, y1 in own_rects(cell):
                    ax0, ax1 = sx * x0 + tx, sx * x1 + tx
                    ay0, ay1 = sy * y0 + ty, sy * y1 + ty
                    rects[layer_name].add(
                        (
                            min(ax0, ax1),
                            min(ay0, ay1),
                            max(ax1, ax0),
                            max(ay1, ay0),
                        )
                    )
            else:
                for collection in (cell.polygons, cell.paths):
                    for ps in collection:
                        for points, layer, dt in zip(
                            ps.polygons, ps.layers, ps.datatypes
                        ):
                            layer_name = target.get((int(layer), int(dt)))
                            if layer_name is None:
                                continue
                            if len(points) != 4:
                                raise ValueError(
                                    f"non-rectangular {layer_name} shape in BROM macro"
                                )
                            rects[layer_name].add(_apply_bbox(points, mat, offset))
        for ref in cell.references:
            if not has_target(ref.ref_cell):
                continue
            if hasattr(ref, "columns"):
                add_polygons(ref.get_polygons(by_spec=True), mat, offset)
                continue
            ox, oy = float(ref.origin[0]), float(ref.origin[1])
            tx = mat[0][0] * ox + mat[0][1] * oy + offset[0]
            ty = mat[1][0] * ox + mat[1][1] * oy + offset[1]
            local = _ref_matrix(
                ref.rotation, ref.magnification, bool(ref.x_reflection)
            )
            child_mat = mat if local == _IDENTITY else _matmul(mat, local)
            walk(ref.ref_cell, child_mat, (tx, ty))

    walk(top, _IDENTITY, (0.0, 0.0))
    return {layer: sorted(rects[layer]) for layer in layer_list}


def _rects(top: Any, layer: str) -> list[tuple[float, float, float, float]]:
    return _rects_by_layer(top, (layer,))[layer]


def rename_lef_macro(lef: str, old_name: str, new_name: str) -> str:
    """Rename a single-macro LEF produced by `macro_lef` without re-extracting."""
    if old_name == new_name:
        return lef
    return (
        lef.replace(f"\nMACRO {old_name}\n", f"\nMACRO {new_name}\n", 1)
        .replace(f"\n  FOREIGN {old_name} ", f"\n  FOREIGN {new_name} ", 1)
        .replace(f"\nEND {old_name}\n", f"\nEND {new_name}\n", 1)
    )


def macro_lef(
    circuit: Any,
    top: Any,
    name: str | None = None,
    *,
    plan: dict[str, Any] | None = None,
) -> str:
    """LEF 5.8 abstract of `top`, the cell `build_macro(circuit)` returned.

    Coordinates move so the boundary's lower-left corner is the LEF origin.
    ``FOREIGN``'s point is, per the LEF spec, that origin in the GDS cell's
    coordinates, so a placer puts the GDS origin at the LEF origin minus it
    (as KLayout's DEF reader does). Each pin is the metal
    shape under its label: an M5 column reaching the bottom edge, or an M4
    bar reaching a side. M1-M3 are blocked over the whole footprint, M4-M6
    only where they are drawn. `name` overrides the macro's name in the LEF.
    Pass `plan` from `dense_macro_layout(circuit)` when already computed to
    avoid repeating layout lookup and cell copying.
    """
    name = name or circuit.name
    (x0, y0), (x1, y1) = top.get_bounding_box()
    if plan is None:
        from .dense_macro import dense_macro_layout

        _, plan = dense_macro_layout(circuit)
    labels = plan["ports"]

    def rect(r):
        return (
            f"      RECT {_um(r[0] - x0)} {_um(r[1] - y0)} "
            f"{_um(r[2] - x0)} {_um(r[3] - y0)} ;"
        )

    drawn = _rects_by_layer(top, EXACT)
    pins, pin_shapes = [], set()
    for pin in circuit.pins:
        metal, px, py = labels[pin]
        shapes = [r for r in drawn[metal] if r[0] <= px <= r[2] and r[1] <= py <= r[3]]
        if not shapes:
            raise ValueError(f"no {metal} under pin label {pin}")
        pin_shapes.update((metal, r) for r in shapes)
        direction, use = _direction(pin)
        pins += [
            f"  PIN {pin}",
            f"    DIRECTION {direction} ;",
            f"    USE {use} ;",
            "    PORT",
            f"      LAYER {metal} ;",
            *(rect(r) for r in shapes),
            "    END",
            f"  END {pin}",
        ]
    box = (x0, y0, x1, y1)
    obs = ["  OBS"]
    for layer in COVERED:
        obs += [f"    LAYER {layer} ;", rect(box)]
    for layer in EXACT:
        shapes = [r for r in drawn[layer] if (layer, r) not in pin_shapes]
        if shapes:
            obs += [f"    LAYER {layer} ;", *(rect(r) for r in shapes)]
    obs.append("  END")
    return "\n".join(
        [
            "VERSION 5.8 ;",
            'BUSBITCHARS "[]" ;',
            'DIVIDERCHAR "/" ;',
            "",
            f"MACRO {name}",
            "  CLASS BLOCK ;",
            f"  FOREIGN {name} {_um(x0)} {_um(y0)} ;",
            "  ORIGIN 0 0 ;",
            f"  SIZE {_um(x1 - x0)} BY {_um(y1 - y0)} ;",
            "  SYMMETRY X Y ;",
            *pins,
            *obs,
            f"END {name}",
            "",
            "END LIBRARY",
            "",
        ]
    )


def _mode(circuit: Any) -> str:
    if circuit.replica is not None:
        return "self_timed"
    return "clocked" if "CLK" in circuit.pins else "phases"


def macro_verilog(circuit: Any, spec: BromSpec, words: Sequence[int]) -> str:
    """Zero-delay behavioral model of the macro, matching its transistors.

    It follows the switch-level behavior, not just the read protocol: address
    latches open while PRECHN is low, bitlines are dynamic (precharged by
    PRECHN low, discharged while EVAL and PRECHN are both high, otherwise
    held), unused address codes discharge nothing, and Q latches are
    transparent while SAMPLE is high, followed by the rising-edge register
    when the macro has one. A bitline keeper only holds a level the model
    already holds, so it adds nothing here. The clocked variants carry the
    controller's equations; the self-timed one replaces its replica with
    ideal acknowledgments. Under ``SYNTHESIS`` the module is a black box.
    """
    mapping = selector_map(spec, words)
    if circuit.array is None or circuit.array.mapping != mapping:
        raise ValueError("words do not match the circuit's programmed array")
    mode = _mode(circuit)
    ab, bits, ways = spec.address_bits, spec.bits, spec.ways
    cols = spec.columns
    rows = spec.depth // ways

    ports, decls = [], []
    for pin in circuit.pins:
        if pin in ("VDD", "VSS"):
            continue
        match = _BUS.match(pin)
        name = match[1] if match else pin
        if name in ports:
            continue
        ports.append(name)
        width = {"A": ab, "Q": bits}.get(name)
        kind = "output" if name == "Q" else "input"
        decls.append(
            f"  {kind} [{width - 1}:0] {name};" if width else f"  {kind} {name};"
        )

    lines = [
        (
            f"// Behavioral model of {circuit.name}: {spec.depth} x {bits}, "
            f"{ways}-way, {mode.replace('_', '-')} interface. Zero delay; no timing."
        ),
        f"module {circuit.name} ({', '.join(ports)});",
        *decls,
        "`ifndef SYNTHESIS",
        f"  reg [{bits - 1}:0] mem [0:{spec.depth - 1}];",
        "  initial begin",
        *(f"    mem[{i}] = {bits}'h{w:x};" for i, w in enumerate(words)),
        "  end",
    ]
    if mode != "phases":
        lines.append("  wire PRECHN, EVAL, SAMPLE;")
    if mode == "self_timed":
        # The replica's acknowledgments, with its delays taken as zero.
        lines += [
            "  wire PRECHN_FAR = PRECHN;",
            "  wire READ_READY = EVAL;",
            "  wire SAMPLE_CLOSED = ~SAMPLE;",
            "  wire CANDIDATE_BUSY = EVAL;",
        ]
    if mode != "phases":
        lines += [
            "  wire request = RESETN & ~CLK;",
            "  wire sampling = SAMPLE | ~SAMPLE_CLOSED;",
            "  assign EVAL = PRECHN_FAR & (request | sampling);",
            "  assign SAMPLE = request & EVAL & READ_READY;",
            "  assign PRECHN = request | EVAL | sampling | CANDIDATE_BUSY;",
        ]
    lines += [
        f"  reg [{ab - 1}:0] addr;",
        f"  reg [{cols - 1}:0] bl_low;",
        f"  reg [{bits - 1}:0] q;",
        "  integer bit, way;",
        "  // Address latches are transparent during precharge.",
        "  always @(PRECHN or A) if (!PRECHN) addr = A;",
        "  // Dynamic bitlines: precharge, discharge, or hold.",
        "  always @(PRECHN or EVAL or addr)",
        f"    if (!PRECHN) bl_low = {cols}'b0;",
        f"    else if (EVAL && (addr >> {spec.column_bits}) < {rows})",
        f"      for (bit = 0; bit < {bits}; bit = bit + 1)",
        f"        for (way = 0; way < {ways}; way = way + 1)",
        f"          if (mem[(addr >> {spec.column_bits}) * {ways} + way][bit])",
        f"            bl_low[bit * {ways} + way] = 1'b1;",
        f"  reg [{bits - 1}:0] data;",
        "  always @* begin",
        f"    for (bit = 0; bit < {bits}; bit = bit + 1)",
        (
            "      data[bit] = bl_low[bit];"
            if ways == 1
            else (
                f"      data[bit] = bl_low[bit * {ways} + addr[0]];"
                if spec.column_bits == 1
                else f"      data[bit] = bl_low[bit * {ways} + addr[{spec.column_bits - 1}:0]];"
            )
        ),
        "  end",
        "  // Output latches are transparent while SAMPLE is high.",
        "  always @(SAMPLE or data) if (SAMPLE) q = data;",
    ]
    if circuit.output_register is not None:
        # The rising-edge bank: a master latch open while CLK is low, then a
        # slave open while it is high, between the sampling latches and Q.
        lines += [
            f"  reg [{bits - 1}:0] master, registered;",
            "  always @(CLK or q) if (!CLK) master = q;",
            "  always @(CLK or master) if (CLK) registered = master;",
            "  assign Q = registered;",
        ]
    else:
        lines.append("  assign Q = q;")
    lines += [
        "`endif",
        "endmodule",
        "",
    ]
    return "\n".join(lines)
