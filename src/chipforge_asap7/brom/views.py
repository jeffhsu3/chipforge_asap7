"""LEF abstract, Verilog model, analytical timing/power, and Liberty views of a BROM macro.

LEF and Verilog are derived from what the compiler built: the LEF from the
macro's GDS and pin labels, the Verilog from the circuit's pins and programmed
words. ``estimate_timing`` walks the B-ROM's read, precharge, register, and
power paths analytically using ASAP7 logical effort; ``brom_macro_liberty``
renders OpenSTA-clean Liberty for ``tt``/``ff``/``ss`` from either those
estimates or measured SPICE characterization reports.

The macro's bus pins are named ``A[i]`` and ``Q[b]``, so GDS labels, CDL, LEF,
Verilog, and Liberty all agree.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from ..devices.rom_wire import FITTED_OHM_PER_UM
from ..devices.sizing import LogicalEffortModel
from ..layout.layers import LAYERS
from .compiler import BromSpec, selector_map, spec_feature_tags
from .selector import array_height, default_selector_plan

if TYPE_CHECKING:
    from .replica import ReplicaSpec

__all__ = [
    "CORNERS",
    "BromTimingEstimate",
    "brom_macro_liberty",
    "brom_macro_views",
    "estimate_timing",
    "macro_lef",
    "macro_verilog",
    "normalize_corner",
    "rename_lef_macro",
]

_BUS = re.compile(r"^(\w+)\[(\d+)\]$")
#: Layers the router must treat as fully blocked over the macro.
COVERED = ("M1", "M2", "M3")
#: Layers whose drawn shapes are emitted exactly, so pins on M4 stay reachable.
EXACT = ("M4", "M5", "M6")
_IDENTITY = ((1.0, 0.0), (0.0, 1.0))

#: Liberty corner -> (file suffix, delay scale), matching ``devices.rom_views``.
CORNERS: dict[str, tuple[str, float]] = {
    "typical": ("tt", 1.0),
    "fast": ("ff", 0.75),
    "slow": ("ss", 1.44),
}
_CORNER_ALIASES: dict[str, str] = {
    "typical": "typical",
    "tt": "typical",
    "fast": "fast",
    "ff": "fast",
    "slow": "slow",
    "ss": "slow",
}
#: Per-corner PVT and analytical power scaling: (vdd_v, temp_c, energy_scale,
#: leakage_scale_vs_tt). Matches TT 0.70V 25C, FF 0.77V -40C, SS 0.63V 125C.
_CORNER_PVT: dict[str, tuple[float, float, float, float]] = {
    "typical": (0.70, 25.0, 1.0, 1.0),
    "fast": (0.77, -40.0, (0.77 / 0.70) ** 2, 0.33),
    "slow": (0.63, 125.0, (0.63 / 0.70) ** 2, 33.0),
}
#: Effective transistor drive scaling relative to RVT (ASAP7 BSIM-CMG 107).
_VT_DRIVE_SCALE: dict[str, float] = {
    "rvt": 1.0,
    "lvt": 1.25,
    "slvt": 1.45,
    "sram": 0.80,
}
#: Analytical TT (0.70V, 25C) BSIM-CMG off-leakage scaling relative to RVT.
_VT_LEAK_SCALE: dict[str, float] = {
    "rvt": 1.0,
    "lvt": 5.8,
    "slvt": 55.0,
    "sram": 0.5,
}
#: Analytical TT (0.70V, 25C) BSIM-CMG RVT off-leakage per fin, in uW/fin
#: (calibrated to B-ROM 4x2 / 64x16 BSIM-CMG transient-settle idle measurements).
_ARRAY_LEAK_UW_PER_FIN = 10.0e-6
_PERIPH_LEAK_UW_PER_FIN = 8.5e-6
#: Multiplies every estimated delay: analytical model has not been extracted.
MARGIN = 1.5
#: Multiplies measured ideal-wire / reduced-netlist SPICE delays and constraints.
MEASURED_MARGIN = 1.25
#: Default Q output load capacitance in fF.
OUTPUT_LOAD_FF = 1.0
#: Diffusion capacitance per fin, relative to a fin's gate capacitance.
DIFFUSION_RATIO = 0.59
#: Minimum setup/hold constraint safety floor, in ps.
MIN_CONSTRAINT_PS = 10.0
#: Load index points (fF) for 1-D load-indexed measured Liberty tables.
LIBERTY_LOADS_FF = (0.0, 1.0, 4.0)


def normalize_corner(corner: str) -> str:
    """Resolve ``tt``/``ff``/``ss`` or ``typical``/``fast``/``slow`` to canonical name."""
    key = _CORNER_ALIASES.get(corner.strip().lower())
    if key is None:
        raise ValueError(
            f"unknown Liberty corner {corner!r}; expected one of "
            "typical/tt, fast/ff, slow/ss"
        )
    return key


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
    supply_ports = plan.get("supply_ports") or {}
    pins, pin_shapes = [], set()
    for pin in circuit.pins:
        points = supply_ports.get(pin) or (labels[pin],)
        if len(points) == 1:
            metal, px, py = points[0]
            shapes = [
                r for r in drawn[metal] if r[0] <= px <= r[2] and r[1] <= py <= r[3]
            ]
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
        else:
            collected: list[tuple[str, tuple[float, float, float, float]]] = []
            seen_shapes: set[tuple[str, tuple[float, float, float, float]]] = set()
            for metal, px, py in points:
                shapes = [
                    r for r in drawn[metal] if r[0] <= px <= r[2] and r[1] <= py <= r[3]
                ]
                if not shapes:
                    raise ValueError(f"no {metal} under pin label {pin}")
                for r in shapes:
                    key = (metal, r)
                    if key not in seen_shapes:
                        seen_shapes.add(key)
                        collected.append(key)
            pin_shapes.update(seen_shapes)
            direction, use = _direction(pin)
            pins += [
                f"  PIN {pin}",
                f"    DIRECTION {direction} ;",
                f"    USE {use} ;",
            ]
            for metal, r in sorted(collected):
                pins += [
                    "    PORT",
                    f"      LAYER {metal} ;",
                    rect(r),
                    "    END",
                ]
            pins.append(f"  END {pin}")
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

    ce_note = "chip-enabled, " if spec.chip_enable else ""
    sp_note = "selective-precharge, " if spec.selective_precharge else ""
    mode_note = (
        "edge-flow-through"
        if spec.read_mode == "edge_flow_through"
        else mode.replace("_", "-")
    )
    lines = [
        (
            f"// Behavioral model of {circuit.name}: {spec.depth} x {bits}, "
            f"{ways}-way, {ce_note}{sp_note}{mode_note} interface. Zero delay; no timing."
        ),
        f"module {circuit.name} ({', '.join(ports)});",
        *decls,
        "`ifndef SYNTHESIS",
        f"  reg [{bits - 1}:0] mem [0:{spec.depth - 1}];",
        "  initial begin",
        *(f"    mem[{i}] = {bits}'h{w:x};" for i, w in enumerate(words)),
        "  end",
    ]
    if spec.read_mode == "edge_flow_through":
        read_guard = "RESETN && CE" if spec.chip_enable else "RESETN"
        lines += [
            "  // CLK rising starts a self-ending read of A; Q holds directly in",
            "  // the sample latches until the next enabled read arrives.",
            f"  reg [{bits - 1}:0] sampled;",
            f"  always @(posedge CLK) if ({read_guard})",
            f"    sampled <= (A < {spec.depth}) ? mem[A] : {bits}'b0;",
            "  assign Q = sampled;",
            "`endif",
            "endmodule",
            "",
        ]
        return "\n".join(lines)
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
        if spec.chip_enable:
            lines += [
                "  reg cel;",
                "  // The CE latch is transparent while CLK is high, and cleared by RESETN.",
                "  always @* begin",
                "    if (!RESETN)",
                "      cel = 1'b0;",
                "    else if (CLK)",
                "      cel = CE;",
                "  end",
                "  wire request = RESETN & ~CLK & cel;",
            ]
        else:
            lines.append("  wire request = RESETN & ~CLK;")
        lines += [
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
    ]
    if spec.selective_precharge:
        way_expr = "addr[0]" if spec.column_bits == 1 else f"addr[{spec.column_bits - 1}:0]"
        lines += [
            "  // Selective precharge: only the addressed column way precharges and evaluates.",
            "  always @(PRECHN or EVAL or addr)",
            "    if (PRECHN && EVAL)",
            f"      for (bit = 0; bit < {bits}; bit = bit + 1)",
            (
                f"        bl_low[bit * {ways} + {way_expr}] = "
                f"((addr >> {spec.column_bits}) < {rows}) ? "
                f"mem[(addr >> {spec.column_bits}) * {ways} + {way_expr}][bit] : 1'b0;"
            ),
        ]
    else:
        lines += [
            "  // Dynamic bitlines: precharge, discharge, or hold.",
            "  always @(PRECHN or EVAL or addr)",
            f"    if (!PRECHN) bl_low = {cols}'b0;",
            f"    else if (EVAL && (addr >> {spec.column_bits}) < {rows})",
            f"      for (bit = 0; bit < {bits}; bit = bit + 1)",
            f"        for (way = 0; way < {ways}; way = way + 1)",
            f"          if (mem[(addr >> {spec.column_bits}) * {ways} + way][bit])",
            f"            bl_low[bit * {ways} + way] = 1'b1;",
        ]
    lines += [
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
        if spec.chip_enable:
            lines += [
                "  // CE-gated rising-edge output register: REG_CLK = ~request stays",
                "  // high on idle CE=0 cycles so master/slave flops do not toggle.",
                "  wire reg_clk = ~request;",
                f"  reg [{bits - 1}:0] master, registered;",
                "  always @(reg_clk or q) if (!reg_clk) master = q;",
                "  always @(reg_clk or master) if (reg_clk) registered = master;",
                "  assign Q = registered;",
            ]
        else:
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


# ── Analytical Timing, Power & Liberty ────────────────────────────────────────


@dataclass(frozen=True)
class BromTimingEstimate:
    """Analytical B-ROM timing (ps, margin included), pin caps (fF), dynamic
    energy (pJ / fJ), and idle static leakage (uW) at ``corner``."""

    clk_q: float
    slew: float
    setup: float
    hold: float
    min_low: float
    min_high: float
    min_period: float
    clk_cap: float
    resetn_cap: float
    address_cap: float
    read_energy_pj: float = 0.0
    bit_energy_fj: float = 0.0
    clk_energy_pj: float = 0.0
    q_toggle_energy_fj: float = 0.0
    leakage_uw: float = 0.0
    power_source: str = "estimated"
    corner: str = "typical"
    ce_cap: float | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None

    def at(self, corner: str) -> BromTimingEstimate:
        """Scale delays, dynamic energy, and leakage to `corner`; caps stay fixed."""
        target = normalize_corner(corner)
        base = normalize_corner(self.corner)
        if target == base:
            return self
        delay_ratio = CORNERS[target][1] / CORNERS[base][1]
        energy_ratio = _CORNER_PVT[target][2] / _CORNER_PVT[base][2]
        leak_ratio = _CORNER_PVT[target][3] / _CORNER_PVT[base][3]
        values: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "corner":
                values[f.name] = target
            elif val is None or f.name == "power_source" or f.name.endswith("_cap"):
                values[f.name] = val
            elif f.name.endswith(("_pj", "_fj")):
                values[f.name] = val * energy_ratio
            elif f.name == "leakage_uw":
                values[f.name] = val * leak_ratio
            else:
                values[f.name] = val * delay_ratio
        return BromTimingEstimate(**values)


def _default_macro_name(
    spec: BromSpec,
    *,
    self_timed: bool = True,
    replica: ReplicaSpec | None = None,
    replica_share: int = 1,
) -> str:
    prefix = "brom_selftimed" if self_timed else "brom_clocked"
    bank_tag = f"_b{spec.banks}" if spec.banks > 1 else ""
    feat_tags = spec_feature_tags(spec)
    keeper_tag = (
        f"_k{spec.keeper_fins}s{spec.keeper_stack}" if spec.keeper_fins else ""
    )
    reg_tag = "_posedge" if spec.registered_output else ""
    if self_timed:
        gp = replica.guard_pairs if replica is not None else 4
        eb = replica.extra_blocks if replica is not None else 1
        sh = replica.share if replica is not None else replica_share
        rep_tag = f"_g{gp}_e{eb}" + (f"_s{sh}" if sh > 1 else "")
    else:
        rep_tag = ""
    return (
        f"{prefix}_{spec.depth}x{spec.bits}_m{spec.ways}{bank_tag}"
        f"_f{spec.fins}_{spec.vt}{feat_tags}{keeper_tag}_dense{reg_tag}{rep_tag}"
    )


def _estimated_geometry_um(
    spec: BromSpec,
    *,
    self_timed: bool,
    registered_output: bool,
    replica_share: int,
    extra_blocks: int,
) -> tuple[float, float, float, float, float]:
    """Return ``(bank_w_um, bank_h_um, bl_um, half_um, total_area_um2)``."""
    plan = default_selector_plan(spec.fins, spec.vt)
    bl_blocks = spec.replica_blocks
    bl_um = array_height(plan, bl_blocks) / 1000.0
    half_um = spec.half_columns * plan.width / 1000.0
    array_w_um = spec.columns * plan.width / 1000.0
    # Dual-NOR2 CGEN lanes on both halves + center spine + outer margins.
    cgen_spine_um = 6.5 if spec.left_columns > 0 else 4.0
    bank_w_um = max(array_w_um + cgen_spine_um, 10.0)
    # Approximate central/bottom periphery height in um.
    mux_factor = {1: 0.0, 2: 0.21, 4: 0.35, 8: 0.91}[spec.ways]
    periph_area = (
        spec.columns * (0.14 if spec.banks == 2 else 0.093)
        + spec.columns * (spec.keeper_stack * 0.047 if spec.keeper_fins else 0.0)
        + spec.bits * (mux_factor + 0.163 + (0.327 if registered_output else 0.0))
        + (2.0 if registered_output else 0.0)
        + (0.8 if spec.read_mode == "edge_flow_through" else 0.0)
        + (0.5 if spec.chip_enable else 0.0)
        + ((1.5 + 0.1 * spec.ways) if spec.selective_precharge else 0.0)
        + spec.address_bits * 0.163
        + spec.blocks * 0.14
        + 2.4
        + (
            (3.6 + math.ceil(spec.bits / max(replica_share, 1)) * 0.63)
            if self_timed
            else 0.0
        )
    )
    bank_h_um = max(1.728, periph_area / max(bank_w_um * 0.55, 5.0))
    rep_h_um = (
        array_height(plan, bl_blocks + extra_blocks) / 1000.0 if self_timed else 0.0
    )
    if spec.banks == 2:
        top_h_um = max(array_height(plan, spec.top_blocks) / 1000.0, rep_h_um)
        bot_h_um = array_height(plan, spec.bottom_blocks) / 1000.0
        total_h_um = bank_h_um + top_h_um + bot_h_um + 0.6
    else:
        total_h_um = bank_h_um + max(bl_um, rep_h_um) + 0.4
    return bank_w_um, bank_h_um, bl_um, half_um, bank_w_um * total_h_um


def estimate_timing(
    spec: BromSpec,
    corner: str = "typical",
    *,
    self_timed: bool = True,
    registered_output: bool | None = None,
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    replica_share: int | None = None,
    replica: ReplicaSpec | None = None,
    column_um: dict[str, float] | None = None,
    model: LogicalEffortModel | None = None,
) -> BromTimingEstimate:
    """Analytical ASAP7 logical-effort timing, dynamic energy, and static leakage.

    Covers ``tt``/``ff``/``ss``, ``ways in {1,2,4,8}``, ``banks in {1,2}``,
    ``fins in {1,2,3}``, ``vt``/``periph_vt``, ``self_timed``,
    ``registered_output``, ``read_mode`` (``two_phase`` / ``edge_flow_through``),
    ``chip_enable``, ``selective_precharge``, bitline ``keeper``, and
    ``replica_share`` without building GDS.
    """
    target_corner = normalize_corner(corner)
    model = model or LogicalEffortModel()
    columns = column_um or {}
    c_fin, tau, c_wire = model.c_fin_fF, model.tau_ps, model.wire_cap_fF_per_um
    is_ft = spec.read_mode == "edge_flow_through"
    use_reg = (
        False
        if is_ft
        else (
            spec.registered_output
            if registered_output is None
            else bool(registered_output)
        )
    )
    k_fins = spec.keeper_fins if keeper_fins is None else int(keeper_fins)
    k_stack = spec.keeper_stack if keeper_stack is None else int(keeper_stack)
    share = (
        replica.share
        if replica is not None
        else (1 if replica_share is None else int(replica_share))
    )
    if share < 1:
        raise ValueError(f"replica_share must be a positive integer, got {share!r}")
    sz = None
    if spec.auto_size:
        from .sizing import size_brom

        sz = size_brom(spec, replica_share=share)
    guard_pairs = (
        replica.guard_pairs
        if replica is not None
        else (sz.guard_pairs if sz is not None else 4)
    )
    extra_blocks = replica.extra_blocks if replica is not None else 1

    fins = spec.fins
    pvt = spec.effective_periph_vt
    array_drive = _VT_DRIVE_SCALE.get(spec.vt, 1.0)
    periph_drive = _VT_DRIVE_SCALE.get(pvt, 1.0)
    array_leak_scale = _VT_LEAK_SCALE.get(spec.vt, 1.0)
    periph_leak_scale = _VT_LEAK_SCALE.get(pvt, 1.0)
    plan = default_selector_plan(fins, spec.vt)
    bl_blocks = spec.replica_blocks
    bank_w_um, bank_h_um, bl_um, half_um, _ = _estimated_geometry_um(
        spec,
        self_timed=self_timed,
        registered_output=use_reg,
        replica_share=share,
        extra_blocks=extra_blocks,
    )
    across_um = bank_w_um + bank_h_um
    pin_ext_um = bank_h_um + (bl_um if spec.banks == 2 else 0.0)
    q_um = max(
        (um for pin, um in columns.items() if pin.startswith("Q[")),
        default=pin_ext_um,
    )
    clk_um = columns.get("CLK", pin_ext_um)
    resetn_um = columns.get("RESETN", pin_ext_um)
    ce_um = columns.get("CE", pin_ext_um)
    addr_um = max(
        (columns.get(f"A[{i}]", pin_ext_um) for i in range(spec.address_bits)),
        default=pin_ext_um,
    )

    def stage(
        load_ff: float,
        drive_fins: float = float(fins),
        *,
        g: float = 1.0,
        p: float = 1.0,
        drive: float = periph_drive,
    ) -> float:
        effort = g * load_ff / (2.0 * max(drive_fins, 1.0) * drive * c_fin)
        return tau * (effort + p * model.p_inv / drive)

    def gate_cap(n_fins: float) -> float:
        return n_fins * c_fin

    def diff_cap(n_fins: float) -> float:
        return DIFFUSION_RATIO * n_fins * c_fin

    def and2_stage(load_ff: float, drive_fins: float = float(fins)) -> float:
        """Circuit.and2 = NAND2 driving an INV of `drive_fins`."""
        mid_ff = gate_cap(2.0 * drive_fins) + diff_cap(3.0 * drive_fins)
        return stage(mid_ff, drive_fins, g=4.0 / 3.0, p=1.5) + stage(load_ff, drive_fins)

    def or2_stage(load_ff: float, drive_fins: float = float(fins)) -> float:
        """Circuit.or2 = NOR2 driving an INV of `drive_fins`."""
        mid_ff = gate_cap(2.0 * drive_fins) + diff_cap(3.0 * drive_fins)
        return stage(mid_ff, drive_fins, g=5.0 / 3.0, p=1.5) + stage(load_ff, drive_fins)

    # ── Bitline, candidate rail, readout, mux, and replica paths ─────────────
    # Each block on a bitline contributes 1 live selector + 1 iso NMOS drain.
    prech_fins = sz.prech_fins if sz is not None else fins
    sense_p_fins = sz.sense_p_fins if sz is not None else fins
    sense_n_fins = sz.sense_n_fins if sz is not None else fins
    # Hi-skewed sense INV/NAND2 raises V_M (~0.62 VDD vs 0.48 VDD), reducing
    # required bitline voltage swing during evaluation.
    sense_trip_scale = (
        max(0.68, 1.0 - 0.10 * math.log2(max(1.0, sense_p_fins / max(sense_n_fins, 1))))
        if sz is not None
        else 1.0
    )
    keeper_bl_diff = diff_cap(k_fins) if k_fins else 0.0
    bl_cap_ff = (
        diff_cap(2 * bl_blocks * fins + prech_fins)
        + keeper_bl_diff
        + gate_cap(sense_p_fins + sense_n_fins)
        + bl_um * c_wire
    )
    bl_rc_ps = FITTED_OHM_PER_UM["M3"] * bl_um * bl_cap_ff / 2000.0
    keeper_penalty = (
        1.0 / max(0.35, 1.0 - 0.35 * (k_fins / (fins * max(k_stack, 1))))
        if k_fins
        else 1.0
    )
    bl_discharge = (
        (tau * bl_cap_ff / (2.0 * fins * array_drive * c_fin) + bl_rc_ps)
        * keeper_penalty
        * sense_trip_scale
    )
    bl_precharge = tau * bl_cap_ff / (2.0 * prech_fins * periph_drive * c_fin) + bl_rc_ps

    # Candidate rail (dual-NOR2 CGEN driving half_columns selector gates + M2/M4 wire).
    cgen_p_fins = sz.cgen_p_fins if sz is not None else fins
    cgen_n_fins = sz.cgen_n_fins if sz is not None else fins
    cand_cap_ff = (
        gate_cap(spec.half_columns * fins)
        + diff_cap(cgen_p_fins + cgen_n_fins)
        + half_um * c_wire
    )
    cand_rc_ps = FITTED_OHM_PER_UM["M2"] * half_um * cand_cap_ff / 2000.0
    cgen_stage = stage(cand_cap_ff, cgen_p_fins, g=1.35, p=1.5) + cand_rc_ps

    # Spine SEL<b> route from decoder to furthest block CGEN.
    spine_drive = (
        sz.spine_n_fins * sz.spine_fingers
        if sz is not None
        else fins * (2 if spec.left_columns > 0 else 1)
    )
    evh_drive = sz.evh_driver_fins if sz is not None else fins
    sel_cap_ff = (
        gate_cap(16 * (cgen_p_fins + cgen_n_fins))
        + diff_cap(spine_drive)
        + bl_um * c_wire
    )
    sel_rc_ps = FITTED_OHM_PER_UM["M5"] * bl_um * sel_cap_ff / 2000.0
    sel_stage = (
        and2_stage(sel_cap_ff, max(fins, min(evh_drive, spine_drive))) + sel_rc_ps
    )

    # Readout sense (single-bank INV vs dual-bank NAND2) + column mux.
    dout_load_ff = gate_cap(2 * fins * (2 if spec.ways > 1 else 1)) + diff_cap(
        sense_p_fins + sense_n_fins + (k_fins * k_stack if k_fins else 0)
    )
    readout_stage = stage(
        dout_load_ff,
        sense_p_fins,
        g=(4.0 / 3.0 if spec.banks == 2 else 1.0),
        p=(1.5 if spec.banks == 2 else 1.0),
    )
    mux_cell_load = gate_cap(4 * fins) + diff_cap(4 * fins)
    if spec.ways == 1:
        mux_delay = 0.0
    elif spec.ways == 2:
        # add_mux2: AOI22 + INV
        mux_delay = stage(mux_cell_load, fins, g=2.0, p=2.0) + stage(
            gate_cap(2 * fins) + diff_cap(2 * fins), fins
        )
    elif spec.ways == 4:
        # mux4: AOI22 + NAND2
        mux_delay = stage(mux_cell_load, fins, g=2.0, p=2.0) + stage(
            gate_cap(2 * fins) + diff_cap(2 * fins), fins, g=4.0 / 3.0, p=1.5
        )
    else:
        # add_mux8: mux4 (AOI22 + NAND2) + mux2 (AOI22 + INV)
        mux_delay = (
            2.0 * stage(mux_cell_load, fins, g=2.0, p=2.0)
            + stage(mux_cell_load, fins, g=4.0 / 3.0, p=1.5)
            + stage(gate_cap(2 * fins) + diff_cap(2 * fins), fins)
        )

    # Controller forward path: CLK -> CLKB -> request -> PRECHN / EVAL / SAMPLE.
    inv_unit = gate_cap(2 * fins) + diff_cap(2 * fins)
    nand_unit = gate_cap(4 * fins) + diff_cap(4 * fins)
    clkb_stage = stage(inv_unit, fins)
    request_stage = (
        stage(gate_cap(6 * fins) + diff_cap(2 * fins), fins, g=5.0 / 3.0, p=1.5)
        if spec.chip_enable and not is_ft
        else and2_stage(gate_cap(6 * fins) + diff_cap(2 * fins), fins)
    )
    ft_launch_raw = (
        clkb_stage + 3.0 * stage(nand_unit, fins, g=5.0 / 3.0, p=1.5)
        if is_ft
        else 0.0
    )
    prechn_drv_f = sz.prechn_driver_fins if sz is not None else fins
    eval_drv_f = sz.eval_driver_fins if sz is not None else fins
    sample_drv_f = sz.sample_driver_fins if sz is not None else fins
    if spec.selective_precharge:
        prechn_load_ff = (
            gate_cap(spec.address_bits * 2 * fins + 6 * fins)
            + diff_cap(2 * fins)
            + bank_w_um * c_wire
        )
        prech_sel_load_ff = (
            gate_cap(spec.ways * 2 * fins + 2 * fins)
            + diff_cap(2 * fins)
            + 0.5 * bank_w_um * c_wire
        )
        prech_w_load_ff = (
            gate_cap(spec.bits * prech_fins * spec.banks)
            + diff_cap(2 * prechn_drv_f)
            + bank_w_um * c_wire
        )
        sp_prech_raw = (
            stage(prech_sel_load_ff, min(4, prechn_drv_f) if sz is not None else fins)
            + stage(prech_w_load_ff, prechn_drv_f, g=4.0 / 3.0, p=1.5)
            + bl_precharge
            + 4.0 * stage(inv_unit, fins, drive=_VT_DRIVE_SCALE["rvt"])
        )
    else:
        prechn_load_ff = (
            gate_cap(
                spec.columns * prech_fins * spec.banks
                + spec.address_bits * 2 * fins
                + 6 * fins
            )
            + diff_cap(2 * prechn_drv_f)
            + across_um * c_wire
        )
        prech_sel_load_ff = 0.0
        prech_w_load_ff = 0.0
        sp_prech_raw = 0.0
    prechn_stage = or2_stage(
        prechn_load_ff,
        (min(4, prechn_drv_f) if spec.selective_precharge else prechn_drv_f)
        if sz is not None
        else fins,
    )
    prechn_far_delay = (
        4.0 * stage(inv_unit + (bank_w_um / 4.0) * c_wire, fins) if self_timed else 0.0
    )
    eval_load_ff = (
        gate_cap(2 * fins * (spec.blocks + 4)) + diff_cap(2 * eval_drv_f) + across_um * c_wire
    )
    eval_stage = and2_stage(eval_load_ff, eval_drv_f)
    bank_eval_stage = (
        and2_stage(gate_cap(4 * fins) + diff_cap(2 * eval_drv_f), eval_drv_f)
        if spec.banks == 2
        else 0.0
    )

    # Replica / SAMPLE distribution.
    n_receivers = math.ceil(spec.bits / share) + 1 if self_timed else spec.bits
    sample_trunk_ff = (
        gate_cap(2 * fins * n_receivers) + diff_cap(2 * sample_drv_f) + across_um * c_wire
    )
    sample_trunk_stage = and2_stage(sample_trunk_ff, sample_drv_f)
    sample_rx_load_ff = (
        gate_cap(share * 4 * fins) + diff_cap(2 * fins) + share * 0.4 * c_wire
    )
    sample_rx_stage = (
        2.0 * stage(sample_rx_load_ff, fins) if self_timed else stage(inv_unit, fins)
    )
    latch_stage = (
        stage(gate_cap(2 * fins) + diff_cap(4 * fins), fins, g=1.5, p=1.5)
        + stage(gate_cap(2 * fins) + diff_cap(2 * fins), fins)
    )
    if self_timed:
        rep_bl_um = array_height(plan, bl_blocks + extra_blocks) / 1000.0
        rep_bl_cap_ff = (
            diff_cap(2 * (bl_blocks + extra_blocks) * fins + prech_fins)
            + keeper_bl_diff
            + gate_cap(sense_p_fins + sense_n_fins)
            + rep_bl_um * c_wire
        )
        rep_bl_rc_ps = FITTED_OHM_PER_UM["M3"] * rep_bl_um * rep_bl_cap_ff / 2000.0
        rep_discharge = (
            (tau * rep_bl_cap_ff / (2.0 * fins * array_drive * c_fin) + rep_bl_rc_ps)
            * keeper_penalty
            * sense_trip_scale
        )
        guard_delay = (2 * guard_pairs) * stage(inv_unit, fins)
        read_ready_delay = (
            max(bl_discharge, rep_discharge)
            + readout_stage
            + mux_delay
            + guard_delay
            + and2_stage(nand_unit, fins)
        )
        ack_levels = max(1, math.ceil(math.log2(max(n_receivers, 2))))
        sample_closed_delay = (
            sample_rx_stage
            + ack_levels * and2_stage(nand_unit, fins)
            + 4.0 * stage(inv_unit, fins)
        )
        cand_busy_delay = guard_delay + (4 + (1 if spec.banks == 2 else 0)) * or2_stage(
            inv_unit, fins
        )
    else:
        read_ready_delay = bl_discharge + readout_stage + mux_delay
        sample_closed_delay = sample_rx_stage
        cand_busy_delay = 0.0

    # ── Output path (CLK -> Q) ───────────────────────────────────────────────
    q_drv_fins = (
        sz.q_driver_fins
        if sz is not None
        else (2 * fins if use_reg else fins)
    )
    q_int_ff = diff_cap(2 * q_drv_fins) + q_um * c_wire
    q_load_ff = q_int_ff + OUTPUT_LOAD_FF
    if use_reg:
        reg_fins = sz.reg_tile_fins if sz is not None else 2 * fins
        reg_l_fins = sz.reg_latch_fins if sz is not None else reg_fins
        n_reg_tiles = sz.reg_tiles if sz is not None else 1
        tile_bits = (
            min(spec.bits, sz.reg_group_bits)
            if (sz is not None and sz.reg_group_bits > 0)
            else spec.bits
        )
        tile_span_um = bank_w_um / max(n_reg_tiles, 1)
        # Both-rail closure interlock: CLK↑ -> (REQ↓ -> REG_CLK↑ if CE) ->
        # (REG_CLK_TREE if tiled) -> REG_CLKB -> REG_M -> REG_MB / REG_M_OFF ->
        # REG_M_CLOSED -> REG_S -> REG_SB -> slave TG -> INV -> Q driver -> Q.
        reg_tg_cap_ff = (
            gate_cap(2 * tile_bits * reg_l_fins + 4 * reg_fins)
            + diff_cap(2 * reg_fins)
            + tile_span_um * c_wire
        )
        reg_rc_ps = FITTED_OHM_PER_UM["M4"] * tile_span_um * reg_tg_cap_ff / 2000.0
        reg_gate_overhead = (
            stage(inv_unit, fins, g=5.0 / 3.0, p=1.5)
            + stage(
                gate_cap(4 * reg_fins) + diff_cap(2 * reg_fins),
                min(4, reg_fins) if sz is not None else fins,
            )
            if spec.chip_enable
            else 0.0
        )
        reg_tree_overhead = 0.0
        if n_reg_tiles >= 2 and sz is not None:
            tree_cap_ff = (
                gate_cap(6 * reg_fins * n_reg_tiles)
                + diff_cap(2 * sz.reg_clk_buf_fins)
                + bank_w_um * c_wire
            )
            tree_rc_ps = FITTED_OHM_PER_UM["M6"] * bank_w_um * tree_cap_ff / 2000.0
            reg_tree_overhead = (
                stage(gate_cap(2 * sz.reg_clk_buf_fins), 4)
                + stage(tree_cap_ff, sz.reg_clk_buf_fins)
                + tree_rc_ps
            )
        reg_clkb = stage(gate_cap(4 * reg_fins) + diff_cap(2 * reg_fins), reg_fins)
        reg_m = and2_stage(reg_tg_cap_ff, reg_fins) + reg_rc_ps
        reg_m_off = stage(gate_cap(2 * reg_fins) + diff_cap(2 * reg_fins), reg_fins)
        reg_m_closed = and2_stage(
            gate_cap(2 * reg_fins) + diff_cap(2 * reg_fins), reg_fins
        )
        reg_s = and2_stage(reg_tg_cap_ff, reg_fins) + reg_rc_ps
        reg_sb = stage(reg_tg_cap_ff, reg_fins) + reg_rc_ps
        slave_tg = stage(
            gate_cap(2 * (sz.q_driver_pre_fins if sz is not None else reg_l_fins))
            + diff_cap(4 * reg_l_fins),
            reg_l_fins,
            g=1.5,
            p=1.5,
        )
        slave_mid = stage(
            gate_cap(2 * (q_drv_fins + reg_l_fins))
            + diff_cap(2 * (sz.q_driver_pre_fins if sz is not None else reg_l_fins)),
            sz.q_driver_pre_fins if sz is not None else reg_l_fins,
        )
        q_out_stage = (
            stage(q_load_ff, q_drv_fins) + FITTED_OHM_PER_UM["M5"] * q_um * q_load_ff / 2000.0
        )
        clk_q_raw = (
            reg_gate_overhead
            + reg_tree_overhead
            + reg_clkb
            + reg_m
            + max(reg_m_off, stage(reg_tg_cap_ff, reg_fins) * 0.5)
            + reg_m_closed
            + reg_s
            + 0.5 * reg_sb
            + slave_tg
            + slave_mid
            + q_out_stage
        )
        slew_raw = 2.0 * q_out_stage
    else:
        q_out_stage = (
            stage(q_load_ff, q_drv_fins) + FITTED_OHM_PER_UM["M5"] * q_um * q_load_ff / 2000.0
        )
        launch_raw = ft_launch_raw if is_ft else (clkb_stage + request_stage)
        clk_q_raw = (
            launch_raw
            + (prechn_stage if is_ft else 0.0)
            + prechn_far_delay
            + sp_prech_raw
            + eval_stage
            + bank_eval_stage
            + sel_stage
            + cgen_stage
            + read_ready_delay
            + sample_trunk_stage
            + sample_rx_stage
            + latch_stage
            + q_out_stage
        )
        slew_raw = 2.0 * q_out_stage

    # ── Address setup / hold relative to CLK falling (or rising in FT) ───────
    addr_open_load_ff = (
        gate_cap(spec.address_bits * 2 * fins) + diff_cap(2 * fins) + bank_w_um * c_wire
    )
    launch_for_ctrl = ft_launch_raw if is_ft else (clkb_stage + request_stage)
    hold_raw = (
        launch_for_ctrl
        + or2_stage(inv_unit, fins)
        + prechn_stage
        + stage(addr_open_load_ff, fins)
    )
    # Setup: A[i] -> address latch -> prefix decode / G-gen before EVAL reaches SEL.
    row_addr_bits = max(1, spec.address_bits - (spec.column_bits + 2))
    decode_levels = max(2, row_addr_bits + 1)
    addr_path_raw = (
        latch_stage
        + decode_levels
        * and2_stage(gate_cap(4 * fins) + diff_cap(4 * fins) + 2.0 * c_wire, fins)
    )
    eval_start_raw = (
        launch_for_ctrl
        + prechn_stage
        + prechn_far_delay
        + sp_prech_raw
        + eval_stage
    )
    setup_raw = addr_path_raw - eval_start_raw

    # ── Minimum CLK low (read) and CLK high (precharge/recovery) widths ──────
    read_raw = (
        launch_for_ctrl
        + prechn_stage
        + prechn_far_delay
        + sp_prech_raw
        + eval_stage
        + bank_eval_stage
        + sel_stage
        + cgen_stage
        + read_ready_delay
        + sample_trunk_stage
        + sample_rx_stage
        + latch_stage
        + (
            stage(
                gate_cap(2 * (sz.reg_latch_fins if sz is not None else 2 * fins))
                + diff_cap(4 * (sz.reg_latch_fins if sz is not None else 2 * fins)),
                sz.reg_latch_fins if sz is not None else 2 * fins,
                g=1.5,
                p=1.5,
            )
            if use_reg
            else 0.0
        )
    )
    precharge_raw = (
        (0.0 if is_ft else (clkb_stage + request_stage))
        + sample_trunk_stage
        + sample_closed_delay
        + eval_stage
        + cgen_stage
        + cand_busy_delay
        + prechn_stage
        + (0.0 if spec.selective_precharge else bl_precharge)
        + prechn_far_delay
    )
    if is_ft:
        ft_done_pairs = sz.done_pairs if sz is not None else 4
        done_delay_raw = and2_stage(inv_unit, fins) + (2 * ft_done_pairs) * stage(
            inv_unit, fins
        )
        min_low_raw = max(clkb_stage + 2.0 * stage(inv_unit, fins, g=5.0 / 3.0, p=1.5), 25.0)
        min_high_raw = max(
            ft_launch_raw + 2.0 * stage(inv_unit, fins, g=5.0 / 3.0, p=1.5), 25.0
        )
        min_period_raw = read_raw + done_delay_raw + precharge_raw
    else:
        min_low_raw = read_raw
        min_high_raw = precharge_raw
        min_period_raw = read_raw + precharge_raw

    # ── Input pin capacitances (fF) ──────────────────────────────────────────
    if use_reg and not spec.chip_enable:
        clk_gate_fins = 2 * fins + 6 * (2 * fins)
    elif spec.chip_enable:
        clk_gate_fins = 4 * fins
    else:
        clk_gate_fins = 2 * fins
    clk_cap = gate_cap(clk_gate_fins) + clk_um * c_wire
    resetn_cap = gate_cap(2 * fins) + resetn_um * c_wire
    address_cap = gate_cap(2 * fins) + addr_um * c_wire
    ce_cap: float | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None
    if spec.chip_enable:
        ce_cap = gate_cap(4 * fins) + ce_um * c_wire
        ce_setup = max(
            MARGIN
            * (stage(inv_unit, fins) + 2.0 * stage(nand_unit, fins, g=5.0 / 3.0, p=1.5)),
            MIN_CONSTRAINT_PS,
        )
        ce_hold = max(
            MARGIN * (clkb_stage + stage(inv_unit, fins, g=5.0 / 3.0, p=1.5)),
            MIN_CONSTRAINT_PS,
        )

    # ── Dynamic read energy (pJ) & idle static leakage (uW) at TT ────────────
    vdd_tt = _CORNER_PVT["typical"][0]
    vdd2 = vdd_tt * vdd_tt
    # Without selective_precharge all `ways` bitlines precharge; with it only 1 way does.
    active_ways = 1 if spec.selective_precharge else spec.ways
    mux_int_ff = {1: 0.0, 2: 2.0, 4: 4.0, 8: 10.0}[spec.ways] * (
        gate_cap(2 * fins) + diff_cap(2 * fins)
    )
    latch_int_ff = 4.0 * (gate_cap(2 * fins) + diff_cap(2 * fins))
    reg_bit_ff = (
        8.0 * (gate_cap(2 * (2 * fins)) + diff_cap(2 * (2 * fins))) if use_reg else 0.0
    )
    per_bit_cap_ff = (
        active_ways * (dout_load_ff + (gate_cap(2 * fins) if spec.banks == 2 else 0.0))
        + mux_int_ff
        + latch_int_ff
        + reg_bit_ff
    )
    per_bit_energy_fj = (
        0.5 * active_ways * bl_cap_ff * vdd2
        + 0.5 * per_bit_cap_ff * vdd2
        + 0.25 * q_load_ff * vdd2
    )
    # Shared switching per read: active block candidates, decoder, controller, replica, reg clk.
    active_cand_cap_ff = (
        gate_cap(spec.columns * fins)
        + 15.0 * (diff_cap(2 * fins) + (spec.columns * plan.width / 1000.0) * c_wire)
    )
    decoder_ctrl_cap_ff = (
        sel_cap_ff
        + prechn_load_ff
        + prech_sel_load_ff
        + prech_w_load_ff
        + eval_load_ff
        + sample_trunk_ff
        + 0.5 * spec.address_bits * (address_cap + latch_int_ff)
        + 16.0 * inv_unit
        + clk_cap
    )
    replica_cap_ff = (
        (
            bl_cap_ff
            + gate_cap(spec.half_columns * fins)
            + (2 * guard_pairs + 8) * inv_unit
            + n_receivers * sample_rx_load_ff
        )
        if self_timed
        else 0.0
    )
    reg_clk_cap_ff = (
        4.0 * (gate_cap(2 * spec.bits * (2 * fins)) + bank_w_um * c_wire)
        if use_reg
        else 0.0
    )
    shared_energy_fj = (
        1.2
        * (active_cand_cap_ff + decoder_ctrl_cap_ff + replica_cap_ff + reg_clk_cap_ff)
        * vdd2
    )
    read_energy_pj = (shared_energy_fj + spec.bits * per_bit_energy_fj) / 1000.0
    bit_energy_fj = read_energy_pj * 1000.0 / spec.bits
    q_toggle_energy_fj = 0.5 * (latch_int_ff * 0.5 + q_int_ff) * vdd2
    clk_energy_pj = max(
        0.0,
        read_energy_pj
        - spec.bits * (0.25 * OUTPUT_LOAD_FF * vdd2 + 0.5 * q_toggle_energy_fj) / 1000.0,
    )

    # Idle static leakage at TT (uW): array selector/iso NMOS + periphery devices.
    # Selective precharge leaves unselected bitlines discharged at 0V in standby,
    # scaling array off-leakage by ~1/ways.
    array_fins = 2 * spec.blocks * spec.columns * fins
    array_leak_factor = (1.0 / spec.ways) if spec.selective_precharge else 1.0
    cgen_fins = spec.blocks * (2 if spec.left_columns > 0 else 1) * 60 * fins
    mux_devs = {1: 0, 2: 10, 4: 20, 8: 50}[spec.ways]
    readout_fins = (4 if spec.banks == 2 else 3) * fins + (
        k_stack * k_fins * spec.banks if k_fins else 0
    )
    sp_rvt_tail_fins = (8 * fins) if spec.selective_precharge else 0
    extra_ctrl_fins = (
        (24 if spec.chip_enable else 0)
        + (40 if is_ft else 0)
        + ((56 + 4 * spec.ways) if spec.selective_precharge else 0)
    ) * fins
    periph_fins = (
        cgen_fins
        + spec.columns * readout_fins
        + spec.bits * (mux_devs + 8) * fins
        + spec.address_bits * 12 * fins
        + (spec.blocks * 12 + 80) * fins
        + extra_ctrl_fins
        + (
            (
                2 * (bl_blocks + extra_blocks)
                + max(spec.half_columns - 1, 0)
                + 8 * guard_pairs
                + n_receivers * 12
                + 140
            )
            * fins
            if self_timed
            else 0
        )
        + ((spec.bits * 16 + 32) * (2 * fins) if use_reg else 0)
    )
    leakage_uw = (
        array_fins * _ARRAY_LEAK_UW_PER_FIN * array_leak_scale * array_leak_factor
        + periph_fins * _PERIPH_LEAK_UW_PER_FIN * periph_leak_scale
        + sp_rvt_tail_fins * _PERIPH_LEAK_UW_PER_FIN * _VT_LEAK_SCALE["rvt"]
    )

    tt = BromTimingEstimate(
        clk_q=MARGIN * clk_q_raw,
        slew=MARGIN * slew_raw,
        setup=max(MARGIN * setup_raw, MIN_CONSTRAINT_PS),
        hold=max(MARGIN * hold_raw, MIN_CONSTRAINT_PS),
        min_low=MARGIN * min_low_raw,
        min_high=MARGIN * min_high_raw,
        min_period=MARGIN * min_period_raw,
        clk_cap=clk_cap,
        resetn_cap=resetn_cap,
        address_cap=address_cap,
        read_energy_pj=read_energy_pj,
        bit_energy_fj=bit_energy_fj,
        clk_energy_pj=clk_energy_pj,
        q_toggle_energy_fj=q_toggle_energy_fj,
        leakage_uw=leakage_uw,
        power_source="estimated",
        corner="typical",
        ce_cap=ce_cap,
        ce_setup=ce_setup,
        ce_hold=ce_hold,
    )
    return tt.at(target_corner)


def _bus_type(name: str, width: int) -> str:
    return (
        f"  type ({name}) {{\n    base_type : array;\n    data_type : bit;\n"
        f"    bit_width : {width};\n    bit_from : {width - 1};\n"
        "    bit_to : 0;\n    downto : true;\n  }\n"
    )


def _scalar(kind: str, value: float) -> str:
    return f'          {kind} (scalar) {{ values ("{value:.2f}"); }}\n'


def _power_scalar(kind: str, value: float, indent: str = "          ") -> str:
    return f'{indent}{kind} (scalar) {{ values ("{value:.4f}"); }}\n'


def _table_1d(kind: str, template: str, values: Iterable[float]) -> str:
    row = ", ".join(f"{value:.2f}" for value in values)
    return f'          {kind} ({template}) {{ values ("{row}"); }}\n'


def _power_table_1d(kind: str, template: str, values: Iterable[float]) -> str:
    row = ", ".join(f"{value:.4f}" for value in values)
    return f'          {kind} ({template}) {{ values ("{row}"); }}\n'


def _table_2d(
    kind: str,
    template: str,
    slews: Sequence[float],
    loads: Sequence[float],
    grid: Sequence[Sequence[float]],
) -> str:
    slew_idx = ", ".join(f"{s:g}" for s in slews)
    load_idx = ", ".join(f"{c:g}" for c in loads)
    rows = [
        f'            "{", ".join(f"{v:.2f}" for v in row)}"' for row in grid
    ]
    return (
        f"          {kind} ({template}) {{\n"
        f'            index_1 ("{slew_idx}");\n'
        f'            index_2 ("{load_idx}");\n'
        "            values ( \\\n"
        + ", \\\n".join(rows)
        + "\n            );\n"
        "          }\n"
    )


def _guarded(value: float) -> float:
    return max(value + abs(value) * (MEASURED_MARGIN - 1.0), MIN_CONSTRAINT_PS)


def _constraint(kind: str, value: float, indent: str = "        ") -> str:
    return (
        f'{indent}timing() {{\n{indent}  related_pin : "CLK";\n'
        f"{indent}  timing_type : {kind};\n"
        f'{indent}  rise_constraint (scalar) {{ values ("{value:.2f}"); }}\n'
        f'{indent}  fall_constraint (scalar) {{ values ("{value:.2f}"); }}\n'
        f"{indent}}}\n"
    )


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _derive_transition_grid(
    clk_to_q: Any, slews: Sequence[float], loads: Sequence[float], direction: str
) -> list[list[float]]:
    """Conservative output slew (ps) when measured rise/fall transitions are absent."""
    grid: list[list[float]] = []
    for s in slews:
        base = float(clk_to_q.value(s, loads[0], direction))
        row: list[float] = []
        for c in loads:
            val = float(clk_to_q.value(s, c, direction))
            row.append(max(4.0, 0.35 * s + 1.5 * max(0.0, val - base) + 0.15 * base))
        grid.append(row)
    return grid


def brom_macro_liberty(
    spec: BromSpec,
    corner: str = "typical",
    timing: Any | None = None,
    *,
    name: str | None = None,
    area_um2: float | None = None,
    estimate: BromTimingEstimate | None = None,
    self_timed: bool = True,
    replica: ReplicaSpec | None = None,
    replica_share: int = 1,
    addr_bits: int | None = None,
) -> str:
    """OpenSTA-clean Liberty for one B-ROM corner (``tt``/``ff``/``ss``).

    Matches ``devices.rom_views.rom_macro_liberty``: ASAP7 50/50% input/output
    thresholds (20/80% slew), ``bus(A)`` and ``bus(Q)``, ``rise_transition`` /
    ``fall_transition`` on ``Q``, ``min_pulse_width_low`` / ``min_pulse_width_high``
    and ``min_period`` on ``CLK``, ``setup_{falling,rising}`` / ``hold_{falling,rising}``
    on ``A`` and optional ``CE``, ``internal_power()`` on ``CLK`` & ``Q``,
    ``cell_leakage_power``, and ``dont_touch`` / ``dont_use`` / ``interface_timing``.
    """
    is_ft = spec.read_mode == "edge_flow_through"
    if not (spec.registered_output or is_ft):
        raise ValueError(
            "the Liberty's Q arc launches at CLK rising: needs registered_output=True "
            "or read_mode='edge_flow_through'"
        )
    canon = normalize_corner(corner)
    suffix, _ = CORNERS[canon]
    vdd_v, temp_c, _, _ = _CORNER_PVT[canon]
    measured = timing
    if isinstance(timing, BromTimingEstimate):
        estimate = timing
        measured = None
    t = (
        estimate.at(canon)
        if estimate is not None
        else estimate_timing(
            spec,
            canon,
            self_timed=self_timed,
            replica=replica,
            replica_share=replica_share,
        )
    )
    cell_name = name or _default_macro_name(
        spec, self_timed=self_timed, replica=replica, replica_share=replica_share
    )
    if area_um2 is None:
        _, _, _, _, area_um2 = _estimated_geometry_um(
            spec,
            self_timed=self_timed,
            registered_output=spec.registered_output and not is_ft,
            replica_share=replica.share if replica is not None else replica_share,
            extra_blocks=replica.extra_blocks if replica is not None else 1,
        )
    ab = spec.address_bits if addr_bits is None else int(addr_bits)
    bits = spec.bits
    clk_cap, resetn_cap, addr_cap = t.clk_cap, t.resetn_cap, t.address_cap
    cell_leakage_line = ""
    clk_power_block = ""
    q_power_block = ""
    templates = ""
    rise_frac = (
        0.9
        if is_ft
        else (0.1 if spec.selective_precharge else 0.5)
    )

    if measured is None:
        setup, hold = t.setup, t.hold
        min_low, min_high, min_period = t.min_low, t.min_high, t.min_period
        q_arcs = (
            _scalar("cell_rise", t.clk_q)
            + _scalar("cell_fall", t.clk_q)
            + _scalar("rise_transition", t.slew)
            + _scalar("fall_transition", t.slew)
        )
        if t.leakage_uw > 0:
            cell_leakage_line = f"    cell_leakage_power : {t.leakage_uw * 1000.0:.3f};\n"
        if t.clk_energy_pj > 0:
            clk_fj = t.clk_energy_pj * 1000.0
            clk_power_block = (
                "      internal_power() {\n"
                + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
                + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
                + "      }\n"
            )
        if t.q_toggle_energy_fj > 0:
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_scalar("rise_power", t.q_toggle_energy_fj)
                + _power_scalar("fall_power", t.q_toggle_energy_fj)
                + "        }\n"
            )
        status = (
            "ESTIMATED, NOT CHARACTERIZED\n"
            " * (chipforge_asap7.brom.views).  Power/energy are analytical estimates."
        )
    elif _field(measured, "clk_to_q") is not None:
        # 2-D slew x load characterization from brom.liberty / liberty_characterization.
        from .liberty import INDEX_LOADS_FF, INDEX_SLEWS_PS

        c2q = _field(measured, "clk_to_q")
        q_tr = _field(measured, "q_transition")
        setup_val = _field(measured, "setup_ps")
        hold_val = _field(measured, "hold_ps")
        mpw_lo = _field(measured, "mpw_low_ps")
        mpw_hi = _field(measured, "mpw_high_ps")
        setup = _guarded(float(setup_val)) if setup_val is not None else t.setup
        hold = _guarded(float(hold_val)) if hold_val is not None else t.hold
        min_low = MEASURED_MARGIN * float(mpw_lo) if mpw_lo is not None else t.min_low
        min_high = MEASURED_MARGIN * float(mpw_hi) if mpw_hi is not None else t.min_high
        mp = _field(measured, "min_period_ps")
        min_period = (
            MEASURED_MARGIN * float(mp) if mp is not None else min_low + min_high
        )
        slew_idx = ", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)
        load_idx = ", ".join(f"{c:g}" for c in INDEX_LOADS_FF)
        templates = (
            "  lu_table_template (brom_clkq_3x3) {\n"
            "    variable_1 : input_net_transition;\n"
            "    variable_2 : total_output_net_capacitance;\n"
            f'    index_1 ("{slew_idx}");\n'
            f'    index_2 ("{load_idx}");\n'
            "  }\n"
        )
        rise_grid = [
            [MEASURED_MARGIN * float(c2q.value(s, c, "rise")) for c in INDEX_LOADS_FF]
            for s in INDEX_SLEWS_PS
        ]
        fall_grid = [
            [MEASURED_MARGIN * float(c2q.value(s, c, "fall")) for c in INDEX_LOADS_FF]
            for s in INDEX_SLEWS_PS
        ]
        if q_tr is not None:
            rt_grid = [
                [MEASURED_MARGIN * float(q_tr.value(s, c, "rise")) for c in INDEX_LOADS_FF]
                for s in INDEX_SLEWS_PS
            ]
            ft_grid = [
                [MEASURED_MARGIN * float(q_tr.value(s, c, "fall")) for c in INDEX_LOADS_FF]
                for s in INDEX_SLEWS_PS
            ]
        else:
            rt_grid = [
                [MEASURED_MARGIN * v for v in row]
                for row in _derive_transition_grid(c2q, INDEX_SLEWS_PS, INDEX_LOADS_FF, "rise")
            ]
            ft_grid = [
                [MEASURED_MARGIN * v for v in row]
                for row in _derive_transition_grid(c2q, INDEX_SLEWS_PS, INDEX_LOADS_FF, "fall")
            ]
        q_arcs = (
            _table_2d("cell_rise", "brom_clkq_3x3", INDEX_SLEWS_PS, INDEX_LOADS_FF, rise_grid)
            + _table_2d("cell_fall", "brom_clkq_3x3", INDEX_SLEWS_PS, INDEX_LOADS_FF, fall_grid)
            + _table_2d("rise_transition", "brom_clkq_3x3", INDEX_SLEWS_PS, INDEX_LOADS_FF, rt_grid)
            + _table_2d("fall_transition", "brom_clkq_3x3", INDEX_SLEWS_PS, INDEX_LOADS_FF, ft_grid)
        )
        caps = _field(measured, "input_caps_ff") or {}
        if caps.get("CLK") is not None:
            clk_cap = float(caps["CLK"])
        if caps.get("RESETN") is not None:
            resetn_cap = float(caps["RESETN"])
        a_caps = [float(caps[f"A[{i}]"]) for i in range(ab) if caps.get(f"A[{i}]") is not None]
        if a_caps:
            addr_cap = max(a_caps)
        leak_nw = _field(measured, "leakage_nw")
        if leak_nw is not None:
            cell_leakage_line = f"    cell_leakage_power : {float(leak_nw):.3f};\n"
        elif t.leakage_uw > 0:
            cell_leakage_line = f"    cell_leakage_power : {t.leakage_uw * 1000.0:.3f};\n"
        clk_e = _field(measured, "clk_energy_pj")
        clk_fj = (float(clk_e) if clk_e is not None else t.clk_energy_pj) * 1000.0
        if clk_fj > 0:
            clk_power_block = (
                "      internal_power() {\n"
                + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
                + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
                + "      }\n"
            )
        q_e = _field(measured, "q_toggle_energy_fj")
        q_fj = float(q_e) if q_e is not None else t.q_toggle_energy_fj
        if q_fj > 0:
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_scalar("rise_power", q_fj)
                + _power_scalar("fall_power", q_fj)
                + "        }\n"
            )
        status = (
            f"SIMULATED, NOT SIGN-OFF: BSIM-CMG 107 SPICE characterization,\n"
            f" * margin {MEASURED_MARGIN:g}, ideal wires (not extracted)."
        )
    else:
        # 1-D load-indexed measured CornerTiming-style record (mirroring rom_views.py).
        setup = _guarded(float(_field(measured, "setup")))
        hold = _guarded(float(_field(measured, "hold")))
        min_low = MEASURED_MARGIN * float(_field(measured, "min_low"))
        min_high = MEASURED_MARGIN * float(_field(measured, "min_high"))
        mp = _field(measured, "min_period")
        min_period = (
            MEASURED_MARGIN * float(mp) if mp is not None else min_low + min_high
        )
        loads = tuple(_field(measured, "loads_ff", LIBERTY_LOADS_FF))
        load_index = ", ".join(f"{c:g}" for c in loads)
        scaled = lambda vals: [MEASURED_MARGIN * float(v) for v in vals]
        q_arcs = (
            _table_1d("cell_rise", "brom_q_load", scaled(_field(measured, "clk_q_rise")))
            + _table_1d("cell_fall", "brom_q_load", scaled(_field(measured, "clk_q_fall")))
            + _table_1d(
                "rise_transition", "brom_q_load", scaled(_field(measured, "q_rise_slew"))
            )
            + _table_1d(
                "fall_transition", "brom_q_load", scaled(_field(measured, "q_fall_slew"))
            )
        )
        templates = (
            "  lu_table_template (brom_q_load) {\n"
            "    variable_1 : total_output_net_capacitance;\n"
            f'    index_1 ("{load_index}");\n'
            "  }\n"
        )
        q_rise_e = _field(measured, "q_rise_energy_fj")
        q_fall_e = _field(measured, "q_fall_energy_fj")
        if q_rise_e is not None and q_fall_e is not None:
            templates += (
                "  power_lut_template (brom_q_power) {\n"
                "    variable_1 : total_output_net_capacitance;\n"
                f'    index_1 ("{load_index}");\n'
                "  }\n"
            )
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_table_1d("rise_power", "brom_q_power", q_rise_e)
                + _power_table_1d("fall_power", "brom_q_power", q_fall_e)
                + "        }\n"
            )
        elif t.q_toggle_energy_fj > 0:
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_scalar("rise_power", t.q_toggle_energy_fj)
                + _power_scalar("fall_power", t.q_toggle_energy_fj)
                + "        }\n"
            )
        leak_uw = _field(measured, "leakage_uw")
        if leak_uw is not None:
            cell_leakage_line = f"    cell_leakage_power : {float(leak_uw) * 1000.0:.3f};\n"
        elif t.leakage_uw > 0:
            cell_leakage_line = f"    cell_leakage_power : {t.leakage_uw * 1000.0:.3f};\n"
        clk_e = _field(measured, "clk_energy_pj")
        clk_fj = (float(clk_e) if clk_e is not None else t.clk_energy_pj) * 1000.0
        if clk_fj > 0:
            clk_power_block = (
                "      internal_power() {\n"
                + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
                + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
                + "      }\n"
            )
        status = (
            f"SIMULATED, NOT SIGN-OFF: ngspice BSIM-CMG 107 characterization,\n"
            f" * margin {MEASURED_MARGIN:g}, not foundry sign-off."
        )

    edge = "rising" if is_ft else "falling"
    ce_pin = ""
    if spec.chip_enable:
        fallback = (
            estimate_timing(
                spec,
                canon,
                self_timed=self_timed,
                replica=replica,
                replica_share=replica_share,
            )
            if t.ce_cap is None or t.ce_setup is None or t.ce_hold is None
            else t
        )
        est_ce_cap = t.ce_cap if t.ce_cap is not None else fallback.ce_cap
        est_ce_setup = t.ce_setup if t.ce_setup is not None else fallback.ce_setup
        est_ce_hold = t.ce_hold if t.ce_hold is not None else fallback.ce_hold
        assert (
            est_ce_cap is not None
            and est_ce_setup is not None
            and est_ce_hold is not None
        )
        if measured is None:
            ce_cap_val, ce_setup_val, ce_hold_val = (
                est_ce_cap,
                est_ce_setup,
                est_ce_hold,
            )
        else:
            caps = _field(measured, "input_caps_ff") or {}
            m_cap = _field(measured, "ce_cap") or _field(measured, "ce_cap_ff") or caps.get("CE")
            m_setup = _field(measured, "ce_setup") or _field(measured, "ce_setup_ps")
            m_hold = _field(measured, "ce_hold") or _field(measured, "ce_hold_ps")
            ce_cap_val = float(m_cap) if m_cap is not None else est_ce_cap
            ce_setup_val = _guarded(float(m_setup)) if m_setup is not None else est_ce_setup
            ce_hold_val = _guarded(float(m_hold)) if m_hold is not None else est_ce_hold
        ce_pin = (
            "    pin(CE) {\n      direction : input;\n"
            f"      capacitance : {ce_cap_val:.3f};\n"
            + _constraint(f"setup_{edge}", ce_setup_val, indent="      ")
            + _constraint(f"hold_{edge}", ce_hold_val, indent="      ")
            + "    }\n"
        )
    extra_pins = ""
    if not self_timed:
        extra_pins = "".join(
            f"    pin({pin}) {{\n      direction : input;\n"
            f"      capacitance : {resetn_cap:.3f};\n    }}\n"
            for pin in ("PRECHN_FAR", "READ_READY", "SAMPLE_CLOSED", "CANDIDATE_BUSY")
        )
    a_pins = "".join(
        f"      pin(A[{i}]) {{\n        direction : input;\n"
        f"        capacitance : {addr_cap:.3f};\n"
        + _constraint(f"setup_{edge}", setup)
        + _constraint(f"hold_{edge}", hold)
        + "      }\n"
        for i in range(ab)
    )
    q_pins = "".join(
        f"      pin(Q[{b}]) {{\n        direction : output;\n"
        '        timing() {\n          related_pin : "CLK";\n'
        "          timing_type : rising_edge;\n"
        + q_arcs
        + "        }\n"
        + q_power_block
        + "      }\n"
        for b in range(bits)
    )
    vt_desc = (
        spec.vt
        if spec.periph_vt is None or spec.periph_vt == spec.vt
        else f"{spec.vt}/p{spec.periph_vt}"
    )
    return (
        f"/* {cell_name}: ASAP7 B-ROM ({spec.depth}x{bits} m{spec.ways} "
        f"b{spec.banks} f{spec.fins} {vt_desc}), {canon} corner. {status} */\n"
        f"library({cell_name}_{suffix}) {{\n"
        "  technology (cmos);\n  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  leakage_power_unit : "1nW";\n'
        "  capacitive_load_unit (1, ff);\n"
        f"  nom_process : 1;\n  nom_temperature : {temp_c:g};\n  nom_voltage : {vdd_v:g};\n"
        "  slew_upper_threshold_pct_fall : 80;\n"
        "  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n"
        "  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n  output_threshold_pct_rise : 50;\n"
        + templates
        + _bus_type(f"BROM_A_{ab}", ab)
        + _bus_type(f"BROM_Q_{bits}", bits)
        + f"  cell({cell_name}) {{\n    area : {area_um2:.4f};\n    dont_touch : true;\n"
        "    dont_use : true;\n    interface_timing : true;\n"
        + cell_leakage_line
        + "    pin(CLK) {\n      direction : input;\n      clock : true;\n"
        f"      capacitance : {clk_cap:.3f};\n"
        f"      min_pulse_width_low : {min_low:.2f};\n"
        f"      min_pulse_width_high : {min_high:.2f};\n"
        f"      min_period : {min_period:.2f};\n"
        + clk_power_block
        + "    }\n"
        "    pin(RESETN) {\n      direction : input;\n"
        f"      capacitance : {resetn_cap:.3f};\n    }}\n"
        + ce_pin
        + extra_pins
        + f"    bus(A) {{\n      bus_type : BROM_A_{ab};\n"
        f"      direction : input;\n{a_pins}    }}\n"
        f"    bus(Q) {{\n      bus_type : BROM_Q_{bits};\n"
        f"      direction : output;\n{q_pins}    }}\n"
        "  }\n}\n"
    )


def _pin_column_um(circuit: Any, top: Any, plan: dict[str, Any] | None) -> dict[str, float]:
    """M5 pin column lengths in um, derived from `top`'s drawn pin rectangles."""
    if plan is None:
        return {}
    labels = plan.get("ports") or {}
    if not labels:
        return {}
    drawn = _rects_by_layer(top, ("M5", "M4"))
    out: dict[str, float] = {}
    for pin in circuit.pins:
        if pin in ("VDD", "VSS") or pin not in labels:
            continue
        metal, px, py = labels[pin]
        shapes = [
            r for r in drawn.get(metal, ()) if r[0] <= px <= r[2] and r[1] <= py <= r[3]
        ]
        if shapes:
            out[pin] = max(r[3] - r[1] for r in shapes) / 1000.0
    return out


def brom_macro_views(
    circuit: Any,
    spec: BromSpec,
    words: Sequence[int],
    top: Any,
    *,
    plan: dict[str, Any] | None = None,
    timing: dict[str, Any] | None = None,
    corners: Sequence[str] = ("typical", "fast", "slow"),
    _lef_fn: Any | None = None,
) -> dict[str, str]:
    """The B-ROM macro's views by file name: ``macro.lef``, ``macro.v`` and,
    with ``registered_output`` or ``read_mode='edge_flow_through'``,
    ``macro_{tt,ff,ss}.lib`` for each corner."""
    if plan is None:
        from .dense_macro import dense_macro_layout

        _, plan = dense_macro_layout(circuit)
    lef_builder = _lef_fn or macro_lef
    views: dict[str, str] = {
        "macro.lef": lef_builder(circuit, top, plan=plan),
        "macro.v": macro_verilog(circuit, spec, words),
    }
    if circuit.output_register is not None or (
        spec.read_mode == "edge_flow_through" and "CLK" in circuit.pins
    ):
        (x0, y0), (x1, y1) = top.get_bounding_box()
        area = float(x1 - x0) * float(y1 - y0) / 1e6
        is_self_timed = circuit.replica is not None
        replica_share = 1
        if circuit.sample_distribution:
            replica_share = max(
                len(bank["latch_groups"])
                for bank in circuit.sample_distribution["banks"]
            )
        from .replica import ReplicaSpec

        rep_spec = (
            ReplicaSpec(
                guard_pairs=circuit.replica.guard_pairs,
                extra_blocks=circuit.replica.extra_blocks,
                share=replica_share,
            )
            if circuit.replica is not None
            else None
        )
        col_um = _pin_column_um(circuit, top, plan)
        est = estimate_timing(
            spec,
            "typical",
            self_timed=is_self_timed,
            replica=rep_spec,
            column_um=col_um,
        )
        normalized_timing = {
            normalize_corner(k): v for k, v in (timing or {}).items()
        }
        seen: set[str] = set()
        for raw_corner in corners:
            canon = normalize_corner(raw_corner)
            if canon in seen:
                continue
            seen.add(canon)
            suffix, _ = CORNERS[canon]
            views[f"macro_{suffix}.lib"] = brom_macro_liberty(
                spec,
                canon,
                timing=normalized_timing.get(canon),
                name=circuit.name,
                area_um2=area,
                estimate=est,
                self_timed=is_self_timed,
                replica=rep_spec,
            )
    return views
