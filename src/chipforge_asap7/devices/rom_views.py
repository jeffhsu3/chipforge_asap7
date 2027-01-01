"""LEF, Verilog and Liberty views of a placeable NOR ROM macro.

The macro is ``build_rom(spec, ...)`` with ``spec.edge_pins``: its interface is
``A[i]``, ``CLK``, ``RESETN`` (plus ``CE`` when ``spec.chip_enable`` is set),
``Q[b]``, ``VDD`` and ``VSS``, on M5 columns reaching the bottom edge (with
multi-port full-height M5 ``VDD``/``VSS`` straps when ``spec.m5_mesh`` is set),
so GDS labels, CDL, LEF, Verilog and Liberty all name the same pins, the way the
B-ROM's do.

Its read takes one cycle, in one of two ways.  With ``register`` it is
two-phase: ``CLK`` high precharges, ``CLK`` falling closes the address latches
and starts the read, and ``Q`` takes the word as ``CLK`` rises.  A read has to
finish while ``CLK`` is low; if it does not, ``SAMPLE`` never rises and ``Q``
keeps the old word.  With ``flow_through``, ``CLK`` rising closes the address
latches and starts a read that ends itself, and ``Q`` takes the word before
the next rise, holding it until the read after.  Its limit is the period, not
either phase.

**Without a timing report, the Liberty is an estimate.**  `estimate_timing` walks
the macro's actual transistors with the logical-effort numbers
`chipforge_asap7.devices.sizing.LogicalEffortModel` holds, a rough wire
capacitance and a flat margin. The muxed flow-through estimate includes
the RC delay of the sample column and its acknowledgement wire.  It tracks the macro's size
but no simulation has checked it; the arcs exist so that a design can be placed
and constrained until the read is simulated.  A corner measured by
`chipforge_asap7.devices.rom_timing` takes its delays and constraints from the
measurement instead, plus `MEASURED_MARGIN`; pin capacitances stay estimates.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal

from ..layout.grid import FIN_PITCH
from ..layout.layers import LAYERS, PIN_LAYERS
from ..verification.stack import FITTED_CORNER
from . import rom_m3
from .rom_decoder import RomDecoderSpec
from .rom_netlist import (
    _controller,
    _decoder,
    _lane,
    _latches,
    _shift_rings,
    rom_macro_ports,
)
from .rom_sequential_sizing import WALK_CLOCK_PS, measured_walks
from .rom_wire import FITTED_OHM_PER_UM, clock_track_rc, wire_rc
from .sizing import LogicalEffortModel

if TYPE_CHECKING:
    from .rom_timing import CornerTiming

__all__ = [
    "CALIBRATED_DELAYS",
    "CALIBRATED_LIMITS",
    "CORNERS",
    "ROM_TIMING_CALIBRATION",
    "LibertyTiming",
    "RomTimingEstimate",
    "TimingCalibration",
    "calibration_family",
    "drawn_pin_columns",
    "estimate_timing",
    "estimated_pin_columns",
    "liberty_timing",
    "rom_macro_lef",
    "rom_macro_liberty",
    "rom_macro_verilog",
    "rom_macro_views",
]

#: Layers a router must treat as fully blocked over the macro.
COVERED = ("M1", "M2", "M3")
#: Layers whose drawn shapes are emitted exactly, so the M5 pins stay reachable.
EXACT = ("M4", "M5", "M6")

#: Liberty corner -> (file suffix, delay scale), the ratios the NOR ROM_FULL
#: libraries use.
CORNERS = {"typical": ("tt", 1.0), "fast": ("ff", 0.75), "slow": ("ss", 1.44)}
#: Per-corner PVT and analytical power scaling: (vdd_v, temp_c, energy_scale,
#: leakage_scale_vs_tt).  Matches ``rom_timing.CORNERS`` (TT 0.70V 25C,
#: FF 0.77V -40C, SS 0.63V 125C).
_CORNER_PVT: dict[str, tuple[float, float, float, float]] = {
    "typical": (0.70, 25.0, 1.0, 1.0),
    "fast": (0.77, -40.0, (0.77 / 0.70) ** 2, 0.33),
    "slow": (0.63, 125.0, (0.63 / 0.70) ** 2, 33.0),
}
#: Analytical TT (0.70V, 25C) BSIM-CMG RVT off-leakage per fin, in uW/fin.
_ARRAY_LEAK_UW_PER_FIN = 17.75e-6
# ASAP7 BSIM-CMG 107 at 50% independent programming. Two adjacent
# off cells sharing one ISO average one connected cell. Currents in
# pA from measure_leakage's bc_10, bc_01 and bc_11 (bc_00 draws zero).
# Approximate ends and replicas by the same mean for analytical views.
_SRAM_LEAK_UW_PER_FIN = {
    "typical": 0.70e-6 * (9.42050 + 12.12824 + 21.00303) / 4,
    "fast": 0.77e-6 * (14.98475 + 19.91112 + 34.89127) / 4,
    "slow": 0.63e-6 * (71.14530 + 72.68744 + 105.88206) / 4,
}
_PERIPH_LEAK_UW_PER_FIN = 8.5e-6
#: Effective transistor drive scaling relative to RVT (ASAP7 BSIM-CMG 107).
#: Lower Vt raises I_on (reducing peripheral stage delay) while wire RC and
#: RVT bitcell discharge remain unscaled, keeping estimates conservative vs SPICE.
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
    "sram": _SRAM_LEAK_UW_PER_FIN["typical"] / _ARRAY_LEAK_UW_PER_FIN,
}
#: Conservative bitline-discharge scale when ``skew_sense=True`` raises the
#: sense NAND2 trip point (keyed by ``spec.effective_periph_vt``).
_SKEW_DISCHARGE_SCALE: dict[str, float] = {
    "rvt": 0.93,
    "lvt": 0.89,
    "slvt": 0.85,
    "sram": 0.95,
}


def _model_vt(model_name: str) -> str:
    """Extract the Vt suffix (``rvt``/``lvt``/``slvt``/``sram``) from a BSIM model name."""
    _, _, vt = model_name.partition("_")
    return vt or "rvt"
#: Multiplies every estimated delay: nothing here has been simulated.
MARGIN = 1.5
#: The loads a measured ``Q`` table is indexed by, in fF, as
#: `chipforge_asap7.devices.rom_timing` measures them.
LIBERTY_LOADS_FF = (0.0, 1.0, 4.0)
#: Multiplies a measured delay or constraint: its wires are estimates, it has no
#: local wire capacitance and it is one bit of one programming.
MEASURED_MARGIN = 1.25
#: A pin's load when nothing else is known: as the B-ROM's estimate assumes.
OUTPUT_LOAD_FF = 1.0
#: Diffusion capacitance per fin, relative to a fin's gate capacitance.
DIFFUSION_RATIO = 0.59
#: No constraint below this: a process-corner safety floor, in ps.
MIN_CONSTRAINT_PS = 10.0
#: The read delays a `TimingCalibration` scales, and which of its limits
#: scales each: ``Q``'s delay and slew, or ``CLK``'s period and pulse widths.
#: The rest keep `MARGIN`.
CALIBRATED_DELAYS = {
    "clk_q": "clk_q",
    "slew": "clk_q",
    "min_low": "period",
    "min_high": "period",
    "min_period": "period",
    "normal_min_period": "period",
}
#: The limits a `TimingCalibration` scales separately.
CALIBRATED_LIMITS = ("clk_q", "period")


def calibration_family(spec: RomDecoderSpec) -> str | None:
    """The macros one `TimingCalibration` scale covers: `spec`'s read and
    whether it has a column mux, e.g. ``"edge_flow_through/muxed"``.

    SPICE puts the estimate off by different factors with and without a mux:
    a shallow mux-1 macro, mostly periphery, comes out optimistic, and a deep
    muxed one, mostly bitline and the sample handshake, pessimistic.  ``None``
    for a read with no Liberty.
    """
    if spec.flow_through:
        read = "edge_flow_through"
    elif spec.register:
        read = "two_phase"
    else:
        return None
    return f"{read}/{'mux1' if spec.mux == 1 else 'muxed'}"


@dataclass(frozen=True)
class TimingCalibration:
    """The estimate's read delays fitted to SPICE.

    `delay_scale` maps ``(family, corner, limit)`` (``family`` is
    `calibration_family`'s, ``limit`` one of `CALIBRATED_LIMITS`) to what
    multiplies the raw estimate of the `CALIBRATED_DELAYS` of that limit at
    that corner, in place of ``MARGIN`` and ``CORNERS``.  `sel_prech_scale`
    multiplies the selective-precharge pulse alone.  A macro outside
    `anchored`, ``family -> (min words, max words, min bits, max bits)``, is
    extrapolated: its scale is `extrapolation_guard` times larger.  `scripts/fit_rom_timing_calibration.py` fits one from
    ``tests/data/rom_timing_anchors.json``.
    """

    id: str
    delay_scale: dict[tuple[str, str, str], float]
    sel_prech_scale: float = 1.0
    anchored: dict[str, tuple[int, int, int, int]] | None = None
    extrapolation_guard: float = 1.10

    def family(self, spec: RomDecoderSpec) -> str | None:
        """`spec`'s `calibration_family`, if this calibrates it."""
        family = calibration_family(spec)
        covered = all(
            (family, "typical", limit) in self.delay_scale
            for limit in CALIBRATED_LIMITS
        )
        return family if covered else None

    def extrapolated(self, spec: RomDecoderSpec) -> bool:
        family = self.family(spec)
        if family is None or not self.anchored or family not in self.anchored:
            return True
        lo_words, hi_words, lo_bits, hi_bits = self.anchored[family]
        return not (
            lo_words <= spec.array.words <= hi_words
            and lo_bits <= spec.array.bits <= hi_bits
        )


#: The calibration `estimate_timing` applies by default; ``None`` is
#: ``MARGIN`` and ``CORNERS`` alone.  `scripts/fit_rom_timing_calibration.py`
#: writes it, between the markers, from `rom_calibration.fit_calibration`.
# BEGIN fitted ROM_TIMING_CALIBRATION
ROM_TIMING_CALIBRATION: TimingCalibration | None = TimingCalibration(
    id="spice-b88b4a5b",
    delay_scale={
        ("edge_flow_through/mux1", "fast", "clk_q"): 1.393,
        ("edge_flow_through/mux1", "fast", "period"): 1.381,
        ("edge_flow_through/mux1", "slow", "clk_q"): 2.495,
        ("edge_flow_through/mux1", "slow", "period"): 2.412,
        ("edge_flow_through/mux1", "typical", "clk_q"): 1.741,
        ("edge_flow_through/mux1", "typical", "period"): 1.726,
        ("edge_flow_through/muxed", "fast", "clk_q"): 1.072,
        ("edge_flow_through/muxed", "fast", "period"): 0.882,
        ("edge_flow_through/muxed", "slow", "clk_q"): 1.91,
        ("edge_flow_through/muxed", "slow", "period"): 1.533,
        ("edge_flow_through/muxed", "typical", "clk_q"): 1.34,
        ("edge_flow_through/muxed", "typical", "period"): 1.102,
        ("two_phase/muxed", "fast", "clk_q"): 1.168,
        ("two_phase/muxed", "fast", "period"): 1.082,
        ("two_phase/muxed", "slow", "clk_q"): 1.827,
        ("two_phase/muxed", "slow", "period"): 1.893,
        ("two_phase/muxed", "typical", "clk_q"): 1.46,
        ("two_phase/muxed", "typical", "period"): 1.352,
    },
    sel_prech_scale=0.557,
    anchored={
        "edge_flow_through/mux1": (256, 1024, 148, 592),
        "edge_flow_through/muxed": (4096, 16384, 72, 148),
        "two_phase/muxed": (1024, 1024, 148, 148),
    },
    extrapolation_guard=1.1,
)
# END fitted ROM_TIMING_CALIBRATION

# Unmargined upper bounds from scripts/rom_m3_reads.py with 1 fF
# on each observed Q. The carry interval is the entire edge spacing,
# including the ordinary interval. See docs/rom_timing.md.
_WALK_4096X355 = (
    "rom_f1_4096x355_s256_wl36_m4_b2_k8_a3_np_e_s_q_c4_ft5"
    "_ack_ce_cp_seq10_smp36_sd_inset57_pins_d6d2191eb80d"
)
_WALK_2048X355 = (
    "rom_f1_2048x355_s128_wl36_m2_k8_a3_np_e_s_q_c4_ft5"
    "_ack_ce_cp_seq10_smp36_sd_r3_inset50_pins_2ab89ca71601"
)
_WALK_4096X532 = (
    "rom_f1_4096x532_s128_wl36_m2_k8_a3_np_e_s_q_c4_ft5"
    "_ack_ce_cp_seq12_smp36_sd_r3_inset54_pins_e801f3c831ad"
)
_PACED_WALKS: dict[tuple[str, str], tuple[tuple[str, float, float, float], ...]] = {
    (_WALK_4096X355, "roadmap"): (
        ("slow", 1291, 1500, 4500),
        ("typical", 1025, 1400, 4200),
        ("fast", 879, 1400, 4200),
    ),
    (_WALK_4096X355, "maximum"): (
        ("slow", 1363, 1500, 4500),
        ("fast", 981, 1800, 5400),
    ),
    (_WALK_2048X355, "roadmap"): (
        ("slow", 1258, 1600, 3200),
        ("typical", 1024, 1350, 4050),
        ("fast", 893, 1200, 3600),
    ),
    (_WALK_2048X355, "maximum"): (
        ("slow", 1340, 1600, 3200),
        ("fast", 996, 1600, 4800),
    ),
    (_WALK_4096X532, "roadmap"): (
        ("slow", 2137, 2700, 8100),
        ("typical", 1842, 3200, 12800),
        ("fast", 1686, 3200, 12800),
    ),
    (_WALK_4096X532, "maximum"): (
        ("slow", 2379, 3200, 12800),
        ("fast", 2000, 4800, 19200),
    ),
}


def _paced_walks(spec: RomDecoderSpec) -> tuple[tuple[str, float, float, float], ...]:
    """The general fit has no coarse ring. Match layout and wire corner exactly."""
    if spec.far_replica:
        return measured_walks(spec, FITTED_CORNER)
    if not (spec.ce_paced and spec.sequential and spec.sample_m3 == 36):
        return ()
    walks = _PACED_WALKS.get((spec.macro_name, FITTED_CORNER), ())
    if walks and FITTED_CORNER == "maximum":
        # TT on maximum wires has no walk. Bound each field by the worse
        # endpoint: SS dominates discharge, FF can dominate pointer reset.
        q = max(row[1] for row in walks)
        normal = max(row[2] for row in walks)
        carry = max(row[3] for row in walks)
        return (*walks, ("typical", q, normal, carry))
    return walks


def _need(spec: RomDecoderSpec) -> None:
    if not spec.edge_pins:
        raise ValueError("the views describe a placeable macro: they need edge_pins")


# ── LEF ───────────────────────────────────────────────────────────────────────
_IDENTITY = ((1.0, 0.0), (0.0, 1.0))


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
    """Extract rectangular shapes on `layers` in one pass, skipping subtrees
    that contain none of those layers (such as the bitcell array)."""
    layer_list = tuple(layers)
    target = {
        (LAYERS[layer]["layer"], LAYERS[layer]["datatype"]): layer
        for layer in layer_list
    }
    has_cache: dict[int, bool] = {}

    def has_target(cell: Any) -> bool:
        cid = id(cell)
        if cid in has_cache:
            return has_cache[cid]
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
                        f"non-rectangular {layer_name} shape in the ROM macro"
                    )
                rects[layer_name].add(_apply_bbox(points, mat, offset))

    def add_own_polygons(
        cell: Any,
        mat: tuple[tuple[float, float], tuple[float, float]],
        offset: tuple[float, float],
    ) -> None:
        for collection in (cell.polygons, cell.paths):
            for ps in collection:
                for points, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
                    layer_name = target.get((int(layer), int(dt)))
                    if layer_name is None:
                        continue
                    if len(points) != 4:
                        raise ValueError(
                            f"non-rectangular {layer_name} shape in the ROM macro"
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
            add_own_polygons(cell, mat, offset)
        for ref in cell.references:
            if not has_target(ref.ref_cell):
                continue
            if hasattr(ref, "columns"):
                # CellArray fallback: let gdspy expand just this matching array.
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


def _direction(pin: str) -> tuple[str, str]:
    if pin == "VDD":
        return "INOUT", "POWER"
    if pin == "VSS":
        return "INOUT", "GROUND"
    return ("OUTPUT" if pin.startswith("Q[") else "INPUT"), "SIGNAL"


def _pin_columns(
    top: Any, m5: list[tuple[float, float, float, float]] | None = None
) -> dict[str, list[tuple[float, float, float, float]]]:
    """Each pin's M5 columns: the shape under each of its labels."""
    if m5 is None:
        m5 = _rects(top, "M5")
    layer, texttype = PIN_LAYERS["M5"]
    columns: dict[str, list] = {}
    for label in top.get_labels(depth=0):
        if (label.layer, label.texttype) != (layer, texttype):
            continue
        px, py = label.position
        under = [r for r in m5 if r[0] <= px <= r[2] and r[1] <= py <= r[3]]
        if len(under) != 1:
            raise ValueError(f"{len(under)} M5 shapes under pin label {label.text}")
        columns.setdefault(label.text, []).append(under[0])
    return columns


def _rom_macro_lef_from_drawn(
    spec: RomDecoderSpec,
    top: Any,
    drawn: dict[str, list[tuple[float, float, float, float]]],
    columns: dict[str, list[tuple[float, float, float, float]]],
    name: str | None = None,
) -> str:
    name = name or top.name
    (x0, y0), (x1, y1) = top.get_bounding_box()

    def rect(r: tuple[float, float, float, float]) -> str:
        return (
            f"      RECT {_um(r[0] - x0)} {_um(r[1] - y0)} "
            f"{_um(r[2] - x0)} {_um(r[3] - y0)} ;"
        )

    pins, taken = [], set()
    for pin in rom_macro_ports(spec):
        if pin not in columns:
            raise ValueError(f"the macro has no M5 pin {pin}")
        direction, use = _direction(pin)
        pins += [f"  PIN {pin}", f"    DIRECTION {direction} ;", f"    USE {use} ;"]
        for column in sorted(columns[pin]):
            taken.add(column)
            pins += ["    PORT", "      LAYER M5 ;", rect(column), "    END"]
        pins.append(f"  END {pin}")

    box = (x0, y0, x1, y1)
    obs = ["  OBS"]
    for metal in COVERED:
        obs += [f"    LAYER {metal} ;", rect(box)]
    for metal in EXACT:
        shapes = [r for r in drawn[metal] if metal != "M5" or r not in taken]
        if shapes:
            obs += [f"    LAYER {metal} ;", *(rect(r) for r in shapes)]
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


def rename_lef_macro(lef: str, old_name: str, new_name: str) -> str:
    """Rename a single-macro LEF produced by `rom_macro_lef` without re-extracting."""
    if old_name == new_name:
        return lef
    return (
        lef.replace(f"\nMACRO {old_name}\n", f"\nMACRO {new_name}\n", 1)
        .replace(f"\n  FOREIGN {old_name} ", f"\n  FOREIGN {new_name} ", 1)
        .replace(f"\nEND {old_name}\n", f"\nEND {new_name}\n", 1)
    )


def rom_macro_lef(spec: RomDecoderSpec, top: Any, name: str | None = None) -> str:
    """LEF 5.8 abstract of `top`, the cell ``build_rom(spec, ...)`` returned.

    Coordinates move so the bounding box's lower-left corner is the LEF origin,
    and ``FOREIGN``'s point is, per the LEF spec, that origin in the GDS cell's
    coordinates.  Each pin is the M5 column under its label, one ``PORT`` per
    column.  M1-M3 are blocked over the whole footprint, M4-M6 only where they
    are drawn.  `name` overrides the macro's name.
    """
    _need(spec)
    drawn = _rects_by_layer(top, EXACT)
    columns = _pin_columns(top, drawn["M5"])
    return _rom_macro_lef_from_drawn(spec, top, drawn, columns, name=name)


# ── Verilog ───────────────────────────────────────────────────────────────────
def rom_macro_verilog(
    spec: RomDecoderSpec, programmed: Iterable[tuple[int, int]], name: str
) -> str:
    """Zero-delay behavioral model of the macro, matching its transistors.

    It follows the switch-level behavior: the controller's equations
    (`chipforge_asap7.devices.rom_control`), address latches open while
    ``PRECHN`` is low, read leaves that fall back to 0 in precharge and rise
    once ``EVAL`` selects a programmed bit, the replica as such a leaf with a
    bit in every word, sample latches open while ``SAMPLE`` is high and, with
    ``register``, register latches open while it is low.  Under ``SYNTHESIS``
    the module is a black box.
    """
    _need(spec)
    words, bits, ab = spec.array.words, spec.array.bits, spec.address_bits
    memory = [0] * words
    for word, bit in programmed:
        memory[word] |= 1 << bit
    if spec.sequential:
        return _sequential_verilog(spec, memory, name)
    if spec.flow_through:
        return _flow_through_verilog(spec, memory, name)
    ce_note = "chip-enabled, " if spec.chip_enable else ""
    sp_note = (
        f"selective-precharge (mux={spec.mux}, prech_delay={spec.prech_delay}), "
        if spec.selective_precharge
        else ""
    )
    port_list = "A, CLK, RESETN, CE, Q" if spec.chip_enable else "A, CLK, RESETN, Q"
    lines = [
        (
            f"// Behavioral model of {name}: {words} x {bits} NOR ROM, self-timed, "
            f"{ce_note}{sp_note}"
            f"{'registered' if spec.register else 'latched'} output. "
            "Zero delay; no timing."
        ),
        f"module {name} ({port_list});",
        f"  input [{ab - 1}:0] A;",
        "  input CLK;",
        "  input RESETN;",
        *(("  input CE;",) if spec.chip_enable else ()),
        f"  output [{bits - 1}:0] Q;",
        "`ifndef SYNTHESIS",
        f"  reg [{bits - 1}:0] mem [0:{words - 1}];",
        "  initial begin",
        *(f"    mem[{i}] = {bits}'h{w:x};" for i, w in enumerate(memory)),
        "  end",
        "  wire PRECHN, EVAL, SAMPLE;",
        "  reg READY;",
    ]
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
            "  wire REQ = RESETN & ~CLK & cel;",
        ]
    else:
        lines.append("  wire REQ = RESETN & ~CLK;")
    mem_read = (
        f"((addr < {ab}'d{words}) ? mem[addr] : {bits}'b0)"
        if words < (1 << ab)
        else "mem[addr]"
    )
    lines += [
        "  assign PRECHN = REQ | EVAL;",
        "  assign EVAL = (REQ | SAMPLE) & PRECHN;",
        "  assign SAMPLE = REQ & EVAL & READY;",
        f"  reg [{ab - 1}:0] addr;",
        f"  reg [{bits - 1}:0] data, sampled;",
        "  // The address latches are transparent during precharge.",
        "  always @* if (!PRECHN) addr = A;",
        "  // The read leaves: precharge, a selected bit, or hold.",
        "  always @* begin",
        "    if (!PRECHN) begin",
        f"      data = {bits}'b0;",
        "      READY = 1'b0;",
        "    end else if (EVAL) begin",
        f"      data = data | {mem_read};",
        "      READY = 1'b1;",
        "    end",
        "  end",
        "  // The sample latches are transparent while SAMPLE is high.",
        "  always @* if (SAMPLE) sampled = data;",
    ]
    if spec.register:
        lines += [
            "  // The register latches take the word as SAMPLE falls.",
            f"  reg [{bits - 1}:0] registered;",
            "  always @* if (!SAMPLE) registered = sampled;",
            "  assign Q = registered;",
        ]
    else:
        lines.append("  assign Q = sampled;")
    lines += ["`endif", "endmodule", ""]
    return "\n".join(lines)


def _flow_through_verilog(spec: RomDecoderSpec, memory: list[int], name: str) -> str:
    """A flow-through macro's model, at the clock edge rather than the switch
    level: the controller's read ends itself, which a zero-delay model of its
    gates would turn into a race.  ``CLK`` rising with ``RESETN`` high (and
    ``CE`` high when ``spec.chip_enable`` is set) latches ``A``, and ``Q`` holds
    that word until the next enabled read's.

    A ``ce_paced`` model checks the design's read spacing when compiled with
    ``ROM_READ_EDGES`` defined to it, in clock edges: a read sooner than that
    after the last one prints an error and leaves ``Q`` unknown."""
    words, bits, ab = spec.array.words, spec.array.bits, spec.address_bits
    ce_note = (
        "chip-enabled, paced, "
        if spec.ce_paced
        else ("chip-enabled, " if spec.chip_enable else "")
    )
    sp_note = (
        f"selective-precharge (mux={spec.mux}, prech_delay={spec.prech_delay}), "
        if spec.selective_precharge
        else ""
    )
    port_list = "A, CLK, RESETN, CE, Q" if spec.chip_enable else "A, CLK, RESETN, Q"
    read_guard = "RESETN && CE" if spec.chip_enable else "RESETN"
    mem_expr = (
        f"(A < {ab}'d{words}) ? mem[A] : {bits}'b0"
        if words < (1 << ab)
        else "mem[A]"
    )
    lines = [
        (
            f"// Behavioral model of {name}: {words} x {bits} NOR ROM, self-timed, "
            f"{ce_note}{sp_note}"
            "flow-through output. Zero delay; no timing."
        ),
        f"module {name} ({port_list});",
        f"  input [{ab - 1}:0] A;",
        "  input CLK;",
        "  input RESETN;",
        *(("  input CE;",) if spec.chip_enable else ()),
        f"  output [{bits - 1}:0] Q;",
        "`ifndef SYNTHESIS",
        f"  reg [{bits - 1}:0] mem [0:{words - 1}];",
        "  initial begin",
        *(f"    mem[{i}] = {bits}'h{w:x};" for i, w in enumerate(memory)),
        "  end",
        "  // CLK rising starts a read of A; the sample latches hold its word",
        "  // until the next read's arrives. Q is unknown until the first read.",
        f"  reg [{bits - 1}:0] sampled;",
        *(
            _paced_reads(bits, read_guard, mem_expr)
            if spec.ce_paced
            else (f"  always @(posedge CLK) if ({read_guard}) sampled <= {mem_expr};",)
        ),
        "  assign Q = sampled;",
        "`endif",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _sequential_verilog(spec: RomDecoderSpec, memory: list[int], name: str) -> str:
    """Behavioral model of a sequential-wordline NOR ROM (no address bus).

    ``RESETN == 0`` asynchronously resets the internal word pointer to 0.
    On ``CLK`` rising:
    - ``REWIND == 1`` synchronously resets the pointer to 0 without reading.
    - ``CE == 1 && !REWIND`` reads ``mem[ptr]`` into ``Q`` and advances
      ``ptr`` by 1 (wrapping modulo ``words``).
    - ``CE == 0 && !REWIND`` leaves ``ptr`` and ``Q`` unchanged.
    """
    words, bits, ab = spec.array.words, spec.array.bits, spec.address_bits
    ce_note = "sequential-wordline, chip-enabled, paced, " if spec.ce_paced else "sequential-wordline, chip-enabled, "
    sp_note = (
        f"selective-precharge (mux={spec.mux}, prech_delay={spec.prech_delay}), "
        if spec.selective_precharge
        else ""
    )
    next_ptr = (
        f"(ptr == {ab}'d{words - 1}) ? {ab}'d0 : ptr + {ab}'d1"
        if words < (1 << ab)
        else f"ptr + {ab}'d1"
    )
    lines = [
        (
            f"// Behavioral model of {name}: {words} x {bits} NOR ROM, self-timed, "
            f"{ce_note}{sp_note}"
            "flow-through output. Zero delay; no timing."
        ),
        f"module {name} (CLK, RESETN, CE, REWIND, Q);",
        "  input CLK;",
        "  input RESETN;",
        "  input CE;",
        "  input REWIND;",
        f"  output [{bits - 1}:0] Q;",
        "`ifndef SYNTHESIS",
        f"  reg [{bits - 1}:0] mem [0:{words - 1}];",
        "  initial begin",
        *(f"    mem[{i}] = {bits}'h{w:x};" for i, w in enumerate(memory)),
        "  end",
        f"  reg [{ab - 1}:0] ptr;",
        f"  reg [{bits - 1}:0] sampled;",
        "  always @(posedge CLK or negedge RESETN) begin",
        "    if (!RESETN) begin",
        f"      ptr <= {ab}'d0;",
        "    end else if (REWIND) begin",
        f"      ptr <= {ab}'d0;",
        "    end else if (CE) begin",
        "      sampled <= mem[ptr];",
        f"      ptr <= {next_ptr};",
        "    end",
        "  end",
        "  assign Q = sampled;",
        "`endif",
        "endmodule",
        "",
    ]
    return "\n".join(lines)


def _paced_reads(
    bits: int, read_guard: str, mem_expr: str = "mem[A]"
) -> tuple[str, ...]:
    """A paced model's reads, checked against ``ROM_READ_EDGES`` if defined."""
    return (
        "  // Paced: CE may be high only on edges a read interval apart. Define",
        "  // ROM_READ_EDGES to the design's spacing in clock edges to check it.",
        "`ifdef ROM_READ_EDGES",
        "  integer edge_count = 0;",
        "  integer last_read = -1;",
        "  always @(posedge CLK) begin",
        "    edge_count = edge_count + 1;",
        f"    if ({read_guard}) begin",
        "      if (last_read >= 0 && edge_count - last_read < `ROM_READ_EDGES) begin",
        '        $display("ERROR: %m read %0d clock edges after the last, under %0d",',
        "                 edge_count - last_read, `ROM_READ_EDGES);",
        f"        sampled <= {{{bits}{{1'bx}}}};",
        "      end else",
        f"        sampled <= {mem_expr};",
        "      last_read = edge_count;",
        "    end",
        "  end",
        "`else",
        f"  always @(posedge CLK) if ({read_guard}) sampled <= {mem_expr};",
        "`endif",
    )


# ── Liberty ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class RomTimingEstimate:
    """Typical-corner numbers in ps, margin included, input pins' fF, and
    analytical dynamic energy / static leakage estimates."""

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
    clk_energy_pj: float = 0.0
    idle_clk_energy_pj: float = 0.0
    q_toggle_energy_fj: float = 0.0
    leakage_uw: float = 0.0
    power_source: str = "estimated"
    ce_cap: float | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None
    rewind_cap: float | None = None
    rewind_setup: float | None = None
    rewind_hold: float | None = None
    #: With a calibration: its id, whether the macro is outside its anchors,
    #: and each corner's scale of each of `CALIBRATED_LIMITS` relative to
    #: typical: ``(corner, clk_q scale, period scale)``.
    calibration: str | None = None
    extrapolated: bool = False
    read_scales: tuple[tuple[str, float, float], ...] | None = None
    #: Sequential non-carry read interval (31/32 reads at mux=4, interleave=8)
    #: and physical reads between coarse-ring carries (``interleave * mux``).
    normal_min_period: float | None = None
    carry_period: int | None = None
    #: Dense carry and rewind walks for this exact layout and wire corner.
    #: Each row is (PVT, CLK to Q, ordinary interval, carry interval) in ps.
    walks: tuple[tuple[str, float, float, float], ...] = ()
    # For a paced walk the input clock can be faster than its CE spacing.
    walk_clock_ps: float | None = None
    # Mean connected nmos_sram fins in the precharged array, including replica.
    sram_array_fins: float = 0.0

    def at(self, corner: str) -> RomTimingEstimate:
        """The delays and power at `corner`; a capacitance doesn't scale."""
        _, scale = CORNERS[corner]
        limit_scale = dict(zip(CALIBRATED_LIMITS, (scale, scale), strict=True))
        for name, *scales in self.read_scales or ():
            if name == corner:
                limit_scale = dict(zip(CALIBRATED_LIMITS, scales, strict=True))
        _, _, energy_scale, leakage_scale = _CORNER_PVT[corner]
        values: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if (
                val is None
                or f.name
                in (
                    "power_source",
                    "calibration",
                    "extrapolated",
                    "read_scales",
                    "walks",
                    "walk_clock_ps",
                    "carry_period",
                    "sram_array_fins",
                )
                or f.name.endswith("_cap")
            ):
                values[f.name] = val
            elif f.name.endswith(("_pj", "_fj")):
                values[f.name] = val * energy_scale
            elif f.name == "leakage_uw":
                array = self.sram_array_fins
                peripheral = val - array * _SRAM_LEAK_UW_PER_FIN["typical"]
                values[f.name] = (
                    peripheral * leakage_scale + array * _SRAM_LEAK_UW_PER_FIN[corner]
                )
            elif f.name in CALIBRATED_DELAYS:
                values[f.name] = val * limit_scale[CALIBRATED_DELAYS[f.name]]
            else:
                values[f.name] = val * scale
        for name, q, ordinary, carry in self.walks:
            if name == corner:
                values.update(
                    clk_q=MEASURED_MARGIN * q,
                    # REWIND asserts PTR_RSTN for the high phase only. A
                    # shorter pulse can leave the coarse ring on word K
                    # even with several CE-low clocks before the next read.
                    min_high=MEASURED_MARGIN * (self.walk_clock_ps or ordinary) / 2,
                    normal_min_period=MEASURED_MARGIN * ordinary,
                    min_period=MEASURED_MARGIN * carry,
                )
        return RomTimingEstimate(**values)


def estimate_timing(
    spec: RomDecoderSpec,
    column_um: dict[str, float] | None = None,
    model: LogicalEffortModel | None = None,
    *,
    calibration: TimingCalibration | None | Literal["default"] = "default",
) -> RomTimingEstimate:
    """Walk the read's paths through the macro's own transistors.

    The read delays (`CALIBRATED_DELAYS`) carry `calibration`'s scale,
    ``"default"`` being `ROM_TIMING_CALIBRATION`, when it covers `spec`'s
    read, and ``MARGIN`` otherwise; the rest carry ``MARGIN``.

    Each stage is ``tau * (load / drive + p_inv)``: `load` is the gate and
    diffusion fins on the net and a guess at its wire, `drive` the input
    capacitance of an inverter with the net's largest driver.  A pin's M5
    column length comes from `column_um`, in um, when known.  The bitline is
    every word of a half programmed, discharged by one selected bit.

    A flow-through read starts on ``CLK`` rising through the edge latch
    (``CLKB``, ``SET``, ``REQB``, ``REQ``), and ``Q`` follows the sample latch.
    Its ``min_period`` is the read, the latch's open time and the precharge;
    its pulses need only arm and set the latch.

    With ``selective_precharge``, each read pulses ``PRECH_SELN`` to precharge
    only the addressed column way (plus the ``prech_delay`` RVT inverter tail)
    before ``EVAL`` rises, and removes the post-read global bitline recovery
    from ``min_period`` / ``min_high``; array bitline dynamic switching scales
    from ``mux`` ways to ``1`` way.

    Transistor drive strength and idle leakage reflect each peripheral device's
    threshold flavor (``periph_vt``: ``"rvt"``/``"lvt"``/``"slvt"``) while wire
    RC, the RVT bitcell array and selective-precharge ``PL*`` delay chain stay
    unscaled; ``skew_sense`` conservatively models the higher sense NAND2 trip
    point on bitline discharge, and ``READY`` / ``SAMPLE`` wire lengths follow
    the replica and sense-lane geometry.

    The walk cannot see a mux-1 read's precharge race: a macro that loses it
    raises ``ValueError`` (`chipforge_asap7.devices.rom_timing.check_mux1_precharge`)
    rather than get timing it would not meet.
    """
    # The sequential layout also compares the internal carry period before
    # adding optional edge-pin routes. Such a macro labels its outputs Q<i>.
    if not spec.sequential:
        _need(spec)
    from .rom_timing import check_mux1_precharge

    check_mux1_precharge(spec)
    if calibration == "default":
        calibration = ROM_TIMING_CALIBRATION
    walks = ()
    if calibration is not None and calibration is ROM_TIMING_CALIBRATION and model is None:
        walks = _paced_walks(spec)
    model = model or LogicalEffortModel()
    columns = column_um or {}
    c_fin, tau = model.c_fin_fF, model.tau_ps
    gates, diffusion = Counter(), Counter()
    n_side, p_side = Counter(), Counter()
    n_eff: Counter[str] = Counter()
    p_eff: Counter[str] = Counter()
    periph_leak_equiv = 0.0
    # Tally periphery devices directly and add the array's wordline gate load
    # analytically: no path below queries array bitline/floating drains or VSS,
    # avoiding constructing O(words * bits) bitcell Transistor objects.
    names = spec.port_names
    q0 = names.get("Q<0>", "Q<0>")
    periphery = _decoder(spec)
    if spec.sense:
        periphery += _lane(spec)
    if spec.latch:
        periphery += _latches(spec)
    if spec.sequential:
        periphery += _shift_rings(spec)
    if spec.control:
        periphery += _controller(spec)
    for d in periphery:
        gate = names.get(d.gate, d.gate) if names else d.gate
        drain = names.get(d.drain, d.drain) if names else d.drain
        source = names.get(d.source, d.source) if names else d.source
        vt = _model_vt(d.model)
        drive_scale = _VT_DRIVE_SCALE.get(vt, 1.0)
        gates[gate] += d.fins
        is_n = d.model.startswith("n")
        side = n_side if is_n else p_side
        eff = n_eff if is_n else p_eff
        diffusion[drain] += d.fins
        diffusion[source] += d.fins
        side[drain] += d.fins
        side[source] += d.fins
        eff[drain] += d.fins * drive_scale
        eff[source] += d.fins * drive_scale
        if not d.gate.endswith("_EDGE_G"):
            periph_leak_equiv += d.fins * _VT_LEAK_SCALE.get(vt, 1.0)
    wl_bits = spec.cells.bits + (spec.top_cells.bits if spec.banks == 2 else 0)
    wl_fins = wl_bits * spec.array.bitcell.fins
    for w in range(spec.wl_words):
        gates[f"WL<{w}>"] += wl_fins

    lane = spec.sense_lane
    # The replica leaf consumes an extra READY track on its row, so another
    # row may carry more leaves; pick the fullest row (tie-breaking toward row 0
    # / WL_far) so S_SAMPLEB / S_SAMPLEL reflect the worst-loaded Q row.
    worst_row = max(range(lane.rows), key=lambda r: (lane.row_leaves(r), -r))
    across_um = (lane.height + spec.right_x) / 1000
    row_um = spec.right_x / 1000
    lane_row_um = lane.row_spec(lane.leaves).width / 1000
    sample_um = (
        lane.height
        + (
            spec.top_sense_lane.height + spec.top_array_y - spec.cells.height
            if spec.banks == 2
            else 0
        )
    ) / 1000
    ready_um = across_um
    if spec.control:
        y = spec.latch_y if spec.inset_cpp is None else spec.control_terminal_y
        ready_um = (abs(y - lane.ready_track) + abs(spec.control_pin_x("READY") - lane.ready_x)) / 1000

    def load(net: str, wire_um: float = 0.0, extra_fF: float = 0.0) -> float:
        cap = gates[net] * c_fin + DIFFUSION_RATIO * diffusion[net] * c_fin
        return cap + wire_um * model.wire_cap_fF_per_um + extra_fF

    def stage(net: str, wire_um: float = 0.0, extra_fF: float = 0.0) -> float:
        if n_eff[net] >= p_eff[net]:
            phys = max(n_side[net], 1)
            eff_drive = max(n_eff[net], 1.0)
        else:
            phys = max(p_side[net], 1)
            eff_drive = max(p_eff[net], 1.0)
        vt_mult = eff_drive / phys
        effort = load(net, wire_um, extra_fF) / (2 * eff_drive * c_fin)
        return tau * (effort + model.p_inv / vt_mult)

    stacked = (
        {g.out: g for g in spec.control_row.gates if g.kind == "dly"}
        if spec.control
        else {}
    )

    def timer(out: str, first: str, count: int) -> float:
        """`count` inverters from `first` to `out`, or the stacked chain at `out`.

        A stacked chain's delay is its fitted inverter count
        (`chipforge_asap7.devices.delay_cell`) times one of the controller's
        inverters driving its twin.
        """
        gate = stacked.get(out)
        if gate is None:
            return count * stage(first)
        ctrl = spec.control_row
        fins = ctrl.n_fins
        scale = _VT_DRIVE_SCALE.get(gate.vt or ctrl.vt, 1.0)
        cap = 2 * fins * (1 + DIFFUSION_RATIO) * c_fin
        return gate.chain.units * tau * (
            cap / (2 * fins * scale * c_fin) + model.p_inv / scale
        )

    column = lane.height / 1000
    # Scale only the widened spans. The bridge and all via landings stay narrow.
    wide_column = rom_m3.sample_um(spec, lane)
    wide_top = rom_m3.sample_um(spec, spec.top_sense_lane) if spec.banks == 2 else 0
    sample_load_um = sample_um + (wide_column + wide_top) * (rom_m3.SAMPLE_CAP_RATIO - 1)
    sample_branch_cap = (
        gates["SAMPLE"] * c_fin / spec.banks
        + (column + wide_column * (rom_m3.SAMPLE_CAP_RATIO - 1)) * model.wire_cap_fF_per_um
    )
    sample_r = FITTED_OHM_PER_UM["M3"] * column + rom_m3.FITTED_R_DELTA * wide_column
    sample_col_rc = sample_r * sample_branch_cap / 2000

    q_um = max(
        (um for pin, um in columns.items() if pin.startswith(("Q[", "Q<"))),
        default=0,
    )
    request = stage("C_REQ")
    # CLK rises: REQ falls, SAMPLE falls down the M3 column, each row's SAMPLEB
    # rises and its copy of SAMPLE falls, the register latch opens, and its two
    # inverters drive Q.
    clk_q = (
        request
        + stage("C_SN")
        + stage("SAMPLE", sample_load_um)
        + sample_col_rc
        + stage(f"S_SAMPLEB_R{worst_row}", lane_row_um)
        + stage(f"S_SAMPLEL_R{worst_row}", lane_row_um)
        + stage("S_RX0")
        + stage("S_RY0")
        + stage(q0, q_um, OUTPUT_LOAD_FF)
    )
    slew = 2 * stage(q0, q_um, OUTPUT_LOAD_FF)
    # CLK falls: REQ rises, PRECHN rises, the latches' clock closes.
    if spec.sequential:
        prechn_um = sample_um if spec.selective_precharge else across_um
        if spec.evaluation_keeper:
            wide = rom_m3.prechn_um(spec, lane) + rom_m3.prechn_um(
                spec, spec.top_sense_lane
            )
            prechn_um += wide * (rom_m3.SAMPLE_CAP_RATIO - 1)
        closing = request + stage("C_EN") + stage("PRECHN", prechn_um)
        hold = closing
        line = 0.0
    else:
        prechn_um = spec.latch_row.width / 1000 if spec.selective_precharge else across_um
        closing = (
            request + stage("C_EN") + stage("PRECHN", prechn_um) + stage("LA_CK", row_um)
        )
        hold = closing
        # The address has to get through its latch and the decoder's lines, which
        # EVAL starts on after the latch closes.
        wb = spec.wl_bit_offset
        line = stage(f"AL<{wb}>", across_um) + stage(f"LA_Y{wb}") + stage(f"LA_X{wb}")
    evaluate = request + stage("C_EV0") + stage("C_EVB") + stage("EVAL", across_um)
    setup = line - evaluate

    # The read: EVAL through the decoder to a wordline, a bit discharges the
    # bitline, replica READY rises and SAMPLE opens.
    half = spec.half.words
    fins = spec.array.bitcell.fins
    periph_drive = _VT_DRIVE_SCALE.get(spec.effective_periph_vt, 1.0)
    array_drive = _VT_DRIVE_SCALE.get(spec.array.bitcell.vt, 1.0)
    bitline_fF = (
        half * fins * DIFFUSION_RATIO * c_fin + row_um * model.wire_cap_fF_per_um
    )
    mux_pass = (
        tau * bitline_fF / (2 * (lane.n_fins or 4) * periph_drive * c_fin)
        if spec.mux > 1
        else 0.0
    )
    skew_scale = (
        _SKEW_DISCHARGE_SCALE.get(spec.effective_periph_vt, 0.93)
        if spec.skew_sense
        else 1.0
    )
    discharge = (
        tau * bitline_fF / (2 * fins * array_drive * c_fin) + mux_pass
    ) * skew_scale
    # The far word discharges a distributed half-bitline. The sense node
    # sees the wire's first moment in addition to the cell and mux delay.
    bl_r = FITTED_OHM_PER_UM["M2"] * spec.half.width / 1000
    discharge += bl_r * bitline_fF / 2000
    wl_cap_um = (
        spec.cells.height + (spec.top_cells.height if spec.banks == 2 else 0)
    ) / 1000
    arrays = (spec.cells, spec.top_cells) if spec.banks == 2 else (spec.cells,)
    wl_cap_um += sum(map(rom_m3.wordline_um, arrays)) * (rom_m3.WL_CAP_RATIO - 1)
    wl_branch_cap = load("WL<0>", wl_cap_um) / spec.banks
    wl_r = max(
        FITTED_OHM_PER_UM["M3"] * (a.height / 1000) + rom_m3.FITTED_R_DELTA * rom_m3.wordline_um(a)
        for a in arrays
    )
    wl_rc = wl_r * wl_branch_cap / 2000
    if spec.sequential:
        # Sequential path: EVAL -> FE<0> (single AND2) -> DW0_N -> WL<0> (no binary predecoder tree).
        decode = stage("FE<0>", 2.0 * row_um) + stage("DW0_N") + stage("WL<0>", wl_cap_um) + wl_rc
    else:
        decode = 2 * stage("DW0_N") + stage("WL<0>", wl_cap_um) + wl_rc
    # The replica's delay cells qualify the sampling gate. They are not on
    # the direct precharge path or in the DONE pulse-width timer.
    ready_delay = 0.0
    if spec.ready_delay:
        for gate in spec.control_row.gates:
            if gate.out.startswith("RD"):
                ready_delay += timer(gate.out, "C_" + gate.out, gate.delay or 1)
    capture = (
        stage("READY", ready_um)
        + ready_delay
        + stage("C_SN")
        + stage("SAMPLE", sample_load_um)
        + sample_col_rc
    )
    t_sel_prech = 0.0
    if spec.selective_precharge:
        # REQ rises -> AL_HOLD (PRECHN) closes address latches -> PRECH_SELN
        # pulses the addressed column way + sense-amp nodes + replica -> replica
        # READY falls + prech_delay RVT inverter tail sets PDONE -> PRECH_SELN
        # releases (break-before-make) before EVAL rises.
        sel_p_fins = lane.row_spec(1).mux_p_fins or lane.p_fins or 4
        sel_recover = tau * bitline_fF / (2 * sel_p_fins * periph_drive * c_fin)
        t_sel_prech = (
            stage("C_EN")
            + stage("PRECHN", prechn_um)
            + stage("C_PS_EN")
            + stage("C_PS0")
            + stage("PRECH_SELN", sample_um)
            + stage(f"S_PRECH_SELL_R{worst_row}", lane_row_um)
            + stage(f"S_PRECHNL0_R{worst_row}", lane_row_um)
            + sel_recover
            + stage("READY", ready_um)
            + stage("C_READYN")
            + stage("C_P_GO_N")
            + (spec.prech_delay or 4) * stage("C_PL0")
            + stage("C_P_SET")
            + stage("C_PDONEN")
            + stage("C_PDONE")
            + stage("C_PS0")
            + stage("PRECH_SELN", sample_um)
            + stage("C_PRECH_SEL")
        )
        if calibration is not None:
            t_sel_prech *= calibration.sel_prech_scale
        read = request + t_sel_prech + evaluate + decode + discharge + capture
        # Post-read drain only (SAMPLE falls, EVAL falls); no global bitline precharge.
        precharge = request + stage("C_SN") + stage("SAMPLE", sample_load_um) + evaluate
    else:
        read = request + evaluate + decode + discharge + capture
        # CLK rises: SAMPLE falls, EVAL falls, PRECHN falls and the bitlines recover
        # through the bitline precharge pFETs.
        recover = tau * bitline_fF / (2 * (lane.p_fins or 4) * periph_drive * c_fin)
        precharge = (
            request + stage("C_SN") + stage("SAMPLE", sample_load_um) + evaluate + recover
        )

    def pin_cap(net: str, port: str) -> float:
        return load(net, columns.get(port, 0.0))

    min_low, min_high, min_period = read, precharge, read + precharge
    normal_min_period: float | None = None
    carry_period: int | None = None
    if spec.flow_through:
        # CLK rises: CLKB falls, SET rises, REQB falls and REQ rises; then the
        # read as above.  The sample latch opens with SAMPLE and its two
        # inverters drive Q.
        edge = stage("C_CLKB") + stage("C_SET") + stage("C_REQB") + request
        through = stage("C_EV0") + stage("C_EVB") + stage("EVAL", across_um)
        ft_read = edge + t_sel_prech + through + decode + discharge + capture
        clk_q = (
            ft_read
            + stage(f"S_SAMPLEB_R{worst_row}", lane_row_um)
            + stage(f"S_SAMPLEL_R{worst_row}", lane_row_um)
            + stage("S_LX0")
            + stage("S_LY0")
            + stage(q0, q_um, OUTPUT_LOAD_FF)
        )
        if spec.sequential:
            hold = edge + stage("C_EN")
            setup = 0.0
        else:
            hold = (
                edge + stage("C_EN") + stage("PRECHN", prechn_um) + stage("LA_CK", row_um)
            )
            setup = line - (edge + through)
        assert spec.done_delay is not None
        done = timer("DONE", "C_DL0", spec.done_delay) + request
        if spec.sequential:
            shift_pulse_normal = (
                stage("C_P2_RAW")
                + stage("C_PHI2B")
                + stage("PHI2", lane_row_um)
                + timer("P2DONE", "C_SD0", spec.shift_delay or 8)
            )
            shift_pulse = max(
                shift_pulse_normal, _carry_tail(spec, model, stage, load, timer, done)
            )
            drain_tail_normal = (
                precharge + shift_pulse_normal
                if spec.selective_precharge
                else max(precharge, shift_pulse_normal)
            )
            drain_tail = (
                precharge + shift_pulse
                if spec.selective_precharge
                else max(precharge, shift_pulse)
            )
            normal_min_period = ft_read + done + drain_tail_normal
            min_period = ft_read + done + drain_tail
            carry_period = spec.interleave * spec.mux
        else:
            min_period = ft_read + done + precharge
        if spec.sample_feedback:
            # The far receiver must switch and the acknowledgement must traverse
            # the return wire in both directions of the handshake. `ft_read`
            # already includes the rising-edge `sample_col_rc`; add the return
            # wire plus the falling-edge round trip to `min_period`.
            segments = spec.sample_return_segments
            length = sum(um for _, um in segments)
            ohms, ff = wire_rc(segments, model.wire_cap_fF_per_um, FITTED_OHM_PER_UM)
            wide_ack = rom_m3.ack_um(spec)
            extra_um = wide_ack * (rom_m3.ACK_CAP_RATIO - 1)
            length += extra_um
            ohms += wide_ack * rom_m3.FITTED_R_DELTA
            ff += extra_um * model.wire_cap_fF_per_um
            return_rc = ohms * ff / 2000
            receiver = stage(lane.feedback_net, lane_row_um + length)
            fb_extra = sample_col_rc + 2 * (receiver + return_rc) + done
            min_period += fb_extra
            if normal_min_period is not None:
                normal_min_period += fb_extra
        # CLK low arms the latch (CLKB, ARMB, ARMED); CLK high sets it.
        min_low = stage("C_CLKB") + stage("C_ARMB") + stage("C_ARMED")
        min_high = edge

    # Analytical dynamic read energy (50%-ones typical weight pattern) and
    # idle static leakage at TT (0.70V, 25C).  Explicitly flagged "estimated".
    vdd_tt = _CORNER_PVT["typical"][0]
    vdd2 = vdd_tt * vdd_tt
    total_rows = len({p.row for p in lane.leaf_plan}) + (
        len({p.row for p in spec.top_sense_lane.leaf_plan}) if spec.banks == 2 else 0
    )
    bl_50_fF = (
        0.5 * half * fins * DIFFUSION_RATIO * c_fin + row_um * model.wire_cap_fF_per_um
    )
    leaf_cap_fF = (
        load("D<0>")
        + load("S_LX0")
        + load("S_LY0")
        + (load("S_LQ0") + load("S_RX0") + load("S_RY0") if spec.register else 0.0)
    )
    q_int_fF = load(q0, q_um, 0.0)
    q_load_fF = q_int_fF + OUTPUT_LOAD_FF
    bl_ways = 1.0 if spec.selective_precharge else float(spec.mux)
    bit_energy_fj = (
        0.5 * bl_ways * bl_50_fF * vdd2
        + 0.5 * leaf_cap_fF * vdd2
        + 0.25 * q_load_fF * vdd2
    )
    wl_energy_fj = load("WL<0>", wl_cap_um) * vdd2
    replica_energy_fj = (bitline_fF + load("READY", across_um)) * vdd2
    if spec.selective_precharge:
        row_prech_cap_fF = (
            load("S_PRECH_SELL_R0")
            + load("S_PRECHNSA_R0", row_um)
            + load("S_PRECHNL0_R0", row_um)
        )
        trunk_prech_cap_fF = load("PRECHN", prechn_um) + load("PRECH_SELN", across_um)
    else:
        row_prech_cap_fF = load("S_PRECHNB_R0", row_um) + load("S_PRECHNL_R0", row_um)
        trunk_prech_cap_fF = load("PRECHN", prechn_um)
    row_cap_fF = (
        load("S_SAMPLEB_R0", row_um)
        + load("S_SAMPLEL_R0", row_um)
        + (
            row_prech_cap_fF
            + 2.0 * (load("S_YSELB0_R0", row_um) + load("S_YSELL0_R0", row_um))
            if spec.mux > 1
            else 0.0
        )
    )
    if spec.sequential:
        # Sequential trunk energy: ZERO address-latch or PA/PB predecoder energy;
        # FE<r> toggles once per read, YSEL every read (if mux>1), FINE 1/mux, COARSE 1/(8*mux).
        coarse_wire_um = 2.0 * row_um
        seq_ring_cap_fF = (
            load("FE<0>", coarse_wire_um)
            + load("PHI1", lane_row_um)
            + load("PHI2", lane_row_um)
            + (
                (load("FPHI1", lane_row_um) + load("FPHI2", lane_row_um)) / spec.mux
                if spec.mux > 1
                else 0.0
            )
            + (
                load("CPHI1", coarse_wire_um)
                + load("CPHI2", coarse_wire_um)
                + 2.0 * load("COARSE<0>", wl_cap_um if spec.banks == 2 else 1.0)
            )
            / (spec.interleave * spec.mux)
            + load("C_CLKB")
            + load("C_CS")
            + load("C_CR")
            + load("C_RWS")
            + load("C_RWR")
        )
        trunk_cap_fF = (
            trunk_prech_cap_fF
            + load("SAMPLE", sample_load_um)
            + load("EVAL", across_um)
            + load("DW0_N")
            + seq_ring_cap_fF
            + load("CLK")
            + 2.0 * load("C_REQ")
        )
    else:
        wb = spec.wl_bit_offset
        trunk_cap_fF = (
            trunk_prech_cap_fF
            + load("SAMPLE", sample_load_um)
            + load("EVAL", across_um)
            + load("DW0_N")
            + 0.5
            * spec.address_bits
            * (
                load(f"A[{wb}]")
                + load(f"AL<{wb}>", across_um)
                + load(f"LA_X{wb}")
                + load(f"LA_Y{wb}")
            )
            + 2.0 * load("PA<0>", across_um)
            + 2.0 * load("PB<0>", across_um)
            + load("CLK")
            + 2.0 * load("C_REQ")
            + (load("C_CLKB") + load("C_CS") + load("C_CR") if spec.chip_enable else 0.0)
        )
    shared_energy_fj = 1.2 * (
        wl_energy_fj + replica_energy_fj + (total_rows * row_cap_fF + trunk_cap_fF) * vdd2
    )
    read_energy_pj = (shared_energy_fj + spec.array.bits * bit_energy_fj) / 1000.0
    q_toggle_energy_fj = 0.5 * (load("S_LX0") + load("S_LY0") + q_int_fF) * vdd2
    clk_energy_pj = max(
        0.0,
        read_energy_pj
        - spec.array.bits * (0.25 * OUTPUT_LOAD_FF * vdd2 + 0.5 * q_toggle_energy_fj) / 1000.0,
    )
    # An edge with CE low toggles only CLKB and CR (plus RWR for sequential).
    idle_nodes_cap = (
        load("C_CLKB") + load("C_CR") + (load("C_RWR") if spec.sequential else 0.0)
    )
    idle_clk_energy_pj = (
        min(clk_energy_pj, 1.2 * idle_nodes_cap * vdd2 / 1000.0)
        if spec.chip_enable
        else 0.0
    )
    array_active_frac = 1.0 / spec.mux if spec.selective_precharge else 1.0
    prog_array_fins = (
        0.5 * array_active_frac * spec.array.words * spec.array.bits + spec.wl_words
    ) * fins
    array_vt_scale = _VT_LEAK_SCALE.get(spec.array.bitcell.vt, 1.0)
    leakage_uw = (
        prog_array_fins * _ARRAY_LEAK_UW_PER_FIN * array_vt_scale
        + periph_leak_equiv * _PERIPH_LEAK_UW_PER_FIN
    )

    ce_cap: float | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None
    rewind_cap: float | None = None
    rewind_setup: float | None = None
    rewind_hold: float | None = None
    if spec.chip_enable:
        ce_cap = pin_cap("CE", "CE")
        ce_set = stage("C_CEB") + stage("C_CS") + stage("C_CELB") + stage("C_CEL")
        ce_clr = stage("C_CR") + stage("C_CEL") + stage("C_CELB")
        if spec.flow_through:
            ce_setup_raw = max(ce_set, ce_clr)
            ce_hold_raw = 0.0
        else:
            ce_setup_raw = max(ce_set - stage("C_CLKB"), ce_clr)
            ce_hold_raw = stage("C_CLKB")
        ce_setup = max(MARGIN * ce_setup_raw, MIN_CONSTRAINT_PS)
        ce_hold = max(MARGIN * ce_hold_raw, MIN_CONSTRAINT_PS)

    rewind_cap: float | None = None
    rewind_setup: float | None = None
    rewind_hold: float | None = None
    if spec.sequential:
        rewind_cap = pin_cap("REWIND", "REWIND")
        rw_set = stage("C_RWB") + stage("C_RWS") + stage("C_RWLB") + stage("C_RWL")
        rw_clr = stage("C_RWR") + stage("C_RWL") + stage("C_RWLB")
        rewind_setup = max(MARGIN * max(rw_set, rw_clr), MIN_CONSTRAINT_PS)
        rewind_hold = MIN_CONSTRAINT_PS

    family = calibration.family(spec) if calibration is not None else None
    calibrated: dict[str, Any] = {}
    q_margin = period_margin = MARGIN
    if calibration is not None and family is not None:
        scales = calibration.delay_scale
        extrapolated = calibration.extrapolated(spec)
        guard = calibration.extrapolation_guard if extrapolated else 1.0
        q_typ, p_typ = (scales[(family, "typical", k)] for k in CALIBRATED_LIMITS)
        q_margin, period_margin = guard * q_typ, guard * p_typ
        calibrated = {
            "calibration": calibration.id,
            "extrapolated": extrapolated,
            "read_scales": tuple(
                (
                    corner,
                    scales.get((family, corner, "clk_q"), q_typ * scale) / q_typ,
                    scales.get((family, corner, "period"), p_typ * scale) / p_typ,
                )
                for corner, (_, scale) in CORNERS.items()
            ),
        }
    result = RomTimingEstimate(
        walks=walks,
        walk_clock_ps=WALK_CLOCK_PS if walks and spec.far_replica else None,
        clk_q=q_margin * clk_q,
        slew=q_margin * slew,
        setup=max(MARGIN * setup, MIN_CONSTRAINT_PS),
        hold=max(MARGIN * hold, MIN_CONSTRAINT_PS),
        min_low=period_margin * min_low,
        min_high=period_margin * min_high,
        min_period=period_margin * min_period,
        clk_cap=pin_cap("CLK", "CLK"),
        resetn_cap=pin_cap("RESETN", "RESETN"),
        address_cap=(
            0.0
            if spec.sequential
            else max(pin_cap(f"A[{i}]", f"A[{i}]") for i in range(spec.address_bits))
        ),
        read_energy_pj=read_energy_pj,
        clk_energy_pj=clk_energy_pj,
        idle_clk_energy_pj=idle_clk_energy_pj,
        q_toggle_energy_fj=q_toggle_energy_fj,
        leakage_uw=leakage_uw,
        sram_array_fins=prog_array_fins if spec.array.bitcell.vt == "sram" else 0.0,
        power_source="estimated",
        ce_cap=ce_cap,
        ce_setup=ce_setup,
        ce_hold=ce_hold,
        rewind_cap=rewind_cap,
        rewind_setup=rewind_setup,
        rewind_hold=rewind_hold,
        normal_min_period=(
            period_margin * normal_min_period
            if normal_min_period is not None
            else None
        ),
        carry_period=carry_period,
        **calibrated,
    )
    return result.at("typical") if walks else result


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


def _table(kind: str, values: Iterable[float]) -> str:
    row = ", ".join(f"{value:.2f}" for value in values)
    return f'          {kind} (rom_q_load) {{ values ("{row}"); }}\n'


def _power_table(kind: str, values: Iterable[float]) -> str:
    row = ", ".join(f"{value:.4f}" for value in values)
    return f'          {kind} (rom_q_power) {{ values ("{row}"); }}\n'


def _clk_power_block(spec: RomDecoderSpec, clk_fj: float, idle_clk_fj: float) -> str:
    """Emit ``pin(CLK)`` ``internal_power()`` blocks, gated on ``CE`` when present.

    Without ``CE`` every clock edge burns full active read energy.  With
    ``chip_enable=True``, ``CE=0`` suppresses the read controller after
    ``CLK``/``C_CLKB``/``C_CR``, so Liberty splits ``when : "CE"`` (full read)
    and ``when : "!CE"`` (idle clock-receiver energy, 50/50 rise/fall).
    """
    rise_frac = 0.9 if spec.flow_through else (0.1 if spec.selective_precharge else 0.5)
    if not spec.chip_enable:
        return (
            "      internal_power() {\n"
            + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
            + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
            + "      }\n"
        )
    idle_fj = max(0.0, min(idle_clk_fj, clk_fj))
    if spec.sequential:
        return (
            "      internal_power() {\n"
            '        when : "CE & !REWIND";\n'
            + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
            + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
            + "      }\n"
            "      internal_power() {\n"
            '        when : "!CE | REWIND";\n'
            + _power_scalar("rise_power", idle_fj * 0.5, indent="        ")
            + _power_scalar("fall_power", idle_fj * 0.5, indent="        ")
            + "      }\n"
        )
    return (
        "      internal_power() {\n"
        '        when : "CE";\n'
        + _power_scalar("rise_power", clk_fj * rise_frac, indent="        ")
        + _power_scalar("fall_power", clk_fj * (1.0 - rise_frac), indent="        ")
        + "      }\n"
        "      internal_power() {\n"
        '        when : "!CE";\n'
        + _power_scalar("rise_power", idle_fj * 0.5, indent="        ")
        + _power_scalar("fall_power", idle_fj * 0.5, indent="        ")
        + "      }\n"
    )


def _guarded(value: float) -> float:
    """A measured constraint with margin, however early it is, and its floor."""
    return max(value + abs(value) * (MEASURED_MARGIN - 1), MIN_CONSTRAINT_PS)


def _measured_attr(measured: Any, *names: str) -> float | None:
    """Read an optional numeric field from a SPICE `CornerTiming` object/record."""
    for attr in names:
        val = getattr(measured, attr, None)
        if val is not None:
            return float(val)
    return None


@dataclass(frozen=True)
class LibertyTiming:
    """What one corner's Liberty tells a design about ``CLK`` and ``Q``, in ps,
    margin included: the numbers STA will hold the macro to.

    ``clk_q`` is the slower of ``Q``'s rise and fall at `OUTPUT_LOAD_FF`.
    ``source`` is ``"estimated"`` or ``"spice"``; an estimate's `calibration`
    names the `TimingCalibration` it carries, if any, and `extrapolated` says
    the macro is outside that calibration's anchors.  A `paced` macro's
    ``min_period`` is its `read_interval`, between edges with ``CE`` high,
    rather than a limit on ``CLK``.
    """

    corner: str
    clk_q: float
    min_period: float
    min_low: float
    min_high: float
    source: str
    calibration: str | None = None
    extrapolated: bool = False
    paced: bool = False
    normal_read_interval: float | None = None
    carry_period: int | None = None

    @property
    def edge_period(self) -> float:
        """The shortest 50%-duty clock period the pulse widths allow."""
        return max(2 * self.min_low, 2 * self.min_high)

    @property
    def read_interval(self) -> float:
        """The least time from one read's edge to the next's."""
        return self.min_period

    @property
    def required_period(self) -> float:
        """The shortest 50%-duty clock period that meets every ``CLK`` limit:
        ``min_period`` and twice each minimum pulse width.  A two-phase read's
        pulse widths carry the read itself, so they can set it.  A paced
        macro's ``CLK`` has only its pulse widths (`edge_period`)."""
        if self.paced:
            return self.edge_period
        return max(self.min_period, self.edge_period)

    def period_for(
        self,
        read_interval_cycles: int = 1,
        *,
        carry_spacing_cycles: int | None = None,
    ) -> float:
        """The shortest clock period at which reads `read_interval_cycles`
        edges apart meet every limit; only a paced macro takes more than one.

        When `carry_spacing_cycles` is given for a sequential paced macro,
        normal reads (`carry_period - 1` of every `carry_period` fetches) are
        held to `normal_read_interval / read_interval_cycles` and the rare
        coarse-ring carry read to `read_interval / carry_spacing_cycles`.
        """
        if (
            isinstance(read_interval_cycles, bool)
            or not isinstance(read_interval_cycles, int)
            or read_interval_cycles < 1
        ):
            raise ValueError(
                f"read_interval_cycles must be a positive integer, got "
                f"{read_interval_cycles!r}"
            )
        if not self.paced:
            if read_interval_cycles != 1 or carry_spacing_cycles is not None:
                raise ValueError(
                    "only a paced (ce_paced) macro reads on every n-th edge"
                )
            return self.required_period
        if carry_spacing_cycles is not None:
            if (
                isinstance(carry_spacing_cycles, bool)
                or not isinstance(carry_spacing_cycles, int)
                or carry_spacing_cycles < read_interval_cycles
            ):
                raise ValueError(
                    f"carry_spacing_cycles must be an int >= read_interval_cycles "
                    f"({read_interval_cycles}), got {carry_spacing_cycles!r}"
                )
            normal_ri = (
                self.normal_read_interval
                if self.normal_read_interval is not None
                else self.read_interval
            )
            return max(
                self.edge_period,
                normal_ri / read_interval_cycles,
                self.read_interval / carry_spacing_cycles,
            )
        return max(self.edge_period, self.read_interval / read_interval_cycles)

    def report(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "clk_q_ps": round(self.clk_q, 2),
            "min_period_ps": round(self.min_period, 2),
            "min_low_ps": round(self.min_low, 2),
            "min_high_ps": round(self.min_high, 2),
            "required_period_ps": round(self.required_period, 2),
            **(
                {
                    "paced": True,
                    "edge_period_ps": round(self.edge_period, 2),
                    "read_interval_ps": round(self.read_interval, 2),
                    **(
                        {
                            "normal_read_interval_ps": round(
                                self.normal_read_interval, 2
                            ),
                            "carry_period": self.carry_period,
                        }
                        if self.normal_read_interval is not None
                        and self.carry_period is not None
                        else {}
                    ),
                }
                if self.paced
                else {}
            ),
            **(
                {"calibration": self.calibration, "extrapolated": self.extrapolated}
                if self.calibration
                else {}
            ),
        }


def liberty_timing(
    spec: RomDecoderSpec,
    corner: str,
    estimate: RomTimingEstimate | None = None,
    measured: CornerTiming | None = None,
) -> LibertyTiming:
    """The ``CLK`` limits and ``Q`` delay `rom_macro_liberty` writes for `corner`:
    from `measured` with `MEASURED_MARGIN` if given, else from `estimate`
    (`estimate_timing` of `spec` when that is ``None``).  A paced macro's
    measured read interval is the longer of its ``min_period`` and its paced
    reads' (`CornerTiming.read_interval`)."""
    if corner not in CORNERS:
        raise ValueError(f"corner must be one of {tuple(CORNERS)}, got {corner!r}")
    if measured is None:
        t = (estimate or estimate_timing(spec)).at(corner)
        period, normal = t.min_period, t.normal_min_period
        if spec.bitline_isolation and spec.mux == 2 and corner == "slow":
            # Preserve the 3840x276 controller's READY rearm floor for
            # ordinary reads as well as carries. Isolation is unqualified.
            period = max(period, 18_000.0)
            normal = max(normal or period, 18_000.0)
        return LibertyTiming(
            corner,
            t.clk_q,
            period,
            t.min_low,
            t.min_high,
            "estimated",
            t.calibration,
            t.extrapolated,
            spec.ce_paced,
            normal_read_interval=normal,
            carry_period=t.carry_period,
        )
    load = LIBERTY_LOADS_FF.index(OUTPUT_LOAD_FF)
    period = (
        measured.min_period
        if measured.min_period is not None
        else measured.min_low + measured.min_high
    )
    paced = getattr(measured, "read_interval", None)
    if spec.ce_paced and paced is not None:
        period = max(period, paced)
    # A carry keeps a sequential macro for `carry_time`: a read sooner than
    # that after the one that carries is held back.  The walk behind
    # `min_period` passes while the held read still lands by the edge after
    # its own, which a paced reader on a faster clock does not wait for.
    carry_time = getattr(measured, "carry_time", None)
    if spec.sequential and spec.ce_paced and carry_time is not None:
        period = max(period, carry_time)
    # A sequential macro's read that does not carry: its period before the
    # carry walk lengthened it, or the paced reads' interval if that is longer.
    normal = getattr(measured, "normal_min_period", None)
    if spec.sequential and normal is not None:
        if spec.ce_paced and paced is not None:
            normal = max(normal, paced)
        normal *= MEASURED_MARGIN
    else:
        normal = None
    high = MEASURED_MARGIN * measured.min_high
    # Characterization's phase search reads data without a rewind.
    for name, _, ordinary, _ in _paced_walks(spec):
        if name == corner:
            clock = WALK_CLOCK_PS if spec.far_replica else ordinary
            high = max(high, MEASURED_MARGIN * clock / 2)
    return LibertyTiming(
        corner,
        MEASURED_MARGIN * max(measured.clk_q_rise[load], measured.clk_q_fall[load]),
        MEASURED_MARGIN * period,
        MEASURED_MARGIN * measured.min_low,
        high,
        "spice",
        paced=spec.ce_paced,
        normal_read_interval=normal,
        carry_period=(spec.interleave * spec.mux) if spec.sequential else None,
    )


def _constraint(kind: str, value: float, indent: str = "        ") -> str:
    return (
        f'{indent}timing() {{\n{indent}  related_pin : "CLK";\n'
        f"{indent}  timing_type : {kind};\n"
        + f'{indent}  rise_constraint (scalar) {{ values ("{value:.2f}"); }}\n'
        + f'{indent}  fall_constraint (scalar) {{ values ("{value:.2f}"); }}\n'
        + f"{indent}}}\n"
    )


def _carry_tail(
    spec: RomDecoderSpec,
    model: LogicalEffortModel,
    stage: Any,
    load: Any,
    timer: Any,
    done: float,
) -> float:
    """How long a carry's shift runs past ``SAMPLE``, in ps.

    The coarse clocks wait on the coarse ring's far end
    (`rom_control._seq_shift_gates`): ``PHI1`` holds until ``CRB1`` falls,
    ``CPHI2`` waits until ``CRB1`` rises again, and the shift timer until
    ``CRB2`` falls.  Each wait is a trip: the controller's gate, the clock
    out to the far end of the ring's right arm, the ring's local inverter
    along its ``CKB`` track, and the return back along the row and the
    channel.  Both clock tracks carry an M4 strap when the row has them
    (`RomShiftRowSpec.clk_straps`).
    """
    cr = spec.coarse_row
    cap = model.wire_cap_fF_per_um
    risers = spec.coarse_riser_segments
    rise_um = spec.coarse_riser_um
    arm_um = (cr.return_tap_xs["P1B"] - cr.p1_x) / 1000
    chan_um = abs(spec.coarse_clk_x("CRB1") - spec.control_pin_x("CRB1")) / 1000
    track = clock_track_rc(arm_um, cr.clk_straps, cap, FITTED_OHM_PER_UM)
    back = wire_rc((*risers, ("M4", arm_um + chan_um)), cap, FITTED_OHM_PER_UM)

    def rc(*parts: tuple[float, float], gates_fF: float = 0.0) -> float:
        ohms = sum(p[0] for p in parts)
        ff = sum(p[1] for p in parts)
        return ohms * (ff + gates_fF) / 2000

    def trip(nand: str, clk: str, ret: str, sense: str) -> float:
        # The clock crosses the M4 channel from the controller to its riser.
        out_um = abs(spec.coarse_clk_x(clk) - spec.control_pin_x(clk)) / 1000
        rise = wire_rc((("M4", out_um), *risers), cap, FITTED_OHM_PER_UM)
        return (
            stage(nand)
            + stage(clk, out_um + rise_um, track[1])
            + rc(rise, track, gates_fF=load(clk))
            + stage(ret, rise_um + arm_um + chan_um, track[1])
            + rc(track, gates_fF=load(ret))
            + rc(back)
            + stage(sense)
        )

    first = trip("C_CP1N", "CPHI1", "CRB1", "C_CR1")
    second = trip("C_CP2N", "CPHI2", "CRB2", "C_CR2")
    # PHI1 ends when CRB1 has fallen, if that is after EVAL falls.
    phi1_end = (
        stage("C_H1") + stage("C_EVN") + stage("C_P1_RAW") + stage("C_PHI1B")
        + stage("PHI1")
    )
    hold = max(0.0, first + phi1_end - done)
    return (
        hold
        + first
        + stage("C_G2")
        + second
        + stage("C_H2")
        + stage("C_S2")
        + timer("P2DONE", "C_SD0", spec.shift_delay or 8)
    )


def rom_macro_liberty(
    spec: RomDecoderSpec,
    name: str,
    corner: str,
    area_um2: float,
    estimate: RomTimingEstimate | None = None,
    measured: CornerTiming | None = None,
) -> str:
    """Liberty of one corner, from `measured` if given and otherwise estimated.
    ``Q`` launches at ``CLK`` rising, so this needs ``register`` or
    ``flow_through``.

    With ``register``, ``A`` latches at ``CLK`` falling and ``CLK``'s minimum
    pulse widths carry the read itself: low for a read to finish, high for the
    bitlines to recover.  With ``flow_through``, ``A`` latches at ``CLK`` rising,
    ``Q``'s arc is the whole read, and ``min_period`` carries the read and the
    precharge after it.  ``RESETN`` carries no arc: it is released once, after
    reset, while the clock runs.

    A ``ce_paced`` macro's ``CLK`` has no ``min_period``: it may run at its
    pulse widths, with ``CE`` high on edges at least the cell's
    ``rom_read_interval`` (ps) apart.  STA cannot check that spacing; the
    design keeps it by construction and holds ``Q`` as a multicycle path.
    """
    _need(spec)
    if not (spec.register or spec.flow_through):
        raise ValueError(
            "the Liberty's Q arc launches at CLK rising: needs register or flow_through"
        )
    suffix, _ = CORNERS[corner]
    vdd_v, temp_c, _, _ = _CORNER_PVT[corner]
    estimate = estimate or estimate_timing(spec)
    t = estimate.at(corner)
    limits = liberty_timing(spec, corner, estimate, measured)
    min_low, min_high, min_period = limits.min_low, limits.min_high, limits.min_period
    ab, bits = spec.address_bits, spec.array.bits
    cell_leakage_line = ""
    clk_power_block = ""
    q_power_block = ""
    if measured is None:
        setup, hold = t.setup, t.hold
        q_arcs = (
            _scalar("cell_rise", t.clk_q)
            + _scalar("cell_fall", t.clk_q)
            + _scalar("rise_transition", t.slew)
            + _scalar("fall_transition", t.slew)
        )
        templates = ""
        if t.leakage_uw > 0:
            cell_leakage_line = f"    cell_leakage_power : {t.leakage_uw * 1000.0:.3f};\n"
        if t.clk_energy_pj > 0:
            clk_power_block = _clk_power_block(
                spec, t.clk_energy_pj * 1000.0, t.idle_clk_energy_pj * 1000.0
            )
        if t.q_toggle_energy_fj > 0:
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_scalar("rise_power", t.q_toggle_energy_fj)
                + _power_scalar("fall_power", t.q_toggle_energy_fj)
                + "        }\n"
            )
        calibrated = (
            ""
            if t.calibration is None
            else f"\n * Read delays calibrated to SPICE ({t.calibration}"
            + (", extrapolated past its anchors" if t.extrapolated else "")
            + ")."
        )
        status = (
            "ESTIMATED, NOT CHARACTERIZED\n"
            " * (chipforge_asap7.devices.rom_views).  Power/energy are analytical estimates."
            + calibrated
        )
    else:
        setup, hold = _guarded(measured.setup), _guarded(measured.hold)
        scaled = lambda values: [MEASURED_MARGIN * value for value in values]
        q_arcs = (
            _table("cell_rise", scaled(measured.clk_q_rise))
            + _table("cell_fall", scaled(measured.clk_q_fall))
            + _table("rise_transition", scaled(measured.q_rise_slew))
            + _table("fall_transition", scaled(measured.q_fall_slew))
        )
        load_index = ", ".join(f"{load:g}" for load in LIBERTY_LOADS_FF)
        templates = (
            "  lu_table_template (rom_q_load) {\n"
            "    variable_1 : total_output_net_capacitance;\n"
            f'    index_1 ("{load_index}");\n'
            "  }\n"
        )
        has_q_pwr_table = (
            measured.q_rise_energy_fj is not None
            and measured.q_fall_energy_fj is not None
        )
        if has_q_pwr_table:
            templates += (
                "  power_lut_template (rom_q_power) {\n"
                "    variable_1 : total_output_net_capacitance;\n"
                f'    index_1 ("{load_index}");\n'
                "  }\n"
            )
            q_power_block = (
                '        internal_power() {\n          related_pin : "CLK";\n'
                + _power_table("rise_power", measured.q_rise_energy_fj)
                + _power_table("fall_power", measured.q_fall_energy_fj)
                + "        }\n"
            )
        if measured.leakage_uw is not None:
            cell_leakage_line = (
                f"    cell_leakage_power : {measured.leakage_uw * 1000.0:.3f};\n"
            )
        if measured.clk_energy_pj is not None:
            meas_idle = _measured_attr(measured, "idle_clk_energy_pj")
            idle_fj = (
                meas_idle * 1000.0
                if meas_idle is not None
                else t.idle_clk_energy_pj * 1000.0
            )
            clk_power_block = _clk_power_block(
                spec, measured.clk_energy_pj * 1000.0, idle_fj
            )
        limit = (
            "no limit found"
            if measured.max_low is None
            else f"about {measured.max_low:g} ps"
        )
        power_note = ""
        if measured.read_energy_pj is not None and measured.leakage_uw is not None:
            power_note = (
                f"\n * Power/energy measured in BSIM-CMG SPICE: "
                f"{measured.read_energy_pj:.4f} pJ/read, {measured.leakage_uw:.4f} uW leakage."
            )
        status = (
            f"SIMULATED, NOT SIGN-OFF: ngspice on a reduced netlist with\n"
            f" * estimated wire RC, margin {MEASURED_MARGIN:g}, nothing extracted\n"
            " * (chipforge_asap7.devices.rom_timing).  Pin capacitances are estimates.\n"
            f" * CLK may stay low for {limit} before a bitline droops too far.{power_note}"
        )
    period_line = f"      min_period : {min_period:.2f};\n"
    paced_define = paced_attr = ""
    if spec.ce_paced:
        status += (
            f"\n * PACED: CLK has no min_period. CE must be high only on edges at least\n"
            f" * rom_read_interval = {limits.read_interval:.2f} ps apart; Q arrives\n"
            " * clk_q after such an edge, which STA must treat as a multicycle path."
        )
        period_line = ""
        paced_define = "  define (rom_read_interval, cell, float);\n"
        paced_attr = f"    rom_read_interval : {limits.read_interval:.2f};\n"
        if (
            spec.sequential
            and limits.normal_read_interval is not None
            and limits.carry_period is not None
        ):
            status += (
                f"\n * CARRY-AWARE: non-carry reads ({limits.carry_period - 1}/"
                f"{limits.carry_period}) need rom_normal_read_interval = "
                f"{limits.normal_read_interval:.2f} ps; 1/{limits.carry_period} "
                f"coarse-carry reads need rom_read_interval = "
                f"{limits.read_interval:.2f} ps."
            )
            paced_define += (
                "  define (rom_normal_read_interval, cell, float);\n"
                "  define (rom_carry_period, cell, float);\n"
            )
            paced_attr += (
                f"    rom_normal_read_interval : {limits.normal_read_interval:.2f};\n"
                f"    rom_carry_period : {float(limits.carry_period):.2f};\n"
            )
    edge = "rising" if spec.flow_through else "falling"
    ce_pin = ""
    if spec.chip_enable:
        fallback = (
            estimate_timing(spec).at(corner)
            if t.ce_cap is None or t.ce_setup is None or t.ce_hold is None
            else t
        )
        est_ce_cap = t.ce_cap if t.ce_cap is not None else fallback.ce_cap
        est_ce_setup = t.ce_setup if t.ce_setup is not None else fallback.ce_setup
        est_ce_hold = t.ce_hold if t.ce_hold is not None else fallback.ce_hold
        assert est_ce_cap is not None and est_ce_setup is not None and est_ce_hold is not None
        if measured is None:
            ce_cap, ce_setup, ce_hold = est_ce_cap, est_ce_setup, est_ce_hold
        else:
            meas_cap = _measured_attr(measured, "ce_cap", "ce_cap_ff")
            meas_setup = _measured_attr(measured, "ce_setup", "ce_setup_ps")
            meas_hold = _measured_attr(measured, "ce_hold", "ce_hold_ps")
            ce_cap = meas_cap if meas_cap is not None else est_ce_cap
            ce_setup = _guarded(meas_setup) if meas_setup is not None else est_ce_setup
            ce_hold = _guarded(meas_hold) if meas_hold is not None else est_ce_hold
        # The gate-delay estimate alone misses the joint CE/REWIND
        # aperture. Keep the tested window after corner scaling.
        if spec.hold_eval:
            ce_setup = max(ce_setup, 100.0)
            ce_hold = max(ce_hold, 100.0)
        ce_pin = (
            "    pin(CE) {\n      direction : input;\n"
            f"      capacitance : {ce_cap:.3f};\n"
            + _constraint(f"setup_{edge}", ce_setup, indent="      ")
            + _constraint(f"hold_{edge}", ce_hold, indent="      ")
            + "    }\n"
        )
    rewind_pin = ""
    if spec.sequential:
        rw_fallback = (
            estimate_timing(spec).at(corner)
            if t.rewind_cap is None or t.rewind_setup is None or t.rewind_hold is None
            else t
        )
        rw_cap = t.rewind_cap if t.rewind_cap is not None else rw_fallback.rewind_cap
        rw_setup = t.rewind_setup if t.rewind_setup is not None else rw_fallback.rewind_setup
        rw_hold = t.rewind_hold if t.rewind_hold is not None else rw_fallback.rewind_hold
        assert rw_cap is not None and rw_setup is not None and rw_hold is not None
        if spec.hold_eval:
            rw_setup = max(rw_setup, 100.0)
            rw_hold = max(rw_hold, 100.0)
        rewind_pin = (
            "    pin(REWIND) {\n      direction : input;\n"
            f"      capacitance : {rw_cap:.3f};\n"
            + _constraint(f"setup_{edge}", rw_setup, indent="      ")
            + _constraint(f"hold_{edge}", rw_hold, indent="      ")
            + "    }\n"
        )
    a_bus_type = "" if spec.sequential else _bus_type(f"ROM_A_{ab}", ab)
    a_bus_block = ""
    if not spec.sequential:
        a_pins = "".join(
            f"      pin(A[{i}]) {{\n        direction : input;\n"
            f"        capacitance : {t.address_cap:.3f};\n"
            + _constraint(f"setup_{edge}", setup)
            + _constraint(f"hold_{edge}", hold)
            + "      }\n"
            for i in range(ab)
        )
        a_bus_block = (
            f"    bus(A) {{\n      bus_type : ROM_A_{ab};\n"
            f"      direction : input;\n{a_pins}    }}\n"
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
    return (
        f"/* {name}: ASAP7 NOR ROM, {corner} corner. {status} */\n"
        f"library({name}_{suffix}) {{\n"
        "  technology (cmos);\n  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  leakage_power_unit : "1nW";\n'
        "  capacitive_load_unit (1, ff);\n"
        + paced_define
        + f"  nom_process : 1;\n  nom_temperature : {temp_c:g};\n  nom_voltage : {vdd_v:g};\n"
        "  slew_upper_threshold_pct_fall : 80;\n"
        "  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n"
        "  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n  output_threshold_pct_rise : 50;\n"
        + templates
        + a_bus_type
        + _bus_type(f"ROM_Q_{bits}", bits)
        + f"  cell({name}) {{\n    area : {area_um2:.4f};\n    dont_touch : true;\n"
        "    dont_use : true;\n    interface_timing : true;\n"
        + cell_leakage_line
        + paced_attr
        + "    pin(CLK) {\n      direction : input;\n      clock : true;\n"
        f"      capacitance : {t.clk_cap:.3f};\n"
        f"      min_pulse_width_low : {min_low:.2f};\n"
        f"      min_pulse_width_high : {min_high:.2f};\n"
        + period_line
        + clk_power_block
        + "    }\n"
        "    pin(RESETN) {\n      direction : input;\n"
        f"      capacitance : {t.resetn_cap:.3f};\n    }}\n"
        + ce_pin
        + rewind_pin
        + a_bus_block
        + f"    bus(Q) {{\n      bus_type : ROM_Q_{bits};\n"
        f"      direction : output;\n{q_pins}    }}\n"
        "  }\n}\n"
    )


# ── All of them ───────────────────────────────────────────────────────────────
def drawn_pin_columns(top: Any) -> dict[str, float]:
    """Each signal or supply pin's longest drawn M5 column, in um."""
    return {
        pin: max(r[3] - r[1] for r in rects) / 1000
        for pin, rects in _pin_columns(top).items()
    }


def estimated_pin_columns(spec: RomDecoderSpec) -> dict[str, float]:
    """Each signal pin's M5 column, in um, without drawing the macro: from where
    its M3 meets the interface down to the macro's bottom edge, one fin pitch
    below the array.  Within a few hundred nm of `drawn_pin_columns`."""
    _need(spec)
    return {pin: (y + FIN_PITCH) / 1000 for pin, (_, y) in spec.interface_points.items()}


def rom_macro_views(
    spec: RomDecoderSpec,
    programmed: Iterable[tuple[int, int]],
    top: Any,
    timing: dict[str, CornerTiming] | None = None,
) -> dict[str, str]:
    """The macro's views by file name: ``macro.lef``, ``macro.v`` and, with
    ``register`` or ``flow_through``, ``macro_{tt,ff,ss}.lib``, from `timing`
    for a corner it has."""
    _need(spec)
    drawn = _rects_by_layer(top, EXACT)
    pin_cols = _pin_columns(top, drawn["M5"])
    views = {
        "macro.lef": _rom_macro_lef_from_drawn(spec, top, drawn, pin_cols),
        "macro.v": rom_macro_verilog(spec, programmed, top.name),
    }
    if spec.register or spec.flow_through:
        columns = {
            pin: max(r[3] - r[1] for r in rects) / 1000
            for pin, rects in pin_cols.items()
        }
        estimate = estimate_timing(spec, columns)
        (x0, y0), (x1, y1) = top.get_bounding_box()
        area = (x1 - x0) * (y1 - y0) / 1e6
        for corner, (suffix, _) in CORNERS.items():
            views[f"macro_{suffix}.lib"] = rom_macro_liberty(
                spec, top.name, corner, area, estimate, (timing or {}).get(corner)
            )
    return views
