"""The split-6T 1RW macro's views for a flow: GDS, CDL, LEF, Verilog, Liberty,
and ``manifest.json``.

`macro_lef` abstracts the drawn macro (`macro.build_macro`).  All input pins
(``CLK``, ``CEB``, ``WEB``, ``ADDR[k]``, ``DIN[i]``) are M4 bars ending at the
right edge; each output ``DOUT[i]`` is an M5 bar ending at its half-stack's far
edge (top for upper half, bottom for lower half).  Each signal pin is exposed as
the outer `PIN_DEPTH` segment at the boundary so routers connect cleanly from
outside without violating end-of-line keepout inside the macro.  M1-M4 are
blocked over the whole footprint and M5 where it is drawn.  ``VDD`` and ``VSS``
are the four full-height M5 abutment straps.

`estimate_timing` and `macro_liberty` are 100% ``gdstk``-free: they emit
OpenSTA-clean 2D NLDM timing + mode-conditional dynamic/leakage power Liberty
via :mod:`chipforge_asap7.sram_liberty`, either from an analytical shape-scaled
model anchored to the BSIM-CMG 107 drawn-replica macro benches in
``docs/sram_6t.md`` (``64x2``, ``512x2``, ``1024x2`` and ``2048x2`` across TT/FF/SS),
widened by reduced-netlist SPICE width anchors to 64 bits, or from a measured
``chipforge_asap7.sram_timing.v1`` SPICE report (``--timing``).

Units are um unless named.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..devices.rom_wire import OHM_PER_UM
from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary
from ..sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    SRAM_CORNERS,
    SramCornerTiming,
    build_sram_manifest,
    load_sram_timing_report,
    normalize_corner,
    render_sram_liberty,
    save_sram_timing_report,
    write_sram_manifest,
)
from .periphery import (
    COLUMN_UM,
    FINGER_FINS,
    LATCH_CLOCK_FINS,
    PRECHN_M3_NM,
    SAE_FINS_PER_BIT,
    SELECT_FINS_PER_BIT,
    WRENA_FINS_PER_BIT,
    WRENAN_FINS_PER_BIT,
    MacroSpec,
    latch_track_rc,
    m3_line_ff_per_um,
    macro_devices,
    macro_pins,
)

__all__ = [
    "CORNERS",
    "CORNERS_WL64",
    "CORNERS_WL128",
    "CORNERS_WL256",
    "MARGIN",
    "CornerTiming",
    "estimate_timing",
    "flow_name",
    "macro_lef",
    "macro_liberty",
    "macro_verilog",
    "write_views",
]

#: Layers blocked over the whole footprint, and layers emitted as drawn.
COVERED = ("M1", "M2", "M3", "M4")
EXACT = ("M5",)
#: Input pins on M4 (right edge) and DOUT pins on M5 (full drawn M5 output bar), um.
INPUT_PIN_LAYER = "M4"
OUTPUT_PIN_LAYER = "M5"
#: Right-edge M4 input pin depth (µm) — spans multiple open M5 track windows
#: clear of both internal M5 risers and the right-edge M5 VDD/VSS rails so
#: routers can stagger VIA45 drops across non-adjacent M5 tracks under ASAP7
#: M4/M5 EOLKEEPOUT rules as well as escape horizontally on M4.
PIN_DEPTH = 1.500
_BUS = re.compile(r"^(\w+)<(\d+)>$")


def flow_name(pin: str) -> str:
    """A compiler pin's name in the flow: ``DIN<3>`` -> ``DIN[3]``."""
    m = _BUS.match(pin)
    return f"{m[1]}[{m[2]}]" if m else pin


def _direction(pin: str) -> tuple[str, str]:
    if pin == "VDD":
        return "INOUT", "POWER"
    if pin == "VSS":
        return "INOUT", "GROUND"
    if pin.startswith("DOUT"):
        return "OUTPUT", "SIGNAL"
    return "INPUT", "SIGNAL"


def _boxes(cell: Any, layer: str) -> list[tuple[float, float, float, float]]:
    number, datatype = LAYERS[layer]["layer"], LAYERS[layer]["datatype"]
    out = set()
    for p in cell.get_polygons(depth=None):
        if p.layer == number and p.datatype == datatype:
            (x0, y0), (x1, y1) = p.bounding_box()
            out.add((round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)))
    return sorted(out)


def macro_lef(spec: MacroSpec, macro: Any) -> str:
    """LEF 5.8 abstract of `macro` (`macro.build_macro(spec)`), the boundary's
    lower-left corner at the origin; ``FOREIGN`` gives that corner in the GDS
    cell's coordinates."""
    cell = macro.cell
    x0, y0, x1, y1 = edge_boundary(cell)
    layer_of = {LAYERS[n]["layer"]: n for n in (INPUT_PIN_LAYER, *EXACT)}
    # Pin labels in build_macro use M4_PIN / M5_PIN layer numbers (same GDS
    # layer number as M4 / M5 with datatype 251).
    drawn = {n: _boxes(cell, n) for n in (INPUT_PIN_LAYER, *EXACT)}

    def rect(r: tuple[float, float, float, float]) -> str:
        return (
            f"      RECT {r[0] - x0:.4f} {r[1] - y0:.4f} "
            f"{r[2] - x0:.4f} {r[3] - y0:.4f} ;"
        )

    labels: dict[str, list[tuple[str, float, float]]] = {}
    for lb in cell.labels:
        if lb.layer in layer_of:
            labels.setdefault(lb.text, []).append(
                (layer_of[lb.layer], *map(float, lb.origin))
            )

    pins: list[str] = []
    used: set[tuple[str, tuple[float, float, float, float]]] = set()
    extra_obs: dict[str, list[tuple[float, float, float, float]]] = {
        n: [] for n in EXACT
    }
    exported_pins: dict[str, list[tuple[float, float, float, float]]] = {}
    for pin in macro.pins:
        if pin not in labels:
            raise ValueError(f"{spec.name}: no label for pin {pin}")
        direction, use = _direction(pin)
        shapes: dict[str, list[tuple[float, float, float, float]]] = {}
        for metal, px, py in labels[pin]:
            # Power/ground expose only their M5 abutment straps.
            if use != "SIGNAL" and metal != "M5":
                continue
            hits = [
                r
                for r in drawn[metal]
                if r[0] - 1e-4 <= px <= r[2] + 1e-4 and r[1] - 1e-4 <= py <= r[3] + 1e-4
            ]
            if not hits:
                raise ValueError(
                    f"{spec.name}: no {metal} under pin {pin}'s label at ({px}, {py})"
                )
            best = max(hits, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
            used.add((metal, best))
            if metal == INPUT_PIN_LAYER:
                end = best[2]
                while more := [
                    r[2]
                    for r in drawn[metal]
                    if r[0] <= end + 1e-4 < r[2] and r[1] < py < r[3]
                ]:
                    end = max(more)
                if end < x1 - 0.055:
                    raise ValueError(
                        f"{spec.name}: pin {pin}'s {metal} ends {x1 - end:.3f} um short of the edge"
                    )
                best = (max(best[0], end - PIN_DEPTH), best[1], end, best[3])
            shapes.setdefault(metal, []).append(best)
            exported_pins.setdefault(metal, []).append(best)
        if not shapes:
            raise ValueError(f"{spec.name}: no exportable geometry for pin {pin}")
        pins += [
            f"  PIN {flow_name(pin)}",
            f"    DIRECTION {direction} ;",
            f"    USE {use} ;",
        ]
        if use != "SIGNAL":
            pins.append("    SHAPE ABUTMENT ;")
        pins.append("    PORT")
        for metal, rs in shapes.items():
            pins += [f"      LAYER {metal} ;", *(rect(r) for r in sorted(set(rs)))]
        pins += ["    END", f"  END {flow_name(pin)}"]

    def _inside_any(
        box: tuple[float, float, float, float],
        containers: list[tuple[float, float, float, float]],
    ) -> bool:
        return any(
            c[0] - 1e-6 <= box[0]
            and box[2] <= c[2] + 1e-6
            and c[1] - 1e-6 <= box[1]
            and box[3] <= c[3] + 1e-6
            for c in containers
        )

    obs = ["  OBS"]
    m4_pins = exported_pins.get(INPUT_PIN_LAYER, [])
    m4_pin_cut = min((p[0] for p in m4_pins), default=x1)
    for layer in COVERED:
        if layer == INPUT_PIN_LAYER and m4_pins and m4_pin_cut < x1 - 1e-4:
            # Block the interior up to the right-edge M4 pin strip, plus only
            # non-pin M4 shapes extending into that strip so routers can access
            # right-edge M4 pins horizontally without hitting OBS.
            m4_obs = [(x0, y0, m4_pin_cut, y1)]
            for r in drawn[layer]:
                if (layer, r) in used or r[2] <= m4_pin_cut + 1e-6:
                    continue
                clipped = (max(r[0], m4_pin_cut), r[1], r[2], r[3])
                if not _inside_any(clipped, m4_pins):
                    m4_obs.append(clipped)
            obs += [f"    LAYER {layer} ;", *(rect(r) for r in sorted(set(m4_obs)))]
        else:
            obs += [f"    LAYER {layer} ;", rect((x0, y0, x1, y1))]
    for layer in EXACT:
        layer_pins = exported_pins.get(layer, [])
        rs = [
            r
            for r in drawn[layer]
            if (layer, r) not in used and not _inside_any(r, layer_pins)
        ] + extra_obs[layer]
        if rs:
            obs += [f"    LAYER {layer} ;", *(rect(r) for r in sorted(set(rs)))]
    obs.append("  END")
    name = spec.name
    return "\n".join(
        [
            "VERSION 5.8 ;",
            'BUSBITCHARS "[]" ;',
            'DIVIDERCHAR "/" ;',
            "",
            f"MACRO {name}",
            "  CLASS BLOCK ;",
            f"  FOREIGN {name} {x0:.4f} {y0:.4f} ;",
            "  ORIGIN 0 0 ;",
            f"  SIZE {x1 - x0:.4f} BY {y1 - y0:.4f} ;",
            "  SYMMETRY X Y ;",
            *pins,
            *obs,
            f"END {name}",
            "",
            "END LIBRARY",
            "",
        ]
    )


def macro_verilog(spec: MacroSpec) -> str:
    """Behavioural 1RW model: acts at ``CLK`` rising when ``CEB`` is low;
    ``WEB`` low writes ``DIN`` to ``ADDR``, ``WEB`` high reads ``mem[ADDR]``
    into ``DOUT`` (holding ``DOUT`` on writes and idle cycles)."""
    a, b, n = spec.address_bits, spec.bits, spec.name
    return f"""// {n}: ASAP7 6T 1RW SRAM, {spec.words} words x {b} bits (chipforge_asap7.sram6t).
// Behavioural model, no timing.
module {n} (
    input  wire          CLK,
    input  wire          CEB,
    input  wire          WEB,
    input  wire [{a - 1}:0]  ADDR,
    input  wire [{b - 1}:0]  DIN,
    output reg  [{b - 1}:0]  DOUT
);
    reg [{b - 1}:0] mem [0:{spec.words - 1}];
    always @(posedge CLK) begin
        if (!CEB) begin
            if (!WEB)
                mem[ADDR] <= DIN;
            else
                DOUT <= mem[ADDR];
        end
    end
endmodule
"""


# ── Analytical timing, power & Liberty ────────────────────────────────────────


@dataclass(frozen=True)
class CornerTiming:
    """One corner's bench-anchor timing, ps (backwards-compatible summary)."""

    library: str
    clk_dout: float  # CLK rising to DOUT, drawn-replica bench
    period: float  # min period estimate, ps (strictly monotonic ff < tt < ss)
    slew: float = 30.0


#: From the drawn-replica bench table in ``docs/sram_6t.md`` (64 words x 2 bits).
CORNERS: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 230.0, 500.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 172.0, 380.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 324.0, 720.0, 45.0),
}
#: From the drawn-replica ``macro_bench`` at 512 words x 2 bits (WL=64).
CORNERS_WL64: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 262.5, 620.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 195.3, 460.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 373.0, 900.0, 45.0),
}
#: From the drawn-replica ``macro_bench`` at 1024 words x 2 bits (WL=128); the
#: periods are the 512x2 ones scaled by CLK to DOUT.
CORNERS_WL128: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 287.6, 680.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 212.4, 500.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 411.1, 990.0, 45.0),
}
#: From the drawn-replica ``macro_bench`` at 2048 words x 2 bits (WL=256); the
#: periods are the 512x2 ones scaled by CLK to DOUT.
CORNERS_WL256: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 324.1, 770.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 235.9, 560.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 469.3, 1130.0, 45.0),
}
#: Conservative safety multiplier on unextracted analytical timing estimates.
MARGIN = 1.25
INPUT_CAP, CLK_CAP = 0.8, 4.0
SETUP = 30.0
ENABLE_HOLD = 20.0

#: ASAP7 BSIM-CMG 107 corner ratios (TT 0.70V 25C, FF 0.77V -40C, SS 0.63V 125C).
_CORNER_DELAY_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 172.0 / 230.0,
    "ss": 324.0 / 230.0,
}
#: Interconnect RC temperature factor (copper TCR across -40C / 25C / 125C).
_CORNER_RC_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 0.85,
    "ss": 1.25,
}
#: Static off-leakage scaling vs TT (25C): matches ``devices/rom_views.py``.
_CORNER_LEAK_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 0.33,
    "ss": 33.0,
}
#: Analytical TT (0.70V, 25C) BSIM-CMG off-leakage per fin, in nW/fin.
_RVT_LEAK_NW_PER_FIN = 8.5e-3
_SRAM_LEAK_NW_PER_FIN = 4.25e-3
#: Transistors per split-6T bitcell (10 SRAM-Vt fins) and spine block (284 RVT fins).
_BITCELL_FINS = 10
_SPINE_FINS = 284
_COL_CAP_DUMMY_FINS = 8 * 10  # 2 halves * 4 rows * (5 cap + 5 dummy) RVT fins
#: Wire capacitance per micron (FasterCap calibrated ASAP7 stack, fF/um).
_CAP_M2_FF_PER_UM = 0.200
_CAP_M4_FF_PER_UM = 0.159
_CAP_M5_FF_PER_UM = 0.135
#: Diffusion capacitance ratio relative to fin gate capacitance.
_DIFFUSION_RATIO = 0.59
#: ``CLK`` rising to an access latch shut, ps, less the wires
#: (`latch_clock_wire_ps`): ``CLKB``, the ``LCK`` NAND and a latch row's two
#: inverters, to the row's ``CKP`` within 0.2 V of the supply, the later of a
#: latch's two clocks.  With `_LATCH_WIRE_FACTOR` these bound reduced-netlist
#: SPICE of seven shapes from 64 x 2 to 1024 x 128 at each corner, and of
#: 2048 x 32 and 2048 x 128 at the slow one.
_LATCH_CLOSE_PS: dict[str, float] = {"tt": 45.0, "ff": 34.0, "ss": 64.0}
#: What of the wires' RC the close time moves by, in the same runs.
_LATCH_WIRE_FACTOR = 1.3
#: ``CLK`` rising to ``PN`` low (0.2 V), ps at typical: the controller's
#: gates to ``EN``, and a ps for each unit of fanout along the ``PRECHN``
#: chain and ``PN`` (`clk_to_pn_ps`).  A bound on the same runs.
_PN_BASE_PS = 67.0
_PN_EFFORT_PS = 2.3
#: A latch row's two clock nets in `macro_devices`.
_LATCH_CLOCK_NET_RE = re.compile(r"A\d+_CKP?")


def latch_clock_wire_ps(spec: MacroSpec) -> float:
    """The RC of the access latches' clock wires, ps: ``LCK``'s wire into the
    latch rows' first inverters (`MacroSpec.lck_wire`), and the longest side
    of a row's clock track into its latches (`latch_track_rc`)."""
    c_fin = spec.model.c_fin_fF
    ohm, ff = spec.lck_wire
    first = sum(row.clock_fingers[0] for row in spec.latch_rows)
    lck = ohm * (ff / 2 + FINGER_FINS * first * c_fin)
    track = 0.0
    for row in spec.latch_rows:
        latches = {"l": row.lead_slot, "r": row.latches - row.lead_slot}
        for side, (side_ohm, side_ff) in latch_track_rc(row).items():
            track = max(track, side_ohm * (side_ff + LATCH_CLOCK_FINS * latches[side] * c_fin))
    return (lck + track) / 1000


def clk_to_pn_ps(spec: MacroSpec, corner: str = "tt") -> float:
    """``CLK`` rising to ``PN`` low, ps: until then ``CLK`` has to stay high,
    or ``LCK = NAND(CLKB, PN)`` falls and the access latches open again
    inside the access.  The gates' part is `_PN_BASE_PS` and `_PN_EFFORT_PS`
    a unit of fanout along the ``PRECHN`` chain; the wire's is the net that
    reaches the driver rows (`MacroSpec.prechn_row_wiring`) into their gates."""
    c_key = normalize_corner(corner)
    chain = spec.prechn_fingers or (spec.control_fingers,)
    loads = [FINGER_FINS * f for f in chain[1:]] + [spec.prechn_load_fins]
    effort = sum(load / (FINGER_FINS * f) for f, load in zip(chain, loads, strict=True))
    wire = 0.0
    wiring = spec.prechn_row_wiring
    if wiring:
        _, ohm, ff = wiring[f"C_{spec.prechn_link}"]
        first = chain[len(chain) - spec.prechn_row_stages]
        wire = ohm * (ff / 2 + FINGER_FINS * first * spec.model.c_fin_fF) / 1000
    return (_PN_BASE_PS + _PN_EFFORT_PS * effort) * _CORNER_DELAY_SCALE[c_key] + wire * _CORNER_RC_SCALE[c_key]


def _bitline_cap_ff(wordlines: int, c_fin: float) -> tuple[float, float]:
    """One half-array M2 bitline length (um) and total capacitance (fF)."""
    bl_um = wordlines * 0.108 + 0.432
    # Pass-gate drain diffusion (2 fins per cell) + cap/dummy + M2 wire.
    c_bl_ff = bl_um * _CAP_M2_FF_PER_UM + (wordlines * 2.0 + 4.0) * _DIFFUSION_RATIO * c_fin
    return bl_um, c_bl_ff


def _depth_metric(wordlines: int, c_fin: float) -> float:
    """Monotonic physical bitline + predecode depth proxy used to interpolate
    between the BSIM-CMG bench anchors (`_DEPTH_ANCHORS`)."""
    bl_um, c_bl_ff = _bitline_cap_ff(wordlines, c_fin)
    bl_rc_ps = 0.5 * OHM_PER_UM["M2"] * bl_um * c_bl_ff / 1000.0
    b_stages = len(MacroSpec(wordlines, 2).b_fingers)
    predec_levels = max(0, (wordlines * 8).bit_length() - 1 - 7)
    return c_bl_ff * 3.0 + bl_rc_ps + 4.5 * (b_stages - 1) + 2.0 * predec_levels


#: The drawn-replica bench anchors by word slots a side, shallowest first.
_DEPTH_ANCHORS: tuple[tuple[int, dict[str, CornerTiming]], ...] = (
    (8, CORNERS),
    (64, CORNERS_WL64),
    (128, CORNERS_WL128),
    (256, CORNERS_WL256),
)


def _anchored_clk_dout(wordlines: int, c_key: str, c_fin: float) -> float:
    """A 2-bit macro's CLK to DOUT at `wordlines`, linear in `_depth_metric`
    between the two anchors around it (the end two outside them)."""
    m = _depth_metric(wordlines, c_fin)
    pts = [(_depth_metric(wl, c_fin), table[c_key].clk_dout) for wl, table in _DEPTH_ANCHORS]
    i = next((k for k in range(1, len(pts) - 1) if m <= pts[k][0]), len(pts) - 1)
    (m0, d0), (m1, d1) = pts[i - 1], pts[i]
    return d0 + (d1 - d0) * (m - m0) / (m1 - m0)


#: Width anchors: by corner, for each depth (word slots a side), ps at a table's columns.
_WidthAnchors = dict[str, tuple[tuple[int, tuple[float, ...]], ...]]
#: Columns a half, ``ceil(bits / 2)``, of the width anchors to 32 bits: 2, 8, 16 and 32 bits.
_WIDTH_COLUMNS = (1, 4, 8, 16)
#: CLK to DOUT, ps, that word width adds to a 2-bit macro, by corner and word
#: slots a side, at `_WIDTH_COLUMNS`. Each is the far column of `characterize`'s
#: reduced netlist with distributed wordline and M5 riser RC (``wire_model="rc"``),
#: at 20 ps slew and 2 fF, less the same netlist at 2 bits (``docs/sram_6t.md``,
#: "Word width"). At 8 slots a side, 32 bits and over are simulated only to
#: interpolate between depths: no such macro routes.
_WIDTH_ANCHORS: _WidthAnchors = {
    "tt": (
        (8, (0.0, 33.2, 73.8, 113.2)),
        (64, (0.0, 36.5, 73.6, 119.8)),
        (256, (0.0, 36.2, 72.9, 117.3)),
    ),
    "ff": (
        (8, (0.0, 24.7, 55.5, 87.8)),
        (64, (0.0, 27.4, 55.5, 92.9)),
        (256, (0.0, 27.2, 55.1, 91.6)),
    ),
    "ss": (
        (8, (0.0, 49.0, 109.2, 161.1)),
        (64, (0.0, 53.5, 108.6, 170.4)),
        (256, (0.0, 53.3, 107.9, 165.7)),
    ),
}
#: Columns a half of the anchors from 34 to 64 bits.  Past 32 bits ``PRECHN``
#: has its strap, its tapered chain and its driver rows
#: (`periphery.PRECHN_ROWS_BITS`) and the netlist draws the spine's lines, so
#: the delay does not carry on from `_WIDTH_ANCHORS`' last column.
_STRAPPED_WIDTH_COLUMNS = (17, 32)
_STRAPPED_WIDTH_ANCHORS: _WidthAnchors = {
    "tt": (
        (8, (98.5, 148.6)),
        (64, (106.8, 171.1)),
        (256, (124.5, 189.8)),
    ),
    "ff": (
        (8, (73.9, 118.4)),
        (64, (80.6, 135.2)),
        (256, (99.5, 156.3)),
    ),
    "ss": (
        (8, (146.1, 206.3)),
        (64, (156.8, 238.8)),
        (256, (173.1, 253.3)),
    ),
}
#: Columns a half of the anchors past 64 bits: 66, 96 and 128 bits.  From 33
#: columns a stack draws its wordlines wide, waits 21 inverters for ``SAE``
#: and carries it on four risers (`periphery.WIDE_WORDLINE_BITS`): a table of
#: their own again.
_WIDE_WIDTH_COLUMNS = (33, 48, 64)
#: At 128 and 256 word slots a side, the depths the provider offers past 64
#: bits; a shallower macro takes the 128-slot row.  The 2-bit runs they are
#: taken from are 299.1, 221.2 and 427.0 ps (typical, fast, slow) at 128 slots
#: and `_WIDTH_ANCHORS`' own at 256.
_WIDE_WIDTH_ANCHORS: _WidthAnchors = {
    "tt": (
        (128, (172.4, 238.7, 315.9)),
        (256, (187.9, 256.2, 336.2)),
    ),
    "ff": (
        (128, (135.0, 191.5, 259.8)),
        (256, (151.7, 210.1, 282.1)),
    ),
    "ss": (
        (128, (241.4, 326.2, 422.3)),
        (256, (254.7, 341.7, 440.0)),
    ),
}


def _width_delay(wordlines: int, columns: int, c_key: str, c_fin: float) -> float:
    """CLK to DOUT that `columns` a half add over one: linear in columns
    within the table of the stack's kind (`_WIDTH_ANCHORS` to 16 columns,
    `_STRAPPED_WIDTH_ANCHORS` to 32, `_WIDE_WIDTH_ANCHORS` past them, its last
    two carried on), and in `_depth_metric` between the table's depths (held
    at the end ones outside them)."""
    if columns <= _WIDTH_COLUMNS[-1]:
        xs, anchors = _WIDTH_COLUMNS, _WIDTH_ANCHORS[c_key]
    elif columns <= _STRAPPED_WIDTH_COLUMNS[-1]:
        xs, anchors = _STRAPPED_WIDTH_COLUMNS, _STRAPPED_WIDTH_ANCHORS[c_key]
    else:
        xs, anchors = _WIDE_WIDTH_COLUMNS, _WIDE_WIDTH_ANCHORS[c_key]
    i = next((k for k in range(1, len(xs) - 1) if columns <= xs[k]), len(xs) - 1)

    def along(row: tuple[float, ...]) -> float:
        frac = (columns - xs[i - 1]) / (xs[i] - xs[i - 1])
        return row[i - 1] + (row[i] - row[i - 1]) * frac

    pts = [(_depth_metric(wl, c_fin), along(row)) for wl, row in anchors]
    m = _depth_metric(wordlines, c_fin)
    if m <= pts[0][0]:
        return pts[0][1]
    j = next((k for k in range(1, len(pts)) if m <= pts[k][0]), None)
    if j is None:
        return pts[-1][1]
    (m0, d0), (m1, d1) = pts[j - 1], pts[j]
    return d0 + (d1 - d0) * (m - m0) / (m1 - m0)


def estimate_timing(spec: MacroSpec, corner: str = "tt") -> SramCornerTiming:
    """Analytical shape-scaled 2D NLDM timing + mode-conditional power for ``spec``.

    Anchored to the BSIM-CMG 107 drawn-replica macro benches in
    ``docs/sram_6t.md`` (``64x2``: ``230/172/324 ps``; ``512x2``:
    ``262.5/195.3/373.0 ps``; ``1024x2``: ``287.6/212.4/411.1 ps``;
    ``2048x2``: ``324.1/235.9/469.3 ps`` at 20 ps slew, 2 fF load), piecewise
    in ``wordlines`` (M2 bitline RC + predecode stages) between them.  Word
    width adds the reduced-netlist SPICE delay of the far column, with the
    wordline and M5 riser RC (`_WIDTH_ANCHORS`); output-latch drive across
    ``[0.5, 2.0, 8.0, 32.0] fF`` and clock input slew set the table around
    that point.  100% ``gdstk``-free.
    """
    c_key = normalize_corner(corner)
    c_spec = SRAM_CORNERS[c_key]
    d_scale = _CORNER_DELAY_SCALE[c_key]
    rc_scale = _CORNER_RC_SCALE[c_key]
    leak_scale = _CORNER_LEAK_SCALE[c_key]
    vdd = c_spec.voltage
    vdd2 = vdd * vdd
    c_fin = spec.model.c_fin_fF

    # ── 1. Depth-scaled 2-bit baseline, piecewise between the bench anchors ──
    clk_q_b2_raw = _anchored_clk_dout(spec.wordlines, c_key, c_fin)

    # ── 2. Word width, from the reduced-netlist SPICE width anchors ───────────
    h = len(spec.halves["U"])  # ceil(bits / 2)
    dh = h - 1
    stack_um = dh * COLUMN_UM  # M5 SAE/WRENA risers across the stack
    dout_um = h * COLUMN_UM  # the far column's DOUT riser
    r_dout_ohm = OHM_PER_UM["M5"] * dout_um
    c_dout_wire_ff = dout_um * _CAP_M5_FF_PER_UM

    # Output latch 3-fin tristate effective drive resistance (ps/fF).
    r_out_rise = 5.4 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale
    r_out_fall = 5.0 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale

    clk_q_nom_raw = clk_q_b2_raw + _width_delay(spec.wordlines, h, c_key, c_fin)

    # ── 3. 2D (3 slews x 4 loads) NLDM delay & 20–80% transition tables ───────
    slew_sens = 0.18 * d_scale
    clk_q_rise = tuple(
        tuple(
            round(
                MARGIN
                * (clk_q_nom_raw + slew_sens * (s - 20.0) + r_out_rise * (load - 2.0)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    clk_q_fall = tuple(
        tuple(
            round(
                MARGIN
                * (
                    0.97 * clk_q_nom_raw
                    + slew_sens * (s - 20.0)
                    + r_out_fall * (load - 2.0)
                ),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    slew_rise = tuple(
        tuple(
            round(
                MARGIN
                * (11.5 * d_scale + 0.06 * s + 1.45 * r_out_rise * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    slew_fall = tuple(
        tuple(
            round(
                MARGIN
                * (10.5 * d_scale + 0.06 * s + 1.45 * r_out_fall * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )

    # ── 4. Min period, min pulse widths, setup & hold ─────────────────────────
    _, c_bl_ff = _bitline_cap_ff(spec.wordlines, c_fin)
    # Full self-timed access + bitline precharge recovery + write-margin guard.
    prech_recover_raw = (68.0 + 1.15 * spec.wordlines + 0.35 * spec.bits) * d_scale
    # Write pulse also scales with M5 WRENA riser RC across the stack.
    c_wrena_stack_ff = stack_um * _CAP_M5_FF_PER_UM + dh * WRENAN_FINS_PER_BIT * c_fin
    wrena_rc_ps = 0.5 * OHM_PER_UM["M5"] * stack_um * c_wrena_stack_ff / 1000.0 * rc_scale
    min_period_raw = max(
        clk_q_nom_raw * 1.18 + prech_recover_raw + 0.5 * wrena_rc_ps,
        300.0 * d_scale,
    )
    min_period_ps = round(MARGIN * min_period_raw, 2)
    # Edge-triggered controller: CLK high sets REQ; CLK low arms ARMED & opens CEB latch.
    # CLK also stays high until PN is low, which keeps the access latches shut.
    min_pulse_width_high_ps = round(
        max(
            min(0.35 * min_period_ps, max(65.0 * d_scale * MARGIN, 0.20 * min_period_ps)),
            MARGIN * clk_to_pn_ps(spec, c_key),
        ),
        2,
    )
    min_pulse_width_low_ps = round(min(0.35 * min_period_ps, max(72.0 * d_scale * MARGIN, 0.22 * min_period_ps)), 2)

    # Setup & hold per pin class.  The access latches (ADDR, WEB, DIN) shut
    # on the row's buffered ``LCK``: an input has to hold until the last of
    # them has.  The runs' wires are the typical ones at every corner, so the
    # fast corner's get no credit for being quicker.
    latch_close_ps = _LATCH_CLOSE_PS[c_key] + _LATCH_WIRE_FACTOR * latch_clock_wire_ps(spec) * max(1.0, rc_scale)
    addr_decode_extra = 2.0 * max(0, spec.upper_bits - 2) * d_scale
    setup_ps = {
        "CEB": round(MARGIN * 28.0 * d_scale, 2),
        "WEB": round(MARGIN * 30.0 * d_scale, 2),
        "ADDR": round(MARGIN * (30.0 * d_scale + addr_decode_extra), 2),
        "DIN": round(MARGIN * 28.0 * d_scale, 2),
    }
    hold_ps = {
        "CEB": round(MARGIN * ENABLE_HOLD * d_scale, 2),
        "WEB": round(MARGIN * latch_close_ps, 2),
        "ADDR": round(MARGIN * latch_close_ps, 2),
        "DIN": round(MARGIN * latch_close_ps, 2),
    }

    # ── 5. Pin capacitances (fF): transistor gates + control-end M4/M5 wire ──
    devs = macro_devices(spec)
    clk_fins = sum(d.fins for d in devs if d.gate == "CLK")
    ctrl_w_um = spec.control_width_nm / 1000.0
    total_latches = 2 + spec.address_bits + spec.bits
    ctrl_h_um = 5.0 + 0.14 * spec.bits + 0.025 * spec.wordlines
    # CLK feeds enable latch + controller CLKB + M4/M5 trunk scaling with width & latch count.
    clk_cap = round(
        clk_fins * c_fin
        + (ctrl_w_um + 0.55 * ctrl_h_um) * _CAP_M4_FF_PER_UM
        + 0.03 * total_latches,
        3,
    )
    latch_d_cap = 6.0 * c_fin  # RomAddressLatch D input gate load
    input_caps_ff = {
        "CLK": clk_cap,
        "CEB": round(latch_d_cap + (0.35 * ctrl_w_um + 0.5) * _CAP_M4_FF_PER_UM, 3),
        "WEB": round(latch_d_cap + (0.45 * ctrl_w_um + 0.5) * _CAP_M4_FF_PER_UM, 3),
        "ADDR": round(latch_d_cap + (0.55 * ctrl_w_um + 0.8) * _CAP_M4_FF_PER_UM, 3),
        "DIN": round(
            latch_d_cap + (0.45 * ctrl_w_um + 0.15 * ctrl_h_um) * _CAP_M4_FF_PER_UM, 3
        ),
    }

    max_slew = max(slew_rise[-1][-1], slew_fall[-1][-1])
    max_capacitance_ff = 64.0
    max_transition_ps = round(max(250.0, 1.35 * max_slew), 2)

    # ── 6. Analytical mode-conditional dynamic energy (pJ) & leakage (nW) ────
    # Idle (CEB=1): only CLK pin, enable latch clock, and CLKB NAND2 input switch.
    c_idle_ff = clk_cap + 3.2 + 0.04 * spec.bits + 0.02 * spec.wordlines
    e_idle_fj = 1.15 * c_idle_ff * vdd2

    # Shared periphery switching per active access (controller, PRECHN, decode, WLs, replica).
    prechn_fins = sum(d.fins for d in devs if d.gate == "PRECHN")
    c_prechn_ff = prechn_fins * c_fin + (spec.bits + 1) * 1.2 * c_fin + (ctrl_w_um + 2.0 * dout_um) * _CAP_M5_FF_PER_UM
    if spec.prechn_fingers:
        # The chain past the controller's one inverter, gates and
        # drains, and the strap beside each of the four lines up the stacks.
        chain_fins = (sum(spec.prechn_fingers) - spec.control_fingers) * FINGER_FINS
        strap_ff_per_um = m3_line_ff_per_um(spec.prechn_m3_nm) - m3_line_ff_per_um(PRECHN_M3_NM)
        c_prechn_ff += chain_fins * (1.0 + _DIFFUSION_RATIO) * c_fin + 4.0 * dout_um * strap_ff_per_um
    # The access latches' clock, once an access (``CLKB`` is gated by the
    # enable, so not when idle): ``LCK`` and each row's ``CK`` and ``CKP``,
    # their gates, their drivers' drains and their wires.
    latch_clock_fins = sum(
        d.fins * (1.0 if net == d.gate else _DIFFUSION_RATIO)
        for d in devs
        for net in (d.gate, d.drain, d.source)
        if net == "LCK" or _LATCH_CLOCK_NET_RE.fullmatch(net)
    )
    latch_clock_wire_ff = spec.lck_wire[1] + 2.0 * sum(ff for row in spec.latch_rows for _, ff in latch_track_rc(row).values())
    c_latch_clock_ff = latch_clock_fins * c_fin + latch_clock_wire_ff
    c_ctrl_ff = 22.0 * 8.0 * c_fin + 1.5 * ctrl_w_um * _CAP_M4_FF_PER_UM + c_latch_clock_ff
    c_decode_ff = (
        0.5 * spec.address_bits * (input_caps_ff["ADDR"] + 12.0 * c_fin)
        + 4.0 * spec.slices * 8.0 * c_fin
        + (SELECT_FINS_PER_BIT * spec.bits * 2.0) * c_fin
        + (2.0 * dout_um * _CAP_M5_FF_PER_UM)
    )
    # Active cycle asserts 1 WL in upper half + 1 WL in lower half (on the selected side) + replica WL.
    c_wl_active_ff = 2.0 * spec.wordline_load_ff + 0.6 * spec.wordline_load_ff
    c_replica_ff = c_bl_ff + 1.5
    c_shared_active_ff = c_ctrl_ff + c_prechn_ff + c_decode_ff + c_wl_active_ff + c_replica_ff

    # Output latch + M5 DOUT internal toggle energy (per bit, excluding external C_load).
    c_ol_int_ff = 24.0 * c_fin + c_dout_wire_ff
    dout_toggle_fj = round(0.5 * c_ol_int_ff * vdd2, 4)

    # Read mode (!CEB & WEB): SAE + sense amp + partial bitline swing (~0.45*Vdd) + recovery.
    c_sae_total_ff = (SAE_FINS_PER_BIT * spec.bits + sum(spec.sae_fingers) * 8.0) * c_fin + 2.0 * stack_um * _CAP_M5_FF_PER_UM
    c_col_read_ff = 0.45 * c_bl_ff + 36.0 * c_fin
    e_read_fj = e_idle_fj + 1.15 * (
        (c_shared_active_ff + c_sae_total_ff) * vdd2 + spec.bits * c_col_read_ff * vdd2
    )

    # Write mode (!CEB & !WEB): WRENA/WRENAN + DIN latches + full-swing BL pull-down & precharge + cell flip.
    c_wr_ctrl_ff = (
        (WRENA_FINS_PER_BIT + WRENAN_FINS_PER_BIT) * spec.bits * c_fin
        + 2.0 * stack_um * _CAP_M5_FF_PER_UM
        + 0.5 * spec.bits * (input_caps_ff["DIN"] + 14.0 * c_fin + dout_um * _CAP_M5_FF_PER_UM)
    )
    c_col_write_ff = 1.10 * c_bl_ff + 48.0 * c_fin + 12.0 * c_fin  # full BL swing + write drv + 6T cell flip
    e_write_fj = e_idle_fj + 1.15 * (
        (c_shared_active_ff + c_wr_ctrl_ff) * vdd2 + spec.bits * c_col_write_ff * vdd2
    )
    # Guarantee strict idle < read < write even on minimal 32x2 shapes.
    if e_write_fj <= e_read_fj * 1.05:
        e_write_fj = e_read_fj * 1.12

    mode_energy_pj = {
        "idle": round(e_idle_fj / 1000.0, 6),
        "read": round(e_read_fj / 1000.0, 6),
        "write": round(e_write_fj / 1000.0, 6),
    }

    # Static leakage (nW): exact bitcell SRAM-Vt fins + spine/cap/dummy + periphery RVT fins.
    array_sram_fins = (spec.words * (spec.bits + 1)) * _BITCELL_FINS
    column_rvt_fins = (spec.bits + 1) * (_SPINE_FINS + _COL_CAP_DUMMY_FINS)
    periph_rvt_fins = sum(d.fins for d in devs)
    leakage_tt_nw = (
        array_sram_fins * _SRAM_LEAK_NW_PER_FIN
        + (column_rvt_fins + periph_rvt_fins) * _RVT_LEAK_NW_PER_FIN
    )
    leakage_nw = round(leakage_tt_nw * leak_scale, 3)

    return SramCornerTiming(
        corner=c_key,
        clk_q_rise=clk_q_rise,
        clk_q_fall=clk_q_fall,
        slew_rise=slew_rise,
        slew_fall=slew_fall,
        min_period_ps=min_period_ps,
        min_pulse_width_high_ps=min_pulse_width_high_ps,
        min_pulse_width_low_ps=min_pulse_width_low_ps,
        setup_ps=setup_ps,
        hold_ps=hold_ps,
        input_caps_ff=input_caps_ff,
        max_capacitance_ff=max_capacitance_ff,
        max_transition_ps=max_transition_ps,
        leakage_nw=leakage_nw,
        mode_energy_pj=mode_energy_pj,
        dout_toggle_fj=dout_toggle_fj,
        source="estimate",
        provenance={
            "model": "chipforge_asap7.sram6t.views.estimate_timing",
            "margin": MARGIN,
            "wordlines": spec.wordlines,
            "bits": spec.bits,
            "halves_upper": h,
        },
    )


def macro_liberty(
    spec: MacroSpec,
    corner: str,
    area_um2: float,
    timing: SramCornerTiming | None = None,
) -> str:
    """Render OpenSTA-clean 2D NLDM + power Liberty for ``spec`` at ``corner``.

    100% ``gdstk``-free: uses ``timing`` when supplied (e.g. from a BSIM-CMG 107
    SPICE characterization report) and otherwise falls back to
    :func:`estimate_timing`.
    """
    c_key = normalize_corner(corner)
    t = timing if timing is not None else estimate_timing(spec, c_key)
    if t.corner != c_key:
        raise ValueError(
            f"timing corner {t.corner!r} does not match requested corner {c_key!r}"
        )
    return render_sram_liberty(
        cell_name=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        address_bits=spec.address_bits,
        area_um2=area_um2,
        timing=t,
    )


def write_views(
    spec: MacroSpec,
    out: Path,
    cells: Any = None,
    timing_report: Path | Mapping[str, Any] | None = None,
    *,
    characterize: bool = False,
    corners: Sequence[str] = ("tt", "ff", "ss"),
    wire_model: Literal["rc", "bench", "none"] | None = None,
    characterize_jobs: int = 4,
) -> dict[str, Path]:
    """Draw `spec` and write its views into `out`: ``<name>.gds``, ``.cdl``,
    ``.lef``, ``.v``, ``<name>_<corner>.lib`` for each corner, and
    ``manifest.json`` (plus ``<name>_timing.json`` when ``characterize=True``)."""
    import gdstk

    from .cells import load_cells
    from .macro import build_macro

    if characterize and timing_report is not None:
        raise ValueError("characterize=True cannot be combined with timing_report")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = spec.name

    timing_path: Path | None = None
    if characterize:
        from .characterize import characterize_macro

        spice_timings = characterize_macro(
            spec,
            corners=corners,
            wire_model=wire_model,
            jobs=characterize_jobs,
        )
        sample_prov = next(iter(spice_timings.values())).provenance
        timing_path = save_sram_timing_report(
            out / f"{name}_timing.json",
            cell_name=name,
            family="sram6t",
            words=spec.words,
            bits=spec.bits,
            corners=spice_timings,
            provenance={
                "osdi_sha256": sample_prov.get("osdi_sha256"),
                "spec": sample_prov.get("spec"),
                "reduction_stats": sample_prov.get("reduction_stats"),
            },
        )
        timing_report = timing_path

    measured = (
        load_sram_timing_report(timing_report, expected_cell=name)
        if timing_report is not None
        else {}
    )
    cells = cells or load_cells()
    macro = build_macro(spec, cells)
    library = gdstk.Library(
        name, unit=cells.library.unit, precision=cells.library.precision
    )
    for c in [macro.cell, *macro.cell.dependencies(True)]:
        library.add(c)
    paths: dict[str, Path] = {
        "gds": out / f"{name}.gds",
        "cdl": out / f"{name}.cdl",
        "lef": out / f"{name}.lef",
        "v": out / f"{name}.v",
    }
    if timing_path is not None:
        paths["timing"] = timing_path
    library.write_gds(str(paths["gds"]))
    paths["cdl"].write_text(macro.netlist)
    paths["lef"].write_text(macro_lef(spec, macro))
    paths["v"].write_text(macro_verilog(spec))

    area_um2 = macro.width * macro.height
    timings: dict[str, SramCornerTiming] = {}
    for corner in CORNERS:
        t = measured.get(corner) or estimate_timing(spec, corner)
        timings[corner] = t
        paths[corner] = out / f"{name}_{corner}.lib"
        paths[corner].write_text(macro_liberty(spec, corner, area_um2, timing=t))

    artifacts: dict[str, Any] = {
        "gds": paths["gds"].name,
        "cdl": paths["cdl"].name,
        "lef": paths["lef"].name,
        "verilog": paths["v"].name,
        "liberty": {c: paths[c].name for c in CORNERS},
    }
    if timing_path is not None:
        artifacts["timing"] = timing_path.name

    manifest = build_sram_manifest(
        top_cell=name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        address_bits=spec.address_bits,
        wordlines=spec.wordlines,
        width_um=macro.width,
        height_um=macro.height,
        area_um2=area_um2,
        timings=timings,
        artifacts=artifacts,
        timing_qualified=False,
    )
    paths["manifest"] = write_sram_manifest(out / "manifest.json", manifest)
    assert tuple(macro.pins) == tuple(macro_pins(spec))
    return paths


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Draw a split-6T 1RW macro and write its views."
    )
    parser.add_argument(
        "--wordlines",
        type=int,
        default=32,
        help="4, 8, 16, 32, 64, 128, or 256 word slots per side (8*wordlines words total)",
    )
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--timing",
        type=Path,
        default=None,
        help="Optional chipforge_asap7.sram_timing.v1 JSON report for Liberty views",
    )
    parser.add_argument(
        "--characterize",
        action="store_true",
        help="Run reduced-netlist BSIM-CMG 107 SPICE Liberty characterization into <out>/<name>_timing.json",
    )
    parser.add_argument(
        "--corners",
        nargs="+",
        default=list(SRAM_CORNERS),
        help="PVT corners for --characterize (default: tt ff ss)",
    )
    parser.add_argument(
        "--wire-model",
        choices=("rc", "bench"),
        default="rc",
        help="Interconnect parasitic model for --characterize (default: rc)",
    )
    parser.add_argument(
        "--characterize-jobs",
        type=int,
        default=4,
        help="Parallel ngspice worker threads for --characterize (default: 4)",
    )
    args = parser.parse_args(argv)
    if args.characterize and args.timing is not None:
        parser.error("--characterize cannot be combined with --timing")
    for kind, path in write_views(
        MacroSpec(args.wordlines, args.bits),
        args.output_dir,
        timing_report=args.timing,
        characterize=args.characterize,
        corners=args.corners,
        wire_model=args.wire_model,
        characterize_jobs=args.characterize_jobs,
    ).items():
        print(f"{kind:>8}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
