"""The 1R1W macro's views for a flow: GDS, CDL, LEF, Verilog, Liberty, and
``manifest.json``.

`macro_lef` abstracts the drawn macro (`macro.build_macro`).  The inputs and
every ``DOUT[i]`` are M4 bars ending at the right edge; each pin is the
bar's last `PIN_DEPTH` at the edge, so a router reaches it from outside, as
fakeram7's are.  M1-M4 are blocked over the whole footprint and M5 where it
is drawn, so M5 crosses the macro between its lines and M6 and up route
over it.  ``VDD`` and ``VSS`` are the four M5 straps the macro's full
height.  (A pin as long as its bar let the router end wires deep inside the
macro, within M4's end-of-line keepout of the macro's other M4.)

The flow's names use square brackets (``WADDR[3]``), as a gate netlist and
DEF name them; the layout and CDL keep the compiler's angle brackets
(``WADDR<3>``), which LVS against a flow's netlist has to map.

`estimate_timing` and `macro_liberty` are 100% ``gdstk``-free: they emit
OpenSTA-clean 2D NLDM timing + 4-mode dynamic/leakage power Liberty via
:mod:`chipforge_asap7.sram_liberty`, either from an analytical shape-scaled
model anchored to ``docs/sram_1r1w.md`` (``128x2`` macro bench and ``128x28``
hold bench across TT/FF/SS) or from a measured
``chipforge_asap7.sram_timing.v1`` SPICE report (``--timing``).

Units are um unless named.
"""

from __future__ import annotations

import math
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
from .array import MUX_ROWS
from .periphery import (
    COLUMN_UM,
    SELECT_FINS_PER_BIT,
    WORDLINE_FF_PER_CELL,
    MacroSpec,
    macro_devices,
    macro_pins,
)

__all__ = [
    "CORNERS",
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
#: Signal pins: M4, each the last this much of its bar at the right edge, um.
PIN_LAYER, PIN_DEPTH = "M4", 0.024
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
    layer_of = {LAYERS[n]["layer"]: n for n in (PIN_LAYER, *EXACT)}
    drawn = {n: _boxes(cell, n) for n in (PIN_LAYER, *EXACT)}

    def rect(r: tuple[float, float, float, float]) -> str:
        return f"      RECT {r[0] - x0:.4f} {r[1] - y0:.4f} {r[2] - x0:.4f} {r[3] - y0:.4f} ;"

    labels: dict[str, list[tuple[str, float, float]]] = {}
    for lb in cell.labels:
        if lb.layer in layer_of:
            labels.setdefault(lb.text, []).append((layer_of[lb.layer], *map(float, lb.origin)))
    pins, used = [], set()
    for pin in macro.pins:
        if pin not in labels:
            raise ValueError(f"{spec.name}: no label for pin {pin}")
        shapes: dict[str, list] = {}
        for metal, px, py in labels[pin]:
            hits = [r for r in drawn[metal] if r[0] <= px <= r[2] and r[1] <= py <= r[3]]
            if not hits:
                raise ValueError(f"{spec.name}: no {metal} under pin {pin}'s label at ({px}, {py})")
            # The longest shape under the label: the pin's bar, not a via pad on it.
            best = max(hits, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
            used.add((metal, best))
            if metal == PIN_LAYER:  # its end at the edge, under the M4 blockage
                end = best[2]
                while more := [r[2] for r in drawn[metal] if r[0] <= end + 1e-4 < r[2] and r[1] < py < r[3]]:
                    end = max(more)  # the M4 that carries the bar on to the right
                if end < x1 - 1e-4:
                    raise ValueError(f"{spec.name}: pin {pin}'s {metal} ends {x1 - end:.3f} um short of the edge")
                best = (x1 - PIN_DEPTH, best[1], x1, best[3])
            shapes.setdefault(metal, []).append(best)
        direction, use = _direction(pin)
        pins += [f"  PIN {flow_name(pin)}", f"    DIRECTION {direction} ;", f"    USE {use} ;"]
        if use != "SIGNAL":
            pins.append("    SHAPE ABUTMENT ;")
        pins.append("    PORT")
        for metal, rs in shapes.items():
            pins += [f"      LAYER {metal} ;", *(rect(r) for r in sorted(set(rs)))]
        pins += ["    END", f"  END {flow_name(pin)}"]
    obs = ["  OBS"]
    for layer in COVERED:
        obs += [f"    LAYER {layer} ;", rect((x0, y0, x1, y1))]
    for layer in EXACT:
        rs = [r for r in drawn[layer] if (layer, r) not in used]
        if rs:
            obs += [f"    LAYER {layer} ;", *(rect(r) for r in rs)]
    obs.append("  END")
    name = spec.name
    return "\n".join([
        "VERSION 5.8 ;", 'BUSBITCHARS "[]" ;', 'DIVIDERCHAR "/" ;', "",
        f"MACRO {name}", "  CLASS BLOCK ;", f"  FOREIGN {name} {x0:.4f} {y0:.4f} ;", "  ORIGIN 0 0 ;",
        f"  SIZE {x1 - x0:.4f} BY {y1 - y0:.4f} ;", "  SYMMETRY X Y ;",
        *pins, *obs, f"END {name}", "", "END LIBRARY", "",
    ])  # fmt: skip


def macro_verilog(spec: MacroSpec) -> str:
    """A behavioural model: each port acts at ``CLK`` rising when enabled
    (active low); ``DOUT`` holds the last word read.  A read of the word
    written in the same cycle returns X, as the macro's does."""
    a, b, n = spec.address_bits, spec.bits, spec.name
    return f"""// {n}: ASAP7 8T 1R1W SRAM, {spec.words} words x {b} bits (chipforge_asap7.sram1r1w).
// Behavioural model, no timing.
module {n} (
    input  wire          CLK,
    input  wire          WEB,
    input  wire [{a - 1}:0]  WADDR,
    input  wire [{b - 1}:0]  DIN,
    input  wire          REB,
    input  wire [{a - 1}:0]  RADDR,
    output reg  [{b - 1}:0]  DOUT
);
    reg [{b - 1}:0] mem [0:{spec.words - 1}];
    always @(posedge CLK) begin
        if (!REB)
            DOUT <= (!WEB && WADDR == RADDR) ? {{{b}{{1'bx}}}} : mem[RADDR];
        if (!WEB)
            mem[WADDR] <= DIN;
    end
endmodule
"""


# ── Analytical timing, power & Liberty ────────────────────────────────────────


@dataclass(frozen=True)
class CornerTiming:
    """One corner's bench-anchor timing, ps (backwards-compatible summary)."""

    library: str
    clk_dout: float  # CLK rising to DOUT, benched at 128x2
    period: float  # min period estimate, ps (strictly monotonic ff < tt < ss)
    hold: float  # access latches' hold to CLK rising, benched at 128x28
    slew: float = 30.0


#: From the bench tables in ``docs/sram_1r1w.md`` (128x2 read & 128x28 hold).
CORNERS: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 272.0, 500.0, 15.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 201.0, 380.0, 10.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 390.0, 750.0, 25.0, 45.0),
}
#: Margin on every analytical estimate.
MARGIN = 1.25
#: Legacy nominal pin capacitances, fF.
INPUT_CAP, CLK_CAP = 0.8, 4.0
SETUP = 30.0
#: ``WEB`` and ``REB`` are latched on ``CLK`` itself (closing as it rises).
ENABLE_HOLD = 20.0

#: ASAP7 BSIM-CMG 107 corner ratios anchored to the 128x2 macro bench.
_CORNER_DELAY_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 201.0 / 272.0,
    "ss": 390.0 / 272.0,
}
_CORNER_RC_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 0.85,
    "ss": 1.25,
}
_CORNER_LEAK_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 0.33,
    "ss": 33.0,
}
#: Read-port hold bench anchors at 128x28 (``docs/sram_1r1w.md``, raw ps).
_READ_HOLD_BENCH_PS: dict[str, float] = {"tt": 10.0, "ff": 5.0, "ss": 20.0}
#: Analytical TT (0.70V, 25C) BSIM-CMG off-leakage per fin, in nW/fin.
_RVT_LEAK_NW_PER_FIN = 8.5e-3
_SRAM_LEAK_NW_PER_FIN = 4.25e-3
#: Transistors per 8T bitcell (14 SRAM-Vt fins) and write/read IO blocks (182 + 252 RVT fins).
_BITCELL_8T_FINS = 14
_IO_WRITE_FINS = 182
_IO_READ_FINS = 252
#: Wire capacitance per micron (FasterCap calibrated ASAP7 stack, fF/um).
_CAP_M2_FF_PER_UM = 0.200
_CAP_M4_FF_PER_UM = 0.159
_CAP_M5_FF_PER_UM = 0.135
_DIFFUSION_RATIO = 0.59


def _array_bitlines(spec: MacroSpec, c_fin: float) -> tuple[float, float, float]:
    """Return ``(bl_um, c_wbl_ff, c_rbl_ff)`` for one 8T column's bitlines."""
    pitch = spec.tap_pitch or math.gcd(spec.wordlines, 16)
    taps = spec.wordlines // pitch
    bl_um = spec.wordlines * 0.108 + taps * 0.216 + 0.216
    cell_diff_ff = spec.wordlines * 2.0 * _DIFFUSION_RATIO * c_fin
    c_wbl_ff = bl_um * _CAP_M2_FF_PER_UM + cell_diff_ff
    c_rbl_ff = bl_um * _CAP_M4_FF_PER_UM + cell_diff_ff
    return bl_um, c_wbl_ff, c_rbl_ff


def estimate_timing(spec: MacroSpec, corner: str = "tt") -> SramCornerTiming:
    """Analytical shape-scaled 2D NLDM timing + 4-mode power for ``spec``.

    Anchored to ``docs/sram_1r1w.md`` (``128x2`` macro bench: ``272/201/390 ps``;
    ``128x28`` hold bench: ``15/10/25 ps`` write, ``10/5/20 ps`` read), scaling
    with ``wordlines`` (``16``/``32``) and ``bits`` (``2..28``), with 4-mode
    ``CLK`` power (``idle < read < write < rw``), 8T bitcell + periphery
    leakage, and strictly monotonic ``ff < tt < ss`` ``min_period``.
    100% ``gdstk``-free.
    """
    c_key = normalize_corner(corner)
    c_spec = SRAM_CORNERS[c_key]
    d_scale = _CORNER_DELAY_SCALE[c_key]
    rc_scale = _CORNER_RC_SCALE[c_key]
    leak_scale = _CORNER_LEAK_SCALE[c_key]
    vdd = c_spec.voltage
    vdd2 = vdd * vdd
    c_fin = spec.model.c_fin_fF

    # ── 1. Depth scaling relative to 128x2 (wordlines=32, bits=2) anchor ─────
    ref_spec = MacroSpec(32, 2)
    bl_um, c_wbl_ff, c_rbl_ff = _array_bitlines(spec, c_fin)
    ref_bl_um, _, ref_c_rbl_ff = _array_bitlines(ref_spec, c_fin)

    rbl_rc_ps = 0.5 * OHM_PER_UM["M4"] * bl_um * c_rbl_ff / 1000.0
    ref_rbl_rc_ps = 0.5 * OHM_PER_UM["M4"] * ref_bl_um * ref_c_rbl_ff / 1000.0
    delta_rbl_disch_ps = (c_rbl_ff - ref_c_rbl_ff) * 5.8 * d_scale + (rbl_rc_ps - ref_rbl_rc_ps) * rc_scale
    b_stages_wl = len(MacroSpec(spec.wordlines, 2).b_fingers) - len(ref_spec.b_fingers)
    delta_depth_ps = delta_rbl_disch_ps + b_stages_wl * 6.5 * d_scale
    clk_q_b2_raw = CORNERS[c_key].clk_dout + delta_depth_ps

    # ── 2. Word-width scaling (RWL M5 RC, sae M5 riser, buffer stages) ───────
    h = len(spec.halves["U"])  # ceil(bits / 2); upper half also carries replica column
    dh = h - 1
    b2_spec = MacroSpec(spec.wordlines, 2)

    # Upper half wordline spans (h + 1) columns (data + replica) of height 2.376 um each.
    rwl_um = (h + 1) * COLUMN_UM
    rwl_um_ref = 2.0 * COLUMN_UM
    c_rwl_ff = WORDLINE_FF_PER_CELL * (h + 1) * MUX_ROWS
    c_rwl_ref_ff = WORDLINE_FF_PER_CELL * 2 * MUX_ROWS
    rwl_rc_ps = 0.5 * OHM_PER_UM["M5"] * rwl_um * c_rwl_ff / 1000.0
    rwl_rc_ref_ps = 0.5 * OHM_PER_UM["M5"] * rwl_um_ref * c_rwl_ref_ff / 1000.0
    delta_rwl_rc_ps = max(0.0, rwl_rc_ps - rwl_rc_ref_ps) * rc_scale

    # Vertical M5 sae trunk across dh stacked columns.
    stack_um = dh * COLUMN_UM
    c_sae_stack_ff = stack_um * _CAP_M5_FF_PER_UM + dh * 18.0 * c_fin
    sae_rc_ps = 0.5 * OHM_PER_UM["M5"] * stack_um * c_sae_stack_ff / 1000.0 * rc_scale

    # Smooth logical-effort buffer depth for B[j] relative to 2-bit macro.
    b_fanout_ratio = max(1.0, spec.b_fingers[-1] / b2_spec.b_fingers[-1])
    delta_buf_ps = math.log(b_fanout_ratio, 4.0) * 9.0 * d_scale
    # Control-end routing and select fanout growth with bits.
    delta_bits_ps = 0.55 * (spec.bits - 2) * d_scale

    # DOUT exits each column on M4 directly to the right edge (short bar ~0.6 um).
    dout_bar_um = 0.65
    r_dout_ohm = OHM_PER_UM["M4"] * dout_bar_um
    c_dout_wire_ff = dout_bar_um * _CAP_M4_FF_PER_UM
    # 2-finger 3-fin tristate output latch (2x wider than sram6t -> ~3.2 ps/fF at TT).
    r_out_rise = 3.2 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale
    r_out_fall = 2.9 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale

    clk_q_nom_raw = clk_q_b2_raw + delta_rwl_rc_ps + sae_rc_ps + delta_buf_ps + delta_bits_ps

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
                * (10.5 * d_scale + 0.06 * s + 1.45 * r_out_rise * (load + c_dout_wire_ff)),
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
                * (9.5 * d_scale + 0.06 * s + 1.45 * r_out_fall * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )

    # ── 4. Min period, min pulse widths, setup & hold ─────────────────────────
    # Write wordline (WWL) runs on M3 across (h + 1) columns.
    wwl_rc_ps = 0.5 * OHM_PER_UM["M3"] * rwl_um * c_rwl_ff / 1000.0 * rc_scale
    prech_recover_raw = (72.0 + 1.10 * spec.wordlines + 0.50 * spec.bits) * d_scale
    write_cycle_raw = (265.0 + 1.25 * spec.wordlines + 0.75 * spec.bits) * d_scale + wwl_rc_ps
    min_period_raw = max(
        clk_q_nom_raw * 1.15 + prech_recover_raw,
        write_cycle_raw + 0.5 * prech_recover_raw,
        360.0 * d_scale,
    )
    min_period_ps = round(MARGIN * min_period_raw, 2)
    min_pulse_width_high_ps = round(
        min(0.35 * min_period_ps, max(65.0 * d_scale * MARGIN, 0.20 * min_period_ps)),
        2,
    )
    min_pulse_width_low_ps = round(
        min(0.35 * min_period_ps, max(72.0 * d_scale * MARGIN, 0.22 * min_period_ps)),
        2,
    )

    # Setup & hold per pin class (anchored to docs/sram_1r1w.md hold bench at 128x28).
    w_hold_anchor = CORNERS[c_key].hold
    r_hold_anchor = _READ_HOLD_BENCH_PS[c_key]
    w_scale = 0.85 + 0.15 * min(spec.bits / 28.0, 1.5)
    addr_decode_extra = 2.0 * max(0, spec.upper_bits - 2) * d_scale
    setup_ps = {
        "WEB": round(MARGIN * SETUP * d_scale, 2),
        "REB": round(MARGIN * SETUP * d_scale, 2),
        "WADDR": round(MARGIN * (SETUP * d_scale + addr_decode_extra), 2),
        "RADDR": round(MARGIN * (SETUP * d_scale + addr_decode_extra), 2),
        "DIN": round(MARGIN * 28.0 * d_scale, 2),
    }
    hold_ps = {
        "WEB": round(MARGIN * ENABLE_HOLD * d_scale, 2),
        "REB": round(MARGIN * ENABLE_HOLD * d_scale, 2),
        "WADDR": round(MARGIN * w_hold_anchor * w_scale, 2),
        "RADDR": round(MARGIN * max(r_hold_anchor, 8.0 * d_scale), 2),
        "DIN": round(MARGIN * w_hold_anchor * w_scale, 2),
    }

    # ── 5. Pin capacitances (fF) ──────────────────────────────────────────────
    devs = macro_devices(spec)
    clk_fins = sum(d.fins for d in devs if d.gate == "CLK")
    ctrl_w_um = spec.control_width_nm / 1000.0
    total_latches = 2 + 2 * spec.address_bits + spec.bits
    ctrl_h_um = 6.5 + 0.18 * spec.bits + 0.03 * spec.wordlines
    # CLK drives dual enable latches + both W & R CLKB NAND2s + M4/M5 control-end trunk.
    clk_cap = round(
        clk_fins * c_fin
        + (ctrl_w_um + 0.60 * ctrl_h_um) * _CAP_M4_FF_PER_UM
        + 0.035 * total_latches,
        3,
    )
    latch_d_cap = 6.0 * c_fin
    input_caps_ff = {
        "CLK": clk_cap,
        "WEB": round(latch_d_cap + (0.40 * ctrl_w_um + 0.6) * _CAP_M4_FF_PER_UM, 3),
        "REB": round(latch_d_cap + (0.40 * ctrl_w_um + 0.6) * _CAP_M4_FF_PER_UM, 3),
        "WADDR": round(latch_d_cap + (0.55 * ctrl_w_um + 0.8) * _CAP_M4_FF_PER_UM, 3),
        "RADDR": round(latch_d_cap + (0.55 * ctrl_w_um + 0.8) * _CAP_M4_FF_PER_UM, 3),
        "DIN": round(
            latch_d_cap + (0.50 * ctrl_w_um + 0.15 * ctrl_h_um) * _CAP_M4_FF_PER_UM, 3
        ),
    }

    max_slew = max(slew_rise[-1][-1], slew_fall[-1][-1])
    max_capacitance_ff = 64.0
    max_transition_ps = round(max(250.0, 1.35 * max_slew), 2)

    # ── 6. Analytical 4-mode dynamic energy (pJ) & 8T leakage (nW) ───────────
    # Idle (REB=1 & WEB=1): CLK pin + dual enable latches + CLKB inputs only.
    c_idle_ff = clk_cap + 4.8 + 0.06 * spec.bits + 0.03 * spec.wordlines
    e_idle_fj = 1.15 * c_idle_ff * vdd2

    # Output latch + M4 DOUT bar internal toggle energy (per bit, excluding external C_load).
    c_ol_int_ff = 32.0 * c_fin + c_dout_wire_ff
    dout_toggle_fj = round(0.5 * c_ol_int_ff * vdd2, 4)

    # Read port active (!REB & WEB): read controller + read decode + RWL (both halves + replica) + RBL sense + sae.
    c_read_periph_ff = (
        22.0 * 8.0 * c_fin
        + 1.6 * ctrl_w_um * _CAP_M4_FF_PER_UM
        + 0.5 * spec.address_bits * (input_caps_ff["RADDR"] + 12.0 * c_fin)
        + 2.0 * spec.slices * 8.0 * c_fin
        + SELECT_FINS_PER_BIT * spec.bits * 2.0 * c_fin
        + (2.0 * spec.wordline_load_ff + WORDLINE_FF_PER_CELL * MUX_ROWS)  # U + L + replica RWL
        + (18.0 * spec.bits * c_fin + 2.0 * stack_um * _CAP_M5_FF_PER_UM)  # sae + rprechn
        + (c_rbl_ff + 2.0)  # replica bitline RBLR
    )
    c_col_read_ff = 0.45 * c_rbl_ff + 36.0 * c_fin
    e_read_delta_fj = 1.15 * (c_read_periph_ff + spec.bits * c_col_read_ff) * vdd2
    e_read_fj = e_idle_fj + e_read_delta_fj

    # Write port active (REB & !WEB): write controller + write decode + DIN latches + WWL + full-swing WBL/WBLN + 8T flip.
    c_write_periph_ff = (
        34.0 * 8.0 * c_fin  # write_delay=21 controller
        + 1.6 * ctrl_w_um * _CAP_M4_FF_PER_UM
        + 0.5 * spec.address_bits * (input_caps_ff["WADDR"] + 12.0 * c_fin)
        + 0.5 * spec.bits * (input_caps_ff["DIN"] + 14.0 * c_fin + stack_um * _CAP_M5_FF_PER_UM)
        + 2.0 * spec.slices * 8.0 * c_fin
        + SELECT_FINS_PER_BIT * spec.bits * 2.0 * c_fin
        + (2.0 * spec.wordline_load_ff + WORDLINE_FF_PER_CELL * MUX_ROWS)  # U + L + replica WWL
        + (18.0 * spec.bits * c_fin + 2.0 * stack_um * _CAP_M5_FF_PER_UM)  # wrena/wrenan/wprechn
    )
    c_col_write_ff = 1.15 * c_wbl_ff + 52.0 * c_fin + 14.0 * c_fin  # full BL swing + write drv + 8T cell flip
    e_write_delta_fj = 1.15 * (c_write_periph_ff + spec.bits * c_col_write_ff) * vdd2
    e_write_fj = e_idle_fj + e_write_delta_fj
    # Guarantee strict idle < read < write even on narrow 2-bit macros.
    if e_write_fj <= e_read_fj * 1.05:
        e_write_fj = e_read_fj * 1.12
        e_write_delta_fj = e_write_fj - e_idle_fj

    # Simultaneous Read + Write (!REB & !WEB): both independent ports active on one clock.
    e_rw_fj = e_idle_fj + 1.03 * (e_read_delta_fj + e_write_delta_fj)

    mode_energy_pj = {
        "idle": round(e_idle_fj / 1000.0, 6),
        "read": round(e_read_fj / 1000.0, 6),
        "write": round(e_write_fj / 1000.0, 6),
        "rw": round(e_rw_fj / 1000.0, 6),
    }

    # Static leakage (nW): exact 8T bitcell SRAM-Vt fins + write/read IO + periphery RVT fins.
    array_sram_fins = (spec.words * (spec.bits + 1)) * _BITCELL_8T_FINS
    io_rvt_fins = (spec.bits + 1) * (_IO_WRITE_FINS + _IO_READ_FINS)
    periph_rvt_fins = sum(d.fins for d in devs)
    leakage_tt_nw = (
        array_sram_fins * _SRAM_LEAK_NW_PER_FIN
        + (io_rvt_fins + periph_rvt_fins) * _RVT_LEAK_NW_PER_FIN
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
            "model": "chipforge_asap7.sram1r1w.views.estimate_timing",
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
    """Render OpenSTA-clean 2D NLDM + 4-mode power Liberty for ``spec`` at ``corner``.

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
        family="sram1r1w",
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
    wire_model: Literal["rc", "bench"] | None = None,
    characterize_jobs: int = 6,
) -> dict[str, Path]:
    """Draw `spec` and write its views into `out`: ``<name>.gds``, ``.cdl``,
    ``.lef``, ``.v``, ``<name>_<corner>.lib`` for each corner, and
    ``manifest.json`` (plus ``<name>_timing.json`` when ``characterize=True``)."""
    import gdstk

    from .cells import load_cell_library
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
            family="sram1r1w",
            words=spec.words,
            bits=spec.bits,
            corners=spice_timings,
            provenance={
                "characterizer": "chipforge_asap7.sram1r1w.characterize",
                "wire_model": sample_prov.get("wire_model", wire_model or "rc"),
                "osdi_sha256": sample_prov.get("osdi_sha256"),
            },
        )
        timing_report = timing_path

    measured = (
        load_sram_timing_report(timing_report, expected_cell=name)
        if timing_report is not None
        else {}
    )
    cells = cells or load_cell_library()
    macro = build_macro(spec, cells)
    library = gdstk.Library(name, unit=cells.library.unit, precision=cells.library.precision)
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
        family="sram1r1w",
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

    parser = argparse.ArgumentParser(description="Draw an 8T 1R1W macro and write its views.")
    parser.add_argument("--wordlines", type=int, default=32, help="16 or 32: 4 words each")
    parser.add_argument("--bits", type=int, default=16)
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
        default=6,
        help="Parallel ngspice worker threads for --characterize (default: 6)",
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
