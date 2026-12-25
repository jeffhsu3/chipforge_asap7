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
:mod:`chipforge_asap7.sram_liberty`, either from roadmap-wire reduced RC
runs with analytical constraints and slew/load scaling or from a measured
``chipforge_asap7.sram_timing.v1`` SPICE report (``--timing``).

Units are um unless named.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..devices.rom_wire import FITTED_OHM_PER_UM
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
from ..verification.stack import FITTED_CORNER, wire_ohm_per_um
from .array import MUX_ROWS
from .periphery import (
    COLUMN_UM,
    RANK_BITS,
    WIDE_WORDLINE_BITS,
    WIDE_WORDLINE_FF_PER_CELL,
    WORDLINE_FF_PER_CELL,
    MacroSpec,
    macro_devices,
    macro_pins,
)

__all__ = [
    "CORNERS",
    "MARGIN",
    "CornerTiming",
    "analytical_min_period_ps",
    "estimate_timing",
    "flow_name",
    "macro_lef",
    "macro_liberty",
    "macro_verilog",
    "minimum_period_ps",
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
    hold: float  # access latches' hold to CLK rising, hold bench without wires at 128x28 (not the Liberty's)
    slew: float = 30.0


#: Legacy bench anchors (128x2 read & 128x28 hold).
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
#: Hold to CLK rising of the access latches at 128x28, raw ps, from the
#: reduced RC bench (`characterize.measure_setup_hold`, wire model ``rc``).
#: ``WADDR`` and ``DIN`` latch on the write port's ``LCK``, ``RADDR`` on the
#: read port's; each holds until its ``LCK`` has risen at the latches.
_LATCH_HOLD_PS: dict[str, dict[str, float]] = {
    "tt": {"WADDR": 26.4, "RADDR": 20.8, "DIN": 26.4},
    "ff": {"WADDR": 20.8, "RADDR": 15.2, "DIN": 23.6},
    "ss": {"WADDR": 34.8, "RADDR": 26.4, "DIN": 37.6},
}
#: How much later ``LCK`` reaches the latches, ps per um of the ``CLK`` bar
#: (`clk_bar_um`) past 128x28's: the bar's own RC, and the controller and
#: ``LCK`` bus, which grow with the control end.
_LATCH_CLOCK_PS_PER_UM: dict[str, float] = {"tt": 0.62, "ff": 0.6, "ss": 0.65}
#: ps for each fF of ``LCK``'s bus on a finger of its NAND, past 128x28's: a
#: narrow macro's small NAND still drives a deep one's long bus.
_LATCH_DRIVE_PS: dict[str, float] = {"tt": 0.5, "ff": 0.0, "ss": 2.2}
#: What the access latches hold past their ``LCK`` from 256 words, where the
#: control end predecodes the upper address bits (past `RANK_BITS`), ps per
#: port: the most any RC bench run there held beyond the model above.
_PREDECODED_HOLD_PS: dict[str, dict[str, float]] = {
    "tt": {"W": 4.9, "R": 1.1},
    "ff": {"W": 3.9, "R": 0.9},
    "ss": {"W": 7.2, "R": 3.6},
}
#: The macro `_LATCH_HOLD_PS` was measured on.
_LATCH_HOLD_SPEC = MacroSpec(32, 28)
#: Analytical TT (0.70V, 25C) BSIM-CMG off-leakage per fin, in nW/fin.
_RVT_LEAK_NW_PER_FIN = 8.5e-3
_SRAM_LEAK_NW_PER_FIN = 4.25e-3
#: Transistors per 8T bitcell (14 SRAM-Vt fins) and write/read IO blocks (182 + 252 RVT fins).
_BITCELL_8T_FINS = 14
_IO_WRITE_FINS = 182
_IO_READ_FINS = 252
#: Wire capacitance per micron (FasterCap calibrated ASAP7 stack, fF/um).
_CAP_M4_FF_PER_UM = 0.159

#: Typical wires, 2 ns, 20 ps ramps, 2 fF. CLK to DOUT in ps, read, write
#: and simultaneous read/write energies in pJ. See docs/sram_1r1w.md.  The
#: 64-bit runs had one ``rprechn`` line; they carry what three changed on the
#: characterizer's benches at 16 and 32 wordlines (4 ps more CLK to DOUT at
#: typical, 11 at slow; at fast, a quarter less read energy).
_Run = tuple[float, float, float, float]
_ANCHOR_BITS = (2, 4, 8, 16, 18, 20, 28, 32, 64)
_RUNS: dict[str, dict[int, tuple[_Run, ...]]] = {
    "tt": {
        16: (
            (242.77, 0.0516, 0.04653, 0.09934),
            (255.72, 0.06723, 0.05808, 0.12546),
            (277.27, 0.09678, 0.08081, 0.17587),
            (308.06, 0.15725, 0.1275, 0.27862),
            (294.82, 0.18735, 0.14933, 0.33104),
            (296.79, 0.20355, 0.15933, 0.35435),
            (305.47, 0.26402, 0.21145, 0.4608),
            (308.21, 0.30603, 0.24206, 0.53126),
            (339.83, 0.59191, 0.51146, 1.06599),
        ),
        32: (
            (256.24, 0.06235, 0.05577, 0.12056),
            (268.74, 0.08067, 0.07, 0.15188),
            (290.3, 0.1151, 0.09768, 0.21206),
            (321.06, 0.18541, 0.15357, 0.33385),
            (307.9, 0.21744, 0.18108, 0.39374),
            (309.9, 0.23615, 0.19384, 0.42244),
            (318.69, 0.30586, 0.25651, 0.54879),
            (320.63, 0.35405, 0.29293, 0.63147),
            (355.13, 0.68127, 0.61137, 1.25729),
        ),
    },
    "ff": {
        16: (
            (177.69, 0.07151, 0.06391, 0.1372),
            (186.69, 0.09259, 0.07923, 0.17195),
            (201.67, 0.13246, 0.10958, 0.23915),
            (220.13, 0.21395, 0.17211, 0.37623),
            (212.4, 0.25437, 0.20263, 0.44802),
            (213.8, 0.27597, 0.21525, 0.47716),
            (221.59, 0.35885, 0.28897, 0.62447),
            (224.86, 0.41968, 0.33791, 0.72871),
            (266.72, 0.87514, 0.77537, 1.58798),
        ),
        32: (
            (186.47, 0.08645, 0.07654, 0.16651),
            (195.88, 0.11111, 0.09532, 0.20812),
            (210.84, 0.15713, 0.13219, 0.28791),
            (229.43, 0.25087, 0.20685, 0.44947),
            (221.74, 0.29331, 0.24311, 0.52911),
            (223.18, 0.31817, 0.25926, 0.56521),
            (231.11, 0.41401, 0.34557, 0.73752),
            (233.87, 0.47893, 0.40127, 0.85348),
            (277.6, 0.98583, 0.89365, 1.81936),
        ),
    },
    "ss": {
        16: (
            (350.46, 0.03832, 0.0346, 0.07386),
            (369.0, 0.05021, 0.04333, 0.09372),
            (401.08, 0.07256, 0.06047, 0.13183),
            (448.61, 0.11852, 0.09559, 0.20985),
            (430.03, 0.14105, 0.11219, 0.24915),
            (434.04, 0.15298, 0.11991, 0.26692),
            (449.19, 0.19211, 0.15902, 0.33917),
            (453.37, 0.23184, 0.18158, 0.40251),
            (469.91, 0.37389, 0.37369, 0.72377),
        ),
        32: (
            (369.96, 0.04625, 0.04144, 0.08941),
            (388.47, 0.06018, 0.05204, 0.11313),
            (420.49, 0.0864, 0.07272, 0.15869),
            (468.08, 0.14011, 0.11464, 0.25118),
            (449.48, 0.1642, 0.13662, 0.29738),
            (453.53, 0.17799, 0.14647, 0.31917),
            (468.76, 0.22441, 0.19412, 0.40709),
            (471.41, 0.2689, 0.22123, 0.48009),
            (491.81, 0.44426, 0.45167, 0.8726),
        ),
    },
}


#: The deepest macros' wordlines (1024 words), and the widths `_DEPTH_RUNS`
#: and `_DEPTH_PERIODS` were measured at.
_DEEP_WORDLINES = 256
_DEPTH_BITS = (2, 32, 64)
#: The characterizer at 32, 128 and 256 wordlines (128, 512 and 1024 words),
#: roadmap wires, `_DEPTH_BITS` wide: CLK to DOUT, the larger of rise and fall
#: at 20 ps and 2 fF (`characterize.measure_2d_delay_slew`), and the read,
#: write and simultaneous read/write energies
#: (`characterize.measure_mode_energies`), as `_Run`.  64 bits with three
#: ``rprechn`` lines (`MacroSpec.rprechn_m5_tracks`).  What these benches gain
#: past 32 wordlines is what `_simulated` adds to `_RUNS` (`_depth_gain`).
_DEPTH_RUNS: dict[str, dict[int, tuple[_Run, ...]]] = {
    "tt": {
        32: (
            (254.02, 0.053342, 0.058285, 0.111476),
            (319.02, 0.288583, 0.323051, 0.61105),
            (354.09, 0.572351, 0.657536, 1.228021),
        ),
        128: (
            (319.82, 0.098144, 0.091613, 0.189527),
            (387.62, 0.567896, 0.562214, 1.12975),
            (424.28, 1.11982, 1.248473, 2.366601),
        ),
        256: (
            (403.61, 0.15224, 0.152778, 0.304669),
            (470.55, 0.914919, 0.838164, 1.751931),
            (509.57, 1.747321, 1.812004, 3.546992),
        ),
    },
    "ff": {
        32: (
            (185.02, 0.073874, 0.080048, 0.153523),
            (232.68, 0.387238, 0.438817, 0.825437),
            (275.88, 0.777525, 0.945685, 1.722789),
        ),
        128: (
            (231.50, 0.134293, 0.128026, 0.261848),
            (281.93, 0.742419, 0.751689, 1.493416),
            (325.71, 1.491754, 1.702189, 3.193522),
        ),
        256: (
            (291.11, 0.207495, 0.213434, 0.420419),
            (340.77, 1.189393, 1.132007, 2.320461),
            (387.24, 2.298086, 2.496219, 4.795209),
        ),
    },
    "ss": {
        32: (
            (368.06, 0.03963, 0.043498, 0.082922),
            (470.18, 0.2201, 0.245656, 0.465149),
            (491.02, 0.403789, 0.467865, 0.871365),
        ),
        128: (
            (464.85, 0.073121, 0.067236, 0.14009),
            (570.50, 0.433474, 0.422917, 0.855763),
            (594.05, 0.775527, 0.834062, 1.60373),
        ),
        256: (
            (588.93, 0.113036, 0.11152, 0.224273),
            (693.70, 0.682833, 0.604977, 1.27935),
            (718.55, 1.259834, 1.039583, 2.369472),
        ),
    },
}
#: The characterizer's minimum period (`characterize.measure_mpw_min_period`),
#: raw ps, roadmap wires, at 64 and 256 wordlines (256 and 1024 words),
#: `_DEPTH_BITS` wide.
_DEPTH_PERIODS: dict[str, dict[int, tuple[float, ...]]] = {
    "tt": {64: (343.39, 462.37, 573.51), 256: (470.24, 559.32, 664.48)},
    "ff": {64: (257.6, 326.02, 435.69), 256: (345.83, 401.29, 486.05)},
    "ss": {64: (490.88, 695.75, 811.6), 256: (684.13, 835.26, 959.01)},
}


def _interp_bits(rows: Sequence[Any], bits: int, widths: Sequence[int] = _ANCHOR_BITS) -> Any:
    """`rows` (one per width in `widths`, a number or a tuple) at `bits`, linear
    between the widths either side."""
    i = next(i for i, width in enumerate(widths) if bits <= width)
    if bits == widths[i]:
        return rows[i]
    lo, hi = widths[i - 1 : i + 1]
    fraction = (bits - lo) / (hi - lo)
    if isinstance(rows[i], tuple):
        return tuple(a + fraction * (b - a) for a, b in zip(rows[i - 1], rows[i], strict=True))
    return rows[i - 1] + fraction * (rows[i] - rows[i - 1])


def _depth_gain(corner: str, wordlines: int, bits: int) -> _Run:
    """What the characterizer's benches gain from 32 wordlines to `wordlines`
    at `bits` (`_DEPTH_RUNS`): linear in wordlines between the depths
    measured, and in bits between `_DEPTH_BITS`."""
    runs = _DEPTH_RUNS[corner]
    depths = sorted(runs)
    hi = next((d for d in depths[1:] if d >= wordlines), depths[-1])
    lo = depths[depths.index(hi) - 1]
    fraction = (wordlines - lo) / (hi - lo)
    gains = tuple(
        tuple(a + fraction * (b - a) - s for s, a, b in zip(shallow, below, above, strict=True))
        for shallow, below, above in zip(runs[32], runs[lo], runs[hi], strict=True)
    )
    return _interp_bits(gains, bits, _DEPTH_BITS)  # type: ignore[no-any-return]


def _simulated(spec: MacroSpec, corner: str) -> _Run:
    """CLK to DOUT (ps) and the read, write and simultaneous energies (pJ)
    before the margin.

    At 16 and 32 wordlines, the RC runs (`_RUNS`) interpolated in bits; an odd
    width takes the next even upper stack.  Below 16, along their slope.  Past
    32, the 32-wordline run plus what the characterizer's benches gain with
    depth (`_depth_gain`)."""
    bits = min(_ANCHOR_BITS[-1], 2 * len(spec.halves["U"]))
    if spec.wordlines in (16, 32):
        return _interp_bits(_RUNS[corner][spec.wordlines], bits)  # type: ignore[no-any-return]
    v16 = _interp_bits(_RUNS[corner][16], bits)
    v32 = _interp_bits(_RUNS[corner][32], bits)
    if spec.wordlines < 16:
        step = (spec.wordlines - 16) / 16.0
        return tuple(max(0.01, a + step * (b - a)) for a, b in zip(v16, v32, strict=True))  # type: ignore[return-value]
    return tuple(a + g for a, g in zip(v32, _depth_gain(corner, spec.wordlines, bits), strict=True))  # type: ignore[return-value]


def _analytical_clk_q(spec: MacroSpec, corner: str) -> float:
    """CLK to DOUT (ps, raw) as `analytical_min_period_ps` takes it:
    `_simulated`'s up to 32 wordlines; past 32, the 16-to-32 wordline slope
    and a term quadratic in the wordlines past 32, which overstates the
    characterizer's CLK to DOUT at 1024 words by up to 45%."""
    if spec.wordlines <= 32:
        return _simulated(spec, corner)[0]
    bits = min(_ANCHOR_BITS[-1], 2 * len(spec.halves["U"]))
    v16 = _interp_bits(_RUNS[corner][16], bits)[0]
    v32 = _interp_bits(_RUNS[corner][32], bits)[0]
    return (
        v32
        + (spec.wordlines - 32) / 16.0 * (v32 - v16)
        + 9.0 * _CORNER_DELAY_SCALE[corner]
        + 0.0025 * (spec.wordlines - 32) ** 2 * _CORNER_RC_SCALE[corner]
    )


def analytical_min_period_ps(spec: MacroSpec, corner: str = "tt") -> float:
    """The analytical minimum period, ps before the margin: a read's CLK to
    DOUT (`_analytical_clk_q`) and the read bitlines' precharge, or a write
    and half that precharge, or 360 ps at typical, whichever is longest.

    The Liberty takes it up to 32 wordlines (`minimum_period_ps`), where it is
    up to 27% over the characterizer's searches and at most 2.2% under them
    (64x32, slow).  The characterizer's benches stretch by it
    (`characterize._bench_stretch`)."""
    c_key = normalize_corner(corner)
    d_scale = _CORNER_DELAY_SCALE[c_key]
    h = len(spec.halves["U"])
    rwl_um = (h + 1) * COLUMN_UM
    wc_ff = WIDE_WORDLINE_FF_PER_CELL if spec.bits > WIDE_WORDLINE_BITS else WORDLINE_FF_PER_CELL
    c_rwl_ff = wc_ff * (h + 1) * MUX_ROWS
    # Write wordline (WWL) runs on M3 across (h + 1) columns (36 nm past 32 bits).
    wwl_rc_ps = (
        0.5
        * wire_ohm_per_um("M3", spec.wordline_m3, FITTED_CORNER)
        * rwl_um
        * c_rwl_ff
        / 1000.0
        * _CORNER_RC_SCALE[c_key]
    )
    prech_recover = (72.0 + 1.10 * spec.wordlines + 0.50 * spec.bits) * d_scale
    write_cycle = (265.0 + 1.25 * spec.wordlines + 0.75 * spec.bits) * d_scale + wwl_rc_ps
    return max(
        _analytical_clk_q(spec, c_key) * 1.15 + prech_recover,
        write_cycle + 0.5 * prech_recover,
        360.0 * d_scale,
    )


def minimum_period_ps(spec: MacroSpec, corner: str = "tt") -> float:
    """The Liberty's minimum period, ps before the margin.

    Up to 32 wordlines (128 words), `analytical_min_period_ps`.  Past 32 it
    goes from that at 32 wordlines to the characterizer's searches at 256
    (`_DEPTH_PERIODS`) in proportion to the wordlines, and is never shorter
    than those searches (at 64 and 256 wordlines, linear between): at 512
    words it is 3 to 13% over the searches there.  Between the widths of
    `_DEPTH_BITS`, linear in bits, an odd width taking the next even upper
    stack."""
    c_key = normalize_corner(corner)
    if spec.wordlines <= 32:
        return analytical_min_period_ps(spec, c_key)
    bits = min(_DEPTH_BITS[-1], 2 * len(spec.halves["U"]))
    shallow = analytical_min_period_ps(MacroSpec(32, spec.bits), c_key)
    near, deep = (_interp_bits(_DEPTH_PERIODS[c_key][w], bits, _DEPTH_BITS) for w in (64, _DEEP_WORDLINES))
    return max(
        shallow + (spec.wordlines - 32) / (_DEEP_WORDLINES - 32) * (deep - shallow),
        near + (spec.wordlines - 64) / (_DEEP_WORDLINES - 64) * (deep - near),
    )


def control_end_height_um(spec: MacroSpec) -> float:
    """The control end's height as the timing estimates and the reduced bench take it, um."""
    return 6.5 + 0.18 * spec.bits + 0.03 * spec.wordlines


def clk_bar_um(spec: MacroSpec) -> float:
    """``CLK``'s M4 pin bar as the reduced bench draws it, um: across the
    control end and half way up it."""
    return spec.control_width_nm / 1000.0 + 0.5 * control_end_height_um(spec)


def latch_clock_bus_um(spec: MacroSpec, port: str) -> float:
    """A port's ``LCK`` bus as the reduced bench draws it, um of M4: across
    the control end and along each of the port's latch rows, and the write
    port's also up the control end to its ``DIN`` rows."""
    width = spec.control_width_nm / 1000.0
    if port == "W":
        rows = sum(len(spec.access_latches[group]) for group in ("W", "DL", "DU"))
        return (0.7 + 0.65 * rows) * width + 0.35 * control_end_height_um(spec)
    return (0.7 + 0.65 * len(spec.access_latches["R"])) * width


def latch_clock_delay_ps(spec: MacroSpec, port: str, corner: str = "tt") -> float:
    """How much later than at 128x28 a port's ``LCK`` shuts its access latches
    after CLK rises, ps (negative for a smaller macro): a wider control end
    lengthens the ``CLK`` bar, the controller's wires and the ``LCK`` bus
    (`_LATCH_CLOCK_PS_PER_UM`), and a narrow macro's small ``LCK`` NAND
    drives that bus slowly (`_LATCH_DRIVE_PS`)."""
    c_key = normalize_corner(corner)

    def drive(s: MacroSpec) -> float:
        return _CAP_M4_FF_PER_UM * latch_clock_bus_um(s, port) / s.latch_clock_fingers(port)

    ref = _LATCH_HOLD_SPEC
    return _LATCH_CLOCK_PS_PER_UM[c_key] * (clk_bar_um(spec) - clk_bar_um(ref)) + _LATCH_DRIVE_PS[
        c_key
    ] * (drive(spec) - drive(ref))


def latch_hold_ps(spec: MacroSpec, pin: str, corner: str = "tt") -> float:
    """The hold of `pin` (``WADDR``, ``RADDR`` or ``DIN``) to CLK rising, ps
    without the Liberty's margin: the RC bench's at 128x28 (`_LATCH_HOLD_PS`),
    plus how much later this macro's ``LCK`` arrives (`latch_clock_delay_ps`),
    plus `_PREDECODED_HOLD_PS` from 256 words.  A smaller macro's ``LCK``
    arrives at most a few ps sooner, inside the bench's 5 ps steps, so it
    keeps 128x28's hold."""
    c_key = normalize_corner(corner)
    port = "R" if pin == "RADDR" else "W"
    hold = _LATCH_HOLD_PS[c_key][pin] + max(0.0, latch_clock_delay_ps(spec, port, c_key))
    if spec.upper_bits > RANK_BITS:
        hold += _PREDECODED_HOLD_PS[c_key][port]
    return hold


def estimate_timing(spec: MacroSpec, corner: str = "tt") -> SramCornerTiming:
    """RC-run delay and active energies, with analytical slew, load, constraints and leakage."""
    c_key = normalize_corner(corner)
    c_spec = SRAM_CORNERS[c_key]
    d_scale = _CORNER_DELAY_SCALE[c_key]
    rc_scale = _CORNER_RC_SCALE[c_key]
    leak_scale = _CORNER_LEAK_SCALE[c_key]
    vdd = c_spec.voltage
    vdd2 = vdd * vdd
    c_fin = spec.model.c_fin_fF

    h = len(spec.halves["U"])
    clk_q_nom_raw, read_pj, write_pj, rw_pj = _simulated(spec, c_key)

    # DOUT exits each column on M4 directly to the right edge (short bar ~0.6 um).
    dout_bar_um = 0.65
    r_dout_ohm = FITTED_OHM_PER_UM["M4"] * dout_bar_um
    c_dout_wire_ff = dout_bar_um * _CAP_M4_FF_PER_UM
    # 2-finger 3-fin tristate output latch (2x wider than sram6t -> ~3.2 ps/fF at TT).
    r_out_rise = 3.2 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale
    r_out_fall = 2.9 * d_scale + 0.69 * r_dout_ohm / 1000.0 * rc_scale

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
                    clk_q_nom_raw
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
    min_period_ps = round(MARGIN * minimum_period_ps(spec, c_key), 2)
    min_pulse_width_high_ps = round(
        min(0.35 * min_period_ps, max(65.0 * d_scale * MARGIN, 0.20 * min_period_ps)),
        2,
    )
    min_pulse_width_low_ps = round(
        min(0.35 * min_period_ps, max(72.0 * d_scale * MARGIN, 0.22 * min_period_ps)),
        2,
    )

    # Setup & hold per pin class.  The access latches hold until their port's
    # LCK has shut them (`latch_hold_ps`).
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
        "WADDR": round(MARGIN * latch_hold_ps(spec, "WADDR", c_key), 2),
        "RADDR": round(MARGIN * latch_hold_ps(spec, "RADDR", c_key), 2),
        "DIN": round(MARGIN * latch_hold_ps(spec, "DIN", c_key), 2),
    }

    # ── 5. Pin capacitances (fF) ──────────────────────────────────────────────
    devs = macro_devices(spec)
    clk_fins = sum(d.fins for d in devs if d.gate == "CLK")
    ctrl_w_um = spec.control_width_nm / 1000.0
    total_latches = 2 + 2 * spec.address_bits + spec.bits
    ctrl_h_um = control_end_height_um(spec)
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

    # ── 6. RC active energies, analytical idle (pJ) & 8T leakage (nW) ───────────
    # Idle (REB=1 & WEB=1): CLK pin + dual enable latches + CLKB inputs only.
    c_idle_ff = clk_cap + 4.8 + 0.06 * spec.bits + 0.03 * spec.wordlines
    e_idle_fj = 1.15 * c_idle_ff * vdd2

    # Output latch + M4 DOUT bar internal toggle energy (per bit, excluding external C_load).
    c_ol_int_ff = 32.0 * c_fin + c_dout_wire_ff
    dout_toggle_fj = round(0.5 * c_ol_int_ff * vdd2, 4)

    mode_energy_pj = {
        "idle": round(e_idle_fj / 1000.0, 6),
        "read": read_pj,
        "write": write_pj,
        "rw": rw_pj,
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

    from .cells import build_cell_library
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
    cells = cells or build_cell_library()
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
