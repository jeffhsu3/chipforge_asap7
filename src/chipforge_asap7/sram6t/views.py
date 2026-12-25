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
from .periphery import (
    COLUMN_UM,
    FINGER_FINS,
    LATCH_CLOCK_FINS,
    WRENAN_FINS_PER_BIT,
    MacroSpec,
    latch_track_rc,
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
#: ``CLK`` rising to an access latch shut, ps, less what follows: ``CLKB``,
#: the ``LCK`` NAND and a latch row's two inverters, to the row's ``CKP``
#: within 0.2 V of the supply, the later of a latch's two clocks.  With
#: `_LATCH_WIRE_FACTOR` and `_LATCH_DRIVE_PS` these bound reduced-netlist SPICE
#: from 32 x 2 to 2048 x 128 (``docs/sram_6t.md``, "Access latches").
_LATCH_CLOSE_PS: dict[str, float] = {"tt": 47.0, "ff": 35.5, "ss": 65.0}
#: What of the wires' RC (`latch_clock_wire_ps`) the close time moves by.
_LATCH_WIRE_FACTOR = 1.2
#: ps for each fF of ``LCK``'s wire on a finger of its NAND: a narrow macro's
#: small NAND still drives a deep one's long trunk.
_LATCH_DRIVE_PS: dict[str, float] = {"tt": 3.5, "ff": 2.2, "ss": 7.0}
#: ``CLK`` rising to ``PN`` low (0.2 V), ps at typical: the controller's
#: gates to ``EN``, and a ps for each unit of fanout along the ``PRECHN``
#: chain and ``PN`` (`clk_to_pn_ps`): of the controller's one inverter, and of
#: a tapered chain.  A bound on the same runs.
#: The slow 64x16 needs another 7.7 ps at SS, or 5.5 ps at TT.
_PN_BASE_PS = 78.0
_PN_EFFORT_PS = (1.25, 2.1)


def latch_clock_wire_ps(spec: MacroSpec) -> float:
    """The RC of the access latches' clock wires, ps: ``LCK``'s wire into the
    latch rows' first inverters (`MacroSpec.lck_wire`), and the longest side
    of a row's clock track into its latches (`latch_track_rc`)."""
    c_fin = spec.model.c_fin_fF
    ohm, ff = spec.lck_wire_on(FITTED_OHM_PER_UM)
    first = sum(row.clock_fingers[0] for row in spec.latch_rows)
    lck = ohm * (ff / 2 + FINGER_FINS * first * c_fin)
    track = 0.0
    for row in spec.latch_rows:
        latches = {"l": row.lead_slot, "r": row.latches - row.lead_slot}
        for side, (side_ohm, side_ff) in latch_track_rc(row, FITTED_OHM_PER_UM).items():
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
    wiring = spec.prechn_row_wiring_on(FITTED_OHM_PER_UM)
    if wiring:
        _, ohm, ff = wiring[f"C_{spec.prechn_link}"]
        first = chain[len(chain) - spec.prechn_row_stages]
        wire = ohm * (ff / 2 + FINGER_FINS * first * spec.model.c_fin_fF) / 1000
    per_effort = _PN_EFFORT_PS[bool(spec.prechn_fingers)]
    return (_PN_BASE_PS + per_effort * effort) * _CORNER_DELAY_SCALE[c_key] + wire * _CORNER_RC_SCALE[c_key]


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
    bl_rc_ps = 0.5 * FITTED_OHM_PER_UM["M2"] * bl_um * c_bl_ff / 1000.0
    b_stages = len(MacroSpec(wordlines, 2).b_fingers)
    predec_levels = max(0, (wordlines * 8).bit_length() - 1 - 7)
    return c_bl_ff * 3.0 + bl_rc_ps + 4.5 * (b_stages - 1) + 2.0 * predec_levels


#: One simulated shape: CLK to DOUT, ps, and mean read and write energies, pJ.
#: Alternating ones and zeros. Remove the nominal output load and latch
#: toggle energy from reads, as Liberty accounts for both separately.
_Run = tuple[float, float, float]
#: The runs of one kind of stack: by word slots a side, shallowest first, at
#: each of the kind's `_ANCHOR_COLUMNS`.
_Anchors = tuple[tuple[int, tuple[_Run, ...]], ...]
#: Columns a half, ``ceil(bits / 2)``, of the runs of each kind of stack.  A
#: kind ends where the generator changes the circuit and the delay with it: at
#: 16 bits (the driver rows and two ``SAE`` risers, `periphery.PRECHN_ROWS_BITS`),
#: and at 32, 64 and 96, where ``SAE``'s pulse is longer (`periphery.auto_done_delay`).
_ANCHOR_COLUMNS = ((1, 4, 8), (9, 16), (17, 32), (33, 48), (49, 64))
#: `characterize`'s reduced netlist with every wire it models
#: (``wire_model="rc"``) at a 2 ns period, 20 ps slew and 2 fF, the far column's
#: delay (``docs/sram_6t.md``, "Word width").  Some shapes the provider does
#: not offer (64 words past 16 bits) are here to interpolate from.
_RUNS: dict[str, tuple[_Anchors, ...]] = {
    "tt": (
        (
            (8, ((236.4, 0.0518, 0.0503), (267.3, 0.0902, 0.081), (297.9, 0.14, 0.1237))),
            (16, ((242.8, 0.0655, 0.0642), (273.0, 0.1087, 0.0997), (300.5, 0.1632, 0.1475))),
            (32, ((248.3, 0.087, 0.0856), (291.2, 0.1437, 0.1346), (303.8, 0.2035, 0.1883))),
            (64, ((260.0, 0.1337, 0.1326), (289.2, 0.2057, 0.1976), (305.6, 0.2905, 0.2766))),
            (128, ((286.7, 0.2645, 0.2646), (312.0, 0.3774, 0.3716), (326.0, 0.5013, 0.4917))),
            (256, ((347.9, 0.2938, 0.2983), (373.1, 0.4577, 0.4686), (387.1, 0.6462, 0.6691))),
        ),
        (
            (8, ((305.4, 0.1765, 0.1558), (311.0, 0.2704, 0.2382))),
            (16, ((313.7, 0.2002, 0.1801), (329.7, 0.3062, 0.2746))),
            (32, ((334.9, 0.2484, 0.2287), (334.3, 0.3688, 0.3385))),
            (64, ((335.2, 0.3365, 0.3189), (347.2, 0.4983, 0.4705))),
            (128, ((366.0, 0.5817, 0.5678), (385.3, 0.6896, 0.6734))),
            (256, ((427.8, 0.7328, 0.7596), (439.1, 1.0835, 1.1187))),
        ),
        (
            (32, ((348.9, 0.3939, 0.3641), (408.4, 0.6951, 0.65))),
            (64, ((362.1, 0.5277, 0.5014), (408.1, 1.0609, 1.0139))),
            (128, ((398.6, 0.7337, 0.7195), (445.3, 1.3242, 1.309))),
            (256, ((453.1, 1.1714, 1.2194), (514.3, 2.1762, 2.2306))),
        ),
        (
            (128, ((443.7, 1.3733, 1.3603), (490.7, 1.9863, 1.9678))),
            (256, ((513.1, 2.2586, 2.3289), (577.0, 3.3915, 3.4558))),
        ),
        (
            (128, ((495.9, 2.0297, 2.0407), (550.2, 2.5525, 2.5601))),
            (256, ((582.4, 3.4782, 3.5892), (620.4, 4.3206, 4.4398))),
        ),
    ),
    "ff": (
        (
            (8, ((175.5, 0.0716, 0.0688), (196.2, 0.1241, 0.1102), (215.4, 0.1925, 0.1685))),
            (16, ((179.6, 0.0907, 0.0882), (199.7, 0.1494, 0.1359), (216.0, 0.2234, 0.2003))),
            (32, ((182.1, 0.1206, 0.118), (214.2, 0.2007, 0.1869), (216.7, 0.2765, 0.2544))),
            (64, ((190.1, 0.1909, 0.1885), (208.8, 0.286, 0.2732), (218.8, 0.3967, 0.3771))),
            (128, ((210.6, 0.4073, 0.4058), (228.7, 0.5616, 0.5508), (240.5, 0.7225, 0.7093))),
            (256, ((257.5, 0.4108, 0.4154), (275.9, 0.6271, 0.6376), (287.9, 0.8743, 0.9029))),
        ),
        (
            (8, ((226.1, 0.2407, 0.2108), (231.8, 0.3702, 0.3238))),
            (16, ((232.2, 0.2724, 0.2429), (246.6, 0.4176, 0.3718))),
            (32, ((251.5, 0.3417, 0.3125), (247.7, 0.4994, 0.4551))),
            (64, ((246.9, 0.46, 0.4331), (256.5, 0.6752, 0.6335))),
            (128, ((270.6, 0.8617, 0.838), (286.1, 0.9106, 0.8851))),
            (256, ((318.6, 0.9891, 1.0175), (328.6, 1.4528, 1.4874))),
        ),
        (
            (32, ((260.3, 0.5302, 0.4851), (314.0, 0.954, 0.8841))),
            (64, ((269.1, 0.7081, 0.6667), (311.9, 1.6035, 1.5295))),
            (128, ((297.5, 0.9631, 0.9385), (340.1, 1.7519, 1.7227))),
            (256, ((340.4, 1.5546, 1.6079), (398.9, 2.9458, 2.9958))),
        ),
        (
            (128, ((336.1, 1.8159, 1.7904), (381.2, 2.6638, 2.6224))),
            (256, ((395.2, 3.0499, 3.1204), (459.0, 4.685, 4.7421))),
        ),
        (
            (128, ((386.0, 2.7284, 2.7318), (440.2, 3.4822, 3.4743))),
            (256, ((464.0, 4.8138, 4.9365), (500.4, 5.9471, 6.0795))),
        ),
    ),
    "ss": (
        (
            (8, ((335.3, 0.0389, 0.0379), (381.6, 0.0676, 0.0609), (428.3, 0.1049, 0.0929))),
            (16, ((345.4, 0.0491, 0.0483), (390.6, 0.0815, 0.075), (433.4, 0.1225, 0.111))),
            (32, ((355.1, 0.0653, 0.0643), (414.8, 0.1077, 0.1013), (442.4, 0.1535, 0.1423))),
            (64, ((373.3, 0.1001, 0.0996), (420.4, 0.155, 0.1494), (453.2, 0.22, 0.2101))),
            (128, ((412.3, 0.1959, 0.1966), (454.3, 0.279, 0.2763), (481.9, 0.3743, 0.3692))),
            (256, ((498.4, 0.2179, 0.2218), (540.2, 0.3387, 0.349), (567.5, 0.4782, 0.4986))),
        ),
        (
            (8, ((435.2, 0.1329, 0.1176), (441.2, 0.2033, 0.1793))),
            (16, ((446.9, 0.151, 0.1361), (467.2, 0.2307, 0.2072))),
            (32, ((472.1, 0.1876, 0.1732), (475.6, 0.2788, 0.2562))),
            (64, ((479.9, 0.2551, 0.2425), (495.9, 0.378, 0.3578))),
            (128, ((522.9, 0.4249, 0.4171), (547.8, 0.5244, 0.5129))),
            (256, ((609.5, 0.5457, 0.5687), (623.6, 0.806, 0.8383))),
        ),
        (
            (32, ((494.5, 0.2992, 0.2772), (571.3, 0.5258, 0.4927))),
            (64, ((515.3, 0.4023, 0.3833), (573.6, 0.7645, 0.7316))),
            (128, ((564.9, 0.5612, 0.551), (625.5, 1.0097, 0.9986))),
            (256, ((641.2, 0.8797, 0.9195), (714.9, 1.6235, 1.6735))),
        ),
        (
            (128, ((626.7, 1.0477, 1.0373), (679.3, 1.5059, 1.4914))),
            (256, ((716.5, 1.6906, 1.7512), (784.6, 2.509, 2.5679))),
        ),
        (
            (128, ((684.7, 1.5372, 1.5418), (743.1, 1.9282, 1.9301))),
            (256, ((790.3, 2.5746, 2.6651), (832.5, 3.2082, 3.3012))),
        ),
    ),
}


#: At 512 words the replica driver and its load occupy different rows at
#: 43–53 bits. Interpolate between even widths 44 and 52 and hold the
#: nearest delay at either odd endpoint.
_REMOTE_RB_PS = {"tt": (424.7, 437.8), "ff": (328.6, 341.0), "ss": (590.0, 607.2)}


def _simulated(wordlines: int, columns: int, c_key: str, c_fin: float) -> _Run:
    """The delay and energies of `_RUNS` at a shape: linear in columns between
    the runs of the stack's kind, and in `_depth_metric` between its depths
    (held at the end ones outside them)."""
    kind = next((k for k, xs in enumerate(_ANCHOR_COLUMNS) if columns <= xs[-1]), len(_ANCHOR_COLUMNS) - 1)
    xs = _ANCHOR_COLUMNS[kind]
    i = next((k for k in range(1, len(xs) - 1) if columns <= xs[k]), len(xs) - 1)
    frac = (columns - xs[i - 1]) / (xs[i] - xs[i - 1])
    pts = [(_depth_metric(wl, c_fin), row) for wl, row in _RUNS[c_key][kind]]
    m = min(max(_depth_metric(wordlines, c_fin), pts[0][0]), pts[-1][0])
    j = next(k for k in range(1, len(pts)) if m <= pts[k][0])
    (m0, shallow), (m1, deep) = pts[j - 1], pts[j]
    down = (m - m0) / (m1 - m0)

    def at(k: int) -> float:
        near, far = (row[i - 1][k] + (row[i][k] - row[i - 1][k]) * frac for row in (shallow, deep))
        return near + (far - near) * down

    delay = at(0)
    if wordlines == 64 and 22 <= columns <= 26:
        start, end = _REMOTE_RB_PS[c_key]
        delay = start + (columns - 22) / 4 * (end - start)
    return delay, at(1), at(2)


#: What a femtofarad on ``DOUT`` adds to CLK to DOUT, ps, at the column's foot,
#: rising and falling: the output driver of `output_latch_270`, from the runs
#: at 0.5 to 32 fF (512 x 16 and 1024 x 128).
_DOUT_PS_PER_FF: dict[str, tuple[float, float]] = {"tt": (2.0, 1.6), "ff": (1.3, 1.1), "ss": (3.3, 2.4)}
#: What of the far column's M5 riser, RC, a femtofarad adds besides, in the
#: same runs, which take the roadmap wires at every corner.
_DOUT_WIRE_FACTOR = 0.6
#: The output driver's own switched capacitance, in fins, from ``DOUT``'s
#: rising cycles.
_DOUT_FINS = 70.0


def estimate_timing(spec: MacroSpec, corner: str = "tt") -> SramCornerTiming:
    """Analytical shape-scaled 2D NLDM timing + mode-conditional power for ``spec``.

    CLK to DOUT and the read and write energies are interpolated between
    reduced-netlist SPICE runs at each corner, with the centre band's wires,
    the wordlines, the bitlines and the stacks' risers as distributed RC
    (`_RUNS`, ``docs/sram_6t.md``); output drive across ``[0.5, 2.0, 8.0,
    32.0] fF`` (`_DOUT_PS_PER_FF`) and clock input slew set the table around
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

    # ── 1. CLK to DOUT at 20 ps slew and 2 fF, from the runs ─────────────────
    h = len(spec.halves["U"])  # ceil(bits / 2)
    dh = h - 1
    stack_um = dh * COLUMN_UM  # M5 SAE/WRENA risers across the stack
    dout_um = h * COLUMN_UM  # the far column's DOUT riser
    r_dout_ohm = FITTED_OHM_PER_UM["M5"] * dout_um
    c_dout_wire_ff = dout_um * _CAP_M5_FF_PER_UM

    # Output driver's effective drive resistance, and the riser's (ps/fF).
    riser = _DOUT_WIRE_FACTOR * r_dout_ohm / 1000.0 * max(1.0, rc_scale)
    r_out_rise, r_out_fall = (r + riser for r in _DOUT_PS_PER_FF[c_key])

    clk_q_nom_raw, e_read_pj, e_write_pj = _simulated(spec.wordlines, h, c_key, c_fin)
    # The 53-bit driver still needs the long trunk. Its upper stack is
    # the same height as 54 bits, where the driver fits beside the load.
    if spec.wordlines == 64 and spec.bits == 53:
        clk_q_nom_raw = _REMOTE_RB_PS[c_key][-1]

    # ── 2. 2D (3 slews x 4 loads) NLDM delay & 20–80% transition tables ───────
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
                * (4.0 * d_scale + 0.06 * s + 1.45 * r_out_rise * (load + c_dout_wire_ff)),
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
                * (4.0 * d_scale + 0.06 * s + 1.45 * r_out_fall * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )

    # ── 3. Min period, min pulse widths, setup & hold ─────────────────────────
    # Full self-timed access + bitline precharge recovery + write-margin guard.
    prech_recover_raw = (68.0 + 1.15 * spec.wordlines + 0.35 * spec.bits) * d_scale
    # Write pulse also scales with M5 WRENA riser RC across the stack.
    c_wrena_stack_ff = stack_um * _CAP_M5_FF_PER_UM + dh * WRENAN_FINS_PER_BIT * c_fin
    wrena_rc_ps = 0.5 * FITTED_OHM_PER_UM["M5"] * stack_um * c_wrena_stack_ff / 1000.0 * rc_scale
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
    latch_close_ps = (
        _LATCH_CLOSE_PS[c_key]
        + _LATCH_WIRE_FACTOR * latch_clock_wire_ps(spec) * max(1.0, rc_scale)
        + _LATCH_DRIVE_PS[c_key] * spec.lck_wire[1] / spec.latch_clock_fingers
    )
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

    # ── 4. Pin capacitances (fF): transistor gates + control-end M4/M5 wire ──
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

    # ── 5. Mode-conditional dynamic energy (pJ) & leakage (nW) ───────────────
    # Idle (CEB=1): only CLK pin, enable latch clock, and CLKB NAND2 input switch.
    c_idle_ff = clk_cap + 3.2 + 0.04 * spec.bits + 0.02 * spec.wordlines
    e_idle_fj = 1.15 * c_idle_ff * vdd2

    # Output latch + M5 DOUT internal toggle energy (per bit, excluding external C_load).
    c_ol_int_ff = _DOUT_FINS * c_fin + c_dout_wire_ff
    dout_toggle_fj = round(0.5 * c_ol_int_ff * vdd2, 4)

    # An access, from the runs: a read swings the pairs of all four mux
    # columns of a bit, so it costs a little more than a write.
    mode_energy_pj = {
        "idle": round(e_idle_fj / 1000.0, 6),
        "read": round(e_read_pj, 6),
        "write": round(e_write_pj, 6),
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
