"""The split-6T 1RW macro's views for a flow: GDS, CDL, LEF, Verilog and Liberty.

`macro_lef` abstracts the drawn macro (`macro.build_macro`).  All input pins
(``CLK``, ``CEB``, ``WEB``, ``ADDR[k]``, ``DIN[i]``) are M4 bars ending at the
right edge; each output ``DOUT[i]`` is an M5 bar ending at its half-stack's far
edge (top for upper half, bottom for lower half).  Each signal pin is exposed as
the outer `PIN_DEPTH` segment at the boundary so routers connect cleanly from
outside without violating end-of-line keepout inside the macro.  M1-M4 are
blocked over the whole footprint and M5 where it is drawn.  ``VDD`` and ``VSS``
are the four full-height M5 abutment straps.

`macro_liberty`'s timing is estimated from the drawn-replica macro bench
(`docs/sram_6t.md`, 64x2 across TT/FF/SS) with margin `MARGIN`.

Units are um unless named.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary
from .periphery import MacroSpec, macro_pins

__all__ = [
    "CORNERS",
    "CornerTiming",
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


@dataclass(frozen=True)
class CornerTiming:
    """One corner's estimated timing, ps (`macro_liberty`)."""

    library: str
    clk_dout: float  # CLK rising to DOUT, drawn-replica bench at 64x2
    period: float  # min period estimate, ps
    hold: float  # access latches' hold to CLK rising, ps
    slew: float = 30.0


#: From the drawn-replica bench table in `docs/sram_6t.md` (64 words x 2 bits).
CORNERS = {
    "tt": CornerTiming("tt_0p70v_25c", 230.0, 500.0, 15.0),
    "ff": CornerTiming("ff_0p77v_m40c", 172.0, 1000.0, 10.0),
    "ss": CornerTiming("ss_0p63v_125c", 324.0, 1000.0, 25.0, 45.0),
}
#: From the drawn-replica `macro_bench` at 512 words x 2 bits (WL=64, 1.5 ns).
CORNERS_WL64 = {
    "tt": CornerTiming("tt_0p70v_25c", 263.0, 1000.0, 15.0),
    "ff": CornerTiming("ff_0p77v_m40c", 196.0, 1000.0, 10.0),
    "ss": CornerTiming("ss_0p63v_125c", 373.0, 1500.0, 25.0, 45.0),
}
MARGIN = 1.25
INPUT_CAP, CLK_CAP = 0.8, 4.0
SETUP = 30.0
ENABLE_HOLD = 20.0


def _scalar(kind: str, value: float, indent: str = "          ") -> str:
    return f'{indent}{kind} (scalar) {{ values ("{value:.2f}"); }}\n'


def _constraints(setup: float, hold: float, indent: str) -> str:
    out = ""
    for kind, value in (("setup_rising", setup), ("hold_rising", hold)):
        out += (
            f'{indent}timing() {{\n{indent}  related_pin : "CLK";\n'
            f"{indent}  timing_type : {kind};\n"
            + _scalar("rise_constraint", value, indent + "  ")
            + _scalar("fall_constraint", value, indent + "  ")
            + f"{indent}}}\n"
        )
    return out


def macro_liberty(spec: MacroSpec, corner: str, area_um2: float) -> str:
    """The macro's Liberty at `corner` (``tt``, ``ff`` or ``ss``): estimated."""
    table = CORNERS_WL64 if spec.wordlines >= 64 else CORNERS
    bench_ref = "512x2" if spec.wordlines >= 64 else "64x2"
    t = table[corner]
    a, b, name = spec.address_bits, spec.bits, spec.name
    setup, hold = SETUP, MARGIN * t.hold
    clk_dout, slew = MARGIN * t.clk_dout, MARGIN * t.slew

    def input_pin(pin: str, pin_hold: float = hold, indent: str = "      ") -> str:
        body = f"direction : input;\n{indent}  capacitance : {INPUT_CAP:.3f};\n"
        return (
            f"{indent}pin({pin}) {{\n{indent}  {body}"
            f"{_constraints(setup, pin_hold, indent + '  ')}{indent}}}\n"
        )

    def bus(base: str, kind: str, body: str) -> str:
        return (
            f"    bus({base}) {{\n      bus_type : {kind};\n"
            f"      direction : {'output' if base == 'DOUT' else 'input'};\n"
            f"{body}    }}\n"
        )

    arc = (
        '        timing() {\n          related_pin : "CLK";\n'
        "          timing_type : rising_edge;\n"
        + _scalar("cell_rise", clk_dout)
        + _scalar("cell_fall", clk_dout)
        + _scalar("rise_transition", slew)
        + _scalar("fall_transition", slew)
        + "        }\n"
    )
    dout = "".join(
        f"      pin(DOUT[{i}]) {{\n        direction : output;\n{arc}      }}\n"
        for i in range(b)
    )

    def bus_type(kind: str, width: int) -> str:
        return (
            f"  type ({kind}) {{\n    base_type : array;\n    data_type : bit;\n"
            f"    bit_width : {width};\n    bit_from : {width - 1};\n"
            "    bit_to : 0;\n    downto : true;\n  }\n"
        )

    enables = "".join(
        input_pin(p, MARGIN * ENABLE_HOLD, "    ") for p in ("CEB", "WEB")
    )
    return (
        f"/* {name}: ASAP7 6T 1RW SRAM, {corner} corner.  ESTIMATED, NOT CHARACTERIZED:\n"
        f" * from the drawn-replica bench at {bench_ref} (docs/sram_6t.md), margin {MARGIN:g};\n"
        " * pin capacitances are estimates (chipforge_asap7.sram6t.views). */\n"
        f"library({name}_{t.library}) {{\n"
        "  technology (cmos);\n  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  capacitive_load_unit (1, ff);\n'
        "  slew_upper_threshold_pct_fall : 80;\n  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n  output_threshold_pct_rise : 50;\n"
        + bus_type(f"SRAM_A_{a}", a)
        + bus_type(f"SRAM_D_{b}", b)
        + f"  cell({name}) {{\n    area : {area_um2:.4f};\n"
        "    dont_touch : true;\n    dont_use : true;\n"
        "    interface_timing : true;\n"
        "    pin(CLK) {\n      direction : input;\n      clock : true;\n"
        f"      capacitance : {CLK_CAP:.3f};\n      min_period : {t.period:.2f};\n"
        "    }\n"
        + enables
        + bus("ADDR", f"SRAM_A_{a}", "".join(input_pin(f"ADDR[{k}]") for k in range(a)))
        + bus("DIN", f"SRAM_D_{b}", "".join(input_pin(f"DIN[{i}]") for i in range(b)))
        + bus("DOUT", f"SRAM_D_{b}", dout)
        + "  }\n}\n"
    )


def write_views(spec: MacroSpec, out: Path, cells: Any = None) -> dict[str, Path]:
    """Draw `spec` and write its views into `out`: ``<name>.gds``, ``.cdl``,
    ``.lef``, ``.v`` and ``<name>_<corner>.lib`` for each corner."""
    import gdstk

    from .cells import load_cells
    from .macro import build_macro

    cells = cells or load_cells()
    macro = build_macro(spec, cells)
    out.mkdir(parents=True, exist_ok=True)
    name = spec.name
    library = gdstk.Library(
        name, unit=cells.library.unit, precision=cells.library.precision
    )
    for c in [macro.cell, *macro.cell.dependencies(True)]:
        library.add(c)
    paths = {
        "gds": out / f"{name}.gds",
        "cdl": out / f"{name}.cdl",
        "lef": out / f"{name}.lef",
        "v": out / f"{name}.v",
    }
    library.write_gds(str(paths["gds"]))
    paths["cdl"].write_text(macro.netlist)
    paths["lef"].write_text(macro_lef(spec, macro))
    paths["v"].write_text(macro_verilog(spec))
    for corner in CORNERS:
        paths[corner] = out / f"{name}_{corner}.lib"
        paths[corner].write_text(
            macro_liberty(spec, corner, macro.width * macro.height)
        )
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
        help="4, 8, 16, 32, or 64 word slots per side (8*wordlines words total)",
    )
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    for kind, path in write_views(
        MacroSpec(args.wordlines, args.bits), args.output_dir
    ).items():
        print(f"{kind:>3}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
