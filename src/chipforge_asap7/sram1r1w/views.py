"""The 1R1W macro's views for a flow: GDS, CDL, LEF, Verilog and Liberty.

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

`macro_liberty`'s timing is estimated from the pre-layout macro bench
(`macro_bench`, 128x2 with estimated wire capacitance, `docs/sram_1r1w.md`):
nothing is extracted or characterised yet.  ``DOUT`` launches at ``CLK``
rising; every input is captured by a latch that closes as ``CLK`` rises
(the enables) or two gates after it (each port's address and ``DIN``, on its
``LCK``), so the inputs' hold and setup are both short.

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

__all__ = ["CORNERS", "CornerTiming", "flow_name", "macro_lef", "macro_liberty", "macro_verilog", "write_views"]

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


@dataclass(frozen=True)
class CornerTiming:
    """One corner's estimated timing, ps (`macro_liberty`)."""

    library: str
    clk_dout: float  # CLK rising to DOUT, benched at 128x2
    period: float  # the period the bench passed at
    hold: float  # the access latches' hold to CLK rising
    slew: float = 30.0


#: From the bench's table in `docs/sram_1r1w.md`: CLK to DOUT is its slowest
#: read with the replica column.  The hold is the latch bench's (the doc's
#: hold table): the earliest change after CLK rises that a 128x28 macro's
#: address and DIN latches all ignore, the worse port, on a 5 ps grid, with
#: 10 fF of wire on each port's LCK.
CORNERS = {
    "tt": CornerTiming("tt_0p70v_25c", 272.0, 500.0, 15.0),
    "ff": CornerTiming("ff_0p77v_m40c", 201.0, 1000.0, 10.0),
    "ss": CornerTiming("ss_0p63v_125c", 390.0, 1000.0, 25.0, 45.0),
}
#: Margin on every estimate.
MARGIN = 1.25
#: Pin capacitances, fF: estimates (a latch's D, the clock's fan-out).
INPUT_CAP, CLK_CAP = 0.8, 4.0
SETUP = 30.0
#: ``WEB`` and ``REB`` are latched on ``CLK`` itself (closing as it rises):
#: their hold is a latch's own, estimated.
ENABLE_HOLD = 20.0


def _scalar(kind: str, value: float, indent: str = "          ") -> str:
    return f'{indent}{kind} (scalar) {{ values ("{value:.2f}"); }}\n'


def _constraints(setup: float, hold: float, indent: str) -> str:
    """Setup and hold to ``CLK`` rising, each a ``timing()`` group at `indent`."""
    out = ""
    for kind, value in (("setup_rising", setup), ("hold_rising", hold)):
        out += (
            f'{indent}timing() {{\n{indent}  related_pin : "CLK";\n{indent}  timing_type : {kind};\n'
            + _scalar("rise_constraint", value, indent + "  ") + _scalar("fall_constraint", value, indent + "  ")
            + f"{indent}}}\n"
        )  # fmt: skip
    return out


def macro_liberty(spec: MacroSpec, corner: str, area_um2: float) -> str:
    """The macro's Liberty at `corner` (``tt``, ``ff`` or ``ss``): estimated."""
    t = CORNERS[corner]
    a, b, name = spec.address_bits, spec.bits, spec.name
    setup, hold = SETUP, MARGIN * t.hold
    clk_dout, slew = MARGIN * t.clk_dout, MARGIN * t.slew
    def input_pin(pin: str, hold: float = hold, indent: str = "      ") -> str:
        body = f"direction : input;\n{indent}  capacitance : {INPUT_CAP:.3f};\n"
        return f"{indent}pin({pin}) {{\n{indent}  {body}{_constraints(setup, hold, indent + '  ')}{indent}}}\n"

    def bus(base: str, width: int, kind: str, body: str) -> str:
        return f"    bus({base}) {{\n      bus_type : {kind};\n      direction : {'output' if base == 'DOUT' else 'input'};\n{body}    }}\n"

    arc = (
        '        timing() {\n          related_pin : "CLK";\n          timing_type : rising_edge;\n'
        + _scalar("cell_rise", clk_dout) + _scalar("cell_fall", clk_dout)
        + _scalar("rise_transition", slew) + _scalar("fall_transition", slew) + "        }\n"
    )  # fmt: skip
    dout = "".join(f"      pin(DOUT[{i}]) {{\n        direction : output;\n{arc}      }}\n" for i in range(b))

    def bus_type(kind: str, width: int) -> str:
        return (f"  type ({kind}) {{\n    base_type : array;\n    data_type : bit;\n    bit_width : {width};\n"
                f"    bit_from : {width - 1};\n    bit_to : 0;\n    downto : true;\n  }}\n")  # fmt: skip

    enable = "".join(input_pin(p, MARGIN * ENABLE_HOLD, "    ") for p in ("WEB", "REB"))
    return (
        f"/* {name}: ASAP7 8T 1R1W SRAM, {corner} corner.  ESTIMATED, NOT CHARACTERIZED:\n"
        f" * from the pre-layout bench at 128x2 (docs/sram_1r1w.md), margin {MARGIN:g};\n"
        " * pin capacitances are estimates (chipforge_asap7.sram1r1w.views). */\n"
        f"library({name}_{t.library}) {{\n"
        "  technology (cmos);\n  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  capacitive_load_unit (1, ff);\n'
        "  slew_upper_threshold_pct_fall : 80;\n  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n  output_threshold_pct_rise : 50;\n"
        + bus_type(f"SRAM_A_{a}", a) + bus_type(f"SRAM_D_{b}", b)
        + f"  cell({name}) {{\n    area : {area_um2:.4f};\n    dont_touch : true;\n    dont_use : true;\n"
        "    interface_timing : true;\n"
        "    pin(CLK) {\n      direction : input;\n      clock : true;\n"
        f"      capacitance : {CLK_CAP:.3f};\n      min_period : {t.period:.2f};\n    }}\n"
        + enable
        + bus("WADDR", a, f"SRAM_A_{a}", "".join(input_pin(f"WADDR[{k}]") for k in range(a)))
        + bus("RADDR", a, f"SRAM_A_{a}", "".join(input_pin(f"RADDR[{k}]") for k in range(a)))
        + bus("DIN", b, f"SRAM_D_{b}", "".join(input_pin(f"DIN[{i}]") for i in range(b)))
        + bus("DOUT", b, f"SRAM_D_{b}", dout)
        + "  }\n}\n"
    )  # fmt: skip


def write_views(spec: MacroSpec, out: Path, cells: Any = None) -> dict[str, Path]:
    """Draw `spec` and write its views into `out`: ``<name>.gds``, ``.cdl``,
    ``.lef``, ``.v`` and ``<name>_<corner>.lib`` for each corner."""
    import gdstk

    from .cells import load_cell_library
    from .macro import build_macro

    cells = cells or load_cell_library()
    macro = build_macro(spec, cells)
    out.mkdir(parents=True, exist_ok=True)
    name = spec.name
    library = gdstk.Library(name, unit=cells.library.unit, precision=cells.library.precision)
    for c in [macro.cell, *macro.cell.dependencies(True)]:
        library.add(c)
    paths = {"gds": out / f"{name}.gds", "cdl": out / f"{name}.cdl", "lef": out / f"{name}.lef", "v": out / f"{name}.v"}
    library.write_gds(str(paths["gds"]))
    paths["cdl"].write_text(macro.netlist)
    paths["lef"].write_text(macro_lef(spec, macro))
    paths["v"].write_text(macro_verilog(spec))
    for corner in CORNERS:
        paths[corner] = out / f"{name}_{corner}.lib"
        paths[corner].write_text(macro_liberty(spec, corner, macro.width * macro.height))
    assert tuple(macro.pins) == tuple(macro_pins(spec))
    return paths


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Draw an 8T 1R1W macro and write its views.")
    parser.add_argument("--wordlines", type=int, default=32, help="16 or 32: 4 words each")
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    for kind, path in write_views(MacroSpec(args.wordlines, args.bits), args.output_dir).items():
        print(f"{kind:>3}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
