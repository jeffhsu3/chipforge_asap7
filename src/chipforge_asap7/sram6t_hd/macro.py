"""Full split 6T 1:1:1 HD SRAM macro layout: centre band + upper/lower 864 nm stacks.

Mirrors :mod:`chipforge_asap7.sram6t.macro`, assembling ``sram6t_hd_<words>x<bits>``
with right-edge M4 control/address pins on the centre band, right-edge M4 ``DIN<i>``
pins on each 864 nm stack column, far-edge M5 ``DOUT<i>`` pins at the top/bottom
stack edges, four full-height M5 ``VDD``/``VSS`` straps, and hierarchical CDL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram6t.stack import _cdl_blocks
from .cells import CellLibrary, build_cell_library
from .centre import CentreBand, build_centre_band
from .periphery import MacroSpec
from .stack import Stack, build_stack
from .supply import draw_straps

__all__ = ["Macro", "build_macro", "macro_layout_pins"]

BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251


@dataclass(frozen=True)
class Macro:
    cell: Any
    band: CentreBand
    stacks: dict[str, Stack]
    width: float
    height: float
    netlist: str
    pins: tuple[str, ...]


def macro_layout_pins(spec: MacroSpec) -> list[str]:
    pins = ["CLK", "CEB", "WEB", *(f"ADDR<{k}>" for k in range(spec.address_bits))]
    pins += [f"DIN<{i}>" for i in range(spec.bits)] + [f"DOUT<{i}>" for i in range(spec.bits)]
    return [*pins, "VDD", "VSS"]


def build_macro(spec: MacroSpec, cells: CellLibrary | None = None) -> Macro:
    """Assemble the complete split 6T 1:1:1 HD macro (`sram6t_hd_<words>x<bits>`)."""
    gdstk = require_gdstk()
    cells = cells or build_cell_library()
    library = cells.library
    band = build_centre_band(spec, cells)
    entries: dict[str, tuple[float, ...]] = {}
    for t, x in band.control.risers:
        entries[t.net] = (*entries.get(t.net, ()), x)
    top_nm, bottom_nm = round(band.top * 1000), round(band.bottom * 1000)
    tracks = {"U": (12 - top_nm) % 48, "L": (bottom_nm - 12) % 48}
    stacks = {
        h: build_stack(cells, spec, h, entries, band.straps, tracks[h])
        for h in "UL"
        if spec.halves[h]
    }
    name = spec.name
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(band.cell))
    placement = {"U": (band.top, False), "L": (band.bottom, True)}
    for h, st in stacks.items():
        y, flip = placement[h]
        cell.add(gdstk.Reference(st.cell, (0.0, y), x_reflection=flip))
    x0, _, x1, _ = edge_boundary(band.cell)
    top = band.top + stacks["U"].height
    bottom = band.bottom - (stacks["L"].height if "L" in stacks else 0.0)

    pins = macro_layout_pins(spec)
    wanted = set(pins)
    for lb in band.cell.labels:
        if lb.text in wanted:
            cell.add(gdstk.Label(lb.text, tuple(lb.origin), layer=lb.layer, texttype=PIN_TEXTTYPE))
    for h, st in stacks.items():
        y, flip = placement[h]
        for lb in st.cell.labels:
            if lb.text.startswith(("DOUT<", "DIN<")) or lb.text in ("VDD", "VSS"):
                lx, ly = lb.origin
                cell.add(
                    gdstk.Label(
                        lb.text,
                        (lx, y - ly if flip else y + ly),
                        layer=lb.layer,
                        texttype=PIN_TEXTTYPE,
                    )
                )
    draw_straps(cell, band.straps, bottom, top)
    rect(cell, (x0, bottom, x1, top), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    blocks = _cdl_blocks(band.netlist)
    for st in stacks.values():
        for key, text in _cdl_blocks(st.netlist).items():
            blocks.setdefault(key, text)
    lines = [*blocks.values(), f".SUBCKT {name} {' '.join(pins)}"]
    lines.append(f"XB {' '.join(band.pins)} {band.cell.name}")
    for h, st in stacks.items():
        nets = ["PRECHN" if p == "PRECHN_R" else p for p in st.pins]
        lines.append(f"X{h} {' '.join(nets)} {st.cell.name}")
    lines += [f".ENDS {name}", ".END", ""]
    return Macro(cell, band, stacks, x1 - x0, top - bottom, "\n".join(lines), tuple(pins))
