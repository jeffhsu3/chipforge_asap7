"""The split 6T macro's layout: the centre band and a column stack on each side.

`centre.build_centre_band` holds the strips, the rank and the control end;
`stack.build_stack` each half word's columns.  The upper half's stack stands
on the band; the lower half's hangs from it, turned over::

    ── DOUT of the upper half ──────────────
       upper stack (bits 0 .. ceil(b/2) - 1)
    ── band ────────────────────────────────
       lower stack, turned over
    ── DOUT of the lower half ──────────────

The macro's pins are its inputs (M4, at the band's right edge), each
``DOUT<i>`` (M5, at its half's far edge) and the supplies.  The replica
column is in the band (`replica.py`).

The reference is the band's netlist and the stacks', one instance of each.
The band ties both sides' ``PRECHN`` together, which the stacks keep apart.
Units are um.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from .cells import CellLibrary
from .centre import CentreBand, build_centre_band
from .periphery import MacroSpec
from .stack import Stack, _cdl_blocks, build_stack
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
    """The drawn macro's pins: `periphery.macro_pins`."""
    pins = ["CLK", "CEB", "WEB", *(f"ADDR<{k}>" for k in range(spec.address_bits))]
    pins += [f"DIN<{i}>" for i in range(spec.bits)] + [f"DOUT<{i}>" for i in range(spec.bits)]
    return [*pins, "VDD", "VSS"]


def build_macro(spec: MacroSpec, cells: CellLibrary) -> Macro:
    """The band and both stacks, placed, labelled and netlisted."""
    gdstk = require_gdstk()
    library = cells.library
    band = build_centre_band(spec, cells)
    entries: dict[str, tuple[float, ...]] = {}
    for t, x in band.control.risers:
        entries[t.net] = (*entries.get(t.net, ()), x)
    # The macro's M4 tracks, 12 nm past a multiple of 48, in each stack's
    # frame: the upper one stands on the band's top, the lower hangs from its
    # bottom turned over.
    top, bottom = round(band.top * 1000), round(band.bottom * 1000)
    tracks = {"U": (12 - top) % 48, "L": (bottom - 12) % 48}
    stacks = {h: build_stack(cells, spec, h, entries, band.straps, tracks[h]) for h in "UL" if spec.halves[h]}
    name = f"sram6t_{spec.words}x{spec.bits}"
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(band.cell))
    placement = {"U": (band.top, False), "L": (band.bottom, True)}
    for h, st in stacks.items():
        y, flip = placement[h]
        cell.add(gdstk.Reference(st.cell, (0, y), x_reflection=flip))
    x0, _, x1, _ = edge_boundary(band.cell)
    top = band.top + stacks["U"].height
    bottom = band.bottom - (stacks["L"].height if "L" in stacks else 0.0)

    # Top-level labels: the inputs from the band, each DOUT from its stack,
    # and every supply label below (the deck joins a supply's pieces by name).
    pins = macro_layout_pins(spec)
    wanted = set(pins)
    for lb in band.cell.labels:
        if lb.text in wanted:
            cell.add(gdstk.Label(lb.text, tuple(lb.origin), layer=lb.layer, texttype=PIN_TEXTTYPE))
    for h, st in stacks.items():
        y, flip = placement[h]
        for lb in st.cell.labels:
            if lb.text.startswith("DOUT<") or lb.text in ("VDD", "VSS"):
                lx, ly = lb.origin
                cell.add(gdstk.Label(lb.text, (lx, y - ly if flip else y + ly), layer=lb.layer,
                                     texttype=PIN_TEXTTYPE))  # fmt: skip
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
