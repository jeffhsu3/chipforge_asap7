"""The 1R1W macro's layout: the centre band and a column stack on each side.

`centre.build_centre_band` holds the strip pairs, the rank rows and the
control end; `stack.build_stack` each half word's columns.  The upper half's
stack stands on the band; the lower half's hangs from it, turned over::

    ── top of the upper stack ──────────────────────────
       upper stack (bits 0 .. ceil(b/2) - 1)   DOUT -> right edge
    ── band ─────────────────────────────── inputs at the right edge
       lower stack, turned over                DOUT -> right edge
    ── bottom of the lower stack ───────────────────────

The macro's pins are its inputs (M4, at the band's right edge), each
``DOUT<i>`` (M4, at the right edge by its column) and the supplies: four M5
straps the macro's full height (`sram6t.supply.draw_straps`).

The replica column (`periphery.MacroSpec.replica_column`) stands first in
the upper stack, on its wordlines; its replica bitline ``RBLR`` runs on M5
down into the band, to the read controller.

The reference is the band's netlist and the stacks', one instance of each.
Units are um.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram6t.stack import _cdl_blocks
from ..sram6t.supply import draw_straps
from .cells import CellLibrary
from .centre import CentreBand, build_centre_band, column_lines
from .periphery import MAX_BITS, MAX_BITS_BY_WORDS, PORTS, MacroSpec, macro_pins
from .stack import Stack, build_stack

__all__ = ["MAX_BITS", "MAX_BITS_BY_WORDS", "Macro", "build_macro", "macro_layout_pins"]

BOUNDARY = LAYERS["BOUNDARY"]["layer"]
M4 = LAYERS["M4"]["layer"]
PIN_TEXTTYPE = 251
#: The boundary's margin past each stack's end, um.
END_MARGIN = 0.048
#: The M5 track pitch over the IO blocks, nm (the band's risers' lattice).
RISER_PITCH = 48
#: How far (nm) a parallel line keeps from a supply strap's centre.
STRAP_CLEAR = 4 * RISER_PITCH
#: Two of a net's lines carry V4s at the same height: two tracks apart at least.
VIA_PITCH = 2 * RISER_PITCH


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
    return list(macro_pins(spec))


def _rprechn_parallel(
    spec: MacroSpec, entries: Mapping[str, tuple[float, ...]], straps: Mapping[str, Mapping[str, int]]
) -> tuple[float, ...]:
    """The stacks' extra ``rprechn`` lines (`MacroSpec.rprechn_m5_tracks`), um:
    the free M5 tracks nearest the band's ``rprechn`` riser among the read IO's
    lines.  The band's predecode lines take those tracks only inside the band,
    so in the stacks they are free; the band hands over one riser."""
    want = spec.rprechn_m5_tracks - 1
    if want <= 0:
        return ()
    stack_nets = {*(n for p in PORTS for n in column_lines(p)), "RBLR"} | {f"DL<{i}>" for i in range(spec.bits)}
    used = {round(x * 1000) for net, xs in entries.items() if net in stack_nets for x in xs}
    strap_xs = [x for side in straps.values() for x in side.values()]
    read = [round(x * 1000) for net in column_lines("R") for x in entries[net]]
    lo, hi = min(read), max(read)
    home = round(entries["rprechn"][0] * 1000)
    free = [
        x for x in range(lo, hi + 1, RISER_PITCH)
        if x not in used and all(abs(x - s) >= STRAP_CLEAR for s in strap_xs)
    ]
    # Every column's drop puts a V4 on each of the net's lines: two lines on
    # neighbouring tracks would put two V4s 48 nm apart (V4.S.2).
    chosen: list[int] = []
    for x in sorted(free, key=lambda x: (abs(x - home), x)):
        if len(chosen) == want:
            break
        if all(abs(x - y) >= VIA_PITCH for y in (home, *chosen)):
            chosen.append(x)
    if len(chosen) < want:
        raise ValueError(f"{spec.name}: {len(chosen)} free M5 tracks over the read IO for rprechn, needs {want}")
    return tuple(x / 1000 for x in chosen)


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
    parallel = {"rprechn": _rprechn_parallel(spec, entries, band.straps)}
    stacks = {h: build_stack(cells, spec, h, entries, band.straps, tracks[h], parallel)
              for h in "UL" if spec.halves[h]}  # fmt: skip
    name = spec.name
    cell = library.new_cell(name)
    cell.add(gdstk.Reference(band.cell))
    placement = {"U": (band.top, False), "L": (band.bottom, True)}
    for h, st in stacks.items():
        y, flip = placement[h]
        cell.add(gdstk.Reference(st.cell, (0, y), x_reflection=flip))
    x0, _, x1, _ = edge_boundary(band.cell)
    # The end columns' IO shapes reach 35 nm past them: the boundary takes a
    # track's margin beyond each stack's end.
    top_um = band.top + stacks["U"].height + END_MARGIN
    bottom_um = band.bottom - (stacks["L"].height if "L" in stacks else 0.0) - END_MARGIN

    # Top-level labels: the inputs from the band, each DOUT from its stack,
    # and every supply label below (the deck joins a supply's pieces by name).
    pins = macro_layout_pins(spec)
    wanted = set(pins)
    m4 = [p.bounding_box() for p in band.cell.get_polygons(depth=None) if p.layer == M4]
    for lb in band.cell.labels:
        if lb.text in wanted:
            cell.add(gdstk.Label(lb.text, tuple(lb.origin), layer=lb.layer, texttype=PIN_TEXTTYPE))
            if lb.layer == M4:  # each input's bar on to the edge, where its LEF pin is
                px, py = map(float, lb.origin)
                bar = max((b for b in m4 if b[0][0] <= px <= b[1][0] and b[0][1] <= py <= b[1][1]),
                          key=lambda b: b[1][0] - b[0][0])  # fmt: skip
                if bar[1][0] < x1:
                    rect(cell, (bar[1][0] - 0.012, bar[0][1], x1, bar[1][1]), M4)
    for h, st in stacks.items():
        y, flip = placement[h]
        for lb in st.cell.labels:
            # Not the M4 ties' supply labels: they meet their straps here.
            if lb.text.startswith("DOUT<") or (lb.text in ("VDD", "VSS") and lb.layer != M4):
                lx, ly = lb.origin
                cell.add(gdstk.Label(lb.text, (lx, y - ly if flip else y + ly), layer=lb.layer,
                                     texttype=PIN_TEXTTYPE))  # fmt: skip
    draw_straps(cell, band.straps, bottom_um, top_um)
    rect(cell, (x0, bottom_um, x1, top_um), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    blocks = _cdl_blocks(band.netlist)
    for st in stacks.values():
        for key, text in _cdl_blocks(st.netlist).items():
            blocks.setdefault(key, text)
    lines = [*blocks.values(), f".SUBCKT {name} {' '.join(pins)}"]
    lines.append(f"XB {' '.join(band.pins)} {band.cell.name}")
    for h, st in stacks.items():
        lines.append(f"X{h} {' '.join(st.pins)} {st.cell.name}")
    lines += [f".ENDS {name}", ".END", ""]
    return Macro(cell, band, stacks, x1 - x0, top_um - bottom_um, "\n".join(lines), tuple(pins))
