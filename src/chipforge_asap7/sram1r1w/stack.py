"""One half word's column stack: its bits' columns, stacked on the centre band.

Each half's columns (`column.build_column`) stand one on another, the first
on the band's strip pair (`centre.build_centre_band`), which it abuts as
`strips` lays it out.  The lower half's stack is this one turned over::

    ── top of the stack ───────────────────────────────────────────────
       column n-1:  write IO | cap | array | read IO     Q -> DOUT<i>
       ...
       column 0:    write IO | cap | array | read IO     Q -> DOUT<i>
    ── the band's edge: the IO controls and DL<i> on M5 ───────────────

What runs where:

* **Wordlines** run up every column, ``WWL`` on M3 and ``RWL`` on M5 (the
  bitcells' own), from the band's strip pair.
* **The IO controls** stop in each IO block's mux row, so each is an M5 line
  up the stack, over its IO block, from where the band hands it over, with a
  drop into every column: an M4 jog from the line to a V3 on the pin's M3.
  The write IO's lines (``wysel``, ``wyseln``, ``wprechn``, ``wrena``,
  ``wrenan``) stand over it at the left; the read IO's (``rysel``,
  ``ryseln``, ``rprechn``, ``sae``) at the right.
* **Each bit's ``DL<i>``** is an M5 line up to its column, dropping into
  ``D``.
* **``Q``** leaves each column on M4, straight to the macro's right edge:
  pin ``DOUT<i>``.
* **``oe`` and ``oeb``** are tied in each column, on M4, to the right edge's
  ``VDD`` and ``VSS`` straps (`sram6t.supply.straps`): the output latch is
  always transparent while it reads.
* **Supplies.** Each IO row's M1 rails run on to M3 straps under the macro's
  M5 straps, as the band's do (`sram6t.supply.tie_band`).

Each drop's jog takes an M4 track in its pin's window where it can
(`sram6t.jogs.pack_on_tracks`), clear of the IO blocks' own M4 and of the
other jogs.  A column is 2376 nm, 49.5 tracks, so every other column's foot
is 24 nm off the track lattice; each column draws its IO's M4 in its own
phase (`ColumnSpec.m4_track`).  M5 line ends are on a 48 nm lattice from
their column's foot.

Units are um, nm where named.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..layout.layers import LAYERS
from ..layout.straps import PAD_HALF_X, VIA_HALF
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram6t.jogs import Shape, conflict, pack_on_tracks, span
from ..sram6t.stack import _cdl_blocks, _riser_xs
from ..sram6t.supply import Tie, draw_ties
from .cells import CellLibrary
from .centre import column_lines, replica_tap
from .column import build_column, column_netlist, column_pins
from .periphery import PORTS, MacroSpec, replica_nets

__all__ = ["COLUMN", "Stack", "build_stack", "stack_pins"]

M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
GATE = LAYERS["GATE"]["layer"]
GATE_PITCH = 54
PIN_TEXTTYPE = 251
#: The half whose stack stands on the replica column.
REPLICA_HALF = "U"
COLUMN = 2376  # nm: four bitcell rows
LATTICE = 48
#: A V3's M3 pad reaches 17 nm past its centre: a jog's window on a pin.
V3_PAD = 17
#: Jogs packed together: each IO block's, one mux row at a time.
GROUPS = (
    ("wysel[0]", "wyseln[0]", "wprechn"), ("wysel[1]", "wyseln[1]"), ("wysel[2]", "wyseln[2]"),
    ("wysel[3]", "wyseln[3]", "D", "wrena", "wrenan"),
    ("rysel[0]", "ryseln[0]", "rprechn", "sae"), ("rysel[1]", "ryseln[1]", "Q", "oe", "oeb"),
    ("rysel[2]", "ryseln[2]"), ("rysel[3]", "ryseln[3]"),
)  # fmt: skip


@dataclass(frozen=True)
class Stack:
    cell: Any
    half: str
    bits: tuple[int, ...]
    height: float
    netlist: str
    pins: tuple[str, ...]


def stack_pins(spec: MacroSpec, half: str) -> list[str]:
    wordlines = [f"{wl}{half}[{i}]" for wl in ("WWL", "RWL") for i in range(spec.wordlines)]
    lines = [n for p in PORTS for n in column_lines(p)]
    data = [n for i in spec.halves[half] for n in (f"DL<{i}>", f"DOUT<{i}>")]
    return [*wordlines, *lines, *data, *(["RBLR"] if half == REPLICA_HALF else []), "VDD", "VSS"]


def _pins(column: Any) -> dict[str, tuple[int, int, int]]:
    """Each M3 pin's x and its M3's y range, nm, in the column."""
    m3 = [p.bounding_box() for p in column.get_polygons(depth=None) if p.layer == M3]
    out = {}
    for lb in column.labels:
        if lb.layer != M3 or lb.text.startswith("WWL"):
            continue
        x, y = map(float, lb.origin)
        hits = [b for b in m3 if b[0][0] - 1e-3 <= x <= b[1][0] + 1e-3 and b[0][1] - 1e-3 <= y <= b[1][1] + 1e-3]
        out[lb.text] = (round(x * 1000), round(min(b[0][1] for b in hits) * 1000), round(max(b[1][1] for b in hits) * 1000))
    return out


#: The columns' own M3 supply straps (the IO blocks', `layout.add_supply_straps`):
#: x (nm, from the column's left edge, or back from its right) and net.
COLUMN_STRAPS = {"left": {"VDD": 50}, "right": {"VDD": 212, "VSS": 176}}


def _column_ties(
    supply: dict[str, dict[str, int]], width: int, foot: int, tracks: int, taken: list[Shape], name: str
) -> list[Tie]:
    """One column's M4 ties from its M3 supply straps to the macro's M5 straps,
    each on the M4 track nearest the column's middle that is clear of `taken`.

    The left ``VSS`` M3 (x 5-23 nm) is too near the macro's edge for a V3's
    M4 pad; the column's rails join it to the right one."""
    ties: list[Tie] = []
    for side, nets in COLUMN_STRAPS.items():
        for net, x in nets.items():
            line = x if side == "left" else width - x
            mid = foot + COLUMN // 2
            first = mid + (tracks - mid) % LATTICE
            candidates = sorted(range(first - 24 * LATTICE, first + 24 * LATTICE + 1, LATTICE), key=lambda c: abs(c - mid))
            for y in candidates:
                if not foot + 36 <= y <= foot + COLUMN - 36:
                    continue
                tie = Tie(net, (line,), (supply[side][net],), y)
                if not any(conflict(tie.shape, s) for s in [*taken, *(t.shape for t in ties)]):
                    ties.append(tie)
                    break
            else:
                raise RuntimeError(f"{name}: no M4 track for the {side} {net} tie at the column at {foot} nm")
    return ties


def _tie_outer_vss(cell: Any, width: float, top: float) -> None:
    """Finish the right VSS strap on the last column's overhanging M1 rail.

    Interior seams get this contact from the next column. The final M1
    rail lies outside the placement boundary, so add_supply_straps skips
    it. Both stacks have the same orientation before placement.
    """
    x = width - COLUMN_STRAPS["right"]["VSS"] / 1000
    rail = top + 0.0135
    for layer, half in (("V1", VIA_HALF), ("M2", PAD_HALF_X), ("V2", VIA_HALF)):
        rect(cell, (x - half, rail - VIA_HALF, x + half, rail + VIA_HALF), LAYERS[layer]["layer"])
    rect(cell, (x - VIA_HALF, top, x + VIA_HALF, rail + VIA_HALF), M3)


def _close_gate_ends(cell: Any, column: Any, foot: int) -> None:
    """The last column's open top edge: a tap's gates end 12 nm past their
    neighbours, alone there (``GATE.S.3``), so the gates on either side of
    each are drawn on to its end.  The band closes the first
    column's bottom edge."""
    gates: dict[int, tuple[int, int]] = {}
    for p in column.get_polygons(depth=None):
        if p.layer == GATE and p.datatype == 0:
            (x0, y0), (x1, y1) = p.bounding_box()
            if y1 * 1000 > COLUMN - 60:
                x = round((x0 + x1) * 500)
                gates[x] = max(gates.get(x, (0, 0)), (round(y1 * 1000), round(y0 * 1000)))
    top = max(end for end, _ in gates.values())
    for x, (end, _) in sorted(gates.items()):
        if end == top:
            continue
        if any(gates.get(x + d, (0, 0))[0] == top for d in (-GATE_PITCH, GATE_PITCH)):
            rect(cell, ((x - 10) / 1000, (foot + end - 2) / 1000, (x + 10) / 1000, (foot + top) / 1000), GATE)


def _io_m4(column: Any, width: float) -> list[Shape]:
    """The column's merged M4 shapes, sorted by row for fast stack track checks."""
    _ = width
    by_y: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in column.get_polygons(depth=None):
        if p.layer != M4:
            continue
        (x0, y0), (x1, y1) = p.bounding_box()
        by_y.setdefault((round(y0 * 1000), round(y1 * 1000)), []).append(
            (round(x0 * 1000), round(x1 * 1000))
        )
    merged: list[Shape] = []
    for (y0, y1), segs in by_y.items():
        segs.sort()
        cx0, cx1 = segs[0]
        for sx0, sx1 in segs[1:]:
            if sx0 <= cx1 + 2:
                cx1 = max(cx1, sx1)
            else:
                merged.append(Shape(cx0, y0, cx1, y1))
                cx0, cx1 = sx0, sx1
        merged.append(Shape(cx0, y0, cx1, y1))
    return merged


def build_stack(
    cells: CellLibrary, spec: MacroSpec, half: str, entries: Mapping[str, float | Sequence[float]],
    supply: dict[str, dict[str, int]], tracks: int = 12,
    parallel: Mapping[str, Sequence[float]] | None = None,
) -> Stack:  # fmt: skip
    """`half`'s stack, drawn upward from y = 0 (the band's edge).

    `entries` gives the x (um, or tuple of x for parallel risers) of each M5
    line the band hands over (the IO controls and this half's ``DL<i>``);
    `supply` the macro's supply straps (`sram6t.supply.straps`).  The macro's
    M4 tracks are `tracks` nm past a multiple of 48 in the stack's frame.
    `parallel` adds M5 lines (x, um) to an IO control that the band does not
    hand over: each starts at the first column's drop, and every column's
    drop joins it to the net's other lines.
    """
    gdstk = require_gdstk()
    library = cells.library
    bits = tuple(spec.halves[half])
    n = len(bits)
    if not n:
        raise ValueError(f"half {half} holds no bits")
    name = f"sram1r1w_stack{half}_{spec.words}x{spec.bits}"
    # Each column's bit; the replica column (None) stands first in its half.
    slots: list[int | None] = [None, *bits] if half == REPLICA_HALF else list(bits)
    n = len(slots)
    ys = [j * COLUMN for j in range(n)]
    specs = [
        replace(spec.replica_column if i is None else spec.column, m4_track=(tracks - y) % LATTICE)
        for i, y in zip(slots, ys, strict=True)
    ]
    columns = [build_column(cells, s) for s in specs]
    _, _, width, _ = edge_boundary(columns[0])
    w_nm = round(width * 1000)
    height = n * COLUMN
    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    for col, y in zip(columns, ys, strict=True):
        cell.add(gdstk.Reference(col, (0, y / 1000)))
    pins = _pins(columns[0])
    straps = {net: x for net, x in supply["right"].items()}

    def um(v: float) -> float:
        return v / 1000

    # ── Drops ────────────────────────────────────────────────────────────────
    m4_cache: dict[str, list[Shape]] = {}
    obstacles: list[Shape] = []
    for col, y in zip(columns, ys, strict=True):
        if col.name not in m4_cache:
            m4_cache[col.name] = _io_m4(col, width)
        obstacles += [Shape(s.x0, s.y0 + y, s.x1, s.y1 + y) for s in m4_cache[col.name]]
    x5 = {net: _riser_xs(entries[net]) for p in PORTS for net in column_lines(p)}
    extra = {net: _riser_xs(tuple(xs)) for net, xs in (parallel or {}).items() if xs}
    for net, xs in extra.items():
        if net not in x5:
            raise ValueError(f"{net} is not an IO control the stack carries")
        if set(xs) & {x for v in x5.values() for x in v}:
            raise ValueError(f"{net}'s parallel lines sit on another line's track")
    dl = {i: _riser_xs(entries[f"DL<{i}>"])[0] for i in bits}
    placed = {}
    targets: dict[tuple[str, int], tuple[int, tuple[int, ...]]] = {}  # (pin, column) -> (pin x, far xs)
    for j, (i, y) in enumerate(zip(slots, ys, strict=True)):
        for pin in pins:
            if pin in x5:
                targets[pin, j] = (pins[pin][0], tuple(sorted((*x5[pin], *extra.get(pin, ())))))
        # The replica's D is on VSS (it writes the 0 its replica row holds),
        # and its Q goes nowhere.
        targets["D", j] = (pins["D"][0], (supply["left"]["VSS"] if i is None else dl[i],))
        if i is not None:
            targets["Q", j] = (pins["Q"][0], (w_nm - 6,))
        targets["oe", j] = (pins["oe"][0], (straps["VDD"],))
        targets["oeb", j] = (pins["oeb"][0], (straps["VSS"],))
        lo_y, hi_y = y - 96, y + COLUMN + 96
        col_obs = [s for s in obstacles if s.y1 >= lo_y and s.y0 <= hi_y]
        for group in GROUPS:
            wanted = []
            for pin in (p for p in group if (p, j) in targets):
                px, y0, y1 = pins[pin]
                tpx, fars = targets[pin, j]
                lo, hi = span(tpx, *fars)
                if pin == "Q":  # to the edge: its M4 ends there
                    hi = w_nm
                wanted.append((f"{pin}@{j}", (lo, hi), y, (y0 + V3_PAD, y1 - V3_PAD)))
            local_placed = [jog.shape for jog in placed.values() if jog.shape.y1 >= lo_y and jog.shape.y0 <= hi_y]
            placed |= pack_on_tracks(wanted, [*col_obs, *local_placed], tracks)
    for (pin, j), (px, fars) in targets.items():
        jog = placed[f"{pin}@{j}"]
        hi = w_nm if pin == "Q" else jog.hi
        rect(cell, (um(jog.lo), um(jog.y - 12), um(hi), um(jog.y + 12)), M4)
        cell.add(gdstk.Reference(via34, (um(px), um(jog.y))))
        if pin != "Q":
            for far in fars:
                cell.add(gdstk.Reference(via45, (um(far), um(jog.y))))
        if pin == "Q":
            cell.add(gdstk.Label(f"DOUT<{slots[j]}>", (width - 0.005, um(jog.y)), layer=M4, texttype=PIN_TEXTTYPE))
        tie = {"oe": "VDD", "oeb": "VSS", "D": "VSS" if slots[j] is None else None}.get(pin)
        if tie:  # its strap is the macro's: named here, as the columns' rails are
            cell.add(gdstk.Label(tie, (um((jog.lo + jog.hi) / 2), um(jog.y)), layer=M4, texttype=PIN_TEXTTYPE))

    def lattice_up(v: int, j: int) -> int:
        return ys[j] + LATTICE * -(-(v - ys[j]) // LATTICE)

    lines: list[tuple[int, int, int]] = []  # M5: x, y0, y1
    for net, xs in x5.items():
        y_top = lattice_up(placed[f"{net}@{n - 1}"].y + 23, n - 1)
        for x in xs:
            lines.append((x, 0, y_top))
        # A parallel line starts below the first column's drop, clear of the band.
        y_first = lattice_up(placed[f"{net}@0"].y - 23 - LATTICE, 0)
        for x in extra.get(net, ()):
            lines.append((x, y_first, y_top))
    for j, i in enumerate(slots):
        if i is not None:
            lines.append((dl[i], 0, lattice_up(placed[f"D@{j}"].y + 23, j)))
    if half == REPLICA_HALF:  # RBLR: up to the replica's bitline, and a V4 onto it
        rblr, tap_y = _riser_xs(entries["RBLR"])[0], replica_tap(cells, spec)[3]
        lines.append((rblr, 0, lattice_up(tap_y + 23, 0)))
        cell.add(gdstk.Reference(via45, (um(rblr), um(tap_y))))
        cell.add(gdstk.Label("RBLR", (um(rblr), 0.005), layer=M5, texttype=PIN_TEXTTYPE))
    seen: dict[int, list[tuple[int, int]]] = {}
    for x, y0, y1 in lines:
        for a, b in seen.get(x, []):
            if y0 < b + 40 and a < y1 + 40:
                raise RuntimeError(f"two M5 lines meet on the track at x = {x} nm")
        seen.setdefault(x, []).append((y0, y1))
        rect(cell, (um(x - 12), um(y0), um(x + 12), um(y1)), M5)

    # ── Labels ───────────────────────────────────────────────────────────────
    for net, xs in x5.items():
        for x in xs:
            cell.add(gdstk.Label(net, (um(x), 0.005), layer=M5, texttype=PIN_TEXTTYPE))
    for i in bits:
        cell.add(gdstk.Label(f"DL<{i}>", (um(dl[i]), 0.005), layer=M5, texttype=PIN_TEXTTYPE))
    for lb in columns[0].labels:
        match = re.fullmatch(r"([WR]WL)\[(\d+)\]", lb.text)
        if match:
            cell.add(gdstk.Label(f"{match[1]}{half}[{match[2]}]", tuple(lb.origin), layer=lb.layer, texttype=PIN_TEXTTYPE))
    for col, y in zip(columns, ys, strict=True):  # every column's supply labels: the deck joins them by name
        for lb in col.labels:
            if lb.text in ("VDD", "VSS"):
                cell.add(gdstk.Label(lb.text, (lb.origin[0], lb.origin[1] + um(y)), layer=lb.layer, texttype=PIN_TEXTTYPE))
    ties = []
    for j, y in enumerate(ys):
        lo_y, hi_y = y - 96, y + COLUMN + 96
        taken = [
            *(s for s in obstacles if s.y1 >= lo_y and s.y0 <= hi_y),
            *(jog.shape for jog in placed.values() if jog.shape.y1 >= lo_y and jog.shape.y0 <= hi_y),
            *(t.shape for t in ties if t.shape.y1 >= lo_y and t.shape.y0 <= hi_y),
        ]
        ties += _column_ties(supply, w_nm, y, tracks, taken, name)
    draw_ties(cell, library, ties)
    _tie_outer_vss(cell, width, um(height))
    _close_gate_ends(cell, columns[-1], ys[-1])
    rect(cell, (0, 0, width, um(height)), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    blocks: dict[str, str] = {}
    for s in dict.fromkeys(specs):
        for key, text in _cdl_blocks(column_netlist(cells, s)).items():
            blocks.setdefault(key, text)
    out = [*blocks.values()]
    pin_list = stack_pins(spec, half)
    out.append(f".SUBCKT {name} {' '.join(pin_list)}")
    for j, (s, i) in enumerate(zip(specs, slots, strict=True)):
        own = replica_nets(spec) if i is None else {"D": f"DL<{i}>", "Q": f"DOUT<{i}>", "oe": "VDD", "oeb": "VSS"}
        nets = []
        for p in column_pins(s):
            m = re.fullmatch(r"([WR]WL)\[(\d+)\]", p)
            nets.append(f"{m[1]}{half}[{m[2]}]" if m else own.get(p, p))
        out.append(f"X{j} {' '.join(nets)} {s.name}")
    out += [f".ENDS {name}", ".END", ""]
    return Stack(cell, half, bits, um(height), "\n".join(out), tuple(pin_list))


def _via_cells(library: Any) -> tuple[Any, Any]:
    from .strips import _via_cells as via_cells

    return via_cells(library)
