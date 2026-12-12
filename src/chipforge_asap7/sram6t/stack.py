"""One half word's column stack: its bits' columns, stacked on the centre band.

Each half word's columns (`column.build_column`) stand one on another,
spine over spine, the first on the band (`centre.build_centre_band`) and
the stack closed by the dummy end rows below the first and above the last.
The lower half's stack is this one turned over::

    ── top end row ─────────────────────────────────────────────
       column n-1:  half | spine | half          Q<n-1> → DOUT up
       ...
       column 0:    half | spine | half
    ── bottom end row ──────────────────────────────────────────
    ── the band's edge: WL, YSEL/YSELN/PRECHN on M3; SAE, wrena,
       wrenan and DL<i> on M5 ─────────────────────────────────────

What runs where:

* **Wordlines** run up every column on M3 (the bitcells' own), from the
  band's strips.
* **The spine's through-lines** (``YSEL``, ``YSELN``, ``PRECHN``, both
  sides') run up every spine on M3.  The band hands them over on M3 at their
  pins; the stack carries them across the bottom end row.
* **``SAE``, ``wrena``, ``wrenan``** stop in each spine, so each is an M5 line
  up the stack from where the band hands it over, with a drop into every
  column: an M4 jog from the line to a V3 on the column's pin.
* **Each bit's ``DL<i>``** is an M5 line up to its column, dropping into
  ``D``.  Above it, on the same track, its ``Q`` rises on M5 to the stack's
  far edge, as ``DOUT<i>``.
* **``OE`` and ``OEB``** are tied in each column, on M4, to the spine's own
  ``VDD`` and ``VSS`` lines beside them: the macro's output latch is always
  transparent while it reads.

The drops sit where the spine leaves M4 free: ``WRENAN``, ``WRENA`` and
``D`` reach only below the spine's first M4 row; ``SAE``, ``Q``, ``OE`` and
``OEB`` above its last.  `jogs.pack_on_tracks` puts each window's jogs on
the macro's M4 tracks there, clear of the spine's M4 and of each other.
Each column draws its spine's M4 on those tracks too (`ColumnSpec.m4_track`):
1080 nm is 22.5 tracks, so even and odd columns are two spine variants.  M5 line ends in a column are on a
48 nm lattice from the column's foot, so ends on neighbouring tracks are
aligned or 48 nm apart.

Units are um, nm where named.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.strips import _via_cells
from .array import END_ROW_HEIGHT, END_ROW_MARGIN, half_geometry
from .cells import CellLibrary
from .column import (
    M3_SPACE,
    ColumnSpec,
    build_column,
    column_netlist,
    column_pins,
    io_spec,
)
from .jogs import TRACK_OFFSET, Shape, pack_on_tracks, span
from .periphery import MacroSpec, wordline_net
from .supply import column_ties, draw_ties

__all__ = ["LOCAL_NETS", "THROUGH_PINS", "Stack", "build_stack", "stack_pins"]

M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
COLUMN = 1080  # nm: four bitcell rows, one spine
END = round((END_ROW_HEIGHT + END_ROW_MARGIN) * 1000)  # nm: an end row and its margin
LATTICE = 48
#: The spine's through-line pins and the stack's net on each.  The two
#: sides' ``PRECHN`` are one net, joined in the band, not in the stack.
THROUGH_PINS = {
    "PRECHN": "PRECHN", "PRECHN_R": "PRECHN_R",
    **{f"{n}[{r}]": f"{n}[{r}]" for n in ("YSEL", "YSELN", "YSEL_R", "YSELN_R") for r in range(4)},
}  # fmt: skip
#: The spine pins each column drops a shared M5 line into, and the macro's nets.
LOCAL_NETS = {"SAE": "SAE", "WRENA": "wrena", "WRENAN": "wrenan"}
#: Column-frame windows (nm) for each drop's jog: where the pin's M3 takes a
#: V3 (its pad 17 nm inside the M3's ends) and the spine's M4 leaves room
#: in either of its M4 phases (`ColumnSpec.m4_track`): below its first M4
#: line pair 144-240 nm (it keeps 168-216 clear in both), above its last
#: from 809 nm.  Each jog takes an M4 track in its window where it can; the
#: packer checks every candidate against the spine's M4 itself.
WINDOWS = {
    "Q": (997, 1077), "OE": (926, 1077), "OEB": (926, 1077), "SAE": (809, 995),
    "WRENAN": (144, 200), "WRENA": (169, 240), "D": (144, 240),
}  # fmt: skip


@dataclass(frozen=True)
class Stack:
    cell: Any
    half: str
    bits: tuple[int, ...]
    height: float
    netlist: str
    pins: tuple[str, ...]


def stack_pins(spec: MacroSpec, half: str) -> list[str]:
    bits = spec.halves[half]
    wls = [wordline_net(half, side, k) for side in ("L", "R") for k in range(spec.wordlines)]
    through = list(dict.fromkeys(THROUGH_PINS.values()))
    return [*wls, *through, *LOCAL_NETS.values(), *(f"DL<{i}>" for i in bits),
            *(f"DOUT<{i}>" for i in bits), "VDD", "VSS"]  # fmt: skip


def _column_specs(spec: MacroSpec, n: int, tracks: int | None = None) -> list[ColumnSpec]:
    """Each column of a stack of `n`; given the stack frame's M4 tracks
    (`tracks` nm past a multiple of 48), each on its own (`ColumnSpec.m4_track`)."""
    def track(j: int) -> int | None:
        return None if tracks is None else (tracks - END - j * COLUMN) % LATTICE

    return [replace(spec.column, bottom=j == 0, top=j == n - 1, m4_track=track(j)) for j in range(n)]


def _spine_m4(column: Any) -> list[Shape]:
    out = []
    for p in column.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.layer == M4:
            (x0, y0), (x1, y1) = p.bounding_box()
            out.append(Shape(round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)))
    return out


def _cdl_blocks(text: str) -> dict[str, str]:
    """Each ``.SUBCKT`` block of `text`, by name, with the comment lines before it."""
    blocks, lines, name = {}, [], None
    for line in text.splitlines():
        if line.upper().startswith(".SUBCKT"):
            name = line.split()[1]
        if line.upper() == ".END":
            continue
        lines.append(line)
        if line.upper().startswith(".ENDS") and name:
            blocks[name] = "\n".join(lines)
            lines, name = [], None
    return blocks


def _riser_xs(entry: float | Sequence[float]) -> tuple[int, ...]:
    """Riser x-coordinate(s) in nm from a single um value or sequence of um values."""
    if isinstance(entry, (int, float)):
        return (round(entry * 1000),)
    return tuple(sorted(round(x * 1000) for x in entry))


def build_stack(
    cells: CellLibrary, spec: MacroSpec, half: str, entries: Mapping[str, float | Sequence[float]],
    supply: dict[str, dict[str, int]] | None = None, tracks: int = TRACK_OFFSET,
) -> Stack:
    """`half`'s stack, drawn upward from y = 0 (the band's edge).

    `entries` gives the x (um, or tuple of x for parallel risers) of each M5
    line the band hands over: ``SAE``, ``wrena``, ``wrenan`` and this half's
    ``DL<i>``; `supply` the macro's supply straps (`supply.straps`), to which
    each column is tied.  The macro's M4 tracks are `tracks` nm past a
    multiple of 48 in the stack's frame; each jog takes one.
    """  # fmt: skip
    gdstk = require_gdstk()
    library = cells.library
    bits = tuple(spec.halves[half])
    n = len(bits)
    if not n:
        raise ValueError(f"half {half} holds no bits")
    name = f"sram6t_stack{half}_{spec.words}x{spec.bits}"
    io = io_spec()
    io_x = round(half_geometry(cells, spec.wordlines)["width"] * 1000)
    pins = io.pin_positions

    def pin_x(pin: str) -> int:
        return io_x + round(pins[pin][1][0])

    specs = _column_specs(spec, n, tracks)
    columns = [build_column(cells, s) for s in specs]
    _, _, width, _ = edge_boundary(columns[0])
    ys = [END + j * COLUMN for j in range(n)]  # each column's foot, nm
    height = 2 * END + n * COLUMN
    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    for col, y in zip(columns, ys, strict=True):
        cell.add(gdstk.Reference(col, (0, y / 1000)))

    def um(v: float) -> float:
        return v / 1000

    # ── Drops ────────────────────────────────────────────────────────────────
    obstacles, supply_ties = [], []
    for s, y in zip(specs, ys, strict=True):
        spine = [Shape(m.x0, m.y0 + y, m.x1, m.y1 + y) for m in
                 _spine_m4(build_column(cells, replace(s, bottom=False, top=False)))]  # fmt: skip
        obstacles += spine
        if supply:
            supply_ties += column_ties(io_x, supply, y, s.m4_track, spine)
    draw_ties(cell, library, supply_ties)
    obstacles += [t.shape for t in supply_ties]
    x5 = {net: _riser_xs(entries[net]) for net in LOCAL_NETS.values()}
    track = {i: _riser_xs(entries[f"DL<{i}>"])[0] for i in bits}
    vdd_r, vss_r = pin_x("VDD.R"), pin_x("VSS.R")
    # Each column's jogs, as many on the macro's M4 tracks as fit.  A column
    # 1080 nm tall puts every other column's foot 24 nm off the track
    # lattice, which leaves its low window one track for three jogs; the two
    # that overlap in x cannot share it.
    placed = {}
    for j, (i, y) in enumerate(zip(bits, ys, strict=True)):
        jobs = {
            "Q": (pin_x("Q"), track[i]),
            "OEB": (pin_x("OEB"), vss_r),
            "OE": (pin_x("OE"), vdd_r),
            "SAE": (pin_x("SAE"), *x5["SAE"]),
            "WRENAN": (pin_x("WRENAN"), *x5["wrenan"]),
            "WRENA": (pin_x("WRENA"), *x5["wrena"]),
            "D": (pin_x("D"), track[i]),
        }
        for group in (("Q", "OEB", "OE", "SAE"), ("WRENAN", "WRENA", "D")):
            wanted = [(f"{key}@{j}", span(*jobs[key]), y, WINDOWS[key]) for key in group]
            placed |= pack_on_tracks(wanted, [*obstacles, *(jog.shape for jog in placed.values())], tracks)

    def lattice(v: int, j: int, up: bool) -> int:
        """`v` moved to the column's 48 nm lattice: up, or down."""
        k = (v - ys[j]) / LATTICE
        return ys[j] + LATTICE * (int(-(-k // 1)) if up else int(k // 1))

    lines: list[tuple[int, int, int]] = []  # M5: x, y0, y1
    for j, i in enumerate(bits):
        for key, pin, others in (
            ("Q", pin_x("Q"), (track[i],)),
            ("OEB", pin_x("OEB"), (vss_r,)),
            ("OE", pin_x("OE"), (vdd_r,)),
            ("SAE", pin_x("SAE"), x5["SAE"]),
            ("WRENAN", pin_x("WRENAN"), x5["wrenan"]),
            ("WRENA", pin_x("WRENA"), x5["wrena"]),
            ("D", pin_x("D"), (track[i],)),
        ):
            jog = placed[f"{key}@{j}"]
            rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
            cell.add(gdstk.Reference(via34, (um(pin), um(jog.y))))
            via = via34 if key in ("OE", "OEB") else via45
            for other in others:
                cell.add(gdstk.Reference(via, (um(other), um(jog.y))))
        q, d = placed[f"Q@{j}"], placed[f"D@{j}"]
        lines.append((track[i], 0, lattice(d.y + 23, j, True)))
        lines.append((track[i], lattice(q.y - 23, j, False), height))
    last = n - 1
    for pin, net in LOCAL_NETS.items():
        y_top = lattice(placed[f"{pin}@{last}"].y + 23, last, True)
        for x in x5[net]:
            lines.append((x, 0, y_top))
    seen: dict[int, list[tuple[int, int]]] = {}
    for x, y0, y1 in lines:
        for a, b in seen.get(x, []):
            if y0 < b + 40 and a < y1 + 40:
                raise RuntimeError(f"two M5 lines meet on the track at x = {x} nm")
        seen.setdefault(x, []).append((y0, y1))
        rect(cell, (um(x - 12), um(y0), um(x + 12), um(y1)), M5)

    # ── The through-lines across the bottom end row ──────────────────────────
    for pin in THROUGH_PINS:
        x = pin_x(pin)
        rect(cell, (um(x - 9), 0, um(x + 9), um(END + 30)), M3)
        if spec.prechn_strap_nm and pin.startswith("PRECHN"):
            # Its strap too, joined all the way: the line has no via here.
            far = x + (1 if pin.endswith("_R") else -1) * (9 + M3_SPACE + spec.prechn_strap_nm)
            rect(cell, (um(min(x, far)), 0, um(max(x, far)), um(END + 30)), M3)

    # ── Labels: each net once, where the band or the macro's edge meets it ──
    labels: list[tuple[str, float, float, int]] = []
    for pin, net in THROUGH_PINS.items():
        labels.append((net, um(pin_x(pin)), 0.005, M3))
    for net, xs in x5.items():
        for x in xs:
            labels.append((net, um(x), 0.005, M5))
    for i in bits:
        labels.append((f"DL<{i}>", um(track[i]), 0.005, M5))
        labels.append((f"DOUT<{i}>", um(track[i]), um(height - 5), M5))
    for lb in columns[0].labels:
        match = re.fullmatch(r"WL(_R)?\[(\d+)\]", lb.text)
        x, y = map(float, lb.origin)
        if match:
            net = wordline_net(half, "R" if match[1] else "L", int(match[2]))
            labels.append((net, x, y + um(ys[0]), lb.layer))
        elif lb.text in ("VDD", "VSS"):
            labels.append((lb.text, x, y + um(ys[0]), lb.layer))
    for text, x, y, layer in labels:
        cell.add(gdstk.Label(text, (x, y), layer=layer, texttype=PIN_TEXTTYPE))
    rect(cell, (0, 0, width, um(height)), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    blocks: dict[str, str] = {}
    for s in dict.fromkeys(specs):
        blocks |= _cdl_blocks(column_netlist(s))
    out = [*blocks.values()]
    stack_pin_list = stack_pins(spec, half)
    out.append(f".SUBCKT {name} {' '.join(stack_pin_list)}")
    for j, (s, i) in enumerate(zip(specs, bits, strict=True)):
        nets = []
        for p in column_pins(s):
            m = re.fullmatch(r"WL(_R)?\[(\d+)\]", p)
            if m:
                nets.append(wordline_net(half, "R" if m[1] else "L", int(m[2])))
            elif p in THROUGH_PINS:
                nets.append(THROUGH_PINS[p])
            elif p in LOCAL_NETS:
                nets.append(LOCAL_NETS[p])
            else:
                nets.append({"D": f"DL<{i}>", "Q": f"DOUT<{i}>", "OE": "VDD", "OEB": "VSS"}.get(p, p))
        out.append(f"X{j} {' '.join(nets)} {s.name}")
    out += [f".ENDS {name}", ".END", ""]
    return Stack(cell, half, bits, um(height), "\n".join(out), tuple(stack_pin_list))
