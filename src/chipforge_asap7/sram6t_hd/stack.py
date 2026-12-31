"""One half word's column stack for the split 6T 1:1:1 HD macro.

Mirrors :mod:`chipforge_asap7.sram6t.stack` for the 864 nm (4 x 216 nm) HD
column height and 270 nm (216 + 54 nm) end row.  Because ``864 nm = 18 * 48 nm``
is an exact integer multiple of M4 pitch, every column in the stack shares one
single M4 track phase (zero alternating two-phase spine variants, zero
off-track M4 jogs).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.strips import _via_cells
from ..sram6t.control_end import _snap_track
from ..sram6t.jogs import TRACK_OFFSET, Shape, conflict, on_tracks, pack_on_tracks, span
from ..sram6t.stack import THROUGH_PINS, _cdl_blocks, _riser_xs
from ..sram6t.supply import GRID_X
from ..sram6t.supply import PAD as STRAP_PAD
from .array import END_ROW_HEIGHT, END_ROW_MARGIN, half_geometry
from .bitline_mux_216 import ROW_216
from .cells import CellLibrary
from .column import (
    M3_SPACE,
    MUX,
    ColumnSpec,
    build_column,
    column_netlist,
    column_pins,
    io_spec,
)
from .periphery import MacroSpec, wordline_net
from .supply import column_ties, draw_ties

__all__ = ["COLUMN", "END", "LOCAL_NETS", "THROUGH_PINS", "WINDOWS", "Stack", "build_stack", "stack_pins"]

M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
#: One 1:1:1 HD column height: 4 x 216 = 864 nm (exact 18 x 48 nm M4 pitch).
COLUMN = MUX * ROW_216
#: Dummy end row + margin: 216 + 54 = 270 nm (exact 10 x 27 nm fin pitch).
END = round((END_ROW_HEIGHT + END_ROW_MARGIN) * 1000)
LATTICE = 48
#: Spine pins each column drops a shared M5 line into, and the macro's nets.
LOCAL_NETS: dict[str, str] = {
    "SAE": "SAE",
    "WRENA": "wrena",
    "WRENAN": "wrenan",
    "DLCK": "DLCK",
    "DLCKB": "DLCKB",
}
#: Column-frame M4 drop windows (nm) inside the 864 nm spine:
#: - Lower group (WRENAN, WRENA, DLCK, DLCKB): [252..426] (4 exact 48 nm tracks
#:   between SAN and VSS tie across all 48 M4 phases; WRENAN starts at 270 nm)
#: - Supply ties (VSS, VDD): 462 / 510 (p=30 -> 462/510, p=12 -> 444/492)
#: - Upper group: SAE & Q in [540, 640] (<= y_din - 96), leaving an empty guard
#:   track below DIN<i> on the topmost upper track y_din = y_qa - 48 in [660, 732].
WINDOWS: dict[str, tuple[int, int]] = {
    "DIN": (660, 732),
    "Q": (540, 640),
    "SAE": (540, 640),
    "WRENAN": (270, 426),
    "WRENA": (252, 426),
    "DLCK": (252, 426),
    "DLCKB": (252, 426),
}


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
    return [
        *wls,
        *through,
        *LOCAL_NETS.values(),
        *(f"DIN<{i}>" for i in bits),
        *(f"DOUT<{i}>" for i in bits),
        "VDD",
        "VSS",
    ]


def _allocate_dout_tracks(
    bits: tuple[int, ...],
    q_x: int,
    io_x: int,
    io_w: int,
    width_nm: int,
    used_m5: set[int],
    supply: dict[str, dict[str, int]] | None,
) -> dict[int, int]:
    """Allocate one M5 track per bit for ``DOUT<i>`` around ``q_x``, staying inside
    the spine whenever space permits (all <= 64 bits fit inside the 4482 nm spine)."""
    blocked = set(used_m5)
    if supply:
        for side in supply.values():
            for sx in side.values():
                blocked.update((sx - LATTICE, sx, sx + LATTICE))
    centre = _snap_track(q_x)
    spine_lo, spine_hi = io_x + LATTICE, io_x + io_w - LATTICE
    macro_lo, macro_hi = LATTICE, width_nm - LATTICE
    chosen: list[int] = []
    seen = set(blocked)
    for lo, hi in ((spine_lo, spine_hi), (macro_lo, macro_hi)):
        step = 0
        while len(chosen) < len(bits):
            cands = (centre,) if step == 0 else (centre + step * LATTICE, centre - step * LATTICE)
            if all(c < lo or c > hi for c in cands):
                break
            for c in cands:
                if lo <= c <= hi and c not in seen:
                    seen.add(c)
                    chosen.append(c)
                    if len(chosen) == len(bits):
                        break
            step += 1
        if len(chosen) == len(bits):
            break
    if len(chosen) < len(bits):
        raise RuntimeError(f"no M5 tracks for {len(bits)} DOUT lines in {width_nm} nm stack")
    return {bit: x for bit, x in zip(bits, sorted(chosen), strict=True)}


def _column_specs(spec: MacroSpec, n: int, tracks: int = TRACK_OFFSET) -> list[ColumnSpec]:
    """Column specs for a stack of `n` 864 nm columns; all share one M4 phase."""
    m4_phase = (tracks - END) % LATTICE
    return [
        replace(spec.column, bottom=j == 0, top=j == n - 1, m4_track=m4_phase)
        for j in range(n)
    ]


def _spine_m4(column: Any) -> list[Shape]:
    out = []
    for p in column.get_polygons(apply_repetitions=True, include_paths=True, depth=None):
        if p.layer == M4:
            (x0, y0), (x1, y1) = p.bounding_box()
            out.append(Shape(round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000)))
    return out


def build_stack(
    cells: CellLibrary,
    spec: MacroSpec,
    half: str,
    entries: Mapping[str, float | Sequence[float]],
    supply: dict[str, dict[str, int]] | None = None,
    tracks: int = TRACK_OFFSET,
) -> Stack:
    """Build `half`'s stack of 864 nm split columns upward from ``y = 0``."""
    gdstk = require_gdstk()
    library = cells.library
    bits = tuple(spec.halves[half])
    n = len(bits)
    if not n:
        raise ValueError(f"half {half} holds no bits")
    name = f"sram6t_hd_stack{half}_{spec.words}x{spec.bits}"
    io = io_spec()
    io_x = round(half_geometry(cells, spec.wordlines)["width"] * 1000)
    pins = io.pin_positions

    def pin_x(pin: str) -> int:
        return io_x + round(pins[pin][1][0])

    specs = _column_specs(spec, n, tracks)
    columns = [build_column(cells, s) for s in specs]
    _, _, width, _ = edge_boundary(columns[0])
    ys = [END + j * COLUMN for j in range(n)]
    height = 2 * END + n * COLUMN
    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    for col, y in zip(columns, ys, strict=True):
        cell.add(gdstk.Reference(col, (0.0, y / 1000.0)))

    def um(v: float) -> float:
        return v / 1000.0

    # ── Spine M4 obstacles + supply ties ─────────────────────────────────────
    obstacles: list[Shape] = []
    supply_ties = []
    # Every column shares one M4 phase (864 % 48 == 0), so compute base spine M4 once.
    base_spine_m4 = _spine_m4(build_column(cells, replace(specs[0], bottom=False, top=False)))
    for s, y in zip(specs, ys, strict=True):
        spine = [Shape(m.x0, m.y0 + y, m.x1, m.y1 + y) for m in base_spine_m4]
        obstacles += spine
        if supply:
            supply_ties += column_ties(io_x, supply, y, s.m4_track, spine)
    draw_ties(cell, library, supply_ties)
    obstacles += [t.shape for t in supply_ties]

    x5 = {net: _riser_xs(entries[net]) for net in LOCAL_NETS.values()}
    used_m5 = {x for xs in x5.values() for x in xs}
    width_nm = round(width * 1000)
    track = _allocate_dout_tracks(
        bits, pin_x("Q"), io_x, io.width, width_nm, used_m5, supply
    )

    # Right-edge horizontal M4 DIN<i> bars (0 mod 24 nm ends, aligned with VSS tie).
    din_pin = pin_x("DIN")
    din_lo = (din_pin - 24) // GRID_X * GRID_X
    if supply:
        din_hi = -(-(supply["right"]["VSS"] + STRAP_PAD) // GRID_X) * GRID_X
    else:
        din_hi = (width_nm // GRID_X) * GRID_X

    din_ys: dict[int, int] = {}
    placed = {}
    for j, (i, y) in enumerate(zip(bits, ys, strict=True)):
        din_cands = [y + c for c in reversed(on_tracks(y, *WINDOWS["DIN"], tracks))]
        din_y = None
        for cy in din_cands:
            cand_shape = Shape(din_lo, cy - 12, din_hi, cy + 12)
            if not any(conflict(cand_shape, s) for s in obstacles):
                din_y = cy
                obstacles.append(cand_shape)
                break
        if din_y is None:
            raise RuntimeError(f"no M4 track for DIN<{i}> in column {j} (y={y} nm)")
        din_ys[i] = din_y

        jobs = {
            "Q": (pin_x("Q"), track[i]),
            "SAE": (pin_x("SAE"), *x5["SAE"]),
            "WRENAN": (pin_x("WRENAN"), *x5["wrenan"]),
            "WRENA": (pin_x("WRENA"), *x5["wrena"]),
            "DLCK": (pin_x("DLCK"), *x5["DLCK"]),
            "DLCKB": (pin_x("DLCKB"), *x5["DLCKB"]),
        }
        for group in (("Q", "SAE"), ("WRENAN", "WRENA", "DLCK", "DLCKB")):
            wanted = [(f"{key}@{j}", span(*jobs[key]), y, WINDOWS[key]) for key in group]
            placed |= pack_on_tracks(
                wanted, [*obstacles, *(jog.shape for jog in placed.values())], tracks
            )

    def lattice(v: int, j: int, up: bool) -> int:
        k = (v - ys[j]) / LATTICE
        return ys[j] + LATTICE * (int(-(-k // 1)) if up else int(k // 1))

    lines: list[tuple[int, int, int]] = []
    for j, i in enumerate(bits):
        dy = din_ys[i]
        rect(cell, (um(din_lo), um(dy - 12), um(din_hi), um(dy + 12)), M4)
        cell.add(gdstk.Reference(via34, (um(din_pin), um(dy))))
        for key, pin, others in (
            ("Q", pin_x("Q"), (track[i],)),
            ("SAE", pin_x("SAE"), x5["SAE"]),
            ("WRENAN", pin_x("WRENAN"), x5["wrenan"]),
            ("WRENA", pin_x("WRENA"), x5["wrena"]),
            ("DLCK", pin_x("DLCK"), x5["DLCK"]),
            ("DLCKB", pin_x("DLCKB"), x5["DLCKB"]),
        ):
            jog = placed[f"{key}@{j}"]
            rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
            cell.add(gdstk.Reference(via34, (um(pin), um(jog.y))))
            for other in others:
                cell.add(gdstk.Reference(via45, (um(other), um(jog.y))))
        q = placed[f"Q@{j}"]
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

    # ── Spine through-lines across the 270 nm bottom end row ─────────────────
    for pin in THROUGH_PINS:
        x = pin_x(pin)
        rect(cell, (um(x - 9), 0.0, um(x + 9), um(END + 30)), M3)
        if spec.prechn_strap_nm and pin.startswith("PRECHN"):
            far = x + (1 if pin.endswith("_R") else -1) * (9 + M3_SPACE + spec.prechn_strap_nm)
            rect(cell, (um(min(x, far)), 0.0, um(max(x, far)), um(END + 30)), M3)

    # ── Top-level stack pin labels ───────────────────────────────────────────
    labels: list[tuple[str, float, float, int]] = []
    for pin, net in THROUGH_PINS.items():
        labels.append((net, um(pin_x(pin)), 0.005, M3))
    for net, xs in x5.items():
        for x in xs:
            labels.append((net, um(x), 0.005, M5))
    for i in bits:
        labels.append((f"DIN<{i}>", um(din_hi - 10), um(din_ys[i]), M4))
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
    rect(cell, (0.0, 0.0, width, um(height)), BOUNDARY)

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
                nets.append({"DIN": f"DIN<{i}>", "Q": f"DOUT<{i}>"}.get(p, p))
        out.append(f"X{j} {' '.join(nets)} {s.name}")
    out += [f".ENDS {name}", ".END", ""]
    return Stack(cell, half, bits, um(height), "\n".join(out), tuple(stack_pin_list))
