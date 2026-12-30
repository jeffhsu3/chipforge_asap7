"""The 6T macro's centre band: the wordline core with the control end inside it.

`chipforge_asap7.sram6t.band` draws the strips and the ``PS`` rank;
`chipforge_asap7.sram6t.control_end` the latches, the controller and the decode.
Here the control end stands between the two rank rows, each in its own gap::

    ── upper strips ────────────────────────────────────────────────────
       left rank row (R1)          │ literal stacks
    ── gap 1: PS and literal stacks on one M4 track ───────────────────
       control end: rows, channels, M5 risers
    ── gap 2 ──────────────────────────────────────────────────────────
       literal stacks │            right rank row (R2)
    ── lower strips (mirrored) ─────────────────────────────────────────

What crosses the control end does so on M5, over its rows:

* **PS lines.** Each leaves its rank row on M3, as in the core, and changes
  to M5 in the gap on that side (a V3, an M4 jog onto the nearest M5 track,
  a V4).  It crosses the control end on M5 and comes back to M3 in the far
  gap, then runs on to the far strips.  The control end's risers keep off
  these tracks and their neighbours.
* **Literals.** Each rank row's address literals leave its spine end on M2
  (as in the core).  Each runs on, on its own M2 track, to a riser of the
  control end's, then up a V2 and an M3 column to the gap's M4 track, and up
  to the riser through a V3 and a V4.  R1's literals stand right of the
  centre, R2's left of it, in the quarters the rank rows leave empty.
* **B lines.** Each ``B[j]`` rises on M5 by each strip's inner end, to the
  rail of each half's strip, through a V4; or, with a driver unit by each
  strip (`MacroSpec.b_split`), over its units, near the rails' middles.
* **The columns' lines.** Each spine line (``YSEL``, ``YSELN``, ``PRECHN``,
  ``SAE``, ``wrena``, ``wrenan``, both sides') and each bit's ``DL<i>`` rises
  on M5 near its spine pin, through the strips' empty space under the spine,
  to the band's outer edge: up and down for the spine lines, towards its own
  half for ``DL<i>``.  The column stack takes them there.

The macro's inputs are M4 pins at the band's right edge.  The replica column
(`replica.py`) stands above the control end, its ``RB`` and ``RBLR`` routed
inside the band.

The supplies (`supply.py`): the control end is narrowed by ``SUPPLY_MARGIN``
on the left, so the band's edges hold an M3 strap under each of the macro's
four M5 supply straps.  Every M1 rail of the band runs on to them, where
clear, and takes a V1/V2 onto its net's straps; V3/V4 drops join the M3
straps to the M5.

Every internal M5 end is 36 nm past an M4 track (12 nm past a multiple of
48), a multiple of 48, so ends on neighbouring tracks are aligned or 48 nm
apart; the risers that reach the band's edges end there together.  The gaps'
heights keep the lower strips' M4 on its tracks, as `band.rank_bands` does
for the bare core.

Units are um.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from ..devices.gate_row import GateRowSpec
from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.band import _row_cdl, _to_um, band_foot
from ..sram1r1w.strips import _via_cells
from .array import half_geometry
from .band import SIDES, _labels, _strip_net, rank_band_height, rank_layout_row
from .cells import CellLibrary
from .column import M3_SPACE, ColumnSpec, build_column, column_pins, io_spec
from .control_end import ControlEnd, Target, _snap_track, build_control_end
from .jogs import Shape, pack_jogs, span
from .periphery import SUPPLY_MARGIN_NM, MacroSpec, wordline_net
from .replica import (
    END,
    build_replica_column,
    replica_column_netlist,
    replica_nets,
    replica_targets,
)
from .replica import _name as replica_name
from .strips import build_strips, strips_netlist, strips_pins
from .supply import straps, tie_band

__all__ = ["CentreBand", "build_centre_band", "centre_targets"]

M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
V2 = LAYERS["V2"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
FIN = 27
TRACK = 48
#: M5 ends past a V4 on an M4 track: above it, and below it.  Both are
#: multiples of 48 from the track grid's 12 nm offset.
END_ABOVE = 36
END_BELOW = 60
#: Clearance from a row's edge, or the control end's, to a gap's track.
GAP_CLEAR = 36
#: From the control end's top channel's last trunk to gap 1's track: three tracks.
TRUNK_CLEAR = 3 * TRACK
#: The rank rows' bands, nm: the address latch row's.
RANK_BANDS = (243, 243)
#: The spine's pins and the macro's net on each.
SPINE_NETS = {
    "PRECHN": "PRECHN", "PRECHN_R": "PRECHN", "SAE": "SAE", "WRENA": "wrena", "WRENAN": "wrenan",
    **{f"{n}[{r}]": f"{n}[{r}]" for n in ("YSEL", "YSELN", "YSEL_R", "YSELN_R") for r in range(4)},
}  # fmt: skip
#: The spine lines that run through every column on M3: the band hands them
#: over on M3.  The others (``SAE``, ``wrena``, ``wrenan``) stop in each
#: spine, so they go on up the column stack on M5.
THROUGH_NETS = frozenset(n for n in SPINE_NETS.values() if n.startswith(("YSEL", "PRECHN")))
#: The control end's rows start this far (um) in from the band's left edge,
#: leaving the margin to the left supply straps' M3 (`supply.tie_band`).
SUPPLY_MARGIN = SUPPLY_MARGIN_NM / 1000
#: Clearance (nm) between the replica column and the control end or gap 1's track.
REPLICA_CLEAR = 72
#: Literal risers' spacing, um: their M4 pads in the gap keep 40 nm apart.
LITERAL_PITCH = 0.144


@dataclass(frozen=True)
class CentreBand:
    cell: Any
    column: Any
    strips: Any
    rows: dict[str, GateRowSpec]
    control: ControlEnd
    #: The band's y range in the cell (the strips' outer edges): the lower
    #: columns hang from `bottom`, the upper stand on `top`.
    bottom: float
    top: float
    netlist: str
    pins: tuple[str, ...]
    #: The replica column's y range in the cell.
    replica: tuple[float, float] = (0.0, 0.0)
    #: The supply straps' x (nm) at each edge (`supply.straps`).
    straps: dict[str, dict[str, int]] = field(default_factory=dict)


def _edge_nets(spec: MacroSpec) -> set[str]:
    nets = {"CLK", "CEB", "WEB"}
    nets |= {f"ADDR<{k}>" for k in range(spec.address_bits)}
    return nets | {f"DIN<{i}>" for i in range(spec.bits)}


def centre_targets(
    spec: MacroSpec, cells: CellLibrary, strips: Any, rows: dict[str, GateRowSpec], width: float
) -> list[Target]:
    """Where the band takes each net off the control end: x, and which way it goes."""
    io_x = half_geometry(cells, spec.wordlines)["width"]
    pins = io_spec().pin_positions
    centre = width / 2
    targets = [Target(net, io_x + pins[pin][1][0] / 1000) for pin, net in SPINE_NETS.items()]
    for _ in range(spec.sae_m5_tracks - 1):
        targets.append(Target("SAE", io_x + pins["SAE"][1][0] / 1000))
    # PRECHN's further risers, on the array's side of each line's first.
    for pin in ("PRECHN", "PRECHN_R"):
        x = io_x + pins[pin][1][0] / 1000
        for _ in range(spec.prechn_m5_tracks - 1):
            targets.append(Target("PRECHN", x, direction=1 if x > centre else -1))
    for i in range(spec.bits):
        edge = "top" if spec.half_of(i) == "U" else "bottom"
        # Right of D only: each column's D jog then stays clear of its WRENA's.
        targets.append(Target(f"DL<{i}>", io_x + pins["D"][1][0] / 1000, (edge,), direction=1))
    _, _, strip_end, _ = edge_boundary(next(r.cell for r in strips.references))
    # Each B riser on its own track inside its rails' ends, so its V4's pad
    # stops short of them: M4.S.4 wants rail ends aligned or 40 nm apart.
    # They take their tracks before the DLs (`first`): a B riser must land on
    # its own strip's rail, while a DL may take any track right of D.  Placed
    # after them, from about 50 bits the DLs filled the right strip's inner
    # end and pushed its B risers past the centre, onto no rail.
    # With a driver by each strip (`MacroSpec.b_split`) the risers stand over
    # those, near the rails' middles.
    control_x0 = width / 2 - (spec.control_width_nm + SUPPLY_MARGIN_NM) / 2000 + SUPPLY_MARGIN
    for j in range(4):
        inset = 0.048 + j * TRACK / 1000
        xs = (strip_end - inset, width - strip_end + inset)
        if spec.b_split:
            xs = tuple(control_x0 + x / 1000 for x in spec.b_riser_nm[j])
        targets += [Target(f"B[{j}]", x, first=True) for x in xs]
    x_left, _, _, _ = edge_boundary(strips)
    for i, net in enumerate(rows["L"].right):
        targets.append(Target(net, centre + 0.15 + i * LITERAL_PITCH, ("top",), pad=True, direction=1))
    for net in rows["L"].inputs:
        if net not in rows["L"].right:
            _, (px, _) = rows["L"].pin_positions[net]
            targets.append(Target(net, x_left + px / 1000, ("top",), pad=True, first=True))
    for net, x in replica_targets(spec, cells).items():
        targets.append(Target(net, x, ("top",)))
    for i, net in enumerate(rows["R"].right):
        targets.append(Target(net, centre - 0.15 - i * LITERAL_PITCH, ("bottom",), pad=True, direction=-1))
    for net in rows["R"].inputs:
        if net not in rows["R"].right:
            _, (px, _) = rows["R"].pin_positions[net]
            targets.append(
                Target(net, 2 * centre - (x_left + px / 1000), ("bottom",), pad=True, first=True)
            )
    return targets


def _shape(poly: Any) -> Shape:
    (x0, y0), (x1, y1) = poly.bounding_box()
    return Shape(round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000))


def _gap_track(lo: float, y_track: float) -> float:
    """The first M4 track (y ≡ `y_track` mod 48 nm) at or above `lo` (nm)."""
    return lo + (y_track - lo) % TRACK


def _fin_up(v: float, base: float) -> float:
    """The first point at or above `v` a whole number of fin pitches from `base` (nm)."""
    return base + -(-(v - base) // FIN) * FIN


def build_centre_band(spec: MacroSpec, cells: CellLibrary) -> CentreBand:
    """The strips, the rank rows and the control end between them, wired; see the module."""
    gdstk = require_gdstk()
    library = cells.library
    column = build_column(cells, ColumnSpec(spec.wordlines))
    strips = build_strips(cells, column, spec.slice, spec.wordlines)
    x_left, _, x_right, ph = edge_boundary(strips)
    _, _, width, _ = edge_boundary(column)
    centre = width / 2
    p_nm = round(ph * 1000)
    outer = "n" if spec.slice.rails[0][1] == "VSS" else "p"
    sel, sel_r = _labels(strips, "SEL"), _labels(strips, "SEL_R")
    xs = [sel[k] for k in sorted(sel)]
    _, _, strip_end, _ = edge_boundary(next(r.cell for r in strips.references))
    bands = rank_band_height(spec)
    rows = {
        side: rank_layout_row(spec, side, xs, x_left, centre - 0.027, outer, bands, strip_end)
        for side in SIDES
    }
    row_cells = {side: _to_um(r, library, r.name) for side, r in rows.items()}
    h = rows["L"].height  # nm
    flip = outer == "n"
    name = f"sram6t_centre_{spec.words}x{spec.bits}"

    # ── Heights, nm, in the 1R1W core's frame: the rank band's foot at
    # `band_foot`, the lower strips hanging below it, the M4 tracks 12 nm past
    # a multiple of 48, and the upper strips' top (the upper columns' foot) on
    # a multiple of 48.
    foot = round(band_foot(ph) * 1000)  # R2's bottom
    bottom = foot - p_nm
    y_track = 12
    r2_top = foot + h
    t2 = _gap_track(r2_top + GAP_CLEAR, y_track)
    block_y = _fin_up(t2 + GAP_CLEAR, foot)
    ps_m5 = tuple(_snap_track(x * 1000) / 1000 for x in [*xs, *(sel_r[k] for k in sorted(sel_r))])
    targets = centre_targets(spec, cells, strips, rows, width)
    supply = straps(round(x_left * 1000), round(x_right * 1000))
    strap_m5 = tuple(x / 1000 for side in supply.values() for x in side.values())
    if any(abs(a - b) < 0.048 for a in ps_m5 for b in strap_m5):
        raise RuntimeError("a PS line falls on a supply strap's track")
    if round((x_right - x_left - SUPPLY_MARGIN) * 1000) != spec.control_width_nm:
        raise RuntimeError(f"the control end is {(x_right - x_left - SUPPLY_MARGIN) * 1000:.0f} nm wide, "
                           f"the netlist's latch rows assume {spec.control_width_nm}")  # fmt: skip
    control = build_control_end(spec, library, x_left + SUPPLY_MARGIN, x_right, targets, _edge_nets(spec),
                                ps_m5 + strap_m5,
                                y_track=round((y_track - block_y) % TRACK))  # fmt: skip
    block_h = round(control.height * 1000)
    block_top = block_y + block_h
    top_is_channel = control.rows % 2 == 1
    # The replica column over the control end: its straps on the band's M4
    # tracks (its foot on a multiple of 48), its fins in phase with the
    # columns' (the upper columns' foot is `foot + h + p_nm` on the fin grid).
    rep_y = round(block_top + (TRUNK_CLEAR - 30 if top_is_channel else REPLICA_CLEAR))
    fin_phase = (foot + h + p_nm + END) % FIN
    while (rep_y + END) % TRACK or (rep_y + END - fin_phase) % FIN:
        rep_y += 1
    rep_risers = {t.net: x for t, x in control.risers if t.net in ("RWLR", "RBLR")}
    rep_risers["PRECHN"] = min(x for t, x in control.risers if t.net == "PRECHN")
    replica = build_replica_column(cells, spec, rep_risers, supply)
    rep_top = rep_y + round(replica.height * 1000)
    t1 = _gap_track(rep_top + REPLICA_CLEAR, y_track)
    r1 = _fin_up(t1 + GAP_CLEAR, foot)
    while (r1 + h + p_nm) % TRACK:
        r1 += FIN
    band_top = r1 + h
    top = band_top + p_nm

    def um(v: float) -> float:
        return v / 1000

    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    # The strips: the upper on the band, the lower hanging from it, mirrored.
    cell.add(gdstk.Reference(strips, (0, um(band_top))), gdstk.Reference(strips, (0, um(foot)), x_reflection=True))
    # R1 turned over (its outer VSS up) under the upper strips; R2 a half turn of it about the centre.
    cell.add(gdstk.Reference(row_cells["L"], (x_left, um(r1 + (h if flip else 0))), x_reflection=flip))
    cell.add(gdstk.Reference(row_cells["R"], (2 * centre - x_left, um(foot + (0 if flip else h))),
                             rotation=3.141592653589793, x_reflection=flip))  # fmt: skip
    cell.add(gdstk.Reference(control.cell, (0, um(block_y))))
    cell.add(gdstk.Reference(replica.cell, (0, um(rep_y))))
    for lb in replica.cell.labels:  # its supplies, which the deck joins by name
        cell.add(gdstk.Label(lb.text, (lb.origin[0], lb.origin[1] + um(rep_y)), layer=lb.layer, texttype=PIN_TEXTTYPE))
    for x in (rep_risers["RWLR"], rep_risers["RBLR"]):  # up from the control end to the replica's straps
        rect(cell, (x - 0.012, um(block_top), x + 0.012, um(rep_y)), M5)

    def row_y(side: str, y_row: float) -> float:
        """nm: a rank row pin's y in the band."""
        if side == "L":
            return r1 + (h - y_row if flip else y_row)
        return foot + (y_row if flip else h - y_row)

    # ── PS lines ─────────────────────────────────────────────────────────────
    def jog(x: float, x5: float, y: float) -> None:
        cell.add(gdstk.Reference(via34, (x, um(y))), gdstk.Reference(via45, (x5, um(y))))
        rect(cell, (min(x, x5) - 0.024, um(y - 12), max(x, x5) + 0.024, um(y + 12)), M4)

    for k, x in enumerate(xs):  # left: down from the upper strips
        x5 = _snap_track(x * 1000) / 1000
        rect(cell, (x - 0.009, um(t1), x + 0.009, um(band_top)), M3)
        jog(x, x5, t1)
        rect(cell, (x5 - 0.012, um(t2 - END_BELOW), x5 + 0.012, um(t1 + END_ABOVE)), M5)
        jog(x, x5, t2)
        rect(cell, (x - 0.009, um(foot), x + 0.009, um(t2)), M3)
    for k in sorted(sel_r):  # right: up from the lower strips
        x = sel_r[k]
        x5 = _snap_track(x * 1000) / 1000
        rect(cell, (x - 0.009, um(foot), x + 0.009, um(t2)), M3)
        jog(x, x5, t2)
        rect(cell, (x5 - 0.012, um(t2 - END_BELOW), x5 + 0.012, um(t1 + END_ABOVE)), M5)
        jog(x, x5, t1)
        rect(cell, (x - 0.009, um(t1), x + 0.009, um(band_top)), M3)

    # ── Risers out of the control end ────────────────────────────────────────
    b_rails = {lb.text: float(lb.origin[1]) for lb in strips.labels if lb.text.startswith("B")}
    literal_x: dict[str, list[float]] = {"L": [], "R": []}
    labels: list[tuple[str, float, float, int]] = []
    strip_m4 = [_shape(p) for p in strips.get_polygons(apply_repetitions=True, include_paths=True, depth=None)
                if p.layer == M4]  # fmt: skip
    drops = {"top": [], "bottom": []}
    for t, x in control.risers:
        up, down = "top" in t.edges, "bottom" in t.edges
        if t.net in THROUGH_NETS:
            drops["top"].append((t, x))
            drops["bottom"].append((t, x))
        elif t.net in SPINE_NETS.values() or t.net.startswith("DL<"):
            if up:
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(top)), M5)
                labels.append((t.net, x, um(top - 5), M5))
            if down:
                rect(cell, (x - 0.012, um(bottom), x + 0.012, um(block_y)), M5)
                labels.append((t.net, x, um(bottom + 5), M5))
        elif t.net in ("RWLR", "RBLR"):  # drawn with the replica column
            continue
        elif t.net.startswith("B["):
            right = t.x > centre
            if (x < width - strip_end) if right else (x > strip_end):
                raise RuntimeError(f"{t.net}'s {'right' if right else 'left'} riser at {x:.3f} um is off its strip")
            rail = b_rails[t.net.replace("B[", "B_R[") if right else t.net] * 1000
            for y in (band_top + rail, foot - rail):
                cell.add(gdstk.Reference(via45, (x, um(y))))
            rect(cell, (x - 0.012, um(block_top), x + 0.012, um(band_top + rail + END_ABOVE)), M5)
            rect(cell, (x - 0.012, um(foot - rail - END_BELOW), x + 0.012, um(block_y)), M5)
        else:  # a literal: R1's above, R2's below
            side = "L" if up else "R"
            literal_x[side].append(x)
            row = rows[side]
            metal, (px, py) = row.pin_positions[t.net]
            y = row_y(side, py)
            gx = x_left + px / 1000
            edge = gx if side == "L" else 2 * centre - gx
            t_gap = t1 if side == "L" else t2
            if metal == "M3":
                lo, hi = sorted((y, t_gap))
                rect(cell, (edge - 0.009, um(lo - 17), edge + 0.009, um(hi + 17)), M3)
                jog(edge, x, t_gap)
            else:
                rect(cell, (min(edge, x) - 0.001, um(y - 9), max(edge, x) + 0.020, um(y + 9)) if side == "L"
                     else (min(edge, x) - 0.020, um(y - 9), max(edge, x) + 0.001, um(y + 9)), M2)  # fmt: skip
                rect(cell, (x - 0.009, um(y - 9), x + 0.009, um(y + 9)), V2)
                lo, hi = sorted((y, t_gap))
                rect(cell, (x - 0.009, um(lo - 17), x + 0.009, um(hi + 17)), M3)
                cell.add(gdstk.Reference(via34, (x, um(t_gap))), gdstk.Reference(via45, (x, um(t_gap))))
                rect(cell, (x - 0.024, um(t_gap - 12), x + 0.024, um(t_gap + 12)), M4)
            if side == "L":
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(t1 + END_ABOVE)), M5)
            else:
                rect(cell, (x - 0.012, um(t2 - END_BELOW), x + 0.012, um(block_y)), M5)
    # The spine's through-lines change from M5 to M3 under the spine, where the
    # strips leave room, and leave the band on M3 at their pins.
    for edge, items in drops.items():
        upper = edge == "top"
        if upper:
            ys = list(range(round(_gap_track(band_top + TRACK, 12)), round(top) - TRACK + 1, TRACK))
            obstacles = [Shape(s.x0, s.y0 + band_top, s.x1, s.y1 + band_top) for s in strip_m4]
        else:
            ys = list(range(round(foot - TRACK - (foot - TRACK - 12) % TRACK), round(bottom) + TRACK - 1, -TRACK))
            obstacles = [Shape(s.x0, foot - s.y1, s.x1, foot - s.y0) for s in strip_m4]
        wanted = [(f"{t.net}@{x}", span(t.x * 1000, x * 1000), ys)
                  for t, x in sorted(items, key=lambda tx: abs(tx[0].x - tx[1]))]  # fmt: skip
        placed = pack_jogs(wanted, obstacles)
        for t, x in items:
            jog = placed[f"{t.net}@{x}"]
            px = t.x
            # PRECHN's M3 with its strap (`ColumnSpec.prechn_strap`), on the
            # array's side of its track: nothing else stands there.
            m3 = [px - 0.009, px + 0.009]
            if spec.prechn_strap_nm and t.net == "PRECHN":
                m3.append(px + (1 if px > centre else -1) * um(9 + M3_SPACE + spec.prechn_strap_nm))
            rect(cell, (um(jog.lo), um(jog.y - 12), um(jog.hi), um(jog.y + 12)), M4)
            cell.add(gdstk.Reference(via34, (px, um(jog.y))), gdstk.Reference(via45, (x, um(jog.y))))
            if upper:
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(jog.y + END_ABOVE)), M5)
                rect(cell, (min(m3), um(jog.y - 17), max(m3), um(top)), M3)
                labels.append((t.net, px, um(top - 5), M3))
            else:
                rect(cell, (x - 0.012, um(jog.y - END_BELOW), x + 0.012, um(block_y)), M5)
                rect(cell, (min(m3), um(bottom), max(m3), um(jog.y + 17)), M3)
                labels.append((t.net, px, um(bottom + 5), M3))
    for side, found in literal_x.items():
        found.sort()
        if any(b - a < 2 * TRACK / 1000 - 1e-6 for a, b in pairwise(found)):
            raise RuntimeError(f"two of the {side} rank row's literal risers are on neighbouring tracks")
    for lb in control.cell.labels:
        if lb.layer == M4:
            labels.append((lb.text, float(lb.origin[0]), float(lb.origin[1]) + um(block_y), M4))
    for net, x, y, layer in dict.fromkeys(labels):  # one for a pin several risers reach
        cell.add(gdstk.Label(net, (x, y), layer=layer, texttype=PIN_TEXTTYPE))
    for half, flipped in (("U", False), ("L", True)):
        for lb in strips.labels:
            if not lb.text.startswith("WL"):
                continue
            x, y = lb.origin
            origin = (x, um(foot) - y if flipped else um(band_top) + y)
            cell.add(gdstk.Label(_strip_net(lb.text, half, spec), origin, layer=lb.layer, texttype=PIN_TEXTTYPE))
    untied = tie_band(cell, library, supply, (round(x_left * 1000), bottom, round(x_right * 1000), top),
                      (rep_y, rep_top))  # fmt: skip
    if untied:
        raise RuntimeError(f"supply rails that reach no strap: {untied}")
    rect(cell, (x_left, um(bottom), x_right, um(top)), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    def strip_net(pin: str, half: str) -> str:
        if pin.startswith("B"):
            return f"B{pin[pin.index('['):]}"
        return _strip_net(pin, half, spec)

    spine = sorted({n for n in SPINE_NETS.values()}) + [f"DL<{i}>" for i in range(spec.bits)]
    edge = sorted(_edge_nets(spec))
    wordlines = [wordline_net(hf, sd, i) for hf in "UL" for sd in SIDES for i in range(spec.wordlines)]
    pins = (*wordlines, *edge, *spine, "VDD", "VSS")
    lines = [strips_netlist(spec.slice, spec.wordlines, strips.name).replace("\n.END\n", "\n")]
    for row in rows.values():
        lines += _row_cdl(row)
    lines.append(control.netlist.replace("\n.END\n", "\n"))
    lines.append(replica_column_netlist(spec))
    lines.append(f".SUBCKT {name} {' '.join(pins)}")
    spins = strips_pins(spec.slices, spec.wordlines)
    for half in "UL":
        lines.append(f"X{half} {' '.join(strip_net(p, half) for p in spins)} {strips.name}")
    for side, row in rows.items():
        lines.append(f"XR{side} {' '.join(row.pins)} {row.name}")
    lines.append(f"XC {' '.join(control.pins)} {control.cell.name}")
    rep_nets = replica_nets(spec)
    rep_pins = [*column_pins(ColumnSpec(spec.wordlines)), "RBL"]
    lines.append(f"XREP {' '.join(rep_nets[p] for p in rep_pins)} {replica_name(spec)}")
    lines += [f".ENDS {name}", ".END", ""]
    return CentreBand(cell, column, strips, rows, control, um(bottom), um(top), "\n".join(lines), pins,
                      (um(rep_y), um(rep_top)), supply)  # fmt: skip
