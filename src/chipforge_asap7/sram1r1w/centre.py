"""The 1R1W macro's centre band: the wordline core with the control end inside it.

`band` draws the strip pairs and the ``PS`` rank rows; `control_end` the
latches, controllers and select rows.  As in the 6T macro's band
(`chipforge_asap7.sram6t.centre`), the control end stands between the two
rank rows, each in its own gap::

    ── upper pair (its bottom edge faces the band) ─────────── │
       write rank row (R1)                                     │ literal and
    ── gap 1: one M4 track ─────────────────────────────────── │ B risers,
       control end: rows, channels, M5 risers                  │ read lines
    ── gap 2: one M4 track ─────────────────────────────────── │
       read rank row (R2)                                      │
    ── lower pair, mirrored ────────────────────────────────── │
    write IO lines                                               (read IO)

What crosses the control end does so on M5, over its rows:

* **Write PS lines.** As in the core: each leaves its R1 inverter on a V3
  and an M4 jog to its slice's ``SEL_A`` M5 track, which runs from the lower
  pair to the upper.  The control end's risers keep off those tracks.
* **Read PS lines.** Each leaves R2 on M3 at its slice's ``SEL_B`` x, as in
  the core, down into the lower pair; up, it changes to M5 in gap 2 (a V3, an
  M4 jog to an M5 track two clear of every write line's, a V4), crosses the
  control end, and comes back to M3 in gap 1, on up through R1's gap column
  into the upper pair.
* **Literals.** Each rank row's address literals leave its right end on M2
  (as in the core), to a riser of the control end's right of the strips,
  through a V2, an M3 column to the gap's track, a V3 and a V4.  R1's and
  R2's alternate on neighbouring tracks: their M4 pads are in different gaps.
* **B lines.** Each pair's ``B`` rails run on M4 past the strips' right end
  to the port's ``B[j]`` riser, which lands on both pairs' rails through V4s.
* **Column lines.** Each IO block's controls (``wysel``, ``wyseln``,
  ``wprechn``, ``wrena``, ``wrenan`` at the write IO; ``rysel``, ``ryseln``,
  ``rprechn``, ``sae`` at the read IO), and each bit's ``DL<i>``, rise on M5
  by their pins, beside the strips, to the band's outer edges: both ways for
  the controls, towards its own half for ``DL<i>``.  The column stacks take
  them there.

The macro's inputs are M4 pins at the band's right edge.  ``RBLR``, the
replica bitline the read controller waits on, leaves the top edge on M5 at
`replica_tap`, over the read bitline it is, in the replica column at the foot
of the upper stack (`stack.build_stack`).

The supplies follow the 6T band (`chipforge_asap7.sram6t.supply.tie_band`):
the control end is narrowed by ``SUPPLY_MARGIN`` on the left, and every M1
rail of the band runs on to M3 straps under the macro's M5 supply straps.

Heights keep the pairs' M4 on the macro's tracks (12 nm past a multiple of
48): the lower pair hangs from ``foot`` (`band.band_foot`), and the upper
pair stands where its columns' foot is a multiple of 48.  Units are um.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..devices.gate_row import GateRowSpec
from ..devices.rom_latch import M3_EDGE
from ..devices.rowcell import PAD
from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram6t.control_end import ControlEnd, Target, _snap_track
from ..sram6t.supply import straps, tie_band
from .band import (
    _band_for_levels,
    _pair_net,
    _row_cdl,
    _sel_pins,
    _to_um,
    band_foot,
    rank_bands,
    rank_layout_row,
    rank_m2_levels,
    rank_row_left,
)
from .cells import CellLibrary
from .column import build_column
from .control_end import build_control_end
from .periphery import (
    MAX_BITS_BY_WORDS,
    PORTS,
    RANK_BITS,
    REPLICA_ROW,
    SUPPLY_MARGIN_NM,
    WIDE_WORDLINE_BITS,
    MacroSpec,
)
from .strips import _via_cells, build_strip_pair, strip_pair_netlist, strip_pair_pins

__all__ = ["CentreBand", "build_centre_band", "column_lines"]

M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
M4 = LAYERS["M4"]["layer"]
M5 = LAYERS["M5"]["layer"]
V2 = LAYERS["V2"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
FIN = 27
TRACK = 48
#: M5 ends past a V4 on an M4 track: above it, and below it.
END_ABOVE = 36
END_BELOW = 60
#: Clearance from a row's edge, or the control end's, to a gap's track.
GAP_CLEAR = 36
#: From the control end's top channel's last trunk to gap 1's track.
TRUNK_CLEAR = 3 * TRACK
SUPPLY_MARGIN = SUPPLY_MARGIN_NM / 1000
#: How far inside the band's edges its M3 supply straps stop, nm.
STRAP_INSET = 60
#: The read PS lines' M5 keeps this far (nm) from every write PS line's.
PS_CLEAR = 2 * TRACK
#: The first literal riser's distance past the rank rows' right end, um.
LITERAL_START = 0.120


def column_lines(port: str) -> tuple[str, ...]:
    """The IO block's controls the band hands each column of `port`."""
    if port == "W":
        return (*(f"wysel[{k}]" for k in range(4)), *(f"wyseln[{k}]" for k in range(4)), "wprechn", "wrena", "wrenan")
    return (*(f"rysel[{k}]" for k in range(4)), *(f"ryseln[{k}]" for k in range(4)), "rprechn", "sae")


@dataclass(frozen=True)
class CentreBand:
    cell: Any
    column: Any
    pair: Any
    rows: dict[str, GateRowSpec]
    control: ControlEnd
    #: The band's y range in the cell (the pairs' outer edges): the lower
    #: columns hang from `bottom`, the upper stand on `top`.
    bottom: float
    top: float
    netlist: str
    pins: tuple[str, ...]
    #: The supply straps' x (nm) at each edge (`supply.straps`).
    straps: dict[str, dict[str, int]] = field(default_factory=dict)


def _edge_nets(spec: MacroSpec) -> set[str]:
    nets = {"CLK", "WEB", "REB"}
    nets |= {f"{p}ADDR<{k}>" for p in PORTS for k in range(spec.address_bits)}
    return nets | {f"DIN<{i}>" for i in range(spec.bits)}


def replica_tap(cells: CellLibrary, spec: MacroSpec) -> tuple[int, int, int, int]:
    """Where ``RBLR`` is taken up from the replica column, nm in its frame:
    the M5 track wanted, the range of tracks over the read bitline's M4
    where a V4 lands, and the bitline's y."""
    column = build_column(cells, spec.replica_column)
    label = next(lb for lb in column.labels if lb.text == f"RBL[{REPLICA_ROW}]")
    x, y = (round(v * 1000) for v in label.origin)
    m4 = [p.bounding_box() for p in column.get_polygons(depth=None) if p.layer == LAYERS["M4"]["layer"]]
    ends = [round(b[1][0] * 1000) for b in m4
            if b[0][0] * 1000 <= x + 1 <= b[1][0] * 1000 and b[0][1] * 1000 <= y <= b[1][1] * 1000]  # fmt: skip
    if not ends:
        raise RuntimeError(f"no M4 under the replica's RBL[{REPLICA_ROW}] label")
    lo, hi = x - 6 + 12, max(ends) - 12  # a V4's half width inside the bitline's M4
    return _snap_track(lo + (hi - lo) // 2), lo, hi, y


def _gap_track(lo: float) -> float:
    """The first M4 track (y ≡ 12 mod 48 nm) at or above `lo` (nm)."""
    return lo + (12 - lo) % TRACK


def _fin_up(v: float, base: float) -> float:
    return base + -(-(v - base) // FIN) * FIN


def _read_tracks(read_xs: list[float], write_xs: list[float]) -> list[float]:
    """Each read PS line's M5 track: the nearest to its M3 that keeps
    `PS_CLEAR` from every write line's and from the other read lines'."""
    taken = [round(x * 1000) for x in write_xs]
    out = []
    for x in read_xs:
        base = _snap_track(x * 1000)
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            cand = base + k * TRACK
            if all(abs(cand - t) >= PS_CLEAR for t in taken):
                taken.append(cand)
                out.append(cand / 1000)
                break
        else:
            raise RuntimeError(f"no M5 track for the read PS line at {x}")
    return out


def _free_array_tap_xs(
    column: Any,
    pair: Any,
    write_m5: list[float],
    read_m5: list[float],
    x_left: float,
    x_right: float,
    wordlines: int,
) -> list[float]:
    """M5 tracks over array tap cells clear of column, strip-pair, and rank M5."""
    occupied = {
        round((b[0][0] + b[1][0]) * 500)
        for cell in (column, pair)
        for p in cell.get_polygons(depth=None)
        if p.layer == M5
        for b in (p.bounding_box(),)
    } | {round(x * 1000) for x in (*write_m5, *read_m5)}
    arr_x0_nm = round((x_left + 0.216) * 1000)
    tail_clear_nm = 312 if wordlines >= 256 else (96 if wordlines >= 128 else 0)
    x_hi_nm = round(x_right * 1000) - tail_clear_nm
    return [
        x / 1000
        for x in range(arr_x0_nm, x_hi_nm)
        if x % TRACK == 12 and all(abs(x - m) >= 60 for m in occupied)
    ]


def build_centre_band(spec: MacroSpec, cells: CellLibrary) -> CentreBand:
    """The strip pairs, the rank rows and the control end between them, wired; see the module."""
    limit = MAX_BITS_BY_WORDS.get(spec.words, WIDE_WORDLINE_BITS)
    if spec.bits > limit:
        raise ValueError(
            f"{spec.name}: more lines than M5 tracks allow at {spec.words} words "
            f"({spec.bits} > {limit} bits)"
        )
    gdstk = require_gdstk()
    library = cells.library
    column = build_column(cells, spec.column)
    pair = build_strip_pair(cells, column, spec.slice)
    x_left, _, x_right, ph = edge_boundary(pair)
    _, _, width, _ = edge_boundary(column)
    if round((width - SUPPLY_MARGIN) * 1000) != spec.control_width_nm:
        raise RuntimeError(f"the control end is {(width - SUPPLY_MARGIN) * 1000:.0f} nm wide, "
                           f"the netlist's latch rows assume {spec.control_width_nm}")  # fmt: skip
    p_nm = round(ph * 1000)
    outer = "p" if spec.slice.rails[-1][1] == "VDD" else "n"
    sel = _sel_pins(pair)
    rx0 = rank_row_left(x_left, x_right)
    bands = rank_bands(ph, _band_for_levels(rank_m2_levels(spec)))
    rows = {p: rank_layout_row(spec, p, sel["B"], rx0, x_right, outer, bands) for p in PORTS}
    row_cells = {p: _to_um(r, library, r.name) for p, r in rows.items()}
    h = rows["W"].height  # nm
    # As in the core: a row's outer rail meets its pair's.
    flips = {"W": outer == "n", "R": outer == "p"}
    name = f"sram1r1w_centre_{spec.words}x{spec.bits}"

    # ── Heights, nm ──────────────────────────────────────────────────────────
    stagger_lits = spec.bits > 28 or spec.wordlines not in (16, 32)
    foot = round(band_foot(ph) * 1000)  # R2's bottom; the lower pair hangs from it
    bottom = foot - p_nm
    t2_0 = _gap_track(foot + h + GAP_CLEAR)
    t2_tracks = (t2_0, t2_0 + 2 * TRACK) if stagger_lits else (t2_0,)
    t2 = t2_tracks[0]
    block_y = _fin_up(t2_tracks[-1] + GAP_CLEAR, foot)

    # ── Targets: where each net leaves the control end ───────────────────────
    write_m5 = list(sel["A"])
    read_m5 = _read_tracks(sel["B"], write_m5)
    io_pins = {lb.text: float(lb.origin[0]) for lb in column.labels if lb.layer == M3}
    targets: list[Target] = []
    for port in PORTS:
        targets += [Target(net, io_pins[net]) for net in column_lines(port)]
    for _ in range(spec.sae_m5_tracks - 1):
        targets.append(Target("sae", io_pins["sae"]))
    for _ in range(spec.wprechn_m5_tracks - 1):
        targets.append(Target("wprechn", io_pins["wprechn"]))
    free_tap_xs = (
        _free_array_tap_xs(column, pair, write_m5, read_m5, x_left, x_right, spec.wordlines)
        if spec.bits > WIDE_WORDLINE_BITS
        else []
    )
    dl_cap = WIDE_WORDLINE_BITS // 2
    for half in "UL":
        for idx, i in enumerate(spec.halves[half]):
            edge = "top" if half == "U" else "bottom"
            if spec.bits <= WIDE_WORDLINE_BITS or idx < dl_cap:
                targets.append(Target(f"DL<{i}>", io_pins["D"], (edge,)))
            else:
                if idx - dl_cap >= len(free_tap_xs):
                    raise ValueError(
                        f"{spec.name}: more DL<i> lines than array tap M5 tracks ({spec.bits})"
                    )
                targets.append(Target(f"DL<{i}>", free_tap_xs[idx - dl_cap], (edge,), first=True))
    predecoded = spec.upper_bits > RANK_BITS
    literal_x = x_right + (0.024 if predecoded else LITERAL_START)
    for a, b in zip(rows["W"].right, rows["R"].right, strict=True):
        # A latched pair (WAL up, RAL down from lower rows) or a predecoded
        # group pair (WG up, RG down from lower RS_ rows) shares a track.
        shared = a.startswith(("WAL<", "WG"))
        dir_lit = 1 if predecoded else 0
        targets += [
            Target(a, literal_x, ("top",), direction=dir_lit),
            Target(b, literal_x + (0 if shared else TRACK / 1000), ("bottom",), direction=dir_lit),
        ]
        literal_x += (1 if shared else 2) * TRACK / 1000
    # At WL=128..256 (12 group lines + 11 read-IO lines), free M5 tracks
    # immediately left of the rank's right edge hold B rails.
    b_x = (
        (
            x_right - 0.288
            if spec.wordlines >= 256
            else (x_right - 0.072 if spec.wordlines >= 128 else x_right + 0.024)
        )
        if predecoded
        else literal_x
    )
    for port in PORTS:
        for j in range(4):
            targets.append(Target(f"{port}B[{j}]", b_x, direction=1))
    tap = replica_tap(cells, spec)
    targets.insert(0, Target("RBLR", tap[0] / 1000, ("top",)))  # first: it has two tracks to take
    supply = straps(0, round(width * 1000))
    strap_m5 = tuple(x / 1000 for side in supply.values() for x in side.values())
    control = build_control_end(spec, library, SUPPLY_MARGIN, width, targets, _edge_nets(spec),
                                (*write_m5, *read_m5, *strap_m5), y_track=round((12 - block_y) % TRACK))  # fmt: skip
    lines = {n for p in PORTS for n in column_lines(p)}
    rblr = next(round(x * 1000) for t, x in control.risers if t.net == "RBLR")
    if not tap[1] <= rblr <= tap[2]:
        raise RuntimeError(f"{spec.name}: RBLR's riser at {rblr} nm is off its bitline ({tap[1]}..{tap[2]} nm)")
    arr_x1 = x_right - (0.216 if spec.wordlines >= 256 else 0.0)
    for t, x in control.risers:  # the column lines leave the band beside the strips
        if t.net in lines and x_left + 0.216 - 0.024 < x < arr_x1 + 0.024:
            side = "write" if x < width / 2 else "read"
            raise ValueError(f"{spec.name}: more lines than M5 tracks over the {side} IO ({t.net} at {x:.3f} um)")
    block_h = round(control.height * 1000)
    block_top = block_y + block_h
    top_is_channel = control.rows % 2 == 1
    t1_0 = _gap_track(block_top + (TRUNK_CLEAR if top_is_channel else GAP_CLEAR))
    t1_tracks = (t1_0, t1_0 + 2 * TRACK) if stagger_lits else (t1_0,)
    t1 = t1_tracks[-1]
    r1 = _fin_up(t1_tracks[-1] + GAP_CLEAR, foot)
    while (r1 + h + p_nm) % TRACK:
        r1 += FIN
    band_top = r1 + h
    top = band_top + p_nm
    base = {"W": r1, "R": foot}

    def um(v: float) -> float:
        return v / 1000

    def row_y(port: str, y_row: float) -> float:
        """nm: a rank row's local y in the band."""
        return base[port] + (h - y_row if flips[port] else y_row)

    cell = library.new_cell(name)
    via34, via45 = _via_cells(library)
    cell.add(gdstk.Reference(pair, (0, um(band_top))), gdstk.Reference(pair, (0, um(foot)), x_reflection=True))
    for port, rc in row_cells.items():
        cell.add(gdstk.Reference(rc, (rx0, um(base[port] + (h if flips[port] else 0))), x_reflection=flips[port]))
    cell.add(gdstk.Reference(control.cell, (0, um(block_y))))

    def jog(x: float, x5: float, y: float, pad: float = 0.024) -> None:
        cell.add(gdstk.Reference(via34, (x, um(y))), gdstk.Reference(via45, (x5, um(y))))
        rect(cell, (min(x, x5) - pad, um(y - 12), max(x, x5) + pad, um(y + 12)), M4)

    # ── PS lines ─────────────────────────────────────────────────────────────
    w = rows["W"]
    lv = w.levels
    lo, hi = sorted((row_y("W", lv["n"] - PAD), row_y("W", h - M3_EDGE)))
    y_w = _snap_track(row_y("W", (lv["n"] + lv[w.m2_levels - 1]) / 2))
    if not lo + 17 <= y_w <= hi - 17:
        raise RuntimeError("no M4 track on the write PS outputs' M3")
    w_by_out = {g.out: g for g in w.gates}
    for s, (xr, xw, x5) in enumerate(zip(sel["B"], write_m5, read_m5, strict=True)):
        xo = rx0 + w.out_x(w_by_out[f"WPS[{s}]"]) / 1000
        jog(xo, xw, y_w, 0.020)
        rect(cell, (xw - 0.012, um(foot), xw + 0.012, um(band_top)), M5)
        rect(cell, (xr - 0.009, um(foot), xr + 0.009, um(t2 + 17)), M3)
        jog(xr, x5, t2)
        rect(cell, (x5 - 0.012, um(t2 - END_BELOW), x5 + 0.012, um(t1 + END_ABOVE)), M5)
        jog(xr, x5, t1)
        rect(cell, (xr - 0.009, um(t1 - 17), xr + 0.009, um(band_top)), M3)

    # ── Risers out of the control end ────────────────────────────────────────
    rails = {lb.text: float(lb.origin[1]) * 1000 for lb in pair.labels if lb.text.startswith("B_")}
    labels: list[tuple[str, float, float, int]] = []
    for t, x in control.risers:
        up, down = "top" in t.edges, "bottom" in t.edges
        if t.net in lines or t.net.startswith("DL<") or t.net == "RBLR":
            if up:
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(top)), M5)
                labels.append((t.net, x, um(top - 5), M5))
            if down:
                rect(cell, (x - 0.012, um(bottom), x + 0.012, um(block_y)), M5)
                labels.append((t.net, x, um(bottom + 5), M5))
        elif t.net[1:3] == "B[":
            rail = rails[f"B_{'A' if t.net[0] == 'W' else 'B'}{t.net[2:]}"]
            for y in (band_top + rail, foot - rail):
                cell.add(gdstk.Reference(via45, (x, um(y))))
                x_lo_m4 = min(x - 0.024, x_right - 0.010)
                x_hi_m4 = max(x + 0.024, x_right)
                rect(cell, (x_lo_m4, um(y - 12), x_hi_m4, um(y + 12)), M4)
            rect(cell, (x - 0.012, um(block_top), x + 0.012, um(band_top + rail + END_ABOVE)), M5)
            rect(cell, (x - 0.012, um(foot - rail - END_BELOW), x + 0.012, um(block_y)), M5)
        else:  # a literal: R1's above, R2's below
            port = "W" if up else "R"
            row = rows[port]
            _, (px, py) = row.pin_positions[t.net]
            y = row_y(port, py)
            gx = rx0 + px / 1000
            parity = ((round(x * 1000) - 12) // TRACK) % len(t1_tracks)
            t_gap = t1_tracks[parity] if port == "W" else t2_tracks[parity]
            rect(cell, (gx - 0.001, um(y - 9), x + 0.020, um(y + 9)), M2)
            rect(cell, (x - 0.009, um(y - 9), x + 0.009, um(y + 9)), V2)
            a, b = sorted((y, t_gap))
            rect(cell, (x - 0.009, um(a - 17), x + 0.009, um(b + 17)), M3)
            jog(x, x, t_gap)
            if port == "W":
                rect(cell, (x - 0.012, um(block_top), x + 0.012, um(t1_tracks[-1] + END_ABOVE)), M5)
            else:
                rect(cell, (x - 0.012, um(t2_tracks[0] - END_BELOW), x + 0.012, um(block_y)), M5)
    for lb in control.cell.labels:
        if lb.layer == M4:
            labels.append((lb.text, float(lb.origin[0]), float(lb.origin[1]) + um(block_y), M4))
    for net, x, y, layer in labels:
        cell.add(gdstk.Label(net, (x, y), layer=layer, texttype=PIN_TEXTTYPE))
    for half, flipped in (("U", False), ("L", True)):
        for lb in pair.labels:
            if not lb.text.startswith(("WWL", "RWL")):
                continue
            x, y = lb.origin
            origin = (x, um(foot) - y if flipped else um(band_top) + y)
            cell.add(gdstk.Label(_pair_net(lb.text, half), origin, layer=lb.layer, texttype=PIN_TEXTTYPE))
    # The straps stop inside the band: the columns' own M3 supply straps stand
    # beside the left ones' tracks, from the band's edges.
    untied = tie_band(cell, library, supply, (0, bottom, round(width * 1000), top), end=-STRAP_INSET)
    if untied:
        raise RuntimeError(f"supply rails that reach no strap: {untied}")
    rect(cell, (0, um(bottom), width, um(top)), BOUNDARY)

    # ── Netlist ──────────────────────────────────────────────────────────────
    def pair_net(pin: str, half: str) -> str:
        if pin.startswith("B_"):  # both halves' rails are one net, through the riser
            return ("W" if pin[2] == "A" else "R") + "B" + pin[3:]
        return _pair_net(pin, half)

    io = [n for p in PORTS for n in column_lines(p)] + [f"DL<{i}>" for i in range(spec.bits)] + ["RBLR"]
    edge = sorted(_edge_nets(spec))
    wordlines = [f"{wl}{hf}[{i}]" for hf in "UL" for wl in ("WWL", "RWL") for i in range(spec.wordlines)]
    pins = (*wordlines, *edge, *io, "VDD", "VSS")
    out = [strip_pair_netlist(spec.slice, spec.wordlines, pair.name).replace("\n.END\n", "\n")]
    for row in rows.values():
        out += _row_cdl(row)
    out.append(control.netlist.replace("\n.END\n", "\n"))
    out.append(f".SUBCKT {name} {' '.join(pins)}")
    ppins = strip_pair_pins(spec.slices, spec.wordlines)
    for half in "UL":
        out.append(f"X{half} {' '.join(pair_net(p, half) for p in ppins)} {pair.name}")
    for port, row in rows.items():
        out.append(f"XR{port} {' '.join(row.pins)} {row.name}")
    out.append(f"XC {' '.join(control.pins)} {control.cell.name}")
    out += [f".ENDS {name}", ".END", ""]
    return CentreBand(cell, column, pair, rows, control, um(bottom), um(top), "\n".join(out), pins, supply)

