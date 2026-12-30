"""The 6T macro's wordline core: both halves' strips and the ``PS`` rank between them.

The upper half's columns stand on its strips (`chipforge_asap7.sram6t.strips`),
one strip under each half array; the lower half's hang from the same strips
mirrored about the band.  Each strip takes its decode from its bottom edge,
which faces the band: ``SEL[k]`` on the slice's own M3, and the ``B`` rails on
M4 at its inner end, by the spine.

The rank is two `GateRowSpec` rows, one gate pair (``PSN = NAND``, ``PS =
INV``) a slice, each slice's pair lined up under it, the inverter's output
column on the slice's ``SEL`` x:

::

    ── upper strips: left │ (spine) │ right ────────────────────────────────
       left rank row, VSS up      │
                                  │      right rank row: the left one
                                  │      turned a half turn about the centre
    ── lower strips, mirrored ─────────────────────────────────────────────

The strips' bottom rail is VSS, so each row turns its VSS outward and the two
share a VDD rail along the band's middle.  The right row is the left row's
placement turned a half turn about the macro's centre, with the right side's
gates: the right strip is the left one mirrored, so its ``SEL`` lines and its
M1 ties (`chipforge_asap7.sram1r1w.band.STUB_PITCH`) fall where the left's do,
mirrored.  Each ``PS`` line runs on M3 the band's full height, straight into
both halves' strips; a left line crosses the lower-left quarter of the band,
which the right row leaves empty, and a right line the upper-right.

The address literals come in on each row's M2 tracks from its spine end: the
left row's right end, the right row's left end.  They meet the control end
there, which is still to be drawn; until then each row's literals are pins of
their own (the right row's prefixed ``R_``), as are each half's and side's
``B`` rails.

The band's height and where it sits keep both halves' strips on the M4
tracks, as the 1R1W core's do (`rank_bands`, `band_foot`).

A row's M2 levels hold the literals of up to 512 word slots a side: its bands
grow by fin pitches until the levels fit (7 in 243 nm bands up to 32, 9 in
324 nm at 64 with `(2, 3)` predecoding, 13 in 459 nm at 128 and 256, and 14 in
486 nm at 512 by entering the 4 mutually disjoint top predecode nets ``G2[*]``
on M3 pins sharing one M2 track).

Units are um.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

from ..devices.gate_row import Gate, GateRowSpec
from ..devices.rom_control import LEVELS
from ..layout.layers import LAYERS
from ..layout.transform import edge_boundary, rect, require_gdstk
from ..sram1r1w.band import COLUMN, MIN_BAND, STUB_PITCH, _row_cdl, _to_um, band_foot
from .cells import CellLibrary
from .column import ColumnSpec, build_column
from .periphery import MacroSpec, rank_row, wordline_net
from .strips import ONE_TAP_STRIP_UM, build_strips, strips_netlist, strips_pins

__all__ = [
    "WordlineCore",
    "build_wordline_core",
    "rank_band_height",
    "rank_layout_row",
    "rank_m2_levels",
]

M2 = LAYERS["M2"]["layer"]
M3 = LAYERS["M3"]["layer"]
BOUNDARY = LAYERS["BOUNDARY"]["layer"]
PIN_TEXTTYPE = 251
SIDES = ("L", "R")
#: Largest M2 level count a single rank row supports in a DRC-clean 540 nm band
#: (12 spine literals + 1 shared disjoint top-group track + 1 local PSN = 14 <= 15).
MAX_RANK_M2_LEVELS = 15
#: Inline spine-edge M2 level cap before promoting a disjoint top group to M3 pins.
_INLINE_RANK_M2_LEVELS = 13
#: Fin pitch (nm), the step a band grows by.
_FIN_PITCH = 27


def _band_for_levels(levels: int) -> int:
    """The smallest band (nm, from `MIN_BAND` in fin pitches) whose rows hold
    `levels` M2 levels between their via rows: 243, 270, 324 for 7, 8, 9."""
    probe = (Gate("Y", "inv", ("A",)),)
    for band in range(MIN_BAND, MIN_BAND + _FIN_PITCH * 32, _FIN_PITCH):
        try:
            GateRowSpec(probe, inputs=("A",), outputs=("Y",),
                        band_height=(band, band), m2_levels=levels)  # fmt: skip
        except ValueError:
            continue
        return band
    raise ValueError(f"no band holds {levels} M2 levels")


def _disjoint_top_group(pairs: list[list[Gate]]) -> set[str]:
    """Return the highest predecode group (e.g. ``G2[*]``) whose nets drive
    mutually disjoint contiguous slice ranges, so all of them share one M2 track
    when entered via per-block M3 pins instead of running to the spine edge."""
    spans: dict[str, list[int]] = {}
    for s, pair in enumerate(pairs):
        for g in pair:
            for n in g.ins:
                if n.startswith("G") and "[" in n:
                    spans.setdefault(n, []).append(s)
    by_prefix: dict[str, list[str]] = {}
    for n in spans:
        by_prefix.setdefault(n.split("[", 1)[0], []).append(n)
    for prefix in sorted(by_prefix, reverse=True):
        nets = by_prefix[prefix]
        if len(nets) < 2:
            continue
        intervals = sorted((min(spans[n]), max(spans[n])) for n in nets)
        if all(a[1] < b[0] for a, b in pairwise(intervals)):
            return set(nets)
    return set()


def rank_m2_levels(spec: MacroSpec) -> int:
    """M2 tracks needed by one side's rank row (7 for WL<=32, 9 for WL=64,
    13 for WL=128..256, 14 for WL=512 with disjoint top-group M3 pins)."""
    pairs = _side_gates(spec, "L")
    gates = [g for pair in pairs for g in pair]
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    has_local = any(len(pair) > 1 for pair in pairs)
    raw = max(LEVELS, len(used) + (1 if has_local else 0))
    if raw <= _INLINE_RANK_M2_LEVELS:
        return raw
    pin_inputs = _disjoint_top_group(pairs)
    if pin_inputs:
        return max(LEVELS, len(used - pin_inputs) + 1 + (1 if has_local else 0))
    return raw


def rank_band_height(spec: MacroSpec) -> tuple[int, int]:
    """Minimum symmetric ``(n_band, p_band)`` (nm) for `spec`'s rank rows."""
    lv = rank_m2_levels(spec)
    if lv > MAX_RANK_M2_LEVELS:
        # Let rank_layout_row raise the canonical NotImplementedError.
        return (MIN_BAND, MIN_BAND)
    b = _band_for_levels(lv)
    return (b, b)


def _rank_bands_for(pair_height: float, min_band: int) -> tuple[int, int]:
    """``(n, p)`` bands >= `min_band` (nm, fin pitches) keeping mirrored strips on M4 tracks."""
    p_nm = round(pair_height * 1000)
    want = (-2 * p_nm - 24) % 48
    sizes = range(min_band, min_band + 27 * 16, 27)
    fits = [
        (n + p, abs(n - p), n, p)
        for n in sizes
        for p in sizes
        if (2 * (n + p)) % 48 == want
    ]
    if not fits:
        raise ValueError(f"no rank rows keep a {p_nm} nm pair on its tracks")
    _, _, n, p = min(fits)
    return n, p


def _side_gates(spec: MacroSpec, side: str) -> list[list[Gate]]:
    """Each of `side`'s slices' rank gates, from `rank_row`: ``[NAND, INV]`` or ``[INV]``."""
    row = rank_row(spec)
    by_out = {g.out: g for g in row.gates}
    first = spec.slices * SIDES.index(side)
    out = []
    for v in range(first, first + spec.slices):
        nand = by_out.get(f"PSN{v}")
        out.append([g for g in (nand, by_out[f"PS[{v}]"]) if g is not None])
    return out


def rank_layout_row(
    spec: MacroSpec,
    side: str,
    sel_xs: list[float],
    x_left: float,
    x_right: float,
    outer: str,
    bands: tuple[int, int],
    ties_end: float,
) -> GateRowSpec:
    """`side`'s rank gates as a row from `x_left` to `x_right`, in the left side's
    frame, each slice's ``PS`` inverter output on its ``SEL`` x in `sel_xs`, and
    each gate's `outer` band supply contacts off the strips' M1 ties, which
    stop at `ties_end` (the strip's spine end)."""

    def x_of(column: int) -> int:  # nm, in the frame of the strips' ties
        return round((x_left + (column + 1) * COLUMN) * 1000)

    def tied(x_nm: int) -> bool:
        return x_nm < ties_end * 1000 and not x_nm % STUB_PITCH

    def clear(gate: Gate, first: int) -> bool:
        cols = gate.bands[outer]
        return not any(tied(x_of(first + i)) for i, c in enumerate(cols) if c == "S")

    base = rank_row(spec)
    pairs = _side_gates(spec, side)
    gates, at = [], []
    nand_col_of: list[int] = []
    for s, (x, pair) in enumerate(zip(sel_xs, pairs, strict=True)):
        line = round((x - x_left) / COLUMN) - 1
        if abs(x_left + (line + 1) * COLUMN - x) > 1e-6:
            raise ValueError(f"slice {s}'s SEL is off the row's gate grid")
        inv = pair[-1]
        inv_at = line - 1  # its output is the line
        if not clear(inv, inv_at):
            raise RuntimeError(f"slice {s}: the PS inverter's supply is on a tie")
        if len(pair) == 2:
            options = [
                (inv_at - 1 - pair[0].columns - shift, replace(pair[0], mirrored=m))
                for shift in (0, 1)
                for m in (False, True)
            ]
            first, nand = next(((c, g) for c, g in options if clear(g, c)), (None, None))
            if nand is None:
                raise RuntimeError(f"slice {s}: no place for its PS NAND off the ties")
            gates.append(nand)
            at.append(first)
            nand_col_of.append(first)
        else:
            nand_col_of.append(inv_at)
        gates.append(inv)
        at.append(inv_at)
    used = {n for g in gates for n in g.ins} - {g.out for g in gates}
    width = round((x_right - x_left) / COLUMN)
    if abs(x_left + width * COLUMN - x_right) > 1e-6:
        raise ValueError("the row's ends are not whole columns apart")
    has_local = any(len(pair) > 1 for pair in pairs)
    raw_levels = max(LEVELS, len(used) + (1 if has_local else 0))
    pin_inputs: set[str] = set()
    pin_at: list[tuple[str, int]] = []
    if raw_levels > _INLINE_RANK_M2_LEVELS:
        pin_inputs = _disjoint_top_group(pairs)
        for net in sorted(pin_inputs):
            first_slice = next(
                s for s, pair in enumerate(pairs) if any(net in g.ins for g in pair)
            )
            # Column nand_col + 1 is strictly M3-free inside the 4-col NAND3
            # (2 cols clear of its M3 output at +3 and 3 cols clear of prior SEL).
            pin_at.append((net, nand_col_of[first_slice] + 1))
    right_nets = tuple(sorted(used - pin_inputs))
    m2_levels = rank_m2_levels(spec)
    if m2_levels > MAX_RANK_M2_LEVELS:
        raise NotImplementedError(
            f"{len(used)} literals do not fit the rank row's M2 levels "
            f"({spec.wordlines} word slots a side; up to 512 do)"
        )
    need_left_tap = (x_right - x_left) > ONE_TAP_STRIP_UM
    row = replace(
        base,
        gates=tuple(gates),
        at=tuple(at),
        pin_at=tuple(pin_at),
        inputs=tuple(sorted(used)),
        outputs=tuple(g.out for g in gates if g.out.startswith("PS[")),
        right=right_nets,
        span=width - 1,
        tap=True,
        left_tap=need_left_tap,
        band_height=bands,
        m2_levels=m2_levels,
        name=f"{base.name}_{side.lower()}",
    )
    try:
        _ = row.net_levels
    except KeyError:
        raise NotImplementedError(
            f"{len(used)} literals do not fit the rank row's M2 levels "
            f"({spec.wordlines} word slots a side; up to 512 do)"
        ) from None
    if row.columns != width - 1:
        raise RuntimeError(f"no room for the {side} rank row's tap")
    if tied(x_of(width - 2)):
        raise RuntimeError(f"the {side} rank row's tap tie is on a tie")
    return row


def _labels(cell: Any, prefix: str) -> dict[int, float]:
    """``{k: x}`` of `cell`'s ``{prefix}[k]`` labels."""
    out = {}
    for lb in cell.labels:
        name = lb.text
        if name.startswith(prefix + "[") and name[len(prefix) + 1 : -1].isdigit():
            out[int(name[len(prefix) + 1 : -1])] = float(lb.origin[0])
    return out


def _strip_net(pin: str, half: str, spec: MacroSpec) -> str:
    """The core's net on a strip pin in `half`: the wordlines are the macro's;
    each half's and side's ``B`` rails their own; ``SEL`` the rank's ``PS``."""
    if pin.startswith("WL"):
        side = "R" if pin.startswith("WL_R") else "L"
        return wordline_net(half, side, int(pin[pin.index("[") + 1 : -1]))
    if pin.startswith("SEL"):
        k = int(pin[pin.index("[") + 1 : -1])
        return f"PS[{k + (spec.slices if pin.startswith('SEL_R') else 0)}]"
    if pin.startswith("B"):
        suffix = "_R" if pin.startswith("B_R") else ""
        return f"B_{half}{suffix}{pin[pin.index('['):]}"
    return pin


def _row_net(net: str, side: str) -> str:
    """The core's net on a rank row pin: the right row's literals are its own for now."""
    if side == "R" and not net.startswith("PS[") and net not in ("VDD", "VSS"):
        return f"R_{net}"
    return net


@dataclass(frozen=True)
class WordlineCore:
    """Both halves' strips and the rank between them, and the column they were built for."""

    cell: Any
    column: Any
    strips: Any
    rows: dict[str, GateRowSpec]
    foot: float
    band_height: float
    netlist: str


def build_wordline_core(spec: MacroSpec, cells: CellLibrary) -> WordlineCore:
    """The rank band from `band_foot`, the upper strips on it, the lower strips
    under it, mirrored, labelled with the core's nets.

    The upper half's columns stand on the upper strips' top, the lower half's
    hang, mirrored, from the lower strips' bottom.
    """
    gdstk = require_gdstk()
    library = cells.library
    column = build_column(cells, ColumnSpec(spec.wordlines))
    strips = build_strips(cells, column, spec.slice, spec.wordlines)
    x_left, _, x_right, ph = edge_boundary(strips)
    _, _, width, _ = edge_boundary(column)
    centre = width / 2
    foot = band_foot(ph)
    bands = _rank_bands_for(ph, rank_band_height(spec)[0])
    outer = "n" if spec.slice.rails[0][1] == "VSS" else "p"
    sel = _labels(strips, "SEL")
    sel_r = _labels(strips, "SEL_R")
    xs = [sel[k] for k in sorted(sel)]
    # The left row ends half a column short of the centre: the column grid
    # (the SEL lines') is half a column off it.
    row_end = centre - COLUMN / 2
    _, _, strip_end, _ = edge_boundary(next(r.cell for r in strips.references))
    rows = {side: rank_layout_row(spec, side, xs, x_left, row_end, outer, bands, strip_end) for side in SIDES}
    row_cells = {side: _to_um(r, library, r.name) for side, r in rows.items()}
    h = rows["L"].height / 1000
    top = 2 * h
    name = f"sram6t_core_{spec.words}x{spec.bits}"
    band = library.new_cell(f"{name}_rank")
    # The left row outer rail up: with VSS outer, turned over, in the band's top.
    flip = outer == "n"
    band.add(gdstk.Reference(row_cells["L"], (x_left, h + (h if flip else 0)), x_reflection=flip))
    # The right row: the same placement a half turn about (centre, h).
    band.add(
        gdstk.Reference(
            row_cells["R"],
            (2 * centre - x_left, 2 * h - (h + (h if flip else 0))),
            rotation=math.pi,
            x_reflection=flip,
        )
    )
    for x in xs:
        rect(band, (x - 0.009, 0, x + 0.009, top), M3)
    for k in sorted(sel_r):
        x = sel_r[k]
        if abs(x - (2 * centre - sel[k])) > 1e-6:
            raise RuntimeError(f"SEL_R[{k}] is not SEL[{k}] mirrored")
        rect(band, (x - 0.009, 0, x + 0.009, top), M3)

    def row_y(y_nm: float, upper: bool) -> float:
        y = y_nm / 1000
        if upper:
            return h + (h - y if flip else y)
        return h - (h - y if flip else y)

    for side, row in rows.items():
        for net in row.inputs:
            metal, (x, y) = row.pin_positions[net]
            gx = x_left + x / 1000
            origin = (gx, row_y(y, True)) if side == "L" else (2 * centre - gx, row_y(y, False))
            band.add(
                gdstk.Label(
                    _row_net(net, side),
                    origin,
                    layer=M3 if metal == "M3" else M2,
                    texttype=PIN_TEXTTYPE,
                )
            )
    rect(band, (x_left, 0, x_right, top), BOUNDARY)

    core = library.new_cell(name)
    core.add(
        gdstk.Reference(strips, (0, foot + top)),
        gdstk.Reference(band, (0, foot)),
        gdstk.Reference(strips, (0, foot), x_reflection=True),
    )
    rect(core, (x_left, foot - ph, x_right, foot + top + ph), BOUNDARY)
    for half, flipped in (("U", False), ("L", True)):
        for lb in strips.labels:
            if lb.text.startswith("SEL"):
                continue
            x, y = lb.origin
            origin = (x, foot - y if flipped else foot + top + y)
            core.add(gdstk.Label(_strip_net(lb.text, half, spec), origin, layer=lb.layer, texttype=PIN_TEXTTYPE))
    for lb in band.labels:
        x, y = lb.origin
        core.add(gdstk.Label(lb.text, (x, foot + y), layer=lb.layer, texttype=PIN_TEXTTYPE))

    pins = strips_pins(spec.slices, spec.wordlines)
    outer_nets = [
        _strip_net(p, half, spec)
        for half in "UL"
        for p in pins
        if not p.startswith("SEL") and p not in ("VDD", "VSS")
    ]
    literals = [_row_net(n, side) for side, row in rows.items() for n in row.inputs]
    lines = [strips_netlist(spec.slice, spec.wordlines, strips.name).replace("\n.END\n", "\n")]
    for row in rows.values():
        lines += _row_cdl(row)
    lines.append(f".SUBCKT {name} {' '.join([*outer_nets, *literals, 'VDD', 'VSS'])}")
    for half in "UL":
        lines.append(f"X{half} {' '.join(_strip_net(p, half, spec) for p in pins)} {strips.name}")
    for side, row in rows.items():
        lines.append(f"XR{side} {' '.join(_row_net(p, side) for p in row.pins)} {row.name}")
    lines += [f".ENDS {name}", ".END", ""]
    return WordlineCore(core, column, strips, rows, foot, top, "\n".join(lines))
