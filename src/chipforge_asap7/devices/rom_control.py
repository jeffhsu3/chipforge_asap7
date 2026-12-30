"""The NOR ROM's self-timed read controller: CLK and RESETN to PRECHN, EVAL and SAMPLE.

CLK high asks for a precharge and CLK low for a read, as in the B-ROM
(`chipforge_asap7.brom.controller`)::

    REQ    = RESETN . !CLK
    PRECHN = REQ + EVAL               precharge off while a read is pending
    EVAL   = (REQ + SAMPLE) . PRECHN  the wordline gate, once precharge is off
    SAMPLE = REQ . EVAL . READY       the sample latches, once the replica reads

``READY`` is the replica bit's read leaf: high once the replica bitline,
programmed in every word, has discharged.  A read opens the sample latches
only after the slowest bitline could have.  When CLK rises the phases fall
in order -- SAMPLE, then EVAL (held by SAMPLE), then PRECHN (held by EVAL)
-- so the latches close before the wordline falls and the bitlines
precharge only after it has.  RESETN low is CLK high: it drains a read the
same way and does not touch the latched data.  Each gate watches the
drivers' outputs, not their inputs.

In static CMOS, eleven gates::

    RN  = !RESETN               REQ = NOR(CLK, RN)
    EN  = NOR(REQ, EVAL)        PRECHN = !EN        PN = !PRECHN
    ERN = NOR(REQ, SAMPLE)      EV0 = NOR(ERN, PN)  EVAL = !!EV0
    SN  = NAND(REQ, EVAL, READY)                    SAMPLE = !SN

`RomControlSpec` draws them on one or more abutting dense rows
(`chipforge_asap7.devices.rowcell`, `rows=1` by default, or folded into
`rows=2`/`3` to halve or third the footprint width).  Adjacent gates whose
facing edges are both supply columns share that supply column on one merged
diffusion island, eliminating redundant diffusion breaks.  A gate's inputs
are its poly stripes, each with a gate contact on the seam and an M1 bar to
its net's M2 track.  Its output is the drains joined along the via rows and
one M3 column.  `assign_levels` gives every net in each row a track by
interval colouring of the spans its terminals cover; ``PRECHN`` keeps row 0's
top track from the cell's left edge, where it meets the address latches'
``PRECHN`` track (`chipforge_asap7.devices.rom_latch`).  Cross-row nets and
top-edge pins (``CLK``, ``RESETN``, ``READY``, ``EVAL``, ``SAMPLE``) rise on
conflict-free M3 columns to the cell's top edge.

With ``edge``, CLK rising starts a read that ends itself, and the bitlines
precharge in between, whatever CLK is doing.  ``REQ`` becomes a latch, set
by the rising edge and reset once the sample latches have had the word for
``done_delay`` inverters::

    ARMED  = !REQ . (!CLK + ARMED)    armed while CLK is low, disarmed by a read
    REQ    = RESETN . !DONE . (CLK . ARMED + REQ)
    DONE   = SAMPLE, delayed from the controller or the far row receiver

``PRECHN``, ``EVAL`` and ``SAMPLE`` are as above, so the read drains in the
same order once ``DONE`` drops ``REQ``.  The address latches close as
``PRECHN`` rises, now just after CLK rises, and the sample latches hold the
word until the next read's ``SAMPLE``.  In static CMOS::

    CLKB  = !CLK                       RN   = !RESETN
    ARMED = NOR(REQ, ARMB)             ARMB = NOR(CLKB, ARMED)
    SET   = NOR(CLKB, ARMB)            REQB = NOR(SET, REQ)
    REQ   = NOR(RN, DONE, REQB)        DONE = SN or SAMPLE_ACKB, through an odd chain

``REQ`` clears ``ARMED`` through two gates and then ``SET`` through a third,
by which time ``REQB`` already holds ``REQ`` up.

With hold_eval, ERN uses DONE in place of SAMPLE. In a muxed sequential
read this keeps the selected row and way stable until the returning
sample clock releases DONE.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from ..layout.rules import CONTACT_SIZE
from ..verification.stack import FITTED_CORNER, wire_ohm_per_um
from .cli import parse_spec, write_gds
from .delay_cell import DelayChain, DelayFrame
from .delay_cell import chain as delay_chain
from .finfet import SELECT_X_ENC, VT_LAYERS
from .rom_latch import LANDING_CLEAR, M3_EDGE
from .rom_sense import VALID_MUX, _reach
from .row import RowBand, RowStack
from .rowcell import (
    CAP,
    ISLAND_OVERHANG,
    PAD,
    draw_frame,
    draw_rails,
    gate_contact,
    island,
    label,
    m2_track,
    m3_column,
    sd_contact,
    square,
    stack_to_m3,
    supply_contact,
    via_y,
)

__all__ = [
    "CONTROL_INPUTS",
    "CONTROL_OUTPUTS",
    "GateSpec",
    "PlacedGate",
    "RomControlSpec",
    "assign_levels",
    "auto_done_delay",
    "auto_prech_delay",
    "auto_shift_delay",
    "build_rom_control_row",
]

CONTROL_INPUTS = ("CLK", "RESETN", "READY")
CONTROL_OUTPUTS = ("PRECHN", "EVAL", "SAMPLE")
_TOP_PINS = (*CONTROL_INPUTS, "EVAL", "SAMPLE")
#: M2 levels between the via rows, as on the address-latch row.
LEVELS = 7
#: Two tracks on one level, end to end.
TRACK_END_SPACE = 36

# Each kind's columns, p band and n band: a supply ("S"), the output ("Y") or
# an uncontacted series node (None).  Stripe i joins columns i and i + 1.
# A stacked delay chain ("dly", `chipforge_asap7.devices.delay_cell`) also
# has its internal outputs (their own names) and "-", no diffusion.
# nor2 and nor3 start both bands on "S" so adjacent gates can share supply
# columns on a merged diffusion island.
_KINDS: dict[str, tuple[tuple[str | None, ...], tuple[str | None, ...]]] = {
    "nor2": (("S", None, "Y"), ("S", "Y", "S")),
    "nand2": (("S", "Y", "S"), ("S", None, "Y")),
    "nand3": (("Y", "S", "Y", "S"), ("S", None, None, "Y")),
    "nor3": (("S", None, None, "Y"), ("S", "Y", "S", "Y")),
}


#: The `chipforge_asap7.devices.delay_cell.SITES` entry for a delay chain,
#: by its input net.
_DELAY_SITES = {"SN": "sn", "SAMPLE_ACKB": "ack", "S2": "s2"}


@dataclass(frozen=True)
class GateSpec:
    """One static CMOS gate: ``out = kind(*ins)``; ``inv`` (any ``fingers``)
    and ``nand3`` (``fingers=1`` or even) support multi-finger layouts.

    ``dly`` targets the delay of `delay` plain inverters at its modeled site.
    An odd target inverts its one input. Its stages, columns and
    internal wiring come from `chipforge_asap7.devices.delay_cell`, and its
    internal nets (`internal_nets`) stay off the controller's tracks. It is
    drawn in `frame`'s rows, the sequential controller's when ``None``.
    """

    out: str
    kind: Literal["inv", "nor2", "nand2", "nand3", "nor3", "dly"]
    ins: tuple[str, ...]
    fingers: int = 1
    vt: Literal["rvt", "lvt", "slvt", "sram"] | None = None
    delay: int = 0
    frame: DelayFrame | None = None

    @cached_property
    def chain(self) -> DelayChain:
        if self.kind != "dly":
            raise ValueError(f"{self.out} is not a delay chain")
        # Reuse the physically routed, even-polarity S2 cells. The report
        # measures their delay in the actual READY path, at its actual load.
        site = (
            "s2" if self.out.startswith("RDM") else _DELAY_SITES.get(self.ins[0], "fo1")
        )
        frame = DelayFrame() if self.frame is None else self.frame
        return delay_chain(self.delay, self.delay % 2 == 1, site, frame)

    def _chain_net(self, net: str | None) -> str | None:
        if net in (None, "S", "Y", "-"):
            return net
        if net == "A":
            return self.ins[0]
        return f"{self.out.replace('<', '').replace('>', '')}_{net}"

    @cached_property
    def internal_nets(self) -> frozenset[str]:
        """Nets a ``dly`` chain wires itself, which the controller does not route."""
        if self.kind != "dly":
            return frozenset()
        bands = {self._chain_net(c) for c in self.chain.bands}
        return frozenset(n for n in bands if n not in (None, "S", "Y", "-"))

    @cached_property
    def stripes(self) -> tuple[str, ...]:
        """The net on each poly stripe, left to right (``None`` over a
        ``dly`` chain's diffusion breaks)."""
        if self.kind == "dly":
            return tuple(self._chain_net(n) for n in self.chain.stripes)  # type: ignore[misc]
        if self.kind == "inv":
            return self.ins * self.fingers
        if self.kind == "nand3" and self.fingers > 1:
            if self.fingers % 2 != 0:
                raise ValueError(
                    f"multi-finger nand3 requires even fingers, got {self.fingers}"
                )
            return (*self.ins, *reversed(self.ins)) * (self.fingers // 2)
        return self.ins

    @cached_property
    def bands(self) -> dict[str, tuple[str | None, ...]]:
        """Column nets of the p and n bands."""
        if self.kind == "dly":
            cols = tuple(self._chain_net(c) for c in self.chain.bands)
            return {"p": cols, "n": cols}
        if self.kind == "inv":
            cols = tuple("S" if i % 2 == 0 else "Y" for i in range(self.fingers + 1))
            return {"p": cols, "n": cols}
        if self.kind == "nand3" and self.fingers > 1:
            if self.fingers % 2 != 0:
                raise ValueError(
                    f"multi-finger nand3 requires even fingers, got {self.fingers}"
                )
            k = self.fingers // 2
            p = ("S",) + ("Y", "S") * (3 * k)
            n = ("S",) + (None, None, "Y", None, None, "S") * k
            return {"p": p, "n": n}
        p, n = _KINDS[self.kind]
        return {"p": p, "n": n}

    @property
    def columns(self) -> int:
        return len(self.bands["p"])

    @property
    def out_column(self) -> int:
        """The column of the output's M3 (unflipped orientation)."""
        return _out_column(self.kind, self.bands)


def _out_column(
    kind: str, bands: dict[str, tuple[str | None, ...]]
) -> int:
    if kind in ("nor2", "nand2"):
        return 1
    ys = {b: {i for i, n in enumerate(c) if n == "Y"} for b, c in bands.items()}
    common = ys["p"] & ys["n"]
    return min(common) if common else max(ys["p"] | ys["n"])


@dataclass(frozen=True)
class PlacedGate:
    """A gate placed on a row, starting at column `column`, optionally mirrored in X."""

    gate: GateSpec
    row: int
    column: int
    flip_x: bool = False

    @property
    def stripes(self) -> tuple[str, ...]:
        return self.gate.stripes[::-1] if self.flip_x else self.gate.stripes

    @property
    def bands(self) -> dict[str, tuple[str | None, ...]]:
        if not self.flip_x:
            return self.gate.bands
        return {b: cols[::-1] for b, cols in self.gate.bands.items()}

    @property
    def out_column(self) -> int:
        return _out_column(self.gate.kind, self.bands)

    @property
    def end_column(self) -> int:
        """Last column index occupied by this gate (inclusive)."""
        return self.column + self.gate.columns - 1


def _gate_runs(pg: PlacedGate) -> list[tuple[str, list[int]]]:
    """``(net, stripe indices)`` of each run of same-net stripes the controller
    routes, the stripe to carry its gate contact first.

    A ``dly`` chain's internal nets and its diffusion breaks are left out, and
    its input's contact goes on `DelayChain.input_stripe`, clear of the first
    stage's output column.
    """
    internal = pg.gate.internal_nets
    runs: list[tuple[str, list[int]]] = []
    prev: str | None = None
    for i, net in enumerate(pg.stripes):
        if net is None or net in internal:
            prev = None
            continue
        if runs and net == prev:
            runs[-1][1].append(i)
        else:
            runs.append((net, [i]))
        prev = net
    if pg.gate.kind == "dly":
        k = pg.gate.chain.input_stripe
        if pg.flip_x:
            k = len(pg.stripes) - 1 - k
        for _, idx in runs:
            if k in idx:
                idx.remove(k)
                idx.insert(0, k)
    return runs


def _has_supply_edge(gate: GateSpec, side: Literal["left", "right"], flip: bool) -> bool:
    bands = gate.bands
    idx = (0 if side == "left" else -1) if not flip else (-1 if side == "left" else 0)
    return bands["p"][idx] == "S" and bands["n"][idx] == "S"


def _pack_row(
    gates: tuple[GateSpec, ...],
    row: int,
    *,
    default_vt: str = "rvt",
) -> tuple[list[PlacedGate], int]:
    """Pack `gates` onto `row`, merging adjacent same-Vt gates on shared ``("S", "S")`` columns.

    Gates start at column 1 so column 0 remains free of diffusion (holding
    the left select enclosure and optionally an input pin M3).  Gates with
    different effective threshold flavors keep a 1-column diffusion gap so
    ``LVT``/``SLVT`` implant markers maintain 46 nm ACTIVE enclosure and 17 nm
    GATE extension cleanly.
    """
    placed: list[PlacedGate] = []
    if not gates:
        return placed, 1
    # Look ahead so the first gate of a pair flips its ("S", "S") edge right
    # whenever the following same-Vt gate can meet it with an ("S", "S") left edge.
    for i, gate in enumerate(gates):
        g_vt = gate.vt or default_vt
        nxt = gates[i + 1] if i + 1 < len(gates) else None
        nxt_same_vt = nxt is not None and (nxt.vt or default_vt) == g_vt
        if not placed:
            flip = (
                nxt_same_vt
                and nxt is not None
                and not _has_supply_edge(gate, "right", False)
                and _has_supply_edge(gate, "right", True)
                and (
                    _has_supply_edge(nxt, "left", False)
                    or _has_supply_edge(nxt, "left", True)
                )
            )
            placed.append(PlacedGate(gate, row, 1, flip))
            continue
        prev = placed[-1]
        same_vt = (prev.gate.vt or default_vt) == g_vt
        prev_right_s = _has_supply_edge(prev.gate, "right", prev.flip_x)
        if same_vt and prev_right_s and _has_supply_edge(gate, "left", False):
            # Merge onto prev's rightmost ("S", "S") column!
            placed.append(PlacedGate(gate, row, prev.end_column, False))
        elif same_vt and prev_right_s and _has_supply_edge(gate, "left", True):
            placed.append(PlacedGate(gate, row, prev.end_column, True))
        else:
            # New diffusion island after one gap column (ACTIVE.S.2A = 92 nm).
            flip = (
                nxt_same_vt
                and nxt is not None
                and not _has_supply_edge(gate, "right", False)
                and _has_supply_edge(gate, "right", True)
                and (
                    _has_supply_edge(nxt, "left", False)
                    or _has_supply_edge(nxt, "left", True)
                )
            )
            placed.append(PlacedGate(gate, row, prev.end_column + 2, flip))
    return placed, placed[-1].end_column + 1


def _plan_slices(
    slices: list[tuple[GateSpec, ...]],
    input_pins: tuple[str, ...],
    top_m3_outputs: tuple[str, ...],
    rows: int,
    *,
    default_vt: str = "rvt",
) -> tuple[dict[str, PlacedGate], dict[str, tuple[int, int, int]], int]:
    """Pack `slices` onto `rows` and allocate conflict-free vertical M3 risers."""
    placed: dict[str, PlacedGate] = {}
    row_widths: list[int] = []
    for r, row_gates in enumerate(slices):
        pgs, width = _pack_row(row_gates, r, default_vt=default_vt)
        row_widths.append(width)
        for pg in pgs:
            placed[pg.gate.out] = pg

    # Find which rows touch each net and each net's horizontal terminal centers.
    net_rows: dict[str, set[int]] = {}
    net_xs: dict[str, list[int]] = {}
    row0_xs: dict[str, list[int]] = {}
    for pg in placed.values():
        net_rows.setdefault(pg.gate.out, set()).add(pg.row)
        net_xs.setdefault(pg.gate.out, []).append(pg.column + pg.out_column)
        if pg.row == 0:
            row0_xs.setdefault(pg.gate.out, []).append(pg.column + pg.out_column)
        for i, net in enumerate(pg.stripes):
            if net is None or net in pg.gate.internal_nets:
                continue
            net_rows.setdefault(net, set()).add(pg.row)
            net_xs.setdefault(net, []).append(pg.column + i)
            if pg.row == 0:
                row0_xs.setdefault(net, []).append(pg.column + i)

    # Determine which nets need a vertical M3 riser (top pins or cross-row nets).
    riser_needs: list[tuple[str, int, int, int | None]] = []
    top_m3 = set(input_pins) | set(top_m3_outputs)
    for pin in input_pins:
        rs = net_rows[pin]
        riser_needs.append((pin, min(rs), rows - 1, None))
    for out_pin in top_m3_outputs:
        pg = placed[out_pin]
        rs = net_rows[out_pin]
        if rows > 1 or len(rs) > 1:
            riser_needs.append(
                (out_pin, min(rs), rows - 1, pg.column + pg.out_column)
            )
    for net, rs in net_rows.items():
        if net in top_m3 or len(rs) <= 1:
            continue
        pg = placed[net]
        riser_needs.append((net, min(rs), max(rs), pg.column + pg.out_column))

    # Track M3 column reservations across rows: (row, col) -> net.
    taken_m3: dict[tuple[int, int], str] = {}
    for pg in placed.values():
        taken_m3[(pg.row, pg.column + pg.out_column)] = pg.gate.out

    max_col = max(row_widths)
    risers: dict[str, tuple[int, int, int]] = {}

    def can_use(col: int, r_lo: int, r_hi: int, net: str) -> bool:
        for r in range(r_lo, r_hi + 1):
            owner = taken_m3.get((r, col))
            if owner is not None and owner != net:
                return False
        return True

    # Allocate drivers that can reuse their own out_column first, then
    # remaining nets nearest to their mean column (preferring col 0 / gaps).
    def sort_key(item: tuple[str, int, int, int | None]) -> tuple[int, int, str]:
        net, r_lo, r_hi, own = item
        return (0 if own is not None else 1, -(r_hi - r_lo), net)

    for net, r_lo, r_hi, own in sorted(riser_needs, key=sort_key):
        # When a net driven on a higher row feeds row 0 (where PRECHN takes
        # level 6 across the left half), drop its riser near its row-0 sink
        # instead of dragging a long M2 track across row 0.
        drop_to_row0 = (
            own is not None
            and r_lo == 0
            and placed[net].row > 0
            and net in row0_xs
        )
        if own is not None and not drop_to_row0 and can_use(own, r_lo, r_hi, net):
            chosen = own
        else:
            xs = row0_xs[net] if drop_to_row0 else net_xs[net]
            target = sum(xs) / len(xs)
            # Visit only as many columns as needed, still preferring the
            # lower column on a tie. READY timers can span hundreds of CPP.
            left = int(target)
            right = left + 1
            while left >= 0 or right < max_col:
                if right >= max_col or (left >= 0 and target - left <= right - target):
                    chosen = left
                    left -= 1
                else:
                    chosen = right
                    right += 1
                if can_use(chosen, r_lo, r_hi, net):
                    break
            else:
                chosen = max_col
                max_col += 1
        for r in range(r_lo, r_hi + 1):
            taken_m3[(r, chosen)] = net
        risers[net] = (chosen, r_lo, r_hi)

    return placed, risers, max_col


def _plan_fits_m2(
    placed: dict[str, PlacedGate],
    risers: dict[str, tuple[int, int, int]],
    rows: int,
    *,
    num_levels: int = LEVELS,
    prechn_left_edge: bool = True,
) -> bool:
    """Return True iff every row's M2 tracks fit inside `num_levels`."""
    rows_nets: list[dict[str, dict[str, list[int]]]] = [{} for _ in range(rows)]
    for pg in placed.values():
        nets = rows_nets[pg.row]
        x_out = (pg.column + pg.out_column + 1) * GATE_PITCH
        nets.setdefault(pg.gate.out, {"v1": [], "v2": []})["v2"].append(x_out)
        for net, idx in _gate_runs(pg):
            x = (pg.column + idx[0] + 1) * GATE_PITCH + GATE_PITCH // 2
            nets.setdefault(net, {"v1": [], "v2": []})["v1"].append(x)
    for net, (col, r_lo, r_hi) in risers.items():
        xr = (col + 1) * GATE_PITCH
        for r in range(r_lo, r_hi + 1):
            if net in rows_nets[r] and xr not in rows_nets[r][net]["v2"]:
                rows_nets[r][net]["v2"].append(xr)

    for r, nets in enumerate(rows_nets):
        spans: dict[str, tuple[int, int]] = {}
        for net, t in nets.items():
            xs = t["v1"] + t["v2"]
            if not xs:
                continue
            if prechn_left_edge and net == "PRECHN" and r == 0:
                spans[net] = (0, max(xs) + PAD)
            elif len(set(xs)) > 1:
                spans[net] = (min(xs) - PAD, max(xs) + PAD)
        try:
            assign_levels(
                spans,
                num_levels,
                fixed={"PRECHN": num_levels - 1}
                if prechn_left_edge and r == 0 and "PRECHN" in spans
                else None,
            )
        except ValueError:
            return False
    return True


def _partition_gates(
    gates: tuple[GateSpec, ...],
    rows: int,
    *,
    feasible: Any = None,
    default_vt: str = "rvt",
    width_limit: int | None = None,
) -> list[tuple[GateSpec, ...]]:
    """Split `gates` into `rows` contiguous slices minimizing peak packed width.

    ``PRECHN`` always remains in row 0 so its M2 track meets the address
    latches at the left edge of row 0.  When `feasible` is supplied and the
    minimum-width DP partition overflows M2 tracks, searches cuts in increasing
    order of ``(max_width, sum_widths)`` for the narrowest M2-feasible split.
    """
    n = len(gates)
    if rows == 1:
        return [gates]
    if rows > n:
        raise ValueError(f"cannot fold {n} gates across {rows} rows")
    prechn_idx = next(i for i, g in enumerate(gates) if g.out == "PRECHN")

    # Precompute packed width for every contiguous slice [i:j].
    width_cache: dict[tuple[int, int], int] = {}

    def slice_width(i: int, j: int) -> int:
        key = (i, j)
        if key not in width_cache:
            # Packing looks ahead to orient the last unmerged gate, but
            # its orientation cannot affect the end of this prefix.
            placed, _ = _pack_row(gates[i:], 0, default_vt=default_vt)
            for end, pg in enumerate(placed, i + 1):
                width_cache[i, end] = pg.end_column + 1
        return width_cache[key]

    # Exact DP: dp[r][j] = (max_width, sum_widths, split_i) for r rows covering gates[:j].
    inf = 10**9
    dp: list[list[tuple[int, int, int]]] = [[(inf, inf, -1)] * (n + 1) for _ in range(rows + 1)]
    for j in range(prechn_idx + 1, n - (rows - 1) + 1):
        dp[1][j] = (slice_width(0, j), j, 0)
    for r in range(2, rows + 1):
        for j in range(max(prechn_idx + 1, r), n - (rows - r) + 1):
            best = (inf, inf, -1)
            for i in range(max(prechn_idx + 1, r - 1), j):
                prev_w, _, _ = dp[r - 1][i]
                if prev_w >= inf:
                    continue
                w = max(prev_w, slice_width(i, j))
                # Tie-break: balance row widths by minimizing sum of widths.
                cand = (w, dp[r - 1][i][1] + slice_width(i, j), i)
                best = min(best, cand)
            dp[r][j] = best

    cuts = [n]
    cur = n
    for r in range(rows, 1, -1):
        cur = dp[r][cur][2]
        cuts.append(cur)
    cuts.append(0)
    cuts.reverse()
    dp_slices = [gates[cuts[r] : cuts[r + 1]] for r in range(rows)]
    # Later gate orders must beat the incumbent. Risers can only widen
    # the packed rows, so the minimum width also bounds routed width.
    if width_limit is not None and dp[rows][n][0] >= width_limit:
        return dp_slices
    if feasible is None or feasible(dp_slices):
        return dp_slices

    # M2-aware cut search: test cuts in order of (max_width, sum_widths).
    if rows == 2:
        cands2 = sorted(
            (
                max(slice_width(0, c1), slice_width(c1, n)),
                slice_width(0, c1) + slice_width(c1, n),
                c1,
            )
            for c1 in range(prechn_idx + 1, n)
        )
        for width, _, c1 in cands2:
            if width_limit is not None and width >= width_limit:
                break
            cand_slices = [gates[:c1], gates[c1:]]
            if feasible(cand_slices):
                return cand_slices
    elif rows == 3:
        cands3 = sorted(
            (
                max(slice_width(0, c1), slice_width(c1, c2), slice_width(c2, n)),
                slice_width(0, c1) + slice_width(c1, c2) + slice_width(c2, n),
                c1,
                c2,
            )
            for c1 in range(prechn_idx + 1, n - 1)
            for c2 in range(c1 + 1, n)
        )
        for width, _, c1, c2 in cands3:
            if width_limit is not None and width >= width_limit:
                break
            cand_slices = [gates[:c1], gates[c1:c2], gates[c2:]]
            if feasible(cand_slices):
                return cand_slices
    return dp_slices


def _mux_gates(fingers: int, mux: int) -> tuple[GateSpec, ...]:
    """One-hot ``YSEL<0..mux-1>`` decoder from latched ``AMUX<0..mux_bits-1>``."""
    if mux == 1:
        return ()
    if mux == 2:
        return (
            GateSpec("AMUXN0", "inv", ("AMUX<0>",)),
            GateSpec("YSEL<0>", "inv", ("AMUX<0>",), fingers),
            GateSpec("YSEL<1>", "inv", ("AMUXN0",), fingers),
        )
    if mux == 4:
        return (
            GateSpec("AMUXN0", "inv", ("AMUX<0>",)),
            GateSpec("AMUXN1", "inv", ("AMUX<1>",)),
            GateSpec("YSN0", "nand2", ("AMUXN0", "AMUXN1")),
            GateSpec("YSEL<0>", "inv", ("YSN0",), fingers),
            GateSpec("YSN1", "nand2", ("AMUX<0>", "AMUXN1")),
            GateSpec("YSEL<1>", "inv", ("YSN1",), fingers),
            GateSpec("YSN2", "nand2", ("AMUXN0", "AMUX<1>")),
            GateSpec("YSEL<2>", "inv", ("YSN2",), fingers),
            GateSpec("YSN3", "nand2", ("AMUX<0>", "AMUX<1>")),
            GateSpec("YSEL<3>", "inv", ("YSN3",), fingers),
        )
    if mux == 8:
        gates: list[GateSpec] = [
            GateSpec("AMUXN0", "inv", ("AMUX<0>",)),
            GateSpec("AMUXN1", "inv", ("AMUX<1>",)),
            GateSpec("AMUXN2", "inv", ("AMUX<2>",)),
        ]
        for way in range(8):
            a0 = "AMUX<0>" if way & 1 else "AMUXN0"
            a1 = "AMUX<1>" if way & 2 else "AMUXN1"
            a2 = "AMUX<2>" if way & 4 else "AMUXN2"
            gates.append(GateSpec(f"YSN{way}", "nand3", (a0, a1, a2)))
            gates.append(GateSpec(f"YSEL<{way}>", "inv", (f"YSN{way}",), fingers))
        return tuple(gates)
    raise ValueError(f"mux must be one of {VALID_MUX}, got {mux}")


def auto_done_delay(
    spec: Any = None,
    *,
    words: int | None = None,
    bits: int | None = None,
    mux: int | None = None,
    banks: int | None = None,
    fins: int | None = None,
    sample_feedback: bool | None = None,
) -> int:
    """Calibrated odd `done_delay` inverter count for a flow-through NOR ROM.

    Estimate the sample window from the array dimensions, column mux, banks
    and bitcell fins. The calibration uses TT, FF and SS read simulations.

    Without the far-row handshake (mux 1) the chain must outlast ``SAMPLE``
    reaching the farthest latch, which grows with the bank and does not
    speed up with the transistors: fast is the corner that needs the most
    stages.  Wide mux-1 macros can need more than 15 inverters. At 1024 words
    and the fast corner: 1024x592 at two banks (1 fin, 64-row straps) fails a
    read at 23 and reads at 25 and 27; 1024x280 at 2 fins never opens its
    far latch at 15 and reads at 31 and 41; 1024x148 at 2 fins and 1024x198
    at 1 fin read at 15.

    Can be called with a `RomDecoderSpec` as `spec` or with explicit keyword
    arguments ``words``, ``bits``, ``mux``, ``banks``, ``fins``.
    """
    if spec is not None:
        words = spec.array.words if words is None else words
        bits = spec.array.bits if bits is None else bits
        mux = spec.mux if mux is None else mux
        banks = spec.banks if banks is None else banks
        fins = spec.array.bitcell.fins if fins is None else fins
        if sample_feedback is None:
            sample_feedback = bool(mux > 1)
    else:
        words = 64 if words is None else words
        bits = 16 if bits is None else bits
        mux = 1 if mux is None else mux
        banks = 1 if banks is None else banks
        fins = 2 if fins is None else fins
        if sample_feedback is None:
            sample_feedback = bool(mux > 1)

    if mux not in VALID_MUX:
        raise ValueError(f"mux must be one of {VALID_MUX}, got {mux}")
    if banks not in (1, 2):
        raise ValueError(f"banks must be 1 or 2, got {banks}")
    if words < 1 or bits < 1 or fins < 1:
        raise ValueError("words, bits, and fins must be positive integers")

    # Estimate worst-bank vertical height (um) driving SAMPLE M3 & WL M3 skew.
    bot_bits = bits // 2 if banks == 2 else bits
    bot_phys = bot_bits * mux
    # Approx physical bit pitch: (fins + 1) * 27 nm plus ~5% strap overhead.
    bank_h_um = bot_phys * (fins + 1) * 0.0285
    wl_words = max(1, words // mux)

    if sample_feedback:
        # With far-row SAMPLE_ACKB handshake, SAMPLE has already reached the
        # farthest populated row and returned before the DONE inverter chain
        # starts. Only a short odd chain is needed to keep positive latch-open
        # margin across TT/FF/SS as bank height & wordline count grow.
        delay = 3
        if bank_h_um >= 22.0 or wl_words >= 2048:
            delay = 5
        return delay

    # Without sample_feedback (mux == 1), DONE starts directly from SN inside
    # the controller, so the inverter chain must outlast SAMPLE M3 column RC +
    # row M2 RC + latch switching across TT/FF/SS.  The slope is fast's: 27 at
    # 1024x592 b2 (25 reads, 23 fails) and 35 at 1024x280 f2 (31 reads).
    stages = 5 + int(bank_h_um * 1.2) + (2 if wl_words >= 1024 else 0)
    # The fast/maximum-wire burst needs the extra latch-open time even
    # after speeding up PRECHN. Keep both wire corners on the same layout.
    if spec is not None and getattr(spec, "wide_burst", False):
        stages = max(35, stages)
    return stages if stages % 2 == 1 else stages + 1


def auto_prech_delay(
    spec: Any = None,
    *,
    words: int | None = None,
    bits: int | None = None,
    mux: int | None = None,
    banks: int | None = None,
    fins: int | None = None,
) -> int:
    """Calibrated even `prech_delay` inverter count (`>= 4`) for selective precharge.

    Covers the worst-case far-end bitline ``0.55 -> 0.95 VDD`` precharge tail
    after replica ``READY`` falls, plus dual-bank M5 bridge skew when
    ``banks == 2``.  Calibrated against BSIM-CMG 107 SS (0.63 V, 125 °C)
    distributed M2 bitline RC precharge waveforms across ``(words, bits, mux,
    banks, fins)``.

    Can be called with a `RomDecoderSpec` as `spec` or with explicit keyword
    arguments ``words``, ``bits``, ``mux``, ``banks``, ``fins``.
    """
    if spec is not None:
        words = spec.array.words if words is None else words
        bits = spec.array.bits if bits is None else bits
        mux = spec.mux if mux is None else mux
        banks = spec.banks if banks is None else banks
        fins = spec.array.bitcell.fins if fins is None else fins
    else:
        words = 64 if words is None else words
        bits = 16 if bits is None else bits
        mux = 2 if mux is None else mux
        banks = 1 if banks is None else banks
        fins = 1 if fins is None else fins

    if mux not in VALID_MUX:
        raise ValueError(f"mux must be one of {VALID_MUX}, got {mux}")
    if banks not in (1, 2):
        raise ValueError(f"banks must be 1 or 2, got {banks}")
    if words < 1 or bits < 1 or fins < 1:
        raise ValueError("words, bits, and fins must be positive integers")

    wl_words = max(1, words // mux)
    half_words = max(1, wl_words // 2)
    bot_bits = bits // 2 if banks == 2 else bits
    bot_phys = bot_bits * mux
    bank_h_um = bot_phys * (fins + 1) * 0.0285

    # Distributed half-array BL RC tail (0.55 -> 0.95 VDD) at SS 0.63 V, 125 °C:
    # M2 wire (~58 nm/word, 18 nm wide, 0.1163 fF/um) + bitcell drain cap
    # (~0.017 fF/fin/word) charged by a 6-fin PMOS (~2.6 kOhm effective triode).
    half_um = half_words * 0.058
    r_bl_kohm = wire_ohm_per_um("M2", CONTACT_SIZE, FITTED_CORNER) / 1000 * half_um + 0.35
    c_bl_ff = 0.1163 * half_um + 0.017 * fins * half_words + 1.5
    tail_ps = 2.0 * (2.6 + 0.50 * r_bl_kohm) * c_bl_ff

    # Fixed FSM + PRECH_SELN slew + predecoder/WL delay absorbs ~20 ps of short
    # BL tails; each loaded RVT inverter stage adds ~8 ps at SS 0.63 V, 125 °C.
    stages = 4.0 + max(0.0, (tail_ps - 20.0) / 8.0)
    if banks == 2:
        # Dual-bank M5 bridge + top-lane skew: +2 stages for compact arrays
        # (half_words <= 64), +4 stages for larger arrays.
        stages += 4.0 if half_words > 64 else 2.0
    elif bank_h_um >= 80.0:
        stages += 2.0

    n = int(stages + 0.999)
    if n % 2 != 0:
        n += 1
    if half_words > 512 or n > 28:
        raise ValueError(
            f"selective_precharge requires {n} delay stages (> 28-stage cap) "
            f"for wl_words={wl_words} (half_words={half_words}, fins={fins}), "
            f"which starves far-end M2 bitline precharge and fails read-0; "
            f"use selective_precharge=False (global precharge)"
        )
    # The distributed M2 tail alone cannot size the pulse in a tall
    # sequential lane. The 40 um banks (710 rows at mux 2, 708 at mux 4)
    # lose word 1 at FF on both wire corners, even at a 3 ns interval.
    if getattr(spec, "sequential", False) and half_words == 512 and bank_h_um >= 40:
        raise ValueError(
            "automatic selective_precharge fails read-0 at fast for a 512-word "
            "half with a tall sequential bank; use selective_precharge=False "
            "(global precharge)"
        )
    return max(4, n)


def auto_shift_delay(
    spec: Any = None,
    *,
    words: int | None = None,
    mux: int | None = None,
) -> int:
    """Calibrated even `shift_delay` RVT inverter count (``>= 6``) for sequential
    ``PHI2`` slave-latch pulse width across TT/FF/SS."""
    if spec is not None:
        words = spec.array.words if words is None else words
        mux = spec.mux if mux is None else mux
    else:
        words = 64 if words is None else words
        mux = 1 if mux is None else mux
    if mux not in VALID_MUX:
        raise ValueError(f"mux must be one of {VALID_MUX}, got {mux}")
    wl_words = max(1, words // mux)
    if wl_words <= 64:
        return 6
    if wl_words <= 256:
        return 8
    if wl_words <= 1024:
        return 10
    return 12


def _delay_gates(
    src: str,
    out: str,
    stages: int,
    prefix: str,
    *,
    stacked: bool,
    vt: Literal["rvt", "lvt", "slvt", "sram"] | None = None,
    frame: DelayFrame | None = None,
) -> tuple[GateSpec, ...]:
    """`stages` inverters from `src` to `out` (inner nets ``<prefix><i>``), or
    with `stacked` a narrower ``dly`` chain sized for that target, drawn in
    `frame`'s rows."""
    if stacked and stages > 1:
        dly = GateSpec(out, "dly", (src,), vt=vt, delay=stages, frame=frame)
        if dly.chain.columns < 2 * stages:
            return (dly,)
    chain = [f"{prefix}{i}" for i in range(stages - 1)] + [out]
    return tuple(
        GateSpec(o, "inv", (i,), vt=vt)
        for i, o in zip([src, *chain], chain, strict=False)
    )


def _seq_shift_gates(
    fingers: int, mux: int, shift_delay: int, *, stacked_delay: bool = False
) -> tuple[GateSpec, ...]:
    """Race-free non-overlapping ``PHI1`` / ``PHI2`` shift FSM, hierarchical
    carry clock gates (``FPHI1/2`` when ``mux > 1``, ``CPHI1/2`` always), and
    ``YSEL<0..mux-1>`` sense-lane output buffers.

    The coarse clocks cross the whole array, so a carry waits on the coarse
    ring's far end.  ``CRB1`` and ``CRB2`` are the ring's local ``P1B`` and
    ``P2B``, continued from the far end of their tracks back to the
    controller: the last points of the clocks to switch, so each is low only
    once the far end of its latches is open, and high only once it is shut.
    During a carry ``PHI1`` holds until ``CRB1`` has fallen; ``CPHI2`` waits
    for it to rise again, so the two never overlap at the far end; and the
    shift timer starts only once ``CRB2`` has fallen.  Without a carry both
    stay high and the phases run as they always did."""
    # Gates that share a net sit close: the row packer splits the list into
    # rows in order, and every net crossing rows takes M2 tracks.
    ylast = f"YSEL_Q<{mux - 1}>"
    gates: list[GateSpec] = [
        GateSpec("SARMB", "nor2", ("SAMPLE", "SARM")),
        GateSpec("SARM", "nor3", ("PTR_RST", "P2DONE", "SARMB")),
        GateSpec("P1_RAW", "nor3", ("SARMB", "EVN", "PHI2")),
        GateSpec("PHI1B", "inv", ("P1_RAW",)),
        GateSpec("PHI1", "inv", ("PHI1B",), fingers),
    ]
    if mux > 1:
        gates += [
            GateSpec("FP1N", "nand2", ("PHI1", ylast)),
            GateSpec("FPHI1", "inv", ("FP1N",), fingers),
            GateSpec("CP1N", "nand3", ("PHI1", ylast, "FINE<7>")),
        ]
    else:
        gates.append(GateSpec("CP1N", "nand2", ("PHI1", "FINE<7>")))
    gates += [
        GateSpec("CPHI1", "inv", ("CP1N",), fingers),
        # H1: CPHI1 is driven but the far end is not open yet.
        GateSpec("H1", "nor2", ("CP1N", "CR1")),
        GateSpec("CR1", "inv", ("CRB1",)),
        GateSpec("EVN", "nor2", ("EVAL", "H1")),
        GateSpec("P2_RAW", "nor3", ("SARMB", "EVAL", "PHI1")),
        GateSpec("PHI2B", "inv", ("P2_RAW",)),
        GateSpec("PHI2", "inv", ("PHI2B",), fingers),
    ]
    if mux > 1:
        gates += [
            GateSpec("FP2N", "nand2", ("PHI2", "YSEL_M<0>")),
            GateSpec("FPHI2", "inv", ("FP2N",), fingers),
        ]
    gates += [
        GateSpec("CP2N", "nand2", ("PHI2", "G2")),
        GateSpec("CPHI2", "inv", ("CP2N",), fingers),
        # G2: a carry is due and CPHI1's far end has shut.
        GateSpec("G2", "nor2", ("K2N", "CR1")),
        # K2N: no carry is due this shift.
        GateSpec("K2N", "nand2", ("YSEL_M<0>", "FINE_M<0>"))
        if mux > 1
        else GateSpec("K2N", "inv", ("FINE_M<0>",)),
        # H2: a carry is due but CPHI2's far end is not open yet.
        GateSpec("H2", "nor2", ("K2N", "CR2")),
        GateSpec("CR2", "inv", ("CRB2",)),
        GateSpec("S2", "nor2", ("PHI2B", "H2")),
        *_delay_gates(
            "S2", "P2DONE", shift_delay, "SD", stacked=stacked_delay, vt="rvt"
        ),
    ]
    if mux > 1:
        for way in range(mux):
            gates += [
                GateSpec(f"YSELB{way}", "inv", (f"YSEL_Q<{way}>",)),
                GateSpec(f"YSEL<{way}>", "inv", (f"YSELB{way}",), fingers),
            ]
    return tuple(gates)


def _delay_ready(drain: tuple[GateSpec, ...], stages: int) -> tuple[GateSpec, ...]:
    """Delay READY only at SN. Preserve any selective precharge connection."""
    if not stages:
        return drain
    idx = next(i for i, gate in enumerate(drain) if gate.out == "SN")
    sn = drain[idx]
    chain = []
    src = "READY"
    # Even S2 delay cells up through 24 units are checked in. Use whole
    # cells for long margins so no new layout solver is needed at build time.
    for start in range(0, stages, 24):
        out = f"RDM{start // 24}"
        chain.extend(
            _delay_gates(
                src, out, min(stages - start, 24), f"RD{start}_", stacked=True, vt="rvt"
            )
        )
        src = out
    qualified = replace(sn, ins=tuple(src if n == "READY" else n for n in sn.ins))
    return (*drain[:idx], *chain, qualified, *drain[idx + 1 :])


def controller_gates(
    fingers: int,
    edge: bool = False,
    done_delay: int = 15,
    mux: int = 1,
    *,
    ready_delay: int = 0,
    hold_eval: bool = False,
    sample_feedback: bool = False,
    selective_precharge: bool = False,
    prech_delay: int = 4,
    chip_enable: bool = False,
    sample_fingers: int | None = None,
    precharge_fingers: int | None = None,
    sequential: bool = False,
    shift_delay: int = 8,
    stacked_done: bool = False,
    stacked_shift: bool = False,
    delay_frame: DelayFrame | None = None,
) -> tuple[GateSpec, ...]:
    """The controller's gates in row order; the output drivers have `fingers` stripes
    (``SAMPLE`` and global ``PRECHN`` use `sample_fingers` / `precharge_fingers` when given).

    With `edge`, ``REQ`` is latched from CLK's rising edge and reset by
    ``DONE``, `done_delay` inverters after ``SN`` or the far-row ``SAMPLE_ACKB``.
    With `selective_precharge`, replaces the 9-gate drain path with the 18-gate
    selective-precharge FSM + even `prech_delay` tail timer (strictly ``rvt``
    so fast ``lvt``/``slvt`` periphery does not shorten the BL precharge pulse)
    driving ``PRECH_SELN`` while ``PRECHN`` serves strictly as ``AL_HOLD``.
    With `chip_enable`, samples active-high ``CE`` synchronously via a static
    NOR latch (on ``CLK`` rising when `edge` is True, or ``CLK`` falling when
    `edge` is False) so mid-phase ``CE`` transitions can neither false-trigger
    an inhibited cycle nor abort an active read.
    With `mux > 1`, appends the 1-of-`mux` ``YSEL<0..mux-1>`` decoder from ``AMUX<0..mux_bits-1>``.
    With `stacked_done` (any `edge` controller) and `stacked_shift`
    (sequential only), the ``DONE`` and ``P2DONE`` timers are stacked delay
    chains (`chipforge_asap7.devices.delay_cell`) sized for targets of
    `done_delay` and `shift_delay` inverters. An address-decoded controller's
    ``DONE`` chain is drawn in `delay_frame`, its rows."""
    s_fingers = fingers if sample_fingers is None else sample_fingers
    if (
        type(ready_delay) is not int
        or ready_delay < 0
        or ready_delay % 2
        or (ready_delay and not sequential)
    ):
        raise ValueError("ready_delay must be even, nonnegative and sequential")
    if not isinstance(hold_eval, bool) or (
        hold_eval and (not sequential or not sample_feedback or mux == 1 or selective_precharge)
    ):
        raise ValueError("hold_eval requires a muxed sequential ROM with sample feedback and shared precharge")
    if stacked_shift and not sequential:
        raise ValueError("a stacked P2DONE timer needs a sequential controller")
    if stacked_done and not edge:
        raise ValueError("a stacked DONE timer needs an edge controller")
    if sequential:
        start = "SAMPLE_ACKB" if sample_feedback else "SN"
        drain = (
            _selective_drain_gates(fingers, prech_delay, sample_fingers=s_fingers)
            if selective_precharge
            else _drain_gates(
                fingers,
                sample_fingers=s_fingers,
                precharge_fingers=precharge_fingers,
                block_eval_by_phi2=True,
                hold_eval=hold_eval,
            )
        )
        return (
            GateSpec("RN", "inv", ("RESETN",)),
            GateSpec("CLKB", "inv", ("CLK",)),
            GateSpec("CEB", "inv", ("CE",)),
            GateSpec("CS", "nor3", ("CEB", "CLK", "RN")),
            GateSpec("CR", "nor2", ("CE", "CLK")),
            GateSpec("CEL", "nor3", ("CR", "CELB", "RN")),
            GateSpec("CELB", "nor2", ("CS", "CEL")),
            GateSpec("RWB", "inv", ("REWIND",)),
            GateSpec("RWS", "nor3", ("RWB", "CLK", "RN")),
            GateSpec("RWR", "nor2", ("REWIND", "CLK")),
            GateSpec("RWL", "nor3", ("RWR", "RWLB", "RN")),
            GateSpec("RWLB", "nor2", ("RWS", "RWL")),
            GateSpec("RW_ACT", "nor2", ("CLKB", "RWLB")),
            GateSpec("PTR_RSTN0", "nor2", ("RN", "RW_ACT")),
            GateSpec("PTR_RST", "inv", ("PTR_RSTN0",)),
            GateSpec("PTR_RSTN", "inv", ("PTR_RST",), fingers),
            GateSpec("GO_N", "nand2", ("CEL", "RWLB")),
            GateSpec("ARMED", "nor2", ("REQ", "ARMB")),
            GateSpec("ARMB", "nor2", ("CLKB", "ARMED")),
            GateSpec("SET", "nor3", ("CLKB", "ARMB", "GO_N")),
            GateSpec("REQB", "nor2", ("SET", "REQ")),
            GateSpec("REQ", "nor3", ("PTR_RST", "DONE", "REQB")),
            *_delay_ready(drain, ready_delay),
            *_delay_gates(start, "DONE", done_delay, "DL", stacked=stacked_done),
            *_seq_shift_gates(fingers, mux, shift_delay, stacked_delay=stacked_shift),
        )
    mux_tail = _mux_gates(fingers, mux)
    drain = (
        _selective_drain_gates(fingers, prech_delay, sample_fingers=s_fingers)
        if selective_precharge
        else _drain_gates(
            fingers,
            sample_fingers=s_fingers,
            precharge_fingers=precharge_fingers,
        )
    )
    if edge:
        start = "SAMPLE_ACKB" if sample_feedback else "SN"
        done = _delay_gates(
            start, "DONE", done_delay, "DL", stacked=stacked_done, frame=delay_frame
        )
        if chip_enable:
            return (
                GateSpec("RN", "inv", ("RESETN",)),
                GateSpec("CLKB", "inv", ("CLK",)),
                GateSpec("CEB", "inv", ("CE",)),
                GateSpec("CS", "nor3", ("CEB", "CLK", "RN")),
                GateSpec("CR", "nor2", ("CE", "CLK")),
                GateSpec("CEL", "nor3", ("CR", "CELB", "RN")),
                GateSpec("CELB", "nor2", ("CS", "CEL")),
                GateSpec("ARMED", "nor2", ("REQ", "ARMB")),
                GateSpec("ARMB", "nor2", ("CLKB", "ARMED")),
                GateSpec("SET", "nor3", ("CLKB", "ARMB", "CELB")),
                GateSpec("REQB", "nor2", ("SET", "REQ")),
                GateSpec("REQ", "nor3", ("RN", "DONE", "REQB")),
                *drain,
                *done,
                *mux_tail,
            )
        return (
            GateSpec("RN", "inv", ("RESETN",)),
            GateSpec("CLKB", "inv", ("CLK",)),
            GateSpec("ARMED", "nor2", ("REQ", "ARMB")),
            GateSpec("ARMB", "nor2", ("CLKB", "ARMED")),
            GateSpec("SET", "nor2", ("CLKB", "ARMB")),
            GateSpec("REQB", "nor2", ("SET", "REQ")),
            GateSpec("REQ", "nor3", ("RN", "DONE", "REQB")),
            *drain,
            *done,
            *mux_tail,
        )
    if chip_enable:
        return (
            GateSpec("RN", "inv", ("RESETN",)),
            GateSpec("CLKB", "inv", ("CLK",)),
            GateSpec("CEB", "inv", ("CE",)),
            GateSpec("CS", "nor3", ("CEB", "CLKB", "RN")),
            GateSpec("CR", "nor2", ("CE", "CLKB")),
            GateSpec("CEL", "nor3", ("CR", "CELB", "RN")),
            GateSpec("CELB", "nor2", ("CS", "CEL")),
            GateSpec("REQ", "nor3", ("CLK", "RN", "CELB")),
            *drain,
            *mux_tail,
        )
    return (
        GateSpec("RN", "inv", ("RESETN",)),
        GateSpec("REQ", "nor2", ("CLK", "RN")),
        *drain,
        *mux_tail,
    )


def _drain_gates(
    fingers: int,
    *,
    sample_fingers: int | None = None,
    precharge_fingers: int | None = None,
    block_eval_by_phi2: bool = False,
    hold_eval: bool = False,
) -> tuple[GateSpec, ...]:
    """``PRECHN``, ``EVAL`` and ``SAMPLE`` from ``REQ`` and ``READY``."""
    s_fingers = fingers if sample_fingers is None else sample_fingers
    p_fingers = fingers if precharge_fingers is None else precharge_fingers
    sn_fingers = 2 if s_fingers >= 8 else 1
    ev0 = (
        GateSpec("EV0", "nor3", ("ERN", "PN", "PHI2"))
        if block_eval_by_phi2
        else GateSpec("EV0", "nor2", ("ERN", "PN"))
    )
    return (
        GateSpec("EN", "nor2", ("REQ", "EVAL")),
        GateSpec("PRECHN", "inv", ("EN",), p_fingers),
        GateSpec("PN", "inv", ("PRECHN",)),
        # DONE rises after the far latch opens and clears REQ. Its falling
        # edge follows the return of SAMPLE_ACKB after that latch closes.
        # Keep EVAL asserted across the handoff so neither precharge nor
        # PHI2 (which changes the selected way) can race the far latch.
        GateSpec("ERN", "nor2", ("REQ", "DONE" if hold_eval else "SAMPLE")),
        ev0,
        GateSpec("EVB", "inv", ("EV0",)),
        GateSpec("EVAL", "inv", ("EVB",), fingers),
        GateSpec("SN", "nand3", ("REQ", "EVAL", "READY"), sn_fingers),
        GateSpec("SAMPLE", "inv", ("SN",), s_fingers),
    )


def _selective_drain_gates(
    fingers: int, prech_delay: int, *, sample_fingers: int | None = None
) -> tuple[GateSpec, ...]:
    """Race-free selective precharge + drain FSM from ``REQ`` and ``READY``.

    ``PRECHN`` serves strictly as ``AL_HOLD`` (address-latch hold on row 0's
    top M2 track), while active-low ``PRECH_SELN`` pulses to precharge only the
    selected way + sense-amp nodes + replica before break-before-make ``EVAL``.
    The ``PL0..PDLY_N`` tail inverter chain is pinned to ``vt="rvt"`` so fast
    ``lvt``/``slvt`` controller periphery never shortens the BL precharge pulse.
    """
    s_fingers = fingers if sample_fingers is None else sample_fingers
    sn_fingers = 2 if s_fingers >= 8 else 1
    pchain = [f"PL{i}" for i in range(prech_delay - 1)] + ["PDLY_N"]
    return (
        GateSpec("EN", "nor2", ("REQ", "EVAL")),
        GateSpec("PRECHN", "inv", ("EN",), fingers),
        GateSpec("PS_EN", "nand2", ("REQ", "PRECHN")),
        GateSpec("PS0", "nor3", ("PS_EN", "PDONE", "EVAL")),
        GateSpec("PDONE", "nor2", ("EN", "PDONEN")),
        GateSpec("PDONEN", "nor2", ("P_SET", "PDONE")),
        GateSpec("PRECH_SELN", "inv", ("PS0",), fingers),
        GateSpec("PRECH_SEL", "inv", ("PRECH_SELN",)),
        GateSpec("EV0", "nor3", ("ERN", "PDONEN", "PRECH_SEL")),
        GateSpec("EVB", "inv", ("EV0",)),
        GateSpec("EVAL", "inv", ("EVB",), fingers),
        GateSpec("ERN", "nor2", ("REQ", "SAMPLE")),
        GateSpec("SN", "nand3", ("REQ", "EVAL", "READY"), sn_fingers),
        GateSpec("SAMPLE", "inv", ("SN",), s_fingers),
        GateSpec("REQN", "inv", ("REQ",)),
        GateSpec("P_SET", "nor2", ("PDLY_N", "REQN")),
        GateSpec("READYN", "inv", ("READY",)),
        GateSpec("P_GO_N", "nand2", ("PRECH_SEL", "READYN")),
        *(
            GateSpec(out, "inv", (src,), vt="rvt")
            for src, out in zip(["P_GO_N", *pchain], pchain, strict=False)
        ),
    )


def assign_levels(
    spans: dict[str, tuple[int, int]],
    levels: int,
    fixed: dict[str, int] | None = None,
) -> dict[str, int]:
    """A level for every net's x span, none two overlapping on one level.

    Two spans on one level keep `TRACK_END_SPACE` between them.  `fixed`
    nets keep their level.  Spans go in left to right, each on the lowest
    level free for it.
    """
    taken: dict[int, list[tuple[int, int]]] = {lv: [] for lv in range(levels)}
    result = dict(fixed or {})
    for net, level in result.items():
        if net in spans:
            taken[level].append(spans[net])
    for net in sorted(set(spans) - result.keys(), key=lambda n: spans[n]):
        lo, hi = spans[net]
        for level in range(levels):
            if all(
                lo - b >= TRACK_END_SPACE or a - hi >= TRACK_END_SPACE
                for a, b in taken[level]
            ):
                taken[level].append((lo, hi))
                result[net] = level
                break
        else:
            raise ValueError(f"no M2 level is free for {net} over x = {lo}..{hi}")
    return result


@dataclass(frozen=True)
class RomControlSpec:
    """The controller cell, on one or more abutting dense rows.

    Args:
        fingers: stripes of each of the three output drivers.
        n_fins: fins of every nFET.
        p_fins: fins of every pFET.
        band_height: ``(n_band, p_band)`` in nm: the address-latch row's.
        vt: threshold flavor of every device.
        edge: start each read on CLK's rising edge and end it from the
            replica, as described above, instead of reading while CLK is low.
        done_delay: odd number of inverters delaying ``DONE`` after the sample
            clock. In the 1:1 macro at 3 the open pulse,
            about 20 ps, flips no ``Q`` once a macro reaches 256x148; 9 does
            at typical, and 15 at every corner up to 1024x148.
        ready_delay: even number of inverter equivalents between the replica
            and the sample enable. Selective precharge still sees raw READY.
        hold_eval: release EVAL on the falling edge of DONE, after the
            far row returns its closing edge on SAMPLE_ACKB.
        sample_feedback: start the DONE delay from the inverted sample clock
            at the far row, supplied on ``SAMPLE_ACKB``.
        rows: abutting standard-cell rows in the `RowStack` (default 1;
            ``rows=2`` or ``3`` folds the controller vertically to shrink its
            width by ~2-3x while preserving the exact circuit and top-edge
            pin interface).
        selective_precharge: replace idle global precharge with on-demand
            single-way selective precharge driven on active-low ``PRECH_SELN``,
            leaving ``PRECHN`` strictly as ``AL_HOLD`` for the address latches.
        prech_delay: even number of inverters (``>= 2``) extending the
            selective-precharge tail after replica ``READY`` falls.
        chip_enable: add active-high synchronous ``CE`` input pin, latched on
            ``CLK`` rising (`edge=True`) or ``CLK`` falling (`edge=False`) via
            a static NOR latch so ``CE=0`` inhibits ``REQ`` while mid-phase
            ``CE`` toggles cannot false-trigger or abort a read.
        sample_fingers: stripes of the ``SAMPLE`` output driver; ``None`` uses
            ``max(fingers, 8)`` when ``mux >= 4`` else ``fingers``.
        precharge_fingers: stripes of the global ``PRECHN`` output driver
            (``selective_precharge=False``); ``None`` uses ``fingers``.
        stacked_done: draw the sequential controller's ``DONE`` timer as a
            stacked delay chain sized for `done_delay` inverters
            (`chipforge_asap7.devices.delay_cell`).
        stacked_shift: the same for the ``P2DONE`` timer and `shift_delay`.
    """

    fingers: int = 4
    n_fins: int = 4
    p_fins: int = 4
    band_height: tuple[int, int] = (243, 243)
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    edge: bool = False
    done_delay: int = 15
    rows: int = 1
    mux: int = 1
    ready_delay: int = field(default=0, kw_only=True)
    hold_eval: bool = field(default=False, kw_only=True)
    sample_feedback: bool = False
    selective_precharge: bool = False
    prech_delay: int = 4
    chip_enable: bool = False
    sample_fingers: int | None = None
    precharge_fingers: int | None = None
    sequential: bool = False
    shift_delay: int = 8
    stacked_done: bool = False
    stacked_shift: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "band_height", tuple(self.band_height))
        for name in ("stacked_done", "stacked_shift"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool, got {getattr(self, name)!r}")
        if self.stacked_shift and not self.sequential:
            raise ValueError("a stacked P2DONE timer needs a sequential controller")
        if self.stacked_done and not self.edge:
            raise ValueError("a stacked DONE timer needs an edge controller")
        if not isinstance(self.sequential, bool):
            raise TypeError(f"sequential must be a bool, got {self.sequential!r}")
        if self.sequential:
            if not self.edge or not self.chip_enable:
                raise ValueError(
                    "sequential controller requires edge=True and chip_enable=True"
                )
            if (
                isinstance(self.shift_delay, bool)
                or not isinstance(self.shift_delay, int)
                or self.shift_delay < 2
                or self.shift_delay % 2 != 0
            ):
                raise ValueError(
                    f"shift_delay must be an even integer >= 2, got {self.shift_delay!r}"
                )
        if not isinstance(self.chip_enable, bool):
            raise TypeError(f"chip_enable must be a bool, got {self.chip_enable!r}")
        if isinstance(self.mux, bool) or not isinstance(self.mux, int):
            raise TypeError(f"mux must be an integer, got {self.mux!r}")
        if self.mux not in VALID_MUX:
            raise ValueError(f"mux must be one of {VALID_MUX}, got {self.mux}")
        if self.sample_feedback and not self.edge:
            raise ValueError("sample feedback requires edge-triggered reads")
        if self.done_delay < 1 or self.done_delay % 2 == 0:
            raise ValueError(
                f"done_delay must be odd, for DONE to follow SAMPLE: {self.done_delay}"
            )
        if isinstance(self.prech_delay, bool) or not isinstance(self.prech_delay, int):
            raise TypeError(
                f"prech_delay must be an integer, got {self.prech_delay!r}"
            )
        if self.selective_precharge and (
            self.prech_delay < 2 or self.prech_delay % 2 != 0
        ):
            raise ValueError(
                f"prech_delay must be even and >= 2 when selective_precharge is "
                f"enabled, got {self.prech_delay}"
            )
        if isinstance(self.fingers, bool) or not isinstance(self.fingers, int):
            raise TypeError(f"fingers must be an integer, got {self.fingers!r}")
        if self.fingers < 1:
            raise ValueError(f"fingers must be >= 1, got {self.fingers}")
        if self.sample_fingers is not None:
            if isinstance(self.sample_fingers, bool) or not isinstance(
                self.sample_fingers, int
            ):
                raise TypeError(
                    f"sample_fingers must be an integer, got {self.sample_fingers!r}"
                )
            if self.sample_fingers < 1:
                raise ValueError(
                    f"sample_fingers must be >= 1, got {self.sample_fingers}"
                )
        if self.precharge_fingers is not None:
            if isinstance(self.precharge_fingers, bool) or not isinstance(
                self.precharge_fingers, int
            ):
                raise TypeError(
                    f"precharge_fingers must be an integer, got {self.precharge_fingers!r}"
                )
            if self.precharge_fingers < 1:
                raise ValueError(
                    f"precharge_fingers must be >= 1, got {self.precharge_fingers}"
                )
            if self.selective_precharge:
                raise ValueError(
                    "precharge_fingers requires global precharge (selective_precharge=False)"
                )
        if isinstance(self.rows, bool) or not isinstance(self.rows, int):
            raise TypeError(f"rows must be an integer, got {self.rows!r}")
        if self.rows < 1:
            raise ValueError(f"rows must be >= 1, got {self.rows}")
        if self.stacked or self.ready_delay:
            # A chain is drawn in one frame. The sequential controller's are
            # solved for its 270 nm rows; an address-decoded one takes its own.
            frame = DelayFrame() if self.sequential else self.delay_frame(0)
            for r in range(self.rows):
                if self.delay_frame(r) != frame:
                    raise ValueError(
                        f"stacked delay chains are drawn in {frame}, "
                        f"not row {r}'s {self.delay_frame(r)}"
                    )
        lv = self.levels
        if lv[self.num_levels - 1] > lv["p"] - LANDING_CLEAR:
            raise ValueError(
                f"bands of {self.band_height} nm leave {lv['p'] - lv['n']} nm between "
                f"the via rows; {self.num_levels} M2 levels need "
                f"{2 * LANDING_CLEAR + (self.num_levels - 1) * 36}"
            )
        self.row_net_levels  # noqa: B018 - fail early if any row's nets do not fit

    def delay_frame(self, row: int) -> DelayFrame:
        """Row `row`'s via rows, seam and gate-bar reach above its lower rail."""
        y0, y1 = self.stack.row_ys[row], self.stack.row_ys[row + 1]
        bands = self.row_bands(row)
        lower, upper = sorted(bands.values(), key=lambda b: b.y0)
        lv = self.row_levels(row)
        tracks = [lv[i] for i in range(self.num_levels)]
        return DelayFrame(
            lo_via=via_y(lower) - y0,
            seam=int(self.stack.seam_y(row)) - y0,
            hi_via=via_y(upper) - y0,
            height=y1 - y0,
            bar_lo=min(tracks) - CAP - y0,
            bar_hi=max(tracks) + CAP - y0,
        )

    @property
    def num_levels(self) -> int:
        """Number of M2 routing tracks per row (8 on >=270 nm bands, else 7)."""
        rb = self.row_bands(0)
        span = abs(via_y(rb["p"]) - via_y(rb["n"]))
        if self.sequential and span >= 2 * LANDING_CLEAR + 7 * 36:
            return 8
        return LEVELS

    @property
    def effective_sample_fingers(self) -> int:
        """Resolved finger count for the ``SAMPLE`` output driver."""
        if self.sample_fingers is not None:
            return self.sample_fingers
        return max(self.fingers, 8) if self.mux >= 4 else self.fingers

    @property
    def effective_precharge_fingers(self) -> int:
        """Resolved finger count for the global ``PRECHN`` output driver."""
        if self.precharge_fingers is not None:
            return self.precharge_fingers
        return self.fingers

    @property
    def mux_bits(self) -> int:
        return self.mux.bit_length() - 1

    @property
    def input_pins(self) -> tuple[str, ...]:
        if self.sequential:
            mux_ins = (
                (
                    *(f"YSEL_Q<{w}>" for w in range(self.mux)),
                    "YSEL_M<0>",
                )
                if self.mux > 1
                else ()
            )
            return (
                *CONTROL_INPUTS,
                "CE",
                "REWIND",
                *(("SAMPLE_ACKB",) if self.sample_feedback else ()),
                "FINE<7>",
                "FINE_M<0>",
                "CRB1",
                "CRB2",
                *mux_ins,
            )
        return (
            *CONTROL_INPUTS,
            *(("CE",) if self.chip_enable else ()),
            *(("SAMPLE_ACKB",) if self.sample_feedback else ()),
            *(f"AMUX<{i}>" for i in range(self.mux_bits)),
        )

    @property
    def top_output_pins(self) -> tuple[str, ...]:
        ysel = tuple(f"YSEL<{w}>" for w in range(self.mux)) if self.mux > 1 else ()
        prech_sel = ("PRECH_SELN",) if self.selective_precharge else ()
        if self.sequential:
            fphi = ("FPHI1", "FPHI2") if self.mux > 1 else ()
            return (
                "PRECHN",
                *prech_sel,
                "EVAL",
                "SAMPLE",
                "PTR_RSTN",
                "PHI1",
                "PHI2",
                *fphi,
                "CPHI1",
                "CPHI2",
                *ysel,
            )
        return (*prech_sel, "EVAL", "SAMPLE", *ysel)

    @property
    def _top_m3_outputs(self) -> tuple[str, ...]:
        """Output nets that rise on M3 to the top edge (includes PRECHN strap)."""
        if self.sequential:
            return self.top_output_pins
        return ("PRECHN", *self.top_output_pins)

    @property
    def top_pins(self) -> tuple[str, ...]:
        return (*self.input_pins, *self.top_output_pins)

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=((self.n_fins, self.p_fins),) * self.rows,
            vt=self.vt,
            band_height=self.band_height,
        )

    def row_bands(self, row: int) -> dict[str, RowBand]:
        """The n and p `RowBand`s of row `row`."""
        bands = [b for b in self.stack.bands() if b.row == row]
        return {b.flavor: b for b in bands}

    @property
    def bands(self) -> dict[str, RowBand]:
        """Row 0's n and p `RowBand`s (for model/bulk lookup and 1-row callers)."""
        return self.row_bands(0)

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    def row_levels(self, row: int) -> dict[Any, int]:
        """Y of the via rows (``"n"``, ``"p"``) and of M2 levels 0..num_levels-1 in `row`."""
        rb = self.row_bands(row)
        y_n, y_p = via_y(rb["n"]), via_y(rb["p"])
        lo = min(y_n, y_p)
        first = lo + LANDING_CLEAR
        return {"n": y_n, "p": y_p, **{i: first + 36 * i for i in range(self.num_levels)}}

    @property
    def levels(self) -> dict[Any, int]:
        """Y of row 0's via rows and M2 levels 0 up."""
        return self.row_levels(0)

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        row_tag = "" if self.rows == 1 else f"_r{self.rows}"
        mux_tag = "" if self.mux == 1 else f"_m{self.mux}"
        sp_tag = f"_sp{self.prech_delay}" if self.selective_precharge else ""
        ce_tag = "_ce" if self.chip_enable else ""
        seq_tag = f"_seq{self.shift_delay}" if self.sequential else ""
        if self.ready_delay:
            seq_tag += f"_rd{self.ready_delay}"
        if self.hold_eval:
            seq_tag += "_held"
        if self.stacked:
            seq_tag += f"_sd{'d' if self.stacked_done else ''}{'s' if self.stacked_shift else ''}"
        if self.select_buffers_before_done:
            seq_tag += "_ysel_early"
        elif self.select_buffers_before_phi1:
            seq_tag += "_ysel_first"
        sf = self.effective_sample_fingers
        sf_tag = "" if sf == self.fingers else f"_sf{sf}"
        pf = self.effective_precharge_fingers
        pf_tag = "" if pf == self.fingers else f"_pre{pf}"
        return (
            f"rom_control{f'_edge{self.done_delay}' if self.edge else ''}{mux_tag}"
            f"{'_ack' if self.sample_feedback else ''}{sp_tag}{ce_tag}{seq_tag}_f{self.fingers}{sf_tag}{pf_tag}"
            f"_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{vt_tag}{row_tag}"
        )

    # ── Columns & Multi-row Placement ─────────────────────────────────────────
    @property
    def gates(self) -> tuple[GateSpec, ...]:
        return controller_gates(
            self.fingers,
            self.edge,
            self.done_delay,
            self.mux,
            ready_delay=self.ready_delay,
            hold_eval=self.hold_eval,
            sample_feedback=self.sample_feedback,
            selective_precharge=self.selective_precharge,
            prech_delay=self.prech_delay,
            chip_enable=self.chip_enable,
            sample_fingers=self.effective_sample_fingers,
            precharge_fingers=self.precharge_fingers,
            sequential=self.sequential,
            shift_delay=self.shift_delay,
            stacked_done=self.stacked_done,
            stacked_shift=self.stacked_shift,
            delay_frame=(
                self.delay_frame(0) if self.stacked_done and not self.sequential else None
            ),
        )

    @property
    def stacked(self) -> bool:
        """Whether either timer is a stacked delay chain."""
        return self.stacked_done or self.stacked_shift

    @property
    def has_mixed_vt(self) -> bool:
        """True when selective-precharge ``PL*``/``PDLY_N`` stay RVT inside an LVT/SLVT controller."""
        return self.vt != "rvt" and any(
            (g.vt or self.vt) != self.vt for g in self.gates
        )

    @cached_property
    def _gate_vt_map(self) -> dict[str, str]:
        return {
            g.out.replace("<", "").replace(">", ""): (g.vt or self.vt)
            for g in self.gates
        }

    def device_vt(self, device: str, flavor: str = "n") -> str:
        """Threshold flavor of transistor `device` (``PL*``/``PDLY_N`` stay ``rvt``)."""
        _ = flavor
        safe_out = device[3:].rsplit("_", 1)[0]
        return self._gate_vt_map.get(safe_out, self.vt)

    @cached_property
    def _plan(
        self,
    ) -> tuple[
        dict[str, PlacedGate],
        dict[str, tuple[int, int, int]],
        int,
    ]:
        """``(placed_gates_by_out, risers_by_net, total_columns)``.

        Each entry in ``risers`` is ``(column, r_lo, r_hi)``: a vertical M3
        column joining every row in ``r_lo..r_hi`` where the net has a track,
        and reaching the top edge (``r_hi == rows - 1``) for every top pin.
        """
        input_pins = self.input_pins
        top_m3_outputs = self._top_m3_outputs
        rows = self.rows
        default_vt = self.vt
        winning: list[
            tuple[dict[str, PlacedGate], dict[str, tuple[int, int, int]], int]
        ] = []

        num_levels = self.num_levels
        prechn_left = not self.sequential

        def feasible(cand_slices: list[tuple[GateSpec, ...]]) -> bool:
            plan = _plan_slices(
                cand_slices, input_pins, top_m3_outputs, rows, default_vt=default_vt
            )
            if _plan_fits_m2(
                plan[0],
                plan[1],
                rows,
                num_levels=num_levels,
                prechn_left_edge=prechn_left,
            ):
                winning.append(plan)
                return True
            return False

        gates = self.gates
        slices = _partition_gates(gates, rows, feasible=feasible, default_vt=default_vt)
        if self.sequential and self.mux >= 2 and rows > 1:
            # The select-buffer pairs end the list, so they fill the last row.
            # Ahead of PHI1 they balance the common two-row mux-2 controller;
            # ahead of the DONE timer, the three-row mux-4 and mux-8 ones. A
            # different M2 cut can favor them last. Ties keep the earlier order.
            outs = [gate.out for gate in gates]
            select = outs.index("YSELB0")
            for start in (outs.index("P1_RAW"), self._done_timer_start):
                moved = gates[:start] + gates[select:] + gates[start:select]
                _partition_gates(
                    moved, rows, feasible=feasible, default_vt=default_vt,
                    width_limit=min((plan[2] for plan in winning), default=None),
                )
        if winning:
            return min(winning, key=lambda plan: plan[2])
        return _plan_slices(
            slices, input_pins, top_m3_outputs, rows, default_vt=default_vt
        )

    @cached_property
    def placed_gates(self) -> dict[str, PlacedGate]:
        return self._plan[0]

    @property
    def _done_timer_start(self) -> int:
        """Index in `gates` of the ``DONE`` timer's first gate: ``DL0`` for an
        inverter chain, ``DONE`` itself for one inverter or a stacked chain."""
        outs = [gate.out for gate in self.gates]
        return outs.index("DL0") if "DL0" in outs else outs.index("DONE")

    def _select_buffers_before(self, net: str) -> bool:
        select, other = self.placed_gates["YSELB0"], self.placed_gates[net]
        return (select.row, select.column) < (other.row, other.column)

    @property
    def select_buffers_before_phi1(self) -> bool:
        """Whether a muxed sequential controller uses alternative physical pin
        locations, with its select buffers ahead of ``PHI1``."""
        if not self.sequential or self.mux < 2:
            return False
        return self._select_buffers_before("P1_RAW")

    @property
    def select_buffers_before_done(self) -> bool:
        """Whether its select buffers also come ahead of the ``DONE`` timer."""
        if not self.sequential or self.mux < 2:
            return False
        return self._select_buffers_before(self.gates[self._done_timer_start].out)

    @cached_property
    def risers(self) -> dict[str, tuple[int, int, int]]:
        """Vertical M3 risers: ``net -> (column, r_lo, r_hi)``."""
        return self._plan[1]

    @cached_property
    def placement(self) -> tuple[dict[str, int], dict[str, int]]:
        """``(first column of each gate, pin column of each input pin)``."""
        placed, risers, _ = self._plan
        first = {name: pg.column for name, pg in placed.items()}
        pins = {pin: risers[pin][0] for pin in self.input_pins}
        return first, pins

    @property
    def columns(self) -> int:
        return self._plan[2]

    @property
    def width(self) -> int:
        return (self.columns + 1) * GATE_PITCH

    @staticmethod
    def column_x(column: int) -> int:
        return (column + 1) * GATE_PITCH

    def gate_column_x(self, gate: GateSpec, column: int) -> int:
        return self.column_x(self.placed_gates[gate.out].column + column)

    def stripe_x(self, gate: GateSpec, stripe: int) -> int:
        return self.gate_column_x(gate, stripe) + GATE_PITCH // 2

    def _gate_out_x(self, gate: GateSpec) -> int:
        pg = self.placed_gates[gate.out]
        return self.column_x(pg.column + pg.out_column)

    def out_x(self, gate: GateSpec) -> int:
        """X of `gate`'s output M3 column (top-edge riser X for top outputs)."""
        if gate.out in self._top_m3_outputs and gate.out in self.risers:
            return self.column_x(self.risers[gate.out][0])
        return self._gate_out_x(gate)

    def pin_x(self, pin: str) -> int:
        if pin in self.risers:
            return self.column_x(self.risers[pin][0])
        gate = next(g for g in self.gates if g.out == pin)
        return self.out_x(gate)

    def contacts(self, gate: GateSpec) -> list[tuple[str, list[int]]]:
        """``(net, stripe xs)`` of each run of same-net stripes: one gate
        contact, on the first, serves the run."""
        pg = self.placed_gates[gate.out]
        return [
            (net, [self.stripe_x(gate, i) for i in idx]) for net, idx in _gate_runs(pg)
        ]

    # ── Nets ──────────────────────────────────────────────────────────────────
    @cached_property
    def row_terminals(self) -> list[dict[str, dict[str, list[int]]]]:
        """Per-row track terminals: ``"v1"`` gate xs and ``"v2"`` column xs."""
        rows_nets: list[dict[str, dict[str, list[int]]]] = [
            {} for _ in range(self.rows)
        ]
        for pg in self.placed_gates.values():
            nets = rows_nets[pg.row]
            nets.setdefault(pg.gate.out, {"v1": [], "v2": []})["v2"].append(
                self._gate_out_x(pg.gate)
            )
            for net, run in self.contacts(pg.gate):
                nets.setdefault(net, {"v1": [], "v2": []})["v1"].append(run[0])
        for net, (col, r_lo, r_hi) in self.risers.items():
            xr = self.column_x(col)
            for r in range(r_lo, r_hi + 1):
                if net in rows_nets[r] and xr not in rows_nets[r][net]["v2"]:
                    rows_nets[r][net]["v2"].append(xr)
        return rows_nets

    @cached_property
    def terminals(self) -> dict[str, dict[str, list[int]]]:
        """Row 0's track terminals (single-row compatibility)."""
        return self.row_terminals[0]

    @cached_property
    def row_spans(self) -> list[dict[str, tuple[int, int]]]:
        """Each row's M2 track extents; omits single-point nets that need no M2."""
        out: list[dict[str, tuple[int, int]]] = []
        for r, nets in enumerate(self.row_terminals):
            spans: dict[str, tuple[int, int]] = {}
            for net, t in nets.items():
                xs = t["v1"] + t["v2"]
                if not xs:
                    continue
                if not self.sequential and net == "PRECHN" and r == 0:
                    spans[net] = (0, max(xs) + PAD)
                elif len(set(xs)) > 1:
                    spans[net] = (min(xs) - PAD, max(xs) + PAD)
            out.append(spans)
        return out

    @cached_property
    def spans(self) -> dict[str, tuple[int, int]]:
        """Row 0's M2 track extents (single-row compatibility)."""
        return self.row_spans[0]

    @cached_property
    def row_net_levels(self) -> list[dict[str, int]]:
        """M2 level of every routed net on each row; ``PRECHN`` keeps row 0's top
        when abutting the address-latch row."""
        nl = self.num_levels
        return [
            assign_levels(
                spans,
                nl,
                fixed={"PRECHN": nl - 1}
                if not self.sequential and r == 0 and "PRECHN" in spans
                else None,
            )
            for r, spans in enumerate(self.row_spans)
        ]

    @cached_property
    def net_levels(self) -> dict[str, int]:
        """Row 0's M2 levels (single-row compatibility)."""
        return self.row_net_levels[0]

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        top = self.height - M3_EDGE - 9
        lv0 = self.row_levels(0)
        pins: dict[str, tuple[str, tuple[float, float]]] = {
            pin: ("M3", (self.pin_x(pin), top)) for pin in self.input_pins
        }
        if not self.sequential:
            pins["PRECHN"] = ("M2", (PAD, lv0[self.row_net_levels[0]["PRECHN"]]))
        top_outs = set(self.top_output_pins)
        for gate in self.gates:
            if gate.out in top_outs:
                pins[gate.out] = ("M3", (self.out_x(gate), top))
        rails = {net: y for y, net in reversed(self.rails)}
        pins["VDD"] = ("M1", (self.width / 2, rails["VDD"]))
        pins["VSS"] = ("M1", (self.width / 2, rails["VSS"]))
        return pins

    @property
    def pins(self) -> tuple[str, ...]:
        return tuple(self.pin_positions)

    # ── Netlist ───────────────────────────────────────────────────────────────
    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """``(name, drain, gate, source, flavor, fins)``: stripe i of a band
        joins its columns i and i + 1; series nodes are ``<out>_<band><i>``."""
        out = []
        for gate in self.gates:
            safe_out = gate.out.replace("<", "").replace(">", "")
            for band, cols in gate.bands.items():
                fins = self.p_fins if band == "p" else self.n_fins
                supply = "VDD" if band == "p" else "VSS"

                def net(
                    i: int,
                    band: str = band,
                    cols: Any = cols,
                    supply: str = supply,
                    gate: Any = gate,
                    safe_out: str = safe_out,
                ) -> str:
                    c = cols[i]
                    if c == "S":
                        return supply
                    if c == "Y":
                        return gate.out
                    if c is not None:
                        return c  # a delay chain's internal output
                    return f"{safe_out}_{band}{i}"

                for i, g in enumerate(gate.stripes):
                    if "-" in (cols[i], cols[i + 1]):
                        continue  # a delay chain's diffusion break
                    out.append(
                        (
                            f"M{band.upper()}_{safe_out}_{i}",
                            net(i),
                            g,
                            net(i + 1),
                            band,
                            fins,
                        )
                    )
        return tuple(out)

    @property
    def series_nodes(self) -> frozenset[str]:
        return frozenset(
            f"{gate.out.replace('<', '').replace('>', '')}_{band}{i}"
            for gate in self.gates
            for band, cols in gate.bands.items()
            for i, c in enumerate(cols)
            if c is None
        )

    def _lines(self, unit_fins: bool) -> list[str]:
        lines = []
        for device, drain, gate, source, flavor, fins in self.devices:
            model = self.bands[flavor].spec
            dev_vt = self.device_vt(device, flavor)
            model_name = f"{'n' if flavor == 'n' else 'p'}mos_{dev_vt}"
            bulk = "VSS" if flavor == "n" else "VDD"
            if not unit_fins:
                lines.append(
                    f"{device} {drain} {gate} {source} {bulk} {model_name} "
                    f"nfin={fins} l={model.gate_length}n nf=1 m=1"
                )
                continue
            for fin in range(fins):
                d, s = (
                    f"{n}_f{fin}" if n in self.series_nodes else n
                    for n in (drain, source)
                )
                lines.append(
                    f"{device}_f{fin} {d} {gate} {s} {bulk} {model_name} "
                    f"L={model.gate_length}n W={FIN_WIDTH}n"
                )
        return lines

    def _subckt(self, title: str, comment: str, unit_fins: bool) -> str:
        return "\n".join(
            [
                comment,
                f".SUBCKT {title} {' '.join(self.pins)}",
                *self._lines(unit_fins),
                f".ENDS {title}",
                ".END",
                "",
            ]
        )

    def netlist(self, name: str | None = None) -> str:
        """A BSIM-CMG subcircuit sized by ``nfin``."""
        return self._subckt(
            name or self.cell_name, "* ASAP7 NOR ROM read controller", unit_fins=False
        )

    def lvs_reference(self, name: str | None = None) -> str:
        """The LVS reference: one MOS per FIN x GATE channel."""
        return self._subckt(
            name or self.cell_name,
            "* ASAP7 NOR ROM read controller LVS reference: one MOS per FIN x GATE channel",
            unit_fins=True,
        )


# ── Layout ────────────────────────────────────────────────────────────────────
def _draw_row_islands(
    cell: Any,
    spec: RomControlSpec,
    row: int,
    pgs: list[PlacedGate],
    drawn_rail_v0: set[tuple[int, int]],
) -> None:
    """Draw merged diffusion islands and supply contacts for one row."""
    bands = spec.row_bands(row)
    # Partition consecutive placed gates that share a column into island groups.
    groups: list[list[PlacedGate]] = []
    for pg in pgs:
        if groups and groups[-1][-1].end_column == pg.column:
            groups[-1].append(pg)
        else:
            groups.append([pg])

    for group in groups:
        for flavor in ("p", "n"):
            band = bands[flavor]
            cols_map: dict[int, str | None] = {}
            for pg in group:
                for i, c in enumerate(pg.bands[flavor]):
                    col = pg.column + i
                    if col in cols_map:
                        assert cols_map[col] == c == "S"
                    else:
                        cols_map[col] = c
            # A delay chain's "-" columns break the group into islands.
            runs: list[list[int]] = [[]]
            for c in sorted(cols_map):
                if cols_map[c] == "-":
                    if runs[-1]:
                        runs.append([])
                else:
                    runs[-1].append(c)
            for run in filter(None, runs):
                island(
                    cell,
                    band,
                    [spec.column_x(c) for c in run],
                    contacted=[spec.column_x(c) for c in run if cols_map[c] is not None],
                )
            for c, role in sorted(cols_map.items()):
                if role != "S":
                    continue
                x = spec.column_x(c)
                key = (x, band.rail_y)
                if key in drawn_rail_v0:
                    # Another band on the opposite side of this shared rail
                    # already placed the rail V0; extend LISD only.
                    lo, hi = band.active_span
                    far = hi if band.rail_below else lo
                    box(
                        cell,
                        "LISD",
                        x - 12,
                        min(far, band.rail_y),
                        x + 12,
                        max(far, band.rail_y),
                    )
                else:
                    supply_contact(cell, band, x)
                    drawn_rail_v0.add(key)


def _draw_gate_wiring(
    cell: Any,
    spec: RomControlSpec,
    pg: PlacedGate,
    reused_riser: set[str],
) -> None:
    """Draw `pg`'s drain contacts, via-row M2 joins, local M3, and gate contacts."""
    bands = spec.row_bands(pg.row)
    lv = spec.row_levels(pg.row)
    net_lv = spec.row_net_levels[pg.row]
    seam = spec.stack.seam_y(pg.row)
    x_out = spec._gate_out_x(pg.gate)
    for name, cols in pg.bands.items():
        band = bands[name]
        ys = []
        for i, c in enumerate(cols):
            if c == "Y":
                x = spec.column_x(pg.column + i)
                sd_contact(cell, band, x)
                ys.append(x)
        cover = sorted({*ys, x_out})
        y = lv[name]
        if cover == [x_out]:
            stack_to_m3(cell, x_out, y)
        else:
            m2_track(cell, y, cover[0] - PAD, cover[-1] + PAD, vias=ys)
            square(cell, "V2", x_out, y)

    # Local output M3 unless a vertical riser on this exact column will draw
    # the combined M3 spanning this row and others.
    if pg.gate.out not in reused_riser:
        lo_y = min(lv["n"], lv["p"]) - PAD
        hi_y = (
            spec.height - M3_EDGE
            if pg.gate.out in spec._top_m3_outputs and pg.gate.out not in spec.risers
            else max(lv["n"], lv["p"]) + PAD
        )
        vias = [lv[net_lv[pg.gate.out]]] if pg.gate.out in net_lv else []
        m3_column(cell, x_out, lo_y, hi_y, vias=vias)

    for net, run in spec.contacts(pg.gate):
        gate_contact(cell, seam, run, run[0], _reach(lv[net_lv[net]], seam))
    if pg.gate.kind == "dly":
        _draw_chain(cell, spec, pg)


def _draw_chain(cell: Any, spec: RomControlSpec, pg: PlacedGate) -> None:
    """A delay chain's own LIG, V0 and M1, mirrored with the gate."""
    chain = pg.gate.chain
    x0 = spec.column_x(pg.column)
    y0 = spec.stack.row_ys[pg.row]
    span = GATE_PITCH * (chain.columns - 1)
    for _net, layer, a, b, c, d in chain.shapes:
        if pg.flip_x:
            a, c = span - c, span - a
        box(cell, layer, x0 + a, y0 + b, x0 + c, y0 + d)


def _draw_mixed_vt(cell: Any, spec: RomControlSpec) -> None:
    """Draw ``spec.vt`` implant boxes on non-RVT gates only, keeping ``PL*``/``PDLY_N`` RVT."""
    vt_layer = VT_LAYERS[spec.vt]
    assert vt_layer is not None
    for r in range(spec.rows):
        y0, y1 = spec.stack.row_ys[r], spec.stack.row_ys[r + 1]
        row_pgs = sorted(
            (pg for pg in spec.placed_gates.values() if pg.row == r),
            key=lambda pg: pg.column,
        )
        i = 0
        n_pgs = len(row_pgs)
        while i < n_pgs:
            if (row_pgs[i].gate.vt or spec.vt) == "rvt":
                i += 1
                continue
            j = i
            while j + 1 < n_pgs and (row_pgs[j + 1].gate.vt or spec.vt) != "rvt":
                j += 1
            x_lo = 0 if i == 0 else spec.column_x(row_pgs[i].column - 1)
            x_hi = (
                spec.width
                if j == n_pgs - 1
                else spec.column_x(row_pgs[j].end_column + 1)
            )
            box(cell, vt_layer, x_lo, y0, x_hi, y1)
            i = j + 1


def build_rom_control_row(
    spec: RomControlSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or RomControlSpec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    if spec.has_mixed_vt:
        draw_frame(cell, spec.stack, spec.width, "rvt")
        _draw_mixed_vt(cell, spec)
    else:
        draw_frame(cell, spec.stack, spec.width, spec.vt)
    draw_rails(cell, spec.stack, spec.width)
    assert spec.column_x(1) - ISLAND_OVERHANG >= SELECT_X_ENC

    # Identify risers that reuse their driving gate's own output column so we
    # emit one unified M3 column instead of overlapping segments.
    reused_riser: set[str] = set()
    for net, (col, _, _) in spec.risers.items():
        if net in spec.placed_gates:
            pg = spec.placed_gates[net]
            if col == pg.column + pg.out_column:
                reused_riser.add(net)

    drawn_rail_v0: set[tuple[int, int]] = set()
    for r in range(spec.rows):
        row_pgs = sorted(
            (pg for pg in spec.placed_gates.values() if pg.row == r),
            key=lambda pg: pg.column,
        )
        _draw_row_islands(cell, spec, r, row_pgs, drawn_rail_v0)
        for pg in row_pgs:
            _draw_gate_wiring(cell, spec, pg, reused_riser)

        lv = spec.row_levels(r)
        net_lv = spec.row_net_levels[r]
        terms = spec.row_terminals[r]
        for net, (lo, hi) in spec.row_spans[r].items():
            m2_track(cell, lv[net_lv[net]], lo, hi, vias=terms[net]["v1"])

    # Draw vertical M3 risers (input pins, cross-row nets, and top-edge outputs).
    for net, (col, r_lo, r_hi) in spec.risers.items():
        x = spec.column_x(col)
        vias: list[int] = []
        y_lo: int | None = None
        y_hi: int | None = None
        for r in range(r_lo, r_hi + 1):
            lv = spec.row_levels(r)
            net_lv = spec.row_net_levels[r]
            if net in net_lv:
                yv = lv[net_lv[net]]
                vias.append(yv)
                y_lo = yv - PAD if y_lo is None else min(y_lo, yv - PAD)
                y_hi = yv + PAD if y_hi is None else max(y_hi, yv + PAD)
        if net in reused_riser:
            pg = spec.placed_gates[net]
            lv_g = spec.row_levels(pg.row)
            g_lo = min(lv_g["n"], lv_g["p"]) - PAD
            g_hi = max(lv_g["n"], lv_g["p"]) + PAD
            y_lo = g_lo if y_lo is None else min(y_lo, g_lo)
            y_hi = g_hi if y_hi is None else max(y_hi, g_hi)
        if (
            spec.chip_enable
            and net in ("CLK", "RESETN", "CE", "REWIND")
            and net not in spec.placed_gates
        ):
            lv_lo = spec.row_levels(r_lo)
            r_min_y = min(lv_lo["n"], lv_lo["p"]) - PAD
            y_lo = r_min_y if y_lo is None else min(y_lo, r_min_y)
        if net in spec.top_pins or net in spec._top_m3_outputs:
            y_hi = spec.height - M3_EDGE
        assert y_lo is not None and y_hi is not None
        m3_column(cell, x, y_lo, y_hi, vias=vias)

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            if pin not in ("VDD", "VSS"):
                label(cell, pin, metal, origin)
        for y_rail, net in spec.rails:
            label(cell, net, "M1", (spec.width / 2, y_rail))
    box(cell, "BOUNDARY", 0, 0, spec.width, spec.height)
    return cell


def main(argv: list[str] | None = None) -> None:
    """Write a controller row GDS: ``asap7-rom-control --fingers 4``."""
    args = parse_spec(
        RomControlSpec, argv, description="Generate the ASAP7 NOR ROM read controller."
    )
    spec = args.spec
    cell, out = write_gds(lambda lib: build_rom_control_row(spec, lib=lib), args.out)
    print(f"✓ {cell.name}: {spec.width} x {spec.height} nm -> {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
