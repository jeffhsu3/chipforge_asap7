"""The NOR ROM's address latches: dense abutting row(s) of static D latches on PRECHN.

A latch is transparent while ``PRECHN`` is low, which is the precharge, and
holds while it is high, through the evaluation: the address the decoder
sees cannot move under a firing wordline.  Each is a transmission gate in,
two inverters, and a transmission gate back from the output::

    D -[TG in: n CK, p CKB]- X -INV- Y -INV- Q
                             └──[TG back: n CKB, p CK]── Q

with ``CKB = PRECHN`` and ``CK`` its complement, made once at the row's
start.  On one dense row (`chipforge_asap7.devices.rowcell`), seven columns
per latch::

    p band   Y -X- VDD -Y- Q -CK- X -CKB- D
    n band               D -CK- X -CKB- Q -Y- VSS -X- Y
    column   0     1     2      3       4     5      6

The two transmission gates share ``X``, so ``D`` and ``Q`` each sit on
different columns in the two bands.  ``Q`` crosses on M2 between the M3
columns at 2 and 4; ``D`` reaches its pin column on column 5 (whose only
lower-layer feature is the n-band VSS rail contact, leaving M3 free) on two
more tracks.  ``X`` is column 3's M3, and ``Y`` joins columns 0 and 6 on one
track; adjacent latches alternate their ``X`` and ``Y`` M2 levels so full-width
``Y`` tracks keep 47 nm end-to-end clearance.  ``CK`` and ``PRECHN`` run the
whole row on their own tracks, seven M2 levels in all between the via rows,
which is what sets the default 486 nm row of 4-fin bands.

With ``rows=2``, the latches fold across two abutting alternating rows sharing
their VDD rail, nearly halving the cell width while preserving the exact
transistor netlist (one shared ``CK`` inverter on row 0 drives both rows).
Row 1 is shifted right by one column so row 0's ``Q`` columns (at ``c[2]``)
rise straight through row 1's M3-free ``c[1]`` columns to the cell's top edge,
while row 1's mirrored latches send ``Q`` up to the top edge on ``c[4]``.

A long row's one 4-fin ``CK`` inverter is too little for it (a fanout of two
per latch), and ``PRECHN`` then carries every latch's p gates.  With
``clock_fingers=(f1, f2)`` the row buffers its clock itself: the pin drives
only ``CK = NOT(pin)``, of `f1` fingers, and ``CKP = NOT(CK)``, of `f2`,
drives the p gates in the pin's place, the two inverters on one island at
the row's lead::

    column   pin  S CK S CK ... S  CKP S CKP ...  gap
    gates          pin (f1)        CK (f2)

and ``lead_slot`` stands that lead after so many latches, so the two clock
tracks run from the row's middle and are a quarter of the RC to their ends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from .cli import parse_spec, write_gds
from .finfet import SELECT_X_ENC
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
    stack_to_m3,
    supply_contact,
    via_y,
)

__all__ = ["LATCH_COLUMNS", "RomAddressLatchRowSpec", "build_rom_address_latch_row"]

#: Columns per latch: five p, five n (offset by two); D's M3 pin shares c[5].
LATCH_COLUMNS = 7
#: Columns before the first latch on row 0: PRECHN's M3, CK's inverter, and a gap.
LEAD_COLUMNS = 4
#: A standing landing's end faces an M2 track's side across 25 nm (M2.S.2),
#: 51 nm centre to centre from its via.
LANDING_CLEAR = 51
M3_EDGE = 17
_LEVEL_NAMES = ("D", "CK", "Q", "X", "DP", "Y", "CKB")


@dataclass(frozen=True)
class RomAddressLatchRowSpec:
    """One or two abutting rows of address latches and the inverter that makes ``CK``.

    Args:
        latches: latches in the cell, one per address bit.
        n_fins: fins of every nFET.
        p_fins: fins of every pFET.
        band_height: ``(n_band, p_band)`` in nm.
        vt: threshold flavor of every device.
        rows: abutting rows in the `RowStack` (1 or 2; default 1).
        clock_fingers: ``(f1, f2)``, the fingers of the row's own clock
            buffer: ``CK = NOT(pin)`` and ``CKP = NOT(CK)``, which drives
            the p gates in the pin's place.  `f1` is even, so the two share
            a supply column.  None (default) for the one inverter, the p
            gates on the pin.
        lead_slot: latches before the clock lead on row 0 (default 0: the
            lead starts the row).
        offset: empty columns before row 0's first (default 0).  A row
            turned over onto a like row across a channel takes one, and no
            ``D`` or ``Q`` of the two then shares a column.
    """

    latches: int = 1
    n_fins: int = 4
    p_fins: int = 4
    band_height: tuple[int, int] = (243, 243)
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    rows: int = 1
    clock_fingers: tuple[int, int] | None = None
    lead_slot: int = 0
    offset: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "band_height", tuple(self.band_height))
        if self.clock_fingers is not None:
            object.__setattr__(self, "clock_fingers", tuple(self.clock_fingers))
        if isinstance(self.latches, bool) or not isinstance(self.latches, int):
            raise TypeError(f"latches must be an integer, got {self.latches!r}")
        if self.latches < 1:
            raise ValueError(f"latches must be >= 1, got {self.latches}")
        if isinstance(self.rows, bool) or not isinstance(self.rows, int):
            raise TypeError(f"rows must be an integer, got {self.rows!r}")
        if self.rows not in (1, 2):
            raise ValueError(
                f"RomAddressLatchRowSpec supports rows=1 or rows=2, got {self.rows}"
            )
        if self.rows > self.latches:
            raise ValueError(
                f"cannot fold {self.latches} latches across {self.rows} rows"
            )
        if self.clock_fingers is not None:
            f1, f2 = self.clock_fingers
            if f1 < 2 or f1 % 2 or f2 < 1:
                raise ValueError(
                    f"clock_fingers must be (even >= 2, >= 1), got {self.clock_fingers}"
                )
        if isinstance(self.lead_slot, bool) or not isinstance(self.lead_slot, int):
            raise TypeError(f"lead_slot must be an integer, got {self.lead_slot!r}")
        if not 0 <= self.lead_slot <= self.latches:
            raise ValueError(
                f"lead_slot must be within the row's {self.latches} latches, got {self.lead_slot}"
            )
        if isinstance(self.offset, bool) or not isinstance(self.offset, int):
            raise TypeError(f"offset must be an integer, got {self.offset!r}")
        if self.offset < 0:
            raise ValueError(f"offset must be >= 0, got {self.offset}")
        if self.rows != 1 and (self.clock_fingers is not None or self.lead_slot or self.offset):
            raise ValueError("a folded row keeps its one clock inverter at its start")
        lv = self.levels
        # The gate bars on the top level clear the p pads by 18 nm (M1.S.6).
        if lv["CKB"] > lv["p"] - LANDING_CLEAR:
            raise ValueError(
                f"bands of {self.band_height} nm leave {lv['p'] - lv['n']} nm between "
                f"the via rows; the seven M2 levels need "
                f"{2 * LANDING_CLEAR + 6 * 36}"
            )

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=((self.n_fins, self.p_fins),) * self.rows,
            vt=self.vt,
            band_height=self.band_height,
        )

    def row_bands(self, row: int) -> dict[str, RowBand]:
        bands = [b for b in self.stack.bands() if b.row == row]
        return {b.flavor: b for b in bands}

    @property
    def bands(self) -> dict[str, RowBand]:
        return self.row_bands(0)

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        row_tag = "" if self.rows == 1 else f"_r{self.rows}"
        if self.clock_fingers is not None:
            row_tag += f"_c{self.clock_fingers[0]}x{self.clock_fingers[1]}"
        if self.lead_slot:
            row_tag += f"_l{self.lead_slot}"
        if self.offset:
            row_tag += f"_o{self.offset}"
        return (
            f"rom_alatch_x{self.latches}_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{vt_tag}{row_tag}"
        )

    def row_levels(self, row: int) -> dict[str, int]:
        """Y of each M2 track and the two via rows in `row`.

        Row 1 is flipped (p below n), so its seven levels run in mirrored order
        from bottom (``CKB``) to top (``D``), letting ``Q`` rise straight up to
        the top edge on ``c[4]``.
        """
        rb = self.row_bands(row)
        y_n, y_p = via_y(rb["n"]), via_y(rb["p"])
        lo = min(y_n, y_p)
        first = lo + LANDING_CLEAR
        names = _LEVEL_NAMES[::-1] if row % 2 else _LEVEL_NAMES
        return {"n": y_n, **{k: first + 36 * i for i, k in enumerate(names)}, "p": y_p}

    @property
    def levels(self) -> dict[str, int]:
        """Y of row 0's M2 tracks and via rows."""
        return self.row_levels(0)

    # ── Columns ───────────────────────────────────────────────────────────────
    @property
    def latches_per_row(self) -> int:
        return -(-self.latches // self.rows)

    def latch_slot(self, latch: int) -> tuple[int, int]:
        """``(row, slot_in_row)`` of `latch`."""
        return divmod(latch, self.latches_per_row)

    @property
    def lead_columns(self) -> int:
        """Columns of row 0's clock lead: the pin's M3, the island (a column
        more than its gates) and a gap."""
        if self.clock_fingers is None:
            return LEAD_COLUMNS
        return sum(self.clock_fingers) + 3

    @property
    def _start(self) -> int:
        """Columns before row 0's first: `offset`, and one where latches
        start the row, as every island keeps a column from the cell's edge."""
        return self.offset + (1 if self.lead_slot else 0)

    @property
    def lead_column(self) -> int:
        """The index of the lead's first column, the clock pin's."""
        return self._start + LATCH_COLUMNS * self.lead_slot

    @property
    def columns(self) -> int:
        row0_cols = self._start + self.lead_columns + LATCH_COLUMNS * self.latches_per_row
        if self.rows == 1:
            return row0_cols
        row1_count = self.latches - self.latches_per_row
        row1_cols = (LEAD_COLUMNS + 1) + LATCH_COLUMNS * row1_count
        return max(row0_cols, row1_cols)

    @property
    def width(self) -> int:
        return (self.columns + 1) * GATE_PITCH

    @property
    def column_x(self) -> list[int]:
        return [(i + 1) * GATE_PITCH for i in range(self.columns)]

    def latch_x(self, latch: int, column: int) -> int:
        row, slot = self.latch_slot(latch)
        if row % 2:
            lead = LEAD_COLUMNS + 1
        else:
            lead = self._start + (self.lead_columns if slot >= self.lead_slot else 0)
        return self.column_x[lead + LATCH_COLUMNS * slot + column]

    def gate_x(self, latch: int, gate: int) -> int:
        return self.latch_x(latch, gate) + GATE_PITCH // 2

    @property
    def prechn_x(self) -> int:
        return self.column_x[self.lead_column]

    @property
    def clock_level(self) -> str:
        """The M2 level the clock pin's column lands on: the p gates' track,
        or with `clock_fingers` the first inverter's gates', which no latch
        track comes near."""
        return "CKB" if self.clock_fingers is None else "Q"

    def q_x(self, latch: int) -> int:
        row, _ = self.latch_slot(latch)
        return self.latch_x(latch, 4 if row % 2 else 2)

    def d_x(self, latch: int) -> int:
        return self.latch_x(latch, 5)

    def d_pin(self, latch: int) -> tuple[int, int]:
        """``(x, y)`` of `latch`'s ``D`` M3 pin, in cell coordinates."""
        row, _ = self.latch_slot(latch)
        return self.d_x(latch), self.row_levels(row)["X"]

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        pins: dict[str, tuple[str, tuple[float, float]]] = {}
        for k in range(self.latches):
            pins[f"D<{k}>"] = ("M3", self.d_pin(k))
            pins[f"Q<{k}>"] = ("M3", (self.q_x(k), self.height - M3_EDGE - 9))
        if self.clock_fingers is None:
            pins["PRECHN"] = ("M3", (self.prechn_x, self.levels["X"]))
        else:  # the column starts at its track and runs to the top edge
            pins["PRECHN"] = ("M3", (self.prechn_x, self.height - M3_EDGE - 9))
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
        """``(name, drain, gate, source, flavor, fins)`` for every transistor."""
        n, p = self.n_fins, self.p_fins
        f1, f2 = self.clock_fingers or (1, 0)
        ckp = "PRECHN" if self.clock_fingers is None else "CKP"
        devices = [
            ("MPC", "CK", "PRECHN", "VDD", "p", p * f1),
            ("MNC", "CK", "PRECHN", "VSS", "n", n * f1),
        ]
        if f2:
            devices += [
                ("MPB", "CKP", "CK", "VDD", "p", p * f2),
                ("MNB", "CKP", "CK", "VSS", "n", n * f2),
            ]
        for k in range(self.latches):
            d, q, x, y = f"D<{k}>", f"Q<{k}>", f"X{k}", f"Y{k}"
            devices += [
                (f"MPI{k}", y, x, "VDD", "p", p),
                (f"MPO{k}", q, y, "VDD", "p", p),
                (f"MPF{k}", q, "CK", x, "p", p),
                (f"MPT{k}", x, ckp, d, "p", p),
                (f"MNT{k}", d, "CK", x, "n", n),
                (f"MNF{k}", x, ckp, q, "n", n),
                (f"MNO{k}", q, y, "VSS", "n", n),
                (f"MNI{k}", y, x, "VSS", "n", n),
            ]
        return tuple(devices)

    def _lines(self, unit_fins: bool) -> list[str]:
        lines = []
        for device, drain, gate, source, flavor, fins in self.devices:
            model = self.bands[flavor].spec
            bulk = "VSS" if flavor == "n" else "VDD"
            if not unit_fins:
                lines.append(
                    f"{device} {drain} {gate} {source} {bulk} {model.model} "
                    f"nfin={fins} l={model.gate_length}n nf=1 m=1"
                )
                continue
            for fin in range(fins):
                lines.append(
                    f"{device}_f{fin} {drain} {gate} {source} {bulk} {model.model} "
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
            name or self.cell_name, "* ASAP7 NOR ROM address latches", unit_fins=False
        )

    def lvs_reference(self, name: str | None = None) -> str:
        """The LVS reference: one MOS per FIN x GATE channel."""
        return self._subckt(
            name or self.cell_name,
            "* ASAP7 NOR ROM address latches LVS reference: one MOS per FIN x GATE channel",
            unit_fins=True,
        )


# ── Layout ────────────────────────────────────────────────────────────────────
def build_rom_address_latch_row(
    spec: RomAddressLatchRowSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or RomAddressLatchRowSpec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    width, height = spec.width, spec.height
    top = height - M3_EDGE

    draw_frame(cell, spec.stack, width, spec.vt)
    draw_rails(cell, spec.stack, width)
    cx = spec.column_x
    assert cx[1] - ISLAND_OVERHANG >= SELECT_X_ENC  # the first island's column, at the least

    def pad(band: RowBand, x: int) -> None:
        """A drain's M1 pad and a standing via stack to M3."""
        y = sd_contact(cell, band, x)
        stack_to_m3(cell, x, y)

    def reach(level: int, seam: int) -> int:
        return level - CAP if level < seam else level + CAP

    # The lead on row 0, from its pin's column: an island whose columns
    # alternate supply and drain.  CK = NOT(pin) alone (supply at the lead's
    # column 1, CK at 2), or with `clock_fingers` CK's f1 fingers and then
    # CKP = NOT(CK)'s f2, across the supply column they share.
    rb0 = spec.row_bands(0)
    lv0 = spec.row_levels(0)
    seam0 = spec.stack.seam_y(0)
    lead = spec.lead_column
    buffered = spec.clock_fingers is not None
    f1, f2 = spec.clock_fingers or (1, 0)
    isle = cx[lead + 1 : lead + 2 + f1 + f2]
    island(cell, rb0["p"], isle)
    island(cell, rb0["n"], isle)
    drawn_rail_v0: set[tuple[int, int]] = set()
    ck_drains: list[int] = []
    ckp_drains: list[int] = []
    for i, x in enumerate(isle):
        if i % 2 == 0:
            supply_contact(cell, rb0["p"], x)
            supply_contact(cell, rb0["n"], x)
            drawn_rail_v0.add((x, rb0["p"].rail_y))
            drawn_rail_v0.add((x, rb0["n"].rail_y))
        else:
            pad(rb0["p"], x)
            pad(rb0["n"], x)
            (ck_drains if i < f1 + 1 else ckp_drains).append(x)
    lead_gates = [x + GATE_PITCH // 2 for x in isle[:-1]]

    ck_gates_by_row: list[list[int]] = [[] for _ in range(spec.rows)]
    ckb_gates_by_row: list[list[int]] = [[] for _ in range(spec.rows)]
    if buffered:
        # One strip over each inverter's gates, contacted every second gate.
        for gates, level, track in (
            (lead_gates[:f1], "Q", None),
            (lead_gates[f1:], "CK", ck_gates_by_row[0]),
        ):
            taps = gates[::2]
            gate_contact(cell, seam0, gates, taps[0], reach(lv0[level], seam0))
            for x in taps[1:]:
                gate_contact(cell, seam0, [x], x, reach(lv0[level], seam0))
            if track is None:  # the pin's own track, from its column to the last tap
                m2_track(cell, lv0[level], cx[lead] - PAD, taps[-1] + PAD, vias=taps)
            else:
                track.extend(taps)
        for x in ckp_drains:
            m3_column(cell, x, lv0["n"] - PAD, lv0["p"] + PAD, vias=[lv0["CKB"]])
    else:
        g_inv = lead_gates[0]
        gate_contact(cell, seam0, [g_inv], g_inv, reach(lv0["CKB"], seam0))
        ckb_gates_by_row[0].append(g_inv)

    def tie_supply(band: RowBand, x: int) -> None:
        key = (x, band.rail_y)
        if key in drawn_rail_v0:
            lo, hi = band.active_span
            far = hi if band.rail_below else lo
            box(cell, "LISD", x - 12, min(far, band.rail_y), x + 12, max(far, band.rail_y))
        else:
            supply_contact(cell, band, x)
            drawn_rail_v0.add(key)

    for k in range(spec.latches):
        row, slot = spec.latch_slot(k)
        rb = spec.row_bands(row)
        n, p = rb["n"], rb["p"]
        lv = spec.row_levels(row)
        y_n, y_p = lv["n"], lv["p"]
        seam = spec.stack.seam_y(row)
        # Alternate X and Y M2 levels across adjacent slots in a row so full-width
        # Y tracks keep 47 nm end-to-end spacing (M2.S.4).
        y_x = lv["Y"] if slot % 2 else lv["X"]
        y_y = lv["X"] if slot % 2 else lv["Y"]
        y_d, y_dp, y_q = lv["D"], lv["DP"], lv["Q"]

        c = [spec.latch_x(k, i) for i in range(LATCH_COLUMNS)]
        g = [spec.gate_x(k, i) for i in range(6)]
        ck_gates_by_row[row].append(g[2])
        ckb_gates_by_row[row].append(g[3])
        island(cell, p, c[0:5], contacted=[c[0], c[1], c[2], c[3], c[4]])
        island(cell, n, c[2:7], contacted=[c[2], c[3], c[4], c[5], c[6]])
        tie_supply(p, c[1])
        tie_supply(n, c[5])
        for x in (c[0], c[2], c[3], c[4]):
            pad(p, x)
        for x in (c[2], c[3], c[4], c[6]):
            pad(n, x)

        # X: column 3 spanning both via rows, and the two inverter gates on one track.
        m3_column(cell, c[3], min(y_n, y_p) - PAD, max(y_n, y_p) + PAD, vias=[y_x])
        for x in (g[0], g[5]):
            gate_contact(cell, seam, [x], x, reach(y_x, seam))
        m2_track(cell, y_x, g[0] - PAD, g[5] + PAD, vias=[g[0], g[5]])

        # Y: columns 0 (p) and 6 (n), and the output inverter's gates, on one track.
        m3_column(
            cell,
            c[0],
            min(y_y - CAP, y_p - PAD),
            max(y_y + CAP, y_p + PAD),
            vias=[y_y],
        )
        m3_column(
            cell,
            c[6],
            min(y_y - CAP, y_n - PAD),
            max(y_y + CAP, y_n + PAD),
            vias=[y_y],
        )
        for x in (g[1], g[4]):
            gate_contact(cell, seam, [x], x, reach(y_y, seam))
        m2_track(cell, y_y, c[0] - PAD, c[6] + PAD, vias=[g[1], g[4]])

        # Q and D on columns 2 and 4; in unflipped row 0, Q rises to `top` on c[2];
        # in flipped row 1, Q rises to `top` on c[4].
        if row % 2 == 0:
            # Row 0 (n below p): c[2] = D(lower) / Q(upper->top); c[4] = Q(lower) / DP(upper).
            m3_column(cell, c[2], y_q - CAP, top, vias=[y_q])
            m3_column(cell, c[4], y_n - PAD, y_q + CAP, vias=[y_q])
            m3_column(cell, c[2], y_n - PAD, y_d + CAP, vias=[y_d])
            m3_column(cell, c[4], y_dp - CAP, y_p + PAD, vias=[y_dp])
        else:
            # Row 1 (p below n, mirrored levels): c[2] = Q(lower) / D(upper);
            # c[4] = DP(lower) / Q(upper->top).
            m3_column(cell, c[2], y_p - PAD, y_q + CAP, vias=[y_q])
            m3_column(cell, c[4], y_q - CAP, top, vias=[y_q])
            m3_column(cell, c[2], y_d - CAP, y_n + PAD, vias=[y_d])
            m3_column(cell, c[4], y_p - PAD, y_dp + CAP, vias=[y_dp])
        m2_track(cell, y_q, c[2] - PAD, c[4] + PAD)

        # D: n drain on c[2] and p drain on c[4] join on c[5]'s M3 pin column.
        m2_track(cell, y_d, c[2] - PAD, c[5] + PAD)
        m2_track(cell, y_dp, c[4] - PAD, c[5] + PAD)
        m3_column(
            cell,
            c[5],
            min(y_d, y_dp) - CAP,
            max(y_d, y_dp) + CAP,
            vias=[y_d, y_dp],
        )

        # The clocks.
        gate_contact(cell, seam, [g[2]], g[2], reach(lv["CK"], seam))
        gate_contact(cell, seam, [g[3]], g[3], reach(lv["CKB"], seam))

    # The clock tracks: each from the lead's columns on it to its farthest gates.
    ck_vias: list[int] = []
    ckb_vias: list[int] = []
    ckb_columns = ckp_drains if buffered else [cx[lead]]
    for r in range(spec.rows):
        lv = spec.row_levels(r)
        if ck_gates_by_row[r]:
            ends = [*ck_gates_by_row[r], *ck_drains]
            m2_track(
                cell,
                lv["CK"],
                min(ends) - PAD,
                max(ends) + PAD,
                vias=ck_gates_by_row[r],
            )
            ck_vias.append(lv["CK"])
        if ckb_gates_by_row[r]:
            ends = [*ckb_gates_by_row[r], *ckb_columns]
            m2_track(
                cell,
                lv["CKB"],
                min(ends) - PAD,
                max(ends) + PAD,
                vias=ckb_gates_by_row[r],
            )
            ckb_vias.append(lv["CKB"])

    # CK M3 columns from row 0's inverter up through all rows' CK tracks.
    for x in ck_drains:
        m3_column(
            cell,
            x,
            lv0["n"] - PAD,
            max(lv0["p"] + PAD, max(ck_vias) + CAP),
            vias=ck_vias,
        )
    if buffered:
        # The pin's M3 column from its own track to the row's top edge.
        m3_column(cell, cx[lead], lv0["Q"] - CAP, top, vias=[lv0["Q"]])
    else:
        # PRECHN M3 column from y=0 up through all rows' CKB tracks.
        m3_column(cell, cx[lead], 0, max(ckb_vias) + CAP, vias=ckb_vias)

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            if pin not in ("VDD", "VSS"):
                label(cell, pin, metal, origin)
        for y_rail, net in spec.rails:
            label(cell, net, "M1", (width / 2, y_rail))
    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def main(argv: list[str] | None = None) -> None:
    """Write an address-latch row GDS: ``asap7-rom-latch --latches 6``."""
    args = parse_spec(
        RomAddressLatchRowSpec,
        argv,
        description="Generate a row of ASAP7 NOR ROM address latches.",
    )
    spec = args.spec
    cell, out = write_gds(
        lambda lib: build_rom_address_latch_row(spec, lib=lib), args.out
    )
    print(f"✓ {cell.name}: {spec.width} x {spec.height} nm -> {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
