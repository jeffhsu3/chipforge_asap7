"""The NOR ROM's read leaves: one row of bitline prechargers and NAND2 sensors.

The center lane ends every bit in two bitlines: ``BLL<b>`` from the left half
and ``BLR<b>`` from the right.  A read fires one wordline, so at most one of
the two discharges; the other stays precharged.  A NAND2 of the pair is
therefore the bit, with no half select at all: both high (nothing
programmed, or the word in the other half) reads 0, either low reads 1.

One leaf per bit, on one dense row (`chipforge_asap7.devices.rowcell`)::

    p band   BLL -PRECHN- VDD -BLL- D -BLR- VDD -PRECHN- BLR
    n band               VSS -BLL- x -BLR- D
    column    c0          c1        c2      c3            c4

The two outer pFETs precharge the bitlines while ``PRECHN`` is low; the inner
four transistors are the NAND2, its series node ``x`` uncontacted.  ``D``
joins the p drain at c2 to the n drain at c3 on an M3 column at c2 and the n
via row's M2.  Each bitline's drain and gate meet on its own M3 column, c0
for ``BLL`` and c4 for ``BLR``, which runs the row's height so that an M4
track at any height in the row can land on it.  ``PRECHN`` collects every
leaf's two outer gates on one M2 track and reaches the M3 column at the
row's first column, which also runs the full height so that stacked rows
share it.

`RomSenseRowSpec` draws ``leaves`` of these, six columns apart, on one row;
`chipforge_asap7.devices.rom_lane` stacks the rows and routes the bitlines.

``D`` falls back to 0 at the next precharge, so ``sample=True`` puts a
sample latch beside each leaf, transparent while ``SAMPLE`` is high and
holding ``Q`` otherwise.  It is the address latch of
`chipforge_asap7.devices.rom_latch` without its pin column: ``D`` reaches the
latch's n drain on one crossing track and its p drain on another, ``DP``,
both from the leaf's c2 column::

    p band   Y -X- VDD -Y- Q -SAMPLE- X -SAMPLEB- D
    n band               D -SAMPLE- X -SAMPLEB- Q -Y- VSS -X- Y
    column   l0    l1     l2        l3          l4    l5     l6

A leaf, a gap and a latch make a 13-column slice.  The row starts with
``PRECHN``'s and ``SAMPLE``'s full-height M3 columns and two inverters on one
island: ``SAMPLE`` makes the row's ``SAMPLEB``, and that makes the row's own
copy of ``SAMPLE``, which is what the latches see.  Long M3 and every latch's
gates on the column would leave a slow edge at the far rows, with the sample
and register latches conducting together while it passes; SPICE at 1024x148
shows ``Q`` changing before ``CLK`` rises.  So the column drives one inverter
per row.  The slice carries eight M2 levels between the
via rows, ``D PRECHN Q SAMPLE DP SAMPLEB Y X`` from the bottom; all but the
latch's own ``Q``, ``Y`` and ``X`` cross the leaf, under its bitline ties.
That needs a 513 nm row of 4-fin bands, the default when ``sample`` is set.
(``D`` cannot take the n via row instead: a V1 on a track that ends beside
the next column's standing landing faces it at 28 nm, M2.S.5.)

``register=True`` makes ``Q`` a rising-edge register output.  A second latch
follows each sample latch, the same circuit with its clocks swapped:
transparent while ``SAMPLE`` is low, holding while it is high.  The sample
latch becomes the master of a flip-flop on ``SAMPLE``'s falling edge, which
the controller makes just after ``CLK`` rises and only once the read has
been sampled, so ``Q`` takes the new word then and holds it for the whole
next cycle.  The sample latch's output becomes ``LQ<k>``.  The register
latch's l0 column carries a jog that takes ``LQ`` from its ``Q`` track down
to ``D`` and up to ``DP``, and the two latches take ``Y`` and ``X`` on
opposite levels.  Each latch's ``Y`` runs its full width, so on one level the
two tracks would end 20 nm apart; on opposite levels every pair of ends on a
level is 47 nm apart.  The slice is 20 columns.

``keeper=True`` holds each bitline up, once a read is sampled, while its leaf
reads 0.  The leaf has no
other hold: once ``PRECHN`` rises a line that nothing discharges floats, every
programmed bit on it leaks: at 1024 words and 125 °C it falls about 12 mV/ns,
which limits ``CLK`` low to some 17 ns.  Each keeper is two pFETs in series
from ``VDD`` to its line, on the ends of the leaf's p island: one gated by
``D``, the other by the row's ``SAMPLEB``::

    p band   VDD -SAMPLEB- k -D- BLL -PRECHN- VDD ... VDD -PRECHN- BLR -D- k -SAMPLEB- VDD

``SAMPLE`` rises only once the replica has read, so during evaluation the
keepers are off and no bit cell fights one.  From then until ``CLK`` rises a line
whose leaf reads 0 is held; a discharged line has raised ``D`` and is let go.
A keeper gated by ``D`` alone would fight every discharge, and in a 4-fin band
even a stack of two holds a line at half VDD against a 2-fin bit cell.  The left keeper's supply takes the previous slice's
last column, where no latch has p diffusion, and the right one's comes before
the gap, so a slice grows by ``2 * KEEPER_STACK - 1`` columns.  ``D``'s track
runs on left under the leaf to the gates on the lines; the gates on ``VDD``
take vias on the ``SAMPLEB`` track.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..layout.grid import FIN_PITCH, FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from .cli import parse_spec, write_gds
from .finfet import SD_BAR_WIDTH, SELECT_X_ENC, VT_LAYERS
from .row import RowBand, RowStack
from .rowcell import (
    CAP,
    HALF,
    ISLAND_OVERHANG,
    PAD,
    V3_M3_CAP,
    draw_frame,
    draw_rails,
    gate_contact,
    island,
    label,
    landing,
    m2_track,
    m3_column,
    sd_contact,
    square,
    stack_to_m3,
    supply_contact,
    via_y,
)

__all__ = [
    "LEAF_COLUMNS",
    "REGISTER_SLICE_COLUMNS",
    "SAMPLE_SLICE_COLUMNS",
    "RomSenseRowSpec",
    "build_rom_sense_row",
]

#: Columns per leaf: five of diffusion and one empty, between leaves.
LEAF_COLUMNS = 6
#: Columns per sample latch: five p, five n (offset by two).
SAMPLE_LATCH_COLUMNS = 7
#: A leaf, its gap and its sample latch.
SAMPLE_SLICE_COLUMNS = LEAF_COLUMNS + SAMPLE_LATCH_COLUMNS
#: With ``register``, the register latch straight after the sample latch.
REGISTER_SLICE_COLUMNS = SAMPLE_SLICE_COLUMNS + SAMPLE_LATCH_COLUMNS
#: Before the first sample slice: PRECHN's M3, SAMPLE's, the two inverters of
#: the row's clocks on one island (three columns) and a gap.
SAMPLE_LEAD_COLUMNS = 6
#: pFETs in series in each bitline's keeper: one gated by ``D`` on the line,
#: one gated by ``SAMPLEB`` on ``VDD``.
KEEPER_STACK = 2
#: A standing landing's end faces an M2 track's side across 25 nm (M2.S.2),
#: 51 nm centre to centre from its via.
LANDING_CLEAR = 51
#: The sample slice's M2 levels, bottom up, a track apart from the n via row.
#: D, Q and DP sit two tracks apart: D and Q split the latch's l2 column, Q
#: and DP its l4.
SAMPLE_LEVELS = ("D", "PRECHN", "Q", "CK", "DP", "CKB", "Y", "X")
#: Supported bitline column-mux ratios.
VALID_MUX = (1, 2, 4, 8)
#: The defaults of each kind of row: ``(n_fins, p_fins, band_height)``.
ROW_DEFAULTS = {False: (2, 2, (162, 189)), True: (4, 4, (243, 270))}
#: Defaults when ``mux > 1``, keyed by ``(sample, mux)``.
MUX_ROW_DEFAULTS: dict[tuple[bool, int], tuple[int, int, tuple[int, int]]] = {
    (False, 2): (3, 3, (189, 243)),
    (False, 4): (4, 4, (243, 270)),
    (False, 8): (8, 8, (297, 324)),
    (True, 2): (6, 6, (243, 324)),
    (True, 4): (8, 8, (297, 324)),
    (True, 8): (12, 12, (378, 378)),
}
#: Defaults when ``selective_precharge=True``, keyed by ``(sample, mux)``.
#: Tall row frames keep ``y_n = 48 nm`` and ``y_p = height - 48 nm`` via
#: ``stack_fins`` while all devices keep their ``(n_fins, p_fins)`` via
#: ``_sub_island``.
SELECTIVE_MUX_ROW_DEFAULTS: dict[
    tuple[bool, int], tuple[int, int, tuple[int, int]]
] = {
    (False, 2): (3, 3, (243, 243)),
    (False, 4): (4, 4, (297, 297)),
    (False, 8): (8, 8, (459, 459)),
    (True, 2): (6, 6, (297, 297)),
    (True, 4): (8, 8, (378, 378)),
    (True, 8): (12, 12, (513, 513)),
}
#: How far a full-height M3 column stops short of the row edge.  Mirrored
#: rows stack column on column, so two ends face each other at twice this,
#: past the 31 nm two short edges need.
M3_EDGE = 17
# The M2 tie tracks above the seam, as offsets from the p via row: BLL's gates
# to c0, BLR's to c4.  A gate's M1 bar ends 18 nm under the next column's
# pad (M1.S.6), so the higher tie sits 46 nm under the via row.
_BLL_TIE = -46
_BLR_TIE = -82
# PRECHN's track below the seam, from it.
_PRECHN_TIE = -19


@dataclass(frozen=True)
class RomSenseRowSpec:
    """One row of NOR ROM read leaves.

    Args:
        leaves: read leaves on the row, one per bit.
        n_fins: fins of every nFET.  ``None`` is 2, or 4 with ``sample``.
        p_fins: fins of every pFET, precharger and NAND2 pull-up alike.
            ``None`` is 2, or 4 with ``sample``.
        band_height: ``(n_band, p_band)`` of the row, in nm.  ``None`` is a
            351 nm row, four of which span one strap group of the 2-fin array
            (16 bits and a strap row), or with ``sample`` a 513 nm row.
        vt: threshold flavor of every device.
        sample: put a sample latch beside each leaf, with a ``Q`` pin.
        taper_sample: limit the sample latch pass and feedback devices to
            two fins. This reduces charge sharing with the previous value.
        compact_latch: limit both sample latch inverters to two fins.
        evaluation_keeper: place a separate one-fin feedback stack on each
            mux-one sense input, active during evaluation even before SAMPLE.
        register: follow each sample latch with a register latch, so that
            ``Q`` changes only as ``SAMPLE`` falls.  Needs ``sample``.
        keeper: hold each bitline up once a read has been sampled, while its
            leaf reads 0: a pFET gated by ``D`` on the line in series with one
            gated by ``SAMPLEB`` on ``VDD``, on the ends of the leaf's p
            island.  Needs ``sample``.
    """

    leaves: int = 1
    n_fins: int | None = None
    p_fins: int | None = None
    band_height: tuple[int, int] | None = None
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    sample: bool = False
    register: bool = False
    keeper: bool = False
    mux: int = 1
    selective_precharge: bool = False
    skew_sense: bool = False
    taper_sample: bool = False
    compact_latch: bool = False
    evaluation_keeper: bool = False

    def __post_init__(self) -> None:
        if self.evaluation_keeper and (
            self.mux != 1
            or self.keeper
            or not self.sample
            or self.register
            or self.vt != "rvt"
        ):
            raise ValueError(
                "Evaluation keepers require a mux-one, sample-only RVT leaf"
            )
        if not isinstance(self.taper_sample, bool) or (
            self.taper_sample and (not self.sample or self.register)
        ):
            raise ValueError("taper_sample requires an unregistered sample latch")
        if not isinstance(self.compact_latch, bool) or (
            self.compact_latch and (not self.taper_sample or self.mux not in (2, 4))
        ):
            raise ValueError("compact_latch requires taper_sample and mux two or four")
        if not isinstance(self.skew_sense, bool):
            raise TypeError(f"skew_sense must be a bool, got {self.skew_sense!r}")
        if isinstance(self.mux, bool) or not isinstance(self.mux, int):
            raise TypeError(f"mux must be an integer, got {self.mux!r}")
        if self.mux not in VALID_MUX:
            raise ValueError(f"mux must be one of {VALID_MUX}, got {self.mux}")
        if self.selective_precharge and self.mux == 1:
            raise ValueError("selective_precharge requires mux > 1")
        if self.selective_precharge:
            n_fins, p_fins, band_height = SELECTIVE_MUX_ROW_DEFAULTS[
                (bool(self.sample), self.mux)
            ]
        elif self.mux > 1:
            n_fins, p_fins, band_height = MUX_ROW_DEFAULTS[
                (bool(self.sample), self.mux)
            ]
        else:
            n_fins, p_fins, band_height = ROW_DEFAULTS[bool(self.sample)]
        for field, default in (
            ("n_fins", n_fins),
            ("p_fins", p_fins),
            ("band_height", band_height),
        ):
            if getattr(self, field) is None:
                object.__setattr__(self, field, default)
        object.__setattr__(self, "band_height", tuple(self.band_height))
        if isinstance(self.leaves, bool) or not isinstance(self.leaves, int):
            raise TypeError(f"leaves must be an integer, got {self.leaves!r}")
        if self.leaves < 1:
            raise ValueError(f"leaves must be >= 1, got {self.leaves}")
        if self.register and not self.sample:
            raise ValueError("register needs sample: it follows the sample latch")
        if self.keeper and not self.sample:
            raise ValueError(
                "keeper needs sample: its supply takes the p column a latch leaves"
            )
        n, p = self.bands["n"], self.bands["p"]
        y_n, y_p = via_y(n), via_y(p)
        seam = self.stack.seam_y(0)
        bll, blr, prechn = self.levels["BLL"], self.levels["BLR"], self.levels["PRECHN"]
        # Three M2 tracks a pitch apart: PRECHN's below the seam, BLR's and
        # BLL's above it.
        if blr - prechn < 36 or bll - blr < 36:
            raise ValueError(
                f"a p band of {p.height} nm leaves no room for the two bitline ties"
            )
        # PRECHN's bar on the stripe beside D's n pad clears it by 18 nm.
        if prechn - CAP < y_n + CAP + 18:
            raise ValueError(
                f"an n band of {n.height} nm leaves no room for the PRECHN tie"
            )
        if not (y_n < seam < y_p):
            raise ValueError("the via rows have to lie on either side of the seam")
        if self.sample:
            lv = self.levels
            extra = (
                2 * self.mux
                if self.selective_precharge
                else (self.mux if self.mux > 1 else 0)
            )
            n_levels = len(SAMPLE_LEVELS) + extra
            # The top track's gate bars clear the p pads; the tracks that
            # cross the leaf pass a track under its BLR tie.
            if lv["X"] > y_p - LANDING_CLEAR or lv["CKB"] > blr - 36:
                count = "eight" if n_levels == 8 else str(n_levels)
                raise ValueError(
                    f"bands of {self.band_height} nm leave {y_p - y_n} nm between "
                    f"the via rows; the sample slice's {count} M2 levels need "
                    f"{2 * LANDING_CLEAR + (n_levels - 1) * 36}, and {n_levels - 2} of them have to "
                    "pass under the BLR tie"
                )
        elif self.mux > 1:
            lv = self.levels
            if lv["PRECHN"] > blr - 36 or (
                self.selective_precharge and lv["DP"] > y_p - LANDING_CLEAR
            ):
                raise ValueError(
                    f"bands of {self.band_height} nm leave insufficient room for "
                    f"the {self.mux}:1 mux M2 levels under the BLR tie"
                )

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def stack_fins(self) -> tuple[int, int]:
        """Frame band fin counts passed to `RowStack`.

        When ``selective_precharge=True``, the taller row bands keep
        ``y_n = 48 nm`` and ``y_p = height - 48 nm`` rail-aligned by matching
        the frame's fin count to ``band_height``, while every device island is
        drawn at its actual ``n_fins``/``p_fins`` via `_sub_island`.
        """
        if not self.selective_precharge:
            return (self.n_fins, self.p_fins)
        hn, hp = self.band_height
        return (
            max(self.n_fins, min(18, hn // FIN_PITCH - 2)),
            max(self.p_fins, min(18, hp // FIN_PITCH - 2)),
        )

    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=(self.stack_fins,), vt=self.vt, band_height=self.band_height
        )

    @property
    def bands(self) -> dict[str, RowBand]:
        n, p = self.stack.bands()
        return {"n": n, "p": p}

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        mux_tag = "" if self.mux == 1 else f"_m{self.mux}"
        sp_tag = "_sp" if self.selective_precharge else ""
        sk_tag = "_sk" if self.skew_sense else ""
        if self.taper_sample:
            sk_tag += "_tg2_li2" if self.compact_latch else "_tg2"
        return (
            f"rom_sense{'_q' if self.sample else ''}{'r' if self.register else ''}"
            f"{'k' if self.keeper else ''}{mux_tag}{sp_tag}{sk_tag}_x{self.leaves}"
            f"_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{vt_tag}"
            f"{'_weak' if self.evaluation_keeper else ''}"
        )

    # ── Columns ───────────────────────────────────────────────────────────────
    @property
    def stack_depth(self) -> int:
        """pFETs in each keeper, 0 without one."""
        return KEEPER_STACK if self.keeper or self.evaluation_keeper else 0

    @property
    def mux_block_columns(self) -> int:
        """Columns in one side's precharge+NMOS mux block (0 when mux == 1)."""
        return 0 if self.mux == 1 else 2 * self.mux + 1

    @property
    def mux_side_columns(self) -> int:
        """Columns per side including its gap to the central NAND2 leaf."""
        return 0 if self.mux == 1 else self.mux_block_columns + 1

    @property
    def mux_keeper_side_columns(self) -> int:
        """Columns for a separate one-fin keeper island and its diffusion gap."""
        if self.evaluation_keeper or (self.mux > 1 and self.keeper):
            return self.stack_depth + 2
        return 0

    @property
    def lead(self) -> int:
        """Columns before the first slice.

        With ``mux > 1``, ``YSEL<0..mux-1>`` occupy columns ``0..mux-1`` to the
        left of ``PRECHN`` so they climb straight up left of the address latches,
        and each row buffers ``PRECHN`` and ``YSEL<0..mux-1>`` through local
        two-inverter buffers (4 columns each, mirroring ``SAMPLE``) so tall
        arrays keep low RC delay on the shared M3 columns.

        With ``selective_precharge=True``, ``PRECH_SELN`` sits at column 0 and
        ``YSEL<0..mux-1>`` at columns ``1..mux`` (all left of ``rom_latch``),
        column ``mux + 1`` stays M3-empty directly under ``rom_latch`` col 0
        (``AL_HOLD``), ``SAMPLE`` climbs at column ``mux + 2``, and ``mux / 2``
        paired ``NAND2`` islands (``3 * mux`` columns) follow the ``YSEL``
        buffers to drive per-way ``PRECHNL<0..mux-1>``.

        A keeper's supply is the column before its slice (for ``mux == 1``), so
        the lead keeps a gap after its inverters' island for the first one.
        """
        if self.mux > 1:
            base = SAMPLE_LEAD_COLUMNS if self.sample else 1
            if self.selective_precharge:
                return (
                    self._latch_align_col
                    + base
                    + 4 * (1 + self.mux)
                    + 3 * self.mux
                )
            return base + self.mux + 4 * (1 + self.mux)
        if not self.sample:
            return 1
        return SAMPLE_LEAD_COLUMNS + (1 if self.keeper else 0)

    @property
    def leaf_columns(self) -> int:
        """Columns of a slice's leaf part: the leaf, its mux/keepers and a gap.

        For ``mux == 1``, the left keeper's supply is the previous slice's last
        column, where no latch has p diffusion, so it adds one column less than
        the right.  For ``mux > 1``, each post-mux 1-fin keeper sits on its own
        3-column p island with a 1-column diffusion gap on each side.
        """
        if self.mux > 1 or self.evaluation_keeper:
            return LEAF_COLUMNS + 2 * (
                self.mux_side_columns + self.mux_keeper_side_columns
            )
        return LEAF_COLUMNS + (2 * self.stack_depth - 1 if self.keeper else 0)

    @property
    def leaf_offset(self) -> int:
        """Columns from a slice's start to its leaf's c0."""
        if self.mux > 1 or self.evaluation_keeper:
            return self.mux_side_columns + self.mux_keeper_side_columns
        return self.stack_depth - 1 if self.keeper else 0

    @property
    def pitch(self) -> int:
        """Columns from one leaf to the next."""
        if self.register:
            return self.leaf_columns + 2 * SAMPLE_LATCH_COLUMNS
        if self.sample:
            return self.leaf_columns + SAMPLE_LATCH_COLUMNS
        return self.leaf_columns

    @property
    def columns(self) -> int:
        """The lead, then the slices, with no gap after the last."""
        last = self.pitch if self.sample else self.leaf_columns - 1
        return self.lead + self.pitch * (self.leaves - 1) + last

    @property
    def width(self) -> int:
        return (self.columns + 1) * GATE_PITCH

    @property
    def column_x(self) -> list[int]:
        return [(i + 1) * GATE_PITCH for i in range(self.columns)]

    def slice_x(self, leaf: int, column: int) -> int:
        """X of column `column` of `leaf`'s slice, counted from its start."""
        return self.column_x[self.lead + self.pitch * leaf + column]

    def leaf_x(self, leaf: int, column: int) -> int:
        """X of column `column` (0 to 4) of `leaf`.

        A keeper's columns are -1 to ``-stack_depth`` and 5 to ``4 + stack_depth``.
        """
        return self.slice_x(leaf, self.leaf_offset + column)

    def mux_x(self, leaf: int, side: int, column: int) -> int:
        """X of column `column` (0 to ``2*mux``) of `leaf`'s left (0) or right (1) mux."""
        if self.mux == 1:
            raise ValueError("this row has no bitline mux (mux=1)")
        base = (
            0
            if side == 0
            else self.mux_side_columns
            + 2 * self.mux_keeper_side_columns
            + LEAF_COLUMNS
        )
        return self.slice_x(leaf, base + column)

    def bl_x(self, leaf: int, side: int, way: int = 0) -> int:
        """X of `leaf`'s bitline M3 column for `side` (0=BLL, 1=BLR) and `way`."""
        if not 0 <= way < self.mux:
            raise IndexError(f"mux way {way} outside 0..{self.mux - 1}")
        if self.mux == 1:
            return self.leaf_x(leaf, 0 if side == 0 else 4)
        return self.mux_x(leaf, side, 2 * way + 1)

    def ysel_x(self, way: int) -> int:
        """X of ``YSEL<way>``'s full-height M3 column in the lead."""
        if self.mux == 1:
            raise ValueError("this row has no YSEL columns (mux=1)")
        if not 0 <= way < self.mux:
            raise IndexError(f"mux way {way} outside 0..{self.mux - 1}")
        return self.column_x[(1 + way) if self.selective_precharge else way]

    def latch_x(self, leaf: int, column: int) -> int:
        """X of column `column` (0 to 6) of `leaf`'s sample latch."""
        if not self.sample:
            raise ValueError("this row has no sample latches (sample=False)")
        return self.slice_x(leaf, self.leaf_columns + column)

    def latch_gate_x(self, leaf: int, gate: int) -> int:
        """X of gate `gate` (0 to 5) of `leaf`'s sample latch."""
        return self.latch_x(leaf, gate) + GATE_PITCH // 2

    def register_x(self, leaf: int, column: int) -> int:
        """X of column `column` (0 to 6) of `leaf`'s register latch."""
        if not self.register:
            raise ValueError("this row has no register latches (register=False)")
        return self.slice_x(leaf, self.leaf_columns + SAMPLE_LATCH_COLUMNS + column)

    def gate_x(self, leaf: int, gate: int) -> int:
        """X of gate `gate` (0 to 3) of `leaf`, between its columns `gate` and `gate + 1`."""
        return self.leaf_x(leaf, gate) + GATE_PITCH // 2

    def keeper_gates(self, leaf: int) -> tuple[list[int], list[int]]:
        """X of the gates of `leaf`'s ``BLL``/``SAL`` keeper and its
        ``BLR``/``SAR`` keeper, each from the line outwards."""
        s = self.stack_depth
        if self.mux > 1:
            left = [self.leaf_x(leaf, -2 - i) - GATE_PITCH // 2 for i in range(s)]
            right = [self.leaf_x(leaf, 6 + i) + GATE_PITCH // 2 for i in range(s)]
            return left, right
        left = [self.leaf_x(leaf, -i) - GATE_PITCH // 2 for i in range(s)]
        right = [self.leaf_x(leaf, 4 + i) + GATE_PITCH // 2 for i in range(s)]
        return left, right

    @property
    def _prechn_col(self) -> int:
        if self.mux == 1 or self.selective_precharge:
            return 0
        return self.mux

    @property
    def _latch_align_col(self) -> int:
        """Column directly below ``rom_latch`` col 0 (``PRECHN`` / ``AL_HOLD``).

        With ``selective_precharge=True``, column ``mux + 1`` carries no M3 in
        the sense row so ``rom_latch`` col 0 clears it vertically while ``SAMPLE``
        climbs at ``mux + 2`` through M3-free ``rom_latch`` col 1.
        """
        return self.mux + 1 if self.selective_precharge else self._prechn_col

    @property
    def prech_pin(self) -> str:
        """Name of the row's precharge input pin."""
        return "PRECH_SELN" if self.selective_precharge else "PRECHN"

    @property
    def prechn_x(self) -> int:
        return self.column_x[self._prechn_col]

    @property
    def prech_seln_x(self) -> int:
        """X of ``PRECH_SELN``'s full-height M3 column (column 0)."""
        if not self.selective_precharge:
            raise ValueError(
                "this row does not use selective precharge (selective_precharge=False)"
            )
        return self.column_x[0]

    @property
    def latch_align_x(self) -> int:
        """X of the column aligned directly beneath ``rom_latch`` col 0 (``AL_HOLD``)."""
        return self.column_x[self._latch_align_col]

    @property
    def sample_x(self) -> int:
        """X of ``SAMPLE``'s full-height M3 column."""
        if not self.sample:
            raise ValueError("this row has no sample latches (sample=False)")
        return self.column_x[self._latch_align_col + 1]

    def q_x(self, leaf: int) -> int:
        """X of `leaf`'s ``Q`` M3 column: the l2 of its last latch."""
        if self.register:
            return self.register_x(leaf, 2)
        return self.latch_x(leaf, 2)

    @property
    def levels(self) -> dict[str, int]:
        """Y of each M2 track: the two via rows, the gate ties and, with
        ``sample`` or ``mux > 1``, the slice's horizontal tracks (``CK`` is
        ``SAMPLE``, ``CKB`` is ``SAMPLEB``)."""
        y_n, y_p = via_y(self.bands["n"]), via_y(self.bands["p"])
        seam = self.stack.seam_y(0)
        levels = {
            "n": y_n,
            "p": y_p,
            "BLL": y_p + _BLL_TIE,
            "BLR": y_p + _BLR_TIE,
            "PRECHN": seam + _PRECHN_TIE,
        }
        if self.sample:
            names: tuple[str, ...] = (
                *(f"YSEL{w}" for w in range(self.mux) if self.mux > 1),
                *(
                    f"PRECHN{w}"
                    for w in range(self.mux)
                    if self.selective_precharge
                ),
                *SAMPLE_LEVELS,
            )
            first = y_n + LANDING_CLEAR
            levels.update({k: first + 36 * i for i, k in enumerate(names)})
            if self.mux > 1:
                levels["SA"] = levels["Q"]
        elif self.mux > 1:
            names = (
                *(f"YSEL{w}" for w in range(self.mux)),
                *(
                    f"PRECHN{w}"
                    for w in range(self.mux)
                    if self.selective_precharge
                ),
                "SA",
                "PRECHN",
                *(("DP",) if self.selective_precharge else ()),
            )
            first = y_n + LANDING_CLEAR
            levels.update({k: first + 36 * i for i, k in enumerate(names)})
        return levels

    @property
    def track_span(self) -> tuple[int, int]:
        """Lowest and highest M4 track centre a bitline column can take a V3 at."""
        return M3_EDGE + V3_M3_CAP, self.height - M3_EDGE - V3_M3_CAP

    @property
    def q_track_span(self) -> tuple[int, int]:
        """Lowest and highest M4 track centre the ``Q`` column can take a V3 at."""
        lv = self.levels
        return lv["Q"] - CAP + V3_M3_CAP, lv["p"] + PAD - V3_M3_CAP

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        mid = self.height / 2
        pins: dict[str, tuple[str, tuple[float, float]]] = {}
        for k in range(self.leaves):
            if self.mux == 1:
                pins[f"BLL<{k}>"] = ("M3", (self.leaf_x(k, 0), mid))
                pins[f"BLR<{k}>"] = ("M3", (self.leaf_x(k, 4), mid))
            else:
                for way in range(self.mux):
                    pins[f"BLL<{k}_{way}>"] = ("M3", (self.bl_x(k, 0, way), mid))
                    pins[f"BLR<{k}_{way}>"] = ("M3", (self.bl_x(k, 1, way), mid))
            pins[f"D<{k}>"] = ("M3", (self.leaf_x(k, 2), self.levels["n"]))
            if self.sample:
                pins[f"Q<{k}>"] = ("M3", (self.q_x(k), self.levels["Q"]))
        pins[self.prech_pin] = ("M3", (self.prechn_x, mid))
        if self.sample:
            pins["SAMPLE"] = ("M3", (self.sample_x, mid))
        if self.mux > 1:
            for way in range(self.mux):
                pins[f"YSEL<{way}>"] = ("M3", (self.ysel_x(way), mid))
        pins["VDD"] = ("M1", (self.width / 2, self.rails[1][0]))
        pins["VSS"] = ("M1", (self.width / 2, self.rails[0][0]))
        return pins

    @property
    def pins(self) -> tuple[str, ...]:
        return tuple(self.pin_positions)

    # ── Device sizing (0% area bloat sub-fin tapering on mux >= 4) ───────────
    @property
    def sample_buf_fins(self) -> tuple[int, int]:
        """``(in_fins, out_fins)`` of the per-row ``SAMPLE`` two-inverter buffer.

        Unchanged for ``mux <= 2``; for ``mux >= 4`` keeps Stage 1 at 4 fins
        (capped by ``n_fins``/``p_fins``) to minimize gate load on the shared
        M3/M5 ``SAMPLE`` column while keeping full-strength Stage 2 drive on
        the exact same 3 columns.
        """
        if self.mux < 4:
            return self.n_fins, self.n_fins
        in_f = min(self.n_fins, self.p_fins, 4)
        return in_f, self.n_fins

    @property
    def sense_n_fins(self) -> int:
        """NMOS fin count of the central sense NAND2 (``MNA``/``MNB``).

        When ``skew_sense=True``, tapers ``MNA``/``MNB`` to
        ``min(n_fins, p_fins, max(2, p_fins // 3))`` inside the existing
        n-band (``12p:4n`` on ``M=8``, 0% area) to raise the sense trip point.
        """
        if not self.skew_sense:
            return self.n_fins
        return min(self.n_fins, self.p_fins, max(2, self.p_fins // 3))

    @property
    def latch_tg_fins(self) -> tuple[int, int]:
        """``(n_fins, p_fins)`` of the sample/register latch pass & feedback TG devices."""
        if self.taper_sample:
            return min(self.n_fins, 2), min(self.p_fins, 2)
        if self.mux < 4:
            return self.n_fins, self.p_fins
        return min(self.n_fins, 4), min(self.p_fins, 4)

    @property
    def latch_inv_fins(self) -> tuple[int, int]:
        """``(n_fins, p_fins)`` of the sample/register latch internal & output inverters."""
        if self.compact_latch:
            return min(self.n_fins, 2), min(self.p_fins, 2)
        if self.mux < 8:
            return self.n_fins, self.p_fins
        return min(self.n_fins, 8), min(self.p_fins, 8)

    @property
    def has_mixed_vt(self) -> bool:
        """True when skewed sense NAND2 NMOS ``MNA``/``MNB`` stay RVT in an LVT/SLVT row."""
        return self.skew_sense and self.vt != "rvt"

    def device_vt(self, device: str, flavor: str) -> str:
        """Threshold flavor of transistor `device` (``MNA``/``MNB`` stay RVT when skewed)."""
        if (
            self.has_mixed_vt
            and flavor == "n"
            and device.startswith(("MNA", "MNB"))
        ):
            return "rvt"
        return self.vt

    @property
    def prechn_buf_fins(self) -> tuple[int, int]:
        """``(in_fins, out_fins)`` of the per-row ``PRECHN`` / ``PRECH_SELN`` two-inverter buffer."""
        if self.selective_precharge:
            # Stage 1 drives PRECH_SELL across M paired NAND2s + Stage 2;
            # Stage 2 drives PRECHNSA onto leaf MPL/MPR only.
            f = min(self.n_fins, self.p_fins, 8)
            return f, f
        if self.mux < 4:
            return self.n_fins, self.n_fins
        in_f = min(self.n_fins, self.p_fins, 3 if self.mux >= 8 else 4)
        return in_f, self.n_fins

    @property
    def prech_nand_fins(self) -> tuple[int, int]:
        """``(n_fins, p_fins)`` of each per-way ``PRECHNL<w>`` paired ``NAND2``."""
        return min(self.n_fins, 6), min(self.p_fins, 6)

    @property
    def ysel_buf_fins(self) -> tuple[int, int]:
        """``(in_fins, out_fins)`` of each per-row ``YSEL<w>`` two-inverter buffer."""
        if self.mux < 4:
            return self.n_fins, self.n_fins
        in_f = min(self.n_fins, self.p_fins, 3 if self.mux >= 8 else 4)
        out_f = min(self.n_fins, self.p_fins, 6)
        return in_f, out_f

    @property
    def mux_n_fins(self) -> int:
        """Pass-NMOS fins per mux way (caps ``S_SAL``/``S_SAR`` junction cap,
        LISD vertical R, and off pass-NMOS leakage on ``mux >= 4``)."""
        if self.mux >= 4:
            return min(self.n_fins, 6)
        return self.n_fins

    @property
    def mux_p_fins(self) -> int:
        """Per-way bitline precharger PMOS fins (cuts ``PRECHNL`` load on ``M=4/8``)."""
        if self.mux >= 4:
            return min(self.p_fins, 6)
        return self.p_fins

    # ── Netlist ───────────────────────────────────────────────────────────────
    @property
    def lead_devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """The row's own transistors: clock inverters and (when mux > 1)
        tapered per-row ``PRECHN`` and ``YSEL<0..mux-1>`` two-inverter buffers."""
        devs: list[tuple[str, str, str, str, str, int]] = []
        if self.sample:
            s_in, _ = self.sample_buf_fins
            s_in_p = s_in if self.mux >= 4 else self.p_fins
            s_in_n = s_in if self.mux >= 4 else self.n_fins
            devs += [
                ("MPS", "SAMPLEB", "SAMPLE", "VDD", "p", s_in_p),
                ("MNS", "SAMPLEB", "SAMPLE", "VSS", "n", s_in_n),
                ("MPC", "SAMPLEL", "SAMPLEB", "VDD", "p", self.p_fins),
                ("MNC", "SAMPLEL", "SAMPLEB", "VSS", "n", self.n_fins),
            ]
        if self.mux > 1:
            if self.selective_precharge:
                p_in, p_out = self.prechn_buf_fins
                devs += [
                    ("MPPB", "PRECH_SELL", "PRECH_SELN", "VDD", "p", p_in),
                    ("MNPB", "PRECH_SELL", "PRECH_SELN", "VSS", "n", p_in),
                    ("MPPL", "PRECHNSA", "PRECH_SELL", "VDD", "p", p_out),
                    ("MNPL", "PRECHNSA", "PRECH_SELL", "VSS", "n", p_out),
                ]
            else:
                p_in, _ = self.prechn_buf_fins
                p_in_p = p_in if self.mux >= 4 else self.p_fins
                p_in_n = p_in if self.mux >= 4 else self.n_fins
                devs += [
                    ("MPPB", "PRECHNB", "PRECHN", "VDD", "p", p_in_p),
                    ("MNPB", "PRECHNB", "PRECHN", "VSS", "n", p_in_n),
                    ("MPPL", "PRECHNL", "PRECHNB", "VDD", "p", self.p_fins),
                    ("MNPL", "PRECHNL", "PRECHNB", "VSS", "n", self.n_fins),
                ]
            y_in, y_out = self.ysel_buf_fins
            y_in_p = y_in if self.mux >= 4 else self.p_fins
            y_in_n = y_in if self.mux >= 4 else self.n_fins
            y_out_p = y_out if self.mux >= 4 else self.p_fins
            y_out_n = y_out if self.mux >= 4 else self.n_fins
            for way in range(self.mux):
                devs += [
                    (f"MPYB{way}", f"YSELB{way}", f"YSEL<{way}>", "VDD", "p", y_in_p),
                    (f"MNYB{way}", f"YSELB{way}", f"YSEL<{way}>", "VSS", "n", y_in_n),
                    (f"MPYL{way}", f"YSELL{way}", f"YSELB{way}", "VDD", "p", y_out_p),
                    (f"MNYL{way}", f"YSELL{way}", f"YSELB{way}", "VSS", "n", y_out_n),
                ]
            if self.selective_precharge:
                nand_n, nand_p = self.prech_nand_fins
                for way in range(self.mux):
                    devs += [
                        (f"MPNA{way}", f"PRECHNL{way}", "PRECH_SELL", "VDD", "p", nand_p),
                        (f"MPNB{way}", f"PRECHNL{way}", f"YSELL{way}", "VDD", "p", nand_p),
                        (f"MNNA{way}", f"PRECHNL{way}", "PRECH_SELL", f"PN{way}", "n", nand_n),
                        (f"MNNB{way}", f"PN{way}", f"YSELL{way}", "VSS", "n", nand_n),
                    ]
        return tuple(devs)

    def leaf_devices(self, k: int) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """Leaf `k`'s transistors and its latches': nets ``BLL<k>`` (or
        ``BLL<k_way>`` and ``SAL<k>``/``SAR<k>`` with ``mux > 1``),
        ``BLR<k>``, ``D<k>``, ``Q<k>``, the NAND2's series node ``X<k>``, the
        sample latch's nodes ``LX<k>``/``LY<k>`` and, with ``register``, its
        output ``LQ<k>`` and the register latch's ``RX<k>``/``RY<k>``."""
        p = self.p_fins
        bll, blr = (
            (f"SAL{k}", f"SAR{k}")
            if self.mux > 1
            else (f"BLL<{k}>", f"BLR<{k}>")
        )
        prechn = (
            "PRECHNSA"
            if self.selective_precharge
            else ("PRECHNL" if self.mux > 1 else "PRECHN")
        )
        d, x = f"D<{k}>", f"X{k}"
        sn = self.sense_n_fins
        devices = [
            (f"MPL{k}", bll, prechn, "VDD", "p", p),
            (f"MPR{k}", blr, prechn, "VDD", "p", p),
            (f"MPA{k}", d, bll, "VDD", "p", p),
            (f"MPB{k}", d, blr, "VDD", "p", p),
            (f"MNA{k}", x, bll, "VSS", "n", sn),
            (f"MNB{k}", d, blr, x, "n", sn),
        ]
        if self.mux > 1:
            mn, mp = self.mux_n_fins, self.mux_p_fins
            for side_tag, sa_net in (("L", bll), ("R", blr)):
                for way in range(self.mux):
                    bl_net = f"BL{side_tag}<{k}_{way}>"
                    way_prechn = f"PRECHNL{way}" if self.selective_precharge else prechn
                    devices.append((f"MPM{side_tag}{way}{k}", bl_net, way_prechn, "VDD", "p", mp))
                    devices.append((f"MNM{side_tag}{way}{k}", sa_net, f"YSELL{way}", bl_net, "n", mn))
        if self.sample:
            q = f"LQ{k}" if self.register else f"Q<{k}>"
            inv_n, inv_p = self.latch_inv_fins
            tg_n, tg_p = self.latch_tg_fins
            devices += _latch(
                k, "", d, q, f"LX{k}", f"LY{k}", ("SAMPLEL", "SAMPLEB"),
                inv_n, inv_p, tg_n=tg_n, tg_p=tg_p,
            )
        if self.register:
            inv_n, inv_p = self.latch_inv_fins
            tg_n, tg_p = self.latch_tg_fins
            devices += _latch(
                k, "R", f"LQ{k}", f"Q<{k}>", f"RX{k}", f"RY{k}",
                ("SAMPLEB", "SAMPLEL"), inv_n, inv_p, tg_n=tg_n, tg_p=tg_p,
            )  # fmt: skip
        s = self.stack_depth
        k_fins = 1 if self.mux > 1 or self.evaluation_keeper else p
        for side, line in (("L", bll), ("R", blr)):
            # Walk from the line to VDD. The evaluation stack limits current
            # with a diode-connected pFET and turns off as D rises. The
            # ordinary two-phase keeper is enabled only on SAMPLEB.
            nodes = [line, *(f"K{side}{i}{k}" for i in range(s - 1)), "VDD"]
            for i in range(s):
                gate = "SAMPLEB" if i == s - 1 else d
                if self.evaluation_keeper:
                    gate = d if i == s - 1 else line
                name = f"MK{side}{'ABCDEFGH'[i]}{k}"
                devices.append((name, nodes[i], gate, nodes[i + 1], "p", k_fins))
        return tuple(devices)

    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """``(name, drain, gate, source, flavor, fins)`` for every transistor."""
        return self.lead_devices + tuple(
            d for k in range(self.leaves) for d in self.leaf_devices(k)
        )

    @property
    def series_nodes(self) -> frozenset[str]:
        """The NAND2 stacks' and keepers' uncontacted inner nodes, one net per
        fin in an extraction."""
        keepers = (
            f"K{side}{i}{k}"
            for k in range(self.leaves)
            for side in "LR"
            for i in range(self.stack_depth - 1)
        )
        nand_series = (
            (f"PN{w}" for w in range(self.mux)) if self.selective_precharge else ()
        )
        return frozenset({*(f"X{k}" for k in range(self.leaves)), *keepers, *nand_series})

    def _lines(self, unit_fins: bool) -> list[str]:
        bands = self.bands
        lines = []
        for device, drain, gate, source, flavor, fins in self.devices:
            model = bands[flavor].spec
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
                    f"{net}_f{fin}" if net in self.series_nodes else net
                    for net in (drain, source)
                )
                lines.append(
                    f"{device}_f{fin} {d} {gate} {s} {bulk} {model_name} "
                    f"L={model.gate_length}n W={FIN_WIDTH}n"
                )
        return lines

    def netlist(self, name: str | None = None) -> str:
        """A BSIM-CMG subcircuit sized by ``nfin``."""
        title = name or self.cell_name
        return "\n".join(
            [
                "* ASAP7 NOR ROM read leaves: bitline prechargers and NAND2 sensors",
                f".SUBCKT {title} {' '.join(self.pins)}",
                *self._lines(unit_fins=False),
                f".ENDS {title}",
                ".END",
                "",
            ]
        )

    def lvs_reference(self, name: str | None = None) -> str:
        """The LVS reference: one MOS per FIN x GATE channel."""
        title = name or self.cell_name
        return "\n".join(
            [
                "* ASAP7 NOR ROM read leaves LVS reference: one MOS per FIN x GATE channel",
                f".SUBCKT {title} {' '.join(self.pins)}",
                *self._lines(unit_fins=True),
                f".ENDS {title}",
                ".END",
                "",
            ]
        )


def _latch(
    k: int,
    tag: str,
    d: str,
    q: str,
    x: str,
    y: str,
    clocks: tuple[str, str],
    n: int,
    p: int,
    *,
    tg_n: int | None = None,
    tg_p: int | None = None,
) -> list[tuple[str, str, str, str, str, int]]:
    """A TG latch, transparent while ``clocks[0]`` is high: its pass gates
    take ``d`` to ``x`` and its feedback gates ``q`` back to ``x``."""
    ck, ckb = clocks
    tn = n if tg_n is None else tg_n
    tp = p if tg_p is None else tg_p
    return [
        (f"M{tag}PI{k}", y, x, "VDD", "p", p),
        (f"M{tag}PO{k}", q, y, "VDD", "p", p),
        (f"M{tag}PF{k}", q, ck, x, "p", tp),
        (f"M{tag}PT{k}", x, ckb, d, "p", tp),
        (f"M{tag}NT{k}", d, ck, x, "n", tn),
        (f"M{tag}NF{k}", x, ckb, q, "n", tn),
        (f"M{tag}NO{k}", q, y, "VSS", "n", n),
        (f"M{tag}NI{k}", y, x, "VSS", "n", n),
    ]


# ── Layout ────────────────────────────────────────────────────────────────────
def build_rom_sense_row(
    spec: RomSenseRowSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or RomSenseRowSpec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    n, p = spec.bands["n"], spec.bands["p"]
    width, height = spec.width, spec.height
    seam = spec.stack.seam_y(0)
    lv = spec.levels
    top = height - M3_EDGE

    if spec.has_mixed_vt:
        draw_frame(cell, spec.stack, width, "rvt")
        vt_layer = VT_LAYERS[spec.vt]
        assert vt_layer is not None
        # Entire p-band (including sense MPA/MPB) gets spec.vt; n-band gets
        # spec.vt everywhere outside each leaf's MNA/MNB cutout [c0, c4].
        box(cell, vt_layer, 0, seam, width, height)
        if spec.sample or spec.mux > 1:
            x_cur = 0
            for k in range(spec.leaves):
                x_cut0 = spec.leaf_x(k, 0)
                if x_cut0 > x_cur:
                    box(cell, vt_layer, x_cur, 0, x_cut0, seam)
                x_cur = spec.leaf_x(k, 4)
            if width > x_cur:
                box(cell, vt_layer, x_cur, 0, width, seam)
    else:
        draw_frame(cell, spec.stack, width, spec.vt)
    draw_rails(cell, spec.stack, width)
    assert spec.leaf_x(0, 0) - ISLAND_OVERHANG >= SELECT_X_ENC

    prechn_gates: list[int] = []
    prechn_way_gates: list[list[int]] = (
        [[] for _ in range(spec.mux)] if spec.selective_precharge else []
    )
    ck_gates: list[int] = []
    ckb_gates: list[int] = []
    ysel_gates: list[list[int]] = [[] for _ in range(spec.mux)] if spec.mux > 1 else []
    if spec.sample:
        ck_gates, ckb_gates = _draw_sample_lead(cell, spec)
    for k in range(spec.leaves):
        c = [spec.leaf_x(k, i) for i in range(5)]
        g = [spec.gate_x(k, i) for i in range(4)]
        prechn_gates += [g[0], g[3]]
        if spec.keeper and spec.mux == 1:
            _draw_keepers(cell, spec, k)
        else:
            _sub_island(cell, p, c, spec.p_fins)
            if spec.keeper:
                _draw_mux_keepers(cell, spec, k)
        _sub_island(cell, n, c[1:4], spec.sense_n_fins, contacted=[c[1], c[3]])
        supply_contact(cell, p, c[1])
        supply_contact(cell, p, c[3])
        supply_contact(cell, n, c[1])

        # BLL (or SAL when mux > 1): c0's drain and the stripe at g1 on c0's
        # column.  For mux == 1 the tie runs on up into the landing: 20 nm
        # apart, its side would face the landing's end (M2.S.2).  For mux > 1
        # SAL/SAR run on two parallel M2 straps (lv["SA"] and lv["BLR"]) that
        # tap g1/g2 directly, cutting common-node RC in half.
        sd_contact(cell, p, c[0])
        landing(cell, p, c[0])
        sd_contact(cell, p, c[4])
        landing(cell, p, c[4])
        if spec.mux == 1:
            gate_contact(cell, seam, [g[1]], g[1], lv["BLL"] + CAP)
            m2_track(cell, lv["BLL"], c[0] - PAD, g[1] + PAD, vias=[g[1]])
            box(cell, "M2", c[0] - HALF, lv["BLL"], c[0] + HALF, lv["p"])
            m3_column(cell, c[0], M3_EDGE, top)
            gate_contact(cell, seam, [g[2]], g[2], lv["BLR"] + CAP)
            m2_track(cell, lv["BLR"], g[2] - PAD, c[4] + PAD, vias=[g[2]])
            m3_column(cell, c[4], M3_EDGE, top, vias=[lv["BLR"]])
        else:
            gate_contact(cell, seam, [g[1]], g[1], _reach(lv["SA"], seam))
            gate_contact(cell, seam, [g[2]], g[2], lv["BLR"] + CAP)
            for cx_sa in (c[0], c[4]):
                m3_column(
                    cell,
                    cx_sa,
                    lv["SA"] - CAP,
                    lv["p"] + PAD,
                    vias=[lv["SA"], lv["BLR"]],
                )
        # D: the p drain at c2 down its own M3 column to the n via row, and
        # along it to the n drain at c3.  (A p via row track to c3 would end
        # 28 nm from c4's landing, tip to side: M2.S.5.)
        sd_contact(cell, p, c[2])
        landing(cell, p, c[2])
        sd_contact(cell, n, c[3])
        m2_track(cell, lv["n"], c[2] - PAD, c[3] + PAD, vias=[c[3]])
        # With a sample latch D and DP take D on to the latch's two drains.
        d_vias = [lv["n"], lv["D"], lv["DP"]] if spec.sample else [lv["n"]]
        m3_column(cell, c[2], lv["n"] - CAP, lv["p"] + CAP, vias=d_vias)
        # PRECHN's two stripes reach the shared track.
        for x in (g[0], g[3]):
            gate_contact(cell, seam, [x], x, _reach(lv["PRECHN"], seam))
        if spec.mux > 1:
            _draw_mux_block(
                cell, spec, k, 0, prechn_gates, ysel_gates, prechn_way_gates
            )
            _draw_mux_block(
                cell, spec, k, 1, prechn_gates, ysel_gates, prechn_way_gates
            )
        if spec.sample:
            _draw_sample_latch(cell, spec, k, ck_gates, ckb_gates)
        if spec.keeper:
            # D on to the gates on the lines, from the BLL keeper's on the
            # left; the gates on VDD are SAMPLEB's.
            left, right = spec.keeper_gates(k)
            m2_track(cell, lv["D"], left[0] - PAD, c[2], vias=[left[0], right[0]])
            ckb_gates += [left[-1], right[-1]]
        if spec.register:
            _draw_register_latch(cell, spec, k, ck_gates, ckb_gates)

    x_pre = spec.prechn_x
    align = spec._latch_align_col
    m3_column(cell, x_pre, 0, height, vias=[lv["PRECHN"]])
    if spec.mux == 1:
        m2_track(
            cell, lv["PRECHN"], x_pre - PAD, max(prechn_gates) + PAD, vias=prechn_gates
        )
    else:
        bar_y = lv["D"] if spec.sample else lv["SA"]
        b_pre = align + (SAMPLE_LEAD_COLUMNS if spec.sample else 1)
        if spec.selective_precharge:
            prech_sell_gates: list[int] = []
            nand_out_xs: dict[int, int] = {}
            b_nand = b_pre + 4 + 4 * spec.mux
            for pair in range(spec.mux // 2):
                we, wo = 2 * pair, 2 * pair + 1
                xe, xo = _draw_prech_nand2_pair(
                    cell,
                    spec,
                    b_nand + 6 * pair,
                    we,
                    wo,
                    prech_sell_gates,
                    ysel_gates,
                )
                nand_out_xs[we] = xe
                nand_out_xs[wo] = xo
            p_in, p_out = spec.prechn_buf_fins
            pre_out_x = _draw_row_buffer(
                cell,
                spec,
                b_pre,
                x_pre,
                lv["PRECHN"],
                lv["DP"],
                in_fins=(p_in, p_in),
                out_fins=(p_out, p_out),
                bar_gates=prech_sell_gates,
            )
            m2_track(
                cell,
                lv["PRECHN"],
                pre_out_x - PAD,
                max(prechn_gates) + PAD,
                vias=prechn_gates,
            )
            for way in range(spec.mux):
                m2_track(
                    cell,
                    lv[f"PRECHN{way}"],
                    nand_out_xs[way] - PAD,
                    max(prechn_way_gates[way]) + PAD,
                    vias=prechn_way_gates[way],
                )
        else:
            p_in, _ = spec.prechn_buf_fins
            p_in_pair = (p_in, p_in) if spec.mux >= 4 else (spec.n_fins, spec.p_fins)
            pre_out_x = _draw_row_buffer(
                cell,
                spec,
                b_pre,
                x_pre,
                lv["PRECHN"],
                bar_y,
                in_fins=p_in_pair,
                out_fins=(spec.n_fins, spec.p_fins),
            )
            m2_track(
                cell,
                lv["PRECHN"],
                pre_out_x - PAD,
                max(prechn_gates) + PAD,
                vias=prechn_gates,
            )
        y_in, y_out = spec.ysel_buf_fins
        y_in_pair = (y_in, y_in) if spec.mux >= 4 else (spec.n_fins, spec.p_fins)
        y_out_pair = (y_out, y_out) if spec.mux >= 4 else (spec.n_fins, spec.p_fins)
        for way in range(spec.mux):
            x_ys = spec.ysel_x(way)
            y_ys = lv[f"YSEL{way}"]
            m3_column(cell, x_ys, 0, height, vias=[y_ys])
            ys_out_x = _draw_row_buffer(
                cell,
                spec,
                b_pre + 4 + 4 * way,
                x_ys,
                y_ys,
                bar_y,
                in_fins=y_in_pair,
                out_fins=y_out_pair,
            )
            m2_track(
                cell,
                y_ys,
                ys_out_x - PAD,
                max(ysel_gates[way]) + PAD,
                vias=ysel_gates[way],
            )
    if spec.sample:
        m2_track(
            cell,
            lv["CK"],
            spec.column_x[align + 4] - PAD,
            max(ck_gates) + PAD,
            vias=ck_gates,
        )
        m2_track(
            cell,
            lv["CKB"],
            spec.column_x[align + 2] - PAD,
            max(ckb_gates) + PAD,
            vias=ckb_gates,
        )

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin, metal, origin)
    box(cell, "BOUNDARY", 0, 0, width, height)
    if spec.evaluation_keeper:
        for k in range(spec.leaves):
            _draw_evaluation_keepers(cell, spec, k)
    return cell


def _sub_island(
    cell: Any,
    band: RowBand,
    columns: list[int],
    fins: int,
    contacted: list[int] | None = None,
) -> None:
    """One diffusion island of ``fins <= band.fins`` fins aligned to ``band``'s
    rail-facing ACTIVE edge, with SDT + LISD bars on ``contacted`` columns."""
    if fins >= band.fins:
        island(cell, band, columns, contacted=contacted)
        return
    xs = sorted(columns)
    act_lo, act_hi = band.active_span
    span = fins * FIN_PITCH
    lo, hi = (act_lo, act_lo + span) if band.rail_below else (act_hi - span, act_hi)
    box(cell, "ACTIVE", xs[0] - ISLAND_OVERHANG, lo, xs[-1] + ISLAND_OVERHANG, hi)
    half_sd = SD_BAR_WIDTH / 2
    y_v = via_y(band)
    for x in xs if contacted is None else sorted(contacted):
        box(cell, "SDT", x - half_sd, lo, x + half_sd, hi)
        box(
            cell,
            "LISD",
            x - half_sd,
            min(lo, y_v - HALF),
            x + half_sd,
            max(hi, y_v + HALF),
        )


def _draw_evaluation_keepers(cell: Any, spec: RomSenseRowSpec, k: int) -> None:
    """Two one-fin pFETs on each input. Q's M2 track is free inside the NAND."""
    p = spec.bands["p"]
    seam = spec.stack.seam_y(0)
    lv = spec.levels
    for outer, dx in ((0, -GATE_PITCH), (4, GATE_PITCH)):
        line = spec.leaf_x(k, outer)
        drain, mid, supply = (line + i * dx for i in (2, 3, 4))
        _sub_island(cell, p, [drain, mid, supply], 1, contacted=[drain, supply])
        supply_contact(cell, p, supply)
        sd_contact(cell, p, drain)
        landing(cell, p, drain)
        bl_gate = drain + dx // 2
        d_gate = mid + dx // 2
        for x, y in ((bl_gate, lv["Q"]), (d_gate, lv["D"])):
            gate_contact(cell, seam, [x], x, _reach(y, seam))
            square(cell, "V1", x, y)
        a, b = sorted((bl_gate, line))
        m2_track(cell, lv["Q"], a - PAD, b + PAD)
        square(cell, "V2", line, lv["Q"])
        m3_column(cell, drain, lv["Q"] - CAP, lv["p"] + PAD, vias=[lv["Q"]])
        # The ordinary D track already runs rightwards to the latch.
        if dx < 0:
            m2_track(cell, lv["D"], d_gate - PAD, spec.leaf_x(k, 2))


def _draw_keepers(cell: Any, spec: RomSenseRowSpec, k: int) -> None:
    """Leaf `k`'s p island with a keeper on each end (``mux == 1``).

    The island runs from the left keeper's supply to the right's, its
    stacks' inner nodes uncontacted.  Each keeper's gate on the line reaches
    the ``D`` track under the leaf, the rest the ``SAMPLEB`` track.
    """
    p = spec.bands["p"]
    seam = spec.stack.seam_y(0)
    s = spec.stack_depth
    columns = [spec.leaf_x(k, i) for i in range(-s, 5 + s)]
    inner = {spec.leaf_x(k, -i) for i in range(1, s)} | {
        spec.leaf_x(k, 4 + i) for i in range(1, s)
    }
    island(cell, p, columns, contacted=[x for x in columns if x not in inner])
    supply_contact(cell, p, columns[0])
    supply_contact(cell, p, columns[-1])
    lv = spec.levels
    for gates in spec.keeper_gates(k):
        gate_contact(cell, seam, gates[:-1], gates[0], _reach(lv["D"], seam))
        gate_contact(cell, seam, gates[-1:], gates[-1], _reach(lv["CKB"], seam))


def _draw_mux_keepers(cell: Any, spec: RomSenseRowSpec, k: int) -> None:
    """Separate 1-fin 2-stack post-mux keepers on ``SAL`` and ``SAR`` (``mux > 1``).

    Each keeper sits on its own 1-fin p island 1 column outside the central
    NAND2 leaf (columns ``-(s+2)..-2`` for ``SAL`` and ``6..(6+s)`` for ``SAR``),
    with its drain dropping on M3 straight onto the parallel ``SA``/``BLR``
    straps, its inner node uncontacted, and its gates wired to ``D`` and ``SAMPLEB``.
    """
    p = spec.bands["p"]
    seam = spec.stack.seam_y(0)
    lv = spec.levels
    s = spec.stack_depth
    left_cols = [spec.leaf_x(k, -2 - i) for i in range(s, -1, -1)]
    right_cols = [spec.leaf_x(k, 6 + i) for i in range(s + 1)]
    for cols, vdd_x, sa_x in (
        (left_cols, left_cols[0], left_cols[-1]),
        (right_cols, right_cols[-1], right_cols[0]),
    ):
        _sub_island(cell, p, cols, fins=1, contacted=[vdd_x, sa_x])
        supply_contact(cell, p, vdd_x)
        sd_contact(cell, p, sa_x)
        landing(cell, p, sa_x)
        m3_column(
            cell,
            sa_x,
            lv["SA"] - CAP,
            lv["p"] + PAD,
            vias=[lv["SA"], lv["BLR"]],
        )
    for gates in spec.keeper_gates(k):
        gate_contact(cell, seam, gates[:-1], gates[0], _reach(lv["D"], seam))
        gate_contact(cell, seam, gates[-1:], gates[-1], _reach(lv["CKB"], seam))


def _draw_mux_block(
    cell: Any,
    spec: RomSenseRowSpec,
    k: int,
    side: int,
    prechn_gates: list[int],
    ysel_gates: list[list[int]],
    prechn_way_gates: list[list[int]] | None = None,
) -> None:
    """One side's ``mux``-way precharge + NMOS pass-mux block for leaf ``k``.

    ``side=0`` sits left of the central NAND2 leaf (``BLL<k_0..M-1>`` -> ``SAL``
    at ``c0``); ``side=1`` sits right of it (``BLR<k_0..M-1>`` -> ``SAR`` at
    ``c4``).  Every p and n island gap is 1 column (92 nm == ACTIVE.S.2A) with
    zero seam gate cuts.
    """
    n, p = spec.bands["n"], spec.bands["p"]
    lv = spec.levels
    seam = spec.stack.seam_y(0)
    top = spec.height - M3_EDGE
    m = [spec.mux_x(k, side, i) for i in range(spec.mux_block_columns)]
    pre_reach = _reach(lv["PRECHN"], seam)
    sel = spec.selective_precharge

    # Leftmost p island: m[0:2], VDD at m[0], PRECHN gate g0 (way 0).
    _sub_island(cell, p, m[0:2], spec.mux_p_fins)
    supply_contact(cell, p, m[0])
    g0 = m[0] + GATE_PITCH // 2
    if sel:
        assert prechn_way_gates is not None
        gate_contact(cell, seam, [g0], g0, _reach(lv["PRECHN0"], seam))
        prechn_way_gates[0].append(g0)
    else:
        gate_contact(cell, seam, [g0], g0, pre_reach)
        prechn_gates.append(g0)
    # Interior shared-VDD p islands at c = 4, 8, ..., 2*mux - 4 (empty for mux=2).
    for c in range(4, 2 * spec.mux, 4):
        _sub_island(cell, p, m[c - 1 : c + 2], spec.mux_p_fins)
        supply_contact(cell, p, m[c])
        gl = m[c - 1] + GATE_PITCH // 2
        gr = m[c] + GATE_PITCH // 2
        if sel:
            assert prechn_way_gates is not None
            way_l = c // 2 - 1
            way_r = c // 2
            gate_contact(cell, seam, [gl], gl, _reach(lv[f"PRECHN{way_l}"], seam))
            prechn_way_gates[way_l].append(gl)
            gate_contact(cell, seam, [gr], gr, _reach(lv[f"PRECHN{way_r}"], seam))
            prechn_way_gates[way_r].append(gr)
        else:
            gate_contact(cell, seam, [gl, gr], gl, pre_reach)
            prechn_gates.append(gl)
    # Rightmost p island: m[2*mux-1 : 2*mux+1], VDD at m[2*mux], PRECHN gate (way mux-1).
    last = 2 * spec.mux
    _sub_island(cell, p, m[last - 1 : last + 1], spec.mux_p_fins)
    supply_contact(cell, p, m[last])
    glast = m[last - 1] + GATE_PITCH // 2
    if sel:
        assert prechn_way_gates is not None
        gate_contact(
            cell, seam, [glast], glast, _reach(lv[f"PRECHN{spec.mux - 1}"], seam)
        )
        prechn_way_gates[spec.mux - 1].append(glast)
    else:
        gate_contact(cell, seam, [glast], glast, pre_reach)
        prechn_gates.append(glast)

    sa_cols: list[int] = []
    for pair in range(0, spec.mux, 2):
        base = 2 * pair
        _sub_island(cell, n, m[base + 1 : base + 4], spec.mux_n_fins)
        for bx in (m[base + 1], m[base + 3]):
            _pad(cell, p, bx)
            _pad(cell, n, bx)
            m3_column(cell, bx, M3_EDGE, top)
        sa_x = m[base + 2]
        _pad(cell, n, sa_x)
        m3_column(
            cell, sa_x, lv["n"] - PAD, lv["BLR"] + CAP, vias=[lv["SA"], lv["BLR"]]
        )
        sa_cols.append(sa_x)
        for offset, way in ((1, pair), (2, pair + 1)):
            gy = m[base + offset] + GATE_PITCH // 2
            gate_contact(cell, seam, [gy], gy, _reach(lv[f"YSEL{way}"], seam))
            ysel_gates[way].append(gy)

    c_target = spec.leaf_x(k, 0 if side == 0 else 4)
    g_target = spec.gate_x(k, 1 if side == 0 else 2)
    if side == 0:
        # SAL taps g1 directly on lv["SA"] and runs a parallel strap on lv["BLR"]
        # to c0 (keeping 101 nm clearance from g2 on lv["BLR"] and c4 on lv["SA"]).
        m2_track(
            cell,
            lv["SA"],
            min(*sa_cols, g_target) - PAD,
            max(*sa_cols, g_target) + PAD,
            vias=[g_target],
        )
        m2_track(
            cell,
            lv["BLR"],
            min(*sa_cols, c_target) - PAD,
            max(*sa_cols, c_target) + PAD,
        )
    else:
        # SAR taps g2 directly on lv["BLR"] and runs a parallel strap on lv["SA"]
        # to c4.
        m2_track(
            cell,
            lv["SA"],
            min(*sa_cols, c_target) - PAD,
            max(*sa_cols, c_target) + PAD,
        )
        m2_track(
            cell,
            lv["BLR"],
            min(*sa_cols, g_target) - PAD,
            max(*sa_cols, g_target) + PAD,
            vias=[g_target],
        )


def _pad(cell: Any, band: RowBand, x: int) -> None:
    """A drain's M1 pad and a standing via stack to M3."""
    y = sd_contact(cell, band, x)
    stack_to_m3(cell, x, y)


def _stepped_island(
    cell: Any,
    band: RowBand,
    cols: list[int],
    split_idx: int,
    left_fins: int,
    right_fins: int,
) -> None:
    """One diffusion island stepping from ``left_fins`` on ``cols[:split_idx+1]``
    to ``right_fins`` on ``cols[split_idx:]`` (aligned to ``band``'s rail edge)."""
    if left_fins == right_fins:
        _sub_island(cell, band, cols, left_fins)
        return
    act_lo, act_hi = band.active_span
    span_l = min(left_fins, band.fins) * FIN_PITCH
    span_r = min(right_fins, band.fins) * FIN_PITCH
    lo_l, hi_l = (
        (act_lo, act_lo + span_l) if band.rail_below else (act_hi - span_l, act_hi)
    )
    lo_r, hi_r = (
        (act_lo, act_lo + span_r) if band.rail_below else (act_hi - span_r, act_hi)
    )
    box(
        cell,
        "ACTIVE",
        cols[0] - ISLAND_OVERHANG,
        lo_l,
        cols[split_idx] + ISLAND_OVERHANG,
        hi_l,
    )
    box(
        cell,
        "ACTIVE",
        cols[split_idx] - ISLAND_OVERHANG,
        lo_r,
        cols[-1] + ISLAND_OVERHANG,
        hi_r,
    )
    half_sd = SD_BAR_WIDTH / 2
    y_v = via_y(band)
    for i, x in enumerate(cols):
        if i < split_idx:
            lo, hi = lo_l, hi_l
        elif i > split_idx:
            lo, hi = lo_r, hi_r
        else:
            lo, hi = min(lo_l, lo_r), max(hi_l, hi_r)
        box(cell, "SDT", x - half_sd, lo, x + half_sd, hi)
        box(
            cell,
            "LISD",
            x - half_sd,
            min(lo, y_v - HALF),
            x + half_sd,
            max(hi, y_v + HALF),
        )


def _tapered_buffer_island(
    cell: Any,
    band: RowBand,
    cols: list[int],
    in_fins: int,
    out_fins: int,
) -> None:
    """Two-inverter island on 3 columns ``[out1, supply, out2]`` with stepped
    ACTIVE ``in_fins`` on Stage 1 and ``out_fins`` on Stage 2 (0% area bloat)."""
    _stepped_island(cell, band, cols, 1, in_fins, out_fins)


def _draw_row_buffer(
    cell: Any,
    spec: RomSenseRowSpec,
    col0: int,
    in_x: int,
    in_y: int,
    bar_y: int,
    *,
    in_fins: tuple[int, int] | None = None,
    out_fins: tuple[int, int] | None = None,
    bar_gates: list[int] | None = None,
) -> int:
    """Two-inverter per-row buffer on columns ``col0..col0+2``; returns output M3 X.

    Input arrives from ``in_x`` on M2 level ``in_y`` into inverter 1 (``g_in``),
    the intermediate inverted net hops on M2 level ``bar_y`` to inverter 2
    (``g_out``), and the buffered local output leaves ``cx[col0 + 2]`` on
    ``in_y`` (47 nm right of ``g_in + PAD``).
    """
    n, p = spec.bands["n"], spec.bands["p"]
    lv = spec.levels
    seam = spec.stack.seam_y(0)
    cx = spec.column_x
    in_n, in_p = in_fins or (spec.n_fins, spec.p_fins)
    out_n, out_p = out_fins or (spec.n_fins, spec.p_fins)
    _tapered_buffer_island(cell, p, cx[col0 : col0 + 3], in_p, out_p)
    _tapered_buffer_island(cell, n, cx[col0 : col0 + 3], in_n, out_n)
    supply_contact(cell, p, cx[col0 + 1])
    supply_contact(cell, n, cx[col0 + 1])
    for x in (cx[col0], cx[col0 + 2]):
        _pad(cell, p, x)
        _pad(cell, n, x)
    g_in = cx[col0] + GATE_PITCH // 2
    g_out = cx[col0 + 1] + GATE_PITCH // 2
    gate_contact(cell, seam, [g_in], g_in, _reach(in_y, seam))
    gate_contact(cell, seam, [g_out], g_out, _reach(bar_y, seam))
    m3_column(cell, cx[col0], lv["n"] - PAD, lv["p"] + PAD, vias=[bar_y])
    m3_column(cell, cx[col0 + 2], lv["n"] - PAD, lv["p"] + PAD, vias=[in_y])
    m2_track(cell, in_y, in_x - PAD, g_in + PAD, vias=[g_in])
    if bar_gates:
        all_bar = [g_out, *bar_gates]
        m2_track(cell, bar_y, cx[col0] - PAD, max(all_bar) + PAD, vias=all_bar)
    else:
        m2_track(cell, bar_y, cx[col0] - PAD, g_out + PAD, vias=[g_out])
    return cx[col0 + 2]


def _draw_prech_nand2_pair(
    cell: Any,
    spec: RomSenseRowSpec,
    col0: int,
    way_e: int,
    way_o: int,
    prech_sell_gates: list[int],
    ysel_gates: list[list[int]],
) -> tuple[int, int]:
    """Paired two-way ``NAND2`` island on columns ``col0..col0+4`` (+1 gap col).

    Computes ``PRECHNL<way_e> = NAND2(PRECH_SELL, YSELL<way_e>)`` and
    ``PRECHNL<way_o> = NAND2(PRECH_SELL, YSELL<way_o>)`` with zero seam cuts::

        p band   VDD -PRECH_SELL- PRECHNL<e> -YSELL<e>- VDD -YSELL<o>- PRECHNL<o> -PRECH_SELL- VDD
        n band   PRECHNL<e> -PRECH_SELL- PN<e> -YSELL<e>- VSS -YSELL<o>- PN<o> -PRECH_SELL- PRECHNL<o>
        column    c0              c1                      c2             c3                    c4

    Returns ``(c1, c3)``, the M3 output columns dropping ``PRECHNL<way_e>`` and
    ``PRECHNL<way_o>`` onto ``lv[f"PRECHN{w}"]``.
    """
    n, p = spec.bands["n"], spec.bands["p"]
    lv = spec.levels
    seam = spec.stack.seam_y(0)
    c = spec.column_x[col0 : col0 + 5]
    g = [x + GATE_PITCH // 2 for x in c[:4]]
    nand_n, nand_p = spec.prech_nand_fins

    _sub_island(cell, p, c, nand_p)
    _sub_island(cell, n, c, nand_n, contacted=[c[0], c[2], c[4]])
    for x in (c[0], c[2], c[4]):
        supply_contact(cell, p, x)
    supply_contact(cell, n, c[2])

    # Even way output PRECHNL<way_e>: p drain at c[1], n drain at c[0] joined on lv["n"].
    sd_contact(cell, p, c[1])
    landing(cell, p, c[1])
    sd_contact(cell, n, c[0])
    m2_track(cell, lv["n"], c[0] - PAD, c[1] + PAD, vias=[c[0]])
    m3_column(
        cell,
        c[1],
        lv["n"] - CAP,
        lv["p"] + CAP,
        vias=[lv["n"], lv[f"PRECHN{way_e}"]],
    )

    # Odd way output PRECHNL<way_o>: p drain at c[3], n drain at c[4] joined on lv["n"].
    sd_contact(cell, p, c[3])
    landing(cell, p, c[3])
    sd_contact(cell, n, c[4])
    m2_track(cell, lv["n"], c[3] - PAD, c[4] + PAD, vias=[c[4]])
    m3_column(
        cell,
        c[3],
        lv["n"] - CAP,
        lv["p"] + CAP,
        vias=[lv["n"], lv[f"PRECHN{way_o}"]],
    )

    # Gates: g[0], g[3] = PRECH_SELL on lv["DP"]; g[1] = YSELL<way_e>, g[2] = YSELL<way_o>.
    dp_reach = _reach(lv["DP"], seam)
    for gx in (g[0], g[3]):
        gate_contact(cell, seam, [gx], gx, dp_reach)
        prech_sell_gates.append(gx)
    gate_contact(cell, seam, [g[1]], g[1], _reach(lv[f"YSEL{way_e}"], seam))
    ysel_gates[way_e].append(g[1])
    gate_contact(cell, seam, [g[2]], g[2], _reach(lv[f"YSEL{way_o}"], seam))
    ysel_gates[way_o].append(g[2])
    return c[1], c[3]


def _draw_sample_lead(cell: Any, spec: RomSenseRowSpec) -> tuple[list[int], list[int]]:
    """``SAMPLE``'s column and the row's two inverters; returns the gates of each track.

    ``SAMPLE`` is the full-height M3 column immediately right of the latch
    alignment column (``_latch_align_col``), which stacked rows share, and its
    own short piece of the ``SAMPLE`` level takes it to the first inverter.
    That inverter's output is column ``align + 2``, on the ``SAMPLEB`` track;
    the second's gate is on that track and its output is column ``align + 4``,
    where the row's copy of ``SAMPLE`` starts.  Both share the supply at
    column ``align + 3``.
    """
    n, p = spec.bands["n"], spec.bands["p"]
    lv = spec.levels
    seam = spec.stack.seam_y(0)
    align = spec._latch_align_col
    cx = spec.column_x
    s_in, _ = spec.sample_buf_fins
    s_in_p = s_in if spec.mux >= 4 else spec.p_fins
    s_in_n = s_in if spec.mux >= 4 else spec.n_fins
    _tapered_buffer_island(cell, p, cx[align + 2 : align + 5], s_in_p, spec.p_fins)
    _tapered_buffer_island(cell, n, cx[align + 2 : align + 5], s_in_n, spec.n_fins)
    supply_contact(cell, p, cx[align + 3])
    supply_contact(cell, n, cx[align + 3])
    for x in (cx[align + 2], cx[align + 4]):
        _pad(cell, p, x)
        _pad(cell, n, x)
    g_in = cx[align + 2] + GATE_PITCH // 2
    g_out = cx[align + 3] + GATE_PITCH // 2
    gate_contact(cell, seam, [g_in], g_in, _reach(lv["CK"], seam))
    gate_contact(cell, seam, [g_out], g_out, _reach(lv["CKB"], seam))
    m3_column(cell, cx[align + 2], lv["n"] - PAD, lv["p"] + PAD, vias=[lv["CKB"]])
    m3_column(cell, cx[align + 4], lv["n"] - PAD, lv["p"] + PAD, vias=[lv["CK"]])
    m3_column(cell, spec.sample_x, 0, spec.height, vias=[lv["CK"]])
    m2_track(cell, lv["CK"], spec.sample_x - PAD, g_in + PAD, vias=[g_in])
    return [], [g_out]


def _reach(level: int, seam: int) -> int:
    """Where a gate bar from the seam ends to land a V1 on `level`."""
    return level - CAP if level < seam else level + CAP


def _draw_latch(
    cell: Any,
    spec: RomSenseRowSpec,
    c: list[int],
    levels: dict[str, int],
    gates: tuple[list[int], list[int]],
) -> None:
    """One TG latch on columns `c`, its roles on `levels`.

    ``D`` and ``DP`` take the input to the n drain at l2 and the p drain at
    l4 from wherever their tracks start; ``Q``'s track joins the p drain at
    l2 to the n drain at l4.  The stripe at l2-l3 goes to the ``CK`` track
    and the one at l3-l4 to ``CKB``: `gates` collects them.
    """
    n, p = spec.bands["n"], spec.bands["p"]
    lv = {**spec.levels, **levels}
    seam = spec.stack.seam_y(0)
    g = [x + GATE_PITCH // 2 for x in c[:6]]
    inv_n, inv_p = spec.latch_inv_fins
    tg_n, tg_p = spec.latch_tg_fins
    # p band: c[0..2] = MPI/MPO inverters (inv_p), c[2..4] = MPF/MPT TG (tg_p).
    # n band: c[2..4] = MNT/MNF TG (tg_n), c[4..6] = MNO/MNI inverters (inv_n).
    _stepped_island(cell, p, c[0:5], 2, inv_p, tg_p)
    _stepped_island(cell, n, c[2:7], 2, tg_n, inv_n)
    supply_contact(cell, p, c[1])
    supply_contact(cell, n, c[5])
    for x in (c[0], c[2], c[3], c[4]):
        _pad(cell, p, x)
    for x in (c[2], c[3], c[4], c[6]):
        _pad(cell, n, x)
    # The input's n drain on l2's lower M3, its p drain on l4's upper.
    m3_column(cell, c[2], lv["n"] - PAD, lv["D"] + CAP, vias=[lv["D"]])
    m3_column(cell, c[4], lv["DP"] - CAP, lv["p"] + PAD, vias=[lv["DP"]])
    # Q: the p drain on l2's M3, the n drain on l4's lower M3, one track.
    m3_column(cell, c[2], lv["Q"] - CAP, lv["p"] + PAD, vias=[lv["Q"]])
    m3_column(cell, c[4], lv["n"] - PAD, lv["Q"] + CAP, vias=[lv["Q"]])
    m2_track(cell, lv["Q"], c[2] - PAD, c[4] + PAD)
    # X: l3's M3 and the two inverter gates on one track.
    m3_column(cell, c[3], lv["n"] - PAD, lv["p"] + PAD, vias=[lv["X"]])
    for x in (g[0], g[5]):
        gate_contact(cell, seam, [x], x, _reach(lv["X"], seam))
    m2_track(cell, lv["X"], g[0] - PAD, g[5] + PAD, vias=[g[0], g[5]])
    # Y: l0's upper M3 and l6's lower, and the output inverter's gates.
    m3_column(cell, c[0], lv["Y"] - CAP, lv["p"] + PAD, vias=[lv["Y"]])
    m3_column(cell, c[6], lv["n"] - PAD, lv["Y"] + CAP, vias=[lv["Y"]])
    for x in (g[1], g[4]):
        gate_contact(cell, seam, [x], x, _reach(lv["Y"], seam))
    m2_track(cell, lv["Y"], c[0] - PAD, c[6] + PAD, vias=[g[1], g[4]])
    # The clocks.
    gate_contact(cell, seam, [g[2]], g[2], _reach(lv["CK"], seam))
    gate_contact(cell, seam, [g[3]], g[3], _reach(lv["CKB"], seam))
    gates[0].append(g[2])
    gates[1].append(g[3])


def _draw_sample_latch(
    cell: Any,
    spec: RomSenseRowSpec,
    k: int,
    ck_gates: list[int],
    ckb_gates: list[int],
) -> None:
    """Leaf `k`'s sample latch, with ``D`` arriving on its two tracks.

    With ``register`` its ``Y`` and ``X`` trade levels (see the module) and
    its ``Q`` track runs on to the register latch's jog.
    """
    lv = spec.levels
    c = [spec.latch_x(k, i) for i in range(SAMPLE_LATCH_COLUMNS)]
    swap = {"Y": lv["X"], "X": lv["Y"]} if spec.register else {}
    _draw_latch(cell, spec, c, swap, (ck_gates, ckb_gates))
    # D from the leaf's c2 to l2 and, as DP, to l4.
    m2_track(cell, lv["D"], spec.leaf_x(k, 2) - PAD, c[2] + PAD)
    m2_track(cell, lv["DP"], spec.leaf_x(k, 2) - PAD, c[4] + PAD)
    if spec.register:
        m2_track(cell, lv["Q"], c[4] - PAD, spec.register_x(k, 0) + PAD)


def _draw_register_latch(
    cell: Any,
    spec: RomSenseRowSpec,
    k: int,
    ck_gates: list[int],
    ckb_gates: list[int],
) -> None:
    """Leaf `k`'s register latch: the sample latch with its clocks swapped.

    ``LQ`` arrives on the ``Q`` track at l0, where a jog under l0's own ``Y``
    column takes it down to ``D`` and up to ``DP``.  Its own ``Q`` keeps the
    ``Q`` track, from l2 on.
    """
    lv = spec.levels
    c = [spec.register_x(k, i) for i in range(SAMPLE_LATCH_COLUMNS)]
    clocks = {"CK": lv["CKB"], "CKB": lv["CK"]}
    _draw_latch(cell, spec, c, clocks, (ckb_gates, ck_gates))
    m3_column(
        cell, c[0], lv["D"] - CAP, lv["DP"] + CAP, vias=[lv["D"], lv["Q"], lv["DP"]]
    )
    m2_track(cell, lv["D"], c[0] - PAD, c[2] + PAD)
    m2_track(cell, lv["DP"], c[0] - PAD, c[4] + PAD)


def main(argv: list[str] | None = None) -> None:
    """Write a read-leaf row GDS: ``asap7-rom-sense --leaves 4``."""
    args = parse_spec(
        RomSenseRowSpec,
        argv,
        description="Generate a row of ASAP7 NOR ROM read leaves: prechargers and NAND2 sensors.",
    )
    spec = args.spec
    cell, out = write_gds(lambda lib: build_rom_sense_row(spec, lib=lib), args.out)
    print(f"✓ {cell.name}: {spec.width} x {spec.height} nm -> {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
