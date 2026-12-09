"""Static master-slave walking-1 shift register rows for sequential-wordline NOR ROMs.

A sequential-wordline NOR ROM replaces its address latches and binary
predecoder with hierarchical one-hot walking-1 shift rings:

* A compact center-lane ring (``stages=8`` for ``FINE<0..7>``, and optionally
  ``stages=mux`` for ``YSEL<0..mux-1>``) abutting the self-timed sequential
  controller in the bottom gap;
* An array-wide coarse ring (``G = wl_words // 8`` stages, split symmetrically
  across the left and right halves at the exact 12-CPP / 648 nm wordline-group
  pitch) sitting directly above the decoder (``banks=1``) or above the top
  array (``banks=2``).

Each shift stage stacks its **Master** latch on Row 0 (unflipped, n below p,
clocked by ``P1`` / ``P1B``) directly under its **Slave** latch on Row 1
(flipped, p below n, sharing the middle VDD rail, clocked by ``P2`` / ``P2B``).
Both rows share an active-low asynchronous reset ``RSTN``:

* Master (every stage) and Slave (stages ``k > 0``) use a 10-transistor
  **reset-0** static transmission-gate latch (9 columns ``c[0..8]``):
  ``INV1`` is replaced by ``NAND2(X, RSTN) -> Y``, forcing ``Y=1, Q=0``
  whenever ``RSTN=0`` (with ``P1=P2=0`` so the input TG is off and the
  feedback TG closes with zero contention)::

      p band: VDD -[RSTN]- Y -[X]- VDD -[Y]- Q -[CK]- X -[CKB]- D
      n band:                                D -[CK]- X -[CKB]- Q -[Y]- VSS -[RSTN]- N -[X]- Y
      col:     0           1        2        3        4         5        6            7        8

* Slave stage ``k == 0`` (the walking-1 seed) uses a 10-transistor **set-1**
  static transmission-gate latch in the exact same 9-column footprint:
  ``INV2`` is replaced by ``NAND2(Y, RSTN) -> Q``, forcing ``Q=1, Y=0``
  whenever ``RSTN=0``::

      p band:              Q -[RSTN]- VDD -[Y]- Q -[CK]- X -[CKB]- D  (gap)   VDD -[X]- Y
      n band:                                   D -[CK]- X -[CKB]- Q -[Y]- N -[RSTN]- VSS -[X]- Y
      col:     0           1           2        3        4         5        6            7        8

Shifting Master right by +3 columns relative to Slave inside each stage slot
aligns every inter-latch connection on straight vertical M3 columns:

* ``slot + 3``: Slave ``c[3]`` (``p:Q`` at bottom of Row 1) drops straight down
  through Master's M3-free ``c[0]`` to ``y = 0`` (used by the coarse ring).
* ``slot + 5``: Slave ``c[5]`` (``n:Q`` at top of Row 1) rises to the M4 ring
  interconnect and the top edge (``Q<k>``).
* ``slot + 6``: Master ``c[3]`` (``p:M`` at top of Row 0) rises straight into
  Slave ``c[6]`` (``D_slave``) with zero horizontal routing; for stage ``0``
  this column optionally continues to the top edge as ``M<0>``, providing a
  race-free latched carry of ``Q<N-1>`` throughout the ``P2`` pulse.
* ``slot + 9``: Master ``c[6]`` (``D_master``) rises through Row 1's empty
  filler column to receive ``Q<k-1>`` from the 3-track M4 ring channel.

All coordinates are in nanometres.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from ..layout.rules import M4_PITCH, M4_WIDTH, M4_X_GRID, TRACK_PITCH, V3_M4_ENCLOSURE
from .cli import parse_spec, write_gds
from .finfet import SELECT_X_ENC
from .rom_latch import LANDING_CLEAR, M3_EDGE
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
    m2_track,
    m3_column,
    sd_contact,
    stack_to_m3,
    supply_contact,
    via_y,
)

__all__ = [
    "SHIFT_BAND_HEIGHT",
    "SHIFT_LATCH_COLUMNS",
    "SHIFT_STAGE_CPP",
    "RomShiftRowSpec",
    "build_rom_shift_row",
]

#: Columns occupied by one resettable/settable TG latch (c[0..8]).
SHIFT_LATCH_COLUMNS = 9
#: Master row X-offset in columns relative to Slave row inside each stage slot.
MASTER_COL_SHIFT = 3
#: Default stage pitch in CPP for compact center-lane rings (1 empty col gap).
SHIFT_STAGE_CPP = 10
#: Default band height (n, p) in nm giving 8 M2 levels per row (540 nm/row).
SHIFT_BAND_HEIGHT = (270, 270)
#: Eight M2 track names from n-band to p-band on unflipped Row 0 (mirrored on Row 1).
_LEVEL_NAMES = ("CKB", "RSTN", "D", "CK", "Q", "X", "DP", "Y")
#: M4 alignment grid and half-width matching rom_decoder.py.
_HALF_M4 = M4_WIDTH // 2
_M4_TRACK_OFFSET = _HALF_M4
#: Columns past the last stage that hold the ``P1B`` / ``P2B`` return taps: an
#: empty one, then one tap column each.
RETURN_COLUMNS = 3
#: Lowest local Y of Row 0's ``P1B`` return track; ``P2B``'s runs 96 nm above.
_RETURN_Y_LO = 228
_SEGMENT_GRID = 2 * M4_X_GRID  # 48 nm
_SEGMENT_END = HALF + V3_M4_ENCLOSURE  # 20 nm
#: An M3 stub at least this long has long edges (M3.S.1) and its area.
_MIN_STUB = 2 * TRACK_PITCH


def _m4_snap(xs: list[int]) -> tuple[int, int]:
    x0 = (min(xs) - _SEGMENT_END) // _SEGMENT_GRID * _SEGMENT_GRID
    x1 = -(-(max(xs) + _SEGMENT_END) // _SEGMENT_GRID) * _SEGMENT_GRID
    return x0, x1


@dataclass(frozen=True)
class RomShiftRowSpec:
    """Two abutting rows (Row 0 Master, Row 1 Slave) of a static walking-1 ring.

    Args:
        stages: number of shift stages ``0 .. stages - 1`` (``>= 2``).
        stage_cpp: column pitch per stage (``>= 10``; ``10`` for compact
            center-lane rings, ``12`` for 8-wordline coarse groups).
        stage_columns: optional explicit starting column index for each stage
            (e.g. to span a center lane between left and right array halves);
            must have length ``stages`` with adjacent spacing ``>= 10``.
        total_columns: optional explicit total column count (must exceed the
            rightmost occupied feature).
        lead_column: column index where the clock/reset input block starts
            (defaults to ``0``; can be placed in the center lane for wide
            split-half coarse rings).
        clk_fingers: finger count for the local ``P1B = !P1`` and ``P2B = !P2``
            clock inverters (``>= 1``).
        n_fins: fins of every nFET.
        p_fins: fins of every pFET.
        band_height: ``(n_band, p_band)`` in nm (default ``(270, 270)``).
        vt: threshold flavor of every device.
        ring: if True, wire ``Q<k> -> D<k+1>`` and wrap ``Q<stages-1> -> D<0>``
            on internal M4 tracks.
        set_stage: stage index whose Slave sets to ``1`` on ``RSTN=0``
            (default ``0``; ``None`` resets all stages to ``0``).
        export_m0: expose ``M<0>`` (stage 0's Master output, latched copy of
            ``Q<stages-1>`` during ``P1``) as a top-edge M3 pin.
        bottom_q_pins: extend each stage's Slave ``Q<k>`` down through Row 0's
            empty ``c[0]`` to ``y = 0`` (used by the coarse ring).
        return_clk_pins: carry the local ``P1B`` and ``P2B`` from the right
            end of their tracks, past the last stage, back along Row 0 on M4
            to bottom-edge M3 pins ``P1B`` and ``P2B`` in the lead block, so a
            controller can see when the far end has switched (the coarse
            ring).  The right arm must be the longer one.  Adds
            `RETURN_COLUMNS` columns.
        clk_straps: run an M4 strap over each of the four clock tracks
            (``P1``, ``P1B``, ``P2``, ``P2B``), tied down at the columns that
            carry no M3 (`strap_tie_cols`) and at the track's driver, to cut
            the resistance of a long row's clocks (the coarse ring).
        m4_y_origin: absolute Y coordinate where this cell will be placed, used
            to snap internal M4 ring tracks onto the absolute ``12 + 48k`` grid.
        prefix: output pin prefix (e.g. ``"Q"``, ``"FINE"``, ``"YSEL"``, ``"COARSE"``).
    """

    stages: int = 8
    stage_cpp: int = SHIFT_STAGE_CPP
    stage_columns: tuple[int, ...] | None = None
    total_columns: int | None = None
    lead_column: int = 0
    clk_fingers: int = 2
    n_fins: int = 4
    p_fins: int = 4
    band_height: tuple[int, int] = SHIFT_BAND_HEIGHT
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    ring: bool = True
    set_stage: int | None = 0
    export_m0: bool = True
    bottom_q_pins: bool = False
    bottom_clk_pins: bool = False
    return_clk_pins: bool = False
    clk_straps: bool = False
    well_tap_columns: tuple[int, ...] = ()
    m4_y_origin: int = 0
    prefix: str = "Q"

    def __post_init__(self) -> None:
        object.__setattr__(self, "band_height", tuple(self.band_height))
        object.__setattr__(self, "well_tap_columns", tuple(self.well_tap_columns))
        if isinstance(self.stages, bool) or not isinstance(self.stages, int):
            raise TypeError(f"stages must be an integer, got {self.stages!r}")
        if self.stages < 2:
            raise ValueError(f"stages must be >= 2, got {self.stages}")
        if isinstance(self.stage_cpp, bool) or not isinstance(self.stage_cpp, int):
            raise TypeError(f"stage_cpp must be an integer, got {self.stage_cpp!r}")
        if self.stage_cpp < SHIFT_STAGE_CPP:
            raise ValueError(
                f"stage_cpp must be >= {SHIFT_STAGE_CPP}, got {self.stage_cpp}"
            )
        if isinstance(self.clk_fingers, bool) or not isinstance(self.clk_fingers, int):
            raise TypeError(f"clk_fingers must be an integer, got {self.clk_fingers!r}")
        if self.clk_fingers < 1:
            raise ValueError(f"clk_fingers must be >= 1, got {self.clk_fingers}")
        if self.set_stage is not None and not (0 <= self.set_stage < self.stages):
            raise ValueError(
                f"set_stage must be in 0..{self.stages - 1} or None, got {self.set_stage}"
            )
        if self.stage_columns is not None:
            cols = tuple(self.stage_columns)
            object.__setattr__(self, "stage_columns", cols)
            if len(cols) != self.stages:
                raise ValueError(
                    f"stage_columns length {len(cols)} != stages {self.stages}"
                )
            for a, b in zip(cols, cols[1:]):
                if b - a < SHIFT_STAGE_CPP:
                    raise ValueError(
                        f"stage_columns spacing {b - a} < {SHIFT_STAGE_CPP}"
                    )
        lv = self.row_levels(0)
        if lv["Y"] > lv["p"] - LANDING_CLEAR:
            raise ValueError(
                f"bands of {self.band_height} nm leave {lv['p'] - lv['n']} nm between "
                f"the via rows; eight M2 levels need {2 * LANDING_CLEAR + 7 * 36}"
            )
        if self.return_clk_pins:
            if self.clk_fingers < 2:
                raise ValueError("return_clk_pins needs clk_fingers >= 2")
            inv_x = self.column_x(self.inv_start_col + 1)
            left = inv_x - self.column_x(self.stage_start_col(0))
            right = self.column_x(self.last_stage_end) - inv_x
            if left > right:
                raise ValueError(
                    f"return_clk_pins taps the right end, but the left arm "
                    f"({left} nm) is longer than the right ({right} nm)"
                )
        if self.clk_straps:
            ys = self.strap_m4_ys
            if ys["P1"] - _HALF_M4 < 0:
                raise ValueError(f"the P1 strap at y={ys['P1']} leaves the row")
            above = self.return_m4_ys["P2B"] + 2 * M4_PITCH
            if ys["P2B"] < above:
                raise ValueError(
                    f"the P2B strap at y={ys['P2B']} is within a track of the "
                    f"P2B return at y={above - 2 * M4_PITCH}"
                )
        # Validate no overlap between lead block and any stage.
        lead_lo = self.lead_column
        lead_hi = self.lead_column + self.lead_width_cols - 1
        for k in range(self.stages):
            s_lo = self.stage_start_col(k)
            s_hi = s_lo + MASTER_COL_SHIFT + SHIFT_LATCH_COLUMNS - 1
            if not (lead_hi + 2 <= s_lo or s_hi + 2 <= lead_lo):
                raise ValueError(
                    f"lead block cols {lead_lo}..{lead_hi} overlaps stage {k} "
                    f"cols {s_lo}..{s_hi}"
                )

    # ── Rows & Levels ─────────────────────────────────────────────────────────
    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=((self.n_fins, self.p_fins), (self.n_fins, self.p_fins)),
            vt=self.vt,
            band_height=self.band_height,
        )

    def row_bands(self, row: int) -> dict[str, RowBand]:
        return {b.flavor: b for b in self.stack.bands() if b.row == row}

    @property
    def bands(self) -> dict[str, RowBand]:
        return self.row_bands(0)

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    def row_levels(self, row: int) -> dict[str, int]:
        rb = self.row_bands(row)
        y_n, y_p = via_y(rb["n"]), via_y(rb["p"])
        lo = min(y_n, y_p)
        first = lo + LANDING_CLEAR
        names = _LEVEL_NAMES[::-1] if row % 2 else _LEVEL_NAMES
        return {"n": y_n, **{k: first + 36 * i for i, k in enumerate(names)}, "p": y_p}

    # ── Columns ───────────────────────────────────────────────────────────────
    @property
    def lead_width_cols(self) -> int:
        """Columns occupied by the clock/reset block: RSTN, P1, INV(clk_fingers), P2."""
        # col+0: RSTN M3, col+1: P1 M3, col+2..2+clk_fingers: INV (clk_fingers+1 cols),
        # col+3+clk_fingers: P2 M3 (1 col clear of INV island? Wait: INV ends at 2+clk_fingers,
        # P2 is an M3-only column with no diffusion, so col+3+clk_fingers is clear).
        return 4 + self.clk_fingers

    @property
    def rstn_col(self) -> int:
        return self.lead_column

    @property
    def p1_col(self) -> int:
        return self.lead_column + 1

    @property
    def inv_start_col(self) -> int:
        return self.lead_column + 2

    @property
    def p2_col(self) -> int:
        return self.lead_column + 3 + self.clk_fingers

    def stage_start_col(self, stage: int) -> int:
        if self.stage_columns is not None:
            return self.stage_columns[stage]
        # Leave 2 empty columns after lead block for ACTIVE.S.2A clearance.
        return self.lead_column + self.lead_width_cols + 1 + stage * self.stage_cpp

    @property
    def last_stage_end(self) -> int:
        """The first column past every stage."""
        return max(
            self.stage_start_col(k) + MASTER_COL_SHIFT + SHIFT_LATCH_COLUMNS
            for k in range(self.stages)
        )

    @property
    def columns(self) -> int:
        last_stage_end = self.last_stage_end + (
            RETURN_COLUMNS if self.return_clk_pins else 0
        )
        lead_end = self.lead_column + self.lead_width_cols + 1
        needed = max(last_stage_end, lead_end)
        if self.total_columns is not None:
            if self.total_columns < needed:
                raise ValueError(
                    f"total_columns {self.total_columns} < required {needed}"
                )
            return self.total_columns
        return needed

    @property
    def width(self) -> int:
        return (self.columns + 1) * GATE_PITCH

    @staticmethod
    def column_x(column: int) -> int:
        return (column + 1) * GATE_PITCH

    def master_col(self, stage: int, col: int) -> int:
        return self.stage_start_col(stage) + MASTER_COL_SHIFT + col

    def slave_col(self, stage: int, col: int) -> int:
        return self.stage_start_col(stage) + col

    def q_top_x(self, stage: int) -> int:
        """Top-edge M3 X of stage `stage`'s Slave output ``Q<stage>``."""
        return self.column_x(self.slave_col(stage, 5))

    def q_bot_x(self, stage: int) -> int:
        """Bottom-edge M3 X of stage `stage`'s Slave output ``Q<stage>``."""
        return self.column_x(self.slave_col(stage, 3))

    def d_in_x(self, stage: int) -> int:
        """M3 X of stage `stage`'s Master input ``D<stage>``."""
        return self.column_x(self.master_col(stage, 6))

    def m_x(self, stage: int) -> int:
        """M3 X of stage `stage`'s Master output ``M<stage>`` (== Slave D)."""
        return self.column_x(self.slave_col(stage, 6))

    @property
    def rstn_x(self) -> int:
        return self.column_x(self.rstn_col)

    @property
    def p1_x(self) -> int:
        return self.column_x(self.p1_col)

    @property
    def p2_x(self) -> int:
        return self.column_x(self.p2_col)

    @property
    def return_xs(self) -> dict[str, int]:
        """X of each return pin: the clock inverter's supply columns either side
        of its output column, which carry no M3 (``return_clk_pins``)."""
        return {
            "P1B": self.column_x(self.inv_start_col),
            "P2B": self.column_x(self.inv_start_col + 2),
        }

    @property
    def return_tap_xs(self) -> dict[str, int]:
        """X of each far-end tap, one column apart past an empty column."""
        return {
            "P1B": self.column_x(self.last_stage_end + 1),
            "P2B": self.column_x(self.last_stage_end + 2),
        }

    @property
    def return_m4_ys(self) -> dict[str, int]:
        """Local Y of each return track in Row 0, on the absolute M4 grid and two
        tracks apart."""
        y_abs_lo = self.m4_y_origin + _RETURN_Y_LO
        first = y_abs_lo + (_M4_TRACK_OFFSET - y_abs_lo) % M4_PITCH - self.m4_y_origin
        return {"P1B": first, "P2B": first + 2 * M4_PITCH}

    @property
    def ring_m4_ys(self) -> tuple[int, int, int]:
        """Local Y coordinates of the three M4 ring tracks ``(even, odd, wrap)``
        inside Row 1's upper ``Q`` M3 window, snapped to absolute ``12 + 48k``
        and spaced ``96 nm`` (``2 * M4_PITCH``) apart so no two tracks are adjacent."""
        lv1 = self.row_levels(1)
        # Keep V3 bottom (y - V3_M3_CAP) inside cs[5]'s upper Q M3 (>= lv1["Q"] - CAP).
        y_loc_lo = lv1["Q"] - CAP + V3_M3_CAP + 4
        y_abs_lo = self.m4_y_origin + y_loc_lo
        first_abs = y_abs_lo + (_M4_TRACK_OFFSET - y_abs_lo) % M4_PITCH
        first_loc = first_abs - self.m4_y_origin
        return (first_loc, first_loc + 2 * M4_PITCH, first_loc + 4 * M4_PITCH)

    @property
    def strap_m4_ys(self) -> dict[str, int]:
        """Local Y of each clock's M4 strap (``clk_straps``).  Row 0's two sit
        under its return tracks and Row 1's under its ring tracks, so every M4
        track in the row is two tracks from the next."""
        r0 = self.return_m4_ys["P1B"]
        q0 = self.ring_m4_ys[0]
        return {
            "P1": r0 - 4 * M4_PITCH,
            "P1B": r0 - 2 * M4_PITCH,
            "P2B": q0 - 4 * M4_PITCH,
            "P2": q0 - 2 * M4_PITCH,
        }

    @property
    def strap_tie_cols(self) -> tuple[int, ...]:
        """Columns where the straps come down to their tracks: no row draws M3
        in them.  Per stage, the Slave's ``c[0]`` and ``c[2]`` (a supply tie
        at most) and the Master's ``c[7]`` (its uncontacted ``N`` node)."""
        cols: set[int] = set()
        for k in range(self.stages):
            s = self.stage_start_col(k)
            cols.update((s, s + 2, s + MASTER_COL_SHIFT + 7))
        return tuple(sorted(cols))

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        ring_tag = "_ring" if self.ring else "_chain"
        m0_tag = "_m0" if self.export_m0 else ""
        bot_tag = "_bq" if self.bottom_q_pins else ""
        # Placement-dependent geometry (stage and tap columns, lead block, M4
        # grid origin, ...) goes in a short hash, so rows drawn differently in
        # two macros never share a GDS cell name.
        layout = (
            self.stage_columns,
            self.total_columns,
            self.lead_column,
            self.well_tap_columns,
            self.bottom_clk_pins,
            self.set_stage,
            self.m4_y_origin,
            self.return_clk_pins,
        ) + ((True,) if self.clk_straps else ())
        default = (None, None, 0, (), False, 0, 0, False)
        geo_tag = (
            ""
            if layout == default
            else "_" + sha256(repr(layout).encode()).hexdigest()[:8]
        )
        return (
            f"rom_shift_{self.prefix.lower()}_x{self.stages}_p{self.stage_cpp}"
            f"_cf{self.clk_fingers}_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{ring_tag}{m0_tag}{bot_tag}{vt_tag}"
            f"{geo_tag}"
        )

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        top = self.height - M3_EDGE - 9
        pins: dict[str, tuple[str, tuple[float, float]]] = {
            "P1": ("M3", (self.p1_x, top)),
            "P2": ("M3", (self.p2_x, top)),
            "RSTN": ("M3", (self.rstn_x, top)),
        }
        if not self.ring:
            pins["DIN"] = ("M3", (self.d_in_x(0), top))
        if self.export_m0:
            pins[f"{self.prefix}_M<0>"] = ("M3", (self.m_x(0), top))
        for k in range(self.stages):
            pins[f"{self.prefix}<{k}>"] = ("M3", (self.q_top_x(k), top))
        if self.return_clk_pins:
            for net, x in self.return_xs.items():
                pins[net] = ("M3", (x, HALF))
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
        devs: list[tuple[str, str, str, str, str, int]] = []
        # Local clock inverters: P1B = !P1 (Row 0), P2B = !P2 (Row 1).
        for f in range(self.clk_fingers):
            devs.append((f"MP_P1B_{f}", "P1B", "P1", "VDD", "p", p))
            devs.append((f"MN_P1B_{f}", "P1B", "P1", "VSS", "n", n))
            devs.append((f"MP_P2B_{f}", "P2B", "P2", "VDD", "p", p))
            devs.append((f"MN_P2B_{f}", "P2B", "P2", "VSS", "n", n))

        for k in range(self.stages):
            # Master latch (reset-0): input D -> internal MX, MY, MN -> M<k>
            if k == 0:
                d_net = f"{self.prefix}<{self.stages - 1}>" if self.ring else "DIN"
            else:
                d_net = f"{self.prefix}<{k - 1}>"
            m_net = f"{self.prefix}_M<{k}>" if (k == 0 and self.export_m0) else f"M{k}"
            mx, my, mn = f"MX{k}", f"MY{k}", f"MN{k}"
            devs += [
                (f"MP_MR_{k}", my, "RSTN", "VDD", "p", p),
                (f"MP_MI1_{k}", my, mx, "VDD", "p", p),
                (f"MP_MI2_{k}", m_net, my, "VDD", "p", p),
                (f"MP_MF_{k}", m_net, "P1", mx, "p", p),
                (f"MP_MT_{k}", mx, "P1B", d_net, "p", p),
                (f"MN_MT_{k}", d_net, "P1", mx, "n", n),
                (f"MN_MF_{k}", mx, "P1B", m_net, "n", n),
                (f"MN_MI2_{k}", m_net, my, "VSS", "n", n),
                (f"MN_MR_{k}", mn, "RSTN", "VSS", "n", n),
                (f"MN_MI1_{k}", my, mx, mn, "n", n),
            ]

            # Slave latch: input m_net -> internal SX, SY, SN -> Q<k>
            q_net = f"{self.prefix}<{k}>"
            sx, sy, sn = f"SX{k}", f"SY{k}", f"SN{k}"
            if self.set_stage == k:
                # Set-1 latch: INV1(SX)->SY, NAND2(SY, RSTN)->Q
                devs += [
                    (f"MP_SR_{k}", q_net, "RSTN", "VDD", "p", p),
                    (f"MP_SI2_{k}", q_net, sy, "VDD", "p", p),
                    (f"MP_SF_{k}", q_net, "P2", sx, "p", p),
                    (f"MP_ST_{k}", sx, "P2B", m_net, "p", p),
                    (f"MP_SI1_{k}", sy, sx, "VDD", "p", p),
                    (f"MN_ST_{k}", m_net, "P2", sx, "n", n),
                    (f"MN_SF_{k}", sx, "P2B", q_net, "n", n),
                    (f"MN_SI2_{k}", q_net, sy, sn, "n", n),
                    (f"MN_SR_{k}", sn, "RSTN", "VSS", "n", n),
                    (f"MN_SI1_{k}", sy, sx, "VSS", "n", n),
                ]
            else:
                # Reset-0 latch: NAND2(SX, RSTN)->SY, INV2(SY)->Q
                devs += [
                    (f"MP_SR_{k}", sy, "RSTN", "VDD", "p", p),
                    (f"MP_SI1_{k}", sy, sx, "VDD", "p", p),
                    (f"MP_SI2_{k}", q_net, sy, "VDD", "p", p),
                    (f"MP_SF_{k}", q_net, "P2", sx, "p", p),
                    (f"MP_ST_{k}", sx, "P2B", m_net, "p", p),
                    (f"MN_ST_{k}", m_net, "P2", sx, "n", n),
                    (f"MN_SF_{k}", sx, "P2B", q_net, "n", n),
                    (f"MN_SI2_{k}", q_net, sy, "VSS", "n", n),
                    (f"MN_SR_{k}", sn, "RSTN", "VSS", "n", n),
                    (f"MN_SI1_{k}", sy, sx, sn, "n", n),
                ]
        return tuple(devs)

    @property
    def series_nodes(self) -> frozenset[str]:
        return frozenset(
            {f"MN{k}" for k in range(self.stages)}
            | {f"SN{k}" for k in range(self.stages)}
        )

    def _lines(self, unit_fins: bool) -> list[str]:
        lines: list[str] = []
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
                d, s = (
                    f"{net}_f{fin}" if net in self.series_nodes else net
                    for net in (drain, source)
                )
                lines.append(
                    f"{device}_f{fin} {d} {gate} {s} {bulk} {model.model} "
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
        return self._subckt(
            name or self.cell_name,
            "* ASAP7 NOR ROM sequential shift register row",
            unit_fins=False,
        )

    def lvs_reference(self, name: str | None = None) -> str:
        return self._subckt(
            name or self.cell_name,
            "* ASAP7 NOR ROM sequential shift register LVS reference",
            unit_fins=True,
        )


# ── Layout ────────────────────────────────────────────────────────────────────
def _reach(level: int, seam: int) -> int:
    return level - CAP if level < seam else level + CAP


def _draw_clk_straps(
    cell: Any,
    spec: RomShiftRowSpec,
    levels: dict[str, int],
    tracks: dict[str, list[int]],
    drivers: dict[str, list[int]],
) -> None:
    """Each clock's M4 strap (``clk_straps``), tied to its M2 track.

    The tie columns take ``P1`` and ``P1B`` in turn on Row 0 and ``P2`` and
    ``P2B`` on Row 1, so one column holds a stub in each row, and a column
    past either end of a net's M2 track ties nothing for it.  The driver's
    own M3 column, and the far return tap, which already land on the track,
    reach up or down to the strap.
    """
    ys = spec.strap_m4_ys
    xs = {net: list(cols) for net, cols in drivers.items()}

    def drop(x: int, net: str, v2: bool) -> None:
        y_m2, y_s = levels[net], ys[net]
        lo = min(y_m2 - CAP, y_s - V3_M3_CAP)
        hi = max(y_m2 + CAP, y_s + V3_M3_CAP)
        short = _MIN_STUB - (hi - lo)
        if short > 0:
            lo -= short // 2
            hi += short - short // 2
        m3_column(cell, x, lo, hi, vias=[y_m2] if v2 else [])
        box(cell, "V3", x - HALF, y_s - _HALF_M4, x + HALF, y_s + _HALF_M4)

    for net, cols in drivers.items():
        for x in cols:
            drop(x, net, v2=False)
    for pair in (("P1", "P1B"), ("P2", "P2B")):
        for j, col in enumerate(spec.strap_tie_cols):
            net = pair[j % 2]
            x = spec.column_x(col)
            if min(tracks[net]) <= x <= max(tracks[net]):
                drop(x, net, v2=True)
                xs[net].append(x)
    for net, y in ys.items():
        x0, x1 = _m4_snap(xs[net])
        box(cell, "M4", x0, y - _HALF_M4, x1, y + _HALF_M4)


def build_rom_shift_row(
    spec: RomShiftRowSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or RomShiftRowSpec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    width, height = spec.width, spec.height
    top = height - M3_EDGE

    if spec.well_tap_columns:
        from ..layout.grid import FIN_WIDTH as _FW
        from .finfet import DEVICE_GATE_CUT_HEIGHT, POLY_OVERHANG, VT_LAYERS
        from .row_support import RowSupportSpec, build_row_support

        # Draw frame with implant cutouts at each 2-CPP well-tap column so tap
        # inverted implants never overlap the logic row's NSELECT/PSELECT.
        tap_spans = sorted(
            (tc * GATE_PITCH, (tc + 2) * GATE_PITCH) for tc in spec.well_tap_columns
        )
        logic_spans: list[tuple[int, int]] = []
        cur = 0
        for t0, t1 in tap_spans:
            if t0 > cur:
                logic_spans.append((cur, t0))
            cur = t1
        if cur < width:
            logic_spans.append((cur, width))
        for band in spec.stack.bands():
            for x0, x1 in logic_spans:
                box(cell, band.implant, x0, band.y0, x1, band.y1)
            if band.in_nwell:
                box(cell, "NWELL", 0, band.y0, width, band.y1)
        if vt_layer := VT_LAYERS[spec.vt]:
            box(cell, vt_layer, 0, 0, width, height)
        for y_fin in spec.stack.fin_grid_ys:
            box(cell, "FIN", 0, y_fin, width, y_fin + _FW)
        half_gate = 10
        half_cut = DEVICE_GATE_CUT_HEIGHT // 2
        for x_gate in range(GATE_PITCH // 2, int(width), GATE_PITCH):
            box(
                cell,
                "GATE",
                x_gate - half_gate,
                -POLY_OVERHANG,
                x_gate + half_gate,
                height + POLY_OVERHANG,
            )
        for y_rail, _ in spec.stack.rails:
            box(cell, "GATE_CUT", 0, y_rail - half_cut, width, y_rail + half_cut)
        draw_rails(cell, spec.stack, width)

        tap_spec = RowSupportSpec(stack=spec.stack, kind="tap", width_cpp=2)
        tap_name = tap_spec.cell_name
        tap_cell = (
            lib.cells[tap_name]
            if lib is not None and tap_name in lib.cells
            else build_row_support(tap_spec, lib=lib, draw_pin_labels=False)
        )
        for tcol in spec.well_tap_columns:
            cell.add(gdspy.CellReference(tap_cell, (tcol * GATE_PITCH, 0)))
    else:
        draw_frame(cell, spec.stack, width, spec.vt)
        draw_rails(cell, spec.stack, width)
    assert spec.column_x(1) - ISLAND_OVERHANG >= SELECT_X_ENC

    drawn_rail_v0: set[tuple[int, int]] = set()

    def tie_supply(band: RowBand, x: int) -> None:
        key = (x, band.rail_y)
        if key in drawn_rail_v0:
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

    def pad(band: RowBand, x: int) -> None:
        y = sd_contact(cell, band, x)
        stack_to_m3(cell, x, y)

    ck_gates: list[list[int]] = [[], []]
    ckb_gates: list[list[int]] = [[], []]
    rstn_gates: list[list[int]] = [[], []]

    # ── Local clock inverters: P1B = !P1 on Row 0, P2B = !P2 on Row 1 ────────
    inv_cols = [
        spec.column_x(spec.inv_start_col + i) for i in range(spec.clk_fingers + 1)
    ]
    inv_gate_xs = [x + GATE_PITCH // 2 for x in inv_cols[:-1]]
    inv_out_xs = [inv_cols[i] for i in range(1, spec.clk_fingers + 1, 2)]
    inv_sup_xs = [inv_cols[i] for i in range(0, spec.clk_fingers + 1, 2)]
    inv_m3_x = inv_out_xs[0]

    for row in (0, 1):
        rb = spec.row_bands(row)
        lv = spec.row_levels(row)
        seam = spec.stack.seam_y(row)
        for flv in ("p", "n"):
            band = rb[flv]
            island(cell, band, inv_cols)
            for xs in inv_sup_xs:
                tie_supply(band, xs)
            for xy in inv_out_xs:
                sd_contact(cell, band, xy)
            y_v = lv[flv]
            if len(inv_out_xs) == 1:
                stack_to_m3(cell, inv_m3_x, y_v)
            else:
                m2_track(
                    cell,
                    y_v,
                    inv_out_xs[0] - PAD,
                    inv_out_xs[-1] + PAD,
                    vias=inv_out_xs,
                )
                box(
                    cell,
                    "V2",
                    inv_m3_x - HALF,
                    y_v - HALF,
                    inv_m3_x + HALF,
                    y_v + HALF,
                )
        # Single gate contact spanning all fingers of the clock inverter.
        gate_contact(cell, seam, inv_gate_xs, inv_gate_xs[0], _reach(lv["CK"], seam))
        ck_gates[row].append(inv_gate_xs[0])
        m3_column(
            cell,
            inv_m3_x,
            min(lv["n"], lv["p"]) - PAD,
            max(lv["n"], lv["p"]) + PAD,
            vias=[lv["CKB"]],
        )

    # ── Stages (Row 0 Master reset-0, Row 1 Slave set-1 or reset-0) ───────────
    lv0, lv1 = spec.row_levels(0), spec.row_levels(1)
    rb0, rb1 = spec.row_bands(0), spec.row_bands(1)
    seam0, seam1 = spec.stack.seam_y(0), spec.stack.seam_y(1)
    y_even, y_odd, y_wrap = spec.ring_m4_ys

    for k in range(spec.stages):
        # Alternate X and Y levels on adjacent stages for wide M2 end spacing.
        swap_xy = bool(k % 2)

        # ── Row 0: Master latch (reset-0) at master_col(k, 0..8) ──────────────
        cm = [spec.column_x(spec.master_col(k, i)) for i in range(SHIFT_LATCH_COLUMNS)]
        gm = [x + GATE_PITCH // 2 for x in cm[:-1]]
        y_xm = lv0["Y"] if swap_xy else lv0["X"]
        y_ym = lv0["X"] if swap_xy else lv0["Y"]

        island(cell, rb0["p"], cm[0:6], contacted=cm[0:6])
        island(cell, rb0["n"], cm[3:9], contacted=[cm[3], cm[4], cm[5], cm[6], cm[8]])
        tie_supply(rb0["p"], cm[0])
        tie_supply(rb0["p"], cm[2])
        tie_supply(rb0["n"], cm[6])
        for x in (cm[1], cm[3], cm[4], cm[5]):
            pad(rb0["p"], x)
        for x in (cm[3], cm[4], cm[5], cm[8]):
            pad(rb0["n"], x)

        # Master X: c[4] spanning both bands + gates g[1] (p) and g[7] (n).
        m3_column(
            cell,
            cm[4],
            min(lv0["n"], lv0["p"]) - PAD,
            max(lv0["n"], lv0["p"]) + PAD,
            vias=[y_xm],
        )
        for gx in (gm[1], gm[7]):
            gate_contact(cell, seam0, [gx], gx, _reach(y_xm, seam0))
        m2_track(cell, y_xm, gm[1] - PAD, gm[7] + PAD, vias=[gm[1], gm[7]])

        # Master Y: c[1] (p) and c[8] (n) + gates g[2] (p) and g[5] (n).
        m3_column(
            cell,
            cm[1],
            min(y_ym - CAP, lv0["p"] - PAD),
            max(y_ym + CAP, lv0["p"] + PAD),
            vias=[y_ym],
        )
        m3_column(
            cell,
            cm[8],
            min(y_ym - CAP, lv0["n"] - PAD),
            max(y_ym + CAP, lv0["n"] + PAD),
            vias=[y_ym],
        )
        for gx in (gm[2], gm[5]):
            gate_contact(cell, seam0, [gx], gx, _reach(y_ym, seam0))
        m2_track(cell, y_ym, cm[1] - PAD, cm[8] + PAD, vias=[gm[2], gm[5]])

        # Master D / DP / M on c[3], c[5], c[6].
        # Note: cm[3] == cs[6] (Slave D pin column!), so M<k> climbs straight
        # into Row 1 Slave's c[6] below.
        m3_column(cell, cm[3], lv0["n"] - PAD, lv0["D"] + CAP, vias=[lv0["D"]])
        m3_column(cell, cm[5], lv0["n"] - PAD, lv0["Q"] + CAP, vias=[lv0["Q"]])
        m3_column(cell, cm[5], lv0["DP"] - CAP, lv0["p"] + PAD, vias=[lv0["DP"]])
        m2_track(cell, lv0["Q"], cm[3] - PAD, cm[5] + PAD)
        m2_track(cell, lv0["D"], cm[3] - PAD, cm[6] + PAD)
        m2_track(cell, lv0["DP"], cm[5] - PAD, cm[6] + PAD)

        # Master D input column cm[6] rises through Row 1's empty column to the
        # M4 ring track (or to `top` for stage 0 when ring=False).
        if spec.ring:
            d_ring_y = y_wrap if k == 0 else (y_even if (k - 1) % 2 == 0 else y_odd)
            m3_column(
                cell,
                cm[6],
                lv0["D"] - CAP,
                d_ring_y + V3_M3_CAP,
                vias=[lv0["D"], lv0["DP"]],
            )
            box(
                cell,
                "V3",
                cm[6] - HALF,
                d_ring_y - _HALF_M4,
                cm[6] + HALF,
                d_ring_y + _HALF_M4,
            )
        else:
            d_top = (
                top if k == 0 else (y_even if (k - 1) % 2 == 0 else y_odd) + V3_M3_CAP
            )
            m3_column(
                cell,
                cm[6],
                lv0["D"] - CAP,
                d_top,
                vias=[lv0["D"], lv0["DP"]],
            )
            if k > 0:
                d_ring_y = y_even if (k - 1) % 2 == 0 else y_odd
                box(
                    cell,
                    "V3",
                    cm[6] - HALF,
                    d_ring_y - _HALF_M4,
                    cm[6] + HALF,
                    d_ring_y + _HALF_M4,
                )

        # Master clocks & RSTN.
        gate_contact(cell, seam0, [gm[3]], gm[3], _reach(lv0["CK"], seam0))
        gate_contact(cell, seam0, [gm[4]], gm[4], _reach(lv0["CKB"], seam0))
        gate_contact(cell, seam0, [gm[0]], gm[0], _reach(lv0["RSTN"], seam0))
        gate_contact(cell, seam0, [gm[6]], gm[6], _reach(lv0["RSTN"], seam0))
        ck_gates[0].append(gm[3])
        ckb_gates[0].append(gm[4])
        rstn_gates[0].extend((gm[0], gm[6]))

        # ── Row 1: Slave latch (set-1 if k == set_stage else reset-0) ─────────
        cs = [spec.column_x(spec.slave_col(k, i)) for i in range(SHIFT_LATCH_COLUMNS)]
        gs = [x + GATE_PITCH // 2 for x in cs[:-1]]
        assert cm[3] == cs[6], (
            "Master output c[3] must align vertically with Slave D c[6]"
        )
        assert cm[0] == cs[3], (
            "Slave Q c[3] must align vertically with Master empty c[0]"
        )
        y_xs = lv1["Y"] if swap_xy else lv1["X"]
        y_ys = lv1["X"] if swap_xy else lv1["Y"]

        is_set = spec.set_stage == k
        if is_set:
            # p band: Island 1 cs[1..5], gap at cs[6], Island 2 cs[7..8]
            island(cell, rb1["p"], cs[1:6], contacted=cs[1:6])
            island(cell, rb1["p"], cs[7:9], contacted=cs[7:9])
            island(
                cell, rb1["n"], cs[3:9], contacted=[cs[3], cs[4], cs[5], cs[7], cs[8]]
            )
            tie_supply(rb1["p"], cs[2])
            tie_supply(rb1["p"], cs[7])
            tie_supply(rb1["n"], cs[7])
            for x in (cs[1], cs[3], cs[4], cs[5], cs[8]):
                pad(rb1["p"], x)
            for x in (cs[3], cs[4], cs[5], cs[8]):
                pad(rb1["n"], x)

            # Slave X: c[4] spanning both bands + gate g[7] (shared p & n).
            m3_column(
                cell,
                cs[4],
                min(lv1["n"], lv1["p"]) - PAD,
                max(lv1["n"], lv1["p"]) + PAD,
                vias=[y_xs],
            )
            gate_contact(cell, seam1, [gs[7]], gs[7], _reach(y_xs, seam1))
            m2_track(cell, y_xs, cs[4] - PAD, gs[7] + PAD, vias=[gs[7]])

            # Slave Y: c[8] spanning both bands + gates g[2] (p) and g[5] (n).
            m3_column(
                cell,
                cs[8],
                min(lv1["n"], lv1["p"]) - PAD,
                max(lv1["n"], lv1["p"]) + PAD,
                vias=[y_ys],
            )
            for gx in (gs[2], gs[5]):
                gate_contact(cell, seam1, [gx], gx, _reach(y_ys, seam1))
            m2_track(cell, y_ys, gs[2] - PAD, cs[8] + PAD, vias=[gs[2], gs[5]])

            # Extra Q pull-up drain on c[1] (p) joined into the Q M2 track.
            m3_column(
                cell,
                cs[1],
                min(y_q := lv1["Q"] - CAP, lv1["p"] - PAD),
                max(lv1["Q"] + CAP, lv1["p"] + PAD),
                vias=[lv1["Q"]],
            )
            _ = y_q
            q_track_x0 = cs[1] - PAD
            rstn_p_gate = gs[1]
        else:
            # Reset-0 Slave: identical diffusion topology to Master, on flipped Row 1.
            island(cell, rb1["p"], cs[0:6], contacted=cs[0:6])
            island(
                cell, rb1["n"], cs[3:9], contacted=[cs[3], cs[4], cs[5], cs[6], cs[8]]
            )
            tie_supply(rb1["p"], cs[0])
            tie_supply(rb1["p"], cs[2])
            tie_supply(rb1["n"], cs[6])
            for x in (cs[1], cs[3], cs[4], cs[5]):
                pad(rb1["p"], x)
            for x in (cs[3], cs[4], cs[5], cs[8]):
                pad(rb1["n"], x)

            m3_column(
                cell,
                cs[4],
                min(lv1["n"], lv1["p"]) - PAD,
                max(lv1["n"], lv1["p"]) + PAD,
                vias=[y_xs],
            )
            for gx in (gs[1], gs[7]):
                gate_contact(cell, seam1, [gx], gx, _reach(y_xs, seam1))
            m2_track(cell, y_xs, gs[1] - PAD, gs[7] + PAD, vias=[gs[1], gs[7]])

            m3_column(
                cell,
                cs[1],
                min(y_ys - CAP, lv1["p"] - PAD),
                max(y_ys + CAP, lv1["p"] + PAD),
                vias=[y_ys],
            )
            m3_column(
                cell,
                cs[8],
                min(y_ys - CAP, lv1["n"] - PAD),
                max(y_ys + CAP, lv1["n"] + PAD),
                vias=[y_ys],
            )
            for gx in (gs[2], gs[5]):
                gate_contact(cell, seam1, [gx], gx, _reach(y_ys, seam1))
            m2_track(cell, y_ys, cs[1] - PAD, cs[8] + PAD, vias=[gs[2], gs[5]])
            q_track_x0 = cs[3] - PAD
            rstn_p_gate = gs[0]

        # Slave Q and D on flipped Row 1 (p below n):
        # c[3]: p:Q (lower, optionally dropping to y=0 through Master c[0]), n:D (upper).
        # c[5]: p:DP (lower), n:Q (upper -> top).
        q_bot_y = 0 if spec.bottom_q_pins else lv1["p"] - PAD
        m3_column(cell, cs[3], q_bot_y, lv1["Q"] + CAP, vias=[lv1["Q"]])
        m3_column(cell, cs[3], lv1["D"] - CAP, lv1["n"] + PAD, vias=[lv1["D"]])
        m3_column(cell, cs[5], lv1["p"] - PAD, lv1["DP"] + CAP, vias=[lv1["DP"]])
        m3_column(cell, cs[5], lv1["Q"] - CAP, top, vias=[lv1["Q"]])
        m2_track(cell, lv1["Q"], q_track_x0, cs[5] + PAD)
        m2_track(cell, lv1["D"], cs[3] - PAD, cs[6] + PAD)
        m2_track(cell, lv1["DP"], cs[5] - PAD, cs[6] + PAD)

        # Unified vertical M3 column on cm[3] == cs[6]: Master M<k> -> Slave D<k>
        # (and straight up to `top` for stage 0 when export_m0=True).
        m_top = top if (k == 0 and spec.export_m0) else lv1["D"] + CAP
        m3_column(
            cell,
            cs[6],
            lv0["Q"] - CAP,
            m_top,
            vias=[lv0["Q"], lv1["DP"], lv1["D"]],
        )

        # Slave clocks & RSTN.
        gate_contact(cell, seam1, [gs[3]], gs[3], _reach(lv1["CK"], seam1))
        gate_contact(cell, seam1, [gs[4]], gs[4], _reach(lv1["CKB"], seam1))
        gate_contact(
            cell, seam1, [rstn_p_gate], rstn_p_gate, _reach(lv1["RSTN"], seam1)
        )
        gate_contact(cell, seam1, [gs[6]], gs[6], _reach(lv1["RSTN"], seam1))
        ck_gates[1].append(gs[3])
        ckb_gates[1].append(gs[4])
        rstn_gates[1].extend((rstn_p_gate, gs[6]))

        # ── Internal M4 ring segment from Q<k> (cs[5]) -> D_master<k+1> ───────
        if k + 1 < spec.stages:
            y_seg = y_even if k % 2 == 0 else y_odd
            x_dst = spec.d_in_x(k + 1)
            box(
                cell,
                "V3",
                cs[5] - HALF,
                y_seg - _HALF_M4,
                cs[5] + HALF,
                y_seg + _HALF_M4,
            )
            x0, x1 = _m4_snap([cs[5], x_dst])
            box(cell, "M4", x0, y_seg - _HALF_M4, x1, y_seg + _HALF_M4)
        elif spec.ring:
            x_dst = spec.d_in_x(0)
            box(
                cell,
                "V3",
                cs[5] - HALF,
                y_wrap - _HALF_M4,
                cs[5] + HALF,
                y_wrap + _HALF_M4,
            )
            x0, x1 = _m4_snap([cs[5], x_dst])
            box(cell, "M4", x0, y_wrap - _HALF_M4, x1, y_wrap + _HALF_M4)

    # ── Global horizontal M2 clock & reset rails + vertical M3 pin risers ────
    p1_x, p2_x, rstn_x = spec.p1_x, spec.p2_x, spec.rstn_x

    # Row 0: P1 (CK), P1B (CKB), RSTN
    m2_track(
        cell,
        lv0["CK"],
        min([p1_x, *ck_gates[0]]) - PAD,
        max([p1_x, *ck_gates[0]]) + PAD,
        vias=ck_gates[0],
    )
    # With return pins, each CKB track runs on past the last stage to its tap.
    taps = spec.return_tap_xs if spec.return_clk_pins else {}
    far = {row: [taps[net]] if taps else [] for row, net in ((0, "P1B"), (1, "P2B"))}
    m2_track(
        cell,
        lv0["CKB"],
        min([inv_m3_x, *ckb_gates[0]]) - PAD,
        max([inv_m3_x, *ckb_gates[0], *far[0]]) + PAD,
        vias=ckb_gates[0],
    )
    m2_track(
        cell,
        lv0["RSTN"],
        min([rstn_x, *rstn_gates[0]]) - PAD,
        max([rstn_x, *rstn_gates[0]]) + PAD,
        vias=rstn_gates[0],
    )

    # Row 1: P2 (CK), P2B (CKB), RSTN
    m2_track(
        cell,
        lv1["CK"],
        min([p2_x, *ck_gates[1]]) - PAD,
        max([p2_x, *ck_gates[1]]) + PAD,
        vias=ck_gates[1],
    )
    m2_track(
        cell,
        lv1["CKB"],
        min([inv_m3_x, *ckb_gates[1]]) - PAD,
        max([inv_m3_x, *ckb_gates[1], *far[1]]) + PAD,
        vias=ckb_gates[1],
    )
    m2_track(
        cell,
        lv1["RSTN"],
        min([rstn_x, *rstn_gates[1]]) - PAD,
        max([rstn_x, *rstn_gates[1]]) + PAD,
        vias=rstn_gates[1],
    )

    # Vertical M3 risers for RSTN, P1, P2 (to top, and optionally down to y=0).
    clk_bot_rstn = 0 if spec.bottom_clk_pins else lv0["RSTN"] - CAP
    clk_bot_p1 = 0 if spec.bottom_clk_pins else lv0["CK"] - CAP
    clk_bot_p2 = 0 if spec.bottom_clk_pins else lv1["CK"] - CAP
    clk_top_p1 = lv0["CK"] + CAP if spec.bottom_clk_pins else top
    clk_top_p2 = lv1["CK"] + CAP if spec.bottom_clk_pins else top
    clk_top_rstn = lv1["RSTN"] + CAP if spec.bottom_clk_pins else top
    m3_column(cell, rstn_x, clk_bot_rstn, clk_top_rstn, vias=[lv0["RSTN"], lv1["RSTN"]])
    m3_column(cell, p1_x, clk_bot_p1, clk_top_p1, vias=[lv0["CK"]])
    m3_column(cell, p2_x, clk_bot_p2, clk_top_p2, vias=[lv1["CK"]])

    # Return pins: from each far tap, up or down on M3 to its Row 0 M4 track,
    # back along the row, and down to the bottom edge in the lead block.
    if spec.return_clk_pins:
        levels = {"P1B": lv0["CKB"], "P2B": lv1["CKB"]}
        for net, y_t in spec.return_m4_ys.items():
            x_tap, x_pin, y_ckb = taps[net], spec.return_xs[net], levels[net]
            m3_column(
                cell,
                x_tap,
                min(y_ckb - CAP, y_t - V3_M3_CAP),
                max(y_ckb + CAP, y_t + V3_M3_CAP),
                vias=[y_ckb],
            )
            m3_column(cell, x_pin, 0, y_t + V3_M3_CAP)
            for x in (x_tap, x_pin):
                box(cell, "V3", x - HALF, y_t - _HALF_M4, x + HALF, y_t + _HALF_M4)
            # The far end stops on the 24 nm grid so it stays inside the cell.
            x0 = (x_pin - _SEGMENT_END) // _SEGMENT_GRID * _SEGMENT_GRID
            x1 = -(-(x_tap + _SEGMENT_END) // M4_X_GRID) * M4_X_GRID
            box(cell, "M4", x0, y_t - _HALF_M4, x1, y_t + _HALF_M4)

    if spec.clk_straps:
        _draw_clk_straps(
            cell,
            spec,
            levels={
                "P1": lv0["CK"],
                "P1B": lv0["CKB"],
                "P2": lv1["CK"],
                "P2B": lv1["CKB"],
            },
            tracks={
                "P1": [p1_x, *ck_gates[0]],
                "P1B": [inv_m3_x, *ckb_gates[0], *far[0]],
                "P2": [p2_x, *ck_gates[1]],
                "P2B": [inv_m3_x, *ckb_gates[1], *far[1]],
            },
            drivers={
                "P1": [p1_x],
                "P1B": [inv_m3_x, *far[0]],
                "P2": [p2_x],
                "P2B": [inv_m3_x, *far[1]],
            },
        )

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            if pin not in ("VDD", "VSS"):
                label(cell, pin, metal, origin)
        for y_rail, net in spec.rails:
            label(cell, net, "M1", (width / 2, y_rail))
    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def main(argv: list[str] | None = None) -> None:
    """Write a shift-register row GDS: ``asap7-rom-shift --stages 8``."""
    args = parse_spec(
        RomShiftRowSpec,
        argv,
        description="Generate a 2-row ASAP7 NOR ROM walking-1 shift register.",
    )
    spec = args.spec
    cell, out = write_gds(lambda lib: build_rom_shift_row(spec, lib=lib), args.out)
    print(f"✓ {cell.name}: {spec.width} x {spec.height} nm -> {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
