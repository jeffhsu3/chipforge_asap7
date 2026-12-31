"""Pitch-matched 1-bit static D-latch for the 864 nm 6T 1:1:1 HD column IO spine.

Draws an 8-transistor 2-fin static transmission-gate D-latch on the same
``648 nm`` ``(162, 162)`` 2-row ``RowStack`` as :mod:`chipforge_asap7.devices.write_driver`,
:mod:`chipforge_asap7.devices.sense_amp_row`, and :mod:`chipforge_asap7.devices.output_latch`::

    DIN -[TG in: n DLCKB, p DLCK]- X -INV- Y -INV- Q
                                    └──[TG fb: n DLCK, p DLCKB]── Q

Polarity matches :mod:`chipforge_asap7.devices.rom_latch`:
* Transparent while ``LCK = 0`` (``DLCKB = 1``, ``DLCK = 0``).
* Holds while ``LCK = 1`` (``DLCKB = 0``, ``DLCK = 1``).

Footprint: ``432 x 648 nm`` (``8 CPP = lcm(24, 36, 48, 54, 108)`` nm), preserving
every M3, M4, M5, CPP, and bitcell pitch phase when inserted into
:class:`chipforge_asap7.sram6t_hd.spine.SplitIoColumn216Spec`.  Uses FEOL +
LIG/LISD + M1-M3 only (M4 and M5 completely clear).  Every fin sits on ASAP7's
canonical ``13.5 + 27*k`` nm grid (zero ``FIN.S.1``).

Column map (``c[0..6]`` = ``54, 108, 162, 216, 270, 324, 378`` nm)::

    row 1 (p1/n1) :   .      .     Y   VDD/VSS   Q      .      .
    stripes 1     :                    X       Y
    row 0 (p0)    :   .      .     Q     X      DIN     .      .
    row 0 (n0)    :   .      .    DIN    X       Q      .      .
    stripes 0     :                  DLCKB    DLCK
    M3 pins       :  DIN   DLCKB   Y     X       Q    DLCK     Q
                     c[0]   c[1]  c[2]  c[3]   c[4]   c[5]   c[6]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ..devices.cli import parse_spec, write_gds
from ..devices.finfet import SELECT_X_ENC
from ..devices.row import RowBand, RowStack
from ..devices.rowcell import (
    CAP,
    HALF,
    ISLAND_OVERHANG,
    PAD,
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
from ..layout.grid import GATE_PITCH
from ..layout.layers import box, require_gdspy
from ..layout.rules import M1_TIP_TO_SIDE

__all__ = ["DIN_LATCH_PINS", "DinLatchSpec", "build_din_latch"]

DIN_LATCH_PINS = ("DIN", "DLCK", "DLCKB", "Q", "VDD", "VSS")

#: Width in gate pitches: 8 CPP = 432 nm = lcm(24, 36, 48, 54, 108) nm.
_WIDTH_CPP = 8
#: Seven interior column grid positions (c[0]=54 .. c[6]=378 nm).
_COLUMNS = 7
#: Stop clock M3 pins an M3 tip-to-tip clearance short of the top edge.
TOP_CLEARANCE = 31
#: Row-0 / Row-1 M2 tie track offsets from seam (36 nm exact M2 pitch).
_TIE_STEP = 36
#: Horizontal M2 bridge for DIN p0 drain above p0 landings and below p1 landings.
_DIN_BRIDGE_Y = 316


@dataclass(frozen=True)
class DinLatchSpec:
    """1-bit pitch-matched 8T static TG D-latch on a 2-row ``(162, 162)`` stack.

    Args:
        n_fins: fins per nFET (default 2, matching 4 fins/bit per clock net).
        p_fins: fins per pFET (default 2).
        band_height: ``(n_band, p_band)`` of one row in nm (default ``(162, 162)``).
        vt: threshold flavor (default ``"rvt"``).
    """

    n_fins: int = 2
    p_fins: int = 2
    band_height: tuple[int, int] = (162, 162)
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"

    def __post_init__(self) -> None:
        object.__setattr__(self, "band_height", tuple(self.band_height))
        if self.band_height != (162, 162):
            raise ValueError(
                f"DinLatchSpec requires band_height=(162, 162), got {self.band_height}"
            )
        if not (1 <= self.n_fins <= 3 and 1 <= self.p_fins <= 3):
            raise ValueError(
                f"DinLatchSpec supports 1..3 fins per device, got n={self.n_fins}, p={self.p_fins}"
            )
        # Validate RowStack construction eagerly.
        _ = self.bands

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=((self.n_fins, self.p_fins),) * 2,
            vt=self.vt,
            band_height=self.band_height,
        )

    @property
    def bands(self) -> dict[str, RowBand]:
        n0, p0, p1, n1 = self.stack.bands()
        return {"n0": n0, "p0": p0, "p1": p1, "n1": n1}

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        return (
            f"dinlatch_{self.n_fins}n{self.p_fins}p"
            f"_h{self.band_height[0]}x{self.band_height[1]}{vt_tag}"
        )

    # ── Columns ───────────────────────────────────────────────────────────────
    @property
    def width(self) -> int:
        return _WIDTH_CPP * GATE_PITCH

    @property
    def column_x(self) -> list[int]:
        """X of the seven interior columns, ``c[0] = 54`` to ``c[6] = 378`` nm."""
        return [(i + 1) * GATE_PITCH for i in range(_COLUMNS)]

    def gate_x(self, left: int) -> int:
        """X of the gate stripe between ``c[left]`` and ``c[left + 1]``."""
        return self.column_x[left] + GATE_PITCH // 2

    @property
    def track_x(self) -> dict[str, int]:
        """X of the four external signal M3 pin columns."""
        c = self.column_x
        return {
            "DIN": c[0],
            "DLCKB": c[1],
            "DLCK": c[5],
            "Q": c[6],
        }

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        tx = self.track_x
        return {
            "DIN": ("M3", (tx["DIN"], self.height - 40)),
            "DLCKB": ("M3", (tx["DLCKB"], self.height - 40)),
            "DLCK": ("M3", (tx["DLCK"], self.height - 40)),
            "Q": ("M3", (tx["Q"], self.height - 40)),
            "VDD": ("M1", (self.width / 2, self.rails[1][0])),
            "VSS": ("M1", (self.width / 2, self.rails[0][0])),
        }

    @property
    def pins(self) -> tuple[str, ...]:
        return DIN_LATCH_PINS

    # ── Netlist ───────────────────────────────────────────────────────────────
    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """``(name, drain, gate, source, flavor, fins)`` for the eight transistors."""
        n, p = self.n_fins, self.p_fins
        return (
            ("MNT", "DIN", "DLCKB", "X", "n", n),
            ("MPT", "X", "DLCK", "DIN", "p", p),
            ("MNF", "X", "DLCK", "Q", "n", n),
            ("MPF", "Q", "DLCKB", "X", "p", p),
            ("MNI", "Y", "X", "VSS", "n", n),
            ("MPI", "Y", "X", "VDD", "p", p),
            ("MNO", "Q", "Y", "VSS", "n", n),
            ("MPO", "Q", "Y", "VDD", "p", p),
        )

    @property
    def series_nodes(self) -> frozenset[str]:
        return frozenset()

    def netlist(self, name: str | None = None) -> str:
        """Flat BSIM-CMG subcircuit sized by ``nfin``."""
        title = name or self.cell_name
        bands = self.bands
        lines = [
            "* ASAP7 216 nm spine 1-bit static TG DIN latch (8T)",
            f".SUBCKT {title} {' '.join(DIN_LATCH_PINS)}",
        ]
        for device, drain, gate, source, flavor, fins in self.devices:
            band = bands["n0"] if flavor == "n" else bands["p0"]
            bulk = "VSS" if flavor == "n" else "VDD"
            lines.append(
                f"{device} {drain} {gate} {source} {bulk} {band.spec.model} "
                f"nfin={fins} l={band.spec.gate_length}n nf=1 m=1"
            )
        lines += [f".ENDS {title}", ".END", ""]
        return "\n".join(lines)


def build_din_latch(
    spec: DinLatchSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or DinLatchSpec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    bands = spec.bands
    n0, p0, p1, n1 = (bands[k] for k in ("n0", "p0", "p1", "n1"))
    width, height = spec.width, spec.height
    c, g = spec.column_x, spec.gate_x
    seam0, seam1 = spec.stack.seam_ys
    rs = M1_TIP_TO_SIDE
    y_n0, y_p0 = via_y(n0, rs), via_y(p0, rs)
    y_p1, y_n1 = via_y(p1, rs), via_y(n1, rs)
    tie0_lo, tie0_mid, tie0_hi = seam0 - _TIE_STEP, seam0, seam0 + _TIE_STEP
    tie1_lo, tie1_mid = seam1 - _TIE_STEP, seam1
    tx = spec.track_x

    draw_frame(cell, spec.stack, width, spec.vt)

    # Row 0: both transmission gates share X on c[3]; stripes g[2]=DLCKB, g[3]=DLCK.
    island(cell, n0, [c[2], c[3], c[4]])
    island(cell, p0, [c[2], c[3], c[4]])
    # Row 1: forward & output inverters share VDD/VSS on c[3]; stripes g[2]=X, g[3]=Y.
    island(cell, p1, [c[2], c[3], c[4]])
    island(cell, n1, [c[2], c[3], c[4]])
    assert c[2] - ISLAND_OVERHANG >= SELECT_X_ENC

    draw_rails(cell, spec.stack, width)
    supply_contact(cell, p1, c[3])
    supply_contact(cell, n1, c[3])

    # ── Clocks: DLCKB on c[1] (left), DLCK on c[5] (right) ────────────────────
    gate_contact(cell, seam0, [g(2)], g(2), tie0_lo - CAP)
    m2_track(cell, tie0_lo, tx["DLCKB"] - PAD, g(2) + PAD, vias=[g(2)])
    m3_column(cell, tx["DLCKB"], tie0_lo - CAP, height - TOP_CLEARANCE, vias=[tie0_lo])

    gate_contact(cell, seam0, [g(3)], g(3), tie0_hi + CAP)
    m2_track(cell, tie0_hi, g(3) - PAD, tx["DLCK"] + PAD, vias=[g(3)])
    # Extend DLCK M3 down to tie0_lo - CAP (112 nm cell = 166 nm spine) so V3
    # drops on every lower-window M4 track (>= 240 nm spine) keep full V3_M3_CAP.
    m3_column(cell, tx["DLCK"], tie0_lo - CAP, height - TOP_CLEARANCE, vias=[tie0_hi])

    # ── X: c[3] joins n0/p0 TG middle drains up to Row 1 inverter gate g[2] ───
    # 38 nm (> 36 nm) tall M2 landing at (c[3], y_n0) turns its side edges into
    # long edges so the 28 nm gap to DIN/Q tips satisfies M2.S.2 (25 nm) cleanly.
    sd_contact(cell, n0, c[3], rail_space=rs)
    square(cell, "V1", c[3], y_n0)
    box(cell, "M2", c[3] - HALF, y_n0 - 19, c[3] + HALF, y_n0 + 19)
    square(cell, "V2", c[3], y_n0)
    sd_contact(cell, p0, c[3], rail_space=rs)
    stack_to_m3(cell, c[3], y_p0)
    gate_contact(cell, seam1, [g(2)], g(2), tie1_mid)
    m2_track(cell, tie1_mid, g(2) - PAD, c[3] + PAD, vias=[g(2)])
    m3_column(cell, c[3], y_n0 - CAP, tie1_mid + CAP, vias=[tie1_mid])

    # ── Y: c[2] upper half joins p1/n1 drains to Row 1 output gate g[3] ───────
    sd_contact(cell, p1, c[2], rail_space=rs)
    landing(cell, p1, c[2], rail_space=rs)
    sd_contact(cell, n1, c[2], rail_space=rs)
    stack_to_m3(cell, c[2], y_n1)
    gate_contact(cell, seam1, [g(3)], g(3), tie1_lo - CAP)
    m2_track(cell, tie1_lo, c[2] - PAD, g(3) + PAD, vias=[g(3)])
    m3_column(cell, c[2], y_p1 - CAP, y_n1 + CAP, vias=[tie1_lo])

    # ── DIN: c[0] joins n0 drain (c[2], y_n0) and p0 drain (c[4], y_p0) ───────
    sd_contact(cell, n0, c[2], rail_space=rs)
    m2_track(cell, y_n0, tx["DIN"] - PAD, c[2] + PAD, vias=[c[2]])
    sd_contact(cell, p0, c[4], rail_space=rs)
    stack_to_m3(cell, c[4], y_p0)
    m3_column(cell, c[4], y_p0 - CAP, _DIN_BRIDGE_Y + CAP, vias=[_DIN_BRIDGE_Y])
    m2_track(cell, _DIN_BRIDGE_Y, tx["DIN"] - PAD, c[4] + PAD)
    m3_column(cell, tx["DIN"], y_n0 - CAP, height, vias=[y_n0, _DIN_BRIDGE_Y])

    # ── Q: c[6] joins n0 (c[4], y_n0), p0 (c[2], y_p0), and Row 1 (c[4]) ──────
    sd_contact(cell, n0, c[4], rail_space=rs)
    m2_track(cell, y_n0, c[4] - PAD, tx["Q"] + PAD, vias=[c[4]])
    sd_contact(cell, p0, c[2], rail_space=rs)
    stack_to_m3(cell, c[2], y_p0)
    m3_column(cell, c[2], tie0_mid - CAP, y_p0 + CAP, vias=[tie0_mid])
    m2_track(cell, tie0_mid, c[2] - PAD, tx["Q"] + PAD)
    sd_contact(cell, p1, c[4], rail_space=rs)
    m2_track(cell, y_p1, c[4] - PAD, tx["Q"] + PAD, vias=[c[4]])
    sd_contact(cell, n1, c[4], rail_space=rs)
    stack_to_m3(cell, c[4], y_n1)
    m3_column(cell, c[4], y_p1 - CAP, y_n1 + CAP, vias=[y_p1])
    m3_column(cell, tx["Q"], y_n0 - CAP, height, vias=[y_n0, tie0_mid, y_p1])

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            if pin not in ("VDD", "VSS"):
                label(cell, pin, metal, origin)
        for y_rail, net in spec.rails:
            label(cell, net, "M1", (width / 2, y_rail))
    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def main(argv: list[str] | None = None) -> None:
    """Write a standalone DIN latch GDS: ``asap7-din-latch``."""
    args = parse_spec(
        DinLatchSpec,
        argv,
        description="Generate a 1-bit ASAP7 216 nm spine static TG DIN latch.",
    )
    spec = args.spec
    cell, out = write_gds(lambda lib: build_din_latch(spec, lib=lib), args.out)
    print(f"✓ {cell.name}: {spec.width} x {spec.height} nm -> {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
