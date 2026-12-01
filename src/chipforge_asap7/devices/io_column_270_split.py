"""Two-sided column IO for the 6T cell's 270 nm rows: a sense spine between two arrays.

GT2N's 6T macro splits every bitline pair's rows between a left and a right
array and puts one shared sense amplifier, write driver and output latch
between them (``chipforge_gt2n.sram.spec``, ``array_layout="split"``)::

    left array | left mux | sense / latch / write | right mux | right array

`SplitIoColumnSpec` draws that spine block for the ASAP7 6T cell.  The left
half is `SidewaysIoColumnSpec`'s block as it stands; the right half is a
second leaf column, mirrored in x, past the logic, with its own supply
straps in its own gap::

    ←── left array rows                                     right array rows ──→
    │ leaves │gap│ sense amp     │tap│ latch │gap│ leaves (mirrored) │
    │        │   │ write driver  │   │       │   │                   │

The two groups share ``SA``/``SAN``: the compact block's ``SA`` and upper
``SAN`` M4 lines carry on rightwards to the mirrored group's tracks.  Each
group keeps its own bitlines, selects and precharge; the right group's pins
carry ``_R`` (``BL_R[i]``, ``YSEL_R[i]``, ``PRECHN_R``), as `IoColumnSpec`'s
two-sided block names them, so `io_column_pins` and `block_devices` describe
it unchanged.  A cycle accesses one side only: the other side's selects stay
off and its bitlines stay precharged.

Only the compact 4:1 block is two-sided so far.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from ..layout.layers import box, require_gdspy
from ..layout.rules import M4_X_GRID
from .io_column import _right_pin
from .io_column_270 import (
    _PAD_HALF_X,
    _RAIL_OVERHANG,
    _STRAP_OFFSETS,
    SidewaysIoColumnSpec,
    build_sideways_io_column,
)
from .rowcell import CAP, HALF, M4_HALF, PAD, label, m3_column, m4_track, square

__all__ = ["SplitIoColumnSpec", "build_split_io_column"]


@dataclass(frozen=True)
class SplitIoColumnSpec(SidewaysIoColumnSpec):
    """`SidewaysIoColumnSpec` with a mirrored second leaf column at its right.

    The fields are `SidewaysIoColumnSpec`'s; `compact` must be set and
    `selects` 4.  `side` describes the one-sided block the left half is.
    """

    reads = True
    writes = True
    two_sided = True

    def __post_init__(self) -> None:
        if not self.compact or self.selects != 4:
            raise ValueError("the two-sided 270 nm block is the compact 4:1 one")
        if self.local_ysel or self.predecode:
            raise ValueError("the two-sided 270 nm block takes YSEL and YSELN per leaf")
        super().__post_init__()

    @property
    def cells(self) -> tuple[str, ...]:
        return ("sense_amp", "write_driver", "output_latch")

    @property
    def side(self) -> SidewaysIoColumnSpec:
        """The one-sided block: the left leaves and the logic."""
        values = {
            f.name: getattr(self, f.name)
            for f in fields(SidewaysIoColumnSpec)
            if f.init
        }
        return SidewaysIoColumnSpec(**values)

    # ── The right half ────────────────────────────────────────────────────────
    @property
    def right_leaves_x(self) -> int:
        """The mirrored group's inner (left) edge: a gap as wide as the left one past the logic."""
        side = self.side
        return side.width + (side.logic_x - side.gap_x)

    @property
    def right_straps(self) -> dict[str, float]:
        """The right gap's straps, mirrored: VSS nearer the leaves."""
        near, far = _STRAP_OFFSETS
        x = self.right_leaves_x
        return {"VSS": x - near, "VDD": x - far}

    @property
    def width(self) -> int:
        return self.right_leaves_x + self.leaves.width + self.entry_margin

    def right_x(self, x: float) -> float:
        """Where the mirrored group puts a point at `x` of the left group (block frame)."""
        return self.width - x

    def right_track_x(self, net: str) -> float:
        return self.right_x(self.track_x(net))

    @property
    def right_routes(self) -> dict[str, tuple[float, list[float]]]:
        """``net -> (y, [x, ...])``: the M4 lines on from the logic to the right group."""
        lines = self.side.routes
        y_sa, (x_sa,) = lines["SA"][0][0], lines["SA"][0][1][1:]
        y_san, x_san = max((y, xs[-1]) for y, xs in lines["SAN"])
        return {
            "SA": (y_sa, [x_sa, self.right_track_x("SA")]),
            "SAN": (y_san, [x_san, self.right_track_x("SAN")]),
        }

    @property
    def cell_name(self) -> str:
        return self.side.cell_name + "_2s"

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        pins = dict(self.side.pin_positions)
        for pin in [p for p in pins if p.startswith(("BL", "YSEL")) or p == "PRECHN"]:
            metal, (x, y) = pins[pin]
            pins[_right_pin(pin)] = (metal, (self.right_x(x), y))
        for net, x in self.right_straps.items():
            pins[f"{net}.R"] = ("M3", (x, self.height / 2))
        return pins


def build_split_io_column(
    spec: SplitIoColumnSpec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """The one-sided block, then the mirrored leaf column, its gap and the shared sense lines."""
    spec = spec or SplitIoColumnSpec(compact=True)
    gdspy = require_gdspy()
    side = build_sideways_io_column(spec.side, lib=lib, draw_pin_labels=False)
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    cell.add(gdspy.CellReference(side))

    # ── The mirrored leaves (a reflection in y then a half turn mirrors x) ──
    leaves = spec.leaves
    group = next(
        r.ref_cell for r in side.references if r.ref_cell.name == leaves.group_cell_name
    )
    x_in = spec.right_leaves_x
    cell.add(gdspy.CellReference(group, origin=(x_in + leaves.width, spec.grid_offset),
                                 rotation=180, x_reflection=True))  # fmt: skip
    for row in range(spec.selects):
        for y in spec.bitline_ys(row).values():
            box(
                cell,
                "M2",
                spec.width - spec.entry_margin - PAD - HALF,
                y - HALF,
                spec.width,
                y + HALF,
            )

    # ── The right gap: the leaves' rails to their own straps ────────────────
    straps = spec.right_straps
    for y, net in spec.leaf_rails:
        x_strap = straps[net]
        box(cell, "M1", x_strap - HALF - _RAIL_OVERHANG, y - HALF, x_in, y + HALF)
        square(cell, "V1", x_strap, y)
        box(
            cell, "M2", x_strap - _PAD_HALF_X, y - HALF, x_strap + _PAD_HALF_X, y + HALF
        )
        square(cell, "V2", x_strap, y)
    for x in straps.values():
        m3_column(cell, x, 0, spec.height + spec.grid_offset + CAP)

    # ── SA/SAN on to the right group's tracks ───────────────────────────────
    # SAN's line runs on past SA's end, a track above it: two M4 pitches past
    # it, as on the left, or SA's line end sits too close beside it (M4.S.4).
    x_grid = 0 if spec.m4_grid is None else spec.m4_grid[0]
    ends = {
        net: m4_track(cell, y, xs, x_grid=x_grid)[1]
        for net, (y, xs) in spec.right_routes.items()
    }
    y_san = spec.right_routes["SAN"][0]
    if ends["SAN"] < ends["SA"] + 2 * M4_X_GRID:
        box(
            cell,
            "M4",
            ends["SAN"] - M4_HALF,
            y_san - M4_HALF,
            ends["SA"] + 2 * M4_X_GRID,
            y_san + M4_HALF,
        )

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin.split(".")[0], metal, origin)
    box(cell, "BOUNDARY", 0, 0, spec.width, spec.height)
    return cell
