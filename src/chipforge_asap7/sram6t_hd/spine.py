"""Two-sided 864 nm-tall (4 x 216 nm) pitch-matched column IO spine for 6T 1:1:1 HD SRAM.

Places left and right 216 nm 4:1 bitline precharge/mux groups (each with an
integrated 2-CPP N-well tap on its outer NWELL edge) around a shared 648 nm
``(162, 162)`` DRC-clean logic row-pair::

    ←─ left array                                                               right array ─→
    │mrg│tap│ L mux(4x216) │gap│DinLatch│WriteDrv│SenseAmp│OutLatch▼│tap│gap│ R mux │tap│mrg│
    │108│108│     540      │162│  432   │  648   │  702   │   756   │108│162│  540  │108│108│

Total footprint: ``4482 x 864 nm`` (``3.872 um^2`` with the 432 nm pitch-matched
8T static TG DIN latch; ``4050 x 864 nm`` with ``din_latch=None``) with:

* ``grid_offset = 0.0`` (every fin on ASAP7's canonical ``13.5 + 27*k`` nm
  grid -> zero ``FIN.S.1``).
* ``height = 864 nm = 18 * 48 nm`` exact M4 pitch -> every stacked column
  shares the same ``m4_grid = (0, phase)`` M4 phase (zero ``M4.AUX.*``).
* ``DinLatch`` width ``432 nm = lcm(24, 36, 48, 54, 108)`` -> preserves every
  M3/M4/M5/CPP/bitcell pitch phase when inserted left of ``WriteDriver``; its
  output ``Q`` bridges to ``WriteDriver.D`` on an internal M4 ``DL`` track
  aligned with ``QA`` (``> 1 um`` clear of ``QA``).
* Logic row-pair at ``logic_y = 54 nm`` (rails at ``54, 378, 702 nm``),
  >= 54 nm clear of every leaf rail (``0, 216, 432, 648, 864 nm``), tied into
  BOTH left and right supply straps so ``VDD`` and ``VSS`` form single
  connected nets across the entire spine.
* Dedicated N-well taps on the left mux, right mux, and logic column -> zero
  ``ACTIVE.LUP.1`` standalone AND physical body-tap LVS clean with
  ``tie_bodies=False`` under ``gdsbend``.
* ``tie_oe=True`` (default) ties ``OE = VDD`` and ``OEB = VSS`` on M4 inside
  the spine so ``Q`` is always driven, matching :mod:`chipforge_asap7.sram6t.column`'s
  pin contract identically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..devices.io_column import _block_devices, _right_pin, io_column_pins
from ..devices.output_latch import OutputLatchSpec, build_output_latch
from ..devices.row_support import RowSupportSpec, build_row_support
from ..devices.rowcell import (
    CAP,
    HALF,
    M4_HALF,
    PAD,
    V3_M3_CAP,
    label,
    m3_column,
    m4_track,
    square,
)
from ..devices.sense_amp_row import SenseAmpRowSpec, build_sense_amp_row
from ..devices.write_driver import WriteDriverSpec, build_write_driver
from ..layout.grid import GATE_PITCH
from ..layout.layers import box, require_gdspy
from ..layout.rules import M4_PITCH, M4_X_GRID
from .bitline_mux_216 import (
    NWELL_TAP_WIDTH,
    ROW_216,
    SidewaysMux216Spec,
    build_mux_nwell_tap_216,
    build_sideways_mux_216_group,
)
from .din_latch import DinLatchSpec, build_din_latch

__all__ = [
    "LOGIC_BAND_HEIGHT",
    "LOGIC_Y",
    "SplitIoColumn216Spec",
    "build_split_io_column_216",
    "spine_netlist",
    "spine_pins",
]

LOGIC_BAND_HEIGHT = (162, 162)
LOGIC_Y = 54  # 2 * 27 nm: fins stay on 13.5 + 27*k; rails 54/378/702 >= 54 nm from leaf rails
_GAP = 162  # 3 CPP supply gap
_STRAP_OFFSETS = (36, 108)  # from gap's mux-facing edge: VSS near mux, VDD near logic
_RAIL_OVERHANG = 5
_PAD_HALF_X = 15


def _default_dl() -> DinLatchSpec:
    return DinLatchSpec(band_height=LOGIC_BAND_HEIGHT)


def _default_sa() -> SenseAmpRowSpec:
    return SenseAmpRowSpec(band_height=LOGIC_BAND_HEIGHT)


def _default_wd() -> WriteDriverSpec:
    return WriteDriverSpec(band_height=LOGIC_BAND_HEIGHT, buffered_d=True)


def _default_ol() -> OutputLatchSpec:
    return OutputLatchSpec(band_height=LOGIC_BAND_HEIGHT, fingers=2)


@dataclass(frozen=True)
class SplitIoColumn216Spec:
    """Two-sided 864 nm column IO spine for the 216 nm 6T 1:1:1 HD bitcell.

    Args:
        selects: column mux ratio (default 4 -> 864 nm tall).
        entry_margin: bare M2 bitline entry margin on each array-facing side
            (108 nm = 2 CPP cleanly separates array tapcell NWELL from mux NWELL).
        nwell_tap: abut a 2-CPP (108 nm) N-well tap onto each mux group's outer
            NWELL edge so every pFET has an in-well tap standalone and in column.
        sense_amp, write_driver, output_latch: ``(162, 162)`` DRC-clean 648 nm
            logic row-pair cells placed side by side at ``logic_y = 54 nm``.
        tap: place a 2-CPP (108 nm) well/substrate tap right of the output latch.
        one_sense_phase: strap ``SAPRECHN`` to ``SAE`` internally (exposes ``SAE`` only).
        tie_oe: tie ``OE = VDD`` and ``OEB = VSS`` internally on M4 so ``Q`` is
            always driven (matches ``sram6t.column`` pin contract).
        m4_grid: ``(x_mod_24, y_mod_48)`` M4 routing grid; defaults to ``(0, 24)``
            so all six M4 routes land on exact 48 nm tracks strictly inside ``[0, 864]``.
    """

    selects: int = 4
    entry_margin: int = 108
    nwell_tap: bool = True
    din_latch: DinLatchSpec | None = field(default_factory=_default_dl)
    sense_amp: SenseAmpRowSpec = field(default_factory=_default_sa)
    write_driver: WriteDriverSpec = field(default_factory=_default_wd)
    output_latch: OutputLatchSpec = field(default_factory=_default_ol)
    tap: bool = True
    one_sense_phase: bool = True
    tie_oe: bool = True
    m4_grid: tuple[float, float] = (0.0, 12.0)
    reads = True
    writes = True
    two_sided = True
    row_pitch = ROW_216
    grid_offset = 0.0

    def __post_init__(self) -> None:
        if self.selects != 4:
            raise ValueError(f"SplitIoColumn216Spec currently supports 4:1 mux, got {self.selects}")
        if self.entry_margin < 54 or self.entry_margin % GATE_PITCH:
            raise ValueError(f"entry_margin must be a multiple of 54 nm >= 54, got {self.entry_margin}")
        logic_cells: list[Any] = [self.sense_amp, self.write_driver, self.output_latch]
        if self.din_latch is not None:
            logic_cells.append(self.din_latch)
        rows = {(c.band_height, c.vt) for c in logic_cells}
        if len(rows) != 1 or self.sense_amp.height != 648:
            raise ValueError(
                f"logic cells must share a 648 nm (162, 162) row-pair; got {sorted(rows)}"
            )
        x, y = self.m4_grid
        object.__setattr__(self, "m4_grid", (x % M4_X_GRID, y % M4_PITCH))

    @property
    def cells(self) -> tuple[str, ...]:
        return ("sense_amp", "write_driver", "output_latch")

    @property
    def leaves(self) -> SidewaysMux216Spec:
        return SidewaysMux216Spec(selects=self.selects, vt=self.sense_amp.vt)

    @property
    def mux(self) -> SidewaysMux216Spec:
        return self.leaves

    # ── Geometry ──────────────────────────────────────────────────────────────
    @property
    def height(self) -> int:
        return self.selects * ROW_216

    @property
    def tap_width(self) -> int:
        return NWELL_TAP_WIDTH if self.nwell_tap else 0

    @property
    def left_mux_x(self) -> int:
        return self.entry_margin + self.tap_width

    @property
    def left_gap_x(self) -> int:
        return self.left_mux_x + self.leaves.width

    @property
    def logic_x(self) -> int:
        return self.left_gap_x + _GAP

    @property
    def logic_y(self) -> int:
        return LOGIC_Y

    @property
    def logic_top(self) -> int:
        return self.logic_y + self.write_driver.height

    @property
    def din_latch_width(self) -> int:
        return self.din_latch.width if self.din_latch is not None else 0

    @property
    def logic_tap_width(self) -> int:
        return 2 * GATE_PITCH if self.tap else 0

    @property
    def right_gap_x(self) -> int:
        return (
            self.logic_x
            + self.din_latch_width
            + self.write_driver.width
            + self.sense_amp.width
            + self.output_latch.width
            + self.logic_tap_width
        )

    @property
    def right_mux_x(self) -> int:
        return self.right_gap_x + _GAP

    @property
    def width(self) -> int:
        return self.right_mux_x + self.leaves.width + self.tap_width + self.entry_margin

    @property
    def placements(self) -> dict[str, tuple[int, int]]:
        x, y = self.logic_x, self.logic_y
        dl = self.din_latch_width
        wd, sa, ol = self.write_driver.width, self.sense_amp.width, self.output_latch.width
        out: dict[str, tuple[int, int]] = {
            "write_driver": (x + dl, y),
            "sense_amp": (x + dl + wd, y),
            "output_latch": (x + dl + wd + sa, y),  # placed mirrored in y (bottom-left)
            "tap": (x + dl + wd + sa + ol, y),
        }
        if self.din_latch is not None:
            out["din_latch"] = (x, y)
        return out

    @property
    def left_straps(self) -> dict[str, int]:
        near, far = _STRAP_OFFSETS
        return {"VSS": self.left_gap_x + near, "VDD": self.left_gap_x + far}

    @property
    def right_straps(self) -> dict[str, int]:
        near, far = _STRAP_OFFSETS
        return {"VSS": self.right_mux_x - near, "VDD": self.right_mux_x - far}

    @property
    def leaf_rails(self) -> list[tuple[int, str]]:
        return [(k * ROW_216, "VDD" if k % 2 else "VSS") for k in range(self.selects + 1)]

    @property
    def logic_rails(self) -> list[tuple[int, str]]:
        return [(self.logic_y + y, net) for y, net in self.write_driver.rails]

    def bitline_ys(self, row: int) -> dict[str, float]:
        base = row * ROW_216
        y_bl, y_bln = self.leaves.bitline_entry
        if row % 2:
            return {"BL": base + ROW_216 - y_bl, "BLN": base + ROW_216 - y_bln}
        return {"BL": base + y_bl, "BLN": base + y_bln}

    def left_track_x(self, net: str) -> int:
        return self.left_mux_x + self.leaves.track_x[net]

    def right_x(self, x: float) -> float:
        return self.width - x

    def right_track_x(self, net: str) -> float:
        return self.right_x(self.left_track_x(net))

    # ── M4 Routes ─────────────────────────────────────────────────────────────
    def _on_track_down(self, y: float) -> float:
        off = (y - self.m4_grid[1]) % M4_PITCH
        return y - off

    def _on_track_up(self, y: float) -> float:
        off = (self.m4_grid[1] - y) % M4_PITCH
        return y + off

    @property
    def routes(self) -> dict[str, tuple[float, list[float]]]:
        """``net -> (y_m4, [x_v3, ...])`` on exact 48 nm M4 tracks for any M4 phase."""
        place = self.placements
        wd_x, sa_x, ol_x = (place[k][0] for k in ("write_driver", "sense_amp", "output_latch"))
        wd, sa, ol = self.write_driver.track_x, self.sense_amp.track_x, self.output_latch.track_x

        # y_sa in [129, 176] -> y_san in [177, 224] (inside SA stub [54, 242] with >= 18 nm margin).
        y_sa = self._on_track_down(176.0)
        y_san = y_sa + M4_PITCH
        # y_qa in [730, 777] -> y_qan in [778, 825] (above logic_top=702 and clear of top=864).
        y_qa = self._on_track_up(self.logic_top + 28.0)
        y_qan = y_qa + M4_PITCH

        routes: dict[str, tuple[float, list[float]]] = {
            "SA": (
                y_sa,
                [self.left_track_x("SA"), wd_x + wd["SA"], sa_x + sa["SA"], self.right_track_x("SA")],
            ),
            "SAN": (
                y_san,
                [self.left_track_x("SAN"), wd_x + wd["SAN"], sa_x + sa["SAN"], self.right_track_x("SAN")],
            ),
            "QA": (y_qa, [sa_x + sa["QA"], ol_x + ol["QA"]]),
            "QAN": (y_qan, [sa_x + sa["QAN"], ol_x + ol["QAN"]]),
        }
        if self.din_latch is not None:
            dl_x = place["din_latch"][0]
            # Bridge DinLatch.Q -> WriteDriver.D on y_qa (> 1 um left of QA,
            # >= 312 nm staggered from DinLatch.DIN on y_qa - M4_PITCH).
            routes["DL"] = (y_qa, [dl_x + self.din_latch.track_x["Q"], wd_x + wd["D"]])
        if self.tie_oe:
            y_oeb = y_sa - 2 * M4_PITCH  # [33, 80]
            y_oe = y_sa - M4_PITCH  # [81, 128]
            routes["OEB"] = (y_oeb, [ol_x + ol["OEB"], self.right_straps["VSS"]])
            routes["OE"] = (y_oe, [ol_x + ol["OE"], self.right_straps["VDD"]])
        return routes

    @property
    def sense_phase_strap(self) -> tuple[int, int, int] | None:
        if not self.one_sense_phase:
            return None
        sa = self.sense_amp
        x0, y0 = self.placements["sense_amp"]
        _, tie_mid, _ = sa.tie_levels
        return (x0 + sa.track_x["SAE"], y0 + tie_mid, y0 + sa.stack.seam_ys[1] - 17)

    @property
    def cell_name(self) -> str:
        sa, wd, ol = self.sense_amp, self.write_driver, self.output_latch
        gx, gy = (f"{v:g}".replace(".", "p") for v in self.m4_grid)
        dl_tag = (
            f"_dl{self.din_latch.n_fins}n{self.din_latch.p_fins}p"
            if self.din_latch is not None
            else "_nodl"
        )
        return (
            f"iocol216_x{self.selects}{dl_tag}_sa{sa.n_fingers}t{sa.tail_fingers}"
            f"_wd{wd.keeper_fins}_ol{ol.fingers}"
            f"{'_1ph' if self.one_sense_phase else ''}"
            f"{'_oe' if not self.tie_oe else ''}"
            f"{'_notap' if not self.nwell_tap else ''}"
            f"_g{gx}x{gy}_2s"
        )

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        pins: dict[str, tuple[str, tuple[float, float]]] = {}
        for row in range(self.selects):
            for net, y in self.bitline_ys(row).items():
                pins[f"{net}[{row}]"] = ("M2", (PAD, y))
        group = self.leaves.group_pin_positions()
        for row in range(self.selects):
            for net in ("YSEL", "YSELN"):
                metal, (x, y) = group[f"{net}[{row}]"]
                pins[f"{net}[{row}]"] = (metal, (self.left_mux_x + x, y))
        metal, (x, y) = group["PRECHN"]
        pins["PRECHN"] = (metal, (self.left_mux_x + x, y))
        for pin in [p for p in list(pins) if p.startswith(("BL", "YSEL")) or p == "PRECHN"]:
            metal, (x, y) = pins[pin]
            pins[_right_pin(pin)] = (metal, (self.right_x(x), y))

        place = self.placements

        def take(cell_spec: Any, key: str, names: tuple[str, ...], *, mirrored: bool = False) -> None:
            ox, oy = place[key]
            for pin, (m, (px, py)) in cell_spec.pin_positions.items():
                if pin in names:
                    pins[pin] = (m, (ox + px, oy + (cell_spec.height - py if mirrored else py)))

        if self.one_sense_phase:
            m, (px, py) = self.sense_amp.pin_positions["SAPRECHN"]
            ox, oy = place["sense_amp"]
            pins["SAE"] = (m, (ox + px, oy + py))
        else:
            take(self.sense_amp, "sense_amp", ("SAE", "SAPRECHN"))
        if self.din_latch is not None:
            take(self.din_latch, "din_latch", ("DIN", "DLCK", "DLCKB"))
            take(self.write_driver, "write_driver", ("WRENA", "WRENAN"))
        else:
            take(self.write_driver, "write_driver", ("D", "WRENA", "WRENAN"))
        ol_pins = ("Q",) if self.tie_oe else ("OE", "OEB", "Q")
        take(self.output_latch, "output_latch", ol_pins, mirrored=True)
        for net, sx in self.left_straps.items():
            pins[net] = ("M3", (sx, self.height / 2))
        for net, sx in self.right_straps.items():
            pins[f"{net}.R"] = ("M3", (sx, self.height / 2))
        return pins


def spine_pins(spec: SplitIoColumn216Spec) -> tuple[str, ...]:
    """External pins of the 216 nm split spine."""
    raw = io_column_pins(spec)  # type: ignore[arg-type]
    out: list[str] = []
    for p in raw:
        if spec.tie_oe and p in ("OE", "OEB"):
            continue
        if spec.din_latch is not None and p == "D":
            out.extend(("DIN", "DLCK", "DLCKB"))
        else:
            out.append(p)
    return tuple(out)


def spine_netlist(spec: SplitIoColumn216Spec, name: str | None = None) -> str:
    """Flat BSIM-CMG subcircuit of the two-sided 216 nm spine."""
    title = name or spec.cell_name
    n_band, p_band = spec.leaves.bands
    tie_map = {"OE": "VDD", "OEB": "VSS"} if spec.tie_oe else {}
    has_dl = spec.din_latch is not None
    lines = [
        "* ASAP7 216 nm two-sided column IO spine (2-fin mux + 648 nm latch/write/sense/output)",
        f".SUBCKT {title} {' '.join(spine_pins(spec))}",
    ]
    if spec.din_latch is not None:
        dl_shared = {"DIN", "DLCK", "DLCKB", "VDD", "VSS"}
        for device, d, g, s, flavor, fins in spec.din_latch.devices:
            band = n_band if flavor == "n" else p_band
            bulk = "VSS" if flavor == "n" else "VDD"
            nets = [
                "DL" if net == "Q" else (net if net in dl_shared else f"dl_{net}")
                for net in (d, g, s)
            ]
            lines.append(
                f"Mdl_{device[1:]} {nets[0]} {nets[1]} {nets[2]} {bulk} {band.spec.model} "
                f"nfin={fins} l={band.spec.gate_length}n nf=1 m=1"
            )
    for device, d, g, s, flavor, fins, tag in _block_devices(spec):  # type: ignore[arg-type]
        band = n_band if flavor == "n" else p_band
        bulk = "VSS" if flavor == "n" else "VDD"
        if has_dl and tag == "wd":
            d, g, s = ("DL" if net == "D" else net for net in (d, g, s))
        d, g, s = (tie_map.get(net, net) for net in (d, g, s))
        lines.append(
            f"{device} {d} {g} {s} {bulk} {band.spec.model} "
            f"nfin={fins} l={band.spec.gate_length}n nf=1 m=1"
        )
    lines += [f".ENDS {title}", ".END", ""]
    return "\n".join(lines)


def _draw_supply_gap(
    cell: Any,
    straps: dict[str, int],
    *,
    mux_edge: int,
    mux_sign: int,
    logic_edge: int,
    logic_sign: int,
    leaf_rails: list[tuple[int, str]],
    logic_rails: list[tuple[int, str]],
    height: int,
) -> None:
    """Tie both leaf rails and logic rails across a 162 nm gap to VSS/VDD M3 straps."""
    for rails, edge, sign, has_m2_rail in (
        (leaf_rails, mux_edge, mux_sign, True),
        (logic_rails, logic_edge, logic_sign, False),
    ):
        for y, net in rails:
            x_strap = straps[net]
            reach = x_strap + sign * (HALF + _RAIL_OVERHANG)
            x0, x1 = sorted((edge, reach))
            box(cell, "M1", x0, y - HALF, x1, y + HALF)
            square(cell, "V1", x_strap, y)
            if has_m2_rail:
                # Bridge straight into the leaf's edge-to-edge M2 rail (same net, eliminates M2.S.4).
                m2_lo, m2_hi = sorted((edge, x_strap + sign * _PAD_HALF_X))
                box(cell, "M2", m2_lo, y - HALF, m2_hi, y + HALF)
            else:
                box(cell, "M2", x_strap - _PAD_HALF_X, y - HALF, x_strap + _PAD_HALF_X, y + HALF)
            square(cell, "V2", x_strap, y)
    for x in straps.values():
        m3_column(cell, x, -CAP, height + CAP)


def build_split_io_column_216(
    spec: SplitIoColumn216Spec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Build the two-sided 216 nm pitch-matched column IO spine (gdspy, nm units)."""
    spec = spec or SplitIoColumn216Spec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )

    def reuse(cname: str, build: Any) -> Any:
        existing = lib.cells.get(cname) if lib is not None else None
        return existing if existing is not None else build()

    # ── Left and right 4:1 mux groups (+ outer N-well taps) ───────────────────
    leaves = spec.leaves
    group = reuse(
        leaves.group_cell_name,
        lambda: build_sideways_mux_216_group(leaves, lib=lib, draw_pin_labels=False),
    )
    cell.add(gdspy.CellReference(group, origin=(spec.left_mux_x, 0)))
    cell.add(
        gdspy.CellReference(
            group,
            origin=(spec.right_mux_x + leaves.width, 0),
            rotation=180,
            x_reflection=True,
        )
    )
    if spec.nwell_tap:
        nw_tap = reuse(
            f"mux_nwell_tap216_x{spec.selects}",
            lambda: build_mux_nwell_tap_216(spec.selects, lib=lib),
        )
        cell.add(gdspy.CellReference(nw_tap, origin=(spec.entry_margin, 0)))
        cell.add(
            gdspy.CellReference(
                nw_tap,
                origin=(spec.width - spec.entry_margin, 0),
                rotation=180,
                x_reflection=True,
            )
        )

    # Bitline M2 entry bridges across left and right entry margins.
    for row in range(spec.selects):
        for y in spec.bitline_ys(row).values():
            box(cell, "M2", 0, y - HALF, spec.entry_margin + PAD + HALF, y + HALF)
            box(
                cell,
                "M2",
                spec.width - spec.entry_margin - PAD - HALF,
                y - HALF,
                spec.width,
                y + HALF,
            )

    # ── Shared 648 nm (162, 162) logic row-pair at y = 54 nm ──────────────────
    place = spec.placements
    if spec.din_latch is not None:
        dl_cell = reuse(
            spec.din_latch.cell_name,
            lambda: build_din_latch(spec.din_latch, lib=lib, draw_pin_labels=False),
        )
        cell.add(gdspy.CellReference(dl_cell, origin=place["din_latch"]))
    wd_cell = reuse(
        spec.write_driver.cell_name,
        lambda: build_write_driver(spec.write_driver, lib=lib, draw_pin_labels=False),
    )
    sa_cell = reuse(
        spec.sense_amp.cell_name,
        lambda: build_sense_amp_row(spec.sense_amp, lib=lib, draw_pin_labels=False),
    )
    ol_cell = reuse(
        spec.output_latch.cell_name,
        lambda: build_output_latch(spec.output_latch, lib=lib, draw_pin_labels=False),
    )
    cell.add(gdspy.CellReference(wd_cell, origin=place["write_driver"]))
    cell.add(gdspy.CellReference(sa_cell, origin=place["sense_amp"]))
    ol_x, ol_y = place["output_latch"]
    cell.add(
        gdspy.CellReference(
            ol_cell, origin=(ol_x, ol_y + spec.output_latch.height), x_reflection=True
        )
    )
    if spec.tap:
        tap_spec = RowSupportSpec(stack=spec.write_driver.stack, kind="tap", width_cpp=2)
        tap_cell = reuse(tap_spec.cell_name, lambda: build_row_support(tap_spec, lib=lib))
        cell.add(gdspy.CellReference(tap_cell, origin=place["tap"]))

    # ── Supply straps in both left and right gaps ─────────────────────────────
    _draw_supply_gap(
        cell,
        spec.left_straps,
        mux_edge=spec.left_gap_x,
        mux_sign=+1,
        logic_edge=spec.logic_x,
        logic_sign=-1,
        leaf_rails=spec.leaf_rails,
        logic_rails=spec.logic_rails,
        height=spec.height,
    )
    _draw_supply_gap(
        cell,
        spec.right_straps,
        mux_edge=spec.right_mux_x,
        mux_sign=-1,
        logic_edge=spec.right_gap_x,
        logic_sign=+1,
        leaf_rails=spec.leaf_rails,
        logic_rails=spec.logic_rails,
        height=spec.height,
    )

    # ── M4 routes (exact 48 nm tracks, 24 nm x-grid, staggered ends for M4.S.4)
    top = spec.logic_top
    x_grid = spec.m4_grid[0]
    m4_spans: dict[str, tuple[float, float]] = {}
    for net, (y, xs) in spec.routes.items():
        if net in ("QA", "QAN"):
            for x in xs:
                m3_column(cell, x, top - CAP, y + V3_M3_CAP)
        elif net == "DL":
            # WriteDriver.D stops at logic_y + 617 = 671 nm; DinLatch.Q reaches logic_top = 702 nm.
            for x in xs:
                m3_column(cell, x, top - 45, y + V3_M3_CAP)
        elif net == "OEB" and y - V3_M3_CAP < spec.logic_y:
            # Ensure V3 on OEB's M3 stub has full V3_M3_CAP below its centre.
            m3_column(cell, xs[0], y - V3_M3_CAP, spec.logic_y + CAP)
        m4_spans[net] = m4_track(cell, y, xs, x_grid=x_grid)

    if spec.din_latch is not None:
        # Extend DinLatch.DIN M3 upward above logic_top so the stack's DIN<i> M4
        # drop on y_din = y_qa - M4_PITCH (up to 729 nm across phases) keeps full V3_M3_CAP.
        y_din_max = spec.routes["QA"][0] - M4_PITCH
        din_x = place["din_latch"][0] + spec.din_latch.track_x["DIN"]
        m3_column(cell, din_x, top - CAP, y_din_max + V3_M3_CAP)

    # Ensure SAN extends >= 2 * M4_X_GRID (48 nm) past SA on both ends (M4.S.4).
    y_san = spec.routes["SAN"][0]
    sa_lo, sa_hi = m4_spans["SA"]
    san_lo, san_hi = m4_spans["SAN"]
    if san_lo > sa_lo - 2 * M4_X_GRID:
        box(cell, "M4", sa_lo - 2 * M4_X_GRID, y_san - M4_HALF, san_lo + M4_HALF, y_san + M4_HALF)
    if san_hi < sa_hi + 2 * M4_X_GRID:
        box(cell, "M4", san_hi - M4_HALF, y_san - M4_HALF, sa_hi + 2 * M4_X_GRID, y_san + M4_HALF)

    if strap := spec.sense_phase_strap:
        sx, y0, y1 = strap
        m3_column(cell, sx, y0, y1)

    # Extend Q's M3 column upward through OutputLatch's empty upper-right half (x = ol_x + 486,
    # 282 nm clear of QA/QAN) to y = 836 nm so the stack's Q drop sits cleanly above D/WRENA/WRENAN
    # and the supply ties, allowing DL<i> and DOUT<i> to share one M5 track cleanly.
    q_x = ol_x + spec.output_latch.track_x["Q"]
    m3_column(cell, q_x, ol_y + 200, spec.height - 28)

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin.split(".")[0], metal, origin)
    box(cell, "BOUNDARY", 0, 0, spec.width, spec.height)
    return cell
