"""The 6T 1:1:1 HD macro's clocking, control, decode, sizing, and flat periphery CDL.

Mirrors :mod:`chipforge_asap7.sram6t.periphery` for the 108 x 216 nm 1:1:1 HD
bitcell and its 4,050 x 864 nm two-sided column IO spine:

* **Column height:** ``COLUMN_UM = 4 * 0.216 = 0.864 um`` (-20.0% wordline length
  and M3 resistance per bit vs 1:2:2).
* **Wordline pass-gate cap:** 1-fin pass gates (half of 1:2:2's 2-fin pass gates).
* **Mux / precharge fanout:** 2-fin sideways leaves (``SELECT_FINS_PER_BIT = 4``,
  ``PRECHN_FINS_PER_BIT = 32`` — 33% lighter than 1:2:2's 3-fin leaves).
* **Control-end width:** matches the 4,050 nm 216 nm spine (+594 nm wider than
  the compact 270 nm spine, giving extra M5 riser room for wide macros).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property

from ..devices.driver_slice import RUNSET_ACTIVE_FINS, DriverSliceSpec
from ..devices.gate_row import Gate, GateRowSpec
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_netlist import Transistor
from ..devices.rom_wire import OHM_PER_UM, WIRE_FF_PER_UM
from ..devices.sizing import LogicalEffortModel, size_decoder
from ..sram1r1w.periphery import (
    FINGER_FINS,
    _fingers,
    _gate_row,
    _latch_row,
    _slice_driver,
    _slice_nand,
    _taper,
)
from ..sram6t.periphery import (
    B_SPLIT_FINGERS,
    B_SPLIT_WIDE_BITS,
    B_SPLIT_WIDE_FINGERS,
    B_SPLIT_WIDE_WORDLINES,
    BITCELL_NM,
    GATE_PITCH_NM,
    GATE_TAPS,
    HALF_END_NM,
    LATCH_TAP_NM,
    LCK_RISER_UM,
    PRECHN_FEED_OHM,
    PRECHN_HEAD_UM,
    PRECHN_LINK_M5_UM,
    PRECHN_M3_NM,
    PRECHN_ROW_STAGES,
    PRECHN_ROWS,
    PRECHN_ROWS_BITS,
    PRECHN_STRAP_NM,
    ROW_TAP_REACH_NM,
    SAE_FEED_OHM,
    SAE_FINS_PER_BIT,
    SAE_ROW_STAGES,
    SIDES,
    SLICE_NAND_FINS,
    STRIP_OVERHANG_NM,
    SUPPLY_MARGIN_NM,
    WIDE_STACK_BITS,
    WIDE_WORDLINE_BITS,
    WIDE_WORDLINE_M3_NM,
    WORDLINE_M3_FF_PER_UM,
    WRENAN_FINS_PER_BIT,
    _b_unit_columns,
    _tapped,
    access_latch_row,
    auto_control_fingers,
    auto_done_delay,
    b_driver_rows,
    control_row,
    controller_nets,
    driver_row,
    driver_row_nets,
    latch_track_rc,
    literal_row,
    m3_line_ff_per_um,
    mode_row,
    prechn_chain_idle,
    rank_row,
    replica_row,
    select_row,
    split_replica_row,
    wordline_net,
    wordline_ohm_per_um,
)
from ..sram6t.periphery import (
    WORDLINE_GATE_FF_PER_CELL as _WL_GATE_FF_122,
)
from ..verification.stack import WIRE_CORNER
from .array import TWO_TAP_WORDLINES, WORDLINE_M3_NM
from .column import MUX, ColumnSpec, column_netlist, column_pins, io_spec

__all__ = [
    "COLUMN_UM",
    "DLCK_FANOUT",
    "DLCK_FINS_PER_BIT",
    "PRECHN_FINS_PER_BIT",
    "SELECT_FINS_PER_BIT",
    "WORDLINE_FF_PER_CELL",
    "WORDLINE_GATE_FF_PER_CELL",
    "WRENAN_FINS_PER_BIT",
    "MacroSpec",
    "access_latch_row",
    "auto_control_fingers",
    "auto_done_delay",
    "b_driver_rows",
    "control_row",
    "controller_nets",
    "decode_devices",
    "driver_row",
    "driver_row_nets",
    "hd_mode_row",
    "latch_track_rc",
    "literal_row",
    "m3_line_ff_per_um",
    "macro_cdl",
    "macro_devices",
    "macro_pins",
    "mode_row",
    "prechn_chain_idle",
    "rank_row",
    "replica_row",
    "select_row",
    "split_replica_row",
    "wordline_ff_per_cell",
    "wordline_net",
    "wordline_ohm_per_um",
]

#: One 1:1:1 HD column height (um): 4 x 216 nm = 0.864 um.
COLUMN_UM = MUX * 0.216
#: 1-fin pass-gate wordline load per 1:1:1 cell (half of 1:2:2's 2-fin pass gates).
WORDLINE_GATE_FF_PER_CELL = 0.5 * _WL_GATE_FF_122
#: 2-fin sideways mux leaf loads (vs 6 and 48 fins in 1:2:2's 3-fin leaves).
SELECT_FINS_PER_BIT = 4
PRECHN_FINS_PER_BIT = 32
PRECHN_FANOUT = 8
#: 2-fin pitch-matched DIN latch clock loads (4 fins/bit on each of DLCK & DLCKB).
DLCK_FINS_PER_BIT = 4
DLCK_FANOUT = 8
_DLCK_M5_FF_PER_UM = 0.135
_DLCK_BAND_UM = 4.0


def wordline_ff_per_cell(m3_nm: int = WORDLINE_M3_NM) -> float:
    """What one 1:1:1 HD cell presents to its wordline: 1-fin pass gates + 0.216 um M3."""
    return WORDLINE_GATE_FF_PER_CELL + 0.216 * WORDLINE_M3_FF_PER_UM[m3_nm]


WORDLINE_FF_PER_CELL = wordline_ff_per_cell()


@dataclass(frozen=True)
class MacroSpec:
    """A ``2 * wordlines * 4`` word by `bits` split 6T 1:1:1 HD SRAM macro.

    Args:
        wordlines: word slots per half-array (power of two, 4 to 512).
        bits: data bits, one 864 nm split column each; upper half takes ``ceil(bits / 2)``.
        done_delay: odd inverter count from ``SAMPLE`` to ``DONE``.
        replica_cells: 1:1:1 replica cells discharging ``RBLR``.
        control_fingers: controller output driver fingers.
    """

    wordlines: int = 16
    bits: int = 2
    done_delay: int | None = None
    replica_cells: int = 2
    control_fingers: int | None = None
    decap: bool = True
    power_gate: bool = False
    model: LogicalEffortModel = field(default_factory=LogicalEffortModel, repr=False)

    def __post_init__(self) -> None:
        w = self.wordlines
        if not 4 <= w <= 512 or w & (w - 1):
            raise ValueError(f"wordlines must be a power of two, 4 to 512, got {w}")
        if self.bits < 2:
            raise ValueError(f"bits must be at least 2, one per half, got {self.bits}")
        if self.done_delay is None:
            object.__setattr__(self, "done_delay", auto_done_delay(w, self.bits))
        if self.control_fingers is None:
            object.__setattr__(self, "control_fingers", auto_control_fingers(w, self.bits))
        if self.done_delay < 1 or self.done_delay % 2 == 0:
            raise ValueError(f"done_delay must be odd and positive, got {self.done_delay}")
        if self.control_fingers < 1:
            raise ValueError(f"control_fingers must be positive, got {self.control_fingers}")
        if not 1 <= self.replica_cells <= w:
            raise ValueError(f"replica_cells must be 1..{w}, got {self.replica_cells}")
        if self.power_gate:
            raise NotImplementedError(
                "MacroSpec(power_gate=True) is not yet wired for full macro assembly; "
                "use sram6t_hd.wing_blocks.build_pg_header / build_wing_pg_header_array "
                "for standalone sleep-header cells."
            )
        if self.driver_row is not None and self.driver_row.width > self.control_width_nm:
            raise ValueError(
                f"MacroSpec(wordlines={w}, bits={self.bits}) is undrawable: "
                f"PRECHN/SAE driver row ({self.driver_row.width} nm) exceeds "
                f"control_end width ({self.control_width_nm} nm)"
            )

    @property
    def words(self) -> int:
        return 2 * self.wordlines * MUX

    @property
    def address_bits(self) -> int:
        return self.words.bit_length() - 1

    @property
    def side_bit(self) -> int:
        return self.address_bits - 1

    @property
    def upper_bits(self) -> int:
        return self.address_bits - 4

    @property
    def slices(self) -> int:
        return self.wordlines // 4

    @property
    def halves(self) -> dict[str, range]:
        h = (self.bits + 1) // 2
        return {"U": range(h), "L": range(h, self.bits)}

    def half_of(self, bit: int) -> str:
        return "U" if bit in self.halves["U"] else "L"

    def location(self, address: int) -> dict[str, int | str]:
        return self.column.location(address)

    @property
    def wordline_m3_nm(self) -> int:
        return WIDE_WORDLINE_M3_NM if self.bits > WIDE_WORDLINE_BITS else WORDLINE_M3_NM

    @property
    def wordline_ohm_per_um(self) -> float:
        return wordline_ohm_per_um(self.wordline_m3_nm)

    @property
    def prechn_strap_nm(self) -> int:
        return PRECHN_STRAP_NM if self.bits > PRECHN_ROWS_BITS else 0

    @property
    def prechn_m3_nm(self) -> int:
        return PRECHN_M3_NM + self.prechn_strap_nm

    @property
    def wordline_wire_ff_per_um(self) -> float:
        return WORDLINE_M3_FF_PER_UM[self.wordline_m3_nm]

    @property
    def column(self) -> ColumnSpec:
        return ColumnSpec(
            self.wordlines,
            bottom=False,
            top=False,
            wordline_m3=self.wordline_m3_nm,
            prechn_strap=self.prechn_strap_nm,
        )

    def column_of(self, bit: int) -> ColumnSpec:
        bits = self.halves[self.half_of(bit)]
        j = bits.index(bit)
        return replace(self.column, bottom=j == 0, top=j == len(bits) - 1)

    @property
    def name(self) -> str:
        base = f"sram6t_hd_{self.words}x{self.bits}"
        return base if self.decap else f"{base}_nodecap"

    @property
    def wordline_load_ff(self) -> float:
        return wordline_ff_per_cell(self.wordline_m3_nm) * len(self.halves["U"]) * MUX

    @property
    def slice_stage_effort(self) -> float:
        def nand_fins(effort: float) -> int:
            return size_decoder(self.wordline_load_ff, self.wordlines, stage_effort=effort).nand_rows[0][0]

        effort = 5.5
        while nand_fins(effort) > SLICE_NAND_FINS:
            effort += 0.25
        return effort

    @cached_property
    def slice(self) -> DriverSliceSpec:
        sizing = size_decoder(
            self.wordline_load_ff, self.wordlines, stage_effort=self.slice_stage_effort
        )
        return DriverSliceSpec.from_sizing(sizing, max_active_fins=RUNSET_ACTIVE_FINS)

    # ── Sizing ────────────────────────────────────────────────────────────────
    @property
    def _slice_input_fins(self) -> int:
        nand = self.slice.nand
        return nand.fingers * (nand.n_band.spec.fins + nand.p_band.spec.fins)

    @property
    def select_fingers(self) -> int:
        return _fingers(SELECT_FINS_PER_BIT * self.bits)

    @property
    def b_fingers(self) -> tuple[int, ...]:
        return _taper(_fingers(4 * self.slices * self._slice_input_fins))

    @property
    def sae_fingers(self) -> tuple[int, ...]:
        chain, rows = _taper(_fingers(SAE_FINS_PER_BIT * self.bits)), self.prechn_rows
        head = len(chain) - (min(SAE_ROW_STAGES, len(chain) - 1) if rows else 0)
        return (*chain[:head], *(rows * math.ceil(f / rows) for f in chain[head:]))

    @property
    def sae_row_stages(self) -> int:
        return min(SAE_ROW_STAGES, len(self.sae_fingers) - 1) if self.prechn_rows else 0

    @property
    def sae_link(self) -> str | None:
        stages = self.sae_row_stages
        return f"SAE_T{len(self.sae_fingers) - 1 - stages}" if stages else None

    @property
    def prechn_load_fins(self) -> int:
        return PRECHN_FINS_PER_BIT * (self.bits + 1) + FINGER_FINS * self.pn_fingers

    @property
    def prechn_rows(self) -> int:
        return PRECHN_ROWS if self.bits > PRECHN_ROWS_BITS else 0

    @property
    def prechn_m5_tracks(self) -> int:
        return 2 if self.prechn_rows else 1

    @property
    def prechn_fingers(self) -> tuple[int, ...] | None:
        rows = self.prechn_rows
        if not rows:
            return None
        last = rows * math.ceil(self.prechn_load_fins / (PRECHN_FANOUT * FINGER_FINS * rows))
        chain = _taper(last)
        head = len(chain) - min(PRECHN_ROW_STAGES, len(chain) - 1)
        return (*chain[:head], *(rows * math.ceil(f / rows) for f in chain[head:]))

    @property
    def prechn_feed_ohm(self) -> tuple[float, float] | None:
        if not self.prechn_rows:
            return None
        fingers = self.prechn_fingers[-1] // self.prechn_rows
        if fingers <= GATE_TAPS:
            return {"typical": (125.0, 120.0), "roadmap": (180.0, 170.0), "maximum": (230.0, 215.0)}[WIRE_CORNER]
        if self.wordline_m3_nm == 54 and fingers <= 2 * GATE_TAPS:
            return {"typical": (130.0, 85.0), "roadmap": (200.0, 120.0), "maximum": (265.0, 150.0)}[WIRE_CORNER]
        return PRECHN_FEED_OHM

    @property
    def sae_feed_ohm(self) -> tuple[float, float] | None:
        if not self.sae_row_stages:
            return None
        if self.wordline_m3_nm == 54 and self.sae_fingers[-1] // self.prechn_rows <= 10:
            return {"typical": (160.0, 105.0), "roadmap": (260.0, 155.0), "maximum": (345.0, 200.0)}[WIRE_CORNER]
        return SAE_FEED_OHM[self.sae_m5_tracks]

    @property
    def prechn_row_wiring(self) -> dict[str, tuple[str, float, float]] | None:
        return self.prechn_row_wiring_on(OHM_PER_UM)

    def prechn_row_wiring_on(
        self, ohm_per_um: Mapping[str, float]
    ) -> dict[str, tuple[str, float, float]] | None:
        rows, chain = self.prechn_rows, self.prechn_fingers
        if not rows:
            return None
        head = self.row_x_nm / 1000 + PRECHN_HEAD_UM
        tail = chain[-self.prechn_row_stages :]
        reach = (sum(tail) / rows + 2 * len(tail)) * GATE_PITCH_NM / 1000
        trunk = max(0.0, self.control_width_nm / 2000 - reach - head)
        m5 = PRECHN_LINK_M5_UM / 2
        track = chain[-1] / rows * GATE_PITCH_NM / 1000
        wiring = {
            f"C_{self.prechn_link}": (
                "rows",
                ohm_per_um["M4"] * trunk + ohm_per_um["M5"] * m5,
                WIRE_FF_PER_UM * (trunk + 2 * PRECHN_LINK_M5_UM),
            ),
        }
        for r in range(rows):
            wiring[f"P{r}_PRECHN_T{len(chain) - 2}"] = (
                "gates",
                ohm_per_um["M2"] * track / 2,
                WIRE_FF_PER_UM * track,
            )
        return wiring

    @property
    def prechn_row_stages(self) -> int:
        chain = self.prechn_fingers
        return min(PRECHN_ROW_STAGES, len(chain) - 1) if chain else 0

    @property
    def sae_m5_tracks(self) -> int:
        if self.bits <= 16:
            return 1
        return 2 if self.bits <= WIDE_STACK_BITS else 4

    @property
    def wrena_m5_tracks(self) -> int:
        """Parallel M5 risers for ``wrena`` / ``wrenan``: two tracks past
        256 wordlines and 64 bits so the far write driver finishes bitline
        discharge before WL rises even at FF + maximum-resistance wires."""
        return 2 if self.wordlines > TWO_TAP_WORDLINES and self.bits > WIDE_STACK_BITS else 1

    @property
    def dlck_m5_tracks(self) -> int:
        """Parallel M5 risers per net for ``DLCK`` / ``DLCKB`` (2 past 64 bits, 1 to 64)."""
        return 2 if self.bits > WIDE_STACK_BITS else 1

    @property
    def dlck_fingers(self) -> tuple[int, int]:
        """``(f_dlckb, f_dlck)`` inverter fingers for ``DLCKB = NOT(LCK)`` and
        ``DLCK = NOT(DLCKB)``, sized at ``DLCK_FANOUT = 8`` for both half-stacks'
        pitch-matched 2-fin DIN latch clock gates plus M5 riser capacitance."""
        c_fin = self.model.c_fin_fF
        hu = len(self.halves["U"])
        stack_um = max(0.5, hu - 1) * COLUMN_UM
        c_wire_half = self.dlck_m5_tracks * (stack_um + _DLCK_BAND_UM) * _DLCK_M5_FF_PER_UM
        c_gate_half = hu * DLCK_FINS_PER_BIT * c_fin
        eq_fins = 2.0 * (c_wire_half + c_gate_half) / c_fin
        f_dlck = max(1, math.ceil(eq_fins / (DLCK_FANOUT * FINGER_FINS)))
        f_dlckb = max(
            1,
            math.ceil((eq_fins + FINGER_FINS * f_dlck) / (DLCK_FANOUT * FINGER_FINS)),
        )
        return (f_dlckb, f_dlck)

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def controller(self) -> GateRowSpec:
        return control_row(
            self.done_delay,
            self.control_fingers,
            self.prechn_fingers,
            self.prechn_row_stages,
            self.latch_clock_fingers,
        )

    @property
    def prechn_link(self) -> str | None:
        if not self.prechn_rows:
            return None
        return f"PRECHN_T{len(self.prechn_fingers) - self.prechn_row_stages - 1}"

    @property
    def driver_row(self) -> GateRowSpec | None:
        return driver_row(self)  # type: ignore[arg-type]

    @property
    def b_split(self) -> bool:
        wide = self.bits > B_SPLIT_WIDE_BITS and self.wordlines > B_SPLIT_WIDE_WORDLINES
        return self.b_fingers[-1] > (B_SPLIT_WIDE_FINGERS if wide else B_SPLIT_FINGERS)

    @property
    def b_unit(self) -> tuple[int, int]:
        return -(-self.b_fingers[-1] // 8), -(-self.b_fingers[-2] // 4)

    @property
    def b_rows(self) -> int:
        if not self.b_split:
            return 0
        room = (min(self.control_width_nm // 2, ROW_TAP_REACH_NM) - LATCH_TAP_NM) // GATE_PITCH_NM - 2
        return 1 if 4 * _b_unit_columns(self) <= room else 2  # type: ignore[arg-type]

    @property
    def half_end_nm(self) -> int:
        """Outer half-array perimeter width (nm): filler + cap (+ cap_tap above 256 WL)."""
        return HALF_END_NM + (BITCELL_NM if self.wordlines > TWO_TAP_WORDLINES else 0)

    @property
    def strip_middles_nm(self) -> tuple[int, int]:
        half = self.half_end_nm + (self.wordlines + 2) * BITCELL_NM
        middle = STRIP_OVERHANG_NM + half // 2 - SUPPLY_MARGIN_NM
        return middle, self.control_width_nm - SUPPLY_MARGIN_NM - middle

    @property
    def b_riser_nm(self) -> dict[int, tuple[int, int]]:
        out: dict[int, list[int]] = {j: [] for j in range(4)}
        for cells in b_driver_rows(self):  # type: ignore[arg-type]
            for x0, row, nets in cells:
                for gate in row.gates:
                    if gate.out.startswith("BM"):
                        net = nets[gate.ins[0]]
                        middle = (row.placement[0][gate.out] + (gate.columns + 1) / 2) * GATE_PITCH_NM
                        out[int(net[2])].append(round(x0 + middle))
        return {j: (xs[0], xs[1]) for j, xs in out.items()}

    @property
    def mode(self) -> GateRowSpec:
        return hd_mode_row(self)

    @property
    def control_width_nm(self) -> int:
        """Control end width matching the 4,482 nm 216 nm spine."""
        half = self.half_end_nm + (self.wordlines + 2) * BITCELL_NM
        return 2 * half + io_spec().width + 2 * STRIP_OVERHANG_NM - SUPPLY_MARGIN_NM

    @property
    def control_row_nm(self) -> int:
        return min(self.control_width_nm - GATE_PITCH_NM, ROW_TAP_REACH_NM)

    @property
    def row_x_nm(self) -> int:
        spare = (self.control_width_nm - GATE_PITCH_NM - self.control_row_nm) // 2
        return max(0, spare // (2 * BITCELL_NM) * (2 * BITCELL_NM))

    @property
    def access_latches(self) -> tuple[tuple[tuple[str, str], ...], ...]:
        """Centre-band access latches: ``ADDR`` and ``WEB`` only (``DIN`` is
        latched pitch-matched inside each column's 864 nm IO spine)."""
        a = self.address_bits
        access = [(f"ADDR<{k}>", f"AL<{k}>") for k in range(a)] + [("WEB", "RE")]
        room = self.control_row_nm - LATCH_TAP_NM
        fit = 1
        while fit < len(access) and access_latch_row(fit + 1).width <= room:
            fit += 1
        share = -(-len(access) // -(-len(access) // fit))
        return tuple(tuple(access[k : k + share]) for k in range(0, len(access), share))

    @property
    def latch_rows(self) -> tuple[RomAddressLatchRowSpec, ...]:
        rows = []
        for c, chunk in enumerate(self.access_latches):
            row = access_latch_row(len(chunk))
            room = (self.control_row_nm - LATCH_TAP_NM - row.width) // GATE_PITCH_NM
            centre = (
                (self.control_width_nm - row.width) // (2 * GATE_PITCH_NM)
                - self.row_x_nm // GATE_PITCH_NM
            )
            offset = (centre if centre <= room else 0) + c % 2
            rows.append(replace(row, offset=max(0, min(room, offset))))
        return tuple(rows)

    @property
    def latch_clock_fingers(self) -> int:
        f_dlckb, _ = self.dlck_fingers
        return _fingers(
            FINGER_FINS * (sum(row.clock_fingers[0] for row in self.latch_rows) + f_dlckb)
        )

    @property
    def lck_wire(self) -> tuple[float, float]:
        return self.lck_wire_on(OHM_PER_UM)

    def lck_wire_on(self, ohm_per_um: Mapping[str, float]) -> tuple[float, float]:
        row = self.controller
        nand = next(g for g in row.gates if g.out == "LCK")
        lead = max(self.latch_rows, key=lambda r: r.width)
        trunk_um = abs(lead.prechn_x - row.out_x(nand)) / 1000
        ohm = ohm_per_um["M4"] * trunk_um + ohm_per_um["M5"] * LCK_RISER_UM
        return ohm, WIRE_FF_PER_UM * (trunk_um + LCK_RISER_UM)

    @property
    def pn_fingers(self) -> int:
        return _fingers(FINGER_FINS * (1 + self.latch_clock_fingers))

    @property
    def literals(self) -> GateRowSpec:
        return literal_row(self)  # type: ignore[arg-type]

    @property
    def select(self) -> GateRowSpec:
        return select_row(self)  # type: ignore[arg-type]

    @property
    def replica(self) -> GateRowSpec:
        return replica_row(self)  # type: ignore[arg-type]

    @property
    def rank(self) -> GateRowSpec:
        return rank_row(self)  # type: ignore[arg-type]


def hd_mode_row(spec: MacroSpec) -> GateRowSpec:
    """Mode gates (``wrenan``, ``wrena``, ``SAEN``/``SAE``) plus the dual-phase
    spine DIN-latch clock inverters ``DLCKB = NOT(LCK)`` and ``DLCK = NOT(DLCKB)``."""
    base = mode_row(spec)  # type: ignore[arg-type]
    f_dlckb, f_dlck = spec.dlck_fingers
    dlck_gates = _tapped(
        (
            Gate("DLCKB", "inv", ("LCK",), f_dlckb),
            Gate("DLCK", "inv", ("DLCKB",), f_dlck),
        )
    )
    return GateRowSpec(
        (*base.gates, *dlck_gates),
        inputs=(*base.inputs, "LCK"),
        outputs=(*base.outputs, "DLCKB", "DLCK"),
        name=f"sram6t_hd_mode_{spec.words}x{spec.bits}",
    )


def macro_pins(spec: MacroSpec) -> tuple[str, ...]:
    return (
        "CLK",
        "CEB",
        "WEB",
        *(f"ADDR<{k}>" for k in range(spec.address_bits)),
        *(f"DIN<{i}>" for i in range(spec.bits)),
        *(f"DOUT<{i}>" for i in range(spec.bits)),
        "VDD",
        "VSS",
    )


def _slices(spec: MacroSpec) -> list[Transistor]:
    out = []
    for half, bits in spec.halves.items():
        if not bits:
            continue
        for si, side in enumerate(SIDES):
            for s in range(spec.slices):
                ps = f"PS[{si * spec.slices + s}]"
                for j in range(4):
                    i = 4 * s + j
                    node, tag = f"WN{half}{side}{i}", f"{half}{side}{i}_"
                    out += _slice_nand(spec.slice.nand, ps, f"B[{j}]", node, f"WS{tag}")
                    out += _slice_driver(
                        spec.slice.inverter, node, wordline_net(half, side, i), f"WD{tag}"
                    )
    return out


def decode_devices(spec: MacroSpec) -> list[Transistor]:
    out = _gate_row(spec.select, "S_")
    for half in spec.halves:
        for cells in b_driver_rows(spec):  # type: ignore[arg-type]
            for side, (_, row, nets) in zip(SIDES, cells, strict=True):
                out += _gate_row(row, f"D{half}{side}_", nets)
    return out + _gate_row(spec.rank, "K_") + _slices(spec)


def _replica_devices(spec: MacroSpec) -> list[Transistor]:
    if not spec.b_split:
        return _gate_row(spec.replica, "R_")
    out = []
    for k, (_, row) in enumerate(split_replica_row(spec)):  # type: ignore[arg-type]
        out += _gate_row(row, "R_" if k == 0 else f"R{k}_", {"RB": "RB"})
    return out


def macro_devices(spec: MacroSpec) -> list[Transistor]:
    """Every transistor outside the 1:1:1 columns."""
    out = _latch_row(
        RomAddressLatchRowSpec(latches=1), "CLK", {"D<0>": "CEB", "Q<0>": "CEBL"}, "E_"
    )
    out += _gate_row(spec.controller, "C_", controller_nets(spec))  # type: ignore[arg-type]
    for r in range(spec.prechn_rows):
        out += _gate_row(spec.driver_row, f"P{r}_", driver_row_nets(spec))  # type: ignore[arg-type]
    out += _gate_row(spec.mode, "W_")
    for c, (chunk, row) in enumerate(zip(spec.access_latches, spec.latch_rows, strict=True)):
        nets = {}
        for k, (d, q) in enumerate(chunk):
            nets |= {f"D<{k}>": d, f"Q<{k}>": q}
        out += _latch_row(row, "LCK", nets, f"A{c}_")
    out += _gate_row(spec.literals, "N_")
    return out + decode_devices(spec) + _replica_devices(spec)


def macro_cdl(spec: MacroSpec) -> str:
    """Flat periphery CDL instantiating the 1:1:1 split columns and replica column."""
    from ..sram6t.stack import _cdl_blocks
    from .replica import replica_column_netlist, replica_nets

    columns = {i: spec.column_of(i) for i in range(spec.bits)}
    blocks: dict[str, str] = {}
    for s in dict.fromkeys(columns.values()):
        for key, text in _cdl_blocks(column_netlist(s)).items():
            blocks.setdefault(key, text)
    for key, text in _cdl_blocks(replica_column_netlist(spec)).items():
        blocks.setdefault(key, text)
    decap_instances: list[str] = []
    if spec.decap:
        from .control_end import wing_decap_cdl

        decap_text, decap_instances = wing_decap_cdl(spec)
        for key, text in _cdl_blocks(decap_text).items():
            blocks.setdefault(key, text)
    lines = list(blocks.values())
    lines.append(f".SUBCKT {spec.name} {' '.join(macro_pins(spec))}")
    lines += [d.cdl() for d in macro_devices(spec)]
    lines += decap_instances
    shared = {
        "PRECHN_R": "PRECHN",
        "WRENA": "wrena",
        "WRENAN": "wrenan",
        "DLCK": "DLCK",
        "DLCKB": "DLCKB",
    }
    for i in range(spec.bits):
        half = spec.half_of(i)
        nets = {**shared, "DIN": f"DIN<{i}>", "Q": f"DOUT<{i}>"}
        for w in range(spec.wordlines):
            nets[f"WL[{w}]"] = wordline_net(half, "L", w)
            nets[f"WL_R[{w}]"] = wordline_net(half, "R", w)
        lines.append(
            f"Xbit{i} {' '.join(nets.get(p, p) for p in column_pins(columns[i]))} {columns[i].name}"
        )
    rep = replica_nets(spec)
    replica = list(_cdl_blocks(replica_column_netlist(spec)))[-1]
    lines.append(
        f"Xreplica {' '.join(rep[p] for p in [*column_pins(ColumnSpec(spec.wordlines)), 'RBL'])} {replica}"
    )
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)
