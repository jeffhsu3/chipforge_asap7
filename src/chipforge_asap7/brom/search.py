"""Analytical and layout-verified full-macro shape search for the ASAP7 B-ROM.

Mirrors ``chipforge_asap7.devices.rom_search`` for the blocked-ROM compiler:
enumerates valid ``(ways, banks, fins, replica_share, read_mode, periph_vt,
selective_precharge, auto_size, m5_mesh)`` configurations at fixed logical
``(depth, word_bits)``, estimates full-macro footprint, analytical timing
(``clk_q_ps``, ``min_period_ps``), dynamic read energy (``read_energy_pj``,
``bit_energy_fj``), and static leakage (``leakage_uw``) via
``brom.views.estimate_timing()`` without building GDS, supports multi-objective
ranking (``area``, ``delay``, ``energy``, ``edp``) and Pareto filtering, and
optionally verifies exact drawn envelopes via ``dense_macro_layout``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import ceil
from typing import Any, overload

from ..devices.finfet import FinFETSpec
from ..optimization import pareto_front
from .compiler import BLOCK_SIZE, BromSpec, macro_circuit, spec_feature_tags
from .dense_bank import ceil_grid
from .replica import LOAD_GATES, ReplicaSpec, self_timed_macro_circuit
from .selector import default_selector_plan
from .views import estimate_timing, normalize_corner

__all__ = [
    "BROM_MAX_SLICE_BITS",
    "BROM_MAX_WORDS",
    "BROM_SEARCH_OBJECTIVES",
    "BROM_SUPPORTED_BANKS",
    "BROM_SUPPORTED_PERIPH_VTS",
    "BROM_SUPPORTED_READ_MODES",
    "BROM_SUPPORTED_WAYS",
    "CORE_AREA_PER_BIT_UM2",
    "CORE_DENSITY_CEILING_MB_PER_MM2",
    "BromCandidate",
    "BromMetrics",
    "BromRejectedShape",
    "BromShapeSearch",
    "brom_metrics",
    "search_brom_shapes",
]

#: Supported in-macro column mux ratios for B-ROM macros.
BROM_SUPPORTED_WAYS: tuple[int, ...] = (1, 2, 4, 8)
#: Supported selector array bank counts sharing one central periphery.
BROM_SUPPORTED_BANKS: tuple[int, ...] = (1, 2)
#: Supported clocked read timing contracts for B-ROM search.
BROM_SUPPORTED_READ_MODES: tuple[str, ...] = ("two_phase", "edge_flow_through")
#: Supported peripheral threshold flavors (selector array stays at vt).
BROM_SUPPORTED_PERIPH_VTS: tuple[str, ...] = ("rvt", "lvt", "slvt")
#: Supported multi-objective ranking modes.
BROM_SEARCH_OBJECTIVES: tuple[str, ...] = ("area", "delay", "energy", "edp")
#: Maximum logical word count supported by one B-ROM macro.
BROM_MAX_WORDS = 16384
#: Maximum single-slice word width supported by ChipForge B-ROM macros.
BROM_MAX_SLICE_BITS = 280

_UNSET: Any = object()

_OBJECTIVE_DESCRIPTIONS: dict[str, str] = {
    "area": "minimize full B-ROM macro area (maximize density), then aspect imbalance and replica fanout",
    "delay": "minimize analytical min_period_ps, then clk_q_ps and macro area",
    "energy": "minimize analytical dynamic read_energy_pj, then leakage_uw and macro area",
    "edp": "minimize analytical energy-delay product (read_energy_pj * min_period_ps), then macro area and clk_q_ps",
}

#: 108 nm x 432 nm periodic 4-word selector tile (identical for 1..3 fins).
_SELECTOR_COL_PITCH_NM = 108
_SELECTOR_BLOCK_HEIGHT_NM = 432
CORE_AREA_PER_BIT_UM2 = (
    _SELECTOR_COL_PITCH_NM * _SELECTOR_BLOCK_HEIGHT_NM / BLOCK_SIZE / 1e6
)
CORE_DENSITY_CEILING_MB_PER_MM2 = 1.0 / CORE_AREA_PER_BIT_UM2

# Single-tap substrate reach limit in selector.py (before periodic mid-taps).
_SINGLE_TAP_MAX_HEIGHT_NM = 30_000
_SINGLE_TAP_TOP_OFFSET_NM = 81
_DEFAULT_MID_TAP_PERIOD_BLOCKS = 64
_DEFAULT_MID_TAP_HEIGHT_NM = 432

# Calibrated dual-NOR2 dense_cgen / center-spine dense_macro / pruned_macro geometry (nm).
_DUAL_CGEN_PAIRS = 7
_CGEN_PAIR_WIDTH_NM = 324
_CGEN_INV_SLOT_WIDTH_NM = 216
_CGEN_LANE_SUPPORT_NM = 324
_CGEN_ARRAY_GAP_NM = 108
_CGEN_OUTER_LIFT_MARGIN_NM = 660
_SPINE_SLOT_SPLIT_NM = 324
_SPINE_SLOT_SINGLE_NM = 216
_UPPER_OVERHANG_NM = 125
_PRUNED_UPPER_OVERHANG_NM = 208
_BOTTOM_MARGIN_NM = 54
_ROW_HEIGHT_NM = 432

# Calibrated bottom-bank cell areas (um^2) measured from dense_macro builds.
_READOUT_AREA_PER_COL_UM2 = 216 * 432 / 1e6
_DUAL_READOUT_AREA_PER_COL_UM2 = 324 * 432 / 1e6
_KEEPER_AREA_PER_STACK_COL_UM2 = 108 * 432 / 1e6
_OUTPUT_MUX2_AREA_PER_BIT_UM2 = 486 * 432 / 1e6
_OUTPUT_MUX4_AREA_PER_BIT_UM2 = 810 * 432 / 1e6
_OUTPUT_MUX8_AREA_PER_BIT_UM2 = (2 * 810 + 486) * 432 / 1e6
_OUTPUT_LATCH_AREA_PER_BIT_UM2 = 378 * 432 / 1e6
_OUTPUT_REG_AREA_PER_BIT_UM2 = 756 * 432 / 1e6
_OUTPUT_REG_INTERLOCK_UM2 = 1.985
_SAMPLE_DIST_AREA_PER_GROUP_UM2 = 0.629
_DECODER_AREA_PER_RISER_UM2 = 0.22
_DECODER_BASE_M1_UM2 = 1.50
_DECODER_BASE_M2_UM2 = 1.65
_DECODER_BASE_M4_UM2 = 2.50
_DECODER_BASE_M8_UM2 = 2.90
_ADDR_LATCH_AREA_PER_BIT_UM2 = 378 * 432 / 1e6
_CONTROLLER_AREA_UM2 = 1.19
_REPLICA_LOAD_CELL_AREA_UM2 = 432 * 432 / 1e6
_REPLICA_BASE_M1_UM2 = 3.50
_REPLICA_BASE_M2_UM2 = 3.60
_REPLICA_BASE_M4_UM2 = 3.80
_REPLICA_BASE_M8_UM2 = 4.30


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_positive_float_opt(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _validate_objective(objective: str) -> str:
    if not isinstance(objective, str) or objective not in BROM_SEARCH_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {BROM_SEARCH_OBJECTIVES}, got {objective!r}"
        )
    return objective


def _validate_shape_args(
    depth: int,
    word_bits: int,
    ways: int,
    fins: int,
    vt: str,
    keeper_fins: int,
    keeper_stack: int,
    replica_share: int,
    replica_extra_blocks: int,
    replica_guard_pairs: int | None,
    self_timed: bool,
    registered_output: bool,
    pruned: bool,
    banks: int = 1,
    *,
    read_mode: str = "two_phase",
    periph_vt: str | None = None,
    selective_precharge: bool = False,
    auto_size: bool = False,
    m5_mesh: bool = False,
    chip_enable: bool = False,
) -> None:
    _validate_positive_int("depth", depth)
    _validate_positive_int("word_bits", word_bits)
    if isinstance(ways, bool) or not isinstance(ways, int) or ways not in BROM_SUPPORTED_WAYS:
        raise ValueError(
            f"ways must be one of {BROM_SUPPORTED_WAYS}, got {ways!r}"
        )
    if isinstance(banks, bool) or not isinstance(banks, int) or banks not in BROM_SUPPORTED_BANKS:
        raise ValueError(
            f"banks must be one of {BROM_SUPPORTED_BANKS}, got {banks!r}"
        )
    if depth < BLOCK_SIZE * ways or depth % (BLOCK_SIZE * ways):
        raise ValueError(
            f"depth ({depth}) must be a positive multiple of {BLOCK_SIZE * ways}"
        )
    if banks == 2 and depth // (BLOCK_SIZE * ways) < 2:
        raise ValueError("dual-bank B-ROM requires at least 2 blocks")
    if isinstance(fins, bool) or not isinstance(fins, int) or fins not in (1, 2, 3):
        raise ValueError(f"fins must be 1, 2, or 3, got {fins!r}")
    FinFETSpec(fins=fins, vt=vt)
    if periph_vt is not None and (
        not isinstance(periph_vt, str) or periph_vt not in BROM_SUPPORTED_PERIPH_VTS
    ):
        raise ValueError(
            f"periph_vt must be one of {BROM_SUPPORTED_PERIPH_VTS} or None, got {periph_vt!r}"
        )
    if not isinstance(read_mode, str) or read_mode not in BROM_SUPPORTED_READ_MODES:
        raise ValueError(
            f"read_mode must be one of {BROM_SUPPORTED_READ_MODES}, got {read_mode!r}"
        )
    if isinstance(keeper_fins, bool) or not isinstance(keeper_fins, int) or keeper_fins not in (0, 1, 2, 3):
        raise ValueError("keeper_fins must be 0 (disabled), 1, 2 or 3")
    if isinstance(keeper_stack, bool) or not isinstance(keeper_stack, int) or keeper_stack not in (1, 2, 3, 4):
        raise ValueError("keeper_stack must be between 1 and 4")
    _validate_positive_int("replica_share", replica_share)
    _validate_positive_int("replica_extra_blocks", replica_extra_blocks)
    if replica_guard_pairs is not None:
        _validate_positive_int("replica_guard_pairs", replica_guard_pairs)
    for flag_name, flag_val in (
        ("self_timed", self_timed),
        ("registered_output", registered_output),
        ("pruned", pruned),
        ("selective_precharge", selective_precharge),
        ("auto_size", auto_size),
        ("m5_mesh", m5_mesh),
        ("chip_enable", chip_enable),
    ):
        if not isinstance(flag_val, bool):
            raise TypeError(f"{flag_name} must be a bool, got {flag_val!r}")
    if pruned and ways not in (1, 4):
        raise ValueError("pruned B-ROM currently supports ways 1 or 4")
    if pruned and banks != 1:
        raise ValueError("pruned B-ROM currently supports banks 1")
    if pruned and self_timed:
        raise ValueError("pruned B-ROM does not support self_timed=True")
    if pruned and registered_output:
        raise ValueError("pruned B-ROM does not support registered_output=True")
    if pruned and (
        read_mode != "two_phase"
        or periph_vt is not None
        or selective_precharge
        or auto_size
        or m5_mesh
        or chip_enable
    ):
        raise ValueError(
            "pruned B-ROM does not support edge_flow_through, periph_vt, "
            "selective_precharge, auto_size, m5_mesh, or chip_enable"
        )
    if registered_output and not self_timed:
        raise ValueError("registered_output requires self_timed=True")
    if read_mode == "edge_flow_through" and registered_output:
        raise ValueError(
            "edge_flow_through holds Q in the sample latches and omits registered_output"
        )
    if read_mode == "edge_flow_through" and not self_timed:
        raise ValueError("edge_flow_through requires self_timed=True")
    if chip_enable and not self_timed:
        raise ValueError("chip_enable requires self_timed=True")
    if selective_precharge and not self_timed:
        raise ValueError("selective_precharge requires self_timed=True")
    if selective_precharge and ways < 2:
        raise ValueError("selective_precharge requires ways > 1")


def _compiler_supports_multi_tap(fins: int = 2, vt: str = "rvt") -> bool:
    """Detect whether the current BromSpec lifts the single-tap 30 um guard."""
    try:
        BromSpec(depth=72 * BLOCK_SIZE * 4, bits=1, ways=4, fins=fins, vt=vt)
        return True
    except ValueError:
        return False


def _array_height_nm(total_blocks: int, block_height: int) -> int:
    """Selector array vertical span, including periodic mid-taps above 30 um."""
    base_h = total_blocks * block_height
    if base_h + _SINGLE_TAP_TOP_OFFSET_NM <= _SINGLE_TAP_MAX_HEIGHT_NM:
        return base_h
    from . import selector as selector_mod

    array_height = getattr(selector_mod, "array_height", None)
    if callable(array_height):
        plan = default_selector_plan()
        if plan.height == block_height:
            return int(array_height(plan, total_blocks))
    mid_taps = (total_blocks - 1) // _DEFAULT_MID_TAP_PERIOD_BLOCKS
    return base_h + mid_taps * _DEFAULT_MID_TAP_HEIGHT_NM


@dataclass(frozen=True)
class BromMetrics:
    """Full B-ROM macro envelope, bit density, efficiency, and analytical timing/power."""

    width_nm: int
    height_nm: int
    depth: int
    bits: int
    blocks: int
    ways: int
    fins: int
    replica_share: int = 1
    self_timed: bool = True
    registered_output: bool = True
    pruned: bool = False
    bank_rows: int = 0
    array_y_nm: int = 0
    verified_layout: bool = False
    banks: int = 1
    read_mode: str = "two_phase"
    periph_vt: str | None = None
    selective_precharge: bool = False
    auto_size: bool = False
    m5_mesh: bool = False
    chip_enable: bool = False
    timing_corner: str = "typical"
    clk_q_ps: float = 0.0
    min_period_ps: float = 0.0
    read_energy_pj: float = 0.0
    bit_energy_fj: float = 0.0
    leakage_uw: float = 0.0

    @property
    def total_bits(self) -> int:
        return self.depth * self.bits

    @property
    def area_um2(self) -> float:
        return self.width_nm * self.height_nm / 1e6

    @property
    def core_area_um2(self) -> float:
        return self.total_bits * CORE_AREA_PER_BIT_UM2

    @property
    def density_mb_per_mm2(self) -> float:
        return self.total_bits / self.area_um2 if self.area_um2 > 0 else 0.0

    @property
    def um2_per_bit(self) -> float:
        return self.area_um2 / self.total_bits if self.total_bits > 0 else 0.0

    @property
    def efficiency(self) -> float:
        """Fraction of full-macro area occupied by the 108x432 nm selector core."""
        return self.core_area_um2 / self.area_um2 if self.area_um2 > 0 else 0.0

    @property
    def aspect_ratio(self) -> float:
        return self.width_nm / self.height_nm if self.height_nm > 0 else 0.0

    @property
    def fmax_ghz(self) -> float:
        return 1000.0 / self.min_period_ps if self.min_period_ps > 0 else 0.0

    @property
    def edp_pj_ns(self) -> float:
        """Analytical energy-delay product (``read_energy_pj * min_period_ps / 1000``)."""
        return self.read_energy_pj * self.min_period_ps / 1000.0

    @property
    def cost(self) -> tuple[float, float, int]:
        """Minimize full macro area, then aspect imbalance, then replica fanout."""
        aspect = self.aspect_ratio
        imbalance = max(aspect, 1.0 / aspect) if aspect > 0 else float("inf")
        return (self.area_um2, imbalance, self.replica_share)

    def objective_cost(self, objective: str = "area") -> tuple[float, ...]:
        """Ranking key for ``objective`` in ``('area', 'delay', 'energy', 'edp')``."""
        obj = _validate_objective(objective)
        if obj == "area":
            return self.cost
        if obj == "delay":
            return (self.min_period_ps, self.clk_q_ps, self.area_um2)
        if obj == "energy":
            return (self.read_energy_pj, self.leakage_uw, self.area_um2)
        return (self.edp_pj_ns, self.area_um2, self.clk_q_ps)


def _estimate_timing_fields(
    spec: BromSpec | None,
    *,
    depth: int,
    word_bits: int,
    ways: int,
    banks: int,
    fins: int,
    vt: str,
    keeper_fins: int,
    keeper_stack: int,
    replica_share: int,
    replica_extra_blocks: int,
    replica_guard_pairs: int | None,
    self_timed: bool,
    registered_output: bool,
    read_mode: str,
    periph_vt: str | None,
    selective_precharge: bool,
    auto_size: bool,
    m5_mesh: bool,
    chip_enable: bool,
    corner: str,
) -> tuple[str, float, float, float, float, float]:
    """Compute ``(corner, clk_q_ps, min_period_ps, read_energy_pj, bit_energy_fj, leakage_uw)``."""
    canon = normalize_corner(corner)
    use_spec = spec
    if use_spec is None:
        try:
            use_spec = BromSpec(
                depth=depth,
                bits=word_bits,
                ways=ways,
                fins=fins,
                vt=vt,
                keeper_fins=keeper_fins,
                keeper_stack=keeper_stack,
                registered_output=registered_output,
                banks=banks,
                periph_vt=periph_vt,
                chip_enable=chip_enable,
                read_mode=read_mode,
                selective_precharge=selective_precharge,
                m5_mesh=m5_mesh,
                auto_size=auto_size,
            )
        except ValueError:
            return (canon, 0.0, 0.0, 0.0, 0.0, 0.0)
    if self_timed:
        if replica_guard_pairs is None:
            if auto_size:
                from .sizing import auto_guard_pairs

                gp = auto_guard_pairs(use_spec)
            else:
                gp = 4
        else:
            gp = replica_guard_pairs
        rep: ReplicaSpec | None = ReplicaSpec(
            guard_pairs=gp, extra_blocks=replica_extra_blocks, share=replica_share
        )
    else:
        rep = None
    est = estimate_timing(
        use_spec,
        canon,
        self_timed=self_timed,
        registered_output=registered_output,
        replica=rep,
        replica_share=replica_share,
    )
    return (
        canon,
        round(est.clk_q, 3),
        round(est.min_period, 3),
        round(est.read_energy_pj, 6),
        round(est.bit_energy_fj, 4),
        round(est.leakage_uw, 6),
    )


def _analytical_brom_metrics(
    depth: int,
    word_bits: int,
    *,
    ways: int,
    fins: int,
    vt: str,
    keeper_fins: int,
    keeper_stack: int,
    replica_share: int,
    replica_extra_blocks: int,
    replica_guard_pairs: int | None = None,
    self_timed: bool,
    registered_output: bool,
    pruned: bool,
    banks: int = 1,
    read_mode: str = "two_phase",
    periph_vt: str | None = None,
    selective_precharge: bool = False,
    auto_size: bool = False,
    m5_mesh: bool = False,
    chip_enable: bool = False,
    corner: str = "typical",
    spec: BromSpec | None = None,
) -> BromMetrics:
    plan = default_selector_plan(fins, vt)
    blocks = depth // (BLOCK_SIZE * ways)
    columns = word_bits * ways
    left = (word_bits // 2) * ways
    right = columns - left
    half_cols = max(left, right)
    address_bits = (depth - 1).bit_length()
    t_corner, clk_q_ps, min_period_ps, read_e_pj, bit_e_fj, leak_uw = (
        _estimate_timing_fields(
            spec,
            depth=depth,
            word_bits=word_bits,
            ways=ways,
            banks=banks,
            fins=fins,
            vt=vt,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
            replica_share=replica_share,
            replica_extra_blocks=replica_extra_blocks,
            replica_guard_pairs=replica_guard_pairs,
            self_timed=self_timed,
            registered_output=registered_output,
            read_mode=read_mode,
            periph_vt=periph_vt,
            selective_precharge=selective_precharge,
            auto_size=auto_size,
            m5_mesh=m5_mesh,
            chip_enable=chip_enable,
            corner=corner,
        )
    )

    if pruned:
        # Single left-side dual-NOR2 CGEN (~2.5 um) + unified array + margins.
        cgen_w = 2484
        array_w = columns * plan.width
        width_nm = ceil_grid(array_w + cgen_w + 2316, _ROW_HEIGHT_NM)
        width_um = width_nm / 1e3

        readout_area = columns * (0.140 if ways == 4 else _READOUT_AREA_PER_COL_UM2)
        if keeper_fins:
            readout_area += columns * keeper_stack * _KEEPER_AREA_PER_STACK_COL_UM2
        latch_area = word_bits * (0.233 if ways == 4 else _OUTPUT_LATCH_AREA_PER_BIT_UM2)
        decoder_area = 1.47 + 0.55 * blocks
        addr_area = address_bits * 0.186
        cell_area_um2 = readout_area + latch_area + decoder_area + addr_area

        raw_rows = cell_area_um2 / (width_um * (_ROW_HEIGHT_NM / 1e3))
        fill = min(0.62, 2.0 / max(word_bits / width_um, 1.0))
        bank_rows = max(2, ceil(raw_rows / max(fill, 0.35)))
        header_gap_nm = 2 * _ROW_HEIGHT_NM if blocks >= 16 else _ROW_HEIGHT_NM
        array_y_nm = bank_rows * _ROW_HEIGHT_NM + header_gap_nm
        upper_h_nm = _array_height_nm(blocks, plan.height) + _PRUNED_UPPER_OVERHANG_NM
        height_nm = _BOTTOM_MARGIN_NM + array_y_nm + upper_h_nm
        return BromMetrics(
            width_nm=width_nm,
            height_nm=height_nm,
            depth=depth,
            bits=word_bits,
            blocks=blocks,
            ways=ways,
            fins=fins,
            replica_share=replica_share,
            self_timed=False,
            registered_output=False,
            pruned=True,
            bank_rows=bank_rows,
            array_y_nm=array_y_nm,
            verified_layout=False,
            banks=1,
            read_mode="two_phase",
            periph_vt=None,
            selective_precharge=False,
            auto_size=False,
            m5_mesh=False,
            chip_enable=False,
            timing_corner=t_corner,
            clk_q_ps=clk_q_ps,
            min_period_ps=min_period_ps,
            read_energy_pj=read_e_pj,
            bit_energy_fj=bit_e_fj,
            leakage_uw=leak_uw,
        )

    # Exact dual-NOR2 dense_cgen + center-spine dense_macro horizontal geometry (nm).
    cells_width = _DUAL_CGEN_PAIRS * _CGEN_PAIR_WIDTH_NM + _CGEN_INV_SLOT_WIDTH_NM
    lane_width = cells_width + _CGEN_LANE_SUPPORT_NM
    array_x = lane_width + _CGEN_ARRAY_GAP_NM
    end = array_x + plan.width * half_cols
    lane0_width = ceil_grid(end + _CGEN_OUTER_LIFT_MARGIN_NM, _SELECTOR_COL_PITCH_NM)
    half_width = ceil_grid(lane0_width + _ROW_HEIGHT_NM, _ROW_HEIGHT_NM)
    shift = ways.bit_length() - 1
    n_row = max(0, address_bits - (shift + 2))
    if banks == 2:
        bot_blocks = 1 << (n_row - 1)
        top_blocks = blocks - bot_blocks
        n_local = n_row - 1
        if bot_blocks >= 3:
            lo_bits = n_local // 2
            lo_count = 1 << lo_bits
            hi_bot = (bot_blocks + lo_count - 1) >> lo_bits
            hi_top = (top_blocks + lo_count - 1) >> lo_bits
            n_risers = lo_count + max(hi_bot, hi_top)
            n_bank_risers = lo_count + hi_bot + hi_top
            spine_slot_w = _SPINE_SLOT_SPLIT_NM if left else _SPINE_SLOT_SINGLE_NM
        else:
            n_risers = max(bot_blocks, top_blocks)
            n_bank_risers = blocks
            spine_slot_w = 0
    else:
        bot_blocks = 0
        top_blocks = blocks
        if blocks >= 3:
            lo_bits = n_row // 2
            lo_count = 1 << lo_bits
            hi_count = (blocks + lo_count - 1) >> lo_bits
            n_risers = lo_count + hi_count
            n_bank_risers = n_risers
            spine_slot_w = _SPINE_SLOT_SPLIT_NM if left else _SPINE_SLOT_SINGLE_NM
        else:
            n_risers = blocks
            n_bank_risers = blocks
            spine_slot_w = 0
    middle = ceil_grid(spine_slot_w + (n_risers + 4) * 48, _ROW_HEIGHT_NM)
    center = half_width + 216 if left else 0
    right_origin = ceil_grid(center + middle, _ROW_HEIGHT_NM)
    footprint = right_origin + half_width
    if self_timed:
        replica_origin = ceil_grid(right_origin + lane0_width + 540, _ROW_HEIGHT_NM)
        width_nm = ceil_grid(
            replica_origin + _SELECTOR_COL_PITCH_NM + 324, _ROW_HEIGHT_NM
        )
    else:
        width_nm = footprint
    width_um = width_nm / 1e3

    # Calibrated central/bottom-bank active cell area (um^2) with center-spine decode.
    readout_area = columns * (
        _DUAL_READOUT_AREA_PER_COL_UM2 if banks == 2 else _READOUT_AREA_PER_COL_UM2
    )
    if keeper_fins:
        readout_area += columns * banks * keeper_stack * _KEEPER_AREA_PER_STACK_COL_UM2
    mux_area = (
        word_bits * _OUTPUT_MUX8_AREA_PER_BIT_UM2
        if ways == 8
        else word_bits * _OUTPUT_MUX4_AREA_PER_BIT_UM2
        if ways == 4
        else word_bits * _OUTPUT_MUX2_AREA_PER_BIT_UM2
        if ways == 2
        else 0.0
    )
    latch_area = word_bits * _OUTPUT_LATCH_AREA_PER_BIT_UM2
    reg_area = (
        _OUTPUT_REG_INTERLOCK_UM2 + word_bits * _OUTPUT_REG_AREA_PER_BIT_UM2
        if registered_output
        else 0.0
    )
    dec_base = (
        _DECODER_BASE_M8_UM2
        if ways == 8
        else _DECODER_BASE_M4_UM2
        if ways == 4
        else _DECODER_BASE_M2_UM2
        if ways == 2
        else _DECODER_BASE_M1_UM2
    )
    decoder_area = dec_base + n_bank_risers * _DECODER_AREA_PER_RISER_UM2
    addr_area = address_bits * _ADDR_LATCH_AREA_PER_BIT_UM2
    ctrl_area = _CONTROLLER_AREA_UM2 if self_timed else 0.0
    if read_mode == "edge_flow_through":
        ctrl_area += 0.8
    if chip_enable:
        ctrl_area += 0.5
    if selective_precharge:
        ctrl_area += 1.5 + 0.1 * ways
    sizing_area = (
        word_bits * 0.093 + (1.2 if registered_output else 0.0) if auto_size else 0.0
    )

    if self_timed:
        sample_groups = ceil(word_bits / replica_share) + 1
        sample_area = sample_groups * _SAMPLE_DIST_AREA_PER_GROUP_UM2
        dummies = max(0, half_cols - 1)
        load_cells = (dummies + LOAD_GATES - 1) // LOAD_GATES
        replica_base = (
            _REPLICA_BASE_M8_UM2
            if ways == 8
            else _REPLICA_BASE_M4_UM2
            if ways == 4
            else _REPLICA_BASE_M2_UM2
            if ways == 2
            else _REPLICA_BASE_M1_UM2
        )
        replica_area = replica_base + load_cells * _REPLICA_LOAD_CELL_AREA_UM2
    else:
        sample_area = 0.0
        replica_area = 0.0

    cell_area_um2 = (
        readout_area
        + mux_area
        + latch_area
        + reg_area
        + decoder_area
        + addr_area
        + ctrl_area
        + sizing_area
        + sample_area
        + replica_area
    )

    # Row-fill model calibrated to dense_bank with O(sqrt(blocks)) spine risers.
    raw_rows = cell_area_um2 / (width_um * (_ROW_HEIGHT_NM / 1e3))
    if width_um < 25.0:
        col_density = columns / width_um
        eff_fill = max(0.55, 0.78 - 0.04 * col_density)
    else:
        eff_fill = 0.78 if self_timed else 0.74
        if word_bits / width_um > 4.0:
            eff_fill = min(eff_fill, 0.70)
    if ways == 8 and banks == 1:
        eff_fill = min(eff_fill, 0.65)
    elif banks == 2:
        eff_fill = min(eff_fill, 0.48 if ways == 8 else 0.52)
    bank_rows = max(2, ceil(raw_rows / eff_fill - 1e-9))

    header_gap_nm = 3 * _ROW_HEIGHT_NM if columns >= 1000 else 2 * _ROW_HEIGHT_NM
    array_y_nm = bank_rows * _ROW_HEIGHT_NM + header_gap_nm
    if banks == 2:
        rep_blocks = bot_blocks + (replica_extra_blocks if self_timed else 0)
        upper_h_nm = _array_height_nm(max(top_blocks, rep_blocks), plan.height) + _UPPER_OVERHANG_NM
        bot_gap_nm = 1944 if columns >= 1000 else (1080 if columns >= 512 else 648)
        lower_h_nm = bot_gap_nm + _array_height_nm(bot_blocks, plan.height) + 108
        height_nm = lower_h_nm + array_y_nm + upper_h_nm
    else:
        tallest_blocks = blocks + (replica_extra_blocks if self_timed else 0)
        upper_h_nm = _array_height_nm(tallest_blocks, plan.height) + _UPPER_OVERHANG_NM
        height_nm = _BOTTOM_MARGIN_NM + array_y_nm + upper_h_nm

    return BromMetrics(
        width_nm=width_nm,
        height_nm=height_nm,
        depth=depth,
        bits=word_bits,
        blocks=blocks,
        ways=ways,
        fins=fins,
        replica_share=replica_share,
        self_timed=self_timed,
        registered_output=registered_output,
        pruned=False,
        bank_rows=bank_rows,
        array_y_nm=array_y_nm,
        verified_layout=False,
        banks=banks,
        read_mode=read_mode,
        periph_vt=periph_vt,
        selective_precharge=selective_precharge,
        auto_size=auto_size,
        m5_mesh=m5_mesh,
        chip_enable=chip_enable,
        timing_corner=t_corner,
        clk_q_ps=clk_q_ps,
        min_period_ps=min_period_ps,
        read_energy_pj=read_e_pj,
        bit_energy_fj=bit_e_fj,
        leakage_uw=leak_uw,
    )


def _layout_verified_brom_metrics(
    spec: BromSpec,
    *,
    replica_share: int,
    replica_extra_blocks: int,
    replica_guard_pairs: int | None,
    self_timed: bool,
    pruned: bool,
    words: Sequence[int] | None,
    corner: str = "typical",
) -> BromMetrics:
    from .dense_macro import dense_macro_layout, prepare_dense_macro

    mask = (1 << spec.bits) - 1
    if words is None:
        # Deterministic non-trivial content (dense footprint is data-independent;
        # pruned mode exercises active candidates).
        word_list = [((i * 2654435761) ^ (i << 3) ^ 0x5A5A5A5A) & mask for i in range(spec.depth)]
    else:
        word_list = [int(w) for w in words]

    if pruned:
        from .pruned_macro import pruned_macro_circuit

        circuit = pruned_macro_circuit(spec, word_list)
    elif self_timed:
        if replica_guard_pairs is None:
            if spec.auto_size:
                from .sizing import auto_guard_pairs

                gp = auto_guard_pairs(spec)
            else:
                gp = 4
        else:
            gp = replica_guard_pairs
        replica = ReplicaSpec(
            guard_pairs=gp,
            extra_blocks=replica_extra_blocks,
            share=replica_share,
        )
        circuit = self_timed_macro_circuit(spec, word_list, replica=replica)
        prepare_dense_macro(circuit, spec)
    else:
        circuit = macro_circuit(spec, word_list)
        prepare_dense_macro(circuit, spec)

    top, meta = dense_macro_layout(circuit)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    width_nm = round(float(x1 - x0))
    height_nm = round(float(y1 - y0))
    array_y_nm = int(meta.get("array_y_nm", 0))
    bottom_units = meta.get("bottom_units") or ()
    bank_rows = (
        len(
            {
                (
                    u["origin_nm"][1] - _ROW_HEIGHT_NM
                    if u.get("mirror_y")
                    else u["origin_nm"][1]
                )
                for u in bottom_units
                if "origin_nm" in u
            }
        )
        if bottom_units
        else max(0, array_y_nm // _ROW_HEIGHT_NM - 1)
    )
    t_corner, clk_q_ps, min_period_ps, read_e_pj, bit_e_fj, leak_uw = (
        _estimate_timing_fields(
            spec,
            depth=spec.depth,
            word_bits=spec.bits,
            ways=spec.ways,
            banks=spec.banks,
            fins=spec.fins,
            vt=spec.vt,
            keeper_fins=spec.keeper_fins,
            keeper_stack=spec.keeper_stack,
            replica_share=replica_share,
            replica_extra_blocks=replica_extra_blocks,
            replica_guard_pairs=replica_guard_pairs,
            self_timed=self_timed,
            registered_output=spec.registered_output,
            read_mode=spec.read_mode,
            periph_vt=spec.periph_vt,
            selective_precharge=spec.selective_precharge,
            auto_size=spec.auto_size,
            m5_mesh=spec.m5_mesh,
            chip_enable=spec.chip_enable,
            corner=corner,
        )
    )
    return BromMetrics(
        width_nm=width_nm,
        height_nm=height_nm,
        depth=spec.depth,
        bits=spec.bits,
        blocks=spec.blocks,
        ways=spec.ways,
        fins=spec.fins,
        replica_share=replica_share,
        self_timed=self_timed,
        registered_output=spec.registered_output,
        pruned=pruned,
        bank_rows=bank_rows,
        array_y_nm=array_y_nm,
        verified_layout=True,
        banks=spec.banks,
        read_mode=spec.read_mode,
        periph_vt=spec.periph_vt,
        selective_precharge=spec.selective_precharge,
        auto_size=spec.auto_size,
        m5_mesh=spec.m5_mesh,
        chip_enable=spec.chip_enable,
        timing_corner=t_corner,
        clk_q_ps=clk_q_ps,
        min_period_ps=min_period_ps,
        read_energy_pj=read_e_pj,
        bit_energy_fj=bit_e_fj,
        leakage_uw=leak_uw,
    )


@overload
def brom_metrics(
    spec_or_depth: BromSpec,
    word_bits: None = None,
    *,
    ways: int | None = None,
    fins: int | None = None,
    vt: str | None = None,
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    replica_share: int = 1,
    replica_extra_blocks: int = 1,
    replica_guard_pairs: int | None = None,
    self_timed: bool | None = None,
    registered_output: bool | None = None,
    pruned: bool = False,
    banks: int | None = None,
    read_mode: str | None = None,
    periph_vt: str | None = _UNSET,
    selective_precharge: bool | None = None,
    auto_size: bool | None = None,
    m5_mesh: bool | None = None,
    chip_enable: bool | None = None,
    corner: str = "typical",
    verify_layout: bool = False,
    words: Sequence[int] | None = None,
) -> BromMetrics: ...


@overload
def brom_metrics(
    spec_or_depth: int,
    word_bits: int,
    *,
    ways: int = 1,
    fins: int = 2,
    vt: str = "rvt",
    keeper_fins: int = 0,
    keeper_stack: int = 2,
    replica_share: int = 1,
    replica_extra_blocks: int = 1,
    replica_guard_pairs: int | None = None,
    self_timed: bool | None = None,
    registered_output: bool | None = None,
    pruned: bool = False,
    banks: int = 1,
    read_mode: str = "two_phase",
    periph_vt: str | None = None,
    selective_precharge: bool = False,
    auto_size: bool = False,
    m5_mesh: bool = False,
    chip_enable: bool = False,
    corner: str = "typical",
    verify_layout: bool = False,
    words: Sequence[int] | None = None,
) -> BromMetrics: ...


def brom_metrics(
    spec_or_depth: BromSpec | int,
    word_bits: int | None = None,
    *,
    ways: int | None = None,
    fins: int | None = None,
    vt: str | None = None,
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    replica_share: int = 1,
    replica_extra_blocks: int = 1,
    replica_guard_pairs: int | None = None,
    self_timed: bool | None = None,
    registered_output: bool | None = None,
    pruned: bool = False,
    banks: int | None = None,
    read_mode: str | None = None,
    periph_vt: str | None = _UNSET,
    selective_precharge: bool | None = None,
    auto_size: bool | None = None,
    m5_mesh: bool | None = None,
    chip_enable: bool | None = None,
    corner: str = "typical",
    verify_layout: bool = False,
    words: Sequence[int] | None = None,
) -> BromMetrics:
    """Estimate (or layout-verify) full B-ROM macro dimensions, density, and timing/power.

    Accepts either a `BromSpec` instance or ``(depth, word_bits, ...)``.
    When ``verify_layout=False`` (default), runs the fast analytical estimator
    calibrated against real ``dense_macro`` geometry without building GDS.
    When ``verify_layout=True``, builds the actual layout via
    ``dense_macro_layout`` and reports exact GDS bounding-box metrics.
    Analytical ``clk_q_ps``, ``min_period_ps``, ``read_energy_pj``,
    ``bit_energy_fj``, and ``leakage_uw`` come from ``brom.views.estimate_timing()``.
    """
    if isinstance(spec_or_depth, BromSpec):
        if word_bits is not None:
            raise TypeError("pass either BromSpec or (depth, word_bits), not both")
        spec = spec_or_depth
        depth = spec.depth
        bits = spec.bits
        use_ways = spec.ways if ways is None else ways
        use_fins = spec.fins if fins is None else fins
        use_vt = spec.vt if vt is None else vt
        use_kf = spec.keeper_fins if keeper_fins is None else keeper_fins
        use_ks = spec.keeper_stack if keeper_stack is None else keeper_stack
        use_st = (not pruned) if self_timed is None else self_timed
        use_rm = spec.read_mode if read_mode is None else read_mode
        use_pvt = spec.periph_vt if periph_vt is _UNSET else periph_vt
        use_sp = (
            spec.selective_precharge
            if selective_precharge is None
            else selective_precharge
        )
        use_sz = spec.auto_size if auto_size is None else auto_size
        use_mesh = spec.m5_mesh if m5_mesh is None else m5_mesh
        use_ce = spec.chip_enable if chip_enable is None else chip_enable
        if registered_output is None:
            use_reg = False if use_rm == "edge_flow_through" else spec.registered_output
        else:
            use_reg = registered_output
        use_banks = spec.banks if banks is None else banks
    else:
        if word_bits is None:
            raise TypeError("word_bits is required when first argument is depth")
        spec = None
        depth = spec_or_depth
        bits = word_bits
        use_ways = 1 if ways is None else ways
        use_fins = 2 if fins is None else fins
        use_vt = "rvt" if vt is None else vt
        use_kf = 0 if keeper_fins is None else keeper_fins
        use_ks = 2 if keeper_stack is None else keeper_stack
        use_st = (not pruned) if self_timed is None else self_timed
        use_rm = "two_phase" if read_mode is None else read_mode
        use_pvt = None if periph_vt is _UNSET else periph_vt
        use_sp = False if selective_precharge is None else selective_precharge
        use_sz = False if auto_size is None else auto_size
        use_mesh = False if m5_mesh is None else m5_mesh
        use_ce = False if chip_enable is None else chip_enable
        if registered_output is None:
            use_reg = (
                False if use_rm == "edge_flow_through" else (use_st and not pruned)
            )
        else:
            use_reg = registered_output
        use_banks = 1 if banks is None else banks

    _validate_shape_args(
        depth=depth,
        word_bits=bits,
        ways=use_ways,
        fins=use_fins,
        vt=use_vt,
        keeper_fins=use_kf,
        keeper_stack=use_ks,
        replica_share=replica_share,
        replica_extra_blocks=replica_extra_blocks,
        replica_guard_pairs=replica_guard_pairs,
        self_timed=use_st,
        registered_output=use_reg,
        pruned=pruned,
        banks=use_banks,
        read_mode=use_rm,
        periph_vt=use_pvt,
        selective_precharge=use_sp,
        auto_size=use_sz,
        m5_mesh=use_mesh,
        chip_enable=use_ce,
    )

    spec_matches = (
        spec is not None
        and spec.ways == use_ways
        and spec.fins == use_fins
        and spec.vt == use_vt
        and spec.keeper_fins == use_kf
        and spec.keeper_stack == use_ks
        and spec.registered_output == use_reg
        and spec.banks == use_banks
        and spec.read_mode == use_rm
        and spec.periph_vt == use_pvt
        and spec.selective_precharge == use_sp
        and spec.auto_size == use_sz
        and spec.m5_mesh == use_mesh
        and spec.chip_enable == use_ce
    )

    if verify_layout:
        build_spec = (
            spec
            if spec_matches and spec is not None
            else BromSpec(
                depth=depth,
                bits=bits,
                ways=use_ways,
                fins=use_fins,
                vt=use_vt,
                keeper_fins=use_kf,
                keeper_stack=use_ks,
                registered_output=use_reg,
                banks=use_banks,
                periph_vt=use_pvt,
                chip_enable=use_ce,
                read_mode=use_rm,
                selective_precharge=use_sp,
                m5_mesh=use_mesh,
                auto_size=use_sz,
            )
        )
        return _layout_verified_brom_metrics(
            build_spec,
            replica_share=replica_share,
            replica_extra_blocks=replica_extra_blocks,
            replica_guard_pairs=replica_guard_pairs,
            self_timed=use_st,
            pruned=pruned,
            words=words,
            corner=corner,
        )

    return _analytical_brom_metrics(
        depth,
        bits,
        ways=use_ways,
        fins=use_fins,
        vt=use_vt,
        keeper_fins=use_kf,
        keeper_stack=use_ks,
        replica_share=replica_share,
        replica_extra_blocks=replica_extra_blocks,
        replica_guard_pairs=replica_guard_pairs,
        self_timed=use_st,
        registered_output=use_reg,
        pruned=pruned,
        banks=use_banks,
        read_mode=use_rm,
        periph_vt=use_pvt,
        selective_precharge=use_sp,
        auto_size=use_sz,
        m5_mesh=use_mesh,
        chip_enable=use_ce,
        corner=corner,
        spec=spec if spec_matches else None,
    )


@dataclass(frozen=True)
class BromCandidate:
    """One feasible B-ROM configuration and its full-macro metrics."""

    spec: BromSpec | None
    metrics: BromMetrics
    replica: ReplicaSpec | None = None
    pruned: bool = False

    @property
    def depth(self) -> int:
        return self.metrics.depth

    @property
    def bits(self) -> int:
        return self.metrics.bits

    @property
    def ways(self) -> int:
        return self.metrics.ways

    @property
    def banks(self) -> int:
        return self.metrics.banks

    @property
    def fins(self) -> int:
        return self.metrics.fins

    @property
    def replica_share(self) -> int:
        return self.metrics.replica_share

    @property
    def read_mode(self) -> str:
        return self.metrics.read_mode

    @property
    def periph_vt(self) -> str | None:
        return self.metrics.periph_vt

    @property
    def selective_precharge(self) -> bool:
        return self.metrics.selective_precharge

    @property
    def auto_size(self) -> bool:
        return self.metrics.auto_size

    @property
    def m5_mesh(self) -> bool:
        return self.metrics.m5_mesh

    @property
    def chip_enable(self) -> bool:
        return self.metrics.chip_enable

    @property
    def cell_name(self) -> str:
        mode = (
            "pruned"
            if self.pruned
            else ("selftimed" if self.metrics.self_timed else "phases")
        )
        bank_tag = f"_b{self.banks}" if self.banks > 1 else ""
        if self.spec is not None:
            feat_tags = spec_feature_tags(self.spec)
        else:
            feat_tags = ""
            if self.periph_vt is not None and self.periph_vt != "rvt":
                feat_tags += f"_p{self.periph_vt}"
            if self.read_mode == "edge_flow_through":
                feat_tags += "_ft"
            if self.selective_precharge:
                feat_tags += "_sp"
            if self.chip_enable:
                feat_tags += "_ce"
            if self.m5_mesh:
                feat_tags += "_mesh"
            if self.auto_size:
                feat_tags += "_sz"
        name = (
            f"brom_{mode}_{self.depth}x{self.bits}"
            f"_m{self.ways}{bank_tag}_f{self.fins}{feat_tags}"
        )
        if self.metrics.registered_output:
            name += "_reg"
        if self.metrics.self_timed and self.replica_share > 1:
            name += f"_rs{self.replica_share}"
        return name

    def report(self) -> dict[str, Any]:
        return {
            "cell": self.cell_name,
            "parameters": {
                "depth": self.depth,
                "bits": self.bits,
                "ways": self.ways,
                "banks": self.banks,
                "fins": self.fins,
                "replica_share": self.replica_share,
                "self_timed": self.metrics.self_timed,
                "registered_output": self.metrics.registered_output,
                "pruned": self.pruned,
                "read_mode": self.read_mode,
                "periph_vt": self.periph_vt,
                "selective_precharge": self.selective_precharge,
                "auto_size": self.auto_size,
                "m5_mesh": self.m5_mesh,
                "chip_enable": self.chip_enable,
                "spec": asdict(self.spec) if self.spec is not None else None,
                "replica": asdict(self.replica) if self.replica is not None else None,
            },
            "envelope": {
                **asdict(self.metrics),
                "total_bits": self.metrics.total_bits,
                "area_um2": self.metrics.area_um2,
                "core_area_um2": self.metrics.core_area_um2,
                "density_mb_per_mm2": self.metrics.density_mb_per_mm2,
                "um2_per_bit": self.metrics.um2_per_bit,
                "efficiency": self.metrics.efficiency,
                "aspect_ratio": self.metrics.aspect_ratio,
                "fmax_ghz": self.metrics.fmax_ghz,
                "edp_pj_ns": self.metrics.edp_pj_ns,
            },
            "timing": {
                "corner": self.metrics.timing_corner,
                "clk_q_ps": self.metrics.clk_q_ps,
                "min_period_ps": self.metrics.min_period_ps,
                "fmax_ghz": self.metrics.fmax_ghz,
            },
            "power": {
                "corner": self.metrics.timing_corner,
                "read_energy_pj": self.metrics.read_energy_pj,
                "bit_energy_fj": self.metrics.bit_energy_fj,
                "leakage_uw": self.metrics.leakage_uw,
                "edp_pj_ns": self.metrics.edp_pj_ns,
            },
        }


@dataclass(frozen=True)
class BromRejectedShape:
    """One rejected B-ROM candidate and the physical/compiler reason."""

    depth: int
    word_bits: int
    ways: int
    fins: int
    replica_share: int
    reason: str
    pruned: bool = False
    banks: int = 1
    read_mode: str = "two_phase"
    periph_vt: str | None = None
    selective_precharge: bool = False
    auto_size: bool = False
    m5_mesh: bool = False
    chip_enable: bool = False


@dataclass(frozen=True)
class BromShapeSearch:
    """Ranked feasible B-ROM candidates and rejected shapes for one target tile."""

    depth: int
    word_bits: int
    candidates: tuple[BromCandidate, ...]
    rejected: tuple[BromRejectedShape, ...]
    verified_layout: bool = False
    objective: str = "area"
    corner: str = "typical"

    @property
    def best(self) -> BromCandidate:
        if not self.candidates:
            reasons = "; ".join(dict.fromkeys(r.reason for r in self.rejected))
            raise ValueError(f"no feasible B-ROM shapes: {reasons}")
        return self.candidates[0]

    @property
    def pareto(self) -> list[BromCandidate]:
        return pareto_front(
            self.candidates,
            lambda c: (
                c.metrics.area_um2,
                c.metrics.min_period_ps,
                c.metrics.clk_q_ps,
                c.metrics.read_energy_pj,
                c.metrics.leakage_uw,
                float(c.metrics.replica_share),
            ),
        )

    def report(self) -> dict[str, Any]:
        return {
            "format": "chipforge_asap7.brom_shape_search.v1",
            "objective": self.objective,
            "objective_description": _OBJECTIVE_DESCRIPTIONS.get(
                self.objective, _OBJECTIVE_DESCRIPTIONS["area"]
            ),
            "corner": self.corner,
            "limits": [
                "Analytical mode estimates drawn macro bounds calibrated against dense_macro without building GDS.",
                "Timing, energy, and leakage come from brom.views.estimate_timing() analytical models.",
                "Candidates require gdscheck DRC, KLayout LVS, and extracted SPICE timing qualification.",
            ],
            "depth": self.depth,
            "word_bits": self.word_bits,
            "verified_layout": self.verified_layout,
            "selected": self.best.cell_name if self.candidates else None,
            "pareto": [c.cell_name for c in self.pareto],
            "candidates": [c.report() for c in self.candidates],
            "rejected": [asdict(r) for r in self.rejected],
        }


def _dedupe_positive_ints(name: str, values: Sequence[int]) -> tuple[int, ...]:
    items = tuple(dict.fromkeys(values))
    if not items or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in items
    ):
        raise ValueError(f"{name} must contain positive integers")
    return items


def _resolve_search_axis(
    singular_name: str,
    singular: Any,
    plural_name: str,
    plural: Any,
    default: tuple[Any, ...],
) -> Any:
    if singular is not _UNSET and plural is not _UNSET:
        raise ValueError(f"pass either {singular_name} or {plural_name}, not both")
    if plural is not _UNSET:
        return plural
    if singular is not _UNSET:
        return singular
    return default


def _dedupe_bools(name: str, values: bool | Sequence[bool]) -> tuple[bool, ...]:
    seq = (values,) if isinstance(values, bool) else values
    if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
        raise TypeError(f"{name} must be a bool or sequence of bools, got {values!r}")
    items = tuple(dict.fromkeys(seq))
    if not items:
        raise ValueError(f"{name} must not be empty")
    if any(not isinstance(v, bool) for v in items):
        raise TypeError(f"{name} must contain only bools, got {values!r}")
    return items


def _dedupe_read_modes(values: str | Sequence[str]) -> tuple[str, ...]:
    seq = (values,) if isinstance(values, str) else values
    if isinstance(seq, bytes) or not isinstance(seq, Sequence):
        raise TypeError(
            f"read_mode must be a str or sequence of str, got {values!r}"
        )
    items = tuple(dict.fromkeys(seq))
    if not items or any(
        not isinstance(v, str) or v not in BROM_SUPPORTED_READ_MODES for v in items
    ):
        raise ValueError(
            f"read_mode must contain values in {BROM_SUPPORTED_READ_MODES}, got {values!r}"
        )
    return items


def _dedupe_periph_vts(
    values: str | None | Sequence[str | None],
) -> tuple[str | None, ...]:
    if values is None or isinstance(values, str):
        seq: Sequence[str | None] = (values,)
    elif isinstance(values, bytes) or not isinstance(values, Sequence):
        raise TypeError(
            f"periph_vt must be None, str, or sequence of str/None, got {values!r}"
        )
    else:
        seq = values
    items = tuple(dict.fromkeys(seq))
    if not items or any(
        v is not None
        and (not isinstance(v, str) or v not in BROM_SUPPORTED_PERIPH_VTS)
        for v in items
    ):
        raise ValueError(
            f"periph_vt must contain None or values in {BROM_SUPPORTED_PERIPH_VTS}, "
            f"got {values!r}"
        )
    return items


def search_brom_shapes(
    depth: int,
    word_bits: int,
    *,
    ways: Sequence[int] = BROM_SUPPORTED_WAYS,
    fins: Sequence[int] = (2,),
    replica_shares: Sequence[int] | None = None,
    banks: Sequence[int] = (1,),
    vt: str = "rvt",
    keeper_fins: int = 0,
    keeper_stack: int = 2,
    self_timed: bool | None = None,
    registered_output: bool | None = None,
    pruned: bool = False,
    replica_extra_blocks: int = 1,
    replica_guard_pairs: int | None = None,
    max_words: int | None = BROM_MAX_WORDS,
    max_slice_bits: int | None = BROM_MAX_SLICE_BITS,
    verify_layout: bool = False,
    check_compiler: bool = True,
    words: Sequence[int] | None = None,
    read_mode: str | Sequence[str] = _UNSET,
    read_modes: Sequence[str] = _UNSET,
    periph_vt: str | None | Sequence[str | None] = _UNSET,
    periph_vts: Sequence[str | None] = _UNSET,
    selective_precharge: bool | Sequence[bool] = _UNSET,
    selective_precharges: Sequence[bool] = _UNSET,
    auto_size: bool | Sequence[bool] = _UNSET,
    auto_sizes: Sequence[bool] = _UNSET,
    m5_mesh: bool | Sequence[bool] = _UNSET,
    m5_meshes: Sequence[bool] = _UNSET,
    chip_enable: bool = False,
    objective: str = "area",
    corner: str = "typical",
    max_area_um2: float | None = None,
    max_clk_q_ps: float | None = None,
    max_min_period_ps: float | None = None,
    max_read_energy_pj: float | None = None,
    max_leakage_uw: float | None = None,
) -> BromShapeSearch:
    """Enumerate B-ROM architecture & P2 feature combinations for a ``depth x word_bits`` tile.

    Supports searching over ``ways`` (``1, 2, 4, 8``), ``banks`` (``1, 2``),
    ``fins``, ``replica_shares``, ``read_mode`` (``two_phase``,
    ``edge_flow_through``), ``periph_vt`` (``None``, ``rvt``, ``lvt``, ``slvt``),
    ``selective_precharge``, ``auto_size``, and ``m5_mesh``, with analytical
    timing (``clk_q_ps``, ``min_period_ps``), dynamic read energy
    (``read_energy_pj``, ``bit_energy_fj``), and static leakage (``leakage_uw``)
    from ``brom.views.estimate_timing()``.

    Ranks feasible candidates by ``objective`` in ``("area", "delay", "energy",
    "edp")`` (default ``"area"`` for 100% backwards compatibility) and exposes
    the multi-objective Pareto front on ``search.pareto``. Invalid physical,
    compiler, or budget-exceeding combinations are recorded in ``rejected``.
    """
    _validate_positive_int("depth", depth)
    _validate_positive_int("word_bits", word_bits)
    obj = _validate_objective(objective)
    canon_corner = normalize_corner(corner)
    if not isinstance(pruned, bool):
        raise TypeError(f"pruned must be a bool, got {pruned!r}")
    use_st = (not pruned) if self_timed is None else self_timed
    if not isinstance(use_st, bool):
        raise TypeError(f"self_timed must be a bool, got {use_st!r}")
    if registered_output is not None and not isinstance(registered_output, bool):
        raise TypeError(f"registered_output must be a bool, got {registered_output!r}")
    if not isinstance(chip_enable, bool):
        raise TypeError(f"chip_enable must be a bool, got {chip_enable!r}")
    if not isinstance(verify_layout, bool):
        raise TypeError(f"verify_layout must be a bool, got {verify_layout!r}")
    if not isinstance(check_compiler, bool):
        raise TypeError(f"check_compiler must be a bool, got {check_compiler!r}")
    if verify_layout and not check_compiler:
        raise ValueError("verify_layout=True requires check_compiler=True")

    way_choices = _dedupe_positive_ints("ways", ways)
    bank_choices = _dedupe_positive_ints("banks", banks)
    fin_choices = _dedupe_positive_ints("fins", fins)
    share_choices = _dedupe_positive_ints(
        "replica_shares",
        replica_shares if replica_shares is not None else ((1, 4) if use_st else (1,)),
    )
    read_mode_choices = _dedupe_read_modes(
        _resolve_search_axis("read_mode", read_mode, "read_modes", read_modes, ("two_phase",))
    )
    periph_vt_choices = _dedupe_periph_vts(
        _resolve_search_axis("periph_vt", periph_vt, "periph_vts", periph_vts, (None,))
    )
    sp_choices = _dedupe_bools(
        "selective_precharge",
        _resolve_search_axis(
            "selective_precharge",
            selective_precharge,
            "selective_precharges",
            selective_precharges,
            (False,),
        ),
    )
    sz_choices = _dedupe_bools(
        "auto_size",
        _resolve_search_axis("auto_size", auto_size, "auto_sizes", auto_sizes, (False,)),
    )
    mesh_choices = _dedupe_bools(
        "m5_mesh",
        _resolve_search_axis("m5_mesh", m5_mesh, "m5_meshes", m5_meshes, (False,)),
    )
    if max_words is not None:
        _validate_positive_int("max_words", max_words)
    if max_slice_bits is not None:
        _validate_positive_int("max_slice_bits", max_slice_bits)
    lim_area = _validate_positive_float_opt("max_area_um2", max_area_um2)
    lim_clk_q = _validate_positive_float_opt("max_clk_q_ps", max_clk_q_ps)
    lim_min_p = _validate_positive_float_opt("max_min_period_ps", max_min_period_ps)
    lim_energy = _validate_positive_float_opt("max_read_energy_pj", max_read_energy_pj)
    lim_leak = _validate_positive_float_opt("max_leakage_uw", max_leakage_uw)

    multi_tap_cache: dict[tuple[int, str], bool] = {}
    candidates: list[BromCandidate] = []
    rejected: list[BromRejectedShape] = []

    def reject(
        way: int,
        bank_count: int,
        fin: int,
        share: int,
        rm: str,
        pvt: str | None,
        sp: bool,
        sz: bool,
        mesh: bool,
        reason: str,
    ) -> None:
        rejected.append(
            BromRejectedShape(
                depth,
                word_bits,
                way,
                fin,
                share,
                reason,
                pruned=pruned,
                banks=bank_count,
                read_mode=rm,
                periph_vt=pvt,
                selective_precharge=sp,
                auto_size=sz,
                m5_mesh=mesh,
                chip_enable=chip_enable,
            )
        )

    for way in way_choices:
        for bank_count in bank_choices:
            for fin in fin_choices:
                for share in share_choices:
                    for rm in read_mode_choices:
                        for pvt in periph_vt_choices:
                            for sp in sp_choices:
                                for sz in sz_choices:
                                    for mesh in mesh_choices:
                                        if max_words is not None and depth > max_words:
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"{depth} words exceed max_words ({max_words})",
                                            )
                                            continue
                                        if (
                                            max_slice_bits is not None
                                            and word_bits > max_slice_bits
                                        ):
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"{word_bits} bits exceed max_slice_bits ({max_slice_bits})",
                                            )
                                            continue
                                        cand_reg = (
                                            (
                                                False
                                                if rm == "edge_flow_through"
                                                else (use_st and not pruned)
                                            )
                                            if registered_output is None
                                            else registered_output
                                        )
                                        try:
                                            _validate_shape_args(
                                                depth=depth,
                                                word_bits=word_bits,
                                                ways=way,
                                                fins=fin,
                                                vt=vt,
                                                keeper_fins=keeper_fins,
                                                keeper_stack=keeper_stack,
                                                replica_share=share,
                                                replica_extra_blocks=replica_extra_blocks,
                                                replica_guard_pairs=replica_guard_pairs,
                                                self_timed=use_st,
                                                registered_output=cand_reg,
                                                pruned=pruned,
                                                banks=bank_count,
                                                read_mode=rm,
                                                periph_vt=pvt,
                                                selective_precharge=sp,
                                                auto_size=sz,
                                                m5_mesh=mesh,
                                                chip_enable=chip_enable,
                                            )
                                        except ValueError as exc:
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                str(exc),
                                            )
                                            continue

                                        spec: BromSpec | None = None
                                        try:
                                            spec = BromSpec(
                                                depth=depth,
                                                bits=word_bits,
                                                ways=way,
                                                fins=fin,
                                                vt=vt,
                                                keeper_fins=keeper_fins,
                                                keeper_stack=keeper_stack,
                                                registered_output=cand_reg,
                                                banks=bank_count,
                                                periph_vt=pvt,
                                                chip_enable=chip_enable,
                                                read_mode=rm,
                                                selective_precharge=sp,
                                                m5_mesh=mesh,
                                                auto_size=sz,
                                            )
                                        except ValueError as exc:
                                            if check_compiler:
                                                reject(
                                                    way,
                                                    bank_count,
                                                    fin,
                                                    share,
                                                    rm,
                                                    pvt,
                                                    sp,
                                                    sz,
                                                    mesh,
                                                    str(exc),
                                                )
                                                continue
                                            spec = None

                                        if use_st:
                                            if replica_guard_pairs is not None:
                                                eff_gp = replica_guard_pairs
                                            elif sz and spec is not None:
                                                from .sizing import auto_guard_pairs

                                                eff_gp = auto_guard_pairs(spec)
                                            else:
                                                eff_gp = 4
                                            replica_spec: ReplicaSpec | None = (
                                                ReplicaSpec(
                                                    guard_pairs=eff_gp,
                                                    extra_blocks=replica_extra_blocks,
                                                    share=share,
                                                )
                                            )
                                        else:
                                            replica_spec = None

                                        if check_compiler and use_st and spec is not None:
                                            key = (fin, vt)
                                            if key not in multi_tap_cache:
                                                multi_tap_cache[key] = (
                                                    _compiler_supports_multi_tap(fin, vt)
                                                )
                                            if not multi_tap_cache[key]:
                                                plan = default_selector_plan(fin, vt)
                                                if (
                                                    (
                                                        spec.replica_blocks
                                                        + replica_extra_blocks
                                                    )
                                                    * plan.height
                                                    + _SINGLE_TAP_TOP_OFFSET_NM
                                                    > _SINGLE_TAP_MAX_HEIGHT_NM
                                                ):
                                                    reject(
                                                        way,
                                                        bank_count,
                                                        fin,
                                                        share,
                                                        rm,
                                                        pvt,
                                                        sp,
                                                        sz,
                                                        mesh,
                                                        "replica exceeds single tap row reach; reduce depth or extra_blocks",
                                                    )
                                                    continue

                                        try:
                                            metrics = brom_metrics(
                                                spec if spec is not None else depth,
                                                None if spec is not None else word_bits,
                                                ways=way,
                                                fins=fin,
                                                vt=vt,
                                                keeper_fins=keeper_fins,
                                                keeper_stack=keeper_stack,
                                                replica_share=share,
                                                replica_extra_blocks=replica_extra_blocks,
                                                replica_guard_pairs=replica_guard_pairs,
                                                self_timed=use_st,
                                                registered_output=cand_reg,
                                                pruned=pruned,
                                                banks=bank_count,
                                                read_mode=rm,
                                                periph_vt=pvt,
                                                selective_precharge=sp,
                                                auto_size=sz,
                                                m5_mesh=mesh,
                                                chip_enable=chip_enable,
                                                corner=canon_corner,
                                                verify_layout=verify_layout,
                                                words=words,
                                            )
                                        except ValueError as exc:
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                str(exc),
                                            )
                                            continue

                                        if lim_area is not None and metrics.area_um2 > lim_area:
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"area_um2 ({metrics.area_um2:.2f}) exceeds max_area_um2 ({lim_area:.2f})",
                                            )
                                            continue
                                        if (
                                            lim_clk_q is not None
                                            and metrics.clk_q_ps > lim_clk_q
                                        ):
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"clk_q_ps ({metrics.clk_q_ps:.2f}) exceeds max_clk_q_ps ({lim_clk_q:.2f})",
                                            )
                                            continue
                                        if (
                                            lim_min_p is not None
                                            and metrics.min_period_ps > lim_min_p
                                        ):
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"min_period_ps ({metrics.min_period_ps:.2f}) exceeds max_min_period_ps ({lim_min_p:.2f})",
                                            )
                                            continue
                                        if (
                                            lim_energy is not None
                                            and metrics.read_energy_pj > lim_energy
                                        ):
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"read_energy_pj ({metrics.read_energy_pj:.4f}) exceeds max_read_energy_pj ({lim_energy:.4f})",
                                            )
                                            continue
                                        if (
                                            lim_leak is not None
                                            and metrics.leakage_uw > lim_leak
                                        ):
                                            reject(
                                                way,
                                                bank_count,
                                                fin,
                                                share,
                                                rm,
                                                pvt,
                                                sp,
                                                sz,
                                                mesh,
                                                f"leakage_uw ({metrics.leakage_uw:.4f}) exceeds max_leakage_uw ({lim_leak:.4f})",
                                            )
                                            continue

                                        candidates.append(
                                            BromCandidate(
                                                spec=spec,
                                                metrics=metrics,
                                                replica=replica_spec,
                                                pruned=pruned,
                                            )
                                        )

    candidates.sort(key=lambda c: c.metrics.objective_cost(obj))
    return BromShapeSearch(
        depth=depth,
        word_bits=word_bits,
        candidates=tuple(candidates),
        rejected=tuple(rejected),
        verified_layout=verify_layout,
        objective=obj,
        corner=canon_corner,
    )
