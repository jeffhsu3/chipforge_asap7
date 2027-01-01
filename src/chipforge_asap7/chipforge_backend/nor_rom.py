"""ASAP7 NOR ROM (``chipforge_asap7.devices.rom_*``) as the weight ROM of one L-Unit.

``rom_macro_backend="asap7_nor_rom"``: registered when ``chipforge_asap7`` is
imported with chipforge installed, as chipforge_gt2n registers ``gt2n_nor``.
Core's ``chipforge.memory.asap7_nor_rom`` re-exports this module. The built
banks stay in core's ``macros/asap7_nor_rom`` (`rom_macros_dir`).

This is the same arrangement as `chipforge_asap7.chipforge_backend.brom`, with a different
compiler: one L-Unit macro serves every unit, hardened against a bank of
stable-named abstracts (``scripts/asap7_nor_rom_bank.py``), and each unit's
programmed macros replace those cells after P&R (``scripts/program_brom_gds_swap.py``,
which reads the bank's ``compiler``). Programming only adds V1s at the array's bit
sites. Unlike the B-ROM's V2/V3, V1 is also the periphery's via, so the compiler's
``frozen_geometry_sha256`` is what catches a periphery V1 changing.

The pins match the B-ROM's, and the compiler supports both clocked read
contracts of docs/rom_macro_contract.md:

- ``read_mode="edge_flow_through"`` (default, ``asap7-rom --flow-through``):
  CLK rising latches A and starts a read that times itself from a replica, Q
  takes the word before the next rise and holds it until the read after, and
  the bitlines precharge in between.
- ``read_mode="two_phase"`` (``asap7-rom --register --keeper``): CLK high
  precharges, CLK falling latches A and evaluates during CLK low (with keepers
  for hold immunity), and Q updates on CLK rising with a short ``CLK->Q``.

A paced bank (``ce_paced=True``, ``asap7-rom --ce-paced``) is the same
flow-through circuit shipped for a clock faster than its read: ``CE`` is high
only on edges at least its Liberty's ``rom_read_interval`` apart, which a
burst adapter in core keeps (``burst_words``), and ``CLK`` has no
``min_period``.  A paced bank is up to `NOR_ROM_MAX_PACED_BITS` wide: it
holds several words of a burst in one row.

RESETN must be released before the first read. Depth comes from `nor_rom_depth`
(power-of-two by default, or exact multiples of ``2 * interleave * column_mux``
with ``exact=True``), not the 1-1.5-2 catalog.

The Liberty is whatever the compiler wrote: estimated, or simulated if the bank was
given a timing report (``asap7-rom --characterize``). Neither is sign-off.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from chipforge.memory.rom_interface import (
    ROMCollateral,
    ROMMacroInterface,
    register_rom_macro_interface,
)

from .brom import CORNERS, bank_dir
from .paths import rom_macros_dir

if TYPE_CHECKING:
    from ..devices.rom_decoder import RomDecoderSpec

ASAP7_NOR_ROM_BACKEND = "asap7_nor_rom"
ASAP7_NOR_ROM_ROOT = rom_macros_dir() / "asap7_nor_rom"
#: Supported in-macro bitline column mux ratios.
NOR_ROM_WAYS = (1, 2, 4, 8)
#: Supported vertical array bank counts (1 = bottom-only; 2 = top+bottom shared decoder).
NOR_ROM_BANKS = (1, 2)
#: Supported clocked read contracts for ASAP7 NOR ROM macros.
NOR_ROM_READ_MODES = ("edge_flow_through", "two_phase")
#: Supported peripheral transistor threshold flavors, independent of the bitcell.
NOR_ROM_PERIPH_VTS = ("rvt", "lvt", "slvt")
NOR_ROM_BITCELL_VTS = ("rvt", "sram")
#: Default bitcell fin count, array strap interval, and bank count (kept untagged in macro names).
NOR_ROM_DEFAULT_FINS = 2
NOR_ROM_DEFAULT_STRAP_EVERY = 16
NOR_ROM_DEFAULT_BANKS = 1
NOR_ROM_DEFAULT_CHIP_ENABLE = False
NOR_ROM_DEFAULT_CE_PACED = False
NOR_ROM_DEFAULT_SEQUENTIAL = False
NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE = False
NOR_ROM_DEFAULT_M5_MESH = False
NOR_ROM_DEFAULT_READ_MODE: Literal["edge_flow_through", "two_phase"] = (
    "edge_flow_through"
)
NOR_ROM_DEFAULT_PERIPH_VT: Literal["rvt", "lvt", "slvt"] | None = None
NOR_ROM_DEFAULT_SKEW_SENSE = False
NOR_ROM_DEFAULT_OUTPUT_REG = False
#: The depths the compiler builds a clocked macro at (up to 16384 words at mux=8).
NOR_ROM_MIN_WORDS = 16
NOR_ROM_MAX_WORDS = 16384
#: Widest macro a word is split into (M5/M6 pin escape supports up to 280 bits).
NOR_ROM_MAX_SLICE_BITS = 280
#: Widest paced macro, which holds a burst of words per row: a 1024x592 mux-1
#: macro escapes every pin DRC and LVS clean, at one or two banks.
NOR_ROM_MAX_PACED_BITS = 592


def _resolve_read_mode(
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    flow_through: bool | None = None,
) -> Literal["edge_flow_through", "two_phase"]:
    """Resolve ``read_mode`` / ``flow_through`` into a validated read contract."""
    if flow_through is not None and not isinstance(flow_through, bool):
        raise TypeError(
            f"NOR ROM flow_through must be a bool or None, got {flow_through!r}"
        )
    if read_mode is not None:
        if not isinstance(read_mode, str) or read_mode not in NOR_ROM_READ_MODES:
            raise ValueError(
                f"NOR ROM read_mode must be one of {NOR_ROM_READ_MODES}, "
                f"got {read_mode!r}"
            )
        if flow_through is not None:
            expected = "edge_flow_through" if flow_through else "two_phase"
            if read_mode != expected:
                raise ValueError(
                    f"conflicting NOR ROM read_mode={read_mode!r} and "
                    f"flow_through={flow_through!r}"
                )
        return read_mode  # type: ignore[return-value]
    if flow_through is not None:
        return "edge_flow_through" if flow_through else "two_phase"
    return NOR_ROM_DEFAULT_READ_MODE


def _validate_nor_rom_periph_vt(periph_vt: str | None) -> None:
    if periph_vt is not None and (
        not isinstance(periph_vt, str) or periph_vt not in NOR_ROM_PERIPH_VTS
    ):
        raise ValueError(
            f"NOR ROM periph_vt must be one of {NOR_ROM_PERIPH_VTS} or None, "
            f"got {periph_vt!r}"
        )


def _validate_bitcell_vt(bitcell_vt: str, sequential: bool) -> None:
    if bitcell_vt not in NOR_ROM_BITCELL_VTS:
        raise ValueError(f"invalid bitcell_vt {bitcell_vt!r}")
    if bitcell_vt == "sram" and not sequential:
        raise ValueError("SRAM-threshold bitcells require a sequential weight ROM")


def _validate_nor_rom_bools(
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
    ce_paced: bool = NOR_ROM_DEFAULT_CE_PACED,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
) -> None:
    if not isinstance(ce_paced, bool):
        raise TypeError(f"NOR ROM ce_paced must be a bool, got {ce_paced!r}")
    if not isinstance(sequential, bool):
        raise TypeError(f"NOR ROM sequential must be a bool, got {sequential!r}")
    if not isinstance(chip_enable, bool):
        raise TypeError(f"NOR ROM chip_enable must be a bool, got {chip_enable!r}")
    if not isinstance(selective_precharge, bool):
        raise TypeError(
            f"NOR ROM selective_precharge must be a bool, got {selective_precharge!r}"
        )
    if not isinstance(m5_mesh, bool):
        raise TypeError(f"NOR ROM m5_mesh must be a bool, got {m5_mesh!r}")
    if not isinstance(skew_sense, bool):
        raise TypeError(f"NOR ROM skew_sense must be a bool, got {skew_sense!r}")
    if not isinstance(output_reg, bool):
        raise TypeError(f"NOR ROM output_reg must be a bool, got {output_reg!r}")


def _validate_nor_rom_options(
    column_mux: int,
    fins: int,
    strap_every: int,
    banks: int = NOR_ROM_DEFAULT_BANKS,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
    ce_paced: bool = NOR_ROM_DEFAULT_CE_PACED,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
) -> None:
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        skew_sense=skew_sense,
        output_reg=output_reg,
        ce_paced=ce_paced,
        sequential=sequential,
    )
    _validate_nor_rom_periph_vt(periph_vt)
    _validate_bitcell_vt(bitcell_vt, sequential)
    if isinstance(column_mux, bool) or column_mux not in NOR_ROM_WAYS:
        raise ValueError(
            f"NOR ROM column mux must be one of {NOR_ROM_WAYS}, got {column_mux!r}"
        )
    if selective_precharge and column_mux < 2:
        raise ValueError(
            f"NOR ROM selective_precharge requires column_mux > 1, got {column_mux!r}"
        )
    if isinstance(fins, bool) or not isinstance(fins, int) or fins < 1:
        raise ValueError(f"NOR ROM bitcell fins must be a positive integer, got {fins!r}")
    if (
        isinstance(strap_every, bool)
        or not isinstance(strap_every, int)
        or strap_every < 1
    ):
        raise ValueError(
            f"NOR ROM strap_every must be a positive integer, got {strap_every!r}"
        )
    if isinstance(banks, bool) or banks not in NOR_ROM_BANKS:
        raise ValueError(
            f"NOR ROM banks must be one of {NOR_ROM_BANKS}, got {banks!r}"
        )


def nor_rom_depth(
    depth: int,
    column_mux: int = 1,
    *,
    exact: bool = False,
    interleave: int = 8,
) -> int:
    """Words in the NOR ROM bank holding ``depth`` words.

    By default rounds up to the next power of two.  With ``exact=True``,
    rounds up to the next multiple of ``2 * interleave * column_mux`` so
    addressed and sequential banks omit unused wordline slots at every
    column mux ratio.
    """
    _validate_nor_rom_options(
        column_mux, NOR_ROM_DEFAULT_FINS, NOR_ROM_DEFAULT_STRAP_EVERY
    )
    min_words = NOR_ROM_MIN_WORDS * column_mux
    words = max(int(depth), min_words)
    if words > NOR_ROM_MAX_WORDS:
        raise ValueError(
            f"{depth} words do not fit one NOR ROM macro of at most "
            f"{NOR_ROM_MAX_WORDS} words"
        )
    if exact:
        step = 2 * interleave * column_mux
        rounded = -(-words // step) * step
        if rounded > NOR_ROM_MAX_WORDS:
            raise ValueError(
                f"{depth} words do not fit one NOR ROM macro of at most "
                f"{NOR_ROM_MAX_WORDS} words"
            )
        return rounded
    return 1 << (words - 1).bit_length()


def nor_rom_lunit_name(
    depth: int,
    input_size: int,
    weight_width: int = 4,
    lanes: int = 1,
    column_mux: int = 1,
    fins: int = NOR_ROM_DEFAULT_FINS,
    strap_every: int = NOR_ROM_DEFAULT_STRAP_EVERY,
    banks: int = NOR_ROM_DEFAULT_BANKS,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    flow_through: bool | None = None,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
    ce_paced: bool = NOR_ROM_DEFAULT_CE_PACED,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
    precharge_fingers: int | None = None,
    latch_rows: int | None = None,
    control_rows: int | None = None,
    interleave: int = 8,
    wordline_m3: int = 18,
    sample_m3: int = 18,
    control_inset_cpp: int | Literal["auto"] | None = None,
    seq_drive_fingers: int | None = None,
    far_replica: bool = False,
    ready_delay: int = 0,
    done_delay: int | None = None,
    taper_sample: bool = False,
    hold_eval: bool = False,
    compact_latch: bool = False,
    bitline_isolation: bool = False,
) -> str:
    """The name of the L-Unit macro hardened on a NOR ROM bank.

    Default ``column_mux=1, fins=2, strap_every=16, banks=1,
    read_mode="edge_flow_through"`` keeps the legacy untagged name; non-default
    high-density and clk-to-Q options (e.g. ``column_mux=2|4|8, fins=1,
    strap_every=64, banks=2, selective_precharge=True, chip_enable=True,
    m5_mesh=True, read_mode="two_phase", periph_vt="lvt"|"slvt",
    skew_sense=True, output_reg=True``) append deterministic suffixes before
    any ``_x{lanes}``.  ``ce_paced=True`` turns on chip enable and appends
    ``_ce_cp``.  ``sequential=True`` turns on chip enable and appends
    ``_ce_seq``.
    """
    _validate_nor_rom_options(
        column_mux,
        fins,
        strap_every,
        banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        periph_vt=periph_vt,
        bitcell_vt=bitcell_vt,
        skew_sense=skew_sense,
        output_reg=output_reg,
        ce_paced=ce_paced,
        sequential=sequential,
    )
    resolved_mode = _resolve_read_mode(read_mode, flow_through)
    name = f"LUnitNORROM_asap7_Macro_d{depth}_in{input_size}"
    if weight_width != 4:
        name += f"_w{weight_width}"
    if column_mux > 1:
        name += f"_mux{column_mux}"
    if fins != NOR_ROM_DEFAULT_FINS:
        name += f"_f{fins}"
    if strap_every != NOR_ROM_DEFAULT_STRAP_EVERY:
        name += f"_s{strap_every}"
    if banks != NOR_ROM_DEFAULT_BANKS:
        name += f"_b{banks}"
    if selective_precharge:
        name += "_sp"
    if chip_enable or ce_paced or sequential:
        name += "_ce"
    if ce_paced:
        name += "_cp"
    if sequential:
        name += "_seq"
    if bitcell_vt != "rvt":
        name += f"_bc{bitcell_vt}"
    if m5_mesh:
        name += "_mesh"
    if resolved_mode == "two_phase":
        name += "_2p"
    if periph_vt is not None and periph_vt != "rvt":
        name += f"_p{periph_vt}"
    if skew_sense:
        name += "_sk"
    if precharge_fingers is not None:
        name += f"_pre{precharge_fingers}"
    if latch_rows is not None and latch_rows != 1:
        name += f"_lr{latch_rows}"
    if control_rows is not None:
        name += f"_cr{control_rows}"
    if interleave != 8:
        name += f"_k{interleave}"
    if wordline_m3 != 18:
        name += f"_wl{wordline_m3}"
    if sample_m3 != 18:
        name += f"_sm{sample_m3}"
    if control_inset_cpp is not None:
        name += f"_inset{control_inset_cpp}"
    if seq_drive_fingers is not None:
        name += f"_drv{seq_drive_fingers}"
    if far_replica:
        name += "_far"
    if ready_delay:
        name += f"_rd{ready_delay}"
    if done_delay is not None:
        name += f"_ft{done_delay}"
    if taper_sample:
        name += "_tg2"
    if hold_eval:
        name += "_held"
    if compact_latch:
        name += "_li2"
    if bitline_isolation:
        name += "_shield_shifted" + ("_weak_pre36" if column_mux == 1 else "")
    if output_reg:
        name += "_oreg"
    return name + (f"_x{lanes}" if lanes > 1 else "")


def nor_rom_spec(
    words: int,
    bits: int,
    *,
    column_mux: int = 1,
    fins: int = NOR_ROM_DEFAULT_FINS,
    strap_every: int = NOR_ROM_DEFAULT_STRAP_EVERY,
    banks: int = NOR_ROM_DEFAULT_BANKS,
    interleave: int = 8,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    flow_through: bool | None = None,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    ce_paced: bool = NOR_ROM_DEFAULT_CE_PACED,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
    control_inset_cpp: int | Literal["auto"] | None = None,
    wordline_m3: int = 18,
    sample_m3: int = 18,
    precharge_fingers: int | None = None,
    latch_rows: int | None = None,
    control_rows: int | None = None,
    seq_drive_fingers: int | None = None,
    far_replica: bool = False,
    ready_delay: int = 0,
    done_delay: int | None = None,
    taper_sample: bool = False,
    hold_eval: bool = False,
    compact_latch: bool = False,
    bitline_isolation: bool = False,
) -> RomDecoderSpec:
    """Build the edge-pinned `RomDecoderSpec` for one bank slice.

    Defaults to ``read_mode="edge_flow_through"`` (``flow_through=True``).
    With ``read_mode="two_phase"`` (or ``flow_through=False``), sets
    ``flow_through=False, register=True, keeper=True`` for hold immunity.
    ``ce_paced=True`` needs the flow-through read, turns on chip enable and
    allows up to `NOR_ROM_MAX_PACED_BITS` bits.  ``sequential=True`` builds a
    sequential-wordline streaming NOR ROM (edge flow-through, chip-enabled,
    no address bus, synchronous ``REWIND``). For sequential banks only,
    ``bitcell_vt="sram"`` selects SRAMVT array and replica cells with RVT
    periphery by default. ``far_replica`` reserves the first bottom bitline.
    Its even ``ready_delay`` qualifies SAMPLE independently of the odd
    ``done_delay`` pulse width. A sequential macro places its
    controller in the wordline decoder where that is smaller
    (``control_inset_cpp="auto"``, its default); ``control_inset_cpp=0`` keeps
    the controller beside the decoder. An address-decoded macro folds its
    address latches and controller into the rows that make it smallest
    without slowing its read (`RomDecoderSpec.latch_fold`) unless
    ``latch_rows`` and ``control_rows`` are given.
    """
    _validate_nor_rom_options(
        column_mux,
        fins,
        strap_every,
        banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        periph_vt=periph_vt,
        bitcell_vt=bitcell_vt,
        skew_sense=skew_sense,
        ce_paced=ce_paced,
        sequential=sequential,
    )
    resolved_mode = _resolve_read_mode(read_mode, flow_through)
    is_flow_through = resolved_mode == "edge_flow_through"
    if ce_paced and not is_flow_through:
        raise ValueError(
            "a paced NOR ROM (ce_paced) needs read_mode='edge_flow_through'"
        )
    if sequential and not is_flow_through:
        raise ValueError(
            "a sequential-wordline NOR ROM (sequential=True) needs read_mode='edge_flow_through'"
        )
    if words > NOR_ROM_MAX_WORDS:
        raise ValueError(
            f"{words} words exceed NOR_ROM_MAX_WORDS ({NOR_ROM_MAX_WORDS})"
        )
    if ce_paced and bits > NOR_ROM_MAX_PACED_BITS:
        raise ValueError(
            f"{bits} bits exceed NOR_ROM_MAX_PACED_BITS ({NOR_ROM_MAX_PACED_BITS})"
        )
    if not ce_paced and bits > NOR_ROM_MAX_SLICE_BITS:
        raise ValueError(
            f"{bits} bits exceed NOR_ROM_MAX_SLICE_BITS ({NOR_ROM_MAX_SLICE_BITS})"
        )
    from ..devices.rom_bitcell import RomArraySpec, RomBitcellSpec
    from ..devices.rom_decoder import RomDecoderSpec

    return RomDecoderSpec(
        RomArraySpec(
            words=words,
            bits=bits,
            strap_every=strap_every,
            bitcell=RomBitcellSpec(fins=fins, vt=bitcell_vt),
            wordline_m3=wordline_m3,
        ),
        interleave=interleave,
        sample_m3=sample_m3,
        flow_through=is_flow_through,
        register=not is_flow_through,
        keeper=not is_flow_through,
        edge_pins=True,
        mux=column_mux,
        banks=banks,
        chip_enable=chip_enable or ce_paced or sequential,
        ce_paced=ce_paced,
        sequential=sequential,
        selective_precharge=selective_precharge,
        control_inset_cpp=control_inset_cpp,
        precharge_fingers=precharge_fingers,
        latch_rows=latch_rows,
        control_rows=control_rows,
        seq_drive_fingers=seq_drive_fingers,
        far_replica=far_replica,
        bitline_isolation=bitline_isolation,
        ready_delay=ready_delay,
        **({"done_delay": done_delay} if done_delay is not None else {}),
        taper_sample=taper_sample,
        hold_eval=hold_eval,
        compact_latch=compact_latch,
        m5_mesh=m5_mesh,
        periph_vt=periph_vt,
        skew_sense=skew_sense,
    )


@dataclass(frozen=True)
class NorRomPlan:
    """A NOR ROM bank's shape chosen for a clock period (`plan_nor_rom`).

    ``met`` says whether any legal shape meets the target; when it does not,
    the numbers are the fastest shape's and ``spec`` is ``None``.  ``geometry``
    uses core's ``NorDepthPlan.geometry`` flag keys and ``spec_kwargs`` the
    `nor_rom_spec` / `nor_rom_lunit_name` keyword arguments, so either rebuilds
    the same macro.  A paced plan's ``required_period_ps`` is the period its
    reads ``read_interval_cycles`` edges apart need, and ``read_interval_ps``
    its read interval.
    """

    words: int
    bits: int
    target_period_ps: float
    corner: str
    met: bool
    required_period_ps: float
    clk_q_ps: float
    area_um2: float
    spec: RomDecoderSpec | None = field(compare=False, repr=False)
    geometry: dict[str, Any] = field(compare=False)
    spec_kwargs: dict[str, Any] = field(compare=False)
    notes: tuple[str, ...] = ()
    report: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    read_interval_cycles: int = 1
    read_interval_ps: float | None = None
    normal_read_interval_ps: float | None = None
    carry_period: int | None = None
    carry_spacing_cycles: int | None = None


def nor_plan_geometry(spec: RomDecoderSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return CLI geometry and backend arguments for replay of a selected bank."""
    from ..devices.rom_search import sequential_options

    vt = spec.effective_periph_vt
    geometry: dict[str, Any] = {
        "mux": spec.mux,
        "array.bitcell.fins": spec.array.bitcell.fins,
        "array.strap-every": spec.array.strap_every,
    }
    if spec.banks > 1:
        geometry["banks"] = spec.banks
    if spec.selective_precharge:
        geometry["selective-precharge"] = True
    if spec.chip_enable:
        geometry["chip-enable"] = True
    if spec.ce_paced:
        geometry["ce-paced"] = True
    if spec.sequential:
        geometry["sequential"] = True
    if spec.array.bitcell.vt != "rvt":
        geometry["array.bitcell.vt"] = spec.array.bitcell.vt
    if vt != "rvt" or spec.array.bitcell.vt != "rvt":
        geometry["periph-vt"] = vt
    if spec.skew_sense:
        geometry["skew-sense"] = True
    if spec.precharge_fingers is not None:
        geometry["precharge-fingers"] = spec.precharge_fingers
    if spec.latch_rows is not None:
        geometry["latch-rows"] = spec.latch_rows
    if spec.control_rows is not None:
        geometry["control-rows"] = spec.control_rows
    if spec.m5_mesh:
        geometry["m5-mesh"] = True
    kwargs = {
        "column_mux": spec.mux,
        "fins": spec.array.bitcell.fins,
        "strap_every": spec.array.strap_every,
        "banks": spec.banks,
        "chip_enable": spec.chip_enable,
        "selective_precharge": spec.selective_precharge,
        "m5_mesh": spec.m5_mesh,
        "read_mode": "edge_flow_through" if spec.flow_through else "two_phase",
        "periph_vt": geometry.get("periph-vt"),
        "skew_sense": spec.skew_sense,
    }
    if spec.array.bitcell.vt != "rvt":
        kwargs["bitcell_vt"] = spec.array.bitcell.vt
    if spec.array.wordline_m3 != 18:
        geometry["array.wordline-m3"] = kwargs["wordline_m3"] = spec.array.wordline_m3
    if spec.sample_m3 != 18:
        geometry["sample-m3"] = kwargs["sample_m3"] = spec.sample_m3
    if spec.precharge_fingers is not None:
        kwargs["precharge_fingers"] = spec.precharge_fingers
    if spec.latch_rows is not None:
        kwargs["latch_rows"] = spec.latch_rows
    if spec.control_rows is not None:
        kwargs["control_rows"] = spec.control_rows
    if spec.ce_paced:
        kwargs["ce_paced"] = True
    if spec.sequential:
        kwargs["sequential"] = True
    if spec.interleave != 8:
        geometry["interleave"] = kwargs["interleave"] = spec.interleave
    for key, value in sequential_options(spec).items():
        geometry[key.replace("_", "-")] = kwargs[key] = value
    return geometry, kwargs


@functools.lru_cache(maxsize=256)
def plan_nor_rom(
    words: int,
    bits: int,
    *,
    target_period_ps: float,
    corner: str = "slow",
    max_clk_q_ps: float | None = None,
    fins: int = NOR_ROM_DEFAULT_FINS,
    strap_every: int = NOR_ROM_DEFAULT_STRAP_EVERY,
    interleave: int = 8,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    jobs: int = 1,
    ce_paced: bool = NOR_ROM_DEFAULT_CE_PACED,
    read_interval_cycles: int = 1,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
    carry_spacing_cycles: int | None = None,
    carry_period: int | None = None,
    precharge_fingers: int | None = None,
    latch_rows: int | None = None,
    control_rows: int | None = None,
    control_inset_cpp: int | Literal["auto"] | None = None,
    far_replica: bool = False,
    ready_delay: int = 0,
    done_delay: int | None = None,
    taper_sample: bool = False,
    hold_eval: bool = False,
    compact_latch: bool = False,
) -> NorRomPlan:
    """The smallest `words` x `bits` bank whose Liberty meets `target_period_ps`
    at `corner` (`chipforge_asap7.devices.rom_search.plan_rom_target`).

    Column mux and banks are chosen; ``periph_vt``/``skew_sense`` are where the
    periphery starts and may only be raised; selective precharge is dropped
    only if nothing meets the target with it.  Everything else, including the
    read contract and pins, is as given.  A paced bank (``ce_paced``) read
    every `read_interval_cycles` edges needs only its pulse widths to fit the
    period and its read interval to fit that many periods.  Does not raise for
    a missed target: ``met`` is False and the numbers are the fastest shape's.
    Cached per process.
    """
    from ..devices.rom_search import RomTargetError, plan_rom_target

    # Any legal shape will do as the start; keep wordlines <= 2048 when
    # possible so deep/wide bases stay cheap to construct.
    if sequential and words % (2 * interleave) == 0:
        # Start on a legal latch topology. The search rejects other muxes
        # with the same physical constraints as a fixed macro.
        muxes = (2, 4) if compact_latch else NOR_ROM_WAYS
        start_mux = max((m for m in muxes if words % (2 * interleave * m) == 0), default=1)
    else:
        legal_muxes = [
            m
            for m in NOR_ROM_WAYS
            if words >= 2 * interleave * m and words % (2 * interleave * m) == 0
        ]
        start_mux = next(
            (m for m in legal_muxes if words // m <= 2048),
            legal_muxes[-1] if legal_muxes else 1,
        )
    base = nor_rom_spec(
        words,
        bits,
        column_mux=start_mux,
        fins=fins,
        strap_every=strap_every,
        interleave=interleave,
        chip_enable=chip_enable,
        selective_precharge=False,
        m5_mesh=m5_mesh,
        read_mode=read_mode,
        periph_vt=periph_vt,
        bitcell_vt=bitcell_vt,
        skew_sense=skew_sense,
        ce_paced=ce_paced,
        sequential=sequential,
        precharge_fingers=precharge_fingers,
        latch_rows=latch_rows,
        control_rows=control_rows,
        control_inset_cpp=control_inset_cpp,
        far_replica=far_replica,
        ready_delay=ready_delay,
        done_delay=done_delay,
        taper_sample=taper_sample,
        hold_eval=hold_eval,
        compact_latch=compact_latch,
    )
    try:
        plan = plan_rom_target(
            base,
            float(target_period_ps),
            corner=corner,
            max_clk_q_ps=max_clk_q_ps,
            selective_precharge=selective_precharge,
            jobs=jobs,
            read_interval_cycles=read_interval_cycles,
            carry_spacing_cycles=carry_spacing_cycles,
            carry_period=carry_period,
        )
        chosen, met = plan.best, True
    except RomTargetError as exc:
        plan, chosen, met = exc.plan, exc.plan.fastest, False
    if chosen is None or chosen.timing is None:
        reasons = "; ".join(dict.fromkeys(r.reason for r in plan.rejected))
        raise ValueError(f"no legal {words}x{bits} NOR ROM shape: {reasons}")
    geometry, kwargs = nor_plan_geometry(chosen.spec)
    return NorRomPlan(
        words=words,
        bits=bits,
        target_period_ps=float(target_period_ps),
        corner=plan.corner,
        met=met,
        required_period_ps=chosen.timing.period_for(
            read_interval_cycles, carry_spacing_cycles=carry_spacing_cycles
        ),
        clk_q_ps=chosen.timing.clk_q,
        area_um2=chosen.metrics.area_um2,
        spec=chosen.spec if met else None,
        geometry=geometry,
        spec_kwargs=kwargs,
        notes=plan.notes,
        report=plan.report(),
        read_interval_cycles=read_interval_cycles,
        read_interval_ps=chosen.timing.read_interval if ce_paced else None,
        normal_read_interval_ps=(
            chosen.timing.normal_read_interval if (ce_paced and sequential) else None
        ),
        carry_period=chosen.timing.carry_period if sequential else None,
        carry_spacing_cycles=carry_spacing_cycles,
    )


def nor_rom_max_words(
    bits: int,
    *,
    target_period_ps: float,
    max_words: int = NOR_ROM_MAX_WORDS,
    min_words: int = NOR_ROM_MIN_WORDS,
    **options: Any,
) -> int:
    """The deepest power-of-two bank, from `max_words` down, whose `plan_nor_rom`
    meets `target_period_ps`; 0 if not even `min_words` does.  `options` are
    `plan_nor_rom`'s."""
    words = 1 << (int(max_words).bit_length() - 1)
    while words >= min_words:
        if plan_nor_rom(words, bits, target_period_ps=target_period_ps, **options).met:
            return words
        words //= 2
    return 0


def nor_rom_collateral(
    name: str, root: Path | None = None, lanes: int = 1
) -> ROMCollateral:
    """``ROMCollateral`` of a built bank (paths may not exist yet)."""
    d = bank_dir(name, root or ASAP7_NOR_ROM_ROOT, lanes)
    meta = d / "bank.json"
    cells = tuple(json.loads(meta.read_text())["cells"]) if meta.exists() else ()
    return ROMCollateral(
        lef=d / "macro.lef",
        libs={c: d / f"macro_{s}.lib" for c, s in CORNERS.items()},
        gds=d / "macro.gds",
        build_command="uv run python scripts/asap7_nor_rom_bank.py",
        cells=cells,
        rtl=(d / "wrapper.v", d / "blackbox.v"),
    )


def _interface_supports_param(name: str) -> bool:
    try:
        return name in inspect.signature(ROMMacroInterface).parameters
    except (TypeError, ValueError):
        return False


def _interface_supports_chip_enable() -> bool:
    return _interface_supports_param("chip_enable")


def _interface_supports_output_reg() -> bool:
    return _interface_supports_param("output_reg")


def asap7_nor_rom_interface(
    rows_per_bank: int,
    root: Path | None = None,
    lanes: int = 1,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    flow_through: bool | None = None,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
    burst_words: int = 1,
    burst_capture: int | None = None,
    burst_issue_reg: bool = True,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
) -> ROMMacroInterface:
    """Interface for one NOR ROM bank of ``rows_per_bank`` words (one bank per lane
    of a ``lanes``-lane L-Unit, each with its own cells).

    Supports both ``read_mode="edge_flow_through"`` (``addr_hold_edge="rise"``,
    default) and ``read_mode="two_phase"`` (``addr_hold_edge="fall"``), plus
    optional ``output_reg=True`` when supported by the installed ``chipforge``.

    ``burst_words > 1`` puts a paced bank (``ce_paced``) behind core's burst
    adapter: each macro row holds that many words, fetched with ``CE`` on a
    group change and captured ``burst_capture`` edges later, a register ahead
    of the macro if ``burst_issue_reg``.  It needs the flow-through read, chip
    enable and an installed ``chipforge`` whose interface takes them.
    """
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        skew_sense=skew_sense,
        output_reg=output_reg,
        sequential=sequential,
    )
    _validate_nor_rom_periph_vt(periph_vt)
    _validate_bitcell_vt(bitcell_vt, sequential)
    resolved_mode = _resolve_read_mode(read_mode, flow_through)
    addr_hold_edge = "rise" if resolved_mode == "edge_flow_through" else "fall"
    if sequential:
        if resolved_mode != "edge_flow_through":
            raise ValueError(
                "sequential NOR ROM requires read_mode='edge_flow_through'"
            )
        chip_enable = True
    if (
        isinstance(burst_words, bool)
        or not isinstance(burst_words, int)
        or burst_words < 1
        or burst_words & (burst_words - 1)
    ):
        raise ValueError(
            f"burst_words must be a power of two >= 1, got {burst_words!r}"
        )
    if burst_words > 1:
        if resolved_mode != "edge_flow_through" or not chip_enable:
            raise ValueError(
                "a burst (burst_words > 1) reads a paced bank: it needs "
                "read_mode='edge_flow_through' and chip_enable=True"
            )
        if burst_capture is not None and (
            isinstance(burst_capture, bool)
            or not isinstance(burst_capture, int)
            or not 1 <= burst_capture <= burst_words
        ):
            raise ValueError(
                f"burst_capture must be 1..burst_words ({burst_words}), "
                f"got {burst_capture!r}"
            )
    kwargs: dict[str, Any] = {
        "read": resolved_mode,
        "addr_hold_edge": addr_hold_edge,
        "reset": True,
        "in_macro_mux": True,
        "rows_per_bank": rows_per_bank,
        "collateral": functools.partial(nor_rom_collateral, root=root, lanes=lanes),
        "lane_cells": lanes > 1,
    }
    if _interface_supports_chip_enable():
        kwargs["chip_enable"] = chip_enable
    elif chip_enable:
        raise ValueError(
            "installed chipforge ROMMacroInterface does not support chip_enable=True"
        )
    if _interface_supports_output_reg():
        kwargs["output_reg"] = output_reg
    elif output_reg:
        raise ValueError(
            "installed chipforge ROMMacroInterface does not support output_reg=True"
        )
    burst = {
        "burst_words": burst_words,
        "burst_capture": burst_capture,
        "burst_issue_reg": burst_issue_reg,
    }
    if all(_interface_supports_param(name) for name in burst):
        kwargs |= burst
    elif burst_words > 1:
        raise ValueError(
            "installed chipforge ROMMacroInterface does not support burst_words > 1"
        )
    if _interface_supports_param("sequential"):
        kwargs["sequential"] = sequential
    elif sequential:
        raise ValueError(
            "installed chipforge ROMMacroInterface does not support sequential=True"
        )
    return ROMMacroInterface(**kwargs)


def bank_liberty(text: str, image_cell: str, cells: tuple[str, ...]) -> str:
    """The compiler's Liberty of `image_cell`, with one identical cell per name."""
    match = re.search(
        rf"^  cell\({re.escape(image_cell)}\) \{{\n.*?^  \}}\n",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError(f"no cell {image_cell} in this Liberty")
    copies = "".join(
        match[0].replace(f"cell({image_cell})", f"cell({cell})", 1) for cell in cells
    )
    head = text[: match.start()].replace(
        f"library({image_cell}_", f"library({cells[0]}_"
    )
    return head + copies + text[match.end() :]


def register_asap7_nor_rom_backend(
    rows_per_bank: int = 256,
    root: Path | None = None,
    lanes: int = 1,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    read_mode: Literal["edge_flow_through", "two_phase"] | None = None,
    flow_through: bool | None = None,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = NOR_ROM_DEFAULT_PERIPH_VT,
    bitcell_vt: Literal["rvt", "sram"] = "rvt",
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
    burst_words: int = 1,
    burst_capture: int | None = None,
    burst_issue_reg: bool = True,
    sequential: bool = NOR_ROM_DEFAULT_SEQUENTIAL,
) -> ROMMacroInterface:
    """Register (or re-register) ``rom_macro_backend="asap7_nor_rom"``.

    The default is one 256-word bank; a flow that builds another passes its own.
    """
    interface = asap7_nor_rom_interface(
        rows_per_bank,
        root,
        lanes,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        read_mode=read_mode,
        flow_through=flow_through,
        periph_vt=periph_vt,
        bitcell_vt=bitcell_vt,
        skew_sense=skew_sense,
        output_reg=output_reg,
        burst_words=burst_words,
        burst_capture=burst_capture,
        burst_issue_reg=burst_issue_reg,
        sequential=sequential,
    )
    register_rom_macro_interface(ASAP7_NOR_ROM_BACKEND, interface)
    return interface
