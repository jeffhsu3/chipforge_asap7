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

RESETN must be released before the first read. The compiler's decoder needs a
power-of-two word count, so depth comes from `nor_rom_depth`, not the 1-1.5-2
catalog.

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
#: Supported peripheral transistor threshold flavors (bitcell array stays RVT).
NOR_ROM_PERIPH_VTS = ("rvt", "lvt", "slvt")
#: Default bitcell fin count, array strap interval, and bank count (kept untagged in macro names).
NOR_ROM_DEFAULT_FINS = 2
NOR_ROM_DEFAULT_STRAP_EVERY = 16
NOR_ROM_DEFAULT_BANKS = 1
NOR_ROM_DEFAULT_CHIP_ENABLE = False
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


def _validate_nor_rom_bools(
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
) -> None:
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
) -> None:
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        skew_sense=skew_sense,
        output_reg=output_reg,
    )
    _validate_nor_rom_periph_vt(periph_vt)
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


def nor_rom_depth(depth: int, column_mux: int = 1) -> int:
    """Words in the NOR ROM bank holding ``depth`` words: the next power of two."""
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
) -> str:
    """The name of the L-Unit macro hardened on a NOR ROM bank.

    Default ``column_mux=1, fins=2, strap_every=16, banks=1,
    read_mode="edge_flow_through"`` keeps the legacy untagged name; non-default
    high-density and clk-to-Q options (e.g. ``column_mux=2|4|8, fins=1,
    strap_every=64, banks=2, selective_precharge=True, chip_enable=True,
    m5_mesh=True, read_mode="two_phase", periph_vt="lvt"|"slvt",
    skew_sense=True, output_reg=True``) append deterministic suffixes before
    any ``_x{lanes}``.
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
        skew_sense=skew_sense,
        output_reg=output_reg,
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
    if chip_enable:
        name += "_ce"
    if m5_mesh:
        name += "_mesh"
    if resolved_mode == "two_phase":
        name += "_2p"
    if periph_vt is not None and periph_vt != "rvt":
        name += f"_p{periph_vt}"
    if skew_sense:
        name += "_sk"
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
) -> RomDecoderSpec:
    """Build the edge-pinned `RomDecoderSpec` for one bank slice.

    Defaults to ``read_mode="edge_flow_through"`` (``flow_through=True``).
    With ``read_mode="two_phase"`` (or ``flow_through=False``), sets
    ``flow_through=False, register=True, keeper=True`` for hold immunity.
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
        skew_sense=skew_sense,
    )
    resolved_mode = _resolve_read_mode(read_mode, flow_through)
    is_flow_through = resolved_mode == "edge_flow_through"
    if words > NOR_ROM_MAX_WORDS:
        raise ValueError(
            f"{words} words exceed NOR_ROM_MAX_WORDS ({NOR_ROM_MAX_WORDS})"
        )
    if bits > NOR_ROM_MAX_SLICE_BITS:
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
            bitcell=RomBitcellSpec(fins=fins),
        ),
        interleave=interleave,
        flow_through=is_flow_through,
        register=not is_flow_through,
        keeper=not is_flow_through,
        edge_pins=True,
        mux=column_mux,
        banks=banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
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
    the same macro.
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


def _plan_geometry(spec: RomDecoderSpec) -> tuple[dict[str, Any], dict[str, Any]]:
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
    if vt != "rvt":
        geometry["periph-vt"] = vt
    if spec.skew_sense:
        geometry["skew-sense"] = True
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
        "periph_vt": None if vt == "rvt" else vt,
        "skew_sense": spec.skew_sense,
    }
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    jobs: int = 1,
) -> NorRomPlan:
    """The smallest `words` x `bits` bank whose Liberty meets `target_period_ps`
    at `corner` (`chipforge_asap7.devices.rom_search.plan_rom_target`).

    Column mux and banks are chosen; ``periph_vt``/``skew_sense`` are where the
    periphery starts and may only be raised; selective precharge is dropped
    only if nothing meets the target with it.  Everything else, including the
    read contract and pins, is as given.  Does not raise for a missed target:
    ``met`` is False and the numbers are the fastest shape's.  Cached per
    process.
    """
    from ..devices.rom_search import RomTargetError, plan_rom_target

    # Any legal shape will do as the start; the fewest wordlines is cheapest to
    # build at depth.
    base = nor_rom_spec(
        words,
        bits,
        column_mux=max(1, min(8, words // 2048, words // NOR_ROM_MIN_WORDS)),
        fins=fins,
        strap_every=strap_every,
        interleave=interleave,
        chip_enable=chip_enable,
        selective_precharge=False,
        m5_mesh=m5_mesh,
        read_mode=read_mode,
        periph_vt=periph_vt,
        skew_sense=skew_sense,
    )
    try:
        plan = plan_rom_target(
            base,
            float(target_period_ps),
            corner=corner,
            max_clk_q_ps=max_clk_q_ps,
            selective_precharge=selective_precharge,
            jobs=jobs,
        )
        chosen, met = plan.best, True
    except RomTargetError as exc:
        plan, chosen, met = exc.plan, exc.plan.fastest, False
    if chosen is None or chosen.timing is None:
        reasons = "; ".join(dict.fromkeys(r.reason for r in plan.rejected))
        raise ValueError(f"no legal {words}x{bits} NOR ROM shape: {reasons}")
    geometry, kwargs = _plan_geometry(chosen.spec)
    return NorRomPlan(
        words=words,
        bits=bits,
        target_period_ps=float(target_period_ps),
        corner=plan.corner,
        met=met,
        required_period_ps=chosen.timing.required_period,
        clk_q_ps=chosen.timing.clk_q,
        area_um2=chosen.metrics.area_um2,
        spec=chosen.spec if met else None,
        geometry=geometry,
        spec_kwargs=kwargs,
        notes=plan.notes,
        report=plan.report(),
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
) -> ROMMacroInterface:
    """Interface for one NOR ROM bank of ``rows_per_bank`` words (one bank per lane
    of a ``lanes``-lane L-Unit, each with its own cells).

    Supports both ``read_mode="edge_flow_through"`` (``addr_hold_edge="rise"``,
    default) and ``read_mode="two_phase"`` (``addr_hold_edge="fall"``), plus
    optional ``output_reg=True`` when supported by the installed ``chipforge``.
    """
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        skew_sense=skew_sense,
        output_reg=output_reg,
    )
    _validate_nor_rom_periph_vt(periph_vt)
    resolved_mode = _resolve_read_mode(read_mode, flow_through)
    addr_hold_edge = "rise" if resolved_mode == "edge_flow_through" else "fall"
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
    skew_sense: bool = NOR_ROM_DEFAULT_SKEW_SENSE,
    output_reg: bool = NOR_ROM_DEFAULT_OUTPUT_REG,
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
        skew_sense=skew_sense,
        output_reg=output_reg,
    )
    register_rom_macro_interface(ASAP7_NOR_ROM_BACKEND, interface)
    return interface
