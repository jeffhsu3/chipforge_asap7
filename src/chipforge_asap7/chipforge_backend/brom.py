"""ASAP7 B-ROM (``chipforge_asap7.brom``) as the weight ROM of one L-Unit.

``rom_macro_backend="asap7_brom"``: registered when ``chipforge_asap7`` is
imported with chipforge installed, as chipforge_gt2n registers ``gt2n_brom``.
Core's ``chipforge.memory.asap7_brom`` re-exports this module. The built banks
stay in core's ``macros/asap7_brom`` (`rom_macros_dir`).

Programming only moves V2/V3 cuts, so every image of one B-ROM shape has the same
footprint, pins and other layers. As with the NOR ``ROM_FULL``, one L-Unit macro
serves every unit: it is hardened against a bank of stable-named abstracts
(``brom_selftimed_{depth}x{bits}_m{ways}_..._s{i}``, built by
``workflows/lunit_rom_macro.smk --config rom=brom``), and each unit's programmed
macros replace those cells after P&R (``scripts/program_brom_gds_swap.py``). Their
cells are named by their contents, so programmed units merge into one chip GDS.

A multi-lane L-Unit (``lanes`` > 1: the dense / paired companion lanes) gets
one bank per lane, all of one shape. Each lane instantiates its own wrapper
(``ROM_FULL_*`` for lane 0, ``ROM_FULL_*_L{k}`` for lane k) over its own
abstract masters (``..._s{i}``, ``..._l{k}_s{i}``), so the swap programs each
lane with its own words. The lanes' collateral is one bank directory
(``rom_full_*_x{lanes}``).

The bank's depth is a catalog depth (``brom_depth``: 4-word blocks in the
1-1.5-2 series, 16 words up), so models with different word counts share one
bank shape and one hardened L-Unit; the images zero-pad their words to it.

A word wider than `BROM_MAX_SLICE_BITS` is split across several macros of equal
width (`word_slices`); up to 280-bit words (including single-slice W8A16) fit
in one macro. All slices share A, CLK and RESETN, and each times its own read.

Interface: ``--self-timed --registered-output`` (default ``read_mode="two_phase"``:
CLK high precharges, CLK falling latches A, Q updates on the next rising edge,
``addr_hold_edge="fall"``) or ``--self-timed --read-mode edge_flow_through``
(CLK rising latches A and starts a self-ending read whose Q holds directly in
the sample latches, ``addr_hold_edge="rise"``). Both clocked modes support
optional active-high ``CE`` (``chip_enable=True``), way-gated
``selective_precharge=True``, over-array ``m5_mesh=True``, mixed-Vt
``periph_vt``, FasterCap ``auto_size=True``, and a post-mux wrapper/interface
``output_reg=True``. RESETN must be released with CLK high before the first
read, hence ``reset=True``.

``ROM_FULL_*`` stays the name the L-Unit instantiates; it is a soft wrapper
(``wrapper.v``) around the abstract B-ROM cell, which is the hard macro.
Torch-free, like ``rom_interface``.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from chipforge.memory.rom_depth_catalog import catalog_depth
from chipforge.memory.rom_interface import (
    ROMCollateral,
    ROMMacroInterface,
    register_rom_macro_interface,
)

from .paths import rom_macros_dir

if TYPE_CHECKING:
    from ..brom.compiler import BromSpec
    from ..brom.replica import ReplicaSpec

ASAP7_BROM_BACKEND = "asap7_brom"
ASAP7_BROM_ROOT = rom_macros_dir() / "asap7_brom"
#: Supported in-macro bitline column mux ratios.
BROM_WAYS = (1, 2, 4, 8)
#: Supported selector array bank counts sharing one central periphery.
BROM_BANKS = (1, 2)
#: Supported clocked read contracts for ASAP7 B-ROM macros.
BROM_READ_MODES = ("two_phase", "edge_flow_through")
#: Supported peripheral transistor threshold flavors (selector array stays at vt).
BROM_PERIPH_VTS = ("rvt", "lvt", "slvt")
#: Default selector fin count, SAMPLE receiver share, banks, and feature flags (untagged in names).
BROM_DEFAULT_FINS = 2
BROM_DEFAULT_REPLICA_SHARE = 1
BROM_DEFAULT_BANKS = 1
BROM_DEFAULT_PRUNED = False
BROM_DEFAULT_READ_MODE: Literal["two_phase", "edge_flow_through"] = "two_phase"
BROM_DEFAULT_CHIP_ENABLE = False
BROM_DEFAULT_SELECTIVE_PRECHARGE = False
BROM_DEFAULT_M5_MESH = False
BROM_DEFAULT_AUTO_SIZE = False
BROM_DEFAULT_PERIPH_VT: Literal["rvt", "lvt", "slvt"] | None = None
BROM_DEFAULT_OUTPUT_REG = False
BROM_DEFAULT_KEEPER_FINS = 0
#: Shallowest catalog bank, in 4-word blocks (16 words at column_mux 1).
BROM_CATALOG_MIN_BLOCKS = 4
#: Maximum logical words per B-ROM macro (up to 16384 words at column_mux=8, banks=2).
BROM_MAX_WORDS = 16384
#: Widest macro a word is split into (supports single-slice 280-bit W8A16 words).
BROM_MAX_SLICE_BITS = 280

# Liberty corner -> file suffix (matches the NOR ROM_FULL corners).
CORNERS = {"fast": "ff", "typical": "tt", "slow": "ss"}


def _resolve_read_mode(
    read_mode: Literal["two_phase", "edge_flow_through"] | None = None,
) -> Literal["two_phase", "edge_flow_through"]:
    """Resolve ``read_mode`` into a validated B-ROM read contract."""
    if read_mode is None:
        return BROM_DEFAULT_READ_MODE
    if not isinstance(read_mode, str) or read_mode not in BROM_READ_MODES:
        raise ValueError(
            f"B-ROM read_mode must be one of {BROM_READ_MODES}, got {read_mode!r}"
        )
    return read_mode  # type: ignore[return-value]


def _resolve_column_mux(
    column_mux: int | None, ways: int | None, default: int = 1
) -> int:
    """Resolve ``column_mux`` and its ``ways`` alias without silent conflicts."""
    if column_mux is not None and ways is not None:
        if isinstance(column_mux, bool) or isinstance(ways, bool) or column_mux != ways:
            raise ValueError(
                f"conflicting B-ROM column_mux={column_mux!r} and ways={ways!r}"
            )
        return ways
    if ways is not None:
        return ways
    if column_mux is not None:
        return column_mux
    return default


def _validate_brom_periph_vt(periph_vt: str | None) -> None:
    if periph_vt is not None and (
        not isinstance(periph_vt, str) or periph_vt not in BROM_PERIPH_VTS
    ):
        raise ValueError(
            f"B-ROM periph_vt must be one of {BROM_PERIPH_VTS} or None, "
            f"got {periph_vt!r}"
        )


def _validate_brom_p2_bools(
    *,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
) -> None:
    for name, val in (
        ("chip_enable", chip_enable),
        ("selective_precharge", selective_precharge),
        ("m5_mesh", m5_mesh),
        ("auto_size", auto_size),
        ("output_reg", output_reg),
    ):
        if not isinstance(val, bool):
            raise TypeError(f"B-ROM {name} must be a bool, got {val!r}")


def _validate_brom_options(
    column_mux: int,
    fins: int = BROM_DEFAULT_FINS,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
    *,
    read_mode: Literal["two_phase", "edge_flow_through"] | None = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
    keeper_stack: int = 2,
) -> None:
    _validate_brom_p2_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        auto_size=auto_size,
        output_reg=output_reg,
    )
    _validate_brom_periph_vt(periph_vt)
    resolved_mode = _resolve_read_mode(read_mode)
    if isinstance(column_mux, bool) or column_mux not in BROM_WAYS:
        raise ValueError(
            f"B-ROM column mux must be one of {BROM_WAYS}, got {column_mux!r}"
        )
    if selective_precharge and column_mux < 2:
        raise ValueError(
            f"B-ROM selective_precharge requires column_mux > 1, got {column_mux!r}"
        )
    if isinstance(banks, bool) or not isinstance(banks, int) or banks not in BROM_BANKS:
        raise ValueError(f"B-ROM banks must be one of {BROM_BANKS}, got {banks!r}")
    if isinstance(fins, bool) or not isinstance(fins, int) or fins not in (1, 2, 3):
        raise ValueError(f"B-ROM selector fins must be 1, 2, or 3, got {fins!r}")
    if (
        isinstance(keeper_fins, bool)
        or not isinstance(keeper_fins, int)
        or keeper_fins not in (0, 1, 2, 3)
    ):
        raise ValueError(
            f"B-ROM keeper_fins must be 0, 1, 2, or 3, got {keeper_fins!r}"
        )
    if (
        isinstance(keeper_stack, bool)
        or not isinstance(keeper_stack, int)
        or keeper_stack not in (1, 2, 3, 4)
    ):
        raise ValueError(
            f"B-ROM keeper_stack must be between 1 and 4, got {keeper_stack!r}"
        )
    if (
        isinstance(replica_share, bool)
        or not isinstance(replica_share, int)
        or replica_share < 1
    ):
        raise ValueError(
            f"B-ROM replica_share must be a positive integer, got {replica_share!r}"
        )
    if not isinstance(pruned, bool):
        raise TypeError(f"B-ROM pruned must be a bool, got {pruned!r}")
    if pruned and column_mux not in (1, 4):
        raise ValueError(
            f"pruned B-ROM currently supports column mux 1 or 4, got {column_mux!r}"
        )
    if pruned and banks != 1:
        raise ValueError(
            f"pruned B-ROM currently supports banks 1, got {banks!r}"
        )
    if pruned and (
        resolved_mode != "two_phase"
        or chip_enable
        or selective_precharge
        or m5_mesh
        or periph_vt is not None
        or auto_size
    ):
        raise ValueError(
            "pruned B-ROM cannot combine with edge_flow_through, chip_enable, "
            "selective_precharge, m5_mesh, periph_vt, or auto_size"
        )


def brom_depth(depth: int, column_mux: int = 1, exact: bool = False) -> int:
    """Words in the B-ROM bank holding ``depth`` words.

    The catalog depth (``chipforge.memory.rom_depth_catalog``): 4-word blocks
    in the 1-1.5-2 series from ``BROM_CATALOG_MIN_BLOCKS`` up, so models of
    different sizes share one bank shape and one hardened L-Unit (116 words
    take the 128-word bank). ``exact`` rounds up to whole blocks only, the
    pre-catalog depth of a bank compiled for exactly these words.
    """
    _validate_brom_options(column_mux)
    if isinstance(depth, bool) or int(depth) < 1:
        raise ValueError(f"B-ROM depth must be a positive integer, got {depth!r}")
    depth_int = int(depth)
    if depth_int > BROM_MAX_WORDS:
        raise ValueError(
            f"{depth} words do not fit one B-ROM macro of at most "
            f"{BROM_MAX_WORDS} words"
        )
    block = 4 * column_mux
    if exact:
        words = max(block, -(-depth_int // block) * block)
    else:
        words = catalog_depth(depth_int, block, BROM_CATALOG_MIN_BLOCKS)
    if words > BROM_MAX_WORDS:
        raise ValueError(
            f"{depth} words round to {words}, exceeding BROM_MAX_WORDS "
            f"({BROM_MAX_WORDS})"
        )
    return words


def word_slices(word_bits: int, max_bits: int = BROM_MAX_SLICE_BITS) -> tuple[int, int]:
    """(count, width) of the equal macros holding a ``word_bits``-bit word."""
    if word_bits < 1 or max_bits < 1:
        raise ValueError(f"cannot slice {word_bits} bits into {max_bits}-bit macros")
    count = -(-word_bits // max_bits)
    return count, -(-word_bits // count)


def slice_cells(cell: str, count: int, lane: int = 0) -> tuple[str, ...]:
    """Each slice's stable master name; the swap tells slices (and lanes)
    apart by it. Lane 0 keeps the single-lane names."""
    tag = f"_l{lane}" if lane else ""
    return tuple(f"{cell}{tag}_s{i}" for i in range(count))


def lane_rom_full(name: str, lane: int) -> str:
    """The ``ROM_FULL_*`` wrapper lane ``lane`` instantiates (``lane_interface``)."""
    return f"{name}_L{lane}" if lane else name


def brom_lunit_name(
    depth: int,
    input_size: int,
    weight_width: int = 4,
    column_mux: int | None = None,
    lanes: int = 1,
    fins: int = BROM_DEFAULT_FINS,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
    *,
    ways: int | None = None,
    read_mode: Literal["two_phase", "edge_flow_through"] | None = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
) -> str:
    """The B-ROM L-Unit macro's name (``lunit_rom_macro.smk --config rom=brom``).

    Default ``fins=2, replica_share=1, banks=1, pruned=False,
    read_mode="two_phase"`` keeps the legacy untagged name; non-default options
    append deterministic suffixes (``_b{banks}``, ``_f{fins}``,
    ``_rs{replica_share}``, ``_k{keeper_fins}``, ``_sp``, ``_ce``, ``_mesh``,
    ``_ft``, ``_p{periph_vt}``, ``_sz``, ``_oreg``, ``_pruned``) before any
    ``_x{lanes}``.
    """
    resolved_ways = _resolve_column_mux(column_mux, ways, default=1)
    _validate_brom_options(
        resolved_ways,
        fins,
        replica_share,
        pruned,
        banks,
        read_mode=read_mode,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        auto_size=auto_size,
        periph_vt=periph_vt,
        output_reg=output_reg,
        keeper_fins=keeper_fins,
    )
    resolved_mode = _resolve_read_mode(read_mode)
    name = f"LUnitBROM_asap7_Macro_d{depth}_in{input_size}"
    if weight_width != 4:
        name += f"_w{weight_width}"
    if resolved_ways > 1:
        name += f"_mux{resolved_ways}"
    if banks != BROM_DEFAULT_BANKS:
        name += f"_b{banks}"
    if fins != BROM_DEFAULT_FINS:
        name += f"_f{fins}"
    if replica_share != BROM_DEFAULT_REPLICA_SHARE:
        name += f"_rs{replica_share}"
    if keeper_fins != BROM_DEFAULT_KEEPER_FINS:
        name += f"_k{keeper_fins}"
    if selective_precharge:
        name += "_sp"
    if chip_enable:
        name += "_ce"
    if m5_mesh:
        name += "_mesh"
    if resolved_mode == "edge_flow_through":
        name += "_ft"
    if periph_vt is not None and periph_vt != "rvt":
        name += f"_p{periph_vt}"
    if auto_size:
        name += "_sz"
    if output_reg:
        name += "_oreg"
    if pruned:
        name += "_pruned"
    return name + (f"_x{lanes}" if lanes > 1 else "")


def brom_spec(
    words: int,
    bits: int,
    *,
    column_mux: int | None = None,
    ways: int | None = None,
    fins: int = BROM_DEFAULT_FINS,
    vt: str = "rvt",
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
    keeper_stack: int = 2,
    registered_output: bool | None = None,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
    read_mode: Literal["two_phase", "edge_flow_through"] | None = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    m5_mesh_pitch_um: float = 10.0,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
) -> BromSpec:
    """Build a validated `BromSpec` for one ChipForge B-ROM bank slice.

    Defaults to ``read_mode="two_phase"`` with ``registered_output=True`` for
    the standard self-timed shared-abstract flow, and ``registered_output=False``
    when ``pruned=True`` or ``read_mode="edge_flow_through"``.
    """
    resolved_ways = _resolve_column_mux(column_mux, ways, default=1)
    _validate_brom_options(
        resolved_ways,
        fins,
        replica_share,
        pruned,
        banks,
        read_mode=read_mode,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        auto_size=auto_size,
        periph_vt=periph_vt,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
    )
    resolved_mode = _resolve_read_mode(read_mode)
    if isinstance(words, bool) or not isinstance(words, int) or words < 1:
        raise ValueError(f"B-ROM words must be a positive integer, got {words!r}")
    if words > BROM_MAX_WORDS:
        raise ValueError(f"{words} words exceed BROM_MAX_WORDS ({BROM_MAX_WORDS})")
    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 1:
        raise ValueError(f"B-ROM bits must be a positive integer, got {bits!r}")
    if bits > BROM_MAX_SLICE_BITS:
        raise ValueError(
            f"{bits} bits exceed BROM_MAX_SLICE_BITS ({BROM_MAX_SLICE_BITS})"
        )
    if registered_output is None:
        reg = not (pruned or resolved_mode == "edge_flow_through")
    else:
        if not isinstance(registered_output, bool):
            raise TypeError(
                f"B-ROM registered_output must be a bool, got {registered_output!r}"
            )
        if pruned and registered_output:
            raise ValueError("pruned B-ROM slices do not support registered_output=True")
        if resolved_mode == "edge_flow_through" and registered_output:
            raise ValueError(
                "edge_flow_through B-ROM slices hold Q in sample latches and do not "
                "support registered_output=True"
            )
        reg = registered_output
    from ..brom.compiler import BromSpec

    return BromSpec(
        depth=words,
        bits=bits,
        ways=resolved_ways,
        fins=fins,
        vt=vt,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
        registered_output=reg,
        banks=banks,
        periph_vt=periph_vt,
        chip_enable=chip_enable,
        read_mode=resolved_mode,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        m5_mesh_pitch_um=m5_mesh_pitch_um,
        auto_size=auto_size,
    )


def brom_replica_spec(
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    *,
    guard_pairs: int = 4,
    extra_blocks: int = 1,
) -> ReplicaSpec:
    """Build a validated `ReplicaSpec` for a self-timed B-ROM bank slice."""
    _validate_brom_options(1, BROM_DEFAULT_FINS, replica_share, False)
    from ..brom.replica import ReplicaSpec

    return ReplicaSpec(
        guard_pairs=guard_pairs,
        extra_blocks=extra_blocks,
        share=replica_share,
    )


def split_words(words: list[int], count: int, width: int) -> list[list[int]]:
    """Per slice, its bits of each word: slice 0 holds the low ``width`` bits."""
    mask = (1 << width) - 1
    return [[(w >> (i * width)) & mask for w in words] for i in range(count)]


def bank_dir(name: str, root: Path | None = None, lanes: int = 1) -> Path:
    """Directory holding one ``ROM_FULL_*`` wrapper's B-ROM bank collateral
    (for ``lanes`` > 1, every lane's wrapper; ``name`` may be any lane's)."""
    base = re.sub(r"_L\d+$", "", name).lower()
    return Path(root or ASAP7_BROM_ROOT) / (base + (f"_x{lanes}" if lanes > 1 else ""))


def brom_collateral(
    name: str, root: Path | None = None, lanes: int = 1
) -> ROMCollateral:
    """``ROMCollateral`` of a built bank (paths may not exist yet)."""
    d = bank_dir(name, root, lanes)
    meta = d / "bank.json"
    cells = tuple(json.loads(meta.read_text())["cells"]) if meta.exists() else ()
    return ROMCollateral(
        lef=d / "macro.lef",
        libs={c: d / f"macro_{s}.lib" for c, s in CORNERS.items()},
        gds=d / "macro.gds",
        build_command=(
            "uv run snakemake -s workflows/lunit_rom_macro.smk --config rom=brom"
        ),
        cells=cells,
        rtl=(d / "wrapper.v", d / "blackbox.v"),
    )


def lef_foreign(lef: Path, cell: str) -> tuple[int, int]:
    """``cell``'s FOREIGN point in nm: per the LEF spec, the LEF origin in the
    GDS cell's coordinates, so a placed macro's GDS origin is its LEF origin
    minus this (as KLayout's DEF reader assembles it)."""
    match = re.search(
        rf"^MACRO {re.escape(cell)}\s.*?^\s*FOREIGN \S+ (\S+) (\S+)",
        lef.read_text(),
        re.DOTALL | re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"no FOREIGN for {cell} in {lef}")
    return round(float(match[1]) * 1000), round(float(match[2]) * 1000)


def _interface_supports_param(name: str) -> bool:
    try:
        return name in inspect.signature(ROMMacroInterface).parameters
    except (TypeError, ValueError):
        return False


def _interface_supports_chip_enable() -> bool:
    return _interface_supports_param("chip_enable")


def _interface_supports_output_reg() -> bool:
    return _interface_supports_param("output_reg")


def asap7_brom_interface(
    rows_per_bank: int,
    root: Path | None = None,
    lanes: int = 1,
    *,
    read_mode: Literal["two_phase", "edge_flow_through"] = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    banks: int = BROM_DEFAULT_BANKS,
    ways: int | None = None,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
) -> ROMMacroInterface:
    """Interface for one B-ROM bank of ``rows_per_bank`` physical rows
    (one bank per lane of a ``lanes``-lane L-Unit, each with its own cells).

    Defaults to ``read_mode="two_phase"`` (``addr_hold_edge="fall"``). Supports
    ``read_mode="edge_flow_through"`` (``addr_hold_edge="rise"``), optional
    ``chip_enable=True``, and optional ``output_reg=True`` when supported by
    the installed ``chipforge``.
    """
    _validate_brom_p2_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        auto_size=auto_size,
        output_reg=output_reg,
    )
    _validate_brom_periph_vt(periph_vt)
    resolved_mode = _resolve_read_mode(read_mode)
    if ways is not None:
        if isinstance(ways, bool) or ways not in BROM_WAYS:
            raise ValueError(f"B-ROM ways must be one of {BROM_WAYS}, got {ways!r}")
        if selective_precharge and ways < 2:
            raise ValueError(
                f"B-ROM selective_precharge requires ways > 1, got {ways!r}"
            )
    if isinstance(banks, bool) or not isinstance(banks, int) or banks not in BROM_BANKS:
        raise ValueError(f"B-ROM banks must be one of {BROM_BANKS}, got {banks!r}")
    if (
        isinstance(replica_share, bool)
        or not isinstance(replica_share, int)
        or replica_share < 1
    ):
        raise ValueError(
            f"B-ROM replica_share must be a positive integer, got {replica_share!r}"
        )
    if (
        isinstance(keeper_fins, bool)
        or not isinstance(keeper_fins, int)
        or keeper_fins not in (0, 1, 2, 3)
    ):
        raise ValueError(
            f"B-ROM keeper_fins must be 0, 1, 2, or 3, got {keeper_fins!r}"
        )
    addr_hold_edge = "rise" if resolved_mode == "edge_flow_through" else "fall"
    kwargs: dict[str, Any] = {
        "read": resolved_mode,
        "addr_hold_edge": addr_hold_edge,
        "reset": True,
        "in_macro_mux": True,
        "rows_per_bank": rows_per_bank,
        "collateral": functools.partial(brom_collateral, root=root, lanes=lanes),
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


def brom_words(words: list[int], depth: int, word_bits: int) -> list[int]:
    """The bank's words in address order: ``words`` zero-padded to ``depth``."""
    words = [int(w) for w in words]
    if len(words) > depth:
        raise ValueError(f"{len(words)} words do not fit a {depth}-word bank")
    wide = [i for i, w in enumerate(words) if w < 0 or w >> word_bits]
    if wide:
        raise ValueError(f"word {wide[0]} is not a {word_bits}-bit unsigned value")
    return words + [0] * (depth - len(words))


def wrapper_verilog(
    name: str,
    cells: tuple[str, ...],
    addr_bits: int,
    data_bits: int,
    slice_bits: int,
    *,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
    read_mode: Literal["two_phase", "edge_flow_through"] = BROM_DEFAULT_READ_MODE,
) -> str:
    """``ROM_FULL_*`` port contract (clk/rst/[ce]/addr/read_data) -> B-ROM slices."""
    _validate_brom_p2_bools(chip_enable=chip_enable, output_reg=output_reg)
    resolved_mode = _resolve_read_mode(read_mode)
    ce_port = ".CE(ce), " if chip_enable else ""
    ce_in = "    input ce,\n" if chip_enable else ""
    banks = "".join(
        f"  {cell} bank{i} (.A(addr), .CLK(clk), .RESETN(resetn), {ce_port}"
        f".Q(q[{(i + 1) * slice_bits - 1}:{i * slice_bits}]));\n"
        for i, cell in enumerate(cells)
    )
    if output_reg:
        if chip_enable:
            if resolved_mode == "two_phase":
                ce_pipe = (
                    "  reg ce_eval;\n"
                    "  always @(negedge clk) ce_eval <= !rst && ce;\n"
                    "  reg ce_q;\n"
                    "  always @(posedge clk) ce_q <= !rst && ce_eval;\n"
                )
            else:
                ce_pipe = (
                    "  reg ce_q;\n"
                    "  always @(posedge clk) ce_q <= !rst && ce;\n"
                )
            out_logic = (
                f"  wire [{data_bits - 1}:0] read_comb = q[{data_bits - 1}:0];\n"
                f"{ce_pipe}"
                f"  reg [{data_bits - 1}:0] read_data_q;\n"
                f"  always @(posedge clk) if (rst) read_data_q <= {data_bits}'b0; "
                "else if (ce_q) read_data_q <= read_comb;\n"
                "  assign read_data = read_data_q;\n"
            )
        else:
            out_logic = (
                f"  wire [{data_bits - 1}:0] read_comb = q[{data_bits - 1}:0];\n"
                f"  reg [{data_bits - 1}:0] read_data_q;\n"
                f"  always @(posedge clk) if (rst) read_data_q <= {data_bits}'b0; "
                "else read_data_q <= read_comb;\n"
                "  assign read_data = read_data_q;\n"
            )
    else:
        out_logic = f"  assign read_data = q[{data_bits - 1}:0];\n"
    return (
        f"// ROM_FULL contract -> {len(cells)} ASAP7 B-ROM slices "
        "(chipforge.memory.asap7_brom)\n"
        f"module {name} (\n"
        "    input clk,\n"
        "    input rst,\n"
        f"{ce_in}"
        f"    input  [{addr_bits - 1}:0] addr,\n"
        f"    output [{data_bits - 1}:0] read_data\n"
        ");\n"
        "  wire resetn = ~rst;\n"
        f"  wire [{len(cells) * slice_bits - 1}:0] q;\n"
        f"{banks}"
        f"{out_logic}"
        "endmodule\n"
    )


def blackbox_verilog(
    cells: tuple[str, ...],
    addr_bits: int,
    data_bits: int,
    *,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
) -> str:
    """Yosys blackboxes of the B-ROM cells (VDD/VSS are physical-only pins)."""
    _validate_brom_p2_bools(chip_enable=chip_enable)
    ce_line = "    input CE,\n" if chip_enable else ""
    return "".join(
        "(* blackbox *)\n"
        f"module {cell} (\n"
        f"    input  [{addr_bits - 1}:0] A,\n"
        "    input CLK,\n"
        "    input RESETN,\n"
        f"{ce_line}"
        f"    output [{data_bits - 1}:0] Q\n"
        ");\nendmodule\n"
        for cell in cells
    )


def bank_liberty(text: str, image_cell: str, cells: tuple[str, ...]) -> str:
    """The compiler's Liberty of `image_cell`, with one identical cell per name."""
    if not cells:
        raise ValueError("bank_liberty requires at least one cell name")
    match = re.search(
        rf"^  cell\s*\({re.escape(image_cell)}\)\s*\{{\n.*?^  \}}\n",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise ValueError(f"no cell {image_cell} in this Liberty")
    copies = "".join(
        re.sub(
            rf"^  cell\s*\({re.escape(image_cell)}\)",
            f"  cell({cell})",
            match[0],
            count=1,
        )
        for cell in cells
    )
    head = re.sub(
        rf"/\*\s*{re.escape(image_cell)}:",
        f"/* {cells[0]}:",
        text[: match.start()],
        count=1,
    )
    head = re.sub(
        rf"library\s*\({re.escape(image_cell)}_",
        f"library({cells[0]}_",
        head,
        count=1,
    )
    return head + copies + text[match.end() :]


def liberty_text(
    cells: tuple[str, ...],
    addr_bits: int,
    data_bits: int,
    corner: str,
    area: float,
    *,
    spec: BromSpec | None = None,
    ways: int | None = None,
    column_mux: int | None = None,
    banks: int = BROM_DEFAULT_BANKS,
    fins: int = BROM_DEFAULT_FINS,
    vt: str = "rvt",
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
    keeper_stack: int = 2,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    read_mode: Literal["two_phase", "edge_flow_through"] = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    timing: Any | None = None,
) -> str:
    """OpenSTA-clean, contract-compliant Liberty for one corner of the B-ROM cells.

    Delegates to ``chipforge_asap7.brom.views.brom_macro_liberty`` and
    `bank_liberty` so every emitted library carries ASAP7 50/50% thresholds,
    ``min_pulse_width_{low,high}``, ``min_period``,
    ``setup_{falling,rising}``/``hold_{falling,rising}`` (on ``A`` and optional
    ``CE``), ``rise_transition``/``fall_transition``, ``internal_power()``, and
    ``cell_leakage_power``.
    """
    if not cells:
        raise ValueError("liberty_text requires at least one cell name")
    from ..brom.compiler import BromSpec
    from ..brom.views import brom_macro_liberty

    if spec is None:
        resolved_ways = _resolve_column_mux(column_mux, ways, default=1)
        _validate_brom_options(
            resolved_ways,
            fins,
            replica_share,
            False,
            banks,
            read_mode=read_mode,
            chip_enable=chip_enable,
            selective_precharge=selective_precharge,
            m5_mesh=m5_mesh,
            auto_size=auto_size,
            periph_vt=periph_vt,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
        )
        resolved_mode = _resolve_read_mode(read_mode)
        min_depth = 4 * resolved_ways * banks
        depth = max(min_depth, 1 << max(int(addr_bits), 1))
        spec = BromSpec(
            depth=depth,
            bits=data_bits,
            ways=resolved_ways,
            fins=fins,
            vt=vt,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
            registered_output=(resolved_mode == "two_phase"),
            banks=banks,
            periph_vt=periph_vt,
            chip_enable=chip_enable,
            read_mode=resolved_mode,
            selective_precharge=selective_precharge,
            m5_mesh=m5_mesh,
            auto_size=auto_size,
        )
    single = brom_macro_liberty(
        spec,
        corner,
        timing=timing,
        name=cells[0],
        area_um2=area,
        replica_share=replica_share,
        addr_bits=addr_bits,
    )
    if len(cells) == 1:
        return single
    return bank_liberty(single, cells[0], cells)


def register_asap7_brom_backend(
    rows_per_bank: int = 256,
    root: Path | None = None,
    lanes: int = 1,
    *,
    read_mode: Literal["two_phase", "edge_flow_through"] = BROM_DEFAULT_READ_MODE,
    chip_enable: bool = BROM_DEFAULT_CHIP_ENABLE,
    output_reg: bool = BROM_DEFAULT_OUTPUT_REG,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = BROM_DEFAULT_PERIPH_VT,
    selective_precharge: bool = BROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = BROM_DEFAULT_M5_MESH,
    auto_size: bool = BROM_DEFAULT_AUTO_SIZE,
    banks: int = BROM_DEFAULT_BANKS,
    ways: int | None = None,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    keeper_fins: int = BROM_DEFAULT_KEEPER_FINS,
) -> ROMMacroInterface:
    """Register (or re-register) ``rom_macro_backend="asap7_brom"``.

    The default is one 256-row bank, the 1024-word 4:1 shape; a flow that
    builds another passes its own, as ``register_gt2n_brom_backend`` takes its
    collateral options.
    """
    interface = asap7_brom_interface(
        rows_per_bank,
        root,
        lanes,
        read_mode=read_mode,
        chip_enable=chip_enable,
        output_reg=output_reg,
        periph_vt=periph_vt,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
        auto_size=auto_size,
        banks=banks,
        ways=ways,
        replica_share=replica_share,
        keeper_fins=keeper_fins,
    )
    register_rom_macro_interface(ASAP7_BROM_BACKEND, interface)
    return interface
