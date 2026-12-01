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

The pins match the B-ROM's, but the read is the edge flow-through read of
docs/rom_macro_contract.md (``asap7-rom --flow-through``): CLK rising latches A and
starts a read that times itself from a replica, Q takes the word before the next
rise and holds it until the read after, and the bitlines precharge in between,
whatever CLK does. Its limit is the period, not either phase: at typical, bare,
1024x148 reads at 1078 ps, against 1496 ps for the two-phase read at 50% duty.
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
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
#: Default bitcell fin count, array strap interval, and bank count (kept untagged in macro names).
NOR_ROM_DEFAULT_FINS = 2
NOR_ROM_DEFAULT_STRAP_EVERY = 16
NOR_ROM_DEFAULT_BANKS = 1
NOR_ROM_DEFAULT_CHIP_ENABLE = False
NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE = False
NOR_ROM_DEFAULT_M5_MESH = False
#: The depths the compiler builds a clocked macro at (up to 16384 words at mux=8).
NOR_ROM_MIN_WORDS = 16
NOR_ROM_MAX_WORDS = 16384
#: Widest macro a word is split into (M5/M6 pin escape supports up to 280 bits).
NOR_ROM_MAX_SLICE_BITS = 280


def _validate_nor_rom_bools(
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
) -> None:
    if not isinstance(chip_enable, bool):
        raise TypeError(f"NOR ROM chip_enable must be a bool, got {chip_enable!r}")
    if not isinstance(selective_precharge, bool):
        raise TypeError(
            f"NOR ROM selective_precharge must be a bool, got {selective_precharge!r}"
        )
    if not isinstance(m5_mesh, bool):
        raise TypeError(f"NOR ROM m5_mesh must be a bool, got {m5_mesh!r}")


def _validate_nor_rom_options(
    column_mux: int,
    fins: int,
    strap_every: int,
    banks: int = NOR_ROM_DEFAULT_BANKS,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
) -> None:
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
    )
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
) -> str:
    """The name of the L-Unit macro hardened on a NOR ROM bank.

    Default ``column_mux=1, fins=2, strap_every=16, banks=1`` keeps the legacy
    untagged name; non-default high-density options (e.g. ``column_mux=2|4|8,
    fins=1, strap_every=64, banks=2, selective_precharge=True, chip_enable=True,
    m5_mesh=True``) append deterministic suffixes before any ``_x{lanes}``.
    """
    _validate_nor_rom_options(
        column_mux,
        fins,
        strap_every,
        banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
    )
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
) -> RomDecoderSpec:
    """Build the flow-through, edge-pinned `RomDecoderSpec` for one bank slice."""
    _validate_nor_rom_options(
        column_mux,
        fins,
        strap_every,
        banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
    )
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
        flow_through=True,
        edge_pins=True,
        mux=column_mux,
        banks=banks,
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
    )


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


def _interface_supports_chip_enable() -> bool:
    try:
        return "chip_enable" in inspect.signature(ROMMacroInterface).parameters
    except (TypeError, ValueError):
        return False


def asap7_nor_rom_interface(
    rows_per_bank: int,
    root: Path | None = None,
    lanes: int = 1,
    *,
    chip_enable: bool = NOR_ROM_DEFAULT_CHIP_ENABLE,
    selective_precharge: bool = NOR_ROM_DEFAULT_SELECTIVE_PRECHARGE,
    m5_mesh: bool = NOR_ROM_DEFAULT_M5_MESH,
) -> ROMMacroInterface:
    """Interface for one NOR ROM bank of ``rows_per_bank`` words (one bank per lane
    of a ``lanes``-lane L-Unit, each with its own cells)."""
    _validate_nor_rom_bools(
        chip_enable=chip_enable,
        selective_precharge=selective_precharge,
        m5_mesh=m5_mesh,
    )
    kwargs: dict[str, Any] = {
        # CLK rising latches A and starts the read.
        "read": "edge_flow_through",
        "addr_hold_edge": "rise",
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
    )
    register_rom_macro_interface(ASAP7_NOR_ROM_BACKEND, interface)
    return interface
