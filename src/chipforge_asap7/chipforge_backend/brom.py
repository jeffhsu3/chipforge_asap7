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

Interface: ``--self-timed --registered-output`` (``--clocked`` needs four
external completion acknowledgments). CLK high precharges, CLK falling latches
A, Q updates on the next rising edge: a one-cycle registered read, i.e.
``ROMMacroInterface(clocked=True, registered_output=True)``. The in-macro 4:1
mux takes the column bits, so ``addr`` is the logical word index. RESETN must
be released with CLK high before the first read, hence ``reset=True``.

``ROM_FULL_*`` stays the name the L-Unit instantiates; it is a soft wrapper
(``wrapper.v``) around the abstract B-ROM cell, which is the hard macro.
Torch-free, like ``rom_interface``.
"""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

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
#: Default selector fin count, SAMPLE receiver share, banks, and pruned flag (untagged in names).
BROM_DEFAULT_FINS = 2
BROM_DEFAULT_REPLICA_SHARE = 1
BROM_DEFAULT_BANKS = 1
BROM_DEFAULT_PRUNED = False
#: Shallowest catalog bank, in 4-word blocks (16 words at column_mux 1).
BROM_CATALOG_MIN_BLOCKS = 4
#: Maximum logical words per B-ROM macro (up to 16384 words at column_mux=8, banks=2).
BROM_MAX_WORDS = 16384
#: Widest macro a word is split into (supports single-slice 280-bit W8A16 words).
BROM_MAX_SLICE_BITS = 280

# Liberty corner -> file suffix (matches the NOR ROM_FULL corners).
CORNERS = {"fast": "ff", "typical": "tt", "slow": "ss"}

# NOT characterized: chipforge_asap7 has no B-ROM Liberty (timing_qualified is
# false). CLK->Q is the output register's TT/1 fF simulation (~57/63 ps,
# chipforge_asap7 docs/brom_timing_estimates.md) with margin; the address
# setup to the CLK fall is a guess. Corners scale by the NOR libs' ff/ss ratio.
_ESTIMATE_PS = {
    "typical": {"clk_q": 80.0, "slew": 25.0, "setup": 40.0, "hold": 10.0},
    "fast": {"clk_q": 60.0, "slew": 18.0, "setup": 30.0, "hold": 10.0},
    "slow": {"clk_q": 115.0, "slew": 35.0, "setup": 60.0, "hold": 20.0},
}


def _validate_brom_options(
    column_mux: int,
    fins: int = BROM_DEFAULT_FINS,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
) -> None:
    if isinstance(column_mux, bool) or column_mux not in BROM_WAYS:
        raise ValueError(
            f"B-ROM column mux must be one of {BROM_WAYS}, got {column_mux!r}"
        )
    if isinstance(banks, bool) or not isinstance(banks, int) or banks not in BROM_BANKS:
        raise ValueError(f"B-ROM banks must be one of {BROM_BANKS}, got {banks!r}")
    if isinstance(fins, bool) or not isinstance(fins, int) or fins not in (1, 2, 3):
        raise ValueError(f"B-ROM selector fins must be 1, 2, or 3, got {fins!r}")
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
    column_mux: int = 1,
    lanes: int = 1,
    fins: int = BROM_DEFAULT_FINS,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
) -> str:
    """The B-ROM L-Unit macro's name (``lunit_rom_macro.smk --config rom=brom``).

    Default ``fins=2, replica_share=1, banks=1, pruned=False`` keeps the legacy
    untagged name; non-default options append deterministic suffixes
    (``_b{banks}``, ``_f{fins}``, ``_rs{replica_share}``, ``_pruned``) before
    any ``_x{lanes}``.
    """
    _validate_brom_options(column_mux, fins, replica_share, pruned, banks)
    name = f"LUnitBROM_asap7_Macro_d{depth}_in{input_size}"
    if weight_width != 4:
        name += f"_w{weight_width}"
    if column_mux > 1:
        name += f"_mux{column_mux}"
    if banks != BROM_DEFAULT_BANKS:
        name += f"_b{banks}"
    if fins != BROM_DEFAULT_FINS:
        name += f"_f{fins}"
    if replica_share != BROM_DEFAULT_REPLICA_SHARE:
        name += f"_rs{replica_share}"
    if pruned:
        name += "_pruned"
    return name + (f"_x{lanes}" if lanes > 1 else "")


def brom_spec(
    words: int,
    bits: int,
    *,
    column_mux: int = 1,
    fins: int = BROM_DEFAULT_FINS,
    vt: str = "rvt",
    keeper_fins: int = 0,
    keeper_stack: int = 2,
    registered_output: bool | None = None,
    replica_share: int = BROM_DEFAULT_REPLICA_SHARE,
    pruned: bool = BROM_DEFAULT_PRUNED,
    banks: int = BROM_DEFAULT_BANKS,
) -> BromSpec:
    """Build a validated `BromSpec` for one ChipForge B-ROM bank slice.

    Defaults to ``registered_output=True`` for the standard self-timed
    shared-abstract flow, and ``False`` when ``pruned=True``.
    """
    _validate_brom_options(column_mux, fins, replica_share, pruned, banks)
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
        reg = not pruned
    else:
        if not isinstance(registered_output, bool):
            raise TypeError(
                f"B-ROM registered_output must be a bool, got {registered_output!r}"
            )
        if pruned and registered_output:
            raise ValueError("pruned B-ROM slices do not support registered_output=True")
        reg = registered_output
    from ..brom.compiler import BromSpec

    return BromSpec(
        depth=words,
        bits=bits,
        ways=column_mux,
        fins=fins,
        vt=vt,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
        registered_output=reg,
        banks=banks,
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


def asap7_brom_interface(
    rows_per_bank: int, root: Path | None = None, lanes: int = 1
) -> ROMMacroInterface:
    """Interface for one B-ROM bank of ``rows_per_bank`` physical rows
    (one bank per lane of a ``lanes``-lane L-Unit, each with its own cells)."""
    return ROMMacroInterface(
        # CLK falling latches A, so A need only be held to the fall.
        read="two_phase",
        addr_hold_edge="fall",
        reset=True,
        in_macro_mux=True,
        rows_per_bank=rows_per_bank,
        collateral=functools.partial(brom_collateral, root=root, lanes=lanes),
        lane_cells=lanes > 1,
    )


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
    name: str, cells: tuple[str, ...], addr_bits: int, data_bits: int, slice_bits: int
) -> str:
    """``ROM_FULL_*`` port contract (clk/rst/addr/read_data) -> B-ROM slices."""
    banks = "".join(
        f"  {cell} bank{i} (.A(addr), .CLK(clk), .RESETN(resetn), "
        f".Q(q[{(i + 1) * slice_bits - 1}:{i * slice_bits}]));\n"
        for i, cell in enumerate(cells)
    )
    return (
        f"// ROM_FULL contract -> {len(cells)} ASAP7 B-ROM slices "
        "(chipforge.memory.asap7_brom)\n"
        f"module {name} (\n"
        "    input clk,\n"
        "    input rst,\n"
        f"    input  [{addr_bits - 1}:0] addr,\n"
        f"    output [{data_bits - 1}:0] read_data\n"
        ");\n"
        "  wire resetn = ~rst;\n"
        f"  wire [{len(cells) * slice_bits - 1}:0] q;\n"
        f"{banks}"
        f"  assign read_data = q[{data_bits - 1}:0];\n"
        "endmodule\n"
    )


def blackbox_verilog(cells: tuple[str, ...], addr_bits: int, data_bits: int) -> str:
    """Yosys blackboxes of the B-ROM cells (VDD/VSS are physical-only pins)."""
    return "".join(
        "(* blackbox *)\n"
        f"module {cell} (\n"
        f"    input  [{addr_bits - 1}:0] A,\n"
        "    input CLK,\n"
        "    input RESETN,\n"
        f"    output [{data_bits - 1}:0] Q\n"
        ");\nendmodule\n"
        for cell in cells
    )


def _bus_type(name: str, width: int) -> str:
    return (
        f"  type ({name}) {{\n    base_type : array;\n    data_type : bit;\n"
        f"    bit_width : {width};\n    bit_from : {width - 1};\n"
        "    bit_to : 0;\n    downto : true;\n  }\n"
    )


def liberty_text(
    cells: tuple[str, ...], addr_bits: int, data_bits: int, corner: str, area: float
) -> str:
    """Estimated (uncharacterized) Liberty for one corner of the B-ROM cells.

    A latches at the CLK fall (setup/hold_falling); Q launches at the CLK
    rise from the output register. RESETN carries no arc: it is released
    once, after reset, while the clock runs.
    """
    t = _ESTIMATE_PS[corner]
    a_bits = [f"A[{i}]" for i in range(addr_bits)]
    q_bits = [f"Q[{i}]" for i in range(data_bits)]

    def scalar(kind: str, value: float) -> str:
        return f'        {kind} (scalar) {{ values ("{value}"); }}\n'

    a_pins = "".join(
        f"      pin({p}) {{\n        direction : input;\n        capacitance : 1.0;\n"
        '        timing() {\n          related_pin : "CLK";\n'
        "          timing_type : setup_falling;\n"
        + scalar("  rise_constraint", t["setup"])
        + scalar("  fall_constraint", t["setup"])
        + '        }\n        timing() {\n          related_pin : "CLK";\n'
        "          timing_type : hold_falling;\n"
        + scalar("  rise_constraint", t["hold"])
        + scalar("  fall_constraint", t["hold"])
        + "        }\n      }\n"
        for p in a_bits
    )
    q_pins = "".join(
        f"      pin({p}) {{\n        direction : output;\n"
        '        timing() {\n          related_pin : "CLK";\n'
        "          timing_type : rising_edge;\n"
        + scalar("  cell_rise", t["clk_q"])
        + scalar("  cell_fall", t["clk_q"])
        + scalar("  rise_transition", t["slew"])
        + scalar("  fall_transition", t["slew"])
        + "        }\n      }\n"
        for p in q_bits
    )
    body = "".join(
        f"  cell({cell}) {{\n    area : {area:.4f};\n    dont_touch : true;\n"
        "    dont_use : true;\n    interface_timing : true;\n"
        "    pin(CLK) {\n      direction : input;\n      clock : true;\n"
        "      capacitance : 2.0;\n    }\n"
        "    pin(RESETN) {\n      direction : input;\n      capacitance : 1.0;\n    }\n"
        f"    bus(A) {{\n      bus_type : BROM_A_{addr_bits};\n"
        f"      direction : input;\n{a_pins}    }}\n"
        f"    bus(Q) {{\n      bus_type : BROM_Q_{data_bits};\n"
        f"      direction : output;\n{q_pins}    }}\n"
        "  }\n"
        for cell in cells
    )
    return (
        f"/* {cells[0]}: ASAP7 B-ROM, {corner} corner. ESTIMATED, NOT CHARACTERIZED\n"
        " * (chipforge.memory.asap7_brom). */\n"
        f"library({cells[0]}_{CORNERS[corner]}) {{\n"
        "  technology (cmos);\n  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n  voltage_unit : "1V";\n  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n  capacitive_load_unit (1, ff);\n'
        "  slew_upper_threshold_pct_fall : 80;\n  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n  output_threshold_pct_rise : 50;\n"
        + _bus_type(f"BROM_A_{addr_bits}", addr_bits)
        + _bus_type(f"BROM_Q_{data_bits}", data_bits)
        + body
        + "}\n"
    )


def register_asap7_brom_backend(
    rows_per_bank: int = 256, root: Path | None = None, lanes: int = 1
) -> ROMMacroInterface:
    """Register (or re-register) ``rom_macro_backend="asap7_brom"``.

    The default is one 256-row bank, the 1024-word 4:1 shape; a flow that
    builds another passes its own, as ``register_gt2n_brom_backend`` takes its
    collateral options.
    """
    interface = asap7_brom_interface(rows_per_bank, root, lanes)
    register_rom_macro_interface(ASAP7_BROM_BACKEND, interface)
    return interface
