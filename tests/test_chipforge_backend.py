"""The ASAP7 ROM macro backends register in chipforge, as chipforge_gt2n's do.

Needs the ``chipforge`` extra; skipped without it.
"""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from chipforge_asap7._chipforge import rom_interface_available

requires_chipforge = pytest.mark.skipif(
    not rom_interface_available(), reason="needs the chipforge extra"
)


def _stub_catalog_depth(depth: int, block: int, min_blocks: int) -> int:
    """1-1.5-2 catalog series in ``block``-word units starting from ``min_blocks``."""
    need = max(min_blocks, -(-int(depth) // block))
    p = 1
    while p < need:
        p *= 2
    if p == need:
        return p * block
    half_step = (p // 2) + (p // 4)
    chosen = half_step if half_step >= need else p
    return max(min_blocks, chosen) * block


def _install_chipforge_stubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Install lightweight chipforge stubs so pure backend helpers run without the private extra."""
    monkeypatch.setenv("CHIPFORGE_ASAP7_MACROS", str(tmp_path))

    @dataclass(frozen=True)
    class _ROMCollateral:
        lef: Path
        libs: dict[str, Path]
        gds: Path
        build_command: str
        cells: tuple[str, ...]
        rtl: tuple[Path, ...]

    @dataclass(frozen=True)
    class _ROMMacroInterface:
        read: str
        addr_hold_edge: str
        reset: bool
        in_macro_mux: bool
        rows_per_bank: int
        collateral: Any
        lane_cells: bool = False

    registry: dict[str, Any] = {}
    cf = types.ModuleType("chipforge")
    cf_mem = types.ModuleType("chipforge.memory")
    cf_ri = types.ModuleType("chipforge.memory.rom_interface")
    cf_ri.ROMCollateral = _ROMCollateral
    cf_ri.ROMMacroInterface = _ROMMacroInterface
    cf_ri.ROM_MACRO_INTERFACES = registry
    cf_ri.register_rom_macro_interface = lambda name, iface: registry.__setitem__(
        name, iface
    )
    cf_dc = types.ModuleType("chipforge.memory.rom_depth_catalog")
    cf_dc.catalog_depth = _stub_catalog_depth
    migen = types.ModuleType("migen")

    for mod_name, mod in (
        ("chipforge", cf),
        ("chipforge.memory", cf_mem),
        ("chipforge.memory.rom_interface", cf_ri),
        ("chipforge.memory.rom_depth_catalog", cf_dc),
        ("migen", migen),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(
        "chipforge_asap7._chipforge.require", lambda _feature: None
    )
    for cached in (
        "chipforge_asap7.chipforge_backend",
        "chipforge_asap7.chipforge_backend.brom",
        "chipforge_asap7.chipforge_backend.nor_rom",
    ):
        monkeypatch.delitem(sys.modules, cached, raising=False)


def _load_nor_rom(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Import ``chipforge_backend.nor_rom``, stubbing chipforge if the extra is absent."""
    if rom_interface_available():
        from chipforge_asap7.chipforge_backend import nor_rom

        return nor_rom

    _install_chipforge_stubs(monkeypatch, tmp_path)
    return importlib.import_module("chipforge_asap7.chipforge_backend.nor_rom")


def _load_brom(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Import ``chipforge_backend.brom``, stubbing chipforge if the extra is absent."""
    if rom_interface_available():
        from chipforge_asap7.chipforge_backend import brom

        return brom

    _install_chipforge_stubs(monkeypatch, tmp_path)
    return importlib.import_module("chipforge_asap7.chipforge_backend.brom")


@requires_chipforge
def test_importing_the_package_registers_both_backends():
    from chipforge.memory.rom_interface import rom_macro_interface

    import chipforge_asap7  # noqa: F401

    class Config:
        rom_macro_backend = "asap7_brom"

    brom = rom_macro_interface(Config)
    assert (brom.read, brom.addr_hold_edge, brom.reset) == ("two_phase", "fall", True)
    assert brom.rows_per_bank == 256 and brom.in_macro_mux
    Config.rom_macro_backend = "asap7_nor_rom"
    nor = rom_macro_interface(Config)
    assert (nor.read, nor.addr_hold_edge) == ("edge_flow_through", "rise")


@requires_chipforge
def test_reregistering_changes_the_bank(tmp_path):
    from chipforge.memory.rom_interface import ROM_MACRO_INTERFACES

    from chipforge_asap7.chipforge_backend import register_asap7_brom_backend

    try:
        register_asap7_brom_backend(64, tmp_path, lanes=2)
        interface = ROM_MACRO_INTERFACES["asap7_brom"]
        assert interface.rows_per_bank == 64 and interface.lane_cells
        assert interface.collateral("ROM_FULL_64x148_L1").lef == (
            tmp_path / "rom_full_64x148_x2" / "macro.lef"
        )
    finally:
        register_asap7_brom_backend()


@requires_chipforge
def test_the_banks_live_in_core_unless_redirected(monkeypatch, tmp_path):
    from chipforge_asap7.chipforge_backend.paths import ENV, rom_macros_dir

    monkeypatch.setenv(ENV, str(tmp_path))
    assert rom_macros_dir() == tmp_path
    monkeypatch.delenv(ENV)
    assert (rom_macros_dir().parent / "pyproject.toml").is_file()


def test_nor_rom_limits_depth_and_lunit_names(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    assert nor_rom.NOR_ROM_MAX_WORDS == 16384
    assert nor_rom.NOR_ROM_MAX_SLICE_BITS == 280
    assert nor_rom.NOR_ROM_WAYS == (1, 2, 4, 8)
    assert nor_rom.NOR_ROM_BANKS == (1, 2)

    assert nor_rom.nor_rom_depth(1) == 16
    assert nor_rom.nor_rom_depth(1024) == 1024
    assert nor_rom.nor_rom_depth(1500) == 2048
    assert nor_rom.nor_rom_depth(4096) == 4096
    assert nor_rom.nor_rom_depth(8192, column_mux=8) == 8192
    assert nor_rom.nor_rom_depth(16384, column_mux=8) == 16384
    assert nor_rom.nor_rom_depth(16, column_mux=2) == 32
    assert nor_rom.nor_rom_depth(16, column_mux=4) == 64
    assert nor_rom.nor_rom_depth(16, column_mux=8) == 128
    assert nor_rom.nor_rom_depth(3000, column_mux=4) == 4096
    with pytest.raises(ValueError, match="16384"):
        nor_rom.nor_rom_depth(16385)
    with pytest.raises(ValueError, match="column mux"):
        nor_rom.nor_rom_depth(64, column_mux=3)

    # Defaults stay 100% backwards-compatible (untagged).
    assert (
        nor_rom.nor_rom_lunit_name(1024, 32)
        == "LUnitNORROM_asap7_Macro_d1024_in32"
    )
    assert (
        nor_rom.nor_rom_lunit_name(1024, 32, weight_width=8, lanes=2)
        == "LUnitNORROM_asap7_Macro_d1024_in32_w8_x2"
    )
    # High-density options append deterministic suffixes before _x{lanes}.
    assert (
        nor_rom.nor_rom_lunit_name(
            1024, 32, column_mux=2, fins=1, strap_every=64
        )
        == "LUnitNORROM_asap7_Macro_d1024_in32_mux2_f1_s64"
    )
    assert (
        nor_rom.nor_rom_lunit_name(
            4096, 32, weight_width=4, lanes=2, column_mux=4, fins=1, strap_every=64
        )
        == "LUnitNORROM_asap7_Macro_d4096_in32_mux4_f1_s64_x2"
    )
    assert (
        nor_rom.nor_rom_lunit_name(
            8192,
            32,
            weight_width=4,
            lanes=2,
            column_mux=8,
            fins=1,
            strap_every=64,
            banks=2,
        )
        == "LUnitNORROM_asap7_Macro_d8192_in32_mux8_f1_s64_b2_x2"
    )


def test_nor_rom_spec_supports_high_density_mux_and_280b_slices(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    spec_1k = nor_rom.nor_rom_spec(
        1024, 148, column_mux=2, fins=1, strap_every=64
    )
    assert (
        spec_1k.array.words,
        spec_1k.array.bits,
        spec_1k.mux,
        spec_1k.banks,
        spec_1k.cells.bitcell.fins,
        spec_1k.array.strap_every,
        spec_1k.flow_through,
        spec_1k.edge_pins,
    ) == (1024, 148, 2, 1, 1, 64, True, True)

    spec_280 = nor_rom.nor_rom_spec(
        256, 280, column_mux=2, fins=1, strap_every=64
    )
    assert spec_280.array.bits == 280 and spec_280.mux == 2

    spec_4k = nor_rom.nor_rom_spec(
        4096, 148, column_mux=4, fins=1, strap_every=64
    )
    assert spec_4k.array.words == 4096 and spec_4k.mux == 4

    spec_8k = nor_rom.nor_rom_spec(
        8192, 148, column_mux=8, fins=1, strap_every=64, banks=2
    )
    assert spec_8k.array.words == 8192 and spec_8k.mux == 8 and spec_8k.banks == 2

    with pytest.raises(ValueError, match="NOR_ROM_MAX_WORDS"):
        nor_rom.nor_rom_spec(32768, 148, column_mux=8)
    with pytest.raises(ValueError, match="NOR_ROM_MAX_SLICE_BITS"):
        nor_rom.nor_rom_spec(256, 288, column_mux=2)
    with pytest.raises(ValueError, match="column mux"):
        nor_rom.nor_rom_spec(256, 148, column_mux=16)
    with pytest.raises(ValueError, match="banks"):
        nor_rom.nor_rom_spec(256, 148, banks=3)
    with pytest.raises(ValueError, match="fins"):
        nor_rom.nor_rom_spec(256, 148, fins=0)
    with pytest.raises(ValueError, match="strap_every"):
        nor_rom.nor_rom_spec(256, 148, strap_every=0)


def test_brom_limits_depth_slicing_and_lunit_names(monkeypatch, tmp_path):
    brom = _load_brom(monkeypatch, tmp_path)
    assert brom.BROM_MAX_WORDS == 16384
    assert brom.BROM_MAX_SLICE_BITS == 280
    assert brom.BROM_WAYS == (1, 2, 4, 8)
    assert brom.BROM_BANKS == (1, 2)
    assert brom.BROM_DEFAULT_BANKS == 1
    assert brom.BROM_DEFAULT_FINS == 2
    assert brom.BROM_DEFAULT_REPLICA_SHARE == 1
    assert brom.BROM_DEFAULT_PRUNED is False

    assert brom.brom_depth(1) == 16
    assert brom.brom_depth(1, 1) == 16
    assert brom.brom_depth(116, 1) == 128
    assert brom.brom_depth(116, 1, exact=True) == 116
    assert brom.brom_depth(16, 2) == 32
    assert brom.brom_depth(256, 2) == 256
    assert brom.brom_depth(100, 2, exact=True) == 104
    assert brom.brom_depth(16, 4) == 64
    assert brom.brom_depth(1024, 4) == 1024
    assert brom.brom_depth(2048, 4) == 2048
    assert brom.brom_depth(4096, 4) == 4096
    assert brom.brom_depth(3000, 4, exact=True) == 3008
    assert brom.brom_depth(32, 8) == 128
    assert brom.brom_depth(8192, 8) == 8192
    assert brom.brom_depth(16384, 8) == 16384
    with pytest.raises(ValueError, match="16384"):
        brom.brom_depth(16385, 8)
    with pytest.raises(ValueError, match="column mux"):
        brom.brom_depth(64, 3)
    with pytest.raises(ValueError, match="depth"):
        brom.brom_depth(0, 1)

    # 280-bit W8A16 words fit a single B-ROM slice; wider words split evenly.
    assert brom.word_slices(148) == (1, 148)
    assert brom.word_slices(280) == (1, 280)
    assert brom.word_slices(281) == (2, 141)
    assert brom.word_slices(296) == (2, 148)
    assert brom.word_slices(280, max_bits=148) == (2, 140)

    # Defaults stay 100% backwards-compatible (untagged).
    assert brom.brom_lunit_name(1024, 32) == "LUnitBROM_asap7_Macro_d1024_in32"
    assert (
        brom.brom_lunit_name(256, 32, column_mux=2)
        == "LUnitBROM_asap7_Macro_d256_in32_mux2"
    )
    assert (
        brom.brom_lunit_name(1024, 32, column_mux=4)
        == "LUnitBROM_asap7_Macro_d1024_in32_mux4"
    )
    assert (
        brom.brom_lunit_name(8192, 32, column_mux=8)
        == "LUnitBROM_asap7_Macro_d8192_in32_mux8"
    )
    assert (
        brom.brom_lunit_name(1024, 32, weight_width=8, column_mux=4, lanes=2)
        == "LUnitBROM_asap7_Macro_d1024_in32_w8_mux4_x2"
    )
    assert (
        brom.brom_lunit_name(
            1024, 32, column_mux=4, fins=2, replica_share=1, pruned=False, banks=1
        )
        == "LUnitBROM_asap7_Macro_d1024_in32_mux4"
    )

    # Non-default options append deterministic suffixes before _x{lanes}.
    assert (
        brom.brom_lunit_name(8192, 32, column_mux=8, banks=2, replica_share=4)
        == "LUnitBROM_asap7_Macro_d8192_in32_mux8_b2_rs4"
    )
    assert (
        brom.brom_lunit_name(1024, 32, column_mux=4, fins=1)
        == "LUnitBROM_asap7_Macro_d1024_in32_mux4_f1"
    )
    assert (
        brom.brom_lunit_name(1024, 32, column_mux=4, replica_share=4)
        == "LUnitBROM_asap7_Macro_d1024_in32_mux4_rs4"
    )
    assert (
        brom.brom_lunit_name(
            4096, 32, weight_width=4, column_mux=4, lanes=2, fins=1, replica_share=4
        )
        == "LUnitBROM_asap7_Macro_d4096_in32_mux4_f1_rs4_x2"
    )
    assert (
        brom.brom_lunit_name(
            256, 32, column_mux=4, lanes=2, fins=1, replica_share=4, pruned=True
        )
        == "LUnitBROM_asap7_Macro_d256_in32_mux4_f1_rs4_pruned_x2"
    )
    for bad in (
        {"column_mux": 3},
        {"column_mux": 16},
        {"column_mux": True},
        {"column_mux": 2, "pruned": True},
        {"column_mux": 8, "pruned": True},
        {"banks": 0},
        {"banks": 3},
        {"banks": True},
        {"banks": 2, "pruned": True},
        {"fins": 0},
        {"fins": 4},
        {"fins": True},
        {"replica_share": 0},
        {"replica_share": False},
    ):
        with pytest.raises(ValueError):
            brom.brom_lunit_name(256, 32, **bad)
    with pytest.raises(TypeError, match="pruned"):
        brom.brom_lunit_name(256, 32, pruned=1)


def test_brom_spec_replica_and_collateral_helpers(monkeypatch, tmp_path):
    brom = _load_brom(monkeypatch, tmp_path)

    spec_1k = brom.brom_spec(1024, 148, column_mux=4, fins=1)
    assert (
        spec_1k.depth,
        spec_1k.bits,
        spec_1k.ways,
        spec_1k.fins,
        spec_1k.registered_output,
    ) == (1024, 148, 4, 1, True)

    spec_280 = brom.brom_spec(1024, 280, column_mux=4, fins=2, replica_share=4)
    assert (spec_280.depth, spec_280.bits, spec_280.ways, spec_280.registered_output) == (
        1024,
        280,
        4,
        True,
    )

    spec_pruned = brom.brom_spec(256, 280, column_mux=4, fins=1, pruned=True)
    assert (spec_pruned.depth, spec_pruned.bits, spec_pruned.registered_output) == (
        256,
        280,
        False,
    )

    rep = brom.brom_replica_spec(4, guard_pairs=4, extra_blocks=1)
    assert (rep.share, rep.guard_pairs, rep.extra_blocks) == (4, 4, 1)

    # 4096 words passes BROM_MAX_WORDS validation; either builds a BromSpec once
    # periodic mid-taps land or hits only BromSpec's single-tap guard beforehand.
    try:
        spec_4k = brom.brom_spec(4096, 148, column_mux=4)
    except ValueError as exc:
        assert "tap" in str(exc).lower()
    else:
        assert spec_4k.depth == 4096 and spec_4k.ways == 4

    spec_m2 = brom.brom_spec(256, 148, column_mux=2, fins=2)
    assert (
        spec_m2.depth,
        spec_m2.bits,
        spec_m2.ways,
        spec_m2.fins,
        spec_m2.registered_output,
    ) == (256, 148, 2, 2, True)

    spec_m8_b2 = brom.brom_spec(8192, 148, column_mux=8, banks=2, fins=2)
    assert (
        spec_m8_b2.depth,
        spec_m8_b2.bits,
        spec_m8_b2.ways,
        spec_m8_b2.banks,
        spec_m8_b2.fins,
        spec_m8_b2.registered_output,
    ) == (8192, 148, 8, 2, 2, True)

    with pytest.raises(ValueError, match="BROM_MAX_WORDS"):
        brom.brom_spec(16385, 148, column_mux=8)
    with pytest.raises(ValueError, match="BROM_MAX_SLICE_BITS"):
        brom.brom_spec(256, 288, column_mux=4)
    with pytest.raises(ValueError, match="column mux"):
        brom.brom_spec(256, 148, column_mux=3)
    with pytest.raises(ValueError, match="banks"):
        brom.brom_spec(256, 148, column_mux=4, banks=3)
    with pytest.raises(ValueError, match="pruned"):
        brom.brom_spec(256, 148, column_mux=2, pruned=True)
    with pytest.raises(ValueError, match="pruned"):
        brom.brom_spec(256, 148, column_mux=4, banks=2, pruned=True)
    with pytest.raises(ValueError, match="fins"):
        brom.brom_spec(256, 148, fins=0)
    with pytest.raises(ValueError, match="replica_share"):
        brom.brom_spec(256, 148, replica_share=0)
    with pytest.raises(ValueError, match="pruned"):
        brom.brom_spec(256, 148, pruned=True, registered_output=True)

    # Collateral, naming, and registration helpers work cleanly under stubs.
    assert brom.slice_cells("brom_cell", 2) == ("brom_cell_s0", "brom_cell_s1")
    assert brom.slice_cells("brom_cell", 2, lane=1) == (
        "brom_cell_l1_s0",
        "brom_cell_l1_s1",
    )
    assert brom.lane_rom_full("ROM_FULL_1024x148", 0) == "ROM_FULL_1024x148"
    assert brom.lane_rom_full("ROM_FULL_1024x148", 1) == "ROM_FULL_1024x148_L1"
    assert brom.split_words([0xABCD], 2, 8) == [[0xCD], [0xAB]]
    assert brom.brom_words([1, 2], 4, 8) == [1, 2, 0, 0]

    iface = brom.register_asap7_brom_backend(256, tmp_path, lanes=2)
    assert (iface.read, iface.addr_hold_edge, iface.reset, iface.lane_cells) == (
        "two_phase",
        "fall",
        True,
        True,
    )
    col = iface.collateral("ROM_FULL_1024x280_L1")
    assert col.lef == tmp_path / "rom_full_1024x280_x2" / "macro.lef"
    assert set(col.libs) == {"fast", "typical", "slow"}
    wrapper = brom.wrapper_verilog("ROM_FULL_1024x280", ("c0",), 10, 280, 280)
    assert "module ROM_FULL_1024x280" in wrapper and "output [279:0] read_data" in wrapper
    bb = brom.blackbox_verilog(("c0",), 10, 280)
    assert "(* blackbox *)" in bb and "output [279:0] Q" in bb
    lib_text = brom.liberty_text(("c0",), 10, 280, "typical", 5691.3)
    assert "library(c0_tt)" in lib_text and "BROM_Q_280" in lib_text

