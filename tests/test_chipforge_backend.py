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
        chip_enable: bool = False
        output_reg: bool = False

        @property
        def read_latency(self) -> int:
            return 2 if self.output_reg else 1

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
    assert nor_rom.nor_rom_depth(48, column_mux=1, exact=True) == 48
    assert nor_rom.nor_rom_depth(49, column_mux=1, exact=True) == 64
    assert nor_rom.nor_rom_depth(96, column_mux=2, exact=True) == 96
    assert nor_rom.nor_rom_depth(100, column_mux=2, exact=True) == 128
    assert nor_rom.nor_rom_depth(192, column_mux=4, exact=True) == 192
    assert nor_rom.nor_rom_depth(193, column_mux=4, exact=True) == 256
    assert nor_rom.nor_rom_depth(384, column_mux=8, exact=True) == 384
    assert nor_rom.nor_rom_depth(3072, column_mux=8, exact=True) == 3072
    assert nor_rom.nor_rom_depth(16368, column_mux=8, exact=True) == 16384
    with pytest.raises(ValueError, match="16384"):
        nor_rom.nor_rom_depth(16385)
    with pytest.raises(ValueError, match="16384"):
        nor_rom.nor_rom_depth(16385, column_mux=8, exact=True)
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
    assert "min_pulse_width_low :" in lib_text
    assert "min_pulse_width_high :" in lib_text
    assert "min_period :" in lib_text
    assert "rise_transition (scalar)" in lib_text
    assert "fall_transition (scalar)" in lib_text
    assert "internal_power()" in lib_text
    assert "cell_leakage_power :" in lib_text

    # Multi-cell bank_liberty and shape-dependent analytical scaling (no flat 80/60/115 ps).
    multi = brom.liberty_text(("c0", "c1"), 6, 16, "slow", 420.0, ways=4)
    assert "library(c0_ss)" in multi
    assert "cell(c0)" in multi and "cell(c1)" in multi
    replicated = brom.bank_liberty(lib_text, "c0", ("s0", "s1"))
    assert "library(s0_tt)" in replicated
    assert "cell(s0)" in replicated and "cell(s1)" in replicated
    assert "cell(c0)" not in replicated
    with pytest.raises(ValueError, match="no cell missing"):
        brom.bank_liberty(lib_text, "missing", ("s0",))
    small_tt = brom.liberty_text(("s0",), 4, 4, "typical", 120.0)
    large_tt = brom.liberty_text(("l0",), 10, 148, "typical", 5000.0)
    assert small_tt != large_tt
    # Delays differ between small and large macros (no flat constant table).
    assert 'cell_rise (scalar) { values ("80.0"); }' not in large_tt


# ── Phase 4: Synchronous CE, Selective Precharge & m5_mesh Backend + Conformance ──
def test_nor_rom_backend_ce_selective_precharge_and_m5_mesh_options(
    monkeypatch, tmp_path
):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)

    # Defaults stay False and untagged.
    spec_def = nor_rom.nor_rom_spec(64, 16, column_mux=2, fins=1)
    assert not spec_def.chip_enable
    assert not spec_def.selective_precharge
    assert not spec_def.m5_mesh

    spec_p4 = nor_rom.nor_rom_spec(
        4096,
        148,
        column_mux=8,
        fins=1,
        strap_every=64,
        banks=2,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )
    assert spec_p4.chip_enable is True
    assert spec_p4.selective_precharge is True
    assert spec_p4.m5_mesh is True

    assert (
        nor_rom.nor_rom_lunit_name(
            4096,
            32,
            lanes=2,
            column_mux=8,
            fins=1,
            strap_every=64,
            banks=2,
            chip_enable=True,
            selective_precharge=True,
            m5_mesh=True,
        )
        == "LUnitNORROM_asap7_Macro_d4096_in32_mux8_f1_s64_b2_sp_ce_mesh_x2"
    )

    iface_plain = nor_rom.asap7_nor_rom_interface(256, tmp_path)
    assert iface_plain.chip_enable is False
    iface_ce = nor_rom.asap7_nor_rom_interface(
        4096,
        tmp_path,
        lanes=2,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )
    assert iface_ce.chip_enable is True and iface_ce.lane_cells is True
    try:
        reg_iface = nor_rom.register_asap7_nor_rom_backend(
            1024,
            tmp_path,
            lanes=2,
            chip_enable=True,
            selective_precharge=True,
            m5_mesh=True,
        )
        assert reg_iface.chip_enable is True
    finally:
        nor_rom.register_asap7_nor_rom_backend()

    with pytest.raises(ValueError, match="selective_precharge"):
        nor_rom.nor_rom_spec(64, 16, column_mux=1, selective_precharge=True)
    for bad_kw in (
        {"chip_enable": 1},
        {"selective_precharge": "yes"},
        {"m5_mesh": None},
    ):
        with pytest.raises(TypeError):
            nor_rom.nor_rom_spec(64, 16, column_mux=2, **bad_kw)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            nor_rom.asap7_nor_rom_interface(64, **bad_kw)  # type: ignore[arg-type]


def test_nor_rom_interface_gracefully_handles_legacy_rom_macro_interface(
    monkeypatch, tmp_path
):
    _install_chipforge_stubs(monkeypatch, tmp_path)

    @dataclass(frozen=True)
    class _LegacyROMMacroInterface:
        read: str
        addr_hold_edge: str
        reset: bool
        in_macro_mux: bool
        rows_per_bank: int
        collateral: Any
        lane_cells: bool = False

    monkeypatch.setattr(
        sys.modules["chipforge.memory.rom_interface"],
        "ROMMacroInterface",
        _LegacyROMMacroInterface,
    )
    nor_rom = importlib.import_module("chipforge_asap7.chipforge_backend.nor_rom")
    legacy_iface = nor_rom.asap7_nor_rom_interface(256, tmp_path)
    assert legacy_iface.rows_per_bank == 256
    legacy_tp = nor_rom.asap7_nor_rom_interface(
        256, tmp_path, read_mode="two_phase", output_reg=False
    )
    assert (legacy_tp.read, legacy_tp.addr_hold_edge) == ("two_phase", "fall")
    with pytest.raises(ValueError, match="chip_enable"):
        nor_rom.asap7_nor_rom_interface(256, tmp_path, chip_enable=True)
    with pytest.raises(ValueError, match="output_reg"):
        nor_rom.asap7_nor_rom_interface(256, tmp_path, output_reg=True)


@requires_chipforge
@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_packaged_chip_enable_macros_pass_chipforge_liberty_and_conformance(
    flow_through: bool, tmp_path: Path
):
    import json
    import shutil

    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )
    from chipforge.memory.rom_interface import ROMMacroInterface

    from chipforge_asap7.chipforge_backend.nor_rom import asap7_nor_rom_interface
    from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
    from chipforge_asap7.devices.rom_decoder import RomDecoderSpec
    from chipforge_asap7.devices.rom_package import sites_from_words, write_rom_package

    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("needs iverilog and vvp")

    words_n, bits = 64, 16
    spec = RomDecoderSpec(
        RomArraySpec(words_n, bits, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    words = [((w * 257 + 43) & ((1 << bits) - 1)) for w in range(words_n)]
    pkg = tmp_path / ("ft_pkg" if flow_through else "reg_pkg")
    assert not write_rom_package(spec, sites_from_words(words, spec), pkg)
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["read"]["chip_enable"] == {"pin": "CE", "active": "high"}

    if flow_through:
        iface = asap7_nor_rom_interface(
            words_n,
            tmp_path,
            chip_enable=True,
            selective_precharge=True,
            m5_mesh=True,
        )
    else:
        iface = ROMMacroInterface(
            read="two_phase",
            addr_hold_edge="fall",
            reset=True,
            in_macro_mux=True,
            rows_per_bank=words_n,
            chip_enable=True,
        )

    for suffix in ("tt", "ff", "ss"):
        lib_text = (pkg / f"macro_{suffix}.lib").read_text()
        assert (
            check_rom_liberty(
                iface, lib_text, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )

    pins = MacroPins(
        module=manifest["top_cell"],
        addr="A",
        data="Q",
        clock="CLK",
        reset="RESETN",
        reset_active_low=True,
        chip_enable="CE",
    )
    reads = [0, 63, 1, 32, 31, 31, 17, 48]
    model = [pkg / "macro.v"]
    assert run_conformance(iface, pins, model, words, 6, bits, reads) == []
    # Negative sanity check: corrupted word table fails conformance.
    wrong_words = [w ^ 1 for w in words]
    assert run_conformance(iface, pins, model, wrong_words, 6, bits, reads)


@requires_chipforge
def test_asap7_nor_rom_bank_script_end_to_end_chip_enable_selective_precharge(
    tmp_path: Path,
):
    import json
    import os
    import shutil
    import subprocess

    import chipforge
    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )

    from chipforge_asap7.chipforge_backend.nor_rom import asap7_nor_rom_interface
    from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
    from chipforge_asap7.devices.rom_decoder import RomDecoderSpec
    from chipforge_asap7.devices.rom_views import rom_macro_verilog

    chipforge_root = Path(chipforge.__file__).resolve().parents[2]
    bank_script = chipforge_root / "scripts" / "asap7_nor_rom_bank.py"
    if not bank_script.is_file():
        pytest.skip(f"needs {bank_script}")

    asap7_repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    py_paths = [str(asap7_repo / "src"), str(chipforge_root / "src")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    rom_cmd = f"{sys.executable} -m chipforge_asap7.devices.rom_decoder"

    # 1. Single-bank compile with --chip-enable --selective-precharge --mux 2 --banks 2 --fins 1
    out_single = tmp_path / "single_banks"
    subprocess.run(
        [
            sys.executable,
            str(bank_script),
            "--depth",
            "64",
            "--input-size",
            "2",
            "--weight-width",
            "4",
            "--zp-width",
            "4",
            "--scale-bits",
            "4",
            "--mux",
            "2",
            "--banks",
            "2",
            "--fins",
            "1",
            "--selective-precharge",
            "--chip-enable",
            "--no-checks",
            "--asap7-repo",
            str(asap7_repo),
            "--rom-cmd",
            rom_cmd,
            "--out-root",
            str(out_single),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    bank_dir = out_single / "rom_full_64x16"
    meta = json.loads((bank_dir / "bank.json").read_text())
    manifest = json.loads((bank_dir / "manifest.json").read_text())
    assert meta["chip_enable"] is True
    assert manifest["read"]["chip_enable"] == {"pin": "CE", "active": "high"}
    assert manifest["precharge"] == "selective"
    wrapper_text = (bank_dir / "wrapper.v").read_text()
    bb_text = (bank_dir / "blackbox.v").read_text()
    assert "input ce," in wrapper_text and ".CE(ce)" in wrapper_text
    assert "input CE," in bb_text

    iface_64 = asap7_nor_rom_interface(64, out_single, chip_enable=True)
    for suffix in ("tt", "ff", "ss"):
        assert (
            check_rom_liberty(
                iface_64,
                (bank_dir / f"macro_{suffix}.lib").read_text(),
                clock="CLK",
                addr="A",
                data="Q",
                chip_enable="CE",
            )
            == []
        )

    if shutil.which("iverilog") is not None and shutil.which("vvp") is not None:
        # Verify ROM_FULL_64x16 wrapper + behavioral slice model passes conformance_bench!
        spec_64 = RomDecoderSpec(
            RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
            mux=2,
            banks=2,
            flow_through=True,
            edge_pins=True,
            selective_precharge=True,
            chip_enable=True,
        )
        words_64 = [((w * 131 + 7) & 0xFFFF) for w in range(64)]
        sites_64 = [
            (w, b) for w, word in enumerate(words_64) for b in range(16) if (word >> b) & 1
        ]
        slice_v = tmp_path / "slice_64.v"
        slice_v.write_text(rom_macro_verilog(spec_64, sites_64, meta["cells"][0]))
        wpins_64 = MacroPins(
            module="ROM_FULL_64x16",
            addr="addr",
            data="read_data",
            clock="clk",
            reset="rst",
            reset_active_low=False,
            chip_enable="ce",
        )
        assert (
            run_conformance(
                iface_64,
                wpins_64,
                [bank_dir / "wrapper.v", slice_v],
                words_64,
                6,
                16,
                [0, 63, 12, 45, 32, 32, 7],
            )
            == []
        )

    # 2. Multi-sub-bank NorDepthPlan compile (--lane-depths 1280 --depth-bank-words 1024)
    #    1280 -> 1024 (mux=2, selective-precharge, chip-enable) + 256 (mux=1, chip-enable).
    out_dp = tmp_path / "depth_plan_banks"
    subprocess.run(
        [
            sys.executable,
            str(bank_script),
            "--depth",
            "1280",
            "--lane-depths",
            "1280",
            "--depth-bank-words",
            "1024",
            "--input-size",
            "2",
            "--weight-width",
            "4",
            "--zp-width",
            "4",
            "--scale-bits",
            "4",
            "--selective-precharge",
            "--chip-enable",
            "--no-checks",
            "--asap7-repo",
            str(asap7_repo),
            "--rom-cmd",
            rom_cmd,
            "--out-root",
            str(out_dp),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    dp_dir = out_dp / "rom_full_16b_db1024_1280"
    dp_meta = json.loads((dp_dir / "bank.json").read_text())
    assert dp_meta["chip_enable"] is True
    assert [b["depth"] for b in dp_meta["lanes"][0]["banks"]] == [1024, 256]
    dp_wrapper = (dp_dir / "wrapper.v").read_text()
    assert "wire ce0 = !rst && ce && hit0;" in dp_wrapper
    assert "wire ce1 = !rst && ce && hit1;" in dp_wrapper
    assert "else if (ce) select0 <= hit0;" in dp_wrapper

    if shutil.which("iverilog") is not None and shutil.which("vvp") is not None:
        words_1280 = [((w * 521 + 19) & 0xFFFF) for w in range(1280)]
        model_files: list[Path] = [dp_dir / "wrapper.v"]
        for bank_entry in dp_meta["lanes"][0]["banks"]:
            offset, bdepth = bank_entry["offset"], bank_entry["depth"]
            shape_dir = dp_dir / bank_entry["shape"]
            shape_manifest = json.loads((shape_dir / "manifest.json").read_text())
            bspec_dict = shape_manifest["spec"]
            bspec = RomDecoderSpec(
                RomArraySpec(
                    bdepth,
                    16,
                    RomBitcellSpec(fins=bspec_dict["array"]["bitcell"]["fins"]),
                    strap_every=bspec_dict["array"]["strap_every"],
                ),
                mux=bspec_dict["mux"],
                banks=bspec_dict["banks"],
                flow_through=True,
                edge_pins=True,
                selective_precharge=bspec_dict["selective_precharge"],
                chip_enable=True,
            )
            sub_words = words_1280[offset : offset + bdepth]
            sub_sites = [
                (w, b)
                for w, word in enumerate(sub_words)
                for b in range(16)
                if (word >> b) & 1
            ]
            sv = tmp_path / f"dp_slice_{offset}.v"
            sv.write_text(rom_macro_verilog(bspec, sub_sites, bank_entry["cells"][0]))
            model_files.append(sv)
        iface_1280 = asap7_nor_rom_interface(1280, out_dp, chip_enable=True)
        dp_pins = MacroPins(
            module="ROM_FULL_1280x16",
            addr="addr",
            data="read_data",
            clock="clk",
            reset="rst",
            reset_active_low=False,
            chip_enable="ce",
        )
        assert (
            run_conformance(
                iface_1280,
                dp_pins,
                model_files,
                words_1280,
                11,
                16,
                [0, 1023, 1024, 1279, 511, 1100, 1100, 42],
            )
            == []
        )


def _find_osdi() -> Path:
    import subprocess

    rel = Path("build/brom_timing/model/BSIMCMG107.osdi")
    local = Path(__file__).resolve().parents[1] / rel
    if local.is_file():
        return local
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        shared = Path(common).resolve().parent / rel
        if shared.is_file():
            return shared
    except (OSError, subprocess.CalledProcessError):
        pass
    return local


def test_nor_rom_two_phase_periph_vt_skew_sense_and_output_reg(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)

    # Defaults stay backwards-compatible (edge_flow_through, RVT, skew_sense=False, output_reg=False).
    spec_ft = nor_rom.nor_rom_spec(64, 16, column_mux=2, fins=1)
    assert (
        spec_ft.flow_through,
        spec_ft.register,
        spec_ft.keeper,
        spec_ft.periph_vt,
        spec_ft.skew_sense,
    ) == (True, False, False, None, False)

    # two_phase via read_mode or flow_through=False sets register=True and keeper=True.
    spec_tp = nor_rom.nor_rom_spec(
        4096,
        148,
        column_mux=8,
        fins=1,
        strap_every=64,
        banks=2,
        read_mode="two_phase",
        selective_precharge=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert (
        spec_tp.flow_through,
        spec_tp.register,
        spec_tp.keeper,
        spec_tp.edge_pins,
        spec_tp.periph_vt,
        spec_tp.skew_sense,
    ) == (False, True, True, True, "lvt", True)
    assert "_plvt_sk" in spec_tp.macro_name

    spec_tp_ft_flag = nor_rom.nor_rom_spec(
        64,
        16,
        column_mux=2,
        fins=1,
        flow_through=False,
        periph_vt="slvt",
        skew_sense=True,
    )
    assert (
        spec_tp_ft_flag.flow_through,
        spec_tp_ft_flag.register,
        spec_tp_ft_flag.keeper,
        spec_tp_ft_flag.periph_vt,
        spec_tp_ft_flag.skew_sense,
    ) == (False, True, True, "slvt", True)
    assert "_pslvt_sk" in spec_tp_ft_flag.macro_name

    # L-Unit naming stays untagged for defaults (including periph_vt="rvt") and
    # appends deterministic suffixes for two_phase / periph_vt / skew_sense / output_reg.
    assert (
        nor_rom.nor_rom_lunit_name(
            1024,
            32,
            read_mode="edge_flow_through",
            periph_vt="rvt",
            skew_sense=False,
            output_reg=False,
        )
        == "LUnitNORROM_asap7_Macro_d1024_in32"
    )
    assert (
        nor_rom.nor_rom_lunit_name(
            4096,
            32,
            lanes=2,
            column_mux=8,
            fins=1,
            strap_every=64,
            banks=2,
            selective_precharge=True,
            chip_enable=True,
            read_mode="two_phase",
            periph_vt="lvt",
            skew_sense=True,
            output_reg=True,
        )
        == "LUnitNORROM_asap7_Macro_d4096_in32_mux8_f1_s64_b2_sp_ce_2p_plvt_sk_oreg_x2"
    )

    # Interface and backend registration unlock two_phase (addr_hold_edge="fall") + output_reg.
    iface_tp = nor_rom.asap7_nor_rom_interface(
        4096,
        tmp_path,
        lanes=2,
        chip_enable=True,
        read_mode="two_phase",
        periph_vt="lvt",
        skew_sense=True,
        output_reg=True,
    )
    assert (iface_tp.read, iface_tp.addr_hold_edge) == ("two_phase", "fall")
    assert iface_tp.chip_enable is True
    assert iface_tp.output_reg is True
    assert iface_tp.read_latency == 2

    iface_tp_flag = nor_rom.asap7_nor_rom_interface(
        1024, tmp_path, flow_through=False
    )
    assert (iface_tp_flag.read, iface_tp_flag.addr_hold_edge) == ("two_phase", "fall")
    assert iface_tp_flag.output_reg is False

    try:
        reg_tp = nor_rom.register_asap7_nor_rom_backend(
            1024,
            tmp_path,
            lanes=2,
            chip_enable=True,
            read_mode="two_phase",
            periph_vt="lvt",
            skew_sense=True,
            output_reg=True,
        )
        assert (reg_tp.read, reg_tp.addr_hold_edge, reg_tp.output_reg) == (
            "two_phase",
            "fall",
            True,
        )
    finally:
        nor_rom.register_asap7_nor_rom_backend()

    # Validation checks.
    with pytest.raises(ValueError, match="conflicting"):
        nor_rom.nor_rom_spec(64, 16, read_mode="two_phase", flow_through=True)
    with pytest.raises(ValueError, match="conflicting"):
        nor_rom.asap7_nor_rom_interface(64, read_mode="edge_flow_through", flow_through=False)
    with pytest.raises(ValueError, match="read_mode"):
        nor_rom.nor_rom_spec(64, 16, read_mode="async")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periph_vt"):
        nor_rom.nor_rom_spec(64, 16, periph_vt="ulvt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periph_vt"):
        nor_rom.asap7_nor_rom_interface(64, periph_vt="ulvt")  # type: ignore[arg-type]
    for bad_kw in ({"flow_through": 1}, {"skew_sense": "yes"}):
        with pytest.raises(TypeError):
            nor_rom.nor_rom_spec(64, 16, **bad_kw)  # type: ignore[arg-type]
    for bad_kw in ({"flow_through": 1}, {"skew_sense": "yes"}, {"output_reg": 1}):
        with pytest.raises(TypeError):
            nor_rom.asap7_nor_rom_interface(64, **bad_kw)  # type: ignore[arg-type]


@requires_chipforge
def test_two_phase_periph_vt_skew_sense_and_output_reg_conformance(tmp_path: Path):
    import json
    import shutil

    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )

    from chipforge_asap7.chipforge_backend.nor_rom import (
        asap7_nor_rom_interface,
        nor_rom_spec,
    )
    from chipforge_asap7.devices.rom_package import sites_from_words, write_rom_package

    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("needs iverilog and vvp")

    words_n, bits = 64, 16
    spec = nor_rom_spec(
        words_n,
        bits,
        column_mux=2,
        fins=1,
        banks=2,
        read_mode="two_phase",
        selective_precharge=True,
        chip_enable=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert spec.register and spec.keeper and not spec.flow_through
    words = [((w * 193 + 29) & ((1 << bits) - 1)) for w in range(words_n)]
    pkg = tmp_path / "tp_lvt_sk"
    assert not write_rom_package(spec, sites_from_words(words, spec), pkg)
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["read"]["contract"] == "two_phase"
    assert manifest["read"]["addr_hold_edge"] == "fall"
    assert manifest["spec"]["periph_vt"] == "lvt"
    assert manifest["spec"]["skew_sense"] is True

    iface = asap7_nor_rom_interface(
        words_n,
        tmp_path,
        read_mode="two_phase",
        chip_enable=True,
        selective_precharge=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert (iface.read, iface.addr_hold_edge, iface.read_latency) == (
        "two_phase",
        "fall",
        1,
    )
    iface_oreg = asap7_nor_rom_interface(
        words_n,
        tmp_path,
        read_mode="two_phase",
        chip_enable=True,
        output_reg=True,
    )
    assert iface_oreg.output_reg is True and iface_oreg.read_latency == 2

    for suffix in ("tt", "ff", "ss"):
        lib_text = (pkg / f"macro_{suffix}.lib").read_text()
        assert (
            check_rom_liberty(
                iface, lib_text, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )

    pins = MacroPins(
        module=manifest["top_cell"],
        addr="A",
        data="Q",
        clock="CLK",
        reset="RESETN",
        reset_active_low=True,
        chip_enable="CE",
    )
    reads = [0, 63, 1, 32, 31, 31, 17, 48]
    assert run_conformance(iface, pins, [pkg / "macro.v"], words, 6, bits, reads) == []


@requires_chipforge
def test_spice_measured_chip_enable_package_passes_opensta_liberty_and_conformance(
    tmp_path: Path,
):
    """End-to-end BSIM-CMG SPICE ``characterize`` -> ``write_rom_package(..., timing=...)``
    on ``64x16 f1 M=2 b=2`` (``chip_enable=True, selective_precharge=True, m5_mesh=True``)
    passes OpenSTA, ``check_rom_liberty(..., chip_enable='CE')``, and ``run_conformance``."""
    import json
    import shutil
    import subprocess

    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )

    from chipforge_asap7.chipforge_backend.nor_rom import asap7_nor_rom_interface
    from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
    from chipforge_asap7.devices.rom_decoder import RomDecoderSpec
    from chipforge_asap7.devices.rom_package import sites_from_words, write_rom_package
    from chipforge_asap7.devices.rom_timing import (
        CORNERS as TIMING_CORNERS,
    )
    from chipforge_asap7.devices.rom_timing import (
        characterize,
        load_report,
    )
    from chipforge_asap7.devices.rom_views import _guarded

    sta = shutil.which("sta")
    ngspice = shutil.which("ngspice")
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    osdi = _find_osdi()
    if (
        sta is None
        or ngspice is None
        or iverilog is None
        or vvp is None
        or not osdi.is_file()
    ):
        pytest.skip("needs OpenSTA, ngspice, iverilog, vvp, and BSIMCMG107.osdi")
    try:
        if not TIMING_CORNERS["typical"].model_card().is_file():
            pytest.skip("needs ASAP7 model card")
    except FileNotFoundError:
        pytest.skip("needs ASAP7 model card")

    words_n, bits = 64, 16
    spec = RomDecoderSpec(
        RomArraySpec(words_n, bits, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    rep = characterize(
        spec,
        ("typical",),
        osdi,
        tmp_path / "char",
        jobs=16,
        resolution=60.0,
    )
    assert not rep["failed"], rep["failed"]
    rep_path = tmp_path / "timing_ce.json"
    rep_path.write_text(json.dumps(rep, indent=2))
    mc = load_report(rep_path, spec)["typical"]
    assert mc.ce_cap is not None and mc.ce_setup is not None and mc.ce_hold is not None
    assert mc.read_energy_pj is not None and mc.leakage_uw is not None

    words = [((w * 257 + 43) & 0xFFFF) for w in range(words_n)]
    pkg = tmp_path / "spice_ce_pkg"
    assert not write_rom_package(
        spec, sites_from_words(words, spec), pkg, timing=rep_path
    )
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["timing"]["corners"]["typical"]["source"] == "spice"
    assert manifest["timing"]["corners"]["typical"]["ce_setup_ps"] == mc.ce_setup
    assert manifest["timing"]["corners"]["typical"]["ce_hold_ps"] == mc.ce_hold

    tt_lib = (pkg / "macro_tt.lib").read_text()
    assert f"      capacitance : {mc.ce_cap:.3f};\n" in tt_lib
    assert f'values ("{_guarded(mc.ce_setup):.2f}");' in tt_lib
    assert f'values ("{_guarded(mc.ce_hold):.2f}");' in tt_lib

    iface = asap7_nor_rom_interface(
        words_n,
        tmp_path,
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
    )
    for suffix in ("tt", "ff", "ss"):
        lib_text = (pkg / f"macro_{suffix}.lib").read_text()
        assert (
            check_rom_liberty(
                iface, lib_text, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )

    top_cell = manifest["top_cell"]
    (tmp_path / "top.v").write_text(
        "module top(input clk, input rn, input ce, input [5:0] a, output [15:0] q);\n"
        f"  {top_cell} u (.A(a), .CLK(clk), .RESETN(rn), .CE(ce), .Q(q));\nendmodule\n"
    )
    sta_script = tmp_path / "sta.tcl"
    sta_script.write_text(
        f"read_liberty {pkg / 'macro_tt.lib'}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 2000 [get_ports clk]\n"
        "set_input_delay 20 -clock c [get_ports a]\n"
        "set_input_delay 20 -clock c [get_ports ce]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports ce] -format short\n"
        "report_check_types -min_period -verbose\n"
    )
    sta_res = subprocess.run(
        [sta, "-no_init", "-exit", str(sta_script)],
        capture_output=True,
        text=True,
        check=True,
    )
    sta_out = sta_res.stdout + sta_res.stderr
    assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
    assert "Startpoint: ce" in sta_out

    pins = MacroPins(
        module=top_cell,
        addr="A",
        data="Q",
        clock="CLK",
        reset="RESETN",
        reset_active_low=True,
        chip_enable="CE",
    )
    assert (
        run_conformance(
            iface,
            pins,
            [pkg / "macro.v"],
            words,
            6,
            bits,
            [0, 63, 1, 32, 31, 31, 17, 48],
        )
        == []
    )


@requires_chipforge
@pytest.mark.parametrize(
    "label,depth,bits,ways,banks",
    [
        ("64x16_m4", 64, 16, 4, 1),
        ("128x16_m8_b2", 128, 16, 8, 2),
    ],
)
def test_packaged_brom_passes_chipforge_liberty_and_iverilog_conformance(
    label: str, depth: int, bits: int, ways: int, banks: int, tmp_path: Path
):
    import json
    import shutil

    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )

    from chipforge_asap7.brom import BromSpec, ReplicaSpec, write_brom_package
    from chipforge_asap7.chipforge_backend.brom import (
        asap7_brom_interface,
        bank_liberty,
        liberty_text,
        wrapper_verilog,
    )

    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("needs iverilog and vvp")

    spec = BromSpec(depth, bits, ways=ways, banks=banks, fins=2, registered_output=True)
    words = [((w * 257 + 43) & ((1 << bits) - 1)) for w in range(depth)]
    pkg = tmp_path / label
    assert not write_brom_package(
        spec, words, pkg, replica=ReplicaSpec(share=4), write_abstract=False
    )
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["read"] == {
        "contract": "two_phase",
        "latency": 1,
        "addr_hold_edge": "fall",
        "reset": {"pin": "RESETN", "active": "low"},
    }

    iface = asap7_brom_interface(depth // ways, tmp_path)
    ab = spec.address_bits
    top_cell = manifest["top_cell"]

    # 1. Packaged 3-corner macro_{tt,ff,ss}.lib, bank_liberty(), and liberty_text()
    #    all pass chipforge's check_rom_liberty().
    for corner, suffix in (("typical", "tt"), ("fast", "ff"), ("slow", "ss")):
        lib_text = (pkg / f"macro_{suffix}.lib").read_text()
        assert check_rom_liberty(iface, lib_text, clock="CLK", addr="A", data="Q") == []
        bank_lib = bank_liberty(lib_text, top_cell, (f"{top_cell}_s0", f"{top_cell}_s1"))
        assert check_rom_liberty(iface, bank_lib, clock="CLK", addr="A", data="Q") == []
        direct_lib = liberty_text(
            ("brom_s0", "brom_s1"),
            ab,
            bits,
            corner,
            100.0,
            spec=spec,
            replica_share=4,
        )
        assert check_rom_liberty(iface, direct_lib, clock="CLK", addr="A", data="Q") == []

    # 2. Packaged macro.v passes iverilog run_conformance() (and fails on corrupted words).
    reads = [0, depth - 1, 1, depth // 2, depth // 2 - 1, 17, 17, 48 % depth]
    pins = MacroPins(
        module=top_cell,
        addr="A",
        data="Q",
        clock="CLK",
        reset="RESETN",
        reset_active_low=True,
    )
    assert run_conformance(iface, pins, [pkg / "macro.v"], words, ab, bits, reads) == []
    wrong_words = [w ^ 1 for w in words]
    assert run_conformance(iface, pins, [pkg / "macro.v"], wrong_words, ab, bits, reads)

    # 3. ROM_FULL wrapper + macro.v passes iverilog run_conformance() end-to-end.
    wrap_v = tmp_path / f"{label}_wrapper.v"
    wrap_v.write_text(wrapper_verilog("ROM_FULL_TEST", (top_cell,), ab, bits, bits))
    wpins = MacroPins(
        module="ROM_FULL_TEST",
        addr="addr",
        data="read_data",
        clock="clk",
        reset="rst",
        reset_active_low=False,
    )
    assert (
        run_conformance(
            iface, wpins, [wrap_v, pkg / "macro.v"], words, ab, bits, reads
        )
        == []
    )


def test_brom_backend_p2_parity_kwargs_wrappers_and_liberty(monkeypatch, tmp_path):
    brom = _load_brom(monkeypatch, tmp_path)

    # Defaults stay backwards-compatible (two_phase, untagged names, registered_output=True).
    spec_def = brom.brom_spec(64, 16, ways=4)
    assert (
        spec_def.ways,
        spec_def.banks,
        spec_def.read_mode,
        spec_def.registered_output,
        spec_def.chip_enable,
        spec_def.selective_precharge,
        spec_def.m5_mesh,
        spec_def.periph_vt,
        spec_def.auto_size,
        spec_def.keeper_fins,
    ) == (4, 1, "two_phase", True, False, False, False, None, False, 0)

    # Full P2 spec via edge_flow_through automatically omits registered_output.
    spec_ft = brom.brom_spec(
        1024,
        148,
        ways=4,
        banks=2,
        fins=2,
        keeper_fins=1,
        replica_share=4,
        read_mode="edge_flow_through",
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        periph_vt="lvt",
        auto_size=True,
    )
    assert (
        spec_ft.ways,
        spec_ft.banks,
        spec_ft.read_mode,
        spec_ft.registered_output,
        spec_ft.chip_enable,
        spec_ft.selective_precharge,
        spec_ft.m5_mesh,
        spec_ft.periph_vt,
        spec_ft.auto_size,
        spec_ft.keeper_fins,
    ) == (4, 2, "edge_flow_through", False, True, True, True, "lvt", True, 1)

    # Full P2 two_phase spec keeps registered_output=True.
    spec_tp = brom.brom_spec(
        1024,
        148,
        column_mux=8,
        banks=2,
        read_mode="two_phase",
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        periph_vt="slvt",
        auto_size=True,
        keeper_fins=1,
    )
    assert spec_tp.registered_output is True and spec_tp.read_mode == "two_phase"

    # L-Unit naming stays untagged for defaults (including periph_vt="rvt") and
    # appends deterministic P2 suffixes before _x{lanes}.
    assert (
        brom.brom_lunit_name(
            1024,
            32,
            read_mode="two_phase",
            periph_vt="rvt",
            chip_enable=False,
            selective_precharge=False,
            m5_mesh=False,
            auto_size=False,
            output_reg=False,
            keeper_fins=0,
        )
        == "LUnitBROM_asap7_Macro_d1024_in32"
    )
    assert (
        brom.brom_lunit_name(
            4096,
            32,
            lanes=2,
            ways=8,
            banks=2,
            fins=1,
            replica_share=4,
            keeper_fins=1,
            selective_precharge=True,
            chip_enable=True,
            m5_mesh=True,
            read_mode="edge_flow_through",
            periph_vt="lvt",
            auto_size=True,
            output_reg=True,
        )
        == "LUnitBROM_asap7_Macro_d4096_in32_mux8_b2_f1_rs4_k1_sp_ce_mesh_ft_plvt_sz_oreg_x2"
    )

    # Interface & backend registration support read_mode, chip_enable, output_reg, and P2 kwargs.
    iface_def = brom.asap7_brom_interface(256, tmp_path)
    assert (
        iface_def.read,
        iface_def.addr_hold_edge,
        iface_def.chip_enable,
        iface_def.output_reg,
        iface_def.read_latency,
    ) == ("two_phase", "fall", False, False, 1)

    iface_ft = brom.asap7_brom_interface(
        256,
        tmp_path,
        lanes=2,
        read_mode="edge_flow_through",
        chip_enable=True,
        output_reg=True,
        periph_vt="lvt",
        selective_precharge=True,
        m5_mesh=True,
        auto_size=True,
        banks=2,
        ways=4,
        replica_share=4,
        keeper_fins=1,
    )
    assert (
        iface_ft.read,
        iface_ft.addr_hold_edge,
        iface_ft.chip_enable,
        iface_ft.output_reg,
        iface_ft.read_latency,
        iface_ft.lane_cells,
    ) == ("edge_flow_through", "rise", True, True, 2, True)

    try:
        reg_iface = brom.register_asap7_brom_backend(
            256,
            tmp_path,
            lanes=2,
            read_mode="edge_flow_through",
            chip_enable=True,
            output_reg=True,
            periph_vt="lvt",
            selective_precharge=True,
            m5_mesh=True,
            auto_size=True,
            banks=2,
            ways=4,
            replica_share=4,
            keeper_fins=1,
        )
        assert (
            reg_iface.read,
            reg_iface.addr_hold_edge,
            reg_iface.chip_enable,
            reg_iface.output_reg,
        ) == ("edge_flow_through", "rise", True, True)
    finally:
        brom.register_asap7_brom_backend()

    # Wrapper & blackbox Verilog emit CE and output_reg cleanly for both modes.
    plain_w = brom.wrapper_verilog("ROM_FULL_16x6", ("c0",), 4, 6, 6)
    assert "input ce," not in plain_w and ".CE(" not in plain_w
    ce_w = brom.wrapper_verilog("ROM_FULL_16x6", ("c0",), 4, 6, 6, chip_enable=True)
    assert "input ce," in ce_w and ".CE(ce)" in ce_w
    ce_bb = brom.blackbox_verilog(("c0",), 4, 6, chip_enable=True)
    assert "input CE," in ce_bb
    plain_bb = brom.blackbox_verilog(("c0",), 4, 6)
    assert "input CE," not in plain_bb

    oreg_tp = brom.wrapper_verilog(
        "ROM_FULL_16x6",
        ("c0",),
        4,
        6,
        6,
        chip_enable=True,
        output_reg=True,
        read_mode="two_phase",
    )
    assert "reg ce_eval;" in oreg_tp and "always @(negedge clk)" in oreg_tp
    assert "reg [5:0] read_data_q;" in oreg_tp
    oreg_ft = brom.wrapper_verilog(
        "ROM_FULL_16x6",
        ("c0",),
        4,
        6,
        6,
        chip_enable=True,
        output_reg=True,
        read_mode="edge_flow_through",
    )
    assert "reg ce_eval;" not in oreg_ft and "reg ce_q;" in oreg_ft
    assert "reg [5:0] read_data_q;" in oreg_ft

    # liberty_text supports edge_flow_through + chip_enable + full P2 kwargs.
    ft_lib = brom.liberty_text(
        ("c0", "c1"),
        6,
        16,
        "typical",
        250.0,
        ways=4,
        banks=2,
        read_mode="edge_flow_through",
        chip_enable=True,
        selective_precharge=True,
        m5_mesh=True,
        periph_vt="lvt",
        auto_size=True,
        replica_share=4,
    )
    assert "library(c0_tt)" in ft_lib and "cell(c0)" in ft_lib and "cell(c1)" in ft_lib
    assert "pin(CE)" in ft_lib
    assert "timing_type : setup_rising;" in ft_lib
    assert "timing_type : hold_rising;" in ft_lib
    assert "min_period :" in ft_lib

    # Validation checks.
    with pytest.raises(ValueError, match="conflicting"):
        brom.brom_spec(64, 16, column_mux=2, ways=4)
    with pytest.raises(ValueError, match="selective_precharge"):
        brom.brom_spec(64, 16, ways=1, selective_precharge=True)
    with pytest.raises(ValueError, match="selective_precharge"):
        brom.asap7_brom_interface(64, ways=1, selective_precharge=True)
    with pytest.raises(ValueError, match="edge_flow_through"):
        brom.brom_spec(64, 16, read_mode="edge_flow_through", registered_output=True)
    with pytest.raises(ValueError, match="read_mode"):
        brom.brom_spec(64, 16, read_mode="async")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periph_vt"):
        brom.brom_spec(64, 16, periph_vt="ulvt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pruned"):
        brom.brom_spec(64, 16, ways=4, pruned=True, m5_mesh=True)
    for bad_kw in (
        {"chip_enable": 1},
        {"selective_precharge": "yes"},
        {"m5_mesh": None},
        {"auto_size": 1},
    ):
        with pytest.raises(TypeError):
            brom.brom_spec(64, 16, ways=4, **bad_kw)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            brom.asap7_brom_interface(64, **bad_kw)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        brom.asap7_brom_interface(64, output_reg=1)  # type: ignore[arg-type]


def test_brom_interface_gracefully_handles_legacy_rom_macro_interface(
    monkeypatch, tmp_path
):
    _install_chipforge_stubs(monkeypatch, tmp_path)

    @dataclass(frozen=True)
    class _LegacyROMMacroInterface:
        read: str
        addr_hold_edge: str
        reset: bool
        in_macro_mux: bool
        rows_per_bank: int
        collateral: Any
        lane_cells: bool = False

    monkeypatch.setattr(
        sys.modules["chipforge.memory.rom_interface"],
        "ROMMacroInterface",
        _LegacyROMMacroInterface,
    )
    brom = importlib.import_module("chipforge_asap7.chipforge_backend.brom")
    legacy_tp = brom.asap7_brom_interface(256, tmp_path)
    assert (legacy_tp.read, legacy_tp.addr_hold_edge, legacy_tp.rows_per_bank) == (
        "two_phase",
        "fall",
        256,
    )
    legacy_ft = brom.asap7_brom_interface(
        256, tmp_path, read_mode="edge_flow_through", output_reg=False
    )
    assert (legacy_ft.read, legacy_ft.addr_hold_edge) == ("edge_flow_through", "rise")
    with pytest.raises(ValueError, match="chip_enable"):
        brom.asap7_brom_interface(256, tmp_path, chip_enable=True)
    with pytest.raises(ValueError, match="output_reg"):
        brom.asap7_brom_interface(256, tmp_path, output_reg=True)


@requires_chipforge
@pytest.mark.parametrize(
    "read_mode", ["two_phase", "edge_flow_through"], ids=["two_phase", "edge_flow_through"]
)
def test_packaged_p2_brom_passes_chipforge_liberty_and_iverilog_conformance(
    read_mode: str, tmp_path: Path
):
    """End-to-end cross-repo B-ROM conformance for full P2 stack
    (two_phase + edge_flow_through, chip_enable, m5_mesh, auto_size,
    periph_vt='lvt', selective_precharge, banks=2, ways=4):
    - check_rom_liberty() across tt/ff/ss (packaged, bank_liberty, liberty_text)
    - iverilog run_conformance() on macro.v, CE wrapper.v, and CE+output_reg wrapper.v
    """
    import json
    import shutil

    from chipforge.memory.rom_contract import (
        MacroPins,
        check_rom_liberty,
        run_conformance,
    )
    from chipforge.memory.rom_interface import ROMMacroInterface

    from chipforge_asap7.brom import ReplicaSpec, auto_guard_pairs, write_brom_package
    from chipforge_asap7.chipforge_backend.brom import (
        asap7_brom_interface,
        bank_liberty,
        blackbox_verilog,
        brom_spec,
        liberty_text,
        wrapper_verilog,
    )

    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        pytest.skip("needs iverilog and vvp")

    depth, bits, ways, banks = 64, 16, 4, 2
    spec = brom_spec(
        depth,
        bits,
        ways=ways,
        banks=banks,
        fins=2,
        read_mode=read_mode,
        chip_enable=True,
        m5_mesh=True,
        auto_size=True,
        periph_vt="lvt",
        selective_precharge=True,
    )
    assert spec.registered_output is (read_mode == "two_phase")
    words = [((w * 193 + 29) & ((1 << bits) - 1)) for w in range(depth)]
    pkg = tmp_path / f"brom_p2_{read_mode}"
    rep = ReplicaSpec(guard_pairs=auto_guard_pairs(spec), extra_blocks=1, share=4)
    assert not write_brom_package(spec, words, pkg, replica=rep, write_abstract=False)
    manifest = json.loads((pkg / "manifest.json").read_text())
    expected_hold = "rise" if read_mode == "edge_flow_through" else "fall"
    assert manifest["read"] == {
        "contract": read_mode,
        "latency": 1,
        "addr_hold_edge": expected_hold,
        "reset": {"pin": "RESETN", "active": "low"},
        "chip_enable": {"pin": "CE", "active": "high"},
    }
    assert manifest["periph_vt"] == "lvt"
    assert manifest["selective_precharge"] is True
    assert manifest["auto_size"] is True
    assert manifest["m5_mesh"] is not None

    iface = asap7_brom_interface(
        depth // ways,
        tmp_path,
        read_mode=read_mode,
        chip_enable=True,
        periph_vt="lvt",
        selective_precharge=True,
        m5_mesh=True,
        auto_size=True,
        banks=banks,
        ways=ways,
        replica_share=4,
    )
    assert (iface.read, iface.addr_hold_edge, iface.chip_enable) == (
        read_mode,
        expected_hold,
        True,
    )
    ab = spec.address_bits
    top_cell = manifest["top_cell"]

    # 1. Packaged 3-corner Liberty, bank_liberty(), and liberty_text() all pass check_rom_liberty().
    for corner, suffix in (("typical", "tt"), ("fast", "ff"), ("slow", "ss")):
        lib_text = (pkg / f"macro_{suffix}.lib").read_text()
        assert (
            check_rom_liberty(
                iface, lib_text, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )
        bank_lib = bank_liberty(lib_text, top_cell, (f"{top_cell}_s0", f"{top_cell}_s1"))
        assert (
            check_rom_liberty(
                iface, bank_lib, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )
        direct_lib = liberty_text(
            ("brom_s0", "brom_s1"),
            ab,
            bits,
            corner,
            100.0,
            ways=ways,
            banks=banks,
            read_mode=read_mode,
            chip_enable=True,
            periph_vt="lvt",
            selective_precharge=True,
            m5_mesh=True,
            auto_size=True,
            replica_share=4,
        )
        assert (
            check_rom_liberty(
                iface, direct_lib, clock="CLK", addr="A", data="Q", chip_enable="CE"
            )
            == []
        )

    reads = [0, depth - 1, 1, 32, 31, 31, 17, 48]

    # 2. Packaged macro.v passes iverilog run_conformance() (and fails on corrupted words).
    pins = MacroPins(
        module=top_cell,
        addr="A",
        data="Q",
        clock="CLK",
        reset="RESETN",
        reset_active_low=True,
        chip_enable="CE",
    )
    assert run_conformance(iface, pins, [pkg / "macro.v"], words, ab, bits, reads) == []
    assert run_conformance(
        iface, pins, [pkg / "macro.v"], [w ^ 1 for w in words], ab, bits, reads
    )

    # 3. CE wrapper_verilog + macro.v passes iverilog run_conformance() (and blackbox has CE).
    bb = blackbox_verilog((top_cell,), ab, bits, chip_enable=True)
    assert "input CE," in bb
    wrap_v = tmp_path / f"p2_{read_mode}_wrapper.v"
    wrap_v.write_text(
        wrapper_verilog(
            "ROM_FULL_P2",
            (top_cell,),
            ab,
            bits,
            bits,
            chip_enable=True,
            read_mode=read_mode,
        )
    )
    wpins = MacroPins(
        module="ROM_FULL_P2",
        addr="addr",
        data="read_data",
        clock="clk",
        reset="rst",
        reset_active_low=False,
        chip_enable="ce",
    )
    assert (
        run_conformance(
            iface, wpins, [wrap_v, pkg / "macro.v"], words, ab, bits, reads
        )
        == []
    )

    # 4. CE + output_reg wrapper_verilog passes latency=2 iverilog run_conformance().
    wrap_oreg_v = tmp_path / f"p2_{read_mode}_oreg_wrapper.v"
    wrap_oreg_v.write_text(
        wrapper_verilog(
            "ROM_FULL_P2_OREG",
            (top_cell,),
            ab,
            bits,
            bits,
            chip_enable=True,
            output_reg=True,
            read_mode=read_mode,
        )
    )
    iface_lat2 = ROMMacroInterface(
        read=read_mode,
        addr_hold_edge=expected_hold,
        reset=True,
        chip_enable=True,
        in_macro_mux=True,
        rows_per_bank=depth // ways,
        latency=2,
    )
    wpins_oreg = MacroPins(
        module="ROM_FULL_P2_OREG",
        addr="addr",
        data="read_data",
        clock="clk",
        reset="rst",
        reset_active_low=False,
        chip_enable="ce",
    )
    assert (
        run_conformance(
            iface_lat2, wpins_oreg, [wrap_oreg_v, pkg / "macro.v"], words, ab, bits, reads
        )
        == []
    )


def test_nor_rom_plan_for_a_clock_target(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    opts = {"fins": 1, "strap_every": 64}
    loose = nor_rom.plan_nor_rom(256, 16, target_period_ps=1e6, **opts)
    assert loose.met and loose.spec is not None and loose.corner == "slow"
    assert loose.required_period_ps <= 1e6
    # The geometry and keyword arguments rebuild the very macro chosen.
    rebuilt = nor_rom.nor_rom_spec(256, 16, **loose.spec_kwargs)
    assert rebuilt.cell_name == loose.spec.cell_name
    assert loose.geometry["mux"] == loose.spec.mux
    assert loose.geometry["array.bitcell.fins"] == 1
    assert loose.geometry["array.strap-every"] == 64
    name = nor_rom.nor_rom_lunit_name(256, 16, **loose.spec_kwargs)
    assert name.startswith("LUnitNORROM_asap7_Macro_d256_in16")
    # A miss does not raise: it reports the fastest shape.
    miss = nor_rom.plan_nor_rom(256, 16, target_period_ps=10.0, **opts)
    assert not miss.met and miss.spec is None
    assert miss.required_period_ps > 10.0
    assert nor_rom.plan_nor_rom(256, 16, target_period_ps=1e6, **opts) is loose


def test_nor_rom_max_words_never_shrinks_as_the_target_loosens(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    opts = {"fins": 1, "strap_every": 64, "max_words": 1024}
    t256 = nor_rom.plan_nor_rom(
        256, 16, target_period_ps=1e6, fins=1, strap_every=64
    ).required_period_ps
    tight = nor_rom.nor_rom_max_words(16, target_period_ps=t256, **opts)
    loose = nor_rom.nor_rom_max_words(16, target_period_ps=1e6, **opts)
    assert 256 <= tight <= loose == 1024
    assert nor_rom.nor_rom_max_words(16, target_period_ps=10.0, **opts) == 0


def test_a_paced_nor_rom_bank_is_wide_chip_enabled_and_named(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    opts = {"fins": 1, "strap_every": 64}
    name = nor_rom.nor_rom_lunit_name(256, 148, ce_paced=True, **opts)
    assert name.endswith("_f1_s64_ce_cp")
    assert (
        nor_rom.nor_rom_lunit_name(256, 148, chip_enable=True, ce_paced=True, **opts)
        == name
    )
    spec = nor_rom.nor_rom_spec(1024, 592, banks=2, ce_paced=True, **opts)
    assert spec.ce_paced and spec.chip_enable and spec.flow_through
    assert spec.done_delay >= 25  # 1024x592 b2 fails a fast-corner read at 23
    with pytest.raises(ValueError, match="NOR_ROM_MAX_SLICE_BITS"):
        nor_rom.nor_rom_spec(1024, 592, banks=2, **opts)
    with pytest.raises(ValueError, match="NOR_ROM_MAX_PACED_BITS"):
        nor_rom.nor_rom_spec(1024, 600, banks=2, ce_paced=True, **opts)
    with pytest.raises(ValueError, match="edge_flow_through"):
        nor_rom.nor_rom_spec(256, 148, read_mode="two_phase", ce_paced=True, **opts)
    with pytest.raises(TypeError, match="ce_paced must be a bool"):
        nor_rom.nor_rom_lunit_name(256, 148, ce_paced=1)


def test_a_paced_plan_reads_every_s_edges_from_two_banks(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    opts = {"fins": 1, "strap_every": 64, "ce_paced": True}
    plan = nor_rom.plan_nor_rom(
        1024, 592, target_period_ps=700.0, read_interval_cycles=4, **opts
    )
    assert plan.met and plan.read_interval_cycles == 4
    # One bank's unbuffered PRECHN never reads at this width.
    assert plan.spec.mux == 1 and plan.spec.banks == 2
    assert plan.geometry["ce-paced"] is True and plan.geometry["banks"] == 2
    assert plan.read_interval_ps <= 4 * 700.0
    # The pulse widths are far shorter than a quarter of the read.
    assert plan.required_period_ps == pytest.approx(plan.read_interval_ps / 4)
    rebuilt = nor_rom.nor_rom_spec(1024, 592, **plan.spec_kwargs)
    assert rebuilt.cell_name == plan.spec.cell_name
    assert any("unbuffered PRECHN" in r["reason"] for r in plan.report["rejected"])


def test_a_burst_needs_a_paced_bank_and_a_chipforge_that_takes_it(
    monkeypatch, tmp_path
):
    # Exercise the pre-burst interface even with a current ChipForge installed.
    _install_chipforge_stubs(monkeypatch, tmp_path)
    nor_rom = importlib.import_module("chipforge_asap7.chipforge_backend.nor_rom")
    with pytest.raises(ValueError, match="does not support burst_words"):
        nor_rom.asap7_nor_rom_interface(256, tmp_path, chip_enable=True, burst_words=4)
    with pytest.raises(ValueError, match="power of two"):
        nor_rom.asap7_nor_rom_interface(256, tmp_path, chip_enable=True, burst_words=3)
    with pytest.raises(ValueError, match="chip_enable=True"):
        nor_rom.asap7_nor_rom_interface(256, tmp_path, burst_words=4)
    with pytest.raises(ValueError, match="burst_capture"):
        nor_rom.asap7_nor_rom_interface(
            256, tmp_path, chip_enable=True, burst_words=4, burst_capture=5
        )
    plain = nor_rom.asap7_nor_rom_interface(256, tmp_path, chip_enable=True)
    assert not hasattr(plain, "burst_words")

    @dataclass(frozen=True)
    class _BurstInterface:
        read: str
        addr_hold_edge: str
        reset: bool
        in_macro_mux: bool
        rows_per_bank: int
        collateral: Any
        lane_cells: bool = False
        chip_enable: bool = False
        output_reg: bool = False
        burst_words: int = 1
        burst_capture: int | None = None
        burst_issue_reg: bool = True

    monkeypatch.setattr(nor_rom, "ROMMacroInterface", _BurstInterface)
    burst = nor_rom.asap7_nor_rom_interface(
        256, tmp_path, chip_enable=True, burst_words=4, burst_capture=3
    )
    assert burst.burst_words == 4 and burst.burst_capture == 3
    assert burst.burst_issue_reg is True
