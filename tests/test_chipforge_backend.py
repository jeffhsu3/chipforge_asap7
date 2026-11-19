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


def _load_nor_rom(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Import ``chipforge_backend.nor_rom``, stubbing chipforge if the extra is absent."""
    if rom_interface_available():
        from chipforge_asap7.chipforge_backend import nor_rom

        return nor_rom

    monkeypatch.setenv("CHIPFORGE_ASAP7_MACROS", str(tmp_path))

    # Lightweight stub for chipforge.memory.rom_interface & rom_depth_catalog
    # so pure NOR ROM backend helpers are tested even without the private extra.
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
    cf_dc.catalog_depth = lambda d, b, m: max(d, b * m)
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
    return importlib.import_module("chipforge_asap7.chipforge_backend.nor_rom")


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
    assert nor_rom.NOR_ROM_MAX_WORDS == 4096
    assert nor_rom.NOR_ROM_MAX_SLICE_BITS == 280
    assert nor_rom.NOR_ROM_WAYS == (1, 2, 4)

    assert nor_rom.nor_rom_depth(1) == 16
    assert nor_rom.nor_rom_depth(1024) == 1024
    assert nor_rom.nor_rom_depth(1500) == 2048
    assert nor_rom.nor_rom_depth(4096) == 4096
    assert nor_rom.nor_rom_depth(16, column_mux=2) == 32
    assert nor_rom.nor_rom_depth(16, column_mux=4) == 64
    assert nor_rom.nor_rom_depth(3000, column_mux=4) == 4096
    with pytest.raises(ValueError, match="4096"):
        nor_rom.nor_rom_depth(4097)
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


def test_nor_rom_spec_supports_high_density_mux_and_280b_slices(monkeypatch, tmp_path):
    nor_rom = _load_nor_rom(monkeypatch, tmp_path)
    spec_1k = nor_rom.nor_rom_spec(
        1024, 148, column_mux=2, fins=1, strap_every=64
    )
    assert (
        spec_1k.array.words,
        spec_1k.array.bits,
        spec_1k.mux,
        spec_1k.cells.bitcell.fins,
        spec_1k.array.strap_every,
        spec_1k.flow_through,
        spec_1k.edge_pins,
    ) == (1024, 148, 2, 1, 64, True, True)

    spec_280 = nor_rom.nor_rom_spec(
        256, 280, column_mux=2, fins=1, strap_every=64
    )
    assert spec_280.array.bits == 280 and spec_280.mux == 2

    spec_4k = nor_rom.nor_rom_spec(
        4096, 148, column_mux=4, fins=1, strap_every=64
    )
    assert spec_4k.array.words == 4096 and spec_4k.mux == 4

    with pytest.raises(ValueError, match="NOR_ROM_MAX_WORDS"):
        nor_rom.nor_rom_spec(8192, 148, column_mux=4)
    with pytest.raises(ValueError, match="NOR_ROM_MAX_SLICE_BITS"):
        nor_rom.nor_rom_spec(256, 288, column_mux=2)
    with pytest.raises(ValueError, match="column mux"):
        nor_rom.nor_rom_spec(256, 148, column_mux=8)
    with pytest.raises(ValueError, match="fins"):
        nor_rom.nor_rom_spec(256, 148, fins=0)
    with pytest.raises(ValueError, match="strap_every"):
        nor_rom.nor_rom_spec(256, 148, strap_every=0)

