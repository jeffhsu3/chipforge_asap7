"""Unit-fin LVS for the NOR-ROM array: tile, strap and tap rows as one macro.

The array is electrically complete -- the tap row ties the substrate, and the
strap rows tie every wordline to M3 and every ISO gate to VSS -- so it can be
compared against a flat unit-fin reference, one MOS per FIN x GATE channel,
like the BROM.  The pins are the labels the array itself carries.

Skips when KLayout is missing; set ``ASAP7_REQUIRE_TOOLS=1`` to make that a
failure instead.
"""

from __future__ import annotations

import gdspy
import pytest

from chipforge_asap7.devices import RomArraySpec, RomBitcellSpec, build_rom_array
from chipforge_asap7.verification.lvs import (
    render_rom_array_lvs_schematic,
    run_lvs,
)

SITES = {(0, 0), (1, 0), (3, 1), (2, 2)}


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def _build(spec: RomArraySpec, tmp_path, sites=SITES):
    library = _library()
    top = build_rom_array(spec, sites, lib=library)
    gds = tmp_path / "rom_array.gds"
    library.write_gds(str(gds))
    return top, gds


def _reference(spec: RomArraySpec, path, sites=SITES, **kwargs) -> None:
    path.write_text(render_rom_array_lvs_schematic(spec, sites, **kwargs))


@pytest.mark.parametrize("fins,vt", [(1, "rvt"), (2, "rvt"), (1, "lvt")])
def test_array_matches_unit_fin_reference(fins, vt, tmp_path, require_klayout):
    spec = RomArraySpec(4, 3, RomBitcellSpec(fins=fins, vt=vt), strap_every=2)
    top, gds = _build(spec, tmp_path)
    reference = tmp_path / "rom_array.lvs.spice"
    _reference(spec, reference)
    result = run_lvs(
        gds,
        reference,
        tmp_path / "lvs",
        cell_name=top.name,
        merge_fin_diffusion=True,
        timeout=900,
    )
    assert result.matched, result.log.read_text()
    pins = {
        line.removeprefix("* pin ").strip()
        for line in result.extracted_netlist.read_text().splitlines()
        if line.startswith("* pin ")
    }
    expected = (
        {f"WL<{w}>" for w in range(spec.words)}
        | {f"BL<{b}>" for b in range(spec.bits)}
        | {"VSS"}
    )
    assert pins == expected


def test_reference_models_every_channel(tmp_path):
    spec = RomArraySpec(4, 3, RomBitcellSpec(fins=2), strap_every=2)
    text = render_rom_array_lvs_schematic(spec, SITES)
    assert (
        ".SUBCKT rom_array_f2_4x3_s2 "
        "WL<0> WL<1> WL<2> WL<3> BL<0> BL<1> BL<2> VSS" in text
    )
    lines = [line for line in text.splitlines() if line.startswith("M")]
    words = [line for line in lines if line.startswith("M_W")]
    isos = [line for line in lines if line.startswith("M_ISO")]
    assert len(words) == spec.words * spec.bits * spec.bitcell.fins
    assert len(isos) == spec.tiles * spec.bits * spec.bitcell.fins
    for word, bit in SITES:
        assert f"M_W{word}_B{bit}_f0 BL<{bit}> WL<{word}> VSS VSS" in text
    # An unprogrammed drain floats on its own net.
    assert "M_W0_B1_f0 F_W0_B1 WL<0> VSS VSS" in text
    # The last tile's ISO far diffusion ends the strip.
    assert "M_ISO_T1_B2_f1 F_W3_B2 VSS F_ISO_END_B2 VSS" in text


def test_reference_pins_follow_build_rom_array_labels():
    spec = RomArraySpec(4, 2, RomBitcellSpec(fins=1))
    half = render_rom_array_lvs_schematic(
        spec, (), bitline="BLL", first_word=8, cell_name="rom_half"
    )
    assert ".SUBCKT rom_half WL<8> WL<9> WL<10> WL<11> BLL<0> BLL<1> VSS" in half


def test_lvs_catches_a_programmed_bit_missing_from_the_reference(
    tmp_path, require_klayout
):
    spec = RomArraySpec(4, 3, RomBitcellSpec(fins=1), strap_every=2)
    top, gds = _build(spec, tmp_path)
    reference = tmp_path / "rom_array.lvs.spice"
    _reference(spec, reference, sites=SITES | {(0, 1)})
    result = run_lvs(
        gds,
        reference,
        tmp_path / "lvs",
        cell_name=top.name,
        merge_fin_diffusion=True,
        timeout=900,
    )
    assert not result.matched


def test_lvs_catches_a_bridged_net(tmp_path, require_klayout):
    spec = RomArraySpec(4, 3, RomBitcellSpec(fins=1), strap_every=2)
    top, gds = _build(spec, tmp_path)
    good = render_rom_array_lvs_schematic(spec, SITES)
    shorted = good.replace("F_W0_B1", "F_W0_B2")
    assert shorted != good
    reference = tmp_path / "rom_array.lvs.spice"
    reference.write_text(shorted)
    result = run_lvs(
        gds,
        reference,
        tmp_path / "lvs",
        cell_name=top.name,
        merge_fin_diffusion=True,
        timeout=900,
    )
    assert not result.matched
