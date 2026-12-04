"""The write driver on one 297 nm row: the two-row cell's devices, then DRC and flat LVS.

The physical tests skip when KLayout or the public runset is missing;
``ASAP7_REQUIRE_TOOLS=1`` makes that a failure.
"""

from __future__ import annotations

from pathlib import Path

import gdspy

from chipforge_asap7.devices import (
    WRITE_DRIVER_PINS,
    RowSupportSpec,
    SenseAmpRowSpec,
    WriteDriver270Spec,
    WriteDriverSpec,
    build_row_support,
    build_sense_amp_row,
    build_write_driver_270,
    render_write_driver_270_lvs_schematic,
)
from chipforge_asap7.verification.lvs import run_lvs

SPEC = WriteDriver270Spec()
#: The compact column's amplifier: a 162 nm n band, as the driver's.
SENSE_AMP = SenseAmpRowSpec(band_height=(162, 162))


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def _lvs(tmp_path: Path, reference: str, spec: WriteDriver270Spec = SPEC) -> bool:
    tmp_path.mkdir(parents=True, exist_ok=True)
    library = _library()
    cell = build_write_driver_270(spec, lib=library)
    gds = tmp_path / "cell.gds"
    library.write_gds(str(gds))
    path = tmp_path / "reference.spice"
    path.write_text(reference)
    return run_lvs(gds, path, tmp_path / "lvs", cell_name=cell.name, tie_bodies=True, flat=True, timeout=600).matched


def test_one_row_under_the_sense_amplifier_in_a_4_to_1_group():
    sense_amp = SENSE_AMP
    assert SPEC.height == 297
    assert SPEC.height + sense_amp.height <= 4 * 270
    # Buffered INV2 adds +2 CPP (+108 nm) over the 702 nm sense amp, matching one 2-CPP filler.
    assert SPEC.width == 810
    assert SPEC.width - sense_amp.width == 108
    assert WriteDriver270Spec(buffered_d=False).width == 702 <= sense_amp.width


def test_devices_and_pins_are_the_two_row_cells():
    reference = WriteDriverSpec(n_fins=3, p_fins=3, keeper_fins=1)
    assert SPEC.devices == reference.devices
    assert len(SPEC.devices) == 14
    # D is strictly a gate input (MNI/MPI only), never connected to a source/drain node.
    assert not any("D" in (d, s) for _, d, _, s, *_ in SPEC.devices)
    assert {name for name, _, g, *_ in SPEC.devices if g == "D"} == {"MNI", "MPI"}
    unbuf = WriteDriver270Spec(buffered_d=False)
    assert unbuf.devices == WriteDriverSpec(n_fins=3, p_fins=3, keeper_fins=1, buffered_d=False).devices
    assert len(unbuf.devices) == 12
    assert set(SPEC.pin_positions) == set(WRITE_DRIVER_PINS)
    assert SPEC.track_x["SA"] == SENSE_AMP.track_x["SA"]  # straight up into the amplifier's


def test_an_m4_grid_puts_each_enable_on_the_one_track_its_m3_reaches():
    assert SPEC.m4_lines == {"WRENA": 29.5, "WRENAN": 267.5}
    for half_nm in range(96):
        spec = WriteDriver270Spec(m4_grid=(0, half_nm / 2))
        lines = spec.m4_lines
        assert 17 <= lines["WRENA"] < 17 + 48 and 280 - 48 < lines["WRENAN"] <= 280
        assert all((y - spec.m4_grid[1]) % 48 == 0 for y in lines.values())
        assert spec.cell_name.startswith("wrdrv297_g")
    spec = WriteDriver270Spec(m4_grid=(7, 5))
    cell = build_write_driver_270(spec, lib=_library())
    m4 = cell.get_polygons(by_spec=True)[(40, 0)]
    assert sorted((p[:, 1].min() + p[:, 1].max()) / 2 for p in m4) == sorted(spec.m4_lines.values())
    assert all((x - 7) % 24 == 0 for p in m4 for x in (p[:, 0].min(), p[:, 0].max()))


def test_in_a_tapped_row_is_drc_clean(asap7_drc):
    library = _library()
    # Placed at x = 108 (after a 2-CPP filler): align M4 lines to the absolute grid (x=0 mod 24, y=12 mod 48).
    spec = WriteDriver270Spec(m4_grid=(-108, 12))
    cell = build_write_driver_270(spec, lib=library)
    filler, tap = (build_row_support(RowSupportSpec(stack=spec.stack, kind=k), lib=library) for k in ("filler", "tap"))
    top = library.new_cell("row")
    x = 0
    for placed, width in ((filler, 108), (cell, spec.width), (tap, 108), (filler, 108)):
        top.add(gdspy.CellReference(placed, origin=(x, 0)))
        x += width
    assert asap7_drc(library, top, tag="row") == []


def test_mirrored_under_the_sense_amplifier_is_drc_clean(asap7_drc):
    """Its VSS rail is the amplifier's bottom one; a 2-CPP filler aligns the amplifier's tap to the buffered driver."""
    library = _library()
    sense_amp = SENSE_AMP
    h = SPEC.height
    spec = WriteDriver270Spec(m4_grid=(0, h - 12))
    driver = build_write_driver_270(spec, lib=library, draw_pin_labels=False)
    amplifier = build_sense_amp_row(sense_amp, lib=library, draw_pin_labels=False)
    tap = build_row_support(RowSupportSpec(stack=spec.stack, kind="tap"), lib=library)
    filler_amplifier = build_row_support(RowSupportSpec(stack=sense_amp.stack, kind="filler", width_cpp=2), lib=library)
    tap_amplifier = build_row_support(RowSupportSpec(stack=sense_amp.stack, kind="tap", width_cpp=2), lib=library)
    top = library.new_cell("column")
    top.add(gdspy.CellReference(driver, origin=(0, h), x_reflection=True))
    top.add(gdspy.CellReference(tap, origin=(spec.width, h), x_reflection=True))
    top.add(gdspy.CellReference(amplifier, origin=(0, h)))
    top.add(gdspy.CellReference(filler_amplifier, origin=(sense_amp.width, h)))
    top.add(gdspy.CellReference(tap_amplifier, origin=(spec.width, h)))
    assert asap7_drc(library, top, tag="column") == []


def test_matches_its_unit_fin_reference(tmp_path: Path, require_klayout):
    assert _lvs(tmp_path / "buf", render_write_driver_270_lvs_schematic(SPEC), SPEC)
    unbuf = WriteDriver270Spec(buffered_d=False)
    assert _lvs(tmp_path / "unbuf", render_write_driver_270_lvs_schematic(unbuf), unbuf)


def test_a_keeper_on_the_wrong_gate_does_not_match(tmp_path: Path, require_klayout):
    """MPW gated by W instead of WN: the cross-couple is checked device by device."""
    lines = []
    for line in render_write_driver_270_lvs_schematic(SPEC).splitlines():
        if line.startswith("MPW_"):
            line = line.replace(" WN ", " W ", 1)
        lines.append(line)
    assert not _lvs(tmp_path, "\n".join(lines) + "\n")
