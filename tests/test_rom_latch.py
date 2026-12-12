"""DRC and LVS of the NOR ROM's address-latch row.

Alone the row reports only the latch-up rule; inside ``filler row filler tap
filler`` it reports nothing.  LVS compares it with a unit-fin reference under
``tie_bodies=True``.  Skips when KLayout or gdscheck is missing;
``ASAP7_REQUIRE_TOOLS=1`` makes that a failure.
"""

from __future__ import annotations

from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices import RowSupportSpec, build_row_support
from chipforge_asap7.devices.rom_latch import (
    RomAddressLatchRowSpec,
    build_rom_address_latch_row,
)
from chipforge_asap7.verification.lvs import run_lvs

NO_TAP_IN_CELL = {"ACTIVE.LUP.1"}

SPECS = [
    RomAddressLatchRowSpec(),
    RomAddressLatchRowSpec(latches=4),
    RomAddressLatchRowSpec(latches=2, vt="lvt"),
    RomAddressLatchRowSpec(latches=2, n_fins=3, p_fins=3, band_height=(270, 270)),
    RomAddressLatchRowSpec(latches=4, rows=2),
    RomAddressLatchRowSpec(latches=9, rows=2),
    RomAddressLatchRowSpec(latches=10, rows=2),
    RomAddressLatchRowSpec(latches=6, rows=2, vt="lvt"),
    # The row's own clock buffer, at its start, its middle and its end.
    RomAddressLatchRowSpec(latches=4, clock_fingers=(2, 1)),
    RomAddressLatchRowSpec(latches=9, clock_fingers=(4, 3), lead_slot=4),
    RomAddressLatchRowSpec(latches=3, clock_fingers=(2, 2), lead_slot=3),
    RomAddressLatchRowSpec(latches=5, clock_fingers=(2, 2), lead_slot=2, offset=3),
    RomAddressLatchRowSpec(latches=2, offset=2),
]


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def test_isolated_rows_only_trip_the_missing_body_tap(asap7_drc):
    library = _library()
    top = library.new_cell("rom_latch_isolated")
    cursor = 0
    for spec in SPECS:
        cell = build_rom_address_latch_row(spec, lib=library)
        top.add(gdspy.CellReference(cell, (cursor, 0)))
        cursor += spec.width + 1080
    assert set(asap7_drc(library, top, tag="isolated")) == NO_TAP_IN_CELL


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.cell_name)
def test_terminated_row_is_clean(spec, asap7_drc):
    library = _library()
    row = build_rom_address_latch_row(spec, lib=library)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=spec.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("rom_latch_terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        cell = row if item == "row" else support[item]
        top.add(gdspy.CellReference(cell, origin=(cursor, 0)))
        cursor += spec.width if item == "row" else cell.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag="terminated") == []


def test_too_short_a_row_is_refused():
    with pytest.raises(ValueError, match="seven M2 levels"):
        RomAddressLatchRowSpec(n_fins=2, p_fins=2, band_height=(216, 216))


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.cell_name)
def test_row_matches_its_unit_fin_reference(spec, tmp_path: Path, require_klayout):
    library = _library()
    build_rom_address_latch_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(spec.lvs_reference())
    result = run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    )
    assert result.matched
    fins = sum(device[5] for device in spec.devices)
    assert result.extracted_netlist.read_text().count("M$") == fins


def test_feedback_from_the_wrong_side_fails(tmp_path: Path, require_klayout):
    """A reference whose feedback gate closes from D instead of Q must not match."""
    spec = RomAddressLatchRowSpec(latches=2)
    library = _library()
    build_rom_address_latch_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(
        spec.lvs_reference().replace("MNF0_f0 X0 PRECHN Q<0>", "MNF0_f0 X0 PRECHN D<0>")
    )
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_folding_shrinks_latch_width_and_preserves_netlist():
    one = RomAddressLatchRowSpec(latches=10, rows=1)
    two = RomAddressLatchRowSpec(latches=10, rows=2)
    assert one.width == 4050  # down from 4590 nm (7 cols/latch)
    assert two.width == 2214  # >2x narrower than 4590 nm
    assert one.height == 486
    assert two.height == 972
    assert one.devices == two.devices
    assert one.pins == two.pins
    assert len({two.q_x(k) for k in range(10)}) == 10
    assert len({two.d_pin(k) for k in range(10)}) == 10
    assert two.cell_name.endswith("_r2")


def test_a_buffered_row_clocks_its_latches_from_its_own_two_inverters():
    """With `clock_fingers` the pin drives the first inverter alone: the n
    gates are on ``CK`` and the p gates on ``CKP``, its complement, and the
    lead of ``f1 + f2 + 3`` columns stands after `lead_slot` latches."""
    plain = RomAddressLatchRowSpec(latches=6)
    spec = RomAddressLatchRowSpec(latches=6, clock_fingers=(4, 3), lead_slot=3)
    on = {}
    for name, _drain, gate, _source, _flavor, fins in spec.devices:
        on.setdefault(gate, []).append((name, fins))
    assert on["PRECHN"] == [("MPC", 16), ("MNC", 16)]
    assert on["CK"][:2] == [("MPB", 12), ("MNB", 12)]
    assert {n[:3] for n, _ in on["CK"][2:]} == {"MPF", "MNT"} and {n[:3] for n, _ in on["CKP"]} == {"MPT", "MNF"}
    assert len(on["CK"]) - 2 == len(on["CKP"]) == 2 * spec.latches
    assert [d for d in spec.devices if d[0][:3] not in ("MPC", "MNC", "MPB", "MNB")] == [
        (n, d, "CKP" if g == "PRECHN" else g, s, f, k) for n, d, g, s, f, k in plain.devices[2:]
    ]
    assert spec.lead_columns == 4 + 3 + 3 and plain.lead_columns == 4
    assert spec.columns == plain.columns + (spec.lead_columns - plain.lead_columns) + 1
    # The pin's column: after the third latch, and to the row's top edge.
    assert spec.prechn_x == spec.column_x[1 + 7 * 3] and spec.latch_x(3, 0) == spec.column_x[1 + 7 * 3 + 10]
    assert spec.pin_positions["PRECHN"][1][1] == spec.pin_positions["Q<0>"][1][1]
    assert spec.cell_name == plain.cell_name + "_c4x3_l3"
    # `offset` moves the whole row right by so many empty columns, and no device.
    moved = RomAddressLatchRowSpec(latches=6, clock_fingers=(4, 3), lead_slot=3, offset=5)
    assert moved.devices == spec.devices and moved.columns == spec.columns + 5
    assert moved.prechn_x == spec.prechn_x + 5 * 54
    assert [moved.d_pin(k)[0] - spec.d_pin(k)[0] for k in range(6)] == [5 * 54] * 6
    assert [moved.q_x(k) - spec.q_x(k) for k in range(6)] == [5 * 54] * 6
    assert moved.cell_name == spec.cell_name + "_o5"
    for bad in ({"clock_fingers": (3, 2)}, {"clock_fingers": (2, 0)}, {"lead_slot": 7}, {"rows": 2, "lead_slot": 1},
                {"rows": 2, "clock_fingers": (2, 1)}, {"offset": -1}, {"rows": 2, "offset": 1}):  # fmt: skip
        with pytest.raises(ValueError):
            RomAddressLatchRowSpec(latches=6, **bad)


def test_invalid_latch_rows_are_refused():
    with pytest.raises(ValueError, match="rows=1 or rows=2"):
        RomAddressLatchRowSpec(latches=6, rows=3)
    with pytest.raises(ValueError, match="cannot fold"):
        RomAddressLatchRowSpec(latches=1, rows=2)


def test_abutted_two_row_latch_and_controller_are_drc_clean(asap7_drc):
    """A 2-row address latch abutted directly against a 2-row edge controller."""
    from chipforge_asap7.devices.rom_control import (
        RomControlSpec,
        build_rom_control_row,
    )
    from chipforge_asap7.devices.rowcell import HALF, PAD
    from chipforge_asap7.layout.layers import box

    rs = RomAddressLatchRowSpec(latches=10, rows=2)
    cs = RomControlSpec(edge=True, rows=2)
    assert rs.stack == cs.stack
    assert rs.width + cs.width == 4590  # vs 10854 nm uncompacted!

    library = _library()
    latch_cell = build_rom_address_latch_row(rs, lib=library, draw_pin_labels=False)
    ctrl_cell = build_rom_control_row(cs, lib=library, draw_pin_labels=False)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=rs.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("rom_latch_control_2row_abutted")
    x = 0
    for item in ("filler", "latch", "ctrl", "filler", "tap", "filler"):
        if item == "latch":
            x_latch = x
            top.add(gdspy.CellReference(latch_cell, (x, 0)))
            x += rs.width
        elif item == "ctrl":
            x_ctrl = x
            top.add(gdspy.CellReference(ctrl_cell, (x, 0)))
            x += cs.width
        else:
            cell = support[item]
            top.add(gdspy.CellReference(cell, (x, 0)))
            x += cell.get_bounding_box()[1][0]
    # Bridge PRECHN from row 0's rightmost latch gate to the controller's left edge.
    y_pre = rs.levels["CKB"]
    x_last = x_latch + rs.gate_x(rs.latches_per_row - 1, 3)
    box(top, "M2", x_last, y_pre - HALF, x_ctrl + PAD, y_pre + HALF)
    assert asap7_drc(library, top, tag="latch_ctrl_2row") == []
