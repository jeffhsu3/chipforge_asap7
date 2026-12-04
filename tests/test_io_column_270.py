"""The single-column column IO for 270 nm (6T) rows: placement and pins, then DRC and flat LVS.

The physical tests skip when KLayout (LVS) or gdscheck (DRC) is missing;
``ASAP7_REQUIRE_TOOLS=1`` makes that a failure.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices import (
    SidewaysIoColumnSpec,
    build_sideways_io_column,
    io_column_pins,
    sideways_block_netlist,
)
from chipforge_asap7.devices.rowcell import label
from chipforge_asap7.verification.lvs import render_io_column_lvs_schematic, run_lvs

FOUR = SidewaysIoColumnSpec(compact=True)
FOUR_WIDE = SidewaysIoColumnSpec()  # the two-row cells side by side
EIGHT_LY = SidewaysIoColumnSpec(selects=8, local_ysel=True)
EIGHT_COLUMN = SidewaysIoColumnSpec(selects=8, local_ysel=True, compact=True)
SIXTEEN_COLUMN = SidewaysIoColumnSpec(selects=16, local_ysel=True, compact=True)
SIXTEEN_PD = SidewaysIoColumnSpec(selects=16, predecode=True, compact=True)
SIXTEEN_LY = SidewaysIoColumnSpec(selects=16, local_ysel=True)
EIGHT = SidewaysIoColumnSpec(selects=8)
SIXTEEN = SidewaysIoColumnSpec(selects=16)


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


@pytest.mark.parametrize(("spec", "width"), [(FOUR, 2106), (EIGHT, 1944), (SIXTEEN, 2484)])
def test_single_column_footprint(spec, width):
    """Block dimensions in nm for the compact 4:1 and stacked 8:1/16:1 layouts."""
    assert spec.height == spec.selects * 270
    assert spec.width == width


def test_each_row_enters_its_leaf_at_the_arrays_own_heights():
    spec = FOUR
    assert spec.bitline_ys(0) == {"BL": 186.5, "BLN": 83.5}
    assert spec.bitline_ys(1) == {"BL": 540 - 186.5, "BLN": 540 - 83.5}
    # The leaves sit half a fin pitch up: each row's bitlines are its leaf's.
    group = spec.leaves.group_pin_positions()
    for row in range(spec.selects):
        for net, y in spec.bitline_ys(row).items():
            assert group[f"{net}[{row}]"][1][1] + spec.grid_offset == y


@pytest.mark.parametrize("spec", [FOUR, FOUR_WIDE], ids=("compact", "wide"))
def test_the_logic_sits_on_the_leaves_fin_grid_clear_of_their_rails(spec):
    assert (spec.logic_y - spec.grid_offset) % 27 == 0
    clear = (2 if spec.is_compact else 3) * 27
    for y, _ in spec.logic_rails:
        assert all(abs(y - r) >= clear for r, _ in spec.leaf_rails)


def _devices(netlist: str) -> list[str]:
    return [line for line in netlist.splitlines() if line[:1] == "M"]


@pytest.mark.parametrize("spec", [FOUR, FOUR_WIDE, EIGHT, SIXTEEN], ids=lambda spec: spec.cell_name)
def test_pins_and_bitline_netlist(spec):
    """Each row has two transmission gates and two precharge devices."""
    pins = tuple(
        f"{pin}[{row}]"
        for row in range(spec.selects)
        for pin in ("BL", "BLN", "YSEL", "YSELN")
    ) + ("PRECHN", "SAE", "D", "WRENA", "WRENAN", "OE", "OEB", "Q", "VDD", "VSS")
    netlist = sideways_block_netlist(spec, name="block")
    assert io_column_pins(spec) == pins
    assert set(spec.pin_positions) == set(pins)
    assert next(line for line in netlist.splitlines() if line.startswith(".SUBCKT")) == (
        ".SUBCKT block " + " ".join(pins)
    )
    body = _devices(netlist)
    leaves = [line for line in body if line[1].isdigit()]
    expected = []
    for row in range(spec.selects):
        for name, nodes, model in (
            ("NT", f"BL[{row}] YSEL[{row}] SA VSS", "nmos"),
            ("NC", f"BLN[{row}] YSEL[{row}] SAN VSS", "nmos"),
            ("PT", f"SA YSELN[{row}] BL[{row}] VDD", "pmos"),
            ("PC", f"SAN YSELN[{row}] BLN[{row}] VDD", "pmos"),
            ("PPT", f"BL[{row}] PRECHN VDD VDD", "pmos"),
            ("PPC", f"BLN[{row}] PRECHN VDD VDD", "pmos"),
        ):
            expected.append(f"M{row}_{name} {nodes} {model}_rvt nfin=3 l=20n nf=1 m=1")
    assert leaves == expected
    assert len([line for line in body if line.startswith("Msa_")]) == 18
    assert len([line for line in body if line.startswith("Mwd_")]) == 14
    assert len(body) == 6 * spec.selects + 18 + 14 + (16 if spec.compact else 18)
    # D is strictly a gate input (Mwd_NI / Mwd_PI only): zero source/drain connections.
    for line in body:
        _, drain, _, source, *_ = line.split()
        assert drain != "D" and source != "D", line
    assert {line.split()[0] for line in body if line.split()[2] == "D"} == {"Mwd_NI", "Mwd_PI"}


def test_compact_block_changes_only_the_latch_netlist():
    """Compaction preserves the leaves, amplifier and write-driver connectivity."""
    body = _devices(sideways_block_netlist(FOUR, name="b"))
    reference = _devices(sideways_block_netlist(FOUR_WIDE, name="b"))
    assert [d for d in body if not d.startswith("Mol_")] == [d for d in reference if not d.startswith("Mol_")]
    assert len([d for d in body if d.startswith("Mol_")]) == 16


def test_compact_block_puts_the_driver_under_the_amplifier_and_the_latch_beside():
    spec = FOUR
    assert spec.is_compact and not FOUR_WIDE.is_compact and not EIGHT.is_compact
    place = spec.placements
    wd_x, wd_y = place["write_driver"]
    sa_x, sa_y = place["sense_amp"]
    assert wd_x == sa_x and sa_y == wd_y + spec.write_driver.height
    assert spec.logic_top <= spec.height
    # The latch on the leaves' rails, past the logic column's taps and the inner straps over them.
    assert place["output_latch"] == (spec.latch_x, spec.grid_offset)
    assert all(sa_x + spec._compact_logic_width < x < spec.latch_x for x in spec.inner_straps.values())
    assert spec.width == spec.latch_x + 432 <= FOUR_WIDE.width - 750
    with pytest.raises(ValueError, match="4:1 block or taller"):
        SidewaysIoColumnSpec(selects=2, compact=True)


def test_deep_muxes_stack_the_logic_in_one_column():
    """8:1 and up are tall enough for driver, amplifier and latch one above the other."""
    assert not FOUR.stacked and EIGHT.stacked and SIXTEEN.stacked
    for spec in (EIGHT, SIXTEEN):
        place = spec.placements
        xs = {place[k][0] for k in ("write_driver", "sense_amp", "output_latch")}
        assert len(xs) == 1
        ys = [place[k][1] for k in ("write_driver", "sense_amp", "output_latch")]
        assert ys == [spec.logic_y + k * spec.pair_height for k in range(3)]
        assert spec.logic_top <= spec.height
        assert spec.width <= spec.logic_x + spec.output_latch.width + 108
    assert SidewaysIoColumnSpec(selects=8, stack_logic=False).width > EIGHT.width + 1000


def test_rejected_specs():
    with pytest.raises(ValueError, match="even"):
        SidewaysIoColumnSpec(selects=3)
    with pytest.raises(ValueError, match="land at"):
        SidewaysIoColumnSpec(bitline_entry=(190, 83.5))


def test_a_local_ysel_narrows_the_deep_blocks_and_drops_their_ysel_pins():
    for spec, plain, saved in ((EIGHT_LY, EIGHT, 216), (SIXTEEN_LY, SIXTEEN, 540)):
        assert spec.width == plain.width - saved
        pins = set(io_column_pins(spec))
        assert set(spec.pin_positions) == pins
        assert pins == {p for p in io_column_pins(plain) if not p.startswith("YSEL[")}


def test_deep_compact_blocks_stack_all_three_cells_in_one_column():
    """From 8:1 the latch stands on the amplifier's top rail, the leaves' VSS rail at 1093.5 nm."""
    for spec, stacked in ((EIGHT_COLUMN, EIGHT_LY), (SIXTEEN_COLUMN, SIXTEEN_LY)):
        assert spec.compact_column and not FOUR.compact_column
        place = spec.placements
        assert place["output_latch"] == (spec.logic_x, spec.grid_offset + 4 * 270)
        assert spec.logic_top == spec.latch_y  # abutted: one rail
        assert spec.logic_y - spec.grid_offset >= 135  # half a row over the previous block's latch
        assert spec.width == stacked.width + 54
        assert set(spec.pin_positions) == set(io_column_pins(spec))


def test_predecoded_16_to_1_takes_its_selects_once():
    spec = SIXTEEN_PD
    pins = io_column_pins(spec)
    assert set(spec.pin_positions) == set(pins)
    assert not any(p.startswith(("YSEL[", "YSELN[")) for p in pins)
    assert {f"YPA[{k}]" for k in range(4)} | {f"YPB[{k}]" for k in range(4)} <= set(pins)
    assert spec.width == SIXTEEN_COLUMN.width - 108


@pytest.mark.parametrize("spec", [FOUR, EIGHT_COLUMN, SIXTEEN_PD], ids=lambda spec: spec.cell_name)
@pytest.mark.parametrize("gy", [0, 13.5, 30, 45.5])
def test_an_m4_grid_puts_the_compact_blocks_lines_on_its_tracks(spec, gy):
    placed = replace(spec, m4_grid=(6, gy))
    cell = build_sideways_io_column(placed, lib=_library())
    m4 = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())
          for p in cell.get_polygons(by_spec=True)[(40, 0)]]
    # The leaves' M4 is the bitlines' (the array's): every other line is on a track.
    leaves = {round(y, 3) for row in range(spec.selects) for y in spec.bitline_ys(row).values()}
    lines = [box for box in m4 if round((box[1] + box[3]) / 2, 3) not in leaves]
    assert len(lines) == len(_routes_m4(spec)) + 2  # the routes and the driver's two enables
    for x0, y0, x1, y1 in lines:
        assert ((y0 + y1) / 2 - gy) % 48 == 0, (y0, y1)
        assert (x0 - 6) % 24 == 0 and (x1 - 6) % 24 == 0
    assert placed.write_driver.cell_name != spec.write_driver.cell_name


def _routes_m4(spec):
    """The block's own M4 lines: one per route but where a riser meets its stub on M3."""
    return [y for lines in spec.routes.values() for y, xs in lines if len(set(xs)) > 1]


def test_only_the_compact_block_takes_an_m4_grid():
    with pytest.raises(ValueError, match="compact"):
        SidewaysIoColumnSpec(m4_grid=(0, 0))
    assert replace(FOUR, m4_grid=(0, 0)).cell_name == FOUR.cell_name + "_g0x0"


#: Pre-existing gdscheck findings from the 270 nm leaves (half-fin grid_offset),
#: the 270 nm output latch, and unplaced M4 lines (`test_sram6t.KNOWN_TILE_FINDINGS`).
_KNOWN_COMPACT_FINDINGS = frozenset({"FIN.S.1", "M1.S.4", "M2.S.4", "V0.M1.AUX.3", "M4.AUX.1", "M4.AUX.2"})


def _known_block_findings(spec: SidewaysIoColumnSpec, runset_residual) -> frozenset[str]:
    known = set(_KNOWN_COMPACT_FINDINGS)
    if spec.predecode:
        known.add("M4.S.4")  # pre-existing in 16:1 predecoded leaf column
    if not spec.is_compact:
        known |= set(runset_residual(spec.write_driver))
        if spec.stacked:
            known.add("M3.S.4")
            if not spec.local_ysel:
                known.add("ACTIVE.LUP.1")
    return frozenset(known)


@pytest.mark.parametrize("spec", [FOUR, FOUR_WIDE, EIGHT, SIXTEEN, EIGHT_LY, SIXTEEN_LY, EIGHT_COLUMN, SIXTEEN_COLUMN,
                                  SIXTEEN_PD], ids=lambda spec: spec.cell_name)
def test_block_is_drc_clean(spec, asap7_drc, runset_residual):
    library = _library()
    cell = build_sideways_io_column(spec, lib=library)
    found = set(asap7_drc(library, cell, tag="block"))
    assert found <= _known_block_findings(spec, runset_residual)
    if spec.is_compact:
        placed = replace(spec, m4_grid=(0, 12))
        lib_g = _library()
        cell_g = build_sideways_io_column(placed, lib=lib_g)
        found_g = set(asap7_drc(lib_g, cell_g, tag="block_grid"))
        assert found_g <= _known_block_findings(spec, runset_residual) - {"M4.AUX.1", "M4.AUX.2"}


def test_stacked_blocks_are_drc_clean(asap7_drc):
    library = _library()
    block = build_sideways_io_column(FOUR, lib=library, draw_pin_labels=False)
    top = library.new_cell("stack")
    for b in range(3):
        top.add(gdspy.CellReference(block, origin=(0, b * FOUR.height)))
    assert set(asap7_drc(library, top, tag="stack")) <= _KNOWN_COMPACT_FINDINGS


@pytest.mark.parametrize("spec", [FOUR, FOUR_WIDE, EIGHT, SIXTEEN, EIGHT_LY, SIXTEEN_LY, EIGHT_COLUMN, SIXTEEN_COLUMN,
                                  SIXTEEN_PD], ids=lambda spec: spec.cell_name)
def test_block_matches_its_flat_unit_fin_reference(spec, tmp_path: Path, require_klayout):
    library = _library()
    cell = build_sideways_io_column(spec, lib=library)
    gds = tmp_path / "block.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(render_io_column_lvs_schematic(spec, cell_name=cell.name))  # pyright: ignore[reportArgumentType]
    result = run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name,
                     tie_bodies=True, flat=True, timeout=1800)  # fmt: skip
    assert result.matched


def test_swapped_selects_do_not_match(tmp_path: Path, require_klayout):
    """YSEL[1] and YSEL[2] exchanged in the reference fails: each leaf's select is checked."""
    spec = FOUR
    library = _library()
    cell = build_sideways_io_column(spec, lib=library)
    gds = tmp_path / "block.gds"
    library.write_gds(str(gds))
    swapped = []
    for line in render_io_column_lvs_schematic(spec, cell_name=cell.name).splitlines():  # pyright: ignore[reportArgumentType]
        if line.startswith("M"):
            line = line.replace(" YSEL[1] ", " YSELX ").replace(" YSEL[2] ", " YSEL[1] ").replace(" YSELX ", " YSEL[2] ")
        swapped.append(line)
    reference = tmp_path / "reference.spice"
    reference.write_text("\n".join(swapped) + "\n")
    assert not run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name,
                       tie_bodies=True, flat=True, timeout=1800).matched  # fmt: skip


def test_stacked_blocks_keep_their_sense_lines_apart(tmp_path: Path, require_klayout):
    """Three blocks abutted: selects, precharge and supplies join; every bit's own nets stay its own."""
    spec, blocks = FOUR, 3
    library = _library()
    block = build_sideways_io_column(spec, lib=library, draw_pin_labels=False)
    top = library.new_cell("stack")
    pins = io_column_pins(spec)  # pyright: ignore[reportArgumentType]
    shared = {"VDD", "VSS", "PRECHN"} | {f"{p}[{i}]" for p in ("YSEL", "YSELN") for i in range(4)}
    for b in range(blocks):
        top.add(gdspy.CellReference(block, origin=(0, b * spec.height)))
        for pin, (metal, (x, y)) in spec.pin_positions.items():
            if pin in shared and b:
                continue
            label(top, pin if pin in shared else f"B{b}_{pin}", metal, (x, y + b * spec.height))
    gds = tmp_path / "stack.gds"
    library.write_gds(str(gds))

    def rename(token: str, b: int) -> str:
        return token if token in shared else f"B{b}_{token}"

    one = render_io_column_lvs_schematic(spec, cell_name="one").splitlines()  # pyright: ignore[reportArgumentType]
    devices = [line.split() for line in one if line.startswith("M")]
    lines = [" ".join([f"MB{b}_{t[0][1:]}", *(rename(n, b) for n in t[1:4]), t[4], *t[5:]])
             for b in range(blocks) for t in devices]  # fmt: skip
    ports = sorted(shared) + [f"B{b}_{p}" for b in range(blocks) for p in pins if p not in shared]
    reference = tmp_path / "reference.spice"
    reference.write_text(f".SUBCKT stack {' '.join(ports)}\n" + "\n".join(lines) + "\n.ENDS stack\n.END\n")
    assert run_lvs(gds, reference, tmp_path / "lvs", cell_name="stack",
                   tie_bodies=True, flat=True, timeout=3000).matched  # fmt: skip
