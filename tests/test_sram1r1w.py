"""The 1R1W column: its 8T cells, their array, the role-cut IO blocks.

Needs gdstk.  DRC, LVS and the transient bench also need gdscheck, KLayout and
ngspice.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

gdstk = pytest.importorskip("gdstk")

from chipforge_asap7.devices.io_column import (
    IoColumnSpec,
    block_netlist,
    build_io_column,
    io_column_pins,
)
from chipforge_asap7.sram1r1w.array import (
    MUX_ROWS,
    build_array,
    default_tap_pitch,
    slot_layout,
)
from chipforge_asap7.sram1r1w.cells import (
    BITCELL,
    BITCELL_MIRRORED,
    BITCELL_MIRRORED_END,
    TAP,
    build_cell_library,
)
from chipforge_asap7.sram1r1w.column import (
    ColumnSpec,
    build_column,
    column_netlist,
    column_pins,
    io_specs,
)
from chipforge_asap7.sram1r1w.column_bench import (
    DEFAULT_SEQUENCE,
    BenchTiming,
    _schedule,
    spice_netlist,
)


@pytest.fixture(scope="module")
def cells():
    return build_cell_library()


# ── Cells and array ──────────────────────────────────────────────────────────
#: `_geometry_digest` of each master as OpenFinRAM generated it
#: (``generate_asap7_8t_bitcell.py``, library digests 578ead3a, 81ce6ffc and
#: 7c0b2710).  The macros' Liberty tables, DRC and LVS were taken on this
#: geometry: a changed digest means they need taking again.
CELL_DIGESTS = {
    "sram_cell_8t": "be72909655f0393bc1691fce37e2e4c7f23e53465a0fd887dc5bc91960c05da8",
    "sram_cell_8t_b": "400434889f8d4726d52a2322f02e9b20e90ed367ac7e9cd028ea36d6ff0b14e2",
    "sram_cell_8t_b_end": "61294dfcb5dd650969b16474a1608ba9c0a7de99f22c69001dd4dd1cb02dbc68",
    "tapcell_sram_8t": "0f8b15d698bcf29ab2f19aa5784150383fd5f87af0290ea593be14fc6a2033a3",
    "dummy_topbot_8t_v1": "e2d4cc1cfa964632991bd899bd48ed8b153cae01d44da1f109770b92797dbd45",
    "dummy_topbot_8t_v2": "d78667eceff20ffc268d39a1d2496f699e253b0665703cf22ab57b9056585d8c",
    "FILLER_BLANK_8t": "c4a247acd2f38d2d2c747a4e73ee4637d10109f33118d0686e6152aa691f349e",
    "FILLER_cgedge_8t": "28403187a5bc9a924d09642d10b0ea5d0d74551756eec2ee20c80884cc3444ef",
}


def _geometry_digest(cell) -> str:
    """SHA-256 of a cell's own polygons, labels and references at 0.01 nm, in
    any record order."""

    def q(point) -> list[int]:
        return [round(float(v) * 1e5) for v in point]

    records = [
        *(["P", p.layer, p.datatype, [q(xy) for xy in p.points]] for p in cell.polygons),
        *(["L", lb.text, lb.layer, lb.texttype, q(lb.origin)] for lb in cell.labels),
        *(["R", r.cell.name, q(r.origin), round(r.rotation, 9), bool(r.x_reflection)] for r in cell.references),
    ]
    return hashlib.sha256(json.dumps(sorted(records, key=json.dumps)).encode()).hexdigest()


def test_the_cells_are_the_geometry_the_macros_were_characterized_on():
    cells = build_cell_library()
    assert cells.width == pytest.approx(0.108)
    assert cells.height == pytest.approx(0.594)
    assert {name: _geometry_digest(cell) for name, cell in cells.cells.items()} == CELL_DIGESTS
    assert {cell.name for cell in cells.library.cells} == set(CELL_DIGESTS)


def test_the_cells_are_drawn_without_reading_a_file(tmp_path: Path, monkeypatch):
    """They used to come from an OpenFinRAM checkout's GDS (``OPENFINRAM_ROOT``)."""
    monkeypatch.setenv("OPENFINRAM_ROOT", str(tmp_path / "missing"))
    monkeypatch.setattr(gdstk, "read_gds", lambda *_, **__: pytest.fail("a GDS file was read"))
    assert set(build_cell_library().cells) == set(CELL_DIGESTS)


@pytest.mark.parametrize("name", [BITCELL, BITCELL_MIRRORED, BITCELL_MIRRORED_END])
def test_each_bitcell_master_is_the_dual_port_8t_cell(cells, name):
    """On the fin, gate and M4/M5 grids, and extracted: two cross-coupled
    inverters and an access pair on each port, all of the netlist's fins."""
    from chipforge_asap7.verification.connectivity import verify_rules
    from chipforge_asap7.verification.sram import verify_topology

    verify_rules(cells.cells[name])
    verify_topology(cells.cells[name])


def test_mirrored_neighbours_land_wlb_on_different_tracks(cells):
    from chipforge_asap7.verification.sram import wlb_landing_tracks

    upright, mirrored, end = (
        wlb_landing_tracks(cells.cells[n]) for n in (BITCELL, BITCELL_MIRRORED, BITCELL_MIRRORED_END)
    )
    assert upright == {-0.132, 0.396} and mirrored == end == {0.012, 0.300}


def test_the_tap_and_the_caps_hold_no_device_and_pass_the_row_through(cells):
    from chipforge_asap7.layout.transform import topbot_name
    from chipforge_asap7.verification.connectivity import verify_tap_rules
    from chipforge_asap7.verification.sram import (
        verify_cap_topology,
        verify_tap_topology,
    )

    verify_tap_rules(cells.tap)
    verify_tap_topology(cells.cells[TAP], cells.bitcell)
    for mirror_y in (False, True):
        verify_cap_topology(cells.cells[topbot_name(mirror_y=mirror_y)], "col")


def test_the_cells_and_their_array_are_drc_clean(tmp_path: Path, external_tool):
    """Bitcells, caps and an array without taps have no finding.  With taps,
    the only ones are the taps' gate ends on the array's open top and bottom,
    which a macro's band and its stacks' ends close."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.layout.transform import topbot_name
    from chipforge_asap7.verification.drc import drc_counts, run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = build_cell_library()
    untapped, tapped = (build_array(cells.library, cells, 8, pitch).name for pitch in (0, 4))
    gds = tmp_path / "cells.gds"
    cells.library.write_gds(str(gds))
    caps = (topbot_name(), topbot_name(mirror_y=True))
    for name in (BITCELL, BITCELL_MIRRORED, BITCELL_MIRRORED_END, *caps, untapped):
        findings = run_drc(gds, tmp_path / name, cell_name=name)
        assert not findings, (name, dict(drc_counts(findings)))
    findings = run_drc(gds, tmp_path / tapped, cell_name=tapped)
    assert {(f.category, round(f.bbox[1], 1)) for f in findings} == {("GATE.S.3", -13.8), ("GATE.S.3", 2389.8)}


@pytest.mark.parametrize(
    ("wordlines", "pitch", "slots", "taps"),
    [(4, 4, 6, [4]), (32, 16, 36, [16, 34]), (6, 2, 12, [2, 6, 10]), (8, 0, 8, [])],
)
def test_taps_follow_every_pitch_cells(wordlines, pitch, slots, taps):
    total, cell_slots, tap_slots = slot_layout(wordlines, pitch)
    assert (total, tap_slots) == (slots, taps)
    assert len(cell_slots) == wordlines
    assert not set(cell_slots) & {t + d for t in tap_slots for d in (0, 1)}


def test_the_default_tap_pitch_divides_the_row():
    assert [default_tap_pitch(w) for w in (4, 24, 32, 64, 100)] == [4, 8, 16, 16, 4]
    with pytest.raises(ValueError, match="does not divide"):
        slot_layout(12, 8)


def test_the_array_is_four_rows_of_one_bitline_set_each(cells):
    lib = gdstk.Library(unit=1e-6, precision=2.5e-10)
    for cell in cells.library.cells:
        lib.add(cell)
    library = replace(cells, library=lib)
    array = build_array(lib, library, 32)
    texts = {label.text for label in array.labels}
    assert {f"WLA[{i}]" for i in range(32)} <= texts
    assert {f"BLB[{r}]" for r in range(MUX_ROWS)} <= texts
    boundary = next(p for p in array.polygons if p.layer == 100).bounding_box()
    assert boundary[1][0] == pytest.approx(36 * 0.108)
    assert boundary[1][1] == pytest.approx(MUX_ROWS * 0.594)


# ── IO blocks ────────────────────────────────────────────────────────────────
def test_the_write_block_keeps_only_the_driver_and_the_read_block_the_sensing(cells):
    specs = io_specs(cells)
    assert specs["write"].cells == ("write_driver",)
    assert specs["read"].cells == ("sense_amp", "output_latch")
    write_pins, read_pins = (set(io_column_pins(specs[r])) for r in ("write", "read"))
    assert {"D", "WRENA", "WRENAN"} <= write_pins
    assert not {"SAE", "OE", "OEB", "Q"} & write_pins
    assert {"SAE", "OE", "OEB", "Q"} <= read_pins
    assert not {"D", "WRENA", "WRENAN"} & read_pins
    assert "Msa_" not in block_netlist(specs["write"])
    assert "Mwd_" not in block_netlist(specs["read"])


def test_a_role_cut_block_is_narrower():
    import gdspy

    widths = {}
    for role in ("read_write", "read", "write"):
        library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
        gdspy.current_library = library
        cell = build_io_column(IoColumnSpec(role=role), lib=library)
        (x0, _), (x1, _) = cell.get_bounding_box()
        widths[role] = x1 - x0
    assert widths["write"] < widths["read"] <= widths["read_write"]


def test_a_two_sided_block_must_read_and_write():
    from chipforge_asap7.devices import BitlineMuxSpec

    with pytest.raises(ValueError):
        IoColumnSpec(
            mux=BitlineMuxSpec(rows=2, bitline_layer="M4"), two_sided=True, role="read"
        )


# ── Column ───────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def column32(cells):
    spec = ColumnSpec(32)
    return spec, build_column(cells, spec), column_netlist(cells, spec)


def test_the_column_exposes_each_port_and_nothing_internal(column32):
    spec, column, _ = column32
    texts = {label.text for label in column.labels}
    assert texts == set(column_pins(spec))


def test_the_column_netlist_has_every_cell_and_both_blocks(column32):
    spec, _, cdl = column32
    assert sum(line.startswith("Xcell_") for line in cdl.splitlines()) == spec.words
    header = next(
        line for line in cdl.splitlines() if line.startswith(f".SUBCKT {spec.name}")
    )
    assert header.split()[2:] == column_pins(spec)
    assert "Xwrite " in cdl and "Xread " in cdl


def test_the_bench_netlist_is_osdi_instances_without_brackets(column32):
    _, _, cdl = column32
    netlist, models = spice_netlist(cdl)
    assert models == {"nmos_sram", "pmos_sram", "nmos_rvt", "pmos_rvt"}
    assert "[" not in netlist
    assert not [line for line in netlist.splitlines() if line.startswith("M")]
    assert "Nwd_NI wd_dn d vss vss nmos_rvt L=20n NFIN=3 NF=1" in netlist


def test_the_schedule_overlaps_nothing_it_should_not(column32):
    spec, _, _ = column32
    steps = _schedule(spec, DEFAULT_SEQUENCE, BenchTiming())
    # Each select and its complement always disagree, and SAE only rises once
    # the read precharge is off.
    for k in range(MUX_ROWS):
        for port in ("w", "r"):
            assert [t for t, _ in steps[f"{port}ysel[{k}]"]] == [
                t for t, _ in steps[f"{port}yseln[{k}]"]
            ]
    assert steps["wprechn"][0] == (0.0, 0)


@pytest.mark.slow
def test_the_column_is_drc_clean_but_for_known_findings(
    column32, cells, tmp_path, external_tool
):
    """Only the IO cells' tip-to-side findings (redraw pending), M4 grid, and
    the taps' gate ends on the open top and bottom, which a macro's dummy end
    rows close."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    _, column, _ = column32
    gds = tmp_path / "column.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=column.name)
    assert {f.category for f in findings} <= {
        "M1.S.2", "M2.S.2", "M4.AUX.1", "M4.AUX.2", "GATE.S.3",
    }  # fmt: skip
    edge = {round(f.bbox[1], 1) for f in findings if f.category == "GATE.S.3"}
    assert edge <= {-13.8, 2389.8}


@pytest.mark.slow
def test_the_column_reads_and_writes_without_disturbing_a_cell(
    tmp_path: Path, external_tool
):
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram1r1w.column_bench import run_bench

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(tmp_path)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    result = run_bench(ColumnSpec(8), CORNERS["typical"], osdi, tmp_path / "bench")
    assert result.passed, result
    assert result.hold_margin_mv > 300


@pytest.mark.parametrize("role", ["write", "read"])
def test_each_role_block_matches_its_flat_unit_fin_reference(
    role, cells, tmp_path: Path, require_klayout
):
    import gdspy

    from chipforge_asap7.verification.lvs import render_io_column_lvs_schematic, run_lvs

    spec = io_specs(cells)[role]
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    cell = build_io_column(spec, lib=library)
    gds = tmp_path / "block.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(render_io_column_lvs_schematic(spec, cell_name=cell.name))
    result = run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=cell.name, tie_bodies=True, flat=True,
        timeout=1800,
    )  # fmt: skip
    assert result.matched
    fins = spec.mux.selects * sum(f for *_, f in spec.mux.devices) + sum(
        sum(f for *_, f in getattr(spec, part).devices) for part in spec.cells
    )
    assert result.extracted_netlist.read_text().count("M$") == fins


@pytest.mark.parametrize("replica_row", [None, 0])
def test_a_column_matches_its_netlist(tmp_path: Path, require_klayout, replica_row):
    """Four wordlines: KLayout's compare slows steeply with more identical cells.
    A replica row's cells match the bitcell with ``QB`` on VDD."""
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = build_cell_library()
    spec = ColumnSpec(4, replica_row=replica_row)
    column = build_column(cells, spec)
    gds = tmp_path / "column.gds"
    cells.library.write_gds(str(gds))
    cdl = tmp_path / "column.cdl"
    cdl.write_text(column_netlist(cells, spec))
    flatten = ("sram_cell_*", "tapcell_*", "FILLER_*", "dummy_*", "*__row", "sramcol_*",
               "array_*", "col_cap_*", "blmux_*", "sarow_*", "wrdrv_*", "outlatch_*",
               "filler_fin_*", "tap_fin_*")  # fmt: skip
    result = run_hierarchical_lvs(
        gds, cdl, tmp_path / "lvs", cell_name=column.name, flatten_circuits=flatten
    )
    assert result.matched, result.failing


# ── Periphery rows ───────────────────────────────────────────────────────────
def _row_name(row) -> str:
    return getattr(row, "cell_name", None) or row.name


def _macro_rows():
    """Every distinct row of the default macro, and the wide select row of a
    32-bit one (12-finger buffers)."""
    from chipforge_asap7.devices.rom_latch import RomAddressLatchRowSpec
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    spec = MacroSpec()
    rows = [
        *spec.controllers.values(),
        *spec.select_rows.values(),
        *spec.rank_rows.values(),
        spec.literals,
        *(RomAddressLatchRowSpec(latches=len(chunk)) for chunks in spec.access_latches.values() for chunk in chunks),
        RomAddressLatchRowSpec(latches=2),
        MacroSpec(32, 28).controllers["R"],
        MacroSpec(bits=32).select_rows["W"],
    ]
    return list({_row_name(row): row for row in rows}.values())


def _build_row(row, library):
    from chipforge_asap7.devices.gate_row import GateRowSpec, build_gate_row
    from chipforge_asap7.devices.rom_latch import build_rom_address_latch_row

    if isinstance(row, GateRowSpec):
        return build_gate_row(row, lib=library)
    return build_rom_address_latch_row(row, lib=library)


@pytest.mark.parametrize("row", _macro_rows(), ids=_row_name)
def test_each_periphery_row_is_drc_clean_terminated(row, asap7_drc):
    import gdspy

    from chipforge_asap7.devices.row_support import RowSupportSpec, build_row_support

    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    cell = _build_row(row, library)
    support = {
        kind: build_row_support(RowSupportSpec(stack=row.stack, kind=kind), lib=library)
        for kind in ("filler", "tap")
    }
    top = library.new_cell("terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        part = cell if item == "row" else support[item]
        top.add(gdspy.CellReference(part, origin=(cursor, 0)))
        cursor += row.width if item == "row" else part.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag="terminated") == []


@pytest.mark.parametrize("row", _macro_rows(), ids=_row_name)
def test_each_periphery_row_matches_its_reference(row, tmp_path: Path, require_klayout):
    import gdspy

    from chipforge_asap7.verification.lvs import run_lvs

    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    _build_row(row, library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(row.lvs_reference())
    result = run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=_row_name(row), tie_bodies=True
    )
    assert result.matched
    assert result.extracted_netlist.read_text().count("M$") == sum(
        d[5] for d in row.devices
    )


# ── Wordline driver strips ───────────────────────────────────────────────────
def _stack(wordlines: int = 32):
    from chipforge_asap7.layout.transform import edge_boundary
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.sram1r1w.strips import build_strip_pair

    cells = build_cell_library()
    column = build_column(cells, ColumnSpec(wordlines))
    spec = MacroSpec(wordlines).slice
    pair = build_strip_pair(cells, column, spec)
    top = cells.library.new_cell("stack")
    top.add(
        gdstk.Reference(column), gdstk.Reference(pair, (0, -edge_boundary(pair)[3]))
    )
    return cells, column, pair, spec, top


def test_the_strips_drive_every_wordline_from_below():
    _, column, pair, _, _ = _stack()
    ours = {lb.text: lb for lb in pair.labels if lb.text.startswith(("WWL", "RWL"))}
    theirs = {lb.text: lb for lb in column.labels if lb.text.startswith(("WWL", "RWL"))}
    assert set(ours) == set(theirs)
    for name, label in ours.items():
        assert label.layer == theirs[name].layer
        assert float(label.origin[0]) == pytest.approx(float(theirs[name].origin[0]))


def test_the_strip_pair_takes_its_decode_from_its_bottom_and_right_edges():
    """Both ports' SELs come up from the pair's bottom, where the PS rank
    stands, port B's on M3 and port A's on an M5 track; each strip's B lines
    are M4 rails on tracks, out at the pair's right end."""
    from chipforge_asap7.layout.transform import edge_boundary

    _, _, pair, _, _ = _stack()
    _, _, x1, top = edge_boundary(pair)
    pins = {lb.text: lb for lb in pair.labels}
    for k in range(8):
        a, b = pins[f"SEL_A[{k}]"], pins[f"SEL_B[{k}]"]
        assert (a.layer, b.layer) == (50, 30)
        assert float(a.origin[1]) < 0.01 and float(b.origin[1]) < 0.01
        assert round((float(a.origin[0]) - 0.012) * 1000) % 48 == 0
    for port in "AB":
        for j in range(4):
            rail = pins[f"B_{port}[{j}]"]
            assert rail.layer == 40
            assert float(rail.origin[0]) == pytest.approx(x1 - 0.010)
            assert round((float(rail.origin[1]) - top - 0.012) * 1000) % 48 == 0


def test_the_strip_pair_matches_its_netlist(tmp_path: Path, require_klayout):
    from chipforge_asap7.sram1r1w.strips import strip_pair_netlist
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells, _, pair, spec, _ = _stack()
    gds, cdl = tmp_path / "strips.gds", tmp_path / "strips.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(strip_pair_netlist(spec, 32, pair.name))
    flatten = ("wl_slice_*", "wl_strip_*", "wl_via*", "nand_fin*", "inv_fin*", "*__nand",
               "*__inv", "*__drv", "tap_fin*", "filler_fin*")  # fmt: skip
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=pair.name,
                                  flatten_circuits=flatten)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.slow
def test_the_strips_add_no_drc_finding_under_a_column(tmp_path: Path, external_tool):
    """Abutted, the pair closes the taps' gate ends on the column's bottom and
    adds nothing: what is left is the column's own (its IO cells', and the
    open top edge's gate ends)."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells, *_, top = _stack()
    gds = tmp_path / "stack.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=top.name)
    assert {f.category for f in findings} <= {
        "M1.S.2", "M2.S.2", "M4.AUX.1", "M4.AUX.2", "GATE.S.3",
    }  # fmt: skip
    assert {round(f.bbox[1], 1) for f in findings if f.category == "GATE.S.3"} == {
        2389.8
    }
    assert all(f.bbox[1] >= 0 for f in findings if f.category.startswith("M4"))


# ── Wordline core: both halves' strip pairs and the PS rank ─────────────────
CORE_FLATTEN = ("wl_slice_*", "wl_strip_*", "wl_strips_*", "wl_via*", "nand_fin*",
                "inv_fin*", "*__nand", "*__inv", "*__drv", "tap_fin*", "filler_fin*",
                "sram1r1w_rank_*")  # fmt: skip


def test_the_rank_lines_each_read_ps_under_its_slices_sel():
    from chipforge_asap7.sram1r1w.band import build_wordline_core
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    core = build_wordline_core(MacroSpec(32, 2), build_cell_library())
    read = core.band.rows["R"]
    sel = sorted(
        float(lb.origin[0]) for lb in core.pair.labels if lb.text.startswith("SEL_B")
    )
    x_left = float(core.pair.bounding_box()[0][0])
    outs = [
        x_left + read.out_x(g) / 1000 for g in read.gates if g.out.startswith("RPS[")
    ]
    assert outs == pytest.approx(sel)


#: A VDD-edged slice and, from 32 bits, a VSS-edged one: rank rows the other
#: way up, 324 nm bands, and their n-wells tapped only by the rows' own taps.
CORE_SIZES = [(32, 2), pytest.param(32, 32, marks=pytest.mark.slow)]


@pytest.mark.parametrize(("wordlines", "bits"), CORE_SIZES)
def test_the_wordline_core_matches_its_netlist(
    tmp_path: Path, require_klayout, wordlines, bits
):
    """Each PS line reaches its slice in both halves: the read's on M3, the
    write's on M5, through the band."""
    from chipforge_asap7.sram1r1w.band import build_wordline_core
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = build_cell_library()
    core = build_wordline_core(MacroSpec(wordlines, bits), cells)
    gds, cdl = tmp_path / "core.gds", tmp_path / "core.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(core.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=core.cell.name,
                                  flatten_circuits=CORE_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.slow
@pytest.mark.parametrize(("wordlines", "bits"), [(32, 2), (32, 32)])
def test_the_wordline_core_adds_no_drc_finding_between_two_columns(
    tmp_path: Path, external_tool, wordlines, bits
):
    """A column on the upper pair and one, mirrored, under the lower: what is
    left is the columns' own (their IO cells', and their open edges' gate
    ends), none in the core."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.layout.transform import edge_boundary
    from chipforge_asap7.sram1r1w.band import build_wordline_core
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = build_cell_library()
    core = build_wordline_core(MacroSpec(wordlines, bits), cells)
    column = core.column
    _, bottom, _, top = edge_boundary(core.cell)
    tile = cells.library.new_cell("tile")
    tile.add(
        gdstk.Reference(core.cell),
        gdstk.Reference(column, (0, top)),
        gdstk.Reference(column, (0, bottom), x_reflection=True),
    )
    gds = tmp_path / "tile.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name="tile")
    assert {f.category for f in findings} <= {
        "M1.S.2", "M2.S.2", "M4.AUX.1", "M4.AUX.2", "GATE.S.3",
    }  # fmt: skip
    assert not [f for f in findings if bottom * 1000 - 1 <= f.bbox[1] <= top * 1000 + 1]


def _settle(devices, inputs):
    """Every net static CMOS `devices` drive from `inputs` (net -> 0/1), switch level."""
    values = {"VDD": 1, "VSS": 0, **inputs}
    by_net = {}
    for d in devices:
        for net in (d.drain, d.source):
            by_net.setdefault(net, []).append(d)

    def reaches(net, rail, kind, seen):
        if net == rail:
            return True
        seen.add(net)
        for d in by_net.get(net, ()):
            on = values.get(d.gate) == (1 if kind == "n" else 0)
            other = d.source if d.drain == net else d.drain
            if d.model.startswith(kind + "mos") and on and other not in seen and reaches(other, rail, kind, seen):
                return True
        return False

    for _ in range(64):
        changed = False
        for net in by_net:
            if net in values:
                continue
            up, down = reaches(net, "VDD", "p", set()), reaches(net, "VSS", "n", set())
            if up != down:
                values[net], changed = int(up), True
        if not changed:
            return values
    raise AssertionError("the logic did not settle")


@pytest.mark.parametrize("wordlines", [8, 32, 128, 256])
@pytest.mark.parametrize("port", ["W", "R"])
def test_each_decoder_selects_one_row_and_one_wordline(port, wordlines):
    """Switch level, from the latched address: one select row, one wordline
    in each half, and none without the enable."""
    from chipforge_asap7.sram1r1w.periphery import MacroSpec, decode_devices

    spec = MacroSpec(wordlines=wordlines)
    select = "wysel" if port == "W" else "rysel"
    wordline = "WWL" if port == "W" else "RWL"
    enable = "WEN" if port == "W" else "REN"
    devices = decode_devices(spec, port)
    step = max(1, spec.words // 64)
    for address in [*range(0, spec.words, step), spec.words - 1]:
        for on in (0, 1):
            latched = {}
            for k in range(spec.address_bits):
                latched[f"{port}AL<{k}>"] = address >> k & 1
                latched[f"{port}ALN<{k}>"] = 1 - (address >> k & 1)
            v = _settle(devices, {enable: on, **latched})
            row, slot = address & 3, address >> 2
            for k in range(4):
                assert v[f"{select}[{k}]"] == (k == row), (address, k)
                assert v[f"{select}n[{k}]"] == (k != row), (address, k)
            for half in ("U", "L"):
                lines = [i for i in range(wordlines) if v[f"{wordline}{half}[{i}]"]]
                assert lines == ([slot] if on else []), (address, on, half)


@pytest.mark.slow
def test_the_access_latches_hold_within_the_liberty(tmp_path: Path, external_tool):
    """The hold bench at 64x2, typical: each port's latches ignore a change
    the Liberty's hold after CLK rises, and LCK rises well before PRECHN.
    The bench has no wires, so it also stays within its own 128x28 anchor."""
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram1r1w.macro_bench import run_hold_bench
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.sram1r1w.views import CORNERS as TIMING
    from chipforge_asap7.sram1r1w.views import estimate_timing

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(tmp_path)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    spec = MacroSpec(16, 2)
    liberty = estimate_timing(spec, "tt").hold_ps
    result = run_hold_bench(spec, CORNERS["typical"], osdi, tmp_path / "hold")
    for port, pin in (("W", "WADDR"), ("R", "RADDR")):
        assert result.hold_ps[port] <= min(TIMING["tt"].hold, liberty[pin]), result
        assert result.lck_ps[port] < result.prechn_ps[port] - 20, result


@pytest.mark.parametrize(("wordlines", "bits"), [(16, 2), (32, 28)])
def test_the_access_latches_close_one_gate_after_clkb(wordlines, bits):
    """Each port's address and ``DIN`` latches are clocked on its ``LCK``, not
    its ``PRECHN``: closed (high) while ``CLKB`` is low (``CLK`` high, the
    port enabled) or the precharge is off (``PN`` low), switch level."""
    from chipforge_asap7.sram1r1w.periphery import (
        LATCH_CLOCKS,
        MacroSpec,
        macro_devices,
    )

    spec = MacroSpec(wordlines, bits)
    devices = macro_devices(spec)
    clocks = {d.gate for d in devices if re.match(r"M(DL|W|R|DU)A\d+_M(PT|NF|PC|NC)", d.name)}
    assert clocks == {"wlck", "rlck"} == set(LATCH_CLOCKS.values())
    for port, lck in (("W", "wlck"), ("R", "rlck")):
        gate = [d for d in devices if re.match(rf"MC{port}_M[NP]_LCK_\d+$", d.name)]
        clkb, pn = f"C{port}_CLKB", f"C{port}_PN"
        assert {d.gate for d in gate} == {clkb, pn}
        for a in (0, 1):
            for b in (0, 1):
                assert _settle(gate, {clkb: a, pn: b})[lck] == 1 - (a & b), (port, a, b)


# ── The macro: band, stacks, supply straps, and its views ───────────────────
MACRO_FLATTEN = ("sram_cell_*", "*tap*", "*filler*", "*FILLER*", "*__row", "*__leaf*", "*_core", "*__nand",
                 "*__inv", "*__drv", "nand_fin*", "inv_fin*", "wl_via*", "row_support*", "*slice*",
                 "io1r1w_*", "array_*", "cap_*", "*edge*")  # fmt: skip
COLUMN_FLATTEN = ("sram_cell_*", "*tap*", "*filler*", "*FILLER*", "*__row", "*__leaf*", "io1r1w_*", "array_*",
                  "cap_*", "col_cap_*", "*edge*", "row_*")  # fmt: skip


@pytest.fixture(scope="module")
def macro32x4():
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    spec = MacroSpec(32, 4)
    cells = build_cell_library()
    return spec, cells, build_macro(spec, cells)


def test_both_outer_rails_join_the_macro_supplies_in_metal(macro32x4):
    """LVS joins like-named supply labels even on an isolated end rail."""
    from chipforge_asap7.verification.connectivity import MetalGraph

    _, _, macro = macro32x4
    flat = macro.cell.copy("flat_supplies", deep_copy=True).flatten()
    graph = MetalGraph(flat)
    vdd, vss = (
        {graph.label_root(label) for label in flat.labels if label.text == net}
        for net in ("VDD", "VSS")
    )
    assert len(vdd) == len(vss) == 1
    assert vdd.isdisjoint(vss)


def test_the_macro_keeps_its_shapes_inside_its_boundary(macro32x4):
    """But for the columns' own M2 supply pad, 1 nm past the left edge."""
    from chipforge_asap7.layout.transform import edge_boundary

    _, _, macro = macro32x4
    x0, y0, x1, y1 = edge_boundary(macro.cell)
    (a, b), (c, d) = macro.cell.bounding_box()
    assert a >= x0 - 0.0011 and b >= y0 - 1e-6 and c <= x1 + 1e-6 and d <= y1 + 1e-6
    assert (x1 - x0, y1 - y0) == pytest.approx((macro.width, macro.height))


def test_the_lef_has_each_pin_once_and_every_signal_pin_at_the_right_edge(macro32x4):
    import re

    from chipforge_asap7.sram1r1w.views import flow_name, macro_lef

    spec, _, macro = macro32x4
    lef = macro_lef(spec, macro)
    pins = re.findall(r"^  PIN (\S+)$", lef, re.MULTILINE)
    assert pins == [flow_name(p) for p in macro.pins]
    size = re.search(r"SIZE (\S+) BY (\S+) ;", lef)
    assert (float(size[1]), float(size[2])) == pytest.approx((macro.width, macro.height), abs=1e-3)
    for block in re.findall(r"  PIN (\S+)\n(.*?)  END \1", lef, re.DOTALL):
        name, body = block
        rects = [tuple(map(float, r)) for r in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", body)]
        assert rects, name
        if name in ("VDD", "VSS"):
            assert len(rects) == 2 and all(r[3] - r[1] == pytest.approx(macro.height, abs=0.1) for r in rects)
        else:  # a stub at the edge, reached from outside (views.PIN_DEPTH)
            assert len(rects) == 1 and "LAYER M4" in body, name
            assert rects[0][0] == pytest.approx(macro.width - 0.024, abs=1e-4), name
            assert rects[0][2] == pytest.approx(macro.width, abs=1e-4), name


def test_the_liberty_times_every_pin(macro32x4):
    from chipforge_asap7.sram1r1w.views import CORNERS, macro_liberty

    spec, _, macro = macro32x4
    for corner in CORNERS:
        lib = macro_liberty(spec, corner, macro.width * macro.height)
        assert lib.count("{") == lib.count("}")
        assert lib.count("timing_type : rising_edge;") == spec.bits
        assert lib.count("timing_type : setup_rising;") == 2 + 2 * spec.address_bits + spec.bits


@pytest.mark.slow
@pytest.mark.parametrize(("wordlines", "bits"), [(16, 20), (32, 32), (64, 64), (256, 32)])
def test_the_macro_is_drc_clean_but_for_its_io_cells(tmp_path: Path, external_tool, wordlines, bits):
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = build_cell_library()
    macro = build_macro(MacroSpec(wordlines, bits), cells)
    gds = tmp_path / "macro.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=macro.cell.name)
    assert {f.category for f in findings} <= {"M1.S.2", "M2.S.2"}


@pytest.mark.parametrize(("wordlines", "bits"), [(16, 2), (16, 28), (32, 2), (32, 16), (32, 20), (32, 28)])
def test_every_slice_tops_out_on_vss(wordlines, bits):
    """The strip pairs' outer rails are the slice's top rail, and the column IO
    blocks abutting the band carry VSS on the rail they share with it."""
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    rows = MacroSpec(wordlines, bits).slice.inverter.rows
    assert MacroSpec(wordlines, bits).slice.rails[-1][1] == "VSS" and len(rows) % 2 == 0


def _cut_floating_column_edges(src: Path, dst: Path) -> None:
    """`src`, but for its deviceless, contactless poly: a GCUT over each gate
    piece at a column's top and bottom edges that touches no ACTIVE or LIG,
    and none of the stacks' own gate shapes (their gate-end fill).  Stacked
    columns continue each other's dummy gates, which a hierarchical
    extraction makes column pins that no netlist has."""
    kdb = pytest.importorskip("klayout.db")
    layout = kdb.Layout()
    layout.read(str(src))
    gate, gcut, active, lig = (layout.layer(n, 0) for n in (7, 10, 11, 16))
    for cell in layout.each_cell():
        if cell.name.startswith("col1r1w_"):
            region = lambda li, cell=cell: kdb.Region(cell.begin_shapes_rec(li)).merged()
            pieces, devices = region(gate) - region(gcut), region(active) + region(lig)
            box = cell.bbox()
            for y0, y1 in ((box.bottom, box.bottom + 300), (box.top - 300, box.top)):
                for piece in pieces.interacting(kdb.Region(kdb.Box(box.left, y0, box.right, y1))).each():
                    if (kdb.Region(piece) & devices).is_empty():
                        cell.shapes(gcut).insert(piece.bbox())
        elif cell.name.startswith("sram1r1w_stack"):
            cell.shapes(gate).clear()
    layout.write(str(dst))


@pytest.mark.slow
def test_the_macro_matches_its_netlist(tmp_path: Path, require_klayout):
    """64x2, the smallest the rank lays out, with its columns compared by their
    pins, then its replica column on its own.  A 16-wordline data column takes
    KLayout's compare far too long (its cells are all alike); the generator's
    columns are checked at 4 wordlines (`test_a_column_matches_its_netlist`)."""
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.verification import run_hierarchical_lvs
    from chipforge_asap7.verification.lvs import run_lvs

    cells = build_cell_library()
    macro = build_macro(MacroSpec(16, 2), cells)
    drawn, gds, cdl = tmp_path / "drawn.gds", tmp_path / "macro.gds", tmp_path / "macro.cdl"
    cells.library.write_gds(str(drawn))
    cdl.write_text(macro.netlist)
    _cut_floating_column_edges(drawn, gds)
    result = run_lvs(gds, cdl, tmp_path / "lvs", cell_name=macro.cell.name, asap7_standard_cell=True,
                     flatten_circuits=MACRO_FLATTEN, blank_circuits=("col1r1w_*",))  # fmt: skip
    assert result.matched, result.report
    (replica,) = re.findall(r"^\.SUBCKT (col1r1w_\S*_rep\S*)", macro.netlist, re.MULTILINE)
    result = run_hierarchical_lvs(drawn, cdl, tmp_path / "replica", cell_name=replica,
                                  flatten_circuits=COLUMN_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.parametrize(("wordlines", "bits"), [(64, 64), (256, 33), (32, 32)])
def test_rprechn_runs_on_three_lines_up_the_stacks_past_32_bits(wordlines, bits):
    """Past 32 bits one ``rprechn`` line let go of the far column's precharge
    after ``sae`` had fired there.  The band hands over one riser; each stack
    adds two parallel lines, two tracks or more off it and off each other,
    joined to it by every column's drop."""
    from chipforge_asap7.layout.layers import LAYERS
    from chipforge_asap7.sram1r1w.macro import _rprechn_parallel, build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    spec = MacroSpec(wordlines, bits)
    macro = build_macro(spec, build_cell_library())
    entries: dict[str, tuple[float, ...]] = {}
    for t, x in macro.band.control.risers:
        entries[t.net] = (*entries.get(t.net, ()), x)
    extra = _rprechn_parallel(spec, entries, macro.band.straps)
    assert len(extra) == spec.rprechn_m5_tracks - 1 == (2 if bits > 32 else 0)
    if not extra:
        return
    xs = sorted((*entries["rprechn"], *extra))
    assert min(round((b - a) * 1000) for a, b in zip(xs, xs[1:])) >= 96  # their V4s keep clear of each other
    for stack in macro.stacks.values():
        m5 = [p.bounding_box() for p in stack.cell.get_polygons(depth=0) if p.layer == LAYERS["M5"]["layer"]]
        for x in extra:
            line = [b for b in m5 if abs((b[0][0] + b[1][0]) / 2 - x) < 0.002]
            assert len(line) == 1 and line[0][0][1] > 0.04  # it starts above the band, clear of its risers
            assert line[0][1][1] - line[0][0][1] > 0.9 * stack.height
            v4 = [r for r in stack.cell.references if r.cell.name.endswith("via45") and abs(r.origin[0] - x) < 0.002]
            assert len(v4) == len(stack.bits) + (1 if stack.half == "U" else 0)  # a drop in every column


def test_a_word_wider_than_the_write_io_has_tracks_for_is_refused():
    from chipforge_asap7.sram1r1w.macro import MAX_BITS, build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    cells = build_cell_library()
    for wl, bits in ((32, 34), (64, MAX_BITS + 2)):
        with pytest.raises(ValueError, match="M5 tracks"):
            build_macro(MacroSpec(wl, bits), cells)


def _find_openroad_and_tech_lef() -> tuple[Path | None, Path | None]:
    import os
    import subprocess

    openroad = shutil.which("openroad")
    or_path = Path(openroad) if openroad else Path.home() / "bin/usr/local/bin/openroad"
    if not or_path.is_file():
        or_path = None
    rel = Path("asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef")
    candidates: list[Path] = []
    if env := os.environ.get("ASAP7_TECH_LEF"):
        candidates.append(Path(env))
    repos = Path(__file__).resolve().parents[2]
    candidates += [repos / rel, repos / "asap7" / rel]
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        main_repos = Path(common).resolve().parents[1]
        candidates += [main_repos / rel, main_repos / "asap7" / rel]
    except (OSError, subprocess.CalledProcessError):
        pass
    tech_lef = next((c for c in candidates if c.is_file()), None)
    return or_path, tech_lef


def test_macro_spec_auto_sizing_taper_and_explicit_overrides():
    from chipforge_asap7.sram1r1w.periphery import (
        MacroSpec,
        _gate_row,
        auto_control_fingers,
        auto_read_delay,
        auto_write_delay,
        control_row,
    )

    for wl, bits, cf, wd, rd, sae_f, tracks, wl_m3, wp_tracks in (
        (16, 2, 4, 19, 7, (4,), 1, 18, 1),
        (32, 16, 4, 19, 9, (4,), 1, 18, 1),
        (16, 20, 8, 27, 9, (2, 5, 12), 2, 18, 1),
        (32, 28, 8, 39, 9, (3, 7, 17), 2, 18, 1),
        (64, 64, 12, 83, 51, (3, 11, 37), 2, 36, 2),
        (256, 64, 12, 95, 51, (3, 11, 37), 2, 36, 2),
    ):
        spec = MacroSpec(wl, bits)
        assert spec.control_fingers == cf == auto_control_fingers(wl, bits)
        assert spec.write_delay == wd == auto_write_delay(wl, bits)
        assert spec.read_delay == rd == auto_read_delay(wl, bits)
        assert spec.sae_fingers == sae_f
        assert len(spec.sae_fingers) % 2 == 1
        assert spec.sae_m5_tracks == tracks
        assert spec.wordline_m3 == wl_m3
        assert spec.wprechn_m5_tracks == wp_tracks
        assert spec.rprechn_m5_tracks == (3 if bits > 32 else 1)

    # Small macros keep the exact legacy read controller name & single SAMPLE inverter.
    assert "_s" not in MacroSpec(16, 2).controllers["R"].name
    assert "_s3x7x17" in MacroSpec(32, 28).controllers["R"].name

    # Switch-level check: tapered SN -> SAMPLE chain is inverting (odd stage count).
    r_ctrl = MacroSpec(32, 28).controllers["R"]
    chain_gates = [g for g in r_ctrl.gates if g.out == "SAMPLE" or g.out.startswith("SAMPLE_T")]
    assert len(chain_gates) == 3
    chain_devs = _gate_row(replace(r_ctrl, gates=tuple(chain_gates), inputs=("SN",), outputs=("SAMPLE",)), "T_")
    assert _settle(chain_devs, {"SN": 1})["SAMPLE"] == 0
    assert _settle(chain_devs, {"SN": 0})["SAMPLE"] == 1

    # Explicit overrides are preserved.
    custom_wide = MacroSpec(32, 28, write_delay=25, read_delay=13, control_fingers=6)
    assert (custom_wide.write_delay, custom_wide.read_delay, custom_wide.control_fingers) == (25, 13, 6)
    custom_small = MacroSpec(16, 4, write_delay=25, read_delay=9, control_fingers=6)
    assert (
        custom_small.write_delay,
        custom_small.read_delay,
        custom_small.control_fingers,
        custom_small.sae_fingers,
    ) == (25, 9, 6, (6,))

    with pytest.raises(ValueError, match="write_delay"):
        MacroSpec(32, 4, write_delay=22)
    with pytest.raises(ValueError, match="read_delay"):
        MacroSpec(32, 4, read_delay=8)
    with pytest.raises(ValueError, match="control_fingers"):
        MacroSpec(32, 4, control_fingers=0)
    with pytest.raises(ValueError, match="sample_fingers"):
        control_row("R", 11, 8, 4, sample_fingers=(4, 16))


def test_sram1r1w_128x28_has_dual_m5_sae_risers_joined_as_one_net():
    """Wide 1R1W macros emit two parallel M5 sae risers over the read IO
    (>=2 tracks apart for V4.S.2) joined as one net across band and stacks."""
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.verification.connectivity import MetalGraph

    spec = MacroSpec(32, 28)
    assert (spec.control_fingers, spec.read_delay, spec.sae_fingers, spec.sae_m5_tracks) == (
        8,
        9,
        (3, 7, 17),
        2,
    )
    macro = build_macro(spec, build_cell_library())
    sae_xs = sorted(x for t, x in macro.band.control.risers if t.net == "sae")
    assert len(sae_xs) == 2
    assert round((sae_xs[1] - sae_xs[0]) * 1000) >= 96

    flat = macro.cell.copy("flat_sae_1r1w", deep_copy=True).flatten()
    assert not any(p.layer == 60 for p in flat.polygons)
    graph = MetalGraph(flat)
    roots = set()
    for x in sae_xs:
        for y in (
            (macro.band.top + macro.band.bottom) / 2,
            macro.band.top + 0.05,
            macro.band.bottom - 0.05,
            macro.band.top + macro.stacks["U"].height - 2.3,
            macro.band.bottom - macro.stacks["L"].height + 2.3,
        ):
            found = graph.at(50, (x, y))
            assert len(found) == 1, (x, y, found)
            roots |= found
    assert len(roots) == 1


@pytest.mark.slow
def test_sram1r1w_128x28_write_views_passes_openroad_read_lef(tmp_path: Path, external_tool):
    """Default sram1r1w_128x28 write_views() emits clean LEF accepted by OpenROAD."""
    import subprocess

    from chipforge_asap7.sram1r1w.periphery import MacroSpec, macro_pins
    from chipforge_asap7.sram1r1w.views import write_views

    spec = MacroSpec(32, 28)
    paths = write_views(spec, tmp_path / "views", cells=build_cell_library())
    openroad, tech_lef = _find_openroad_and_tech_lef()
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(tech_lef is not None, "ASAP7 tech LEF not found")
    tcl = tmp_path / "read_lef.tcl"
    tcl.write_text(
        f"read_lef {tech_lef}\n"
        f"read_lef {paths['lef']}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getName] [$m getType] [llength [$m getMTerms]]" } }\n'
        "exit\n"
    )
    res = subprocess.run(
        [str(openroad), "-no_init", "-no_splash", "-exit", str(tcl)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0 and "ERROR" not in out, out
    assert f"MASTER {spec.name} BLOCK {len(macro_pins(spec))}" in out


@pytest.mark.parametrize(("wordlines", "bits"), [(64, 2), (128, 64), (256, 64)])
def test_predecoded_control_rows_pin_every_net_another_row_takes(wordlines, bits):
    """Past RANK_BITS the select rows and the controller/literal rows are
    packed apart; a net one row makes and another takes (the literals'
    WALN/RALN<k>, WEN, REN) must still leave its row on an output pin."""
    from chipforge_asap7.devices.gate_row import GateRowSpec
    from chipforge_asap7.sram1r1w.control_end import control_items
    from chipforge_asap7.sram1r1w.periphery import (
        RANK_BITS,
        ROW_TAP_REACH_NM,
        MacroSpec,
    )

    spec = MacroSpec(wordlines, bits)
    assert spec.upper_bits > RANK_BITS
    items = control_items(spec, ROW_TAP_REACH_NM, set())
    rows = [it.spec for it in items if isinstance(it.spec, GateRowSpec)]
    for row in rows:
        made = {g.out for g in row.gates}
        taken = {i for other in rows if other is not row for i in other.inputs}
        unpinned = made & taken - set(row.outputs)
        assert not unpinned, (row.name, sorted(unpinned))


@pytest.mark.parametrize(("wordlines", "bits"), [(8, 32), (64, 64), (128, 64), (256, 64)])
def test_extended_depths_and_wide_64w_build_with_disjoint_nets_and_lef(wordlines, bits):
    """32..1024-word macros up to 64 bits build clean LEFs with disjoint M4/M5 band nets."""
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.sram1r1w.views import flow_name, macro_lef
    from chipforge_asap7.verification.connectivity import MetalGraph

    spec = MacroSpec(wordlines, bits)
    cells = build_cell_library()
    macro = build_macro(spec, cells)
    lef = macro_lef(spec, macro)
    assert re.findall(r"^  PIN (\S+)$", lef, re.MULTILINE) == [
        flow_name(p) for p in macro.pins
    ]
    # Check full-macro metal connectivity up to 128 words and band connectivity at 256..1024 words.
    check_cell = macro.cell if spec.words < 256 else macro.band.cell
    flat = check_cell.copy(f"flat_{spec.name}", deep_copy=True).flatten()
    graph = MetalGraph(flat)
    by_root: dict[int, str] = {}
    for lb in check_cell.labels:
        roots = graph.at(lb.layer, lb.origin)
        assert len(roots) == 1, (spec.name, lb.text, roots)
        root = next(iter(roots))
        prev = by_root.setdefault(root, lb.text)
        assert prev == lb.text, f"{spec.name}: {prev} shorted to {lb.text}"


@pytest.mark.parametrize("wordlines", [4, 512])
def test_rank_refuses_depths_outside_supported_range(wordlines):
    from chipforge_asap7.sram1r1w.band import rank_layout_row
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec

    spec = MacroSpec(wordlines, 2)
    with pytest.raises(NotImplementedError):
        rank_layout_row(spec, "W", [0.0], -1.0, 1.0)
    with pytest.raises((NotImplementedError, ValueError)):
        build_macro(spec, build_cell_library())


def test_sram1r1w_extraction_flattens_and_closes_column_edges(tmp_path: Path, require_klayout):
    from chipforge_asap7.sram1r1w.extraction import (
        cut_floating_column_edges,
        flatten_cdl,
    )
    from chipforge_asap7.sram1r1w.macro import build_macro
    from chipforge_asap7.sram1r1w.periphery import MacroSpec, macro_cdl

    spec = MacroSpec(8, 2)
    cells = build_cell_library()
    macro = build_macro(spec, cells)
    drawn = tmp_path / "drawn.gds"
    cut = tmp_path / "cut.gds"
    cells.library.write_gds(str(drawn))
    cut_floating_column_edges(drawn, cut)
    assert cut.is_file()
    flat_cdl = flatten_cdl(macro_cdl(spec, cells), macro.cell.name)
    assert f".SUBCKT {spec.name} " in flat_cdl
    assert "\nX" not in flat_cdl

