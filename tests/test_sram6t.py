"""The split 6T column: OpenFinRAM's released 6T cells, two half arrays, one sense spine.

Needs gdstk and OpenFinRAM's released bank (``OPENFINRAM_ROOT``, or OpenFinRAM
beside this repository); skips without them.  DRC, LVS and the transient
bench also need gdscheck, KLayout and ngspice.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

gdstk = pytest.importorskip("gdstk")

from chipforge_asap7.devices.io_column import io_column_pins
from chipforge_asap7.devices.io_column_270 import SidewaysIoColumnSpec
from chipforge_asap7.devices.io_column_270_split import SplitIoColumnSpec
from chipforge_asap7.layout.transform import edge_boundary
from chipforge_asap7.sram6t.array import half_geometry
from chipforge_asap7.sram6t.cells import default_source, load_cells
from chipforge_asap7.sram6t.column import (
    ColumnSpec,
    build_column,
    column_netlist,
    column_pins,
    io_spec,
)
from chipforge_asap7.sram6t.column_bench import (
    DEFAULT_SEQUENCE,
    BenchTiming,
    _schedule,
    bench_spec,
)

pytestmark = pytest.mark.skipif(
    not default_source().is_file(),
    reason="OpenFinRAM's released 6T bank is missing (set OPENFINRAM_ROOT)",
)

#: The one-sided OpenFinRAM 6T tile's own findings (its IO block standing
#: alone in x, no M4 grid, the cap's LISD), which the split column repeats
#: once for each half.
KNOWN_TILE_FINDINGS = {
    "FIN.S.1",
    "M4.AUX.1",
    "M4.AUX.2",
    "M2.S.4",
    "SRAM.LISD.S.4",
    "M1.S.4",
    "V0.M1.AUX.3",
}
FLATTEN = ("sram_cell_*", "tapcell_*", "FILLER_*", "dummy_*", "sramcol_*", "array_*", "half_*", "end_row_*",
           "io6t_*", "iocol270_*", "bitline_mux270_*", "sarow*", "wrdrv*", "outlatch*", "*__row", "*__leaf*",
           "tap_fin_*", "filler_fin_*", "row_support*", "col_cap_6t", "dummy_6t")  # fmt: skip


@pytest.fixture(scope="module")
def cells():
    return load_cells()


def test_a_file_other_than_the_released_bank_is_refused(tmp_path: Path):
    other = tmp_path / "bank.gds"
    other.write_bytes(default_source().read_bytes() + b"\0")
    with pytest.raises(ValueError, match="not the recorded bank"):
        load_cells(other)


def test_a_word_maps_to_a_side_a_slot_and_a_row():
    spec = ColumnSpec(4)
    assert spec.words == 32
    assert spec.location(0) == {"side": "L", "wordline": 0, "row": 0}
    assert spec.location(7) == {"side": "L", "wordline": 1, "row": 3}
    assert spec.location(16) == {"side": "R", "wordline": 0, "row": 0}
    with pytest.raises(ValueError):
        spec.location(32)
    with pytest.raises(ValueError):
        ColumnSpec(3)


def test_the_spine_is_the_one_sided_block_plus_a_mirrored_leaf_column():
    spec = io_spec()
    side = spec.side
    assert isinstance(side, SidewaysIoColumnSpec) and not isinstance(
        side, SplitIoColumnSpec
    )
    assert (
        spec.width
        == side.width
        + (side.logic_x - side.gap_x)
        + spec.leaves.width
        + spec.entry_margin
    )
    pins = spec.pin_positions
    for r in range(4):
        for net in ("BL", "BLN", "YSEL", "YSELN"):
            (_, (x, y)), (_, (xr, yr)) = pins[f"{net}[{r}]"], pins[f"{net}_R[{r}]"]
            assert (xr, yr) == (spec.width - x, y)
    # The netlist helpers see a two-sided block: right leaves, one amplifier.
    names = io_column_pins(spec)
    assert "PRECHN_R" in names and names.count("SAE") == 1
    with pytest.raises(ValueError):
        SplitIoColumnSpec(compact=False)


def test_the_column_exposes_both_sides_and_nothing_internal(cells):
    spec = ColumnSpec(4)
    column = build_column(cells, spec)
    labels = {lb.text for lb in column.labels}
    assert set(column_pins(spec)) <= labels
    assert not {t for t in labels if t.startswith("BL")}
    # Two halves, each filler | cap | cells | dummy | tap, and the spine.
    x0, _, x1, _ = edge_boundary(column)
    half = half_geometry(cells, 4)
    assert half["width"] == pytest.approx(half["array_x"] + 0.108 * (4 + 2))
    assert x1 - x0 == pytest.approx(2 * half["width"] + io_spec().width / 1000)


def test_the_netlist_has_every_cell_cap_and_dummy_once():
    spec = ColumnSpec(4, bottom=False, top=False)
    masters = [
        line.split()[-1]
        for line in column_netlist(spec).splitlines()
        if line.startswith("X")
    ]
    assert masters.count("sram_cell_6t_122") == 2 * 4 * 4
    assert masters.count("col_cap_6t") == masters.count("dummy_6t") == 2 * 4
    assert masters.count("io6t_spine_block") == 1
    with pytest.raises(ValueError):
        column_netlist(ColumnSpec(4))


def test_the_bench_keeps_the_other_side_precharged_and_deselected():
    spec = bench_spec(4)
    steps = _schedule(spec, DEFAULT_SEQUENCE, BenchTiming())
    t = BenchTiming()
    for n, access in enumerate(DEFAULT_SEQUENCE):
        other = "_R" if access.side == "L" else ""
        mid = n * t.period + t.sense
        level = {
            pin: max((s for s in steps[pin] if s[0] <= mid), key=lambda s: s[0])[1]
            for pin in steps
        }
        assert level[f"PRECHN{other}"] == 0
        assert all(level[f"YSEL{other}[{r}]"] == 0 for r in range(4))
        assert level["SAE"] == (0 if access.write else 1)


@pytest.mark.slow
def test_the_column_adds_no_drc_finding_beyond_the_tiles(
    cells, tmp_path: Path, external_tool
):
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    column = build_column(cells, ColumnSpec(4))
    gds = tmp_path / "column.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=column.name)
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS


def test_the_column_matches_its_netlist(cells, tmp_path: Path, require_klayout):
    """Four word slots a side: KLayout's compare slows steeply with more identical cells."""
    from chipforge_asap7.verification import run_hierarchical_lvs

    spec = ColumnSpec(4, bottom=False, top=False)
    column = build_column(cells, spec)
    gds = tmp_path / "column.gds"
    cells.library.write_gds(str(gds))
    cdl = tmp_path / "column.cdl"
    cdl.write_text(column_netlist(spec))
    result = run_hierarchical_lvs(
        gds, cdl, tmp_path / "lvs", cell_name=column.name, flatten_circuits=FLATTEN
    )
    assert result.matched, result.failing


@pytest.mark.slow
def test_both_sides_write_and_read_through_the_one_amplifier(
    tmp_path: Path, external_tool
):
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram6t.column_bench import run_bench

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(tmp_path)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    result = run_bench(4, CORNERS["typical"], osdi, tmp_path / "bench")
    assert result.passed, result
    assert result.hold_margin_mv > 300
