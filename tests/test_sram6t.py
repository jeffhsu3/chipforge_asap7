"""The split 6T column: OpenFinRAM's released 6T cells, two half arrays, one sense spine.

Needs gdstk and OpenFinRAM's released bank (``OPENFINRAM_ROOT``, or OpenFinRAM
beside this repository); skips without them.  DRC, LVS and the transient
bench also need gdscheck, KLayout and ngspice.
"""

from __future__ import annotations

import itertools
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
    assert masters.count("end_row_6t_x4") == 0
    assert [line.split()[-1] for line in column_netlist(ColumnSpec(4)).splitlines()
            if line.startswith("X")].count("end_row_6t_x4") == 4  # fmt: skip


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


@pytest.mark.parametrize(("bottom", "top", "wordline_m3"), [(False, False, 18), (True, True, 18), (True, True, 54)])
def test_the_column_matches_its_netlist(cells, tmp_path: Path, require_klayout, bottom, top, wordline_m3):
    """Four word slots a side: KLayout's compare slows steeply with more identical cells.
    With its end rows, the reference holds each end row's dummies (`end_row_netlist`).
    A wide wordline (a stack past 32 bits) shorts none to the next."""
    from chipforge_asap7.verification import run_hierarchical_lvs

    spec = ColumnSpec(4, bottom=bottom, top=top, wordline_m3=wordline_m3)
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


# ── Decode and control (switch level) ────────────────────────────────────────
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


@pytest.mark.parametrize("wordlines", [4, 8, 16, 32, 64, 128])
def test_the_decoder_selects_one_side_one_row_and_one_wordline(wordlines):
    """From the latched address: the addressed side's select row and one wordline
    in each half on that side; nothing on the other side, and no wordline without
    the enable."""
    from chipforge_asap7.sram6t.periphery import MacroSpec, decode_devices, wordline_net

    spec = MacroSpec(wordlines=wordlines)
    devices = decode_devices(spec)
    step = max(1, spec.words // 64)
    for address in [*range(0, spec.words, step), spec.words - 1]:
        where = spec.location(address)
        for on in (0, 1):
            latched = {}
            for k in range(spec.address_bits):
                latched[f"AL<{k}>"] = address >> k & 1
                latched[f"ALN<{k}>"] = 1 - (address >> k & 1)
            v = _settle(devices, {"WLEN": on, **latched})
            for side in ("L", "R"):
                suffix = "" if side == "L" else "_R"
                for r in range(4):
                    selected = side == where["side"] and r == where["row"]
                    assert v[f"YSEL{suffix}[{r}]"] == selected, (address, side, r)
                    assert v[f"YSELN{suffix}[{r}]"] == (not selected), (address, side, r)
                for half in ("U", "L"):
                    lines = [i for i in range(wordlines) if v[wordline_net(half, side, i)]]
                    hit = on and side == where["side"]
                    assert lines == ([where["wordline"]] if hit else []), (address, on, half, side)


def test_the_mode_gates_write_only_on_a_write_and_sense_only_on_a_read():
    from chipforge_asap7.sram6t.periphery import MacroSpec, _gate_row

    devices = _gate_row(MacroSpec().mode, "W_")
    for we in (0, 1):
        for wlen in (0, 1):
            for sample in (0, 1):
                v = _settle(devices, {"WE": we, "RE": 1 - we, "WLEN": wlen, "SAMPLE": sample})
                assert v["wrena"] == (wlen and we) and v["wrenan"] == 1 - v["wrena"]
                assert v["SAE"] == (sample and not we)


def test_the_macro_netlist_has_one_split_column_per_bit():
    from chipforge_asap7.sram6t.periphery import MacroSpec, macro_cdl, macro_pins

    spec = MacroSpec(wordlines=8, bits=4)
    cdl = macro_cdl(spec)
    header = next(line for line in cdl.splitlines() if line.startswith(f".SUBCKT {spec.name} "))
    assert header.split()[2:] == list(macro_pins(spec))
    bits = [line for line in cdl.splitlines() if line.startswith("Xbit")]
    assert len(bits) == 4
    # Each half's stack is closed by the dummy end rows: below its first
    # column (next to the band) and above its last.
    assert [line.split()[-1] for line in bits] == [spec.column_of(i).name for i in range(4)]
    assert [spec.column_of(i).name[-5:] for i in range(4)] == ["_endb", "_endt", "_endb", "_endt"]
    # Bit 0 is in the upper half, bit 3 in the lower; both sides' wordlines reach each.
    assert "WLU[0]" in bits[0] and "WLU_R[7]" in bits[0] and "WLL_R[7]" in bits[3]
    # One replica column, its bitline RBLR.
    replica = [line.split() for line in cdl.splitlines() if line.startswith("Xreplica ")]
    assert len(replica) == 1 and replica[0][-2] == "RBLR"


# ── Wordline strips ───────────────────────────────────────────────────────────
def _strips(cells, wordlines):
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.sram6t.strips import build_strips

    spec = MacroSpec(wordlines=wordlines)
    column = build_column(cells, ColumnSpec(wordlines))
    return spec, column, build_strips(cells, column, spec.slice, wordlines)


def test_the_strips_drive_each_side_s_wordlines_from_below(cells):
    spec, column, strips = _strips(cells, 8)
    ours = {lb.text: lb for lb in strips.labels}
    theirs = {lb.text: lb for lb in column.labels if lb.text.startswith("WL")}
    assert set(theirs) <= set(ours)
    for name, label in theirs.items():
        assert ours[name].layer == label.layer == 30
        assert float(ours[name].origin[0]) == pytest.approx(float(label.origin[0]))
    for k in range(spec.slices):
        for suffix in ("", "_R"):
            sel = ours[f"SEL{suffix}[{k}]"]
            assert sel.layer == 30 and float(sel.origin[1]) < 0.01
    # Nothing under the spine: the band goes there.
    half = half_geometry(cells, 8)["width"]
    _, _, x1, _ = edge_boundary(column)
    for lb in strips.labels:
        x = float(lb.origin[0])
        assert x <= half + 1e-6 or x >= x1 - half - 1e-6, lb.text


def test_the_strips_match_their_netlist(cells, tmp_path: Path, require_klayout):
    from chipforge_asap7.sram6t.strips import strips_netlist
    from chipforge_asap7.verification import run_hierarchical_lvs

    spec, _, strips = _strips(cells, 8)
    gds, cdl = tmp_path / "strips.gds", tmp_path / "strips.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(strips_netlist(spec.slice, 8, strips.name))
    flatten = ("wl_slice_*", "wl6t_strip_*", "wl_via*", "nand_fin*", "inv_fin*", "*__nand", "*__drv")
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=strips.name, flatten_circuits=flatten)
    assert result.matched, result.failing


@pytest.mark.slow
def test_the_strips_add_only_grid_findings_under_a_column(cells, tmp_path: Path, external_tool):
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    _, column, strips = _strips(cells, 8)
    _, _, _, top = edge_boundary(strips)
    tile = cells.library.new_cell("strip_tile_6t")
    tile.add(gdstk.Reference(column, (0, top - edge_boundary(column)[1])), gdstk.Reference(strips))
    gds = tmp_path / "tile.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=tile.name)
    grid = {"M4.AUX.1", "M4.AUX.2"}  # no M4 grid is given
    assert {f.category for f in findings if f.bbox[1] < (top + 0.05) * 1000} <= grid
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS | grid


@pytest.mark.slow
def test_the_macro_reads_and_writes_both_sides_from_the_clock(tmp_path: Path, external_tool):
    """The whole netlist at typical, 2 ns: about three minutes."""
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.sram6t.macro_bench import run_macro_bench
    from chipforge_asap7.sram6t.periphery import MacroSpec

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    try:
        osdi = default_osdi(tmp_path)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    result = run_macro_bench(MacroSpec(8, 2), CORNERS["typical"], osdi, tmp_path / "macro")
    assert result.passed, result
    assert result.min_write_margin_ps > 50


# ── Wordline core ─────────────────────────────────────────────────────────────
CORE_FLATTEN = ("wl_slice_*", "wl6t_strip_*", "wl_via*", "nand_fin*", "inv_fin*", "*__nand", "*__inv",
                "*__drv", "tap_fin*", "filler_fin*", "sram6t_core_*_rank")  # fmt: skip


def test_the_rank_lines_meet_both_halves_strips(cells):
    """Each PS line runs from the lower strips' SEL to the upper's: the left
    side's under the left slices, the right side's mirrored."""
    from chipforge_asap7.sram6t.band import build_wordline_core
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(8, 2)
    core = build_wordline_core(spec, cells)
    _, _, width, _ = edge_boundary(core.column)
    sel = {lb.text: float(lb.origin[0]) for lb in core.strips.labels if lb.text.startswith("SEL")}
    for k in range(spec.slices):
        assert sel[f"SEL_R[{k}]"] == pytest.approx(width - sel[f"SEL[{k}]"])
    for side, row in core.rows.items():
        assert {g.out for g in row.gates if g.out.startswith("PS[")} == {
            f"PS[{k + spec.slices * (side == 'R')}]" for k in range(spec.slices)
        }
    # The core's outer edges are the strips' column edges, the band between.
    _, y0, _, y1 = edge_boundary(core.cell)
    _, _, _, ph = edge_boundary(core.strips)
    assert y1 - y0 == pytest.approx(2 * ph + core.band_height)
    labels = {lb.text for lb in core.cell.labels}
    assert {"WLU[0]", "WLU_R[7]", "WLL[0]", "WLL_R[7]", "B_U[0]", "B_L_R[3]"} <= labels


def test_the_rank_takes_up_to_256_word_slots_a_side(cells):
    """A rank row's band grows by fin pitches until its M2 levels hold its
    literals: 9 levels in 324 nm bands at 64 slots a side, 13 in 459 at 128."""
    from chipforge_asap7.sram6t.band import (
        MAX_RANK_M2_LEVELS,
        build_wordline_core,
        rank_band_height,
        rank_m2_levels,
    )
    from chipforge_asap7.sram6t.periphery import MacroSpec

    core = build_wordline_core(MacroSpec(64, 2), cells)
    assert core.rows["L"].m2_levels == 9
    assert len(core.rows["L"].right) == 8
    assert rank_band_height(MacroSpec(64, 2)) == (324, 324)
    core = build_wordline_core(MacroSpec(128, 2), cells)
    assert core.rows["L"].m2_levels == 13
    assert len(core.rows["L"].right) == 12
    assert rank_band_height(MacroSpec(128, 2)) == (459, 459)
    assert rank_m2_levels(MacroSpec(256, 2)) == 13
    assert rank_m2_levels(MacroSpec(512, 2)) == 14 <= MAX_RANK_M2_LEVELS
    assert rank_band_height(MacroSpec(512, 2)) == (486, 486)
    core512 = build_wordline_core(MacroSpec(512, 2), cells)
    assert core512.rows["L"].m2_levels == 14
    assert core512.rows["L"].left_tap is True
    assert len(core512.rows["L"].right) == 12
    assert len(core512.rows["L"].pin_at) == 4


@pytest.mark.parametrize("wordlines", [4, 16, 64, 128, 256])
def test_the_wordline_core_matches_its_netlist(tmp_path: Path, require_klayout, wordlines):
    from chipforge_asap7.sram6t.band import build_wordline_core
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = load_cells()
    core = build_wordline_core(MacroSpec(wordlines, 2), cells)
    gds, cdl = tmp_path / "core.gds", tmp_path / "core.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(core.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=core.cell.name,
                                  flatten_circuits=CORE_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.slow
@pytest.mark.parametrize(("wordlines", "bits"), [(8, 2), (16, 32)])
def test_the_wordline_core_adds_no_drc_finding_between_two_columns(tmp_path: Path, external_tool, wordlines, bits):
    """A column on the upper strips, one mirrored under the lower: what is left
    is the columns' own tile findings, none in the core."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram6t.band import build_wordline_core
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = load_cells()
    core = build_wordline_core(MacroSpec(wordlines, bits), cells)
    column = core.column
    _, cy0, _, _ = edge_boundary(column)
    _, bottom, _, top = edge_boundary(core.cell)
    tile = cells.library.new_cell("tile")
    tile.add(
        gdstk.Reference(core.cell),
        gdstk.Reference(column, (0, top - cy0)),
        gdstk.Reference(column, (0, bottom + cy0), x_reflection=True),
    )
    gds = tmp_path / "tile.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name="tile")
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS | {"M4.AUX.1", "M4.AUX.2"}
    assert not [f for f in findings if bottom * 1000 - 1 <= f.bbox[1] <= top * 1000 + 1]


# ── Control end and centre band ──────────────────────────────────────────────
BAND_FLATTEN = (*CORE_FLATTEN, "*_core", *FLATTEN, "col6t_*", "sram6t_replica_tie")


def test_the_control_end_packs_every_gate_into_rows_no_wider_than_the_macro():
    from chipforge_asap7.sram6t.control_end import control_gates, control_items
    from chipforge_asap7.sram6t.periphery import GATE_PITCH_NM, MacroSpec

    for spec in (MacroSpec(16, 16), MacroSpec(16, 32)):
        max_width = spec.control_width_nm - GATE_PITCH_NM
        items = control_items(spec, max_width, {"SAE"})
        assert all(it.width <= max_width for it in items)
        gates = [g for it in items if not it.latch for g in it.spec.gates]
        rows = list(spec.driver_row.gates) * spec.prechn_rows if spec.driver_row else []
        assert sorted(g.out for g in gates) == sorted(g.out for g in [*control_gates(spec), *rows])
        latches = [it for it in items if it.latch]
        assert sum(it.spec.latches for it in latches) == 1 + spec.address_bits + 1 + spec.bits
        for it in items:
            _ = None if it.latch else it.spec.net_levels  # every row's nets fit its M2 levels


def test_each_control_end_row_stays_within_its_tap_s_reach():
    """ACTIVE.LUP.1: a row's one tap, at its end, serves 30 um.  Past 128 word
    slots a side the control end is wider than that, so its rows stop at
    `ROW_TAP_REACH_NM`, and the latch and gate rows stand in its middle,
    under the spine their lines go up.  The replica's row and the ``B``
    units' are cut into cells with a tap each where they are longer."""
    from chipforge_asap7.sram6t.control_end import control_items
    from chipforge_asap7.sram6t.periphery import ROW_TAP_REACH_NM, MacroSpec, split_replica_row

    for wordlines, bits, replicas in ((256, 64, 1), (256, 128, 1)):
        spec = MacroSpec(wordlines, bits)
        assert spec.control_width_nm > ROW_TAP_REACH_NM == spec.control_row_nm
        items = control_items(spec, spec.control_row_nm, {"SAE"})
        for it in items:  # from a row's first gate to its tap
            first = 0 if it.latch else min(it.spec.placement[0].values()) * 54
            assert it.width - first <= ROW_TAP_REACH_NM, it.name
        assert all(it.x + it.width <= spec.control_width_nm for it in items)
        assert len(split_replica_row(spec)) == replicas == sum("_r0" in it.name or "_r1" in it.name for it in items)
        inner = [it for it in items if it.latch or it.name.rsplit("_", 1)[1].startswith("g")]
        assert {it.x for it in inner} == {spec.row_x_nm}
        assert abs(2 * spec.row_x_nm + spec.control_row_nm - spec.control_width_nm) <= 2 * 216 + 54
    assert MacroSpec(64, 128).row_x_nm == 0


def test_a_cut_replica_load_matches_its_netlist(tmp_path: Path, require_klayout, monkeypatch):
    """The replica's load cut into three gates (as at 128 word slots a side
    and 64 bits), drawn and in the netlist alike."""
    from chipforge_asap7.sram6t import periphery
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.verification import run_hierarchical_lvs

    monkeypatch.setattr(periphery, "MAX_LOAD_FINGERS", 4)
    spec = periphery.MacroSpec(8, 3)
    assert [(g.out, g.fingers) for g in spec.replica.gates[:3]] == [("RBX0", 4), ("RBX1", 3), ("RBX2", 3)]
    cells = load_cells()
    macro = build_macro(spec, cells)
    gds, cdl = tmp_path / "macro.gds", tmp_path / "macro.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(macro.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=macro.cell.name,
                                  flatten_circuits=MACRO_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


def test_the_centre_band_hands_each_column_line_to_its_edges(cells):
    """Each spine line reaches both of the band's edges: the through-lines on
    M3 at their spine pins, ``SAE``, ``wrena`` and ``wrenan`` on M5.  Each
    DL<i> reaches its own half's edge, and the macro's inputs the right edge
    on M4."""
    from chipforge_asap7.sram6t.centre import (
        SPINE_NETS,
        THROUGH_NETS,
        build_centre_band,
    )
    from chipforge_asap7.sram6t.column import io_spec
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(8, 2)
    band = build_centre_band(spec, load_cells())
    at = {}
    for lb in band.cell.labels:
        at.setdefault(lb.text, []).append((lb.layer, float(lb.origin[0]), float(lb.origin[1])))
    for net in set(SPINE_NETS.values()):
        ys = sorted(y for layer, _, y in at[net] if layer == (30 if net in THROUGH_NETS else 50))
        assert ys[0] < band.bottom + 0.01 and ys[-1] > band.top - 0.01, net
    io_x = half_geometry(load_cells(), 8)["width"]
    yseln = io_x + io_spec().pin_positions["YSELN[2]"][1][0] / 1000
    assert {round(x - yseln, 6) for _, x, _ in at["YSELN[2]"]} == {0}
    assert all(y > band.top - 0.01 for _, _, y in at["DL<0>"])
    assert all(y < band.bottom + 0.01 for _, _, y in at["DL<1>"])
    _, _, x_right, _ = edge_boundary(band.cell)
    for net in ("CLK", "CEB", "WEB", "ADDR<0>", "DIN<1>"):
        assert [(layer, round(x_right - x, 2)) for layer, x, _ in at[net]] == [(40, 0.04)], net


@pytest.mark.parametrize(
    ("wordlines", "bits"),
    # 32 x 34 and 64 x 64 have three-stage precharge chains. 256: 10 min
    [(8, 2), (16, 32), (32, 34), (64, 2), (64, 64), (128, 2), pytest.param(256, 2, marks=pytest.mark.slow)],
)
def test_the_centre_band_matches_its_netlist(tmp_path: Path, require_klayout, wordlines, bits):
    from chipforge_asap7.sram6t.centre import build_centre_band
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = load_cells()
    band = build_centre_band(MacroSpec(wordlines, bits), cells)
    gds, cdl = tmp_path / "band.gds", tmp_path / "band.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(band.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=band.cell.name,
                                  flatten_circuits=BAND_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.slow
@pytest.mark.parametrize(("wordlines", "bits"), [(4, 2), (8, 2), (32, 2), (16, 32)])
def test_the_centre_band_adds_no_drc_finding_between_two_columns(tmp_path: Path, external_tool, wordlines, bits):
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram6t.centre import build_centre_band
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = load_cells()
    band = build_centre_band(MacroSpec(wordlines, bits), cells)
    _, cy0, _, _ = edge_boundary(band.column)
    tile = cells.library.new_cell("tile")
    tile.add(
        gdstk.Reference(band.cell),
        gdstk.Reference(band.column, (0, band.top - cy0)),
        gdstk.Reference(band.column, (0, band.bottom + cy0), x_reflection=True),
    )
    gds = tmp_path / "tile.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name="tile")
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS | {"M4.AUX.1", "M4.AUX.2"}
    # Inside the band, only the replica column's own tile findings.
    r0, r1 = (round(y * 1000) for y in band.replica)
    inside = [f for f in findings if band.bottom * 1000 - 1 <= f.bbox[1] <= band.top * 1000 + 1]
    assert not [f for f in inside if not r0 <= f.bbox[1] <= r1]


# ── The replica column ───────────────────────────────────────────────────────
def test_the_replica_column_reads_0_from_its_first_cells_onto_rblr():
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.sram6t.replica import (
        REPLICA_CELL,
        replica_column_netlist,
        replica_nets,
        replica_slots,
    )

    spec = MacroSpec(8, 2)
    cdl = replica_column_netlist(spec)
    cells = [line.split() for line in cdl.splitlines() if line.startswith(("Xl_", "Xr_")) and "_end_" not in line]
    replicas = [c for c in cells if c[-1] == REPLICA_CELL]
    assert [c[0] for c in replicas] == ["Xl_0_0", "Xl_0_1"]
    assert all(c[2] == "RBL" for c in replicas)
    nets = replica_nets(spec)
    assert [nets[f"WL[{k}]"] for k in range(3)] == ["RWLR", "RWLR", "VSS"]
    # RBLR's select held on, the rest off; the amplifier, driver and latch off.
    assert (nets["YSEL[0]"], nets["YSELN[0]"]) == ("VDD", "VSS")
    assert {nets[f"YSEL{s}[{r}]"] for s in ("", "_R") for r in range(4)} - {"VDD"} == {"VSS"}
    assert [nets[p] for p in ("SAE", "WRENA", "WRENAN", "D")] == ["VSS", "VSS", "VDD", "VSS"]
    # RWLR carries about a real wordline's cells: one per row of each upper column.
    assert replica_slots(spec) == (range(2), range(0))
    assert replica_slots(MacroSpec(8, 32)) == (range(2), range(8))


def test_the_bench_drops_transistors_with_every_terminal_on_one_net():
    from chipforge_asap7.sram6t.macro_bench import _drop_shorted

    cdl = """.SUBCKT fill WL VSS
M1 VSS VSS VSS VSS nmos_rvt nfin=60
M2 VSS WL VSS VSS nmos_rvt nfin=2
.ENDS fill
.SUBCKT top A VSS
X1 A VSS fill
X2 VSS VSS fill
.ENDS top
.END
"""
    out = _drop_shorted(cdl).splitlines()
    # M1 shorts everywhere, M2 only where WL is on VSS: X2 gets its own copy.
    assert "X1 A VSS fill" in out
    copy = next(line.split()[-1] for line in out if line.startswith("X2 "))
    fill, empty = out[out.index(".SUBCKT fill WL VSS") :][:3], out[out.index(f".SUBCKT {copy} WL VSS") :][:2]
    assert fill[1].startswith("M2") and fill[2] == ".ENDS fill"
    assert copy.startswith("fill__") and empty[1] == f".ENDS {copy}"
    assert ".SUBCKT top A VSS" in out
    assert out[-1] == ".END"


def test_macro_bench_render_deck_chunks_saves_at_wl64(tmp_path: Path):
    from chipforge_asap7.devices.rom_timing import CORNERS
    from chipforge_asap7.sram6t.macro_bench import _SAVE_CHUNK, Cycle, render_deck
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(64, 2)
    deck, watch = render_deck(
        spec,
        (Cycle(write=5, data=0b10), Cycle(read=5)),
        CORNERS["typical"],
        tmp_path / "m.osdi",
        1.5,
        "* netlist",
        klu=True,
    )
    lines = deck.splitlines()
    saves = [ln for ln in lines if ln.startswith(".save ")]
    wrdatas = [ln for ln in lines if ln.startswith("wrdata ")]
    assert len(watch) > _SAVE_CHUNK
    assert len(saves) == len(wrdatas) > 1
    assert all(len(ln.split()) - 1 <= _SAVE_CHUNK for ln in saves)
    assert sum(len(ln.split()) - 1 for ln in saves) == len(watch)
    assert sum(len(ln.split()) - 2 for ln in wrdatas) == len(watch)
    assert any(ln.startswith(".options ") and " klu" in ln for ln in lines)


def test_the_replica_column_matches_its_netlist(tmp_path: Path, require_klayout):
    from chipforge_asap7.sram6t.column import column_pins
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.sram6t.replica import (
        _name,
        build_replica_column,
        replica_column_netlist,
        replica_nets,
    )
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = load_cells()
    spec = MacroSpec(8, 2)
    risers = {"RWLR": 0.252, "RBLR": 1.308, "PRECHN": 1.452}  # stand-ins for the band's
    replica = build_replica_column(cells, spec, risers)
    top = cells.library.new_cell("replica_top")
    top.add(gdstk.Reference(replica.cell))
    for net, x in risers.items():
        top.add(gdstk.Label(net, (x, 0.005), layer=50, texttype=251))
    for lb in replica.cell.labels:
        top.add(gdstk.Label(lb.text, tuple(lb.origin), layer=lb.layer, texttype=251))
    nets = replica_nets(spec)
    pins = [*column_pins(ColumnSpec(8)), "RBL"]
    cdl = replica_column_netlist(spec) + (
        f".SUBCKT replica_top RWLR RBLR PRECHN VDD VSS\nXR {' '.join(nets[p] for p in pins)} {_name(spec)}\n"
        ".ENDS replica_top\n.END\n"
    )
    gds = tmp_path / "replica.gds"
    cells.library.write_gds(str(gds))
    (tmp_path / "replica.cdl").write_text(cdl)
    result = run_hierarchical_lvs(gds, tmp_path / "replica.cdl", tmp_path / "lvs", cell_name="replica_top",
                                  flatten_circuits=(*FLATTEN, "col6t_*", "sram6t_replica_tie"))  # fmt: skip
    assert result.matched, result.failing


# ── Column stacks and the macro ──────────────────────────────────────────────
MACRO_FLATTEN = BAND_FLATTEN


def test_jogs_keep_the_m4_rules_between_neighbouring_tracks():
    from chipforge_asap7.sram6t.jogs import Shape, conflict, pack_jogs

    line = Shape(0, -12, 270, 12)
    assert conflict(line, Shape(270, 36, 540, 60))  # corners touching across a track (M4.S.3)
    assert conflict(line, Shape(297, -12, 400, 12))  # ends 27 nm apart on one track (M4.S.2)
    assert conflict(line, Shape(20, 36, 300, 60))  # ends 20 nm apart, 24 nm between (M4.S.4)
    assert conflict(line, Shape(240, 36, 400, 60))  # a 30 nm run beside it (M4.S.5)
    assert not conflict(line, Shape(0, 36, 270, 60))  # aligned
    assert not conflict(line, Shape(324, 36, 500, 60))  # 54 nm on
    a = pack_jogs([("a", (27, 297), [0, 48])], [line])["a"]
    assert a.y == 48  # off the line's own track
    assert (a.lo, a.hi) != (27, 297) and not conflict(a.shape, line)  # lengthened past the line's ends
    with pytest.raises(RuntimeError):  # a jog is only ever lengthened, never moved off its pins
        pack_jogs([("c", (297, 513), [0])], [line])


@pytest.mark.parametrize(
    ("wordlines", "bits"),
    [(8, 3), (64, 3), (128, 3), pytest.param(256, 3, marks=pytest.mark.slow)],  # 128: 9 min; 256: over an hour
)
def test_the_macro_matches_its_netlist(tmp_path: Path, require_klayout, wordlines, bits):
    """The band and both stacks, the lower one bit shorter."""
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification import run_hierarchical_lvs

    cells = load_cells()
    macro = build_macro(MacroSpec(wordlines, bits), cells)
    assert [s.bits for s in macro.stacks.values()] == [(0, 1), (2,)]
    gds, cdl = tmp_path / "macro.gds", tmp_path / "macro.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(macro.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=macro.cell.name,
                                  flatten_circuits=MACRO_FLATTEN, timeout=4 * 3600)  # fmt: skip
    assert result.matched, result.failing


#: Compares two SPICE netlists flat (KLayout's `NetlistComparer`), run by
#: ``klayout -b -r`` with ``a``, ``b`` and ``out`` set by ``-rd``.
COMPARE_NETLISTS = """\
import pya

def load(path):
    nl = pya.Netlist()
    nl.read(path, pya.NetlistSpiceReader())
    for c in [c for c in nl.each_circuit() if c.name != "TOP"]:
        nl.flatten_circuit(c)
    nl.combine_devices()
    nl.make_top_level_pins()
    nl.purge()
    nl.simplify()
    return nl

ok = pya.NetlistComparer().compare(load(a), load(b))  # noqa: F821
open(out, "w").write("match" if ok else "mismatch")  # noqa: F821
"""


def _for_comparison(cdl: str, top: str) -> str:
    """`cdl` with its top renamed ``TOP`` and each ``nf=K`` device split into
    K parallel ones (KLayout's SPICE reader ignores ``nf``)."""
    import re

    lines = []
    for line in cdl.splitlines():
        m = re.match(r"^(M\S+)(.*)\bnf=(\d+)(.*)$", line)
        if m and int(m[3]) > 1:
            lines += [f"{m[1]}_f{k}{m[2]}nf=1{m[4]}" for k in range(int(m[3]))]
        else:
            lines.append(line)
    text = "\n".join(lines) + "\n"
    return text.replace(f".SUBCKT {top} ", ".SUBCKT TOP ").replace(f".ENDS {top}", ".ENDS TOP")


@pytest.mark.parametrize(("wordlines", "bits"), [(8, 2), (4, 8)])
def test_the_simulated_netlist_is_the_drawn_one(tmp_path: Path, require_klayout, wordlines, bits):
    """`macro_cdl`, which the bench simulates, is the drawn macro's netlist
    flattened: its columns' dummy end rows, and its access latches cut into
    the drawn rows (two at 32x8, each with its clock inverter)."""
    import subprocess

    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec, macro_cdl

    spec = MacroSpec(wordlines, bits)
    macro = build_macro(spec, load_cells())
    assert len(spec.access_latches) == (2 if bits == 8 else 1)
    drawn, simulated, out, script = (tmp_path / n for n in ("drawn.cdl", "sim.cdl", "out.txt", "cmp.py"))
    drawn.write_text(_for_comparison(macro.netlist, macro.cell.name))
    simulated.write_text(_for_comparison(macro_cdl(spec), spec.name))
    script.write_text(COMPARE_NETLISTS)
    run = subprocess.run([str(require_klayout), "-b", "-r", str(script), "-rd", f"a={drawn}", "-rd", f"b={simulated}",
                          "-rd", f"out={out}"], capture_output=True, text=True, timeout=900, check=False)  # fmt: skip
    assert out.is_file(), (run.stdout + run.stderr)[-1500:]
    assert out.read_text() == "match"


def test_each_dout_leaves_its_half_at_the_far_edge():
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(8, 4)
    macro = build_macro(spec, load_cells())
    _, y0, _, y1 = edge_boundary(macro.cell)
    at = {lb.text: (lb.layer, float(lb.origin[1])) for lb in macro.cell.labels if lb.text.startswith("DOUT")}
    for i in range(spec.bits):
        layer, y = at[f"DOUT<{i}>"]
        assert layer == 50
        assert (y > y1 - 0.01) if spec.half_of(i) == "U" else (y < y0 + 0.01), i
    assert y1 - y0 == pytest.approx(macro.band.top - macro.band.bottom + 2 * (0.648 + 2 * 1.08))


@pytest.mark.parametrize(("wordlines", "bits"), [(4, 2), (8, 3), (64, 2), (128, 2), (256, 2)])
def test_the_metal_joins_each_supply_into_one_net_at_the_m5_straps(wordlines, bits):
    """Every VDD and VSS label in the macro sits on one piece of metal per net
    (M1 up, vias included), and the M5 straps are the supplies' pins."""
    from collections import Counter

    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.connectivity import MetalGraph

    macro = build_macro(MacroSpec(wordlines, bits), load_cells())
    flat = macro.cell.copy("flat", deep_copy=True).flatten()
    graph = MetalGraph(flat)
    pieces = {}
    for net in ("VDD", "VSS"):
        roots = Counter()
        for lb in flat.labels:
            if lb.text == net:
                found = graph.at(lb.layer, (float(lb.origin[0]), float(lb.origin[1])))
                assert len(found) == 1, (net, lb.layer, lb.origin)
                roots[next(iter(found))] += 1
        assert len(roots) == 1, (net, sorted(roots.values()))
        pieces[net] = set(roots)
    assert not pieces["VDD"] & pieces["VSS"]
    m5 = sorted((lb.text, round(float(lb.origin[0]) * 1000)) for lb in macro.cell.labels if lb.layer == 50 and lb.text in ("VDD", "VSS"))
    assert [n for n, _ in m5] == ["VDD", "VDD", "VSS", "VSS"]
    assert {x for _, x in m5} == {x for side in macro.band.straps.values() for x in side.values()}


@pytest.mark.slow
@pytest.mark.parametrize(("wordlines", "bits"), [(4, 2), (32, 2), (64, 2), (128, 2), (256, 2), (16, 32)])
def test_the_macro_adds_no_drc_finding_to_its_columns(tmp_path: Path, external_tool, wordlines, bits):
    """The categories are the columns' own tile findings, less M4.AUX: every
    spine draws its M4 on the macro's tracks, in its column's phase, and every
    jog and tie takes a track."""
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    cells = load_cells()
    macro = build_macro(MacroSpec(wordlines, bits), cells)
    gds = tmp_path / "macro.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=macro.cell.name)
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS - {"M4.AUX.1", "M4.AUX.2"}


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


def test_the_post_decode_nand_and_driver_are_runset_verifiable():
    from chipforge_asap7.devices.driver_slice import RUNSET_ACTIVE_FINS, DriverSliceSpec
    from chipforge_asap7.devices.sizing import size_decoder
    from chipforge_asap7.sram6t.periphery import SLICE_NAND_FINS, MacroSpec

    assert SLICE_NAND_FINS == RUNSET_ACTIVE_FINS == 12
    for bits in range(2, 129, 2):
        spec = MacroSpec(128, bits)
        effort = spec.slice_stage_effort
        assert effort >= 5.5 and spec.slice.drc_verifiable
        sizing = size_decoder(spec.wordline_load_ff, spec.wordlines, stage_effort=effort)
        assert spec.slice == DriverSliceSpec.from_sizing(sizing, max_active_fins=RUNSET_ACTIVE_FINS)
        if effort > 5.5:
            previous = size_decoder(spec.wordline_load_ff, spec.wordlines, stage_effort=effort - 0.25)
            assert previous.nand_rows[0][0] > SLICE_NAND_FINS
        assert max(n for row in spec.slice.inverter.rows for n in row) <= RUNSET_ACTIVE_FINS
        n_fins = spec.slice.inverter.fingers * sum(n for n, _ in spec.slice.inverter.rows)
        assert n_fins >= spec.wordline_load_ff / (effort * 2 * 0.0417) * 0.95


@pytest.mark.parametrize(("wordlines", "bits"), [(64, 64), (128, 96), (128, 128)])
def test_the_control_end_keeps_facing_wells_108_nm_apart(wordlines, bits):
    """The rows on a channel's two sides turn their N-wells to it, and a
    channel of one track came out 81 or 108 nm tall by its track's phase.
    At 1024x128 two ``RB`` load rows share such a channel: WELL.S.1."""
    from chipforge_asap7.sram6t.centre import build_centre_band
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(wordlines, bits)
    band = build_centre_band(spec, load_cells())
    control = next(r.cell for r in band.cell.references if r.cell.name.startswith("sram6t_ctl_"))
    flat = control.copy(f"{control.name}_flat_wells", deep_copy=True).flatten()
    wells = gdstk.boolean([p for p in flat.polygons if (p.layer, p.datatype) == (1, 0)], [], "or", precision=1e-4)
    boxes = sorted(
        (tuple(round(v * 1000) for point in p.bounding_box() for v in point) for p in wells), key=lambda box: box[1]
    )
    gaps = [
        y2 - y1
        for k, (x0, _, x1, y1) in enumerate(boxes)
        for a0, y2, a1, _ in boxes[k + 1 :]
        if y2 >= y1 and a0 < x1 and a1 > x0
    ]
    assert len(boxes) > 4 and min(gaps) >= 108


def test_the_replica_load_is_cut_to_gates_a_control_end_row_holds(monkeypatch):
    """One ``RB`` load gate is 400 fingers at most, and no more than its row
    holds: at 32 word slots a side that is 192.  No macro with one driver a
    ``B`` line passes it (the wider ones have their drivers split), so a lower
    limit shows the cut."""
    from chipforge_asap7.sram6t import periphery
    from chipforge_asap7.sram6t.periphery import GATE_PITCH_NM, MacroSpec, replica_row

    def loads(spec):
        return [g.fingers for g in replica_row(spec).gates if g.out.startswith("RBX")]

    assert loads(MacroSpec(64, 26)) == [94]
    for wl, bits in ((8, 16), (32, 60), (64, 26), (128, 26)):
        spec = MacroSpec(wl, bits)
        assert not spec.b_split and (max(loads(spec)) + 6) * GATE_PITCH_NM <= spec.control_row_nm
    monkeypatch.setattr(periphery, "MAX_LOAD_FINGERS", 40)
    assert loads(MacroSpec(64, 26)) == [32, 31, 31]


SPLIT_SHAPES = ((64, 128), (128, 32), (128, 64), (128, 128), (256, 2), (256, 32), (256, 64), (256, 128))


def test_a_long_b_line_has_a_driver_unit_by_each_strip():
    """Past `B_SPLIT_FINGERS`, or past `B_SPLIT_WIDE_FINGERS` in a macro wider
    than `B_SPLIT_WIDE_BITS` and deeper than 512 words, a ``B`` line's last
    two stages are four units,
    ``[B/8][T3/4][B/8]``, one over each half's strip on each side, at least
    the fins they replace; the stages before stay in the select row.  The
    replica's ``RB`` is one such unit, on one rail's slice inputs, with
    ``RWLR``'s NAND at their end."""
    from chipforge_asap7.sram6t.periphery import (
        B_SPLIT_FINGERS,
        B_SPLIT_WIDE_BITS,
        B_SPLIT_WIDE_FINGERS,
        FINGER_FINS,
        MacroSpec,
        b_driver_rows,
        macro_devices,
        split_replica_row,
    )

    for wl, bits in ((8, 16), (32, 32), (32, 58), (32, 64), (64, 26), (64, 28), (64, 40), (64, 60), (64, 64), (128, 16), (128, 26)):
        spec = MacroSpec(wl, bits)
        assert spec.b_fingers[-1] <= B_SPLIT_FINGERS and not spec.b_split and b_driver_rows(spec) == ()
    assert MacroSpec(128, 26).b_fingers[-1] > MacroSpec(64, 28).b_fingers[-1]  # the narrower one keeps one driver
    for wl, bits in SPLIT_SHAPES:
        spec = MacroSpec(wl, bits)
        chain, (arm, pre) = spec.b_fingers, spec.b_unit
        assert spec.b_split and 8 * arm >= chain[-1] and 4 * pre >= chain[-2]
        assert chain[-1] > (B_SPLIT_WIDE_FINGERS if bits > B_SPLIT_WIDE_BITS else B_SPLIT_FINGERS)
        head = [g.out for g in spec.select.gates if g.out.startswith("B[0]")]
        assert head == [f"B[0]_T{k}" for k in range(len(chain) - 2)]
        devs = macro_devices(spec)
        for j in range(4):
            drives = [d for d in devs if f"B[{j}]" in (d.drain, d.source)]
            assert {d.name[1:4] for d in drives} == {"DUL", "DUR", "DLL", "DLR"}
            assert sum(d.fins for d in drives if d.model.startswith("n")) == 8 * arm * FINGER_FINS // 2
            takes = [d for d in devs if d.gate == f"B[{j}]_T{len(chain) - 3}"]
            assert sum(d.fins for d in takes if d.model.startswith("n")) == 4 * pre * FINGER_FINS // 2
        # Each unit stands over its own strip, and within a riser's reach of its middle.
        reach = spec.wordlines * 108 / 2 + 108
        for xs in spec.b_riser_nm.values():
            assert all(abs(x - middle) <= reach for x, middle in zip(xs, spec.strip_middles_nm, strict=True)), (wl, bits)
        # The replica: the unit's two arms as one gate, and a rail's inputs in two.
        gates = {g.out: g.fingers for _, row in split_replica_row(spec) for g in row.gates}
        assert (gates["RB"], gates["RB_T3"], gates["RBX0"]) == (2 * arm, pre, gates["RBX1"])
        a_rail = sum(d.fins for d in devs if d.gate == "B[0]" and d.name.startswith("MWSUL"))
        on_rb = sum(d.fins for d in devs if d.gate == "RB")
        assert on_rb == pytest.approx(a_rail, rel=0.05, abs=2 * FINGER_FINS), (wl, bits)  # whole fingers, in two halves


def test_a_macro_with_split_b_drivers_matches_its_netlist(tmp_path: Path, asap7_drc, require_klayout, monkeypatch):
    """The units by the strips, their risers and the one-rail replica, drawn
    and in the netlist alike, on a macro small enough for a whole LVS."""
    from chipforge_asap7.sram6t import periphery
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.verification import run_hierarchical_lvs

    monkeypatch.setattr(periphery, "B_SPLIT_FINGERS", 0)
    monkeypatch.setattr(periphery.MacroSpec, "b_fingers", property(lambda self: (1, 3, 8)))
    spec = periphery.MacroSpec(16, 3)
    assert spec.b_split and spec.b_unit == (1, 1)
    cells = load_cells()
    macro = build_macro(spec, cells)
    gds, cdl = tmp_path / "macro.gds", tmp_path / "macro.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(macro.netlist)
    assert all(f".SUBCKT sram6t_ctl_128x3_{row} " in macro.netlist for row in ("b0l", "b0r", "r0"))
    findings = set(asap7_drc(cells.library, macro.cell))
    assert findings <= KNOWN_TILE_FINDINGS, findings
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=macro.cell.name,
                                  flatten_circuits=MACRO_FLATTEN)  # fmt: skip
    assert result.matched, result.failing


@pytest.mark.parametrize(("wordlines", "bits"), [(8, 16), (32, 32), (64, 26), (128, 16), (64, 32), (64, 64), (128, 32), (128, 128), (256, 64)])
def test_the_timing_model_s_band_wires_hold_to_the_drawn_band(wordlines, bits):
    """`band_wires` works without a layout: the band's height, each ``B``
    line's trunks and risers, and the third stage's, against the drawn
    control end's (`ControlEnd.trunks`, `ControlEnd.riser_xs`)."""
    from chipforge_asap7.sram6t.band_wires import _driver_xs, b_wires, band_height_um, replica_trunk_um, sae_link_um, spine_wires
    from chipforge_asap7.sram6t.centre import build_centre_band
    from chipforge_asap7.sram6t.periphery import MacroSpec

    spec = MacroSpec(wordlines, bits)
    band = build_centre_band(spec, load_cells())
    control, height = band.control, band.top - band.bottom
    assert -0.1 <= band_height_um(spec) / height - 1 <= 0.15
    # The rows are the drawn ones: the same drivers in the same places.
    places = {it.nets.get(g.out, g.out): (it.x + it.spec.out_x(g)) / 1000
              for it in control.items if not it.latch for g in it.spec.gates}  # fmt: skip
    assert _driver_xs(spec) == places
    foot = next(r.origin[1] for r in band.cell.references if r.cell is control.cell)
    strips = [r for r in band.cell.references if r.cell.name.startswith("wl6t_strips")]
    rail = {lb.text: lb.origin[1] for lb in strips[0].cell.labels if lb.text.startswith("B")}
    low_strip, high_strip = (f(r.origin[1] for r in strips) for f in (min, max))
    for j in range(4):
        net, wires = f"B[{j}]", b_wires(spec, j)
        ys = [foot + y for y, _, _ in control.trunks[net]]
        up, down = high_strip + rail[net] - max(ys), min(ys) - (low_strip - rail[net])
        assert up <= wires.feeds[0] + 0.7 and down <= wires.feeds[1] + 0.7, (net, up, down, wires.feeds)
        left, right = sorted(control.riser_xs[net])
        if not spec.b_split:
            assert sum(wires.sides) >= right - left - 1.0
            continue
        assert wires.across == pytest.approx(right - left, abs=0.3)
        assert max(ys) - min(ys) <= wires.between + 0.5
        stage = f"{net}_T{len(spec.b_fingers) - 3}"
        trunks = sorted(control.trunks[stage])
        riser = control.riser_xs[stage][0]
        driver = min(trunks[1:-1], key=lambda t: abs((t[1] + t[2]) / 2 - riser))
        assert trunks[-1][0] - driver[0] <= wires.links[0] + 0.5
        assert driver[0] - trunks[0][0] <= wires.links[1] + 0.5
        # From the stage's columns along both trunks to the farther unit.
        far = max(abs(x - riser) for x in trunks[0][1:]) + max(abs(x - riser) for x in driver[1:])
        assert far <= wires.head + max(wires.sides) + 3.5, (net, far, wires)
    if spec.b_split:
        assert replica_trunk_um(spec) >= 0
    if spec.sae_link:  # from the mode row to the two driver rows
        trunk, riser = sae_link_um(spec)
        low, *driver, high = sorted(control.trunks[spec.sae_link])
        at = control.riser_xs[spec.sae_link][0]
        assert high[0] - low[0] <= 2 * riser + 0.5
        drawn = [max(abs(x - at) for x in ends) for _, *ends in (low, *driver)]
        assert sum(drawn) == pytest.approx(trunk, abs=1.0)
    for net in ("SAE", "wrena", "wrenan") if not spec.sae_link else ("wrena", "wrenan"):
        wires = spine_wires(spec, net)
        assert 0 <= wires.trunk_um < spec.control_width_nm / 2000
        assert wires.up_um + wires.down_um >= height


def test_the_centre_band_is_the_same_under_any_hash_seed(tmp_path: Path):
    """The control end's channel router breaks ties by net name, not by the
    order of a set, so a build does not depend on PYTHONHASHSEED."""
    import os
    import subprocess
    import sys

    script = tmp_path / "band_hash.py"
    script.write_text(
        "import hashlib\n"
        "from chipforge_asap7.sram6t.cells import load_cells\n"
        "from chipforge_asap7.sram6t.centre import build_centre_band\n"
        "from chipforge_asap7.sram6t.periphery import MacroSpec\n"
        "band = build_centre_band(MacroSpec(4, 2), load_cells())\n"
        "polys = sorted((p.layer, p.datatype, tuple(round(v, 4) for pt in p.points for v in pt))\n"
        "               for p in band.cell.get_polygons(apply_repetitions=True, include_paths=True, depth=None))\n"
        "print(hashlib.sha256(repr((polys, band.netlist)).encode()).hexdigest())\n"
    )
    hashes = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=True)
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1


def test_macro_spec_auto_sizing_and_explicit_overrides():
    from chipforge_asap7.sram6t.periphery import (
        MacroSpec,
        auto_control_fingers,
        auto_done_delay,
    )

    for wl, bits, cf, dd, tracks in (
        (4, 2, 4, 11, 1),
        (8, 16, 4, 11, 1),
        (16, 20, 8, 11, 2),
        (16, 32, 8, 11, 2),
        (32, 34, 12, 15, 2),
        (64, 64, 12, 15, 2),
        (128, 64, 12, 15, 2),
        (64, 66, 12, 21, 4),
        (128, 96, 12, 21, 4),
        (128, 128, 12, 29, 4),
        (256, 128, 12, 29, 4),
    ):
        spec = MacroSpec(wl, bits)
        assert spec.control_fingers == cf == auto_control_fingers(wl, bits)
        assert spec.done_delay == dd == auto_done_delay(wl, bits)
        assert spec.sae_m5_tracks == tracks

    custom_wide = MacroSpec(64, 64, done_delay=15, control_fingers=6)
    assert custom_wide.done_delay == 15 and custom_wide.control_fingers == 6
    custom_small = MacroSpec(8, 2, done_delay=9, control_fingers=8)
    assert custom_small.done_delay == 9 and custom_small.control_fingers == 8

    with pytest.raises(ValueError, match="done_delay"):
        MacroSpec(8, 2, done_delay=10)
    with pytest.raises(ValueError, match="control_fingers"):
        MacroSpec(8, 2, control_fingers=0)


def test_sram6t_512x64_has_dual_m5_sae_risers_joined_as_one_net():
    """Wide 6T macros emit two parallel M5 SAE risers (>=2 tracks apart for
    V4.S.2) tied together in the control end and at every column's M4 SAE jog."""
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.connectivity import MetalGraph

    spec = MacroSpec(64, 64)
    assert (spec.control_fingers, spec.done_delay, spec.sae_m5_tracks) == (12, 15, 2)
    macro = build_macro(spec, load_cells())
    sae_xs = sorted(x for t, x in macro.band.control.risers if t.net == "SAE")
    assert len(sae_xs) == 2
    assert round((sae_xs[1] - sae_xs[0]) * 1000) >= 96

    # Rank literal risers stay strictly in their empty quarter (clear of rank rows' M3).
    centre = macro.width / 2
    lits_l = set(macro.band.rows["L"].right)
    lits_r = set(macro.band.rows["R"].right)
    for t, x in macro.band.control.risers:
        if t.net in lits_l and "top" in t.edges:
            assert x > centre, (t.net, x, centre)
        if t.net in lits_r and "bottom" in t.edges:
            assert x < centre, (t.net, x, centre)

    flat = macro.cell.copy("flat_sae_6t", deep_copy=True).flatten()
    assert not any(p.layer == 60 for p in flat.polygons)
    graph = MetalGraph(flat)
    roots = set()
    for x in sae_xs:
        for y in (
            (macro.band.top + macro.band.bottom) / 2,
            macro.band.top + 0.05,
            macro.band.bottom - 0.05,
            macro.band.top + macro.stacks["U"].height - 1.5,
            macro.band.bottom - macro.stacks["L"].height + 1.5,
        ):
            found = graph.at(50, (x, y))
            assert len(found) == 1, (x, y, found)
            roots |= found
    assert len(roots) == 1


def test_a_stack_past_32_bits_takes_a_wide_wordline():
    """To 32 bits the wordline is the bitcell's own 18 nm of M3 (and to 16
    the column is the cell it was; past that it straps its precharge).  Past
    32 it is 54 nm: a sixth of the resistance (wide copper is less resistive,
    and loses less of its width), and the capacitance of the field-solved ratio, in the load the driver is sized for as in the wire
    the characterizer draws."""
    from chipforge_asap7.devices.rom_wire import OHM_PER_UM, WIRE_FF_PER_UM
    from chipforge_asap7.sram6t.periphery import WIDE_WORDLINE_CAP_RATIO, WORDLINE_FF_PER_CELL, MacroSpec

    for wl, bits in ((8, 2), (64, 16), (64, 32), (128, 32), (256, 32)):
        spec = MacroSpec(wl, bits)
        strap = 126 if bits > 16 else 0
        assert spec.wordline_m3_nm == 18
        assert spec.column == ColumnSpec(wl, bottom=False, top=False, prechn_strap=strap)
        assert spec.column.name.endswith("_pc126") == bool(strap) and "_wl54" not in spec.column.name
        assert (spec.wordline_ohm_per_um, spec.wordline_wire_ff_per_um) == (OHM_PER_UM["M3"], WIRE_FF_PER_UM)
        assert spec.wordline_load_ff == pytest.approx(WORDLINE_FF_PER_CELL * (bits // 2) * 4)
    for wl, bits in ((64, 34), (64, 64), (256, 64), (64, 66), (128, 128), (256, 128)):
        spec = MacroSpec(wl, bits)
        assert spec.wordline_m3_nm == 54
        expected = {66.7: 22.23, 133: 22.43, 188: 27.39}[OHM_PER_UM["M3"]]
        assert spec.wordline_ohm_per_um == pytest.approx(expected, abs=0.01)
        assert spec.wordline_wire_ff_per_um == pytest.approx(WIRE_FF_PER_UM * WIDE_WORDLINE_CAP_RATIO)
        per_cell = WORDLINE_FF_PER_CELL + 0.270 * WIRE_FF_PER_UM * (WIDE_WORDLINE_CAP_RATIO - 1)
        assert spec.wordline_load_ff == pytest.approx(per_cell * (bits // 2) * 4)
        for column in (spec.column, spec.column_of(0), spec.column_of(bits - 1)):
            assert column.wordline_m3 == 54 and column.name.endswith("_wl54_pc126")
    assert ColumnSpec(4).name == "col6t_split_x4x4"
    with pytest.raises(ValueError, match="wordline_m3"):
        build_column(load_cells(), ColumnSpec(4, wordline_m3=17))


def test_a_wide_wordline_column_adds_only_m3_over_its_wordlines(cells):
    """The wide column is the narrow one with a 54 nm line over each wordline,
    end rows included, from its foot to its top: nothing else differs, and
    its netlist is the same but for its name."""
    narrow_spec, wide_spec = ColumnSpec(4), ColumnSpec(4, wordline_m3=54)
    narrow, wide = build_column(cells, narrow_spec), build_column(cells, wide_spec)
    assert column_netlist(wide_spec).replace(wide_spec.name, narrow_spec.name) == column_netlist(narrow_spec)

    def layers(cell):
        flat, found = cell.copy(f"{cell.name}_flat_wl", deep_copy=True).flatten(), {}
        for p in flat.polygons:
            found.setdefault((p.layer, p.datatype), []).append(p)
        return found

    a, b = layers(narrow), layers(wide)
    assert set(a) == set(b)
    for key in set(a) - {(30, 0)}:
        assert not gdstk.boolean(a[key], b[key], "xor", precision=1e-4), key
    assert not gdstk.boolean(a[30, 0], b[30, 0], "not", precision=1e-4)
    lines = gdstk.boolean(gdstk.boolean(b[30, 0], a[30, 0], "not", precision=1e-4), [], "or", precision=1e-4)
    # Each wide line less the bitcells' 18 nm: two 18 nm strips a wordline, a side.
    boxes = sorted(
        (round(x0 * 1000), round(x1 * 1000), y0, y1) for (x0, y0), (x1, y1) in (p.bounding_box() for p in lines)
    )
    assert len(boxes) == 2 * 2 * 4 and {x1 - x0 for x0, x1, _, _ in boxes} == {18}
    (_, cy0), (_, cy1) = narrow.bounding_box()
    assert all(y1 - y0 > 0.9 * (cy1 - cy0) for _, _, y0, y1 in boxes)
    lefts = [x0 for x0, _, _, _ in boxes]
    # Pairs 54 nm wide, and 54 nm from one wordline's line to the next.
    assert {b - a for a, b in zip(lefts[::2], lefts[1::2])} == {36}
    assert min(b - a for a, b in zip(lefts[1::2], lefts[2::2])) == 72


def test_the_wide_wordlines_of_a_macro_keep_clear_of_its_other_m3():
    """The deck leaves M3 under the SRAM marker unchecked, so this checks it:
    each wordline of a 66-bit macro is one line of M3 the height of its half,
    54 nm wide, with no other M3 within 31 nm (the deck's widest M3 space).
    ``SAE`` goes up each stack on four M5 risers, one net."""
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import COLUMN_UM, MacroSpec
    from chipforge_asap7.verification.connectivity import MetalGraph

    spec = MacroSpec(64, 66)
    assert (spec.wordline_m3_nm, spec.done_delay, spec.sae_m5_tracks) == (54, 21, 4)
    macro = build_macro(spec, load_cells())
    flat = macro.cell.copy("flat_wide_wl_6t", deep_copy=True).flatten()
    m3 = gdstk.boolean([p for p in flat.polygons if (p.layer, p.datatype) == (30, 0)], [], "or", precision=1e-4)
    half_um = len(spec.halves["U"]) * COLUMN_UM

    def is_wordline(p) -> bool:  # a strapped ``PRECHN`` line is as tall, and 144 nm wide
        (_, y0), (_, y1) = p.bounding_box()
        return y1 - y0 > half_um and 0.050 < p.area() / (y1 - y0) < 0.060

    wordlines = [p for p in m3 if is_wordline(p)]
    others = [p for p in m3 if not is_wordline(p)]
    assert len(wordlines) == 2 * 2 * spec.wordlines  # a half, a side
    for p in wordlines:  # the line itself, and its 18 nm stub into the driver strip
        (x0, y0), (x1, y1) = p.bounding_box()
        assert round((x1 - x0) * 1000) == 54 and 0.0535 < p.area() / (y1 - y0) <= 0.054
    halo = gdstk.offset(wordlines, 0.0305, precision=1e-4)
    assert not gdstk.boolean(halo, others, "and", precision=1e-4)
    # Wordline to wordline, 54 nm: two under 53 nm apart would merge here.
    apart = gdstk.boolean(gdstk.offset(wordlines, 0.0265, precision=1e-4), [], "or", precision=1e-4)
    assert len(apart) == len(wordlines)

    sae_xs = sorted(x for t, x in macro.band.control.risers if t.net == "SAE")
    assert len(sae_xs) == 4 and min(round((b - a) * 1000) for a, b in zip(sae_xs, sae_xs[1:])) >= 96
    graph = MetalGraph(flat)
    roots = set()
    for x in sae_xs:
        for y in (macro.band.top + macro.stacks["U"].height - 1.5, macro.band.bottom - macro.stacks["L"].height + 1.5):
            found = graph.at(50, (x, y))
            assert len(found) == 1, (x, y, found)
            roots |= found
    assert len(roots) == 1


def test_every_long_gate_of_the_control_end_is_tapped():
    """Past `LONG_GATE_FINGERS` a gate has a contact and an output column
    every `GATE_TAPS` fingers, in the rows the control end draws too."""
    from chipforge_asap7.sram6t.control_end import control_items
    from chipforge_asap7.sram6t.periphery import GATE_TAPS, LONG_GATE_FINGERS, MacroSpec

    for wordlines, bits in ((8, 16), (32, 32), (64, 64), (128, 128), (256, 128)):
        spec = MacroSpec(wordlines, bits)
        items = control_items(spec, spec.control_row_nm, set())
        long = [g for it in items if not it.latch for g in it.spec.gates if g.fingers > LONG_GATE_FINGERS]
        assert all(g.taps == GATE_TAPS for g in long), (wordlines, bits)
        # RB itself is 12 fingers at 32 bits; its load is the long one there.
        wide = {32: {"R_RBX"}, 64: {"RB", "PRECHN", "SAE"}, 128: {"RB", "PRECHN", "SAE", "B[0]_T2"}}
        assert wide.get(bits, set()) <= {g.out for g in long}, (wordlines, bits)


def test_a_long_gate_is_contacted_and_tapped_every_few_fingers(tmp_path: Path, asap7_drc, require_klayout):
    """`Gate.taps`: a gate contact on an inverter's strip and an output
    column on its two bars every that many fingers, the same transistors; on
    a NAND2, whose inputs each have their contacts, the output columns alone.
    The row stays clean and matches its reference, placed as a control end
    places a ``PRECHN`` driver row."""
    from dataclasses import replace

    import gdspy

    from chipforge_asap7.devices.gate_row import Gate, GateRowSpec, build_gate_row
    from chipforge_asap7.devices.row_support import RowSupportSpec, build_row_support
    from chipforge_asap7.verification.lvs import run_lvs

    with pytest.raises(ValueError, match="taps"):
        Gate("Y", "inv", ("A",), 20, taps=3)
    with pytest.raises(ValueError, match="taps"):
        Gate("Y", "nand2", ("A", "B"), 4, taps=2)
    assert Gate("Y", "inv", ("A",), 20).out_columns == (1,)
    assert Gate("Y", "inv", ("A",), 20, taps=8).out_columns == (1, 9, 17)
    nand = Gate("NAND", "nand2", ("A", "B"), 24, taps=8)
    assert all(b - a == 8 for a, b in itertools.pairwise(nand.out_columns)) and len(nand.out_columns) >= 5
    assert all(nand.bands["n"][i] == nand.bands["p"][i] == "Y" for i in nand.out_columns)
    gates = (Gate("MID", "inv", ("IN",), 12, taps=8), Gate("OUT", "inv", ("MID",), 40, taps=8), nand)
    row = GateRowSpec(
        gates, inputs=("IN", "A", "B"), outputs=("OUT", "NAND"), at=(20, 40, 84), tap=True, name="tapped_row"
    )
    plain = replace(row, gates=tuple(replace(g, taps=0) for g in gates))
    assert row.devices == plain.devices and row.pins == plain.pins and row.width == plain.width
    assert plain.tap_positions == {} and len(row.tap_positions["OUT"]) == 4  # MID is not a pin
    first = row.stripe_x(gates[1], 0)
    assert plain.terminals["MID"]["v1"] == [first]
    assert row.terminals["MID"]["v1"] == [first + 54 * 8 * k for k in range(5)]
    (x0, y0), (x1, y1) = (row.pin_positions["OUT"][1], row.tap_positions["OUT"][0])
    assert (x1 - x0, y1 - y0) == (54 * 8, 0)

    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    cell = build_gate_row(row, lib=library)
    support = {k: build_row_support(RowSupportSpec(stack=row.stack, kind=k), lib=library) for k in ("filler", "tap")}
    top = library.new_cell("terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        part = cell if item == "row" else support[item]
        top.add(gdspy.CellReference(part, origin=(cursor, 0)))
        cursor += row.width if item == "row" else part.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag="terminated") == []
    reference = tmp_path / "reference.spice"
    reference.write_text(row.lvs_reference())
    result = run_lvs(tmp_path / "terminated.gds", reference, tmp_path / "lvs", cell_name=row.name, tie_bodies=True)
    assert result.matched
    assert result.extracted_netlist.read_text().count("M$") == sum(d[5] for d in row.devices)


def test_the_access_latches_close_on_the_early_latch_clock_from_their_rows_middles():
    """The access latches are on ``LCK = NAND(CLKB, PN)``, two gates after
    CLK, not on ``PRECHN``, which rises after the whole precharge chain: at
    the slow corner a 128-bit macro's latches were still open 260 ps after
    the edge.  Each row buffers ``LCK`` itself, at a fanout of five or less,
    from its middle; the rows share the latches equally; ``LCK``'s NAND is
    sized for the rows' first inverters, and ``CLKB`` and ``PN`` for it.

    A row stands centred on the spine where its tap's reach lets it, which
    is where its latched ``DIN`` nets rise: to the spine's left each latch
    took two of the channel's tracks instead of one."""
    from dataclasses import replace

    from chipforge_asap7.sram6t.control_end import control_items
    from chipforge_asap7.sram6t.periphery import (
        LATCH_CLOCK_FANOUT,
        LATCH_CLOCK_FINS,
        MacroSpec,
        access_latch_row,
        macro_devices,
    )

    for wl, bits, rows in ((8, 2, 1), (64, 16, 1), (64, 32, 1), (32, 34, 2), (64, 64, 2), (128, 128, 3), (256, 128, 3)):
        spec = MacroSpec(wl, bits)
        chunks = spec.access_latches
        total = spec.address_bits + 1 + bits
        assert [d for chunk in chunks for d, _ in chunk] == (
            [f"ADDR<{k}>" for k in range(spec.address_bits)] + ["WEB"] + [f"DIN<{i}>" for i in range(bits)]
        )
        assert len(chunks) == rows and max(map(len, chunks)) - min(map(len, chunks)) <= rows - 1 + (total % rows > 0)
        assert tuple(replace(row, offset=0) for row in spec.latch_rows) == tuple(access_latch_row(len(chunk)) for chunk in chunks)
        for c, row in enumerate(spec.latch_rows):
            spine = spec.control_width_nm // 2
            left, right = spec.row_x_nm + row.offset * 54, spec.row_x_nm + row.width
            assert left < spine < right and abs(left + right - 2 * spine) <= 2 * 54
            first, second = row.clock_fingers
            load = LATCH_CLOCK_FINS * row.latches
            assert load <= LATCH_CLOCK_FANOUT * 8 * second < load + LATCH_CLOCK_FANOUT * 8
            assert load + 8 * second <= LATCH_CLOCK_FANOUT * 8 * first and first % 2 == 0
            assert row.lead_slot == row.latches // 2
            assert row.width + 108 <= spec.control_row_nm
        # Nothing of a latch is on PRECHN: its gates are the columns' and PN.
        devs = macro_devices(spec)
        assert {d.name for d in devs if d.gate == "PRECHN" and d.name.startswith("MA")} == set()
        on_lck = sorted(d.name for d in devs if d.gate == "LCK")
        assert on_lck == sorted(f"MA{c}_M{f}C" for c in range(rows) for f in "NP")
        assert sum(d.fins for d in devs if d.gate == "LCK") == 8 * sum(r.clock_fingers[0] for r in spec.latch_rows)
        for c, row in enumerate(spec.latch_rows):
            for clock, drivers in (("CK", "C"), ("CKP", "B")):
                gates = [d for d in devs if d.gate == f"A{c}_{clock}" and not d.name.endswith(("_MPB", "_MNB"))]
                assert len(gates) == 2 * row.latches and {d.fins for d in gates} == {4}
                assert sorted(d.name for d in devs if d.drain == f"A{c}_{clock}") == [f"MA{c}_MN{drivers}", f"MA{c}_MP{drivers}"]
        gates = {g.out: g for g in spec.controller.gates}
        lck = spec.latch_clock_fingers
        assert gates["LCK"].ins == ("CLKB", "PN") and gates["LCK"].fingers == lck
        assert 4 * 8 * (lck - 1) < 8 * sum(r.clock_fingers[0] for r in spec.latch_rows) <= 4 * 8 * lck
        assert gates["CLKB"].fingers == -(-(2 + lck) // 4) and gates["PN"].fingers == spec.pn_fingers == -(-(1 + lck) // 4)
        assert f"_l{lck}" in spec.controller.name
        # The enable latch stays on CLK, with its one inverter.
        items = control_items(spec, spec.control_row_nm, set())
        latches = [it for it in items if it.latch]
        assert latches[0].nets["PRECHN"] == "CLK" and latches[0].spec.clock_fingers is None
        assert [it.nets["PRECHN"] for it in latches[1:]] == ["LCK"] * rows
        assert [it.spec for it in latches[1:]] == list(spec.latch_rows)
    assert MacroSpec(128, 128).latch_rows[0].clock_fingers == (12, 10)
    assert (MacroSpec(8, 2).latch_clock_fingers, MacroSpec(64, 64).latch_clock_fingers, MacroSpec(128, 128).latch_clock_fingers) == (1, 5, 9)


def test_a_stack_past_16_bits_straps_its_precharge_and_drives_it_from_two_rows():
    """To 16 bits ``PRECHN`` is the controller's one inverter on the leaves'
    own tracks, and the macro is the cell it was.  Past that each line takes
    a strap, and the chain's last stages stand in two rows, half in each,
    contacted and tapped every few fingers. Two stages of a three-stage
    chain or three of a five-stage chain go into the rows.
    ``SAE``'s last two stand beside them, its own
    gate next to ``PRECHN``'s, and the mode row keeps the stages before."""
    from chipforge_asap7.sram6t.periphery import (
        PRECHN_FINS_PER_BIT,
        PRECHN_ROWS_BITS,
        PRECHN_STRAP_NM,
        GATE_TAPS,
        MacroSpec,
        macro_devices,
        prechn_chain_idle,
    )

    assert PRECHN_ROWS_BITS == 16
    for wl, bits in ((8, 2), (16, 16), (64, 16), (128, 2), (256, 16)):
        spec = MacroSpec(wl, bits)
        assert (spec.prechn_strap_nm, spec.prechn_rows, spec.prechn_row_stages, spec.prechn_m5_tracks) == (0, 0, 0, 1)
        assert spec.prechn_fingers is spec.driver_row is spec.prechn_link is None
        assert spec.sae_row_stages == 0 and spec.sae_link is spec.sae_feed_ohm is None and "SAE" in spec.mode.outputs
        assert spec.prechn_feed_ohm is spec.prechn_row_wiring is None and prechn_chain_idle(spec) == {}
        driver = next(g for g in spec.controller.gates if g.out == "PRECHN")
        assert (driver.fingers, driver.taps) == (spec.control_fingers, 0)
        assert "PRECHN" in spec.controller.outputs and "_p" not in spec.controller.name
        assert spec.column == ColumnSpec(wl, bottom=False, top=False)
    shapes = (
        ((8, 18), 3), ((128, 32), 3), ((32, 34), 3), ((64, 48), 3), ((256, 34), 3), ((64, 56), 3), ((64, 62), 3), ((64, 64), 3), ((128, 64), 3), ((256, 64), 3),
        ((64, 66), 3), ((128, 128), 5), ((256, 128), 5),
    )  # fmt: skip
    for (wl, bits), stages in shapes:
        spec = MacroSpec(wl, bits)
        chain, row = spec.prechn_fingers, spec.driver_row
        in_rows = min(3, stages - 1)
        pre, sae = row.gates[:in_rows], row.gates[in_rows:]
        head = stages - in_rows
        assert spec.prechn_strap_nm == spec.column.prechn_strap == PRECHN_STRAP_NM
        assert spec.column.name.endswith(f"_pc{PRECHN_STRAP_NM}") and spec.prechn_m3_nm == 18 + PRECHN_STRAP_NM
        assert (spec.prechn_rows, spec.prechn_row_stages, spec.prechn_m5_tracks) == (2, in_rows, 2)
        assert len(chain) == stages and [g.fingers for g in pre] == [f // 2 for f in chain[-in_rows:]]
        assert all(f % 2 == 0 for f in chain[-in_rows:])
        assert all(g.taps == (GATE_TAPS if g.fingers > GATE_TAPS else 0) for g in row.gates)
        link = f"PRECHN_T{head - 1}"
        assert (row.inputs, row.outputs) == ((link, spec.sae_link), ("PRECHN", "SAE")) and spec.prechn_link == link
        pulse = spec.sae_fingers
        assert [g.out for g in sae] == ["SAE", f"SAE_T{len(pulse) - 2}"] and spec.sae_row_stages == 2
        assert [2 * g.fingers for g in sae] == list(pulse[:-3:-1]) and pre[-1].out == "PRECHN"
        assert sae[1].ins == (spec.sae_link,) == (f"SAE_T{len(pulse) - 3}",) and spec.sae_link in spec.mode.outputs
        assert [g.fingers for g in spec.mode.gates if g.out.startswith("SAE_")] == list(pulse[:-2])
        control = spec.controller
        assert "PRECHN" in control.inputs and spec.prechn_link in control.outputs
        assert [g.fingers for g in control.gates if g.out.startswith("PRECHN")] == list(chain[:head])
        devs = macro_devices(spec)
        assert spec.prechn_load_fins == PRECHN_FINS_PER_BIT * (bits + 1) + sum(d.fins for d in devs if d.gate == "PRECHN")
        drivers = [d for d in devs if "PRECHN" in (d.drain, d.source)]
        assert {d.name[1:3] for d in drivers} == {"P0", "P1"}
        assert sum(d.fins for d in drivers) == 2 * 4 * chain[-1]  # both bands, four fins a finger
        drivers = [d for d in devs if "SAE" in (d.drain, d.source)]
        assert {d.name[1:3] for d in drivers} == {"P0", "P1"} and sum(d.fins for d in drivers) == 2 * 4 * pulse[-1]
        # ``EN`` idles high and ``PRECHN`` low: the nets between alternate from 0.
        assert prechn_chain_idle(spec) == {
            **{f"C_PRECHN_T{k}": k % 2 for k in range(head)},
            **{f"P{r}_PRECHN_T{k}": k % 2 for r in range(2) for k in range(head, stages - 1)},
        }
        assert set(spec.prechn_row_wiring) == {f"C_{link}", f"P0_PRECHN_T{stages - 2}", f"P1_PRECHN_T{stages - 2}"}
        from chipforge_asap7.verification.stack import WIRE_CORNER

        corner = ("typical", "roadmap", "maximum").index(WIRE_CORNER)
        pre_feed = ((100, 85), (145, 120), (185, 150))[corner]
        sae_feed = ((150, 125), (245, 195), (330, 260))[corner]
        if bits == 18:
            pre_feed = ((125, 120), (180, 170), (230, 215))[corner]
        if bits == 34:
            pre_feed = ((130, 85), (200, 120), (265, 150))[corner]
            sae_feed = ((160, 105), (260, 155), (345, 200))[corner]
        if bits > 64:
            sae_feed = ((115, 95), (185, 155), (245, 205))[corner]
        assert spec.prechn_feed_ohm == pre_feed
        assert spec.sae_feed_ohm == sae_feed


def test_the_precharge_rows_of_a_wide_macro_stand_under_the_spine_by_their_stacks():
    """A 66-bit macro's control end: the enable latch at its foot, a
    driver row over it and another at its top, the gap between each one's
    ``PRECHN`` gate and its ``SAE`` gate under the spine's middle.  Two M5
    risers a side take ``PRECHN`` to each stack's strapped M3: all of it one
    net."""
    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import MacroSpec
    from chipforge_asap7.verification.connectivity import MetalGraph

    spec = MacroSpec(64, 66)
    macro = build_macro(spec, load_cells())
    control = macro.band.control
    items = control.items
    assert items[0].latch and not items[1].latch and items[1].name == items[-1].name == f"sram6t_ctl_{spec.words}x{spec.bits}_pd"
    assert sum(it.name.endswith("_pd") for it in items) == 2
    row = items[1].spec
    assert [g.fingers for g in row.gates] == [g.fingers for g in spec.driver_row.gates]
    assert items[1].nets == {"PRECHN_T0": "C_PRECHN_T0", "PRECHN": "PRECHN", "SAE_T0": "SAE_T0", "SAE": "SAE"}
    taps = [net for net, _ in items[1].taps()]
    assert all(taps.count(net) == len(row.tap_positions[net]) >= 2 for net in ("PRECHN", "SAE"))

    risers = sorted(x for t, x in control.risers if t.net == "PRECHN")
    assert len(risers) == 4
    assert round((risers[1] - risers[0]) * 1000) >= 96 and round((risers[3] - risers[2]) * 1000) >= 96
    gates = {g.out: g for g in row.gates}
    left = control.cell.bounding_box()[0][0]
    ends = row.gate_column_x(gates["PRECHN"], gates["PRECHN"].columns - 1), row.gate_column_x(gates["SAE"], 0)
    assert ends[1] - ends[0] == 2 * 54
    assert abs(left + sum(ends) / 2000 - (risers[1] + risers[2]) / 2) < 0.060

    flat = macro.cell.copy("flat_prechn_rows_6t", deep_copy=True).flatten()
    graph = MetalGraph(flat)
    roots = set()
    for x in risers:  # each riser, over the control end
        found = graph.at(50, (x, (macro.band.bottom + macro.band.top) / 2))
        assert len(found) == 1, (x, found)
        roots |= found
    for half, y in (("U", macro.band.top + macro.stacks["U"].height - 1.5),
                    ("L", macro.band.bottom - macro.stacks["L"].height + 1.5)):  # fmt: skip
        for x in (risers[1] + 0.003, risers[2] + 0.003):  # each line's own track, far up its stack
            found = graph.at(30, (x, y))
            assert len(found) == 1, (half, x, found)
            roots |= found
    assert len(roots) == 1


def _with_precharge_rows(monkeypatch):
    """A 64x2 macro drawn as one past 64 bits draws its precharge: the strap,
    and two driver rows of a chain short enough for its control end."""
    from chipforge_asap7.sram6t.periphery import PRECHN_ROWS, PRECHN_STRAP_NM, MacroSpec

    monkeypatch.setattr(MacroSpec, "prechn_rows", property(lambda self: PRECHN_ROWS))
    monkeypatch.setattr(MacroSpec, "prechn_strap_nm", property(lambda self: PRECHN_STRAP_NM))
    monkeypatch.setattr(MacroSpec, "prechn_fingers", property(lambda self: (1, 2, 4, 8, 20)))
    spec = MacroSpec(8, 2)
    assert [(g.fingers, g.taps) for g in spec.driver_row.gates] == [(2, 0), (4, 0), (10, 8)]
    return spec


def test_a_macro_with_precharge_rows_matches_its_netlist_and_the_simulated_one(
    tmp_path: Path, require_klayout, monkeypatch
):
    """The driver rows, the strap and the second risers on a macro small
    enough to compare whole: the layout against the drawn netlist, and that
    against `macro_cdl`, where each row is its own ``P<r>_`` gates."""
    import subprocess

    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.sram6t.periphery import macro_cdl
    from chipforge_asap7.verification import run_hierarchical_lvs

    spec = _with_precharge_rows(monkeypatch)
    cells = load_cells()
    macro = build_macro(spec, cells)
    gds, cdl = tmp_path / "macro.gds", tmp_path / "macro.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(macro.netlist)
    result = run_hierarchical_lvs(gds, cdl, tmp_path / "lvs", cell_name=macro.cell.name, flatten_circuits=MACRO_FLATTEN)
    assert result.matched, result.failing

    drawn, simulated, out, script = (tmp_path / n for n in ("drawn.cdl", "sim.cdl", "out.txt", "cmp.py"))
    drawn.write_text(_for_comparison(macro.netlist, macro.cell.name))
    simulated.write_text(_for_comparison(macro_cdl(spec), spec.name))
    script.write_text(COMPARE_NETLISTS)
    run = subprocess.run([str(require_klayout), "-b", "-r", str(script), "-rd", f"a={drawn}", "-rd", f"b={simulated}",
                          "-rd", f"out={out}"], capture_output=True, text=True, timeout=900, check=False)  # fmt: skip
    assert out.is_file(), (run.stdout + run.stderr)[-1500:]
    assert out.read_text() == "match"


def test_a_macro_with_precharge_rows_adds_no_drc_finding_to_its_columns(tmp_path: Path, external_tool, monkeypatch):
    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram6t.macro import build_macro
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    spec = _with_precharge_rows(monkeypatch)
    cells = load_cells()
    macro = build_macro(spec, cells)
    gds = tmp_path / "macro.gds"
    cells.library.write_gds(str(gds))
    findings = run_drc(gds, tmp_path / "drc", cell_name=macro.cell.name)
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS - {"M4.AUX.1", "M4.AUX.2"}


@pytest.mark.slow
def test_sram6t_512x64_is_drc_clean_and_passes_openroad_read_lef(tmp_path: Path, external_tool):
    """Default sram6t_512x64 (dual-track M5 SAE + auto-sized controller) is
    DRC-clean (OpenFinRAM tile findings only, zero M4.AUX) and passes OpenROAD read_lef."""
    import subprocess

    from conftest import find_gdscheck_or_none

    from chipforge_asap7.sram6t.periphery import MacroSpec, macro_pins
    from chipforge_asap7.sram6t.views import write_views
    from chipforge_asap7.verification.drc import run_drc

    external_tool(find_gdscheck_or_none() is not None, "gdscheck is not installed")
    spec = MacroSpec(64, 64)
    paths = write_views(spec, tmp_path / "views", cells=load_cells())
    findings = run_drc(paths["gds"], tmp_path / "drc", cell_name=spec.name)
    assert {f.category for f in findings} <= KNOWN_TILE_FINDINGS - {"M4.AUX.1", "M4.AUX.2"}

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
