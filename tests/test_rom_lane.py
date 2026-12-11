"""The NOR ROM's sense lane: its plan, DRC beside the half arrays, and LVS.

DRC and LVS skip when gdscheck or KLayout is missing; ``ASAP7_REQUIRE_TOOLS=1``
makes that a failure.
"""

from __future__ import annotations

import random
from itertools import pairwise
from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices import RomDecoderSpec, build_rom, rom_pins
from chipforge_asap7.devices.rom_bitcell import (
    RomArraySpec,
    RomBitcellSpec,
    build_rom_array,
)
from chipforge_asap7.devices.rom_lane import RomLaneSpec, build_rom_lane
from chipforge_asap7.devices.rom_pins import _crossing, _m3_at, _rects
from chipforge_asap7.layout.grid import GATE_PITCH
from chipforge_asap7.verification.lvs import run_lvs


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def _half(words: int, bits: int, fins: int = 2) -> RomArraySpec:
    return RomArraySpec(words // 2, bits, RomBitcellSpec(fins=fins))


@pytest.mark.parametrize("sample", [False, True], ids=["leaves", "sampled"])
@pytest.mark.parametrize(
    ("words", "bits", "fins"),
    [(16, 8, 2), (64, 32, 2), (128, 33, 2), (64, 40, 3), (1024, 148, 2)],
)
def test_plan_gives_every_bit_its_own_track_and_lift(words, bits, fins, sample):
    lane = RomLaneSpec(_half(words, bits, fins), sample=sample)
    assert [p.bit for p in lane.plan] == list(range(bits))
    assert len({p.track for p in lane.plan}) == bits
    assert len({(p.row, p.slot) for p in lane.plan}) == bits
    for p in lane.plan:
        assert p.track in lane.tracks(p.row)
        assert p.slot < lane.row_leaves(p.row)
    columns: dict[int, list[tuple[int, int]]] = {}
    for p in lane.plan:
        columns.setdefault(p.lift, []).append(
            lane.lift_span(lane.bitline_y(p.bit), p.track)
        )
    for spans in columns.values():
        spans.sort()
        for (_, hi), (lo, _) in pairwise(spans):
            assert lo - hi >= 32
    # The rows' ends leave the lifts a gate pitch on either side.
    assert lane.lift_x(0, lane.lifts - 1) < lane.x0 and lane.x1 < lane.lift_x(
        1, lane.lifts - 1
    )
    # The top rail clears the array's VSS bar, or is a VSS rail on it.
    clear = lane.half.height - lane.height
    assert clear >= 36 or (clear == 0 and lane.rows % 2 == 0)


def test_the_top_rail_keeps_off_the_vss_bar():
    """A 6-bit 1-fin half is exactly one 513 nm sample row high: its VDD rail
    would land on the bar, so the row does not fit."""
    half = RomArraySpec(8, 6, RomBitcellSpec(fins=1), strap_every=6)
    assert half.height == RomLaneSpec(_half(64, 32), sample=True).row_height
    with pytest.raises(ValueError, match="no room"):
        RomLaneSpec(half, sample=True)


@pytest.mark.parametrize("sample", [False, True], ids=["leaves", "sampled"])
def test_one_fin_array_routes_cleanly_with_m4_and_m6(sample, asap7_drc, tmp_path, require_klayout):
    """A 1-fin array (54 nm pitch) spills bitlines onto M6 and passes DRC + LVS."""
    half = _half(64, 40, fins=1)
    lane = RomLaneSpec(half, sample=sample)
    assert lane.m6_lifts > 0
    assert any(p.layer == "M6" for p in lane.plan)
    assert len({p.track for p in lane.plan}) == 40
    # DRC beside programmed half arrays
    library = _library()
    rng = random.Random(101)
    sites = {(w, b) for w in range(64) for b in range(40) if rng.random() < 0.5}
    top = library.new_cell(f"lane_f1_s{int(sample)}")
    for side, (x, lbl, edge) in enumerate(((0, "BLL", "right"), (lane.x_right, "BLR", "left"))):
        arr = build_rom_array(
            half,
            [(w - side * half.words, b) for w, b in sites if (w >= half.words) == side],
            name=f"half_f1_{int(sample)}_{side}",
            lib=library,
            bitline=lbl,
            bitline_side=edge,  # type: ignore[arg-type]
            first_word=side * half.words,
        )
        top.add(gdspy.CellReference(arr, (x, 0)))
    top.add(gdspy.CellReference(build_rom_lane(lane, lib=library)))
    assert asap7_drc(library, top, tag=top.name) == []
    # LVS on the lane itself
    l_lib = _library()
    cell = build_rom_lane(lane, lib=l_lib)
    gds = tmp_path / f"lane_f1_{int(sample)}.gds"
    l_lib.write_gds(str(gds))
    ref = tmp_path / f"lane_f1_{int(sample)}.spice"
    ref.write_text(lane.lvs_reference())
    assert run_lvs(gds, ref, tmp_path / f"lvs_f1_{int(sample)}", cell_name=cell.name).matched


@pytest.mark.parametrize(
    ("words", "bits", "fins", "sample", "replica"),
    [
        (16, 8, 2, False, False),
        (64, 32, 2, False, False),
        (128, 33, 2, False, False),
        (64, 40, 3, False, False),
        (64, 32, 2, True, False),
        (128, 33, 2, True, False),
        (64, 33, 2, True, True),
        (128, 34, 2, True, True),
        (64, 32, 2, "register", False),
        (128, 34, 2, "register", True),
    ],
)
def test_lane_between_programmed_halves_is_clean(
    words, bits, fins, sample, replica, asap7_drc
):
    half = _half(words, bits, fins)
    lane = RomLaneSpec(
        half, sample=bool(sample), register=sample == "register", replica=replica
    )
    library = _library()
    rng = random.Random(words * bits)
    sites = {(w, b) for w in range(words) for b in range(bits) if rng.random() < 0.5}
    n = half.words
    top = library.new_cell("lane_top")
    for side, (x, label, edge) in enumerate(
        ((0, "BLL", "right"), (lane.x_right, "BLR", "left"))
    ):
        array = build_rom_array(
            half,
            [(w - side * n, b) for w, b in sites if (w >= n) == side],
            name=f"half_{side}",
            lib=library,
            bitline=label,
            bitline_side=edge,  # type: ignore[arg-type]
            first_word=side * n,
        )
        top.add(gdspy.CellReference(array, (x, 0)))
    top.add(gdspy.CellReference(build_rom_lane(lane, lib=library)))
    assert asap7_drc(library, top, tag="lane") == []


@pytest.mark.parametrize(
    "sample", [False, True, "register"], ids=["leaves", "sampled", "registered"]
)
def test_lane_matches_its_unit_fin_reference(sample, tmp_path: Path, require_klayout):
    lane = RomLaneSpec(
        _half(64, 32), sample=bool(sample), register=sample == "register"
    )
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    gds = tmp_path / "lane.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(lane.lvs_reference())
    result = run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name)
    assert result.matched
    fins = sum(device[5] for device in lane.devices())
    per_bit = {False: 12, True: 14 * 4, "register": 22 * 4}[sample]
    assert fins == 32 * per_bit + (4 * 4 * lane.rows if sample else 0)
    assert result.extracted_netlist.read_text().count("M$") == fins


def test_replica_lane_matches_its_unit_fin_reference(tmp_path: Path, require_klayout):
    """The replica's leaf output is READY and it has no Q pin."""
    lane = RomLaneSpec(_half(64, 33), sample=True, replica=True)
    assert "READY" in lane.pins and "Q<32>" not in lane.pins
    assert "D<32>" not in lane.pins
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    gds = tmp_path / "lane.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(lane.lvs_reference())
    assert run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name).matched


def test_ready_keeps_its_own_track_off_the_replicas():
    lane = RomLaneSpec(_half(64, 33), sample=True, replica=True)
    assert lane.replica_bit == 32
    assert lane.replica_row == lane.rows - 1
    p = lane.plan[lane.replica_bit]
    assert p.row == lane.replica_row
    assert lane.ready_track in lane.tracks(p.row)
    assert lane.ready_track not in {q.track for q in lane.plan}
    assert abs(lane.ready_track - p.track) >= 96
    assert lane.ready_x % 48 == 12


def test_lane_with_two_rows_sampleb_joined_fails(tmp_path: Path, require_klayout):
    """Each row's SAMPLEB is its own: a reference that joins two rows' must not match."""
    lane = RomLaneSpec(_half(64, 32), sample=True)
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    gds = tmp_path / "lane.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = lane.lvs_reference()
    assert "SAMPLEB_R1" in text
    reference.write_text(text.replace("SAMPLEB_R1", "SAMPLEB_R0"))
    assert not run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name).matched


def test_lane_with_a_bit_crossed_fails(tmp_path: Path, require_klayout):
    """Two bits' BLL nets swapped in the reference must not match."""
    lane = RomLaneSpec(_half(64, 32))
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    gds = tmp_path / "lane.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = lane.lvs_reference()
    text = text.replace("MPL_B5_f0 BLL<5>", "MPL_B5_f0 BLL<6>")
    reference.write_text(text)
    assert not run_lvs(gds, reference, tmp_path / "lvs", cell_name=cell.name).matched


@pytest.mark.parametrize(
    ("words", "bits", "periphery", "sample"),
    [
        (16, 8, False, False),
        (64, 32, False, False),
        (16, 8, True, False),
        (64, 32, True, False),
        (128, 33, True, False),
        (16, 8, False, True),
        (64, 32, True, True),
        (128, 33, True, True),
        (16, 6, True, "control"),
        (64, 32, True, "control"),
        (128, 33, True, "control"),
        (16, 6, True, "register"),
        (64, 32, True, "register"),
        (128, 33, True, "register"),
    ],
    ids=[
        "16x8",
        "64x32",
        "16x8_latched",
        "64x32_latched",
        "128x33_latched",
        "16x8_sampled",
        "64x32_latched_sampled",
        "128x33_latched_sampled",
        "16x6_self_timed",
        "64x32_self_timed",
        "128x33_self_timed",
        "16x6_registered",
        "64x32_registered",
        "128x33_registered",
    ],
)
def test_rom_with_its_sense_lane_is_clean(words, bits, periphery, sample, asap7_drc):
    """The ROM with its sense lane, with the EVAL gate and address latches,
    and with the sample latches."""
    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=periphery,
        latch=periphery,
        sample=bool(sample),
        control=sample in ("control", "register"),
        register=sample == "register",
    )
    plain = RomDecoderSpec(array=RomArraySpec(words, bits), enable=periphery)
    assert spec.right_x >= plain.right_x
    assert spec.right_x >= spec.sense_lane.min_right_x
    library = _library()
    rng = random.Random(7)
    sites = {(w, b) for w in range(words) for b in range(bits) if rng.random() < 0.5}
    top = build_rom(spec, sites, lib=library)
    assert asap7_drc(library, top, tag="rom_sense") == []


def test_sense_needs_the_lane():
    with pytest.raises(ValueError, match="sense needs lane"):
        RomDecoderSpec(array=RomArraySpec(16, 8), lane=False, sense=True)


# ── Room for the macro's pins ─────────────────────────────────────────────────
def _macro(
    bits: int, strap_every: int = 16, *, register: bool = True
) -> RomDecoderSpec:
    return RomDecoderSpec(
        array=RomArraySpec(64, bits, strap_every=strap_every),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=register,
        edge_pins=True,
    )


def _q_track_is_open(lane: RomLaneSpec, row: int) -> bool:
    """A track across the row's Q columns that no bitline runs on."""
    taken = {p.track for p in lane.plan}
    return bool(lane.q_tracks(row) - taken) or (
        lane.ready_track in lane.q_tracks(row)
        and lane.plan[lane.replica_bit].row == row
    )


@pytest.mark.parametrize("bits", [12, 13, 14, 24, 27, 37, 48, 74, 96, 132])
def test_bitlines_leave_each_row_a_track_for_its_q_columns(bits):
    """These widths once took every track the Q columns cross in some row."""
    lane = _macro(bits).sense_lane
    assert all(_q_track_is_open(lane, row) for row in range(lane.rows))


@pytest.mark.parametrize("row", [0, 1])
def test_q_tracks_are_the_ones_its_column_crosses(row):
    """The plan's idea of the Q column against the column as drawn."""
    spec = _macro(16)
    lane = spec.sense_lane
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    top = build_rom_lane(lane, lib=library)
    m3 = _rects(top, "M3")
    leaf = next(p.leaf for p in lane.plan if p.row == row and p.leaf in lane.data_bits)
    shape = _m3_at(m3, *lane.q_pin(leaf))
    assert lane.q_tracks(row) == set(_crossing(shape))


def test_a_lane_with_q_labels_reserves_nothing():
    """Without pins nothing lands on those tracks, so the bitlines may use them."""
    half = RomArraySpec(32, 14)
    labelled = RomLaneSpec(half, sample=True, register=True, replica=True)
    pinned = RomLaneSpec(half, sample=True, register=True, replica=True, q_labels=False)
    assert not _q_track_is_open(labelled, 1)
    assert _q_track_is_open(pinned, 1)


@pytest.mark.parametrize(
    "bits, every", [(2, 1), (3, 2), (6, 16), (8, 16), (9, 16), (15, 16), (148, 16)]
)
def test_only_an_array_too_short_for_its_tracks_adds_straps(bits, every):
    spec = _macro(bits)
    assert spec.cells.strap_every == every
    assert spec.array.strap_every == 16


@pytest.mark.parametrize("strap_every", [16, 32, 64])
def test_one_fin_macro_keeps_requested_strap_interval(strap_every):
    """M4+M6 lane routing lets 1-fin macros keep strap_every=16/32/64 without collapsing to 4."""
    spec = RomDecoderSpec(
        array=RomArraySpec(256, 148, RomBitcellSpec(fins=1), strap_every=strap_every),
        flow_through=True,
        edge_pins=True,
    )
    assert spec.cells.strap_every == strap_every
    assert spec.sense_lane.m6_lifts > 0


@pytest.mark.parametrize(("bits", "fins", "strap"), [(200, 2, 16), (200, 1, 64), (280, 2, 16), (280, 1, 64)])
def test_wide_flow_through_macros_escape_all_pins(bits, fins, strap):
    """M6 pin-escape fallback lifts the flow-through pin ceiling past 200-280 bits."""
    spec = RomDecoderSpec(
        array=RomArraySpec(256, bits, RomBitcellSpec(fins=fins), strap_every=strap),
        flow_through=True,
        edge_pins=True,
    )
    library = _library()
    top = build_rom(spec, [(0, 0), (255, bits - 1)], lib=library)
    labels = {label.text for label in top.get_labels(depth=0)}
    assert {f"Q[{b}]" for b in range(bits)} <= labels
    assert {f"A[{i}]" for i in range(8)} <= labels
    assert {"CLK", "RESETN", "VDD", "VSS"} <= labels


def test_a_tighter_strap_interval_is_kept():
    spec = _macro(30, strap_every=4)
    assert spec.cells.strap_every == 4


def test_one_bit_has_no_room_for_a_lane_row():
    with pytest.raises(ValueError, match="no room"):
        _macro(1).sense_lane  # noqa: B018


@pytest.mark.parametrize(
    "bits, register",
    [(8, True), (12, True), (24, True), (48, True), (174, True), (150, False)],
)
def test_widths_once_refused_get_their_pins(bits, register):
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    top = build_rom(_macro(bits, register=register), lib=library)
    labels = {label.text for label in top.get_labels()}
    assert {f"Q[{b}]" for b in range(bits)} <= labels


def test_a_pin_shut_out_of_the_first_routing_pass_goes_first(monkeypatch):
    """One pure-M4 pass refuses a saturated 200-bit latched macro; retrying with M6 builds it."""
    refused = []
    route = rom_pins._route_in_order

    def spy(order, *args, **kwargs):
        result = route(order, *args, **kwargs)
        refused.append(result.port if isinstance(result, rom_pins._Pin) else None)
        # The pin a pass refuses heads the next one.
        assert len(refused) == 1 or refused[-2] in (None, order[0].port)
        return result

    monkeypatch.setattr(rom_pins, "_route_in_order", spy)
    monkeypatch.setattr(rom_pins, "_rising", lambda pins: pytest.fail("the first order routes it"))
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    top = build_rom(_macro(200, register=False), lib=library)
    assert refused[0] is not None and refused[-1] is None
    assert {f"Q[{b}]" for b in range(200)} <= {label.text for label in top.get_labels()}


@pytest.mark.parametrize(
    ("words", "logical_bits", "fins", "mux", "sample", "replica"),
    [
        (32, 16, 2, 2, False, False),
        (32, 16, 2, 2, True, True),
        (32, 16, 2, 2, "register", True),
        (32, 16, 2, 4, "register", True),
        (32, 16, 1, 2, "register", True),
        (32, 16, 1, 4, "register", True),
        (32, 16, 1, 8, True, True),
    ],
    ids=[
        "f2_m2_leaves",
        "f2_m2_sampled_rep",
        "f2_m2_reg_rep",
        "f2_m4_reg_rep",
        "f1_m2_reg_rep",
        "f1_m4_reg_rep",
        "f1_m8_sampled_rep",
    ],
)
def test_mux_lane_drc_and_lvs(
    words, logical_bits, fins, mux, sample, replica, asap7_drc, tmp_path, require_klayout
):
    """Muxed sense lanes (f1/f2, M=2/4, with replica) pass DRC beside halves and KLayout LVS."""
    phys_bits = logical_bits * mux + (1 if replica else 0)
    half = _half(words, phys_bits, fins=fins)
    lane = RomLaneSpec(
        half,
        sample=bool(sample),
        register=sample == "register",
        replica=replica,
        mux=mux,
    )
    assert lane.logical_data_bits == logical_bits
    assert len(lane.plan) == phys_bits
    assert len(lane.leaf_plan) == logical_bits + (1 if replica else 0)
    for w in range(mux):
        assert f"YSEL<{w}>" in lane.pins

    # DRC beside programmed half arrays
    library = _library()
    rng = random.Random(words * phys_bits + mux)
    sites = {
        (w, b) for w in range(words) for b in range(phys_bits) if rng.random() < 0.5
    }
    n = half.words
    top = library.new_cell(f"lane_mux{mux}_f{fins}")
    for side, (x, lbl, edge) in enumerate(
        ((0, "BLL", "right"), (lane.x_right, "BLR", "left"))
    ):
        arr = build_rom_array(
            half,
            [(w - side * n, b) for w, b in sites if (w >= n) == side],
            name=f"half_m{mux}_{side}",
            lib=library,
            bitline=lbl,
            bitline_side=edge,  # type: ignore[arg-type]
            first_word=side * n,
        )
        top.add(gdspy.CellReference(arr, (x, 0)))
    top.add(gdspy.CellReference(build_rom_lane(lane, lib=library)))
    assert asap7_drc(library, top, tag=top.name) == []

    # LVS on the lane itself
    l_lib = _library()
    cell = build_rom_lane(lane, lib=l_lib)
    gds = tmp_path / "lane.gds"
    l_lib.write_gds(str(gds))
    ref = tmp_path / "lane.spice"
    ref.write_text(lane.lvs_reference())
    result = run_lvs(gds, ref, tmp_path / "lvs", cell_name=cell.name)
    assert result.matched
    fins_total = sum(d[5] for d in lane.devices())
    assert result.extracted_netlist.read_text().count("M$") == fins_total


@pytest.mark.parametrize("mux", [2, 4, 8], ids=["m2_k", "m4_k", "m8_k"])
def test_mux_keeper_lane_drc_and_lvs(
    mux: int, asap7_drc, tmp_path: Path, require_klayout
):
    """Muxed sense lanes with 1-fin 2-stack post-mux keepers on SAL/SAR pass DRC + LVS."""
    logical_bits = 8
    phys_bits = logical_bits * mux + 1
    half = _half(32, phys_bits, fins=1)
    lane = RomLaneSpec(half, sample=True, keeper=True, replica=True, mux=mux)
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    assert asap7_drc(library, cell, tag=f"lane_m{mux}_k") == []
    gds = tmp_path / f"lane_m{mux}_k.gds"
    library.write_gds(str(gds))
    ref = tmp_path / f"lane_m{mux}_k.spice"
    ref.write_text(lane.lvs_reference())
    result = run_lvs(gds, ref, tmp_path / "lvs", cell_name=cell.name)
    assert result.matched
    fins_total = sum(d[5] for d in lane.devices())
    assert result.extracted_netlist.read_text().count("M$") == fins_total


def test_selective_precharge_lane_validation():
    with pytest.raises(ValueError, match="selective_precharge requires mux > 1"):
        RomLaneSpec(_half(32, 16), sample=True, mux=1, selective_precharge=True)


@pytest.mark.parametrize(
    ("logical_bits", "fins", "mux", "keeper", "register"),
    [
        (16, 2, 2, False, False),
        (16, 2, 4, False, False),
        (16, 2, 8, False, False),
        (16, 2, 2, True, False),
        (16, 2, 4, True, True),
        (16, 2, 8, True, True),
        (16, 1, 2, False, False),
        (16, 1, 4, False, True),
        (16, 1, 8, False, False),
        (16, 1, 2, True, False),
        (16, 1, 4, True, False),
        (16, 1, 8, True, True),
    ],
    ids=[
        "f2_m2_sp",
        "f2_m4_sp",
        "f2_m8_sp",
        "f2_m2_sp_k",
        "f2_m4_sp_rk",
        "f2_m8_sp_rk",
        "f1_m2_sp",
        "f1_m4_sp_r",
        "f1_m8_sp",
        "f1_m2_sp_k",
        "f1_m4_sp_k",
        "f1_m8_sp_rk",
    ],
)
def test_selective_precharge_lane_drc_and_lvs(
    logical_bits,
    fins,
    mux,
    keeper,
    register,
    asap7_drc,
    tmp_path: Path,
    require_klayout,
):
    """Selective-precharge sense lanes (M=2/4/8, f1/f2, replica=True, keeper=False/True)
    expose collision-free lead columns and pass DRC beside halves + KLayout flat LVS."""
    words = 32
    phys_bits = logical_bits * mux + 1
    half = _half(words, phys_bits, fins=fins)
    lane = RomLaneSpec(
        half,
        sample=True,
        register=register,
        keeper=keeper,
        replica=True,
        mux=mux,
        selective_precharge=True,
    )
    # Pin & exact M3 lead column layout: col 0=PRECH_SELN, cols 1..M=YSEL,
    # col M+1=M3-empty latch_align_x (AL_HOLD), col M+2=SAMPLE.
    assert "PRECH_SELN" in lane.pins and "PRECHN" not in lane.pins
    assert lane.prech_seln_x == lane.prechn_x == lane.sense_x + GATE_PITCH
    for w in range(mux):
        assert f"YSEL<{w}>" in lane.pins
        assert lane.ysel_x(w) == lane.sense_x + (2 + w) * GATE_PITCH
    assert lane.latch_align_x == lane.sense_x + (2 + mux) * GATE_PITCH
    assert lane.sample_x == lane.sense_x + (3 + mux) * GATE_PITCH
    assert lane.latch_align_x == lane.sample_x - GATE_PITCH

    # Replica leaf ties all M ways to BLL<rep>/BLR<rep>, with distinct per-way
    # PRECHNL<0..M-1> gates so 1-hot YSEL enables exactly 1 precharge PMOS.
    rep_leaf = lane.replica_leaf
    rep_row = lane.leaf_plan[rep_leaf].row
    rep_pre = [
        d
        for d in lane.devices()
        if d[0].startswith(("MPML", "MPMR")) and d[0].endswith(f"_B{rep_leaf}")
    ]
    assert len(rep_pre) == 2 * mux
    assert {d[2] for d in rep_pre} == {f"PRECHNL{w}_R{rep_row}" for w in range(mux)}

    # DRC beside programmed half arrays
    library = _library()
    rng = random.Random(words * phys_bits + mux + int(keeper))
    sites = {
        (w, b) for w in range(words) for b in range(phys_bits) if rng.random() < 0.5
    }
    n = half.words
    top = library.new_cell(f"lane_sp_m{mux}_f{fins}_k{int(keeper)}")
    for side, (x, lbl, edge) in enumerate(
        ((0, "BLL", "right"), (lane.x_right, "BLR", "left"))
    ):
        arr = build_rom_array(
            half,
            [(w - side * n, b) for w, b in sites if (w >= n) == side],
            name=f"half_sp_m{mux}_{side}",
            lib=library,
            bitline=lbl,
            bitline_side=edge,  # type: ignore[arg-type]
            first_word=side * n,
        )
        top.add(gdspy.CellReference(arr, (x, 0)))
    lane_cell = build_rom_lane(lane, lib=library)
    top.add(gdspy.CellReference(lane_cell))
    assert asap7_drc(library, top, tag=top.name) == []

    # Verify col M+1 (latch_align_x) carries zero M3 inside the lane.
    m3_rects = _rects(lane_cell, "M3")
    assert not any(
        x0 < lane.latch_align_x < x1 for x0, _y0, x1, _y1 in m3_rects
    )

    # KLayout flat LVS on the lane itself
    l_lib = _library()
    cell = build_rom_lane(lane, lib=l_lib)
    gds = tmp_path / "lane_sp.gds"
    l_lib.write_gds(str(gds))
    ref = tmp_path / "lane_sp.spice"
    ref.write_text(lane.lvs_reference())
    result = run_lvs(gds, ref, tmp_path / "lvs", cell_name=cell.name)
    assert result.matched
    fins_total = sum(d[5] for d in lane.devices())
    assert result.extracted_netlist.read_text().count("M$") == fins_total


def test_selective_precharge_lane_swapped_way_fails(tmp_path: Path, require_klayout):
    """Swapping PRECHNL0 and PRECHNL1 on a lane bitline precharger must fail LVS."""
    half = _half(32, 8 * 4 + 1, fins=2)
    lane = RomLaneSpec(half, sample=True, replica=True, mux=4, selective_precharge=True)
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    gds = tmp_path / "lane_sp.gds"
    library.write_gds(str(gds))
    ref = tmp_path / "lane_sp.spice"
    text = lane.lvs_reference()
    r0 = lane.leaf_plan[0].row
    b0 = lane.phys_bit_of(0, 0)
    old = f"MPML0_B0_f0 BLL<{b0}> PRECHNL0_R{r0} VDD"
    new = f"MPML0_B0_f0 BLL<{b0}> PRECHNL1_R{r0} VDD"
    assert old in text
    ref.write_text(text.replace(old, new, 1))
    assert not run_lvs(gds, ref, tmp_path / "lvs", cell_name=cell.name).matched


@pytest.mark.parametrize(
    ("mux", "vt", "selective_precharge"),
    [
        (2, "lvt", False),
        (8, "lvt", False),
        (8, "slvt", True),
    ],
)
def test_skew_sense_and_periph_vt_lane_drc_and_lvs(
    mux, vt, selective_precharge, asap7_drc, tmp_path: Path, require_klayout
):
    """Skewed-sense + LVT/SLVT lane keeps MNA/MNB RVT, replica at top row, and passes DRC + LVS."""
    logical_bits = 8
    phys_bits = logical_bits * mux + 1
    half = _half(32, phys_bits, fins=1)
    lane = RomLaneSpec(
        half,
        vt=vt,
        sample=True,
        replica=True,
        mux=mux,
        selective_precharge=selective_precharge,
        skew_sense=True,
    )
    assert lane.replica_bit == logical_bits * mux and lane.replica_row == lane.rows - 1
    assert f"_{vt}" in lane.cell_name and "_sk_" in lane.cell_name
    library = _library()
    cell = build_rom_lane(lane, lib=library)
    assert asap7_drc(library, cell, tag=f"lane_sk_{vt}_m{mux}") == []
    gds = tmp_path / "lane_sk.gds"
    library.write_gds(str(gds))
    ref = tmp_path / "lane_sk.spice"
    ref.write_text(lane.lvs_reference())
    result = run_lvs(gds, ref, tmp_path / "lvs", cell_name=cell.name)
    assert result.matched
    fins_total = sum(d[5] for d in lane.devices())
    assert result.extracted_netlist.read_text().count("M$") == fins_total
