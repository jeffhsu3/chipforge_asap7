"""End-to-end verification of the ASAP7 sequential-wordline streaming NOR ROM.

Covers:
- Spec validation, way-fastest word mapping, and chipforge_backend integration.
- Full-macro ``gdscheck`` DRC across mux 1/2/4, banks 1/2, selective precharge,
  M5 power mesh, scaled FE drivers, and wide arrays with center-lane well taps.
- KLayout flat LVS against ``macro.cdl`` plus negative control.
- Extracted-GDS switch-level simulation vs. ``iverilog`` behavioral ``macro.v``
  over full walk, stalls (``CE=0``), hierarchical carries (``YSEL -> FINE ->
  COARSE``), half crossing, wrap-around, and synchronous ``REWIND``.
- Package deliverables: V1-only ``frozen_geometry_sha256`` and ``abstract.lef``
  invariance across two ROM images, OpenROAD LEF check, and OpenSTA Liberty
  timing and CE/REWIND-gated power checks.
- BSIM-CMG 107 ngspice transient walk (including ``FINE -> COARSE`` carry,
  ``CE=0`` stall, and ``REWIND``) plus scaled energy and leakage.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.chipforge_backend.nor_rom import (
    nor_plan_geometry,
    nor_rom_lunit_name,
    nor_rom_spec,
    plan_nor_rom,
)
from chipforge_asap7.devices import rom_search, rom_timing
from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
from chipforge_asap7.devices.rom_decoder import (
    END_CPP,
    GATE_PITCH,
    SEGMENT_GRID,
    WELL_TAP_REACH,
    RomDecoderSpec,
    _clear_tip_touches,
    build_rom,
)
from chipforge_asap7.devices.rom_lane import M5_PITCH, build_rom_lane
from chipforge_asap7.devices.rom_netlist import rom_macro_cdl, rom_macro_ports
from chipforge_asap7.devices.rom_package import (
    sites_from_words,
    spec_from_record,
    spec_record,
    write_rom_package,
)
from chipforge_asap7.devices.rom_shift import SHIFT_STAGE_CPP, build_rom_shift_row
from chipforge_asap7.devices.rom_views import estimate_timing, rom_macro_verilog
from chipforge_asap7.layout.layers import LAYERS
from chipforge_asap7.layout.rules import M4_PITCH
from chipforge_asap7.verification import lvs as lvs_mod


def _has_tool(name: str) -> bool:
    return shutil.which(name) is not None


def _extract_macro(tmp_path: Path, spec: RomDecoderSpec, sites: list[tuple[int, int]]):
    gdstk = pytest.importorskip("gdstk")
    from chipforge_asap7.verification import connectivity as cv

    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    build_rom(spec, sites, name="seq_test", lib=lib)
    gds = tmp_path / "seq_test.gds"
    lib.write_gds(str(gds))
    flat = (
        next(
            c for c in gdstk.read_gds(str(gds), unit=1e-6).cells if c.name == "seq_test"
        )
        .copy("flat")
        .flatten()
    )
    cell = gdstk.Cell("merged")
    for layer, datatype in {(p.layer, p.datatype) for p in flat.polygons}:
        same = [p for p in flat.polygons if (p.layer, p.datatype) == (layer, datatype)]
        cell.add(*gdstk.boolean(same, [], "or", layer=layer, datatype=datatype))
    cell.add(*flat.labels)
    gates = gdstk.boolean(
        cv.layer_polygons(cell, cv.GATE),
        cv.layer_polygons(cell, cv.GCUT),
        "not",
        precision=1e-6,
    )
    channels = gdstk.boolean(
        cv.layer_polygons(cell, cv.ACTIVE), gates, "and", precision=1e-6
    )
    devices, labels = cv.extract_connectivity(cell, expected_channels=len(channels))
    net = {name: next(iter(ids)) for name, ids in labels.items() if ids}
    return devices, labels, net


def _settle_macro(devices, labels, inputs, held):
    """Switch-level settle for extracted sequential ROM macro."""
    source = {
        **{nid: 1 for nid in labels["VDD"]},
        **{nid: 0 for nid in labels["VSS"]},
        **inputs,
    }
    nets = {t for d in devices for t in (*d["terminals"], d["gate"])} | set(held)
    value = {**held, **source}
    known = {k: val for k, val in value.items() if val is not None}
    for _ in range(512):
        parent: dict = {}

        def find(n, parent=parent):
            parent.setdefault(n, n)
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        on = []
        for d in devices:
            g = value.get(d["gate"])
            if g is not None and g == (0 if d["pmos"] else 1):
                on.append(d["terminals"])
        for a, b in on:
            if a not in source and b not in source:
                parent[find(a)] = find(b)
        reach: dict = {}
        for a, b in on:
            for n, other in ((a, b), (b, a)):
                if other in source and n not in source:
                    reach.setdefault(find(n), set()).add(source[other])
        charge: dict = {}
        for n in nets - source.keys():
            charge.setdefault(find(n), set()).add(known.get(n))
        new = dict(source)
        fights = set()
        for n in nets - source.keys():
            root = find(n)
            levels = reach.get(root)
            if levels is None:
                levels = charge[root] - {None}
            elif len(levels) > 1:
                fights.add(root)
            val = next(iter(levels)) if len(levels) == 1 else None
            new[n] = val
            if val is not None:
                known[n] = val
        if new == value:
            assert not fights, "VDD shorted to VSS"
            return value
        value = new
    raise AssertionError("extracted sequential ROM netlist did not settle")


# ── Spec, mapping, and backend tests ──────────────────────────────────────────


def test_sequential_spec_validation_and_ports():
    spec = RomDecoderSpec(
        RomArraySpec(words=64, bits=16), mux=2, banks=1, sequential=True, edge_pins=True
    )
    assert spec.sequential is True
    assert spec.flow_through is True
    assert spec.chip_enable is True
    assert spec.predecode is False
    assert spec.latch is False
    assert spec.coarse_stages == 4  # 32 wordlines / 8

    ports = rom_macro_ports(spec)
    assert "CLK" in ports
    assert "RESETN" in ports
    assert "CE" in ports
    assert "REWIND" in ports
    assert "Q[0]" in ports and "Q[15]" in ports
    assert not any(p.startswith("A") for p in ports)

    # Way-fastest word mapping: word = (wl << mux_bits) | way
    for w in range(64):
        wl, phys_bit = spec.map_site(w, 0)
        assert wl == w >> 1
        assert (phys_bit - spec.sense_lane.data_phys_offset) == (w & 1)

    with pytest.raises(ValueError):
        RomDecoderSpec(RomArraySpec(64, 16), sequential=True, register=True)
    with pytest.raises(ValueError):
        RomDecoderSpec(RomArraySpec(64, 16), sequential=True, lane=False)
    with pytest.raises(ValueError):
        RomDecoderSpec(RomArraySpec(64, 16), sequential=True, interleave=16)
    with pytest.raises(ValueError):
        RomDecoderSpec(RomArraySpec(8, 16), sequential=True)


def test_nor_rom_backend_sequential_helpers():
    s = nor_rom_spec(256, 32, column_mux=2, banks=2, sequential=True)
    assert s.sequential and s.chip_enable and s.flow_through
    assert s.predecoder_driver_fingers >= 4

    guarded = nor_rom_spec(
        256, 32, column_mux=2, banks=2, sequential=True, ce_paced=True,
        bitcell_vt="sram", far_replica=True, ready_delay=24, hold_eval=True,
        taper_sample=True, compact_latch=True, control_inset_cpp=0,
    )
    geometry, options = nor_plan_geometry(guarded)
    assert geometry["array.bitcell.vt"] == "sram" and geometry["periph-vt"] == "rvt"
    assert nor_rom_spec(256, 32, **options).macro_name == guarded.macro_name

    name = nor_rom_lunit_name(1024, 32, column_mux=2, banks=2, sequential=True)
    assert "_ce_seq" in name

    # The carry's two trips across the coarse row put the best 1024-word
    # shape just past 2 ns at slow.
    plan = plan_nor_rom(
        1024, 132, target_period_ps=2400.0, corner="slow", sequential=True
    )
    assert plan.met
    assert plan.geometry.get("sequential") is True
    assert plan.spec_kwargs.get("sequential") is True

    with pytest.raises(ValueError):
        nor_rom_spec(64, 16, read_mode="two_phase", sequential=True)

    # The planned macro is the one evaluated: its keyword arguments rebuild the
    # same FE drivers and shift pulse, hence the same cell.
    assert nor_rom_spec(1024, 132, **plan.spec_kwargs).cell_name == plan.spec.cell_name


def test_shape_trials_rederive_sequential_scaling():
    """A shape trial resizes automatic drivers and timers and keeps overrides."""
    base = nor_rom_spec(1024, 148, column_mux=1, sequential=True)
    fins, vt = base.array.bitcell.fins, base.array.bitcell.vt
    assert base.predecoder_driver_fingers == 16
    for mux in (2, 4, 8):
        trial = rom_search._trial(base, fins, 1, mux, False, vt, False)
        fresh = nor_rom_spec(1024, 148, column_mux=mux, sequential=True)
        assert trial.predecoder_driver_fingers == fresh.predecoder_driver_fingers
        assert trial.shift_delay == fresh.shift_delay
        assert trial.done_delay == fresh.done_delay < base.done_delay
    pinned = replace(
        base, done_delay=int(base.done_delay), shift_delay=12, predecoder_driver_fingers=6
    )
    trial = rom_search._trial(pinned, fins, 1, 8, False, vt, False)
    assert (trial.shift_delay, trial.predecoder_driver_fingers) == (12, 6)
    assert trial.done_delay == base.done_delay
    # An explicit 2 is kept; the FE NAND stays at 2 fingers (4 do not fit its band).
    explicit = RomDecoderSpec(RomArraySpec(1024, 32), sequential=True, predecoder_driver_fingers=2)
    assert explicit.predecoder_driver_fingers == 2
    assert base.predecoder_nand_fingers == 2
    assert RomDecoderSpec(RomArraySpec(256, 32)).predecoder_driver_fingers == 2


def test_sequential_timers_are_stacked_where_that_narrows_the_controller():
    spec = nor_rom_spec(64, 32, column_mux=1, sequential=True)
    assert spec.stacked_delay is None and spec.stacked_timers
    assert "_sd" in spec.cell_name
    stacked = spec.control_row
    plain = replace(spec, stacked_delay=False)
    assert "_sd" not in plain.cell_name
    assert stacked.stacked_done and stacked.stacked_shift
    assert stacked.columns <= plain.control_row.columns
    # The shorter timer saves columns on two rows. On three it can fit
    # within the width already required by another row.
    two = replace(stacked, rows=2)
    assert two.columns < replace(two, stacked_done=False, stacked_shift=False).columns
    # The default follows `sequential` through a replace, too.
    assert replace(nor_rom_spec(64, 32, column_mux=1), sequential=True).stacked_timers
    # An address-decoded read has a DONE timer only with flow-through.
    with pytest.raises(ValueError, match="stacked_delay needs a sequential or flow-through"):
        replace(nor_rom_spec(64, 32, column_mux=1, read_mode="two_phase"), stacked_delay=True)


def test_sequential_done_uses_the_sample_path_for_its_geometry():
    wide = nor_rom_spec(1024, 192, sequential=True)
    done = next(g for g in wide.control_row.gates if g.out == "DONE")
    assert wide.done_delay == 27 and done.ins == ("SN",)
    assert done.chain.stages == (4, 4, 2)
    assert replace(wide, stacked_delay=False).done_delay == 27

    muxed = replace(nor_rom_spec(64, 32, column_mux=2), sequential=True)
    ctrl = muxed.control_row
    gates = {g.out: g for g in ctrl.gates}
    assert muxed.done_delay == 3 and not ctrl.stacked_done
    assert [(gates[n].kind, gates[n].ins) for n in ("DL0", "DL1", "DONE")] == [
        ("inv", ("SAMPLE_ACKB",)), ("inv", ("DL0",)), ("inv", ("DL1",)),
    ]
    assert gates["P2DONE"].chain.stages == (3, 2)
    single = replace(muxed, done_delay=1)
    assert next(g for g in single.control_row.gates if g.out == "DONE").ins == ("SAMPLE_ACKB",)


def test_sequential_cli_preserves_an_explicit_done_delay():
    from chipforge_asap7.devices.cli import parse_spec

    args = ["--array.words", "64", "--array.bits", "32", "--mux", "2", "--sequential"]
    options = dict(description="Sequential ROM", hide=("predecoder_placement",))
    assert parse_spec(RomDecoderSpec, args, **options).spec.done_delay == 3
    explicit = parse_spec(RomDecoderSpec, [*args, "--done-delay", "15"], **options).spec
    assert explicit.done_delay == replace(explicit, mux=1).done_delay == 15


def test_automatic_done_outside_the_routed_table_uses_plain_inverters():
    wide = RomDecoderSpec(RomArraySpec(64, 472, RomBitcellSpec(fins=2)), sequential=True)
    ctrl = wide.control_row
    assert wide.done_delay == 53 and not ctrl.stacked_done
    assert replace(wide, done_delay=int(wide.done_delay)).control_row.cell_name == ctrl.cell_name
    gates = {g.out: g for g in ctrl.gates}
    source = "SN"
    for out in [*(f"DL{i}" for i in range(wide.done_delay - 1)), "DONE"]:
        assert gates[out].kind == "inv" and gates[out].ins == (source,)
        source = out


def test_mux2_buffer_placement_uses_the_narrower_routable_order():
    selected = nor_rom_spec(64, 32, column_mux=2, sequential=True).control_row
    two = replace(selected, rows=2)
    three = replace(two, rows=3, done_delay=15, stacked_done=True)
    selects = ("YSELB0", "YSEL<0>", "YSELB1", "YSEL<1>")
    for ctrl, buffers_first, max_columns in ((two, True, 115), (three, False, 84)):
        positions = {name: (g.row, g.column) for name, g in ctrl.placed_gates.items()}
        assert all((positions[n] < positions["P1_RAW"]) == buffers_first for n in selects)
        assert ctrl.columns <= max_columns
        # Shared GDS libraries key controller masters, including their pins, by name.
        assert ("_ysel_first" in ctrl.cell_name) == buffers_first


@pytest.mark.parametrize(
    ("words", "bits", "mux", "rows"), [(64, 32, 2, 3), (256, 8, 1, 2)]
)
def test_sequential_fold_minimizes_macro_footprint(monkeypatch, words, bits, mux, rows):
    def spec():
        # The fold is chosen on the side-by-side layout; the inset moves that fold.
        return nor_rom_spec(words, bits, column_mux=mux, sequential=True, control_inset_cpp=0)

    selected = spec()
    areas = {}
    for count in (2, 3):
        with monkeypatch.context() as fixed:
            fixed.setattr(RomDecoderSpec, "_sequential_control_rows", (count,))
            trial = spec()
            lib = gdspy.current_library = gdspy.GdsLibrary(unit=1e-9, precision=1e-12)
            (x0, y0), (x1, y1) = build_rom(trial, (), lib=lib).get_bounding_box()
            areas[count] = (x1 - x0) * (y1 - y0)
            assert rom_search.rom_metrics(trial).height_nm == pytest.approx(y1 - y0)
            if count == rows:
                assert selected.control_row == trial.control_row
    assert selected.control_row.rows == min(areas, key=areas.__getitem__) == rows


@pytest.mark.parametrize(
    ("words", "bits", "options"),
    [
        (64, 32, {"column_mux": 2}),
        # A paced macro's CLK limit is its pulse widths; its read interval still counts.
        (16, 104, {"fins": 1, "strap_every": 64, "ce_paced": True}),
    ],
)
def test_smaller_sequential_fold_must_meet_the_previous_period(monkeypatch, words, bits, options):
    assert nor_rom_spec(words, bits, sequential=True, **options).control_row.rows == 3
    estimate = rom_search.estimate_timing

    def slower_three_rows(spec, pins):
        timing = estimate(spec, pins)
        if spec.control_row.rows == 3:
            timing = replace(timing, min_period=timing.min_period + 100)
        return timing

    monkeypatch.setattr(rom_search, "estimate_timing", slower_three_rows)
    assert nor_rom_spec(words, bits, sequential=True, **options).control_row.rows == 2


def test_sequential_fold_timing_with_local_output_pins():
    pinned = nor_rom_spec(64, 32, column_mux=2, sequential=True)
    local = replace(pinned, edge_pins=False)
    assert local.control_row == pinned.control_row
    edge_timing = estimate_timing(pinned, {"Q[0]": 5.0})
    local_timing = estimate_timing(local, {"Q<0>": 5.0})
    assert (local_timing.min_period, local_timing.clk_q, local_timing.slew) == pytest.approx(
        (edge_timing.min_period, edge_timing.clk_q, edge_timing.slew)
    )


@pytest.mark.parametrize(("words", "bits", "mux", "offset"), [(64, 32, 2, 36), (1024, 192, 1, 50)])
def test_inset_controller_fits_inside_the_decoder_and_shrinks_both_axes(words, bits, mux, offset):
    ordinary = nor_rom_spec(words, bits, column_mux=mux, sequential=True, control_inset_cpp=0)
    inset = nor_rom_spec(words, bits, column_mux=mux, sequential=True, control_inset_cpp=offset)
    assert inset.control_row == ordinary.control_row
    assert inset.macro_name != ordinary.macro_name
    assert inset.right_x < ordinary.right_x
    assert inset.effective_gap < ordinary.effective_gap
    assert inset.coarse_y < ordinary.coarse_y
    left, right = inset.control_window
    for row in range(6):
        assert all(hi <= left or lo >= right for lo, hi in inset.fills(row))
        assert right in inset.row_well_taps(row)
    assert inset.control_terminal_y > max(inset.channel_track_y.values())
    assert inset.interface_points["CLK"][1] > inset.control_terminal_y
    if inset.sample_feedback:
        leg = (inset.control_terminal_y - inset.channel_track_y["SAMPLE_ACKB"]) / 1000
        assert inset.sample_return_segments[-1] == ("M3", leg)


def test_inset_control_rejects_a_clock_riser_in_the_window():
    with pytest.raises(ValueError, match="riser"):
        nor_rom_spec(64, 32, column_mux=2, sequential=True, control_inset_cpp=24)
    with pytest.raises(ValueError, match="requires a sequential ROM"):
        nor_rom_spec(64, 32, control_inset_cpp=36)


def test_sequential_macros_place_the_controller_inset_by_default():
    spec = nor_rom_spec(64, 32, column_mux=2, sequential=True)
    assert spec.control_inset_cpp is None and spec.inset_cpp is not None
    assert replace(spec, done_delay=spec.done_delay).inset_cpp == spec.inset_cpp
    side = nor_rom_spec(64, 32, column_mux=2, sequential=True, control_inset_cpp=0)
    assert side.inset_cpp is None and side.macro_name != spec.macro_name
    assert "_inset" in spec.macro_name and "_inset" not in side.macro_name
    addressed = nor_rom_spec(64, 32, column_mux=2)
    assert addressed.inset_cpp is None
    for placed in (spec, side, addressed):
        replay = spec_from_record(json.loads(json.dumps(spec_record(placed))))
        assert replay.macro_name == placed.macro_name
        assert replay.half_xs == placed.half_xs
    with pytest.raises(ValueError, match="nonnegative integer or auto"):
        nor_rom_spec(64, 32, column_mux=2, sequential=True, control_inset_cpp=-1)


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "selective", "paced"),
    [
        (16, 104, 1, 1, False, True),
        (32, 52, 1, 1, False, False),
        (256, 52, 1, 1, False, False),
        (2048, 355, 2, 1, True, True),
        (4096, 355, 4, 2, True, True),
        (16384, 72, 8, 2, False, False),
    ],
)
def test_auto_controller_inset_scales_to_weight_roms(words, bits, mux, banks, selective, paced):
    ordinary = nor_rom_spec(
        words, bits, column_mux=mux, banks=banks, fins=1, strap_every=64,
        sequential=True, ce_paced=paced, selective_precharge=False, control_inset_cpp=0,
    )
    if selective:
        # Preserve this placement regression with an explicit timer. The
        # automatic timer must refuse a bank that missed word 1 in SPICE.
        with pytest.raises(ValueError, match="fails read-0 at fast"):
            replace(ordinary, selective_precharge=True)
        ordinary = replace(ordinary, selective_precharge=True, prech_delay=20 if banks == 1 else 24)
    compact = replace(ordinary, control_inset_cpp="auto")
    assert compact.inset_cpp is not None
    manual = replace(ordinary, control_inset_cpp=compact.inset_cpp)
    assert compact.macro_name == manual.macro_name
    assert compact.channel_track_y == manual.channel_track_y
    assert compact.control_row == ordinary.control_row
    width, height = rom_search._macro_dimensions(ordinary)
    w, h = rom_search._macro_dimensions(compact)
    assert w <= width and h <= height and w * h < width * height
    if banks == 2:
        assert set(dict(compact.coarse_riser_segments)) == {"M3", "M5"}
        assert all(
            compact.bot_bridge_tracks[n] < compact.top_bridge_tracks[n]
            for n in compact.lane_bridge_nets
        )
    for row in range(compact.interleave):
        assert all(b - a <= 2 * WELL_TAP_REACH for a, b in pairwise(compact.row_well_taps(row)))


def test_auto_controller_inset_is_searched_once_per_layout(monkeypatch):
    searches = []
    search = rom_search._search_control_inset

    def counted(spec, ordinary):
        searches.append(spec.array.words)
        return search(spec, ordinary)

    monkeypatch.setattr(rom_search, "_search_control_inset", counted)
    monkeypatch.setattr(rom_search, "_CONTROL_INSETS", type(rom_search._CONTROL_INSETS)())
    spec = nor_rom_spec(16, 104, fins=1, strap_every=64, sequential=True, control_inset_cpp="auto")
    # The CLI rebuilds a spec for its timer setting before it builds the package.
    again = replace(spec, done_delay=spec.done_delay)
    assert again.inset_cpp == spec.inset_cpp is not None
    assert searches == [16]
    _ = replace(spec, gap=8100).inset_cpp
    assert searches == [16, 16]


@pytest.mark.parametrize("offset", [0, 36])
def test_coarse_clock_channel_run_counts_in_both_floorplans(monkeypatch, offset):
    # Both floorplans route CPHI1, CPHI2 and PTR_RSTN along the M4 channel from
    # the controller to their risers, so both models must see that wire.
    spec = nor_rom_spec(64, 32, column_mux=2, sequential=True, control_inset_cpp=offset)
    assert spec.control_pin_x("CPHI1") != spec.coarse_clk_x("CPHI1")
    wires = rom_timing.wire_estimates(spec)
    period = estimate_timing(spec, {"Q[0]": 5.0}).min_period
    riser_x = RomDecoderSpec.coarse_clk_x
    clocks = ("CPHI1", "CPHI2", "PTR_RSTN")

    def over_the_pin(self, net):
        return self.control_pin_x(net) if net in clocks else riser_x(self, net)

    monkeypatch.setattr(RomDecoderSpec, "coarse_clk_x", over_the_pin)
    direct = rom_timing.wire_estimates(spec)
    assert all(direct[net][0] < wires[net][0] for net in clocks)
    assert estimate_timing(spec, {"Q[0]": 5.0}).min_period < period


def test_auto_controller_keeps_ordinary_layout_when_the_envelope_is_tied():
    ordinary = nor_rom_spec(32, 52, fins=1, strap_every=64, sequential=True, control_inset_cpp=0)
    compact = replace(ordinary, control_inset_cpp="auto")
    assert compact.inset_cpp is not None
    with_gap = replace(compact, gap=8100)
    assert with_gap.inset_cpp is None
    assert with_gap.macro_name == replace(ordinary, gap=8100).macro_name


@pytest.mark.parametrize("offset", [0, "auto"])
def test_wide_dual_bank_coarse_routes_clear_upper_bitline_landings(offset):
    spec = RomDecoderSpec(
        RomArraySpec(1024, 592, RomBitcellSpec(fins=1), strap_every=64),
        banks=2, sequential=True, edge_pins=True, control_inset_cpp=offset,
    )
    lib = gdspy.current_library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    lane = build_rom_lane(spec.top_sense_lane, top=spec.top_array_y, lib=lib)
    m5 = LAYERS["M5"]
    stubs = lane.get_polygons(by_spec=(m5["layer"], m5["datatype"]))
    stub_xs = {(poly[:, 0].min() + poly[:, 0].max()) / 2 for poly in stubs}
    clocks = [spec.bridge_m5_tracks[net][0] for net in spec.coarse_clk_bridge_nets]
    assert stub_xs
    assert all(
        abs(x - stub) >= 2 * M5_PITCH
        for x in (*clocks, *spec.coarse_m5_xs)
        for stub in stub_xs
    )


@pytest.mark.parametrize(
    ("words", "bits", "options", "width", "height"),
    [
        (64, 32, {"column_mux": 2, "control_inset_cpp": 34}, 11400, 11632),
        (
            128, 33,
            {"column_mux": 4, "banks": 2, "fins": 1, "strap_every": 64,
             "selective_precharge": True, "control_inset_cpp": "auto"},
            19824, 14629,
        ),
    ],
)
def test_inset_controller_programmed_macro_drc_and_lvs(tmp_path, words, bits, options, width, height):
    if not all(_has_tool(tool) for tool in ("gdscheck", "klayout")):
        pytest.skip("gdscheck and KLayout are required")
    spec = nor_rom_spec(words, bits, sequential=True, **options)
    assert rom_timing.circuit_digest(spec) != rom_timing.circuit_digest(replace(spec, control_inset_cpp=0))
    sites = sites_from_words([w * 131 + 17 for w in range(words)], spec)
    assert not write_rom_package(spec, sites, tmp_path, drc=True, lvs=True)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["spec"]["control_inset_cpp"] == spec.inset_cpp
    result = manifest["artifacts"]["macro"]
    assert result["drc"] == {} and result["lvs"] == "passed"
    assert result["width_nm"] == width and result["height_nm"] == height


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "max_columns"), [(1024, 72, 4, 1, 89), (4096, 148, 8, 2, 93)]
)
def test_wide_mux_select_buffers_can_precede_the_done_timer(words, bits, mux, banks, max_columns):
    # Selects last, the three-row controllers are 106 and 105 columns wide.
    spec = nor_rom_spec(words, bits, column_mux=mux, fins=1, strap_every=64, banks=banks, sequential=True)
    ctrl = spec.control_row
    positions = {name: (g.row, g.column) for name, g in ctrl.placed_gates.items()}
    timer = "DL0" if "DL0" in positions else "DONE"
    selects = [n for n in positions if n.startswith("YSEL")]
    assert len(selects) == 2 * mux
    assert all(positions[n] < positions[timer] for n in selects)
    assert ctrl.select_buffers_before_done and ctrl.select_buffers_before_phi1
    assert ctrl.columns <= max_columns
    assert "_ysel_early" in ctrl.cell_name and "_ysel_first" not in ctrl.cell_name


@pytest.mark.parametrize(("words", "mux", "banks"), [(64, 1, 1), (1024, 1, 1), (4096, 2, 2)])
def test_coarse_clocks_come_back_from_the_far_end(words, mux, banks):
    """The coarse ring's local P1B / P2B run on past its last stage, at the end
    of its longer arm, and back to the controller's ``CRB1`` / ``CRB2``."""
    spec = nor_rom_spec(words, 32, column_mux=mux, banks=banks, sequential=True)
    ring = spec.coarse_row
    assert ring.return_clk_pins and {"P1B", "P2B"} <= set(ring.pins)
    lead = ring.column_x(ring.inv_start_col + 1)
    tap = ring.return_tap_xs["P1B"]
    assert tap - lead >= lead - ring.column_x(ring.stage_start_col(0))
    assert tap > ring.column_x(ring.last_stage_end)
    assert {"CRB1", "CRB2"} <= set(spec.channel_track_y)
    cdl = rom_macro_cdl(spec, name="m").splitlines()
    for local, ret, clk, sense in (("P1B", "CRB1", "CPHI1", "CR1"), ("P2B", "CRB2", "CPHI2", "CR2")):
        # The ring's local inverter drives the return; the controller senses it.
        assert any(line.startswith(f"MSC_MN_{local}_0 {ret} {clk} ") for line in cdl)
        assert any(line.startswith(f"MC_MN_{sense}_0 ") and f" {ret} " in line for line in cdl)


def _strapped(spec: RomDecoderSpec, straps: bool) -> RomDecoderSpec:
    """`spec`, its coarse row's straps forced on or off.  The row is a cached
    property, so this sets it before anything reads it."""
    spec.__dict__["coarse_row"] = replace(
        RomDecoderSpec.coarse_row.func(spec), clk_straps=straps
    )
    return spec


@pytest.mark.parametrize(("words", "mux", "banks"), [(64, 1, 1), (128, 1, 1), (1024, 1, 1), (4096, 2, 2)])
def test_coarse_clock_tracks_are_strapped_on_m4(words, mux, banks):
    """From 16 stages up, each coarse clock track has an M4 strap: on the
    absolute M4 grid, two tracks from any other M4 in the row, over the track
    to within a stage of each end, and tied down at least once per stage."""
    spec = nor_rom_spec(words, 32, column_mux=mux, banks=banks, sequential=True)
    ring = replace(spec.coarse_row, m4_y_origin=spec.coarse_y)
    assert ring.clk_straps == (ring.stages >= 16)
    if not ring.clk_straps:
        return
    lib = gdspy.current_library = gdspy.GdsLibrary(unit=1e-9, precision=1e-12)
    polys = build_rom_shift_row(ring, lib=lib, draw_pin_labels=False).get_polygons(by_spec=True)

    def layer(name):
        return polys.get((LAYERS[name]["layer"], LAYERS[name].get("datatype", 0)), [])

    tracks = sorted({round((p.min(0)[1] + p.max(0)[1]) / 2) for p in layer("M4")})
    assert all(b - a >= 2 * M4_PITCH for a, b in pairwise(tracks))
    first, last = ring.column_x(ring.stage_start_col(0)), ring.column_x(ring.last_stage_end)
    for net, y in ring.strap_m4_ys.items():
        assert (spec.coarse_y + y - 12) % M4_PITCH == 0, net
        assert y in tracks
        spans = [(p.min(0)[0], p.max(0)[0]) for p in layer("M4") if round((p.min(0)[1] + p.max(0)[1]) / 2) == y]
        stage = 12 * GATE_PITCH
        assert len(spans) == 1 and spans[0][0] < first + stage and spans[0][1] > last - stage, net
        ties = sum(round((p.min(0)[1] + p.max(0)[1]) / 2) == y for p in layer("V3"))
        assert ties >= ring.stages, net


def test_coarse_clock_straps_cut_the_carry():
    """The straps put M4 in parallel with both M2 clock tracks, and the deck
    and the estimate both charge the ``CKB`` track before the return."""
    plain = _strapped(nor_rom_spec(1024, 148, column_mux=1, sequential=True), False)
    strapped = _strapped(nor_rom_spec(1024, 148, column_mux=1, sequential=True), True)
    (track_p, _), ret_p = rom_timing._coarse_return_rc(plain)
    (track_s, _), ret_s = rom_timing._coarse_return_rc(strapped)
    assert ret_s == ret_p
    m2, m4 = (rom_timing.OHM_PER_UM[layer] for layer in ("M2", "M4"))
    assert track_s == pytest.approx(track_p * m4 / (m2 + m4))
    assert 1 <= rom_timing._coarse_return_steps(strapped) < rom_timing._coarse_return_steps(plain)
    assert estimate_timing(strapped).min_period < estimate_timing(plain).min_period - 1000


def test_coarse_clock_bridge_tips_never_meet_corner_to_corner():
    """Two banks land each coarse clock on its own M4 track under the coarse
    row.  At 1024x148 with stacked timers, PTR_RSTN's track ended where CRB1's,
    one track up, began (M4.S.3); the upper tip now moves out one grid step,
    and the change ripples up."""
    g = SEGMENT_GRID
    spans = [(16 * g, 19 * g), (14 * g, 16 * g), (11 * g, 14 * g), (12 * g, 15 * g)]
    assert _clear_tip_touches(spans) == [
        (16 * g, 19 * g), (14 * g, 17 * g), (11 * g, 15 * g), (12 * g, 15 * g)
    ]  # fmt: skip
    out = _clear_tip_touches([(0, 2 * g), (2 * g, 4 * g), (4 * g, 6 * g)])
    assert out == [(0, 2 * g), (g, 4 * g), (3 * g, 6 * g)]
    for (a0, a1), (b0, b1) in pairwise(out):
        assert b0 != a1 and b1 != a0


@pytest.mark.parametrize(("words", "mux", "banks"), [(1024, 1, 1), (2048, 1, 1), (4096, 2, 1), (4096, 2, 2)])
def test_coarse_ring_taps_reach_every_pmos(words, mux, banks):
    """The coarse ring's 12-CPP stages abut, so at 2048 or more wordlines packed
    stage runs clear room for the extra N-well taps ACTIVE.LUP.1 needs."""
    spec = nor_rom_spec(words, 32, column_mux=mux, banks=banks, sequential=True)
    ring = spec.coarse_row
    assert all(b - a >= SHIFT_STAGE_CPP for a, b in pairwise(ring.stage_columns))
    taps = sorted((
        spec.rows_span[0] + END_CPP * GATE_PITCH,
        spec.slots_span[1],
        *(spec.coarse_x0 + c * GATE_PITCH for c in ring.well_tap_columns),
    ))  # fmt: skip
    assert max(b - a for a, b in pairwise(taps)) <= 2 * WELL_TAP_REACH
    packed = sum(b - a == SHIFT_STAGE_CPP for a, b in pairwise(ring.stage_columns))
    assert packed == (0 if spec.wl_words <= 1024 else 6)
    # Rows drawn differently never share a GDS cell name.
    assert replace(ring, well_tap_columns=()).cell_name != ring.cell_name


@pytest.mark.parametrize("mux", [1, 2])
def test_dual_bank_sequential_spice_deck_renders(mux):
    """The coarse ring's clock bridges are not bank-split sense-lane nets."""
    spec = RomDecoderSpec(RomArraySpec(64, 32), banks=2, sequential=True, mux=mux)
    assert set(spec.coarse_clk_bridge_nets) == {"CPHI1", "CPHI2", "PTR_RSTN", "CRB1", "CRB2"}
    assert not set(spec.coarse_clk_bridge_nets) & set(rom_timing._bridge_rc(spec))
    words = rom_timing.read_words(spec)
    path = rom_timing.read_path(spec, rom_timing.read_sites(spec), words, (0,))
    deck, _ = rom_timing.render_deck(
        spec, path, rom_timing.Stimulus(words), rom_timing.CORNERS["typical"],
        Path("x.osdi"), ["CLK"],
    )  # fmt: skip
    assert any(line.startswith("RWT") for line in deck.splitlines())


# ── DRC & LVS across representative shapes ────────────────────────────────────


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "sp", "m5_mesh", "do_lvs"),
    [
        (16, 16, 1, 1, False, False, True),
        (64, 32, 1, 2, False, False, True),
        (64, 16, 2, 1, False, False, True),
        (128, 32, 4, 2, True, False, True),
        (256, 16, 1, 1, False, False, True),
        (64, 16, 1, 1, False, True, False),
        (1024, 132, 1, 2, False, False, False),
        # 2048 wordlines: the coarse ring needs packed-run well taps.
        (2048, 16, 1, 1, False, False, False),
    ],
)
def test_sequential_macro_drc_and_lvs(
    tmp_path, words, bits, mux, banks, sp, m5_mesh, do_lvs
):
    if not _has_tool("gdscheck"):
        pytest.skip("gdscheck not installed")
    if do_lvs and not _has_tool("klayout"):
        pytest.skip("klayout not installed")

    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=2), strap_every=16),
        mux=mux,
        banks=banks,
        selective_precharge=sp,
        m5_mesh=m5_mesh,
        sequential=True,
        edge_pins=True,
    )
    data = [((w * 131 + 17) & ((1 << bits) - 1)) for w in range(words)]
    sites = sites_from_words(data, spec)
    failed = write_rom_package(spec, sites, tmp_path / "pkg", drc=True, lvs=do_lvs)
    manifest = json.loads((tmp_path / "pkg" / "manifest.json").read_text())
    assert not failed
    assert manifest["artifacts"]["macro"]["drc"] == {}
    if do_lvs:
        assert manifest["artifacts"]["macro"]["lvs"] == "passed"
        assert manifest["artifacts"]["macro"]["missing_pins"] == []
        assert manifest["artifacts"]["macro"]["extra_pins"] == []


def test_sequential_macro_lvs_negative_control(tmp_path):
    """Corrupting a single programmed bit in the reference CDL must fail LVS."""
    if not _has_tool("klayout"):
        pytest.skip("klayout not installed")
    from chipforge_asap7.devices.rom_netlist import rom_macro_cdl
    from chipforge_asap7.verification.rom_macro_lvs import label_floating_drains

    spec = RomDecoderSpec(RomArraySpec(16, 8), mux=1, banks=1, sequential=True)
    sites = [(w, b) for w in range(16) for b in range(8) if (w + b) % 2]
    bad_sites = [s for s in sites if s != (0, 1)]

    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    top = build_rom(spec, sites, name="neg_ctrl", lib=lib)
    label_floating_drains(spec, sites, top)
    gds = tmp_path / "neg.gds"
    lib.write_gds(str(gds))
    cdl = tmp_path / "bad.cdl"
    cdl.write_text(rom_macro_cdl(spec, bad_sites, name="neg_ctrl"))

    res = lvs_mod.run_lvs(
        gds,
        cdl,
        tmp_path / "lvs",
        cell_name="neg_ctrl",
        asap7_standard_cell=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert not res.matched


# ── Extracted GDS switch-level vs iverilog macro.v ────────────────────────────


@pytest.mark.parametrize(
    ("words", "bits", "mux", "vt"),
    [
        (16, 4, 1, "rvt"),
        (32, 4, 2, "rvt"),
        pytest.param(48, 4, 1, "sram", marks=pytest.mark.slow),
        pytest.param(96, 4, 2, "sram", marks=pytest.mark.slow),
    ],
)
def test_extracted_switch_level_matches_verilog_full_walk(tmp_path, words, bits, mux, vt):
    """Extract transistors from GDS and match iverilog bit-for-bit across:
    full walk + carries + half-crossing + wrap-around + CE=0 stall + REWIND."""
    if not _has_tool("iverilog") or not _has_tool("vvp"):
        pytest.skip("iverilog/vvp not installed")

    guarded = vt == "sram"
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1 if guarded else 2, vt=vt), strap_every=8),
        far_replica=guarded,
        ready_delay=12 if guarded else 0,
        taper_sample=guarded,
        hold_eval=guarded and mux > 1,
        compact_latch=guarded and mux > 1,
        mux=mux,
        banks=1,
        sequential=True,
        edge_pins=False,
    )
    mask = (1 << bits) - 1
    data = [(((w * 37 + 11) ^ (w << 2)) & mask) for w in range(words)]
    sites = sites_from_words(data, spec)
    devices, labels, net = _extract_macro(tmp_path, spec, sites)

    # Sequence of (ce, rewind) cycles covering:
    # - 1 idle cycle after reset
    # - words + 2 reads (exercises all YSEL/FINE/COARSE carries, half-crossing, and wrap)
    # - 2 CE=0 stalls
    # - 1 read post-stall
    # - 1 synchronous REWIND=1 (with CE=1, proving REWIND overrides CE and inhibits read)
    # - 2 reads post-rewind (word 0 and word 1)
    ops: list[tuple[int, int]] = [(0, 0)]
    ops += [(1, 0)] * (words + 2)
    ops += [(0, 0), (0, 0), (1, 0), (1, 1), (1, 0), (1, 0)]

    # 1) Simulate extracted GDS transistor netlist!
    clk, rstn, ce, rw = net["CLK"], net["RESETN"], net["CE"], net["REWIND"]
    q_nets = [net[f"Q<{b}>"] for b in range(bits)]

    # Async reset (CLK=0, RESETN=0) -> release (CLK=0, RESETN=1)
    state = _settle_macro(devices, labels, {clk: 0, rstn: 0, ce: 0, rw: 0}, {})
    state = _settle_macro(devices, labels, {clk: 0, rstn: 1, ce: 0, rw: 0}, state)
    assert state[net["COARSE<0>"]] == 1
    assert state[net["FINE<0>"]] == 1

    ext_qs: list[int | None] = []
    for ce_v, rw_v in ops:
        # Setup while CLK=0
        state = _settle_macro(
            devices, labels, {clk: 0, rstn: 1, ce: ce_v, rw: rw_v}, state
        )
        # Rising edge: CLK=1 (read or rewind happens, pointer advances during tail)
        state = _settle_macro(
            devices, labels, {clk: 1, rstn: 1, ce: ce_v, rw: rw_v}, state
        )
        # Falling edge: CLK=0 (arm for next cycle)
        state = _settle_macro(
            devices, labels, {clk: 0, rstn: 1, ce: ce_v, rw: rw_v}, state
        )
        q_bits = [state[qn] for qn in q_nets]
        if any(b is None for b in q_bits):
            ext_qs.append(None)
        else:
            ext_qs.append(sum(int(b) << idx for idx, b in enumerate(q_bits)))

    # 2) Simulate macro.v in iverilog with the exact same (ce, rewind) vector!
    v_path = tmp_path / "macro.v"
    v_path.write_text(
        rom_macro_verilog(replace(spec, edge_pins=True), sites, name="seq_dut")
    )
    stim_lines = []
    for idx, (ce_v, rw_v) in enumerate(ops):
        stim_lines.append(
            f"    @(negedge CLK); CE = 1'b{ce_v}; REWIND = 1'b{rw_v};\n"
            f'    @(posedge CLK); #2; $display("CYC %0d %h", {idx}, Q);'
        )
    tb = (
        "`timescale 1ns/1ps\n"
        "module tb;\n"
        "  reg CLK = 0, RESETN = 0, CE = 0, REWIND = 0;\n"
        f"  wire [{bits - 1}:0] Q;\n"
        "  seq_dut dut(.CLK(CLK), .RESETN(RESETN), .CE(CE), .REWIND(REWIND), .Q(Q));\n"
        "  always #5 CLK = ~CLK;\n"
        "  initial begin\n"
        "    #3 RESETN = 1;\n"
        + "\n".join(stim_lines)
        + "\n    $finish;\n  end\nendmodule\n"
    )
    tb_path = tmp_path / "tb.v"
    tb_path.write_text(tb)
    subprocess.run(
        ["iverilog", "-o", str(tmp_path / "sim"), str(v_path), str(tb_path)],
        check=True,
    )
    out = subprocess.run(
        ["vvp", str(tmp_path / "sim")], check=True, capture_output=True, text=True
    ).stdout
    v_qs: list[int | None] = []
    for line in out.splitlines():
        if line.startswith("CYC "):
            tok = line.split()[2]
            v_qs.append(None if "x" in tok.lower() else int(tok, 16))

    assert len(v_qs) == len(ops)
    # Cycle 0 is idle before first read (Q is uninitialized/X in both).
    # Every subsequent cycle must match exact golden expectation AND iverilog!
    ptr = 0
    last_q: int | None = None
    for idx, (ce_v, rw_v) in enumerate(ops):
        if rw_v:
            ptr = 0
        elif ce_v:
            last_q = data[ptr]
            ptr = (ptr + 1) % words
        if last_q is not None:
            assert v_qs[idx] == last_q, f"verilog mismatch at cyc {idx}"
            assert ext_qs[idx] == last_q, (
                f"extracted GDS mismatch at cyc {idx}: {ext_qs[idx]} != {last_q}"
            )


@pytest.mark.parametrize(("words", "mux"), [(16, 1), (32, 2)])
def test_the_coarse_ring_turns_after_the_last_read_of_each_group(tmp_path, words, mux):
    """Which read carries, for a reader that paces around it (`carry_gaps`):
    read ``interleave * mux - 1`` counted from reset or ``REWIND``, and every
    ``interleave * mux`` after it.  The extracted ring has turned by the time
    that read's cycle settles, and not a read sooner."""
    from chipforge_asap7.devices.rom_timing import carry_gaps

    spec = RomDecoderSpec(
        RomArraySpec(words, 4, RomBitcellSpec(fins=2), strap_every=8),
        mux=mux,
        banks=1,
        sequential=True,
        edge_pins=False,
    )
    group = spec.interleave * spec.mux
    devices, labels, net = _extract_macro(tmp_path, spec, [])
    clk, rstn, ce, rw = net["CLK"], net["RESETN"], net["CE"], net["REWIND"]
    coarse = [net[f"COARSE<{g}>"] for g in range(spec.coarse_stages)]

    def cycle(state, ce_v: int, rw_v: int):
        for clk_v in (0, 1, 0):
            state = _settle_macro(
                devices, labels, {clk: clk_v, rstn: 1, ce: ce_v, rw: rw_v}, state
            )
        return state

    def stage(state) -> int:
        on = [g for g, n in enumerate(coarse) if state[n] == 1]
        assert len(on) == 1
        return on[0]

    state = _settle_macro(devices, labels, {clk: 0, rstn: 0, ce: 0, rw: 0}, {})
    state = _settle_macro(devices, labels, {clk: 0, rstn: 1, ce: 0, rw: 0}, state)
    turned = []
    for k in range(group + 3):
        before = stage(state)
        state = cycle(state, 1, 0)
        if stage(state) != before:
            turned.append(k)
    assert turned == [group - 1]
    slow = carry_gaps(spec, group + 3, 1, 2)
    assert [k for k, gap in enumerate(slow) if gap == 2] == turned

    # A rewind three words into the second group starts the count again.
    state = cycle(state, 1, 1)
    assert stage(state) == 0
    turned = []
    for k in range(group):
        before = stage(state)
        state = cycle(state, 1, 0)
        if stage(state) != before:
            turned.append(k)
    assert turned == [group - 1]


# ── Package invariance, OpenROAD LEF, and OpenSTA Liberty ─────────────────────


def test_package_invariance_openroad_and_opensta(tmp_path):
    spec = RomDecoderSpec(
        RomArraySpec(64, 16), mux=2, banks=1, sequential=True, edge_pins=True
    )
    data1 = [((w * 131 + 17) & 0xFFFF) for w in range(64)]
    data2 = [((w * 53 + 255) & 0xFFFF) for w in range(64)]
    pkg1, pkg2 = tmp_path / "pkg1", tmp_path / "pkg2"
    assert not write_rom_package(spec, sites_from_words(data1, spec), pkg1)
    assert not write_rom_package(spec, sites_from_words(data2, spec), pkg2)

    m1 = json.loads((pkg1 / "manifest.json").read_text())
    m2 = json.loads((pkg2 / "manifest.json").read_text())
    assert m1["read"]["sequential"] is True
    assert m1["read"]["rewind"] == {"pin": "REWIND", "active": "high"}
    assert (
        m1["abstract"]["frozen_geometry_sha256"]
        == m2["abstract"]["frozen_geometry_sha256"]
    )
    assert m1["abstract"]["lef_sha256"] == m2["abstract"]["lef_sha256"]
    assert m1["programming"]["digest"] != m2["programming"]["digest"]

    if _has_tool("sta"):
        cell = m1["top_cell"]
        top_v = tmp_path / "top.v"
        top_v.write_text(
            f"module top(input CLK, input RESETN, input CE, input REWIND, output [15:0] Q);\n"
            f"  {cell} u0(.CLK(CLK), .RESETN(RESETN), .CE(CE), .REWIND(REWIND), .Q(Q));\n"
            f"endmodule\n"
        )
        tcl = tmp_path / "sta.tcl"
        tcl.write_text(
            f"read_liberty {pkg1}/macro_tt.lib\n"
            f"read_verilog {top_v}\n"
            f"link_design top\n"
            f"create_clock -name clk -period 1500 [get_ports CLK]\n"
            f"set_input_delay 50 -clock clk [get_ports {{RESETN CE REWIND}}]\n"
            f"set_output_delay 50 -clock clk [get_ports Q*]\n"
            f"report_checks -path_delay max\n"
            f"set_power_activity -input_port CE -activity 0.0 -duty 1.0\n"
            f"set_power_activity -input_port REWIND -activity 0.0 -duty 0.0\n"
            f"puts ACTIVE_START\nreport_power\n"
            f"set_power_activity -input_port CE -activity 0.0 -duty 0.0\n"
            f"puts IDLE_START\nreport_power\n"
            f"exit\n"
        )
        res = subprocess.run(
            ["sta", "-exit", str(tcl)], check=True, capture_output=True, text=True
        )
        assert "slack (MET)" in res.stdout
        active_part = res.stdout.split("ACTIVE_START")[1].split("IDLE_START")[0]
        idle_part = res.stdout.split("IDLE_START")[1]
        active_w = float(
            [ln for ln in active_part.splitlines() if ln.startswith("Macro")][
                0
            ].split()[4]
        )
        idle_w = float(
            [ln for ln in idle_part.splitlines() if ln.startswith("Macro")][0].split()[
                4
            ]
        )
        assert active_w > 10.0 * idle_w

    if _has_tool("openroad"):
        tech_lef = next(
            (
                p
                for p in (
                    Path(
                        "/home/jeff/iv4/repos/asap7/asap7_pdk_r1p7/techlef_misc/asap7_tech_1x_201209.lef"
                    ),
                    Path(
                        "/home/jeff/chipforge/asap7/asap7_pdk_r1p7/techlef_misc/asap7_tech_1x_201209.lef"
                    ),
                )
                if p.is_file()
            ),
            None,
        )
        if tech_lef is not None:
            or_tcl = tmp_path / "or.tcl"
            or_tcl.write_text(
                f"read_lef {tech_lef}\nread_lef {pkg1}/abstract.lef\nexit\n"
            )
            res = subprocess.run(
                ["openroad", "-exit", str(or_tcl)],
                check=True,
                capture_output=True,
                text=True,
            )
            assert "[ERROR" not in (res.stdout + res.stderr)


# ── BSIM-CMG 107 SPICE verification ──────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize(
    ("words", "bits", "mux", "corner", "period"),
    [(64, 32, 2, "typical", 414.1), (1024, 192, 1, "slow", 3000)],
)
def test_selected_controller_fold_reads_through_carry(
    tmp_path, words, bits, mux, corner, period
):
    if not _has_tool("ngspice"):
        pytest.skip("ngspice not installed")
    spec = nor_rom_spec(words, bits, column_mux=mux, sequential=True)
    reads = tuple(range(spec.interleave * mux + 2))
    expected = [int(word % 2 == 0) for word in reads]
    expected[-2:] = [0, 1]  # Repeating the first group must be observable.
    sites = [(word, 0) for word in reads if expected[word]]
    path = rom_timing.read_path(spec, sites, reads, (0,))
    stim = rom_timing.Stimulus(
        reads, edge=True, low=period / 2, high=period / 2, max_step=1, tail=period / 2
    )
    wave = rom_timing.simulate(
        spec,
        path,
        stim,
        rom_timing.CORNERS[corner],
        rom_timing.default_osdi(Path("/tmp/chipforge_osdi_cache")),
        ("Q[0]",),
        tmp_path,
    )
    assert rom_timing.read_errors(wave, stim, expected) == []


@pytest.mark.slow
def test_inset_llama_global_precharge_reads_through_carry_at_fast_corner(tmp_path):
    if not _has_tool("ngspice"):
        pytest.skip("ngspice not installed")
    spec = nor_rom_spec(
        2048, 355, column_mux=2, fins=1, strap_every=64, sequential=True,
        ce_paced=True, selective_precharge=False, control_inset_cpp="auto",
    )
    group_words = spec.interleave * spec.mux
    reads = tuple(range(group_words + 2))
    # Invert the pattern at each coarse carry so a repeated group is observable.
    data = [int((w + w // group_words) % 2 == 0) for w in range(spec.array.words)]
    sites = [(w, 0) for w, bit in enumerate(data) if bit]
    path = rom_timing.read_path(spec, sites, reads, (0,))
    stimulus = replace(rom_timing.paced_stimulus(reads, reads, 2, 2000), max_step=1, tail=1000)
    wave = rom_timing.simulate(
        spec, path, stimulus, rom_timing.CORNERS["fast"],
        rom_timing.default_osdi(Path("/tmp/chipforge_osdi_cache")), ("Q[0]",), tmp_path,
    )
    assert rom_timing.paced_read_errors(wave, stimulus, [data[w] for w in reads], 2) == []


@pytest.mark.slow
def test_a_reader_that_waits_after_the_carry_read_meets_a_faster_clock(tmp_path):
    """A 128-stage coarse ring at the slow corner on an 800 ps clock (700 ps
    on the typical wires, on which the ring carries sooner).  Reads
    two edges apart: the carry holds the next read back past its capture and
    the one after is lost.  Four edges after the read that carries
    (`rom_timing.carry_gaps`): every word is read, and that read is on time."""
    from chipforge_asap7.verification.stack import WIRE_CORNER

    if not _has_tool("ngspice"):
        pytest.skip("ngspice not installed")
    spec = nor_rom_spec(
        1024, 16, column_mux=1, fins=1, strap_every=64, sequential=True,
        ce_paced=True, selective_precharge=False,
    )  # fmt: skip
    assert spec.coarse_stages == 128
    osdi = rom_timing.default_osdi(Path("/tmp/chipforge_osdi_cache"))

    def walk(carry_every: int):
        return rom_timing.check_carry_pacing(
            spec, rom_timing.CORNERS["slow"], osdi, tmp_path / f"carry{carry_every}",
            period=700.0 if WIRE_CORNER == "typical" else 800.0, every=2, carry_every=carry_every,
        )  # fmt: skip

    paced = walk(4)
    assert paced.passed, paced.errors
    assert abs(paced.late_after_carry_ps) < 100.0
    plain = walk(2)
    assert not plain.passed and plain.samples == plain.reads - 1
    assert [e[:7] for e in plain.errors] == ["read 8:", "read 9:"]


@pytest.mark.slow
def test_wide_sequential_fast_corner_far_latch_captures_each_read(tmp_path):
    if not _has_tool("ngspice"):
        pytest.skip("ngspice not installed")
    spec = nor_rom_spec(1024, 192, sequential=True)
    reads = (0, 1, 2)
    path = rom_timing.read_path(spec, rom_timing.read_sites(spec), reads, (0,))
    stim = rom_timing.Stimulus(reads, edge=True, low=1500, high=1500, max_step=1)
    tap = f"{spec.sense_lane.feedback_net}@{rom_timing.LADDER}"
    wave = rom_timing.simulate(
        spec, path, stim, rom_timing.CORNERS["fast"],
        rom_timing.default_osdi(Path("/tmp/chipforge_osdi_cache")),
        ("Q[0]", tap), tmp_path,
    )
    assert rom_timing.read_errors(wave, stim, (1, 0, 1)) == []
    start, end = stim.rise(1), stim.rise(2)
    opened = wave.crossing(tap, start, end, rising=False)
    closed = wave.crossing(tap, start, end, rising=True)
    assert opened is not None and closed is not None
    # The former fused target of 15 left only 13 ps and returned stale data.
    # The reference chain of 15 plain inverters gave the far latch 40 ps.
    assert closed - opened >= 40.0


@pytest.mark.slow
def test_sequential_spice_walk_and_energy(tmp_path):
    if not _has_tool("ngspice"):
        pytest.skip("ngspice not installed")
    from chipforge_asap7.devices.rom_timing import (
        CORNERS,
        Stimulus,
        default_osdi,
        measure_energy,
        measure_idle_energy,
        measure_leakage,
        read_errors,
        read_path,
        simulate,
    )

    osdi = default_osdi(Path("/tmp/chipforge_osdi_cache"))
    spec = nor_rom_spec(64, 16, column_mux=1, banks=1, sequential=True)
    # Words 8 and 9 differ from words 0 and 1, so a carry that leaves the
    # coarse ring where it was reads the wrong word.
    pat = [1, 0, 1, 0, 0, 1, 1, 0, 0, 1]
    sites = [(w, 0) for w, v in enumerate(pat) if v]
    rp = read_path(spec, sites, list(range(10)), (0,))
    ce_seq = (1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1)
    rw_seq = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0)
    exp_q = (1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1)
    stim = Stimulus(
        reads=tuple(range(13)),
        low=450.0,
        high=450.0,
        max_step=2.0,
        edge=True,
        ce_reads=ce_seq,
        rewind_reads=rw_seq,
    )
    w = simulate(
        spec,
        rp,
        stim,
        CORNERS["typical"],
        osdi,
        ("Q[0]", "COARSE<0>", "COARSE<1>"),
        tmp_path / "walk",
    )
    assert read_errors(w, stim, exp_q, net="Q[0]") == []
    assert w.at("COARSE<1>", stim.rise(8)) > 0.6
    assert w.at("COARSE<0>", stim.rise(12)) > 0.6

    e = measure_energy(spec, CORNERS["typical"], osdi, tmp_path / "e", jobs=4)
    e_idle = measure_idle_energy(
        spec, CORNERS["typical"], osdi, tmp_path / "idle", jobs=4
    )
    lk = measure_leakage(spec, CORNERS["typical"], osdi, tmp_path / "lk", jobs=4)
    assert e.read_energy_pj > 0.0
    assert 0.0 <= e_idle < 0.1 * e.read_energy_pj
    assert lk > 0.0
