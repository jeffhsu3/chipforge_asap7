"""Tests for non-power-of-two addressed NOR ROMs, independent PRECHN sizing,
and folded addressed latches/controller."""

from __future__ import annotations

import json
import random
import shutil
from dataclasses import replace

import gdspy
import pytest

from chipforge_asap7.devices import (
    RomArraySpec,
    RomBitcellSpec,
    RomDecoderSpec,
    build_rom,
)
from chipforge_asap7.devices.rom_control import RomControlSpec
from chipforge_asap7.devices.rom_package import sites_from_words, write_rom_package
from chipforge_asap7.devices.rom_predecode_spice import predecode_network
from chipforge_asap7.devices.rom_search import (
    plan_rom_target,
    rom_metrics,
    search_rom_shapes,
)
from chipforge_asap7.devices.rom_sizing import size_rom_decoder
from chipforge_asap7.devices.rom_timing import _energy_sites, circuit_digest
from chipforge_asap7.devices.rom_views import (
    estimate_timing,
    estimated_pin_columns,
    rom_macro_verilog,
)


def _library() -> gdspy.GdsLibrary:
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    return lib


def _eval_decoder(spec: RomDecoderSpec, addr: int, *, eval_high: int = 1) -> list[int]:
    """Evaluate the logical predecoder + postdecoder wordlines for `addr`."""
    vals: dict[str, int] = {}
    prefix = spec.address_line
    for i in range(spec.wl_address_bits):
        bit = spec.wl_bit_offset + i
        vals[f"{prefix}<{bit}>"] = (addr >> bit) & 1
    if spec.enable_line is not None:
        vals[spec.enable_line] = eval_high
    # Gates in predecoder are topologically acyclic; evaluate until converged.
    gates = {p.gate.out: p.gate for p in spec.predecoder}
    remaining = dict(gates)
    while remaining:
        progressed = False
        for out, gate in list(remaining.items()):
            if all(inp in vals for inp in gate.ins):
                if gate.kind == "inv":
                    vals[out] = 1 - vals[gate.ins[0]]
                else:
                    vals[out] = int(all(vals[inp] for inp in gate.ins))
                del remaining[out]
                progressed = True
        assert progressed, f"cycle or missing net in predecoder: {remaining}"
    fired = []
    for w in range(spec.wl_words):
        pa, pb = spec.lines(w)
        if vals[pa] and vals[pb]:
            fired.append(w)
    return fired


@pytest.mark.parametrize(
    ("words", "split"),
    [
        (48, None),
        (48, 3),
        (48, 4),
        (480, None),
        (944, 4),
        (944, 5),
        (944, 6),
    ],
)
def test_non_pow2_addressed_decode_is_exact_with_no_out_of_range_wordlines(words, split):
    """Every in-range address selects only its wordline; out-of-range selects none."""
    spec = RomDecoderSpec(
        RomArraySpec(words=words, bits=16, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        chip_enable=True,
        split=split,
    )
    ab = (words - 1).bit_length()
    assert spec.address_bits == ab
    assert spec.wl_address_bits == ab
    expected_pb = (words + (1 << spec.pa_bits) - 1) >> spec.pa_bits
    assert spec.pb_count == expected_pb
    pb_gates = {p.gate.out for p in spec.predecoder if p.gate.out.startswith("PB<")}
    assert pb_gates == {f"PB<{j}>" for j in range(expected_pb)}

    for w in range(words):
        assert spec.map_bank_site(w, 0) == (0, w, 0)

    # Check every address in 0..2^ab - 1 for small depths, and full boundaries for large depths.
    if words <= 480:
        addrs = list(range(1 << ab))
    else:
        addrs = [
            *range(64),
            *range(words // 2 - 32, words // 2 + 32),
            *range(words - 64, 1 << ab),
        ]
    for a in addrs:
        fired = _eval_decoder(spec, a, eval_high=1)
        if a < words:
            assert fired == [a], f"addr={a} fired {fired}"
        else:
            assert fired == [], f"out-of-range addr={a} unexpectedly fired {fired}"
    # EVAL=0 suppresses all wordlines.
    assert _eval_decoder(spec, 0, eval_high=0) == []
    assert _eval_decoder(spec, words - 1, eval_high=0) == []


@pytest.mark.parametrize(
    ("words", "mux", "split"),
    [
        (96, 2, None),
        (96, 2, 3),
        (96, 2, 4),
        (192, 4, None),
        (192, 4, 3),
        (192, 4, 4),
        (384, 8, None),
        (480, 2, None),
        (768, 4, None),
        (3072, 8, None),
    ],
)
def test_non_pow2_muxed_addressed_decode_is_exact_with_no_out_of_range_wordlines(
    words, mux, split
):
    """Non-pow2 column-muxed addressed decoders keep contiguous 0..words-1
    addressing with low-bit AMUX and fire zero wordlines for A >= words."""
    spec = RomDecoderSpec(
        RomArraySpec(words=words, bits=16, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        chip_enable=True,
        mux=mux,
        split=split,
    )
    assert spec.way_in_low_bits is True
    assert spec.wl_bit_offset == spec.mux_bits
    assert spec.mux_bit_offset == 0
    ab = (words - 1).bit_length()
    assert spec.address_bits == ab == spec.wl_address_bits + spec.mux_bits
    expected_pb = (spec.wl_words + (1 << spec.pa_bits) - 1) >> spec.pa_bits
    assert spec.pb_count == expected_pb
    pb_gates = {p.gate.out for p in spec.predecoder if p.gate.out.startswith("PB<")}
    assert pb_gates == {f"PB<{j}>" for j in range(expected_pb)}

    if words <= 1024:
        addrs = list(range(1 << ab))
    else:
        addrs = [
            *range(128),
            *range(words // 2 - 32, words // 2 + 32),
            *range(words - 128, 1 << ab),
        ]
    for a in addrs:
        fired = _eval_decoder(spec, a, eval_high=1)
        if a < words:
            wl, phys_bit = spec.map_site(a, 0)
            way = a & (mux - 1)
            assert wl == a >> spec.mux_bits
            assert phys_bit == way
            assert spec.word_for_wl_way(wl, way) == a
            assert fired == [wl], f"addr={a} fired {fired} != [{wl}]"
        else:
            assert fired == [], f"out-of-range addr={a} unexpectedly fired {fired}"
    assert _eval_decoder(spec, 0, eval_high=0) == []
    assert _eval_decoder(spec, words - 1, eval_high=0) == []


def test_non_pow2_depth_validation_and_aux_helpers():
    with pytest.raises(ValueError, match="multiple of 16"):
        RomDecoderSpec(RomArraySpec(words=50, bits=16))
    with pytest.raises(ValueError, match="multiple of 32"):
        RomDecoderSpec(RomArraySpec(words=48, bits=16), mux=2)
    with pytest.raises(ValueError, match="multiple of 64"):
        RomDecoderSpec(RomArraySpec(words=96, bits=16), mux=4)
    with pytest.raises(ValueError, match="multiple of 128"):
        RomDecoderSpec(RomArraySpec(words=192, bits=16), mux=8)

    # Power-of-two muxed macros keep their historical high-bit AMUX mapping.
    pow2_m4 = RomDecoderSpec(
        RomArraySpec(words=256, bits=16, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        mux=4,
    )
    assert pow2_m4.way_in_low_bits is False
    assert pow2_m4.wl_bit_offset == 0
    assert pow2_m4.mux_bit_offset == pow2_m4.wl_address_bits

    spec = RomDecoderSpec(
        RomArraySpec(words=48, bits=16, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        chip_enable=True,
        edge_pins=True,
    )
    # predecode_network handles non-pow2 words without overflowing `previous`.
    net0 = predecode_network(spec, 0, nmos="n", pmos="p", wire_ff_per_um=0.2)
    net32 = predecode_network(spec, 32, nmos="n", pmos="p", wire_ff_per_um=0.2)
    assert net0.previous == 47
    assert net32.previous == 15

    # _energy_sites maps wordlines via map_site rather than bit-masking.
    sites = _energy_sites(spec)
    wls_set = {w for w, _ in sites}
    assert 0 not in wls_set
    assert sum(1 for w, _ in sites if w == 47) == 16

    # Non-pow2 muxed macro works across predecode_network, sizing, search, timing, and Verilog.
    spec192 = RomDecoderSpec(
        RomArraySpec(words=192, bits=32, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        chip_enable=True,
        edge_pins=True,
        mux=4,
    )
    net192 = predecode_network(spec192, 0, nmos="n", pmos="p", wire_ff_per_um=0.2)
    assert net192.previous == 47
    assert len(net192.sources) == 5  # 47 = 0b101111 -> 5 bits toggle vs 0
    assert len(net192.held) == 2     # AL<6> (0 in both) + EVAL (1 in both)
    assert size_rom_decoder(spec192).spec.wl_words == 48
    srch = search_rom_shapes(spec192, interleaves=(8,), muxes=(1, 2, 4), packing_evaluations=4)
    assert {c.spec.mux for c in srch.candidates} == {1, 2, 4}
    assert plan_rom_target(spec192, 2000.0, corner="slow").met
    assert estimate_timing(spec192, column_um=estimated_pin_columns(spec192)).min_period > 0
    assert "(A < 8'd192) ? mem[A] : 32'b0" in rom_macro_verilog(spec192, [(0, 0), (191, 31)], "rom192_m4")
    e192 = _energy_sites(spec192)
    assert all(spec192.map_site(w, 0)[0] != 0 for w, _ in e192)
    assert sum(1 for w, _ in e192 if spec192.map_site(w, 0)[0] == 47) == 4 * 32


def test_non_pow2_verilog_bounds_guards():
    sites48 = [(0, 0), (47, 15)]
    spec_ft = RomDecoderSpec(
        RomArraySpec(words=48, bits=16), flow_through=True, chip_enable=True, edge_pins=True
    )
    v_ft = rom_macro_verilog(spec_ft, sites48, "rom48_ft")
    assert "(A < 6'd48) ? mem[A] : 16'b0" in v_ft

    spec_cp = RomDecoderSpec(
        RomArraySpec(words=48, bits=16),
        flow_through=True,
        chip_enable=True,
        ce_paced=True,
        edge_pins=True,
    )
    v_cp = rom_macro_verilog(spec_cp, sites48, "rom48_cp")
    assert "(A < 6'd48) ? mem[A] : 16'b0" in v_cp

    spec_2p = RomDecoderSpec(
        RomArraySpec(words=48, bits=16),
        flow_through=False,
        register=True,
        keeper=True,
        edge_pins=True,
    )
    v_2p = rom_macro_verilog(spec_2p, sites48, "rom48_2p")
    assert "((addr < 6'd48) ? mem[addr] : 16'b0)" in v_2p

    spec_seq = RomDecoderSpec(
        RomArraySpec(words=48, bits=16), sequential=True, edge_pins=True
    )
    v_seq = rom_macro_verilog(spec_seq, sites48, "rom48_seq")
    assert "(ptr == 6'd47) ? 6'd0 : ptr + 6'd1" in v_seq

    # Power-of-two Verilog stays unchanged (no redundant bounds compare).
    spec64 = RomDecoderSpec(
        RomArraySpec(words=64, bits=16), flow_through=True, chip_enable=True, edge_pins=True
    )
    assert "A < 6'd64" not in rom_macro_verilog(spec64, [(0, 0)], "rom64_ft")


def test_independent_precharge_fingers_in_control_and_decoder():
    base = RomControlSpec(fingers=4, edge=True, chip_enable=True)
    boosted = RomControlSpec(
        fingers=4, precharge_fingers=8, edge=True, chip_enable=True
    )
    same = RomControlSpec(fingers=4, precharge_fingers=4, edge=True, chip_enable=True)

    assert same.cell_name == base.cell_name
    assert "_pre8" in boosted.cell_name
    gates = {g.out: g for g in boosted.gates}
    assert gates["PRECHN"].fingers == 8
    assert gates["EVAL"].fingers == 4
    assert gates["SAMPLE"].fingers == 4

    seq_boosted = RomControlSpec(
        fingers=4,
        precharge_fingers=8,
        band_height=(270, 270),
        edge=True,
        chip_enable=True,
        sequential=True,
        rows=2,
    )
    seq_gates = {g.out: g for g in seq_boosted.gates}
    assert seq_gates["PRECHN"].fingers == 8
    assert seq_gates["EVAL"].fingers == 4
    assert "_pre8" in seq_boosted.cell_name

    with pytest.raises(ValueError, match="global precharge"):
        RomControlSpec(
            fingers=4,
            precharge_fingers=8,
            edge=True,
            mux=2,
            selective_precharge=True,
            rows=2,
        )
    with pytest.raises(ValueError, match="precharge_fingers"):
        RomControlSpec(fingers=4, precharge_fingers=0)


def test_folded_addressed_latches_and_controller_shrink_flux_macros():
    # One latch row, a one-row controller and inverter timers: the layout
    # before the fold was searched. The folded one keeps inverter timers too.
    base_512 = RomDecoderSpec(
        RomArraySpec(words=512, bits=532, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        ce_paced=True,
        latch_rows=1,
        control_rows=1,
        stacked_delay=False,
    )
    unfolded_480 = RomDecoderSpec(
        RomArraySpec(words=480, bits=532, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        ce_paced=True,
        latch_rows=1,
        control_rows=1,
        stacked_delay=False,
    )
    folded_480 = RomDecoderSpec(
        RomArraySpec(words=480, bits=532, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        ce_paced=True,
        latch_rows=2,
        skew_sense=True,
        stacked_delay=False,
    )
    assert folded_480.latch_row.rows == 2
    assert folded_480.control_row.rows == 2
    assert "_lr2" in folded_480.cell_name
    assert "_sk" in folded_480.cell_name
    # Row-0 and Row-1 address input pins sit at distinct Y coordinates.
    pts = folded_480.interface_points
    assert pts["A[0]"][1] != pts[f"A[{folded_480.address_bits - 1}]"][1]

    m_512 = rom_metrics(base_512)
    m_unf = rom_metrics(unfolded_480)
    m_fld = rom_metrics(folded_480)
    assert m_fld.area_um2 < m_unf.area_um2 < m_512.area_um2
    assert (folded_480.right_x - folded_480.half.width) < (
        unfolded_480.right_x - unfolded_480.half.width
    )
    t_512 = estimate_timing(base_512, column_um=estimated_pin_columns(base_512))
    t_fld = estimate_timing(folded_480, column_um=estimated_pin_columns(folded_480))
    assert t_fld.at("slow").min_period < t_512.at("slow").min_period

    # Validation guards for latch_rows and control_rows.
    with pytest.raises(ValueError, match="latch_rows"):
        RomDecoderSpec(RomArraySpec(words=48, bits=16), latch_rows=3)
    with pytest.raises(ValueError, match="latch_rows=2"):
        RomDecoderSpec(RomArraySpec(words=48, bits=16), sequential=True, latch_rows=2)
    with pytest.raises(ValueError, match="control_rows"):
        RomDecoderSpec(
            RomArraySpec(words=48, bits=16),
            flow_through=True,
            latch_rows=2,
            control_rows=1,
        )


@pytest.mark.parametrize(
    ("words", "bits", "banks", "control_rows"),
    [
        (48, 16, 1, None),
        (48, 32, 2, 3),
    ],
)
def test_non_pow2_folded_pre8_skew_macro_is_drc_clean(
    words, bits, banks, control_rows, asap7_drc
):
    spec = RomDecoderSpec(
        RomArraySpec(words=words, bits=bits, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        chip_enable=True,
        edge_pins=True,
        banks=banks,
        latch_rows=2,
        control_rows=control_rows,
        precharge_fingers=8,
        skew_sense=True,
    )
    rng = random.Random(7)
    sites = [
        (w, b)
        for w in range(words)
        for b in range(bits)
        if rng.random() < 0.3
    ]
    lib = _library()
    top = build_rom(spec, sites, lib=lib)
    assert asap7_drc(lib, top, tag=f"addr_{words}x{bits}_b{banks}") == []


def _flow_through(words: int, bits: int, **options) -> RomDecoderSpec:
    return RomDecoderSpec(
        RomArraySpec(words, bits), flow_through=True, edge_pins=True, **options
    )


def test_address_decoded_macros_fold_where_that_is_smaller():
    # Folding alone, with inverter timers. At 64x32 mux 2 two latch rows
    # narrow the band the latches and controller share.
    folded = _flow_through(64, 32, mux=2, stacked_delay=False)
    unfolded = _flow_through(64, 32, mux=2, latch_rows=1, stacked_delay=False)
    assert folded.latch_rows is None and folded.latch_fold == (2, 2)
    assert unfolded.latch_fold == (1, 1) and not unfolded.fold_moved
    assert folded.latch_row.rows == 2 and folded.control_row.rows == 2
    assert rom_metrics(folded).area_um2 < rom_metrics(unfolded).area_um2
    assert "_lr2" in folded.cell_name and "_lr" not in unfolded.cell_name
    # The same transistors in other rows load other wires.
    assert circuit_digest(folded) != circuit_digest(unfolded)
    # The fold is read when needed, so a spec rebuilt by replace() searches again.
    assert replace(folded, done_delay=folded.done_delay).latch_fold == (2, 2)
    # Given the rows it chose, the spec builds the same macro without a search.
    assert replace(folded, latch_rows=2, control_rows=2).cell_name == folded.cell_name
    # The fold is judged with the edge pins, so the core without them matches.
    assert replace(folded, edge_pins=False).latch_fold == (2, 2)
    # 64x16 mux 2 with chip enable keeps one latch row and folds the controller.
    ce = _flow_through(64, 16, mux=2, chip_enable=True, stacked_delay=False)
    assert ce.latch_fold == (1, 2)
    assert "_cr2" in ce.cell_name and "_lr" not in ce.cell_name
    # Where folding is not smaller, the default keeps its layout and its name.
    plain = _flow_through(32, 8, stacked_delay=False)
    assert plain.latch_fold == (1, 1) and not plain.fold_moved
    assert plain.cell_name == _flow_through(32, 8, latch_rows=1, stacked_delay=False).cell_name
    # A given latch row count takes the controller's first fold that builds.
    folded2 = _flow_through(64, 32, mux=2, latch_rows=2, stacked_delay=False)
    assert folded2.control_row.rows == 2


def test_address_decoded_macros_stack_their_done_timer_where_that_is_narrower():
    spec = _flow_through(64, 32, mux=2)
    ctrl = spec.control_row
    done = next(g for g in ctrl.gates if g.out == "DONE")
    assert ctrl.stacked_done and done.kind == "dly" and done.frame == ctrl.delay_frame(0)
    assert done.chain.columns < 2 * spec.done_delay and "_sd" in spec.cell_name
    plain = _flow_through(64, 32, mux=2, stacked_delay=False)
    assert rom_metrics(spec).area_um2 < rom_metrics(plain).area_um2
    # The narrower controller leaves the latches in one row here.
    assert spec.latch_fold == (1, 1) and plain.latch_fold == (2, 2)
    # Given its choices, the spec builds the same macro without a search.
    again = replace(spec, latch_rows=1, control_rows=1, stacked_delay=True)
    assert again.cell_name == spec.cell_name
    # Without flow-through there is no DONE timer to stack.
    with pytest.raises(ValueError, match="stacked_delay needs"):
        RomDecoderSpec(RomArraySpec(64, 32), mux=2, register=True, stacked_delay=True)


@pytest.mark.parametrize(
    ("words", "bits", "options", "layout"),
    [
        (64, 32, {"mux": 2}, (1, 1, True)),
        (64, 32, {"mux": 2, "stacked_delay": False}, (2, 2, False)),
        (128, 32, {"mux": 4}, (2, 2, True)),
    ],
    ids=["stacked", "folded", "folded-and-stacked"],
)
def test_an_address_decoded_macro_is_drc_and_lvs_clean(tmp_path, words, bits, options, layout):
    if not all(shutil.which(tool) for tool in ("gdscheck", "klayout")):
        pytest.skip("gdscheck and KLayout are required")
    spec = _flow_through(words, bits, **options)
    assert (*spec.latch_fold, spec.control_row.stacked_done) == layout
    sites = sites_from_words([(w * 131 + 17) % (1 << bits) for w in range(words)], spec)
    assert not write_rom_package(spec, sites, tmp_path, drc=True, lvs=True)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    built = manifest["spec"]
    assert (built["latch_rows"], built["control_rows"], built["stacked_delay"]) == layout
    result = manifest["artifacts"]["macro"]
    assert result["drc"] == {} and result["lvs"] == "passed"


@pytest.mark.parametrize(
    ("words", "bits", "options"),
    [
        (96, 16, {"mux": 2, "flow_through": True}),
        (96, 16, {"mux": 2, "flow_through": False, "register": True, "keeper": True}),
        (192, 16, {"mux": 4, "flow_through": True, "selective_precharge": True, "chip_enable": True}),
        (192, 32, {"mux": 4, "banks": 2, "flow_through": True, "chip_enable": True, "latch_rows": 2}),
        (384, 16, {"mux": 8, "flow_through": True}),
    ],
    ids=["96x16-m2-ft", "96x16-m2-2p", "192x16-m4-sp-ce", "192x32-m4-b2-lr2", "384x16-m8-ft"],
)
def test_non_pow2_muxed_addressed_macros_are_drc_and_lvs_clean(
    tmp_path, words, bits, options
):
    if not all(shutil.which(tool) for tool in ("gdscheck", "klayout")):
        pytest.skip("gdscheck and KLayout are required")
    spec = RomDecoderSpec(
        RomArraySpec(words=words, bits=bits, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        edge_pins=True,
        **options,
    )
    sites = sites_from_words(
        [(w * 131 + 17) & ((1 << bits) - 1) for w in range(words)], spec
    )
    assert not write_rom_package(spec, sites, tmp_path, drc=True, lvs=True)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    result = manifest["artifacts"]["macro"]
    assert result["drc"] == {} and result["lvs"] == "passed"
