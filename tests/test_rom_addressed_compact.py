"""Tests for non-power-of-two addressed NOR ROMs, independent PRECHN sizing,
and folded addressed latches/controller."""

from __future__ import annotations

import random

import gdspy
import pytest

from chipforge_asap7.devices import (
    RomArraySpec,
    RomBitcellSpec,
    RomDecoderSpec,
    build_rom,
)
from chipforge_asap7.devices.rom_control import RomControlSpec
from chipforge_asap7.devices.rom_predecode_spice import predecode_network
from chipforge_asap7.devices.rom_search import rom_metrics
from chipforge_asap7.devices.rom_timing import _energy_sites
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
    for bit in range(spec.wl_address_bits):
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
            *range(0, 64),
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


def test_non_pow2_depth_validation_and_aux_helpers():
    with pytest.raises(ValueError, match="multiple of 16"):
        RomDecoderSpec(RomArraySpec(words=50, bits=16))
    with pytest.raises(ValueError, match="power-of-two"):
        RomDecoderSpec(RomArraySpec(words=48, bits=16), mux=2)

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
    base_512 = RomDecoderSpec(
        RomArraySpec(words=512, bits=532, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        ce_paced=True,
    )
    unfolded_480 = RomDecoderSpec(
        RomArraySpec(words=480, bits=532, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        banks=2,
        chip_enable=True,
        ce_paced=True,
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
