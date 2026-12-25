"""The NOR ROM's read controller: its handshake, DRC and LVS.

The handshake runs on the controller's own transistor netlist at switch
level.  DRC and LVS skip when gdscheck or KLayout is missing;
``ASAP7_REQUIRE_TOOLS=1`` makes that a failure.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import gdspy
import numpy as np
import pytest
from test_rom_decoder import _settle

from chipforge_asap7.devices import RowSupportSpec, build_row_support, delay_cell
from chipforge_asap7.devices.rom_control import (
    RomControlSpec,
    assign_levels,
    auto_done_delay,
    auto_prech_delay,
    build_rom_control_row,
)
from chipforge_asap7.devices.rom_latch import M3_EDGE
from chipforge_asap7.devices.rom_timing import CORNERS
from chipforge_asap7.devices.spice import _osdi_command_path, translate_asap7_model
from chipforge_asap7.verification.lvs import run_lvs

NO_TAP_IN_CELL = {"ACTIVE.LUP.1"}

SPECS = [
    RomControlSpec(),
    RomControlSpec(fingers=1),
    RomControlSpec(fingers=8, vt="lvt"),
    RomControlSpec(edge=True),
    RomControlSpec(edge=True, done_delay=1),
    RomControlSpec(rows=2),
    RomControlSpec(edge=True, rows=2),
    RomControlSpec(edge=True, rows=3),
    RomControlSpec(edge=True, done_delay=9, rows=2, vt="lvt"),
    RomControlSpec(mux=2),
    RomControlSpec(mux=4),
    RomControlSpec(mux=8),
    RomControlSpec(edge=True, rows=2, mux=2),
    RomControlSpec(edge=True, rows=2, mux=4),
    RomControlSpec(edge=True, rows=3, mux=4),
    RomControlSpec(edge=True, rows=2, mux=8),
]

SELECTIVE_SPECS = [
    RomControlSpec(selective_precharge=True, prech_delay=4),
    RomControlSpec(
        edge=False, rows=2, mux=2, selective_precharge=True, prech_delay=4
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=2,
        selective_precharge=True,
        prech_delay=4,
    ),
    RomControlSpec(
        edge=False, rows=2, mux=4, selective_precharge=True, prech_delay=10
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=4,
        selective_precharge=True,
        prech_delay=10,
    ),
    RomControlSpec(
        edge=False, rows=2, mux=8, selective_precharge=True, prech_delay=14
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=8,
        selective_precharge=True,
        prech_delay=14,
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=3,
        mux=8,
        selective_precharge=True,
        prech_delay=24,
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=3,
        mux=8,
        selective_precharge=True,
        prech_delay=28,
        vt="lvt",
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=8,
        selective_precharge=True,
        prech_delay=14,
        vt="slvt",
    ),
    RomControlSpec(
        edge=False,
        rows=2,
        mux=2,
        selective_precharge=True,
        prech_delay=6,
        vt="slvt",
        sample_fingers=8,
    ),
]

CE_SPECS = [
    RomControlSpec(chip_enable=True),
    RomControlSpec(edge=True, chip_enable=True),
    RomControlSpec(edge=False, rows=2, mux=4, chip_enable=True),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=4,
        chip_enable=True,
    ),
    RomControlSpec(
        edge=False,
        rows=2,
        mux=2,
        selective_precharge=True,
        prech_delay=4,
        chip_enable=True,
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=4,
        selective_precharge=True,
        prech_delay=10,
        chip_enable=True,
    ),
    RomControlSpec(
        edge=False,
        rows=2,
        mux=8,
        selective_precharge=True,
        prech_delay=14,
        chip_enable=True,
    ),
    RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=3,
        mux=8,
        selective_precharge=True,
        prech_delay=28,
        chip_enable=True,
    ),
]

ALL_SPECS = [*SPECS, *SELECTIVE_SPECS, *CE_SPECS]


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


class _Controller:
    """The controller's netlist at switch level, stepped through input changes."""

    NET: ClassVar[dict[str, str]] = {"VDD": "VDD", "VSS": "VSS"}

    def __init__(self, spec: RomControlSpec) -> None:
        self.devices = [
            {"terminals": (d, s), "gate": g, "pmos": flavor == "p"}
            for _, d, g, s, flavor, _ in spec.devices
        ]
        self.value: dict = {}

    def step(self, **inputs: int) -> dict:
        driven = {"VDD": 1, "VSS": 0, **inputs}
        self.value = _settle(self.devices, self.NET, driven, self.value)
        return self.value

    def outputs(self) -> tuple:
        return tuple(self.value.get(n) for n in ("PRECHN", "EVAL", "SAMPLE"))


def test_a_read_cycle_runs_the_phases_in_order():
    c = _Controller(RomControlSpec())
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (0, 0, 0)  # precharging
    c.step(CLK=0, RESETN=1, READY=0)
    assert c.outputs() == (1, 1, 0)  # precharge off, wordline on
    c.step(CLK=0, RESETN=1, READY=1)
    assert c.outputs() == (1, 1, 1)  # the replica has read: sample
    c.step(CLK=1, RESETN=1, READY=1)
    assert c.outputs() == (0, 0, 0)
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (0, 0, 0)


def test_each_phase_waits_for_the_one_before():
    """Held at its old value, each driver output holds the next phase back."""
    spec = RomControlSpec()
    c = _Controller(spec)
    c.step(CLK=1, RESETN=1, READY=0)
    # PRECHN still low (its driver not through): EVAL must not rise.
    c.step(CLK=0, RESETN=1, READY=1, PRECHN=0)
    assert c.value["EVAL"] == 0 and c.value["SAMPLE"] == 0
    c.step(CLK=0, RESETN=1, READY=1)
    assert c.outputs() == (1, 1, 1)
    # CLK rises with SAMPLE still high: EVAL and PRECHN wait for it.
    c.step(CLK=1, RESETN=1, READY=1, SAMPLE=1)
    assert c.value["EVAL"] == 1 and c.value["PRECHN"] == 1
    # SAMPLE down, EVAL still high: PRECHN waits for EVAL.
    c.step(CLK=1, RESETN=1, READY=1, EVAL=1)
    assert c.value["SAMPLE"] == 0 and c.value["PRECHN"] == 1
    c.step(CLK=1, RESETN=1, READY=1)
    assert c.outputs() == (0, 0, 0)


def test_resetn_drains_a_read_like_clk_high():
    c = _Controller(RomControlSpec())
    c.step(CLK=1, RESETN=1, READY=0)
    c.step(CLK=0, RESETN=1, READY=1)
    assert c.outputs() == (1, 1, 1)
    c.step(CLK=0, RESETN=0, READY=1)
    assert c.outputs() == (0, 0, 0)
    c.step(CLK=0, RESETN=0, READY=0)
    assert c.outputs() == (0, 0, 0)  # no read while reset


def test_an_edge_read_runs_once_per_rising_edge():
    """With `edge`, CLK rising starts a read and the replica ends it."""
    c = _Controller(RomControlSpec(edge=True))
    c.step(CLK=0, RESETN=0, READY=0)
    c.step(CLK=0, RESETN=1, READY=0)
    assert c.outputs() == (0, 0, 0)  # idle: precharging
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (1, 1, 0)  # the edge: precharge off, wordline on
    c.step(CLK=1, RESETN=1, READY=1)
    assert c.outputs() == (0, 0, 0)  # sampled, DONE, and drained by itself
    assert c.value["REQ"] == 0 and c.value["ARMED"] == 0
    # The replica precharges; CLK still high starts nothing.
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (0, 0, 0)
    c.step(CLK=0, RESETN=1, READY=0)
    assert c.outputs() == (0, 0, 0) and c.value["ARMED"] == 1
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (1, 1, 0)  # the next edge


def test_an_edge_read_waits_out_reset():
    c = _Controller(RomControlSpec(edge=True))
    c.step(CLK=0, RESETN=0, READY=0)
    c.step(CLK=1, RESETN=0, READY=0)
    assert c.outputs() == (0, 0, 0)
    # A read under way drains when RESETN falls.
    c.step(CLK=0, RESETN=1, READY=0)
    c.step(CLK=1, RESETN=1, READY=0)
    assert c.outputs() == (1, 1, 0)
    c.step(CLK=1, RESETN=0, READY=0)
    assert c.outputs() == (0, 0, 0)


def test_done_delay_is_odd():
    with pytest.raises(ValueError, match="done_delay must be odd"):
        RomControlSpec(edge=True, done_delay=2)
    assert RomControlSpec(edge=True).cell_name.startswith("rom_control_edge15_")


def test_levels_keep_tracks_on_one_level_apart():
    spans = {"a": (0, 100), "b": (120, 200), "c": (150, 300), "d": (90, 110)}
    # b would be 20 nm past a's end and 10 past d's: it takes a third level,
    # and c, 50 nm past a, joins a.
    assert assign_levels(spans, 3) == {"a": 0, "d": 1, "b": 2, "c": 0}
    assert assign_levels(spans, 3, fixed={"c": 1}) == {"c": 1, "a": 0, "d": 1, "b": 2}
    with pytest.raises(ValueError, match="no M2 level"):
        assign_levels(spans, 1)


def test_isolated_rows_only_trip_the_missing_body_tap(asap7_drc):
    library = _library()
    top = library.new_cell("rom_control_isolated")
    cursor = 0
    for spec in ALL_SPECS:
        top.add(
            gdspy.CellReference(build_rom_control_row(spec, lib=library), (cursor, 0))
        )
        cursor += spec.width + 1080
    assert set(asap7_drc(library, top, tag="isolated")) == NO_TAP_IN_CELL


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.cell_name)
def test_terminated_row_is_clean(spec, asap7_drc):
    library = _library()
    row = build_rom_control_row(spec, lib=library)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=spec.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("rom_control_terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        cell = row if item == "row" else support[item]
        top.add(gdspy.CellReference(cell, origin=(cursor, 0)))
        cursor += spec.width if item == "row" else cell.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag="terminated") == []


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda spec: spec.cell_name)
def test_row_matches_its_unit_fin_reference(spec, tmp_path: Path, require_klayout):
    library = _library()
    build_rom_control_row(spec, lib=library)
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


def test_a_crossed_input_fails(tmp_path: Path, require_klayout):
    """A reference whose SAMPLE NAND takes PRECHN for EVAL must not match."""
    spec = RomControlSpec()
    library = _library()
    build_rom_control_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = spec.lvs_reference()
    wrong = text.replace("MP_SN_1_f0 VDD EVAL SN", "MP_SN_1_f0 VDD PRECHN SN")
    assert wrong != text
    reference.write_text(wrong)
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_folding_shrinks_width_and_preserves_netlist():
    one = RomControlSpec(edge=True, rows=1)
    two = RomControlSpec(edge=True, rows=2)
    three = RomControlSpec(edge=True, rows=3)
    assert one.width <= 4600  # down from 6264 nm uncompacted
    assert two.width <= 2600  # ~2.6x narrower than 6264 nm
    assert three.width <= 1800  # ~3.8x narrower than 6264 nm
    assert one.height == 486
    assert two.height == 972
    assert three.height == 1458
    assert one.devices == two.devices == three.devices
    assert one.pins == two.pins == three.pins
    assert two.cell_name.endswith("_r2")
    assert three.cell_name.endswith("_r3")


def test_invalid_rows_is_refused():
    with pytest.raises(ValueError, match="rows must be >= 1"):
        RomControlSpec(rows=0)
    with pytest.raises(ValueError, match="cannot fold"):
        RomControlSpec(rows=12)


@pytest.mark.parametrize("mux", [2, 4, 8])
def test_mux_ysel_is_one_hot(mux):
    spec = RomControlSpec(edge=True, rows=2, mux=mux)
    c = _Controller(spec)
    bits = mux.bit_length() - 1
    for way in range(mux):
        amux = {f"AMUX<{i}>": (way >> i) & 1 for i in range(bits)}
        c.step(CLK=0, RESETN=1, READY=0, **amux)
        ysel = [c.value[f"YSEL<{w}>"] for w in range(mux)]
        assert ysel == [int(w == way) for w in range(mux)]


def test_invalid_mux_is_refused():
    with pytest.raises(ValueError, match="mux must be one of"):
        RomControlSpec(mux=16)
    with pytest.raises(TypeError, match="mux must be an integer"):
        RomControlSpec(mux=False)


def test_auto_done_delay_is_odd_and_scales_with_macro_geometry():
    small_m1 = auto_done_delay(words=64, bits=16, mux=1, banks=1, fins=1)
    tall_m1 = auto_done_delay(words=1024, bits=148, mux=1, banks=1, fins=2)
    m2 = auto_done_delay(words=1024, bits=148, mux=2, banks=1, fins=1)
    m8_b2 = auto_done_delay(words=8192, bits=148, mux=8, banks=2, fins=1)
    for d in (small_m1, tall_m1, m2, m8_b2):
        assert d >= 3 and d % 2 == 1
    assert small_m1 < tall_m1
    assert m2 < 15 and m8_b2 < 15
    # A wide mux-1 bank outgrows the default 15: 1024x592 at two banks fails
    # a fast-corner read at 23 and reads at 25.
    wide_b2 = auto_done_delay(words=1024, bits=592, mux=1, banks=2, fins=1)
    assert wide_b2 % 2 == 1 and wide_b2 >= 25
    assert auto_done_delay(words=1024, bits=400, mux=1, banks=1, fins=1) > 15
    with pytest.raises(ValueError, match="mux must be one of"):
        auto_done_delay(words=64, bits=16, mux=3)
    with pytest.raises(ValueError, match="banks must be 1 or 2"):
        auto_done_delay(words=64, bits=16, banks=3)


# ── Selective Precharge FSM Tests ────────────────────────────────────────────
def test_auto_prech_delay_is_even_and_calibrated_to_geometry():
    small_b1 = auto_prech_delay(words=128, bits=16, mux=2, banks=1, fins=1)
    small_b2 = auto_prech_delay(words=128, bits=16, mux=2, banks=2, fins=1)
    mid_b1 = auto_prech_delay(words=4096, bits=148, mux=8, banks=1, fins=1)
    mid_b2 = auto_prech_delay(words=4096, bits=148, mux=8, banks=2, fins=1)
    mid_b2_f2 = auto_prech_delay(words=4096, bits=148, mux=8, banks=2, fins=2)
    big_b2 = auto_prech_delay(words=8192, bits=148, mux=8, banks=2, fins=1)
    for d in (small_b1, small_b2, mid_b1, mid_b2, mid_b2_f2, big_b2):
        assert d >= 4 and d % 2 == 0 and d <= 28
    assert small_b1 == 4
    assert small_b2 == 6
    assert mid_b1 == 10
    assert mid_b2 == 14  # +4 stages for dual-bank M5 bridge skew
    assert mid_b2_f2 > mid_b2
    from chipforge_asap7.verification.stack import WIRE_CORNER

    assert big_b2 == (26 if WIRE_CORNER == "maximum" else 22)

    # 16K (half_words=1024 > 512) exceeds the 28-stage cap and is guarded cleanly.
    with pytest.raises(ValueError, match="28-stage cap"):
        auto_prech_delay(words=16384, bits=148, mux=8, banks=2, fins=1)
    with pytest.raises(ValueError, match="28-stage cap"):
        auto_prech_delay(words=8192, bits=148, mux=4, banks=2, fins=1)

    # Also accepts a RomDecoderSpec-like object.
    mock_spec = SimpleNamespace(
        array=SimpleNamespace(words=4096, bits=148, bitcell=SimpleNamespace(fins=1)),
        mux=8,
        banks=2,
    )
    assert auto_prech_delay(mock_spec) == mid_b2

    with pytest.raises(ValueError, match="mux must be one of"):
        auto_prech_delay(words=128, bits=16, mux=3)
    with pytest.raises(ValueError, match="banks must be 1 or 2"):
        auto_prech_delay(words=128, bits=16, mux=2, banks=3)
    with pytest.raises(ValueError, match="positive integers"):
        auto_prech_delay(words=0, bits=16, mux=2, banks=1, fins=1)


def test_sample_fingers_and_selective_precharge_rvt_delay_chain():
    # Default sample_fingers widens to max(fingers, 8) on mux >= 4, keeps fingers on mux < 4.
    m1 = RomControlSpec(mux=1)
    m2 = RomControlSpec(mux=2)
    m4 = RomControlSpec(mux=4, rows=2)
    m8 = RomControlSpec(mux=8, rows=2)
    assert m1.effective_sample_fingers == 4 and "_sf" not in m1.cell_name
    assert m2.effective_sample_fingers == 4 and "_sf" not in m2.cell_name
    assert m4.effective_sample_fingers == 8 and "_f4_sf8_" in m4.cell_name
    assert m8.effective_sample_fingers == 8 and "_f4_sf8_" in m8.cell_name
    assert next(g for g in m1.gates if g.out == "SN").fingers == 1
    assert next(g for g in m2.gates if g.out == "SN").fingers == 1
    assert next(g for g in m4.gates if g.out == "SN").fingers == 2
    assert next(g for g in m8.gates if g.out == "SN").fingers == 2
    m2_w = RomControlSpec(mux=2, rows=2, sample_fingers=8)
    assert m2_w.effective_sample_fingers == 8 and "_f4_sf8_" in m2_w.cell_name
    assert next(g for g in m2_w.gates if g.out == "SN").fingers == 2
    assert next(g for g in m2_w.gates if g.out == "SAMPLE").fingers == 8
    assert next(g for g in m2_w.gates if g.out == "EVAL").fingers == 4
    with pytest.raises(ValueError, match="sample_fingers must be >= 1"):
        RomControlSpec(sample_fingers=0)
    with pytest.raises(TypeError, match="sample_fingers must be an integer"):
        RomControlSpec(sample_fingers=True)

    # Selective-precharge PL0..PDLY_N delay chain stays strictly RVT inside LVT/SLVT controller.
    for vt in ("lvt", "slvt"):
        sp = RomControlSpec(
            edge=True,
            sample_feedback=True,
            done_delay=5,
            rows=2,
            mux=4,
            selective_precharge=True,
            prech_delay=10,
            vt=vt,
        )
        assert sp.has_mixed_vt
        nl = sp.netlist()
        for dev, *_ in sp.devices:
            is_pl = dev.startswith(("MP_PL", "MN_PL", "MP_PDLY_N_", "MN_PDLY_N_"))
            expected = "rvt" if is_pl else vt
            assert sp.device_vt(dev) == expected
            flavor = "pmos" if dev.startswith("MP_") else "nmos"
            assert f"{dev} " in nl
            line = next(ln for ln in nl.splitlines() if ln.startswith(f"{dev} "))
            assert f" {flavor}_{expected} " in line


def test_selective_precharge_validation_and_backwards_compat():
    # Default selective_precharge=False omits PRECH_SELN and _sp tag.
    default_spec = RomControlSpec(edge=True, rows=2, mux=4)
    assert not default_spec.selective_precharge
    assert "PRECH_SELN" not in default_spec.pins
    assert "_sp" not in default_spec.cell_name

    # Validation when selective_precharge=True.
    with pytest.raises(ValueError, match="prech_delay must be even and >= 2"):
        RomControlSpec(selective_precharge=True, prech_delay=3)
    with pytest.raises(ValueError, match="prech_delay must be even and >= 2"):
        RomControlSpec(selective_precharge=True, prech_delay=0)
    with pytest.raises(TypeError, match="prech_delay must be an integer"):
        RomControlSpec(selective_precharge=True, prech_delay=True)

    sp = RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=4,
        selective_precharge=True,
        prech_delay=10,
    )
    assert "_sp10_" in sp.cell_name
    assert "PRECH_SELN" in sp.pins
    assert "PRECH_SELN" in sp.top_output_pins
    assert "PRECH_SELN" in sp._top_m3_outputs
    assert "PRECHN" in sp.pins
    assert sp.pin_positions["PRECHN"][0] == "M2"
    metal, (px, py) = sp.pin_positions["PRECH_SELN"]
    assert metal == "M3"
    assert py == sp.height - M3_EDGE - 9
    ps_gate = next(g for g in sp.gates if g.out == "PRECH_SELN")
    assert px == sp.out_x(ps_gate) == sp.pin_x("PRECH_SELN")


def test_selective_precharge_packs_across_all_mux_and_delay_combos():
    """M2-aware cut search packs every (edge, mux, prech_delay) into LEVELS = 7."""
    for edge in (False, True):
        for mux in (2, 4, 8):
            for pd in (4, 10, 14, 24, 28):
                rows = 3 if (mux == 8 and pd > 14) else 2
                spec = RomControlSpec(
                    edge=edge,
                    sample_feedback=edge,
                    done_delay=5 if edge else 15,
                    rows=rows,
                    mux=mux,
                    selective_precharge=True,
                    prech_delay=pd,
                )
                assert all(
                    max(lvs.values(), default=0) < 7 for lvs in spec.row_net_levels
                )


def test_selective_precharge_level_fsm_and_break_before_make():
    """Switch-level verification of standby, selective pulse, break-before-make, and drain."""
    spec = RomControlSpec(
        edge=False, rows=2, mux=2, selective_precharge=True, prech_delay=4
    )
    c = _Controller(spec)
    # Standby under RESETN=0: PRECH_SELN=1 (all prechargers OFF), EVAL=0, SAMPLE=0, AL_HOLD=0.
    c.step(CLK=1, RESETN=0, READY=1, **{"AMUX<0>": 0})
    assert c.value["PRECH_SELN"] == 1
    assert c.value["EVAL"] == 0
    assert c.value["SAMPLE"] == 0
    assert c.value["PRECHN"] == 0
    assert c.value["PDONE"] == 0
    assert c.value["PDONEN"] == 1

    # Idle with RESETN=1, CLK=1: still standby.
    c.step(CLK=1, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
    ) == (0, 1, 0, 0)

    # CLK falls with AL_HOLD (PRECHN) held low: neither PRECH_SELN nor EVAL may fire.
    c.step(CLK=0, RESETN=1, READY=1, PRECHN=0, **{"AMUX<0>": 0})
    assert c.value["PRECH_SELN"] == 1 and c.value["EVAL"] == 0

    # Release PRECHN: AL_HOLD rises, PRECH_SELN pulses low while EVAL stays 0 (READY=1).
    c.step(CLK=0, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
        c.value["PDONE"],
    ) == (1, 0, 0, 0, 0)

    # Break-before-make: even once READY falls (replica precharged -> PDONE=1),
    # holding PRECH_SELN=0 keeps EVAL=0!
    c.step(CLK=0, RESETN=1, READY=0, PRECH_SELN=0, **{"AMUX<0>": 0})
    assert c.value["PDONE"] == 1 and c.value["PDONEN"] == 0
    assert c.value["EVAL"] == 0 and c.value["SAMPLE"] == 0

    # Release PRECH_SELN -> PRECH_SELN rises to 1, then EVAL rises to 1.
    c.step(CLK=0, RESETN=1, READY=0, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
    ) == (1, 1, 1, 0)

    # Replica evaluates (READY=1): SAMPLE rises while PRECH_SELN stays 1.
    c.step(CLK=0, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
    ) == (1, 1, 1, 1)

    # Drain order: CLK rises with SAMPLE still held high -> EVAL, AL_HOLD, PDONE wait; PRECH_SELN stays 1!
    c.step(CLK=1, RESETN=1, READY=1, SAMPLE=1, **{"AMUX<0>": 0})
    assert c.value["EVAL"] == 1
    assert c.value["PRECHN"] == 1
    assert c.value["PDONE"] == 1
    assert c.value["PRECH_SELN"] == 1

    # SAMPLE drops, EVAL still held high -> AL_HOLD and PDONE wait; PRECH_SELN stays 1!
    c.step(CLK=1, RESETN=1, READY=1, EVAL=1, **{"AMUX<0>": 0})
    assert c.value["SAMPLE"] == 0
    assert c.value["PRECHN"] == 1
    assert c.value["PDONE"] == 1
    assert c.value["PRECH_SELN"] == 1

    # Full drain returns to standby without pulsing PRECH_SELN.
    c.step(CLK=1, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
        c.value["PDONE"],
        c.value["PDONEN"],
    ) == (0, 1, 0, 0, 0, 1)

    # Mid-precharge RESETN=0 cleanly aborts to standby.
    c.step(CLK=0, RESETN=1, READY=1, **{"AMUX<0>": 1})
    assert c.value["PRECH_SELN"] == 0 and c.value["EVAL"] == 0
    c.step(CLK=0, RESETN=0, READY=1, **{"AMUX<0>": 1})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
        c.value["PDONE"],
        c.value["PDONEN"],
    ) == (0, 1, 0, 0, 0, 1)


def test_selective_precharge_edge_fsm_runs_once_per_rising_edge():
    """Edge-triggered selective precharge executes full cycle and self-drains."""
    spec = RomControlSpec(
        edge=True,
        done_delay=3,
        rows=2,
        mux=2,
        selective_precharge=True,
        prech_delay=4,
    )
    c = _Controller(spec)
    c.step(CLK=0, RESETN=0, READY=1, **{"AMUX<0>": 0})
    c.step(CLK=0, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
        c.value["ARMED"],
    ) == (0, 1, 0, 0, 1)

    # Rising edge with discharged replica (READY=1) enters selective precharge.
    c.step(CLK=1, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
    ) == (1, 0, 0, 0)

    # Replica precharges (READY=0): precharge releases and EVAL rises.
    c.step(CLK=1, RESETN=1, READY=0, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
    ) == (1, 1, 1, 0)

    # Replica evaluates (READY=1): SAMPLE -> DONE -> self-drains back to standby.
    c.step(CLK=1, RESETN=1, READY=1, **{"AMUX<0>": 0})
    assert (
        c.value["PRECHN"],
        c.value["PRECH_SELN"],
        c.value["EVAL"],
        c.value["SAMPLE"],
        c.value["REQ"],
        c.value["PDONE"],
        c.value["PDONEN"],
    ) == (0, 1, 0, 0, 0, 0, 1)


@pytest.mark.parametrize("mux", [2, 4, 8])
def test_selective_precharge_mux_ysel_is_one_hot(mux):
    spec = RomControlSpec(
        edge=True,
        sample_feedback=True,
        done_delay=5,
        rows=2,
        mux=mux,
        selective_precharge=True,
        prech_delay=4,
    )
    c = _Controller(spec)
    bits = mux.bit_length() - 1
    for way in range(mux):
        amux = {f"AMUX<{i}>": (way >> i) & 1 for i in range(bits)}
        c.step(CLK=0, RESETN=1, READY=1, SAMPLE_ACKB=1, **amux)
        ysel = [c.value[f"YSEL<{w}>"] for w in range(mux)]
        assert ysel == [int(w == way) for w in range(mux)]


def _find_osdi_or_none() -> Path | None:
    rel = Path("build/brom_timing/model/BSIMCMG107.osdi")
    if rel.is_file():
        return rel.resolve()
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        candidate = Path(common).resolve().parent / rel
        if candidate.is_file():
            return candidate
    except (OSError, subprocess.CalledProcessError):
        pass
    host = Path("/home/jeff/iv4/repos/chipforge_asap7") / rel
    return host if host.is_file() else None


def _crossings(
    t: np.ndarray, v: np.ndarray, thr: float, direction: str
) -> list[float]:
    """Interpolated threshold crossing times (in seconds) for rising/falling edges."""
    out: list[float] = []
    for i in range(len(v) - 1):
        v0, v1 = float(v[i]), float(v[i + 1])
        if direction == "rise" and v0 < thr <= v1:
            frac = (thr - v0) / (v1 - v0)
            out.append(float(t[i] + frac * (t[i + 1] - t[i])))
        elif direction == "fall" and v0 > thr >= v1:
            frac = (v0 - thr) / (v0 - v1)
            out.append(float(t[i] + frac * (t[i + 1] - t[i])))
    return out


@pytest.mark.parametrize("corner_name", ["typical", "slow"])
@pytest.mark.parametrize("edge", [True, False])
def test_selective_precharge_bsimcmg_fsm_two_cycles(
    corner_name: str, edge: bool, tmp_path: Path, external_tool
):
    """Closed-loop BSIM-CMG 107 ngspice verification of 2-cycle selective precharge FSM.

    Verifies across TT and SS, for both edge=True and edge=False:
    - Standby state (PRECH_SELN=1, EVAL=0, SAMPLE=0, AL_HOLD=0, PDONE=0, PDONEN=1).
    - Exact sequence on both cycles:
      REQ↑ -> AL_HOLD↑ -> PRECH_SELN↓ -> READY↓ -> PDLY_N↓ -> PRECH_SELN↑ ->
      EVAL↑ -> READY↑ -> SAMPLE↑ -> REQ↓ -> SAMPLE↓ -> EVAL↓ -> AL_HOLD↓.
    - Zero overlap (strict positive dead-time) between PRECH_SELN=0 and EVAL=1.
    - Zero end-of-cycle PRECH_SELN glitch during drain.
    """
    ngspice = shutil.which("ngspice")
    external_tool(ngspice is not None, "ngspice is not installed")
    osdi = _find_osdi_or_none()
    external_tool(osdi is not None, "BSIMCMG107.osdi not found")
    corner = CORNERS[corner_name]
    try:
        card_path = corner.model_card()
    except FileNotFoundError:
        card_path = None
    external_tool(card_path is not None, f"ASAP7 model card {corner.card} not found")
    assert ngspice is not None and osdi is not None and card_path is not None

    spec = RomControlSpec(
        edge=edge,
        done_delay=5 if edge else 15,
        rows=2,
        mux=2,
        selective_precharge=True,
        prech_delay=4,
    )
    vdd = corner.vdd
    card_txt = card_path.read_text()
    models_path = tmp_path / f"{corner_name}_models.spice"
    models_path.write_text(
        translate_asap7_model(card_txt, "nmos_rvt")
        + "\n"
        + translate_asap7_model(card_txt, "pmos_rvt")
    )

    # Flatten controller transistors directly into BSIM-CMG OSDI instances (N...).
    def _snode(net: str) -> str:
        if net == "VSS":
            return "0"
        return net.replace("<", "_").replace(">", "").lower()

    lines = [
        f"* Selective precharge FSM BSIM-CMG 107 behavioral test ({corner_name}, edge={edge})",
        f'.include "{models_path}"',
        f".temp {corner.temperature_c}",
        f"VVDD vdd 0 {vdd}",
        "VAMUX0 amux_0 0 0",
        # RESETN low for 100 ps (standby check), then high for 2 cycles.
        f"VRESETN resetn 0 PWL(0 0 100p 0 110p {vdd})",
    ]
    if edge:
        # Rising-edge reads at t=200 ps and t=1400 ps (1200 ps period).
        lines.append(
            f"VCLK clk 0 PWL(0 0 200p 0 210p {vdd} 800p {vdd} 810p 0 "
            f"1400p 0 1410p {vdd} 2000p {vdd} 2010p 0)"
        )
        stop_ps = 2600
    else:
        # Level-sensitive reads while CLK=0: [200..900 ps] and [1400..2100 ps].
        lines.append(
            f"VCLK clk 0 PWL(0 {vdd} 200p {vdd} 210p 0 900p 0 910p {vdd} "
            f"1400p {vdd} 1410p 0 2100p 0 2110p {vdd})"
        )
        stop_ps = 2600

    for dev, drain, gate, source, flavor, fins in spec.devices:
        model = spec.bands[flavor].spec
        bulk = "0" if flavor == "n" else "vdd"
        lines.append(
            f"N{dev} {_snode(drain)} {_snode(gate)} {_snode(source)} {bulk} "
            f"{model.model} L={model.gate_length}n NFIN={fins} NF=1"
        )

    # Closed-loop behavioral replica: BL_REP starts at 0 V (discharged -> READY=VDD),
    # precharges via 6-fin PMOS when PRECH_SELN=0, discharges via 2-fin NMOS when EVAL=1.
    lines += [
        "C_BLREP bl_rep 0 8f",
        "NP_REP bl_rep prech_seln vdd vdd pmos_rvt L=20n NFIN=6 NF=1",
        "NN_REP bl_rep eval 0 0 nmos_rvt L=20n NFIN=2 NF=1",
        "NP_RDY ready bl_rep vdd vdd pmos_rvt L=20n NFIN=4 NF=1",
        "NN_RDY ready bl_rep 0 0 nmos_rvt L=20n NFIN=4 NF=1",
        # Realistic output loads on controller drivers.
        "CL_PRECHN prechn 0 5f",
        "CL_PRECH_SELN prech_seln 0 8f",
        "CL_EVAL eval 0 6f",
        "CL_SAMPLE sample 0 6f",
        ".ic v(bl_rep)=0",
    ]

    watch = [
        "req",
        "prechn",
        "prech_seln",
        "ready",
        "pdly_n",
        "eval",
        "sample",
        "pdone",
        "pdonen",
    ]
    out_dat = tmp_path / "waves.dat"
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=9",
        "save " + " ".join(f"v({n})" for n in watch),
        f"tran 1p {stop_ps}p 0 1p",
        f"wrdata {out_dat} " + " ".join(f"v({n})" for n in watch),
        "quit",
        ".endc",
        ".end",
    ]
    deck = tmp_path / "fsm.spice"
    deck.write_text("\n".join(lines) + "\n")
    proc = subprocess.run(
        [ngspice, "-b", str(deck)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"ngspice failed:\n{proc.stdout}\n{proc.stderr}"
    assert out_dat.is_file()

    # Parse wrdata (skip header line).
    data = np.loadtxt(out_dat, skiprows=1)
    t = data[:, 0]
    waves = {name: data[:, idx + 1] for idx, name in enumerate(watch)}
    half = 0.5 * vdd

    # 1. Standby check before Cycle 1 (at t = 150 ps, RESETN=1, idle CLK).
    idx_sb = int(np.searchsorted(t, 150e-12))
    assert waves["prech_seln"][idx_sb] > 0.95 * vdd
    assert waves["eval"][idx_sb] < 0.05 * vdd
    assert waves["sample"][idx_sb] < 0.05 * vdd
    assert waves["prechn"][idx_sb] < 0.05 * vdd
    assert waves["pdone"][idx_sb] < 0.05 * vdd
    assert waves["pdonen"][idx_sb] > 0.95 * vdd

    # 2. Global zero-overlap invariant: PRECH_SELN=0 and EVAL=1 NEVER overlap.
    overlap = (waves["prech_seln"] < 0.5 * vdd) & (waves["eval"] > 0.5 * vdd)
    assert not np.any(overlap), "PRECH_SELN=0 and EVAL=1 overlapped!"

    # 3. Extract 50% crossing events across the 2 cycles (after t=150 ps).
    mask = t >= 150e-12
    tm = t[mask]
    wm = {k: v[mask] for k, v in waves.items()}

    req_r = _crossings(tm, wm["req"], half, "rise")
    alh_r = _crossings(tm, wm["prechn"], half, "rise")
    ps_f = _crossings(tm, wm["prech_seln"], half, "fall")
    rdy_f = _crossings(tm, wm["ready"], half, "fall")
    pdly_f = _crossings(tm, wm["pdly_n"], half, "fall")
    ps_r = _crossings(tm, wm["prech_seln"], half, "rise")
    ev_r = _crossings(tm, wm["eval"], half, "rise")
    rdy_r = _crossings(tm, wm["ready"], half, "rise")
    smp_r = _crossings(tm, wm["sample"], half, "rise")
    req_f = _crossings(tm, wm["req"], half, "fall")
    smp_f = _crossings(tm, wm["sample"], half, "fall")
    ev_f = _crossings(tm, wm["eval"], half, "fall")
    alh_f = _crossings(tm, wm["prechn"], half, "fall")

    # Exact 2 pulses for every phase (proves no extra/glitch pulse anywhere).
    for name, evs in [
        ("REQ↑", req_r),
        ("AL_HOLD↑", alh_r),
        ("PRECH_SELN↓", ps_f),
        ("READY↓", rdy_f),
        ("PDLY_N↓", pdly_f),
        ("PRECH_SELN↑", ps_r),
        ("EVAL↑", ev_r),
        ("READY↑", rdy_r),
        ("SAMPLE↑", smp_r),
        ("REQ↓", req_f),
        ("SAMPLE↓", smp_f),
        ("EVAL↓", ev_f),
        ("AL_HOLD↓", alh_f),
    ]:
        assert len(evs) == 2, f"{name} expected 2 events across 2 cycles, got {len(evs)}"

    for cyc in (0, 1):
        seq = [
            req_r[cyc],
            alh_r[cyc],
            ps_f[cyc],
            rdy_f[cyc],
            pdly_f[cyc],
            ps_r[cyc],
            ev_r[cyc],
            rdy_r[cyc],
            smp_r[cyc],
            req_f[cyc],
            smp_f[cyc],
            ev_f[cyc],
            alh_f[cyc],
        ]
        assert seq == sorted(seq) and len(set(seq)) == len(seq), (
            f"Cycle {cyc} phase order violated: {seq}"
        )
        # Positive break-before-make dead-time (> 10 ps even at TT).
        assert (ev_r[cyc] - ps_r[cyc]) > 10e-12
        # Zero end-of-cycle PRECH_SELN glitch: stays > 0.90*VDD from PRECH_SELN↑
        # through full drain (past AL_HOLD↓) until next cycle's REQ↑ (or end of sim).
        t_hi = req_r[cyc + 1] if cyc == 0 else tm[-1]
        drain_mask = (tm >= ps_r[cyc] + 25e-12) & (tm <= t_hi)
        assert float(wm["prech_seln"][drain_mask].min()) > 0.90 * vdd

    # 4. Return to standby at end of Cycle 2.
    assert waves["prech_seln"][-1] > 0.95 * vdd
    assert waves["eval"][-1] < 0.05 * vdd
    assert waves["sample"][-1] < 0.05 * vdd
    assert waves["prechn"][-1] < 0.05 * vdd
    assert waves["pdone"][-1] < 0.05 * vdd
    assert waves["pdonen"][-1] > 0.95 * vdd


# ── Synchronous Chip Enable (CE) Tests ───────────────────────────────────────
def test_chip_enable_validation_and_backwards_compat():
    default_spec = RomControlSpec(edge=True, rows=2, mux=4)
    assert not default_spec.chip_enable
    assert "CE" not in default_spec.pins
    assert "_ce" not in default_spec.cell_name

    with pytest.raises(TypeError, match="chip_enable must be a bool"):
        RomControlSpec(chip_enable=1)  # type: ignore[arg-type]

    ce_spec = RomControlSpec(edge=True, rows=2, mux=4, chip_enable=True)
    assert "_ce_" in ce_spec.cell_name
    assert "CE" in ce_spec.input_pins
    assert "CE" in ce_spec.top_pins
    assert "CE" in ce_spec.pins
    metal, (px, py) = ce_spec.pin_positions["CE"]
    assert metal == "M3"
    assert py == ce_spec.height - M3_EDGE - 9
    assert px == ce_spec.pin_x("CE")


def test_chip_enable_packs_across_all_mux_and_delay_combos():
    """Synchronous CE NOR-latch gates pack into LEVELS = 7 across all modes."""
    for edge in (False, True):
        for mux in (1, 2, 4, 8):
            for sp in (False, True):
                pds = (4, 10, 14, 24, 28) if sp else (4,)
                for pd in pds:
                    row_choices = (
                        ((3,) if (mux == 8 and pd > 14) else (2, 3))
                        if sp
                        else ((2, 3) if mux >= 4 else (1, 2))
                    )
                    spec = None
                    for rows in row_choices:
                        try:
                            spec = RomControlSpec(
                                edge=edge,
                                sample_feedback=(edge and mux > 1),
                                done_delay=5 if edge else 15,
                                rows=rows,
                                mux=mux,
                                selective_precharge=sp,
                                prech_delay=pd,
                                chip_enable=True,
                            )
                            break
                        except ValueError:
                            continue
                    assert spec is not None
                    assert all(
                        max(lvs.values(), default=0) < 7 for lvs in spec.row_net_levels
                    )


@pytest.mark.parametrize("selective_precharge", [False, True])
def test_chip_enable_edge_latches_on_rising_clk_and_ignores_mid_high_toggle(
    selective_precharge: bool,
):
    spec = RomControlSpec(
        edge=True,
        done_delay=3,
        rows=2,
        mux=2,
        selective_precharge=selective_precharge,
        prech_delay=4,
        chip_enable=True,
    )
    c = _Controller(spec)
    rdy_idle = 1 if selective_precharge else 0
    extra = {"AMUX<0>": 0}

    # Reset initializes CEL=0, CELB=1 deterministically.
    c.step(CLK=0, RESETN=0, CE=0, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["REQ"]) == (0, 1, 0)

    # Cycle 1 (CE=1 at CLK↑): active read executes and self-drains.
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["ARMED"]) == (1, 0, 1)
    c.step(CLK=1, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert c.value["REQ"] == 1
    # CE falling mid-high-phase does NOT abort the active read (CEL stays 1).
    c.step(CLK=1, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert c.value["CEL"] == 1 and c.value["REQ"] == 1
    if selective_precharge:
        c.step(CLK=1, RESETN=1, CE=0, READY=0, **extra)
    assert c.value["EVAL"] == 1
    c.step(CLK=1, RESETN=1, CE=0, READY=1, **extra)
    assert c.outputs() == (0, 0, 0) and c.value["REQ"] == 0

    # Rearm on CLK↓ with CE=0.
    c.step(CLK=0, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["ARMED"]) == (0, 1, 1)

    # Cycle 2 (CE=0 at CLK↑): read is inhibited; ARMED stays 1!
    c.step(CLK=1, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["SET"], c.value["REQ"]) == (
        0,
        1,
        0,
        0,
    )
    assert c.outputs() == (0, 0, 0)
    if selective_precharge:
        assert c.value["PRECH_SELN"] == 1

    # CRITICAL HAZARD CHECK: CE rises 0 -> 1 while CLK=1 is still high!
    c.step(CLK=1, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["SET"], c.value["REQ"]) == (
        0,
        1,
        0,
        0,
    )
    assert c.outputs() == (0, 0, 0)

    # CLK falls 1 -> 0 while CE=1: CLKB↑ blocks SET before CELB falls -> zero glitch.
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, CELB=1, **extra)
    assert c.value["CLKB"] == 1 and c.value["SET"] == 0 and c.value["REQ"] == 0
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["SET"], c.value["REQ"]) == (
        1,
        0,
        0,
        0,
    )

    # Cycle 3 (CE=1 at CLK↑): next active read fires cleanly!
    c.step(CLK=1, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert c.value["REQ"] == 1


@pytest.mark.parametrize("ce_at_edges", [(0, 0, 0), (1, 1, 1), (1, 0, 1)])
def test_a_paced_read_ignores_the_clock_until_it_drains(ce_at_edges):
    """A clock faster than the read: CE gates which edges start one.

    Edges that come while a read is under way start nothing, whatever CE
    holds, so the read keeps its wordline and samples once; after it drains a
    CE-low edge still starts nothing and the next CE-high edge exactly one.
    """
    c = _Controller(RomControlSpec(edge=True, done_delay=3, chip_enable=True))
    reads = 0

    def step(**inputs: int) -> None:
        nonlocal reads
        before = c.value.get("REQ", 0)
        c.step(RESETN=1, **inputs)
        reads += before == 0 and c.value["REQ"] == 1

    c.step(CLK=0, RESETN=0, CE=0, READY=0)
    step(CLK=0, CE=1, READY=0)
    step(CLK=1, CE=1, READY=0)
    assert reads == 1 and c.outputs() == (1, 1, 0)
    for ce in ce_at_edges:
        # CE pulses high in each low phase, where its latch is open, then
        # takes this edge's value.
        step(CLK=0, CE=1, READY=0)
        step(CLK=0, CE=ce, READY=0)
        step(CLK=1, CE=ce, READY=0)
        assert (c.value["REQ"], c.value["ARMED"], c.value["SET"]) == (1, 0, 0)
        assert c.outputs() == (1, 1, 0)  # still the first read: wordline on
    step(CLK=1, CE=0, READY=1)
    assert c.outputs() == (0, 0, 0) and c.value["REQ"] == 0  # sampled, drained
    step(CLK=0, CE=0, READY=0)
    step(CLK=1, CE=0, READY=0)
    assert c.value["REQ"] == 0 and c.value["ARMED"] == 1 and reads == 1
    step(CLK=0, CE=1, READY=0)
    step(CLK=1, CE=1, READY=0)
    assert reads == 2 and c.outputs() == (1, 1, 0)


@pytest.mark.parametrize("selective_precharge", [False, True])
def test_chip_enable_level_latches_on_falling_clk_and_ignores_mid_low_toggle(
    selective_precharge: bool,
):
    spec = RomControlSpec(
        edge=False,
        rows=2,
        mux=2,
        selective_precharge=selective_precharge,
        prech_delay=4,
        chip_enable=True,
    )
    c = _Controller(spec)
    rdy_idle = 1 if selective_precharge else 0
    extra = {"AMUX<0>": 0}

    c.step(CLK=1, RESETN=0, CE=0, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["REQ"]) == (0, 1, 0)

    # Cycle 1 (CE=1 at CLK↓): active read runs; toggling CE during CLK=0 cannot abort it.
    c.step(CLK=1, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["REQ"]) == (1, 0, 0)
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert c.value["REQ"] == 1
    c.step(CLK=0, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert c.value["CEL"] == 1 and c.value["CELB"] == 0 and c.value["REQ"] == 1
    if selective_precharge:
        c.step(CLK=0, RESETN=1, CE=0, READY=0, **extra)
    c.step(CLK=0, RESETN=1, CE=0, READY=1, **extra)
    assert c.outputs() == (1, 1, 1)

    # CLK↑ drains Cycle 1 with CE=0 already set up for Cycle 2.
    c.step(CLK=1, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert c.outputs() == (0, 0, 0) and c.value["REQ"] == 0
    assert (c.value["CEL"], c.value["CELB"]) == (0, 1)

    # Cycle 2 (CE=0 at CLK↓): read is inhibited; toggling CE 0 -> 1 during CLK=0 cannot fire REQ!
    c.step(CLK=0, RESETN=1, CE=0, READY=rdy_idle, **extra)
    assert c.value["REQ"] == 0 and c.outputs() == (0, 0, 0)
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["REQ"]) == (0, 1, 0)
    assert c.outputs() == (0, 0, 0)
    if selective_precharge:
        assert c.value["PRECH_SELN"] == 1

    # CLK↑ with CE=1 blocks REQ directly via CLK before CELB falls -> zero glitch.
    c.step(CLK=1, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert (c.value["CEL"], c.value["CELB"], c.value["REQ"]) == (1, 0, 0)

    # Cycle 3 (CE=1 at CLK↓): next active read fires cleanly!
    c.step(CLK=0, RESETN=1, CE=1, READY=rdy_idle, **extra)
    assert c.value["REQ"] == 1


@pytest.mark.parametrize("corner_name", ["typical", "fast", "slow"])
@pytest.mark.parametrize("selective_precharge", [False, True])
@pytest.mark.parametrize("edge", [True, False])
def test_chip_enable_bsimcmg_three_cycles_and_mid_phase_immunity(
    corner_name: str,
    selective_precharge: bool,
    edge: bool,
    tmp_path: Path,
    external_tool,
):
    """BSIM-CMG 107 ngspice verification of CE: 1 -> 0 -> 1 with mid-phase toggles.

    Verifies across TT, FF, and SS for both edge=True/False and global/selective:
    - Cycle 1 (CE=1): active read completes; CE falling mid-active-phase does not abort it.
    - Cycle 2 (CE=0): read is completely inhibited; CE rising 0 -> 1 mid-phase
      (while CLK=1 in edge=True, or while CLK=0 in edge=False) and subsequent
      clock recovery edge produce ZERO glitch (< 0.08 VDD) on SET, REQ, EVAL, SAMPLE.
    - Cycle 3 (CE=1): back-to-back active read fires cleanly on the next clock edge.
    """
    ngspice = shutil.which("ngspice")
    external_tool(ngspice is not None, "ngspice is not installed")
    osdi = _find_osdi_or_none()
    external_tool(osdi is not None, "BSIMCMG107.osdi not found")
    corner = CORNERS[corner_name]
    try:
        card_path = corner.model_card()
    except FileNotFoundError:
        card_path = None
    external_tool(card_path is not None, f"ASAP7 model card {corner.card} not found")
    assert ngspice is not None and osdi is not None and card_path is not None

    spec = RomControlSpec(
        edge=edge,
        done_delay=5 if edge else 15,
        rows=2,
        mux=2,
        selective_precharge=selective_precharge,
        prech_delay=4,
        chip_enable=True,
    )
    vdd = corner.vdd
    card_txt = card_path.read_text()
    models_path = tmp_path / f"{corner_name}_models.spice"
    models_path.write_text(
        translate_asap7_model(card_txt, "nmos_rvt")
        + "\n"
        + translate_asap7_model(card_txt, "pmos_rvt")
    )

    def _snode(net: str) -> str:
        if net == "VSS":
            return "0"
        return net.replace("<", "_").replace(">", "").lower()

    lines = [
        f"* CE 3-cycle BSIM-CMG 107 test ({corner_name}, edge={edge}, sp={selective_precharge})",
        f'.include "{models_path}"',
        f".temp {corner.temperature_c}",
        ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt=1e10 itl4=100 bypass=0",
        f"VVDD vdd 0 {vdd}",
        "VAMUX0 amux_0 0 0",
        f"VRESETN resetn 0 PWL(0 0 100p 0 110p {vdd})",
    ]
    if edge:
        # CLK rises at 200 ps (CE=1), 1400 ps (CE=0), 2600 ps (CE=1).
        # CE falls 1->0 at 350 ps (while CLK=1 in Cyc 1), stays 0 across 1400 ps CLK↑,
        # then rises 0->1 at 1650 ps WHILE CLK=1 IS STILL HIGH (before CLK↓ at 2000 ps)!
        lines += [
            (
                f"VCLK clk 0 PWL(0 0 200p 0 210p {vdd} 800p {vdd} 810p 0 "
                f"1400p 0 1410p {vdd} 2000p {vdd} 2010p 0 "
                f"2600p 0 2610p {vdd} 3200p {vdd} 3210p 0)"
            ),
            f"VCE ce 0 PWL(0 {vdd} 350p {vdd} 360p 0 1650p 0 1660p {vdd})",
        ]
        inhibit_lo, inhibit_hi = 1300e-12, 2550e-12
        stop_ps = 3600
    else:
        # CLK falls at 200 ps (CE=1), 1400 ps (CE=0), 2600 ps (CE=1).
        # CE falls 1->0 at 350 ps (while CLK=0 in Cyc 1), stays 0 across 1400 ps CLK↓,
        # then rises 0->1 at 1650 ps WHILE CLK=0 IS STILL LOW (before CLK↑ at 2100 ps)!
        lines += [
            (
                f"VCLK clk 0 PWL(0 {vdd} 200p {vdd} 210p 0 900p 0 910p {vdd} "
                f"1400p {vdd} 1410p 0 2100p 0 2110p {vdd} "
                f"2600p {vdd} 2610p 0 3300p 0 3310p {vdd})"
            ),
            f"VCE ce 0 PWL(0 {vdd} 350p {vdd} 360p 0 1650p 0 1660p {vdd})",
        ]
        inhibit_lo, inhibit_hi = 1300e-12, 2550e-12
        stop_ps = 3700

    for dev, drain, gate, source, flavor, fins in spec.devices:
        model = spec.bands[flavor].spec
        bulk = "0" if flavor == "n" else "vdd"
        lines.append(
            f"N{dev} {_snode(drain)} {_snode(gate)} {_snode(source)} {bulk} "
            f"{model.model} L={model.gate_length}n NFIN={fins} NF=1"
        )

    prech_gate = "prech_seln" if selective_precharge else "prechn"
    init_bl = "0" if selective_precharge else f"{vdd}"
    lines += [
        "C_BLREP bl_rep 0 8f",
        f"NP_REP bl_rep {prech_gate} vdd vdd pmos_rvt L=20n NFIN=6 NF=1",
        "NN_REP bl_rep eval 0 0 nmos_rvt L=20n NFIN=2 NF=1",
        "NP_RDY ready bl_rep vdd vdd pmos_rvt L=20n NFIN=4 NF=1",
        "NN_RDY ready bl_rep 0 0 nmos_rvt L=20n NFIN=4 NF=1",
        "CL_PRECHN prechn 0 5f",
        *(["CL_PRECH_SELN prech_seln 0 8f"] if selective_precharge else []),
        "CL_EVAL eval 0 6f",
        "CL_SAMPLE sample 0 6f",
        f".nodeset v(bl_rep)={init_bl}"
        + (f" v(pdone)=0 v(pdonen)={vdd}" if selective_precharge else ""),
    ]

    watch = ["req", "eval", "sample", "cel", "celb"]
    if edge:
        watch.append("set")
    if selective_precharge:
        watch.append("prech_seln")
    out_dat = tmp_path / "ce_waves.dat"
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=9",
        "save " + " ".join(f"v({n})" for n in watch),
        f"tran 1p {stop_ps}p 0 1p",
        f"wrdata {out_dat} " + " ".join(f"v({n})" for n in watch),
        "quit",
        ".endc",
        ".end",
    ]
    deck = tmp_path / "ce_fsm.spice"
    deck.write_text("\n".join(lines) + "\n")
    proc = subprocess.run(
        [ngspice, "-b", str(deck)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"ngspice failed:\n{proc.stdout}\n{proc.stderr}"
    data = np.loadtxt(out_dat, skiprows=1)
    t = data[:, 0]
    waves = {name: data[:, idx + 1] for idx, name in enumerate(watch)}
    half = 0.5 * vdd

    mask = t >= 150e-12
    tm = t[mask]
    wm = {k: v[mask] for k, v in waves.items()}

    # Exactly 2 active reads (Cycle 1 around 200 ps and Cycle 3 around 2600 ps);
    # Cycle 2 around 1400 ps is completely inhibited!
    req_r = _crossings(tm, wm["req"], half, "rise")
    ev_r = _crossings(tm, wm["eval"], half, "rise")
    smp_r = _crossings(tm, wm["sample"], half, "rise")
    assert len(req_r) == 2, f"expected 2 REQ pulses, got {req_r}"
    assert len(ev_r) == 2, f"expected 2 EVAL pulses, got {ev_r}"
    assert len(smp_r) == 2, f"expected 2 SAMPLE pulses, got {smp_r}"
    assert 200e-12 < req_r[0] < 450e-12
    assert 2600e-12 < req_r[1] < 2850e-12

    # Across the entire inhibited Cycle 2 window (including mid-phase CE↑ at 1650 ps
    # and CLK recovery edge at 2000/2100 ps), zero glitch (< 0.08 VDD) on REQ/EVAL/SAMPLE/SET!
    inh = (t >= inhibit_lo) & (t <= inhibit_hi)
    assert float(waves["req"][inh].max()) < 0.08 * vdd
    assert float(waves["eval"][inh].max()) < 0.08 * vdd
    assert float(waves["sample"][inh].max()) < 0.08 * vdd
    if edge:
        assert float(waves["set"][inh].max()) < 0.08 * vdd
    if selective_precharge:
        assert float(waves["prech_seln"][inh].min()) > 0.92 * vdd


# ── Stacked delay chains (sequential controllers) ─────────────────────────────


def _sequential(**stacked: bool) -> RomControlSpec:
    return RomControlSpec(
        edge=True,
        n_fins=4,
        p_fins=4,
        band_height=(270, 270),
        rows=2,
        chip_enable=True,
        sequential=True,
        shift_delay=6,
        **stacked,
    )


STACKED = _sequential(stacked_done=True, stacked_shift=True)


def test_stacked_timers_narrow_the_sequential_controller():
    plain = _sequential()
    assert {g.out: g.delay for g in STACKED.gates if g.kind == "dly"} == {
        "DONE": 15,
        "P2DONE": 6,
    }
    assert "_sdds_" in STACKED.cell_name and "_sd" not in plain.cell_name
    assert STACKED.columns < plain.columns
    with pytest.raises(ValueError, match="P2DONE timer needs a sequential"):
        RomControlSpec(edge=True, stacked_shift=True)
    with pytest.raises(ValueError, match="DONE timer needs an edge"):
        RomControlSpec(edge=False, stacked_done=True)


@pytest.mark.parametrize(("out", "src", "inverting"), [("DONE", "SN", True), ("P2DONE", "S2", False)])
def test_stacked_chain_switches_like_its_inverters(out, src, inverting):
    devices = [
        {"terminals": (d, s), "gate": g, "pmos": flavor == "p"}
        for name, d, g, s, flavor, _ in STACKED.devices
        if name.startswith((f"MP_{out}_", f"MN_{out}_"))
    ]
    for a in (0, 1):
        value = _settle(devices, _Controller.NET, {"VDD": 1, "VSS": 0, src: a}, {})
        assert value[out] == (1 - a if inverting else a)


def test_stacked_controller_matches_its_unit_fin_reference(tmp_path: Path, require_klayout):
    library = _library()
    build_rom_control_row(STACKED, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(STACKED.lvs_reference())
    result = run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=STACKED.cell_name, tie_bodies=True
    )
    assert result.matched


# ── A stacked DONE timer in an address-decoded controller ────────────────────


def _addressed(**options) -> RomControlSpec:
    # The address latches' rows: 4-fin devices in 243 nm bands.
    return RomControlSpec(
        edge=True, n_fins=4, p_fins=4, band_height=(243, 243), mux=2,
        sample_feedback=True, **options,
    )  # fmt: skip


ADDRESSED_STACKED = _addressed(stacked_done=True)


def test_an_address_decoded_controller_stacks_its_done_timer_in_its_own_rows():
    plain = _addressed()
    done = next(g for g in ADDRESSED_STACKED.gates if g.out == "DONE")
    assert done.kind == "dly" and done.ins == ("SAMPLE_ACKB",) and done.delay == 15
    # Drawn in the 243 nm rows, not the sequential controller's 270 nm ones.
    assert done.frame == delay_cell.ADDRESSED_FRAME == ADDRESSED_STACKED.delay_frame(0)
    assert done.chain.columns < 2 * done.delay
    assert ADDRESSED_STACKED.columns < plain.columns
    assert "_sdd_" in ADDRESSED_STACKED.cell_name and "_sd" not in plain.cell_name
    # The plain timer is the inverters it always was.
    assert [g.out for g in plain.gates if g.out.startswith(("DL", "DONE"))] == [
        *(f"DL{i}" for i in range(14)), "DONE",
    ]


def test_an_address_decoded_stacked_done_switches_like_its_inverters():
    devices = [
        {"terminals": (d, s), "gate": g, "pmos": flavor == "p"}
        for name, d, g, s, flavor, _ in ADDRESSED_STACKED.devices
        if name.startswith(("MP_DONE_", "MN_DONE_"))
    ]
    for a in (0, 1):
        value = _settle(devices, _Controller.NET, {"VDD": 1, "VSS": 0, "SAMPLE_ACKB": a}, {})
        assert value["DONE"] == 1 - a


@pytest.mark.parametrize("rows", [1, 2])
def test_an_address_decoded_stacked_controller_matches_its_unit_fin_reference(
    tmp_path: Path, require_klayout, rows
):
    spec = replace(ADDRESSED_STACKED, rows=rows)
    library = _library()
    build_rom_control_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(spec.lvs_reference())
    result = run_lvs(gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True)
    assert result.matched


# ── The coarse carry waits on the ring's far end ──────────────────────────────


def _carry_inputs(mux: int, carry: bool) -> dict[str, int]:
    """Inputs that make the next shift a coarse carry, or not."""
    inputs = {"FINE<7>": int(carry), "FINE_M<0>": int(carry)}
    if mux > 1:
        inputs |= {f"YSEL_Q<{w}>": int(w == mux - 1) for w in range(mux)}
        inputs["YSEL_M<0>"] = 1
    return inputs


@pytest.mark.parametrize("mux", [1, 4])
def test_a_carry_waits_for_the_far_end_of_each_coarse_clock(mux):
    """``CRB1`` / ``CRB2`` stand for the ring's far end: each phase of a carry
    holds until the far end has switched (`rom_control._seq_shift_gates`)."""
    spec = replace(_sequential(), mux=mux, rows=3 if mux > 1 else 2)
    c = _Controller(spec)
    fixed = _carry_inputs(mux, carry=True)
    c.step(PTR_RST=1, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI1"], v["PHI2"], v["SARM"]) == (0, 0, 0)
    # The read samples: PHI1 and CPHI1 rise.
    v = c.step(PTR_RST=0, SAMPLE=1, EVAL=1, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI1"], v["CPHI1"], v["PHI2"], v["CPHI2"]) == (1, 1, 0, 0)
    # The read ends, but the far end has not opened: PHI1 holds.
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI1"], v["CPHI1"], v["PHI2"]) == (1, 1, 0)
    # It opens: PHI1 falls and PHI2 rises, but CPHI2 waits for CPHI1's far end
    # to shut, and the shift timer waits for CPHI2.
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=0, CRB2=1, **fixed)
    assert (v["PHI1"], v["CPHI1"], v["PHI2"], v["CPHI2"], v["P2DONE"]) == (0, 0, 1, 0, 0)
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI2"], v["CPHI2"], v["P2DONE"]) == (1, 1, 0)
    # CPHI2's far end opens: the timer runs out and the shift ends.
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=0, **fixed)
    assert (v["PHI1"], v["PHI2"], v["CPHI2"], v["SARM"]) == (0, 0, 0, 0)


@pytest.mark.parametrize("mux", [1, 4])
def test_a_shift_without_a_carry_ignores_the_returns(mux):
    spec = replace(_sequential(), mux=mux, rows=3 if mux > 1 else 2)
    c = _Controller(spec)
    fixed = _carry_inputs(mux, carry=False)
    c.step(PTR_RST=1, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    v = c.step(PTR_RST=0, SAMPLE=1, EVAL=1, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI1"], v["CPHI1"]) == (1, 0)
    # Held at P2DONE, PHI2 shows it ran with both returns still high.
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, P2DONE=0, **fixed)
    assert (v["PHI1"], v["PHI2"], v["CPHI2"], v["S2"]) == (0, 1, 0, 1)
    v = c.step(PTR_RST=0, SAMPLE=0, EVAL=0, CRB1=1, CRB2=1, **fixed)
    assert (v["PHI2"], v["SARM"]) == (0, 0)
