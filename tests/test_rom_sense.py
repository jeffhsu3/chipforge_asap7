"""DRC and LVS of the NOR ROM's read-leaf row.

Same contract as the other dense-row cells: the row carries no body tap, so
alone it reports the latch-up rule and nothing else, and inside ``filler row
filler tap filler`` it reports nothing.  LVS compares it with a unit-fin
reference under ``tie_bodies=True``.  Skips when KLayout or gdscheck is
missing; ``ASAP7_REQUIRE_TOOLS=1`` makes that a failure.
"""

from __future__ import annotations

from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices import RowSupportSpec, build_row_support
from chipforge_asap7.devices.rom_sense import (
    KEEPER_STACK,
    RomSenseRowSpec,
    build_rom_sense_row,
)
from chipforge_asap7.devices.rowcell import via_y
from chipforge_asap7.layout.grid import GATE_PITCH
from chipforge_asap7.verification.lvs import run_lvs

NO_TAP_IN_CELL = {"ACTIVE.LUP.1"}

SPECS = [
    RomSenseRowSpec(),
    RomSenseRowSpec(leaves=4),
    RomSenseRowSpec(leaves=2, n_fins=3, p_fins=3),
    RomSenseRowSpec(leaves=2, vt="lvt"),
    RomSenseRowSpec(sample=True),
    RomSenseRowSpec(leaves=3, sample=True),
    RomSenseRowSpec(leaves=2, sample=True, vt="lvt"),
    RomSenseRowSpec(register=True, sample=True),
    RomSenseRowSpec(leaves=3, sample=True, register=True),
    RomSenseRowSpec(leaves=3, sample=True, keeper=True),
    RomSenseRowSpec(leaves=3, sample=True, register=True, keeper=True),
    RomSenseRowSpec(leaves=2, mux=2),
    RomSenseRowSpec(leaves=2, mux=4),
    RomSenseRowSpec(leaves=2, mux=8),
    RomSenseRowSpec(leaves=2, sample=True, mux=2),
    RomSenseRowSpec(leaves=2, sample=True, mux=4),
    RomSenseRowSpec(leaves=2, sample=True, mux=8),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=2),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=4),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=8),
    RomSenseRowSpec(leaves=2, sample=True, register=True, mux=2),
    RomSenseRowSpec(leaves=2, sample=True, register=True, mux=4),
    RomSenseRowSpec(leaves=2, sample=True, register=True, mux=8),
    RomSenseRowSpec(leaves=2, sample=True, register=True, keeper=True, mux=8),
    RomSenseRowSpec(leaves=2, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, register=True, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, register=True, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, sample=True, register=True, keeper=True, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, sample=True, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, sample=True, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=1, p_fins=1, sample=True, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=2, p_fins=2, mux=2, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=2, p_fins=2, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=2, p_fins=2, mux=8, selective_precharge=True),
    RomSenseRowSpec(leaves=2, n_fins=2, p_fins=2, sample=True, keeper=True, mux=4, selective_precharge=True),
    RomSenseRowSpec(leaves=2, skew_sense=True),
    RomSenseRowSpec(leaves=2, skew_sense=True, vt="lvt"),
    RomSenseRowSpec(leaves=2, sample=True, skew_sense=True, vt="slvt"),
    RomSenseRowSpec(leaves=2, sample=True, mux=4, skew_sense=True),
    RomSenseRowSpec(leaves=2, sample=True, mux=8, skew_sense=True),
    RomSenseRowSpec(leaves=2, sample=True, mux=8, skew_sense=True, vt="lvt"),
    RomSenseRowSpec(leaves=2, sample=True, register=True, keeper=True, mux=8, skew_sense=True, vt="slvt"),
    RomSenseRowSpec(leaves=2, sample=True, mux=8, selective_precharge=True, skew_sense=True, vt="slvt"),
]


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def test_isolated_rows_only_trip_the_missing_body_tap(asap7_drc):
    library = _library()
    top = library.new_cell("rom_sense_isolated")
    cursor = 0
    for spec in SPECS:
        top.add(
            gdspy.CellReference(build_rom_sense_row(spec, lib=library), (cursor, 0))
        )
        cursor += spec.width + 1080
    assert set(asap7_drc(library, top, tag="isolated")) == NO_TAP_IN_CELL


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.cell_name)
def test_terminated_row_is_clean(spec, asap7_drc):
    library = _library()
    row = build_rom_sense_row(spec, lib=library)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=spec.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("rom_sense_terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        cell = row if item == "row" else support[item]
        top.add(gdspy.CellReference(cell, origin=(cursor, 0)))
        cursor += spec.width if item == "row" else cell.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag="terminated") == []


@pytest.mark.parametrize(
    "sample",
    [
        False,
        True,
        "register",
        "keeper",
        "mux2",
        "mux4",
        "mux8",
        "sp_mux2",
        "sp_mux4",
        "sp_mux8",
    ],
    ids=[
        "leaves",
        "sampled",
        "registered",
        "kept",
        "mux2",
        "mux4",
        "mux8",
        "sp_mux2",
        "sp_mux4",
        "sp_mux8",
    ],
)
def test_mirrored_rows_stack_cleanly(asap7_drc, sample):
    """Rows flipped about their shared rail, as the lane stacks them."""
    library = _library()
    selective = isinstance(sample, str) and sample.startswith("sp_")
    mode = sample.removeprefix("sp_") if selective else sample
    mux = 2 if mode == "mux2" else 4 if mode == "mux4" else 8 if mode == "mux8" else 1
    spec = RomSenseRowSpec(
        leaves=2 if mux > 1 else 3,
        sample=bool(sample),
        register=mode in ("register", "keeper", "mux2", "mux4", "mux8"),
        keeper=mode == "keeper" or selective,
        mux=mux,
        selective_precharge=selective,
    )
    row = build_rom_sense_row(spec, lib=library)
    top = library.new_cell("rom_sense_stacked")
    for r in range(4):
        y = r * spec.height + (spec.height if r % 2 else 0)
        top.add(gdspy.CellReference(row, origin=(0, y), x_reflection=bool(r % 2)))
    assert set(asap7_drc(library, top, tag="stacked")) == NO_TAP_IN_CELL


@pytest.mark.parametrize("spec", SPECS, ids=lambda spec: spec.cell_name)
def test_row_matches_its_unit_fin_reference(spec, tmp_path: Path, require_klayout):
    library = _library()
    build_rom_sense_row(spec, lib=library)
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


def test_swapped_bitlines_fail(tmp_path: Path, require_klayout):
    """A reference with BLL and BLR swapped on one NAND input must not match."""
    spec = RomSenseRowSpec(leaves=2)
    library = _library()
    build_rom_sense_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(
        spec.lvs_reference().replace("MPA0_f0 D<0> BLL<0>", "MPA0_f0 D<0> BLR<0>")
    )
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_too_short_a_sample_row_is_refused():
    with pytest.raises(ValueError, match="eight M2 levels"):
        RomSenseRowSpec(sample=True, band_height=(243, 243))


def test_sample_feedback_from_the_wrong_side_fails(tmp_path: Path, require_klayout):
    """A reference whose hold gate closes from D instead of Q must not match."""
    spec = RomSenseRowSpec(leaves=2, sample=True)
    library = _library()
    build_rom_sense_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(
        spec.lvs_reference().replace(
            "MNF0_f0 LX0 SAMPLEB Q<0>", "MNF0_f0 LX0 SAMPLEB D<0>"
        )
    )
    assert "MNF0_f0 LX0 SAMPLEB D<0>" in reference.read_text()
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_register_needs_the_sample_latch():
    with pytest.raises(ValueError, match="register needs sample"):
        RomSenseRowSpec(register=True)


def test_register_on_the_sample_latchs_clock_fails(tmp_path: Path, require_klayout):
    """A reference whose register latch passes on SAMPLE high, like the
    sample latch, must not match: the two would be transparent together."""
    spec = RomSenseRowSpec(leaves=2, sample=True, register=True)
    library = _library()
    build_rom_sense_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = spec.lvs_reference()
    wrong = text.replace("MRNT0_f0 LQ0 SAMPLEB RX0", "MRNT0_f0 LQ0 SAMPLEL RX0")
    assert wrong != text
    reference.write_text(wrong)
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_keeper_needs_the_sample_latch():
    with pytest.raises(ValueError, match="keeper needs sample"):
        RomSenseRowSpec(keeper=True)


def test_each_bitline_keeps_a_stack_from_vdd_enabled_by_sampleb():
    spec = RomSenseRowSpec(leaves=2, sample=True, register=True, keeper=True)
    for k in range(spec.leaves):
        keepers = [d for d in spec.leaf_devices(k) if d[0].startswith("MK")]
        assert len(keepers) == 2 * KEEPER_STACK
        assert {d[4] for d in keepers} == {"p"}
        for side in ("L", "R"):
            stack = [d for d in keepers if d[0].startswith(f"MK{side}")]
            # A chain from the line through its inner nodes to VDD: D gates
            # the device on the line, SAMPLEB the one on VDD.
            ends = [n for d in stack for n in (d[1], d[3])]
            assert ends[0] == f"BL{side}<{k}>" and ends[-1] == "VDD"
            assert all(a == b for a, b in zip(ends[1:-1:2], ends[2:-1:2], strict=True))
            assert [d[2] for d in stack] == [f"D<{k}>"] * (KEEPER_STACK - 1) + [
                "SAMPLEB"
            ]
    inner = {n for d in spec.devices for n in d[1:4] if n.startswith("K")}
    assert inner == {n for n in spec.series_nodes if n.startswith("K")}


@pytest.mark.parametrize("register", [False, True])
def test_a_keeper_widens_each_slice_and_the_lead(register):
    bare = RomSenseRowSpec(leaves=3, sample=True, register=register)
    kept = RomSenseRowSpec(leaves=3, sample=True, register=register, keeper=True)
    assert kept.pitch - bare.pitch == 2 * KEEPER_STACK - 1
    assert kept.lead - bare.lead == 1
    assert "k_x3" in kept.cell_name and "k_x3" not in bare.cell_name
    # The left keeper's supply is the column before its slice.
    for k in range(3):
        assert kept.leaf_x(k, -KEEPER_STACK) == kept.slice_x(k, -1)


def test_mux_validation():
    with pytest.raises(ValueError, match="mux must be one of"):
        RomSenseRowSpec(mux=3)
    with pytest.raises(TypeError, match="mux must be an integer"):
        RomSenseRowSpec(mux=True)
    with pytest.raises(ValueError, match="keeper needs sample"):
        RomSenseRowSpec(sample=False, keeper=True, mux=2)


@pytest.mark.parametrize("mux", [2, 4, 8])
def test_post_mux_keeper_is_1fin_2stack_on_sal_and_sar(mux: int):
    spec = RomSenseRowSpec(leaves=2, sample=True, keeper=True, mux=mux)
    for k in range(spec.leaves):
        keepers = [d for d in spec.leaf_devices(k) if d[0].startswith("MK")]
        assert len(keepers) == 2 * KEEPER_STACK
        assert {d[4] for d in keepers} == {"p"}
        assert {d[5] for d in keepers} == {1}
        for side in ("L", "R"):
            stack = [d for d in keepers if d[0].startswith(f"MK{side}")]
            ends = [n for d in stack for n in (d[1], d[3])]
            assert ends[0] == f"SA{side}{k}" and ends[-1] == "VDD"
            assert [d[2] for d in stack] == [f"D<{k}>"] * (KEEPER_STACK - 1) + [
                "SAMPLEB"
            ]


def test_mux_row_buffers_are_tapered_and_mux_fins_capped():
    m2 = RomSenseRowSpec(leaves=2, sample=True, mux=2)
    m4 = RomSenseRowSpec(leaves=2, sample=True, mux=4)
    m8 = RomSenseRowSpec(leaves=2, sample=True, mux=8)
    assert m2.prechn_buf_fins == (6, 6)
    assert m2.ysel_buf_fins == (6, 6)
    assert m2.sample_buf_fins == (6, 6)
    assert m2.latch_tg_fins == (6, 6) and m2.latch_inv_fins == (6, 6)
    assert m2.mux_n_fins == 6 and m2.mux_p_fins == 6
    assert m4.prechn_buf_fins == (4, 8)
    assert m4.ysel_buf_fins == (4, 6)
    assert m4.sample_buf_fins == (8, 8)
    assert m4.latch_tg_fins == (4, 4) and m4.latch_inv_fins == (8, 8)
    assert m4.mux_n_fins == 6 and m4.mux_p_fins == 6
    assert m8.prechn_buf_fins == (3, 12)
    assert m8.ysel_buf_fins == (3, 6)
    assert m8.sample_buf_fins == (8, 12)
    assert m8.latch_tg_fins == (4, 4) and m8.latch_inv_fins == (8, 8)
    assert m8.mux_n_fins == 6 and m8.mux_p_fins == 6


def test_skew_sense_fin_tapering_and_mixed_vt():
    with pytest.raises(TypeError, match="skew_sense must be a bool"):
        RomSenseRowSpec(skew_sense=1)  # type: ignore[arg-type]

    for mux, expected_n in ((1, 2), (2, 2), (4, 2), (8, 4)):
        base = RomSenseRowSpec(leaves=2, sample=True, mux=mux)
        sk = RomSenseRowSpec(leaves=2, sample=True, mux=mux, skew_sense=True)
        assert sk.width == base.width and sk.height == base.height
        assert "_sk_" in sk.cell_name and "_sk_" not in base.cell_name
        assert sk.sense_n_fins == expected_n
        devs = {d[0]: d for d in sk.leaf_devices(0)}
        assert devs["MNA0"][5] == expected_n and devs["MNB0"][5] == expected_n
        assert devs["MPA0"][5] == sk.p_fins and devs["MPB0"][5] == sk.p_fins

    # With vt="lvt"/"slvt", MNA/MNB stay nmos_rvt while MPA/MPB and rest use vt.
    for vt in ("lvt", "slvt"):
        sk_vt = RomSenseRowSpec(leaves=2, sample=True, mux=8, skew_sense=True, vt=vt)
        assert sk_vt.has_mixed_vt
        nl = sk_vt.netlist()
        for dev, _, _, _, flavor, _ in sk_vt.devices:
            is_sn = flavor == "n" and dev.startswith(("MNA", "MNB"))
            expected = "rvt" if is_sn else vt
            assert sk_vt.device_vt(dev, flavor) == expected
            line = next(ln for ln in nl.splitlines() if ln.startswith(f"{dev} "))
            mos = "nmos" if flavor == "n" else "pmos"
            assert f" {mos}_{expected} " in line


def test_swapped_mux_ysel_fails(tmp_path: Path, require_klayout):
    """A reference with YSEL<0> and YSEL<1> swapped on one pass FET must fail LVS."""
    spec = RomSenseRowSpec(leaves=2, sample=True, mux=2)
    library = _library()
    build_rom_sense_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = spec.lvs_reference()
    wrong = text.replace("MNML00_f0 SAL0 YSELL0", "MNML00_f0 SAL0 YSELL1")
    assert wrong != text
    reference.write_text(wrong)
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def test_selective_precharge_validation():
    with pytest.raises(ValueError, match="selective_precharge requires mux > 1"):
        RomSenseRowSpec(mux=1, selective_precharge=True)
    with pytest.raises(ValueError, match="M2 levels"):
        RomSenseRowSpec(
            sample=True, mux=4, band_height=(297, 324), selective_precharge=True
        )


@pytest.mark.parametrize(
    ("mux", "height", "stack_fins", "dev_fins"),
    [
        (2, 594, (9, 9), (6, 6)),
        (4, 756, (12, 12), (8, 8)),
        (8, 1026, (17, 17), (12, 12)),
    ],
)
def test_selective_precharge_geometry_and_columns(mux, height, stack_fins, dev_fins):
    base = RomSenseRowSpec(leaves=2, sample=True, mux=mux)
    sp = RomSenseRowSpec(leaves=2, sample=True, mux=mux, selective_precharge=True)
    assert sp.height == height
    assert sp.stack_fins == stack_fins
    assert (sp.n_fins, sp.p_fins) == dev_fins
    # Zero leaf width growth vs global precharge.
    assert sp.leaf_columns == base.leaf_columns
    # Rail-aligned via rows stay at 48 nm / height - 48 nm.
    assert via_y(sp.bands["n"]) == 48
    assert via_y(sp.bands["p"]) == sp.height - 48
    # Exact lead column layout: col 0=PRECH_SELN, cols 1..M=YSEL, col M+1=latch_align, col M+2=SAMPLE.
    assert sp.prech_seln_x == sp.prechn_x == GATE_PITCH
    for w in range(mux):
        assert sp.ysel_x(w) == (2 + w) * GATE_PITCH
    assert sp.latch_align_x == (2 + mux) * GATE_PITCH
    assert sp.sample_x == (3 + mux) * GATE_PITCH
    assert "PRECH_SELN" in sp.pins and "PRECHN" not in sp.pins
    assert "_sp_" in sp.cell_name


@pytest.mark.parametrize("mux", [2, 4, 8])
def test_selective_precharge_netlist_and_naming(mux):
    sp = RomSenseRowSpec(leaves=2, sample=True, mux=mux, selective_precharge=True)
    lead = {d[0]: d for d in sp.lead_devices}
    assert lead["MPPB"][1:4] == ("PRECH_SELL", "PRECH_SELN", "VDD")
    assert lead["MNPB"][1:4] == ("PRECH_SELL", "PRECH_SELN", "VSS")
    assert lead["MPPL"][1:4] == ("PRECHNSA", "PRECH_SELL", "VDD")
    assert lead["MNPL"][1:4] == ("PRECHNSA", "PRECH_SELL", "VSS")
    for w in range(mux):
        assert lead[f"MPNA{w}"][1:4] == (f"PRECHNL{w}", "PRECH_SELL", "VDD")
        assert lead[f"MPNB{w}"][1:4] == (f"PRECHNL{w}", f"YSELL{w}", "VDD")
        assert lead[f"MNNA{w}"][1:4] == (f"PRECHNL{w}", "PRECH_SELL", f"PN{w}")
        assert lead[f"MNNB{w}"][1:4] == (f"PN{w}", f"YSELL{w}", "VSS")
        assert f"PN{w}" in sp.series_nodes
    for k in range(sp.leaves):
        leaf = {d[0]: d for d in sp.leaf_devices(k)}
        assert leaf[f"MPL{k}"][2] == "PRECHNSA"
        assert leaf[f"MPR{k}"][2] == "PRECHNSA"
        for w in range(mux):
            assert leaf[f"MPML{w}{k}"][2] == f"PRECHNL{w}"
            assert leaf[f"MPMR{w}{k}"][2] == f"PRECHNL{w}"


def test_swapped_selective_precharge_way_fails(tmp_path: Path, require_klayout):
    """Swapping PRECHNL0 and PRECHNL1 on one mux PMOS precharger must fail LVS."""
    spec = RomSenseRowSpec(leaves=2, sample=True, mux=4, selective_precharge=True)
    library = _library()
    build_rom_sense_row(spec, lib=library)
    gds = tmp_path / "row.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    text = spec.lvs_reference()
    wrong = text.replace(
        "MPML00_f0 BLL<0_0> PRECHNL0 VDD", "MPML00_f0 BLL<0_0> PRECHNL1 VDD"
    )
    assert wrong != text
    reference.write_text(wrong)
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched
