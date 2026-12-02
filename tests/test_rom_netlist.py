"""The NOR ROM macro's CDL: its interface, its sizing, and LVS against it.

The LVS runs on the CDL itself: `run_lvs` expands each ``nfin`` instance to
unit fins, and the extractor merges fin diffusion as the CDL assumes.  A
match must also pair every pin with the net of its own name -- KLayout's
compare is topological and would otherwise accept two outputs swapped.
LVS skips when KLayout is missing; ``ASAP7_REQUIRE_TOOLS=1`` makes that a
failure.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import gdspy
import pytest

from chipforge_asap7.devices import RomDecoderSpec, build_rom
from chipforge_asap7.devices.rom_bitcell import RomArraySpec
from chipforge_asap7.devices.rom_netlist import (
    rom_macro_cdl,
    rom_macro_devices,
    rom_macro_ports,
)
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_report import summarize_lvsdb
from chipforge_asap7.verification.rom_macro_lvs import (
    label_floating_drains,
    rom_macro_reference,
)

SELF_TIMED = {"sense": True, "enable": True, "latch": True, "sample": True}
CONFIGS: dict[str, dict[str, Any]] = {
    "16x8": {"words": 16, "bits": 8},
    "16x8_no_lane": {"words": 16, "bits": 8, "lane": False},
    "16x8_sensed": {"words": 16, "bits": 8, "sense": True, "enable": True},
    "64x32_sampled": {"words": 64, "bits": 32, **SELF_TIMED},
    "16x6_self_timed": {"words": 16, "bits": 6, **SELF_TIMED, "control": True},
    "16x6_registered": {
        "words": 16,
        "bits": 6,
        **SELF_TIMED,
        "control": True,
        "register": True,
    },
    "64x32_registered": {
        "words": 64,
        "bits": 32,
        **SELF_TIMED,
        "control": True,
        "register": True,
    },
    "64x16_mux2": {"words": 64, "bits": 16, "flow_through": True, "mux": 2},
    "64x16_mux4": {"words": 64, "bits": 16, "flow_through": True, "mux": 4},
    "64x16_mux2_sp": {
        "words": 64,
        "bits": 16,
        "flow_through": True,
        "mux": 2,
        "selective_precharge": True,
    },
    "64x16_mux2_banks2_sp": {
        "words": 64,
        "bits": 16,
        "flow_through": True,
        "mux": 2,
        "banks": 2,
        "selective_precharge": True,
    },
    "64x16_mux4_sp": {
        "words": 64,
        "bits": 16,
        "flow_through": True,
        "mux": 4,
        "selective_precharge": True,
    },
    "64x16_mux4_keeper_sp": {
        "words": 64,
        "bits": 16,
        "flow_through": False,
        "keeper": True,
        "mux": 4,
        "selective_precharge": True,
    },
    "128x16_mux8_banks2_sp": {
        "words": 128,
        "bits": 16,
        "flow_through": True,
        "mux": 8,
        "banks": 2,
        "selective_precharge": True,
    },
    "16x6_ce_ft": {
        "words": 16,
        "bits": 6,
        "flow_through": True,
        "chip_enable": True,
    },
    "16x6_ce_reg": {
        "words": 16,
        "bits": 6,
        **SELF_TIMED,
        "control": True,
        "register": True,
        "chip_enable": True,
    },
    "64x16_mux2_banks2_sp_ce_mesh": {
        "words": 64,
        "bits": 16,
        "flow_through": True,
        "mux": 2,
        "banks": 2,
        "selective_precharge": True,
        "chip_enable": True,
        "m5_mesh": True,
    },
    "64x16_mux4_keeper_sp_ce_mesh": {
        "words": 64,
        "bits": 16,
        "flow_through": False,
        "keeper": True,
        "mux": 4,
        "selective_precharge": True,
        "chip_enable": True,
        "m5_mesh": True,
    },
    "64x16_mux2_b2_ft_plvt_sk": {
        "words": 64,
        "bits": 16,
        "flow_through": True,
        "mux": 2,
        "banks": 2,
        "periph_vt": "lvt",
        "skew_sense": True,
    },
    "64x16_mux2_b2_reg_sp_pslvt_sk": {
        "words": 64,
        "bits": 16,
        "flow_through": False,
        "register": True,
        "keeper": True,
        "mux": 2,
        "banks": 2,
        "selective_precharge": True,
        "periph_vt": "slvt",
        "skew_sense": True,
    },
    "128x16_mux8_b2_ft_plvt_sk": {
        "words": 128,
        "bits": 16,
        "flow_through": True,
        "mux": 8,
        "banks": 2,
        "periph_vt": "lvt",
        "skew_sense": True,
    },
    "128x16_mux8_b2_ft_sp_pslvt_sk": {
        "words": 128,
        "bits": 16,
        "flow_through": True,
        "mux": 8,
        "banks": 2,
        "selective_precharge": True,
        "periph_vt": "slvt",
        "skew_sense": True,
    },
    "128x16_mux8_b2_reg_pslvt_sk": {
        "words": 128,
        "bits": 16,
        "flow_through": False,
        "register": True,
        "keeper": True,
        "mux": 8,
        "banks": 2,
        "periph_vt": "slvt",
        "skew_sense": True,
    },
}


def _spec(words: int, bits: int, **flags: Any) -> RomDecoderSpec:
    return RomDecoderSpec(array=RomArraySpec(words, bits), **flags)


def _sites(spec: RomDecoderSpec) -> set[tuple[int, int]]:
    rng = random.Random(spec.array.words * spec.array.bits)
    words, bits = spec.array.words, spec.array.bits
    return {(w, b) for w in range(words) for b in range(bits) if rng.random() < 0.5}


def _build(spec: RomDecoderSpec, sites: set, tmp_path: Path) -> tuple[Path, str]:
    """The macro's GDS with its unprogrammed drains labelled for the compare."""
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    top = build_rom(spec, sites, lib=library)
    label_floating_drains(spec, sites, top)
    gds = tmp_path / "rom.gds"
    library.write_gds(str(gds))
    return gds, top.name


def _lvs(gds: Path, cdl: str, tmp_path: Path, name: str):
    schematic = tmp_path / "rom.cdl"
    schematic.write_text(cdl)
    return run_lvs(
        gds,
        schematic,
        tmp_path / "lvs",
        cell_name=name,
        asap7_standard_cell=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        flat=True,
    )


def _renamed(result) -> list:
    return [
        pair
        for circuit in summarize_lvsdb(result.report)["circuits"]
        for pair in circuit.get("renamed_pins", [])
    ]


def test_the_ports_are_the_interface():
    registered = _spec(16, 6, **SELF_TIMED, control=True, register=True)
    assert rom_macro_ports(registered) == (
        *(f"A<{i}>" for i in range(4)),
        "CLK",
        "RESETN",
        *(f"Q<{b}>" for b in range(6)),
        "VDD",
        "VSS",
    )
    sampled = _spec(16, 6, **SELF_TIMED)
    assert rom_macro_ports(sampled)[4:7] == ("PRECHN", "EVAL", "SAMPLE")
    assert rom_macro_ports(_spec(16, 6, sense=True))[4:6] == ("PRECHN", "D<0>")
    assert rom_macro_ports(_spec(16, 6))[4] == "BLL<0>"
    assert rom_macro_ports(_spec(16, 6, lane=False))[4] == "BL<0>"


@pytest.mark.parametrize("config", CONFIGS.values(), ids=CONFIGS.keys())
def test_the_cdl_sizes_the_unit_fin_reference(config):
    """Expanded by ``nfin``, the CDL is the LVS reference's devices."""
    spec = _spec(**config)
    sites = _sites(spec)
    cdl = rom_macro_cdl(spec, sites, name="rom")
    lines = cdl.splitlines()
    assert lines[1] == f".subckt rom {' '.join(rom_macro_ports(spec))}"
    assert lines[-1] == ".ends rom"
    instances = [line for line in lines if line.startswith("M")]
    devices = rom_macro_devices(spec, sites)
    assert len(instances) == len(devices) == len({d.name for d in devices})
    assert all(line.endswith(" l=20n nf=1 m=1") for line in instances)
    fins = sum(int(line.split("nfin=")[1].split()[0]) for line in instances)
    assert fins == rom_macro_reference(spec, sites).fins


@pytest.mark.parametrize("config", CONFIGS.values(), ids=CONFIGS.keys())
def test_macro_matches_its_cdl(config, tmp_path: Path, require_klayout):
    spec = _spec(**config)
    sites = _sites(spec)
    gds, name = _build(spec, sites, tmp_path)
    result = _lvs(gds, rom_macro_cdl(spec, sites, name=name), tmp_path, name)
    assert result.matched
    assert _renamed(result) == []
    fins = sum(d.fins for d in rom_macro_devices(spec, sites))
    assert result.extracted_netlist.read_text().count("M$") == fins


def test_two_outputs_swapped_fail_by_name(tmp_path: Path, require_klayout):
    """``Q<0>`` and ``Q<1>`` swapped inside the CDL still match topologically;
    only the pin pairing tells."""
    spec = _spec(**CONFIGS["16x6_registered"])
    sites = _sites(spec)
    gds, name = _build(spec, sites, tmp_path)
    swap = {"Q<0>": "Q<1>", "Q<1>": "Q<0>"}
    lines = [
        " ".join(swap.get(t, t) for t in line.split()) if line.startswith("M") else line
        for line in rom_macro_cdl(spec, sites, name=name).splitlines()
    ]
    result = _lvs(gds, "\n".join(lines) + "\n", tmp_path, name)
    assert sorted(_renamed(result)) == [["Q<0>", "Q<1>"], ["Q<1>", "Q<0>"]]


def test_a_bit_the_cdl_does_not_program_fails(tmp_path: Path, require_klayout):
    spec = _spec(**CONFIGS["16x6_registered"])
    sites = _sites(spec)
    gds, name = _build(spec, sites, tmp_path)
    cdl = rom_macro_cdl(spec, sites - {min(sites)}, name=name)
    assert not _lvs(gds, cdl, tmp_path, name).matched


def test_selective_precharge_preserves_external_ports_and_scopes_internal_nets():
    base = _spec(128, 16, flow_through=True, mux=8, banks=2)
    sp = _spec(
        128,
        16,
        flow_through=True,
        mux=8,
        banks=2,
        selective_precharge=True,
    )
    assert rom_macro_ports(sp) == rom_macro_ports(base)
    devices = rom_macro_devices(sp)
    ctrl_nets = {
        n for d in devices if d.name.startswith("MC_") for n in (d.drain, d.gate, d.source)
    }
    latch_nets = {
        n for d in devices if d.name.startswith("MLA_") for n in (d.drain, d.gate, d.source)
    }
    bot_lane_nets = {
        n for d in devices if d.name.startswith("MS_") for n in (d.drain, d.gate, d.source)
    }
    top_lane_nets = {
        n for d in devices if d.name.startswith("MST_") for n in (d.drain, d.gate, d.source)
    }
    # PRECH_SELN links controller to both sense lanes; PRECHN stays strictly
    # between controller and address latches (AL_HOLD).
    assert "PRECH_SELN" in ctrl_nets
    assert "PRECH_SELN" in bot_lane_nets and "PRECH_SELN" in top_lane_nets
    assert "PRECH_SELN" not in latch_nets
    assert "PRECHN" in ctrl_nets and "PRECHN" in latch_nets
    assert "PRECHN" not in bot_lane_nets and "PRECHN" not in top_lane_nets
    # Selective-precharge lane-local and series nets are prefixed per bank.
    assert any(n.startswith("S_PRECH_SELL_R") for n in bot_lane_nets)
    assert any(n.startswith("S_PRECHNSA_R") for n in bot_lane_nets)
    assert any(n.startswith("S_PRECHNL0_R") for n in bot_lane_nets)
    assert any(n.startswith("ST_PRECHNL0_R") for n in top_lane_nets)
    split_nets = {n for d in devices for n in d.split}
    assert any(n.startswith("S_PN0_R") for n in split_nets)
    assert any(n.startswith("ST_PN0_R") for n in split_nets)


def test_chip_enable_and_m5_mesh_netlist_ports_and_device_invariance():
    base = _spec(64, 16, flow_through=True, mux=2, edge_pins=True)
    ce = _spec(64, 16, flow_through=True, mux=2, edge_pins=True, chip_enable=True)
    ce_mesh = _spec(
        64,
        16,
        flow_through=True,
        mux=2,
        edge_pins=True,
        chip_enable=True,
        m5_mesh=True,
    )
    assert "CE" not in rom_macro_ports(base)
    assert rom_macro_ports(ce) == (
        *(f"A[{i}]" for i in range(6)),
        "CLK",
        "RESETN",
        "CE",
        *(f"Q[{b}]" for b in range(16)),
        "VDD",
        "VSS",
    )
    assert rom_macro_ports(ce_mesh) == rom_macro_ports(ce)
    # m5_mesh only reinforces BEOL supply straps and adds zero transistors.
    sites = {(0, 0), (63, 15)}
    assert rom_macro_devices(ce_mesh, sites) == rom_macro_devices(ce, sites)

    ctrl_nets = {
        n
        for d in rom_macro_devices(ce, sites)
        if d.name.startswith("MC_")
        for n in (d.drain, d.gate, d.source)
    }
    assert "CE" in ctrl_nets
    assert {"C_CEB", "C_CS", "C_CR", "C_CEL", "C_CELB"} <= ctrl_nets
    split_nets = {n for d in rom_macro_devices(ce, sites) for n in d.split}
    assert {"C_CS_p1", "C_CS_p2", "C_CR_p1", "C_CEL_p1", "C_CEL_p2", "C_CELB_p1"} <= split_nets


@pytest.mark.parametrize("vt", ["lvt", "slvt"])
def test_periph_vt_and_skew_sense_cdl_device_models(vt: str):
    spec = _spec(
        128,
        16,
        flow_through=True,
        mux=8,
        banks=2,
        selective_precharge=True,
        periph_vt=vt,
        skew_sense=True,
    )
    devs = rom_macro_devices(spec, _sites(spec))
    arr_devs = [d for d in devs if d.name.startswith(("MAL_", "MAR_", "MATL_", "MATR_"))]
    assert arr_devs and all(d.model == "nmos_rvt" for d in arr_devs)

    pl_devs = [
        d
        for d in devs
        if d.name.startswith(("MC_MP_PL", "MC_MN_PL", "MC_MP_PDLY_N_", "MC_MN_PDLY_N_"))
    ]
    assert pl_devs and all(d.model.endswith("_rvt") for d in pl_devs)

    skew_n = [
        d
        for d in devs
        if d.name.startswith(("MS_MNA_", "MS_MNB_", "MST_MNA_", "MST_MNB_"))
    ]
    skew_p = [
        d
        for d in devs
        if d.name.startswith(("MS_MPA_", "MS_MPB_", "MST_MPA_", "MST_MPB_"))
    ]
    assert skew_n and all(d.model == "nmos_rvt" and d.fins == 4 for d in skew_n)
    assert skew_p and all(d.model == f"pmos_{vt}" and d.fins == 12 for d in skew_p)

    # All remaining peripheral devices (decoder, latches, controller non-PL, sense non-MNA/MNB) use periph_vt.
    rvt_allowed = {d.name for d in (*arr_devs, *pl_devs, *skew_n)}
    other = [d for d in devs if d.name not in rvt_allowed]
    assert other and all(d.model.endswith(f"_{vt}") for d in other)
