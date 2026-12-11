"""The NOR ROM macro's edge pins and over-array M5 supply mesh (`rom_pins`).

Verifies `chip_enable` M5/M6 pin escape, `m5_mesh` periodic M3 `VSS` risers
and obstacle-aware full-height M5 `VSS`/`VDD` supply straps, multi-port LEF
generation, OpenROAD LEF ingestion, `gdscheck` DRC, and flat KLayout LVS;
and the bottom-up order that routes the pins of a lane too tall for the first.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import gdspy
import pytest
from test_rom_decoder import _extract
from test_rom_views import TECH_LEF

from chipforge_asap7.devices import RomArraySpec, RomDecoderSpec, build_rom, rom_pins
from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
from chipforge_asap7.devices.rom_netlist import (
    rom_macro_cdl,
    rom_macro_devices,
    rom_macro_ports,
)
from chipforge_asap7.devices.rom_package import sites_from_words, write_rom_package
from chipforge_asap7.devices.rom_pins import TRACK_OFFSET, TRACK_PITCH, plan_macro_pins
from chipforge_asap7.devices.rom_views import rom_macro_lef, rom_macro_views
from chipforge_asap7.layout.layers import LAYERS, PIN_LAYERS
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_report import summarize_lvsdb
from chipforge_asap7.verification.rom_macro_lvs import label_floating_drains


def _library() -> gdspy.GdsLibrary:
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def _sites(spec: RomDecoderSpec) -> set[tuple[int, int]]:
    rng = random.Random(spec.array.words * spec.array.bits + 17)
    return {
        (w, b)
        for w in range(spec.array.words)
        for b in range(spec.array.bits)
        if rng.random() < 0.5
    }


def _lef_pins(lef: str) -> dict[str, list[tuple[float, ...]]]:
    pins = {}
    for name, body in re.findall(r"PIN (\S+)\n(.*?)  END \1\n", lef, re.DOTALL):
        pins[name] = [
            tuple(float(v) for v in rect)
            for rect in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", body)
        ]
    return pins


def test_default_flags_preserve_names_ports_and_routes():
    base = RomDecoderSpec(
        RomArraySpec(64, 16),
        mux=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=True,
    )
    explicit_off = RomDecoderSpec(
        RomArraySpec(64, 16),
        mux=2,
        flow_through=True,
        selective_precharge=True,
        edge_pins=True,
        chip_enable=False,
        m5_mesh=False,
    )
    assert base == explicit_off
    assert "_ce" not in base.cell_name
    assert "_mesh" not in base.cell_name
    assert "CE" not in rom_macro_ports(base)
    assert base.m5_mesh_tiles == ()
    assert base.vss_mesh_columns == ()


def test_chip_enable_edge_pin_routes_to_m5_bottom_edge():
    spec = RomDecoderSpec(
        RomArraySpec(64, 16),
        mux=2,
        flow_through=True,
        chip_enable=True,
        edge_pins=True,
    )
    assert "_ce_pins" in spec.cell_name
    assert "CE" in spec.interface_points
    assert "CE" in rom_macro_ports(spec)

    # plan_macro_pins works cleanly on the unpinned macro cell without mutating it.
    plain_spec = replace(spec, edge_pins=False)
    assert not plain_spec.edge_pins
    lib_plain = _library()
    plain_cell = build_rom(plain_spec, lib=lib_plain)
    routes = plan_macro_pins(spec, plain_cell)
    ce_routes = [r for r in routes if r.port == "CE"]
    assert len(ce_routes) == 1
    assert (ce_routes[0].x - TRACK_OFFSET) % TRACK_PITCH == 0

    lib = _library()
    top = build_rom(spec, _sites(spec), lib=lib)
    bottom = float(top.get_bounding_box()[0][1])
    m5_labels = {
        label.text: tuple(label.position)
        for label in top.get_labels(depth=0)
        if (label.layer, label.texttype) == PIN_LAYERS["M5"]
    }
    assert "CE" in m5_labels
    cx, cy = m5_labels["CE"]
    assert cx == ce_routes[0].x
    spec_m5 = (LAYERS["M5"]["layer"], LAYERS["M5"]["datatype"])
    under = [
        p
        for p in top.get_polygons(by_spec=spec_m5)
        if p[:, 0].min() <= cx <= p[:, 0].max() and p[:, 1].min() <= cy <= p[:, 1].max()
    ]
    assert len(under) == 1
    assert float(under[0][:, 1].min()) == bottom


@pytest.mark.parametrize("banks", [1, 2])
def test_m5_mesh_geometry_multiport_lef_and_connectivity(
    banks: int, tmp_path: Path, monkeypatch
):
    import chipforge_asap7.devices.rom_pins as rom_pins_mod

    spec = RomDecoderSpec(
        RomArraySpec(64, 16),
        mux=2,
        banks=banks,
        flow_through=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    assert spec.edge_pins and spec.control
    assert "_ce_pins_mesh" in spec.cell_name
    assert len(spec.m5_mesh_tiles) >= 2
    assert len(spec.vss_mesh_columns) == 2 * len(spec.m5_mesh_tiles)
    for x_s, spans in spec.vss_mesh_columns:
        assert len(spans) == banks

    sites = _sites(spec)
    captured: list = []
    orig_draw = rom_pins_mod.draw_macro_pins

    def spy_draw(s, c):
        res = orig_draw(s, c)
        captured.extend(res)
        return res

    monkeypatch.setattr(rom_pins_mod, "draw_macro_pins", spy_draw)
    lib = _library()
    top = build_rom(spec, sites, lib=lib)
    planned = captured
    full_vss = [r for r in planned if r.port == "VSS" and r.top is not None]
    full_vdd = [r for r in planned if r.port == "VDD" and r.top is not None]
    assert len(full_vss) == len(spec.vss_mesh_columns)
    assert len(full_vdd) == len(spec.vss_mesh_columns)
    if banks == 2:
        # Every full-height VDD column taps both bottom and top M4 VDD stripes;
        # every full-height VSS column taps both bottom and top M3 VSS risers.
        assert all(len(r.extra_taps) == 1 for r in full_vdd)
        assert all(len(r.extra_taps) >= 1 for r in full_vss)

    (_, y0), (_, y1) = top.get_bounding_box()
    size_y_um = round((y1 - y0) / 1000, 3)

    lef = rom_macro_lef(spec, top)
    pins = _lef_pins(lef)
    assert list(pins) == list(rom_macro_ports(spec))
    assert "CE" in pins and len(pins["CE"]) == 1
    # Multi-port VDD and VSS include full-height [0.000, size_y_um] M5 straps!
    vss_full_lef = [r for r in pins["VSS"] if r[1] == 0.0 and r[3] == size_y_um]
    vdd_full_lef = [r for r in pins["VDD"] if r[1] == 0.0 and r[3] == size_y_um]
    assert len(vss_full_lef) == len(spec.vss_mesh_columns)
    assert len(vdd_full_lef) == len(spec.vss_mesh_columns)

    # Full-height pin straps are excluded from OBS LAYER M5.
    obs_m5_section = lef[lef.index("  OBS") :].split("LAYER M5 ;")[1].split("LAYER ")[0]
    m5_obs = {
        tuple(float(v) for v in m)
        for m in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", obs_m5_section)
    }
    for port_rects in pins.values():
        for r in port_rects:
            assert r not in m5_obs

    import importlib.util

    if importlib.util.find_spec("gdstk") is not None:
        _, net = _extract(tmp_path, spec, sites)
        assert set(rom_macro_ports(spec)) <= net.keys()


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "flow_through", "selective_precharge"),
    [
        (16, 6, 1, 1, True, False),
        (16, 6, 1, 1, False, False),
        (64, 16, 2, 1, True, True),
        (64, 16, 2, 2, False, True),
        (64, 16, 4, 1, True, False),
        (128, 16, 8, 2, True, True),
        (128, 16, 8, 2, False, True),
    ],
)
def test_ce_and_m5_mesh_drc_lvs_and_openroad_lef(
    words: int,
    bits: int,
    mux: int,
    banks: int,
    flow_through: bool,
    selective_precharge: bool,
    asap7_drc,
    require_klayout,
    external_tool,
    tmp_path: Path,
):
    spec = RomDecoderSpec(
        RomArraySpec(words, bits),
        mux=mux,
        banks=banks,
        flow_through=flow_through,
        register=not flow_through,
        selective_precharge=selective_precharge,
        chip_enable=True,
        m5_mesh=True,
    )
    sites = _sites(spec)
    lib = _library()
    top = build_rom(spec, sites, lib=lib)
    assert set(asap7_drc(lib, top, tag=top.name)) == set()

    # OpenROAD LEF check
    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / f"{top.name}.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / "read.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out

    # Flat KLayout LVS check against CDL
    label_floating_drains(spec, sites, top)
    gds = tmp_path / f"{top.name}.gds"
    lib.write_gds(str(gds))
    cdl = tmp_path / f"{top.name}.cdl"
    cdl.write_text(rom_macro_cdl(spec, sites, name=top.name))
    res = run_lvs(
        gds,
        cdl,
        tmp_path / "lvs",
        cell_name=top.name,
        asap7_standard_cell=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert res.matched
    renamed = [
        p
        for c in summarize_lvsdb(res.report)["circuits"]
        for p in c.get("renamed_pins", [])
    ]
    assert renamed == []
    fins = sum(d.fins for d in rom_macro_devices(spec, sites))
    assert res.extracted_netlist.read_text().count("M$") == fins


# ── The bottom-up order, for lanes too tall for the first ────────────────────


def test_the_rising_order_is_bottom_up_with_the_other_pins_first():
    pins = [
        rom_pins._Pin("Q[5]", 300, [900]),
        rom_pins._Pin("Q[1]", 300, [444]),
        rom_pins._Pin("Q[0]", 100, [444], target=708),
        rom_pins._Pin("CLK", 50, [5004, 5052]),
        rom_pins._Pin("Q[9]", 100, [1644, 1596]),
    ]
    order = rom_pins._rising(pins)
    assert [p.port for p in order] == ["CLK", "Q[0]", "Q[1]", "Q[5]", "Q[9]"]
    assert all(p.target == p.x for p in order)
    # The first order's pins keep the columns `_assign` gave them.
    assert pins[2].target == 708


def _count_rising(monkeypatch) -> list[int]:
    """How many pins each call of `_rising` was given."""
    calls: list[int] = []
    rising = rom_pins._rising

    def spy(pins):
        calls.append(len(pins))
        return rising(pins)

    monkeypatch.setattr(rom_pins, "_rising", spy)
    return calls


def test_a_macro_the_first_order_routes_never_asks_for_the_rising_one(monkeypatch):
    calls = _count_rising(monkeypatch)
    spec = RomDecoderSpec(RomArraySpec(64, 16), mux=2, flow_through=True, edge_pins=True)
    build_rom(spec, lib=_library())
    assert calls == []


def test_pins_with_no_way_out_in_either_order_are_refused(monkeypatch):
    spec = RomDecoderSpec(RomArraySpec(64, 16), mux=2, flow_through=True, edge_pins=True)
    monkeypatch.setattr(rom_pins, "MAX_ROUTING_PASSES", 3)
    monkeypatch.setattr(rom_pins, "_route_in_order", lambda order, *a, **k: order[-1])
    with pytest.raises(ValueError, match=r"no free M4/M6 track .* in 3 passes"):
        build_rom(spec, lib=_library())


RISING_MACROS = {
    # A latched macro's 200 lane rows, which one pure-M4 pass cannot route.
    "latched_64x200": lambda: RomDecoderSpec(
        RomArraySpec(64, 200, strap_every=16),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        edge_pins=True,
    ),
    # Two sequential banks: the top lane's columns pass the bottom lane.
    "sequential_128x120_m2_b2": lambda: RomDecoderSpec(
        RomArraySpec(128, 120, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        sequential=True,
        flow_through=True,
        ce_paced=True,
        control_inset_cpp="auto",
    ),
}


@pytest.mark.parametrize("make", RISING_MACROS.values(), ids=RISING_MACROS.keys())
def test_pins_the_first_order_shuts_out_route_from_the_bottom_up(
    make, monkeypatch, tmp_path: Path, external_tool, require_klayout
):
    """With one pass an order, the first refuses these macros and the rising
    order routes them: every port at the bottom edge, DRC and LVS clean."""
    external_tool(shutil.which("gdscheck") is not None, "gdscheck is not installed")
    monkeypatch.setattr(rom_pins, "MAX_ROUTING_PASSES", 1)
    calls = _count_rising(monkeypatch)
    spec = make()
    words = spec.array.words
    data = [(w * 131 + 17) & ((1 << spec.array.bits) - 1) for w in range(words)]
    sites = sites_from_words(data, spec)

    top = build_rom(spec, sites, lib=_library())
    assert len(calls) == 1 and calls[0] > spec.array.bits
    bottom = float(top.get_bounding_box()[0][1])
    at_edge = {
        label.text
        for label in top.get_labels(depth=0)
        if (label.layer, label.texttype) == PIN_LAYERS["M5"]
        and label.position[1] == bottom + 12
    }
    assert set(rom_macro_ports(spec)) <= at_edge

    assert not write_rom_package(spec, sites, tmp_path / "pkg", drc=True, lvs=True)
    macro = json.loads((tmp_path / "pkg" / "manifest.json").read_text())["artifacts"]["macro"]
    assert macro["drc"] == {}
    assert macro["lvs"] == "passed"
    assert macro["missing_pins"] == [] and macro["extra_pins"] == []


@pytest.mark.slow
def test_a_532_bit_mux_2_lane_gets_its_pins(monkeypatch, tmp_path: Path, external_tool):
    """104 lane rows stack six outputs each at one x: the first order runs out
    of passes, and the rising order routes them in one.  The lane is that of
    the 2048x532 macro; the array is cut to 512 words to keep the build short."""
    external_tool(shutil.which("gdscheck") is not None, "gdscheck is not installed")
    calls = _count_rising(monkeypatch)
    passes: list[bool] = []
    route = rom_pins._route_in_order

    def spy(*args, **kwargs):
        result = route(*args, **kwargs)
        passes.append(not isinstance(result, rom_pins._Pin))
        return result

    monkeypatch.setattr(rom_pins, "_route_in_order", spy)
    spec = RomDecoderSpec(
        RomArraySpec(512, 532, RomBitcellSpec(fins=1), strap_every=64),
        mux=2,
        sequential=True,
        flow_through=True,
        ce_paced=True,
        control_inset_cpp="auto",
    )
    sites = sites_from_words([(w * 131 + 17) for w in range(512)], spec)
    assert not write_rom_package(spec, sites, tmp_path / "pkg", drc=True, lvs=False)
    assert calls == [536]
    assert passes == [False] * rom_pins.MAX_ROUTING_PASSES + [True]
    macro = json.loads((tmp_path / "pkg" / "manifest.json").read_text())["artifacts"]["macro"]
    assert macro["drc"] == {}
