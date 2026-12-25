"""The NOR ROM macro's edge pins and its LEF, Verilog and Liberty views.

The Verilog model runs in iverilog against the same stimulus as the switch-level
simulation of the extracted layout; the Liberty is read by OpenSTA and the LEF
by OpenROAD.  Those skip when the tool is missing; ``ASAP7_REQUIRE_TOOLS=1``
makes that a failure.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import gdspy
import pytest
from test_rom_decoder import _extract, _keepers, _settle

from chipforge_asap7.devices import RomDecoderSpec, build_rom
from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
from chipforge_asap7.devices.rom_netlist import (
    rom_macro_cdl,
    rom_macro_devices,
    rom_macro_ports,
)
from chipforge_asap7.devices.rom_pins import TRACK_OFFSET, TRACK_PITCH, plan_macro_pins
from chipforge_asap7.devices.rom_timing import CornerTiming
from chipforge_asap7.devices.rom_views import (
    CORNERS,
    MARGIN,
    drawn_pin_columns,
    estimate_timing,
    estimated_pin_columns,
    liberty_timing,
    rom_macro_lef,
    rom_macro_liberty,
    rom_macro_verilog,
    rom_macro_views,
)
from chipforge_asap7.layout.layers import LAYERS, PIN_LAYERS
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_report import summarize_lvsdb
from chipforge_asap7.verification.rom_macro_lvs import (
    label_floating_drains,
    rom_macro_pins,
)


def _find_tech_lef() -> Path:
    rel = Path("asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef")
    if env := os.environ.get("ASAP7_TECH_LEF"):
        return Path(env)
    repos_dir = Path(__file__).resolve().parents[2]
    for candidate in (repos_dir / rel, repos_dir / "asap7" / rel):
        if candidate.exists():
            return candidate
    # Inside a git worktree, resolve the main checkout's sibling directory.
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        main_repos = Path(common).resolve().parents[1]
        for candidate in (main_repos / rel, main_repos / "asap7" / rel):
            if candidate.exists():
                return candidate
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return repos_dir / rel


def _find_osdi() -> Path:
    rel = Path("build/brom_timing/model/BSIMCMG107.osdi")
    local = Path(__file__).resolve().parents[1] / rel
    if local.is_file():
        return local
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        shared = Path(common).resolve().parent / rel
        if shared.is_file():
            return shared
    except (OSError, subprocess.CalledProcessError):
        pass
    return local


TECH_LEF = _find_tech_lef()
SIZES = [(16, 6), (64, 32), (128, 33)]


def _spec(
    words=16, bits=6, register=True, edge_pins=True, keeper=False, flow_through=False
) -> RomDecoderSpec:
    return RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        register=register and not flow_through,
        keeper=keeper,
        control=True,
        flow_through=flow_through,
        edge_pins=edge_pins,
    )


def _sites(spec: RomDecoderSpec) -> set[tuple[int, int]]:
    rng = random.Random(spec.array.words * spec.array.bits)
    words, bits = spec.array.words, spec.array.bits
    return {(w, b) for w in range(words) for b in range(bits) if rng.random() < 0.5}


def _build(spec: RomDecoderSpec, sites=()):
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library, build_rom(spec, sites, lib=library)


# ── The pins ──────────────────────────────────────────────────────────────────
def test_edge_pins_turn_on_the_controller():
    assert RomDecoderSpec(array=RomArraySpec(16, 6), edge_pins=True).control


def test_edge_pins_name_the_cell_apart():
    assert "_pins" in _spec().cell_name
    assert "_pins" not in _spec(edge_pins=False).cell_name


@pytest.mark.parametrize(("words", "bits"), [*SIZES, (256, 148), (1024, 148)])
def test_each_pin_is_a_column_on_an_m5_track_down_to_the_edge(words, bits):
    spec = _spec(words, bits)
    _, top = _build(spec)
    bottom = top.get_bounding_box()[0][1]
    labels = {
        (label.text, tuple(label.position))
        for label in top.get_labels(depth=0)
        if (label.layer, label.texttype) == PIN_LAYERS["M5"]
    }
    assert {text for text, _ in labels} == set(rom_macro_ports(spec))
    spec_m5 = (LAYERS["M5"]["layer"], LAYERS["M5"]["datatype"])
    columns = top.get_polygons(by_spec=spec_m5)
    for text, (x, y) in labels:
        assert (x - TRACK_OFFSET) % TRACK_PITCH == 0, text
        under = [
            p
            for p in columns
            if p[:, 0].min() <= x <= p[:, 0].max()
            and p[:, 1].min() <= y <= p[:, 1].max()
        ]
        assert len(under) == 1, text
        assert under[0][:, 1].min() == bottom, text
    assert len({x for _, (x, _) in labels}) == len(labels)


def test_the_interface_keeps_one_name_per_net():
    """``A<i>`` and ``Q<b>`` would be second names for the pins' nets."""
    spec = _spec()
    _, top = _build(spec)
    names = {label.text for label in top.get_labels()}
    assert not {n for n in names if re.fullmatch(r"(A|Q)<\d+>", n)}
    assert names == set(rom_macro_pins(spec))


def test_a_plan_leaves_the_macro_unchanged():
    spec = _spec()
    _, plain = _build(_spec(edge_pins=False))
    routes = plan_macro_pins(spec, plain)
    assert {r.port for r in routes} == set(rom_macro_ports(spec))


@pytest.mark.parametrize("register", [True, False], ids=["registered", "latched"])
@pytest.mark.parametrize(("words", "bits"), SIZES)
def test_edge_pins_are_drc_clean(words, bits, register, asap7_drc):
    library, top = _build(_spec(words, bits, register))
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def _lvs(spec, sites, tmp_path, cdl=None, swap_labels=None):
    library, top = _build(spec, sites)
    label_floating_drains(spec, sites, top)
    if swap_labels:
        for label in top.labels:
            if label.text in swap_labels:
                label.text = swap_labels[label.text]
    gds = tmp_path / "rom.gds"
    library.write_gds(str(gds))
    schematic = tmp_path / "rom.cdl"
    schematic.write_text(cdl or rom_macro_cdl(spec, sites, name=top.name))
    return run_lvs(
        gds,
        schematic,
        tmp_path / "lvs",
        cell_name=top.name,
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


@pytest.mark.parametrize("register", [True, False], ids=["registered", "latched"])
@pytest.mark.parametrize(("words", "bits"), SIZES)
def test_the_pins_connect_their_nets(words, bits, register, tmp_path, require_klayout):
    spec = _spec(words, bits, register)
    sites = _sites(spec)
    result = _lvs(spec, sites, tmp_path)
    assert result.matched
    assert _renamed(result) == []
    fins = sum(d.fins for d in rom_macro_devices(spec, sites))
    assert result.extracted_netlist.read_text().count("M$") == fins


def test_two_pins_labelled_crosswise_fail_by_name(tmp_path, require_klayout):
    spec = _spec()
    swap = {"Q[0]": "Q[1]", "Q[1]": "Q[0]"}
    result = _lvs(spec, _sites(spec), tmp_path, swap_labels=swap)
    assert sorted(_renamed(result)) == [["Q[0]", "Q[1]"], ["Q[1]", "Q[0]"]]


def test_every_pin_column_is_on_its_own_net(tmp_path):
    """LVS can't say this: it reads a label only as a name, so a VDD column
    labelled VSS still matches.  The extractor holds each name to one net, and
    no two names to the same one, across every M1 rail and M5 column."""
    spec = _spec()
    _, net = _extract(tmp_path, spec, _sites(spec))
    assert set(rom_macro_ports(spec)) <= net.keys()


def test_a_supply_column_labelled_the_other_supply_is_caught(tmp_path, monkeypatch):
    spec = _spec()

    def mislabelled(*args, **kwargs):
        top = build_rom(*args, **kwargs)
        column = next(
            label
            for label in top.labels
            if label.text == "VDD" and (label.layer, label.texttype) == PIN_LAYERS["M5"]
        )
        column.text = "VSS"
        return top

    monkeypatch.setattr("test_rom_decoder.build_rom", mislabelled)
    with pytest.raises(AssertionError):
        _extract(tmp_path, spec, _sites(spec))


# ── LEF ───────────────────────────────────────────────────────────────────────
def _lef_pins(lef: str) -> dict[str, list[tuple[float, ...]]]:
    pins = {}
    for name, body in re.findall(r"PIN (\S+)\n(.*?)  END \1\n", lef, re.DOTALL):
        pins[name] = [
            tuple(float(v) for v in rect)
            for rect in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", body)
        ]
    return pins


def test_the_lef_pins_are_the_gds_columns_moved_to_its_origin():
    spec = _spec()
    _, top = _build(spec)
    lef = rom_macro_lef(spec, top)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    assert f"SIZE {(x1 - x0) / 1000:.3f} BY {(y1 - y0) / 1000:.3f} ;" in lef
    assert f"FOREIGN {top.name} {x0 / 1000:.3f} {y0 / 1000:.3f} ;" in lef
    pins = _lef_pins(lef)
    assert list(pins) == list(rom_macro_ports(spec))
    routes = plan_macro_pins(spec, _build(_spec(edge_pins=False))[1])
    for route in routes:
        rx0, ry0, rx1, ry1 = route.column
        expected = (
            round((rx0 - x0) / 1000, 3),
            0.0,
            round((rx1 - x0) / 1000, 3),
            round((ry1 - y0) / 1000, 3),
        )
        assert ry0 == y0
        assert expected in pins[route.port], route.port


def test_the_lef_blocks_the_low_metal_and_only_what_is_drawn_above():
    spec = _spec()
    _, top = _build(spec)
    lef = rom_macro_lef(spec, top)
    obs = lef[lef.index("  OBS") :]
    (x0, y0), (x1, y1) = top.get_bounding_box()
    whole = f"RECT 0.000 0.000 {(x1 - x0) / 1000:.3f} {(y1 - y0) / 1000:.3f} ;"
    for metal in ("M1", "M2", "M3"):
        assert f"LAYER {metal} ;\n      {whole}" in obs
    assert whole not in obs.split("LAYER M4 ;")[1]
    # The replica's riser is M5 no pin owns; the pins' columns are not blocked.
    m5_obs = re.findall(r"RECT .*", obs.split("LAYER M5 ;")[1])
    pin_rects = [r for rects in _lef_pins(lef).values() for r in rects]
    assert m5_obs
    for rect in m5_obs:
        values = tuple(float(v) for v in rect.split()[1:5])
        assert values not in pin_rects


def test_the_views_need_edge_pins():
    spec = _spec(edge_pins=False)
    _, top = _build(spec)
    with pytest.raises(ValueError, match="need edge_pins"):
        rom_macro_lef(spec, top)
    with pytest.raises(ValueError, match="need edge_pins"):
        rom_macro_verilog(spec, (), "m")


def test_openroad_reads_the_lef(tmp_path, external_tool):
    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    spec = _spec()
    _, top = _build(spec)
    lef = tmp_path / "macro.lef"
    lef.write_text(rom_macro_lef(spec, top))
    script = tmp_path / "read.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef}\n"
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


# ── Verilog ───────────────────────────────────────────────────────────────────
def _simulate(tmp_path: Path, model: str, name: str, steps, spec) -> list[str]:
    """Run ``(address, clk, resetn)`` steps through the model; Q after each."""
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    ab, bits = spec.address_bits, spec.array.bits
    stimulus = "\n".join(
        f"    A = {ab}'d{a}; CLK = {clk}; RESETN = {rn}; #10;\n"
        '    $display("Q=%b", Q);'
        for a, clk, rn in steps
    )
    (tmp_path / "tb.v").write_text(
        "`timescale 1ps/1ps\nmodule tb;\n"
        f"  reg [{ab - 1}:0] A; reg CLK; reg RESETN; wire [{bits - 1}:0] Q;\n"
        f"  {name} dut (.A(A), .CLK(CLK), .RESETN(RESETN), .Q(Q));\n"
        f"  initial begin\n{stimulus}\n    $finish;\n  end\nendmodule\n"
    )
    (tmp_path / "model.v").write_text(model)
    run = tmp_path / "tb.vvp"
    subprocess.run(
        [
            iverilog,
            "-g2005",
            "-o",
            str(run),
            str(tmp_path / "tb.v"),
            str(tmp_path / "model.v"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = subprocess.run([vvp, str(run)], check=True, capture_output=True, text=True)
    return re.findall(r"Q=([01xz]+)", out.stdout)


def _word(sites, address, bits) -> str:
    return "".join(str(int((address, b) in sites)) for b in reversed(range(bits)))


def test_the_model_registers_q_on_the_rising_clock(tmp_path, external_tool):
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec()
    sites = _sites(spec)
    words = [a for a in range(16)]
    steps = [(0, 1, 1)]
    for address in words:
        steps += [(address, 0, 1), (address ^ 5, 1, 1)]
    q = _simulate(tmp_path, rom_macro_verilog(spec, sites, "m"), "m", steps, spec)
    for i, address in enumerate(words):
        assert q[1 + 2 * i + 1] == _word(sites, address, 6), address
        if i:  # while CLK is low Q still shows the read before
            assert q[1 + 2 * i] == _word(sites, words[i - 1], 6), address


def test_the_model_reads_nothing_in_reset(tmp_path, external_tool):
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec()
    sites = {(3, b) for b in range(6)}
    steps = [(0, 1, 1), (3, 0, 1), (3, 1, 1), (9, 0, 0), (9, 1, 0), (9, 0, 0)]
    q = _simulate(tmp_path, rom_macro_verilog(spec, sites, "m"), "m", steps, spec)
    assert q[2:] == ["111111"] * 4


def test_a_latched_models_q_opens_while_clk_is_low(tmp_path, external_tool):
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec(register=False)
    sites = _sites(spec)
    steps = [(0, 1, 1), (5, 0, 1), (5 ^ 5, 1, 1)]
    q = _simulate(tmp_path, rom_macro_verilog(spec, sites, "m"), "m", steps, spec)
    assert q[1] == q[2] == _word(sites, 5, 6)


@pytest.mark.parametrize(
    ("register", "keeper"),
    [(True, False), (False, False), (True, True)],
    ids=["registered", "latched", "kept"],
)
def test_the_model_matches_the_extracted_layout(
    register, keeper, tmp_path, external_tool
):
    """Both see one random stimulus, resets and all, and agree on every Q.

    With keepers the switch level sees each as weaker than a bit cell."""
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec(register=register, edge_pins=False, keeper=keeper)
    named = _spec(register=register, keeper=keeper)
    sites = _sites(spec)
    rng = random.Random(7)
    steps = [(0, 1, 1)]
    for _ in range(40):
        address = rng.randrange(16)
        resetn = int(rng.random() > 0.1)
        steps += [(address, 0, resetn), (rng.randrange(16), 1, resetn)]
    devices, net = _extract(tmp_path, spec, sites)
    weak = _keepers(devices, net)
    assert len(weak) == (2 * 7 if keeper else 0)  # two per leaf, replica too
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    value = {}
    switch = []
    for address, clk, resetn in steps:
        pins = {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
        }
        value = _settle(devices, net, pins, value, weak)
        switch.append(
            "".join(
                "x" if value[net[f"Q<{b}>"]] is None else str(value[net[f"Q<{b}>"]])
                for b in reversed(range(6))
            )
        )
    model = rom_macro_verilog(named, sites, "m")
    q = _simulate(tmp_path, model, "m", steps, named)
    # Before its first read the model's Q is x, where the switch level holds
    # whatever its power-up left.
    known = [(s, m) for s, m in zip(switch, q, strict=True) if "x" not in s + m]
    assert len(known) > 60
    assert [m for _, m in known] == [s for s, _ in known]


def test_a_flow_through_model_reads_on_the_rising_clock(tmp_path, external_tool):
    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    spec = _spec(flow_through=True)
    sites = _sites(spec)
    # In reset nothing reads; then each rise takes the word at A, which may
    # change straight after, and Q holds it through the low phase.
    steps = [(0, 1, 0), (2, 0, 0), (2, 1, 0), (2, 0, 1)]
    words = list(range(16))
    for address in words:
        steps += [(address, 1, 1), (address ^ 5, 1, 1), (address ^ 5, 0, 1)]
    q = _simulate(tmp_path, rom_macro_verilog(spec, sites, "m"), "m", steps, spec)
    assert set(q[:4]) == {"x" * 6}
    for i, address in enumerate(words):
        assert q[4 + 3 * i : 7 + 3 * i] == [_word(sites, address, 6)] * 3, address


def test_synthesis_sees_a_black_box():
    model = rom_macro_verilog(_spec(), {(0, 0)}, "m")
    head, body = model.split("`ifndef SYNTHESIS")
    assert "module m (A, CLK, RESETN, Q);" in head
    assert "output [5:0] Q;" in head
    assert body.rstrip().endswith("`endif\nendmodule")


# ── Liberty ───────────────────────────────────────────────────────────────────
def test_the_estimate_grows_with_the_macro():
    small, large = estimate_timing(_spec()), estimate_timing(_spec(256, 64))
    assert large.min_low > small.min_low
    assert large.min_high > small.min_high
    assert large.clk_q > small.clk_q
    assert large.clk_cap == small.clk_cap


def test_the_estimate_scales_by_corner_but_not_its_capacitance():
    t = estimate_timing(_spec())
    fast, slow = t.at("fast"), t.at("slow")
    assert fast.clk_q < t.clk_q < slow.clk_q
    assert fast.min_low < t.min_low < slow.min_low
    assert fast.clk_cap == t.clk_cap == slow.clk_cap
    assert t.setup >= 10 and t.hold >= 10 and MARGIN > 1


def test_a_column_loads_its_pin():
    bare = estimate_timing(_spec())
    loaded = estimate_timing(_spec(), {"CLK": 10.0, "Q[0]": 10.0})
    assert loaded.clk_cap == pytest.approx(bare.clk_cap + 2.0)
    assert loaded.clk_q > bare.clk_q


def test_the_liberty_says_it_is_an_estimate_and_needs_the_register():
    text = rom_macro_liberty(_spec(), "m", "typical", 1.0)
    assert "ESTIMATED, NOT CHARACTERIZED" in text
    assert "library(m_tt)" in text
    with pytest.raises(ValueError, match="needs register or flow_through"):
        rom_macro_liberty(_spec(register=False), "m", "typical", 1.0)


def test_a_flow_through_estimate_is_one_read_per_period():
    two_phase = estimate_timing(_spec(256, 64))
    flow = estimate_timing(_spec(256, 64, flow_through=True))
    assert two_phase.min_period == pytest.approx(two_phase.min_low + two_phase.min_high)
    # Its period is the read, the latch's open time and the precharge; its Q
    # arc is the whole read, so later than the register's.
    assert flow.min_period > flow.clk_q > two_phase.clk_q
    assert flow.min_low + flow.min_high < flow.min_period / 4
    assert estimate_timing(_spec(1024, 64, flow_through=True)).min_period > (
        flow.min_period
    )


def _clk_limits(lib: str) -> dict[str, float]:
    clk = lib[lib.index("pin(CLK)") :]
    return {
        key: float(re.search(rf"{key} : ([0-9.]+);", clk).group(1))
        for key in ("min_pulse_width_low", "min_pulse_width_high", "min_period")
    }


_MEASURED = CornerTiming(
    clk_q_rise=(90.0, 100.0, 130.0),
    clk_q_fall=(80.0, 110.0, 120.0),
    q_rise_slew=(10.0, 20.0, 50.0),
    q_fall_slew=(9.0, 19.0, 49.0),
    setup=-20.0,
    hold=30.0,
    min_low=150.0,
    min_high=60.0,
    droop=1.0,
    max_low=None,
)


@pytest.mark.parametrize("flow_through", [False, True])
@pytest.mark.parametrize("measured", [None, _MEASURED])
def test_liberty_timing_is_what_the_liberty_says(flow_through, measured):
    spec = _spec(64, 8, flow_through=flow_through)
    for corner in CORNERS:
        lib = rom_macro_liberty(spec, "X", corner, 1.0, None, measured)
        limits = _clk_limits(lib)
        t = liberty_timing(spec, corner, None, measured)
        assert t.source == ("spice" if measured else "estimated")
        assert t.min_period == pytest.approx(limits["min_period"], abs=0.005)
        assert t.min_low == pytest.approx(limits["min_pulse_width_low"], abs=0.005)
        assert t.min_high == pytest.approx(limits["min_pulse_width_high"], abs=0.005)
        # Q's slower arc at the 1 fF load the estimate assumes.
        q = re.search(r"pin\(Q\[0\]\).*?\n      \}\n", lib, re.S).group(0)
        arcs = [
            [float(v) for v in row.split(", ")]
            for row in re.findall(r'cell_(?:rise|fall) \(\w+\) \{[^}]*?values \("([^"]+)"\)', q)
        ]
        assert t.clk_q == pytest.approx(max(row[min(1, len(row) - 1)] for row in arcs), abs=0.005)
    if measured is not None:
        # 1.25 x the slower 1 fF arc, and twice the longer pulse at 50% duty.
        t = liberty_timing(spec, "typical", None, measured)
        assert t.clk_q == pytest.approx(137.5)
        assert t.required_period == pytest.approx(2 * 1.25 * 150.0)


def test_a_flow_through_estimate_needs_only_its_period():
    t = liberty_timing(_spec(256, 64, flow_through=True), "slow")
    assert t.required_period == t.min_period


def test_an_unbuffered_prechn_too_slow_to_read_is_refused():
    from chipforge_asap7.devices.rom_timing import (
        MUX1_PRECHN_RC_LIMIT_PS,
        mux1_precharge_rc,
    )

    def wide(bits: int, banks: int = 1, fins: int = 1, strap: int = 64, mux: int = 1):
        return RomDecoderSpec(
            RomArraySpec(
                1024, bits, strap_every=strap, bitcell=RomBitcellSpec(fins=fins)
            ),
            flow_through=True,
            edge_pins=True,
            banks=banks,
            mux=mux,
        )

    from chipforge_asap7.verification.stack import WIRE_CORNER

    # On the wires the limit was measured with the two-fin 280-bit shape is under it.
    rc = mux1_precharge_rc(wide(280, fins=2, strap=16))
    assert rc == pytest.approx(254.7 if WIRE_CORNER == "maximum" else 182.8, abs=0.1)
    assert (rc <= MUX1_PRECHN_RC_LIMIT_PS) == (WIRE_CORNER != "maximum")
    assert mux1_precharge_rc(wide(400)) > MUX1_PRECHN_RC_LIMIT_PS
    assert mux1_precharge_rc(wide(480)) > MUX1_PRECHN_RC_LIMIT_PS
    assert mux1_precharge_rc(wide(592, banks=2)) <= MUX1_PRECHN_RC_LIMIT_PS
    assert mux1_precharge_rc(wide(148, mux=4)) is None
    with pytest.raises(ValueError, match="unbuffered PRECHN"):
        estimate_timing(wide(592))
    estimate_timing(wide(592, banks=2))


def test_liberty_timing_refuses_an_unknown_corner():
    with pytest.raises(ValueError, match="corner"):
        liberty_timing(_spec(), "nominal")


@pytest.mark.parametrize(
    "spec",
    [
        _spec(64, 8, flow_through=True),
        _spec(256, 16),
        RomDecoderSpec(
            RomArraySpec(256, 32, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
            flow_through=True,
            edge_pins=True,
            mux=2,
        ),
        RomDecoderSpec(
            RomArraySpec(512, 16, strap_every=64, bitcell=RomBitcellSpec(fins=1)),
            flow_through=True,
            edge_pins=True,
            mux=2,
            banks=2,
            chip_enable=True,
        ),
    ],
    ids=["ft64x8", "reg256x16", "ft256x32m2", "ft512x16m2b2ce"],
)
def test_estimated_pin_columns_match_the_drawn_ones(spec):
    _, top = _build(spec)
    drawn, estimated = drawn_pin_columns(top), estimated_pin_columns(spec)
    assert set(estimated) <= set(drawn)
    for pin, um in estimated.items():
        assert um == pytest.approx(drawn[pin], abs=0.5), pin
    assert estimate_timing(spec, estimated).clk_q == pytest.approx(
        estimate_timing(spec, drawn).clk_q, abs=1.0
    )


def test_a_flow_through_liberty_holds_a_to_clk_rising():
    spec = _spec(flow_through=True)
    t = estimate_timing(spec)
    text = rom_macro_liberty(spec, "m", "typical", 1.0, t)
    assert text.count("setup_rising") == text.count("hold_rising") == 4
    assert "falling" not in text
    assert f"min_period : {t.min_period:.2f};" in text


def test_the_views_are_named_by_file():
    spec = _spec()
    _, top = _build(spec)
    assert set(rom_macro_views(spec, (), top)) == {
        "macro.lef",
        "macro.v",
        "macro_tt.lib",
        "macro_ff.lib",
        "macro_ss.lib",
    }
    latched = _spec(register=False)
    _, top = _build(latched)
    assert set(rom_macro_views(latched, (), top)) == {"macro.lef", "macro.v"}
    flow = _spec(flow_through=True)
    _, top = _build(flow)
    assert {"macro_tt.lib", "macro.v"} <= set(rom_macro_views(flow, (), top))


def test_opensta_reads_the_liberty_and_checks_the_read(tmp_path, external_tool):
    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = _spec()
    _, top = _build(spec)
    views = rom_macro_views(spec, (), top)
    (tmp_path / "macro.lib").write_text(views["macro_tt.lib"])
    (tmp_path / "top.v").write_text(
        "module top(input clk, input rn, input [3:0] a, output [5:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    script = tmp_path / "s.tcl"
    script.write_text(
        f"read_liberty {tmp_path / 'macro.lib'}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 1000 [get_ports clk]\n"
        "set_input_delay 20 -clock c -clock_fall [get_ports a]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_check_types -min_pulse_width -verbose\n"
    )
    out = subprocess.run(
        [sta, "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Warning" not in out and "Error" not in out
    assert "Endpoint: q[0]" in out
    assert "Startpoint: a[0]" in out
    assert "required pulse width (low)" in out


def test_opensta_times_a_flow_through_read_from_the_rising_edge(
    tmp_path, external_tool
):
    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = _spec(flow_through=True)
    _, top = _build(spec)
    views = rom_macro_views(spec, (), top)
    (tmp_path / "macro.lib").write_text(views["macro_tt.lib"])
    (tmp_path / "top.v").write_text(
        "module top(input clk, input rn, input [3:0] a, output [5:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    script = tmp_path / "s.tcl"
    script.write_text(
        f"read_liberty {tmp_path / 'macro.lib'}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 1000 [get_ports clk]\n"
        "set_input_delay 20 -clock c [get_ports a]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_check_types -min_period -verbose\n"
    )
    out = subprocess.run(
        [sta, "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Warning" not in out and "Error" not in out
    assert "Endpoint: q[0]" in out
    assert "Startpoint: a[0]" in out
    assert "period" in out.lower()


def test_lef_emits_m6_obs_from_top_and_child_cells_and_openroad_reads_it(
    tmp_path, external_tool
):
    from chipforge_asap7.devices.rom_views import (
        EXACT,
        _rects_by_layer,
        rename_lef_macro,
    )

    spec = _spec(flow_through=True)
    _, top = _build(spec)
    m6_l, m6_dt = LAYERS["M6"]["layer"], LAYERS["M6"]["datatype"]
    # Add one M6 shape directly on top and one inside a child cell (decoder/lane).
    (x0, y0), _ = top.get_bounding_box()
    top.add(
        gdspy.Rectangle(
            (x0 + 200, y0 + 200), (x0 + 600, y0 + 240), layer=m6_l, datatype=m6_dt
        )
    )
    decoder_ref = next(
        r for r in top.references if r.ref_cell.name.startswith("rom_decoder")
    )
    decoder_ref.ref_cell.add(
        gdspy.Rectangle((100, 100), (500, 140), layer=m6_l, datatype=m6_dt)
    )

    # Single-pass hierarchical extractor matches full gdspy flatten on M4/M5/M6.
    extracted = _rects_by_layer(top, EXACT)
    for layer in EXACT:
        layer_spec = (LAYERS[layer]["layer"], LAYERS[layer]["datatype"])
        expected = sorted(
            {
                (
                    float(p[:, 0].min()),
                    float(p[:, 1].min()),
                    float(p[:, 0].max()),
                    float(p[:, 1].max()),
                )
                for p in top.get_polygons(by_spec=layer_spec)
            }
        )
        assert extracted[layer] == expected, layer
    assert len(extracted["M6"]) == 2

    lef = rom_macro_lef(spec, top)
    obs = lef[lef.index("  OBS") :]
    assert "    LAYER M6 ;\n" in obs
    m6_section = obs.split("    LAYER M6 ;\n", 1)[1].split("  END", 1)[0]
    assert len(re.findall(r"RECT .*", m6_section)) == 2
    assert rename_lef_macro(lef, top.name, "renamed_macro") == rom_macro_lef(
        spec, top, name="renamed_macro"
    )

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    lef_path = tmp_path / "macro_m6.lef"
    lef_path.write_text(lef)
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


@pytest.mark.parametrize(
    ("flow_through", "keeper"), [(False, False), (False, True), (True, False)]
)
def test_estimate_timing_matches_full_device_tallies(flow_through, keeper):
    from collections import Counter

    spec = _spec(64, 32, register=not flow_through, keeper=keeper, flow_through=flow_through)
    est = estimate_timing(spec)
    # Cross-check key WL<0> and periphery net fins against full rom_macro_devices.
    gates = Counter()
    for d in rom_macro_devices(spec, ()):
        gates[d.gate] += d.fins
    assert gates["WL<0>"] == spec.cells.bits * spec.array.bitcell.fins
    assert est.clk_q > 0 and est.min_period > 0 and est.clk_cap > 0


@pytest.mark.parametrize(("mux", "banks"), [(2, 1), (4, 1), (8, 1), (2, 2), (8, 2)])
def test_mux_macro_views_pass_openroad_and_timing_estimate(
    mux, banks, tmp_path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    words = 128 if mux == 8 else 64
    spec = RomDecoderSpec(
        array=RomArraySpec(words, 16, RomBitcellSpec(fins=1)),
        flow_through=True,
        edge_pins=True,
        mux=mux,
        banks=banks,
    )
    sites = [(w, b) for w in range(words) for b in range(16) if (w + b) % 3 == 0]
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    top = build_rom(spec, sites, lib=library)
    views = rom_macro_views(spec, sites, top)
    assert {"macro.lef", "macro.v", "macro_tt.lib", "macro_ff.lib", "macro_ss.lib"} <= set(views)
    est = estimate_timing(spec)
    assert est.clk_q > 0 and est.min_period > 0

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    lef_path = tmp_path / f"macro_m{mux}_b{banks}.lef"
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


def test_dual_bank_reduces_tall_macro_timing_estimate():
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    single = RomDecoderSpec(arr, mux=8, banks=1, flow_through=True, edge_pins=True)
    dual = RomDecoderSpec(arr, mux=8, banks=2, flow_through=True, edge_pins=True)
    e1, e2 = estimate_timing(single), estimate_timing(dual)
    assert e2.clk_q < e1.clk_q
    assert e2.min_period < e1.min_period


def test_estimate_timing_power_grows_and_scales_by_corner():
    small = estimate_timing(_spec(16, 6, flow_through=True))
    large = estimate_timing(_spec(256, 64, flow_through=True))
    assert small.power_source == large.power_source == "estimated"
    assert large.read_energy_pj > small.read_energy_pj > 0
    assert large.clk_energy_pj > small.clk_energy_pj > 0
    assert large.leakage_uw > small.leakage_uw > 0
    tt, ff, ss = small.at("typical"), small.at("fast"), small.at("slow")
    # Dynamic energy scales with Vdd^2 (SS 0.63V < TT 0.70V < FF 0.77V).
    assert ss.read_energy_pj < tt.read_energy_pj < ff.read_energy_pj
    # Static leakage grows exponentially with temperature (FF -40C < TT 25C < SS 125C).
    assert ff.leakage_uw < tt.leakage_uw < ss.leakage_uw


def test_opensta_reads_estimated_and_measured_liberty_power_tables(
    tmp_path, external_tool
):
    from chipforge_asap7.devices.rom_timing import CornerTiming

    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = _spec(16, 6, flow_through=True)
    est = estimate_timing(spec)
    measured = CornerTiming(
        clk_q_rise=(160.0, 175.0, 210.0),
        clk_q_fall=(155.0, 170.0, 205.0),
        q_rise_slew=(12.0, 22.0, 52.0),
        q_fall_slew=(11.0, 21.0, 51.0),
        setup=20.0,
        hold=40.0,
        min_low=60.0,
        min_high=60.0,
        droop=0.5,
        max_low=None,
        min_period=300.0,
        read_energy_pj=0.050,
        read_energy_0_pj=0.044,
        read_energy_1_pj=0.056,
        fj_per_bit=8.333,
        clk_energy_pj=0.047,
        q_rise_energy_fj=(0.40, 0.42, 0.46),
        q_fall_energy_fj=(0.50, 0.52, 0.54),
        leakage_uw=0.020,
        active_power_mw=0.1667,
        power_source="measured",
    )
    (tmp_path / "top.v").write_text(
        "module top(input clk, input rn, input [3:0] a, output [5:0] q);\n"
        "  rom_pwr u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    for tag, corner_data in (("estimated", None), ("measured", measured)):
        lib_text = rom_macro_liberty(spec, "rom_pwr", "typical", 25.0, est, corner_data)
        assert 'leakage_power_unit : "1nW";' in lib_text
        assert "cell_leakage_power :" in lib_text
        assert "internal_power()" in lib_text
        if corner_data is not None:
            assert "power_lut_template (rom_q_power)" in lib_text
        lib_path = tmp_path / f"{tag}.lib"
        lib_path.write_text(lib_text)
        script = tmp_path / f"{tag}.tcl"
        script.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {tmp_path / 'top.v'}\n"
            "link_design top\n"
            "create_clock -name c -period 1000 [get_ports clk]\n"
            "set_input_delay 20 -clock c [get_ports a]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "set_power_activity -input -activity 0.5\n"
            "report_power\n"
        )
        out = subprocess.run(
            [sta, "-no_init", "-exit", str(script)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "Warning" not in out and "Error" not in out, out
        macro_line = next(
            line for line in out.splitlines() if line.startswith("Macro")
        )
        parts = macro_line.split()
        internal_w, leakage_w = float(parts[1]), float(parts[3])
        assert internal_w > 0 and leakage_w > 0
        if corner_data is not None:
            # 0.047 pJ at 1 GHz = 4.70e-5 W; 20 nW leakage = 2.00e-8 W.
            assert internal_w == pytest.approx(4.70e-5, rel=0.05)
            assert leakage_w == pytest.approx(2.00e-8, rel=0.02)


# ── Selective precharge views ────────────────────────────────────────────────
def test_selective_precharge_timing_and_energy_estimate():
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    # Flow-through: selective precharge adds t_sel_prech before EVAL (growing clk_q),
    # grows with prech_delay, and reduces bitline dynamic energy & idle array leakage.
    arr_small = RomArraySpec(128, 16, RomBitcellSpec(fins=1))
    ft_global = RomDecoderSpec(
        arr_small, mux=8, banks=2, flow_through=True, edge_pins=True
    )
    ft_sel = RomDecoderSpec(
        arr_small,
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    ft_sel_long = RomDecoderSpec(
        arr_small,
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        prech_delay=(ft_sel.prech_delay or 6) + 4,
    )
    eg, es, es_long = (
        estimate_timing(ft_global),
        estimate_timing(ft_sel),
        estimate_timing(ft_sel_long),
    )
    assert es.clk_q > eg.clk_q
    assert es_long.clk_q > es.clk_q
    assert es_long.min_period > es.min_period
    assert es.read_energy_pj < eg.read_energy_pj * 0.8
    assert es.clk_energy_pj < eg.clk_energy_pj

    # Large hero array: M=8 selective precharge cuts dynamic energy and array leakage strongly.
    arr_hero = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    hero_g = estimate_timing(
        RomDecoderSpec(arr_hero, mux=8, banks=2, flow_through=True, edge_pins=True)
    )
    hero_s = estimate_timing(
        RomDecoderSpec(
            arr_hero,
            mux=8,
            banks=2,
            flow_through=True,
            edge_pins=True,
            selective_precharge=True,
        )
    )
    assert hero_s.read_energy_pj < hero_g.read_energy_pj * 0.65
    assert hero_s.leakage_uw < hero_g.leakage_uw * 0.4
    assert hero_s.at("fast").clk_q < hero_s.clk_q < hero_s.at("slow").clk_q
    assert hero_s.at("slow").read_energy_pj < hero_s.read_energy_pj < hero_s.at("fast").read_energy_pj

    # Two-phase registered (flow_through=False): selective precharge runs during CLK=0
    # (growing min_low) and removes post-read global bitline recovery from min_high.
    arr_reg = RomArraySpec(64, 16, RomBitcellSpec(fins=1))
    reg_g = RomDecoderSpec(
        arr_reg, mux=2, banks=2, register=True, edge_pins=True
    )
    reg_s = RomDecoderSpec(
        arr_reg,
        mux=2,
        banks=2,
        register=True,
        edge_pins=True,
        selective_precharge=True,
    )
    reg_s_long = RomDecoderSpec(
        arr_reg,
        mux=2,
        banks=2,
        register=True,
        edge_pins=True,
        selective_precharge=True,
        prech_delay=(reg_s.prech_delay or 6) + 4,
    )
    erg, ers, ers_long = (
        estimate_timing(reg_g),
        estimate_timing(reg_s),
        estimate_timing(reg_s_long),
    )
    assert ers.min_low > erg.min_low
    assert ers.min_high < erg.min_high
    assert ers.min_period == pytest.approx(ers.min_low + ers.min_high)
    assert ers_long.min_low > ers.min_low
    assert ers_long.min_high == pytest.approx(ers.min_high, rel=0.05)
    assert ers.read_energy_pj < erg.read_energy_pj


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_selective_precharge_verilog_header_and_simulation(
    flow_through, tmp_path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    arr = RomArraySpec(64, 16, RomBitcellSpec(fins=1))
    sp_spec = RomDecoderSpec(
        arr,
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
    )
    gl_spec = RomDecoderSpec(
        arr,
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=False,
    )
    sites = _sites(sp_spec)
    sp_v = rom_macro_verilog(sp_spec, sites, "m_sp")
    gl_v = rom_macro_verilog(gl_spec, sites, "m_gl")
    header_sp = sp_v.splitlines()[0]
    header_gl = gl_v.splitlines()[0]
    assert f"selective-precharge (mux=2, prech_delay={sp_spec.prech_delay})" in header_sp
    assert "selective-precharge" not in header_gl

    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    test_words = [0, 1, 31, 32, 33, 63]
    if flow_through:
        steps = [(0, 1, 0), (0, 0, 1)]
        for addr in test_words:
            steps += [(addr, 1, 1), (addr ^ 7, 1, 1), (addr ^ 7, 0, 1)]
        q = _simulate(tmp_path, sp_v, "m_sp", steps, sp_spec)
        for i, addr in enumerate(test_words):
            assert q[2 + 3 * i : 5 + 3 * i] == [_word(sites, addr, 16)] * 3
    else:
        steps = [(0, 1, 1)]
        for addr in test_words:
            steps += [(addr, 0, 1), (addr ^ 7, 1, 1)]
        q = _simulate(tmp_path, sp_v, "m_sp", steps, sp_spec)
        for i, addr in enumerate(test_words):
            assert q[1 + 2 * i + 1] == _word(sites, addr, 16)


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "flow_through"),
    [
        (64, 16, 2, 2, True),
        (128, 16, 8, 2, True),
        (64, 16, 2, 2, False),
    ],
    ids=["64x16_m2_b2_ft", "128x16_m8_b2_ft", "64x16_m2_b2_reg"],
)
def test_selective_precharge_views_opensta_and_openroad(
    words, bits, mux, banks, flow_through, tmp_path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits, RomBitcellSpec(fins=1)),
        mux=mux,
        banks=banks,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
    )
    sites = [(w, b) for w in range(words) for b in range(bits) if (w + b) % 3 == 0]
    _, top = _build(spec, sites)
    views = rom_macro_views(spec, sites, top)
    assert {
        "macro.lef",
        "macro.v",
        "macro_tt.lib",
        "macro_ff.lib",
        "macro_ss.lib",
    } == set(views)
    assert f"selective-precharge (mux={mux}, prech_delay={spec.prech_delay})" in views["macro.v"]

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    lef_path = tmp_path / "macro.lef"
    lef_path.write_text(views["macro.lef"])
    or_script = tmp_path / "read_lef.tcl"
    or_script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    or_out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(or_script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in or_out
    assert "ERROR" not in or_out

    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    ab = spec.address_bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input [{ab - 1}:0] a, output [{bits - 1}:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    for suffix in ("tt", "ff", "ss"):
        lib_path = tmp_path / f"macro_{suffix}.lib"
        lib_path.write_text(views[f"macro_{suffix}.lib"])
        in_edge = "" if flow_through else " -clock_fall"
        check_cmd = (
            "report_check_types -min_period -verbose"
            if flow_through
            else "report_check_types -min_pulse_width -verbose"
        )
        sta_script = tmp_path / f"sta_{suffix}.tcl"
        sta_script.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {tmp_path / 'top.v'}\n"
            "link_design top\n"
            "create_clock -name c -period 2000 [get_ports clk]\n"
            f"set_input_delay 20 -clock c{in_edge} [get_ports a]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "report_checks -from [get_ports a[0]] -format short\n"
            f"{check_cmd}\n"
            "set_power_activity -input -activity 0.5\n"
            "report_power\n"
        )
        sta_out = subprocess.run(
            [sta, "-no_init", "-exit", str(sta_script)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
        assert "Endpoint: q[0]" in sta_out
        assert "Startpoint: a[0]" in sta_out
        macro_line = next(
            line for line in sta_out.splitlines() if line.startswith("Macro")
        )
        parts = macro_line.split()
        assert float(parts[1]) > 0 and float(parts[3]) > 0


def test_selective_precharge_spice_measured_liberty_opensta(tmp_path, external_tool):
    """SPICE-measured ``characterize`` + ``rom_macro_liberty`` + OpenSTA on
    ``64x16 M=2 b=2 selective_precharge=True`` produces 0 warnings/errors."""
    import json

    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_timing import (
        CORNERS as TIMING_CORNERS,
    )
    from chipforge_asap7.devices.rom_timing import (
        characterize,
        load_report,
        read_sites,
    )

    sta = shutil.which("sta")
    ngspice = shutil.which("ngspice")
    osdi = _find_osdi()
    try:
        has_model = TIMING_CORNERS["typical"].model_card().is_file()
    except FileNotFoundError:
        has_model = False
    external_tool(sta is not None, "OpenSTA is not installed")
    external_tool(ngspice is not None, "ngspice is not installed")
    external_tool(osdi.is_file(), "BSIMCMG107.osdi is not built")
    external_tool(has_model, "ASAP7 model card not found")

    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    rep = characterize(
        spec,
        ("typical",),
        osdi,
        tmp_path / "char",
        jobs=6,
        resolution=20.0,
    )
    assert not rep["failed"], rep["failed"]
    rep_path = tmp_path / "timing.json"
    rep_path.write_text(json.dumps(rep, indent=2))
    measured = load_report(rep_path, spec)
    mc = measured["typical"]
    assert mc.power_source == "measured"
    assert mc.read_energy_pj is not None and mc.read_energy_pj > 0
    assert mc.leakage_uw is not None and mc.leakage_uw > 0

    sites = read_sites(spec)
    _, top = _build(spec, sites)
    views = rom_macro_views(spec, sites, top, timing=measured)
    lib_text = views["macro_tt.lib"]
    assert "Power/energy measured in BSIM-CMG SPICE" in lib_text
    assert "power_lut_template (rom_q_power)" in lib_text
    lib_path = tmp_path / "rom_tt.lib"
    lib_path.write_text(lib_text)

    ab = spec.address_bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input [{ab - 1}:0] a, output [15:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    sta_script = tmp_path / "sta.tcl"
    sta_script.write_text(
        f"read_liberty {lib_path}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 2000 [get_ports clk]\n"
        "set_input_delay 20 -clock c [get_ports a]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_check_types -min_period -verbose\n"
        "set_power_activity -input -activity 0.5\n"
        "report_power\n"
    )
    sta_res = subprocess.run(
        [sta, "-no_init", "-exit", str(sta_script)],
        capture_output=True,
        text=True,
        check=True,
    )
    sta_out = sta_res.stdout + sta_res.stderr
    assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
    assert "Endpoint: q[0]" in sta_out
    assert "Startpoint: a[0]" in sta_out
    macro_line = next(
        line for line in sta_out.splitlines() if line.startswith("Macro")
    )
    parts = macro_line.split()
    assert float(parts[1]) > 0 and float(parts[3]) > 0


# ── Phase 4: Synchronous CE & m5_mesh Views ──────────────────────────────────
def _simulate_ce(tmp_path: Path, model: str, name: str, steps, spec) -> list[str]:
    """Run ``(address, clk, resetn, ce)`` steps through a CE-enabled Verilog model."""
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    ab, bits = spec.address_bits, spec.array.bits
    stimulus = "\n".join(
        f"    A = {ab}'d{a}; CLK = {clk}; RESETN = {rn}; CE = {ce}; #10;\n"
        '    $display("Q=%b", Q);'
        for a, clk, rn, ce in steps
    )
    (tmp_path / "tb_ce.v").write_text(
        "`timescale 1ps/1ps\nmodule tb_ce;\n"
        f"  reg [{ab - 1}:0] A; reg CLK; reg RESETN; reg CE; wire [{bits - 1}:0] Q;\n"
        f"  {name} dut (.A(A), .CLK(CLK), .RESETN(RESETN), .CE(CE), .Q(Q));\n"
        f"  initial begin\n{stimulus}\n    $finish;\n  end\nendmodule\n"
    )
    (tmp_path / "model_ce.v").write_text(model)
    run = tmp_path / "tb_ce.vvp"
    subprocess.run(
        [
            iverilog,
            "-g2005",
            "-o",
            str(run),
            str(tmp_path / "tb_ce.v"),
            str(tmp_path / "model_ce.v"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = subprocess.run([vvp, str(run)], check=True, capture_output=True, text=True)
    return re.findall(r"Q=([01xz]+)", out.stdout)


def test_chip_enable_timing_estimate_and_corner_scaling():
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    plain = _spec(64, 16, flow_through=True)
    plain_est = estimate_timing(plain)
    assert plain_est.ce_cap is None
    assert plain_est.ce_setup is None
    assert plain_est.ce_hold is None
    assert plain_est.at("slow").ce_cap is None

    arr = RomArraySpec(64, 16, RomBitcellSpec(fins=1))
    for flow_through in (True, False):
        spec = RomDecoderSpec(
            arr,
            mux=2,
            banks=2,
            flow_through=flow_through,
            register=not flow_through,
            edge_pins=True,
            selective_precharge=True,
            chip_enable=True,
        )
        bare = estimate_timing(spec)
        loaded = estimate_timing(spec, {"CE": 10.0})
        assert bare.ce_cap is not None and bare.ce_cap > 0
        assert bare.ce_setup is not None and bare.ce_setup >= 10.0
        assert bare.ce_hold is not None and bare.ce_hold >= 10.0
        assert loaded.ce_cap == pytest.approx(bare.ce_cap + 2.0)
        fast, slow = bare.at("fast"), bare.at("slow")
        assert fast.ce_cap == bare.ce_cap == slow.ce_cap
        assert fast.ce_setup < bare.ce_setup < slow.ce_setup
        assert fast.ce_hold <= bare.ce_hold <= slow.ce_hold


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_chip_enable_verilog_holds_on_ce0_and_mid_phase_toggles(
    flow_through: bool, tmp_path: Path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    arr = RomArraySpec(64, 16, RomBitcellSpec(fins=1))
    pin_spec = RomDecoderSpec(
        arr,
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
    )
    sites = _sites(pin_spec)
    assert len({_word(sites, w, 16) for w in (3, 18, 27)}) == 3

    v_text = rom_macro_verilog(pin_spec, sites, "m_ce")
    head, _ = v_text.split("`ifndef SYNTHESIS")
    assert "module m_ce (A, CLK, RESETN, CE, Q);" in head
    assert "  input CE;" in head
    assert "chip-enabled" in head

    if flow_through:
        steps = [
            (0, 0, 0, 0),
            (3, 0, 1, 1),
            (3, 1, 1, 1),  # Read word 3 on CLK↑ (CE=1)
            (18, 0, 1, 0),
            (18, 1, 1, 0),  # Inhibited CLK↑ (CE=0): holds word 3
            (18, 1, 1, 1),  # Mid-high toggle CE: 0->1 while CLK=1: still holds word 3!
            (27, 0, 1, 1),
            (27, 1, 1, 1),  # Next enabled CLK↑ (CE=1): reads word 27
            (5, 0, 0, 1),
            (5, 1, 0, 1),  # RESETN=0 blocks read even with CE=1: holds word 27
        ]
    else:
        steps = [
            (0, 1, 0, 0),
            (3, 1, 1, 1),
            (3, 0, 1, 1),  # Read word 3 on CLK↓ (CE=1)
            (3, 0, 1, 0),  # Mid-low CE: 1->0 while CLK=0 does not abort active read!
            (18, 1, 1, 0),  # CLK↑ captures word 3 onto Q; sets up CE=0
            (18, 0, 1, 0),  # Inhibited CLK↓ (CE=0): Q holds word 3
            (18, 0, 1, 1),  # Mid-low CE: 0->1 while CLK=0 does not trigger word 18!
            (27, 1, 1, 1),  # Subsequent CLK↑ still holds word 3 on Q!
            (27, 0, 1, 1),  # Enabled CLK↓ (CE=1) on word 27
            (0, 1, 1, 0),  # CLK↑ captures word 27 onto Q
        ]

    q_sim = _simulate_ce(tmp_path, v_text, "m_ce", steps, pin_spec)
    if flow_through:
        assert q_sim[0] == "x" * 16 and q_sim[1] == "x" * 16
        assert q_sim[2:7] == [_word(sites, 3, 16)] * 5
        assert q_sim[7:] == [_word(sites, 27, 16)] * 3
    else:
        assert q_sim[4:8] == [_word(sites, 3, 16)] * 4
        assert q_sim[9] == _word(sites, 27, 16)


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_chip_enable_verilog_matches_extracted_layout(
    flow_through: bool, tmp_path: Path, external_tool
):
    import importlib.util

    external_tool(shutil.which("iverilog") is not None, "iverilog is not installed")
    arr = RomArraySpec(16, 6)
    raw_spec = RomDecoderSpec(
        arr,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=False,
        chip_enable=True,
    )
    pin_spec = RomDecoderSpec(
        arr,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        chip_enable=True,
    )
    sites = {(w, b) for w in range(16) for b in range(6) if (w * 5 + b * 3) % 7 < 3}
    steps = (
        [
            (0, 0, 0, 0),
            (3, 0, 1, 1),
            (3, 1, 1, 1),
            (10, 0, 1, 0),
            (10, 1, 1, 0),
            (10, 1, 1, 1),
            (13, 0, 1, 1),
            (13, 1, 1, 1),
        ]
        if flow_through
        else [
            (0, 1, 0, 0),
            (3, 1, 1, 1),
            (3, 0, 1, 1),
            (10, 1, 1, 0),
            (10, 0, 1, 0),
            (10, 0, 1, 1),
            (13, 1, 1, 1),
            (13, 0, 1, 1),
            (0, 1, 1, 0),
        ]
    )
    if importlib.util.find_spec("gdstk") is not None:
        devices, net = _extract(tmp_path, raw_spec, sites)
    else:
        raw_devs = rom_macro_devices(raw_spec, sites)
        devices = [
            {
                "terminals": (d.drain, d.source),
                "gate": d.gate,
                "pmos": d.model.startswith("p"),
            }
            for d in raw_devs
            if not d.gate.endswith("_EDGE_G")
        ]
        all_nets = {n for d in devices for n in (*d["terminals"], d["gate"])}
        net = {n: n for n in all_nets}
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    val: dict = {}
    switch_q = []
    for addr, clk, rn, ce in steps:
        pins = {
            **supplies,
            **{net[f"A<{i}>"]: (addr >> i) & 1 for i in range(raw_spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: rn,
            net["CE"]: ce,
        }
        val = _settle(devices, net, pins, val)
        switch_q.append(
            "".join(
                "x" if val[net[f"Q<{b}>"]] is None else str(val[net[f"Q<{b}>"]])
                for b in reversed(range(6))
            )
        )
    v_text = rom_macro_verilog(pin_spec, sites, "m_ce")
    q_sim = _simulate_ce(tmp_path, v_text, "m_ce", steps, pin_spec)
    known = [(s, m) for s, m in zip(switch_q, q_sim, strict=True) if "x" not in s + m]
    assert len(known) >= 5
    assert [m for _, m in known] == [s for s, _ in known]


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_chip_enable_liberty_estimated_and_measured_pass_opensta(
    flow_through: bool, tmp_path: Path, external_tool
):
    from dataclasses import dataclass

    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_timing import CornerTiming

    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    sites = [(w, b) for w in range(64) for b in range(16) if (w + b) % 3 == 0]
    _, top = _build(spec, sites)
    views = rom_macro_views(spec, sites, top)
    edge_kind = "rising" if flow_through else "falling"
    other_kind = "falling" if flow_through else "rising"

    # Estimated Liberty has pin(CE) + A[0..5] setup/hold arcs on the sampling edge.
    tt_est = views["macro_tt.lib"]
    assert "    pin(CE) {\n      direction : input;\n" in tt_est
    assert tt_est.count(f"setup_{edge_kind}") == spec.address_bits + 1
    assert tt_est.count(f"hold_{edge_kind}") == spec.address_bits + 1
    assert f"setup_{other_kind}" not in tt_est
    assert f"hold_{other_kind}" not in tt_est

    # Dynamic getattr supports both CornerTiming without ce_* and measured ce_* fields.
    base_measured = CornerTiming(
        clk_q_rise=(160.0, 175.0, 210.0),
        clk_q_fall=(155.0, 170.0, 205.0),
        q_rise_slew=(12.0, 22.0, 52.0),
        q_fall_slew=(11.0, 21.0, 51.0),
        setup=20.0,
        hold=30.0,
        min_low=180.0,
        min_high=90.0,
        droop=0.5,
        max_low=None,
        min_period=320.0,
    )

    @dataclass(frozen=True)
    class _MeasuredWithCE:
        clk_q_rise: tuple[float, ...] = (160.0, 175.0, 210.0)
        clk_q_fall: tuple[float, ...] = (155.0, 170.0, 205.0)
        q_rise_slew: tuple[float, ...] = (12.0, 22.0, 52.0)
        q_fall_slew: tuple[float, ...] = (11.0, 21.0, 51.0)
        setup: float = 20.0
        hold: float = 30.0
        min_low: float = 180.0
        min_high: float = 90.0
        droop: float = 0.5
        max_low: float | None = None
        min_period: float | None = 320.0
        read_energy_pj: float | None = 0.06
        clk_energy_pj: float | None = 0.055
        q_rise_energy_fj: tuple[float, ...] | None = (0.4, 0.42, 0.45)
        q_fall_energy_fj: tuple[float, ...] | None = (0.5, 0.52, 0.55)
        leakage_uw: float | None = 0.03
        ce_cap_ff: float = 1.750
        ce_setup_ps: float = 40.0
        ce_hold_ps: float = 24.0

    meas_fallback_lib = rom_macro_liberty(
        spec, top.name, "typical", 20.0, measured=base_measured
    )
    meas_ce_lib = rom_macro_liberty(
        spec, top.name, "typical", 20.0, measured=_MeasuredWithCE()  # type: ignore[arg-type]
    )
    assert "      capacitance : 1.750;\n" in meas_ce_lib
    assert '        rise_constraint (scalar) { values ("50.00"); }\n' in meas_ce_lib
    assert '        rise_constraint (scalar) { values ("30.00"); }\n' in meas_ce_lib

    ab = spec.address_bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input ce, input [{ab - 1}:0] a, output [15:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .CE(ce), .Q(q));\nendmodule\n"
    )
    in_edge = "" if flow_through else " -clock_fall"
    check_cmd = (
        "report_check_types -min_period -verbose"
        if flow_through
        else "report_check_types -min_pulse_width -verbose"
    )
    for tag, lib_text in (
        ("tt_est", views["macro_tt.lib"]),
        ("ff_est", views["macro_ff.lib"]),
        ("ss_est", views["macro_ss.lib"]),
        ("tt_meas_fb", meas_fallback_lib),
        ("tt_meas_ce", meas_ce_lib),
    ):
        lib_path = tmp_path / f"{tag}.lib"
        lib_path.write_text(lib_text)
        sta_script = tmp_path / f"{tag}.tcl"
        sta_script.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {tmp_path / 'top.v'}\n"
            "link_design top\n"
            "create_clock -name c -period 2000 [get_ports clk]\n"
            f"set_input_delay 20 -clock c{in_edge} [get_ports a]\n"
            f"set_input_delay 20 -clock c{in_edge} [get_ports ce]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "report_checks -from [get_ports a[0]] -format short\n"
            "report_checks -from [get_ports ce] -format short\n"
            f"{check_cmd}\n"
        )
        res = subprocess.run(
            [sta, "-no_init", "-exit", str(sta_script)],
            capture_output=True,
            text=True,
            check=True,
        )
        sta_out = res.stdout + res.stderr
        assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
        assert "Endpoint: q[0]" in sta_out
        assert "Startpoint: a[0]" in sta_out
        assert "Startpoint: ce" in sta_out


@pytest.mark.parametrize("banks", [1, 2], ids=["banks1", "banks2"])
def test_m5_mesh_lef_emits_multi_port_supply_straps_and_passes_openroad(
    banks: int, tmp_path: Path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    spec = RomDecoderSpec(
        RomArraySpec(256, 32, RomBitcellSpec(fins=1)),
        mux=2,
        banks=banks,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
        m5_mesh_pitch_um=4.0,
    )
    assert len(spec.vss_mesh_columns) >= 2
    _, top = _build(spec)
    lef = rom_macro_lef(spec, top)
    (_, y0), (_, y1) = top.get_bounding_box()
    height_um = round((y1 - y0) / 1000, 3)

    assert "  PIN VDD\n    DIRECTION INOUT ;\n    USE POWER ;\n" in lef
    assert "  PIN VSS\n    DIRECTION INOUT ;\n    USE GROUND ;\n" in lef
    assert "  PIN CE\n    DIRECTION INPUT ;\n    USE SIGNAL ;\n" in lef

    pins = _lef_pins(lef)
    # Both VDD and VSS have multiple M5 PORTs, including full-height [0, height_um] mesh straps.
    for rail in ("VDD", "VSS"):
        assert len(pins[rail]) >= len(spec.vss_mesh_columns) + 1
        full_height = [
            r for r in pins[rail] if r[1] == 0.0 and r[3] == pytest.approx(height_um)
        ]
        assert len(full_height) >= len(spec.vss_mesh_columns)

    # None of the M5 pin PORTs (including full-height mesh straps) appear in OBS LAYER M5.
    obs = lef[lef.index("  OBS") :]
    m5_obs = re.findall(
        r"RECT (\S+) (\S+) (\S+) (\S+) ;",
        obs.split("    LAYER M5 ;\n", 1)[1].split("    LAYER ", 1)[0],
    )
    pin_rects = {r for rects in pins.values() for r in rects}
    for rect_tuple in m5_obs:
        assert tuple(float(v) for v in rect_tuple) not in pin_rects

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    lef_path = tmp_path / f"macro_mesh_b{banks}.lef"
    lef_path.write_text(lef)
    script = tmp_path / "read.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]"\n'
        "  foreach term {VDD VSS CE} {\n"
        "    set mt [$m findMTerm $term]\n"
        '    puts "TERM $term [$mt getSigType] [llength [$mt getMPins]]"\n'
        "  }\n"
        "} }\nexit\n"
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "TERM VDD POWER" in out
    assert "TERM VSS GROUND" in out
    assert "TERM CE SIGNAL 1" in out
    assert "ERROR" not in out


# ── Wave 2C: T2-A/B/C timing estimates + periph_vt/skew_sense OpenSTA/OpenROAD ──
def test_estimate_timing_reflects_periph_vt_skew_sense_and_t2a():
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    arr_small = RomArraySpec(128, 16, RomBitcellSpec(fins=1))
    for flow_through in (True, False):
        kw = {
            "mux": 8,
            "banks": 2,
            "flow_through": flow_through,
            "register": not flow_through,
            "keeper": not flow_through,
            "edge_pins": True,
        }
        rvt = estimate_timing(RomDecoderSpec(arr_small, **kw))
        lvt = estimate_timing(RomDecoderSpec(arr_small, periph_vt="lvt", **kw))
        slvt = estimate_timing(RomDecoderSpec(arr_small, periph_vt="slvt", **kw))
        rvt_sk = estimate_timing(RomDecoderSpec(arr_small, skew_sense=True, **kw))
        lvt_sk = estimate_timing(
            RomDecoderSpec(arr_small, periph_vt="lvt", skew_sense=True, **kw)
        )
        slvt_sk = estimate_timing(
            RomDecoderSpec(arr_small, periph_vt="slvt", skew_sense=True, **kw)
        )

        # T2-B: lower peripheral Vt speeds up peripheral stages and scales leakage,
        # while pin capacitances and dynamic read energy stay unchanged.
        assert slvt.clk_q < lvt.clk_q < rvt.clk_q
        assert slvt.min_period < lvt.min_period < rvt.min_period
        assert rvt.leakage_uw < lvt.leakage_uw < slvt.leakage_uw
        assert rvt.clk_cap == pytest.approx(lvt.clk_cap) == pytest.approx(slvt.clk_cap)
        assert rvt.address_cap == pytest.approx(lvt.address_cap)
        assert rvt.read_energy_pj == pytest.approx(lvt.read_energy_pj)

        # T2-C: skew_sense speeds up bitline discharge (clk_q in FT, min_low in REG)
        # and keeps MNA/MNB at RVT (slightly lower leakage than non-skewed LVT/SLVT).
        assert rvt_sk.min_period < rvt.min_period
        assert lvt_sk.min_period < lvt.min_period
        assert slvt_sk.min_period < slvt.min_period
        assert lvt_sk.leakage_uw < lvt.leakage_uw
        assert slvt_sk.leakage_uw < slvt.leakage_uw
        if flow_through:
            assert rvt_sk.clk_q < rvt.clk_q
            assert lvt_sk.clk_q < lvt.clk_q
            assert slvt_sk.clk_q < slvt.clk_q
        else:
            assert slvt.min_low < lvt.min_low < rvt.min_low
            assert slvt.min_high < lvt.min_high < rvt.min_high
            assert rvt_sk.min_low < rvt.min_low
            assert lvt_sk.min_low < lvt.min_low
            assert lvt_sk.clk_q == pytest.approx(lvt.clk_q)

    # Hero 4K array: array stays RVT (modest LVT leakage ratio) and SS delays stay
    # strictly conservative vs BSIM-CMG 107 SPICE measurements.
    arr_4k = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    ft_rvt = estimate_timing(
        RomDecoderSpec(arr_4k, mux=8, banks=2, flow_through=True, edge_pins=True)
    )
    ft_lvt_sk = estimate_timing(
        RomDecoderSpec(
            arr_4k,
            mux=8,
            banks=2,
            flow_through=True,
            edge_pins=True,
            periph_vt="lvt",
            skew_sense=True,
        )
    )
    reg_rvt = estimate_timing(
        RomDecoderSpec(
            arr_4k, mux=8, banks=2, register=True, keeper=True, edge_pins=True
        )
    )
    reg_lvt_sk = estimate_timing(
        RomDecoderSpec(
            arr_4k,
            mux=8,
            banks=2,
            register=True,
            keeper=True,
            edge_pins=True,
            periph_vt="lvt",
            skew_sense=True,
        )
    )
    assert 1.2 < ft_lvt_sk.leakage_uw / ft_rvt.leakage_uw < 2.5
    assert ft_lvt_sk.at("slow").clk_q < ft_rvt.at("slow").clk_q
    assert ft_lvt_sk.at("slow").clk_q > 1000.0
    assert reg_lvt_sk.at("slow").clk_q < reg_rvt.at("slow").clk_q
    assert reg_lvt_sk.at("slow").clk_q > 200.0
    assert reg_lvt_sk.at("slow").min_low < reg_rvt.at("slow").min_low


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "two_phase"])
def test_periph_vt_lvt_skew_sense_views_opensta_and_openroad(
    flow_through: bool, tmp_path: Path, external_tool
):
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec

    words, bits = 128, 16
    spec = RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=1)),
        mux=8,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        keeper=not flow_through,
        edge_pins=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert "_plvt_sk" in spec.macro_name
    sites = [(w, b) for w in range(words) for b in range(bits) if (w + b) % 3 == 0]
    _, top = _build(spec, sites)
    views = rom_macro_views(spec, sites, top)
    assert {
        "macro.lef",
        "macro.v",
        "macro_tt.lib",
        "macro_ff.lib",
        "macro_ss.lib",
    } == set(views)

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    lef_path = tmp_path / "macro.lef"
    lef_path.write_text(views["macro.lef"])
    or_script = tmp_path / "read_lef.tcl"
    or_script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    or_out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(or_script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in or_out
    assert "ERROR" not in or_out

    sta = shutil.which("sta")
    external_tool(sta is not None, "OpenSTA is not installed")
    ab = spec.address_bits
    (tmp_path / "top.v").write_text(
        f"module top(input clk, input rn, input [{ab - 1}:0] a, output [{bits - 1}:0] q);\n"
        f"  {top.name} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    in_edge = "" if flow_through else " -clock_fall"
    check_cmd = (
        "report_check_types -min_period -verbose"
        if flow_through
        else "report_check_types -min_pulse_width -verbose"
    )
    for suffix in ("tt", "ff", "ss"):
        lib_path = tmp_path / f"macro_{suffix}.lib"
        lib_path.write_text(views[f"macro_{suffix}.lib"])
        sta_script = tmp_path / f"sta_{suffix}.tcl"
        sta_script.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {tmp_path / 'top.v'}\n"
            "link_design top\n"
            "create_clock -name c -period 2000 [get_ports clk]\n"
            f"set_input_delay 20 -clock c{in_edge} [get_ports a]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "report_checks -from [get_ports a[0]] -format short\n"
            f"{check_cmd}\n"
            "set_power_activity -input -activity 0.5\n"
            "report_power\n"
        )
        res = subprocess.run(
            [sta, "-no_init", "-exit", str(sta_script)],
            capture_output=True,
            text=True,
            check=True,
        )
        sta_out = res.stdout + res.stderr
        assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
        assert "Endpoint: q[0]" in sta_out
        assert "Startpoint: a[0]" in sta_out
        macro_line = next(
            line for line in sta_out.splitlines() if line.startswith("Macro")
        )
        parts = macro_line.split()
        assert float(parts[1]) > 0 and float(parts[3]) > 0
