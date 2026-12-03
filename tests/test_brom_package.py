"""B-ROM analytical timing/power, 3-corner Liberty, packaging, safe abstract GDS,
OpenSTA (0 warnings), OpenROAD LEF, flat KLayout LVS, and gdscheck DRC parity."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from chipforge_asap7.brom import (
    BromSpec,
    ReplicaSpec,
    brom_macro_liberty,
    estimate_timing,
    read_contract,
    write_brom_package,
)
from chipforge_asap7.brom.__main__ import main as brom_cli_main
from chipforge_asap7.brom.abstract import (
    frozen_geometry_sha256,
    is_data_selector_cell,
    programming_sites,
)
from chipforge_asap7.brom.package import load_timing_report, words_from_pattern
from chipforge_asap7.layout.layers import LAYERS


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def _find_openroad() -> Path | None:
    candidate = shutil.which("openroad")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/openroad"
    return fallback if fallback.is_file() else None


def _find_tech_lef() -> Path:
    rel = Path("asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef")
    if env := os.environ.get("ASAP7_TECH_LEF"):
        return Path(env)
    repos_dir = Path(__file__).resolve().parents[2]
    for candidate in (repos_dir / rel, repos_dir / "asap7" / rel):
        if candidate.exists():
            return candidate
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


def test_estimate_timing_covers_corners_and_all_architectural_knobs():
    spec = BromSpec(64, 16, ways=4, fins=2, vt="rvt", registered_output=True)
    tt = estimate_timing(spec, corner="tt")
    ff = estimate_timing(spec, corner="ff")
    ss = estimate_timing(spec, corner="ss")

    assert tt == estimate_timing(spec, corner="typical")
    assert ff == estimate_timing(spec, corner="fast") == tt.at("ff")
    assert ss == estimate_timing(spec, corner="slow") == tt.at("slow")
    assert ss.at("tt").clk_q == pytest.approx(tt.clk_q, rel=1e-9)

    # Delay scales FF < TT < SS; dynamic energy scales SS < TT < FF (Vdd^2);
    # static leakage scales FF < TT < SS (temperature); caps stay corner-invariant.
    assert ff.clk_q < tt.clk_q < ss.clk_q
    assert ff.min_low < tt.min_low < ss.min_low
    assert ff.min_high < tt.min_high < ss.min_high
    assert ff.min_period < tt.min_period < ss.min_period
    assert tt.min_period == pytest.approx(tt.min_low + tt.min_high)
    assert ss.read_energy_pj < tt.read_energy_pj < ff.read_energy_pj
    assert ss.bit_energy_fj < tt.bit_energy_fj < ff.bit_energy_fj
    assert tt.bit_energy_fj == pytest.approx(tt.read_energy_pj * 1000.0 / spec.bits)
    assert ff.leakage_uw < tt.leakage_uw < ss.leakage_uw
    assert ff.clk_cap == tt.clk_cap == ss.clk_cap > 0
    assert ff.address_cap == tt.address_cap == ss.address_cap > 0
    assert ff.resetn_cap == tt.resetn_cap == ss.resetn_cap > 0

    # All ways in {1,2,4,8}, banks in {1,2}, fins in {1,2,3}, vt, self_timed,
    # registered_output, keeper, and replica_share produce valid positive metrics.
    for ways in (1, 2, 4, 8):
        e = estimate_timing(BromSpec(64, 16, ways=ways, registered_output=True), "tt")
        assert e.clk_q > 0 and e.min_period > 0 and e.read_energy_pj > 0 and e.leakage_uw > 0

    e_b1 = estimate_timing(BromSpec(1024, 64, ways=4, banks=1, registered_output=True), "tt")
    e_b2 = estimate_timing(BromSpec(1024, 64, ways=4, banks=2, registered_output=True), "tt")
    assert e_b2.read_energy_pj < e_b1.read_energy_pj  # halved BL cap cuts dynamic energy

    e_f1 = estimate_timing(BromSpec(64, 16, ways=4, fins=1, registered_output=True), "tt")
    e_f2 = estimate_timing(BromSpec(64, 16, ways=4, fins=2, registered_output=True), "tt")
    e_f3 = estimate_timing(BromSpec(64, 16, ways=4, fins=3, registered_output=True), "tt")
    assert e_f3.clk_q < e_f2.clk_q < e_f1.clk_q
    assert e_f1.leakage_uw < e_f2.leakage_uw < e_f3.leakage_uw

    e_k0 = estimate_timing(BromSpec(64, 16, ways=4, keeper_fins=0, registered_output=True), "tt")
    e_k1 = estimate_timing(BromSpec(64, 16, ways=4, keeper_fins=1, keeper_stack=2, registered_output=True), "tt")
    assert e_k1.min_low > e_k0.min_low and e_k1.leakage_uw > e_k0.leakage_uw

    e_st = estimate_timing(spec, "tt", self_timed=True)
    e_ck = estimate_timing(spec, "tt", self_timed=False)
    assert e_st.min_low > e_ck.min_low and e_st.leakage_uw > e_ck.leakage_uw

    e_reg = estimate_timing(spec, "tt", registered_output=True)
    e_unreg = estimate_timing(spec, "tt", registered_output=False)
    assert e_reg.clk_q < e_unreg.clk_q
    assert e_reg.clk_cap > e_unreg.clk_cap
    assert e_reg.leakage_uw > e_unreg.leakage_uw

    e_rs1 = estimate_timing(spec, "tt", replica_share=1)
    e_rs4 = estimate_timing(spec, "tt", replica_share=4)
    assert e_rs4.leakage_uw < e_rs1.leakage_uw

    with pytest.raises(ValueError, match="registered_output"):
        brom_macro_liberty(BromSpec(16, 4, registered_output=False), "tt")


def test_write_brom_package_manifest_determinism_and_data_site_only_abstract(tmp_path):
    kdb = pytest.importorskip("klayout.db")

    spec = BromSpec(32, 4, ways=4, banks=2, fins=2, registered_output=True)
    words_a = words_from_pattern(spec, "checker")
    words_b = [(w * 11 + 3) & 0xF for w in range(spec.depth)]

    pkg_a1 = tmp_path / "pkg_a1"
    pkg_a2 = tmp_path / "pkg_a2"
    pkg_b = tmp_path / "pkg_b"
    pkg_batch = tmp_path / "pkg_batch"

    assert not write_brom_package(spec, words_a, pkg_a1)
    assert not write_brom_package(spec, words_a, pkg_a2)
    assert not write_brom_package(spec, words_b, pkg_b)
    assert not write_brom_package(spec, words_b, pkg_batch, write_abstract=False)

    # 1. Deterministic GDS output (fixed _TIMESTAMP).
    assert (pkg_a1 / "macro.gds").read_bytes() == (pkg_a2 / "macro.gds").read_bytes()

    # 2. Data-site-V2/V3-stripped abstract.gds is byte-for-byte identical across images.
    assert (pkg_a1 / "abstract.gds").read_bytes() == (pkg_b / "abstract.gds").read_bytes()
    assert (pkg_a1 / "abstract.lef").read_text() == (pkg_b / "abstract.lef").read_text()

    # 3. write_abstract=False fast-path skips writing abstract files but keeps fingerprints.
    assert not (pkg_batch / "abstract.gds").exists()
    assert not (pkg_batch / "abstract.lef").exists()

    ma = json.loads((pkg_a1 / "manifest.json").read_text())
    mb = json.loads((pkg_b / "manifest.json").read_text())
    mbatch = json.loads((pkg_batch / "manifest.json").read_text())
    assert ma["top_cell"] != mb["top_cell"]
    assert ma["abstract"] == mb["abstract"] == mbatch["abstract"]
    assert ma["frozen_geometry_sha256"] == ma["abstract"]["frozen_geometry_sha256"]
    assert mb["frozen_geometry_sha256"] == ma["frozen_geometry_sha256"]
    assert mbatch["frozen_geometry_sha256"] == ma["frozen_geometry_sha256"]

    # 4. Contract, timing, power, and 3-corner Liberty manifest schema parity.
    assert ma["read"] == read_contract(spec) == {
        "contract": "two_phase",
        "latency": 1,
        "addr_hold_edge": "fall",
        "reset": {"pin": "RESETN", "active": "low"},
    }
    assert ma["artifacts"]["macro"]["liberty"] == {
        "tt": "macro_tt.lib",
        "ff": "macro_ff.lib",
        "ss": "macro_ss.lib",
    }
    for suffix in ("tt", "ff", "ss"):
        assert (pkg_a1 / f"macro_{suffix}.lib").is_file()
    for corner in ("typical", "fast", "slow"):
        tc = ma["timing"]["corners"][corner]
        assert tc["source"] == "estimate"
        assert tc["report_sha256"] is None
        for key in (
            "clk_q_ps",
            "min_low_ps",
            "min_high_ps",
            "min_period_ps",
            "setup_ps",
            "hold_ps",
        ):
            assert tc[key] > 0
        pc = ma["power"]["corners"][corner]
        assert pc["source"] == "estimated"
        assert pc["read_energy_pj"] > 0 and pc["fj_per_bit"] > 0
        assert pc["leakage_uw"] > 0 and pc["active_power_mw"] > 0

    # 5. Verify abstract.gds stripped ONLY selector-array data-site V2/V3 cuts!
    la = kdb.Layout()
    la.read(str(pkg_a1 / "macro.gds"))
    lab = kdb.Layout()
    lab.read(str(pkg_a1 / "abstract.gds"))
    sites = programming_sites(spec, ma["physical_plan"])
    v2_key = (LAYERS["V2"]["layer"], LAYERS["V2"]["datatype"])
    v3_key = (LAYERS["V3"]["layer"], LAYERS["V3"]["datatype"])
    diff_layers = set()
    for info in {*la.layer_infos(), *lab.layer_infos()}:
        key = (info.layer, info.datatype)
        reg_m = kdb.Region(la.top_cell().begin_shapes_rec(la.layer(*key)))
        reg_a = kdb.Region(lab.top_cell().begin_shapes_rec(lab.layer(*key)))
        xor = reg_m ^ reg_a
        if xor.is_empty():
            continue
        diff_layers.add(key)
        layer_name = "V2" if key == v2_key else "V3" if key == v3_key else None
        assert layer_name is not None, f"unexpected non-programming diff on {key}"
        for poly in xor.each():
            bb = poly.bbox()
            box_nm = (
                round(bb.left * la.dbu * 1000.0, 1),
                round(bb.bottom * la.dbu * 1000.0, 1),
                round(bb.right * la.dbu * 1000.0, 1),
                round(bb.top * la.dbu * 1000.0, 1),
            )
            assert box_nm in sites[layer_name], f"{layer_name} diff {box_nm} outside data sites"
    assert diff_layers and diff_layers <= {v2_key, v3_key}

    # abstract.gds must keep periphery/replica V2 and V3 shapes (never globally stripped).
    abs_v2 = kdb.Region(lab.top_cell().begin_shapes_rec(lab.layer(*v2_key)))
    abs_v3 = kdb.Region(lab.top_cell().begin_shapes_rec(lab.layer(*v3_key)))
    assert abs_v2.count() > 0 and abs_v3.count() > 0
    # And zero V2/V3 shapes in abstract.gds may sit on a data programming site.
    for layer_name, reg in (("V2", abs_v2), ("V3", abs_v3)):
        for poly in reg.each():
            bb = poly.bbox()
            box_nm = (
                round(bb.left * lab.dbu * 1000.0, 1),
                round(bb.bottom * lab.dbu * 1000.0, 1),
                round(bb.right * lab.dbu * 1000.0, 1),
                round(bb.top * lab.dbu * 1000.0, 1),
            )
            assert box_nm not in sites[layer_name], f"unstripped data {layer_name} at {box_nm}"


def test_write_brom_package_timing_report_injection(tmp_path):
    spec = BromSpec(16, 4, ways=4, fins=2, registered_output=True)
    words = words_from_pattern(spec, "checker")

    # 1. Multi-corner 1-D CornerTiming-style report JSON.
    report_1d = {
        "spec": {
            "depth": 16,
            "bits": 4,
            "ways": 4,
            "fins": 2,
            "vt": "rvt",
            "keeper_fins": 0,
            "keeper_stack": 2,
            "registered_output": True,
            "banks": 1,
        },
        "corners": {
            "typical": {
                "clk_q_rise": [85.0, 95.0, 125.0],
                "clk_q_fall": [80.0, 90.0, 118.0],
                "q_rise_slew": [10.0, 18.0, 42.0],
                "q_fall_slew": [9.0, 17.0, 40.0],
                "setup": 18.0,
                "hold": 45.0,
                "min_low": 220.0,
                "min_high": 240.0,
                "min_period": 460.0,
                "read_energy_pj": 0.042,
                "clk_energy_pj": 0.038,
                "q_rise_energy_fj": [0.35, 0.37, 0.41],
                "q_fall_energy_fj": [0.33, 0.35, 0.39],
                "leakage_uw": 0.025,
            }
        },
    }
    rep_path = tmp_path / "timing_1d.json"
    rep_path.write_text(json.dumps(report_1d, indent=2))
    loaded = load_timing_report(rep_path, spec)
    assert set(loaded) == {"typical"}

    pkg = tmp_path / "pkg_1d"
    assert not write_brom_package(spec, words, pkg, timing=rep_path)
    manifest = json.loads((pkg / "manifest.json").read_text())
    assert manifest["timing"]["report_sha256"] is not None
    assert manifest["timing"]["corners"]["typical"]["source"] == "spice"
    assert manifest["timing"]["corners"]["fast"]["source"] == "estimate"
    assert manifest["power"]["corners"]["typical"]["source"] == "measured"
    assert manifest["power"]["corners"]["typical"]["read_energy_pj"] == 0.042
    tt_lib = (pkg / "macro_tt.lib").read_text()
    assert "lu_table_template (brom_q_load)" in tt_lib
    assert "power_lut_template (brom_q_power)" in tt_lib

    # 2. Single-corner brom.liberty_characterization-style report JSON.
    report_2d = {
        "corner": "TT",
        "clk_to_q": {
            f"{s:g}:{c:g}": {"worst_ps": {"rise": 60.0 + 3 * i + 12 * j, "fall": 55.0 + 3 * i + 12 * j}}
            for i, s in enumerate((2.0, 5.0, 10.0))
            for j, c in enumerate((0.0, 1.0, 4.0))
        },
        "setup_ps_bound": 15.0,
        "hold_ps_bound": 40.0,
        "mpw_high_ps_bound": 240.0,
        "mpw_low_ps_bound": 220.0,
        "leakage_nw": 24.5,
        "input_caps_ff": {"CLK": 1.1, "RESETN": 0.2, "A[0]": 0.4},
    }
    rep2_path = tmp_path / "timing_2d.json"
    rep2_path.write_text(json.dumps(report_2d, indent=2))
    pkg2 = tmp_path / "pkg_2d"
    assert not write_brom_package(spec, words, pkg2, timing=rep2_path)
    assert "lu_table_template (brom_clkq_3x3)" in (pkg2 / "macro_tt.lib").read_text()


def test_cli_pattern_corners_and_search(tmp_path, capsys):
    # 1. --pattern + --depth + --corners
    out_pat = tmp_path / "pat_pkg"
    brom_cli_main(
        [
            "--pattern",
            "checker",
            "--depth",
            "16",
            "--word-bits",
            "4",
            "--column-mux",
            "4",
            "--self-timed",
            "--registered-output",
            "--corners",
            "tt,ss",
            "--output-dir",
            str(out_pat),
        ]
    )
    manifest = json.loads((out_pat / "manifest.json").read_text())
    assert manifest["artifacts"]["macro"]["liberty"] == {
        "tt": "macro_tt.lib",
        "ss": "macro_ss.lib",
    }
    assert (out_pat / "macro_tt.lib").is_file()
    assert (out_pat / "macro_ss.lib").is_file()
    assert not (out_pat / "macro_ff.lib").exists()

    # 2. --search stdout JSON (no --out required)
    capsys.readouterr()
    brom_cli_main(["--search", "--depth", "64", "--word-bits", "16"])
    search_json = json.loads(capsys.readouterr().out)
    assert search_json["format"] == "chipforge_asap7.brom_shape_search.v1"
    assert search_json["candidates"] and search_json["selected"]

    # 3. --search + --pattern + --out builds winning shape and writes search.json
    out_search = tmp_path / "search_pkg"
    brom_cli_main(
        [
            "--search",
            "--depth",
            "32",
            "--word-bits",
            "4",
            "--pattern",
            "checker",
            "--output-dir",
            str(out_search),
        ]
    )
    assert (out_search / "search.json").is_file()
    s_manifest = json.loads((out_search / "manifest.json").read_text())
    assert s_manifest["depth"] == 32 and s_manifest["word_bits"] == 4
    assert set(s_manifest["artifacts"]["macro"]["liberty"]) == {"tt", "ff", "ss"}


@pytest.mark.parametrize(
    "label,spec",
    [
        ("64x16_m4", BromSpec(64, 16, ways=4, banks=1, fins=2, registered_output=True)),
        ("128x16_m8_b2", BromSpec(128, 16, ways=8, banks=2, fins=2, registered_output=True)),
    ],
)
def test_opensta_zero_warnings_all_corners(label, spec, tmp_path, external_tool):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    pkg = tmp_path / label
    words = words_from_pattern(spec, "checker")
    assert not write_brom_package(
        spec, words, pkg, replica=ReplicaSpec(share=4), write_abstract=False
    )
    manifest = json.loads((pkg / "manifest.json").read_text())
    cell = manifest["top_cell"]
    ab, bits = spec.address_bits, spec.bits
    top_v = tmp_path / f"{label}_top.v"
    top_v.write_text(
        f"module top(input clk, input rn, input [{ab - 1}:0] a, output [{bits - 1}:0] q);\n"
        f"  {cell} u (.A(a), .CLK(clk), .RESETN(rn), .Q(q));\nendmodule\n"
    )
    for suffix in ("tt", "ff", "ss"):
        lib_path = pkg / f"macro_{suffix}.lib"
        tcl = tmp_path / f"{label}_{suffix}.tcl"
        tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            "create_clock -name c -period 5000 [get_ports clk]\n"
            "set_input_delay 20 -clock c -clock_fall [get_ports a]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "report_checks -from [get_ports a[0]] -format short\n"
            "report_check_types -min_pulse_width -verbose\n"
            "report_check_types -min_period -verbose\n"
            "set_power_activity -input -activity 0.5\n"
            "report_power\n"
        )
        res = subprocess.run(
            [str(sta), "-no_init", "-exit", str(tcl)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = res.stdout + res.stderr
        assert res.returncode == 0, out
        assert "Warning" not in out and "Error" not in out, f"{label} {suffix}:\n{out}"
        assert "Endpoint: q[0]" in out
        assert "Startpoint: a[0]" in out
        assert "required pulse width (low)" in out
        assert "min period" in out
        macro_line = next(line for line in out.splitlines() if line.startswith("Macro"))
        parts = macro_line.split()
        assert float(parts[1]) > 0 and float(parts[3]) > 0


@pytest.mark.parametrize(
    "depth,bits,ways,banks",
    [
        (16, 4, 1, 1),
        (16, 4, 2, 1),
        (32, 4, 4, 1),
        (64, 4, 8, 1),
        (32, 4, 4, 2),
    ],
)
def test_openroad_reads_packaged_brom_lef(depth, bits, ways, banks, tmp_path, external_tool):
    openroad = _find_openroad()
    tech_lef = _find_tech_lef()
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(tech_lef.exists(), f"no ASAP7 tech LEF at {tech_lef}")

    spec = BromSpec(depth, bits, ways=ways, banks=banks, fins=2, registered_output=True)
    pkg = tmp_path / f"m{ways}_b{banks}"
    assert not write_brom_package(spec, words_from_pattern(spec, "checker"), pkg)
    script = tmp_path / f"read_m{ways}_b{banks}.tcl"
    script.write_text(
        f"read_lef {tech_lef}\n"
        f"read_lef {pkg / 'macro.lef'}\n"
        "foreach lib [[ord::get_db] getLibs] {\n"
        "  foreach m [$lib getMasters] {\n"
        '    puts "MASTER [$m getName] [$m getType] [llength [$m getMTerms]]"\n'
        "  }\n"
        "}\n"
        "exit\n"
    )
    res = subprocess.run(
        [str(openroad), "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "[ERROR" not in out, out
    manifest = json.loads((pkg / "manifest.json").read_text())
    expected_pins = spec.address_bits + spec.bits + 4  # A, Q, CLK, RESETN, VDD, VSS
    assert f"MASTER {manifest['top_cell']} BLOCK {expected_pins}" in out, out


@pytest.mark.parametrize(
    "spec",
    [
        BromSpec(16, 4, ways=1, banks=1, fins=2, registered_output=True),
        BromSpec(32, 4, ways=4, banks=1, fins=2, registered_output=True),
        BromSpec(32, 4, ways=4, banks=2, fins=2, registered_output=True),
    ],
    ids=["16x4_m1", "32x4_m4", "32x4_m4_b2"],
)
def test_packaged_brom_flat_lvs_and_gdscheck_drc(spec, tmp_path, external_tool):
    external_tool(shutil.which("gdscheck") is not None, "gdscheck is not installed")
    external_tool(shutil.which("klayout") is not None, "klayout is not installed")

    pkg = tmp_path / f"phys_{spec.depth}x{spec.bits}_m{spec.ways}_b{spec.banks}"
    words = words_from_pattern(spec, "checker")
    failed = write_brom_package(spec, words, pkg, drc=True, lvs=True)
    manifest = json.loads((pkg / "manifest.json").read_text())
    rec = manifest["artifacts"]["macro"]
    assert not failed, rec
    assert rec["drc"] == {}
    assert rec["lvs"] == "passed"
    assert rec["missing_pins"] == []
    assert rec["extra_pins"] == []
    assert rec["renamed_pins"] == []
    assert manifest["frozen_geometry_sha256"] == manifest["abstract"]["frozen_geometry_sha256"]


def test_frozen_geometry_negative_periphery_v2_v3_on_dual_bank():
    from copy import deepcopy

    pytest.importorskip("gdspy")
    from chipforge_asap7.brom import build_macro, self_timed_macro_circuit
    from chipforge_asap7.devices.rowcell import box

    spec = BromSpec(32, 4, ways=4, banks=2, fins=2, registered_output=True)
    top_a = build_macro(self_timed_macro_circuit(spec, words_from_pattern(spec, "none")))
    top_b = build_macro(self_timed_macro_circuit(spec, words_from_pattern(spec, "checker")))
    base = frozen_geometry_sha256(top_a, spec=spec)
    # Data-word change across both banks keeps frozen_geometry_sha256 identical.
    assert frozen_geometry_sha256(top_b, spec=spec) == base

    # Periphery V2/V3 edit changes frozen_geometry_sha256.
    edit_v2 = deepcopy(top_a)
    box(edit_v2, "V2", 300, 300, 318, 318)
    assert frozen_geometry_sha256(edit_v2, spec=spec) != base

    edit_v3 = deepcopy(top_a)
    box(edit_v3, "V3", 300, 300, 318, 324)
    assert frozen_geometry_sha256(edit_v3, spec=spec) != base

    # Data selector cells are detected across both top and bottom banks (4 halves).
    data_cells = [
        is_data_selector_cell(ref.ref_cell.name)
        for ref in top_a.references
        if is_data_selector_cell(ref.ref_cell.name) is not None
    ]
    assert set(data_cells) == {"L", "R", "bot_L", "bot_R"}
