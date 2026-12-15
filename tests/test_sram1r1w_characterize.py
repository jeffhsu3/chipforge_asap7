"""Unit, gdstk-equivalence, reduced-vs-full SPICE accuracy, and OpenSTA tests for
:mod:`chipforge_asap7.sram1r1w.characterize`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chipforge_asap7.devices.spice import _osdi_command_path
from chipforge_asap7.sram1r1w.characterize import (
    Cycle,
    _cdl_to_osdi,
    _node,
    _write_models,
    characterize_macro,
    column_cdl,
    default_io_specs,
    estimated_area_um2,
    full_macro_cdl,
    measure_leakage,
    reduced_macro_netlist,
    resolve_corner,
    resolve_osdi,
    run_full_reference_cycles,
    run_reduced_cycles,
)
from chipforge_asap7.sram1r1w.column import ColumnSpec
from chipforge_asap7.sram1r1w.macro_bench import idle_state, initial_bit
from chipforge_asap7.sram1r1w.periphery import MacroSpec, macro_pins
from chipforge_asap7.sram1r1w.views import macro_liberty
from chipforge_asap7.sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    load_sram_timing_report,
    save_sram_timing_report,
)


def _find_openfinram_gds_dir() -> Path | None:
    from chipforge_asap7.sram1r1w.cells import LIBRARIES, default_gds_dir

    cand = default_gds_dir()
    if all((cand / f"{name}.gds").is_file() for name in LIBRARIES):
        return cand
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        repos_parent = Path(common).resolve().parents[1]
        cand2 = repos_parent / "OpenFinRAM" / "tech" / "gds"
        if all((cand2 / f"{name}.gds").is_file() for name in LIBRARIES):
            return cand2
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return None


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def _run_sta(sta: Path, script: Path) -> str:
    res = subprocess.run(
        [str(sta), "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Warning" not in out and "Error" not in out, out
    return out


def _parse_macro_power(stdout: str) -> tuple[float, float, float, float]:
    line = next(ln for ln in stdout.splitlines() if ln.startswith("Macro"))
    parts = line.split()
    return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])


def _full_dc_op_leakage_nw(spec: MacroSpec, corner: str, osdi: Path, out: Path) -> float:
    """Reference unreduced standby leakage of ``full_macro_cdl(spec)`` (nW).

    Uses ``.ic`` digital initialization (preventing bistable SR-latch
    metastability that raw DC ``.op`` hits on symmetric cross-coupled NAND
    output/controller latches), split grounded rails across control band,
    wordline slices, and individual columns (eliminating monolithic single-rail
    KCL stopping residual), and KLU transient settling out to 100 us so
    ``C * dV/dt`` is identically zero.
    """
    _, c_rom = resolve_corner(corner)
    netlist, models = _cdl_to_osdi(full_macro_cdl(spec))
    vdd = c_rom.vdd
    extra_rails = ["vdd_wl", *(f"vdd_{b}" for b in range(spec.bits)), "vdd_r"]
    rewritten: list[str] = []
    in_top = False
    for ln in netlist.splitlines():
        toks = ln.split()
        if toks and toks[0].upper() == ".SUBCKT" and toks[1].lower() == spec.name:
            in_top = True
            rewritten.append(ln + " " + " ".join(extra_rails))
            continue
        if in_top and toks and toks[0].upper() == ".ENDS":
            in_top = False
            rewritten.append(ln)
            continue
        if in_top and toks:
            t0 = toks[0].lower()
            if t0.startswith("xbit"):
                toks[-3] = f"vdd_{int(t0[4:])}"
                ln = " ".join(toks)
            elif t0 == "xreplica":
                toks[-3] = "vdd_r"
                ln = " ".join(toks)
            elif t0.startswith(("nww", "nrw")):
                for idx in (1, 2, 3, 4):
                    if toks[idx] == "vdd":
                        toks[idx] = "vdd_wl"
                ln = " ".join(toks)
        rewritten.append(ln)

    terms = [
        "vdd"
        if p in ("VDD", "WEB", "REB")
        else ("0" if p in ("VSS", "CLK") or p.startswith(("WADDR", "RADDR", "DIN")) else _node(p))
        for p in macro_pins(spec)
    ]
    out.mkdir(parents=True, exist_ok=True)
    _write_models(out, c_rom, models)
    deck = [
        f"* unreduced standby leakage {spec.name} ({corner})",
        ".include models.pm",
        f".temp {c_rom.temperature_c:g}",
        ".options reltol=1e-3 abstol=1e-14 vntol=1e-6 chgtol=1e-16 rshunt=1e15 gmin=1e-14 klu",
        f"Vsupply vdd 0 {vdd:g}",
        *(f"V_{r} {r} 0 {vdd:g}" for r in extra_rails),
        "\n".join(rewritten),
        f"Xm {' '.join(terms)} {' '.join(extra_rails)} {spec.name}",
        *(f".ic v({n})={lvl * vdd:g}" for n, lvl in idle_state(spec).items()),
        *(
            f".ic v(xm.xbit{b}.xcell_{a & 3}_{a >> 2}.qb)={(1 - initial_bit(a, b)) * vdd:g}"
            for a in range(spec.words)
            for b in range(spec.bits)
        ),
        *(
            f".ic v(xm.xreplica.xcell_{a & 3}_{a >> 2}.qb)=0"
            for a in range(spec.words)
            if (a & 3) != 0
        ),
        ".ic v(xm.xreplica.xread.ol_y2)=0",
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "tran 10u 100u",
        "meas tran ip avg i(vsupply) from=50u to=100u",
        *(f"meas tran i_{r} avg i(v_{r}) from=50u to=100u" for r in extra_rails),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    sp_path = out / "full_leak.sp"
    sp_path.write_text("\n".join(deck))
    ngspice = shutil.which("ngspice")
    assert ngspice is not None
    res = subprocess.run(
        [ngspice, "-b", sp_path.name],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    combined = res.stdout + res.stderr
    tot_nw = 0.0
    for key in ("ip", *(f"i_{r}" for r in extra_rails)):
        m = re.search(rf"^\s*{key}\s*=\s*([+-]?[0-9.eE+-]+)", combined, re.MULTILINE)
        assert m is not None, combined[-400:]
        tot_nw += -float(m.group(1)) * vdd * 1e9
    return tot_nw


# ── 1. Exact gdstk-Free Netlist Equivalence ──────────────────────────────────


def test_gdstk_free_io_and_column_netlist_exact_equivalence():
    """Verify exact transistor-for-transistor identity against ``gdstk`` ``column_netlist``."""
    pytest.importorskip("gdstk")
    from chipforge_asap7.sram1r1w.cells import load_cell_library
    from chipforge_asap7.sram1r1w.column import column_netlist, io_specs
    from chipforge_asap7.sram1r1w.periphery import macro_cdl

    gds_dir = _find_openfinram_gds_dir()
    if gds_dir is None:
        pytest.skip("OpenFinRAM 8T cell libraries are not available")

    cells = load_cell_library(gds_dir)
    assert default_io_specs() == io_specs(cells)

    for wl in (16, 32):
        for rep in (None, 0):
            cs = ColumnSpec(wl, replica_row=rep)
            assert column_cdl(cs) == column_netlist(cells, cs)

    for wl, bits in ((16, 2), (16, 4), (32, 28)):
        spec = MacroSpec(wl, bits)
        assert full_macro_cdl(spec) == macro_cdl(spec, cells)


# ── 2. Reduced Netlist Structure, Topology & Scaling ─────────────────────────


@pytest.mark.parametrize(
    ("wl", "bits", "exp_far", "exp_half"),
    [(16, 2, 1, "L"), (16, 4, 1, "U"), (32, 16, 7, "U"), (32, 28, 13, "U")],
)
def test_reduced_netlist_topology_and_dual_rails(
    wl: int, bits: int, exp_far: int, exp_half: str
):
    spec = MacroSpec(wl, bits)
    red_rc = reduced_macro_netlist(spec, wire_rc=True)
    red_bench = reduced_macro_netlist(spec, wire_rc=False)

    for red, exp_wm in ((red_rc, "rc"), (red_bench, "bench")):
        assert red.wire_model == exp_wm
        assert red.bit0 == 0
        assert red.bit_far == exp_far
        assert red.far_half == exp_half
        assert red.active_slots == (0, 1, wl - 1)
        assert red.models == {"nmos_rvt", "pmos_rvt", "nmos_sram", "pmos_sram"}
        assert {"vdd_p", "vdd_c", "vss"} <= set(red.pins)
        assert f"din_{exp_far}" in red.pins and f"dout_{exp_far}" in red.pins
        assert "Xbit0 " in red.spice_text
        assert "Xbit_far " in red.spice_text
        assert "Xreplica " in red.spice_text
        assert red.reduced_devices < red.full_devices

    assert red_rc.rc_elements > red_bench.rc_elements
    if (wl, bits) == (32, 28):
        assert red_rc.reduction_pct > 90.0
        # 2-track parallel M5 sae riser halves R and doubles C vs single-track M5 wrena.
        r_sae = float(re.search(r"Rsae_ul0\s+\S+\s+\S+\s+([0-9.]+)", red_rc.spice_text)[1])
        r_wrena = float(re.search(r"Rwrena_ul0\s+\S+\s+\S+\s+([0-9.]+)", red_rc.spice_text)[1])
        c_sae = float(re.search(r"Csae_ul0_a\s+\S+\s+\S+\s+([0-9.]+)f", red_rc.spice_text)[1])
        c_wrena = float(re.search(r"Cwrena_ul0_a\s+\S+\s+\S+\s+([0-9.]+)f", red_rc.spice_text)[1])
        assert r_sae == pytest.approx(r_wrena / 2.0, rel=1e-3)
        assert c_sae == pytest.approx(c_wrena * 2.0, rel=1e-3)
        # Tapered SN -> SAMPLE intermediate nodes are initialized in idle_state.
        st = idle_state(spec)
        assert st["xm.cr_sample_t0"] == 0 and st["xm.cr_sample_t1"] == 1

    with pytest.raises(ValueError, match="active_slots"):
        reduced_macro_netlist(spec, active_slots=(wl,))
    with pytest.raises(ValueError, match="wire_model"):
        reduced_macro_netlist(spec, wire_model="invalid")  # type: ignore[arg-type]


# ── 3. Reduced-vs-Full Accuracy Gate (<= 5%) ─────────────────────────────────


@pytest.mark.parametrize(("wl", "bits", "corner"), [(16, 2, "tt"), (16, 2, "ss"), (16, 4, "tt")])
def test_reduced_vs_full_accuracy_within_5pct(
    wl: int, bits: int, corner: str, tmp_path: Path, external_tool
):
    """Apples-to-apples reduced-vs-full SPICE accuracy gate (<= 5%) on clk_q,
    write margin, read/write/rw energy, and DC standby leakage."""
    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    osdi = resolve_osdi(tmp_path)
    spec = MacroSpec(wl, bits)
    _, c_rom = resolve_corner(corner)
    period_ps = 2000.0 if corner == "ss" else 1500.0

    # Alternating bit pattern across all bits so 2-column scaling matches 4-bit words cleanly.
    d_a = sum(((b + 1) & 1) << b for b in range(bits))  # 0b...0101
    d_b = sum((b & 1) << b for b in range(bits))  # 0b...1010
    cycles = (
        Cycle(write=5, data=d_b, read=12),  # simultaneous R+W
        Cycle(write=63, data=d_a, read=5),  # simultaneous R+W reading previous write
        Cycle(read=63),  # dedicated read
        Cycle(write=5, data=d_a),  # dedicated write
    )

    red_res = run_reduced_cycles(
        spec, corner, osdi, tmp_path / "red", cycles, period_ps=period_ps, wire_model="bench"
    )
    full_res = run_full_reference_cycles(
        spec, corner, osdi, tmp_path / "full", cycles, period_ps=period_ps
    )
    assert red_res["passed"], red_res
    assert full_res["passed"], full_res

    assert red_res["clk_q_max_ps"] == pytest.approx(full_res["clk_q_max_ps"], rel=0.05)
    assert red_res["min_write_margin_ps"] == pytest.approx(full_res["min_write_margin_ps"], rel=0.05)
    for idx, label in ((0, "rw0"), (1, "rw1"), (2, "read"), (3, "write")):
        assert red_res["cycle_energies_pj"][idx] == pytest.approx(
            full_res["cycle_energies_pj"][idx], rel=0.05
        ), (label, red_res["cycle_energies_pj"][idx], full_res["cycle_energies_pj"][idx])

    lk_red = measure_leakage(spec, c_rom, osdi, tmp_path / "lk_red")
    lk_full = _full_dc_op_leakage_nw(spec, corner, osdi, tmp_path / "lk_full")
    assert lk_red.total_nw == pytest.approx(lk_full, rel=0.05)


# ── 4. Full 3-Corner SPICE Characterization -> JSON -> Liberty -> OpenSTA ────


def test_characterize_macro_64x4_3corner_roundtrip_and_opensta(
    tmp_path: Path, external_tool
):
    """End-to-end 3-corner BSIM-CMG 107 SPICE characterization of ``sram1r1w_64x4``
    -> ``sram_timing.v1`` JSON round-trip -> Liberty -> real OpenSTA signoff."""
    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    spec = MacroSpec(16, 4)
    osdi = resolve_osdi(tmp_path)
    timings = characterize_macro(
        spec,
        corners=("tt", "ff", "ss"),
        osdi=osdi,
        out=tmp_path / "spice",
        wire_rc=True,
        resolution=5.0,
        jobs=8,
    )
    assert set(timings) == {"tt", "ff", "ss"}

    # Corner monotonicity: ff < tt < ss for delay, min_period, leakage; ss < tt < ff for energy.
    assert timings["ff"].nominal_clk_q_ps < timings["tt"].nominal_clk_q_ps < timings["ss"].nominal_clk_q_ps
    assert timings["ff"].min_period_ps < timings["tt"].min_period_ps < timings["ss"].min_period_ps
    assert timings["ff"].leakage_nw < timings["tt"].leakage_nw < timings["ss"].leakage_nw
    for mode in ("idle", "read", "write", "rw"):
        assert timings["ss"].mode_energy_pj[mode] < timings["tt"].mode_energy_pj[mode] < timings["ff"].mode_energy_pj[mode]

    for c_key, ct in timings.items():
        assert ct.source == "spice"
        assert ct.slews_ps == INDEX_SLEWS_PS
        assert ct.loads_ff == INDEX_LOADS_FF
        assert set(ct.input_caps_ff) == {"CLK", "WEB", "REB", "WADDR", "RADDR", "DIN"}
        assert set(ct.setup_ps) == {"WEB", "REB", "WADDR", "RADDR", "DIN"}
        assert set(ct.hold_ps) == {"WEB", "REB", "WADDR", "RADDR", "DIN"}
        m = ct.mode_energy_pj
        assert 0.0 < m["idle"] < m["read"] < m["write"] < m["rw"], (c_key, m)
        assert ct.dout_toggle_fj > 0.0
        assert ct.min_pulse_width_high_ps + ct.min_pulse_width_low_ps < ct.min_period_ps
        # Output delay & transition must increase strictly with output load capacitance.
        for tbl in (ct.clk_q_rise, ct.clk_q_fall, ct.slew_rise, ct.slew_fall):
            assert len(tbl) == 3 and all(len(row) == 4 for row in tbl)
            for row in tbl:
                assert all(row[i] < row[i + 1] for i in range(3)), (c_key, row)

    # Save & reload JSON report round-trip.
    report_path = save_sram_timing_report(
        tmp_path / f"{spec.name}_timing.json",
        cell_name=spec.name,
        family="sram1r1w",
        words=spec.words,
        bits=spec.bits,
        corners=timings,
    )
    loaded = load_sram_timing_report(report_path, expected_cell=spec.name)
    assert set(loaded) == {"tt", "ff", "ss"}

    # Render Liberty and verify in real OpenSTA (0 warnings, 0 errors, exact power & timing).
    area = estimated_area_um2(spec)
    ab = spec.address_bits
    top_v = tmp_path / "top.v"
    top_v.write_text(
        f"module top(input clk, input web, input reb, input [{ab - 1}:0] waddr, "
        f"input [{ab - 1}:0] raddr, input [{spec.bits - 1}:0] din, output [{spec.bits - 1}:0] dout);\n"
        f"  {spec.name} u (.CLK(clk), .WEB(web), .WADDR(waddr), .DIN(din), "
        ".REB(reb), .RADDR(raddr), .DOUT(dout));\n"
        "endmodule\n"
    )
    period_ps = 2000.0
    freq_hz = 1e12 / period_ps

    for c_key in ("ff", "tt", "ss"):
        ct = loaded[c_key]
        lib_text = macro_liberty(spec, c_key, area, timing=ct)
        assert "SIMULATED (BSIM-CMG 107 SPICE)" in lib_text
        lib_path = tmp_path / f"{spec.name}_{c_key}.lib"
        lib_path.write_text(lib_text)

        timing_tcl = tmp_path / f"timing_{c_key}.tcl"
        timing_tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
            "set_clock_transition 25.0 [get_clocks c]\n"
            "set_input_delay 100 -clock c [get_ports {web reb waddr* raddr* din*}]\n"
            "set_output_delay 100 -clock c [get_ports dout*]\n"
            "set_load 2.0 [get_ports dout*]\n"
            "report_checks -path_delay max -to [get_ports dout[0]] -format short\n"
            "report_checks -path_delay max -from [get_ports raddr[0]] -format short\n"
            "report_checks -path_delay min -from [get_ports waddr[0]] -format short\n"
            "report_check_types -min_pulse_width -min_period -max_capacitance -max_slew -verbose\n"
        )
        out = _run_sta(sta, timing_tcl)
        assert "Endpoint: dout[0]" in out
        assert "required pulse width" in out
        assert "min period" in out
        assert "slack (MET)" in out

        mode_w: dict[str, float] = {}
        for mode, reb_duty, web_duty in (
            ("idle", 1.0, 1.0),
            ("read", 0.0, 1.0),
            ("write", 1.0, 0.0),
            ("rw", 0.0, 0.0),
        ):
            pwr_tcl = tmp_path / f"pwr_{c_key}_{mode}.tcl"
            pwr_tcl.write_text(
                f"read_liberty {lib_path}\n"
                f"read_verilog {top_v}\n"
                "link_design top\n"
                f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
                "set_clock_transition 25.0 [get_clocks c]\n"
                "set_load 2.0 [get_ports dout*]\n"
                f"set_power_activity -input_ports {{reb}} -activity 0.0 -duty {reb_duty}\n"
                f"set_power_activity -input_ports {{web}} -activity 0.0 -duty {web_duty}\n"
                "report_power -digits 6\n"
            )
            p_out = _run_sta(sta, pwr_tcl)
            int_w, _, leak_w, _ = _parse_macro_power(p_out)
            assert leak_w == pytest.approx(ct.leakage_nw * 1e-9, rel=0.01)
            assert int_w == pytest.approx(ct.mode_energy_pj[mode] * 1e-12 * freq_hz, rel=0.01)
            mode_w[mode] = int_w
        assert 0.0 < mode_w["idle"] < mode_w["read"] < mode_w["write"] < mode_w["rw"]


def test_cli_main_writes_report_and_liberty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI ``main()`` writes ``sram_timing.v1`` JSON + optional ``.lib`` files cleanly."""
    from chipforge_asap7.sram1r1w import characterize as char_mod
    from chipforge_asap7.sram1r1w.views import estimate_timing

    called: dict[str, object] = {}

    def _fake_char(spec: MacroSpec, *, corners, osdi, out, wire_model, resolution, jobs):
        called["spec"] = spec
        called["corners"] = tuple(corners)
        called["wire_model"] = wire_model
        return {c: estimate_timing(spec, c) for c in corners}

    fake_osdi = tmp_path / "fake.osdi"
    fake_osdi.write_bytes(b"osdi-stub")
    monkeypatch.setattr(char_mod, "characterize_macro", _fake_char)
    monkeypatch.setattr(char_mod, "resolve_osdi", lambda _d=None: fake_osdi)

    out_dir = tmp_path / "cli_out"
    rc = char_mod.main(
        [
            "--wordlines",
            "32",
            "--bits",
            "28",
            "--corners",
            "tt",
            "ff",
            "--wire-model",
            "bench",
            "--control-fingers",
            "8",
            "--read-delay",
            "11",
            "--out",
            str(out_dir),
            "--write-lib",
        ]
    )
    assert rc == 0
    assert called["spec"] == MacroSpec(32, 28, control_fingers=8, read_delay=11)
    assert called["corners"] == ("tt", "ff")
    assert called["wire_model"] == "bench"
    report = out_dir / "sram1r1w_128x28_timing.json"
    assert report.is_file()
    assert (out_dir / "sram1r1w_128x28_tt.lib").is_file()
    assert (out_dir / "sram1r1w_128x28_ff.lib").is_file()
    loaded = load_sram_timing_report(report, expected_cell="sram1r1w_128x28")
    assert set(loaded) == {"tt", "ff"}


@pytest.mark.parametrize("wordlines", [16, 32])
def test_default_28_bit_rc_passes_reads_and_writes_all_three_corners(
    tmp_path: Path, external_tool, wordlines: int
):
    """Both 28-bit depths pass simultaneous R+W
    under ``wire_model="rc"`` across ``FF``, ``TT``, and ``SS`` with ``sae_far >= 75% VDD``,
    positive far-column write margin, and zero ``FF`` ``DL<far>`` latch deadlocks."""
    from concurrent.futures import ThreadPoolExecutor

    from chipforge_asap7.sram1r1w.characterize import (
        _cycle_stimulus_reduced,
        _data_word,
        _init_cells_standard,
        _render_reduced_body,
        _run_transient_deck,
        _wwl_col_node,
    )

    external_tool(shutil.which("ngspice") is not None, "ngspice is not installed")
    osdi = resolve_osdi(tmp_path)
    spec = MacroSpec(wordlines, 28)
    assert (
        spec.write_delay,
        spec.read_delay,
        spec.control_fingers,
        spec.sae_fingers,
        spec.sae_m5_tracks,
    ) == (39, 9, 8, (3, 7, 17), 2)
    red = reduced_macro_netlist(spec, wire_model="rc")
    w_slot = spec.wordlines - 1
    w_addr = w_slot * 4 + 2
    cycles = (
        Cycle(write=w_addr, data=_data_word(red, 0, 1), read=0),
        Cycle(write=w_addr, data=_data_word(red, 1, 0), read=1),
    )
    wwl_far = _wwl_col_node(red, "xbit_far", w_slot)
    cq = f"xm.xbit_far.xcell_2_{w_slot}.q"
    cqb = f"xm.xbit_far.xcell_2_{w_slot}.qb"

    def _run_corner(ck: str) -> tuple[str, float, float, float]:
        _, c_rom = resolve_corner(ck)
        vdd = c_rom.vdd
        per = 1600.0 if ck == "ss" else (1100.0 if ck == "tt" else 950.0)
        steps, edges, _ = _cycle_stimulus_reduced(red, cycles, period_ps=per, first_edge_ps=140.0)
        stop_ps = edges[1] + 0.90 * per
        body = _render_reduced_body(red, c_rom, steps, _init_cells_standard(red), load_ff=2.0)
        wf = _run_transient_deck(
            deck_body=body,
            models=red.models,
            corner=c_rom,
            osdi=osdi,
            out=tmp_path / ck,
            watch=("clk", "xm.sae", "xm.sae_ufar", f"dout_{red.bit0}", f"dout_{red.bit_far}", wwl_far, cq, cqb),
            stop_ps=stop_ps,
            max_step_ps=4.0,
            tag=f"hero{spec.words}x28_{ck}",
        )
        e0, c0_end = edges[0], edges[1] - 10.0
        e1, c1_end = edges[1], stop_ps - 10.0
        assert wf.at(f"dout_{red.bit_far}", c0_end) > 0.8 * vdd, ck
        assert wf.at(f"dout_{red.bit_far}", c1_end) < 0.2 * vdd, ck
        assert wf.at(cq, c0_end) > wf.at(cqb, c0_end), f"{ck} 0->1 write failed"
        assert wf.at(cq, c1_end) < wf.at(cqb, c1_end), f"{ck} 1->0 write failed"

        sae_far = float(wf.traces["xm.sae_ufar"].max())
        assert sae_far >= 0.75 * vdd, (ck, sae_far, vdd)

        clk0 = wf.crossing("clk", e0 - 5.0, e0 + 40.0, rising=True)
        r50 = wf.crossing(f"dout_{red.bit_far}", e0, c0_end, rising=True)
        assert clk0 is not None and r50 is not None

        margins = []
        for e, end in ((e0, c0_end), (e1, c1_end)):
            wl_r = wf.crossing(wwl_far, e, end, rising=True)
            wl_f = wf.crossing(wwl_far, wl_r, end, rising=False) if wl_r else None
            flips = wf.zero_crossings(wf.traces[cq] - wf.traces[cqb], e, end)
            assert wl_f is not None and len(flips) > 0
            margins.append(float(wl_f - flips[-1]))
        assert min(margins) > 15.0, (ck, margins)
        return ck, sae_far / vdd, float(r50 - clk0), min(margins)

    with ThreadPoolExecutor(max_workers=3) as pool:
        res = {ck: (pct, cq_ps, wm) for ck, pct, cq_ps, wm in pool.map(_run_corner, ("ff", "tt", "ss"))}

    assert res["ff"][1] < res["tt"][1] < res["ss"][1]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("corner", "wordlines", "bits"),
    [("ff", 256, 32), ("ss", 256, 32), ("ff", 256, 64), ("ss", 256, 64)],
)
def test_extended_width_and_depth_rc_maximum_wires_pass_500mhz(
    tmp_path: Path, external_tool, corner: str, wordlines: int, bits: int
):
    """1024x32 and 1024x64 close 500 MHz read/write under ASAP7_WIRE_CORNER=maximum."""
    external_tool(shutil.which("ngspice") is not None, "ngspice is required")
    osdi = resolve_osdi(Path(__file__).resolve().parents[1] / "build" / "osdi_cache")
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["ASAP7_WIRE_CORNER"] = "maximum"
    env["BSIMCMG107_OSDI"] = str(osdi)
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_py}" if prev_py else str(src_dir)

    script = (
        "import json\n"
        "from pathlib import Path\n"
        "from chipforge_asap7.sram1r1w.characterize import (\n"
        "    Cycle, resolve_osdi, run_reduced_cycles,\n"
        ")\n"
        "from chipforge_asap7.sram1r1w.periphery import MacroSpec\n"
        "from chipforge_asap7.sram1r1w.views import estimate_timing\n"
        f"spec = MacroSpec({wordlines}, {bits})\n"
        "ones = (1 << spec.bits) - 1\n"
        "last = spec.words - 1\n"
        "cycles = (\n"
        "    Cycle(write=0, data=ones),\n"
        "    Cycle(read=0),\n"
        "    Cycle(write=0, data=0),\n"
        "    Cycle(read=0),\n"
        "    Cycle(write=last, data=ones, read=1),\n"
        "    Cycle(write=1, data=0, read=last),\n"
        ")\n"
        f"res = run_reduced_cycles(spec, {corner!r}, resolve_osdi(), Path({str(tmp_path)!r}),\n"
        "                         cycles, period_ps=2000.0, load_ff=2.0, wire_model='rc', timeout_s=1200.0)\n"
        "payload = {\n"
        "    'passed': res['passed'],\n"
        "    'clk_q_max_ps': res['clk_q_max_ps'],\n"
        "    'min_write_margin_ps': res['min_write_margin_ps'],\n"
        "    'ss_liberty_nom_ps': estimate_timing(spec, 'ss').nominal_clk_q_ps,\n"
        "}\n"
        "print('__RESULT__' + json.dumps(payload))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=1250,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    marker = next(ln for ln in done.stdout.splitlines() if ln.startswith("__RESULT__"))
    data = json.loads(marker.removeprefix("__RESULT__"))
    assert data["passed"]
    assert data["min_write_margin_ps"] > 20.0
    if corner == "ss":
        assert data["clk_q_max_ps"] < data["ss_liberty_nom_ps"]


def test_benches_stretch_past_128_words_to_cover_the_minimum_period():
    """The benches' periods were set at 128 words.  A deeper or wider macro
    stretches them by its estimated minimum period over 128x28's, so its
    accesses fit; macros of 128 words up to 28 bits keep them as they were."""
    from chipforge_asap7.sram1r1w.characterize import _bench_stretch
    from chipforge_asap7.sram1r1w.periphery import MAX_BITS_BY_WORDS
    from chipforge_asap7.sram1r1w.views import estimate_timing

    # measure_setup_hold's two-cycle period at 128 words, the shortest bench cycle.
    for corner, short, period_ps in (("fast", "ff", 620.0), ("typical", "tt", 740.0), ("slow", "ss", 1100.0)):
        last = 0.0
        for words, max_bits in MAX_BITS_BY_WORDS.items():
            for bits in sorted({2, min(28, max_bits), max_bits}):
                spec = MacroSpec(words // 4, bits)
                stretch = _bench_stretch(spec, corner)
                if words <= 128 and bits <= 28:
                    assert stretch == 1.0, (spec.name, corner)
                assert period_ps * stretch >= estimate_timing(spec, short).min_period_ps, (spec.name, corner)
            assert stretch >= last, (spec.name, corner)
            last = stretch
        assert last > 2.0, corner  # 1024x64
