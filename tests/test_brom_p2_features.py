"""Phase P2B-1 B-ROM feature verification: over-array m5_mesh + multi-PORT LEF,
multi-Vt periphery (periph_vt), synchronous CE, edge_flow_through read mode,
and way-gated selective_precharge.

Verifies switch-level logic, Icarus Verilog equivalence, check_rom_liberty,
OpenSTA (0 warnings/errors across tt/ff/ss), OpenROAD multi-PORT LEF loading,
gdscheck DRC={}, and flat KLayout LVS=matched across 16x4 m1, 64x16 m4, and
64x16 m4 b2 (including combined feature stacks).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_brom import settle

from chipforge_asap7.brom import (
    BromSpec,
    ReplicaSpec,
    brom_macro_liberty,
    build_macro,
    estimate_timing,
    macro_circuit,
    read_contract,
    self_timed_macro_circuit,
    spec_feature_tags,
    write_brom_package,
)
from chipforge_asap7.brom.__main__ import main as brom_cli_main
from chipforge_asap7.brom.abstract import frozen_geometry_sha256
from chipforge_asap7.brom.dense_macro import dense_macro_layout
from chipforge_asap7.brom.package import words_from_pattern
from chipforge_asap7.brom.views import macro_verilog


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
    host = Path("/home/jeff/iv4/repos/asap7") / rel
    if host.exists():
        return host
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
    return host


def _pin_ports_from_lef(lef: str, pin: str) -> list[tuple[str, tuple[float, float, float, float]]]:
    match = re.search(rf"  PIN {re.escape(pin)}\n(.*?)  END {re.escape(pin)}\n", lef, re.DOTALL)
    assert match is not None, f"PIN {pin} missing from LEF"
    body = match.group(1)
    ports: list[tuple[str, tuple[float, float, float, float]]] = []
    for port_body in re.findall(r"    PORT\n(.*?)    END\n", body, re.DOTALL):
        layer_m = re.search(r"LAYER (\S+) ;", port_body)
        assert layer_m is not None
        for r in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", port_body):
            ports.append((layer_m.group(1), tuple(float(v) for v in r)))
    return ports


def test_p2_spec_validation_and_backwards_compatibility():
    default = BromSpec(16, 4, ways=1, banks=1, registered_output=True)
    assert default.periph_vt is None
    assert default.effective_periph_vt == "rvt"
    assert default.chip_enable is False
    assert default.read_mode == "two_phase"
    assert default.selective_precharge is False
    assert default.m5_mesh is False
    assert default.m5_mesh_pitch_um == 10.0
    assert spec_feature_tags(default) == ""
    assert read_contract(default) == {
        "contract": "two_phase",
        "latency": 1,
        "addr_hold_edge": "fall",
        "reset": {"pin": "RESETN", "active": "low"},
    }

    with pytest.raises(ValueError, match="read_mode"):
        BromSpec(16, 4, read_mode="invalid")
    with pytest.raises(ValueError, match="edge_flow_through"):
        BromSpec(16, 4, read_mode="edge_flow_through", registered_output=True)
    with pytest.raises(ValueError, match="ways > 1"):
        BromSpec(16, 4, ways=1, selective_precharge=True)
    with pytest.raises(ValueError, match="m5_mesh_pitch_um"):
        BromSpec(16, 4, m5_mesh=True, m5_mesh_pitch_um=0.0)
    with pytest.raises(ValueError):
        BromSpec(16, 4, periph_vt="bogus")

    # External-phase macro_circuit rejects controller-only options.
    words = [0] * 16
    with pytest.raises(ValueError, match="chip_enable"):
        macro_circuit(BromSpec(16, 4, chip_enable=True), words)
    with pytest.raises(ValueError, match="read_mode"):
        macro_circuit(BromSpec(16, 4, read_mode="edge_flow_through"), words)
    with pytest.raises(ValueError, match="selective_precharge"):
        macro_circuit(BromSpec(16, 4, ways=4, selective_precharge=True), words)

    # Read contract for edge_flow_through + CE.
    ft_ce = BromSpec(16, 4, read_mode="edge_flow_through", chip_enable=True)
    assert read_contract(ft_ce) == {
        "contract": "edge_flow_through",
        "latency": 1,
        "addr_hold_edge": "rise",
        "reset": {"pin": "RESETN", "active": "low"},
        "chip_enable": {"pin": "CE", "active": "high"},
    }


def test_periph_vt_device_split_and_zero_area_growth():
    base_spec = BromSpec(64, 16, ways=4, banks=1, fins=2, vt="rvt", registered_output=True)
    lvt_spec = BromSpec(
        64, 16, ways=4, banks=1, fins=2, vt="rvt", periph_vt="lvt", registered_output=True
    )
    slvt_spec = BromSpec(
        64, 16, ways=4, banks=1, fins=2, vt="rvt", periph_vt="slvt", registered_output=True
    )
    words = words_from_pattern(base_spec, "checker")

    c_base = self_timed_macro_circuit(base_spec, words, replica=ReplicaSpec(share=4))
    c_lvt = self_timed_macro_circuit(lvt_spec, words, replica=ReplicaSpec(share=4))
    c_slvt = self_timed_macro_circuit(slvt_spec, words, replica=ReplicaSpec(share=4))

    for c, pvt in ((c_lvt, "lvt"), (c_slvt, "slvt")):
        arr_models = {d.spec.model for d in c.devices if d.name in c.array.device_names}
        rep_models = {
            d.spec.model for d in c.devices if d.name in c.replica.selector.device_names
        }
        per_models = {
            d.spec.model
            for d in c.devices
            if d.name not in c.array.device_names
            and d.name not in c.replica.selector.device_names
        }
        assert arr_models == {"nmos_rvt"}
        assert rep_models == {"nmos_rvt"}
        assert per_models == {f"nmos_{pvt}", f"pmos_{pvt}"}

    top_base, _ = dense_macro_layout(c_base)
    top_lvt, meta_lvt = dense_macro_layout(c_lvt)
    top_slvt, meta_slvt = dense_macro_layout(c_slvt)
    b0 = top_base.get_bounding_box()
    b1 = top_lvt.get_bounding_box()
    b2 = top_slvt.get_bounding_box()
    # 0% area growth for periph_vt promotion!
    assert (b1[1, 0] - b1[0, 0], b1[1, 1] - b1[0, 1]) == (
        b0[1, 0] - b0[0, 0],
        b0[1, 1] - b0[0, 1],
    )
    assert (b2[1, 0] - b2[0, 0], b2[1, 1] - b2[0, 1]) == (
        b0[1, 0] - b0[0, 0],
        b0[1, 1] - b0[0, 1],
    )
    assert meta_lvt["periph_vt"] == "lvt"
    assert meta_slvt["periph_vt"] == "slvt"

    # Analytical timing: faster periphery reduces clk_q and min_period, while
    # keeping array leakage strictly RVT (much lower than uniform vt="lvt").
    e_rvt = estimate_timing(base_spec, "tt")
    e_plvt = estimate_timing(lvt_spec, "tt")
    e_pslvt = estimate_timing(slvt_spec, "tt")
    e_all_lvt = estimate_timing(
        BromSpec(64, 16, ways=4, banks=1, fins=2, vt="lvt", registered_output=True), "tt"
    )
    assert e_pslvt.clk_q < e_plvt.clk_q < e_rvt.clk_q
    assert e_pslvt.min_period < e_plvt.min_period < e_rvt.min_period
    assert e_plvt.leakage_uw < e_all_lvt.leakage_uw


def test_selective_precharge_rvt_tail_and_energy_leakage_scaling():
    spec_global = BromSpec(
        128, 16, ways=8, banks=1, fins=2, vt="rvt", periph_vt="slvt", registered_output=True
    )
    spec_sp = BromSpec(
        128,
        16,
        ways=8,
        banks=1,
        fins=2,
        vt="rvt",
        periph_vt="slvt",
        registered_output=True,
        selective_precharge=True,
    )
    words = words_from_pattern(spec_sp, "checker")
    c = self_timed_macro_circuit(spec_sp, words, replica=ReplicaSpec(share=4))

    # Selective-precharge PL0..3 delay tail inverters must stay strictly RVT!
    groups = dict(c.placement_groups)
    by_name = {d.name: d for d in c.devices}
    for stage in range(4):
        members = groups[f"controller_sp_pl{stage}"]
        assert {by_name[m].spec.vt for m in members} == {"rvt"}

    # All 8 per-way precharge nets PRECHN_W<0..7> exist.
    nets = {n for d in c.devices for n in d.nodes}
    assert {f"PRECHN_W<{w}>" for w in range(8)} <= nets

    # Analytical dynamic read energy drops with selective_precharge even on tiny 4-block arrays.
    e_glob = estimate_timing(spec_global, "tt")
    e_sp = estimate_timing(spec_sp, "tt")
    assert e_sp.read_energy_pj < e_glob.read_energy_pj
    assert e_sp.bit_energy_fj < e_glob.bit_energy_fj

    # On realistic multi-block arrays, both dynamic energy and idle leakage drop
    # (1/ways unselected BLs remain at 0V in standby), even with LVT/SLVT periphery.
    for depth, bits, pvt in ((1024, 16, None), (4096, 148, "lvt"), (4096, 148, "slvt")):
        g = BromSpec(
            depth, bits, ways=8, banks=1, fins=2, vt="rvt", periph_vt=pvt, registered_output=True
        )
        s = BromSpec(
            depth,
            bits,
            ways=8,
            banks=1,
            fins=2,
            vt="rvt",
            periph_vt=pvt,
            registered_output=True,
            selective_precharge=True,
        )
        eg = estimate_timing(g, "tt")
        es = estimate_timing(s, "tt")
        assert es.read_energy_pj < eg.read_energy_pj
        assert es.leakage_uw < eg.leakage_uw


@pytest.mark.parametrize(
    "ways,banks,sp",
    [
        (1, 1, False),
        (2, 1, True),
        (4, 1, True),
        (4, 2, True),
        (8, 2, True),
    ],
    ids=["m1_b1", "m2_b1_sp", "m4_b1_sp", "m4_b2_sp", "m8_b2_sp"],
)
def test_switch_level_two_phase_ce_inhibit_and_selective_precharge(ways, banks, sp):
    depth = 8 * ways * banks
    spec = BromSpec(
        depth,
        4,
        ways=ways,
        banks=banks,
        registered_output=True,
        chip_enable=True,
        selective_precharge=sp,
        periph_vt="lvt",
    )
    words = [((i * 5 + 3) & 0xF) for i in range(depth)]
    c = self_timed_macro_circuit(spec, words)
    ideal = ("PRECHN", "SAMPLE", "REG_M", "REG_S") + tuple(
        b["enable"] for b in c.sample_distribution["banks"]
    )

    def apins(addr: int) -> dict[str, int]:
        return {f"A[{i}]": (addr >> i) & 1 for i in range(spec.address_bits)}

    state = settle(c, {**apins(0), "CLK": 1, "RESETN": 0, "CE": 0}, ideal_controls=ideal)
    state = settle(c, {**apins(0), "CLK": 1, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)

    # Exercise reads across all ways (and both banks when banks=2), interspersed
    # with CE=0 inhibited cycles and mid-low CE transitions.
    probe_addrs = list(range(min(ways * 2, depth))) + [depth - 1]
    for addr in probe_addrs:
        # Enabled read of `addr`; drop CE mid-low before CLK rise to ensure no abort!
        state = settle(c, {**apins(addr), "CLK": 1, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)
        state = settle(c, {**apins(addr), "CLK": 0, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)
        assert state["REG_CLK"] == 0 and state["REG_M"] == 1 and state["REG_S"] == 0
        if sp:
            # All PRECHN_W<*> must be off (1) during EVAL; unselected ways stayed off!
            for w in range(ways):
                assert state[f"PRECHN_W<{w}>"] == 1
        state = settle(c, {**apins(addr), "CLK": 0, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
        state = settle(c, {**apins(addr), "CLK": 1, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
        got = sum(state[f"Q[{b}]"] << b for b in range(spec.bits))
        assert got == words[addr]

        # Inhibited CE=0 cycle on a different address -> ZERO toggling of REG_CLK/REG_M/REG_S/PRECHN!
        other = (addr + 1) % depth
        state = settle(c, {**apins(other), "CLK": 1, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
        state = settle(c, {**apins(other), "CLK": 0, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
        assert state["PRECHN"] == 0 and state["EVAL"] == 0 and state["SAMPLE"] == 0
        assert state["REG_CLK"] == 1 and state["REG_M"] == 0 and state["REG_S"] == 1
        # Mid-low CE toggle 0 -> 1 must NOT false-trigger!
        state = settle(c, {**apins(other), "CLK": 0, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)
        assert state["PRECHN"] == 0 and state["REG_CLK"] == 1 and state["REG_M"] == 0
        state = settle(c, {**apins(other), "CLK": 1, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)
        assert sum(state[f"Q[{b}]"] << b for b in range(spec.bits)) == words[addr]


@pytest.mark.parametrize(
    "ways,banks,ce,sp",
    [
        (1, 1, False, False),
        (1, 1, True, False),
        (4, 1, True, True),
        (4, 2, True, True),
        (8, 2, True, True),
    ],
    ids=["m1_ft", "m1_ft_ce", "m4_ft_ce_sp", "m4_b2_ft_ce_sp", "m8_b2_ft_ce_sp"],
)
def test_switch_level_edge_flow_through_ce_and_selective_precharge(ways, banks, ce, sp):
    depth = 8 * ways * banks
    spec = BromSpec(
        depth,
        4,
        ways=ways,
        banks=banks,
        read_mode="edge_flow_through",
        chip_enable=ce,
        selective_precharge=sp,
        periph_vt="slvt",
    )
    words = [((i * 7 + 1) & 0xF) for i in range(depth)]
    c = self_timed_macro_circuit(spec, words)
    assert c.output_register is None
    ideal = ("PRECHN", "SAMPLE") + tuple(b["enable"] for b in c.sample_distribution["banks"])

    def apins(addr: int) -> dict[str, int]:
        return {f"A[{i}]": (addr >> i) & 1 for i in range(spec.address_bits)}

    ce_lo = {"CE": 0} if ce else {}
    ce_hi = {"CE": 1} if ce else {}
    state = settle(c, {**apins(0), "CLK": 0, "RESETN": 0, **ce_lo}, ideal_controls=ideal)

    probe_addrs = list(range(min(ways * 2, depth))) + [depth - 1]
    for addr in probe_addrs:
        state = settle(c, {**apins(addr), "CLK": 0, "RESETN": 1, **ce_hi}, state, ideal_controls=ideal)
        state = settle(c, {**apins(addr), "CLK": 1, "RESETN": 1, **ce_hi}, state, ideal_controls=ideal)
        got = sum(state[f"Q[{b}]"] << b for b in range(spec.bits))
        assert got == words[addr]
        # Pulse self-terminated cleanly while CLK is still 1!
        assert state["PRECHN"] == 0 and state["EVAL"] == 0 and state["SAMPLE"] == 0
        if ce:
            # Inhibited cycle + mid-high CE toggle while CLK=1 -> zero false trigger, Q held!
            other = (addr + 3) % depth
            state = settle(c, {**apins(other), "CLK": 0, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
            state = settle(c, {**apins(other), "CLK": 1, "RESETN": 1, "CE": 0}, state, ideal_controls=ideal)
            assert sum(state[f"Q[{b}]"] << b for b in range(spec.bits)) == words[addr]
            state = settle(c, {**apins(other), "CLK": 1, "RESETN": 1, "CE": 1}, state, ideal_controls=ideal)
            assert sum(state[f"Q[{b}]"] << b for b in range(spec.bits)) == words[addr]


@pytest.mark.parametrize(
    "label,spec",
    [
        (
            "two_phase_ce",
            BromSpec(16, 4, ways=1, registered_output=True, chip_enable=True),
        ),
        (
            "two_phase_sp_ce_b2",
            BromSpec(32, 4, ways=4, banks=2, registered_output=True, chip_enable=True, selective_precharge=True),
        ),
        (
            "ft_no_ce",
            BromSpec(16, 4, ways=4, read_mode="edge_flow_through", selective_precharge=True),
        ),
        (
            "ft_ce_sp_b2",
            BromSpec(32, 4, ways=4, banks=2, read_mode="edge_flow_through", chip_enable=True, selective_precharge=True),
        ),
    ],
)
def test_iverilog_behavioral_verification(label, spec, tmp_path, external_tool):
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    external_tool(iverilog is not None and vvp is not None, "iverilog/vvp is missing")

    words = [((i * 9 + 5) & 0xF) for i in range(spec.depth)]
    c = self_timed_macro_circuit(spec, words)
    v_path = tmp_path / f"{label}.v"
    v_path.write_text(macro_verilog(c, spec, words))

    ce_decl = "  reg CE;\n" if spec.chip_enable else ""
    ce_conn = ", .CE(CE)" if spec.chip_enable else ""
    is_ft = spec.read_mode == "edge_flow_through"

    tb_lines = [
        "module tb;",
        f"  reg [{spec.address_bits - 1}:0] A;",
        "  reg CLK, RESETN;",
        ce_decl.rstrip("\n"),
        f"  wire [{spec.bits - 1}:0] Q;",
        f"  {c.name} dut (.A(A), .CLK(CLK), .RESETN(RESETN){ce_conn}, .Q(Q));",
        "  initial begin",
    ]
    expected_q: list[int] = []
    if is_ft:
        tb_lines.append("    CLK = 0; RESETN = 0; A = 0;" + (" CE = 0;" if spec.chip_enable else "") + " #5;")
        tb_lines.append("    RESETN = 1; #5;")
        last_q = None
        for idx, addr in enumerate([0, 1, 2, 3, 7, spec.depth - 1]):
            if spec.chip_enable and idx % 2 == 1 and last_q is not None:
                # Inhibited CE=0 cycle must hold last_q even on a different address!
                tb_lines.append(f"    A = {addr}; CE = 0; #2; CLK = 1; #2; CE = 1; #2;")
                tb_lines.append('    $display("Q=%h", Q);')
                expected_q.append(last_q)
                tb_lines.append("    CLK = 0; #2;")
            tb_lines.append(
                f"    A = {addr};" + (" CE = 1;" if spec.chip_enable else "") + " #2; CLK = 1; #4;"
            )
            tb_lines.append('    $display("Q=%h", Q);')
            expected_q.append(words[addr])
            last_q = words[addr]
            tb_lines.append("    CLK = 0; #2;")
    else:
        tb_lines.append("    CLK = 1; RESETN = 0; A = 0;" + (" CE = 0;" if spec.chip_enable else "") + " #5;")
        tb_lines.append("    RESETN = 1; #5;")
        last_q = None
        for idx, addr in enumerate([0, 1, 2, 3, 7, spec.depth - 1]):
            if spec.chip_enable and idx % 2 == 1 and last_q is not None:
                # Inhibited CE=0 cycle must preserve last_q!
                tb_lines.append(f"    A = {addr}; CE = 0; #2; CLK = 0; #2; CE = 1; #2; CLK = 1; #2;")
                tb_lines.append('    $display("Q=%h", Q);')
                expected_q.append(last_q)
            tb_lines.append(
                f"    A = {addr};"
                + (" CE = 1;" if spec.chip_enable else "")
                + " #2; CLK = 0; #2;"
                + (" CE = 0; #2;" if spec.chip_enable else "")
                + " CLK = 1; #4;"
            )
            tb_lines.append('    $display("Q=%h", Q);')
            expected_q.append(words[addr])
            last_q = words[addr]

    tb_lines += ["    $finish;", "  end", "endmodule", ""]
    tb_path = tmp_path / f"{label}_tb.v"
    tb_path.write_text("\n".join(line for line in tb_lines if line != ""))
    sim = tmp_path / f"{label}.vvp"
    subprocess.run([iverilog, "-o", str(sim), str(tb_path), str(v_path)], check=True)
    res = subprocess.run([vvp, "-n", str(sim)], check=True, capture_output=True, text=True)
    got_q = [
        int(line.removeprefix("Q=").strip(), 16)
        for line in res.stdout.splitlines()
        if line.startswith("Q=")
    ]
    assert got_q == expected_q, f"{label}: got {got_q}, expected {expected_q}"


@pytest.mark.parametrize(
    "label,spec",
    [
        (
            "16x4_m1_ce_lvt",
            BromSpec(
                16, 4, ways=1, banks=1, fins=2, periph_vt="lvt", chip_enable=True, registered_output=True
            ),
        ),
        (
            "16x4_m1_ft_ce_slvt",
            BromSpec(
                16,
                4,
                ways=1,
                banks=1,
                fins=2,
                periph_vt="slvt",
                chip_enable=True,
                read_mode="edge_flow_through",
            ),
        ),
        (
            "64x16_m4_sp_ce_lvt",
            BromSpec(
                64,
                16,
                ways=4,
                banks=1,
                fins=2,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
                registered_output=True,
            ),
        ),
        (
            "64x16_m4_b2_ft_sp_ce_lvt",
            BromSpec(
                64,
                16,
                ways=4,
                banks=2,
                fins=2,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
                read_mode="edge_flow_through",
            ),
        ),
    ],
)
def test_p2_liberty_opensta_zero_warnings_and_contract_check(label, spec, tmp_path, external_tool):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    cell_name = f"brom_test_{label}"
    ab, bits = spec.address_bits, spec.bits
    is_ft = spec.read_mode == "edge_flow_through"
    edge_flag = "" if is_ft else "-clock_fall "
    expected_setup = "setup_rising" if is_ft else "setup_falling"
    expected_hold = "hold_rising" if is_ft else "hold_falling"

    top_v = tmp_path / f"{label}_top.v"
    ce_port = ", input ce" if spec.chip_enable else ""
    ce_conn = ", .CE(ce)" if spec.chip_enable else ""
    top_v.write_text(
        f"module top(input clk, input rn{ce_port}, input [{ab - 1}:0] a, output [{bits - 1}:0] q);\n"
        f"  {cell_name} u (.A(a), .CLK(clk), .RESETN(rn){ce_conn}, .Q(q));\nendmodule\n"
    )

    # Optional chipforge check_rom_liberty verification if chipforge is installed.
    try:
        from chipforge.memory.rom_contract import check_rom_liberty
        from chipforge.memory.rom_interface import ROMMacroInterface

        iface = ROMMacroInterface(
            read="edge_flow_through" if is_ft else "two_phase",
            addr_hold_edge="rise" if is_ft else "fall",
            reset=True,
            in_macro_mux=True,
            rows_per_bank=spec.depth,
            chip_enable=spec.chip_enable,
        )
    except ImportError:
        check_rom_liberty = None
        iface = None

    for corner, suffix in (("typical", "tt"), ("fast", "ff"), ("slow", "ss")):
        lib_text = brom_macro_liberty(spec, corner, name=cell_name)
        assert expected_setup in lib_text and expected_hold in lib_text
        if spec.chip_enable:
            assert "pin(CE)" in lib_text
        if check_rom_liberty is not None and iface is not None:
            problems = check_rom_liberty(
                iface,
                lib_text,
                clock="CLK",
                addr="A",
                data="Q",
                chip_enable="CE" if spec.chip_enable else None,
            )
            assert problems == [], f"{label} {suffix} check_rom_liberty: {problems}"

        lib_path = tmp_path / f"{label}_{suffix}.lib"
        lib_path.write_text(lib_text)
        tcl = tmp_path / f"{label}_{suffix}.tcl"
        ce_delay = (
            f"set_input_delay 20 -clock c {edge_flag}[get_ports ce]\n"
            "report_checks -from [get_ports ce] -format short\n"
            if spec.chip_enable
            else ""
        )
        tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            "create_clock -name c -period 5000 [get_ports clk]\n"
            f"set_input_delay 20 -clock c {edge_flag}[get_ports a]\n"
            "set_output_delay 20 -clock c [get_ports q]\n"
            "report_checks -to [get_ports q[0]] -format short\n"
            "report_checks -from [get_ports a[0]] -format short\n"
            + ce_delay
            + "report_check_types -min_pulse_width -verbose\n"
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
        if spec.chip_enable:
            assert "Startpoint: ce" in out
        assert "min period" in out
        macro_line = next(line for line in out.splitlines() if line.startswith("Macro"))
        parts = macro_line.split()
        assert float(parts[1]) > 0 and float(parts[3]) > 0


@pytest.mark.parametrize(
    "label,spec,share",
    [
        (
            "16x4_m1_mesh_lvt_ce",
            BromSpec(
                16,
                4,
                ways=1,
                banks=1,
                fins=2,
                registered_output=True,
                m5_mesh=True,
                periph_vt="lvt",
                chip_enable=True,
            ),
            1,
        ),
        (
            "16x4_m1_ft_ce_slvt_mesh",
            BromSpec(
                16,
                4,
                ways=1,
                banks=1,
                fins=2,
                read_mode="edge_flow_through",
                m5_mesh=True,
                periph_vt="slvt",
                chip_enable=True,
            ),
            1,
        ),
        (
            "64x16_m4_reg_sp_ce_lvt_mesh",
            BromSpec(
                64,
                16,
                ways=4,
                banks=1,
                fins=2,
                registered_output=True,
                m5_mesh=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
            ),
            4,
        ),
        (
            "64x16_m4_ft_sp_ce_lvt_mesh",
            BromSpec(
                64,
                16,
                ways=4,
                banks=1,
                fins=2,
                read_mode="edge_flow_through",
                m5_mesh=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
            ),
            4,
        ),
        (
            "64x16_m4_b2_reg_sp_ce_lvt_mesh",
            BromSpec(
                64,
                16,
                ways=4,
                banks=2,
                fins=2,
                registered_output=True,
                m5_mesh=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
            ),
            4,
        ),
        (
            "64x16_m4_b2_ft_sp_ce_lvt_mesh",
            BromSpec(
                64,
                16,
                ways=4,
                banks=2,
                fins=2,
                read_mode="edge_flow_through",
                m5_mesh=True,
                periph_vt="lvt",
                chip_enable=True,
                selective_precharge=True,
            ),
            4,
        ),
    ],
)
def test_p2_physical_drc_flat_lvs_and_openroad_multiport_lef(
    label, spec, share, tmp_path, external_tool
):
    external_tool(shutil.which("gdscheck") is not None, "gdscheck is not installed")
    external_tool(shutil.which("klayout") is not None, "klayout is not installed")
    openroad = _find_openroad()
    tech_lef = _find_tech_lef()
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(tech_lef.exists(), f"no ASAP7 tech LEF at {tech_lef}")

    pkg = tmp_path / label
    words = words_from_pattern(spec, "checker")
    failed = write_brom_package(
        spec,
        words,
        pkg,
        replica=ReplicaSpec(share=share),
        drc=True,
        lvs=True,
        flat_lvs=True,
    )
    manifest = json.loads((pkg / "manifest.json").read_text())
    rec = manifest["artifacts"]["macro"]
    assert not failed, rec
    assert rec["drc"] == {}
    assert rec["lvs"] == "passed"
    assert rec["missing_pins"] == []
    assert rec["extra_pins"] == []
    assert rec["renamed_pins"] == []
    assert manifest["periph_vt"] == spec.effective_periph_vt
    assert manifest["read_mode"] == spec.read_mode
    assert manifest["chip_enable"] is spec.chip_enable
    assert manifest["selective_precharge"] is spec.selective_precharge
    assert manifest["m5_mesh"] is not None
    assert len(manifest["m5_mesh"]["vdd_xs_nm"]) >= 2
    assert len(manifest["m5_mesh"]["vss_xs_nm"]) >= 2
    assert manifest["m5_mesh"]["vss_array_m2_taps"] >= 2 * spec.banks
    assert manifest["read"] == read_contract(spec)
    assert set(rec["liberty"]) == {"tt", "ff", "ss"}

    # Verify multi-PORT VDD/VSS LEF rectangles and exclusion from OBS LAYER M5.
    lef_text = (pkg / "macro.lef").read_text()
    vdd_ports = _pin_ports_from_lef(lef_text, "VDD")
    vss_ports = _pin_ports_from_lef(lef_text, "VSS")
    assert len(vdd_ports) >= 3 and all(layer == "M5" for layer, _ in vdd_ports)
    assert len(vss_ports) >= 3 and all(layer == "M5" for layer, _ in vss_ports)
    obs_section = lef_text[lef_text.index("  OBS") :]
    for _, r in (*vdd_ports, *vss_ports):
        rect_line = f"RECT {r[0]:.3f} {r[1]:.3f} {r[2]:.3f} {r[3]:.3f} ;"
        assert rect_line not in obs_section, f"supply pin leaked into OBS: {rect_line}"

    # Verify OpenROAD reads tech LEF + multi-PORT macro LEF with zero errors
    # and reports multi-MPin VDD/VSS terminals.
    script = tmp_path / f"or_{label}.tcl"
    script.write_text(
        f"read_lef {tech_lef}\n"
        f"read_lef {pkg / 'macro.lef'}\n"
        "foreach lib [[ord::get_db] getLibs] {\n"
        "  foreach m [$lib getMasters] {\n"
        '    puts "MASTER [$m getName] [$m getType] [llength [$m getMTerms]]"\n'
        "    foreach t [$m getMTerms] {\n"
        '      if {[$t getName] eq "VDD" || [$t getName] eq "VSS"} {\n'
        '        puts "SUPPLY [$t getName] [$t getSigType] [llength [$t getMPins]]"\n'
        "      }\n"
        "    }\n"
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
    expected_pins = spec.address_bits + spec.bits + 4 + (1 if spec.chip_enable else 0)
    assert f"MASTER {manifest['top_cell']} BLOCK {expected_pins}" in out, out
    assert f"SUPPLY VDD POWER {len(vdd_ports)}" in out, out
    assert f"SUPPLY VSS GROUND {len(vss_ports)}" in out, out


def test_m5_mesh_preserves_frozen_geometry_and_ft_saves_area():
    spec_reg = BromSpec(
        64,
        16,
        ways=4,
        banks=1,
        fins=2,
        registered_output=True,
        m5_mesh=True,
        periph_vt="lvt",
        chip_enable=True,
    )
    spec_ft = BromSpec(
        64,
        16,
        ways=4,
        banks=1,
        fins=2,
        read_mode="edge_flow_through",
        m5_mesh=True,
        periph_vt="lvt",
        chip_enable=True,
    )
    top_a = build_macro(
        self_timed_macro_circuit(spec_reg, words_from_pattern(spec_reg, "none"), replica=ReplicaSpec(share=4))
    )
    top_b = build_macro(
        self_timed_macro_circuit(spec_reg, words_from_pattern(spec_reg, "checker"), replica=ReplicaSpec(share=4))
    )
    assert frozen_geometry_sha256(top_a, spec=spec_reg) == frozen_geometry_sha256(
        top_b, spec=spec_reg
    )

    top_ft = build_macro(
        self_timed_macro_circuit(spec_ft, words_from_pattern(spec_ft, "checker"), replica=ReplicaSpec(share=4))
    )
    ba = top_a.get_bounding_box()
    bf = top_ft.get_bounding_box()
    area_reg = (ba[1, 0] - ba[0, 0]) * (ba[1, 1] - ba[0, 1]) / 1e6
    area_ft = (bf[1, 0] - bf[0, 0]) * (bf[1, 1] - bf[0, 1]) / 1e6
    assert area_ft < area_reg, f"expected FT ({area_ft:.2f}) < reg ({area_reg:.2f})"


def test_p2_cli_flags_and_rejections(tmp_path):
    out = tmp_path / "cli_p2"
    brom_cli_main(
        [
            "--pattern",
            "checker",
            "--depth",
            "32",
            "--word-bits",
            "4",
            "--column-mux",
            "4",
            "--banks",
            "2",
            "--self-timed",
            "--read-mode",
            "edge_flow_through",
            "--chip-enable",
            "--selective-precharge",
            "--periph-vt",
            "lvt",
            "--m5-mesh",
            "--m5-mesh-pitch-um",
            "5.0",
            "--corners",
            "tt,ss",
            "--output-dir",
            str(out),
        ]
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["periph_vt"] == "lvt"
    assert manifest["read_mode"] == "edge_flow_through"
    assert manifest["chip_enable"] is True
    assert manifest["selective_precharge"] is True
    assert manifest["m5_mesh"]["pitch_um"] == 5.0
    assert manifest["read"] == {
        "contract": "edge_flow_through",
        "latency": 1,
        "addr_hold_edge": "rise",
        "reset": {"pin": "RESETN", "active": "low"},
        "chip_enable": {"pin": "CE", "active": "high"},
    }
    assert manifest["artifacts"]["macro"]["liberty"] == {
        "tt": "macro_tt.lib",
        "ss": "macro_ss.lib",
    }

    bad_flag_sets = [
        ["--read-mode", "edge_flow_through", "--registered-output", "--self-timed"],
        ["--read-mode", "edge_flow_through"],  # needs --self-timed or --clocked
        ["--chip-enable"],  # needs --self-timed or --clocked
        ["--selective-precharge", "--self-timed"],  # ways=1 default
        ["--selective-precharge", "--column-mux", "4"],  # needs --self-timed or --clocked
        ["--pruned", "--m5-mesh"],
        ["--pruned", "--periph-vt", "lvt"],
    ]
    for idx, bad in enumerate(bad_flag_sets):
        with pytest.raises(SystemExit, match="2"):
            brom_cli_main(
                [
                    "--pattern",
                    "checker",
                    "--depth",
                    "16",
                    "--word-bits",
                    "4",
                    *bad,
                    "--output-dir",
                    str(tmp_path / f"bad_{idx}"),
                ]
            )
        assert not (tmp_path / f"bad_{idx}").exists()
