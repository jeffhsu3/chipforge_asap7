"""End-to-end verification of the ASAP7 6T 1:1:1 HD SRAM macro compiler:

- Full macro assembly (`sram6t_hd_<words>x<bits>`) & area savings vs 1:2:2
- `gdscheck` ASAP7 main-suite DRC (0 violations across narrow & wide regimes)
- `gdsbend` native LVS (hierarchical `macro.netlist` and flat `macro_cdl`)
- Flow collateral views (GDS, CDL, LEF 5.8, Verilog, TT/FF/SS 2D NLDM Liberty,
  OpenSTA parse check, `manifest.json`, CLI)
- `"asap7_sram6t_hd"` ChipForge `SRAMProvider` backend (banking, Migen + iverilog)
- `@pytest.mark.slow`: clocked BSIM-CMG 107 macro transient SPICE across TT/FF/SS
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from chipforge_asap7.devices.rom_timing import CORNERS as SPICE_CORNERS
from chipforge_asap7.devices.rom_timing import default_osdi
from chipforge_asap7.sram6t.cells import load_cells as load_std_cells
from chipforge_asap7.sram6t.macro import build_macro as build_std_macro
from chipforge_asap7.sram6t.periphery import MacroSpec as StdMacroSpec
from chipforge_asap7.sram6t.views import estimate_timing as std_estimate_timing
from chipforge_asap7.sram6t_hd import (
    MacroSpec,
    build_cell_library,
    build_macro,
    estimate_timing,
    macro_cdl,
    macro_liberty,
    macro_pins,
    macro_verilog,
    reduced_macro_netlist,
    run_macro_bench,
    write_views,
)
from chipforge_asap7.sram6t_hd.views import main as views_main
from chipforge_asap7.verification.drc import find_gdscheck, run_drc
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_engine import gdsbend_root


@pytest.fixture
def require_gdscheck(external_tool):
    try:
        return find_gdscheck()
    except FileNotFoundError:
        external_tool(False, "gdscheck is not installed")


@pytest.fixture
def require_gdsbend(external_tool):
    root = gdsbend_root()
    external_tool(root is not None, "gdsbend checkout is missing")
    return root


def test_hd_macro_spec_and_area_savings_vs_122():
    """Verify HD sizing, 864 nm column pitch, 64 KiB compaction, and macro area savings vs 1:2:2."""
    std_cells = load_std_cells()
    for wordlines, bits, min_savings_pct in [
        (32, 16, 3.0),
        (64, 32, 9.0),
        (128, 64, 13.0),
    ]:
        spec = MacroSpec(wordlines, bits)
        assert spec.name == f"sram6t_hd_{wordlines * 8}x{bits}"
        m_hd = build_macro(spec, build_cell_library())
        m_std = build_std_macro(StdMacroSpec(wordlines, bits), std_cells)
        area_hd = m_hd.width * m_hd.height
        area_std = m_std.width * m_std.height
        savings_pct = 100.0 * (area_std - area_hd) / area_std
        assert savings_pct >= min_savings_pct, (
            f"{spec.name}: expected >= {min_savings_pct}% savings vs 1:2:2, "
            f"got {savings_pct:.1f}% ({area_hd:.1f} vs {area_std:.1f} um2)"
        )
        assert tuple(m_hd.pins) == tuple(macro_pins(spec))

    # 64 KiB (4096x128) compacted dimensions: 116.370 x 127.440 um = 14,830.19 um^2,
    # 15.768 um centre band (-47.5% vs 30.024 um), >= 400 wing MOSCAP decap tiles.
    spec_64k = MacroSpec(512, 128)
    m_64k = build_macro(spec_64k, build_cell_library())
    assert m_64k.width == pytest.approx(116.370, abs=1e-3)
    assert m_64k.height == pytest.approx(127.440, abs=1e-3)
    assert m_64k.width * m_64k.height < 14_850.0
    assert m_64k.band.top - m_64k.band.bottom == pytest.approx(15.768, abs=1e-3)
    assert m_64k.band.decap_tiles >= 400
    assert tuple(m_64k.pins) == tuple(macro_pins(spec_64k))

    # Opt-out decap=False keeps identical footprint with 0 wing decap tiles and distinct variant name.
    spec_nodecap = MacroSpec(512, 128, decap=False)
    assert spec_nodecap.name == "sram6t_hd_4096x128_nodecap"
    m_64k_nodecap = build_macro(spec_nodecap, build_cell_library())
    assert m_64k_nodecap.band.decap_tiles == 0
    assert m_64k_nodecap.height == pytest.approx(m_64k.height, abs=1e-3)

    # Guardrails: power_gate=True fails fast (H4) and undrawable widths are rejected (M1).
    with pytest.raises(NotImplementedError, match="power_gate"):
        MacroSpec(16, 16, power_gate=True)
    with pytest.raises(ValueError, match="undrawable"):
        MacroSpec(4, 128)


@pytest.mark.parametrize(
    ("wordlines", "bits"),
    [
        (4, 2),
        (8, 2),
        (16, 4),
        (32, 16),
        (64, 32),  # exercises prechn_rows=2, prechn_strap=126, 2 SAE risers
        (512, 2),  # exercises 64 KiB depth: two-tap array/strip, 14-track M3-pinned rank, b_rows=2
    ],
)
def test_hd_macro_is_gdscheck_drc_clean(
    tmp_path: Path, wordlines: int, bits: int, require_gdscheck
):
    """Every assembled HD macro achieves 0 ASAP7 main-suite `gdscheck` DRC violations."""
    cells = build_cell_library()
    spec = MacroSpec(wordlines, bits)
    m = build_macro(spec, cells)
    gds = tmp_path / f"{spec.name}.gds"
    cells.library.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=m.cell.name)
    assert not viols, f"{spec.name} DRC violations: {dict(Counter(v.category for v in viols))}"


@pytest.mark.parametrize(("wordlines", "bits"), [(4, 2), (8, 2), (16, 4), (512, 2)])
def test_hd_macro_matches_hier_and_flat_cdl_in_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wordlines: int,
    bits: int,
    require_gdsbend,
):
    """Native `gdsbend` LVS (no fallback) passes both hierarchical and flat macro CDL."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    cells = build_cell_library()
    spec = MacroSpec(wordlines, bits)
    m = build_macro(spec, cells)
    gds = tmp_path / f"{spec.name}.gds"
    cells.library.write_gds(str(gds))

    for kind, netlist in [("hier", m.netlist), ("flat", macro_cdl(spec))]:
        cdl = tmp_path / f"{spec.name}_{kind}.cdl"
        cdl.write_text(netlist)
        out_dir = tmp_path / f"lvs_{kind}"
        res = run_lvs(
            gds,
            cdl,
            out_dir,
            cell_name=m.cell.name,
            tie_bodies=False,
            merge_fin_diffusion=True,
            engine="gdsbend",
        )
        assert (out_dir / "layout.gdsbend.json").is_file()
        assert res.matched, f"{spec.name} ({kind}) gdsbend LVS mismatch: {res.summary}"


def test_write_views_collateral_and_opensta_liberty(tmp_path: Path):
    """Write all collateral views (`sram6t_hd_64x8`), check contracts, leakage, and OpenSTA."""
    spec = MacroSpec(8, 8)
    paths = write_views(spec, tmp_path)
    for key in ("gds", "cdl", "lef", "v", "tt", "ff", "ss", "manifest"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0

    # GDS preserved 0.25 nm precision -> still 0 DRC violations on the exported view.
    if shutil.which("gdscheck") is not None:
        viols = run_drc(paths["gds"], tmp_path / "drc", cell_name=spec.name)
        assert not viols, f"exported view GDS had DRC violations: {Counter(v.category for v in viols)}"

    lef = paths["lef"].read_text()
    assert f"MACRO {spec.name}" in lef
    for pin in ("CLK", "CEB", "WEB", "ADDR[0]", "ADDR[5]", "DIN[0]", "DIN[7]", "DOUT[0]", "DOUT[7]", "VDD", "VSS"):
        assert f"PIN {pin}" in lef

    v = paths["v"].read_text()
    assert f"module {spec.name}" in v

    tt = paths["tt"].read_text()
    assert f"cell({spec.name})" in tt
    assert "ASAP7 6T 1:1:1 HD 1RW SRAM" in tt
    assert "lu_table_template (sram_delay_3x4)" in tt
    assert 'when : "CEB";' in tt
    assert 'when : "!CEB & WEB";' in tt
    assert 'when : "!CEB & !WEB";' in tt

    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["top_cell"] == spec.name
    assert manifest["family"] == "sram6t_hd"
    assert manifest["ports"] == "1rw"
    assert manifest["decap"]["enabled"] is True
    assert manifest["decap"]["tiles"] == 0
    assert manifest["decap"]["cap_ff_tt"] == 0.0
    c_t = manifest["timing"]["corners"]
    assert c_t["ff"]["clk_q_nom_ps"] < c_t["tt"]["clk_q_nom_ps"] < c_t["ss"]["clk_q_nom_ps"]
    assert c_t["ff"]["min_period_ps"] < c_t["tt"]["min_period_ps"] < c_t["ss"]["min_period_ps"]
    e_tt = manifest["power"]["corners"]["tt"]["mode_energy_pj"]
    assert 0 < e_tt["idle"] < min(e_tt["read"], e_tt["write"])

    # Leakage and energy at 1024x64 strictly lower than 1:2:2.
    hd_1k = estimate_timing(MacroSpec(128, 64), "tt")
    std_1k = std_estimate_timing(StdMacroSpec(128, 64), "tt")
    assert hd_1k.leakage_nw < 0.70 * std_1k.leakage_nw
    assert hd_1k.mode_energy_pj["read"] < std_1k.mode_energy_pj["read"]
    assert hd_1k.mode_energy_pj["write"] < std_1k.mode_energy_pj["write"]

    # Deep/wide 2048x128 Liberty bounds Boat.dev distributed-RC SPICE anchors across TT/FF/SS.
    spec_2k = MacroSpec(256, 128)
    red_2k = reduced_macro_netlist(spec_2k, wire_model="rc")
    assert red_2k.reduction_ratio > 0.99
    assert red_2k.watched_bits == (0, 63)
    assert "io6t_hd_spine_block" in red_2k.netlist
    boat_2k_clk_q_ps = {"ff": 493.51, "tt": 629.75, "ss": 871.94}
    boat_2k_e_rd_pj = {"ff": 4.96759, "tt": 3.59301, "ss": 2.65117}
    boat_2k_e_wr_pj = {"ff": 4.52707, "tt": 3.24657, "ss": 2.39058}
    t_2k = {c: estimate_timing(spec_2k, c) for c in ("ff", "tt", "ss")}
    assert t_2k["ff"].nominal_clk_q_ps < t_2k["tt"].nominal_clk_q_ps < t_2k["ss"].nominal_clk_q_ps
    for c in ("ff", "tt", "ss"):
        # Unmargined estimate (nominal / MARGIN) bounds measured RC SPICE delay & energy.
        assert t_2k[c].nominal_clk_q_ps >= 1.25 * boat_2k_clk_q_ps[c]
        assert t_2k[c].mode_energy_pj["read"] >= boat_2k_e_rd_pj[c]
        assert t_2k[c].mode_energy_pj["write"] >= boat_2k_e_wr_pj[c]

    # 64 KiB (4096x128) and narrow 4096x2 Liberty bounds distributed-RC SPICE across TT/FF/SS + SS max wires.
    spec_4k2 = MacroSpec(512, 2)
    t_4k2_tt = estimate_timing(spec_4k2, "tt")
    assert t_4k2_tt.nominal_clk_q_ps >= 1.25 * 515.56
    assert t_4k2_tt.mode_energy_pj["read"] >= 0.48074
    assert t_4k2_tt.mode_energy_pj["write"] >= 0.48835

    spec_4k = MacroSpec(512, 128)
    assert spec_4k.wrena_m5_tracks == 2 and spec_4k.sae_m5_tracks == 4
    assert spec_4k.dlck_m5_tracks == 2 and MacroSpec(128, 64).dlck_m5_tracks == 1
    assert spec_2k.wrena_m5_tracks == 1
    red_4k = reduced_macro_netlist(spec_4k, wire_model="rc")
    assert red_4k.reduction_ratio > 0.99
    assert red_4k.watched_bits == (0, 63)
    assert "R_din_near_0" in red_4k.netlist and "R_m5u_dlck_0" in red_4k.netlist
    assert "R_m5u_dlckb_0" in red_4k.netlist and "R_dl_near_0" not in red_4k.netlist
    red_4k_pdn = reduced_macro_netlist(
        spec_4k, wire_model="rc", supply_loop_ohm=50.0, wing_decap_rc=((2430.0, 16.0),)
    )
    assert "R_pdn_vdd vdd_p vdd_ctrl 25.0000" in red_4k_pdn.netlist
    assert "R_wing_decap_0 vdd_ctrl wing_cap_0 16.0000" in red_4k_pdn.netlist
    assert "C_wing_decap_0 wing_cap_0 vss_ctrl 2430.0000f" in red_4k_pdn.netlist
    # Decap gate-tunnelling leakage (L1): small (~28 nW TT on 4096x128), NOT off-state RVT leakage.
    t_4k_nodecap_tt = estimate_timing(MacroSpec(512, 128, decap=False), "tt")
    t_4k_decap_tt = estimate_timing(spec_4k, "tt")
    delta_leak_nw = t_4k_decap_tt.leakage_nw - t_4k_nodecap_tt.leakage_nw
    assert 20.0 < delta_leak_nw < 40.0, f"unexpected decap gate-tunnelling leakage {delta_leak_nw} nW"
    spice_4k_clk_q_ps = {"ff": 578.00, "tt": 750.43, "ss": 1056.31}
    spice_4k_e_rd_pj = {"ff": 7.74812, "tt": 5.23710, "ss": 3.64418}
    spice_4k_e_wr_pj = {"ff": 7.82308, "tt": 5.38271, "ss": 3.81736}
    t_4k = {c: estimate_timing(spec_4k, c) for c in ("ff", "tt", "ss")}
    assert t_4k["ff"].nominal_clk_q_ps < t_4k["tt"].nominal_clk_q_ps < t_4k["ss"].nominal_clk_q_ps
    assert t_4k["ff"].min_period_ps < t_4k["tt"].min_period_ps < t_4k["ss"].min_period_ps
    assert t_4k["ss"].mode_energy_pj["read"] < t_4k["tt"].mode_energy_pj["read"] < t_4k["ff"].mode_energy_pj["read"]
    assert t_4k["ff"].nominal_clk_q_ps > 741.61  # bounds FF maximum-wire (188 Ohm/um) SPICE
    assert t_4k["ss"].nominal_clk_q_ps > 1187.81  # bounds SS maximum-wire (188 Ohm/um) SPICE
    for c in ("ff", "tt", "ss"):
        assert t_4k[c].nominal_clk_q_ps > t_2k[c].nominal_clk_q_ps
        assert t_4k[c].nominal_clk_q_ps >= 1.25 * spice_4k_clk_q_ps[c]
        assert t_4k[c].mode_energy_pj["read"] >= spice_4k_e_rd_pj[c]
        assert t_4k[c].mode_energy_pj["write"] >= spice_4k_e_wr_pj[c]
        assert t_4k[c].min_pulse_width_high_ps + t_4k[c].min_pulse_width_low_ps < t_4k[c].min_period_ps

    # OpenSTA parse check across TT/FF/SS (including 64 KiB 4096x128 Liberty) if `sta` is available.
    sta = shutil.which("sta")
    if sta is not None:
        lib_4k_paths = {}
        for corner in ("tt", "ff", "ss"):
            p4k = tmp_path / f"{spec_4k.name}_{corner}.lib"
            p4k.write_text(macro_liberty(spec_4k, corner, 14830.19, timing=t_4k[corner]))
            lib_4k_paths[corner] = p4k
        for corner in ("tt", "ff", "ss"):
            for lib_p in (paths[corner], lib_4k_paths[corner]):
                run = subprocess.run(
                    [sta, "-no_init", "-exit"],
                    input=f"read_liberty {lib_p}\nexit\n",
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert run.returncode == 0, f"OpenSTA failed on {lib_p.name}: {run.stderr}"
                assert not run.stderr.strip(), f"OpenSTA warning on {lib_p.name}: {run.stderr}"

    # CLI smoke check.
    cli_out = tmp_path / "cli"
    assert views_main(["--wordlines", "4", "--bits", "2", "--output-dir", str(cli_out)]) == 0
    assert (cli_out / "sram6t_hd_32x2.gds").is_file()
    assert (cli_out / "manifest.json").is_file()


def test_chipforge_sram6t_hd_backend_and_behavioral_contract(tmp_path: Path):
    """Verify `"asap7_sram6t_hd"` registration, banking plan, behavioral sim, and iverilog."""
    pytest.importorskip("migen")
    factory = pytest.importorskip("chipforge.memory.factory")
    from migen import run_simulation

    import chipforge_asap7  # noqa: F401
    from chipforge_asap7.chipforge_backend.sram6t_hd import (
        ASAP7_SRAM6T_HD_BACKEND,
        MACRO_WORDS,
        MAX_BITS_BY_WORDS,
        Asap7Sram6tHdBanked,
        Asap7Sram6tHdMultiBank,
        blackbox_verilog,
        macro_views,
        parse_macro_name,
        plan,
    )

    provider = factory.get_provider(ASAP7_SRAM6T_HD_BACKEND)
    assert provider is not None

    for depth, bits in [
        (32, 8),
        (64, 16),
        (256, 64),
        (512, 128),
        (1024, 128),
        (2048, 128),
        (4096, 64),
        (4096, 128),
        (8192, 128),
    ]:
        grid = plan(depth, bits)
        assert grid.words in MACRO_WORDS
        assert grid.depth >= depth and sum(grid.slices) >= bits
        assert all(2 <= b <= MAX_BITS_BY_WORDS[grid.words] for b in grid.slices)
        mem = provider.create_sram(depth, bits)
        assert isinstance(mem, Asap7Sram6tHdBanked)
        assert mem.macro_names == grid.macro_names
        for name in grid.macro_names:
            assert parse_macro_name(name) is not None
            assert f"module {name}(" in blackbox_verilog(name)

    # 64 KiB (4096 x 128) compiles to a single HD macro; 128 KiB (8192 x 128) takes 2 banks.
    p64k = plan(4096, 128)
    assert (p64k.words, p64k.slices, p64k.banks, p64k.tail_words) == (
        4096,
        (128,),
        1,
        None,
    )
    assert p64k.macro_names == ["sram6t_hd_4096x128"]
    p128k = plan(8192, 128)
    assert (p128k.words, p128k.slices, p128k.banks, p128k.tail_words) == (
        4096,
        (128,),
        2,
        None,
    )

    # Heterogeneous tail banks: avoid wasted rows while honoring width caps.
    p_kv = plan(6144, 256)
    assert (p_kv.words, p_kv.slices, p_kv.banks, p_kv.tail_words, p_kv.depth) == (
        4096,
        (128, 128),
        2,
        2048,
        6144,
    )
    assert p_kv.macro_names == ["sram6t_hd_4096x128", "sram6t_hd_2048x128"]
    p_vis = plan(14113, 256)
    assert (p_vis.words, p_vis.slices, p_vis.banks, p_vis.tail_words, p_vis.depth) == (
        4096,
        (128, 128),
        4,
        2048,
        14336,
    )
    assert p_vis.macro_names == ["sram6t_hd_4096x128", "sram6t_hd_2048x128"]
    p_wcap = plan(4100, 256)
    assert p_wcap.tail_words == 1024 and p_wcap.depth == 5120

    mb = provider.create_multibank_sram(512, 128, num_banks=2)
    assert isinstance(mb, Asap7Sram6tHdMultiBank)
    assert mb.macro_names == ["sram6t_hd_256x64"]

    # Behavioral Migen simulation across 2 banks (> 4096 words, 256-word tail).
    depth, bits = 4200, 48
    dut = Asap7Sram6tHdBanked(depth, bits, behavioral=True)
    assert dut.plan.words == 4096 and dut.plan.banks == 2 and dut.plan.tail_words == 256
    rng = random.Random(7)
    addrs = sorted(set(rng.sample(range(depth), 24) + [0, 4095, 4096, depth - 1]))
    ref: dict[int, int] = {}

    def tb():
        for a in addrs:
            val = rng.getrandbits(bits)
            ref[a] = val
            yield dut.cs.eq(1)
            yield dut.we.eq(1)
            yield dut.adr.eq(a)
            yield dut.dat_w.eq(val)
            yield
        for a in addrs:
            yield dut.cs.eq(1)
            yield dut.we.eq(0)
            yield dut.adr.eq(a)
            yield
            yield dut.cs.eq(0)
            yield
            assert (yield dut.dat_r) == ref[a]

    run_simulation(dut, tb())

    # `macro_views` end-to-end via provider helper.
    vpaths = macro_views("sram6t_hd_64x4", root=tmp_path, build=True)
    assert vpaths["gds"].is_file() and vpaths["manifest"].is_file()

    # Optional iverilog co-simulation against `macro_verilog`.
    if shutil.which("iverilog") is not None:
        from migen.fhdl.verilog import convert

        mem = Asap7Sram6tHdBanked(4200, 32)
        assert mem.plan.words == 4096 and mem.plan.banks == 2 and mem.plan.tail_words == 128
        ios = {mem.cs, mem.we, mem.adr, mem.dat_w, mem.dat_r}
        (tmp_path / "dut.v").write_text(str(convert(mem, ios=ios, name="dut")))
        models = [
            macro_verilog(MacroSpec(w_n // 8, b_n))
            for n in mem.macro_names
            for w_n, b_n in [parse_macro_name(n)]
        ]
        (tmp_path / "macros.v").write_text("\n".join(models))
        a_w = len(mem.adr)
        tb_lines = [
            "`timescale 1ns/1ps",
            "module tb;",
            "reg clk = 0, rst = 1, cs = 0, we = 0;",
            f"reg [{a_w - 1}:0] adr = 0;",
            f"reg [31:0] dat_w = 0, ref [0:{mem.depth - 1}], expect;",
            "wire [31:0] dat_r;",
            f"reg known [0:{mem.depth - 1}];",
            "reg check = 0; integer errors = 0, i;",
            "dut dut(.sys_clk(clk), .sys_rst(rst), .cs(cs), .we(we), .adr(adr), .dat_w(dat_w), .dat_r(dat_r));",
            "always #1 clk = ~clk;",
            "always @(posedge clk) begin",
            "  if (check && dat_r !== expect) errors = errors + 1;",
            "  check <= cs && !we && known[adr];",
            "  if (cs && !we) expect <= ref[adr];",
            "  if (cs && we) begin ref[adr] <= dat_w; known[adr] <= 1; end",
            "end",
            "initial begin",
            f"  for (i = 0; i < {mem.depth}; i = i + 1) known[i] = 0;",
            "  @(negedge clk) rst = 0;",
        ]
        span = [0, 1, 4095, 4096, 4199]
        for _ in range(80):
            addr = rng.choice(span)
            w = int(rng.random() < 0.5)
            c = int(rng.random() < 0.85)
            tb_lines.append(
                f"  @(negedge clk) begin cs = {c}; we = {w}; adr = {addr}; "
                f"dat_w = 32'h{rng.getrandbits(32):x}; end"
            )
        tb_lines += [
            "  @(negedge clk) begin cs = 0; we = 0; end",
            "  @(negedge clk);",
            '  if (errors) $display("FAIL %0d", errors); else $display("PASS");',
            "  $finish;",
            "end",
            "endmodule",
        ]
        (tmp_path / "tb.v").write_text("\n".join(tb_lines) + "\n")
        subprocess.run(
            ["iverilog", "-o", str(tmp_path / "sim"), "tb.v", "dut.v", "macros.v"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        run = subprocess.run(["vvp", str(tmp_path / "sim")], cwd=tmp_path, capture_output=True, text=True, check=False)
        assert "PASS" in run.stdout, run.stdout


@pytest.mark.slow
@pytest.mark.parametrize("corner_name", ["typical", "fast", "slow"])
def test_hd_macro_64x2_clocked_spice_across_corners(tmp_path: Path, corner_name: str):
    """Clocked BSIM-CMG 107 full-macro SPICE of `sram6t_hd_64x2` at TT/FF/SS."""
    if shutil.which("ngspice") is None:
        if os.environ.get("ASAP7_REQUIRE_TOOLS"):
            pytest.fail("ngspice not found with ASAP7_REQUIRE_TOOLS=1")
        pytest.skip("needs ngspice")
    spec = MacroSpec(8, 2)
    osdi = default_osdi(tmp_path)
    res = run_macro_bench(
        spec,
        SPICE_CORNERS[corner_name],
        osdi,
        tmp_path / corner_name,
        period=2.0,
        klu=True,
    )
    assert res.passed, f"{spec.name} {corner_name} failed: reads={res.reads} writes={res.writes} errs={res.final_errors}"
    assert res.final_errors == []
    assert res.clk_to_dout_ps is not None and 100.0 < res.clk_to_dout_ps < 500.0
    assert res.min_write_margin_ps is not None and res.min_write_margin_ps > 60.0
    assert res.read_energy_pj is not None and res.read_energy_pj > 0.0
    assert res.write_energy_pj is not None and res.write_energy_pj > 0.0
