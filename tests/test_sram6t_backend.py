"""Tests for `chipforge_asap7.sram6t.views` and the ``"asap7_sram6t"`` SRAM provider."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("migen")
factory = pytest.importorskip("chipforge.memory.factory")

from migen import run_simulation

from chipforge_asap7.chipforge_backend.sram6t import (
    ASAP7_SRAM6T_BACKEND,
    MACRO_WORDS,
    MAX_BITS_BY_WORDS,
    Asap7Sram6tBanked,
    Asap7Sram6tMultiBank,
    blackbox_verilog,
    macro_views,
    parse_macro_name,
    plan,
)
from chipforge_asap7.sram6t.periphery import MacroSpec
from chipforge_asap7.sram6t.views import macro_verilog

SHAPES = [(32, 8), (64, 16), (128, 32), (256, 64), (512, 64), (512, 128), (1024, 64), (1024, 128),
          (1024, 148), (2048, 64), (2048, 128), (4096, 64), (58104, 128)]  # fmt: skip


def test_importing_package_registers_asap7_sram6t_provider():
    import chipforge_asap7  # noqa: F401

    provider = factory.get_provider(ASAP7_SRAM6T_BACKEND)
    assert provider is not None
    sram = provider.create_sram(256, 128)
    assert isinstance(sram, Asap7Sram6tBanked)
    assert sram.macro_names == ["sram6t_256x64"]
    sram1024 = provider.create_sram(1024, 128)
    assert isinstance(sram1024, Asap7Sram6tBanked)
    assert sram1024.macro_names == ["sram6t_1024x128"]
    assert (sram1024.plan.banks, sram1024.plan.slices) == (1, (128,))
    # Past 128 bits the word is cut evenly; 512 words still stop at 64 bits.
    assert provider.create_sram(1024, 148).plan.slices == (74, 74)
    assert provider.create_sram(512, 128).plan.slices == (64, 64)
    deep128 = provider.create_sram(4096, 128)
    assert deep128.macro_names == ["sram6t_2048x128"] and deep128.plan.banks == 2
    sram2048 = provider.create_sram(2048, 64)
    assert sram2048.macro_names == ["sram6t_2048x64"] and sram2048.plan.banks == 1
    deep = provider.create_sram(4096, 64)
    assert deep.macro_names == ["sram6t_2048x64"] and deep.plan.banks == 2
    mb = provider.create_multibank_sram(512, 128, num_banks=2)
    assert isinstance(mb, Asap7Sram6tMultiBank)
    assert mb.macro_names == ["sram6t_256x64"]


@pytest.mark.parametrize("depth, bits", SHAPES)
def test_plan_and_grid_invariants(depth, bits):
    grid = plan(depth, bits)
    assert grid.words in MACRO_WORDS
    assert grid.depth >= depth
    assert sum(grid.slices) >= bits
    max_b = MAX_BITS_BY_WORDS[grid.words]
    assert all(2 <= b <= max_b for b in grid.slices)
    assert max(grid.slices) - min(grid.slices) <= 1
    mem = Asap7Sram6tBanked(depth, bits)
    assert mem.macro_names == grid.macro_names
    for name in grid.macro_names:
        assert parse_macro_name(name) is not None
        assert f"module {name}(" in blackbox_verilog(name)


def test_behavioral_banked_1rw_contract():
    """Verify 1-cycle synchronous read, bank selection, and DOUT hold across writes/idle."""
    depth, bits = 2100, 48
    dut = Asap7Sram6tBanked(depth, bits, behavioral=True)
    assert dut.plan.words == 2048 and dut.plan.banks == 2
    ref: dict[int, int] = {}
    rng = random.Random(7)
    addrs = sorted(set(rng.sample(range(depth), 32) + [0, 2047, 2048, depth - 1]))

    def tb():
        # Write every address first.
        for a in addrs:
            val = rng.getrandbits(bits)
            ref[a] = val
            yield dut.cs.eq(1)
            yield dut.we.eq(1)
            yield dut.adr.eq(a)
            yield dut.dat_w.eq(val)
            yield
        # Read back and verify 1-cycle latency + hold across idle cycles.
        last_expected = None
        for a in addrs:
            yield dut.cs.eq(1)
            yield dut.we.eq(0)
            yield dut.adr.eq(a)
            yield
            last_expected = ref[a]
            # Check on the next cycle (sync read output).
            yield dut.cs.eq(0)
            yield
            assert (yield dut.dat_r) == last_expected

    run_simulation(dut, tb())


def test_verilog_models_keep_1rw_contract(tmp_path: Path):
    """Simulate hard Asap7Sram6tBanked Instances against `sram6t.views.macro_verilog`."""
    if shutil.which("iverilog") is None:
        pytest.skip("needs iverilog")
    from migen.fhdl.verilog import convert

    depth, bits = 2100, 48
    mem = Asap7Sram6tBanked(depth, bits)
    assert mem.plan.words == 2048 and mem.plan.banks == 2
    ios = {mem.cs, mem.we, mem.adr, mem.dat_w, mem.dat_r}
    (tmp_path / "dut.v").write_text(str(convert(mem, ios=ios, name="dut")))
    models = [
        macro_verilog(MacroSpec(mem.plan.words // 8, int(n.split("x")[1])))
        for n in mem.macro_names
    ]
    (tmp_path / "macros.v").write_text("\n".join(models))

    a = len(mem.adr)
    rng = random.Random(11)
    lines = [
        "`timescale 1ns/1ps",
        "module tb;",
        "reg clk = 0, rst = 1, cs = 0, we = 0;",
        f"reg [{a - 1}:0] adr = 0;",
        f"reg [{bits - 1}:0] dat_w = 0, ref [0:{mem.depth - 1}], expect;",
        f"wire [{bits - 1}:0] dat_r;",
        f"reg known [0:{mem.depth - 1}];",
        "reg check = 0; integer errors = 0, i;",
        "dut dut(.sys_clk(clk), .sys_rst(rst), .cs(cs), .we(we), .adr(adr), .dat_w(dat_w), .dat_r(dat_r));",
        "always #1 clk = ~clk;",
        "always @(posedge clk) begin",
        "  if (check && dat_r !== expect) begin errors = errors + 1;",
        '    $display("t=%0t dat_r %h expected %h", $time, dat_r, expect); end',
        "  check <= cs && !we && known[adr];",
        "  if (cs && !we) expect <= ref[adr];",
        "  if (cs && we) begin ref[adr] <= dat_w; known[adr] <= 1; end",
        "end",
        "initial begin",
        f"  for (i = 0; i < {mem.depth}; i = i + 1) known[i] = 0;",
        "  @(negedge clk) rst = 0;",
    ]
    span = rng.sample(range(depth), 40) + [0, 2047, 2048, depth - 1]
    for _ in range(300):
        addr = rng.choice(span)
        w = int(rng.random() < 0.5)
        c = int(rng.random() < 0.85)
        lines.append(
            f"  @(negedge clk) begin cs = {c}; we = {w}; adr = {addr}; "
            f"dat_w = {bits}'h{rng.getrandbits(bits):x}; end"
        )
    lines += [
        "  @(negedge clk) begin cs = 0; we = 0; end",
        "  @(negedge clk);",
        '  if (errors) $display("FAIL %0d", errors); else $display("PASS");',
        "  $finish;",
        "end",
        "endmodule",
    ]
    (tmp_path / "tb.v").write_text("\n".join(lines) + "\n")
    subprocess.run(
        ["iverilog", "-o", str(tmp_path / "sim"), "tb.v", "dut.v", "macros.v"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run(
        ["vvp", str(tmp_path / "sim")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "PASS" in run.stdout, run.stdout[-2000:]


def test_real_write_views_sram6t_64x8(tmp_path: Path):
    """Draw real `sram6t_64x8` GDS/CDL/LEF/Verilog/Liberty/manifest and verify pin contracts."""
    import json

    paths = macro_views("sram6t_64x8", root=tmp_path, build=True)
    for key in ("gds", "cdl", "lef", "v", "tt", "ff", "ss", "manifest"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0
    lef = paths["lef"].read_text()
    assert "MACRO sram6t_64x8" in lef
    for pin in (
        "CLK",
        "CEB",
        "WEB",
        "ADDR[0]",
        "ADDR[5]",
        "DIN[0]",
        "DIN[7]",
        "DOUT[0]",
        "DOUT[7]",
        "VDD",
        "VSS",
    ):
        assert f"PIN {pin}" in lef
    tt = paths["tt"].read_text()
    assert "cell(sram6t_64x8)" in tt
    assert "bus(ADDR)" in tt and "bus(DIN)" in tt and "bus(DOUT)" in tt
    assert "lu_table_template (sram_delay_3x4)" in tt
    assert "power_lut_template (sram_clk_power_1x3)" in tt
    assert "cell_leakage_power :" in tt
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["top_cell"] == "sram6t_64x8"
    assert manifest["family"] == "sram6t"
    assert manifest["timing"]["source"] == "estimate"


@pytest.mark.parametrize(
    ("words", "top_addr", "bits"),
    [(512, 8, 64), (1024, 9, 64), (2048, 10, 64), (1024, 9, 128), (2048, 10, 128)],
)
def test_real_write_views_sram6t_deep(tmp_path: Path, words, top_addr, bits):
    """Draw real `sram6t_512x64` (WL=64), `sram6t_1024x64` (WL=128) and
    `sram6t_2048x64` (WL=256) GDS/CDL/LEF/Verilog/Liberty/manifest, and the
    128-bit macros of the two deepest."""
    import json

    name = f"sram6t_{words}x{bits}"
    paths = macro_views(name, root=tmp_path, build=True)
    for key in ("gds", "cdl", "lef", "v", "tt", "ff", "ss", "manifest"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0
    lef = paths["lef"].read_text()
    assert f"MACRO {name}" in lef
    for pin in (
        "CLK",
        "CEB",
        "WEB",
        "ADDR[0]",
        f"ADDR[{top_addr}]",
        "DIN[0]",
        f"DIN[{bits - 1}]",
        "DOUT[0]",
        f"DOUT[{bits - 1}]",
        "VDD",
        "VSS",
    ):
        assert f"PIN {pin}" in lef
    assert f"PIN DIN[{bits}]" not in lef
    tt = paths["tt"].read_text()
    ss = paths["ss"].read_text()
    assert f"cell({name})" in tt
    assert "lu_table_template (sram_delay_3x4)" in tt
    assert "power_lut_template (sram_clk_power_1x3)" in tt
    assert "power_lut_template (sram_dout_power_1x4)" in tt
    assert 'when : "CEB";' in tt
    assert 'when : "!CEB & WEB";' in tt
    assert 'when : "!CEB & !WEB";' in tt
    assert "cell_leakage_power :" in tt
    assert "operating_conditions (PVT_ss)" in ss
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["top_cell"] == name
    c_t = manifest["timing"]["corners"]
    assert c_t["ff"]["clk_q_nom_ps"] < c_t["tt"]["clk_q_nom_ps"] < c_t["ss"]["clk_q_nom_ps"]
    assert c_t["ff"]["min_period_ps"] < c_t["tt"]["min_period_ps"] < c_t["ss"]["min_period_ps"]
    e_tt = manifest["power"]["corners"]["tt"]["mode_energy_pj"]
    assert 0 < e_tt["idle"] < min(e_tt["read"], e_tt["write"])
