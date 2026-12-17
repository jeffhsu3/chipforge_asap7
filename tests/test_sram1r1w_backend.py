"""The ``"asap7"`` 1R1W provider (`chipforge_asap7.chipforge_backend.sram1r1w`)
against chipforge's 1R1W contract.  Needs a chipforge with
``chipforge.memory.two_port``."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("migen")
two_port = pytest.importorskip("chipforge.memory.two_port")

from chipforge_asap7.chipforge_backend.sram1r1w import (
    DEFAULT_MAX_WORDS,
    MACRO_WORDS,
    Asap7TwoPortSram,
    Asap7TwoPortSramProvider,
    Plan,
    macro_views,
    plan,
)
from chipforge_asap7.sram1r1w.macro import MAX_BITS, MAX_BITS_BY_WORDS

SHAPES = [
    (32, 8),
    (64, 8),
    (100, 3),
    (1, 1),
    (256, 16),
    (300, 60),
    (512, 32),
    (128, 32),
    (256, 64),
    (1024, 64),
    (1025, 65),
]


def test_plan_collapses_kv_metadata_bank_without_depth_mux():
    grid = plan(512, 32)
    assert grid.words == 512
    assert grid.banks == 1
    assert grid.slices == (32,)
    assert grid.macro_names == ["sram1r1w_512x32"]

    for words, bits, expected_name in (
        (1024, 32, "sram1r1w_1024x32"),
        (512, 64, "sram1r1w_512x64"),
        (1024, 64, "sram1r1w_1024x64"),
    ):
        g = plan(words, bits, max_words=1024)
        assert g.words == words
        assert g.banks == 1
        assert g.slices == (bits,)
        assert g.macro_names == [expected_name]

    kv_head = plan(1024, 128, max_words=1024)
    assert kv_head.words == 1024
    assert kv_head.banks == 1
    assert kv_head.slices == (64, 64)
    assert kv_head.macro_names == ["sram1r1w_1024x64"]

    kv_deep = plan(2048, 128, max_words=1024)
    assert kv_deep.words == 1024
    assert kv_deep.banks == 2
    assert kv_deep.slices == (64, 64)
    assert kv_deep.macro_names == ["sram1r1w_1024x64"]

    # By default the same KV head is one bank of 1024-word macros; capped at
    # 512 words, two banks.
    assert plan(1024, 128) == Plan(1024, (64, 64), 1)
    assert plan(1024, 128, max_words=512) == Plan(512, (64, 64), 2)

    capped = plan(128, 64)
    assert capped.words == 128
    assert capped.banks == 1
    assert capped.slices == (32, 32)
    assert capped.macro_names == ["sram1r1w_128x32"]


def test_plan_caps_macro_depth_when_asked():
    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.sram1r1w.views import estimate_timing

    assert DEFAULT_MAX_WORDS == 1024
    assert plan(1024, 64) == Plan(1024, (64,), 1)
    assert plan(1025, 64) == Plan(1024, (64,), 2)
    assert plan(1024, 64, max_words=512) == Plan(512, (64,), 2)
    assert plan(100, 8, max_words=64) == Plan(64, (8,), 2)
    with pytest.raises(ValueError, match="max_words"):
        plan(64, 8, max_words=300)
    with pytest.raises(ValueError, match="max_words"):
        Asap7TwoPortSramProvider(max_words=2048)
    assert Asap7TwoPortSramProvider().create_1r1w_sram(1024, 64).macro_names == [
        "sram1r1w_1024x64"
    ]
    capped = Asap7TwoPortSramProvider(max_words=512).create_1r1w_sram(1024, 64)
    assert capped.macro_names == ["sram1r1w_512x64"]
    # Why the default may be the deepest: at ss every depth's widest macro
    # fits a 500 MHz clock.
    for words in MACRO_WORDS:
        spec = MacroSpec(words // 4, MAX_BITS_BY_WORDS[words])
        assert estimate_timing(spec, "ss").min_period_ps < 2000, spec.name


def test_importing_the_package_registers_the_provider():
    import chipforge_asap7  # noqa: F401

    provider = two_port.get_two_port_provider("asap7")
    assert isinstance(provider.create_1r1w_sram(64, 8), Asap7TwoPortSram)


@pytest.mark.parametrize("depth, bits", SHAPES)
def test_the_grid_holds_the_memory_in_macros_the_compiler_builds(depth, bits):
    grid = plan(depth, bits)
    assert grid.words in MACRO_WORDS and grid.depth >= depth
    assert sum(grid.slices) >= bits and all(
        2 <= b <= MAX_BITS_BY_WORDS[grid.words] <= MAX_BITS for b in grid.slices
    )
    assert max(grid.slices) - min(grid.slices) <= 1  # as even as can be
    memory = Asap7TwoPortSram(depth, bits)
    assert memory.macro_names == grid.macro_names
    assert (memory.width, len(memory.rd_adr)) == (
        bits,
        two_port.address_bits(grid.depth),
    )


@pytest.mark.parametrize("depth, bits", SHAPES)
def test_the_grid_keeps_the_contract(depth, bits):
    two_port.check_two_port(Asap7TwoPortSram(depth, bits, behavioral=True), cycles=300)


def _testbench(depth: int, bits: int, cycles: int, seed: int = 1) -> str:
    """Random reads and writes, each read checked against a reference memory
    one edge later, but for a word written at the same edge."""
    rng = random.Random(seed)
    a = two_port.address_bits(depth)
    lines = [
        "`timescale 1ns/1ps",
        "module tb;",
        "reg clk = 0, rst = 1, we = 0, re = 0;",
        f"reg [{a - 1}:0] wr_adr = 0, rd_adr = 0;",
        f"reg [{bits - 1}:0] dat_w = 0, ref [0:{depth - 1}], expect;",
        f"wire [{bits - 1}:0] dat_r;",
        f"reg known [0:{depth - 1}];",
        "reg check = 0; integer errors = 0, i;",
        "dut dut(.sys_clk(clk), .sys_rst(rst), .we(we), .wr_adr(wr_adr), .dat_w(dat_w),",
        "        .re(re), .rd_adr(rd_adr), .dat_r(dat_r));",
        "always #1 clk = ~clk;",
        "always @(posedge clk) begin",
        "  if (check && dat_r !== expect) begin errors = errors + 1;",
        '    $display("t=%0t dat_r %h expected %h", $time, dat_r, expect); end',
        "  check <= re && known[rd_adr] && !(we && wr_adr == rd_adr);",
        "  if (re) expect <= ref[rd_adr];",
        "  if (we) begin ref[wr_adr] <= dat_w; known[wr_adr] <= 1; end",
        "end",
        "initial begin",
        f"  for (i = 0; i < {depth}; i = i + 1) known[i] = 0;",
        "  @(negedge clk) rst = 0;",
    ]
    span = rng.sample(range(depth), min(depth, 48)) + [depth - 1, 0]
    for _ in range(cycles):
        wa, ra = rng.choice(span), rng.choice(span)
        if rng.random() < 0.15:
            ra = wa
        lines.append(
            f"  @(negedge clk) begin we = {int(rng.random() < 0.5)}; wr_adr = {wa}; "
            f"dat_w = {bits}'h{rng.getrandbits(bits):x}; re = {int(rng.random() < 0.6)}; rd_adr = {ra}; end"
        )
    lines += [
        "  @(negedge clk) begin we = 0; re = 0; end",
        "  @(negedge clk);",
        '  if (errors) $display("FAIL %0d", errors); else $display("PASS");',
        "  $finish;",
        "end",
        "endmodule",
    ]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("depth, bits", [(300, 60), (64, 2)])
def test_the_macros_verilog_models_keep_the_contract(tmp_path: Path, depth, bits):
    """The hard grid, its Instances on the macros' own Verilog models
    (`sram1r1w.views.macro_verilog`), in Icarus."""
    if shutil.which("iverilog") is None:
        pytest.skip("needs iverilog")
    from migen.fhdl.verilog import convert

    from chipforge_asap7.sram1r1w.periphery import MacroSpec
    from chipforge_asap7.sram1r1w.views import macro_verilog

    memory = Asap7TwoPortSram(depth, bits)
    ios = {
        memory.we,
        memory.wr_adr,
        memory.dat_w,
        memory.re,
        memory.rd_adr,
        memory.dat_r,
    }
    (tmp_path / "dut.v").write_text(str(convert(memory, ios=ios, name="dut")))
    models = [
        macro_verilog(MacroSpec(memory.plan.words // 4, int(n.split("x")[1])))
        for n in memory.macro_names
    ]
    (tmp_path / "macros.v").write_text("\n".join(models))
    (tmp_path / "tb.v").write_text(_testbench(memory.depth, bits, 400))
    subprocess.run(["iverilog", "-o", str(tmp_path / "sim"), "tb.v", "dut.v", "macros.v"],
                   cwd=tmp_path, check=True, capture_output=True, text=True)  # fmt: skip
    run = subprocess.run(
        ["vvp", str(tmp_path / "sim")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "PASS" in run.stdout, run.stdout[-2000:]


def test_macro_views_are_written_once(tmp_path: Path, monkeypatch):
    from chipforge_asap7.sram1r1w import views

    calls = []

    def fake(spec, out, cells=None, timing_report=None):
        calls.append((spec.name, timing_report))
        out.mkdir(parents=True, exist_ok=True)
        paths = {k: out / f"{spec.name}.{k}" for k in ("gds", "cdl", "lef", "v")}
        paths |= {c: out / f"{spec.name}_{c}.lib" for c in views.CORNERS}
        paths["manifest"] = out / "manifest.json"
        for p in paths.values():
            p.write_text("")
        return paths

    monkeypatch.setattr(views, "write_views", fake)
    first = macro_views("sram1r1w_64x8", tmp_path)
    assert macro_views("sram1r1w_64x8", tmp_path) == first and calls == [
        ("sram1r1w_64x8", None)
    ]
    assert first["lef"] == tmp_path / "sram1r1w_64x8" / "sram1r1w_64x8.lef"
    assert first["manifest"] == tmp_path / "sram1r1w_64x8" / "manifest.json"
    # Removing manifest.json or supplying timing_report triggers regeneration cleanly.
    first["manifest"].unlink()
    macro_views("sram1r1w_64x8", tmp_path)
    assert len(calls) == 2
    timing_json = tmp_path / "timing.json"
    macro_views("sram1r1w_64x8", tmp_path, timing_report=timing_json)
    assert calls[-1] == ("sram1r1w_64x8", timing_json)
    macro_views("sram1r1w_1024x64", tmp_path)
    assert calls[-1] == ("sram1r1w_1024x64", None)
    with pytest.raises(ValueError, match="words"):
        macro_views("sram1r1w_2048x8", tmp_path)
    with pytest.raises(ValueError):
        macro_views("sram1r1w_128x33", tmp_path)


def test_the_provider_owns_its_macros_for_the_flow(tmp_path: Path, monkeypatch):
    import chipforge_asap7  # noqa: F401
    from chipforge_asap7.chipforge_backend import sram1r1w

    monkeypatch.setattr(sram1r1w, "rom_macros_dir", lambda: tmp_path)
    assert two_port.is_two_port_macro("sram1r1w_128x32")
    assert two_port.is_two_port_macro("sram1r1w_1024x64")
    for name in (
        "sram1r1w_128x33",
        "sram1r1w_1024x65",
        "sram1r1w_2048x32",
        "sram1r1w_96x8",
        "sram1r1w_64x1",
        "sram_x64y8",
        "srambank_64x4x64_6t122",
    ):
        assert not two_port.is_two_port_macro(name)
    views = two_port.two_port_collateral("sram1r1w_64x8")  # not built
    assert (
        views.lef == tmp_path / "asap7_sram1r1w" / "sram1r1w_64x8" / "sram1r1w_64x8.lef"
    )
    assert views.lib.name == "sram1r1w_64x8_tt.lib" and set(views.libs) == {
        "tt",
        "ff",
        "ss",
    }
    assert not views.complete()
    assert two_port.two_port_collateral("srambank_64x4x64_6t122") is None
