"""The ASAP7 split-6T 1RW SRAM (`chipforge_asap7.sram6t`) behind chipforge's
single-port ``SRAMProvider`` contract (``chipforge.memory.factory``), registered
as ``"asap7_sram6t"``.

One drawn macro holds ``32``, ``64``, ``128``, ``256``, ``512``, ``1024``, or
``2048`` words (4 to 256 word slots per side of the split sense spine) with up
to 128 bits at 1024 and 2048 words, 64 bits at 256 and 512 words, 32 bits at
128 words and 16 bits at 32/64 words.  Larger memories tile evenly in width
slices and depth banks, matching ``sram1r1w``'s banking discipline with
one-hot ``CEB`` bank gating and a 1-cycle synchronous read contract.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from chipforge.memory.factory import register_provider
from chipforge.memory.sram_fabric import SHARED_ADDR_BANKS
from migen import Case, ClockSignal, If, Instance, Memory, Module, Signal

from .paths import rom_macros_dir

__all__ = [
    "ASAP7_SRAM6T_BACKEND",
    "MACRO_WORDS",
    "MAX_BITS_BY_WORDS",
    "Asap7Sram6tBanked",
    "Asap7Sram6tMultiBank",
    "Asap7Sram6tProvider",
    "Plan",
    "blackbox_verilog",
    "macro_views",
    "parse_macro_name",
    "plan",
    "register_asap7_sram6t_backend",
]

ASAP7_SRAM6T_BACKEND = "asap7_sram6t"
#: Drawn split-6T word depths (8 * wordlines for wordlines in 4, 8, ..., 256).
MACRO_WORDS = (32, 64, 128, 256, 512, 1024, 2048)
#: Maximum bits per drawn macro at each depth.  Past 64 bits a macro draws
#: its wordlines wide and senses later (`sram6t.periphery.WIDE_WORDLINE_BITS`),
#: so a word of 65 to 128 bits is one slower macro where it was two.  512
#: words stop at 64 bits: 512 x 128 has no M5 tracks left for its data lines.
MAX_BITS_BY_WORDS = {32: 16, 64: 16, 128: 32, 256: 64, 512: 64, 1024: 128, 2048: 128}
#: Narrowest valid split-6T macro: one bit per half word.
MIN_BITS = 2


def _addr_bits(depth: int) -> int:
    return max(1, (int(depth) - 1).bit_length())


@dataclass(frozen=True)
class Plan:
    """A single-port memory's macro grid: `banks` deep, one macro per slice in each."""

    words: int  # per macro
    slices: tuple[int, ...]  # bits per macro, low bits first
    banks: int

    @property
    def depth(self) -> int:
        return self.words * self.banks

    def macro_name(self, bits: int) -> str:
        return f"sram6t_{self.words}x{bits}"

    @property
    def macro_names(self) -> list[str]:
        """Each distinct macro, in slice order."""
        return list(dict.fromkeys(self.macro_name(b) for b in self.slices))


def plan(depth: int, bits: int) -> Plan:
    """The grid of split-6T macros holding `depth` words of `bits` bits."""
    if depth < 1 or bits < 1:
        raise ValueError(f"a 6T SRAM needs words and bits, got {depth}x{bits}")
    words = next((w for w in MACRO_WORDS if depth <= w), MACRO_WORDS[-1])
    max_bits = MAX_BITS_BY_WORDS[words]
    n = ceil(bits / max_bits)
    base, extra = divmod(bits, n)
    slices = tuple(max(MIN_BITS, base + (k < extra)) for k in range(n))
    return Plan(words, slices, ceil(depth / words))


class _MacroModel(Module):
    """Behavioural Migen model matching ``sram6t.views.macro_verilog``."""

    def __init__(self, words: int, bits: int):
        a = _addr_bits(words)
        self.CEB = Signal(reset=1)
        self.WEB = Signal(reset=1)
        self.ADDR = Signal(a)
        self.DIN = Signal(bits)
        self.DOUT = Signal(bits)
        self.specials.mem = mem = Memory(bits, words)
        wp = mem.get_port(write_capable=True, read_capable=False)
        rp = mem.get_port(async_read=True)
        self.specials += [wp, rp]
        self.comb += [
            wp.adr.eq(self.ADDR),
            wp.dat_w.eq(self.DIN),
            wp.we.eq(~self.CEB & ~self.WEB),
            rp.adr.eq(self.ADDR),
        ]
        self.sync += If(~self.CEB & self.WEB, self.DOUT.eq(rp.dat_r))


class Asap7Sram6tBanked(Module):
    """Single-port 1RW SRAM grid built from `chipforge_asap7.sram6t` macros.

    Signals match ``OpenFinRamSramMacro`` / ``OpenFinRamSramBanked`` so it is a
    drop-in ``SRAMProvider`` backend for both ``CompiledVectorPipeline`` and
    ``BankedKVRingMemory``: ``adr``, ``dat_w``, ``dat_r`` (1-cycle sync read),
    ``we``, ``cs`` (default 1).
    """

    def __init__(self, depth: int, total_bits: int, behavioral: bool = False):
        grid = plan(depth, total_bits)
        self.plan = grid
        self.depth = grid.depth
        self.width = total_bits
        self.num_banks = grid.banks
        self.behavioral = behavioral
        self.macro_names = [] if behavioral else grid.macro_names
        self.macro_name = grid.macro_names[0]

        a = _addr_bits(self.depth)
        self.adr = Signal(a, name="adr")
        self.dat_w = Signal(total_bits, name="dat_w")
        self.dat_r = Signal(total_bits, name="dat_r")
        self.we = Signal(name="we")
        self.cs = Signal(name="cs", reset=1)

        local = _addr_bits(grid.words)
        wide = sum(grid.slices)
        din = Signal(wide, name="din")
        self.comb += din.eq(self.dat_w)

        bank_sel = self.adr[local:] if grid.banks > 1 else 0
        bank_sel_r = Signal(max=max(grid.banks, 2), name="rd_bank")
        if grid.banks > 1:
            self.sync += If(self.cs & ~self.we, bank_sel_r.eq(bank_sel))

        outs: list[Signal] = []
        web = Signal(name="web")
        self.comb += web.eq(~self.we)
        for b in range(grid.banks):
            ceb = Signal(name=f"ceb{b}")
            dout = Signal(wide, name=f"dout{b}")
            if grid.banks == 1:
                self.comb += ceb.eq(~self.cs)
            else:
                self.comb += ceb.eq(~(self.cs & (bank_sel == b)))
            lo = 0
            for k, bits in enumerate(grid.slices):
                hi = lo + bits
                pins = {
                    "CEB": ceb,
                    "WEB": web,
                    "ADDR": self.adr[:local],
                    "DIN": din[lo:hi],
                    "DOUT": dout[lo:hi],
                }
                if behavioral:
                    model = _MacroModel(grid.words, bits)
                    setattr(self.submodules, f"m{b}_{k}", model)
                    for pin, net in pins.items():
                        self.comb += (
                            net.eq(model.DOUT)
                            if pin == "DOUT"
                            else getattr(model, pin).eq(net)
                        )
                else:
                    self.specials += Instance(
                        grid.macro_name(bits),
                        name=f"m{b}_{k}",
                        i_CLK=ClockSignal(),
                        **{
                            ("o_" if pin == "DOUT" else "i_") + pin: net
                            for pin, net in pins.items()
                        },
                    )
                lo = hi
            outs.append(dout)

        if grid.banks == 1:
            self.comb += self.dat_r.eq(outs[0][:total_bits])
        else:
            self.comb += Case(
                bank_sel_r,
                {b: self.dat_r.eq(outs[b][:total_bits]) for b in range(grid.banks)},
            )


class Asap7Sram6tMultiBank(Module):
    """N independently addressed single-port 6T SRAM banks (``mb_sram`` contract)."""

    sram_fabric_spec = SHARED_ADDR_BANKS

    def __init__(
        self,
        depth_per_bank: int,
        total_bits: int,
        num_banks: int = 2,
        behavioral: bool = False,
    ):
        self.num_banks = num_banks
        self.depth_per_bank = depth_per_bank
        self.total_depth = depth_per_bank * num_banks
        self.width = total_bits

        addr_bits = _addr_bits(depth_per_bank)
        self.bank_adr = [
            Signal(addr_bits, name=f"mb_adr_{i}") for i in range(num_banks)
        ]
        self.bank_dat_w = [
            Signal(total_bits, name=f"mb_dat_w_{i}") for i in range(num_banks)
        ]
        self.bank_dat_r = [
            Signal(total_bits, name=f"mb_dat_r_{i}") for i in range(num_banks)
        ]
        self.bank_we = [Signal(name=f"mb_we_{i}") for i in range(num_banks)]

        names: list[str] = []
        for i in range(num_banks):
            bank = Asap7Sram6tBanked(
                depth=depth_per_bank, total_bits=total_bits, behavioral=behavioral
            )
            setattr(self.submodules, f"bank{i}", bank)
            names.extend(bank.macro_names or [bank.macro_name])
            self.comb += [
                bank.adr.eq(self.bank_adr[i]),
                bank.dat_w.eq(self.bank_dat_w[i]),
                bank.we.eq(self.bank_we[i]),
                self.bank_dat_r[i].eq(bank.dat_r),
            ]
        self.macro_names = list(dict.fromkeys(names))
        self.macro_name = self.macro_names[0] if self.macro_names else ""


class Asap7Sram6tProvider:
    """``SRAMProvider`` backed by `chipforge_asap7.sram6t` split-6T macros."""

    def create_sram(
        self, depth: int, total_bits: int, behavioral: bool = False
    ) -> Module:
        return Asap7Sram6tBanked(
            depth=depth, total_bits=total_bits, behavioral=behavioral
        )

    def create_multibank_sram(
        self,
        total_depth: int,
        total_bits: int,
        num_banks: int = 2,
        behavioral: bool = False,
    ) -> Module:
        depth_per_bank = max(1, (total_depth + num_banks - 1) // num_banks)
        return Asap7Sram6tMultiBank(
            depth_per_bank=depth_per_bank,
            total_bits=total_bits,
            num_banks=num_banks,
            behavioral=behavioral,
        )


def parse_macro_name(name: str) -> tuple[int, int] | None:
    """``(words, bits)`` of a split-6T macro this compiler builds, or None."""
    m = re.fullmatch(r"sram6t_(\d+)x(\d+)", name)
    if m is None:
        return None
    words, bits = int(m[1]), int(m[2])
    if words not in MACRO_WORDS:
        return None
    return (words, bits) if MIN_BITS <= bits <= MAX_BITS_BY_WORDS[words] else None


def blackbox_verilog(name: str) -> str:
    """Yosys blackbox stub for one `sram6t_<words>x<bits>` macro."""
    shape = parse_macro_name(name)
    if shape is None:
        raise ValueError(f"Unrecognized sram6t macro name: {name!r}")
    words, bits = shape
    abits = _addr_bits(words)
    return (
        f"(* blackbox *) module {name}("
        f"input CLK, CEB, WEB, input [{abits - 1}:0] ADDR, "
        f"input [{bits - 1}:0] DIN, output [{bits - 1}:0] DOUT); endmodule\n"
    )


def macro_views(
    name: str,
    root: Path | None = None,
    build: bool = True,
    timing_report: Path | None = None,
) -> dict[str, Path]:
    """The views of macro `name` (``sram6t_<words>x<bits>``) under `root`
    (default ``rom_macros_dir() / "asap7_sram6t"``): ``gds``, ``cdl``, ``lef``,
    ``v``, ``tt``/``ff``/``ss`` Liberty, and ``manifest`` (``manifest.json``).
    When `build` is true, regenerates if any view or ``manifest.json`` is
    missing or when `timing_report` is supplied."""
    from ..sram6t.periphery import MacroSpec
    from ..sram6t.views import CORNERS, write_views

    shape = parse_macro_name(name)
    if shape is None:
        raise ValueError(
            f"{name}: not a macro this compiler builds: sram6t_<words>x<bits>, "
            f"words in {MACRO_WORDS}"
        )
    words, bits = shape
    out = (root or rom_macros_dir() / "asap7_sram6t") / name
    paths = {k: out / f"{name}.{k}" for k in ("gds", "cdl", "lef", "v")}
    paths |= {c: out / f"{name}_{c}.lib" for c in CORNERS}
    paths["manifest"] = out / "manifest.json"
    if build and (timing_report is not None or not all(p.is_file() for p in paths.values())):
        if timing_report is None:
            paths = write_views(MacroSpec(words // 8, bits), out)
        else:
            paths = write_views(
                MacroSpec(words // 8, bits), out, timing_report=timing_report
            )
    return paths


def register_asap7_sram6t_backend() -> None:
    """Register the ``"asap7_sram6t"`` single-port 6T SRAM provider."""
    register_provider(ASAP7_SRAM6T_BACKEND, Asap7Sram6tProvider())
