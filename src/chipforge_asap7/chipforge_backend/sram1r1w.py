"""The ASAP7 8T 1R1W SRAM (`chipforge_asap7.sram1r1w`) behind chipforge's
1R1W contract (``chipforge.memory.two_port``), as the ``"asap7"`` provider.

One macro holds 32, 64, 128, 256, 512, or 1024 words (8, 16, 32, 64, 128, or
256 wordlines) of up to 32 bits at 32 to 128 words and 64 bits at 256 to 1024
words (`MAX_BITS_BY_WORDS`).  A memory is a grid of them, of macros no
deeper than ``max_words`` (`DEFAULT_MAX_WORDS`, 1024, unless asked):

- its word is cut into ``ceil(bits / max_bits)`` slices as even as can be,
  side by side on the same addresses;
- its depth into banks of `plan`'s macro depth, each bank enabled by the
  high address bits: a write's ``WEB`` and a read's ``REB`` go low in the
  bank addressed, and ``dat_r`` takes the bank of the last read (held in a
  register that changes only on a read, as each macro's ``DOUT`` does).

Each macro acts at ``CLK`` rising, so the grid keeps the contract's one-cycle
read and its undefined read of a word written at the same edge.  A one-bit
memory uses a two-bit macro (the narrowest) and ignores the other bit.

Elaboration only names the macros (``macro_names``); the provider owns those
names for chipforge's flow (``owns_macro``, ``macro_collateral``).  `macro_views` draws a
macro and writes its GDS, CDL, LEF, Verilog model and Liberty (estimated:
`chipforge_asap7.sram1r1w.views`) under
``rom_macros_dir() / "asap7_sram1r1w" / <name>``, once.  With
``behavioral=True`` each macro is a migen model of the macro's Verilog, so
the grid simulates (`chipforge.memory.two_port.check_two_port`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from chipforge.memory.two_port import (
    READ_DURING_WRITE,
    READ_LATENCY,
    TwoPortCollateral,
    address_bits,
    register_two_port_provider,
)
from migen import Case, ClockSignal, If, Instance, Memory, Module, Signal

from ..sram1r1w.periphery import MACRO_WORDS, MAX_BITS, MAX_BITS_BY_WORDS
from .paths import rom_macros_dir

__all__ = [
    "ASAP7_1R1W_BACKEND",
    "DEFAULT_MAX_WORDS",
    "MACRO_WORDS",
    "MAX_BITS",
    "MAX_BITS_BY_WORDS",
    "Asap7TwoPortSram",
    "Plan",
    "macro_views",
    "parse_macro_name",
    "plan",
    "register_asap7_1r1w_backend",
]

ASAP7_1R1W_BACKEND = "asap7"
#: The narrowest macro: one bit per half word.
MIN_BITS = 2
#: The deepest macro `plan` picks unless told otherwise: the deepest built.
#: At ss the 1024-word macros' Liberty period, from the characterizer
#: (`views.minimum_period_ps`), is 855 to 1,199 ps with its margin, inside a
#: 500 MHz clock's 2 ns.  A smaller ``max_words`` banks a memory in faster
#: macros (512 words: 781 to 1,076 ps) for about 10% more area per bit.
DEFAULT_MAX_WORDS = 1024


@dataclass(frozen=True)
class Plan:
    """A memory's macro grid: `banks` deep, one macro per slice in each."""

    words: int  # per macro
    slices: tuple[int, ...]  # bits per macro, low bits first
    banks: int

    @property
    def depth(self) -> int:
        return self.words * self.banks

    def macro_name(self, bits: int) -> str:
        return f"sram1r1w_{self.words}x{bits}"

    @property
    def macro_names(self) -> list[str]:
        """Each distinct macro, in slice order."""
        return list(dict.fromkeys(self.macro_name(b) for b in self.slices))


def plan(depth: int, bits: int, max_words: int = DEFAULT_MAX_WORDS) -> Plan:
    """The grid of macros holding `depth` words of `bits` bits, in macros of
    at most `max_words` words (one of `MACRO_WORDS`)."""
    if depth < 1 or bits < 1:
        raise ValueError(f"a 1R1W memory needs words and bits, got {depth}x{bits}")
    if max_words not in MACRO_WORDS:
        raise ValueError(f"max_words must be one of {MACRO_WORDS}, got {max_words}")
    sizes = [w for w in MACRO_WORDS if w <= max_words]
    words = next((w for w in sizes if depth <= w), sizes[-1])
    max_bits = MAX_BITS_BY_WORDS[words]
    n = ceil(bits / max_bits)
    base, extra = divmod(bits, n)
    slices = tuple(max(MIN_BITS, base + (k < extra)) for k in range(n))
    return Plan(words, slices, ceil(depth / words))


class _MacroModel(Module):
    """The macro's Verilog model in migen (``sram1r1w.views.macro_verilog``),
    with a same-word read returning the word as it was rather than X."""

    def __init__(self, words: int, bits: int):
        a = address_bits(words)
        self.WEB, self.REB = Signal(reset=1), Signal(reset=1)
        self.WADDR, self.RADDR = Signal(a), Signal(a)
        self.DIN, self.DOUT = Signal(bits), Signal(bits)
        self.specials.mem = mem = Memory(bits, words)
        wp = mem.get_port(write_capable=True, read_capable=False)
        rp = mem.get_port(async_read=True)
        self.specials += [wp, rp]
        self.comb += [
            wp.adr.eq(self.WADDR),
            wp.dat_w.eq(self.DIN),
            wp.we.eq(~self.WEB),
            rp.adr.eq(self.RADDR),
        ]
        self.sync += If(~self.REB, self.DOUT.eq(rp.dat_r))


class Asap7TwoPortSram(Module):
    """A 1R1W memory of 1R1W macros (`plan`), on the contract's signals."""

    read_latency = READ_LATENCY
    read_during_write = READ_DURING_WRITE

    def __init__(
        self,
        depth: int,
        total_bits: int,
        behavioral: bool = False,
        max_words: int = DEFAULT_MAX_WORDS,
    ):
        grid = plan(depth, total_bits, max_words)
        self.plan = grid
        self.depth = grid.depth
        self.width = total_bits
        self.behavioral = behavioral
        self.macro_names = [] if behavioral else grid.macro_names
        self.macro_name = grid.macro_names[0]
        a = address_bits(self.depth)
        self.we = Signal(name="we")
        self.wr_adr = Signal(a, name="wr_adr")
        self.dat_w = Signal(total_bits, name="dat_w")
        self.re = Signal(name="re")
        self.rd_adr = Signal(a, name="rd_adr")
        self.dat_r = Signal(total_bits, name="dat_r")

        local = address_bits(grid.words)
        wide = sum(grid.slices)
        din = Signal(wide, name="din")
        self.comb += din.eq(self.dat_w)  # zero-extended to the slices' bits
        bank_w = self.wr_adr[local:] if grid.banks > 1 else 0
        bank_r = self.rd_adr[local:] if grid.banks > 1 else 0
        last = Signal(max=max(grid.banks, 2), name="rd_bank")
        if grid.banks > 1:
            self.sync += If(self.re, last.eq(bank_r))
        outs: list[Signal] = []
        for b in range(grid.banks):
            web, reb, dout = (
                Signal(name=f"web{b}"),
                Signal(name=f"reb{b}"),
                Signal(wide, name=f"dout{b}"),
            )
            self.comb += [
                web.eq(~(self.we & (bank_w == b))),
                reb.eq(~(self.re & (bank_r == b))),
            ]
            lo = 0
            for k, bits in enumerate(grid.slices):
                hi = lo + bits
                pins = {"WEB": web, "WADDR": self.wr_adr[:local], "DIN": din[lo:hi],
                            "REB": reb, "RADDR": self.rd_adr[:local], "DOUT": dout[lo:hi]}  # fmt: skip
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
                        grid.macro_name(bits), name=f"m{b}_{k}", i_CLK=ClockSignal(),
                        **{("o_" if pin == "DOUT" else "i_") + pin: net for pin, net in pins.items()},
                    )  # fmt: skip
                lo = hi
            outs.append(dout)
        self.comb += Case(last, {b: self.dat_r.eq(out) for b, out in enumerate(outs)})


class Asap7TwoPortSramProvider:
    """Grids of macros at most `max_words` deep (`plan`)."""

    def __init__(self, max_words: int = DEFAULT_MAX_WORDS):
        plan(1, 1, max_words)  # refuses a depth the compiler does not build
        self.max_words = max_words

    def create_1r1w_sram(
        self, depth: int, total_bits: int, behavioral: bool = False
    ) -> Asap7TwoPortSram:
        return Asap7TwoPortSram(depth, total_bits, behavioral, self.max_words)

    def owns_macro(self, name: str) -> bool:
        return parse_macro_name(name) is not None

    def macro_collateral(self, name: str, build: bool = False) -> TwoPortCollateral:
        paths = macro_views(name, build=build)
        return TwoPortCollateral(
            lef=paths["lef"],
            lib=paths["tt"],
            verilog=paths["v"],
            gds=paths["gds"],
            libs={c: paths[c] for c in ("tt", "ff", "ss")},
        )


def parse_macro_name(name: str) -> tuple[int, int] | None:
    """(words, bits) of a macro this compiler builds, or None."""
    m = re.fullmatch(r"sram1r1w_(\d+)x(\d+)", name)
    if m is None:
        return None
    words, bits = int(m[1]), int(m[2])
    max_bits = MAX_BITS_BY_WORDS.get(words)
    return (words, bits) if max_bits is not None and MIN_BITS <= bits <= max_bits else None


def macro_views(
    name: str,
    root: Path | None = None,
    build: bool = True,
    timing_report: Path | None = None,
) -> dict[str, Path]:
    """The views of macro `name` (``sram1r1w_<words>x<bits>``) under `root`
    (default ``rom_macros_dir() / "asap7_sram1r1w"``): ``gds``, ``cdl``,
    ``lef``, ``v``, each corner's Liberty (``tt``, ``ff``, ``ss``), and
    ``manifest`` (``manifest.json``).  With `build`, regenerates if any view or
    ``manifest.json`` is missing or when `timing_report` is supplied; without,
    the paths may not exist."""
    from ..sram1r1w.periphery import MacroSpec
    from ..sram1r1w.views import CORNERS, write_views

    shape = parse_macro_name(name)
    if shape is None:
        raise ValueError(
            f"{name}: not a macro this compiler builds: sram1r1w_<words>x<bits>, "
            f"{' or '.join(map(str, MACRO_WORDS))} words up to {MAX_BITS_BY_WORDS} bits"
        )
    words, bits = shape
    out = (root or rom_macros_dir() / "asap7_sram1r1w") / name
    paths = {k: out / f"{name}.{k}" for k in ("gds", "cdl", "lef", "v")}
    paths |= {c: out / f"{name}_{c}.lib" for c in CORNERS}
    paths["manifest"] = out / "manifest.json"
    if build and (timing_report is not None or not all(p.is_file() for p in paths.values())):
        if timing_report is None:
            paths = write_views(MacroSpec(words // 4, bits), out)
        else:
            paths = write_views(
                MacroSpec(words // 4, bits), out, timing_report=timing_report
            )
    return paths


def register_asap7_1r1w_backend(max_words: int = DEFAULT_MAX_WORDS) -> None:
    """Register the ``"asap7"`` 1R1W provider, with macros at most
    `max_words` deep."""
    register_two_port_provider(ASAP7_1R1W_BACKEND, Asap7TwoPortSramProvider(max_words))
