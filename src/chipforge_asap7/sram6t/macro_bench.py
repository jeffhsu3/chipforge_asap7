"""Clocked transient bench of the 6T macro netlist (`periphery.macro_cdl`).

Only ``CLK``, ``CEB``, ``WEB``, the address and ``DIN`` are driven.  CLK rises
at the start of each cycle (50% duty, the first rise one period in), and the
inputs change half a period before each rise.  A word's bit ``b`` starts at
``(address + b) % 2`` folded over its slot and row (`initial_bit`).

Each cycle is a write, a read, or idle.  The bench checks every read's
``DOUT`` just before the next rise, every written word's cells at the end of
its cycle, every cell's final value, and each write's margin: from the
written cell's flip to its wordline's fall.  It reports ``CLK`` to ``DOUT``
for every read that changes ``DOUT``.  The default cycles write and read both
sides, and read a word right after a write to its twin on the other side
(same slot and row), through the one spine they share.

Usage::

    python -m chipforge_asap7.sram6t.macro_bench --wordlines 8 --corners typical --period 1.0

With ``--extraction rc`` (or ``r``) the bench simulates the macro's
post-layout netlist instead (`extraction`): the drawn devices, one per fin,
on the extracted resistance network and, for ``rc``, its coupling
capacitance in place of the bitline and wordline estimates.  The extraction
is kept in the output directory and reused.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..devices.rom_timing import CORNERS, RomCorner, default_osdi
from ..devices.rom_wire import WIRE_FF_PER_UM
from ..devices.spice import _osdi_command_path, translate_asap7_model
from ..sram1r1w.macro_bench import _crossings, _node, _osdi_netlist, _pwl
from .column import MUX
from .column_bench import bitline_ff
from .extraction import bench_netlist, extract_macro, extracted
from .periphery import (
    COLUMN_UM,
    SIDES,
    MacroSpec,
    macro_cdl,
    macro_pins,
    prechn_chain_idle,
    wordline_net,
)

__all__ = ["Cycle", "MacroResult", "default_cycles", "run_macro_bench"]


@dataclass(frozen=True)
class Cycle:
    """One clock cycle: write `data` (an int over the bits) to `write`, or read `read`."""

    write: int | None = None
    data: int = 0
    read: int | None = None

    def __post_init__(self) -> None:
        if self.write is not None and self.read is not None:
            raise ValueError("one port: a cycle writes or reads")


def default_cycles(spec: MacroSpec) -> tuple[Cycle, ...]:
    """Both sides, both values, twins across the spine, the first and last words."""
    right = spec.words // 2
    a, b = 5, right + 5  # twins: the same slot and row on each side
    last = spec.words - 1
    return (
        Cycle(write=a, data=0b10),
        Cycle(read=a),
        Cycle(write=b, data=0b01),
        Cycle(read=a),  # the left twin keeps its word
        Cycle(read=b),
        Cycle(read=12),
        Cycle(write=last, data=0b11),
        Cycle(read=last - 1),
        Cycle(read=last),
        Cycle(),
        Cycle(read=0),
    )



@dataclass(frozen=True)
class MacroResult:
    corner: str
    period_ns: float
    reads: list[dict]
    writes: list[dict]
    final_errors: list[tuple[int, int]]
    clk_to_dout_ps: float | None
    min_write_margin_ps: float | None
    passed: bool


def initial_bit(address: int, bit: int) -> int:
    return ((address >> 2) + (address & 3) + bit) % 2


def _cell(spec: MacroSpec, address: int, bit: int) -> str:
    where = spec.location(address)
    return f"xm.xbit{bit}.x{str(where['side']).lower()}_{where['row']}_{where['wordline']}"


def _stimulus(spec: MacroSpec, cycles: Sequence[Cycle], period: float) -> dict[str, list[tuple[float, int]]]:
    """Each input's (ns, level) steps; cycle n's edge is at (n + 1) * period."""
    a = spec.address_bits
    steps: dict[str, list[tuple[float, int]]] = {"CLK": [(0.0, 0)], "CEB": [(0.0, 1)], "WEB": [(0.0, 1)]}
    for k in range(a):
        steps[f"ADDR<{k}>"] = [(0.0, 0)]
    for b in range(spec.bits):
        steps[f"DIN<{b}>"] = [(0.0, 0)]
    for n, cycle in enumerate(cycles):
        edge = (n + 1) * period
        steps["CLK"] += [(edge, 1), (edge + period / 2, 0)]
        t = edge - period / 2
        address = cycle.write if cycle.write is not None else cycle.read
        steps["CEB"].append((t, 0 if address is not None else 1))
        steps["WEB"].append((t, 0 if cycle.write is not None else 1))
        if address is not None:
            for k in range(a):
                steps[f"ADDR<{k}>"].append((t, address >> k & 1))
        if cycle.write is not None:
            for b in range(spec.bits):
                steps[f"DIN<{b}>"].append((t, cycle.data >> b & 1))
    end = (len(cycles) + 1) * period
    steps["CEB"].append((end - period / 2, 1))
    steps["WEB"].append((end - period / 2, 1))
    return steps


def idle_state(spec: MacroSpec) -> dict[str, int]:
    """The controller's nets, each bit's output latch and the replica between cycles (for the operating point)."""
    local = {"CLKB": 1, "ARMED": 1, "ARMB": 0, "SET": 0, "REQB": 1, "REQ": 0, "EN": 1, "PN": 1,
             "ERN": 1, "EV0": 0, "SN": 1, "DONE": 0, "EVB": 1, "READY": 0}  # fmt: skip
    local |= {f"DL{i}": i % 2 for i in range(spec.done_delay - 1)}
    state = {f"xm.c_{n.lower()}": v for n, v in local.items()}
    state |= {f"xm.{n.lower()}": v for n, v in prechn_chain_idle(spec).items()}
    state |= {"xm.prechn": 0, "xm.wlen": 0, "xm.sample": 0, "xm.sae": 0, "xm.wrena": 0, "xm.wrenan": 1}
    for b in range(spec.bits):
        state[f"xm.xbit{b}.xspine.ol_y2"] = 0
    # The replica: its wordline off, its bitline precharged, its column's latch as a bit's.
    state |= {"xm.rwlr": 0, "xm.r_rpwn": 1, "xm.rblr": 1, "xm.xreplica.xspine.ol_y2": 0}
    return state


def _drop_shorted(cdl: str) -> str:
    """`cdl` without the transistors that end up with every terminal on one
    net (the replica column's end-row fills, and the fills on its wordlines
    tied to VSS).  They carry no current and no charge, and the BSIM-CMG model
    can stop the transient on one.

    Each subcircuit is read through each instance's pin mapping; where that
    mapping shorts one of its devices, the instance gets a copy without it
    (named after the original, so the bench's node paths still hold).
    """
    lines = cdl.splitlines()
    subckts: dict[str, tuple[list[str], list[str]]] = {}
    order: list[str] = []
    outside: list[str] = []
    current: str | None = None
    for line in lines:
        f = line.split()
        if f and f[0].upper() == ".SUBCKT":
            current = f[1]
            subckts[current] = (f[2:], [])
            order.append(current)
        elif f and f[0].upper() == ".ENDS":
            current = None
        elif current is not None:
            subckts[current][1].append(line)
        else:
            outside.append(line)
    made: dict[tuple[str, tuple[int, ...]], str] = {}
    out: dict[str, list[str]] = {}

    def emit(name: str, classes: tuple[int, ...]) -> str:
        key = (name, classes)
        if key in made:
            return made[key]
        pins, body = subckts[name]
        net = dict(zip(pins, classes, strict=True))

        def cls(n: str) -> object:
            return net.get(n, n)

        kept = []
        for line in body:
            f = line.split()
            if f and f[0][0] in "Mm" and len(f) > 4 and len({cls(n) for n in f[1:5]}) == 1:
                continue
            if f and f[0][0] in "Xx" and f[-1] in subckts:
                seen: dict[object, int] = {}
                child = tuple(seen.setdefault(cls(n), len(seen)) for n in f[1:-1])
                sub = emit(f[-1], child)
                if sub != f[-1]:
                    line = " ".join([*f[:-1], sub])
            kept.append(line)
        identity = tuple(range(len(pins)))
        if classes == identity or kept == bodies.get(name):
            made[key] = name
        else:
            made[key] = f"{name}__{len(made)}"
        if classes == identity:
            bodies[name] = kept
        if made[key] not in out:
            out[made[key]] = [f".SUBCKT {made[key]} {' '.join(pins)}", *kept, f".ENDS {made[key]}"]
        return made[key]

    bodies: dict[str, list[str]] = {}
    for name in order:  # each as written (distinct pins) first, keeping its name
        emit(name, tuple(range(len(subckts[name][0]))))
    return "\n".join([*(line for block in out.values() for line in block), *outside]) + "\n"


#: Maximum vectors per ngspice ``.save`` / ``wrdata`` command (avoids ``too many args`` at WL=32/64).
_SAVE_CHUNK = 400


def _watch_chunks(watch: Sequence[str]) -> list[list[str]]:
    return [list(watch[i : i + _SAVE_CHUNK]) for i in range(0, len(watch), _SAVE_CHUNK)] or [[]]


def _waveform_names(n_chunks: int) -> list[str]:
    return ["waveform.dat"] if n_chunks == 1 else [f"waveform_{i}.dat" for i in range(n_chunks)]


def render_deck(
    spec: MacroSpec, cycles: Sequence[Cycle], corner: RomCorner, osdi: Path, period: float, netlist: str,
    *, slew: float = 0.02, max_step_ps: float = 2.0, wire_estimates: bool = True, klu: bool = False,
) -> tuple[str, list[str]]:  # fmt: skip
    """`wire_estimates` adds the bitlines' and wordlines' estimated wire
    capacitance, for a netlist (the schematic) that carries none."""
    vdd = corner.vdd
    wire = bitline_ff(spec.column) if wire_estimates else 0.0
    options = ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 trtol=3 method=gear rshunt=1e10"
    if klu:
        options += " klu"
    lines = [
        f"* {spec.name} at the {corner.name} corner, {period:g} ns",
        ".include models.pm",
        netlist,
        f".temp {corner.temperature_c:g}",
        options,
        f"Vsupply vdd 0 {vdd:g}",
        "Xm " + " ".join("vdd" if p == "VDD" else "0" if p == "VSS" else _node(p) for p in macro_pins(spec))
        + f" {spec.name}",
        *(f"CDOUT{b} dout_{b} 0 2f" for b in range(spec.bits)),
    ]  # fmt: skip
    for pin, steps in _stimulus(spec, cycles, period).items():
        lines.append(f"V_{_node(pin)} {_node(pin)} 0 {_pwl(steps, vdd, slew)}")
    if wire_estimates:
        lines.append(f"CRBLR xm.rblr 0 {wire:.3f}f")
    for b in range(spec.bits if wire_estimates else 0):
        for side in ("", "_r"):
            for prefix in ("bl", "bln"):
                for k in range(MUX):
                    net = f"{prefix}{side}_{k}"
                    lines.append(f"C{b}{net} xm.xbit{b}.{net} 0 {wire:.3f}f")
    for half, bits in spec.halves.items() if wire_estimates else ():
        # The model's wire figure, by the wordline's drawn width.
        by_width = spec.wordline_wire_ff_per_um / WIRE_FF_PER_UM
        wordline_ff = len(bits) * COLUMN_UM * spec.model.wire_cap_fF_per_um * by_width
        for side in SIDES:
            for i in range(spec.wordlines):
                net = _node(wordline_net(half, side, i))
                lines.append(f"C{net} xm.{net} 0 {wordline_ff:.3f}f")
    # Each cell's state on qb alone: with both held, the operating point can hang.
    for address in range(spec.words):
        for b in range(spec.bits):
            lines.append(f".ic v({_cell(spec, address, b)}.qb)={(1 - initial_bit(address, b)) * vdd:g}")
    # The replica column's other cells hold 1, so they never pull RBLR down.
    for side in "lr":
        for row in range(MUX):
            for k in range(spec.wordlines):
                if not (side == "l" and row == 0 and k < spec.replica_cells):
                    lines.append(f".ic v(xm.xreplica.x{side}_{row}_{k}.qb)=0")
    for net, level in idle_state(spec).items():
        lines.append(f".ic v({net})={level * vdd:g}")
    watch = [*(f"dout_{b}" for b in range(spec.bits)), "clk"]
    watch += [f"xm.{n}" for n in ("prechn", "wlen", "sample", "sae", "wrena", "rblr")]
    watch += [f"xm.{_node(wordline_net(h, s, i))}" for h in spec.halves for s in SIDES for i in range(spec.wordlines)]
    watch += [f"{_cell(spec, a, b)}.{n}" for a in range(spec.words) for b in range(spec.bits) for n in ("q", "qb")]
    chunks = _watch_chunks(watch)
    wf_names = _waveform_names(len(chunks))
    stop = (len(cycles) + 1.5) * period
    lines += [f".save {' '.join(f'v({w})' for w in chunk)}" for chunk in chunks]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=7",
        f"tran {max_step_ps:g}p {stop:g}n 0 {max_step_ps:g}p",
        *(f"wrdata {name} {' '.join(f'v({w})' for w in chunk)}" for name, chunk in zip(wf_names, chunks, strict=True)),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), watch


def run_macro_bench(
    spec: MacroSpec, corner: RomCorner, osdi: Path, out: Path, *,
    cycles: Sequence[Cycle] | None = None, period: float = 2.0, timeout_s: float = 7200,
    extraction: tuple[Path, Path] | None = None, max_step_ps: float = 2.0, klu: bool = False,
) -> MacroResult:  # fmt: skip
    """Simulate `cycles` at `period` ns and check every read, write and cell.

    `extraction` is a post-layout netlist and its LVS database
    (`extraction.extracted`), simulated in place of `periphery.macro_cdl`."""
    cycles = default_cycles(spec) if cycles is None else cycles
    for c in cycles:
        for a in (c.write, c.read):
            if a is not None and not 0 <= a < spec.words:
                raise ValueError(f"address {a} is outside {spec.words} words")
    out.mkdir(parents=True, exist_ok=True)
    if extraction is None:
        netlist, models = _osdi_netlist(_drop_shorted(macro_cdl(spec)))
        estimates = True
    else:
        netlist, models = bench_netlist(*extraction)
        estimates = not any(line[:1] in "Cc" for line in netlist.splitlines())
    card = corner.model_card().read_text()
    (out / "models.pm").write_text("\n".join(translate_asap7_model(card, m) for m in sorted(models)))
    deck, watch = render_deck(spec, cycles, corner, osdi, period, netlist, wire_estimates=estimates,
                              max_step_ps=max_step_ps, klu=klu)  # fmt: skip
    (out / "macro.sp").write_text(deck)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    chunks = _watch_chunks(watch)
    waveforms = [out / name for name in _waveform_names(len(chunks))]
    for wf in waveforms:
        wf.unlink(missing_ok=True)
    done = subprocess.run([simulator, "-b", "macro.sp"], cwd=out, capture_output=True, text=True,
                          timeout=timeout_s, check=False)  # fmt: skip
    (out / "macro.log").write_text(done.stdout + done.stderr)
    missing = [wf for wf in waveforms if not wf.is_file()]
    if missing:
        raise RuntimeError(f"ngspice wrote no waveform ({missing[0].name}); see {out / 'macro.log'}")
    tables = [np.loadtxt(wf, skiprows=1) for wf in waveforms]
    time = tables[0][:, 0] * 1e9
    stop = (len(cycles) + 1.5) * period
    if time[-1] < stop - 1e-3:
        raise RuntimeError(f"ngspice stopped at {time[-1]:.3f} of {stop:g} ns; see {out / 'macro.log'}")
    trace: dict[str, np.ndarray] = {}
    for table, chunk in zip(tables, chunks, strict=True):
        for j, w in enumerate(chunk):
            trace[w] = table[:, j + 1]
    half = corner.vdd / 2

    def at(net: str, t: float) -> float:
        return float(np.interp(t, time, trace[net]))

    def stored(address: int, b: int, t: float) -> int:
        cell = _cell(spec, address, b)
        return int(at(f"{cell}.q", t) > at(f"{cell}.qb", t))

    memory = {(a, b): initial_bit(a, b) for a in range(spec.words) for b in range(spec.bits)}
    reads, writes, clk_q, margins = [], [], [], []
    for n, cycle in enumerate(cycles):
        edge = (n + 1) * period
        end = edge + period - 0.02
        if cycle.read is not None:
            expected = sum(memory[(cycle.read, b)] << b for b in range(spec.bits))
            got = sum(int(at(f"dout_{b}", end) > half) << b for b in range(spec.bits))
            delays = []
            for b in range(spec.bits):
                hits = _crossings(time, trace[f"dout_{b}"], half)
                hits = hits[(hits > edge) & (hits < end)]
                if len(hits):
                    delays.append((hits[0] - edge) * 1000)
            clk_q += delays
            reads.append({"cycle": n, "address": cycle.read, "expected": expected, "dout": got,
                          "ok": got == expected, "clk_to_dout_ps": max(delays) if delays else None})  # fmt: skip
        if cycle.write is not None:
            for b in range(spec.bits):
                memory[(cycle.write, b)] = cycle.data >> b & 1
            landed = sum(stored(cycle.write, b, end) << b for b in range(spec.bits))
            where = spec.location(cycle.write)
            margin = None
            for b in range(spec.bits):
                line = f"xm.{_node(wordline_net(spec.half_of(b), str(where['side']), int(where['wordline'])))}"
                falls = _crossings(time, trace[line], half)
                falls = falls[(falls > edge) & (falls < end)]
                q = trace[f"{_cell(spec, cycle.write, b)}.q"] - trace[f"{_cell(spec, cycle.write, b)}.qb"]
                flips = _crossings(time, q, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(flips) and len(falls) >= 2:
                    m = (falls[1] - flips[-1]) * 1000
                    margin = m if margin is None else min(margin, m)
            if margin is not None:
                margins.append(margin)
            writes.append({"cycle": n, "address": cycle.write, "data": cycle.data, "stored": landed,
                           "ok": landed == cycle.data, "margin_ps": margin})  # fmt: skip
    final = (len(cycles) + 1.4) * period
    errors = [key for key, v in memory.items() if stored(*key, final) != v]
    passed = not errors and all(r["ok"] for r in reads) and all(w["ok"] for w in writes)
    return MacroResult(corner.name, period, reads, writes, errors, max(clk_q) if clk_q else None,
                       min(margins) if margins else None, passed)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wordlines", type=int, default=8, help="word slots on each side")
    parser.add_argument("--word-bits", "--bits", dest="bits", type=int, default=2)
    parser.add_argument("--period", type=float, default=2.0, help="ns")
    parser.add_argument("--corners", nargs="+", choices=sorted(CORNERS), default=["typical"])
    parser.add_argument("--output-dir", "--out", dest="out", type=Path, default=Path("build/sram6t/macro"))
    parser.add_argument("--extraction", choices=("none", "r", "rc"), default="none",
                        help="simulate the post-layout netlist: resistance, or resistance and capacitance")  # fmt: skip
    parser.add_argument("--max-step-ps", type=float, default=2.0)
    parser.add_argument("--klu", action="store_true", help="use KLU linear solver")
    parser.add_argument("--timeout-s", type=float, default=7200,
                        help="seconds one corner's ngspice run may take (2048 x 2 at typical: 2 h 40 min)")  # fmt: skip
    args = parser.parse_args(argv)
    spec = MacroSpec(args.wordlines, args.bits)
    osdi = default_osdi(args.out)
    pex = None
    if args.extraction != "none":
        where = args.out / f"extraction_{args.extraction}"
        pex = extracted(where, spec.name)
        if pex is None:
            extract_macro(spec, where, capacitance=args.extraction == "rc")
            pex = extracted(where, spec.name)
        if pex is None:
            raise RuntimeError(f"the extraction left no post-layout netlist in {where}")
    tag = "" if pex is None else f"_{args.extraction}"
    report, failed = {}, False
    for name in args.corners:
        result = run_macro_bench(spec, CORNERS[name], osdi, args.out / f"{name}_{args.period:g}ns{tag}",
                                 period=args.period, extraction=pex, max_step_ps=args.max_step_ps,
                                 klu=args.klu, timeout_s=args.timeout_s)  # fmt: skip
        report[name] = asdict(result)
        failed |= not result.passed
        print(f"{name} {args.period:g} ns: {'pass' if result.passed else 'FAIL'}; CLK->DOUT {result.clk_to_dout_ps}; "
              f"write margin {result.min_write_margin_ps}; final errors {result.final_errors}")  # fmt: skip
        for r in result.reads:
            print("  read ", r)
        for w in result.writes:
            print("  write", w)
    corners = "_".join(args.corners)
    (args.out / f"macro_{corners}_{args.period:g}ns{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
