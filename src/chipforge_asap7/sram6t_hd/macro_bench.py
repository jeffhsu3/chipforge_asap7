"""Clocked BSIM-CMG 107 transient bench of the 6T 1:1:1 HD macro (`periphery.macro_cdl`).

Mirrors :mod:`chipforge_asap7.sram6t.macro_bench` for ``sram6t_hd_<words>x<bits>``,
driving only ``CLK``, ``CEB``, ``WEB``, ``ADDR`` and ``DIN`` while measuring:

* Every read's ``DOUT`` and ``CLK -> DOUT`` delay across both sides of the split spine
* Every write's stored cell state and write margin (cell flip to wordline fall)
* Final disturb check across every bitcell in the macro
* Per-cycle average supply energy for ``read``, ``write``, and ``idle`` cycles (pJ)

Usage::

    python -m chipforge_asap7.sram6t_hd.macro_bench --wordlines 8 --bits 2 --corners typical fast slow --period 2.0 --klu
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
from ..sram6t.macro_bench import (
    Cycle,
    _drop_shorted,
    _watch_chunks,
    _waveform_names,
    initial_bit,
)
from .column import MUX
from .column_bench import bitline_ff
from .periphery import (
    COLUMN_UM,
    SIDES,
    MacroSpec,
    macro_cdl,
    macro_pins,
    prechn_chain_idle,
    wordline_net,
)

__all__ = [
    "Cycle",
    "MacroResult",
    "default_cycles",
    "idle_state",
    "render_deck",
    "run_macro_bench",
]


def default_cycles(spec: MacroSpec) -> tuple[Cycle, ...]:
    """Both sides, both polarities, twins across the spine, idle, first & last words."""
    right = spec.words // 2
    a, b = 5, right + 5
    last = spec.words - 1
    mask = (1 << spec.bits) - 1
    pat_a = sum(((k + 1) & 1) << k for k in range(spec.bits)) & mask
    pat_b = (~pat_a) & mask
    return (
        Cycle(write=a, data=pat_a),
        Cycle(read=a),
        Cycle(write=b, data=pat_b),
        Cycle(read=a),
        Cycle(read=b),
        Cycle(read=12 % spec.words),
        Cycle(write=last, data=mask),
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
    read_energy_pj: float | None
    write_energy_pj: float | None
    idle_energy_pj: float | None
    min_rblr_v: float | None
    passed: bool


def _cell(spec: MacroSpec, address: int, bit: int) -> str:
    where = spec.location(address)
    return f"xm.xbit{bit}.x{str(where['side']).lower()}_{where['row']}_{where['wordline']}"


def _stimulus(
    spec: MacroSpec, cycles: Sequence[Cycle], period: float
) -> dict[str, list[tuple[float, int]]]:
    """Each input's (ns, level) steps; cycle n's rising edge is at (n + 1) * period."""
    a = spec.address_bits
    steps: dict[str, list[tuple[float, int]]] = {
        "CLK": [(0.0, 0)],
        "CEB": [(0.0, 1)],
        "WEB": [(0.0, 1)],
    }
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
    """Controller, latches, and replica idle state between clock cycles (for DC OP)."""
    local = {
        "CLKB": 1,
        "ARMED": 1,
        "ARMB": 0,
        "SET": 0,
        "REQB": 1,
        "REQ": 0,
        "EN": 1,
        "PN": 1,
        "ERN": 1,
        "EV0": 0,
        "SN": 1,
        "DONE": 0,
        "EVB": 1,
        "READY": 0,
    }
    local |= {f"DL{i}": i % 2 for i in range(spec.done_delay - 1)}
    state = {f"xm.c_{n.lower()}": v for n, v in local.items()}
    state |= {f"xm.{n.lower()}": v for n, v in prechn_chain_idle(spec).items()}
    state |= {
        "xm.lck": 0,
        "xm.dlck": 0,
        "xm.dlckb": 1,
        "xm.prechn": 0,
        "xm.wlen": 0,
        "xm.sample": 0,
        "xm.sae": 0,
        "xm.wrena": 0,
        "xm.wrenan": 1,
    }
    for b in range(spec.bits):
        state[f"xm.xbit{b}.xspine.ol_y2"] = 0
    state |= {
        "xm.rwlr": 0,
        "xm.r_rpwn": 1,
        "xm.rblr": 1,
        "xm.xreplica.xspine.ol_y2": 0,
    }
    return state


def render_deck(
    spec: MacroSpec,
    cycles: Sequence[Cycle],
    corner: RomCorner,
    osdi: Path,
    period: float,
    netlist: str,
    *,
    slew: float = 0.02,
    max_step_ps: float = 2.0,
    wire_estimates: bool = True,
    klu: bool = True,
    cshunt_f: float = 1e-18,
) -> tuple[str, list[str]]:
    """Build the ngspice BSIM-CMG 107 deck and watched signal list."""
    vdd = corner.vdd
    wire = bitline_ff(spec.column) if wire_estimates else 0.0
    options = (
        ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 "
        f"trtol=3 method=gear rshunt=1e10 cshunt={cshunt_f:g}"
    )
    if klu:
        options += " klu"
    lines = [
        f"* {spec.name} at the {corner.name} corner, {period:g} ns",
        ".include models.pm",
        netlist,
        f".temp {corner.temperature_c:g}",
        options,
        f"Vsupply vdd 0 {vdd:g}",
        "Xm "
        + " ".join(
            "vdd" if p == "VDD" else "0" if p == "VSS" else _node(p)
            for p in macro_pins(spec)
        )
        + f" {spec.name}",
        *(f"CDOUT{b} dout_{b} 0 2f" for b in range(spec.bits)),
    ]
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
        by_width = spec.wordline_wire_ff_per_um / WIRE_FF_PER_UM
        wordline_ff = len(bits) * COLUMN_UM * spec.model.wire_cap_fF_per_um * by_width
        for side in SIDES:
            for i in range(spec.wordlines):
                net = _node(wordline_net(half, side, i))
                lines.append(f"C{net} xm.{net} 0 {wordline_ff:.3f}f")
    # Cell initial state on qb alone so DC operating point never hangs.
    for address in range(spec.words):
        for b in range(spec.bits):
            lines.append(
                f".ic v({_cell(spec, address, b)}.qb)={(1 - initial_bit(address, b)) * vdd:g}"
            )
    # Non-replica cells in the replica column store 1 (qb=0) so they never pull RBLR down.
    for side in "lr":
        for row in range(MUX):
            for k in range(spec.wordlines):
                if not (side == "l" and row == 0 and k < spec.replica_cells):
                    lines.append(f".ic v(xm.xreplica.x{side}_{row}_{k}.qb)=0")
    for net, level in idle_state(spec).items():
        lines.append(f".ic v({net})={level * vdd:g}")

    watch_v = [*(f"dout_{b}" for b in range(spec.bits)), "clk"]
    watch_v += [f"xm.{n}" for n in ("prechn", "wlen", "sample", "sae", "wrena", "rblr")]
    watch_v += [
        f"xm.{_node(wordline_net(h, s, i))}"
        for h in spec.halves
        for s in SIDES
        for i in range(spec.wordlines)
    ]
    watch_v += [
        f"{_cell(spec, a, b)}.{n}"
        for a in range(spec.words)
        for b in range(spec.bits)
        for n in ("q", "qb")
    ]
    # Include supply current as the first vector for cycle energy integration.
    watch = ["i(vsupply)", *(f"v({w})" for w in watch_v)]
    chunks = _watch_chunks(watch)
    wf_names = _waveform_names(len(chunks))
    stop = (len(cycles) + 1.5) * period
    lines += [f".save {' '.join(chunk)}" for chunk in chunks]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=7",
        f"tran {max_step_ps:g}p {stop:g}n 0 {max_step_ps:g}p",
        *(
            f"wrdata {name} {' '.join(chunk)}"
            for name, chunk in zip(wf_names, chunks, strict=True)
        ),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), watch


def run_macro_bench(
    spec: MacroSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    cycles: Sequence[Cycle] | None = None,
    period: float = 2.0,
    timeout_s: float = 7200,
    max_step_ps: float = 2.0,
    klu: bool = True,
) -> MacroResult:
    """Simulate `cycles` at `period` ns and verify every read, write, bitcell, and energy."""
    cycles = default_cycles(spec) if cycles is None else cycles
    for c in cycles:
        for a in (c.write, c.read):
            if a is not None and not 0 <= a < spec.words:
                raise ValueError(f"address {a} is outside {spec.words} words")
    out.mkdir(parents=True, exist_ok=True)
    netlist, models = _osdi_netlist(_drop_shorted(macro_cdl(spec)))
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(models))
    )
    deck, watch = render_deck(
        spec,
        cycles,
        corner,
        osdi,
        period,
        netlist,
        wire_estimates=True,
        max_step_ps=max_step_ps,
        klu=klu,
    )
    (out / "macro.sp").write_text(deck)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    chunks = _watch_chunks(watch)
    waveforms = [out / name for name in _waveform_names(len(chunks))]
    for wf in waveforms:
        wf.unlink(missing_ok=True)
    done = subprocess.run(
        [simulator, "-b", "macro.sp"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    (out / "macro.log").write_text(done.stdout + done.stderr)
    missing = [wf for wf in waveforms if not wf.is_file()]
    if missing:
        raise RuntimeError(
            f"ngspice wrote no waveform ({missing[0].name}); see {out / 'macro.log'}"
        )
    tables = [np.loadtxt(wf, skiprows=1) for wf in waveforms]
    time_s = tables[0][:, 0]
    time_ns = time_s * 1e9
    stop = (len(cycles) + 1.5) * period
    if time_ns[-1] < stop - 1e-3:
        raise RuntimeError(
            f"ngspice stopped at {time_ns[-1]:.3f} of {stop:g} ns; see {out / 'macro.log'}"
        )

    trace: dict[str, np.ndarray] = {}
    for table, chunk in zip(tables, chunks, strict=True):
        for j, expr in enumerate(chunk):
            key = expr[2:-1] if expr.startswith("v(") and expr.endswith(")") else expr
            trace[key] = table[:, j + 1]

    vdd = corner.vdd
    half = vdd / 2
    i_vdd = -trace["i(vsupply)"]

    def at(net: str, t_ns: float) -> float:
        return float(np.interp(t_ns, time_ns, trace[net]))

    def stored(address: int, b: int, t_ns: float) -> int:
        cell = _cell(spec, address, b)
        return int(at(f"{cell}.q", t_ns) > at(f"{cell}.qb", t_ns))

    def cycle_energy_pj(t0_ns: float, t1_ns: float) -> float:
        mask = (time_ns >= t0_ns) & (time_ns <= t1_ns)
        if not np.any(mask):
            return 0.0
        q_c = float(np.trapezoid(i_vdd[mask], time_s[mask]))
        return q_c * vdd * 1e12

    memory = {
        (a, b): initial_bit(a, b) for a in range(spec.words) for b in range(spec.bits)
    }
    reads, writes, clk_q, margins = [], [], [], []
    read_e, write_e, idle_e = [], [], []
    min_rblr: list[float] = []

    for n, cycle in enumerate(cycles):
        edge = (n + 1) * period
        end = edge + period - 0.02
        e_pj = cycle_energy_pj(edge - 0.05, edge + period - 0.05)
        if cycle.read is not None:
            read_e.append(e_pj)
            win = (time_ns >= edge) & (time_ns <= end)
            if np.any(win):
                min_rblr.append(float(np.min(trace["xm.rblr"][win])))
            expected = sum(memory[(cycle.read, b)] << b for b in range(spec.bits))
            got = sum(int(at(f"dout_{b}", end) > half) << b for b in range(spec.bits))
            delays = []
            for b in range(spec.bits):
                hits = _crossings(time_ns, trace[f"dout_{b}"], half)
                hits = hits[(hits > edge) & (hits < end)]
                if len(hits):
                    delays.append((hits[0] - edge) * 1000.0)
            clk_q += delays
            reads.append(
                {
                    "cycle": n,
                    "address": cycle.read,
                    "expected": expected,
                    "dout": got,
                    "ok": got == expected,
                    "clk_to_dout_ps": round(max(delays), 2) if delays else None,
                    "energy_pj": round(e_pj, 5),
                }
            )
        elif cycle.write is not None:
            write_e.append(e_pj)
            for b in range(spec.bits):
                memory[(cycle.write, b)] = cycle.data >> b & 1
            landed = sum(stored(cycle.write, b, end) << b for b in range(spec.bits))
            where = spec.location(cycle.write)
            margin = None
            for b in range(spec.bits):
                line = f"xm.{_node(wordline_net(spec.half_of(b), str(where['side']), int(where['wordline'])))}"
                falls = _crossings(time_ns, trace[line], half)
                falls = falls[(falls > edge) & (falls < end)]
                q = (
                    trace[f"{_cell(spec, cycle.write, b)}.q"]
                    - trace[f"{_cell(spec, cycle.write, b)}.qb"]
                )
                flips = _crossings(time_ns, q, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(flips) and len(falls) >= 2:
                    m = (falls[1] - flips[-1]) * 1000.0
                    margin = m if margin is None else min(margin, m)
            if margin is not None:
                margins.append(margin)
            writes.append(
                {
                    "cycle": n,
                    "address": cycle.write,
                    "data": cycle.data,
                    "stored": landed,
                    "ok": landed == cycle.data,
                    "margin_ps": round(margin, 2) if margin is not None else None,
                    "energy_pj": round(e_pj, 5),
                }
            )
        else:
            idle_e.append(e_pj)

    final = (len(cycles) + 1.4) * period
    errors = [key for key, v in memory.items() if stored(*key, final) != v]
    passed = not errors and all(r["ok"] for r in reads) and all(w["ok"] for w in writes)
    return MacroResult(
        corner=corner.name,
        period_ns=period,
        reads=reads,
        writes=writes,
        final_errors=errors,
        clk_to_dout_ps=round(max(clk_q), 2) if clk_q else None,
        min_write_margin_ps=round(min(margins), 2) if margins else None,
        read_energy_pj=round(float(np.mean(read_e)), 5) if read_e else None,
        write_energy_pj=round(float(np.mean(write_e)), 5) if write_e else None,
        idle_energy_pj=round(float(np.mean(idle_e)), 5) if idle_e else None,
        min_rblr_v=round(min(min_rblr), 4) if min_rblr else None,
        passed=passed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wordlines", type=int, default=8, help="word slots per side")
    parser.add_argument("--word-bits", "--bits", dest="bits", type=int, default=2)
    parser.add_argument("--replica-cells", type=int, default=2)
    parser.add_argument("--period", type=float, default=2.0, help="clock period, ns")
    parser.add_argument(
        "--corners", nargs="+", choices=sorted(CORNERS), default=["typical"]
    )
    parser.add_argument(
        "--output-dir", "--out", dest="out", type=Path, default=Path("build/sram6t_hd/macro")
    )
    parser.add_argument("--max-step-ps", type=float, default=2.0)
    parser.add_argument("--no-klu", action="store_true", help="disable KLU linear solver")
    parser.add_argument("--timeout-s", type=float, default=7200)
    args = parser.parse_args(argv)
    spec = MacroSpec(args.wordlines, args.bits, replica_cells=args.replica_cells)
    osdi = default_osdi(args.out)
    report, failed = {}, False
    for name in args.corners:
        result = run_macro_bench(
            spec,
            CORNERS[name],
            osdi,
            args.out / f"{name}_{args.period:g}ns",
            period=args.period,
            max_step_ps=args.max_step_ps,
            klu=not args.no_klu,
            timeout_s=args.timeout_s,
        )
        report[name] = asdict(result)
        failed |= not result.passed
        print(
            f"{spec.name} {name:7s} {args.period:g} ns: {'PASS' if result.passed else 'FAIL'}; "
            f"CLK->DOUT={result.clk_to_dout_ps} ps; write_margin={result.min_write_margin_ps} ps; "
            f"E_rd={result.read_energy_pj} pJ E_wr={result.write_energy_pj} pJ E_idle={result.idle_energy_pj} pJ; "
            f"min_rblr={result.min_rblr_v} V; final_errors={len(result.final_errors)}"
        )
    corners = "_".join(args.corners)
    (args.out / f"macro_{corners}_{args.period:g}ns.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
