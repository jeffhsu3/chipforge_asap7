"""Transient bench of one split 6T 1:1:1 HD column: write and read both halves through the 216 nm spine.

Mirrors :mod:`chipforge_asap7.sram6t.column_bench` for the 108 x 216 nm
1:1:1 HD bitcell and its pitch-matched 864 nm two-sided column IO spine.

The deck is the column's own CDL (`column_netlist`, the exact netlist verified
by ``gdsbend`` LVS), translated to BSIM-CMG 107 OSDI instances, plus lumped
M2 bitline wire capacitance (and optional ``extra_bitline_ff`` to emulate
1024-word or 2048-word macro bitline loading on a compact active column).

Usage::

    python -m chipforge_asap7.sram6t_hd.column_bench --wordlines 8 --corners typical slow fast --out build/sram6t_hd/bench
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..devices.rom_timing import CORNERS, WIRE_FF_PER_UM, RomCorner, default_osdi
from ..devices.spice import _osdi_command_path, translate_asap7_model
from ..sram1r1w.column_bench import _crossing, _node, _pwl, spice_netlist
from .column import MUX, ColumnSpec, column_netlist, column_pins

__all__ = [
    "DEFAULT_SEQUENCE",
    "Access",
    "BenchResult",
    "BenchTiming",
    "CycleResult",
    "bench_spec",
    "bitline_ff",
    "initial_state",
    "render_deck",
    "run_bench",
]

#: One wordline slot pitch, um.
SLOT_UM = 0.108
#: Distance from last bitcell to mux N_BL S/D: dummy + tap + entry_margin + nwell_tap + 0.324 um.
SPINE_ENTRY_UM = 4 * 0.108 + 0.324
SIDES = ("L", "R")


@dataclass(frozen=True)
class Access:
    """One cycle: write `data` to, or read, (`side`, `wordline`, `row`)."""

    side: str
    wordline: int
    row: int
    write: bool = False
    data: int = 0

    @property
    def cell(self) -> tuple[str, int, int]:
        return (self.side, self.wordline, self.row)


DEFAULT_SEQUENCE = (
    Access("L", 0, 0, write=True, data=1),  # 0 -> 1 write on L
    Access("L", 0, 0),
    Access("R", 0, 0),  # same slot and row on the other side: still 1
    Access("R", 1, 2, write=True, data=1),  # 0 -> 1 write on R
    Access("R", 1, 2),
    Access("L", 1, 2),  # other side's twin: still 1
    Access("L", 2, 3, write=True, data=0),  # 1 -> 0 write on L
    Access("L", 2, 3),
)


@dataclass(frozen=True)
class BenchTiming:
    """Control edge timings within one cycle (ns from cycle start)."""

    period: float = 2.0
    precharge_end: float = 0.3
    wordline_rise: float = 0.4
    sense: float = 0.7
    wordline_fall: float = 0.9
    write_enable_fall: float = 0.95
    select_rise: float = 0.05
    select_fall: float = 1.9
    slew: float = 0.02
    sample: float = 1.85
    max_step_ps: float = 2.0


@dataclass(frozen=True)
class CycleResult:
    cycle: int
    access: Access
    expected: int | None
    ok: bool
    write_ps: float | None
    q_v: float | None
    bitline_mv: float | None
    sense_to_q_ps: float | None


@dataclass(frozen=True)
class BenchResult:
    corner: str
    wordlines: int
    cycles: list[CycleResult]
    hold_margin_mv: float
    hold_margin_cell: tuple[str, int, int]
    hold_margin_cycle: int
    final_errors: list[tuple[str, int, int]]
    passed: bool
    details: dict[str, float] = field(default_factory=dict)


def bench_spec(wordlines: int) -> ColumnSpec:
    """The electrical netlist is the split column without dummy end rows."""
    return ColumnSpec(wordlines, bottom=False, top=False)


def bitline_ff(spec: ColumnSpec, *, extra_bitline_ff: float = 0.0) -> float:
    return WIRE_FF_PER_UM * (spec.wordlines * SLOT_UM + SPINE_ENTRY_UM) + extra_bitline_ff


def initial_state(side: str, wordline: int, row: int) -> int:
    return (SIDES.index(side) + wordline + row) % 2


def _suffix(side: str) -> str:
    return "" if side == "L" else "_R"


def _instance(side: str, wordline: int, row: int) -> str:
    return f"xcol.x{side.lower()}_{row}_{wordline}"


def _schedule(
    spec: ColumnSpec, sequence: Sequence[Access], timing: BenchTiming
) -> dict[str, list[tuple[float, int]]]:
    pins = [p for p in column_pins(spec) if p not in ("VDD", "VSS", "Q")]
    steps: dict[str, list[tuple[float, int]]] = {p: [(0.0, 0)] for p in pins}
    steps["WRENAN"] = [(0.0, 1)]
    steps["DLCKB"] = [(0.0, 1)]  # transparent at idle (LCK=0 -> DLCKB=1, DLCK=0)
    for side in SIDES:
        for r in range(MUX):
            steps[f"YSELN{_suffix(side)}[{r}]"] = [(0.0, 1)]

    def pulse(pin: str, start: float, end: float, active: int = 1) -> None:
        steps[pin] += [(start, active), (end, 1 - active)]

    for n, a in enumerate(sequence):
        t0, s = n * timing.period, _suffix(a.side)
        pulse(f"PRECHN{s}", t0 + timing.precharge_end, t0 + timing.period)
        pulse(
            f"WL{s}[{a.wordline}]", t0 + timing.wordline_rise, t0 + timing.wordline_fall
        )
        pulse(f"YSEL{s}[{a.row}]", t0 + timing.select_rise, t0 + timing.select_fall)
        pulse(
            f"YSELN{s}[{a.row}]", t0 + timing.select_rise, t0 + timing.select_fall, 0
        )
        # Close the pitch-matched DIN latch right before access (DLCKB falls, DLCK rises)
        # and reopen after the cycle, matching the macro's LCK timing.
        pulse("DLCKB", t0 + timing.precharge_end - 0.05, t0 + timing.select_fall, 0)
        pulse("DLCK", t0 + timing.precharge_end - 0.04, t0 + timing.select_fall, 1)
        if a.write:
            pulse("WRENA", t0 + timing.wordline_rise, t0 + timing.write_enable_fall)
            pulse(
                "WRENAN", t0 + timing.wordline_rise, t0 + timing.write_enable_fall, 0
            )
            # Present DIN during transparent window, then invert mid-write to prove latch hold!
            steps["DIN"].append((t0 + timing.select_rise, a.data))
            steps["DIN"].append((t0 + timing.wordline_rise + 0.05, 1 - a.data))
        else:
            pulse("SAE", t0 + timing.sense, t0 + timing.select_fall)
    for pin_steps in steps.values():
        pin_steps.sort(key=lambda step: step[0])
    return steps


SOLVER_ATTEMPTS: tuple[str, ...] = (
    ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 trtol=3 method=gear rshunt=1e10 cshunt=1e-18 klu",
    ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 trtol=3 method=gear rshunt=1e10 cshunt=1e-18",
    ".options reltol=1e-3 abstol=1e-11 vntol=1e-5 chgtol=1e-15 trtol=7 method=gear rshunt=1e10 cshunt=1e-16 klu itl4=120",
    ".options reltol=1e-3 abstol=1e-11 vntol=1e-5 method=trap rshunt=1e11 cshunt=1e-16 itl4=120",
)

_SHORTED_SUPPLY_FILL_RE = re.compile(
    r"^\s*N\S+\s+(?:vdd\s+vdd\s+vdd\s+vdd|vss\s+vss\s+vss\s+vss)\s+",
    re.IGNORECASE,
)


def _strip_shorted_supply_fills(netlist: str) -> str:
    """Drop 4-terminal shorted supply-fill dummies (zero current, cause -40 C OSDI gmin NaN)."""
    return "\n".join(
        ln for ln in netlist.splitlines() if not _SHORTED_SUPPLY_FILL_RE.match(ln)
    ) + "\n"


def render_deck(
    spec: ColumnSpec,
    sequence: Sequence[Access],
    corner: RomCorner,
    osdi: Path,
    timing: BenchTiming,
    netlist: str,
    *,
    extra_bitline_ff: float = 0.0,
    solver_options: str = SOLVER_ATTEMPTS[0],
) -> tuple[str, list[str]]:
    vdd = corner.vdd
    pins = column_pins(spec)
    wire_ff = bitline_ff(spec, extra_bitline_ff=extra_bitline_ff)
    lines = [
        f"* split 6T 1:1:1 HD column, 2 x {spec.wordlines} wordlines x {MUX} rows, {corner.name} corner",
        ".include models.pm",
        netlist,
        f".temp {corner.temperature_c:g}",
        solver_options,
        f"Vsupply vdd 0 {vdd:g}",
        "Xcol "
        + " ".join(
            "vdd" if p == "VDD" else "0" if p == "VSS" else _node(p) for p in pins
        )
        + f" {spec.name}",
        "CQ q 0 1f",
    ]
    for pin, steps in _schedule(spec, sequence, timing).items():
        lines.append(f"V_{_node(pin)} {_node(pin)} 0 {_pwl(steps, vdd, timing.slew)}")
    bitlines = [
        f"{b}{_suffix(side)}[{r}]"
        for side in SIDES
        for b in ("BL", "BLN")
        for r in range(MUX)
    ]
    for b in bitlines:
        lines.append(f"C{_node(b)} xcol.{_node(b)} 0 {wire_ff:.3f}f")
    cells = [
        (side, k, r)
        for side in SIDES
        for r in range(MUX)
        for k in range(spec.wordlines)
    ]
    for side, k, r in cells:
        value = initial_state(side, k, r)
        inst = _instance(side, k, r)
        lines.append(
            f".ic v({inst}.q)={value * vdd:g} v({inst}.qb)={(1 - value) * vdd:g}"
        )
    watch = ["q", "sae", *(f"xcol.{_node(b)}" for b in bitlines)]
    watch += [f"{_instance(*c)}.{n}" for c in cells for n in ("q", "qb")]
    vectors = " ".join(f"v({w})" for w in watch)
    stop = len(sequence) * timing.period
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=7",
        f"save {vectors}",
        f"tran {timing.max_step_ps:g}p {stop:g}n 0 {timing.max_step_ps:g}p",
        f"wrdata waveform.dat {vectors}",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), watch


def run_bench(
    wordlines: int,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    sequence: Sequence[Access] = DEFAULT_SEQUENCE,
    timing: BenchTiming | None = None,
    extra_bitline_ff: float = 0.0,
    timeout_s: float = 3600,
) -> BenchResult:
    """Simulate `sequence` at `corner` in `out` and check every cell and read."""
    timing = timing or BenchTiming()
    spec = bench_spec(wordlines)
    for a in sequence:
        if a.side not in SIDES or not (
            0 <= a.wordline < wordlines and 0 <= a.row < MUX
        ):
            raise ValueError(f"{a} is outside a 2 x {wordlines}-wordline column")
    out.mkdir(parents=True, exist_ok=True)
    netlist, models = spice_netlist(column_netlist(spec))
    netlist = _strip_shorted_supply_fills(netlist)
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(models))
    )
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    waveform = out / "waveform.dat"
    stop = len(sequence) * timing.period
    data = None
    watch: list[str] = []
    last_time = 0.0
    for solver_options in SOLVER_ATTEMPTS:
        deck, watch = render_deck(
            spec,
            sequence,
            corner,
            osdi,
            timing,
            netlist,
            extra_bitline_ff=extra_bitline_ff,
            solver_options=solver_options,
        )
        (out / "column.sp").write_text(deck)
        waveform.unlink(missing_ok=True)
        done = subprocess.run(
            [simulator, "-b", "column.sp"],
            cwd=out,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        (out / "column.log").write_text(done.stdout + done.stderr)
        if not waveform.is_file():
            continue
        candidate = np.loadtxt(waveform, skiprows=1)
        if candidate.ndim != 2 or candidate.shape[0] < 2:
            continue
        last_time = float(candidate[-1, 0] * 1e9)
        if last_time >= stop - 1e-3:
            data = candidate
            break
    if data is None:
        raise RuntimeError(
            f"ngspice stopped at {last_time:.3f} of {stop:g} ns; see {out / 'column.log'}"
        )
    time = data[:, 0] * 1e9
    traces = {w: data[:, j + 1] for j, w in enumerate(watch)}
    vdd = corner.vdd

    def at(net: str, t: float) -> float:
        return float(np.interp(t, time, traces[net]))

    state = {
        (s, k, r): initial_state(s, k, r)
        for s in SIDES
        for r in range(MUX)
        for k in range(wordlines)
    }
    cycles = []
    worst: tuple[float, tuple[str, int, int], int] = (float("inf"), ("L", 0, 0), 0)
    for n, a in enumerate(sequence):
        t0, t1 = n * timing.period, (n + 1) * timing.period
        window = (time >= t0) & (time < t1)
        for cell, value in state.items():
            if a.write and a.cell == cell:
                continue
            inst = _instance(*cell)
            diff = traces[f"{inst}.q"] - traces[f"{inst}.qb"]
            margin = float(np.min((diff if value else -diff)[window])) * 1000
            if margin < worst[0]:
                worst = (margin, cell, n)
        q = f"{_instance(*a.cell)}.q"
        write_ps = q_v = bitline_mv = sense_ps = None
        if a.write:
            ok = (at(q, t1 - 0.05) > vdd / 2) == bool(a.data)
            if a.data != state[a.cell]:
                hit = _crossing(time, traces[q], vdd / 2, t0, bool(a.data))
                if hit is not None and hit < t1:
                    write_ps = (hit - t0 - timing.wordline_rise) * 1000
            state[a.cell] = a.data if ok else 1 - a.data
            expected = a.data
        else:
            expected = state[a.cell]
            q_v = at("q", t0 + timing.sample)
            ok = (q_v > vdd / 2) == bool(expected)
            t_sense = t0 + timing.sense
            s = _suffix(a.side)
            bitline_mv = (
                at(f"xcol.{_node(f'BL{s}[{a.row}]')}", t_sense)
                - at(f"xcol.{_node(f'BLN{s}[{a.row}]')}", t_sense)
            ) * 1000
            if (at("q", t_sense) > vdd / 2) != bool(expected):
                hit = _crossing(time, traces["q"], vdd / 2, t_sense, bool(expected))
                if hit is not None and hit < t1:
                    sense_ps = (hit - t_sense) * 1000
        cycles.append(
            CycleResult(n, a, expected, ok, write_ps, q_v, bitline_mv, sense_ps)
        )
    end = len(sequence) * timing.period - 0.05
    errors = [
        c
        for c, v in state.items()
        if (at(f"{_instance(*c)}.q", end) > vdd / 2) != bool(v)
    ]
    passed = not errors and worst[0] > 0 and all(c.ok for c in cycles)
    return BenchResult(
        corner.name,
        wordlines,
        cycles,
        worst[0],
        worst[1],
        worst[2],
        errors,
        passed,
        {"bitline_ff": bitline_ff(spec, extra_bitline_ff=extra_bitline_ff)},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--wordlines", type=int, default=8, help="word slots in each half"
    )
    parser.add_argument(
        "--corners", nargs="+", choices=sorted(CORNERS), default=["typical"]
    )
    parser.add_argument(
        "--extra-bitline-ff",
        type=float,
        default=0.0,
        help="additional lumped bitline capacitance per BL/BLN (fF)",
    )
    parser.add_argument(
        "--sense-ns",
        type=float,
        default=0.7,
        help="SAE rise time from cycle start (ns)",
    )
    parser.add_argument(
        "--output-dir",
        "--out",
        dest="out",
        type=Path,
        default=Path("build/sram6t_hd/bench"),
    )
    args = parser.parse_args(argv)
    timing = BenchTiming(
        sense=args.sense_ns,
        wordline_fall=max(0.9, args.sense_ns + 0.2),
        write_enable_fall=max(0.95, args.sense_ns + 0.25),
    )
    osdi = default_osdi(args.out)
    failed = False
    report = {}
    for name in args.corners:
        result = run_bench(
            args.wordlines,
            CORNERS[name],
            osdi,
            args.out / name,
            timing=timing,
            extra_bitline_ff=args.extra_bitline_ff,
        )
        report[name] = asdict(result)
        failed |= not result.passed
        print(
            f"{name}: {'pass' if result.passed else 'FAIL'}; hold margin {result.hold_margin_mv:.0f} mV "
            f"at {result.hold_margin_cell} cycle {result.hold_margin_cycle}; "
            f"C_BL={result.details['bitline_ff']:.2f} fF; final errors {result.final_errors}"
        )
        for c in result.cycles:
            print(f"  {c}")
    (args.out / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
