"""Transient bench of one split 6T column: write and read both halves through the one spine.

The deck is the column's own CDL (`column_netlist`, the netlist LVS compares
the layout with), its devices as BSIM-CMG OSDI instances, plus a lumped wire
capacitance on each bitline.  The controls are driven directly, one access a
cycle, to one side:

::

    cycle start  precharge every bitline; the amplifier reset (SAE low)
    + pre        the accessed side's precharge off; its WL rises (a write: the driver on)
    + sense      a read: SAE rises and the row's bitline difference is latched to Q
    + wl         the wordline falls, then the write driver turns off

The other side keeps its precharge on and its selects off all cycle.  Each
cell starts at ``(side + wordline + row) % 2``.  The default sequence writes
and reads both values on both sides, and reads the cell in the same word slot
and mux row of the other side right after a write, so a side that leaked into
the shared sense lines would show.  Every cell is watched throughout: a cell
no write targets must keep its value with margin through every read and
half-selected write of its wordline.

Usage::

    python -m chipforge_asap7.sram6t.column_bench --wordlines 8 --out build/sram6t/bench
"""

from __future__ import annotations

import argparse
import json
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
    "render_deck",
    "run_bench",
]

#: One wordline slot, um.
SLOT_UM = 0.108
#: Past the last cell to the spine's leaves: the dummy, the tap, the entry.
SPINE_ENTRY_UM = 0.216 + 0.6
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
    Access("L", 0, 0, write=True, data=1),
    Access("L", 0, 0),
    Access("R", 0, 0),  # the same slot and row on the other side: still 1
    Access("R", 1, 2, write=True, data=1),
    Access("R", 1, 2),
    Access("L", 1, 2),  # the other side's twin: still 0
    Access("L", 3, 3, write=True, data=0),
    Access("L", 3, 3),
)


@dataclass(frozen=True)
class BenchTiming:
    """When each control moves within a cycle, ns from the cycle's start."""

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
    """The netlist is the column's without its dummy end rows."""
    return ColumnSpec(wordlines, bottom=False, top=False)


def bitline_ff(spec: ColumnSpec) -> float:
    return WIRE_FF_PER_UM * (spec.wordlines * SLOT_UM + SPINE_ENTRY_UM)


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
    for p in ("WRENAN", "OE"):
        steps[p] = [(0.0, 1)]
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
        pulse(f"YSELN{s}[{a.row}]", t0 + timing.select_rise, t0 + timing.select_fall, 0)
        if a.write:
            pulse("WRENA", t0 + timing.wordline_rise, t0 + timing.write_enable_fall)
            pulse("WRENAN", t0 + timing.wordline_rise, t0 + timing.write_enable_fall, 0)
            steps["D"].append((t0 + timing.select_rise, a.data))
        else:
            pulse("SAE", t0 + timing.sense, t0 + timing.select_fall)
    for pin_steps in steps.values():
        pin_steps.sort(key=lambda step: step[0])
    return steps


def render_deck(
    spec: ColumnSpec,
    sequence: Sequence[Access],
    corner: RomCorner,
    osdi: Path,
    timing: BenchTiming,
    netlist: str,
) -> tuple[str, list[str]]:
    vdd = corner.vdd
    pins = column_pins(spec)
    wire_ff = bitline_ff(spec)
    lines = [
        f"* split 6T column, 2 x {spec.wordlines} wordlines x {MUX} rows, {corner.name} corner",
        ".include models.pm",
        netlist,
        f".temp {corner.temperature_c:g}",
        # chgtol/trtol as the 1R1W macro bench: the default charge tolerance
        # collapses the step when the output latch flips (typical, ~15 ns).
        ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 trtol=3 method=gear rshunt=1e10",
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
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(models))
    )
    deck, watch = render_deck(spec, sequence, corner, osdi, timing, netlist)
    (out / "column.sp").write_text(deck)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    waveform = out / "waveform.dat"
    waveform.unlink(missing_ok=True)
    done = subprocess.run([simulator, "-b", "column.sp"], cwd=out, capture_output=True, text=True,
                          timeout=timeout_s, check=False)  # fmt: skip
    (out / "column.log").write_text(done.stdout + done.stderr)
    if not waveform.is_file():
        raise RuntimeError(f"ngspice wrote no waveform; see {out / 'column.log'}")
    data = np.loadtxt(waveform, skiprows=1)
    time = data[:, 0] * 1e9
    stop = len(sequence) * timing.period
    if time[-1] < stop - 1e-3:
        raise RuntimeError(
            f"ngspice stopped at {time[-1]:.3f} of {stop:g} ns; see {out / 'column.log'}"
        )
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
            bitline_mv = (at(f"xcol.{_node(f'BL{s}[{a.row}]')}", t_sense)
                          - at(f"xcol.{_node(f'BLN{s}[{a.row}]')}", t_sense)) * 1000  # fmt: skip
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
    return BenchResult(corner.name, wordlines, cycles, worst[0], worst[1], worst[2], errors, passed,
                       {"bitline_ff": bitline_ff(spec)})  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--wordlines", type=int, default=8, help="word slots in each half"
    )
    parser.add_argument(
        "--corners", nargs="+", choices=sorted(CORNERS), default=["typical"]
    )
    parser.add_argument(
        "--output-dir",
        "--out",
        dest="out",
        type=Path,
        default=Path("build/sram6t/bench"),
    )
    args = parser.parse_args(argv)
    osdi = default_osdi(args.out)
    failed = False
    report = {}
    for name in args.corners:
        result = run_bench(args.wordlines, CORNERS[name], osdi, args.out / name)
        report[name] = asdict(result)
        failed |= not result.passed
        print(f"{name}: {'pass' if result.passed else 'FAIL'}; hold margin {result.hold_margin_mv:.0f} mV "
              f"at {result.hold_margin_cell} cycle {result.hold_margin_cycle}; final errors {result.final_errors}")  # fmt: skip
        for c in result.cycles:
            print(f"  {c}")
    (args.out / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
