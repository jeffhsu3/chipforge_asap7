"""Simulate a NOR ROM macro's read: ngspice, BSIM-CMG, a reduced netlist.

A 1024 x 148 macro has a quarter of a million transistors, nearly all of them
idle in any one read, so `read_path` keeps what one read uses and replaces the
rest with what the kept nets feel of them:

- a removed gate on a kept net becomes gate load, one merged device per model
  and net, its drain and source on the rail;
- a removed drain or source on a kept net becomes an off device of the same
  fins.  Its other side is the rail when the original's was, so it leaks as
  the original does; otherwise it joins the net, for its capacitance alone.

What stays: the controller, the address latches, the predecoders, the decoder
gates and bits of the words read, and the lane leaves of one data bit and the
replica.  The worst data bit is bit 0, the far end of its wordline and of the
PRECHN and SAMPLE columns, and the worst words are the two furthest from the
lane, so `read_sites` reads those with every other word of that bit programmed.

**Wires are estimates.**  `wire_estimates` gives the long nets a resistance and
capacitance from their drawn length, the stack's sheet values and a flat
capacitance per micron, as a ladder.  Nothing is extracted, and the supplies are
ideal.  A result is therefore evidence about the circuit and an estimate of its
delay, not sign-off: a report's ``timing_qualified`` stays false.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from .rom_decoder import RomDecoderSpec
from .rom_netlist import Transistor, rom_macro_devices
from .rom_views import LIBERTY_LOADS_FF, estimate_timing
from .rom_wire import OHM_PER_UM, WIRE_FF_PER_UM, wire_rc
from .spice import (
    _osdi_command_path,
    compile_bsimcmg107,
    find_default_bsimcmg107_source,
    find_default_model_card,
    translate_asap7_model,
)

__all__ = [
    "CORNERS",
    "LOADS_FF",
    "OHM_PER_UM",
    "WIRE_FF_PER_UM",
    "CornerTiming",
    "ReadPath",
    "RomCorner",
    "Stimulus",
    "Waveforms",
    "characterize",
    "characterize_corner",
    "circuit_digest",
    "default_osdi",
    "load_report",
    "read_errors",
    "read_path",
    "read_sites",
    "read_words",
    "render_deck",
    "search_limit",
    "simulate",
    "wire_estimates",
]

RAILS = {"VDD", "VSS"}
#: How short of its stop time a transient may end and still count as finished.
STOP_TOLERANCE_PS = 0.01
#: Segments of a wire's ladder.
LADDER = 4


@dataclass(frozen=True)
class RomCorner:
    """A process corner: which ASAP7 card, at what supply and temperature."""

    name: str
    card: str
    vdd: float
    temperature_c: float

    def model_card(self) -> Path:
        default = find_default_model_card()
        if default is None:
            raise FileNotFoundError("no ASAP7 model card: set ASAP7_MODEL_CARD")
        return default.with_name(self.card)


#: The corners the B-ROM's characterization reports, by Liberty corner name.
CORNERS = {
    "typical": RomCorner("typical", "7nm_TT_160803.pm", 0.70, 25),
    "fast": RomCorner("fast", "7nm_FF_160803.pm", 0.77, -40),
    "slow": RomCorner("slow", "7nm_SS_160803.pm", 0.63, 125),
}


# ── The reduced netlist ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class Load:
    """Merged devices standing in for removed ones on `net`."""

    model: str
    length: int
    net: str
    kind: str  # "gate", "leak" (off, to the rail) or "cap" (off, both ends on net)
    fins: int


@dataclass(frozen=True)
class ReadPath:
    """The devices one read needs, and the rest as loads on them."""

    devices: tuple[Transistor, ...]
    loads: tuple[Load, ...]
    removed: int


def read_words(spec: RomDecoderSpec) -> tuple[int, int]:
    """The two words furthest from the lane: the first and the last."""
    return 0, spec.array.words - 1


def read_sites(spec: RomDecoderSpec) -> list[tuple[int, int]]:
    """The worst image for bit 0: set in every word but the last.

    The first word reads a 1 down a fully loaded bitline; the last reads a 0
    while every other word's device leaks on it.  The other bits never matter.
    """
    last = spec.array.words - 1
    return [(w, b) for w in range(spec.array.words) for b in range(spec.array.bits)
            if not (b == 0 and w == last)]  # fmt: skip


_ARRAY = re.compile(r"^MA(T?[LR])_W\d+_B(\d+)$")
_DECODER = re.compile(r"^MDW(\d+)_")
_LEAF = re.compile(r"^MS(T?)_\w+_B(\d+)$")
_ROW = re.compile(r"^MS(T?)_\w+_R(\d+)$")
_WORD = re.compile(r"^WL<(\d+)>$")


def read_path(
    spec: RomDecoderSpec,
    programmed: Iterable[tuple[int, int]],
    words: Sequence[int],
    bits: Sequence[int],
) -> ReadPath:
    """Reduce the macro to reads of `words`, watching data `bits`.

    The replica's leaf, every mux way of each watched data bit (so unselected
    discharging bitlines stay live), and the bits' rows always stay.
    """
    lane = spec.sense_lane
    kept_wls = {w & (spec.wl_words - 1) for w in words}
    bot_leaves = {b for b in bits if b < spec.bot_bits} | {lane.replica_leaf}
    bot_phys_bits = {
        b * spec.mux + way for b in bits if b < spec.bot_bits for way in range(spec.mux)
    } | {spec.replica_bit}
    bot_rows = {lane.leaf_plan[leaf].row for leaf in bot_leaves}
    if spec.sample_feedback:
        bot_rows.add(lane.feedback_row)
    top_leaves: set[int] = set()
    top_phys_bits: set[int] = set()
    top_rows: set[int] = set()
    if spec.banks == 2:
        top_lane = spec.top_sense_lane
        top_leaves = {b - spec.bot_bits for b in bits if b >= spec.bot_bits}
        top_phys_bits = {
            (b - spec.bot_bits) * spec.mux + way
            for b in bits
            if b >= spec.bot_bits
            for way in range(spec.mux)
        }
        top_rows = {top_lane.leaf_plan[leaf].row for leaf in top_leaves}
    lines = {f"WL<{wl}>" for wl in kept_wls}

    def keep(d: Transistor) -> bool:
        if match := _ARRAY.match(d.name):
            is_top = match[1].startswith("T")
            phys = int(match[2])
            return d.gate in lines and phys in (top_phys_bits if is_top else bot_phys_bits)
        # These dummy fingers touch only an ideal rail and otherwise floating
        # diffusion and poly. They add no load to the read path.
        if d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO")) or d.gate.endswith("_EDGE_G"):
            return False
        if match := _DECODER.match(d.name):
            return int(match[1]) in kept_wls
        if match := _LEAF.match(d.name):
            is_top = bool(match[1])
            return int(match[2]) in (top_leaves if is_top else bot_leaves)
        if match := _ROW.match(d.name):
            is_top = bool(match[1])
            return int(match[2]) in (top_rows if is_top else bot_rows)
        return True

    every = rom_macro_devices(spec, programmed)
    kept = tuple(d for d in every if keep(d))
    live = {n for d in kept for n in (d.drain, d.gate, d.source)} - RAILS
    fins: Counter[tuple[str, int, str, str]] = Counter()
    for d in every:
        if keep(d):
            continue
        if d.gate in live:
            fins[d.model, d.length, d.gate, "gate"] += d.fins
        for net, other in ((d.drain, d.source), (d.source, d.drain)):
            if net in live:
                kind = "leak" if other in RAILS else "cap"
                fins[d.model, d.length, net, kind] += d.fins
    loads = tuple(
        Load(model, length, net, kind, count)
        for (model, length, net, kind), count in sorted(fins.items())
    )
    return ReadPath(kept, loads, len(every) - len(kept))


# ── Wires ─────────────────────────────────────────────────────────────────────
def wire_estimates(spec: RomDecoderSpec) -> dict[str, tuple[float, float]]:
    """Ohms and fF of each long net's patterns, by a regular expression on its name.

    Each is the run from the net's driver to its far end, along the layer it
    is drawn on:

    - a bitline: M2 across a half, then its routed M4 or M6 across half the lane;
    - a wordline: M3 down the array from the decoder;
    - a decoder line, PA or PB: across its M4/M6 rails from the lane across a half;
    - an address line and EVAL: M4/M6 across half the lane to the predecoders;
    - PRECHN and SAMPLE: M3 down the lane;
    - a row's SAMPLEB and SAMPLEL: M2 along it;
    - READY, and the CLK, A and Q pins: an M5 column.
    """
    half_um = spec.half.width / 1000
    lane_um = (spec.right_x - spec.half.width) / 1000
    array_um = spec.cells.height / 1000
    top_um = spec.top_cells.height / 1000 if spec.banks == 2 else 0.0
    branch_um = max(array_um, top_um)
    macro_um = (
        (spec.top_array_y + spec.top_cells.height) / 1000
        if spec.banks == 2
        else array_um + spec.height / 1000
    )
    # Keep the reduced ladders' nominal run lengths. Use the routed layer
    # of each bitline and the metal mix of each decoder net across row pairs.
    bitlines = {}
    for layer in ("M4", "M6"):
        bits = [str(p.bit) for p in spec.sense_lane.plan if p.layer == layer]
        if bits:
            bitlines[rf"BL[LR]<({'|'.join(bits)})>"] = wire_rc(
                (("M2", half_um), (layer, lane_um / 2))
            )
    if spec.banks == 2:
        for layer in ("M4", "M6"):
            tbits = [str(p.bit) for p in spec.top_sense_lane.plan if p.layer == layer]
            if tbits:
                bitlines[rf"BL[LR]T<({'|'.join(tbits)})>"] = wire_rc(
                    (("M2", half_um), (layer, lane_um / 2))
                )
    rails: dict[str, Counter] = {}
    for key, (_, x0, x1) in spec.segments.items():
        _, line = key
        if line == "EVAL" or line.startswith(("PA<", "PB<", "AL<", "ALN<")):
            rails.setdefault(line, Counter())[spec.segment_layers[key]] += x1 - x0
    decoder = {}
    for line, lengths in rails.items():
        span = lane_um / 2 + (half_um if line.startswith(("PA<", "PB<")) else 0)
        decoder[re.escape(line)] = wire_rc(
            (layer, span * length / lengths.total())
            for layer, length in lengths.items()
        )
    # For banks=2, each wordline drives two parallel H/2 M3 branches from the
    # central decoder (cutting WL RC by 4x); model the single worst branch RC
    # here and total capacitance via both banks' device loads.
    return {
        **bitlines,
        **decoder,
        r"WL<\d+>": wire_rc((("M3", branch_um),)),
        r"PRECHN|SAMPLE|YSEL<\d+>": wire_rc((("M3", branch_um),)),
        r"S_SAMPLE[BL]_R\d+|S_PRECHN[BL]_R\d+|S_YSEL[BL]\d+_R\d+|ST_SAMPLE[BL]_R\d+|ST_PRECHN[BL]_R\d+|ST_YSEL[BL]\d+_R\d+": wire_rc(
            (("M2", lane_um / 2),)
        ),
        r"READY": wire_rc((("M5", array_um),)),
        r"CLK|A\[\d+\]": wire_rc((("M5", array_um + spec.height / 1000),)),
        r"Q\[\d+\]": wire_rc((("M5", macro_um if spec.banks == 2 else array_um),)),
    }


def _along(spec: RomDecoderSpec, d: Transistor, net: str) -> float:
    """How far along `net`'s wire `d` stands, from the driver: 0 to 1."""
    half = spec.half.words
    if net.startswith(("BLL", "BLR")):
        if d.drain != net and d.source != net or not d.name.startswith("MA"):
            return 0.0
        match = re.match(r"^MAT?([LR])_W(\d+)_", d.name)
        word = int(match[2])
        return 1 - word / half if match[1] == "L" else (word + 1) / half
    if net.startswith("WL<"):
        if not d.name.startswith("MA"):
            return 0.0
        match = _ARRAY.match(d.name)
        is_top = match[1].startswith("T")
        bit = int(match[2])
        n_bits = spec.top_cells.bits if is_top else spec.cells.bits
        return 1 - bit / n_bits
    if net.startswith(("PA<", "PB<")):
        word = int(_DECODER.match(d.name)[1]) if _DECODER.match(d.name) else None
        if word is None:
            return 0.0
        side = word - half if word >= half else half - 1 - word
        return (side + 1) / half
    if net in ("PRECHN", "SAMPLE") or net.startswith("YSEL<"):
        return _lane_row(spec, d)
    if net.startswith(
        (
            "S_SAMPLEB",
            "S_SAMPLEL",
            "S_PRECHNB",
            "S_PRECHNL",
            "S_YSELB",
            "S_YSELL",
            "ST_SAMPLEB",
            "ST_SAMPLEL",
            "ST_PRECHNB",
            "ST_PRECHNL",
            "ST_YSELB",
            "ST_YSELL",
        )
    ):
        return 1.0 if _LEAF.match(d.name) else 0.0
    if net == "CLK" or net.startswith(("A[", "READY")):
        return 1.0
    if net.startswith("Q["):
        return 0.0
    return 1.0 if d.gate == net else 0.0


def _lane_row(spec: RomDecoderSpec, d: Transistor) -> float:
    """Leaves and clock inverters by their row, away from the central controller."""
    if match := _LEAF.match(d.name):
        is_top = bool(match[1])
        lane = spec.top_sense_lane if is_top else spec.sense_lane
        row = lane.leaf_plan[int(match[2])].row
        return (row + 1) / lane.rows if is_top else 1 - row / lane.rows
    if match := _ROW.match(d.name):
        is_top = bool(match[1])
        lane = spec.top_sense_lane if is_top else spec.sense_lane
        row = int(match[2])
        return (row + 1) / lane.rows if is_top else 1 - row / lane.rows
    return 0.0


def _node(net: str, step: int) -> str:
    return net if step == 0 else f"{net}@{step}"


def _ladders(
    spec: RomDecoderSpec, path: ReadPath
) -> tuple[list[tuple[str, str, str, str]], tuple[Transistor, ...], list[Load]]:
    """Each ladder element ``(name, net, net, value)``, and devices and loads
    moved onto the ladders' nodes."""
    wires = {re.compile(rf"^(?:{k})$"): v for k, v in wire_estimates(spec).items()}
    nets = {n for d in path.devices for n in (d.drain, d.gate, d.source)} - RAILS
    lines, wired = [], {}
    for net in sorted(nets):
        for pattern, (ohms, ff) in wires.items():
            if pattern.match(net):
                wired[net] = ohms, ff
                break
    split_nets = (
        {
            net
            for net in wired
            if net.startswith(("WL<", "YSEL<")) or net in ("PRECHN", "SAMPLE")
        }
        if spec.banks == 2
        else set()
    )
    for i, (net, (ohms, ff)) in enumerate(wired.items()):
        for step in range(LADDER):
            near, far = _node(net, step), _node(net, step + 1)
            lines.append((f"RW{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
            lines.append((f"CW{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
        if net in split_nets:
            # Parallel top-bank M3 branch driven from the same central driver node.
            for step in range(LADDER):
                near = net if step == 0 else f"{net}@T{step}"
                far = f"{net}@T{step + 1}"
                lines.append((f"RWT{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
                lines.append((f"CWT{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))

    if spec.sample_feedback:
        lane = spec.sense_lane
        ohms, ff = wire_rc(spec.sample_return_segments)
        for step in range(LADDER):
            near = _node("SAMPLE_ACKB", step) if step else lane.feedback_net
            far = _node("SAMPLE_ACKB", step + 1)
            lines.append((f"RACK{step}", near, far, f"{ohms / LADDER:.3f}"))
            lines.append((f"CACK{step}", far, "VSS", f"{ff / LADDER:.4f}f"))

    def moved(d: Transistor) -> Transistor:
        is_top_dev = d.name.startswith(("MATL_", "MATR_", "MST_"))

        def at(net: str) -> str:
            if (
                spec.sample_feedback
                and d.name.startswith("MC_")
                and net == lane.feedback_net
            ):
                return _node("SAMPLE_ACKB", LADDER)
            if net not in wired:
                return net
            step = round(_along(spec, d, net) * LADDER)
            if is_top_dev and net in split_nets and step > 0:
                return f"{net}@T{step}"
            return _node(net, step)

        return replace(d, drain=at(d.drain), gate=at(d.gate), source=at(d.source))

    loads = []
    for load in path.loads:
        if load.net not in wired:
            loads.append(load)
            continue
        if load.net in split_nets:
            # Distribute removed bank loads across both parallel H/2 branches.
            bot_fins = load.fins // 2
            top_fins = load.fins - bot_fins
            for branch_fins, prefix in ((bot_fins, ""), (top_fins, "T")):
                share, rest = divmod(branch_fins, LADDER)
                for step in range(LADDER):
                    fins = share + (step < rest)
                    if fins:
                        node = (
                            f"{load.net}@T{step + 1}"
                            if prefix
                            else _node(load.net, step + 1)
                        )
                        loads.append(replace(load, net=node, fins=fins))
            continue
        share, rest = divmod(load.fins, LADDER)
        for step in range(LADDER):
            fins = share + (step < rest)
            if fins:
                loads.append(replace(load, net=_node(load.net, step + 1), fins=fins))
    return lines, tuple(moved(d) for d in path.devices), loads


# ── The deck ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Stimulus:
    """Reads of `reads`, each a CLK cycle, low first; times in ps.

    The address arrives `setup` before CLK falls and, with `hold` given, turns
    to its complement that long after.  With `edge`, a flow-through read
    (`RomDecoderSpec.flow_through`), that is around CLK rising instead.  Either
    way read k's word is due when CLK rises after read k's own edge.  `tail`
    is more time after the last high phase, for an output still on its way.
    """

    reads: tuple[int, ...]
    low: float = 600.0
    high: float = 600.0
    setup: float = 200.0
    hold: float | None = None
    slew: float = 5.0
    load_ff: float = 1.0
    max_step: float = 1.0
    tail: float = 0.0
    edge: bool = False

    @property
    def first_fall(self) -> float:
        """Reset, released while CLK is high, leaves one high phase to recover."""
        return 2 * self.high + 2 * max(self.setup, 0) + 100.0

    def fall(self, read: int) -> float:
        return self.first_fall + read * (self.low + self.high)

    def rise(self, read: int) -> float:
        return self.fall(read) + self.low

    @property
    def stop(self) -> float:
        return self.fall(len(self.reads)) + self.high + self.tail


def _pwl(points: list[tuple[float, int]], vdd: float, slew: float) -> str:
    out, level = [f"0 {points[0][1] * vdd:g}"], points[0][1]
    for t, value in sorted(points[1:]):
        if value != level:
            out += [f"{t:.3f}p {level * vdd:g}", f"{t + slew:.3f}p {value * vdd:g}"]
            level = value
    return "PWL(" + " ".join(out) + ")"


def _clock(s: Stimulus) -> list[tuple[float, int]]:
    points = [(0.0, 1)]
    for read in range(len(s.reads)):
        points += [(s.fall(read), 0), (s.rise(read), 1)]
    return points


def _address(s: Stimulus, bit: int) -> list[tuple[float, int]]:
    value = lambda read: s.reads[read] >> bit & 1
    points = [(0.0, value(0))]
    for read in range(len(s.reads)):
        centre = (s.rise(read) if s.edge else s.fall(read)) + s.slew / 2
        points.append((centre - s.setup - s.slew / 2, value(read)))
        if s.hold is not None:
            points.append((centre + s.hold - s.slew / 2, 1 - value(read)))
    return points


def render_deck(
    spec: RomDecoderSpec,
    path: ReadPath,
    stimulus: Stimulus,
    corner: RomCorner,
    osdi: Path,
    watch: Sequence[str],
    *,
    wires: bool = True,
    q_nodeset: float | None = None,
    klu: bool = False,
) -> tuple[str, list[str]]:
    """The deck, and the nodes it writes to ``waveform.dat`` in order.

    `q_nodeset`, a fraction of VDD, gives the solver a first guess for every
    ``Q`` pin (see `simulate`)."""
    if wires:
        rc, devices, loads = _ladders(spec, path)
    else:
        rc, devices, loads = [], path.devices, list(path.loads)
    nets = {n for d in devices for n in (d.drain, d.gate, d.source, d.bulk)}
    nets |= {load.net for load in loads}
    nets |= {net for _, a, b, _ in rc for net in (a, b)}
    names = {net: f"n{i}" for i, net in enumerate(sorted(nets))}
    # An output's load, and what its reader sees, are at the pin: the wire's end.
    pins = {
        net: names.get(_node(net, LADDER), node)
        for net, node in names.items()
        if net.startswith("Q[") and "@" not in net
    }
    names.update(VSS="0", VDD="vdd")
    vdd = corner.vdd
    options = ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt=1e10"
    if spec.sample_feedback:
        # Resolve the remote clock's slow transitions at every Newton iteration.
        options += " itl4=100 bypass=0"
    if klu:
        options += " klu"
    lines = [
        f"* NOR ROM read at the {corner.name} corner",
        ".include models.pm",
        f".temp {corner.temperature_c:g}",
        options,
        f"Vsupply vdd 0 {vdd:g}",
        *(
            f".nodeset v({names[f'Q[{b}]']})={q_nodeset * vdd:g}"
            for b in range(spec.array.bits)
            if q_nodeset is not None and f"Q[{b}]" in names
        ),
        f"VCLK {names['CLK']} 0 {_pwl(_clock(stimulus), vdd, stimulus.slew)}",
        f"VRESETN {names['RESETN']} 0 "
        + _pwl([(0.0, 0), (stimulus.high, 1)], vdd, stimulus.slew),
    ]
    for bit in range(spec.address_bits):
        points = _address(stimulus, bit)
        lines.append(
            f"VA{bit} {names[f'A[{bit}]']} 0 {_pwl(points, vdd, stimulus.slew)}"
        )
    for b in range(spec.array.bits):
        if f"Q[{b}]" in names and stimulus.load_ff > 0:
            lines.append(f"CQ{b} {pins[f'Q[{b}]']} 0 {stimulus.load_ff:g}f")
    lines += [f"{name} {names[a]} {names[b]} {value}" for name, a, b, value in rc]
    for d in devices:
        lines.append(
            f"N{d.name} {names[d.drain]} {names[d.gate]} {names[d.source]} "
            f"{names[d.bulk]} {d.model} L={d.length}n NFIN={d.fins} NF=1"
        )
    for i, load in enumerate(loads):
        rail = "0" if load.model.startswith("n") else "vdd"
        net = names[load.net]
        terminals = {
            "gate": (rail, net, rail),
            "leak": (net, rail, rail),
            "cap": (net, rail, net),
        }[load.kind]
        lines.append(
            f"NLOAD{i} {terminals[0]} {terminals[1]} {terminals[2]} {rail} "
            f"{load.model} L={load.length}n NFIN={load.fins} NF=1"
        )
    nodes = [pins.get(w, names[w]) for w in watch]
    vectors = [f"v({node})" for node in nodes]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=9",
        "save " + " ".join(vectors),
        f"tran {stimulus.max_step:g}p {stimulus.stop:.3f}p 0 {stimulus.max_step:g}p",
        "wrdata waveform.dat " + " ".join(vectors),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), nodes


# ── Running it ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Waveforms:
    """Time in ps and each watched net's volts."""

    time: np.ndarray
    traces: dict[str, np.ndarray]
    vdd: float

    def at(self, net: str, t: float) -> float:
        return float(np.interp(t, self.time, self.traces[net]))

    def crossing(
        self, net: str, start: float, end: float, *, rising: bool, level: float = 0.5
    ) -> float | None:
        """When `net` first crosses `level` of VDD in the given direction."""
        threshold = level * self.vdd
        inside = (self.time >= start) & (self.time <= end)
        t, v = self.time[inside], self.traces[net][inside]
        above = v >= threshold
        hits = np.flatnonzero(
            above[1:] & ~above[:-1] if rising else ~above[1:] & above[:-1]
        )
        if not len(hits):
            return None
        i = hits[0]
        return float(t[i] + (threshold - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


@cache
def _supports_klu(simulator: str) -> bool:
    """ngspice announces optional KLU support in its version banner."""
    version = subprocess.run(
        [simulator, "--version"], check=False, capture_output=True, text=True
    )
    return "Compiled with KLU" in version.stdout + version.stderr


def simulate(
    spec: RomDecoderSpec,
    path: ReadPath,
    stimulus: Stimulus,
    corner: RomCorner,
    osdi: Path,
    watch: Sequence[str],
    out: Path,
    *,
    wires: bool = True,
    timeout_s: float = 3600,
) -> Waveforms:
    """Run one transient in `out` and read the watched nets back."""
    out.mkdir(parents=True, exist_ok=True)
    card = corner.model_card().read_text()
    models = sorted({d.model for d in path.devices} | {x.model for x in path.loads})
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, model) for model in models)
    )
    waveform = out / "waveform.dat"
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    # The output latches hold either value before the first read, and at the
    # fast corner with keepers the solver can fail to settle on one.  A first
    # guess for Q gets it there; the first read overwrites Q either way.
    # For a muxed flow-through read, start with the latch low so the first
    # programmed word must actually switch Q. A nodeset is only a DC guess.
    guesses = (0.0, 1.0) if spec.sample_feedback else (None, *Q_NODESETS)
    klu = spec.sample_feedback and _supports_klu(simulator)
    for q_nodeset in guesses:
        deck, _ = render_deck(
            spec,
            path,
            stimulus,
            corner,
            osdi,
            watch,
            wires=wires,
            q_nodeset=q_nodeset,
            klu=klu,
        )
        (out / "read.sp").write_text(deck)
        waveform.unlink(missing_ok=True)
        done = subprocess.run(
            [simulator, "-b", "read.sp"],
            cwd=out,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        (out / "read.log").write_text(done.stdout + done.stderr)
        if not OPERATING_POINT_FAILED.search(done.stdout + done.stderr) and (
            not spec.sample_feedback or "tran simulation(s) aborted" not in done.stderr
        ):
            break
    if done.returncode or not waveform.is_file():
        raise RuntimeError(
            f"ngspice failed (exit {done.returncode}); see {out}/read.log"
        )
    data = np.loadtxt(waveform, skiprows=1)
    if data.ndim != 2 or data[-1, 0] * 1e12 < stimulus.stop - STOP_TOLERANCE_PS:
        raise RuntimeError(f"incomplete transient; see {out}/read.log")
    traces = {name: data[:, i + 1] for i, name in enumerate(watch)}
    return Waveforms(data[:, 0] * 1e12, traces, corner.vdd)


#: ngspice's words when no operating point was found.
OPERATING_POINT_FAILED = re.compile(r"operating point could not be simulated")
#: The first guesses for ``Q``, as a fraction of VDD, tried in turn when ngspice
#: finds no operating point.
Q_NODESETS = (1.0, 0.0)


# ── Characterizing ────────────────────────────────────────────────────────────
#: A report's format, so that a reader can refuse one it doesn't know.
REPORT_FORMAT = "chipforge-asap7-rom-timing/2"
#: The output loads ``CLK`` to ``Q`` is measured at, in fF.
LOADS_FF = LIBERTY_LOADS_FF
#: The load every other measurement runs at, in fF.
NOMINAL_LOAD_FF = 1.0
#: How long the droop run holds ``CLK`` low, in ps.
DROOP_LOW_PS = 6000.0
#: The fraction of VDD `max_low` extrapolates a bitline down to.  The leaf's NAND
#: hasn't flipped by then: at 1024 words and the slow corner, a bitline at 0.39 V
#: of 0.63 V after 20 ns left ``D`` at 7% of VDD.
DROOP_LIMIT = 2 / 3
#: A bitline falling slower than this, in mV/ns, is held: a keeper's line
#: settles a little under VDD, and at this rate it would take some 20 ms to fall
#: 0.2 V, so `max_low` has no limit to report.
HELD_MV_PER_NS = 0.01
#: A logic level is good within this fraction of VDD of its rail.
LEVEL_TOLERANCE = 0.2


@dataclass(frozen=True)
class CornerTiming:
    """One corner's measurements in ps, with no margin added.

    ``clk_q_*`` and ``q_*_slew`` hold one value per load in `LOADS_FF`; a slew is
    20% to 80% of the swing.  ``max_low`` is measured when a line crosses the
    threshold during the run and otherwise extrapolated from `droop`,
    the worst bitline's fall in mV/ns while ``CLK`` is low, and is ``None`` if it
    did not fall.  ``min_period`` is the shortest cycle at 50% duty that reads,
    measured for a flow-through read, whose setup and hold are to ``CLK``
    rising rather than falling.
    """

    clk_q_rise: tuple[float, ...]
    clk_q_fall: tuple[float, ...]
    q_rise_slew: tuple[float, ...]
    q_fall_slew: tuple[float, ...]
    setup: float
    hold: float
    min_low: float
    min_high: float
    droop: float
    max_low: float | None
    aborted: int = 0
    min_period: float | None = None


def read_errors(
    w: Waveforms, stimulus: Stimulus, expected: Sequence[int], net: str = "Q[0]"
) -> list[str]:
    """What is wrong with `net` over `stimulus`'s reads; empty if nothing is.

    Each read's value has to be there when the next ``CLK`` rise comes, so a
    value that passes through the register early shows as the wrong word then.
    """
    errors = []
    swing = LEVEL_TOLERANCE * w.vdd
    for k, want in enumerate(expected):
        last = k + 1 == len(expected)
        when = stimulus.stop if last else stimulus.rise(k + 1)
        value = w.at(net, when)
        if abs(value - want * w.vdd) > swing:
            errors.append(
                f"read {k}: {net} is {value:.3f} V at {when:g} ps, not {want}"
            )
    return errors


def search_limit(
    passes: Callable[[Sequence[float]], Sequence[bool]],
    low: float,
    high: float,
    *,
    points: int = 6,
    resolution: float = 5.0,
) -> float:
    """The smallest value found to pass, `low` taken to fail and `high` to pass.

    Each round tries `points` values at once.  A failure above a pass moves the
    bracket above that failure, so a limit that isn't monotonic comes out on the
    safe side.
    """
    while high - low > resolution:
        step = (high - low) / (points + 1)
        values = [low + step * (i + 1) for i in range(points)]
        results = list(passes(values))
        failed = [v for v, ok in zip(values, results, strict=True) if not ok]
        if failed:
            low = max(failed)
        passed = [v for v, ok in zip(values, results, strict=True) if ok and v > low]
        if passed:
            high = min(passed)
    return high


def default_osdi(build: Path) -> Path:
    """BSIM-CMG's OSDI library under `build`, compiled the first time."""
    output = build / "BSIMCMG107.osdi"
    if output.is_file():
        return output.resolve()
    source = find_default_bsimcmg107_source()
    if source is None:
        raise FileNotFoundError(
            "no BSIM-CMG 107 source: set BSIMCMG107_SOURCE or pass an OSDI library"
        )
    return compile_bsimcmg107(source, output)


def _edge(
    w: Waveforms, start: float, end: float, *, rising: bool
) -> tuple[float | None, float | None]:
    """``Q[0]``'s 50% crossing after `start`, and its 20% to 80% time."""
    mid = w.crossing("Q[0]", start, end, rising=rising)
    first = w.crossing("Q[0]", start, end, rising=rising, level=0.2 if rising else 0.8)
    second = w.crossing("Q[0]", start, end, rising=rising, level=0.8 if rising else 0.2)
    if mid is None or first is None or second is None:
        return None, None
    return mid - start, second - first


def characterize_corner(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    jobs: int = 6,
    resolution: float = 10.0,
    timeout_s: float = 3600,
    path: ReadPath | None = None,
) -> CornerTiming:
    """Measure one corner, running up to `jobs` simulations at a time.

    A read of the two furthest words back and forth takes ``Q[0]`` both ways.
    Every limit is searched with the others relaxed, so they don't add: a
    period at both minimums together has not been run.
    """
    a, b = read_words(spec)
    reads = (a, b, a)
    expected = (1, 0, 1)
    path = path or read_path(spec, read_sites(spec), (a, b), (0,))
    aborted = []
    numbers = itertools.count()

    def run(stimulus: Stimulus) -> Waveforms:
        return simulate(
            spec, path, stimulus, corner, osdi, ("Q[0]",),
            out / f"run{next(numbers):03d}", timeout_s=timeout_s,
        )  # fmt: skip

    def good(stimulus: Stimulus) -> bool:
        try:
            return not read_errors(run(stimulus), stimulus, expected)
        except (RuntimeError, subprocess.TimeoutExpired):
            aborted.append(stimulus)
            return False

    def many(make: Callable[[float], Stimulus]) -> Callable[..., list[bool]]:
        def passes(values: Sequence[float]) -> list[bool]:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                return list(pool.map(lambda v: good(make(v)), values))

        return passes

    # A cycle long enough to read, from the estimate and then by doubling.
    # The estimate models the two-phase read; its array's is a start for either.
    guess = estimate_timing(replace(spec, flow_through=False)).at(corner.name)
    low = max(400.0, round(guess.min_low))
    high = max(400.0, round(guess.min_high))
    edge = spec.flow_through
    for _ in range(4):
        if good(Stimulus(reads, low=low, high=high, edge=edge)):
            break
        low, high = 2 * low, 2 * high
    else:
        raise RuntimeError(
            f"no read succeeded at the {corner.name} corner, up to CLK low {low:g} ps"
        )
    base = Stimulus(reads, low=low, high=high, edge=edge)
    # The phase the address is set up and held across.
    window = high if edge else low

    # CLK to Q at each load.  The base cycle reads at the nominal load; a
    # heavier one may carry the last read past the stop, so it gets a tail.
    def measure(load: float) -> tuple[tuple[float, float], tuple[float, float]]:
        stimulus = replace(base, load_ff=load, tail=high)
        w = run(stimulus)
        errors = read_errors(w, stimulus, expected)
        if errors:
            raise RuntimeError(f"at {load:g} fF: {errors[0]}")
        settle = stimulus.slew / 2
        rise = _edge(w, stimulus.rise(2) + settle, stimulus.stop, rising=True)
        fall = _edge(w, stimulus.rise(1) + settle, stimulus.rise(2), rising=False)
        if None in rise or None in fall:
            raise RuntimeError(f"Q[0] did not switch twice at {load:g} fF")
        return rise, fall

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        edges = list(pool.map(measure, LOADS_FF))

    # Each limit, one at a time.  Setup can be negative: the address latches
    # close only after PRECHN has risen.
    setup_floor = -window / 2
    if many(lambda s: replace(base, setup=s))([setup_floor])[0]:
        setup = setup_floor
    else:
        setup = search_limit(
            many(lambda s: replace(base, setup=s)),
            setup_floor,
            base.setup,
            points=jobs,
            resolution=resolution,
        )
    if many(lambda h: replace(base, hold=h))([0.0])[0]:
        hold = 0.0
    else:
        if not many(lambda h: replace(base, hold=h))([window / 2])[0]:
            raise RuntimeError(f"address hold of {window / 2:g} ps does not read")
        hold = search_limit(
            many(lambda h: replace(base, hold=h)),
            0.0,
            window / 2,
            points=jobs,
            resolution=resolution,
        )
    min_low = search_limit(
        many(lambda v: replace(base, low=v)),
        base.slew,
        low,
        points=jobs,
        resolution=resolution,
    )
    min_high = search_limit(
        many(lambda v: replace(base, high=v, tail=high)),
        base.slew,
        high,
        points=jobs,
        resolution=resolution,
    )
    min_period = None
    if edge:
        min_period = search_limit(
            many(lambda v: replace(base, low=v / 2, high=v / 2, tail=high)),
            2 * base.slew,
            low + high,
            points=jobs,
            resolution=resolution,
        )
    droop, max_low = _droop(spec, path, corner, osdi, out / "droop", timeout_s)
    return CornerTiming(
        clk_q_rise=tuple(round(e[0][0], 2) for e in edges),
        clk_q_fall=tuple(round(e[1][0], 2) for e in edges),
        q_rise_slew=tuple(round(e[0][1], 2) for e in edges),
        q_fall_slew=tuple(round(e[1][1], 2) for e in edges),
        setup=round(setup, 2),
        hold=round(hold, 2),
        min_low=round(min_low, 2),
        min_high=round(min_high, 2),
        droop=round(droop, 3),
        max_low=None if max_low is None else round(max_low),
        aborted=len(aborted),
        min_period=None if min_period is None else round(min_period, 2),
    )


def _droop(
    spec: RomDecoderSpec,
    path: ReadPath,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    timeout_s: float,
) -> tuple[float, float | None]:
    """The worst bitline's fall in mV/ns with ``CLK`` held low, and how long
    ``CLK`` can stay low before it reaches `DROOP_LIMIT` of VDD, in ps.

    The read selects a word with no bit here and every other word has one, so
    only a keeper holds the line up and all of them leak.  The rate falls with
    the voltage, so a straight line from the end of the run is on the safe side.
    A line falling slower than `HELD_MV_PER_NS` is held: no limit, ``None``.
    """
    _, word = read_words(spec)
    _, phys_bit = spec.map_site(word, 0)
    nets = (f"BLL<{phys_bit}>", f"BLR<{phys_bit}>")
    stimulus = Stimulus((word,), low=DROOP_LOW_PS, high=1500.0)
    w = simulate(spec, path, stimulus, corner, osdi, nets, out, timeout_s=timeout_s)
    start = stimulus.fall(0)
    middle, end = start + DROOP_LOW_PS / 2, start + DROOP_LOW_PS
    rate = 0.0
    limits = []
    for net in nets:
        now = w.at(net, end)
        slope = (w.at(net, middle) - now) / (end - middle)  # V/ps
        rate = max(rate, slope)
        crossing = w.crossing(net, start, end, rising=False, level=DROOP_LIMIT)
        if w.at(net, start) <= DROOP_LIMIT * w.vdd:
            limits.append(0.0)
        elif crossing is not None:
            limits.append(crossing - start)
        elif slope * 1e6 >= HELD_MV_PER_NS:
            limits.append(DROOP_LOW_PS + max(0.0, now - DROOP_LIMIT * w.vdd) / slope)
    return rate * 1e6, min(limits, default=None)


def characterize(
    spec: RomDecoderSpec,
    corners: Sequence[str],
    osdi: Path,
    out: Path,
    *,
    jobs: int = 6,
    resolution: float = 10.0,
    timeout_s: float = 3600,
) -> dict:
    """Measure `corners` and return the report ``--timing`` reads.

    A corner whose simulations cannot finish is recorded under ``failed``
    instead of ending the rest.
    """
    a, b = read_words(spec)
    path = read_path(spec, read_sites(spec), (a, b), (0,))
    measured, failed = {}, {}
    for name in corners:
        try:
            measured[name] = asdict(
                characterize_corner(
                    spec,
                    CORNERS[name],
                    osdi,
                    out / name,
                    jobs=jobs,
                    resolution=resolution,
                    timeout_s=timeout_s,
                    path=path,
                )
            )
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failed[name] = str(exc)
    return {
        "format": REPORT_FORMAT,
        "macro": spec.macro_name,
        "circuit_sha256": circuit_digest(spec),
        "words": spec.array.words,
        "bits": spec.array.bits,
        "bit": 0,
        "read_words": [a, b],
        "programming": "worst case: every bit of the measured bit's column but one",
        "devices_simulated": len(path.devices),
        "devices_removed": path.removed,
        "input_slew_ps": Stimulus((0,)).slew,
        "loads_ff": list(LOADS_FF),
        "nominal_load_ff": NOMINAL_LOAD_FF,
        "wires": "estimated",
        "extracted": False,
        "timing_qualified": False,
        "corners": measured,
        "failed": failed,
    }


def circuit_digest(spec: RomDecoderSpec) -> str:
    """A hash of the netlist a report measures, so a changed circuit refuses it.

    A macro's name only says its shape.  Programming is `read_sites`, the same
    for every image.
    """
    devices = sorted(
        (d.name, d.drain, d.gate, d.source, d.bulk, d.model, d.length, d.fins)
        for d in rom_macro_devices(spec, read_sites(spec))
    )
    return hashlib.sha256(repr(devices).encode()).hexdigest()


def load_report(path: Path, spec: RomDecoderSpec) -> dict[str, CornerTiming]:
    """The measured corners of the report at `path`, which must be of `spec` as it
    is now."""
    report = json.loads(Path(path).read_text())
    if report.get("format") != REPORT_FORMAT:
        raise ValueError(f"{path} is not a {REPORT_FORMAT} report")
    if report.get("macro") != spec.macro_name:
        raise ValueError(
            f"{path} measured {report.get('macro')}, not {spec.macro_name}"
        )
    if report.get("circuit_sha256") != circuit_digest(spec):
        raise ValueError(f"{path} measured a different circuit: characterize it again")
    return {
        name: CornerTiming(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in corner.items()
            }
        )
        for name, corner in report["corners"].items()
    }
