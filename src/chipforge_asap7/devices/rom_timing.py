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
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from ..layout.grid import GATE_PITCH, GATE_WIDTH
from . import rom_m3
from .rom_decoder import COARSE_RETURNS, RomDecoderSpec
from .rom_netlist import (
    Transistor,
    _controller,
    _decoder,
    _lane,
    _latches,
    _shift_rings,
    rom_macro_devices,
)
from .rom_views import LIBERTY_LOADS_FF, estimate_timing
from .rom_wire import FITTED_OHM_PER_UM, OHM_PER_UM, WIRE_FF_PER_UM, clock_track_rc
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
    "EnergyMeasurement",
    "ReadPath",
    "RomCorner",
    "Stimulus",
    "Waveforms",
    "characterize",
    "characterize_corner",
    "circuit_digest",
    "default_osdi",
    "load_report",
    "measure_energy",
    "measure_idle_energy",
    "measure_leakage",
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
        if default is not None:
            return default.with_name(self.card)
        # Inside a git worktree, resolve the main checkout's sibling asap7 PDK.
        try:
            common = subprocess.check_output(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=Path(__file__).resolve().parent,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            candidate = (
                Path(common).resolve().parents[1]
                / "asap7"
                / "asap7_pdk_r1p7"
                / "models"
                / "hspice"
                / self.card
            )
            if candidate.is_file():
                return candidate
        except (OSError, subprocess.CalledProcessError, IndexError):
            pass
        raise FileNotFoundError("no ASAP7 model card: set ASAP7_MODEL_CARD")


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
    # Name the particular kept transistor, so an offset never moves a whole
    # wordline, the replica or any of the unselected bitcell loads.
    gate_offsets_mv: tuple[tuple[str, float], ...] = ()


def read_words(spec: RomDecoderSpec) -> tuple[int, int]:
    """The two words furthest from the lane: the first and the last (or 0, 1 for sequential)."""
    if spec.sequential:
        return 0, 1
    return 0, spec.array.words - 1


def read_sites(spec: RomDecoderSpec) -> list[tuple[int, int]]:
    """The worst image for bit 0: set in every word but the zero word.

    The first word reads a 1 down a fully loaded bitline; the zero word reads a 0
    while every other word's device leaks on it.  The other bits never matter.
    """
    zero_word = 1 if spec.sequential else spec.array.words - 1
    return [(w, b) for w in range(spec.array.words) for b in range(spec.array.bits)
            if not (b == 0 and w == zero_word)]  # fmt: skip


_ARRAY = re.compile(r"^MA(T?[LR])_W\d+_B(\d+)$")
_DECODER = re.compile(r"^MDW(\d+)_")
_LEAF = re.compile(r"^MS(T?)_\w+_B(\d+)$")
_ROW = re.compile(r"^MS(T?)_\w+_R(\d+)$")
_WORD = re.compile(r"^WL<(\d+)>$")
_COARSE_STAGE = re.compile(r"^MSC_M[NP]_[MS][A-Z0-9]+_(\d+)$")


def _read_path_from_devices(
    spec: RomDecoderSpec,
    every: tuple[Transistor, ...],
    words: Sequence[int],
    bits: Sequence[int],
    *,
    extra_bot_rows: Iterable[int] = (),
    extra_top_rows: Iterable[int] = (),
) -> ReadPath:
    """Reduce a pre-built macro device tuple to reads of `words`, watching `bits`."""
    lane = spec.sense_lane
    kept_wls = {spec.map_site(w, 0)[0] for w in words}
    prune_coarse = False
    kept_coarse: set[int] = set()
    if spec.sequential and spec.coarse_stages > 32:
        kept_groups = {wl // spec.interleave for wl in kept_wls}
        max_g = max(kept_groups, default=0)
        if max_g + 1 < spec.coarse_stages - 1:
            prune_coarse = True
            kept_coarse = set(range(max_g + 2)) | kept_groups
    bot_leaves = {b for b in bits if b < spec.bot_bits} | {lane.replica_leaf}
    bot_phys_bits = {
        lane.phys_bit_of(b, way)
        for b in bits
        if b < spec.bot_bits
        for way in range(spec.mux)
    } | {spec.replica_bit}
    bot_rows = (
        {lane.leaf_plan[leaf].row for leaf in bot_leaves}
        | {lane.replica_row}
        | set(extra_bot_rows)
    )
    if spec.sample_feedback:
        bot_rows.add(lane.feedback_row)
    top_leaves: set[int] = set()
    top_phys_bits: set[int] = set()
    top_rows: set[int] = set(extra_top_rows)
    if spec.banks == 2:
        top_lane = spec.top_sense_lane
        top_leaves = {b - spec.bot_bits for b in bits if b >= spec.bot_bits}
        top_phys_bits = {
            top_lane.phys_bit_of(b - spec.bot_bits, way)
            for b in bits
            if b >= spec.bot_bits
            for way in range(spec.mux)
        }
        top_rows |= {top_lane.leaf_plan[leaf].row for leaf in top_leaves}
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
        if prune_coarse and (match := _COARSE_STAGE.match(d.name)):
            return int(match[1]) in kept_coarse
        return True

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
    return _read_path_from_devices(
        spec, rom_macro_devices(spec, programmed), words, bits
    )


# ── Wires ─────────────────────────────────────────────────────────────────────
#: FasterCap 3-D BEM calibrated per-layer wire capacitance (fF/um) on the ASAP7
#: NOR ROM interconnect stack (see :data:`rom_extraction.DEFAULT_STACK_CAP_FF_PER_UM`).
STACK_CAP_FF_PER_UM: dict[str, float] = {
    "M1": 0.1250,
    "M2": 0.1163,
    "M3": 0.1048,
    "M3_dense": 0.1180,
    "M4": 0.1592,
    "M5": 0.1350,
    "M6": 0.1492,
}
#: ASAP7 via resistances (ohms) from :data:`verification.stack.STACK_CONDUCTORS`.
_R_V0 = 19.38
_R_V1 = 19.53
_R_V2 = 19.53
_R_V3 = 19.53
_R_V4 = 17.00
_R_V5 = 17.00
#: Effective WL resistance per micron (M3 || vertical poly strap, ohms/um).
_WL_OHM_PER_UM = 1.0 / (1.0 / OHM_PER_UM["M3"] + 1.0 / (7.1429 * 1000 / GATE_WIDTH))


def _wordline_delta(wide_um: float) -> tuple[float, float]:
    # Same parallel gate-poly path as a narrow wordline.
    metal = OHM_PER_UM["M3"] + rom_m3.R_DELTA
    wide_r = 1.0 / (1.0 / metal + 1.0 / (7.1429 * 1000 / GATE_WIDTH))
    return (
        wide_um * (wide_r - _WL_OHM_PER_UM),
        wide_um * STACK_CAP_FF_PER_UM["M3"] * (rom_m3.WL_CAP_RATIO - 1),
    )


def _lane_m3_rc(
    rc: tuple[float, float], wide_um: float, r_delta: float = rom_m3.R_DELTA
) -> tuple[float, float]:
    """SAMPLE and PRECHN use the same dense 54 nm pitch M3 coupon."""
    r, c = rc
    return (
        r + wide_um * r_delta,
        c + wide_um * STACK_CAP_FF_PER_UM["M3_dense"] * (rom_m3.SAMPLE_CAP_RATIO - 1),
    )


def _stack_rc(
    segments: Iterable[tuple[str, float]],
    *,
    extra_ohms: float = 0.0,
    extra_ff: float = 0.0,
    ohm_per_um: Mapping[str, float] = OHM_PER_UM,
) -> tuple[float, float]:
    """Resistance (ohms) and FasterCap-calibrated capacitance (fF) along segments."""
    ohms = extra_ohms
    ff = extra_ff
    for layer, um in segments:
        r_layer = "M3" if layer == "M3_dense" else layer
        ohms += ohm_per_um[r_layer] * um
        ff += STACK_CAP_FF_PER_UM[layer] * um
    return ohms, ff


def _prechn_trunk_rc(
    spec: RomDecoderSpec, *, fitted: bool = False
) -> tuple[float, float]:
    """The ``PRECHN`` a controller drives to the sense lane, without selective
    precharge."""
    lane = spec.sense_lane
    dx_pre = abs(spec.control_pin_x("PRECHN") - lane.prechn_x) / 1000 if spec.control else 0.0
    # The sequential controller reaches the lane through the M4 channel.
    segments = [("M4" if spec.sequential else "M2", dx_pre), ("M3_dense", spec.cells.height / 1000)]
    extra_ff = 0.35
    if spec.mux == 1:
        # Unbuffered mux=1 rows distribute PRECHN across every row on M2.
        row_um = lane.row_spec(lane.leaves).width / 1000
        segments.append(("M2", row_um))
        extra_ff += max(0, lane.rows - 1) * row_um * STACK_CAP_FF_PER_UM["M2"]
    if spec.inset_cpp is not None:
        # From the lane column's top rail to the channel and the mirrored pin.
        segments.append(("M3", (spec.control_terminal_y - lane.height) / 1000))
    rc = _stack_rc(
        segments,
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 90.0,
        extra_ff=extra_ff,
        ohm_per_um=FITTED_OHM_PER_UM if fitted else OHM_PER_UM,
    )
    delta = rom_m3.FITTED_R_DELTA if fitted else rom_m3.R_DELTA
    return _lane_m3_rc(rc, rom_m3.prechn_um(spec, lane), delta)


def _coarse_riser_via_ohms(spec: RomDecoderSpec) -> float:
    return 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3 + (_R_V4 if spec.banks == 2 else 0.0))


def _coarse_return_rc(
    spec: RomDecoderSpec,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(ohms, fF)`` of the two parts of ``CRB1`` / ``CRB2``.

    First the ring's ``CKB`` track, from its local inverter out along the
    right arm to the far tap: the arm's resistance and the whole row's wire,
    since the inverter drives both arms.  Then the return: up the tap column,
    back along Row 0's M4, down the riser and along the channel to the
    controller.
    """
    cr = spec.coarse_row
    arm_um = (cr.return_tap_xs["P1B"] - cr.return_xs["P1B"]) / 1000
    chan_um = abs(spec.coarse_clk_x("CRB1") - spec.control_pin_x("CRB1")) / 1000
    track_r, _ = clock_track_rc(arm_um, cr.clk_straps, STACK_CAP_FF_PER_UM)
    _, track_c = clock_track_rc(cr.width / 1000, cr.clk_straps, STACK_CAP_FF_PER_UM)
    ret = _stack_rc(
        (*spec.coarse_riser_segments, ("M4", arm_um + chan_um)),
        extra_ohms=_coarse_riser_via_ohms(spec) + 2 * _R_V3 + 40.0,
        extra_ff=0.15,
    )
    return (track_r, track_c), ret


def _coarse_return_steps(spec: RomDecoderSpec) -> int:
    """Ladder steps of ``CRB1`` / ``CRB2`` that stand for the ``CKB`` track,
    where the pruned stages' gates hang; the rest is the return."""
    (track_r, _), (ret_r, _) = _coarse_return_rc(spec)
    return min(LADDER, max(1, round(LADDER * track_r / (track_r + ret_r))))


def _bridge_rc(spec: RomDecoderSpec) -> dict[str, tuple[float, float, float, float]]:
    """For ``banks == 2``, return ``{net: (br_r, br_c, top_r, top_c)}`` for each
    split net (``WL<*>`` and ``spec.lane_bridge_nets``)."""
    if spec.banks != 2:
        return {}
    out: dict[str, tuple[float, float, float, float]] = {}
    top_um = spec.top_cells.height / 1000
    dec_span_um = (spec.top_array_y - spec.y0) / 1000
    # Wordlines launch from the central decoder band upward into the top bank.
    wl_top_r = top_um * _WL_OHM_PER_UM + 0.55 * dec_span_um * OHM_PER_UM["M3"] + 90.0
    wl_top_c = (top_um + 0.5 * dec_span_um) * STACK_CAP_FF_PER_UM["M3"]
    dr, dc = _wordline_delta(rom_m3.wordline_um(spec.top_cells))
    out["WL"] = (0.0, 0.0, wl_top_r + dr, wl_top_c + dc)

    if not spec.sense:
        return out
    lane = spec.sense_lane
    top_lane = spec.top_sense_lane
    m5_um = max(1.0, (spec.top_array_y - spec.cells.height - 0.65 * spec.effective_gap) / 1000)
    top_lane_um = top_lane.height / 1000
    bridge_tracks = getattr(spec, "bridge_m5_tracks", None) or {}
    bridge_xs = spec.bridge_m5_xs
    # Only the sense-lane controls split into bottom and top branches; the coarse
    # ring's CPHI1/CPHI2/PTR_RSTN bridges have one load and their own riser model.
    for net in spec.lane_bridge_nets:
        if net == "PRECHN":
            lane_x = lane.prechn_x
        elif net == "PRECH_SELN":
            lane_x = lane.prech_seln_x
        elif net == "SAMPLE":
            lane_x = lane.sample_x
        else:
            way = int(net.split("<")[1].rstrip(">"))
            lane_x = lane.ysel_x(way)
        ctrl_x = spec.control_pin_x(net) if spec.control else lane_x
        tracks = tuple(bridge_tracks.get(net, ()))
        if not tracks:
            tracks = (bridge_xs.get(net, lane_x),)
        n_tracks = len(tracks)
        horiz_layer = "M2" if net == "PRECHN" else "M4"
        # Channel launch + vertical M5 bridge(s) + top M4 hop + via staircases.
        # Each parallel M5 column carries its own bottom/top V4 pair and vertical
        # M5 strap; with 2+ tracks spanning ctrl_x..lane_x, the bottom bus, M5
        # straps, and top M4 bar form parallel branches between ctrl_x and lane_x.
        r_m5_rung = OHM_PER_UM["M5"] * m5_um + 2 * _R_V4
        if n_tracks == 1:
            br_x = tracks[0]
            dx_ctrl = abs(ctrl_x - br_x) / 1000
            dx_top = abs(br_x - lane_x) / 1000
            ring_r = (
                OHM_PER_UM[horiz_layer] * dx_ctrl
                + r_m5_rung
                + OHM_PER_UM["M4"] * dx_top
            )
            dx_ctrl_c = dx_ctrl
            dx_top_c = dx_top
        else:
            x_lo, x_hi = min(tracks), max(tracks)
            bot_trunk_um = max(0, x_lo - ctrl_x, ctrl_x - x_hi) / 1000
            top_trunk_um = max(0, x_lo - lane_x, lane_x - x_hi) / 1000
            c_in = min(max(ctrl_x, x_lo), x_hi)
            l_in = min(max(lane_x, x_lo), x_hi)
            r_rung_eff = r_m5_rung * (2.0 / n_tracks)
            r_lo = (
                OHM_PER_UM[horiz_layer] * (c_in - x_lo) / 1000
                + r_rung_eff
                + OHM_PER_UM["M4"] * (l_in - x_lo) / 1000
            )
            r_hi = (
                OHM_PER_UM[horiz_layer] * (x_hi - c_in) / 1000
                + r_rung_eff
                + OHM_PER_UM["M4"] * (x_hi - l_in) / 1000
            )
            ring_r = (
                OHM_PER_UM[horiz_layer] * bot_trunk_um
                + OHM_PER_UM["M4"] * top_trunk_um
                + (r_lo * r_hi) / (r_lo + r_hi)
            )
            dx_ctrl_c = (max(x_hi, ctrl_x) - min(x_lo, ctrl_x)) / 1000
            dx_top_c = (max(x_hi, lane_x) - min(x_lo, lane_x)) / 1000
        base_r, base_c = _stack_rc(
            (
                ("M4", 0.4),
                ("M3_dense", 1.2),
            ),
            extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 180.0,
            extra_ff=0.25,
        )
        br_r = base_r + ring_r
        br_c = (
            base_c
            + STACK_CAP_FF_PER_UM[horiz_layer] * dx_ctrl_c
            + n_tracks * STACK_CAP_FF_PER_UM["M5"] * m5_um
            + STACK_CAP_FF_PER_UM["M4"] * dx_top_c
        )
        t_extra_ff = 1.10 if net.startswith("YSEL<") else 0.60
        t_r, t_c = _stack_rc((("M3_dense", top_lane_um),), extra_ff=t_extra_ff)
        if net == "SAMPLE" and getattr(spec, "sample_m3", 18) != 18:
            t_r, t_c = _lane_m3_rc((t_r, t_c), rom_m3.sample_um(spec, top_lane))
        if net == "PRECHN" and spec.evaluation_keeper:
            t_r, t_c = _lane_m3_rc((t_r, t_c), rom_m3.prechn_um(spec, top_lane))
        out[net] = (br_r, br_c, max(t_r, 50.0), max(t_c, 0.15))
    return out


#: Guard the unbuffered mux-1 PRECHN trunk. At FF the near replica can
#: finish before the far precharge devices release. With 133 ohm/um M3,
#: 1024x280 (two fins, strap 16, 182.8 ps) reads but 1024x400 (one fin,
#: strap 64, 205.9 ps) loses the far programmed bit even at a 2.5 ns clock.
#: Wire RC alone misses the gate load. Keep the guard below that failure,
#: on the wires those runs had (`FITTED_CORNER`), and check it again at the
#: maximum wire corner. Muxed rows buffer PRECHN.
MUX1_PRECHN_RC_LIMIT_PS = 190.0


def mux1_precharge_rc(spec: RomDecoderSpec) -> float | None:
    """The estimated RC in ps of the ``PRECHN`` a mux-1 controller drives to
    every precharge pFET, or ``None`` where rows buffer it (``mux > 1``) or no
    controller drives it."""
    if spec.mux != 1 or not spec.control:
        return None
    ohms, ff = _prechn_trunk_rc(spec, fitted=True)
    return ohms * ff / 1000


def check_mux1_precharge(spec: RomDecoderSpec) -> None:
    """Refuse a mux-1 macro whose unbuffered ``PRECHN`` is too slow to read
    (`MUX1_PRECHN_RC_LIMIT_PS`)."""
    rc = mux1_precharge_rc(spec)
    if rc is not None and rc > MUX1_PRECHN_RC_LIMIT_PS:
        raise ValueError(
            f"a {spec.array.words}x{spec.array.bits} mux-1 macro at {spec.banks} "
            f"bank(s) drives its precharge pFETs through an unbuffered PRECHN of "
            f"about {rc:.0f} ps RC, over the {MUX1_PRECHN_RC_LIMIT_PS:g} ps that "
            "reads: the replica ends the read before the far bitlines stop "
            "precharging; use banks=2 or mux > 1"
        )


def wire_estimates(spec: RomDecoderSpec) -> dict[str, tuple[float, float]]:
    """Ohms and fF of each long net's patterns, by a regular expression on its name.

    Calibrated to Phase 1A KPEX 2.5-D resistance + FasterCap 3-D BEM per-layer
    capacitance (``M2=0.1163``, ``M3=0.1048``, ``M3_dense=0.1180``,
    ``M4=0.1592``, ``M5=0.1350``, ``M6=0.1492 fF/um``), explicitly accounting
    for lift/staircase vias, horizontal ``PRECHN``/``SAMPLE``/``YSEL``/``READY``
    channel routing, ``PA``/``PB`` dual-half capacitance and drop staircases,
    wordline gap + strap resistance, and ``mux > 1`` ``S_SAL``/``S_SAR`` RC.
    """
    half_um = spec.half.width / 1000
    lane_um = (spec.right_x - spec.half.width) / 1000
    array_um = spec.cells.height / 1000
    gap_um = max(spec.effective_gap, 0) / 1000
    macro_um = (
        (spec.top_array_y + spec.top_cells.height) / 1000
        if spec.banks == 2
        else array_um + spec.height / 1000
    )

    def _bank_bitlines(
        bank_lane: object, suffix: str
    ) -> dict[str, tuple[float, float]]:
        # Group bitlines by (side, layer, 0.2 um lane-run bucket) using the
        # exact drawn M4/M6 horizontal run, M2 lift stub, and M3 lift height so
        # asymmetric left-vs-right runs (e.g. slot-0 replica BLR crossing the
        # full lane while BLL stays short) match KPEX within a few percent.
        buckets: dict[
            tuple[str, str, bool, int], list[tuple[int, float, float]]
        ] = {}
        for p in bank_lane.plan:
            y_lift_um = abs(bank_lane.bitline_y(p.bit) - p.track) / 1000
            is_rep = (
                spec.mux > 1
                and bank_lane.replica
                and p.bit == bank_lane.replica_bit
            )
            for side, stag in ((0, "L"), (1, "R")):
                x_leaf = bank_lane.leaf_bl_x(p.slot, side, p.way)
                x_lift = bank_lane.placement_lift_x(side, p)
                x_end = (
                    bank_lane.m6_ends(side)
                    if p.layer == "M6"
                    else bank_lane.m4_ends(side)
                )
                r_run_um = abs(x_leaf - x_lift) / 1000
                c_run_um = max(abs(x_leaf - x_end), abs(x_leaf - x_lift)) / 1000
                m2_stub_um = (
                    (x_lift - bank_lane.half.width)
                    if side == 0
                    else (bank_lane.x_right - x_lift)
                ) / 1000
                m3_um = y_lift_um + 0.35
                via_r = _R_V0 + _R_V1 + _R_V2 + _R_V3 + _R_V3 + _R_V2 + _R_V1 + _R_V0
                ohms = (
                    OHM_PER_UM["M2"] * (half_um + m2_stub_um)
                    + OHM_PER_UM["M3"] * m3_um
                    + OHM_PER_UM[p.layer] * r_run_um
                    + via_r
                )
                ff = (
                    STACK_CAP_FF_PER_UM["M2"] * (half_um + m2_stub_um)
                    + STACK_CAP_FF_PER_UM["M3"] * m3_um
                    + STACK_CAP_FF_PER_UM[p.layer] * c_run_um
                )
                if is_rep:
                    # On mux > 1 the replica leaf straps all M way columns in
                    # parallel across the row height, adding (M-1) M3 columns.
                    rep_m3_um = (spec.mux - 1) * (bank_lane.row_height / 1000)
                    ff += rep_m3_um * STACK_CAP_FF_PER_UM["M3"] + (spec.mux - 1) * 0.04
                    ohms += 60.0
                if p.layer == "M6":
                    # Two M4-V4-M5-V5 staircases (at lift and at sense leaf).
                    ohms += (
                        OHM_PER_UM["M4"] * 0.70
                        + OHM_PER_UM["M5"] * 0.70
                        + 2 * (_R_V4 + _R_V5)
                    )
                    ff += (
                        STACK_CAP_FF_PER_UM["M4"] * 0.70
                        + STACK_CAP_FF_PER_UM["M5"] * 0.70
                    )
                key = (stag, p.layer, is_rep, round(r_run_um * 5))
                buckets.setdefault(key, []).append((p.bit, ohms, ff))
        out_bl: dict[str, tuple[float, float]] = {}
        for (stag, _, _, _), items in buckets.items():
            bits = [str(b) for b, _, _ in items]
            avg_r = sum(r for _, r, _ in items) / len(items)
            avg_c = sum(c for _, _, c in items) / len(items)
            out_bl[rf"BL{stag}{suffix}<({'|'.join(bits)})>"] = (avg_r, avg_c)
        return out_bl

    bitlines: dict[str, tuple[float, float]] = _bank_bitlines(spec.sense_lane, "")
    if spec.banks == 2:
        bitlines.update(_bank_bitlines(spec.top_sense_lane, "T"))

    rails: dict[str, Counter] = {}
    for key, (_, x0, x1) in spec.segments.items():
        _, line = key
        if line == "EVAL" or line.startswith(
            ("PA<", "PB<", "AL<", "ALN<", "D", "FE<", "COARSE<", "FINE<")
        ):
            rails.setdefault(line, Counter())[spec.segment_layers[key]] += x1 - x0
    decoder: dict[str, tuple[float, float]] = {}
    for line, lengths in rails.items():
        is_pa = line.startswith(("PA<", "FE<"))
        is_pb = line.startswith("PB<")
        is_papb = is_pa or is_pb
        is_eval = line == "EVAL"
        is_al = line.startswith(("AL<", "ALN<", "FINE<"))
        is_coarse = line.startswith("COARSE<")
        total_len = lengths.total()
        total_um = total_len / 1000
        # Use exact drawn wire length for capacitance, and tree-effective span for R.
        c_span = total_um
        if is_papb:
            r_span = min(total_um, lane_um / 2 + half_um) + 0.12 * max(
                0.0, total_um - (lane_um + 2 * half_um)
            )
        elif is_eval:
            r_span = max(total_um, lane_um * 0.45)
        else:
            r_span = min(total_um, lane_um)
        ohms = 0.0
        ff = 0.0
        has_m6 = "M6" in lengths
        for layer, length in lengths.items():
            frac = length / total_len
            ohms += OHM_PER_UM[layer] * r_span * frac
            ff += STACK_CAP_FF_PER_UM[layer] * c_span * frac
        if is_papb:
            # Predecoder + wordline NAND2 M3 drop columns and via staircases.
            ohms += OHM_PER_UM["M3"] * 1.3 + 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 120.0
            ff += 0.90 if is_pb else 0.40
            if has_m6:
                ohms += 2 * (_R_V4 + _R_V5) + OHM_PER_UM["M5"] * 0.8 + OHM_PER_UM["M4"] * 0.6
                ff += 0.90
        elif is_coarse:
            m3_drop_um = (spec.coarse_drop_y - spec.y0) / 1000
            ohms += OHM_PER_UM["M3"] * m3_drop_um + 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 80.0
            ff += STACK_CAP_FF_PER_UM["M3"] * m3_drop_um + 0.20
            if spec.banks == 2:
                m5_drop_um = (spec.top_coarse_jog_y - spec.coarse_drop_y) / 1000
                ohms += OHM_PER_UM["M5"] * m5_drop_um + 2 * _R_V4
                ff += STACK_CAP_FF_PER_UM["M5"] * m5_drop_um
        elif is_eval:
            ohms += OHM_PER_UM["M3"] * 1.2 + 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 180.0
            ff += 0.85
        elif is_al:
            ohms += OHM_PER_UM["M3"] * 1.1 + (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 120.0
            ff += 0.35
        else:
            ohms += OHM_PER_UM["M3"] * 0.7 + (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 80.0
            ff += 0.22
        decoder[re.escape(line)] = (ohms, ff)

    if spec.sequential:
        # Coarse shift register clock/reset rails climb from the center-lane
        # controller up to coarse_row and span the coarse array width on M2,
        # with an M4 strap over each clock track.
        cr = spec.coarse_row
        c_span_um = cr.width / 1000
        c_extra_r = _coarse_riser_via_ohms(spec)
        rst_rc = _stack_rc(
            (*spec.coarse_riser_segments, ("M2", 0.5 * c_span_um)),
            extra_ohms=c_extra_r + 60.0,
            extra_ff=0.5 * c_span_um * STACK_CAP_FF_PER_UM["M2"] + 0.25,
        )
        track_r, track_c = clock_track_rc(0.5 * c_span_um, cr.clk_straps, STACK_CAP_FF_PER_UM)
        c_clk_rc = _stack_rc(
            spec.coarse_riser_segments,
            extra_ohms=c_extra_r + 60.0 + track_r,
            extra_ff=2 * track_c + 0.25,
        )
        decoder[re.escape("PTR_RSTN")] = rst_rc
        for cnet in ("CPHI1", "CPHI2"):
            decoder[re.escape(cnet)] = c_clk_rc
        # Each also crosses the M4 channel from the controller to its riser.
        for net in ("CPHI1", "CPHI2", "PTR_RSTN"):
            um = abs(spec.control_pin_x(net) - spec.coarse_clk_x(net)) / 1000
            r, c = decoder[net]
            decoder[net] = _stack_rc((("M4", um),), extra_ohms=r, extra_ff=c)
        (t_r, t_c), (r_r, r_c) = _coarse_return_rc(spec)
        for cnet in COARSE_RETURNS:
            decoder[re.escape(cnet)] = (t_r + r_r, t_c + r_c)

    # Mux-select address latch outputs route from the address latches across
    # the channel to the controller's YSEL decoder.
    if not spec.sequential:
        for i in range(spec.mux_bits):
            key_al = re.escape(f"AL<{spec.mux_bit_offset + i}>")
            if key_al not in decoder:
                decoder[key_al] = _stack_rc(
                    (
                        ("M4", 0.32 * lane_um),
                        ("M3", 0.22 * lane_um),
                        ("M2", 0.25 * lane_um),
                    ),
                    extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3),
                    extra_ff=0.18,
                )

    # Wordline bottom branch: array M3||poly + decoder-gap M3 drop + via stack.
    wl_r = array_um * _WL_OHM_PER_UM + 0.40 * gap_um * OHM_PER_UM["M3"] + 150.0
    wl_c = (array_um + gap_um) * STACK_CAP_FF_PER_UM["M3"] + 0.18

    dr, dc = _wordline_delta(rom_m3.wordline_um(spec.cells))
    wl_r += dr
    wl_c += dc

    # Sense-lane control nets (PRECHN/PRECH_SELN, SAMPLE, YSEL<*>) including
    # horizontal channel distribution from controller to the lane M3 columns.
    lane = spec.sense_lane
    ctrl_nets: dict[str, tuple[float, float]] = {}
    if spec.selective_precharge:
        # PRECHN is strictly local AL_HOLD between controller row 0 and rom_latch.
        dx_al = (
            abs(
                spec.control_pin_x("PRECHN")
                - (spec.latch_x + spec.latch_row.prechn_x)
            )
            / 1000
            if spec.control and spec.latch
            else (spec.latch_row.width / 1000 if spec.latch else 0.2)
        )
        ctrl_nets["PRECHN"] = _stack_rc(
            (("M2", max(0.2, dx_al)),),
            extra_ohms=2 * (_R_V0 + _R_V1),
            extra_ff=0.08,
        )
        dx_psel = (
            abs(spec.control_pin_x("PRECH_SELN") - lane.prech_seln_x) / 1000
            if spec.control
            else 0.0
        )
        ctrl_nets["PRECH_SELN"] = _stack_rc(
            (("M4", dx_psel), ("M3_dense", array_um), ("M2", 1.2)),
            extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 120.0,
            extra_ff=0.35,
        )
    else:
        ctrl_nets["PRECHN"] = _prechn_trunk_rc(spec)
    if spec.sample:
        dx_smp = (
            abs(spec.control_pin_x("SAMPLE") - lane.sample_x) / 1000
            if spec.control
            else 0.0
        )
        ctrl_nets["SAMPLE"] = _stack_rc(
            (("M4", dx_smp), ("M3_dense", array_um), ("M2", 1.2)),
            extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 120.0,
            extra_ff=0.30,
        )
        ctrl_nets["SAMPLE"] = _lane_m3_rc(
            ctrl_nets["SAMPLE"], rom_m3.sample_um(spec, lane)
        )
    if spec.mux > 1:
        for way in range(spec.mux):
            ys = f"YSEL<{way}>"
            dx_y = (
                abs(spec.control_pin_x(ys) - lane.ysel_x(way)) / 1000
                if spec.control
                else 0.0
            )
            ctrl_nets[re.escape(ys)] = _stack_rc(
                (("M4", dx_y), ("M3_dense", array_um), ("M2", 1.2)),
                extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3) + 180.0,
                extra_ff=0.35,
            )

    # Row-local clock/control nets across the sense row.
    row_w_um = lane.row_spec(lane.leaves).width / 1000
    lead_um = lane.row_spec(1).lead * GATE_PITCH / 1000
    row_span_um = max(lane_um / 2, row_w_um - 0.5 * lead_um)
    row_long_rc = _stack_rc(
        (("M2", row_span_um), ("M3", 0.5)),
        extra_ohms=_R_V0 + _R_V1 + _R_V2 + 80.0,
        extra_ff=0.10,
    )
    row_short_rc = _stack_rc(
        (("M2", 0.20), ("M3", 0.60)),
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2),
    )

    if spec.inset_cpp is not None:
        # The lane column ends at its top rail. The remaining M3 runs from
        # that rail to the channel and from the channel to the mirrored pin.
        um = (spec.control_terminal_y - lane.height) / 1000
        # `_prechn_trunk_rc` has PRECHN's.
        controls = [net for net in (spec.lane_prech_net, "SAMPLE") if net != "PRECHN"]
        if spec.mux > 1:
            controls.extend(f"YSEL<{way}>" for way in range(spec.mux))
        for net in controls:
            key = re.escape(net)
            r, c = ctrl_nets[key]
            ctrl_nets[key] = _stack_rc((("M3", um),), extra_ohms=r, extra_ff=c)

    # Feedback SAMPLEB row carries the additional vertical+horizontal riser back
    # to the controller's SAMPLE_FB input.
    fb_nets: dict[str, tuple[float, float]] = {}
    if spec.sample_feedback:
        m3_fb = max(1.0, (spec.latch_y - lane.feedback_y) / 1000)
        m4_fb = (
            abs(spec.control_pin_x("SAMPLE_ACKB") - lane.sample_x) / 1000
            if spec.control
            else 0.5 * lane_um
        )
        if spec.inset_cpp is not None:
            route = spec.sample_return_segments
            m3_fb = sum(length for layer, length in route if layer == "M3")
            m4_fb = sum(length for layer, length in route if layer == "M4")
        m3_fb += rom_m3.ack_um(spec) * (rom_m3.ACK_CAP_RATIO - 1)
        fb_c = (
            row_long_rc[1]
            + m3_fb * STACK_CAP_FF_PER_UM["M3"]
            + m4_fb * STACK_CAP_FF_PER_UM["M4"]
            + 0.35
        )
        fb_nets[re.escape(lane.feedback_net)] = (row_long_rc[0] + 100.0, fb_c)

    # READY: replica D -> M4 pad -> M5 riser -> M4 channel hop -> controller.
    dx_rdy = (
        abs(spec.control_pin_x("READY") - lane.ready_x) / 1000
        if (spec.control and lane.replica)
        else 0.0
    )
    rdy_top_y = (
        spec.channel_track_y["READY"]
        if (spec.control and (spec.latch or spec.sequential) and "READY" in spec.channel_track_y)
        else spec.latch_y
    )
    m5_rdy = (
        max(0.9, (rdy_top_y - lane.ready_track) / 1000)
        if (spec.control and lane.replica)
        else array_um
    )
    ready_m3 = 1.1
    if spec.inset_cpp is not None:
        ready_m3 += (spec.control_terminal_y - rdy_top_y) / 1000
    ready_rc = _stack_rc(
        (("M4", dx_rdy + 0.3), ("M5", m5_rdy), ("M3", ready_m3), ("M2", 1.0)),
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3 + _R_V4),
        extra_ff=0.40,
    )

    # Mux common sense nodes (S_SAL*/S_SAR*, ST_SAL*/ST_SAR*) when mux > 1.
    mux_sa: dict[str, tuple[float, float]] = {}
    if spec.mux > 1:
        rs1 = lane.row_spec(1)
        sa_span_um = max(0.0, (2 * spec.mux - 2) * GATE_PITCH / 1000)
        sa_m3_um = (rs1.levels["BLR"] - rs1.levels["n"]) / 1000
        sa_r = 0.5 * OHM_PER_UM["M2"] * sa_span_um + OHM_PER_UM["M3"] * sa_m3_um + 160.0
        sa_c = (
            2.0 * STACK_CAP_FF_PER_UM["M2"] * sa_span_um
            + (spec.mux // 2 + 1) * STACK_CAP_FF_PER_UM["M3"] * sa_m3_um
            + 0.03
        )
        mux_sa[r"ST?_(?:SAL|SAR)\d+"] = (sa_r, sa_c)

    q_pins: dict[str, tuple[float, float]] = {}
    if spec.banks == 2:
        bot_q = "|".join(str(b) for b in range(spec.bot_bits))
        top_q = "|".join(str(b) for b in range(spec.bot_bits, spec.array.bits))
        q_pins[rf"Q\[({bot_q})\]"] = _stack_rc(
            (("M5", max(0.5, 0.5 * array_um)),),
            extra_ohms=2 * (_R_V3 + _R_V4) + 120.0,
        )
        q_pins[rf"Q\[({top_q})\]"] = _stack_rc(
            (("M5", 0.85 * macro_um),),
            extra_ohms=2 * (_R_V3 + _R_V4) + 120.0,
        )
    else:
        q_pins[r"Q\[\d+\]"] = _stack_rc(
            (("M5", array_um),),
            extra_ohms=2 * (_R_V3 + _R_V4) + 80.0,
        )

    row_long_pat = (
        r"S_SAMPLE[BL]_R\d+|S_PRECHNL_R\d+|S_YSELL\d+_R\d+"
        r"|ST_SAMPLE[BL]_R\d+|ST_PRECHNL_R\d+|ST_YSELL\d+_R\d+"
    )
    row_short_pat = (
        r"S_PRECHNB_R\d+|S_YSELB\d+_R\d+|ST_PRECHNB_R\d+|ST_YSELB\d+_R\d+"
    )
    if spec.selective_precharge:
        row_long_pat += r"|ST?_PRECHNSA_R\d+|ST?_PRECHNL\d+_R\d+"
        row_short_pat += r"|ST?_PRECH_SELL_R\d+"

    ce_nets: dict[str, tuple[float, float]] = {}
    if spec.chip_enable:
        cs = spec.control_row
        control_inputs = ("CE", "REWIND") if spec.sequential else ("CE",)
        for net in control_inputs:
            m2_nm = sum(row[net][1] - row[net][0] for row in cs.row_spans if net in row)
            segments = [("M3", cs.height / 1000), ("M2", max(0.15, m2_nm / 1000))]
            via_r = _R_V2 + _R_V1 + _R_V0
            if spec.edge_pins:
                y = spec.latch_y + cs.height if spec.inset_cpp is None else spec.control_terminal_y
                segments = [("M5", y / 1000), ("M4", 0.25), *segments]
                via_r = _R_V4 + _R_V3 + _R_V2 + _R_V1 + _R_V0
            ce_nets[net] = _stack_rc(segments, extra_ohms=via_r)

    return {
        **bitlines,
        **decoder,
        r"WL<\d+>": (wl_r, wl_c),
        **ctrl_nets,
        **fb_nets,
        row_long_pat: row_long_rc,
        row_short_pat: row_short_rc,
        **mux_sa,
        r"READY": ready_rc,
        r"CLK|A\[\d+\]": _stack_rc((("M5", array_um + spec.height / 1000),)),
        **ce_nets,
        **q_pins,
    }


def _along(spec: RomDecoderSpec, d: Transistor, net: str) -> float:
    """How far along `net`'s wire `d` stands, from the driver: 0 to 1."""
    half = spec.half.words
    if net.startswith(("BLL", "BLR")):
        if d.drain != net and d.source != net or not d.name.startswith("MA"):
            return 0.0
        match = re.match(r"^MAT?([LR])_W(\d+)_", d.name)
        if match is None:
            return 0.5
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
    if net.startswith(("PA<", "PB<", "FE<")):
        word = int(_DECODER.match(d.name)[1]) if _DECODER.match(d.name) else None
        if word is None:
            return 0.0
        side = word - half if word >= half else half - 1 - word
        return (side + 1) / half
    if net.startswith("COARSE<"):
        return 1.0 if _DECODER.match(d.name) else 0.0
    if net in ("CPHI1", "CPHI2", "PTR_RSTN"):
        if d.name.startswith("MC_"):
            return 0.0
        if d.name.startswith("MSC_"):
            return 1.0
        return 0.25
    if net in COARSE_RETURNS:
        # Driven and loaded at the ring's far end; read at the controller.
        return 1.0 if d.name.startswith("MC_") else 0.0
    if net in (spec.lane_prech_net, "SAMPLE") or net.startswith("YSEL<"):
        return _lane_row(spec, d)
    if net == "PRECHN" and spec.selective_precharge:
        return 1.0 if d.name.startswith("MLA_") else 0.0
    if net.startswith(("S_SAL", "S_SAR", "ST_SAL", "ST_SAR")):
        # Pass-NMOS drives from the mux block end (0.0); NAND2/precharge/keeper sit at the leaf (1.0).
        if "_MNM" in d.name:
            return 0.0
        return 1.0
    if net.startswith(
        (
            "S_SAMPLEB",
            "S_SAMPLEL",
            "S_PRECHNB",
            "S_PRECHNL",
            "S_PRECHNSA",
            "S_YSELB",
            "S_YSELL",
            "ST_SAMPLEB",
            "ST_SAMPLEL",
            "ST_PRECHNB",
            "ST_PRECHNL",
            "ST_PRECHNSA",
            "ST_YSELB",
            "ST_YSELL",
        )
    ):
        return 1.0 if _LEAF.match(d.name) else 0.0
    if net in ("CLK", "CE", "REWIND") or net.startswith("A["):
        return 1.0
    if net == "READY":
        # Replica sense leaf drives READY at step 0; controller receives at step 4.
        return 1.0 if d.name.startswith("MC_") else 0.0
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
            if net.startswith(("WL<", "YSEL<"))
            or net in (spec.lane_prech_net, "SAMPLE")
        }
        if spec.banks == 2
        else set()
    )
    bridges = _bridge_rc(spec)
    top_start: dict[str, str] = {}
    for i, (net, (ohms, ff)) in enumerate(wired.items()):
        for step in range(LADDER):
            near, far = _node(net, step), _node(net, step + 1)
            lines.append((f"RW{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
            lines.append((f"CW{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
        if net in split_nets:
            br_key = "WL" if net.startswith("WL<") else net
            br_r, br_c, t_ohms, t_ff = bridges.get(br_key, (0.0, 0.0, ohms, ff))
            if br_r > 0.0 or br_c > 0.0:
                start_node = f"{net}@BR"
                lines.append((f"RBR{i}", net, start_node, f"{max(br_r, 1e-3):.3f}"))
                if br_c > 0.0:
                    lines.append((f"CBR{i}_a", net, "VSS", f"{br_c / 2:.4f}f"))
                    lines.append((f"CBR{i}_b", start_node, "VSS", f"{br_c / 2:.4f}f"))
            else:
                start_node = net
            top_start[net] = start_node
            # Parallel top-bank M3 branch driven from the bridge or central driver node.
            for step in range(LADDER):
                near = start_node if step == 0 else f"{net}@T{step}"
                far = f"{net}@T{step + 1}"
                lines.append((f"RWT{i}_{step}", near, far, f"{t_ohms / LADDER:.3f}"))
                lines.append((f"CWT{i}_{step}", far, "VSS", f"{t_ff / LADDER:.4f}f"))

    if spec.sample_feedback:
        lane = spec.sense_lane
        ohms, ff = _stack_rc(spec.sample_return_segments)
        wide = rom_m3.ack_um(spec)
        ohms += wide * rom_m3.R_DELTA
        ff += wide * STACK_CAP_FF_PER_UM["M3"] * (rom_m3.ACK_CAP_RATIO - 1)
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
            if is_top_dev and net in split_nets:
                return top_start[net] if step == 0 else f"{net}@T{step}"
            return _node(net, step)

        return replace(d, drain=at(d.drain), gate=at(d.gate), source=at(d.source))

    loads = []
    track_steps = _coarse_return_steps(spec) if spec.sequential else 0
    for load in path.loads:
        if load.net not in wired:
            loads.append(load)
            continue
        if load.net in COARSE_RETURNS:
            # A pruned coarse stage loads its P1B / P2B along the CKB track,
            # before the return.
            share, rest = divmod(load.fins, track_steps)
            for step in range(track_steps):
                if fins := share + (step < rest):
                    loads.append(replace(load, net=_node(load.net, step + 1), fins=fins))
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
    ce_reads: tuple[int, ...] | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None
    rewind_reads: tuple[int, ...] | None = None
    rewind_setup: float | None = None
    rewind_hold: float | None = None

    def __post_init__(self) -> None:
        if self.ce_reads is not None:
            normalized = tuple(int(bool(x)) for x in self.ce_reads)
            object.__setattr__(self, "ce_reads", normalized)
            if len(normalized) != len(self.reads):
                raise ValueError(
                    f"ce_reads length ({len(normalized)}) must match reads length ({len(self.reads)})"
                )
        if self.rewind_reads is not None:
            normalized = tuple(int(bool(x)) for x in self.rewind_reads)
            object.__setattr__(self, "rewind_reads", normalized)
            if len(normalized) != len(self.reads):
                raise ValueError(
                    f"rewind_reads length ({len(normalized)}) must match reads length ({len(self.reads)})"
                )

    @property
    def first_fall(self) -> float:
        """Reset, released while CLK is high, leaves one high phase to recover."""
        eff_setup = max(
            self.setup,
            0.0 if self.ce_setup is None else self.ce_setup,
            0.0 if self.rewind_setup is None else self.rewind_setup,
            0.0,
        )
        return 2 * self.high + 2 * eff_setup + 100.0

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


def _chip_enable(s: Stimulus, *, edge: bool | None = None) -> list[tuple[float, int]]:
    if s.ce_reads is None and s.ce_setup is None and s.ce_hold is None:
        return [(0.0, 1)]
    use_edge = s.edge if edge is None else edge
    c_setup = s.setup if s.ce_setup is None else s.ce_setup
    value = lambda read: 1 if s.ce_reads is None else s.ce_reads[read]
    init = (1 - value(0)) if (s.ce_reads is None and s.ce_setup is not None) else value(0)
    points = [(0.0, init)]
    for read in range(len(s.reads)):
        centre = (s.rise(read) if use_edge else s.fall(read)) + s.slew / 2
        points.append((centre - c_setup - s.slew / 2, value(read)))
        if s.ce_hold is not None:
            points.append((centre + s.ce_hold - s.slew / 2, 1 - value(read)))
    return points


_ce = _chip_enable


def _rewind(s: Stimulus, *, edge: bool | None = None) -> list[tuple[float, int]]:
    if s.rewind_reads is None and s.rewind_setup is None and s.rewind_hold is None:
        return [(0.0, 0)]
    use_edge = s.edge if edge is None else edge
    r_setup = s.setup if s.rewind_setup is None else s.rewind_setup
    def value(read: int) -> int:
        return 0 if s.rewind_reads is None else s.rewind_reads[read]
    init = (1 - value(0)) if (s.rewind_reads is None and s.rewind_setup is not None) else value(0)
    points = [(0.0, init)]
    for read in range(len(s.reads)):
        centre = (s.rise(read) if use_edge else s.fall(read)) + s.slew / 2
        points.append((centre - r_setup - s.slew / 2, value(read)))
        if s.rewind_hold is not None:
            points.append((centre + s.rewind_hold - s.slew / 2, 1 - value(read)))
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
    rshunt: str = "1e10",
    reset_start: bool = False,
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
    options = f".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt={rshunt}"
    if spec.sequential:
        # Static TG shift rings need a tiny cshunt (0.1 fF) for -40C FF convergence.
        options += " cshunt=1e-16 itl4=100"
    elif spec.sample_feedback or spec.selective_precharge:
        # Resolve the remote clock's slow transitions at every Newton iteration.
        options += " itl4=100 bypass=0"
    if reset_start:
        options += " chgtol=1e-17"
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
        *(
            f".nodeset v({node})={vdd if net == 'C_PDONEN' else 0:g}"
            for net, node in names.items()
            if spec.selective_precharge
            and q_nodeset is not None
            and "@" not in net
            and (
                net.startswith(("S_SAL", "S_SAR", "ST_SAL", "ST_SAR"))
                or net in ("C_PDONE", "C_PDONEN")
            )
        ),
        f"VCLK {names['CLK']} 0 {_pwl(_clock(stimulus), vdd, stimulus.slew)}",
        f"VRESETN {names['RESETN']} 0 "
        + _pwl([(0.0, 0), (stimulus.high, 1)], vdd, stimulus.slew),
    ]
    if reset_start:
        # The bistable sample and shift latches may lack a convergent DC
        # operating point. Start in reset and let the real controller drive
        # the pointer, replica, sense clocks and Q for the entire transient.
        lines.append(f".ic v({names['C_ARMED']})={vdd:g} v({names['C_ARMB']})=0")
    if spec.chip_enable and "CE" in names:
        ce_points = _chip_enable(stimulus, edge=spec.flow_through)
        lines.append(
            f"VCE {names['CE']} 0 {_pwl(ce_points, vdd, stimulus.slew)}"
        )
    if spec.sequential and "REWIND" in names:
        rw_points = _rewind(stimulus, edge=spec.flow_through)
        lines.append(
            f"VREWIND {names['REWIND']} 0 {_pwl(rw_points, vdd, stimulus.slew)}"
        )
    if spec.sequential:
        wrap_stage = spec.coarse_stages - 1
        wrap_net = f"COARSE<{wrap_stage}>"
        if wrap_net in names and not any(
            d.name.startswith("MSC_") and d.name.endswith(f"_{wrap_stage}")
            for d in devices
        ):
            lines.append(f"VCOARSE_WRAP {names[wrap_net]} 0 0")
    else:
        for bit in range(spec.address_bits):
            points = _address(stimulus, bit)
            lines.append(
                f"VA{bit} {names[f'A[{bit}]']} 0 {_pwl(points, vdd, stimulus.slew)}"
            )
    for b in range(spec.array.bits):
        if f"Q[{b}]" in names and stimulus.load_ff > 0:
            lines.append(f"CQ{b} {pins[f'Q[{b}]']} 0 {stimulus.load_ff:g}f")
    lines += [f"{name} {names[a]} {names[b]} {value}" for name, a, b, value in rc]
    offsets = dict(path.gate_offsets_mv)
    if len(offsets) != len(path.gate_offsets_mv) or (offsets and not wires):
        raise ValueError("gate offsets require distinct devices and routed wire loads")
    for d in devices:
        gate = names[d.gate]
        if d.name in offsets:
            # Series offset after the RC ladder, like the isolated mismatch
            # bench. Preserve the gate load and both the live sample clocks.
            delta = offsets.pop(d.name)
            if not np.isfinite(delta) or delta < 0:
                raise ValueError("weak-drive offsets must be finite and nonnegative")
            if delta:
                lines.append(f"Vweak_{d.name} {gate} weak_{d.name} {delta * 1e-3:.12g}")
                gate = f"weak_{d.name}"
        lines.append(
            f"N{d.name} {names[d.drain]} {gate} {names[d.source]} "
            f"{names[d.bulk]} {d.model} L={d.length}n NFIN={d.fins} NF=1"
        )
    if offsets:
        raise ValueError(f"missing active devices for gate offsets: {sorted(offsets)}")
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
    def _is_current(w: str) -> bool:
        wl = w.lower()
        return wl.startswith("i(") and wl.endswith(")")

    nodes = [w if _is_current(w) else pins.get(w, names[w]) for w in watch]
    vectors = [node if _is_current(node) else f"v({node})" for node in nodes]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=9",
        "save " + " ".join(vectors),
        f"tran {stimulus.max_step:g}p {stimulus.stop:.3f}p 0 {stimulus.max_step:g}p"
        + (" uic" if reset_start else ""),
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
    has_q = any(
        net.startswith("Q[")
        for d in path.devices
        for net in (d.drain, d.gate, d.source)
    )
    fast_solver = spec.sample_feedback or spec.selective_precharge or spec.sequential
    guesses = (
        (0.0, 1.0)
        if (spec.selective_precharge or spec.sequential)
        else (
            ((0.0, 1.0) if spec.sample_feedback else (None, *Q_NODESETS))
            if has_q
            else (None,)
        )
    )
    # Sequential TG shift rings converge cleanly across FF -40C with Sparse 1.3.
    klu_ok = (not spec.sequential) and fast_solver and _supports_klu(simulator)
    attempts = [
        *((q_nodeset, "1e10", klu_ok, False) for q_nodeset in guesses),
        (guesses[0], "1e9", klu_ok, False),
    ]
    data: np.ndarray | None = None
    if spec.sequential and (path.gate_offsets_mv or spec.far_replica):
        # Start the bistables from a full reset. On the long delay chains
        # a DC solve may instead converge to a metastable state or fail.
        attempts.insert(0, (None, "1e9", False, True))
    for q_nodeset, rshunt, klu, reset_start in attempts:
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
            rshunt=rshunt,
            reset_start=reset_start,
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
        combined_log = done.stdout + done.stderr
        (out / "read.log").write_text(combined_log)
        if OPERATING_POINT_FAILED.search(combined_log):
            continue
        if not fast_solver:
            break
        if not done.returncode and waveform.is_file():
            cand = np.loadtxt(waveform, skiprows=1)
            if cand.ndim == 2 and cand[-1, 0] * 1e12 >= stimulus.stop - STOP_TOLERANCE_PS:
                data = cand
                break
    if done.returncode or not waveform.is_file():
        raise RuntimeError(
            f"ngspice failed (exit {done.returncode}); see {out}/read.log"
        )
    if data is None:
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

# Allow for a different discharge on the first word after REWIND. Fitting
# right at the nominal recovery crossing can leave less than a timestep of
# slack. Use the same 30 ps allowance as the data-to-replica race check.
READY_REARM_RESERVE_PS = 30.0


def qualified_ready_node(spec: RomDecoderSpec) -> str:
    """Replica net at the SAMPLE gate, including any added READY delay."""
    src = next(g for g in spec.control_row.gates if g.out == "SN").ins[-1]
    return _node("READY", LADDER) if src == "READY" else "C_" + src


def ready_rearm_times(
    w: Waveforms, node: str, edges: Sequence[float]
) -> tuple[float | None, ...]:
    """Last return to 20% of VDD after each read, in ps from its clock.

    A stale delayed READY can trigger a second SAMPLE even when Q happens
    to meet its deadline. Require one full pulse between enabled edges and
    a saved low sample on either side. Never extrapolate a falling edge.
    """
    times = []
    low = LEVEL_TOLERANCE * w.vdd
    for start, stop in itertools.pairwise(edges):
        left, right = np.searchsorted(w.time, (start, stop))
        volts = w.traces[node][left:right]
        above = np.flatnonzero(volts > low)
        changes = np.diff((volts >= 0.5 * w.vdd).astype(int))
        if (
            not len(above)
            or above[0] == 0
            or above[-1] + 1 >= len(volts)
            or not np.all(np.isfinite(volts))
            or volts.max() < w.vdd - low
            or tuple(changes[changes != 0]) != (1, -1)
        ):
            times.append(None)
        else:
            times.append(float(w.time[left + above[-1] + 1] - start))
    return tuple(times)


def _ready_rearmed(
    w: Waveforms,
    stimulus: Stimulus,
    watch: tuple[str, ...],
    *,
    reserve_ps: float = 0.0,
) -> bool:
    """Reserve low time when fitting a period. Check actual edges on a walk."""
    if not watch:
        return True
    edges = [
        stimulus.rise(i) + stimulus.slew / 2
        for i in range(len(stimulus.reads))
        if stimulus.ce_reads is None or stimulus.ce_reads[i]
    ]
    # Some searches extend the transient for Q measurements. That tail
    # cannot count toward the last read's recovery budget.
    edges.append(min(stimulus.stop, stimulus.rise(len(stimulus.reads))))
    return all(
        t is not None and t + reserve_ps < stop - start
        for t, (start, stop) in zip(
            ready_rearm_times(w, watch[0], edges), itertools.pairwise(edges), strict=True
        )
    )


@dataclass(frozen=True)
class CornerTiming:
    """One corner's measurements in ps, with no margin added, plus optional
    SPICE-measured dynamic read energy and idle static leakage.

    ``clk_q_*`` and ``q_*_slew`` hold one value per load in `LOADS_FF`; a slew is
    20% to 80% of the swing.  ``max_low`` is measured when a line crosses the
    threshold during the run and otherwise extrapolated from `droop`,
    the worst bitline's fall in mV/ns while ``CLK`` is low, and is ``None`` if it
    did not fall.  ``min_period`` is the shortest cycle at 50% duty that reads,
    measured for a flow-through read, whose setup and hold are to ``CLK``
    rising rather than falling.

    Power/energy fields (when measured by `measure_energy` / `measure_leakage`):
    ``read_energy_pj`` is total 50%-ones typical read energy in pJ/read at
    `NOMINAL_LOAD_FF` (with ``read_energy_0_pj`` and ``read_energy_1_pj`` for
    all-0 and all-1 words, and ``fj_per_bit`` in fJ/bit), ``clk_energy_pj`` and
    ``q_{rise,fall}_energy_fj`` split internal energy for Liberty tables,
    ``idle_clk_energy_pj`` is a ``chip_enable`` macro's energy per ``CLK``
    cycle with ``CE`` low, leakage left out (`measure_idle_energy`),
    ``leakage_uw`` is total idle static leakage in uW, and ``active_power_mw``
    is total power at maximum frequency (``1 / min_period``) in mW.

    ``read_interval`` is a paced (``ce_paced``) macro's: the shortest time
    between reads with ``CE`` high on every other edge (`find_read_interval`),
    or ``None``.  ``normal_min_period`` is a sequential macro's ``min_period``
    before its walk through a coarse carry lengthened it: the period of a read
    that does not carry, as all but one in ``interleave * mux`` do not.
    ``carry_time`` is how long a carry keeps a sequential macro, from the edge
    of the read whose shift carries: a read sooner than that is held back
    until then (`held_back`).  The walk passes on a shorter period, as long as
    the held read still lands by the edge after its own.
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
    read_energy_pj: float | None = None
    read_energy_0_pj: float | None = None
    read_energy_1_pj: float | None = None
    fj_per_bit: float | None = None
    clk_energy_pj: float | None = None
    idle_clk_energy_pj: float | None = None
    q_rise_energy_fj: tuple[float, ...] | None = None
    q_fall_energy_fj: tuple[float, ...] | None = None
    leakage_uw: float | None = None
    active_power_mw: float | None = None
    power_source: str | None = None
    ce_cap: float | None = None
    ce_setup: float | None = None
    ce_hold: float | None = None
    rewind_cap: float | None = None
    rewind_setup: float | None = None
    rewind_hold: float | None = None
    read_interval: float | None = None
    normal_min_period: float | None = None
    carry_time: float | None = None


@dataclass(frozen=True)
class EnergyMeasurement:
    """Scaled full-macro dynamic read energy from reduced BSIM-CMG transients."""

    read_energy_pj: float
    read_energy_0_pj: float
    read_energy_1_pj: float
    fj_per_bit: float
    clk_energy_pj: float
    q_rise_energy_fj: tuple[float, ...]
    q_fall_energy_fj: tuple[float, ...]
    shared_energy_pj: float
    per_bit_energy_pj: float
    per_row_energy_pj: float


@dataclass(frozen=True)
class _EnergyPaths:
    """Pre-built reduced netlists for dynamic energy scaling."""

    p0: ReadPath
    p1: ReadPath
    p2: ReadPath | None
    bit_same: int
    bit_other: int | None
    mode: str  # "same_row", "split_row", or "single_leaf_rows"
    extra_rows: int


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


# ── Paced reads ───────────────────────────────────────────────────────────────
def _read_gaps(reads: int, every: int, gaps: Sequence[int] | None) -> tuple[int, ...]:
    """The clock edges from each of `reads` paced reads to the next: `gaps`,
    or `every` for each."""
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    if gaps is None:
        return (every,) * reads
    gaps = tuple(gaps)
    if len(gaps) != reads or any(gap < 1 for gap in gaps):
        raise ValueError(
            f"gaps must be {reads} edge counts of at least 1, got {gaps!r}"
        )
    return gaps


def paced_stimulus(
    reads: Sequence[int],
    others: Sequence[int],
    every: int,
    period: float,
    *,
    setup: float = 200.0,
    gaps: Sequence[int] | None = None,
) -> Stimulus:
    """Flow-through reads of `reads` on a clock `every` times as fast.

    ``CE`` is high at every `every`-th rising edge only.  The edges between
    have ``CE`` low and the address of ``others[k]``, the word opposite read
    k's, so a read one of them started would show on ``Q``.  The address and
    ``CE`` turn half a period (at most `setup`) before each edge.  `gaps`, one
    per read, are the edges from each read to the next where some differ from
    `every` (`carry_gaps`).
    """
    cycles: list[int] = []
    enables: list[int] = []
    spacing = _read_gaps(len(reads), every, gaps)
    for word, other, gap in zip(reads, others, spacing, strict=True):
        cycles += [word, *([other] * (gap - 1))]
        enables += [1, *([0] * (gap - 1))]
    half = period / 2
    return Stimulus(
        tuple(cycles),
        low=half,
        high=half,
        setup=min(setup, half),
        edge=True,
        ce_reads=tuple(enables),
    )


def paced_read_errors(
    w: Waveforms,
    stimulus: Stimulus,
    expected: Sequence[int],
    every: int,
    net: str = "Q[0]",
    *,
    gaps: Sequence[int] | None = None,
    capture: int | None = None,
) -> list[str]:
    """What is wrong with `net` over a `paced_stimulus`; empty if nothing is.

    Read k's word has to be on `net` when the clock rises for read k + 1,
    `every` edges later (or its entry of `gaps`, as `paced_stimulus` takes
    them): the last edge a reader can take it at before the next read may
    change it.  With `capture`, it also has to be there that many edges after
    its own read, where the gap is longer: a reader with a fixed latency takes
    it then, however long it waits to read again.
    """
    errors = []
    swing = LEVEL_TOLERANCE * w.vdd
    edge = 0
    spacing = _read_gaps(len(expected), every, gaps)
    for k, (want, gap) in enumerate(zip(expected, spacing, strict=True)):
        dues = [edge + gap]
        if capture is not None and capture < gap:
            dues.insert(0, edge + capture)
        edge += gap
        for due in dues:
            when = stimulus.rise(due) if due < len(stimulus.reads) else stimulus.stop
            value = w.at(net, when)
            if abs(value - want * w.vdd) > swing:
                errors.append(
                    f"read {k}: {net} is {value:.3f} V at {when:g} ps, not {want}"
                )
    return errors


def rising_edges(w: Waveforms, net: str, *, level: float = 0.5) -> int:
    """How many times `net` rises through `level` of VDD."""
    above = w.traces[net] >= level * w.vdd
    return int(np.count_nonzero(above[1:] & ~above[:-1]))


@dataclass(frozen=True)
class PacedRead:
    """The fastest clock reads every `every`-th edge at, from `find_read_interval`."""

    every: int
    period_ps: float
    #: Clock to ``Q[0]`` falling at that clock, from read 1's edge.
    clk_q_ps: float | None

    @property
    def read_interval_ps(self) -> float:
        return self.every * self.period_ps


def find_read_interval(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    every: int,
    jobs: int = 6,
    resolution: float = 10.0,
    timeout_s: float = 3600,
    path: ReadPath | None = None,
) -> PacedRead:
    """The shortest clock period at which reads on every `every`-th edge pass.

    The macro needs ``chip_enable`` and ``flow_through``.  A read passes when
    its word is on ``Q[0]`` by the next read's edge and ``SAMPLE`` pulsed once
    per read: an edge with ``CE`` low that started a read fails it.  The
    period is found to `resolution` / `every`, so ``every * period`` (the
    read interval) is found to `resolution`.
    """
    if not (spec.chip_enable and spec.flow_through):
        raise ValueError("a paced read needs a flow-through macro with chip_enable")
    a, b = read_words(spec)
    reads, others, expected = (a, b, a), (b, a, b), (1, 0, 1)
    path_words = (0, 1, 2) if spec.sequential else (a, b)
    path = path or read_path(spec, read_sites(spec), path_words, (0,))
    ready = (qualified_ready_node(spec),) if spec.ready_delay else ()
    numbers = itertools.count()

    def run(period: float) -> tuple[Stimulus, Waveforms]:
        stimulus = paced_stimulus(reads, others, every, period)
        w = simulate(
            spec, path, stimulus, corner, osdi, ("Q[0]", "SAMPLE", *ready),
            out / f"run{next(numbers):03d}", timeout_s=timeout_s,
        )  # fmt: skip
        return stimulus, w

    def good(period: float) -> bool:
        try:
            stimulus, w = run(period)
        except (RuntimeError, subprocess.TimeoutExpired):
            return False
        return (
            not paced_read_errors(w, stimulus, expected, every)
            and rising_edges(w, "SAMPLE") == len(reads)
            and _ready_rearmed(w, stimulus, ready, reserve_ps=READY_REARM_RESERVE_PS)
        )

    guess = estimate_timing(spec, calibration=None).at(corner.name).min_period
    high = max(100.0, 1.5 * guess / every)
    for _ in range(4):
        if good(high):
            break
        high *= 2
    else:
        raise RuntimeError(
            f"no paced read passed every {every} edges at the {corner.name} corner, "
            f"up to a {high:g} ps clock"
        )
    with ThreadPoolExecutor(max_workers=jobs) as pool:

        def passes(values: Sequence[float]) -> list[bool]:
            return list(pool.map(good, values))

        period = search_limit(
            passes,
            10.0,
            high,
            points=max(2, min(jobs, 5)),
            resolution=resolution / every,
        )
    stimulus, w = run(period)
    settle = stimulus.slew / 2
    clk_q, _ = _edge(
        w, stimulus.rise(every) + settle, stimulus.rise(2 * every), rising=False
    )
    return PacedRead(every, period, clk_q)


def carry_walk(spec: RomDecoderSpec) -> tuple[tuple[int, ...], ReadPath]:
    """A sequential macro's walk through its first coarse carry: bit 0 of each
    word it reads, and the read path of an image with those words.

    A coarse carry runs longer than any other shift
    (`rom_control._seq_shift_gates`), and the pointer starts at word 0, so the
    walk takes ``interleave * mux + 2`` reads.  Its last two words differ from
    the first two, so a carry that left the coarse ring where it was reads
    them wrong.  Each of its last three also differs from the word before it:
    a read that comes while the carry is still running is not lost but held
    back until it ends, and its word then shows late.
    """
    if not spec.sequential:
        raise ValueError("only a sequential macro has a coarse carry to walk through")
    words = spec.interleave * spec.mux + 2
    image = [w % 2 == 0 for w in range(words)]
    image[-4:] = [False, True, False, True]
    path = read_path(
        spec, [(w, 0) for w, b in enumerate(image) if b], tuple(range(words)), (0,)
    )
    return tuple(int(b) for b in image), path


def carry_gaps(
    spec: RomDecoderSpec, reads: int, every: int, carry_every: int
) -> tuple[int, ...]:
    """The clock edges from each of a sequential macro's first `reads` reads
    to the next, for a reader that paces around the carry: `carry_every` after
    a read whose shift carries, `every` after the others.

    The pointer counts from reset or ``REWIND``.  The read of the last word of
    a coarse group, word ``interleave * mux - 1`` and every ``interleave *
    mux`` after it, is the one whose shift carries: the coarse ring turns
    before the next read.
    """
    if not spec.sequential:
        raise ValueError("only a sequential macro's reads carry")
    if every < 1 or carry_every < every:
        raise ValueError(
            f"carry_every must be at least every, which is at least 1: got "
            f"every {every}, carry_every {carry_every}"
        )
    group = spec.interleave * spec.mux
    return tuple(carry_every if (k + 1) % group == 0 else every for k in range(reads))


def sample_delays(w: Waveforms, edges: Sequence[float]) -> tuple[float | None, ...]:
    """From each read's clock edge to ``SAMPLE`` rising, in ps: `edges` are the
    reads' edges and then the end of the last one.  ``None`` for a read that
    had not sampled by the next one's edge."""
    hits = (
        (start, w.crossing("SAMPLE", start, end, rising=True))
        for start, end in itertools.pairwise(edges)
    )
    return tuple(None if hit is None else round(hit - start, 1) for start, hit in hits)


def held_back(delays: Sequence[float | None]) -> float | None:
    """How much later ``SAMPLE`` rose in the read after a carry walk's carry
    than in the reads before it (their median), from the walk's
    `sample_delays`.

    A read whose edge comes while the carry is still running is not lost: it
    starts when the carry ends.  So this, added to the time from the carry
    read's edge to that read's, is how long the carry kept the macro: the
    shortest gap that leaves the next read on time.  About zero for a gap
    that covers the carry.
    """
    if len(delays) < 3:
        return None
    *before, after, _ = delays
    known = [delay for delay in before if delay is not None]
    if after is None or not known:
        return None
    return round(after - float(np.median(known)), 1)


@dataclass(frozen=True)
class CarryPacing:
    """A walk through a coarse carry at one clock, from `check_carry_pacing`."""

    period_ps: float
    every: int
    carry_every: int
    #: Reads in the walk, and how many times ``SAMPLE`` pulsed over it.
    reads: int
    samples: int
    errors: tuple[str, ...]
    #: From each read's clock edge to ``SAMPLE`` rising, in ps; ``None`` for a
    #: read that had not sampled by the next one's edge.
    sample_delays_ps: tuple[float | None, ...] = ()

    @property
    def passed(self) -> bool:
        return not self.errors and self.samples == self.reads

    @property
    def late_after_carry_ps(self) -> float | None:
        """How long the carry held the read after it back (`held_back`)."""
        return held_back(self.sample_delays_ps)

    def report(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "errors": list(self.errors),
            "sample_delays_ps": list(self.sample_delays_ps),
            "late_after_carry_ps": self.late_after_carry_ps,
            "passed": self.passed,
        }


def check_carry_pacing(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    period: float,
    every: int,
    carry_every: int,
    capture: int | None = None,
    timeout_s: float | None = 3600,
) -> CarryPacing:
    """Walk a sequential macro through its first coarse carry on a `period` ps
    clock, read as a carry-aware reader reads it: `every` edges apart, and
    `carry_every` after the read that carries (`carry_gaps`).

    One transient at the reader's own clock, not a search: `characterize`
    finds the limits, on a clock that reads at every edge.  The walk passes
    when each word is on ``Q[0]`` `capture` edges after its read (`every` by
    default), is still there at the next read's edge, and ``SAMPLE`` pulsed
    once per read: an edge with ``CE`` low that started a read fails it.  A
    read whose edge comes before the carry ends is held back, not lost, so
    the result also says when each read sampled (`CarryPacing`).
    `timeout_s` is three reads' worth, as `characterize`'s is.
    """
    if not (spec.sequential and spec.chip_enable and spec.flow_through):
        raise ValueError(
            "carry pacing needs a sequential flow-through macro with chip_enable"
        )
    expected, path = carry_walk(spec)
    words = tuple(range(len(expected)))
    gaps = carry_gaps(spec, len(words), every, carry_every)
    stimulus = paced_stimulus(words, words, every, period, gaps=gaps)
    ready = (qualified_ready_node(spec),) if spec.ready_delay else ()
    w = simulate(
        spec, path, stimulus, corner, osdi, ("Q[0]", "SAMPLE", *ready), out,
        timeout_s=None if timeout_s is None else timeout_s * len(words) / 3,
    )  # fmt: skip
    errors = paced_read_errors(
        w, stimulus, expected, every, gaps=gaps, capture=capture or every
    )
    if not _ready_rearmed(w, stimulus, ready):
        errors.append("qualified READY did not rearm between enabled reads")
    edges = [stimulus.rise(edge) for edge in itertools.accumulate(gaps, initial=0)]
    edges[-1] = stimulus.stop
    return CarryPacing(
        period,
        every,
        carry_every,
        len(words),
        rising_edges(w, "SAMPLE"),
        tuple(errors),
        sample_delays(w, edges),
    )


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


def _energy_sites(spec: RomDecoderSpec) -> list[tuple[int, int]]:
    """50%-ones background programming with ``wl_a`` all-0 and ``wl_b`` all-1."""
    words, bits = spec.array.words, spec.array.bits
    sites: list[tuple[int, int]] = []
    if spec.sequential:
        # Sequential reads walk words 0, 1, 2, 3, 4 (or 0..5 for selective
        # precharge) so cycles k0..k0+3 cover 0->0, 0->1, 1->1, 1->0 on all bits.
        if spec.selective_precharge:
            all_zero, all_one = {1, 2, 5}, {0, 3, 4}
        else:
            all_zero, all_one = {0, 1, 4}, {2, 3}
        for w in range(words):
            if w in all_zero:
                continue
            if w in all_one:
                sites.extend((w, bit) for bit in range(bits))
            else:
                start = w & 1
                sites.extend((w, bit) for bit in range(start, bits, 2))
        return sites
    a, b = read_words(spec)
    wl_a = spec.map_site(a, 0)[0]
    wl_b = spec.map_site(b, 0)[0]
    for w in range(words):
        wl = spec.map_site(w, 0)[0]
        if wl == wl_a:
            continue
        if wl == wl_b:
            sites.extend((w, bit) for bit in range(bits))
        else:
            start = w & 1
            sites.extend((w, bit) for bit in range(start, bits, 2))
    return sites


def _energy_paths(spec: RomDecoderSpec) -> _EnergyPaths:
    """Build the 2 or 3 reduced netlists needed to scale read energy cleanly."""
    e_words: tuple[int, ...] = (
        tuple(range(6 if spec.selective_precharge else 5))
        if spec.sequential
        else read_words(spec)
    )
    every = rom_macro_devices(spec, _energy_sites(spec))
    lane = spec.sense_lane
    base_bot_rows = {lane.replica_row}
    if spec.sample_feedback:
        base_bot_rows.add(lane.feedback_row)
    bot_rows_all = {p.row for p in lane.leaf_plan}
    top_rows_all = (
        {p.row for p in spec.top_sense_lane.leaf_plan} if spec.banks == 2 else set()
    )
    total_rows = len(bot_rows_all) + len(top_rows_all)
    p0 = _read_path_from_devices(spec, every, e_words, ())

    # Prefer a data bit already sharing a row with p0 so p1 adds zero row buffers.
    bit_same = next(
        (
            leaf
            for leaf, p in enumerate(lane.leaf_plan)
            if leaf != lane.replica_leaf and p.row in base_bot_rows
        ),
        None,
    )
    extra_rows = total_rows - len(base_bot_rows)
    if bit_same is not None:
        p1 = _read_path_from_devices(spec, every, e_words, (bit_same,))
        p2 = None
        if extra_rows > 0:
            extra_bot = sorted(bot_rows_all - base_bot_rows)
            if extra_bot:
                p2 = _read_path_from_devices(
                    spec, every, e_words, (), extra_bot_rows=(extra_bot[0],)
                )
            else:
                p2 = _read_path_from_devices(
                    spec, every, e_words, (), extra_top_rows=(min(top_rows_all),)
                )
        return _EnergyPaths(p0, p1, p2, bit_same, None, "same_row", extra_rows)

    # Edge case: replica sits alone on its own row and there is no feedback row.
    bit_same = 0
    r0 = lane.leaf_plan[bit_same].row
    p1 = _read_path_from_devices(spec, every, e_words, (bit_same,))
    bit_same2 = next(
        (
            leaf
            for leaf, p in enumerate(lane.leaf_plan)
            if leaf not in (lane.replica_leaf, bit_same) and p.row == r0
        ),
        None,
    )
    if bit_same2 is not None:
        p2 = _read_path_from_devices(spec, every, e_words, (bit_same, bit_same2))
        return _EnergyPaths(p0, p1, p2, bit_same, bit_same2, "split_row", extra_rows)
    return _EnergyPaths(p0, p1, None, bit_same, None, "single_leaf_rows", 0)


def _cycle_energies_pj(w: Waveforms, stimulus: Stimulus) -> list[float]:
    """Integrate ``-I(VDD) * VDD`` over each read cycle, in pJ (W * ps == pJ).

    Flow-through reads start on ``CLK`` rising and finish (including self-timed
    precharge) before the next rising edge, so integrating ``[rise(k), rise(k+1)]``
    avoids splitting a read's precharge tail across adjacent cycles.  Two-phase
    registered reads start on ``CLK`` falling and integrate ``[fall(k), fall(k+1)]``.
    """
    t = w.time
    p = -w.traces["i(vsupply)"] * w.vdd
    edge_fn = stimulus.rise if stimulus.edge else stimulus.fall
    energies: list[float] = []
    for k in range(len(stimulus.reads)):
        t0 = edge_fn(k)
        t1 = edge_fn(k + 1)
        inside = (t > t0) & (t < t1)
        ts = np.concatenate(([t0], t[inside], [t1]))
        ps = np.concatenate(
            (
                [float(np.interp(t0, t, p))],
                p[inside],
                [float(np.interp(t1, t, p))],
            )
        )
        energies.append(float(np.trapezoid(ps, ts)))
    return energies


def measure_energy(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    low: float | None = None,
    high: float | None = None,
    load_ff: float = NOMINAL_LOAD_FF,
    loads_ff: Sequence[float] = LOADS_FF,
    jobs: int = 6,
    wires: bool = True,
    timeout_s: float = 3600,
    enabled: bool = True,
    hold_address: bool | None = None,
    energy_paths: _EnergyPaths | None = None,
    _pool: ThreadPoolExecutor | None = None,
) -> EnergyMeasurement:
    """Measure full-macro dynamic read energy in BSIM-CMG SPICE via reduced scaling.

    Runs a 5-cycle sequence ``(a, a, b, b, a)`` where ``wl_a`` is all-0, ``wl_b``
    is all-1, and background words are 50% programmed.  Cycles 1..4 cover the
    four transitions ``0->0``, ``0->1``, ``1->1``, ``1->0`` (averaging to 50%
    bitline activity, 50% Q toggle, and 50% address toggle), decomposed into
    shared periphery, per-bit active energy, and per-row sense-lane buffer energy:
    ``E_total = E_shared + bits * E_bit + extra_rows * E_row``.
    """
    a, b = read_words(spec)
    ep = energy_paths or _energy_paths(spec)
    if low is None or high is None:
        if spec.sequential:
            ft_guess = estimate_timing(spec, calibration=None).at(corner.name)
            half_p = max(500.0, round(ft_guess.min_period * 0.65))
            low = half_p if low is None else low
            high = half_p if high is None else high
        else:
            guess = estimate_timing(
                replace(spec, flow_through=False), calibration=None
            ).at(corner.name)
            if spec.selective_precharge:
                if spec.flow_through:
                    ft_guess = estimate_timing(spec, calibration=None).at(corner.name)
                    half_p = max(
                        600.0,
                        round(
                            max(ft_guess.min_period, guess.min_low + guess.min_high + 400.0)
                            * 0.65
                        ),
                    )
                    low = half_p if low is None else low
                    high = half_p if high is None else high
                else:
                    low = (
                        max(600.0, round((guess.min_low + guess.min_high) * 1.25 + 250.0))
                        if low is None
                        else low
                    )
                    high = max(400.0, round(guess.min_high)) if high is None else high
            else:
                low = max(400.0, round(guess.min_low)) if low is None else low
                high = max(400.0, round(guess.min_high)) if high is None else high
    if not enabled and not spec.chip_enable:
        raise ValueError("enabled=False requires spec.chip_enable=True")
    if hold_address is None:
        hold_address = not enabled
    ce_reads: tuple[int, ...] | None = None
    if spec.sequential:
        if spec.selective_precharge:
            reads = (0, 1, 2, 3, 4, 5)
            if enabled:
                expected_q = (1, 0, 0, 1, 1, 0)
            else:
                ce_reads = (1, 0, 0, 0, 0, 0)
                expected_q = (1, 1, 1, 1, 1, 1)
            k0 = 2
        else:
            reads = (0, 1, 2, 3, 4)
            if enabled:
                expected_q = (0, 0, 1, 1, 0)
            else:
                ce_reads = (1, 0, 0, 0, 0)
                expected_q = (0, 0, 0, 0, 0)
            k0 = 1
    elif spec.selective_precharge:
        # Prepend a warm-up all-1 read so unselected ways discharge to
        # steady-state 0V before integrating cycles 2..5.
        reads: tuple[int, ...] = (
            (b, b, b, b, b, b) if hold_address else (b, a, a, b, b, a)
        )
        if enabled:
            expected_q: tuple[int, ...] = (
                (1, 1, 1, 1, 1, 1) if hold_address else (1, 0, 0, 1, 1, 0)
            )
        else:
            ce_reads = (1, 0, 0, 0, 0, 0)
            expected_q = (1, 1, 1, 1, 1, 1)
        k0 = 2
    else:
        reads = (a, a, a, a, a) if hold_address else (a, a, b, b, a)
        if enabled:
            expected_q = (0, 0, 0, 0, 0) if hold_address else (0, 0, 1, 1, 0)
        else:
            ce_reads = (1, 0, 0, 0, 0)
            expected_q = (0, 0, 0, 0, 0)
        k0 = 1
    base_stim = Stimulus(
        reads,
        low=low,
        high=high,
        load_ff=load_ff,
        tail=max(low, high),
        edge=spec.flow_through,
        ce_reads=ce_reads,
    )
    all_loads = list(dict.fromkeys([*loads_ff, load_ff]))
    q_net = f"Q[{ep.bit_same}]"

    tasks: list[tuple[str, ReadPath, Stimulus, tuple[str, ...]]] = [
        ("p0", ep.p0, replace(base_stim, load_ff=0.0), ("CLK", "i(vsupply)")),
    ]
    for ld in all_loads:
        tasks.append(
            (f"p1_{ld:g}", ep.p1, replace(base_stim, load_ff=ld), (q_net, "i(vsupply)"))
        )
    if ep.p2 is not None:
        p2_watch = ("CLK", "i(vsupply)") if ep.mode == "same_row" else (q_net, "i(vsupply)")
        p2_load = 0.0 if ep.mode == "same_row" else load_ff
        tasks.append(("p2", ep.p2, replace(base_stim, load_ff=p2_load), p2_watch))

    def _run_one(
        item: tuple[str, ReadPath, Stimulus, tuple[str, ...]],
    ) -> tuple[str, list[float]]:
        tag, rpath, stim, watch = item
        w = simulate(
            spec, rpath, stim, corner, osdi, watch, out / tag,
            wires=wires, timeout_s=timeout_s,
        )  # fmt: skip
        if q_net in watch:
            errs = read_errors(w, stim, expected_q, net=q_net)
            if errs:
                raise RuntimeError(f"energy run {tag} read mismatch: {errs[0]}")
        return tag, _cycle_energies_pj(w, stim)

    if _pool is not None:
        futs = [_pool.submit(_run_one, item) for item in tasks]
        results = dict(f.result() for f in futs)
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
            results = dict(pool.map(_run_one, tasks))

    e0 = results["p0"]
    e1_nom = results[f"p1_{load_ff:g}"]
    e2 = results.get("p2")
    bits = spec.array.bits

    # Extract per-cycle e_bit and e_row for the 4 measured transitions
    # (0->0, 0->1, 1->1, 1->0): cycles 1..4 (global) or 2..5 (selective).
    e_bit_nom: list[float] = []
    e_row: list[float] = []
    e_tot: list[float] = []
    for k in range(k0, k0 + 4):
        if ep.mode == "same_row":
            eb = e1_nom[k] - e0[k]
            er = max(0.0, e2[k] - e0[k]) if e2 is not None else 0.0
        elif ep.mode == "split_row":
            assert e2 is not None
            eb = e2[k] - e1_nom[k]
            er = max(0.0, (e1_nom[k] - e0[k]) - eb)
        else:
            eb = e1_nom[k] - e0[k]
            er = 0.0
        e_bit_nom.append(eb)
        e_row.append(er)
        e_tot.append(e0[k] + bits * eb + ep.extra_rows * er)

    # e_tot indices: 0 -> (0->0), 1 -> (0->1), 2 -> (1->1), 3 -> (1->0)
    read_energy_0_pj = 0.5 * (e_tot[0] + e_tot[3])
    read_energy_1_pj = 0.5 * (e_tot[1] + e_tot[2])
    read_energy_pj = 0.5 * (read_energy_0_pj + read_energy_1_pj)
    fj_per_bit = read_energy_pj * 1000.0 / bits

    # Per-load Q rise/fall internal energies (excluding external C_load * VDD^2).
    vdd2 = corner.vdd * corner.vdd
    q_rise_by_load: dict[float, float] = {}
    q_fall_by_load: dict[float, float] = {}
    for ld in all_loads:
        e1_ld = results[f"p1_{ld:g}"]
        if ep.mode == "split_row":
            eb_ld = [(e1_ld[k] - e0[k]) - e_row[k - k0] for k in range(k0, k0 + 4)]
        else:
            eb_ld = [e1_ld[k] - e0[k] for k in range(k0, k0 + 4)]
        q_rise_by_load[ld] = max(0.0, (eb_ld[1] - eb_ld[2]) * 1000.0 - ld * vdd2)
        q_fall_by_load[ld] = max(0.0, (eb_ld[3] - eb_ld[0]) * 1000.0)

    q_rise_tuple = tuple(round(q_rise_by_load[ld], 4) for ld in loads_ff)
    q_fall_tuple = tuple(round(q_fall_by_load[ld], 4) for ld in loads_ff)

    ext_q_avg_pj = 0.25 * bits * load_ff * vdd2 / 1000.0
    int_q_avg_pj = (
        0.25 * bits * (q_rise_by_load[load_ff] + q_fall_by_load[load_ff]) / 1000.0
    )
    clk_energy_pj = max(0.0, read_energy_pj - ext_q_avg_pj - int_q_avg_pj)

    return EnergyMeasurement(
        read_energy_pj=read_energy_pj,
        read_energy_0_pj=read_energy_0_pj,
        read_energy_1_pj=read_energy_1_pj,
        fj_per_bit=fj_per_bit,
        clk_energy_pj=clk_energy_pj,
        q_rise_energy_fj=q_rise_tuple,
        q_fall_energy_fj=q_fall_tuple,
        shared_energy_pj=float(np.mean(e0[k0 : k0 + 4])),
        per_bit_energy_pj=float(np.mean(e_bit_nom)),
        per_row_energy_pj=float(np.mean(e_row)),
    )


def measure_idle_energy(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    low: float | None = None,
    high: float | None = None,
    jobs: int = 6,
    wires: bool = True,
    timeout_s: float = 3600,
    energy_paths: _EnergyPaths | None = None,
    _pool: ThreadPoolExecutor | None = None,
) -> float:
    """The energy of a ``CLK`` cycle with ``CE`` low, in pJ, leakage left out.

    Runs `measure_energy`'s ``CE``-low cycles, the address held, at `low` and
    `high` and again at twice both.  A cycle's supply energy is its two edges'
    plus the leakage over the period, so twice the first less the second is
    the edges' alone: Liberty's ``when : "!CE"`` clock arc, with the leakage in
    ``cell_leakage_power``.  ``CLK``'s own pin charge comes from its source,
    not the supply, as STA charges it to the clock net.
    """
    if not spec.chip_enable:
        raise ValueError("an idle clock needs spec.chip_enable=True")
    ep = energy_paths or _energy_paths(spec)
    if low is None or high is None:
        guess = estimate_timing(spec, calibration=None).at(corner.name)
        half = max(400.0, round(guess.min_period / 2))
        low = half if low is None else low
        high = half if high is None else high

    def cycle(scale: int) -> float:
        return measure_energy(
            spec, corner, osdi, out / f"x{scale}",
            low=scale * low, high=scale * high, loads_ff=(NOMINAL_LOAD_FF,),
            jobs=jobs, wires=wires, timeout_s=timeout_s, enabled=False,
            energy_paths=ep, _pool=_pool,
        ).read_energy_pj  # fmt: skip

    return max(0.0, 2.0 * cycle(1) - cycle(2))


def _op_block_nw(
    devices: Sequence[Transistor],
    fixed_nets: dict[str, float],
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    nodesets: dict[str, float] | None = None,
    rshunts: Sequence[str] | None = None,
    sequential_control: bool = False,
    array_dc: bool = False,
    delay_dc: bool = False,
    timeout_s: float = 3600,
) -> float:
    """DC operating-point static leakage of a single idle subcircuit, in nW."""
    if rshunts is None:
        rshunts = (
            ("1e15", "1e12", "1e11", "1e10")
            if corner.temperature_c < 0
            else ("1e15", "1e12", "1e10")
        )
    out.mkdir(parents=True, exist_ok=True)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")
    klu_modes = (False, True) if _supports_klu(simulator) else (False,)
    card = corner.model_card().read_text()
    models = sorted({d.model for d in devices})
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in models)
    )
    nets = {n for d in devices for n in (d.drain, d.gate, d.source, d.bulk)}
    names = {net: f"n{i}" for i, net in enumerate(sorted(nets))}
    names.update(VSS="0", VDD="vdd")
    vdd = corner.vdd
    body: list[str] = []
    # On the array, current at a biased terminal loses precision when
    # many off devices share the supply. On the controller, ngspice
    # also shunts internal model nodes that are absent from the netlist.
    # Measure the return separately from all numerical paths to ground.
    use_return = array_dc or sequential_control or delay_dc
    if use_return:
        names["VSS"] = "ret"
        body.append("Vreturn ret 0 0")
    fixed_nodes: set[str] = set()
    for i, (net, frac) in enumerate(sorted(fixed_nets.items())):
        if net in names and net not in RAILS:
            ref = "ret" if use_return and frac == 0 else "0"
            body.append(f"Vfix{i} {names[net]} {ref} {frac * vdd:g}")
            fixed_nodes.add(names[net])
    for net, frac in sorted((nodesets or {}).items()):
        if net in names and net not in fixed_nets and net not in RAILS:
            body.append(f".nodeset v({names[net]})={frac * vdd:g}")
    for d in devices:
        body.append(
            f"N{d.name} {names[d.drain]} {names[d.gate]} {names[d.source]} "
            f"{names[d.bulk]} {d.model} L={d.length}n NFIN={d.fins} NF=1"
        )
    internal_nodes = sorted(
        node
        for net, node in names.items()
        if net not in RAILS and node not in fixed_nodes
    )
    last_err = ""
    # A bistable controller can hit ngspice's transient fallback for OP.
    # Its instantaneous supply current may still include charge returning
    # to VDD. Retry with explicit Newton iteration and a different shunt
    # instead of clipping an unconverged result to zero.
    attempts = [(r, "") for r in rshunts]
    tol = "reltol=1e-3 abstol=1e-12 vntol=1e-6"
    if array_dc:
        # These currents are only a few pA. Resolve the voltage of the
        # floating diffusion on an off ISO without a comparable shunt.
        attempts = [("1e19", "")]
        tol = "reltol=1e-3 abstol=1e-14 vntol=1e-6"
    if sequential_control:
        opts = " bypass=0 itl1=500 pivtol=1e-18 pivrel=1e-5"
        if corner.temperature_c < 0:
            # The cold controller is easiest to settle with the strongest
            # shunt. The return probe excludes its current.
            attempts.reverse()
            attempts += [("2e12", opts), ("5e12", opts)]
        else:
            attempts = [("2e12", opts), ("5e12", opts), ("1e12", opts), *attempts]
    for rshunt, extra_options in attempts:
        rshunt_val = float(rshunt)
        subtract_shunt = not use_return and rshunt_val < 1e14
        print_vecs = ["i(vreturn)" if use_return else "i(vsupply)"]
        if subtract_shunt and internal_nodes:
            print_vecs += [f"v({node})" for node in internal_nodes]
        for use_klu in klu_modes:
            for gmin in ("1e-18" if array_dc else "1e-14",):
                ctrl_lines = ["set num_threads=1"]
                if use_return:
                    ctrl_lines.append("set numdgt=14")
                if use_klu:
                    ctrl_lines.append("option klu")
                deck = "\n".join(
                    [
                        f"* NOR ROM idle leakage block at {corner.name}",
                        ".include models.pm",
                        f".temp {corner.temperature_c:g}",
                        f".options {tol} rshunt={rshunt} gmin={gmin}{extra_options}",
                        f"Vsupply vdd 0 {vdd:g}",
                        *body,
                        ".control",
                        *ctrl_lines,
                        f"pre_osdi {_osdi_command_path(osdi)}",
                        "op",
                        "print " + " ".join(print_vecs),
                        "quit",
                        ".endc",
                        ".end",
                        "",
                    ]
                )
                (out / "op.sp").write_text(deck)
                res = subprocess.run(
                    [simulator, "-b", "op.sp"],
                    cwd=out,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                (out / "op.log").write_text(res.stdout + res.stderr)
                if (
                    res.returncode
                    or "aborted" in res.stderr
                    or OPERATING_POINT_FAILED.search(res.stdout + res.stderr)
                    or (use_return and "Transient op" in res.stdout + res.stderr)
                ):
                    last_err = res.stderr[-300:]
                    continue
                ivdd: float | None = None
                v_sum = vdd
                for line in res.stdout.splitlines():
                    if "=" not in line:
                        continue
                    lhs, rhs = line.split("=", 1)
                    lhs = lhs.strip()
                    rhs_tok = rhs.strip().split()[0]
                    if "nan" in rhs_tok.lower():
                        continue
                    if lhs == "i(vreturn)":
                        ivdd = -float(rhs_tok)
                    elif lhs == "i(vsupply)":
                        ivdd = float(rhs_tok)
                    elif subtract_shunt and lhs.startswith("v(n"):
                        v_sum += max(0.0, float(rhs_tok))
                if ivdd is not None:
                    i_shunt = (v_sum / rshunt_val) if subtract_shunt else 0.0
                    if use_return and -ivdd <= 0:
                        last_err = "nonpositive corrected current"
                        continue
                    return max(0.0, (-ivdd - i_shunt) * vdd * 1e9)
    raise RuntimeError(
        f"idle leakage OP failed at {corner.name} ({out.name}): {last_err}"
    )


def _idle_array_blocks(spec, p, data_patterns=None):
    """Count each DC-connected component of a fully precharged array.

    In rom_netlist._array, word zero stands alone in each half-column.
    The ISO between tiles joins drains 1 and 2, 3 and 4, etc. The final
    ISO ends in uncontacted diffusion. An unprogrammed drain on the far
    side of an ISO may leak even though its own data via is absent.
    """
    pairs = spec.half.words // 2 - 1
    columns = 2 * spec.phys_data_bits
    if data_patterns is None:
        data_patterns = {
            "first": columns * p, "last": columns * p,
            "11": columns * pairs * p**2,
            "10": columns * pairs * p * (1 - p),
            "01": columns * pairs * p * (1 - p),
        }
    replica = 2 if spec.control else 0
    cell = spec.array.bitcell

    def device(name, d, s="VSS"):
        return Transistor(
            name, d, "VSS", s, "VSS", f"nmos_{cell.vt}", GATE_WIDTH, cell.fins
        )

    one = device("MBC", "VDD")
    yield "bc", data_patterns["first"] + replica, [one], {}, None
    end = [one, device("MISO", "VDD", "END")]
    yield "bc_end", data_patterns["last"] + replica, end, {}, None
    # 00 and a disconnected end have no path to the supply.
    for tag in ("10", "01", "11"):
        count = data_patterns[tag] + (replica * pairs if tag == "11" else 0)
        d, s = ("VDD" if x == "1" else "FLOAT" for x in tag)
        devices = [device("ML", d), device("MR", s), device("MISO", d, s)]
        yield "bc_" + tag, count, devices, {}, None


def measure_leakage(
    spec: RomDecoderSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    ones_fraction: float = 0.5,
    data_patterns: dict[str, float] | None = None,
    jobs: int = 6,
    timeout_s: float = 3600,
    _pool: ThreadPoolExecutor | None = None,
) -> float:
    """Measure full-macro idle static leakage in uW via Kirchhoff block addition.

    Every idle block sits at clean logic rails with zero DC gate current, so
    total supply leakage equals the exact sum over:
    - programmed array and replica, including ISO paths for globally precharged
      sequential arrays (independent bits unless data_patterns supplies counts),
    - wordline decoders grouped by their idle ``PA`` input state (``A=0, EVAL=0``),
    - predecoders, address latches, and self-timed controller,
    - sense-lane row buffers (``total_rows`` across bottom and optional top bank),
    - sense-lane data leaves (averaged over ``Q=0`` and ``Q=1``) plus replica leaf.
    """
    port_names = spec.port_names

    def remap(devs: Iterable[Transistor]) -> list[Transistor]:
        return [
            replace(
                d,
                drain=port_names.get(d.drain, d.drain) if port_names else d.drain,
                gate=port_names.get(d.gate, d.gate) if port_names else d.gate,
                source=port_names.get(d.source, d.source) if port_names else d.source,
            )
            for d in devs
            if not d.gate.endswith("_EDGE_G")
        ]

    bc = spec.array.bitcell
    bc_dev = [
        Transistor(
            "MBC", "VDD", "VSS", "VSS", "VSS", f"nmos_{bc.vt}", GATE_WIDTH, bc.fins
        )
    ]
    if spec.selective_precharge:
        # In steady-state post-read idle, only the 1 selected way per bit (1/M
        # of array bitlines) and 1 non-discharged replica half sit at VDD.
        n_prog = (
            ones_fraction * spec.array.words * spec.array.bits / spec.mux
            + 0.5 * spec.wl_words
        )
    else:
        n_prog = ones_fraction * spec.array.words * spec.array.bits + spec.wl_words

    dec_all = remap(_decoder(spec))
    pa0, b0 = spec.lines(0)
    if spec.sequential:
        n_wl_same = spec.interleave
        n_wl_diff = spec.wl_words - n_wl_same
    else:
        n_wl_same = sum(1 for w in range(spec.wl_words) if spec.lines(w)[0] == pa0)
        n_wl_diff = spec.wl_words - n_wl_same
    w0_devs = [d for d in dec_all if d.name.startswith("MDW0_")]
    pre_devs = [d for d in dec_all if d.name.startswith("MDP")]
    latch_devs = [] if spec.sequential else remap(_latches(spec))
    ctrl_devs = remap(_controller(spec))
    lane_devs = remap(_lane(spec))

    clk_idle = 0.0 if spec.flow_through else 1.0
    fixed_ctrl: dict[str, float] = {
        "CLK": clk_idle,
        "RESETN": 1.0,
        "READY": 0.0,
        **(
            {
                "REWIND": 0.0,
                # The coarse clocks idle low. Their remote inverters drive
                # both return inputs high, including in the isolated DC deck.
                "CRB1": 1.0,
                "CRB2": 1.0,
                "FINE<7>": 0.0,
                "FINE_M<0>": 0.0,
                **(
                    {
                        "YSEL_Q<0>": 1.0,
                        **{f"YSEL_Q<{w}>": 0.0 for w in range(1, spec.mux)},
                        "YSEL_M<0>": 0.0,
                    }
                    if spec.mux > 1
                    else {}
                ),
            }
            if spec.sequential
            else {f"AL<{spec.mux_bit_offset + i}>": 0.0 for i in range(spec.mux_bits)}
        ),
    }
    if spec.chip_enable:
        fixed_ctrl["CE"] = 0.0
    if spec.sample_feedback:
        fixed_ctrl[spec.sense_lane.feedback_net] = 1.0
    ctrl_ns = {
        "PRECHN": 0.0,
        "EVAL": 0.0,
        "SAMPLE": 0.0,
        "C_REQ": 0.0,
        "C_REQB": 1.0,
        "C_SET": 0.0,
        "C_ARMED": 1.0,
        "C_ARMB": 0.0,
        "C_CLKB": 1.0 - clk_idle,
        "C_RN": 0.0,
        "C_ERN": 1.0,
        "C_EV0": 1.0,
        "C_EVB": 1.0,
        "C_EN": 1.0,
        "C_SN": 1.0,
    }
    if spec.chip_enable:
        ctrl_ns.update(
            {
                "C_CEB": 1.0,
                "C_CS": 0.0,
                "C_CR": 1.0,
                "C_CEL": 0.0,
                "C_CELB": 1.0,
            }
        )
    if spec.sequential:
        ctrl_ns.update(
            {
                "C_RWB": 1.0,
                "C_RWS": 0.0,
                "C_RWR": 1.0,
                "C_RWL": 0.0,
                "C_RWLB": 1.0,
                "C_RW_ACT": 0.0,
                "PTR_RSTN": 1.0,
                "C_PTR_RST": 0.0,
                "C_SARM": 0.0,
                "C_SARMB": 1.0,
                "PHI1": 0.0,
                "PHI2": 0.0,
                "CPHI1": 0.0,
                "CPHI2": 0.0,
                "FPHI1": 0.0,
                "FPHI2": 0.0,
            }
        )
    if spec.selective_precharge:
        ctrl_ns.update(
            {
                "PRECH_SELN": 1.0,
                "C_PRECH_SEL": 0.0,
                "C_PS_EN": 1.0,
                "C_PS0": 0.0,
                "C_PDONE": 0.0,
                "C_PDONEN": 1.0,
                "C_REQN": 1.0,
                "C_P_SET": 0.0,
                "C_READYN": 1.0,
                "C_P_GO_N": 1.0,
                "C_EV0": 0.0,
            }
        )

    lane = spec.sense_lane
    rep_row = lane.replica_row
    row0_devs = [d for d in lane_devs if re.match(rf"^MS_\w+_R{rep_row}$", d.name)]
    # The sequential way pointer drives two inverters even with CE low.
    # Match the idle YSEL_Q<0> used for the controller and ring.
    # The pass gates in the selected column stay on during precharge.
    ysel = [float(spec.sequential and spec.mux > 1 and w == 0) for w in range(spec.mux)]
    fixed_row = {
        ("PRECH_SELN" if spec.selective_precharge else "PRECHN"): (
            1.0 if spec.selective_precharge else 0.0
        ),
        "SAMPLE": 0.0,
        **{f"YSEL<{w}>": ysel[w] for w in range(spec.mux)},
    }
    total_rows = len({p.row for p in lane.leaf_plan}) + (
        len({p.row for p in spec.top_sense_lane.leaf_plan}) if spec.banks == 2 else 0
    )

    def _leaf_fixed(
        row: int, leaf_idx: int = 0, val: float = 0.0, *, is_rep: bool = False
    ) -> dict[str, float]:
        if spec.selective_precharge:
            phys_bits = (
                [spec.replica_bit]
                if is_rep
                else [lane.phys_bit_of(leaf_idx, w) for w in range(spec.mux)]
            )
            sal_high = 0.0 if (is_rep or val > 0.5) else 1.0
            bl_fixed: dict[str, float] = {
                f"S_SAL{leaf_idx}": sal_high,
                f"S_SAR{leaf_idx}": 1.0,
            }
            for w, pb in enumerate(phys_bits):
                bl_fixed[f"BLL<{pb}>"] = sal_high if w == 0 else 0.0
                bl_fixed[f"BLR<{pb}>"] = 1.0 if w == 0 else 0.0
            return {
                "PRECH_SELN": 1.0,
                "SAMPLE": 0.0,
                f"S_SAMPLEB_R{row}": 1.0,
                f"S_SAMPLEL_R{row}": 0.0,
                f"S_PRECH_SELL_R{row}": 0.0,
                f"S_PRECHNSA_R{row}": 1.0,
                **{f"S_PRECHNL{w}_R{row}": 1.0 for w in range(spec.mux)},
                **{f"S_YSELB{w}_R{row}": 1.0 - ysel[w] for w in range(spec.mux)},
                **{f"S_YSELL{w}_R{row}": ysel[w] for w in range(spec.mux)},
                **{f"YSEL<{w}>": ysel[w] for w in range(spec.mux)},
                **bl_fixed,
            }
        return {
            "PRECHN": 0.0,
            "SAMPLE": 0.0,
            f"S_SAMPLEB_R{row}": 1.0,
            f"S_SAMPLEL_R{row}": 0.0,
            f"S_PRECHNB_R{row}": 1.0,
            f"S_PRECHNL_R{row}": 0.0,
            **{f"S_YSELB{w}_R{row}": 1.0 - ysel[w] for w in range(spec.mux)},
            **{f"S_YSELL{w}_R{row}": ysel[w] for w in range(spec.mux)},
            **{f"YSEL<{w}>": ysel[w] for w in range(spec.mux)},
        }

    def _leaf_ns(leaf_idx: int, val: float, *, is_rep: bool = False) -> dict[str, float]:
        ns: dict[str, float] = {}
        phys_bits = (
            [spec.replica_bit]
            if is_rep
            else [lane.phys_bit_of(leaf_idx, w) for w in range(spec.mux)]
        )
        for w, pb in enumerate(phys_bits):
            bl_val = 0.0 if (spec.selective_precharge and not is_rep and w > 0) else 1.0
            ns[f"BLL<{pb}>"] = bl_val
            ns[f"BLR<{pb}>"] = bl_val
        ns[f"S_SAL{leaf_idx}"] = 1.0
        ns[f"S_SAR{leaf_idx}"] = 1.0
        ns["READY" if is_rep else f"D<{leaf_idx}>"] = (
            (1.0 if (is_rep or val > 0.5) else 0.0)
            if spec.selective_precharge
            else 0.0
        )
        ns[f"S_LX{leaf_idx}"] = val
        ns[f"S_LY{leaf_idx}"] = 1.0 - val
        ns[f"S_LQ{leaf_idx}"] = val
        ns[f"S_RX{leaf_idx}"] = val
        ns[f"S_RY{leaf_idx}"] = 1.0 - val
        ns["S_Q_REPLICA" if is_rep else f"Q[{leaf_idx}]"] = val
        return ns

    r0 = lane.leaf_plan[0].row
    leaf0_devs = [d for d in lane_devs if re.match(r"^MS_\w+_B0$", d.name)]
    rep = lane.replica_leaf
    rr = lane.replica_row
    rep_devs = [d for d in lane_devs if re.match(rf"^MS_\w+_B{rep}$", d.name)]

    blocks: list[
        tuple[str, float, Sequence[Transistor], dict[str, float], dict[str, float] | None]
    ] = [
        ("bc", n_prog, bc_dev, {}, None),
        (
            "wl_same",
            float(n_wl_same),
            w0_devs,
            ({pa0: 0.0, b0: 1.0} if spec.sequential else {pa0: 1.0, b0: 0.0}),
            None,
        ),
        ("wl_diff", float(n_wl_diff), w0_devs, {pa0: 0.0, b0: 0.0}, None),
        (
            "pre",
            1.0,
            pre_devs,
            (
                {
                    "EVAL": 0.0,
                    "FINE<0>": 1.0,
                    **{f"FINE<{i}>": 0.0 for i in range(1, spec.interleave)},
                }
                if spec.sequential
                else {"EVAL": 0.0, **{f"AL<{i}>": 0.0 for i in range(spec.address_bits)}}
            ),
            None,
        ),
        (
            "latch",
            1.0,
            latch_devs,
            {"PRECHN": 0.0, **{f"A[{i}]": 0.0 for i in range(spec.address_bits)}},
            None,
        ),
        ("ctrl", 1.0, ctrl_devs, fixed_ctrl, ctrl_ns),
        ("row0", float(total_rows), row0_devs, fixed_row, None),
        (
            "leaf_q0",
            0.5 * spec.array.bits,
            leaf0_devs,
            _leaf_fixed(r0, 0, 0.0),
            _leaf_ns(0, 0.0),
        ),
        (
            "leaf_q1",
            0.5 * spec.array.bits,
            leaf0_devs,
            _leaf_fixed(r0, 0, 1.0),
            _leaf_ns(0, 1.0),
        ),
        (
            "rep",
            1.0,
            rep_devs,
            _leaf_fixed(rr, rep, 0.0, is_rep=True),
            _leaf_ns(rep, 0.0, is_rep=True),
        ),
    ]
    if spec.sequential:
        def _sr_fixed(prefix: str, q_prefix: str, stages: Iterable[int], set_stage: int) -> dict[str, float]:
            # In idle (P1=0, P2=0, RSTN=1), every closed Master/Slave TG holds
            # its stored bit; fixing the latch input nodes MX/SX at their held
            # rails prevents symmetric latches from landing at VDD/2 during
            # ngspice dynamic gmin stepping while drawing zero DC current.
            fx: dict[str, float] = {}
            for k in stages:
                q_val = 1.0 if k == set_stage else 0.0
                fx[f"{prefix}MX{k}"] = 0.0
                fx[f"{prefix}SX{k}"] = q_val
            return fx

        def _sr_ns(prefix: str, q_prefix: str, stages: Iterable[int], set_stage: int) -> dict[str, float]:
            ns: dict[str, float] = {}
            for k in stages:
                q_val = 1.0 if k == set_stage else 0.0
                ns[f"{q_prefix}<{k}>"] = q_val
                ns[f"{prefix}MY{k}"] = 1.0
                ns[f"{prefix}M{k}"] = 0.0
                ns[f"{prefix}SY{k}"] = 1.0 - q_val
            return ns

        sr_all = remap(_shift_rings(spec))
        fine_devs = [d for d in sr_all if d.name.startswith("MSF_")]
        fine_p1, fine_p2 = ("FPHI1", "FPHI2") if spec.mux > 1 else ("PHI1", "PHI2")
        blocks.append(
            (
                "sr_fine",
                1.0,
                fine_devs,
                {
                    fine_p1: 0.0,
                    fine_p2: 0.0,
                    "PTR_RSTN": 1.0,
                    **_sr_fixed("SF_", "FINE", range(spec.interleave), 0),
                },
                _sr_ns("SF_", "FINE", range(spec.interleave), 0),
            )
        )
        if spec.mux > 1:
            ysel_devs = [d for d in sr_all if d.name.startswith("MSY_")]
            blocks.append(
                (
                    "sr_ysel",
                    1.0,
                    ysel_devs,
                    {
                        "PHI1": 0.0,
                        "PHI2": 0.0,
                        "PTR_RSTN": 1.0,
                        **_sr_fixed("SY_", "YSEL_Q", range(spec.mux), 0),
                    },
                    _sr_ns("SY_", "YSEL_Q", range(spec.mux), 0),
                )
            )
        coarse_devs = [d for d in sr_all if d.name.startswith("MSC_")]
        c_clk_devs = [d for d in coarse_devs if not _COARSE_STAGE.match(d.name)]
        c_s0_devs = [
            d
            for d in coarse_devs
            if (m := _COARSE_STAGE.match(d.name)) and int(m[1]) == 0
        ]
        c_s1_devs = [
            d
            for d in coarse_devs
            if (m := _COARSE_STAGE.match(d.name)) and int(m[1]) == 1
        ]
        blocks.extend(
            [
                ("sr_coarse_clk", 1.0, c_clk_devs, {"CPHI1": 0.0, "CPHI2": 0.0}, None),
                (
                    "sr_coarse_s0",
                    1.0,
                    c_s0_devs,
                    {
                        "CPHI1": 0.0,
                        "CPHI2": 0.0,
                        "CRB1": 1.0,
                        "CRB2": 1.0,
                        "PTR_RSTN": 1.0,
                        f"COARSE<{spec.coarse_stages - 1}>": 0.0,
                        **_sr_fixed("SC_", "COARSE", (0,), 0),
                    },
                    _sr_ns("SC_", "COARSE", (0,), 0),
                ),
                (
                    "sr_coarse_s1",
                    float(spec.coarse_stages - 1),
                    c_s1_devs,
                    {
                        "CPHI1": 0.0,
                        "CPHI2": 0.0,
                        "CRB1": 1.0,
                        "CRB2": 1.0,
                        "PTR_RSTN": 1.0,
                        "COARSE<0>": 0.0,
                        **_sr_fixed("SC_", "COARSE", (1,), 0),
                    },
                    _sr_ns("SC_", "COARSE", (1,), 0),
                ),
            ]
        )
    if spec.ready_delay:
        # Each cascaded RDM cell has even polarity, so each input is
        # low in idle. Split at these gate-only connections. A monolithic
        # solve of a long stacked chain can hit transient OP fallback.
        stages: dict[int, list[Transistor]] = {}
        core = []
        for d in ctrl_devs:
            match = re.fullmatch(r"MC_M[PN]_RDM(\d+)_\d+", d.name)
            if match:
                stages.setdefault(int(match[1]), []).append(d)
            else:
                core.append(d)
        if stages and all(
            any(d.gate == ("READY" if i == 0 else f"C_RDM{i - 1}") for d in group)
            for i, group in stages.items()
        ):
            ctrl_devs[:] = core
            for i, devices in stages.items():
                src = "READY" if i == 0 else f"C_RDM{i - 1}"
                fixed_ctrl[f"C_RDM{i}"] = 0.0
                blocks.append((f"ready_{i}", 1.0, devices, {src: 0.0}, None))
    full_array_dc = spec.sequential and not spec.selective_precharge
    if full_array_dc:
        blocks[:1] = _idle_array_blocks(spec, ones_fraction, data_patterns)
    elif data_patterns is not None:
        raise ValueError("Per-ISO data patterns need a global precharge sequential bank")
    active_blocks = [blk for blk in blocks if blk[1] > 0 and blk[2]]

    def _run_block(
        blk: tuple[
            str, float, Sequence[Transistor], dict[str, float], dict[str, float] | None
        ],
    ) -> float:
        tag, weight, devs, fixed, ns = blk
        return weight * _op_block_nw(
            devs, fixed, corner, osdi, out / tag, nodesets=ns, timeout_s=timeout_s,
            sequential_control=spec.sequential and tag == "ctrl",
            array_dc=full_array_dc and tag.startswith("bc"),
            delay_dc=spec.sequential and tag.startswith("ready_"),
        )

    if _pool is not None:
        futs = [_pool.submit(_run_block, blk) for blk in active_blocks]
        total_nw = sum(f.result() for f in futs)
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(active_blocks))) as pool:
            total_nw = sum(pool.map(_run_block, active_blocks))
    return total_nw / 1000.0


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
    energy_paths: _EnergyPaths | None = None,
) -> CornerTiming:
    """Measure one corner, running up to `jobs` simulations at a time.

    A read of the two furthest words back and forth takes ``Q[0]`` both ways.
    Every limit is searched with the others relaxed, so they don't add: a
    period at both minimums together has not been run.  A sequential macro's
    period also covers a walk through its first coarse carry, and the period
    before that is kept as ``normal_min_period``.  Also measures full-macro
    scaled dynamic read energy and idle static leakage, a ``chip_enable``
    macro's clock energy with ``CE`` low (`measure_idle_energy`), and a paced
    (``ce_paced``) macro's read interval with ``CE`` high on every other edge.
    """
    a, b = read_words(spec)
    reads: tuple[int, ...] = (0, 1, 2) if spec.sequential else (a, b, a)
    expected = (1, 0, 1)
    path_words = (0, 1, 2) if spec.sequential else (a, b)
    path = path or read_path(spec, read_sites(spec), path_words, (0,))
    aborted: list[Stimulus] = []
    numbers = itertools.count()
    normal_min_period: float | None = None
    carry_time: float | None = None
    ready = (qualified_ready_node(spec),) if spec.ready_delay else ()

    def run(stimulus: Stimulus, extra: tuple[str, ...] = ()) -> Waveforms:
        return simulate(
            spec, path, stimulus, corner, osdi, ("Q[0]", *extra),
            out / f"run{next(numbers):03d}", timeout_s=timeout_s,
        )  # fmt: skip

    def good(stimulus: Stimulus, *, interval: bool = False) -> bool:
        try:
            watch = ready if interval else ()
            w = run(stimulus, watch)
            return not read_errors(w, stimulus, expected) and _ready_rearmed(
                w, stimulus, watch, reserve_ps=READY_REARM_RESERVE_PS
            )
        except (RuntimeError, subprocess.TimeoutExpired):
            aborted.append(stimulus)
            return False

    # A cycle long enough to read, from the estimate and then by doubling.
    edge = spec.flow_through
    if edge:
        ft_guess = estimate_timing(spec, calibration=None).at(corner.name)
        half_p = max(400.0, round(ft_guess.min_period / 2))
        low, high = half_p, half_p
    else:
        guess = estimate_timing(
            replace(spec, flow_through=False), calibration=None
        ).at(corner.name)
        low = max(400.0, round(guess.min_low))
        high = max(400.0, round(guess.min_high))
    for _ in range(4):
        if good(Stimulus(reads, low=low, high=high, edge=edge), interval=True):
            break
        low, high = 2 * low, 2 * high
    else:
        raise RuntimeError(
            f"no read succeeded at the {corner.name} corner, up to CLK low {low:g} ps"
        )
    base = Stimulus(reads, low=low, high=high, edge=edge)
    # The phase the address is set up and held across.
    window = high if edge else low
    # Points per search round: keep batches compact when multiple searches share
    # the same bounded simulation pool.
    search_points = max(2, min(jobs, 5))

    with ThreadPoolExecutor(max_workers=jobs) as sim_pool:

        def many(
            make: Callable[[float], Stimulus], *, interval: bool = False
        ) -> Callable[..., list[bool]]:
            def passes(values: Sequence[float]) -> list[bool]:
                futs = [
                    sim_pool.submit(good, make(v), interval=interval) for v in values
                ]
                return [f.result() for f in futs]

            return passes

        # CLK to Q at each load.  The base cycle reads at the nominal load; a
        # heavier one may carry the last read past the stop, so it gets a tail.
        def measure_load(load: float) -> tuple[tuple[float, float], tuple[float, float]]:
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

        def find_edges() -> list[tuple[tuple[float, float], tuple[float, float]]]:
            futs = [sim_pool.submit(measure_load, ld) for ld in LOADS_FF]
            return [f.result() for f in futs]

        def find_setup() -> float:
            if spec.sequential:
                return 0.0
            setup_floor = -window / 2
            if many(lambda s: replace(base, setup=s))([setup_floor])[0]:
                return setup_floor
            return search_limit(
                many(lambda s: replace(base, setup=s)),
                setup_floor,
                base.setup,
                points=search_points,
                resolution=resolution,
            )

        def find_hold() -> float:
            if spec.sequential:
                return 0.0
            ok_zero, ok_half = many(lambda h: replace(base, hold=h))(
                [0.0, window / 2]
            )
            if ok_zero:
                return 0.0
            if not ok_half:
                raise RuntimeError(f"address hold of {window / 2:g} ps does not read")
            return search_limit(
                many(lambda h: replace(base, hold=h)),
                0.0,
                window / 2,
                points=search_points,
                resolution=resolution,
            )

        def find_min_low() -> float:
            hi = low
            if edge and hi > 200.0 and many(lambda v: replace(base, low=v))([200.0])[0]:
                hi = 200.0
            return search_limit(
                many(lambda v: replace(base, low=v)),
                base.slew,
                hi,
                points=search_points,
                resolution=resolution,
            )

        def find_min_high() -> float:
            hi = high
            if (
                edge
                and hi > 200.0
                and many(lambda v: replace(base, high=v, tail=high))([200.0])[0]
            ):
                hi = 200.0
            return search_limit(
                many(lambda v: replace(base, high=v, tail=high)),
                base.slew,
                hi,
                points=search_points,
                resolution=resolution,
            )

        def find_min_period() -> float | None:
            if not edge:
                return None
            return search_limit(
                many(
                    lambda v: replace(base, low=v / 2, high=v / 2, tail=high),
                    interval=True,
                ),
                2 * base.slew,
                low + high,
                points=search_points,
                resolution=resolution,
            )

        # A sequential macro's coarse carry runs longer than the reads above,
        # which never reach one (`carry_walk`).
        carry_expected: tuple[int, ...] = ()
        carry_path = None
        if spec.sequential and edge:
            carry_expected, carry_path = carry_walk(spec)
        carry_words = len(carry_expected)
        carry_held: dict[float, float | None] = {}

        def carry_good(period: float) -> bool:
            assert carry_path is not None
            stimulus = Stimulus(
                tuple(range(carry_words)),
                low=period / 2,
                high=period / 2,
                edge=True,
                tail=period / 2,
            )
            scale = carry_words / len(reads)
            try:
                w = simulate(
                    spec, carry_path, stimulus, corner, osdi, ("Q[0]", "SAMPLE", *ready),
                    out / f"carry{next(numbers):03d}",
                    timeout_s=None if timeout_s is None else timeout_s * scale,
                )  # fmt: skip
                if read_errors(w, stimulus, carry_expected) or not _ready_rearmed(
                    w, stimulus, ready, reserve_ps=READY_REARM_RESERVE_PS
                ):
                    return False
                edges = [stimulus.rise(k) for k in range(carry_words)]
                carry_held[period] = held_back(
                    sample_delays(w, [*edges, stimulus.stop])
                )
                return True
            except (RuntimeError, subprocess.TimeoutExpired):
                aborted.append(stimulus)
                return False

        def find_carry_period(floor: float | None) -> float | None:
            """The shortest period that walks through the first coarse carry,
            no shorter than `floor`."""
            if not carry_words or floor is None:
                return None

            def passes(values: Sequence[float]) -> list[bool]:
                return [f.result() for f in [sim_pool.submit(carry_good, v) for v in values]]

            if passes([floor])[0]:
                return floor
            hi = max(2 * floor, estimate_timing(spec, calibration=None).at(corner.name).min_period)
            for _ in range(3):
                if passes([hi])[0]:
                    break
                hi *= 2
            else:
                raise RuntimeError(
                    f"no walk through a carry read at the {corner.name} corner, "
                    f"up to a {hi:g} ps period"
                )
            return search_limit(
                passes, floor, hi, points=search_points, resolution=resolution
            )

        def find_droop() -> tuple[float, float | None]:
            # Flow-through reads are self-timed: holding CLK low leaves the
            # macro in precharge-idle (PRECHN=0) with zero bitline droop.
            if edge:
                return 0.0, None
            return sim_pool.submit(
                _droop, spec, path, corner, osdi, out / "droop", timeout_s
            ).result()

        def find_energy() -> EnergyMeasurement:
            return measure_energy(
                spec,
                corner,
                osdi,
                out / "energy",
                low=low,
                high=high,
                jobs=jobs,
                timeout_s=timeout_s,
                energy_paths=energy_paths,
                _pool=sim_pool,
            )

        def find_idle_energy() -> float:
            return measure_idle_energy(
                spec,
                corner,
                osdi,
                out / "idle_energy",
                low=low,
                high=high,
                jobs=jobs,
                timeout_s=timeout_s,
                energy_paths=energy_paths,
                _pool=sim_pool,
            )

        def find_leakage() -> float:
            return measure_leakage(
                spec,
                corner,
                osdi,
                out / "leakage",
                jobs=jobs,
                timeout_s=timeout_s,
                _pool=sim_pool,
            )

        ce_base = (
            Stimulus(
                (0, 1, 2, 3) if spec.sequential else (b, a, b, b),
                low=low,
                high=high,
                edge=edge,
                ce_reads=(1, 1, 0, 1),
            )
            if spec.chip_enable
            else None
        )
        ce_expected = (1, 0, 0, 1) if spec.sequential else (0, 1, 1, 0)

        def good_ce(stimulus: Stimulus) -> bool:
            try:
                return not read_errors(run(stimulus), stimulus, ce_expected)
            except (RuntimeError, subprocess.TimeoutExpired):
                aborted.append(stimulus)
                return False

        def many_ce(make: Callable[[float], Stimulus]) -> Callable[..., list[bool]]:
            def passes(values: Sequence[float]) -> list[bool]:
                futs = [sim_pool.submit(good_ce, make(v)) for v in values]
                return [f.result() for f in futs]

            return passes

        def find_ce_cap() -> float | None:
            if ce_base is None:
                return None

            def _measure_ce() -> float:
                w = simulate(
                    spec,
                    path,
                    ce_base,
                    corner,
                    osdi,
                    ("Q[0]", "i(vce)"),
                    out / f"run{next(numbers):03d}",
                    timeout_s=timeout_s,
                )
                errs = read_errors(w, ce_base, ce_expected)
                if errs:
                    raise RuntimeError(f"CE read failed: {errs[0]}")
                t_clk = ce_base.rise(3) if edge else ce_base.fall(3)
                t0 = t_clk - ce_base.setup - 5.0
                t1 = t_clk - 5.0
                t = w.time
                i_in = -w.traces["i(vce)"]
                inside = (t > t0) & (t < t1)
                ts = np.concatenate(([t0], t[inside], [t1]))
                is_ = np.concatenate(
                    (
                        [float(np.interp(t0, t, i_in))],
                        i_in[inside],
                        [float(np.interp(t1, t, i_in))],
                    )
                )
                q_pc = float(np.trapezoid(is_, ts))
                return max(0.0, q_pc / corner.vdd * 1000.0)

            return sim_pool.submit(_measure_ce).result()

        def find_ce_setup() -> float | None:
            if ce_base is None:
                return None
            setup_floor = -window / 2
            if many_ce(lambda s: replace(ce_base, ce_setup=s))([setup_floor])[0]:
                return setup_floor
            return search_limit(
                many_ce(lambda s: replace(ce_base, ce_setup=s)),
                setup_floor,
                ce_base.setup,
                points=search_points,
                resolution=resolution,
            )

        def find_ce_hold() -> float | None:
            if ce_base is None:
                return None
            hold_floor = -min(100.0, ce_base.setup / 2)
            ok_floor, ok_half = many_ce(lambda h: replace(ce_base, ce_hold=h))(
                [hold_floor, window / 2]
            )
            if ok_floor:
                return hold_floor
            if not ok_half:
                raise RuntimeError(f"CE hold of {window / 2:g} ps does not read")
            return search_limit(
                many_ce(lambda h: replace(ce_base, ce_hold=h)),
                hold_floor,
                window / 2,
                points=search_points,
                resolution=resolution,
            )

        rw_base = (
            Stimulus(
                (0, 1, 2),
                low=low,
                high=high,
                edge=True,
                ce_reads=(1, 1, 1),
                rewind_reads=(0, 1, 0),
            )
            if spec.sequential
            else None
        )
        rw_expected = (1, 1, 1)

        def good_rw(stimulus: Stimulus) -> bool:
            try:
                return not read_errors(run(stimulus), stimulus, rw_expected)
            except (RuntimeError, subprocess.TimeoutExpired):
                aborted.append(stimulus)
                return False

        def many_rw(make: Callable[[float], Stimulus]) -> Callable[..., list[bool]]:
            def passes(values: Sequence[float]) -> list[bool]:
                futs = [sim_pool.submit(good_rw, make(v)) for v in values]
                return [f.result() for f in futs]

            return passes

        def find_rewind_cap() -> float | None:
            if rw_base is None:
                return None

            def _measure_rw() -> float:
                w = simulate(
                    spec,
                    path,
                    rw_base,
                    corner,
                    osdi,
                    ("Q[0]", "i(vrewind)"),
                    out / f"run{next(numbers):03d}",
                    timeout_s=timeout_s,
                )
                errs = read_errors(w, rw_base, rw_expected)
                if errs:
                    raise RuntimeError(f"REWIND read failed: {errs[0]}")
                t_clk = rw_base.rise(1)
                t0 = t_clk - rw_base.setup - 5.0
                t1 = t_clk - 5.0
                t = w.time
                i_in = -w.traces["i(vrewind)"]
                inside = (t > t0) & (t < t1)
                ts = np.concatenate(([t0], t[inside], [t1]))
                is_ = np.concatenate(
                    (
                        [float(np.interp(t0, t, i_in))],
                        i_in[inside],
                        [float(np.interp(t1, t, i_in))],
                    )
                )
                q_pc = float(np.trapezoid(is_, ts))
                return max(0.0, q_pc / corner.vdd * 1000.0)

            return sim_pool.submit(_measure_rw).result()

        def find_rewind_setup() -> float | None:
            if rw_base is None:
                return None
            setup_floor = -window / 2
            if many_rw(lambda s: replace(rw_base, rewind_setup=s))([setup_floor])[0]:
                return setup_floor
            return search_limit(
                many_rw(lambda s: replace(rw_base, rewind_setup=s)),
                setup_floor,
                rw_base.setup,
                points=search_points,
                resolution=resolution,
            )

        def find_rewind_hold() -> float | None:
            if rw_base is None:
                return None
            hold_floor = -min(100.0, rw_base.setup / 2)
            ok_floor, ok_half = many_rw(lambda h: replace(rw_base, rewind_hold=h))(
                [hold_floor, window / 2]
            )
            if ok_floor:
                return hold_floor
            if not ok_half:
                raise RuntimeError(f"REWIND hold of {window / 2:g} ps does not read")
            return search_limit(
                many_rw(lambda h: replace(rw_base, rewind_hold=h)),
                hold_floor,
                window / 2,
                points=search_points,
                resolution=resolution,
            )

        max_orch = 16 if spec.sequential else (13 if spec.chip_enable else 9)
        with ThreadPoolExecutor(max_workers=max_orch) as orch:
            f_edges = orch.submit(find_edges)
            f_setup = orch.submit(find_setup)
            f_hold = orch.submit(find_hold)
            f_min_low = orch.submit(find_min_low)
            f_min_high = orch.submit(find_min_high)
            f_min_period = orch.submit(find_min_period)
            f_droop = orch.submit(find_droop)
            f_energy = orch.submit(find_energy)
            f_leakage = orch.submit(find_leakage)
            f_ce_cap = orch.submit(find_ce_cap) if spec.chip_enable else None
            f_ce_setup = orch.submit(find_ce_setup) if spec.chip_enable else None
            f_ce_hold = orch.submit(find_ce_hold) if spec.chip_enable else None
            f_rw_cap = orch.submit(find_rewind_cap) if spec.sequential else None
            f_rw_setup = orch.submit(find_rewind_setup) if spec.sequential else None
            f_rw_hold = orch.submit(find_rewind_hold) if spec.sequential else None
            f_idle = orch.submit(find_idle_energy) if spec.chip_enable else None

            edges = f_edges.result()
            setup = f_setup.result()
            hold = f_hold.result()
            min_low = f_min_low.result()
            min_high = f_min_high.result()
            min_period = f_min_period.result()
            carry_period = find_carry_period(min_period)
            if carry_period is not None and min_period is not None:
                normal_min_period = min_period
                min_period = max(min_period, carry_period)
                # The read after the carry came one period after the read that
                # carries, and started as much later as the carry still ran.
                held = carry_held.get(carry_period)
                if held is not None:
                    carry_time = carry_period + max(0.0, held)
            droop, max_low = f_droop.result()
            energy = f_energy.result()
            leakage_uw = f_leakage.result()
            ce_cap = f_ce_cap.result() if f_ce_cap is not None else None
            ce_setup = f_ce_setup.result() if f_ce_setup is not None else None
            ce_hold = f_ce_hold.result() if f_ce_hold is not None else None
            rw_cap = f_rw_cap.result() if f_rw_cap is not None else None
            rw_setup = f_rw_setup.result() if f_rw_setup is not None else None
            rw_hold = f_rw_hold.result() if f_rw_hold is not None else None
            idle_energy = f_idle.result() if f_idle is not None else None

    read_interval = None
    if spec.ce_paced:
        paced = find_read_interval(
            spec, corner, osdi, out / "paced", every=2, jobs=jobs,
            resolution=resolution, timeout_s=timeout_s, path=path,
        )  # fmt: skip
        read_interval = paced.read_interval_ps
    eff_period = min_period if min_period is not None else (min_low + min_high)
    active_power_mw = energy.read_energy_pj / eff_period * 1000.0 + leakage_uw * 1e-3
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
        read_energy_pj=round(energy.read_energy_pj, 4),
        read_energy_0_pj=round(energy.read_energy_0_pj, 4),
        read_energy_1_pj=round(energy.read_energy_1_pj, 4),
        fj_per_bit=round(energy.fj_per_bit, 3),
        clk_energy_pj=round(energy.clk_energy_pj, 4),
        idle_clk_energy_pj=None if idle_energy is None else round(idle_energy, 5),
        q_rise_energy_fj=energy.q_rise_energy_fj,
        q_fall_energy_fj=energy.q_fall_energy_fj,
        leakage_uw=round(leakage_uw, 6),
        active_power_mw=round(active_power_mw, 4),
        power_source="measured",
        ce_cap=None if ce_cap is None else round(ce_cap, 3),
        ce_setup=None if ce_setup is None else round(ce_setup, 2),
        ce_hold=None if ce_hold is None else round(ce_hold, 2),
        rewind_cap=None if rw_cap is None else round(rw_cap, 3),
        rewind_setup=None if rw_setup is None else round(rw_setup, 2),
        rewind_hold=None if rw_hold is None else round(rw_hold, 2),
        read_interval=None if read_interval is None else round(read_interval, 2),
        normal_min_period=(
            None if normal_min_period is None else round(normal_min_period, 2)
        ),
        carry_time=None if carry_time is None else round(carry_time, 2),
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
        if spec.selective_precharge:
            charged = w.crossing(net, start, middle, rising=True, level=0.8)
            check_start = charged if charged is not None else middle
        else:
            check_start = start
        crossing = w.crossing(net, check_start, end, rising=False, level=DROOP_LIMIT)
        if w.at(net, check_start) <= DROOP_LIMIT * w.vdd:
            limits.append(0.0)
        elif crossing is not None:
            limits.append(crossing - start)
        elif slope * 1e6 >= HELD_MV_PER_NS:
            limits.append(DROOP_LOW_PS + max(0.0, now - DROOP_LIMIT * w.vdd) / slope)
    return rate * 1e6, min(limits, default=None)


def _qualification_period(corners: Mapping[str, dict]) -> float:
    """Longest measured read interval before adding the Liberty margin."""
    return max(
        (
            max(
                c["min_period"] or c["min_high"] + c["min_low"],
                c.get("read_interval") or 0,
                c.get("carry_time") or 0,
            )
            for c in corners.values()
        ),
        default=3333.333,
    )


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
    path_words = (0, 1, 2) if spec.sequential else (a, b)
    path = read_path(spec, read_sites(spec), path_words, (0,))
    ep = _energy_paths(spec)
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
                    energy_paths=ep,
                )
            )
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failed[name] = str(exc)
    # The single-corner measurements are inputs to Liberty. Qualify the
    # sampling loop separately at the slowest measured read period so a
    # request for just TT cannot omit fast devices with maximum wire R.
    checks = {}
    if spec.sequential and spec.flow_through:
        from .rom_self_timed import check_self_timed

        checks = check_self_timed(
            spec,
            osdi,
            out / "self_timed",
            period=_qualification_period(measured),
            corners=corners,
            jobs=jobs,
            timeout_s=timeout_s,
            max_step=1.0,
        )
        for group in checks["groups"]:
            for case in group["cases"]:
                if not case["passed"]:
                    key = f"{case['corner']}_{case['wire_corner']}_{case['sigma']}sigma"
                    failed[key] = ", ".join(case["errors"])
    return {
        "format": REPORT_FORMAT,
        "self_timed": checks,
        **(
            {"ready_rearm_reserve_ps": READY_REARM_RESERVE_PS}
            if spec.ready_delay
            else {}
        ),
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
        "power_source": "measured",
        "corners": measured,
        "failed": failed,
    }


def circuit_digest(spec: RomDecoderSpec) -> str:
    """Identify the measured netlist and the selected controller placement.

    A macro's name only says its shape.  Programming is `read_sites`, the same
    for every image.
    """
    devices = sorted(
        (d.name, d.drain, d.gate, d.source, d.bulk, d.model, d.length, d.fins)
        for d in rom_macro_devices(spec, read_sites(spec))
    )
    digest = hashlib.sha256(repr(devices).encode())
    if spec.bitline_isolation:
        # The passive guards change pitches and coupling without adding FETs.
        digest.update(
            b"shield_shifted_weak_pre36"
            if spec.evaluation_keeper
            else b"shield_shifted"
        )
    if (spec.array.wordline_m3, spec.sample_m3) != (18, 18):
        digest.update(f"wl{spec.array.wordline_m3}_smp{spec.sample_m3}".encode())
    if spec.sequential and (
        spec.control_row.select_buffers_before_phi1
        or spec.control_row.rows != spec._sequential_control_rows[0]
    ):
        # Moving the select buffers or folding into another row changes the
        # wire loads even when the transistor netlist stays the same.
        placed = spec.control_row.placed_gates
        locations = sorted((net, gate.row, gate.column) for net, gate in placed.items())
        digest.update(repr(locations).encode())
    if spec.fold_moved:
        # So does folding an address-decoded macro's latches or controller.
        placed = spec.control_row.placed_gates
        locations = sorted((net, gate.row, gate.column) for net, gate in placed.items())
        digest.update(repr((spec.effective_latch_rows, locations)).encode())
    if spec.inset_cpp is not None:
        routing = (spec.control_x, spec.control_terminal_y, sorted(spec.channel_track_y.items()))
        digest.update(repr(routing).encode())
    return _wire_digest(digest.hexdigest())


def _wire_digest(circuit: str) -> str:
    # Refuse old reports and reports for another wire corner, even when
    # both corners picked identical transistors, strap pitch and timers.
    wires = sorted(OHM_PER_UM.items())
    return hashlib.sha256(repr((circuit, wires, rom_m3.R_DELTA)).encode()).hexdigest()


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
    if spec.sequential and spec.flow_through:
        from .rom_self_timed import require_self_timed

        checks = report.get("self_timed")
        require_self_timed(spec, checks, tuple(report["corners"]))
        if (
            spec.ready_delay
            and report.get("ready_rearm_reserve_ps") != READY_REARM_RESERVE_PS
        ):
            raise ValueError("characterize again with the READY recovery reserve")
        # A successful check with extra idle cycles cannot qualify a
        # report generated for consecutive reads at a shorter interval.
        if checks["every"] != 1 or checks["period_ps"] != _qualification_period(
            report["corners"]
        ):
            raise ValueError("self-timed check used a different read interval")
    return {
        name: CornerTiming(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in corner.items()
            }
        )
        for name, corner in report["corners"].items()
    }
