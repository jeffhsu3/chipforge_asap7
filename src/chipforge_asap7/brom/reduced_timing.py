"""Scalable reduced-netlist BSIM-CMG 107 SPICE characterization for B-ROM macros.

Mirrors :mod:`chipforge_asap7.devices.rom_timing` for the blocked-ROM compiler:
reduces an arbitrary self-timed B-ROM (from ``16x4 m1`` up through
``4096x148 m8 b2`` / ``16384x148``) to 1 watched output bit (its ``ways``
columns, readout, column mux, output latch, and optional rising-edge output
register), the full replica strip + controller + active CGEN/spine path +
pruned ``SAMPLE`` acknowledgment tree, and merged passive ``gate`` / ``leak`` /
``cap`` load devices representing every removed transistor touching a live net.

Interconnect parasitics use FasterCap-calibrated distributed 4-segment RC
ladders parameterized by :data:`BROM_WIRE_C_FF_PER_UM` (anchored to the B-ROM
FasterCap calibration coupons in ``docs/brom_extraction.md`` and ASAP7 stack
coupons) so PEX integration can snap exact coupon values in one place.

Measures across ``TT`` / ``FF`` / ``SS``:
- ``clk_q_rise``, ``clk_q_fall``, ``q_rise_slew``, ``q_fall_slew`` across
  :data:`LOADS_FF` (ASAP7 50% delay, 20%..80% slew);
- ``setup`` and ``hold`` toggling ALL address bits ``A[0..ab-1]`` (column mux,
  CGEN word-offset, block low/high spine, and dual-bank MSB) in both polarities;
- ``min_low``, ``min_high``, and ``min_period``;
- bitline ``droop`` (mV/ns) and extrapolated ``max_low``;
- full-macro scaled dynamic read energy (:func:`measure_energy`);
- Kirchhoff block-decomposed idle static DC leakage (:func:`measure_leakage`);
- charge-integral input pin capacitances (:func:`measure_input_caps`).

Emits a JSON timing report directly consumable by
:func:`chipforge_asap7.brom.package.load_timing_report` and
:func:`chipforge_asap7.brom.views.brom_macro_liberty`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np

from ..devices.spice import (
    _osdi_command_path,
    compile_bsimcmg107,
    find_default_bsimcmg107_source,
    find_default_model_card,
    translate_asap7_model,
)
from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.stack import STACK_CONDUCTORS
from .circuit import Circuit, Device
from .compiler import BromSpec
from .distribution import size_control_distribution
from .replica import ReplicaSpec, self_timed_macro_circuit
from .selector import array_height, default_selector_plan
from .views import (
    LIBERTY_LOADS_FF,
    _estimated_geometry_um,
    estimate_timing,
    normalize_corner,
)
from .wire_rc import size_wire_rc_distribution

__all__ = [
    "BROM_WIRE_C_FF_PER_UM",
    "CORNERS",
    "LOADS_FF",
    "NOMINAL_LOAD_FF",
    "OHM_PER_UM",
    "REPORT_FORMAT",
    "BromCorner",
    "CornerTiming",
    "EnergyMeasurement",
    "Load",
    "ReadPath",
    "Stimulus",
    "Waveforms",
    "build_macro_circuit",
    "characterize_brom",
    "characterize_corner",
    "circuit_digest",
    "compare_pex_timing",
    "default_osdi",
    "idle_nodesets",
    "load_report",
    "main",
    "measure_energy",
    "measure_input_caps",
    "measure_leakage",
    "read_errors",
    "read_path",
    "read_words",
    "render_deck",
    "search_limit",
    "setup_hold_address_pairs",
    "simulate",
    "wire_estimates",
    "worst_words",
]

RAILS = frozenset({"VDD", "VSS"})
#: How short of its stop time a transient may end and still count as finished.
STOP_TOLERANCE_PS = 0.05
#: Segments per distributed wire RC ladder.
LADDER = 4

#: Report format identifier.
REPORT_FORMAT = "chipforge-asap7-brom-timing/1"
#: Output loads (fF) ``CLK`` to ``Q`` and output slews are characterized at.
LOADS_FF: tuple[float, ...] = LIBERTY_LOADS_FF
#: Nominal load (fF) used for setup/hold/MPW/energy measurements.
NOMINAL_LOAD_FF = 1.0
#: Logic-level tolerance (fraction of VDD) for pass/fail read checks.
LEVEL_TOLERANCE = 0.2
#: Bitline droop observation window (ps) with ``CLK`` held low.
DROOP_LOW_PS = 2000.0
#: Bitline voltage fraction threshold used to extrapolate ``max_low``.
DROOP_LIMIT = 2.0 / 3.0
#: Bitlines falling slower than this (mV/ns) are considered held by keeper/leakage.
HELD_MV_PER_NS = 0.01

#: ngspice diagnostic when static DC operating point or transient fails.
OPERATING_POINT_FAILED = re.compile(
    r"operating point could not be simulated|Timestep too small|"
    r"tran simulation\(s\) aborted|run simulation\(s\) aborted",
    re.IGNORECASE,
)

# ── Interconnect RC constants (FasterCap 3-D BEM B-ROM coupons + ASAP7 stack) ─
#: FasterCap 3-D BEM calibrated per-layer wire capacitance (fF/um) for the
#: ASAP7 B-ROM interconnect stack.
#:
#: Calibrated to the B-ROM FasterCap stack coupons (``ASAP7 STACK_CONDUCTORS``,
#: ``k_void=3.5``; ``m2_cgen`` 36 nm pitch, ``m3_bl`` 108 nm bitline pitch,
#: ``m3_gb_riser`` 48 nm GB/spine pitch, ``m4_cgen`` 48 nm pitch, ``m5_spine``
#: 48 nm pitch, ``m6_bank`` 64 nm pitch; consistent with
#: ``docs/brom_extraction.md:128-145`` and ``brom.extraction``). P1 integration
#: can also override per-call via ``wire_cap_ff_per_um=...``.
BROM_WIRE_C_FF_PER_UM: dict[str, float] = {
    "M1": 0.1250,
    "M2": 0.1333,
    "M3": 0.1009,
    "M3_bl": 0.1009,
    "M3_gb": 0.1105,
    "M4": 0.1637,
    "M5": 0.2095,
    "M6": 0.1257,
}

_M5_WIDTH_NM = 24
_M6_WIDTH_NM = 32
_WIDTH_NM: dict[str, int] = {
    "M1": CONTACT_SIZE,
    "M2": CONTACT_SIZE,
    "M3": CONTACT_SIZE,
    "M4": M4_WIDTH,
    "M5": _M5_WIDTH_NM,
    "M6": _M6_WIDTH_NM,
}
OHM_PER_UM: dict[str, float] = {
    c.name: c.sheet_resistance_ohm * 1000.0 / _WIDTH_NM[c.name]
    for c in STACK_CONDUCTORS
    if c.name in _WIDTH_NM
}
_R_V0 = 19.38
_R_V1 = 19.53
_R_V2 = 19.53
_R_V3 = 19.53
_R_V4 = 17.00
_R_V5 = 17.00


def _git_common_root() -> Path | None:
    """Resolve the main repository parent directory even inside a git worktree."""
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return Path(common).resolve().parent
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass(frozen=True)
class BromCorner:
    """A process corner: ASAP7 model card, supply voltage, and temperature."""

    name: str
    card: str
    vdd: float
    temperature_c: float

    def model_card(self) -> Path:
        env = os.environ.get("ASAP7_MODEL_CARD")
        if env:
            p = Path(env)
            cand = p.with_name(self.card) if p.is_file() else p / self.card
            if cand.is_file():
                return cand
        default = find_default_model_card()
        if default is not None:
            cand = default.with_name(self.card)
            if cand.is_file():
                return cand
        root = _git_common_root()
        if root is not None:
            for base in (root.parent, root):
                cand = (
                    base
                    / "asap7"
                    / "asap7_pdk_r1p7"
                    / "models"
                    / "hspice"
                    / self.card
                )
                if cand.is_file():
                    return cand
        raise FileNotFoundError(
            f"no ASAP7 model card {self.card!r}: set ASAP7_MODEL_CARD"
        )


#: Supported PVT corners keyed by canonical Liberty corner name.
CORNERS: dict[str, BromCorner] = {
    "typical": BromCorner("typical", "7nm_TT_160803.pm", 0.70, 25.0),
    "fast": BromCorner("fast", "7nm_FF_160803.pm", 0.77, -40.0),
    "slow": BromCorner("slow", "7nm_SS_160803.pm", 0.63, 125.0),
}


def resolve_corner(name: str) -> BromCorner:
    """Resolve any alias (``tt``/``TT``/``typical``, etc.) to a :class:`BromCorner`."""
    return CORNERS[normalize_corner(name)]


def default_osdi(build: Path | None = None) -> Path:
    """Locate or compile ``BSIMCMG107.osdi`` (worktree-aware)."""
    env = os.environ.get("BSIMCMG107_OSDI")
    if env and Path(env).is_file():
        return Path(env).resolve()
    candidates: list[Path] = []
    if build is not None:
        candidates.append(Path(build) / "BSIMCMG107.osdi")
        candidates.append(Path(build) / "model" / "BSIMCMG107.osdi")
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "build" / "brom_timing" / "model" / "BSIMCMG107.osdi")
    common = _git_common_root()
    if common is not None:
        candidates.append(
            common / "build" / "brom_timing" / "model" / "BSIMCMG107.osdi"
        )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    source = find_default_bsimcmg107_source()
    if source is None:
        raise FileNotFoundError(
            "no BSIM-CMG 107 OSDI or source found: set BSIMCMG107_OSDI or BSIMCMG107_SOURCE"
        )
    out = (Path(build) if build is not None else repo_root / "build" / "brom_timing" / "model") / "BSIMCMG107.osdi"
    out.parent.mkdir(parents=True, exist_ok=True)
    return compile_bsimcmg107(source, out)


# ── Reduced netlist data structures & builder ─────────────────────────────────
@dataclass(frozen=True)
class Load:
    """Merged passive devices standing in for removed transistors on ``net``."""

    model: str
    length: int
    net: str
    kind: str  # "gate", "leak" (off, to rail), or "cap" (off, both ends on net)
    fins: int


@dataclass(frozen=True)
class ReadPath:
    """The active devices one read needs, plus merged passive loads for the rest."""

    devices: tuple[Device, ...]
    loads: tuple[Load, ...]
    removed: int
    watched_bits: tuple[int, ...]
    kept_blocks: tuple[int, ...]
    latch_triples: tuple[tuple[str, str, str], ...]
    sample_enables: tuple[str, ...]
    array_block_of: Mapping[str, int]
    cgen_block_of: Mapping[str, int]
    spine_block_of: Mapping[str, int]
    device_group_of: Mapping[str, str]
    circuit_name: str


def build_macro_circuit(
    spec: BromSpec,
    words: Sequence[int],
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
) -> Circuit:
    """Construct the exact self-timed B-ROM :class:`Circuit` for ``spec``."""
    if sized_controls and wire_rc_controls:
        raise ValueError("sized_controls and wire_rc_controls are mutually exclusive")
    c = self_timed_macro_circuit(spec, words, replica=replica or ReplicaSpec())
    if wire_rc_controls:
        size_wire_rc_distribution(c)
    elif sized_controls:
        size_control_distribution(c)
    return c


def read_words(spec: BromSpec) -> tuple[int, int]:
    """Two complementary furthest-block addresses toggling ALL address bits.

    ``a = 0`` (block 0, offset 0, way 0) and ``b = depth - 1`` (last block,
    offset 3, way ``ways - 1``) are bitwise complements on every address bit
    ``A[0..address_bits - 1]`` — simultaneously exercising column-mux bits,
    CGEN offset bits, low/high block spine bits, and (when ``banks == 2``)
    the top-bank MSB.
    """
    return 0, spec.depth - 1


def worst_words(
    spec: BromSpec, *, zero_word: int | None = None, watched_bit: int = 0
) -> list[int]:
    """Worst-case programming image for timing/setup/hold on ``watched_bit``.

    ``zero_word`` (defaults to ``depth - 1``) stores ``0`` on ``watched_bit``
    and every other word stores ``1`` on ``watched_bit`` (with other bits
    filled cleanly so all candidates stay active). Consequently:

    - Reading ``a = 0`` (or any word ``!= zero_word``) discharges the bitline
      through a real active candidate (``k = 15`` on block 0) -> ``Q = 1``.
    - Reading ``zero_word`` keeps the bitline high while every other block's
      selector and isolation NMOS leak on it, and its active block uses
      ``k = 7`` (offset 3 = 0, offsets 0..2 = 1) or ``k = 14`` (offset 0 = 0)
      so the CGEN path is still live (never hardwired ``k = 0``)!
    - Any single address bit violating setup or hold decodes to some address
      ``w != zero_word``, immediately flipping ``Q[watched_bit]`` from ``0``
      to ``1`` and catching the violation!
    """
    if not 0 <= watched_bit < spec.bits:
        raise ValueError(f"watched_bit {watched_bit} out of range 0..{spec.bits - 1}")
    target = (spec.depth - 1) if zero_word is None else int(zero_word)
    if not 0 <= target < spec.depth:
        raise ValueError(f"zero_word {target} out of range 0..{spec.depth - 1}")
    # Balanced 50/50 data on non-watched bits so register TG loading reflects typical ROM images.
    bg = sum((1 << b) for b in range(spec.bits) if b != watched_bit and (b % 2 == 1))
    bit_mask = 1 << watched_bit
    words = [bg | bit_mask] * spec.depth
    words[target] = bg
    return words


def setup_hold_address_pairs(spec: BromSpec) -> dict[str, tuple[int, int]]:
    """Single-bit transition pairs ``(conditioning, target)`` covering every ``A[i]``.

    Covers column-mux bits ``0..column_bits-1``, CGEN offset bits
    ``column_bits..column_bits+1``, low/high block spine bits, and the
    ``banks == 2`` bank-select MSB in both rising (``0->1``) and falling
    (``1->0``) directions.
    """
    pairs: dict[str, tuple[int, int]] = {}
    for bit in range(spec.address_bits):
        other = 1 << bit
        if other >= spec.depth:
            continue
        pairs[f"rise_b{bit}"] = (0, other)
        pairs[f"fall_b{bit}"] = (other, 0)
    return pairs


_CGEN_RE = re.compile(r"^(?:left_)?cgen_(\d+)_(?:p\d+|15)$")
_SPINE_RE = re.compile(r"^cgen_spine_(\d+)$")
_READOUT_RE = re.compile(r"^readout_(\d+)$")
_MUX_RE = re.compile(r"^output_mux(?:_lo|_hi)?_(\d+)$")
_LATCH_RE = re.compile(r"^output_latch_(\d+)$")
_REG_BIT_RE = re.compile(r"^register_(?:master|slave)_(\d+)$")
_RX_RE = re.compile(r"^sample_receiver_\w+_(\d+)$")
_JOIN_RE = re.compile(r"^sample_closed_join_(\d+)$")
_DIST_BLK_RE = re.compile(r"^distribution_(?:L?C<(\d+),\d+>|SELB<(\d+)>)_")
_CAND_BLK_RE = re.compile(r"^L?C<(\d+),(\d+)>$")
_BL_COL_RE = re.compile(r"^(?:BL|BL_BOT|BL_TOP)<(\d+)>$")
_RC_DEAD_RE = re.compile(r"^RC<\d+,(\d+)>$")
_REP_LOAD_RE = re.compile(r"^replica_candidate_load_\d+$")


def _extract_array_blocks(c: Circuit, spec: BromSpec) -> dict[str, int]:
    """Map each array selector/isolation device name to its block index."""
    # macro_circuit appends 2 devices (selector, isolation) per column in each block.
    block_of: dict[str, int] = {}
    cols = spec.columns
    arr = c.array.device_names
    idx = 0
    for d in c.devices:
        if d.name in arr:
            block_of[d.name] = idx // (2 * cols)
            idx += 1
    return block_of


def _reduce_circuit(
    spec: BromSpec,
    c: Circuit,
    addresses: Sequence[int],
    watched_bits: Sequence[int],
    *,
    keep_extra_rx: Iterable[int] = (),
    keep_all_cgen: bool = False,
    cand_cols: Iterable[int] | None = None,
) -> ReadPath:
    """Reduce a compiled self-timed B-ROM ``Circuit`` to ``addresses`` & ``watched_bits``.

    Preserves 100% electrical fidelity on every live net:
    - Merges all inactive array selectors/isolations and inactive replica strip
      devices (``gate == VSS``) into exact ``leak`` loads on ``BL*`` / ``RBL``.
    - Merges all ``replica_candidate_load_*`` dummy NMOS and dead replica
      candidate AND2 gates (``RC<*,0..14>``) into exact ``gate`` loads.
    - When ``keep_all_cgen=False`` (default for timing), keeps only the active
      block candidates driving watched columns (plus exact ``gate`` loads for
      unwatched candidates on ``SELB<b>`` and ``GB<k>``) and prunes dead
      ``GB<k>`` / ``EVH*`` / ``BLK_L*`` drivers not feeding any kept CGEN/spine
      gate. When ``keep_all_cgen=True`` (used by ``measure_energy``), keeps all
      15 candidates of the active blocks so full active-block CGEN + selector
      gate switching energy is captured directly in ``p0``.
    """
    if c.array is None or c.replica is None or c.sample_distribution is None:
        raise ValueError("reduced_timing requires a self_timed_macro_circuit")
    watched_tuple = tuple(dict.fromkeys(int(b) for b in watched_bits))
    for b in watched_tuple:
        if not 0 <= b < spec.bits:
            raise ValueError(f"watched bit {b} out of range 0..{spec.bits - 1}")
    kept_blocks = tuple(sorted({spec.decode(a)[0] for a in addresses}))
    kept_blocks_set = set(kept_blocks)
    watched_bits_set = set(watched_tuple)
    watched_cols = {
        b * spec.ways + w for b in watched_tuple for w in range(spec.ways)
    }

    by_name = {d.name: d for d in c.devices}
    group_of_dev: dict[str, str] = {}
    for gname, members in c.placement_groups:
        for m in members:
            group_of_dev[m] = gname

    # Identify which sample_distribution receiver banks stay live:
    # Always keep the replica receiver (last bank), plus any bank owning a watched bit.
    sd_banks = c.sample_distribution["banks"]
    kept_rx_indices: set[int] = {len(sd_banks) - 1, *keep_extra_rx}
    for idx, bank in enumerate(sd_banks):
        for lg in bank["latch_groups"]:
            if (m := _LATCH_RE.match(lg)) and int(m[1]) in watched_bits_set:
                kept_rx_indices.add(idx)

    # Walk the binary AND2 sample_closed_join tree bottom-up so the root
    # closure_join stays driven through the exact real tree depth.
    active_closed: set[str] = {sd_banks[i]["closed"] for i in kept_rx_indices}
    kept_join_groups: set[str] = set()
    join_rewrites: dict[str, dict[str, str]] = {}
    join_groups = sorted(
        ((int(m[1]), g, ms) for g, ms in c.placement_groups if (m := _JOIN_RE.match(g))),
        key=lambda item: item[0],
    )
    for _, gname, members in join_groups:
        in_a = by_name[members[0]].nodes[1]
        in_b = by_name[members[1]].nodes[1]
        out_net = by_name[members[4]].nodes[0]
        a_live = in_a in active_closed
        b_live = in_b in active_closed
        if a_live or b_live:
            kept_join_groups.add(gname)
            active_closed.add(out_net)
            if a_live and not b_live:
                # Tie pruned sibling input to VDD to preserve exact fanout=1 on in_a.
                join_rewrites[gname] = {in_b: "VDD"}
            elif b_live and not a_live:
                join_rewrites[gname] = {in_a: "VDD"}

    array_names = c.array.device_names
    rep_array_names = c.replica.selector.device_names
    array_block_of = _extract_array_blocks(c, spec)
    cgen_block_of: dict[str, int] = {}
    spine_block_of: dict[str, int] = {}
    dead_replica_cgen_groups: set[str] = set()
    for gname, members in c.placement_groups:
        if m := _CGEN_RE.match(gname):
            blk = int(m[1])
            for dev_name in members:
                cgen_block_of[dev_name] = blk
        elif m := _SPINE_RE.match(gname):
            blk = int(m[1])
            for dev_name in members:
                spine_block_of[dev_name] = blk
        elif gname.startswith("replica_") and len(members) == 6:
            # Dead replica candidate AND2 driving RC<last,0..14> (unconnected outputs).
            out_net = by_name[members[4]].nodes[0]
            if (rm := _RC_DEAD_RE.match(out_net)) and int(rm[1]) != 15:
                dead_replica_cgen_groups.add(gname)

    # Determine which active candidate nets (C<b,k> / LC<b,k>) drive kept selectors
    # (or explicit `cand_cols`, so p0 and p1 in measure_energy share identical CGEN).
    active_cand_cols = watched_cols if cand_cols is None else (watched_cols | set(cand_cols))
    active_cands: set[str] = set()
    for d in c.devices:
        if d.name in array_names:
            bl_m = _BL_COL_RE.match(d.nodes[0])
            if bl_m is None or int(bl_m[1]) not in active_cand_cols:
                continue
            gate = d.nodes[1]
            cm = _CAND_BLK_RE.match(gate)
            if cm is not None and int(cm[1]) in kept_blocks_set:
                active_cands.add(gate)

    # For keep_all_cgen=False, keep only the half-pair NOR2 (4T) or INV (2T)
    # whose output net is in active_cands.
    kept_cgen_devs: set[str] = set()
    if not keep_all_cgen:
        for gname, members in c.placement_groups:
            if not (m := _CGEN_RE.match(gname)):
                continue
            if int(m[1]) not in kept_blocks_set:
                continue
            if len(members) == 8:
                # Dual-NOR2 pair: ms[0..3] drives cl (ms[1].nodes[0]), ms[4..7] drives cr (ms[5].nodes[0]).
                if by_name[members[1]].nodes[0] in active_cands:
                    kept_cgen_devs.update(members[:4])
                if by_name[members[5]].nodes[0] in active_cands:
                    kept_cgen_devs.update(members[4:])
            else:
                if by_name[members[0]].nodes[0] in active_cands:
                    kept_cgen_devs.update(members)

    # Identify live GB<k>, EVH*, BLK_L* nets needed by kept CGEN & kept spine NANDs.
    needed_gb: set[str] = set()
    needed_predec: set[str] = set()
    for gname, members in c.placement_groups:
        if (m := _SPINE_RE.match(gname)) and int(m[1]) in kept_blocks_set:
            for dev_name in members:
                needed_predec.add(by_name[dev_name].nodes[1])
        elif (m := _CGEN_RE.match(gname)) and int(m[1]) in kept_blocks_set:
            for dev_name in members:
                if keep_all_cgen or dev_name in kept_cgen_devs:
                    g = by_name[dev_name].nodes[1]
                    if g.startswith("GB<"):
                        needed_gb.add(g)
    # GB<9> is driven by INV(GB<6>); keep GB<6> whenever GB<9> is needed!
    if "GB<9>" in needed_gb:
        needed_gb.add("GB<6>")

    # Map logic_units driving dead GB<k> / EVH* / BLK_L* so they prune cleanly.
    dead_unneeded_devs: set[str] = set()
    if not keep_all_cgen:
        for _kind, members in c.logic_units:
            if any(dev_name in group_of_dev for dev_name in members):
                continue
            out_nets = {by_name[dev_name].nodes[0] for dev_name in members}
            gb_outs = {n for n in out_nets if n.startswith("GB<")}
            if gb_outs and not (gb_outs & needed_gb):
                dead_unneeded_devs.update(members)
                continue
            pre_outs = {
                n for n in out_nets if n.startswith(("EVH<", "EVH_BOT<", "EVH_TOP<", "BLK_L<"))
            }
            if pre_outs and not (pre_outs & needed_predec):
                dead_unneeded_devs.update(members)

    def keep_device(d: Device) -> bool:
        if d.name in array_names:
            bl_m = _BL_COL_RE.match(d.nodes[0])
            if bl_m is None or int(bl_m[1]) not in watched_cols:
                return False
            gate = d.nodes[1]
            if gate == "VSS":
                return False
            cm = _CAND_BLK_RE.match(gate)
            return cm is not None and int(cm[1]) in kept_blocks_set

        if d.name in rep_array_names:
            # Keep only the single live replica selector (gate == RC<last,15>);
            # all grounded-gate replica selectors/isos merge into exact RBL leak load!
            return d.nodes[1] != "VSS"

        if d.name in dead_unneeded_devs:
            return False

        gname = group_of_dev.get(d.name)
        if gname is None:
            return True
        if gname in dead_replica_cgen_groups or _REP_LOAD_RE.match(gname):
            return False
        if m := _CGEN_RE.match(gname):
            if int(m[1]) not in kept_blocks_set:
                return False
            return True if keep_all_cgen else (d.name in kept_cgen_devs)
        if m := _SPINE_RE.match(gname):
            return int(m[1]) in kept_blocks_set
        if m := _READOUT_RE.match(gname):
            return int(m[1]) in watched_cols
        if m := _MUX_RE.match(gname):
            return int(m[1]) in watched_bits_set
        if m := _LATCH_RE.match(gname):
            return int(m[1]) in watched_bits_set
        if m := _REG_BIT_RE.match(gname):
            return int(m[1]) in watched_bits_set
        if m := _RX_RE.match(gname):
            return int(m[1]) in kept_rx_indices
        if _JOIN_RE.match(gname):
            return gname in kept_join_groups
        if m := _DIST_BLK_RE.match(gname):
            blk = int(m[1] if m[1] is not None else m[2])
            if blk not in kept_blocks_set:
                return False
            if not keep_all_cgen:
                # Prune candidate distribution buffers for un-watched candidates.
                parts = gname.split("_", 2)
                if len(parts) >= 2 and parts[1].startswith(("C<", "LC<")):
                    return parts[1] in active_cands
            return True
        return True

    kept_list: list[Device] = []
    removed_list: list[Device] = []
    for d in c.devices:
        if keep_device(d):
            gname = group_of_dev.get(d.name)
            if gname in join_rewrites:
                rw = join_rewrites[gname]
                d = replace(d, nodes=tuple(rw.get(n, n) for n in d.nodes))
            kept_list.append(d)
        else:
            removed_list.append(d)

    live_nets = {n for d in kept_list for n in d.nodes[:3]} - RAILS
    load_fins: Counter[tuple[str, int, str, str]] = Counter()
    for d in removed_list:
        drain, gate, source, _ = d.nodes
        total_fins = d.spec.total_fins
        model = d.spec.model
        length = d.spec.gate_length
        if gate in live_nets:
            if drain not in RAILS and source not in RAILS:
                # Pass-gate / transmission-gate transistor: split channel bias
                # 50/50 across VSS/VDD to reflect balanced data instead of 100% inversion.
                lo_fins = total_fins // 2
                hi_fins = total_fins - lo_fins
                if lo_fins:
                    load_fins[model, length, gate, "gate_lo"] += lo_fins
                if hi_fins:
                    load_fins[model, length, gate, "gate_hi"] += hi_fins
            else:
                load_fins[model, length, gate, "gate"] += total_fins
        for net, other in ((drain, source), (source, drain)):
            if net in live_nets:
                kind = "leak" if other in RAILS else "cap"
                load_fins[model, length, net, kind] += total_fins

    loads = tuple(
        Load(model, length, net, kind, count)
        for (model, length, net, kind), count in sorted(load_fins.items())
    )

    kept_names = {d.name for d in kept_list}
    latch_triples: list[tuple[str, str, str]] = []
    for gname, members in c.placement_groups:
        if len(members) == 8 and all(m in kept_names for m in members):
            storage = by_name[members[0]].nodes[0]
            qb = by_name[members[2]].nodes[0]
            q = by_name[members[4]].nodes[0]
            latch_triples.append((storage, qb, q))

    sample_enables = tuple(sd_banks[i]["enable"] for i in sorted(kept_rx_indices))
    kept_group_of = {
        d.name: group_of_dev[d.name] for d in kept_list if d.name in group_of_dev
    }
    return ReadPath(
        devices=tuple(kept_list),
        loads=loads,
        removed=len(removed_list),
        watched_bits=watched_tuple,
        kept_blocks=kept_blocks,
        latch_triples=tuple(latch_triples),
        sample_enables=sample_enables,
        array_block_of={k: v for k, v in array_block_of.items() if k in kept_names},
        cgen_block_of={k: v for k, v in cgen_block_of.items() if k in kept_names},
        spine_block_of={k: v for k, v in spine_block_of.items() if k in kept_names},
        device_group_of=kept_group_of,
        circuit_name=c.name,
    )


def read_path(
    spec: BromSpec,
    words: Sequence[int],
    addresses: Sequence[int],
    watched_bits: Sequence[int] = (0,),
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    circuit: Circuit | None = None,
) -> ReadPath:
    """Build (or reuse) a self-timed B-ROM and reduce it to ``addresses`` & ``watched_bits``."""
    c = (
        circuit
        if circuit is not None
        else build_macro_circuit(
            spec,
            words,
            replica=replica,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
    )
    return _reduce_circuit(spec, c, addresses, watched_bits)


# ── FasterCap-calibrated distributed wire RC ladders ─────────────────────────
def _stack_rc(
    segments: Iterable[tuple[str, float]],
    cap_table: Mapping[str, float],
    *,
    extra_ohms: float = 0.0,
    extra_ff: float = 0.0,
) -> tuple[float, float]:
    """Total resistance (ohms) and FasterCap-calibrated capacitance (fF)."""
    ohms = extra_ohms
    ff = extra_ff
    for layer, um in segments:
        r_layer = "M3" if layer in ("M3_bl", "M3_gb") else layer
        ohms += OHM_PER_UM[r_layer] * um
        ff += cap_table.get(layer, cap_table[r_layer]) * um
    return ohms, ff


def wire_estimates(
    spec: BromSpec,
    *,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
) -> dict[str, tuple[float, float]]:
    """Estimated ``(ohms, ff)`` per net-name regex for a dense B-ROM macro.

    Uses :data:`BROM_WIRE_C_FF_PER_UM` (or caller-supplied ``wire_cap_ff_per_um``
    override from ``brom.extraction``) and ASAP7 conductor sheet/via resistances
    (:data:`OHM_PER_UM`, ``_R_V0.._R_V5``).
    """
    cap_table = dict(BROM_WIRE_C_FF_PER_UM)
    if wire_cap_ff_per_um is not None:
        cap_table.update(wire_cap_ff_per_um)
    rep = replica or ReplicaSpec()
    plan = default_selector_plan(spec.fins, spec.vt)
    bl_blocks = spec.replica_blocks
    top_blocks = spec.top_blocks
    bl_bot_um = array_height(plan, bl_blocks) / 1000.0
    bl_top_um = array_height(plan, top_blocks) / 1000.0
    rep_bl_um = array_height(plan, bl_blocks + rep.extra_blocks) / 1000.0
    left_um = spec.left_columns * plan.width / 1000.0
    right_um = (spec.columns - spec.left_columns) * plan.width / 1000.0
    half_um = spec.half_columns * plan.width / 1000.0
    bank_w_um, bank_h_um, _, _, _ = _estimated_geometry_um(
        spec,
        self_timed=True,
        registered_output=spec.registered_output,
        replica_share=rep.share,
        extra_blocks=rep.extra_blocks,
    )
    # On banks == 1 the periphery sits at the bottom macro edge; on banks == 2
    # external pins escape vertically across the bottom half-array on M5.
    pin_ext_um = (bl_bot_um if spec.banks == 2 else 0.0) + 0.55
    cgen_lane_um = 3.2 if spec.left_columns > 0 else 1.8

    out: dict[str, tuple[float, float]] = {}

    # 1. Bitlines (vertical M3 at 108 nm pitch + bank entry stub + V0..V2 vias).
    bl_via_r = 2 * (_R_V0 + _R_V1 + _R_V2)
    if spec.banks == 2:
        out[r"BL_BOT<\d+>"] = _stack_rc(
            (("M3_bl", bl_bot_um), ("M2", 0.35), ("M3", 0.35)),
            cap_table,
            extra_ohms=bl_via_r + 20.0,
        )
        out[r"BL_TOP<\d+>"] = _stack_rc(
            (("M3_bl", bl_top_um), ("M2", 0.35), ("M3", 0.35)),
            cap_table,
            extra_ohms=bl_via_r + 20.0,
        )
    else:
        out[r"BL<\d+>"] = _stack_rc(
            (("M3_bl", bl_bot_um), ("M2", 0.35), ("M3", 0.35)),
            cap_table,
            extra_ohms=bl_via_r + 20.0,
        )
    out[r"RBL"] = _stack_rc(
        (("M3_bl", rep_bl_um), ("M2", 0.35), ("M3", 0.35)),
        cap_table,
        extra_ohms=bl_via_r + 20.0,
    )

    # 2. Candidate rails C<b,k> (right half) and LC<b,k> (left half): exact
    # layer (M2 for k=0..7, M4 for k=8..15) from SelectorPlan.tracks[k].
    m2_ks = "|".join(str(k) for k in range(1, 16) if plan.tracks[k][0] == "M2")
    m4_ks = "|".join(str(k) for k in range(1, 16) if plan.tracks[k][0] == "M4")
    cand_via_m2 = 2 * (_R_V0 + _R_V1) + _R_V2
    cand_via_m4 = 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3)
    if m2_ks:
        out[rf"C<\d+,({m2_ks})>"] = _stack_rc(
            (("M2", right_um), ("M4", 0.60)),
            cap_table,
            extra_ohms=cand_via_m2,
        )
        if spec.left_columns > 0:
            out[rf"LC<\d+,({m2_ks})>"] = _stack_rc(
                (("M2", left_um), ("M4", 0.60)),
                cap_table,
                extra_ohms=cand_via_m2,
            )
    if m4_ks:
        out[rf"C<\d+,({m4_ks})>"] = _stack_rc(
            (("M4", right_um), ("M3", 0.45)),
            cap_table,
            extra_ohms=cand_via_m4,
        )
        if spec.left_columns > 0:
            out[rf"LC<\d+,({m4_ks})>"] = _stack_rc(
                (("M4", left_um), ("M3", 0.45)),
                cap_table,
                extra_ohms=cand_via_m4,
            )
    # Replica candidate RC<last,15> carries half_columns loads on M4 + local stub.
    out[r"RC<\d+,15>"] = _stack_rc(
        (("M4", half_um), ("M3", 0.45)),
        cap_table,
        extra_ohms=cand_via_m4,
    )

    # 3. Vertical spine risers: GB<1..14>, EVH*, BLK_L*, and horizontal SELB<b>.
    riser_um = bl_bot_um
    out[r"GB<\d+>"] = _stack_rc(
        (("M3_gb", riser_um), ("M4", 0.90)),
        cap_table,
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3),
    )
    out[r"EVH(?:_BOT|_TOP)?<\d+>|BLK_L<\d+>"] = _stack_rc(
        (("M5", riser_um), ("M3", 0.50), ("M4", 0.60)),
        cap_table,
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3 + _R_V4),
    )
    out[r"SELB<\d+>"] = _stack_rc(
        (("M4", cgen_lane_um), ("M2", 0.50)),
        cap_table,
        extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3),
    )

    # 4. Global periphery control trunks across the central/bottom bank.
    # Calibrated to dense_macro_layout M6 horizontal trunks + parallel vertical
    # M5->M1 per-column / per-receiver tap drops (verified against KPEX+FasterCap).
    ctrl_via = 2 * (_R_V0 + _R_V1 + _R_V2 + _R_V3)
    m6_via = ctrl_via + 2 * (_R_V4 + _R_V5)
    per_bit_drop_ff = (
        0.14 * cap_table["M1"]
        + 0.20 * cap_table["M2"]
        + 0.48 * cap_table["M3"]
        + 0.35 * cap_table["M4"]
        + 0.30 * cap_table["M5"]
    )
    per_col_prechn_ff = (
        0.08 * cap_table["M1"]
        + 0.10 * cap_table["M2"]
        + 0.50 * cap_table["M3"]
        + 0.20 * cap_table["M4"]
        + 0.22 * cap_table["M5"]
    )
    n_sample_rx = max(1, ceil(spec.bits / rep.share))
    out[r"PRECHN"] = _stack_rc(
        (("M6", 0.65 * bank_w_um), ("M5", 0.50), ("M4", 0.40), ("M3", 0.40)),
        cap_table,
        extra_ohms=m6_via + 60.0,
        extra_ff=(
            0.35 * bank_w_um * cap_table["M6"]
            + spec.banks * spec.columns * per_col_prechn_ff
            + 1.50
        ),
    )
    out[r"EVAL(?:_BOT|_TOP)?"] = _stack_rc(
        (("M4", 0.5 * bank_w_um), ("M3", bank_h_um * 0.3)),
        cap_table,
        extra_ohms=ctrl_via + 20.0,
    )
    out[r"SAMPLE"] = _stack_rc(
        (("M6", 0.60 * bank_w_um), ("M5", 0.45), ("M4", 0.35), ("M3", 0.35)),
        cap_table,
        extra_ohms=m6_via + 40.0,
        extra_ff=(
            0.40 * bank_w_um * cap_table["M6"]
            + n_sample_rx * per_bit_drop_ff
            + 0.25
        ),
    )
    out[r"CSEL(?:_B|_H)?<\d+>"] = _stack_rc(
        (("M4", (0.55 if spec.banks == 2 else 1.0) * bank_w_um), ("M3", 0.50)),
        cap_table,
        extra_ohms=ctrl_via + 20.0,
    )
    out[r"PRECHN_FAR|READ_READY|SAMPLE_CLOSED|CANDIDATE_BUSY"] = _stack_rc(
        (("M4", 0.45 * bank_w_um), ("M3", 0.40)),
        cap_table,
        extra_ohms=ctrl_via,
    )

    # 5. Output register clock & interlock rails (if registered_output).
    if spec.registered_output:
        # Center-driven M6 horizontal trunk (~0.55 * reg_span_um series path,
        # ~0.95 * reg_span_um total M6 capacitance) + per-bit vertical M5->M1 drops.
        # Tiny 1-2 bit pilot macros pack the register controller (~2.0 um) and
        # output latches (~0.6 um/bit) adjacently on one row rather than spanning
        # the 10 um minimum bank width floor.
        reg_span_um = (
            min(bank_w_um, 2.0 + 0.6 * spec.bits) if spec.bits <= 2 else bank_w_um
        )
        out[r"REG_(?:M|MB|S|SB)"] = _stack_rc(
            (("M6", 0.55 * reg_span_um), ("M5", 0.35), ("M4", 0.35), ("M3", 0.30)),
            cap_table,
            extra_ohms=m6_via + 40.0,
            extra_ff=(
                0.40 * reg_span_um * cap_table["M6"]
                + spec.bits * per_bit_drop_ff
                + 0.25
            ),
        )
        # Local M3..M5 register clock-interlock hops.
        out[r"REG_(?:CLKB|M_OFF|M_CLOSED|S_OFF|S_CLOSED)"] = _stack_rc(
            (("M5", 0.45), ("M4", 0.40), ("M3", 0.45)),
            cap_table,
            extra_ohms=2 * (_R_V0 + _R_V1 + _R_V2),
            extra_ff=0.06,
        )

    # 6. Top-level macro pins (M5 vertical pin escape + local M3/M4 entry).
    pin_via = _R_V4 + _R_V3 + _R_V2 + _R_V1 + _R_V0
    out[r"CLK"] = _stack_rc(
        (("M5", pin_ext_um + 0.50), ("M4", 0.45), ("M3", 0.60)),
        cap_table,
        extra_ohms=pin_via,
        extra_ff=0.12,
    )
    out[r"RESETN|A\[\d+\]"] = _stack_rc(
        (("M5", pin_ext_um + 0.40), ("M4", 0.30), ("M3", 0.40)),
        cap_table,
        extra_ohms=pin_via,
        extra_ff=0.08,
    )
    out[r"Q\[\d+\]"] = _stack_rc(
        (("M5", pin_ext_um), ("M3", 0.30)),
        cap_table,
        extra_ohms=pin_via - _R_V4,
        extra_ff=0.08,
    )
    return out


def _along(spec: BromSpec, path: ReadPath, d: Device, net: str) -> float:
    """Fractional distance along ``net``'s RC ladder from driver (0.0) to far end (1.0)."""
    gname = path.device_group_of.get(d.name, "")
    if net.startswith(("BL<", "BL_BOT<", "BL_TOP<")):
        if d.name in path.array_block_of:
            blk = path.array_block_of[d.name]
            if spec.banks == 2:
                if blk < spec.bottom_blocks:
                    # Bottom bank extends downward from center periphery: block 0 furthest or bot_blocks-1 furthest.
                    return (spec.bottom_blocks - blk) / spec.bottom_blocks
                return (blk - spec.bottom_blocks + 1) / max(spec.top_blocks, 1)
            return (blk + 1) / max(spec.blocks, 1)
        return 0.0
    if net == "RBL":
        return 0.0 if gname == "replica_readout" else 1.0
    if net.startswith(("C<", "LC<")):
        if d.name in path.cgen_block_of:
            return 0.0
        # Array selector gate at column col: distance outward from central CGEN lane.
        bl_m = _BL_COL_RE.match(d.nodes[0])
        if bl_m is not None:
            col = int(bl_m[1])
            left = spec.left_columns
            if left and col < left:
                return (left - col) / left
            right = max(spec.columns - left, 1)
            return (col - left + 1) / right
        return 0.5
    if net.startswith("RC<"):
        if gname.startswith("replica_candidate_load_"):
            return 0.5
        return 1.0 if d.nodes[0] == "RBL" else 0.0
    if net.startswith(("GB<", "EVH", "BLK_L<")):
        if d.name in path.cgen_block_of:
            blk = path.cgen_block_of[d.name]
        elif d.name in path.spine_block_of:
            blk = path.spine_block_of[d.name]
        else:
            return 0.0
        if spec.banks == 2:
            if blk < spec.bottom_blocks:
                return (spec.bottom_blocks - blk) / spec.bottom_blocks
            return (blk - spec.bottom_blocks + 1) / max(spec.top_blocks, 1)
        return (blk + 1) / max(spec.blocks, 1)
    if net == "PRECHN":
        if gname.startswith("controller_"):
            return 0.0
        if gname.startswith("replica_"):
            return 1.0
        return 0.5
    if net == "SAMPLE":
        if gname.startswith("controller_"):
            return 0.0
        return 1.0 if gname.startswith("sample_receiver_") else 0.5
    if net in ("REG_M", "REG_MB", "REG_S", "REG_SB"):
        if gname in (
            "register_master_enable",
            "register_master_complement",
            "register_slave_enable",
            "register_slave_complement",
        ):
            return 0.0
        if gname in (
            "register_master_off",
            "register_master_closed",
            "register_slave_off",
            "register_slave_closed",
        ):
            return 1.0
        return 0.5
    if net in ("CLK", "RESETN") or net.startswith("A["):
        return 1.0
    if net.startswith("Q["):
        return 0.0
    return 1.0 if d.nodes[1] == net else 0.0


def _node(net: str, step: int) -> str:
    return net if step == 0 else f"{net}@{step}"


def _ladders(
    spec: BromSpec,
    path: ReadPath,
    *,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
) -> tuple[list[tuple[str, str, str, str]], tuple[Device, ...], list[Load]]:
    """Insert 4-segment distributed RC ladders onto long B-ROM nets."""
    wires = {
        re.compile(rf"^(?:{k})$"): v
        for k, v in wire_estimates(
            spec, replica=replica, wire_cap_ff_per_um=wire_cap_ff_per_um
        ).items()
    }
    nets = {n for d in path.devices for n in d.nodes[:3]} - RAILS
    wired: dict[str, tuple[float, float]] = {}
    for net in sorted(nets):
        for pat, rc in wires.items():
            if pat.match(net):
                wired[net] = rc
                break

    # On banks == 2, vertical GB<*> and BLK_L<*> risers branch into both bottom
    # and top half-arrays from the central bank.
    split_nets = (
        {net for net in wired if net.startswith(("GB<", "BLK_L<"))}
        if spec.banks == 2
        else set()
    )

    rc_lines: list[tuple[str, str, str, str]] = []
    for i, (net, (ohms, ff)) in enumerate(wired.items()):
        for step in range(LADDER):
            near, far = _node(net, step), _node(net, step + 1)
            rc_lines.append((f"RW{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
            rc_lines.append((f"CW{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
        if net in split_nets:
            for step in range(LADDER):
                near = net if step == 0 else f"{net}@T{step}"
                far = f"{net}@T{step + 1}"
                rc_lines.append((f"RWT{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
                rc_lines.append((f"CWT{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))

    def is_top_blk(d: Device) -> bool:
        if spec.banks != 2:
            return False
        blk = path.cgen_block_of.get(d.name, path.spine_block_of.get(d.name, -1))
        return blk >= spec.bottom_blocks

    def moved(d: Device) -> Device:
        top = is_top_blk(d)

        def at(net: str) -> str:
            if net not in wired:
                return net
            step = round(_along(spec, path, d, net) * LADDER)
            if top and net in split_nets:
                return net if step == 0 else f"{net}@T{step}"
            return _node(net, step)

        drain, gate, source, bulk = d.nodes
        return replace(d, nodes=(at(drain), at(gate), at(source), bulk))

    loads: list[Load] = []
    for load in path.loads:
        if load.net not in wired:
            loads.append(load)
            continue
        if load.net in split_nets:
            bot_fins = load.fins // 2
            top_fins = load.fins - bot_fins
            for branch_fins, is_top in ((bot_fins, False), (top_fins, True)):
                share, rest = divmod(branch_fins, LADDER)
                for step in range(LADDER):
                    fins = share + (step < rest)
                    if fins:
                        node = (
                            f"{load.net}@T{step + 1}"
                            if is_top
                            else _node(load.net, step + 1)
                        )
                        loads.append(replace(load, net=node, fins=fins))
            continue
        share, rest = divmod(load.fins, LADDER)
        for step in range(LADDER):
            fins = share + (step < rest)
            if fins:
                loads.append(replace(load, net=_node(load.net, step + 1), fins=fins))

    return rc_lines, tuple(moved(d) for d in path.devices), loads


def _pex_ladders(
    spec: BromSpec,
    path: ReadPath,
    parasitics: Mapping[str, Any],
) -> tuple[list[tuple[str, str, str, str]], tuple[Device, ...], list[Load]]:
    """Insert 4-segment distributed RC ladders from KPEX+FasterCap ``parasitics``.

    Uses each net's extracted ``(r_eff_ohm, c_pex_ff)`` (and per-bank
    ``r_bot_ohm/c_bot_ff``, ``r_top_ohm/c_top_ff`` on dual-bank split risers).
    Bidirectional transmission-gate pass nets (latch storage, ``SAMPLED<*>``,
    ``REG_DATA<*>``) receive lumped shunt capacitance to ``VSS`` so pass-gate
    loops stay electrically intact.
    """
    nets = {n for d in path.devices for n in d.nodes[:3]} - RAILS
    tg_nets = {storage for storage, _, _ in path.latch_triples}
    for net in nets:
        if net.startswith(("SAMPLED<", "REG_DATA<")):
            tg_nets.add(net)

    wired: dict[str, Any] = {}
    shunt: dict[str, float] = {}
    for net in sorted(nets):
        p = parasitics.get(net)
        if p is None:
            continue
        r_val = float(p.r_eff_ohm)
        c_val = float(p.c_pex_ff)
        if r_val <= 0.0 and c_val <= 0.0:
            continue
        if net in tg_nets and not net.startswith("Q["):
            shunt[net] = max(c_val, 1e-4)
        else:
            wired[net] = p

    split_nets = (
        {net for net in wired if net.startswith(("GB<", "BLK_L<"))}
        if spec.banks == 2
        else set()
    )

    rc_lines: list[tuple[str, str, str, str]] = []
    for i, (net, p) in enumerate(wired.items()):
        ohms = max(float(p.r_eff_ohm), 1e-3)
        ff = max(float(p.c_pex_ff), 1e-4)
        if (
            net in split_nets
            and p.r_bot_ohm
            and p.r_top_ohm
            and p.c_bot_ff
            and p.c_top_ff
        ):
            r_b, c_b = max(float(p.r_bot_ohm), 1e-3), max(float(p.c_bot_ff), 1e-4)
            r_t, c_t = max(float(p.r_top_ohm), 1e-3), max(float(p.c_top_ff), 1e-4)
            for step in range(LADDER):
                near, far = _node(net, step), _node(net, step + 1)
                rc_lines.append((f"RW{i}_{step}", near, far, f"{r_b / LADDER:.3f}"))
                rc_lines.append((f"CW{i}_{step}", far, "VSS", f"{c_b / LADDER:.4f}f"))
            for step in range(LADDER):
                near = net if step == 0 else f"{net}@T{step}"
                far = f"{net}@T{step + 1}"
                rc_lines.append((f"RWT{i}_{step}", near, far, f"{r_t / LADDER:.3f}"))
                rc_lines.append((f"CWT{i}_{step}", far, "VSS", f"{c_t / LADDER:.4f}f"))
        else:
            for step in range(LADDER):
                near, far = _node(net, step), _node(net, step + 1)
                rc_lines.append((f"RW{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
                rc_lines.append((f"CW{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
            if net in split_nets:
                for step in range(LADDER):
                    near = net if step == 0 else f"{net}@T{step}"
                    far = f"{net}@T{step + 1}"
                    rc_lines.append((f"RWT{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
                    rc_lines.append((f"CWT{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
    for j, (net, c_ff) in enumerate(sorted(shunt.items())):
        rc_lines.append((f"CWS{j}", net, "VSS", f"{c_ff:.4f}f"))

    def is_top_blk(d: Device) -> bool:
        if spec.banks != 2:
            return False
        blk = path.cgen_block_of.get(d.name, path.spine_block_of.get(d.name, -1))
        return blk >= spec.bottom_blocks

    def moved(d: Device) -> Device:
        top = is_top_blk(d)

        def at(net: str) -> str:
            if net not in wired:
                return net
            step = round(_along(spec, path, d, net) * LADDER)
            if top and net in split_nets:
                return net if step == 0 else f"{net}@T{step}"
            return _node(net, step)

        drain, gate, source, bulk = d.nodes
        return replace(d, nodes=(at(drain), at(gate), at(source), bulk))

    loads: list[Load] = []
    for load in path.loads:
        if load.net not in wired:
            loads.append(load)
            continue
        if load.net in split_nets:
            bot_fins = load.fins // 2
            top_fins = load.fins - bot_fins
            for branch_fins, is_top in ((bot_fins, False), (top_fins, True)):
                share, rest = divmod(branch_fins, LADDER)
                for step in range(LADDER):
                    fins = share + (step < rest)
                    if fins:
                        node = (
                            f"{load.net}@T{step + 1}"
                            if is_top
                            else _node(load.net, step + 1)
                        )
                        loads.append(replace(load, net=node, fins=fins))
            continue
        share, rest = divmod(load.fins, LADDER)
        for step in range(LADDER):
            fins = share + (step < rest)
            if fins:
                loads.append(replace(load, net=_node(load.net, step + 1), fins=fins))

    return rc_lines, tuple(moved(d) for d in path.devices), loads


# ── Deterministic Boolean DC idle nodesets on the reduced netlist ─────────────
def idle_nodesets(
    spec: BromSpec,
    path: ReadPath,
    *,
    resetn_init: int = 0,
    addr_init: int = 0,
    q_init: int = 0,
) -> dict[str, int]:
    """Compute a legal, contention-free idle-state Boolean guess for every live net.

    Runs on the reduced ``ReadPath`` (hundreds of devices, <2 ms even for
    ``16384x148`` macros).
    """
    fixed: dict[str, int] = {
        "VDD": 1,
        "VSS": 0,
        "CLK": 1,
        "RESETN": int(bool(resetn_init)),
        **{f"A[{i}]": (addr_init >> i) & 1 for i in range(spec.address_bits)},
    }
    values: dict[str, int] = dict(fixed)
    q_bit = int(bool(q_init))
    for storage, qb, q in path.latch_triples:
        values[storage] = q_bit
        values[qb] = 1 - q_bit
        values[q] = q_bit

    terminals = {n for d in path.devices for n in d.nodes[:3]}
    controls = {"PRECHN", "SAMPLE", "REG_M", "REG_S", *path.sample_enables}
    complements: list[tuple[str, str]] = []
    pmos_by_out_gate = {
        (d.nodes[0], d.nodes[1])
        for d in path.devices
        if d.spec.flavor == "p" and d.nodes[2] == "VDD"
    }
    for d in path.devices:
        out, gate, source, _ = d.nodes
        if (
            d.spec.flavor == "n"
            and source == "VSS"
            and gate in (controls | fixed.keys())
            and (out, gate) in pmos_by_out_gate
        ):
            complements.append((gate, out))

    for _ in range(200):
        for gate, out in complements:
            if gate in values:
                values[out] = 1 - values[gate]
        parent = {n: n for n in terminals}

        def root(n: str, parent: dict[str, str] = parent) -> str:
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for d in path.devices:
            drain, gate, source, _ = d.nodes
            if values.get(gate) == (0 if d.spec.flavor == "p" else 1):
                parent[root(drain)] = root(source)
        driven: dict[str, set[int]] = {}
        for net, val in fixed.items():
            if net in parent:
                driven.setdefault(root(net), set()).add(val)
        new = dict(values)
        for net in terminals:
            levels = driven.get(root(net), set())
            if len(levels) == 1:
                new[net] = next(iter(levels))
        new.update(fixed)
        if new == values:
            break
        values = new
    return {k: v for k, v in values.items() if k not in RAILS}


# ── Stimulus & deck rendering ─────────────────────────────────────────────────
@dataclass(frozen=True)
class Stimulus:
    """Self-timed B-ROM read sequence; all times in ps.

    ``CLK`` idles high (precharge). Each read ``k`` pulls ``CLK`` low at
    ``fall(k)`` for ``low`` ps (triggering internal replica-timed evaluation and
    ``SAMPLE``), then rises at ``rise(k)`` for ``high`` ps (launching ``Q`` on
    ``registered_output=True`` and completing precharge recovery).

    ``setup`` / ``hold`` move the address transitions around ``fall(k)``:
    - ``A`` transitions to ``reads[k]`` at ``fall(k) + slew/2 - setup - slew/2``.
    - When ``hold`` is given, ``A`` transitions to its bitwise complement
      ``mask ^ reads[k]`` at ``fall(k) + slew/2 + hold - slew/2``.
    """

    reads: tuple[int, ...]
    low: float = 600.0
    high: float = 600.0
    setup: float = 200.0
    hold: float | None = None
    slew: float = 5.0
    load_ff: float = NOMINAL_LOAD_FF
    max_step: float = 1.0
    tail: float = 0.0
    startup_offset: float = 0.0
    startup_ramp: float = 0.0

    @property
    def first_fall(self) -> float:
        eff_setup = max(self.setup, 0.0)
        if self.startup_ramp > 0.0:
            return self.startup_offset + max(self.high, 400.0) + eff_setup + 80.0
        # DC OP starts in settled precharge idle (CLK=1, PRECHN=0, BL=VDD);
        # release RESETN at 40 ps and launch the first read cleanly after setup.
        return self.startup_offset + max(200.0, 2.0 * eff_setup + 120.0)

    def fall(self, read: int) -> float:
        return self.first_fall + read * (self.low + self.high)

    def rise(self, read: int) -> float:
        return self.fall(read) + self.low

    @property
    def stop(self) -> float:
        return self.fall(len(self.reads)) + 20.0 + self.tail


def _pwl(points: list[tuple[float, int]], vdd: float, slew: float) -> str:
    ordered = sorted(points, key=lambda p: p[0])
    level = ordered[0][1]
    out = [f"0 {level * vdd:g}"]
    last_t = 0.0
    for t, value in ordered[1:]:
        if value != level:
            t_start = max(t, last_t + 0.05)
            out += [
                f"{t_start:.3f}p {level * vdd:g}",
                f"{t_start + slew:.3f}p {value * vdd:g}",
            ]
            last_t = t_start + slew
            level = value
    return "PWL(" + " ".join(out) + ")"


def _clock_points(s: Stimulus) -> list[tuple[float, int]]:
    pts = [(0.0, 1)]
    for k in range(len(s.reads)):
        pts += [(s.fall(k), 0), (s.rise(k), 1)]
    return pts


def _address_points(s: Stimulus, bit: int) -> list[tuple[float, int]]:
    def val(k: int) -> int:
        return (s.reads[k] >> bit) & 1

    pts = [(0.0, val(0))]
    for k in range(len(s.reads)):
        centre = s.fall(k) + s.slew / 2.0
        pts.append((max(0.0, centre - s.setup - s.slew / 2.0), val(k)))
        if s.hold is not None:
            pts.append((max(0.0, centre + s.hold - s.slew / 2.0), 1 - val(k)))
    return pts


def render_deck(
    spec: BromSpec,
    path: ReadPath,
    stimulus: Stimulus,
    corner: BromCorner,
    osdi: Path,
    watch: Sequence[str],
    *,
    wires: bool = True,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    pex_parasitics: Mapping[str, Any] | None = None,
    nodesets: Mapping[str, int] | None = None,
    klu: bool = True,
    rshunt: str = "1e12",
    abstol: str = "1e-12",
) -> tuple[str, list[str]]:
    """Render a ngspice BSIM-CMG 107 transient deck for ``path``."""
    if pex_parasitics is not None:
        rc, devices, loads = _pex_ladders(spec, path, pex_parasitics)
    elif wires:
        rc, devices, loads = _ladders(
            spec, path, replica=replica, wire_cap_ff_per_um=wire_cap_ff_per_um
        )
    else:
        rc, devices, loads = [], path.devices, list(path.loads)

    nets = {n for d in devices for n in d.nodes}
    nets |= {load.net for load in loads}
    nets |= {net for _, a, b, _ in rc for net in (a, b)}
    nets |= {"VDD", "VSS", "CLK", "RESETN"}
    nets |= {f"A[{i}]" for i in range(spec.address_bits)}
    names = {net: f"n{i}" for i, net in enumerate(sorted(nets))}
    pins = {
        net: names.get(_node(net, LADDER), node)
        for net, node in names.items()
        if net.startswith("Q[") and "@" not in net
    }
    names.update(VSS="0", VDD="vdd")

    vdd = corner.vdd
    ramped = stimulus.startup_ramp > 0.0
    options = (
        f".options reltol=1e-3 abstol={abstol} vntol=1e-6 "
        f"method=gear rshunt={rshunt} itl4=100"
    )
    if klu:
        options += " klu"

    lines = [
        f"* B-ROM reduced read at {corner.name} ({spec.depth}x{spec.bits} m{spec.ways} b{spec.banks})",
        ".include models.pm",
        f".temp {corner.temperature_c:g}",
        options,
        (
            f"Vsupply vdd 0 PWL(0 0 {stimulus.startup_ramp:g}p {vdd:g})"
            if ramped
            else f"Vsupply vdd 0 {vdd:g}"
        ),
    ]

    if nodesets and not ramped:
        for net, node in sorted(names.items()):
            if net in RAILS:
                continue
            base_net = net.split("@", 1)[0]
            if base_net in nodesets:
                lines.append(f".nodeset v({node})={nodesets[base_net] * vdd:g}")

    reset_release = (
        stimulus.startup_offset + max(stimulus.high * 0.5, 200.0)
        if ramped
        else stimulus.startup_offset + 40.0
    )
    lines.append(
        f"VCLK {names['CLK']} 0 {_pwl(_clock_points(stimulus), vdd, stimulus.slew)}"
    )
    lines.append(
        f"VRESETN {names['RESETN']} 0 "
        + _pwl([(0.0, 0), (reset_release, 1)], vdd, stimulus.slew)
    )
    for bit in range(spec.address_bits):
        pts = _address_points(stimulus, bit)
        if ramped:
            pts = [(0.0, 0), (max(stimulus.startup_ramp + 20.0, 40.0), pts[0][1]), *pts[1:]]
        lines.append(f"VA{bit} {names[f'A[{bit}]']} 0 {_pwl(pts, vdd, stimulus.slew)}")

    for b in path.watched_bits:
        qnet = f"Q[{b}]"
        if qnet in names and stimulus.load_ff > 0:
            lines.append(f"CQ{b} {pins[qnet]} 0 {stimulus.load_ff:g}f")

    lines += [f"{name} {names[a]} {names[b]} {val}" for name, a, b, val in rc]

    for d in devices:
        for mult in range(d.spec.multipliers):
            suffix = "" if d.spec.multipliers == 1 else f"_{mult}"
            lines.append(
                f"N{d.name}{suffix} {' '.join(names[n] for n in d.nodes)} "
                f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
            )
    for i, load in enumerate(loads):
        rail = "0" if load.model.startswith("n") else "vdd"
        net = names[load.net]
        terminals = {
            "gate": (rail, net, rail),
            "gate_lo": ("0", net, "0"),
            "gate_hi": ("vdd", net, "vdd"),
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
        f"tran {stimulus.max_step:g}p {stimulus.stop:.3f}p 0 {stimulus.max_step:g}p",
        "wrdata waveform.dat " + " ".join(vectors),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), nodes


# ── Running ngspice with TT/FF/SS convergence cascade ─────────────────────────
@dataclass(frozen=True)
class Waveforms:
    """Transient waveform time (ps) and watched traces (V or A)."""

    time: np.ndarray
    traces: dict[str, np.ndarray]
    vdd: float

    def at(self, net: str, t: float) -> float:
        return float(np.interp(t, self.time, self.traces[net]))

    def crossing(
        self, net: str, start: float, end: float, *, rising: bool, level: float = 0.5
    ) -> float | None:
        """First ``level * VDD`` crossing of ``net`` in ``[start, end]``."""
        threshold = level * self.vdd
        inside = (self.time >= start) & (self.time <= end)
        t, v = self.time[inside], self.traces[net][inside]
        if len(t) < 2:
            return None
        above = v >= threshold
        hits = np.flatnonzero(
            above[1:] & ~above[:-1] if rising else ~above[1:] & above[:-1]
        )
        if not len(hits):
            return None
        i = int(hits[0])
        dv = v[i + 1] - v[i]
        if dv == 0:
            return float(t[i])
        return float(t[i] + (threshold - v[i]) * (t[i + 1] - t[i]) / dv)


@cache
def _supports_klu(simulator: str) -> bool:
    version = subprocess.run(
        [simulator, "--version"], check=False, capture_output=True, text=True
    )
    return "Compiled with KLU" in (version.stdout + version.stderr)


def _write_models(path: ReadPath, corner: BromCorner, out: Path) -> None:
    card = corner.model_card().read_text()
    models = sorted(
        {d.spec.model for d in path.devices} | {x.model for x in path.loads}
    )
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in models) + "\n"
    )


def simulate(
    spec: BromSpec,
    path: ReadPath,
    stimulus: Stimulus,
    corner: BromCorner,
    osdi: Path,
    watch: Sequence[str],
    out: Path,
    *,
    wires: bool = True,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    pex_parasitics: Mapping[str, Any] | None = None,
    timeout_s: float = 600.0,
) -> Waveforms:
    """Run one BSIM-CMG 107 transient with deterministic ``TT/FF/SS`` convergence.

    Tries KLU + deterministic Boolean ``idle_nodesets`` first, progressively
    loosening ``rshunt`` / trying Sparse / falling back to a ramped-supply start
    (shifting stimulus transparently and returning waveforms on the original
    time axis) so ``FF`` (``0.77 V, -40 C``) and wide macros converge reliably.
    """
    out.mkdir(parents=True, exist_ok=True)
    _write_models(path, corner, out)
    waveform = out / "waveform.dat"
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    klu_ok = _supports_klu(simulator)
    addr0 = stimulus.reads[0] if stimulus.reads else 0
    ns0 = idle_nodesets(spec, path, resetn_init=0, addr_init=addr0, q_init=0)
    ns1 = idle_nodesets(spec, path, resetn_init=0, addr_init=addr0, q_init=1)

    # Multi-stage solver cascade: deterministic nodesets -> tighter step (1.0p)
    # on cold FF or timestep-too-small -> progressive rshunt -> ramped startup.
    # Cold FF (-40 C) switches faster and needs <=1.0p step to pass on Attempt 1.
    primary_stim = (
        replace(stimulus, max_step=min(stimulus.max_step, 1.0))
        if corner.temperature_c < 0
        else stimulus
    )
    tight_stim = replace(primary_stim, max_step=min(primary_stim.max_step, 1.0))
    ramp_offset = max(600.0, primary_stim.high)
    attempts: list[tuple[Stimulus, dict[str, int] | None, str, str, bool]] = [
        (primary_stim, ns0, "1e10", "1e-12", klu_ok),
    ]
    if tight_stim.max_step < primary_stim.max_step:
        attempts.append((tight_stim, ns0, "1e10", "1e-12", klu_ok))
    attempts.extend(
        [
            (tight_stim, ns1, "1e10", "1e-12", klu_ok),
            (tight_stim, ns0, "1e12", "1e-12", klu_ok),
            (tight_stim, ns0, "1e9", "1e-11", klu_ok),
        ]
    )
    if klu_ok:
        attempts.append((tight_stim, ns0, "1e10", "1e-11", False))
    ramped_stim = replace(tight_stim, startup_offset=ramp_offset, startup_ramp=40.0)
    attempts.append((ramped_stim, None, "1e10", "1e-11", klu_ok))
    attempts.append((ramped_stim, None, "1e9", "1e-10", klu_ok))
    if klu_ok:
        attempts.append((ramped_stim, None, "1e10", "1e-10", False))

    last_rc = 1
    data: np.ndarray | None = None
    used_offset = 0.0
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for stim_try, ns_try, rshunt, abstol, use_klu in attempts:
        deck, _ = render_deck(
            spec,
            path,
            stim_try,
            corner,
            osdi,
            watch,
            wires=wires,
            replica=replica,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
            pex_parasitics=pex_parasitics,
            nodesets=ns_try,
            klu=use_klu,
            rshunt=rshunt,
            abstol=abstol,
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
            env=env,
        )
        last_rc = done.returncode
        combined = done.stdout + done.stderr
        (out / "read.log").write_text(combined)
        if done.returncode or not waveform.is_file() or waveform.stat().st_size == 0:
            continue
        if OPERATING_POINT_FAILED.search(combined):
            continue
        try:
            cand = np.loadtxt(waveform, skiprows=1)
        except (OSError, ValueError):
            continue
        if (
            cand.ndim == 2
            and cand.shape[1] == len(watch) + 1
            and np.isfinite(cand).all()
            and cand[-1, 0] * 1e12 >= stim_try.stop - STOP_TOLERANCE_PS
        ):
            data = cand
            used_offset = stim_try.startup_offset - stimulus.startup_offset
            break

    if data is None:
        raise RuntimeError(
            f"ngspice failed after {len(attempts)} solver attempts (last exit {last_rc}); "
            f"see {out}/read.log"
        )
    time_ps = data[:, 0] * 1e12 - used_offset
    if used_offset > 0.0:
        keep = time_ps >= -1.0
        time_ps = time_ps[keep]
        data = data[keep]
    traces = {name: data[:, i + 1] for i, name in enumerate(watch)}
    return Waveforms(time_ps, traces, corner.vdd)


# ── Characterization measurements ─────────────────────────────────────────────
@dataclass(frozen=True)
class EnergyMeasurement:
    """Scaled full-macro dynamic read energy from reduced BSIM-CMG transients."""

    read_energy_pj: float
    read_energy_0_pj: float
    read_energy_1_pj: float
    bit_energy_fj: float
    fj_per_bit: float
    clk_energy_pj: float
    q_rise_energy_fj: tuple[float, ...]
    q_fall_energy_fj: tuple[float, ...]
    shared_energy_pj: float
    per_bit_energy_pj: float
    per_rx_energy_pj: float


@dataclass(frozen=True)
class CornerTiming:
    """One corner's SPICE-measured timing, dynamic energy, and static leakage.

    Field names align directly with :func:`chipforge_asap7.brom.package.load_timing_report`
    and :func:`chipforge_asap7.brom.views.brom_macro_liberty` (1-D load-indexed mode).
    """

    clk_q_rise: tuple[float, ...]
    clk_q_fall: tuple[float, ...]
    q_rise_slew: tuple[float, ...]
    q_fall_slew: tuple[float, ...]
    loads_ff: tuple[float, ...]
    setup: float
    hold: float
    min_low: float
    min_high: float
    min_period: float
    droop: float
    max_low: float | None
    aborted: int = 0
    read_energy_pj: float | None = None
    read_energy_0_pj: float | None = None
    read_energy_1_pj: float | None = None
    bit_energy_fj: float | None = None
    fj_per_bit: float | None = None
    clk_energy_pj: float | None = None
    q_rise_energy_fj: tuple[float, ...] | None = None
    q_fall_energy_fj: tuple[float, ...] | None = None
    leakage_uw: float | None = None
    active_power_mw: float | None = None
    power_source: str | None = None
    clk_cap: float | None = None
    resetn_cap: float | None = None
    address_cap: float | None = None


def read_errors(
    w: Waveforms,
    stimulus: Stimulus,
    expected: Sequence[int],
    *,
    registered_output: bool = True,
    net: str = "Q[0]",
) -> list[str]:
    """Verify ``net`` captures every expected bit across ``stimulus.reads``.

    - For ``registered_output=True``: read ``k`` launches onto ``Q`` at
      ``rise(k)`` and must be valid by ``rise(k + 1)`` (or ``stop`` for the last).
    - For ``registered_output=False``: read ``k`` updates ``Q`` during ``CLK``
      low and must be valid at ``rise(k)`` (before the next read).
    """
    errors: list[str] = []
    swing = LEVEL_TOLERANCE * w.vdd
    for k, want in enumerate(expected):
        if registered_output:
            last = k + 1 == len(expected)
            when = stimulus.stop if last else stimulus.rise(k + 1)
        else:
            when = stimulus.rise(k)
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
    points: int = 5,
    resolution: float = 5.0,
) -> float:
    """Smallest passing parameter in ``(low, high]`` via parallel batched bisection."""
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


def _edge(
    w: Waveforms, start: float, end: float, *, rising: bool, net: str = "Q[0]"
) -> tuple[float | None, float | None]:
    """50% delay after ``start`` and 20%..80% transition time on ``net``."""
    mid = w.crossing(net, start, end, rising=rising, level=0.5)
    first = w.crossing(net, start, end, rising=rising, level=0.2 if rising else 0.8)
    second = w.crossing(net, start, end, rising=rising, level=0.8 if rising else 0.2)
    if mid is None or first is None or second is None:
        return None, None
    return mid - start, abs(second - first)


# ── Dynamic read energy (reduced-netlist scaling) ─────────────────────────────
@dataclass(frozen=True)
class _EnergyPaths:
    p0: ReadPath
    p1: ReadPath
    p2: ReadPath | None
    p0_all_cgen: ReadPath
    n_data_rx: int
    share: int
    bit0: int
    bit1: int | None


def _energy_words(spec: BromSpec) -> list[int]:
    """Words for dynamic energy: ``a=0`` all-0, ``b=depth-1`` all-1, 50% unselected ways.

    Ensures that averaged across the 4 measured transitions ``(0->0, 0->1, 1->1, 1->0)``,
    exactly 50% of all ``ways`` bitlines per bit discharge for every ``ways in {1,2,4,8}``.
    """
    mask = (1 << spec.bits) - 1
    words = [mask if (w % 2) else 0 for w in range(spec.depth)]
    a, b = read_words(spec)
    row_a = a // spec.ways
    row_b = b // spec.ways
    # Row containing `a`: selected way = 0; floor((ways-1)/2) unselected ways = 1.
    unselected_a_ones = (spec.ways - 1) // 2
    other_a = [w for w in range(spec.ways) if (row_a * spec.ways + w) != a]
    for idx, way in enumerate(other_a):
        words[row_a * spec.ways + way] = mask if idx < unselected_a_ones else 0
    words[a] = 0
    # Row containing `b`: selected way = 1; ceil((ways-1)/2) unselected ways = 1.
    unselected_b_ones = spec.ways // 2
    other_b = [w for w in range(spec.ways) if (row_b * spec.ways + w) != b]
    for idx, way in enumerate(other_b):
        words[row_b * spec.ways + way] = mask if idx < unselected_b_ones else 0
    words[b] = mask
    return words


def _build_energy_paths(
    spec: BromSpec,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
) -> _EnergyPaths:
    rep = replica or ReplicaSpec()
    a, b = read_words(spec)
    words = _energy_words(spec)
    c = build_macro_circuit(
        spec,
        words,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    n_data_rx = (spec.bits + rep.share - 1) // rep.share
    use_p2 = rep.share > 1 and spec.bits >= 2
    shared_cand_cols = tuple(range((2 if use_p2 else 1) * spec.ways))
    # Keep identical lean candidate CGEN on p0/p1/p2 so per-bit subtraction is
    # fast and exact; capture the remaining active-block CGEN rails once via
    # a short 2-cycle p0_all_cgen run!
    p0 = _reduce_circuit(spec, c, (a, b), (), keep_all_cgen=False, cand_cols=shared_cand_cols)
    p1 = _reduce_circuit(spec, c, (a, b), (0,), keep_all_cgen=False, cand_cols=shared_cand_cols)
    p0_all_cgen = _reduce_circuit(spec, c, (a, b), (), keep_all_cgen=True)
    p2: ReadPath | None = None
    bit1: int | None = None
    if use_p2:
        bit1 = 1
        p2 = _reduce_circuit(
            spec,
            c,
            (a, b),
            (0, 1),
            keep_all_cgen=False,
            cand_cols=shared_cand_cols,
        )
    return _EnergyPaths(p0, p1, p2, p0_all_cgen, n_data_rx, rep.share, 0, bit1)


def _cycle_energies_pj(w: Waveforms, stimulus: Stimulus) -> list[float]:
    """Integrate ``-I(Vsupply) * VDD`` over each read cycle ``[fall(k), fall(k+1)]`` in pJ."""
    t = w.time
    p = -w.traces["i(vsupply)"] * w.vdd
    energies: list[float] = []
    for k in range(len(stimulus.reads)):
        t0 = stimulus.fall(k)
        t1 = stimulus.fall(k + 1)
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
    spec: BromSpec,
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    low: float | None = None,
    high: float | None = None,
    load_ff: float = NOMINAL_LOAD_FF,
    loads_ff: Sequence[float] = LOADS_FF,
    wires: bool = True,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    jobs: int = 6,
    timeout_s: float = 600.0,
    energy_paths: _EnergyPaths | None = None,
    _pool: ThreadPoolExecutor | None = None,
) -> EnergyMeasurement:
    """Measure full-macro dynamic read energy in BSIM-CMG SPICE via reduced scaling.

    Runs ``(a, a, b, b, a)`` covering ``0->0``, ``0->1``, ``1->1``, ``1->0`` on
    cycles 1..4 (50% bitline activity, 50% Q toggle, 50% address toggle) on the
    lean reduced netlist, plus a short 2-cycle ``(a, b)`` differential capturing
    the remaining active-block CGEN rails:
    ``E_total = E_shared + bits * E_bit + n_data_rx * E_rx``.
    """
    rep = replica or ReplicaSpec()
    a, b = read_words(spec)
    ep = energy_paths or _build_energy_paths(
        spec,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    if low is None or high is None:
        est = estimate_timing(spec, corner.name, self_timed=True, replica=rep)
        low = max(350.0, round(est.min_low * 0.75)) if low is None else low
        high = max(350.0, round(est.min_high * 0.75)) if high is None else high

    reads = (a, a, b, b, a)
    expected = (0, 0, 1, 1, 0)
    base_stim = Stimulus(
        reads,
        low=low,
        high=high,
        load_ff=load_ff,
        max_step=1.5,
        tail=0.0,
    )
    cgen_stim = Stimulus((a, b), low=low, high=high, load_ff=0.0, max_step=1.5, tail=0.0)
    all_loads = list(dict.fromkeys([*loads_ff, load_ff]))
    q_net = f"Q[{ep.bit0}]"

    tasks: list[tuple[str, ReadPath, Stimulus, tuple[str, ...]]] = [
        ("p0", ep.p0, replace(base_stim, load_ff=0.0), ("CLK", "i(vsupply)")),
        ("p0_cgen", ep.p0_all_cgen, cgen_stim, ("CLK", "i(vsupply)")),
    ]
    for ld in all_loads:
        tasks.append(
            (f"p1_{ld:g}", ep.p1, replace(base_stim, load_ff=ld), (q_net, "i(vsupply)"))
        )
    if ep.p2 is not None:
        tasks.append(("p2", ep.p2, replace(base_stim, load_ff=load_ff), (q_net, "i(vsupply)")))

    def _run_one(
        item: tuple[str, ReadPath, Stimulus, tuple[str, ...]],
    ) -> tuple[str, list[float]]:
        tag, rpath, stim, watch = item
        w = simulate(
            spec,
            rpath,
            stim,
            corner,
            osdi,
            watch,
            out / tag,
            wires=wires,
            replica=rep,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
            timeout_s=timeout_s,
        )
        if q_net in watch:
            errs = read_errors(
                w, stim, expected, registered_output=spec.registered_output, net=q_net
            )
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
    # p0 cycle 1 reads `a` (0) and cycle 2 reads `b` (1); p0_cgen cycles 0,1 read (a, b).
    e_cgen_extra = max(
        0.0,
        0.5 * ((results["p0_cgen"][0] - e0[1]) + (results["p0_cgen"][1] - e0[2])),
    )
    e1_nom = results[f"p1_{load_ff:g}"]
    e2 = results.get("p2")
    bits = spec.bits

    e_bit_nom: list[float] = []
    e_rx: list[float] = []
    e_tot: list[float] = []
    for k in range(1, 5):
        e_shared_k = e0[k] + e_cgen_extra
        if ep.p2 is not None and e2 is not None:
            eb = max(0.0, e2[k] - e1_nom[k])
            er = max(0.0, (e1_nom[k] - e0[k]) - eb)
            tot = e_shared_k + bits * eb + ep.n_data_rx * er
        else:
            eb = max(0.0, e1_nom[k] - e0[k])
            er = 0.0
            tot = e_shared_k + bits * eb
        e_bit_nom.append(eb)
        e_rx.append(er)
        e_tot.append(tot)

    # Indices 0..3 correspond to (0->0, 0->1, 1->1, 1->0).
    read_energy_0_pj = 0.5 * (e_tot[0] + e_tot[3])
    read_energy_1_pj = 0.5 * (e_tot[1] + e_tot[2])
    read_energy_pj = 0.5 * (read_energy_0_pj + read_energy_1_pj)
    bit_energy_fj = read_energy_pj * 1000.0 / bits

    vdd2 = corner.vdd * corner.vdd
    q_rise_by_load: dict[float, float] = {}
    q_fall_by_load: dict[float, float] = {}
    for ld in all_loads:
        e1_ld = results[f"p1_{ld:g}"]
        if ep.p2 is not None:
            eb_ld = [max(0.0, (e1_ld[k] - e0[k]) - e_rx[k - 1]) for k in range(1, 5)]
        else:
            eb_ld = [max(0.0, e1_ld[k] - e0[k]) for k in range(1, 5)]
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
        bit_energy_fj=bit_energy_fj,
        fj_per_bit=bit_energy_fj,
        clk_energy_pj=clk_energy_pj,
        q_rise_energy_fj=q_rise_tuple,
        q_fall_energy_fj=q_fall_tuple,
        shared_energy_pj=float(np.mean(e0[1:5])) + e_cgen_extra,
        per_bit_energy_pj=float(np.mean(e_bit_nom)),
        per_rx_energy_pj=float(np.mean(e_rx)),
    )


# ── Block-decomposed static DC leakage (Kirchhoff addition) ───────────────────
def _op_block_nw(
    devices: Sequence[Device],
    fixed_nets: Mapping[str, float],
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    nodesets: Mapping[str, float] | None = None,
    timeout_s: float = 300.0,
) -> float:
    """Static DC operating-point leakage of one idle B-ROM subblock in nW."""
    if not devices:
        return 0.0
    out.mkdir(parents=True, exist_ok=True)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    card = corner.model_card().read_text()
    models = sorted({d.spec.model for d in devices})
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in models) + "\n"
    )

    nets = {n for d in devices for n in d.nodes} | {"VDD", "VSS"}
    names = {net: f"n{i}" for i, net in enumerate(sorted(nets))}
    names.update(VSS="0", VDD="vdd")
    vdd = corner.vdd

    body: list[str] = []
    fixed_nodes: set[str] = set()
    for i, (net, frac) in enumerate(sorted(fixed_nets.items())):
        if net in names and net not in RAILS:
            body.append(f"Vfix{i} {names[net]} 0 {frac * vdd:g}")
            fixed_nodes.add(names[net])
    for net, frac in sorted((nodesets or {}).items()):
        if net in names and net not in fixed_nets and net not in RAILS:
            body.append(f".nodeset v({names[net]})={frac * vdd:g}")
    for d in devices:
        for mult in range(d.spec.multipliers):
            suffix = "" if d.spec.multipliers == 1 else f"_{mult}"
            body.append(
                f"N{d.name}{suffix} {' '.join(names[n] for n in d.nodes)} "
                f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
            )

    internal_nodes = sorted(
        node
        for net, node in names.items()
        if net not in RAILS and node not in fixed_nodes
    )
    rshunts = (
        ("1e15", "1e12", "1e11", "1e10")
        if corner.temperature_c < 0
        else ("1e15", "1e12", "1e10")
    )
    klu_modes = (False, True) if _supports_klu(simulator) else (False,)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    last_err = ""

    for rshunt in rshunts:
        rshunt_val = float(rshunt)
        subtract_shunt = rshunt_val < 1e14
        print_vecs = ["i(vsupply)"]
        if subtract_shunt and internal_nodes:
            print_vecs += [f"v({node})" for node in internal_nodes]
        for use_klu in klu_modes:
            ctrl = ["set num_threads=1"]
            if use_klu:
                ctrl.append("option klu")
            deck = "\n".join(
                [
                    f"* B-ROM idle leakage block at {corner.name}",
                    ".include models.pm",
                    f".temp {corner.temperature_c:g}",
                    f".options reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt={rshunt} gmin=1e-14",
                    f"Vsupply vdd 0 {vdd:g}",
                    *body,
                    ".control",
                    *ctrl,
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
                env=env,
            )
            (out / "op.log").write_text(res.stdout + res.stderr)
            if (
                res.returncode
                or "aborted" in res.stderr.lower()
                or OPERATING_POINT_FAILED.search(res.stdout + res.stderr)
            ):
                last_err = (res.stdout + res.stderr)[-300:]
                continue
            ivdd: float | None = None
            v_sum = vdd
            for line in res.stdout.splitlines():
                if "=" not in line:
                    continue
                lhs, rhs = line.split("=", 1)
                lhs = lhs.strip().lower()
                rhs_tok = rhs.strip().split()[0]
                if "nan" in rhs_tok.lower():
                    continue
                if lhs == "i(vsupply)":
                    ivdd = float(rhs_tok)
                elif subtract_shunt and lhs.startswith("v(n"):
                    v_sum += max(0.0, float(rhs_tok))
            if ivdd is not None:
                i_shunt = (v_sum / rshunt_val) if subtract_shunt else 0.0
                return max(0.0, (-ivdd - i_shunt) * vdd * 1e9)
    raise RuntimeError(
        f"B-ROM idle leakage OP failed at {corner.name} ({out.name}): {last_err}"
    )


def _idle_state_for_leakage(spec: BromSpec, c: Circuit, *, q_init: int) -> dict[str, int]:
    """Compute exact idle Boolean levels (``CLK=1, RESETN=1, A[*]=0``) for every non-array net.

    First resolves the self-timed controller from its unique reset state
    (``RESETN=0``), then releases ``RESETN=1`` with data output latches and
    registers seeded to ``q_init`` so both ``Q=0`` and ``Q=1`` idle states
    have contention-free deterministic levels on every gate input.
    """
    by_name = {d.name: d for d in c.devices}
    all_triples = tuple(
        (by_name[ms[0]].nodes[0], by_name[ms[2]].nodes[0], by_name[ms[4]].nodes[0])
        for _, ms in c.placement_groups
        if len(ms) == 8
    )
    data_triples = tuple(
        (by_name[ms[0]].nodes[0], by_name[ms[2]].nodes[0], by_name[ms[4]].nodes[0])
        for g, ms in c.placement_groups
        if len(ms) == 8
        and g.startswith(("output_latch_", "register_master_", "register_slave_"))
    )
    sample_enables = tuple(bk["enable"] for bk in c.sample_distribution["banks"])
    non_arr = tuple(d for d in c.devices if d.name not in c.array.device_names)
    rp = ReadPath(
        devices=non_arr,
        loads=(),
        removed=0,
        watched_bits=(0,),
        kept_blocks=(0,),
        latch_triples=all_triples,
        sample_enables=sample_enables,
        array_block_of={},
        cgen_block_of={},
        spine_block_of={},
        device_group_of={},
        circuit_name=c.name,
    )
    s0 = idle_nodesets(spec, rp, resetn_init=0, addr_init=0, q_init=0)
    fixed: dict[str, int] = {
        "VDD": 1,
        "VSS": 0,
        "CLK": 1,
        "RESETN": 1,
        **{f"A[{i}]": 0 for i in range(spec.address_bits)},
    }
    values: dict[str, int] = dict(s0)
    values.update(fixed)
    q_bit = int(bool(q_init))
    for storage, qb, q in data_triples:
        values[storage] = q_bit
        values[qb] = 1 - q_bit
        values[q] = q_bit
    terminals = {n for d in non_arr for n in d.nodes[:3]}
    for _ in range(60):
        parent = {n: n for n in terminals}

        def root(n: str, parent: dict[str, str] = parent) -> str:
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for d in non_arr:
            dr, g, sr, _ = d.nodes
            if values.get(g) == (0 if d.spec.flavor == "p" else 1):
                parent[root(dr)] = root(sr)
        driven: dict[str, set[int]] = {}
        for net, val in fixed.items():
            if net in parent:
                driven.setdefault(root(net), set()).add(val)
        new = dict(values)
        for net in terminals:
            levels = driven.get(root(net), set())
            if len(levels) == 1:
                new[net] = next(iter(levels))
        new.update(fixed)
        if new == values:
            break
        values = new
    return values


def measure_leakage(
    spec: BromSpec,
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    jobs: int = 6,
    timeout_s: float = 300.0,
    circuit: Circuit | None = None,
    _pool: ThreadPoolExecutor | None = None,
) -> float:
    """Measure full-macro idle static DC leakage (uW) via exact CCC Kirchhoff addition.

    Partitions every non-array transistor into Channel-Connected Components
    (CCCs — 1-to-20-device CMOS stages separated by fixed rails and gate inputs),
    deduplicates identical ``(topology, idle_input_rails)`` signatures across
    the entire macro (collapsing even a 336k-device ``4096x148 m8`` macro into
    ~35 tiny decoupled DC ``.op`` blocks), and sums exact weighted ``I(VDD)``
    together with the array NMOS transistors (averaged 50/50 over ``Q=0/1``).
    Converges cleanly across ``TT``, cold ``FF (-40 C)``, and hot ``SS`` in
    under ~1.5 s with <1% error vs full-netlist DC ``.op``.
    """
    rep = replica or ReplicaSpec()
    c = (
        circuit
        if circuit is not None
        else build_macro_circuit(
            spec,
            [0] * spec.depth,
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
    )
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    idle0 = _idle_state_for_leakage(spec, c, q_init=0)
    idle1 = _idle_state_for_leakage(spec, c, q_init=1)
    fixed_pins = {
        "VDD",
        "VSS",
        "CLK",
        "RESETN",
        *(f"A[{i}]" for i in range(spec.address_bits)),
    }
    non_arr = [d for d in c.devices if d.name not in c.array.device_names]
    ds_nets = {
        n
        for d in non_arr
        for n in (d.nodes[0], d.nodes[2])
        if n not in fixed_pins
    }
    parent = {n: n for n in ds_nets}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for d in non_arr:
        dr, _, sr, _ = d.nodes
        if dr not in fixed_pins and sr not in fixed_pins:
            parent[root(dr)] = root(sr)

    comps: dict[str, list[Device]] = defaultdict(list)
    for idx, d in enumerate(non_arr):
        dr, _, sr, _ = d.nodes
        if dr not in fixed_pins:
            key = root(dr)
        elif sr not in fixed_pins:
            key = root(sr)
        else:
            key = f"__solo_{idx}"
        comps[key].append(d)

    def _canon_ccc(
        devs: Sequence[Device], idle: Mapping[str, int]
    ) -> tuple[
        tuple[tuple[str, int, int, int, int, str, str, str, str], ...],
        tuple[tuple[str, int], ...],
    ]:
        local = sorted(
            {n for d in devs for n in (d.nodes[0], d.nodes[2]) if n not in fixed_pins}
        )
        local_set = set(local)

        def ext_val(n: str) -> str:
            if n == "VDD":
                return "V"
            if n == "VSS":
                return "G"
            return "V" if idle.get(n, 0) else "G"

        net_sig: dict[str, tuple[tuple[Any, ...], ...]] = {}
        for n in local:
            t_list = []
            for d in devs:
                dr, g, sr, b = d.nodes
                if dr == n or sr == n or g == n:
                    g_tok = "L" if g in local_set else ext_val(g)
                    t_list.append(
                        (
                            d.spec.model,
                            d.spec.fins,
                            d.spec.fingers,
                            d.spec.multipliers,
                            dr == n,
                            sr == n,
                            g == n,
                            g_tok,
                            b,
                        )
                    )
            net_sig[n] = tuple(sorted(t_list))
        ordered_local = sorted(local, key=lambda n: (net_sig[n], n))
        lmap = {n: f"l{i}" for i, n in enumerate(ordered_local)}

        def tok(n: str) -> str:
            return lmap[n] if n in lmap else ext_val(n)

        canon_devs = tuple(
            sorted(
                (
                    d.spec.model,
                    d.spec.gate_length,
                    d.spec.fins,
                    d.spec.fingers,
                    d.spec.multipliers,
                    tok(d.nodes[0]),
                    tok(d.nodes[1]),
                    tok(d.nodes[2]),
                    "V" if d.nodes[3] == "VDD" else "G",
                )
                for d in devs
            )
        )
        local_ns = tuple((lmap[n], idle[n]) for n in ordered_local if n in idle)
        return canon_devs, local_ns

    sig_counts: Counter[
        tuple[
            tuple[tuple[str, int, int, int, int, str, str, str, str], ...],
            tuple[tuple[str, int], ...],
        ]
    ] = Counter()

    # Array transistors: every selector/iso device sits at Vds=VDD (BL precharged),
    # Vgs=0 (all candidates C<b,k>=0 and VSS=0), Vbs=0 in idle.
    arr_sample = next(
        (d for d in c.devices if d.name in c.array.device_names), None
    )
    if arr_sample is not None:
        arr_sig = (
            (
                (
                    arr_sample.spec.model,
                    arr_sample.spec.gate_length,
                    arr_sample.spec.fins,
                    arr_sample.spec.fingers,
                    arr_sample.spec.multipliers,
                    "V",
                    "G",
                    "G",
                    "G",
                ),
            ),
            (),
        )
        sig_counts[arr_sig] += float(len(c.array.device_names))

    for devs in comps.values():
        s0 = _canon_ccc(devs, idle0)
        s1 = _canon_ccc(devs, idle1)
        if s0 == s1:
            sig_counts[s0] += 1.0
        else:
            sig_counts[s0] += 0.5
            sig_counts[s1] += 0.5

    out.mkdir(parents=True, exist_ok=True)
    card = corner.model_card().read_text()
    models = sorted({dev[0] for sig in sig_counts for dev in sig[0]})
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in models) + "\n"
    )
    vdd = corner.vdd
    use_klu_first = _supports_klu(simulator)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def _run_sig(
        item: tuple[
            int,
            tuple[
                tuple[
                    tuple[tuple[str, int, int, int, int, str, str, str, str], ...],
                    tuple[tuple[str, int], ...],
                ],
                float,
            ],
        ],
    ) -> float:
        k, ((canon_devs, local_ns), wt) = item

        def nname(tok: str) -> str:
            return "vdd" if tok == "V" else ("0" if tok == "G" else tok)

        body = [f"Vsupply vdd 0 {vdd:g}"]
        for ln, lv in local_ns:
            body.append(f".nodeset v({ln})={lv * vdd:g}")
        for j, (mod, gl, fins, nf, mult, dr, g, sr, b) in enumerate(canon_devs):
            for m in range(mult):
                body.append(
                    f"NM{j}_{m} {nname(dr)} {nname(g)} {nname(sr)} {nname(b)} "
                    f"{mod} L={gl}n NFIN={fins} NF={nf}"
                )

        sp = out / f"ccc_{k}.sp"
        attempts = (
            (("1e15", True), ("1e12", True), ("1e12", False), ("1e10", False))
            if use_klu_first
            else (("1e15", False), ("1e12", False), ("1e10", False))
        )
        last_err = ""
        for rsh, klu_flag in attempts:
            rsh_val = float(rsh)
            subtract_shunt = rsh_val < 1e14
            local_nodes = [ln for ln, _ in local_ns]
            print_vecs = ["i(vsupply)"] + (
                [f"v({ln})" for ln in local_nodes] if subtract_shunt else []
            )
            ctrl = ["set num_threads=1"]
            if klu_flag:
                ctrl.append("option klu")
            deck = "\n".join(
                [
                    f"* B-ROM idle leakage CCC {k} at {corner.name}",
                    ".include models.pm",
                    f".temp {corner.temperature_c:g}",
                    f".options reltol=1e-3 abstol=1e-13 vntol=1e-6 rshunt={rsh} gmin=1e-14",
                    *body,
                    ".control",
                    *ctrl,
                    f"pre_osdi {_osdi_command_path(osdi)}",
                    "op",
                    "print " + " ".join(print_vecs),
                    "quit",
                    ".endc",
                    ".end",
                    "",
                ]
            )
            sp.write_text(deck)
            res = subprocess.run(
                [simulator, "-b", sp.name],
                cwd=out,
                check=False,
                capture_output=True,
                text=True,
                timeout=min(timeout_s, 30.0),
                env=env,
            )
            if (
                res.returncode
                or "aborted" in res.stderr.lower()
                or OPERATING_POINT_FAILED.search(res.stdout + res.stderr)
            ):
                last_err = (res.stdout + res.stderr)[-250:]
                continue
            ivdd: float | None = None
            v_sum = vdd
            for line in res.stdout.splitlines():
                if "=" not in line:
                    continue
                lhs, rhs = line.split("=", 1)
                lhs = lhs.strip().lower()
                rhs_tok = rhs.strip().split()[0]
                if "nan" in rhs_tok.lower():
                    continue
                if lhs == "i(vsupply)":
                    ivdd = float(rhs_tok)
                elif subtract_shunt and lhs.startswith("v(l"):
                    v_sum += max(0.0, float(rhs_tok))
            if ivdd is not None:
                i_shunt = (v_sum / rsh_val) if subtract_shunt else 0.0
                return wt * max(0.0, (-ivdd - i_shunt) * vdd * 1e9)
        raise RuntimeError(
            f"B-ROM idle leakage CCC {k} failed at {corner.name}: {last_err}"
        )

    items = list(enumerate(sig_counts.items()))
    if not items:
        return 0.0
    if _pool is not None:
        futs = [_pool.submit(_run_sig, item) for item in items]
        total_nw = sum(f.result() for f in futs)
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(items))) as pool:
            total_nw = sum(pool.map(_run_sig, items))
    return total_nw / 1000.0


# ── Input pin capacitance (charge integral on reduced netlist) ───────────────
def measure_input_caps(
    spec: BromSpec,
    path: ReadPath,
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    wires: bool = True,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    timeout_s: float = 300.0,
) -> dict[str, float]:
    """Measure ``CLK``, ``RESETN``, and ``A[0]`` input capacitances (fF) via charge integral."""
    a, b = read_words(spec)
    stim = Stimulus((a, b), low=160.0, high=160.0, setup=50.0, max_step=1.0)
    watch = ("CLK", "RESETN", "A[0]", "i(vclk)", "i(vresetn)", "i(va0)")
    w = simulate(
        spec,
        path,
        stim,
        corner,
        osdi,
        watch,
        out,
        wires=wires,
        replica=replica,
        wire_cap_ff_per_um=wire_cap_ff_per_um,
        timeout_s=timeout_s,
    )
    t_end = float(w.time[-1])
    t_clk = w.crossing("CLK", 0.0, t_end, rising=False) or stim.fall(0)
    t_rst = w.crossing("RESETN", 0.0, t_end, rising=True) or 40.0
    t_a0 = w.crossing("A[0]", t_clk, t_end, rising=True) or (stim.fall(1) - stim.setup)

    def _cap_ff(src_vec: str, t_edge: float) -> float:
        t0 = max(0.0, t_edge - 5.0)
        t1 = min(t_end, t_edge + stim.slew + 45.0)
        t = w.time
        i_sig = np.abs(w.traces[src_vec])
        inside = (t > t0) & (t < t1)
        ts = np.concatenate(([t0], t[inside], [t1]))
        is_ = np.concatenate(
            ([float(np.interp(t0, t, i_sig))], i_sig[inside], [float(np.interp(t1, t, i_sig))])
        )
        # I (A) * dt (ps) = pC; pC / V * 1000 = fF.
        q_pc = float(np.trapezoid(is_, ts))
        return round(max(0.0, q_pc / corner.vdd * 1000.0), 4)

    return {
        "CLK": _cap_ff("i(vclk)", t_clk),
        "RESETN": _cap_ff("i(vresetn)", t_rst),
        "A[0]": _cap_ff("i(va0)", t_a0),
    }


# ── Droop & full corner characterization ─────────────────────────────────────
def _droop(
    spec: BromSpec,
    path: ReadPath,
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    wires: bool = True,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    timeout_s: float = 600.0,
) -> tuple[float, float | None]:
    """Worst-case bitline droop (mV/ns) and extrapolated ``max_low`` (ps).

    Because the self-timed B-ROM completes evaluation and releases ``EVAL``
    internally once ``READ_READY`` fires, holding ``CLK`` low leaves bitlines
    held at their post-evaluation state; measuring the unselected high bitline
    of the ``0``-word over ``DROOP_LOW_PS`` captures any leakage droop.
    """
    _, b = read_words(spec)
    _, _, way = spec.decode(b)
    bl_prefix = "BL_TOP" if spec.banks == 2 else "BL"
    bl_net = f"{bl_prefix}<{way}>"
    stim = Stimulus((b,), low=DROOP_LOW_PS, high=800.0, max_step=1.5)
    w = simulate(
        spec,
        path,
        stim,
        corner,
        osdi,
        (bl_net,),
        out,
        wires=wires,
        replica=replica,
        wire_cap_ff_per_um=wire_cap_ff_per_um,
        timeout_s=timeout_s,
    )
    start = stim.fall(0)
    middle = start + DROOP_LOW_PS / 2.0
    end = start + DROOP_LOW_PS
    now = w.at(bl_net, end)
    slope = max(0.0, (w.at(bl_net, middle) - now) / (end - middle))  # V/ps
    rate_mv_per_ns = slope * 1e6
    crossing = w.crossing(bl_net, start, end, rising=False, level=DROOP_LIMIT)
    if w.at(bl_net, start) <= DROOP_LIMIT * w.vdd:
        max_low: float | None = 0.0
    elif crossing is not None:
        max_low = crossing - start
    elif rate_mv_per_ns >= HELD_MV_PER_NS:
        max_low = DROOP_LOW_PS + max(0.0, now - DROOP_LIMIT * w.vdd) / slope
    else:
        max_low = None
    return rate_mv_per_ns, max_low


def characterize_corner(
    spec: BromSpec,
    corner: BromCorner,
    osdi: Path,
    out: Path,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    wires: bool = True,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    jobs: int = 6,
    resolution: float = 10.0,
    timeout_s: float = 600.0,
    path_rise: ReadPath | None = None,
    path_fall: ReadPath | None = None,
    energy_paths: _EnergyPaths | None = None,
    circuit_for_leakage: Circuit | None = None,
    _sim_pool: ThreadPoolExecutor | None = None,
) -> CornerTiming:
    """Characterize one PVT corner on the reduced B-ROM netlist.

    Covers:
    - ``clk_q_rise``, ``clk_q_fall``, ``q_rise_slew``, ``q_fall_slew`` at all
      ``LOADS_FF``,
    - ``setup`` and ``hold`` toggling ALL address bits ``A[0..ab-1]`` in BOTH
      polarities (``0->1`` via ``path_rise`` and ``1->0`` via ``path_fall``),
    - ``min_low``, ``min_high``, and ``min_period``,
    - ``droop`` / ``max_low``,
    - dynamic read energy (:func:`measure_energy`),
    - Kirchhoff block-decomposed static DC leakage (:func:`measure_leakage`),
    - input pin capacitances (:func:`measure_input_caps`).
    """
    rep = replica or ReplicaSpec()
    a, b = read_words(spec)

    if path_rise is None:
        c_rise = build_macro_circuit(
            spec,
            worst_words(spec, zero_word=b, watched_bit=0),
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
        path_rise = _reduce_circuit(spec, c_rise, (a, b), (0,))
        if circuit_for_leakage is None:
            circuit_for_leakage = c_rise
    if path_fall is None:
        c_fall = build_macro_circuit(
            spec,
            worst_words(spec, zero_word=a, watched_bit=0),
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
        )
        path_fall = _reduce_circuit(spec, c_fall, (a, b), (0,))

    reads_rise = (a, b, a)
    reads_sh_rise = (a, b)
    reads_sh_fall = (b, a)
    expected = (1, 0, 1)
    expected_sh = (1, 0)
    aborted: list[Stimulus] = []
    numbers = itertools.count()

    def run_path(
        rpath: ReadPath, stimulus: Stimulus, watch: Sequence[str] = ("Q[0]",)
    ) -> Waveforms:
        return simulate(
            spec,
            rpath,
            stimulus,
            corner,
            osdi,
            watch,
            out / f"run{next(numbers):03d}",
            wires=wires,
            replica=rep,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
            timeout_s=timeout_s,
        )

    def good_path(
        rpath: ReadPath, stimulus: Stimulus, exp: Sequence[int] = expected
    ) -> bool:
        try:
            w = run_path(rpath, stimulus)
            return not read_errors(
                w, stimulus, exp, registered_output=spec.registered_output
            )
        except (RuntimeError, subprocess.TimeoutExpired):
            aborted.append(stimulus)
            return False

    # Pick a passing cycle from analytical estimate, then tighten low/high
    # from the measured READ_READY / PRECHN probe crossings so large macros
    # do not waste transient steps on conservative analytical margins.
    est = estimate_timing(spec, corner.name, self_timed=True, replica=rep)
    low = max(300.0, round(est.min_low * 0.55))
    high = max(300.0, round(est.min_high * 0.55))
    coarse_step = 1.0 if corner.temperature_c < 0 else 2.0
    probe_rdy_ps: float | None = None
    probe_pre_ps: float | None = None
    for _ in range(6):
        probe = Stimulus(reads_rise, low=low, high=high, setup=120.0, max_step=coarse_step)
        try:
            w_probe = run_path(path_rise, probe, ("Q[0]", "READ_READY", "PRECHN"))
            if not read_errors(
                w_probe, probe, expected, registered_output=spec.registered_output
            ):
                rdy = w_probe.crossing("READ_READY", probe.fall(0), probe.rise(0), rising=True)
                pre = w_probe.crossing("PRECHN", probe.rise(0), probe.fall(1), rising=False)
                if rdy is not None:
                    probe_rdy_ps = max(0.0, rdy - probe.fall(0))
                if pre is not None:
                    probe_pre_ps = max(0.0, pre - probe.rise(0))
                break
        except (RuntimeError, subprocess.TimeoutExpired):
            aborted.append(probe)
        low, high = 2.0 * low, 2.0 * high
    else:
        raise RuntimeError(
            f"no B-ROM read succeeded at {corner.name} corner up to CLK low={low:g} ps"
        )

    # If the analytical probe was much wider than actual SPICE timing, tighten
    # the working cycle once so all downstream sweeps & energy runs stay fast.
    if probe_rdy_ps is not None and probe_pre_ps is not None:
        tight_low = min(low, max(300.0, round(probe_rdy_ps * 1.45 + 120.0)))
        tight_high = min(high, max(300.0, round(probe_pre_ps * 1.45 + 120.0)))
        if tight_low < low * 0.85 or tight_high < high * 0.85:
            tight_stim = Stimulus(
                reads_rise, low=tight_low, high=tight_high, setup=120.0, max_step=coarse_step
            )
            if good_path(path_rise, tight_stim, expected):
                low, high = tight_low, tight_high

    base_rise = Stimulus(reads_rise, low=low, high=high, setup=120.0, max_step=coarse_step)
    base_sh_rise = Stimulus(reads_sh_rise, low=low, high=high, setup=120.0, max_step=coarse_step)
    base_sh_fall = Stimulus(reads_sh_fall, low=low, high=high, setup=120.0, max_step=coarse_step)
    # 2 points/round (ternary search) minimizes total CPU work while 9 parallel
    # tasks across corners keep all workers busy.
    search_points = 2

    own_pool = _sim_pool is None
    sim_pool = _sim_pool or ThreadPoolExecutor(max_workers=jobs)
    try:

        def many_for(
            rpath: ReadPath, make: Callable[[float], Stimulus]
        ) -> Callable[[Sequence[float]], list[bool]]:
            def passes(values: Sequence[float]) -> list[bool]:
                futs = [
                    sim_pool.submit(good_path, rpath, make(v), expected_sh)
                    for v in values
                ]
                return [f.result() for f in futs]

            return passes

        def _search_both_polarities(
            make_rise: Callable[[float], Stimulus],
            make_fall: Callable[[float], Stimulus],
            lo: float,
            hi: float,
        ) -> float:
            """Exact max(limit_rise, limit_fall) without doubling every bisection point."""
            fn_r = many_for(path_rise, make_rise)
            fn_f = many_for(path_fall, make_fall)
            bound_r = search_limit(
                fn_r, lo, hi, points=search_points, resolution=resolution
            )
            # Verify opposite polarity at bound_r; bisect only if it is strictly tighter.
            if bound_r >= hi - resolution or fn_f([bound_r])[0]:
                return bound_r
            return search_limit(
                fn_f, bound_r, hi, points=search_points, resolution=resolution
            )

        def measure_load(load: float) -> tuple[tuple[float, float], tuple[float, float]]:
            stim = replace(
                base_rise, load_ff=load, max_step=1.0, tail=max(0.0, 350.0 - high)
            )
            w = run_path(path_rise, stim)
            errs = read_errors(
                w, stim, expected, registered_output=spec.registered_output
            )
            if errs:
                raise RuntimeError(f"clk_q at {load:g} fF failed: {errs[0]}")
            settle = stim.slew / 2.0
            if spec.registered_output:
                fall = _edge(w, stim.rise(1) + settle, stim.rise(2), rising=False)
                rise = _edge(w, stim.rise(2) + settle, stim.stop, rising=True)
            else:
                fall = _edge(w, stim.fall(1) + settle, stim.rise(1), rising=False)
                rise = _edge(w, stim.fall(2) + settle, stim.rise(2), rising=True)
            if None in rise or None in fall:
                raise RuntimeError(f"Q[0] did not toggle both ways at {load:g} fF")
            return (float(rise[0]), float(rise[1])), (float(fall[0]), float(fall[1]))

        def find_edges() -> list[tuple[tuple[float, float], tuple[float, float]]]:
            futs = [sim_pool.submit(measure_load, ld) for ld in LOADS_FF]
            return [f.result() for f in futs]

        def find_setup() -> float:
            setup_floor = -min(low / 2.0, 150.0)
            setup_hi = max(base_sh_rise.setup, 200.0)
            make_r = lambda s: replace(base_sh_rise, setup=s)
            make_f = lambda s: replace(base_sh_fall, setup=s)
            ok_r, ok_f = (
                sim_pool.submit(good_path, path_rise, make_r(setup_floor), expected_sh),
                sim_pool.submit(good_path, path_fall, make_f(setup_floor), expected_sh),
            )
            if ok_r.result() and ok_f.result():
                return setup_floor
            return _search_both_polarities(make_r, make_f, setup_floor, setup_hi)

        def find_hold() -> float:
            make_r = lambda h: replace(base_sh_rise, hold=h)
            make_f = lambda h: replace(base_sh_fall, hold=h)
            # Bracket tightly first ([0, min(low/2, 240)]), expanding only if needed.
            hi_try = min(low / 2.0, 240.0)
            f0r = sim_pool.submit(good_path, path_rise, make_r(0.0), expected_sh)
            f0f = sim_pool.submit(good_path, path_fall, make_f(0.0), expected_sh)
            fhr = sim_pool.submit(good_path, path_rise, make_r(hi_try), expected_sh)
            fhf = sim_pool.submit(good_path, path_fall, make_f(hi_try), expected_sh)
            if f0r.result() and f0f.result():
                return 0.0
            hi = hi_try
            if not (fhr.result() and fhf.result()):
                hi = low * 0.85
                ok2 = (
                    sim_pool.submit(good_path, path_rise, make_r(hi), expected_sh).result()
                    and sim_pool.submit(good_path, path_fall, make_f(hi), expected_sh).result()
                )
                if not ok2:
                    raise RuntimeError(
                        f"address hold up to {hi:g} ps did not pass at {corner.name}"
                    )
            return _search_both_polarities(make_r, make_f, 0.0, hi)

        def find_min_low() -> float:
            fn = many_for(path_rise, lambda v: replace(base_sh_rise, low=v))
            lo_bound = base_sh_rise.slew
            if probe_rdy_ps is not None:
                cand_lo = max(lo_bound, round(0.7 * probe_rdy_ps))
                if cand_lo < low - resolution and not fn([cand_lo])[0]:
                    lo_bound = cand_lo
            return search_limit(fn, lo_bound, low, points=search_points, resolution=resolution)

        def find_min_high() -> float:
            fn = many_for(
                path_rise, lambda v: replace(base_sh_rise, high=v, tail=max(0.0, 350.0 - v))
            )
            lo_bound = base_sh_rise.slew
            if probe_pre_ps is not None:
                cand_lo = max(lo_bound, round(0.6 * probe_pre_ps))
                if cand_lo < high - resolution and not fn([cand_lo])[0]:
                    lo_bound = cand_lo
            return search_limit(fn, lo_bound, high, points=search_points, resolution=resolution)

        def find_droop() -> tuple[float, float | None]:
            return sim_pool.submit(
                _droop,
                spec,
                path_rise,
                corner,
                osdi,
                out / "droop",
                wires=wires,
                replica=rep,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                timeout_s=timeout_s,
            ).result()

        def find_energy() -> EnergyMeasurement:
            return measure_energy(
                spec,
                corner,
                osdi,
                out / "energy",
                replica=rep,
                sized_controls=sized_controls,
                wire_rc_controls=wire_rc_controls,
                low=low,
                high=high,
                wires=wires,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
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
                replica=rep,
                sized_controls=sized_controls,
                wire_rc_controls=wire_rc_controls,
                jobs=jobs,
                timeout_s=timeout_s,
                circuit=circuit_for_leakage,
                _pool=sim_pool,
            )

        def find_caps() -> dict[str, float]:
            return sim_pool.submit(
                measure_input_caps,
                spec,
                path_rise,
                corner,
                osdi,
                out / "caps",
                wires=wires,
                replica=rep,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                timeout_s=timeout_s,
            ).result()

        with ThreadPoolExecutor(max_workers=9) as orch:
            f_edges = orch.submit(find_edges)
            f_setup = orch.submit(find_setup)
            f_hold = orch.submit(find_hold)
            f_min_low = orch.submit(find_min_low)
            f_min_high = orch.submit(find_min_high)
            f_droop = orch.submit(find_droop)
            f_energy = orch.submit(find_energy)
            f_leakage = orch.submit(find_leakage)
            f_caps = orch.submit(find_caps)

            edges = f_edges.result()
            setup = f_setup.result()
            hold = f_hold.result()
            min_low = f_min_low.result()
            min_high = f_min_high.result()
            droop, max_low = f_droop.result()
            energy = f_energy.result()
            leakage_uw = f_leakage.result()
            caps = f_caps.result()
    finally:
        if own_pool:
            sim_pool.shutdown(wait=True)

    min_period = round(min_low + min_high, 2)
    active_power_mw = energy.read_energy_pj / min_period * 1000.0 + leakage_uw * 1e-3
    return CornerTiming(
        clk_q_rise=tuple(round(e[0][0], 2) for e in edges),
        clk_q_fall=tuple(round(e[1][0], 2) for e in edges),
        q_rise_slew=tuple(round(e[0][1], 2) for e in edges),
        q_fall_slew=tuple(round(e[1][1], 2) for e in edges),
        loads_ff=LOADS_FF,
        setup=round(setup, 2),
        hold=round(hold, 2),
        min_low=round(min_low, 2),
        min_high=round(min_high, 2),
        min_period=min_period,
        droop=round(droop, 3),
        max_low=None if max_low is None else round(max_low, 1),
        aborted=len(aborted),
        read_energy_pj=round(energy.read_energy_pj, 4),
        read_energy_0_pj=round(energy.read_energy_0_pj, 4),
        read_energy_1_pj=round(energy.read_energy_1_pj, 4),
        bit_energy_fj=round(energy.bit_energy_fj, 3),
        fj_per_bit=round(energy.fj_per_bit, 3),
        clk_energy_pj=round(energy.clk_energy_pj, 4),
        q_rise_energy_fj=energy.q_rise_energy_fj,
        q_fall_energy_fj=energy.q_fall_energy_fj,
        leakage_uw=round(leakage_uw, 6),
        active_power_mw=round(active_power_mw, 4),
        power_source="measured",
        clk_cap=caps.get("CLK"),
        resetn_cap=caps.get("RESETN"),
        address_cap=caps.get("A[0]"),
    )


def circuit_digest(
    spec: BromSpec,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    path: ReadPath | None = None,
) -> str:
    """Stable SHA-256 of the characterized reduced circuit + loads."""
    rep = replica or ReplicaSpec()
    a, b = read_words(spec)
    rp = path or read_path(
        spec,
        worst_words(spec, zero_word=b, watched_bit=0),
        (a, b),
        (0,),
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    payload = {
        "spec": asdict(spec),
        "replica": asdict(rep),
        "sized_controls": sized_controls,
        "wire_rc_controls": wire_rc_controls,
        "devices": [
            (d.name, d.nodes, d.spec.model, d.spec.gate_length, d.spec.fins, d.spec.fingers)
            for d in rp.devices
        ],
        "loads": [asdict(x) for x in rp.loads],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def characterize_brom(
    spec: BromSpec,
    corners: Sequence[str] = ("typical", "fast", "slow"),
    osdi: Path | None = None,
    out: Path | None = None,
    *,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    wires: bool = True,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    jobs: int = 6,
    resolution: float = 10.0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Characterize ``spec`` across ``corners`` and return a timing report dict.

    The returned dict is directly consumable by
    :func:`chipforge_asap7.brom.package.load_timing_report` and
    :func:`chipforge_asap7.brom.views.brom_macro_liberty`.
    """
    rep = replica or ReplicaSpec()
    out_dir = Path(out) if out is not None else Path("build/brom_reduced_timing")
    out_dir.mkdir(parents=True, exist_ok=True)
    osdi_path = default_osdi(out_dir / "_osdi") if osdi is None else Path(osdi).resolve()

    a, b = read_words(spec)
    c_rise = build_macro_circuit(
        spec,
        worst_words(spec, zero_word=b, watched_bit=0),
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    c_fall = build_macro_circuit(
        spec,
        worst_words(spec, zero_word=a, watched_bit=0),
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    path_rise = _reduce_circuit(spec, c_rise, (a, b), (0,))
    path_fall = _reduce_circuit(spec, c_fall, (a, b), (0,))
    ep = _build_energy_paths(
        spec,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )

    canon_corners: list[str] = []
    for raw in corners:
        c = normalize_corner(raw)
        if c not in canon_corners:
            canon_corners.append(c)

    measured: dict[str, dict[str, Any]] = {}
    failed: dict[str, str] = {}
    corner_workers = max(1, min(len(canon_corners), jobs))

    with ThreadPoolExecutor(max_workers=jobs) as shared_pool:

        def _run_corner(cname: str) -> tuple[str, dict[str, Any] | None, str | None]:
            try:
                ct = characterize_corner(
                    spec,
                    CORNERS[cname],
                    osdi_path,
                    out_dir / cname,
                    replica=rep,
                    sized_controls=sized_controls,
                    wire_rc_controls=wire_rc_controls,
                    wires=wires,
                    wire_cap_ff_per_um=wire_cap_ff_per_um,
                    jobs=jobs,
                    resolution=resolution,
                    timeout_s=timeout_s,
                    path_rise=path_rise,
                    path_fall=path_fall,
                    energy_paths=ep,
                    circuit_for_leakage=c_rise,
                    _sim_pool=shared_pool,
                )
                return (
                    cname,
                    {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(ct).items()},
                    None,
                )
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                return cname, None, str(exc)

        if corner_workers > 1:
            with ThreadPoolExecutor(max_workers=corner_workers) as cpool:
                for cname, entry, err in cpool.map(_run_corner, canon_corners):
                    if entry is not None:
                        measured[cname] = entry
                    elif err is not None:
                        failed[cname] = err
        else:
            for cname in canon_corners:
                _, entry, err = _run_corner(cname)
                if entry is not None:
                    measured[cname] = entry
                elif err is not None:
                    failed[cname] = err

    cap_used = dict(BROM_WIRE_C_FF_PER_UM)
    if wire_cap_ff_per_um is not None:
        cap_used.update(wire_cap_ff_per_um)

    report = {
        "format": REPORT_FORMAT,
        "architecture": "brom",
        "macro": path_rise.circuit_name,
        "spec": asdict(spec),
        "replica": asdict(rep),
        "sized_controls": sized_controls,
        "wire_rc_controls": wire_rc_controls,
        "circuit_sha256": circuit_digest(
            spec,
            replica=rep,
            sized_controls=sized_controls,
            wire_rc_controls=wire_rc_controls,
            path=path_rise,
        ),
        "depth": spec.depth,
        "bits": spec.bits,
        "ways": spec.ways,
        "banks": spec.banks,
        "watched_bit": 0,
        "read_words": [a, b],
        "address_bits_toggled": list(range(spec.address_bits)),
        "devices_simulated": len(path_rise.devices),
        "devices_removed": path_rise.removed,
        "input_slew_ps": Stimulus((0,)).slew,
        "loads_ff": list(LOADS_FF),
        "nominal_load_ff": NOMINAL_LOAD_FF,
        "wires": "estimated" if wires else "ideal",
        "wire_cap_ff_per_um": cap_used if wires else None,
        "extracted": False,
        "timing_qualified": False,
        "power_source": "measured",
        "corners": measured,
        "failed": failed,
    }
    (out_dir / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare_pex_timing(
    spec: BromSpec,
    words: Sequence[int],
    parasitics: Mapping[str, Any],
    *,
    corners: Sequence[str] = ("typical",),
    out_dir: str | Path | None = None,
    osdi: Path | None = None,
    self_timed: bool = True,
    replica: ReplicaSpec | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    load_ff: float = NOMINAL_LOAD_FF,
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> list[Any]:
    """Compare analytical vs KPEX+FasterCap PEX ``clk_q`` on the reduced netlist.

    Auto-discovered hook for :func:`chipforge_asap7.brom.extraction.compare_brom_pex`.
    Runs paired BSIM-CMG 107 ``ngspice`` transients (analytical wire-RC ladders vs
    extracted ``parasitics`` ladders) on the identical reduced :class:`ReadPath`
    across ``corners``, returning :class:`BromCornerPexComparison` records.
    """
    from .extraction import BromCornerPexComparison

    if not self_timed:
        raise ValueError("compare_pex_timing requires self_timed=True")

    rep = replica or ReplicaSpec()
    root = Path(out_dir) if out_dir is not None else Path("build/brom_pex_compare")
    root.mkdir(parents=True, exist_ok=True)
    osdi_path = default_osdi(root / "_osdi") if osdi is None else Path(osdi).resolve()

    # Select a bit and read pair exercising both 1 and 0 transitions in `words`,
    # preferring the complement address pair (toggling every address bit + both banks).
    a_comp, b_comp = read_words(spec)
    bit, w_one, w_zero = 0, 0, min(1, spec.depth - 1)
    found = False
    for b_idx in range(spec.bits):
        va = (words[a_comp] >> b_idx) & 1
        vb = (words[b_comp] >> b_idx) & 1
        if va != vb:
            bit = b_idx
            w_one, w_zero = (a_comp, b_comp) if va == 1 else (b_comp, a_comp)
            found = True
            break
    if not found:
        for b_idx in range(spec.bits):
            ones = [addr for addr, w in enumerate(words) if (w >> b_idx) & 1]
            zeros = [addr for addr, w in enumerate(words) if not ((w >> b_idx) & 1)]
            if ones and zeros:
                bit, w_one, w_zero = b_idx, ones[0], zeros[-1]
                break

    q_net = f"Q[{bit}]"
    rp = read_path(spec, words, (w_one, w_zero), (bit,), replica=rep)
    canon_corners = [resolve_corner(c) for c in corners]

    def _run_one(
        task: tuple[BromCorner, bool],
    ) -> tuple[float, float, list[str]]:
        c, use_pex = task
        tag = "pex" if use_pex else "ana"
        est = estimate_timing(spec, c.name, self_timed=True, replica=rep)
        low = max(500.0, round(est.min_low * 1.15))
        high = max(500.0, round(est.min_high * 1.15))
        errs: list[str] = []
        rise_ps: float | None = None
        fall_ps: float | None = None
        for attempt in range(3):
            stim = Stimulus(
                (w_one, w_zero, w_one),
                low=low,
                high=high,
                load_ff=load_ff,
                max_step=1.0,
                tail=max(high, 400.0),
            )
            w = simulate(
                spec,
                rp,
                stim,
                c,
                osdi_path,
                (q_net,),
                root / f"{c.name}_{tag}_try{attempt}",
                wires=not use_pex,
                replica=rep,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                pex_parasitics=parasitics if use_pex else None,
                timeout_s=timeout_s,
            )
            errs = read_errors(
                w,
                stim,
                (1, 0, 1),
                registered_output=spec.registered_output,
                net=q_net,
            )
            settle = stim.slew / 2.0
            if spec.registered_output:
                fall_ps, _ = _edge(w, stim.rise(1) + settle, stim.rise(2), rising=False, net=q_net)
                rise_ps, _ = _edge(w, stim.rise(2) + settle, stim.stop, rising=True, net=q_net)
            else:
                fall_ps, _ = _edge(w, stim.fall(1) + settle, stim.rise(1), rising=False, net=q_net)
                rise_ps, _ = _edge(w, stim.fall(2) + settle, stim.rise(2), rising=True, net=q_net)
            if not errs and rise_ps is not None and fall_ps is not None:
                return float(rise_ps), float(fall_ps), []
            low *= 2.0
            high *= 2.0
        if rise_ps is None:
            errs.append(f"{q_net} missing rising transition")
        if fall_ps is None:
            errs.append(f"{q_net} missing falling transition")
        return float(rise_ps or 0.0), float(fall_ps or 0.0), errs

    sim_tasks = [(c, use_pex) for c in canon_corners for use_pex in (False, True)]
    if jobs <= 1 or len(sim_tasks) <= 1:
        results = [_run_one(t) for t in sim_tasks]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(sim_tasks))) as pool:
            results = list(pool.map(_run_one, sim_tasks))

    rows: list[BromCornerPexComparison] = []
    for idx, c in enumerate(canon_corners):
        ana_r, ana_f, ana_err = results[2 * idx]
        pex_r, pex_f, pex_err = results[2 * idx + 1]
        ana_max = max(ana_r, ana_f)
        pex_max = max(pex_r, pex_f)
        delta = 100.0 * (pex_max - ana_max) / ana_max if ana_max > 0.0 else 0.0
        rows.append(
            BromCornerPexComparison(
                corner=c.name,
                bit=bit,
                bank="bottom" if spec.banks == 2 else "single",
                analytical_clk_q_rise_ps=round(ana_r, 2),
                analytical_clk_q_fall_ps=round(ana_f, 2),
                pex_clk_q_rise_ps=round(pex_r, 2),
                pex_clk_q_fall_ps=round(pex_f, 2),
                clk_q_delta_pct=round(delta, 2),
                analytical_passed=not ana_err,
                pex_passed=not pex_err,
                source="reduced_timing",
                pex_errors=tuple(pex_err),
            )
        )
    return rows


def load_report(path: Path, spec: BromSpec | None = None) -> dict[str, CornerTiming]:
    """Load a ``chipforge-asap7-brom-timing/1`` JSON report into :class:`CornerTiming`."""
    raw = json.loads(Path(path).read_text())
    if raw.get("format") != REPORT_FORMAT:
        raise ValueError(f"{path} is not a {REPORT_FORMAT} report")
    if spec is not None and "spec" in raw:
        expected = asdict(spec)
        for key, value in raw["spec"].items():
            if key in expected and expected[key] != value:
                raise ValueError(
                    f"timing report spec mismatch on {key}: {value!r} != {expected[key]!r}"
                )
    return {
        normalize_corner(name): CornerTiming(
            **{
                k: tuple(v) if isinstance(v, list) else v
                for k, v in entry.items()
            }
        )
        for name, entry in raw["corners"].items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``asap7 rom brom-reduced-timing``."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--word-bits", "--bits", dest="bits", type=int, required=True)
    p.add_argument(
        "--column-mux", "--ways", dest="ways", type=int, choices=(1, 2, 4, 8), default=1
    )
    p.add_argument("--banks", type=int, choices=(1, 2), default=1)
    p.add_argument("--fins", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--vt", choices=("rvt", "lvt", "slvt", "sram"), default="rvt")
    p.add_argument("--keeper-fins", type=int, choices=(0, 1, 2, 3), default=0)
    p.add_argument("--keeper-stack", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--unregistered", action="store_true", help="Characterize unregistered output")
    p.add_argument("--replica-guard-pairs", type=int, default=4)
    p.add_argument("--replica-extra-blocks", type=int, default=1)
    p.add_argument("--replica-share", type=int, default=1)
    p.add_argument("--sized-controls", action="store_true")
    p.add_argument("--wire-rc-controls", action="store_true")
    p.add_argument("--no-wires", action="store_true", help="Use ideal wires (no RC ladders)")
    p.add_argument("--corners", default="tt,ff,ss")
    p.add_argument("--osdi", type=Path, default=None)
    p.add_argument("--out", "--output-dir", dest="out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resolution", type=float, default=10.0)
    p.add_argument("--timeout-s", type=float, default=600.0)
    args = p.parse_args(argv)

    spec = BromSpec(
        depth=args.depth,
        bits=args.bits,
        ways=args.ways,
        fins=args.fins,
        vt=args.vt,
        keeper_fins=args.keeper_fins,
        keeper_stack=args.keeper_stack,
        registered_output=not args.unregistered,
        banks=args.banks,
    )
    rep = ReplicaSpec(
        guard_pairs=args.replica_guard_pairs,
        extra_blocks=args.replica_extra_blocks,
        share=args.replica_share,
    )
    corners = [c.strip() for c in args.corners.split(",") if c.strip()]
    report = characterize_brom(
        spec,
        corners=corners,
        osdi=args.osdi,
        out=args.out,
        replica=rep,
        sized_controls=args.sized_controls,
        wire_rc_controls=args.wire_rc_controls,
        wires=not args.no_wires,
        jobs=args.jobs,
        resolution=args.resolution,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
