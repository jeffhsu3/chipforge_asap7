"""Scalable reduced-netlist BSIM-CMG 107 SPICE Liberty characterizer for split-6T 1RW SRAM.

Reduces an arbitrary ``sram6t`` macro (from ``32x2`` up through ``512x64`` /
``4096x64``) to a topology-preserving transient netlist with:

- full periphery (enable latch, edge controller, mode gates, literal inverters,
  select/rank rows, replica row, active wordline slice drivers) and folded
  identical parallel fingers;
- reduced ``Xreplica`` keeping ``replica_cells`` active pull-down cells, folded
  parallel replica-load rows on ``RWLR``, and exact merged passive bitline loads;
- 2 instrumented bit columns (``Xbit0`` near the band and ``Xbit_far`` at the
  far end of the upper stack, or bit 1 in the lower half when ``bits == 2``),
  each keeping ``active_slots`` real bitcells per row/side plus ``col_cap_6t``,
  ``dummy_6t``, ``end_row_6t``, and ``io6t_spine_block``, with omitted passive
  bitcells replaced by exact BSIM-CMG ``nmos_sram`` off-pass-gate drain/leakage
  devices and omitted ``(bits - 2)`` columns replaced by exact gate + wire loads;
- optional distributed M2 bitline RC, M3 wordline pi-ladder RC, and M5
  ``SAE``/``wrena``/``wrenan``/``DL``/``DOUT`` vertical riser RC
  (``wire_rc=True`` / ``wire_model="rc"``), or lumped ``macro_bench`` wire
  capacitance (``wire_rc=False`` / ``wire_model="bench"``) for apples-to-apples
  reduced-vs-full validation;
- dual-ammeter supply rails (``V_vdd_periph`` feeding periphery + replica and
  ``V_vdd_col`` feeding the 2 instrumented columns + their ``DIN`` latches) so
  one transient yields exact scaled mode energy
  ``E_mode(bits) = E_periph + (bits / 2) * E_2cols - E_ext_load``.

100% ``gdstk``-free: emits :class:`~chipforge_asap7.sram_liberty.SramCornerTiming`
records with ``source="spice"`` and writes ``chipforge_asap7.sram_timing.v1``
JSON reports directly consumable by :func:`chipforge_asap7.sram6t.views.macro_liberty`
and :func:`chipforge_asap7.sram6t.views.write_views`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..devices.io_column_270 import sideways_block_netlist
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_netlist import Transistor
from ..devices.rom_timing import CORNERS, RomCorner
from ..devices.rom_timing import default_osdi as _rom_default_osdi
from ..devices.rom_wire import OHM_PER_UM, WIRE_FF_PER_UM
from ..devices.spice import (
    _osdi_command_path,
    compile_bsimcmg107,
    find_default_bsimcmg107_source,
    translate_asap7_model,
)
from ..sram1r1w.macro_bench import _crossings, _node, _osdi_netlist
from ..sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    SRAM_CORNERS,
    SramCornerTiming,
    normalize_corner,
    save_sram_timing_report,
)
from .band_wires import (
    b_wires,
    band_height_um,
    replica_trunk_um,
    sae_link_um,
    spine_wires,
    tapped_gate_ohm,
    track_ohm,
)
from .column import (
    BITCELL_NETLIST,
    CAP_NETLIST,
    DUMMY_NETLIST,
    MUX,
    io_spec,
)
from .column_bench import SLOT_UM, SPINE_ENTRY_UM, bitline_ff
from .macro_bench import Cycle, _drop_shorted, initial_bit
from .periphery import (
    BITCELL_NM,
    COLUMN_UM,
    GATE_PITCH_NM,
    HALF_END_NM,
    PRECHN_FINS_PER_BIT,
    SAE_FINS_PER_BIT,
    SELECT_FINS_PER_BIT,
    SIDES,
    STRIP_OVERHANG_NM,
    WRENA_FINS_PER_BIT,
    MacroSpec,
    b_driver_rows,
    latch_track_rc,
    m3_line_ff_per_um,
    macro_devices,
    prechn_chain_idle,
    split_replica_row,
    wordline_net,
    wordline_ohm_per_um,
)
from .replica import REPLICA_CELL, REPLICA_CELL_NETLIST, replica_nets, replica_slots
from .views import macro_liberty

__all__ = [
    "CAP_M2_FF_PER_UM",
    "CAP_M3_FF_PER_UM",
    "CAP_M4_FF_PER_UM",
    "CAP_M5_FF_PER_UM",
    "COLUMNS_PER_SEGMENT",
    "LADDER_SEGMENTS",
    "LeakageBreakdown",
    "ReducedCycleResult",
    "ReducedMacroNetlist",
    "characterize_corner",
    "characterize_macro",
    "default_active_slots",
    "estimate_area_um2",
    "main",
    "measure_energy",
    "measure_input_caps",
    "measure_leakage",
    "reduced_macro_netlist",
    "resolve_osdi",
    "run_reduced_cycles",
    "save_sram_timing_report",
    "stack_segments",
]

#: Segments per distributed pi-ladder RC line.
LADDER_SEGMENTS = 4
#: Columns per segment of a wordline or M5 riser past 32 columns a side, where
#: four segments put 8 or more columns' gates on each tap.
COLUMNS_PER_SEGMENT = 8


def stack_segments(columns: int) -> int:
    """Pi-ladder segments for a line across `columns` columns of a stack."""
    return LADDER_SEGMENTS if columns <= 32 else -(-columns // COLUMNS_PER_SEGMENT)

#: FasterCap-calibrated ASAP7 interconnect capacitances (fF/um).
CAP_M2_FF_PER_UM = WIRE_FF_PER_UM  # 0.200
CAP_M3_FF_PER_UM = WIRE_FF_PER_UM  # 0.200
CAP_M4_FF_PER_UM = 0.159
CAP_M5_FF_PER_UM = 0.135

#: ``PRECHN`` at half the supply to ``PN`` low, ps: what CLK's high pulse
#: has to outlast ``CLK -> PRECHN`` by so that ``LCK = NAND(CLKB, PN)`` stays
#: high.  ``PN`` reaches 0.2 V 10 to 23 ps after (reduced netlist, slow
#: corner, 64 x 2 to 1024 x 128).
LATCH_REOPEN_GUARD_PS = 30.0

#: Map short Liberty corner key -> ``devices.rom_timing.CORNERS`` key.
_SHORT_TO_ROM_CORNER: dict[str, str] = {
    "tt": "typical",
    "ff": "fast",
    "ss": "slow",
}

#: ngspice convergence/abort diagnostics.
_OP_FAILED_RE = re.compile(
    r"operating point could not be simulated|Timestep too small|"
    r"tran simulation\(s\) aborted|run simulation\(s\) aborted",
    re.IGNORECASE,
)
_SLICE_DEV_RE = re.compile(r"^MW[SD]([UL])([LR])(\d+)_")
_LATCH_DEV_RE = re.compile(r"^MA(\d+)_M([PN][IFOT])(\d+)$")
#: A latch row's first clock inverter, ``CK = NOT(LCK)``.
_LATCH_CLOCK_DEV_RE = re.compile(r"^MA(\d+)_M[PN]C$")
_LATCH_CK_RE = re.compile(r"^MA(\d+)_M[PN]C$")

#: A gate row's transistor, by its gate's output: ``M<row><M[PN]>_<out>_<finger>``.
_GATE_DEV_RE = re.compile(r"^M([A-Z]+\d*)_M[PN]_(.+)_(\d+)$")
#: Fingers from which a gate of a row stands behind half its input's track.
LONG_GATE_FINGERS = 16
#: M4 of a spine line's trunk past the span between its driver's column and
#: its riser, um: the jogs at both.
TRUNK_JOG_UM = 2.0
#: Nodes a half of ``RB``'s load, or of a rail's way from its riser to an end.
RAIL_SEGMENTS = 4

#: Logic-level tolerance (fraction of VDD) for pass/fail functional checks.
_LEVEL_TOL = 0.20
#: Transient end-time tolerance (ns).
_STOP_TOL_NS = 1e-3


# ── Worktree-aware OSDI & solver utilities ────────────────────────────────────


def _git_common_root() -> Path | None:
    """Resolve the main repository root even inside a git worktree."""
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


def resolve_osdi(build: Path | None = None) -> Path:
    """Locate or compile ``BSIMCMG107.osdi`` (worktree-aware)."""
    env = os.environ.get("BSIMCMG107_OSDI")
    if env and Path(env).is_file():
        return Path(env).resolve()

    candidates: list[Path] = []
    if build is not None:
        b = Path(build)
        candidates.extend((b / "BSIMCMG107.osdi", b / "model" / "BSIMCMG107.osdi"))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        (
            repo_root / "build" / "sram6t" / "model" / "BSIMCMG107.osdi",
            repo_root / "build" / "brom_timing" / "model" / "BSIMCMG107.osdi",
            repo_root / "build" / "rom_timing" / "model" / "BSIMCMG107.osdi",
        )
    )
    common = _git_common_root()
    if common is not None:
        candidates.extend(
            (
                common / "build" / "sram6t" / "model" / "BSIMCMG107.osdi",
                common / "build" / "brom_timing" / "model" / "BSIMCMG107.osdi",
                common / "build" / "rom_timing" / "model" / "BSIMCMG107.osdi",
            )
        )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    target = Path(build) if build is not None else repo_root / "build" / "sram6t" / "model"
    try:
        return _rom_default_osdi(target).resolve()
    except FileNotFoundError:
        pass

    source = find_default_bsimcmg107_source()
    if source is None:
        raise FileNotFoundError(
            "no BSIM-CMG 107 OSDI or source found: set BSIMCMG107_OSDI or BSIMCMG107_SOURCE"
        )
    out = target / "BSIMCMG107.osdi"
    out.parent.mkdir(parents=True, exist_ok=True)
    return compile_bsimcmg107(source, out).resolve()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rom_corner(corner: str) -> tuple[str, RomCorner]:
    short = normalize_corner(corner)
    return short, CORNERS[_SHORT_TO_ROM_CORNER[short]]


@cache
def _supports_klu(simulator: str) -> bool:
    res = subprocess.run(
        [simulator, "--version"], check=False, capture_output=True, text=True
    )
    return "Compiled with KLU" in (res.stdout + res.stderr)


@cache
def _spine_device_count() -> int:
    text = sideways_block_netlist(io_spec(), name="io6t_spine_block")
    return sum(1 for ln in text.splitlines() if ln.startswith("M"))


def _full_macro_device_count(spec: MacroSpec) -> int:
    """Exact transistor count of the unreduced ``macro_cdl(spec)`` without emitting it."""
    periph = len(macro_devices(spec))
    per_col = 2 * MUX * spec.wordlines * 6 + 2 * MUX * 6 + _spine_device_count()
    end_rows = 12 * (spec.wordlines + 2)
    return periph + (spec.bits + 1) * per_col + end_rows


def estimate_area_um2(spec: MacroSpec) -> float:
    """``gdstk``-free macro footprint area estimate (um^2) matching ``docs/sram_6t.md``."""
    half_nm = HALF_END_NM + (spec.wordlines + 2) * BITCELL_NM
    width_um = (2 * half_nm + io_spec().width + 2 * STRIP_OVERHANG_NM) / 1000.0
    # Band height scales with latch rows + slice strips + replica column (~10.6..21.4 um).
    n_latch_rows = len(spec.access_latches)
    band_um = 9.4 + 0.55 * n_latch_rows + 0.14 * spec.bits + 0.025 * spec.wordlines
    end_rows_um = 4 * 0.324
    stacks_um = spec.bits * COLUMN_UM
    height_um = band_um + end_rows_um + stacks_um
    return round(width_um * height_um, 4)


# ── Reduced netlist construction ──────────────────────────────────────────────


def default_active_slots(spec: MacroSpec) -> tuple[int, ...]:
    """Default active wordline slots per side: ``0`` (far end), ``1`` (twin), and ``wordlines - 1``."""
    return tuple(sorted({0, 1, spec.wordlines - 1}))


@dataclass(frozen=True)
class ReducedMacroNetlist:
    """Topology-preserving reduced SPICE netlist for a split-6T 1RW SRAM macro."""

    spec: MacroSpec
    active_slots: tuple[int, ...]
    bit_near: int
    bit_far: int
    wire_model: Literal["rc", "bench", "none"]
    subckt_name: str
    pins: tuple[str, ...]
    netlist: str
    models: frozenset[str]
    full_device_count: int
    reduced_device_count: int
    reduction_ratio: float
    reduction_stats: dict[str, Any]
    idle_nodes: dict[str, int]
    active_replica_rows: tuple[tuple[str, int], ...]
    far_sae_node: str

    @property
    def watched_bits(self) -> tuple[int, int]:
        return (self.bit_near, self.bit_far)

    def col_instance(self, bit: int) -> str:
        """Subcircuit instance name of instrumented bit ``bit`` inside ``Xm``."""
        if bit == self.bit_near:
            return "xm.xbit0"
        if bit == self.bit_far:
            return "xm.xbit_far"
        raise ValueError(
            f"bit {bit} is not instrumented (watched_bits={self.watched_bits})"
        )

    def cell_instance(self, address: int, bit: int) -> str:
        """Full hierarchical instance path of bitcell ``(address, bit)`` inside ``Xm``."""
        where = self.spec.location(address)
        slot = int(where["wordline"])
        if slot not in self.active_slots:
            raise ValueError(
                f"address {address} (slot {slot}) not in active_slots={self.active_slots}"
            )
        return f"{self.col_instance(bit)}.x{str(where['side']).lower()}_{where['row']}_{slot}"


def _resolve_wire_model(
    wire_rc: bool, wire_model: Literal["rc", "bench", "none"] | None
) -> Literal["rc", "bench", "none"]:
    if wire_model is not None:
        if wire_model not in ("rc", "bench", "none"):
            raise ValueError(
                f"wire_model must be 'rc', 'bench', or 'none', got {wire_model!r}"
            )
        return wire_model
    return "rc" if wire_rc else "bench"


def _latch_tap(row: RomAddressLatchRowSpec, latch: int) -> str:
    """The suffix of `latch`'s node on its row's clock tracks: its side of
    the row's lead."""
    return "_r" if latch >= row.lead_slot else "_l"


def _latch_clock_nodes(red: ReducedMacroNetlist) -> tuple[str, ...]:
    """The far nodes of every latch row's ``CKP``, the later of a latch's two
    clocks: both ends of its track, or the net where that is one node."""
    nodes = []
    for c, row in enumerate(red.spec.latch_rows):
        ends = [f"_{side}" for side in latch_track_rc(row)] if red.wire_model == "rc" else [""]
        nodes += [f"xm.a{c}_ckp{end}" for end in ends]
    return tuple(nodes)


def _spine_nets() -> list[str]:
    """The macro's nets on the spine lines."""
    return ["SAE", "wrena", "wrenan", "PRECHN",
            *(f"{n}[{r}]" for n in ("YSEL", "YSELN", "YSEL_R", "YSELN_R") for r in range(MUX))]  # fmt: skip


def _latch_track_lines(row: RomAddressLatchRowSpec, root: str) -> list[str]:
    """One of `row`'s two clock tracks from `root`, the net at its lead, out
    to each end (`latch_track_rc`): one node a side, with the side's wire
    and every latch of it (`_latch_tap`).

    A node to every few latches was drawn first and is no better a model of
    the last latch; with some fifty such nodes ngspice (KLU) stopped on a
    time step too small in the first cycles of a 1024x128 at the slow corner,
    and with these it runs."""
    lines = []
    for side, (ohm, ff) in latch_track_rc(row).items():
        node = f"{root}_{side}"
        lines.append(f"R_{node} {root} {node} {ohm:.4f}")
        lines.append(f"C_{node} {node} vss {ff:.5f}f")
    return lines


def _emit_pi_ladder(
    prefix: str,
    root: str,
    total_ohms: float,
    total_ff: float,
    *,
    segments: int = LADDER_SEGMENTS,
    gnd: str = "0",
    far_node: str | None = None,
) -> tuple[list[str], list[str]]:
    """Emit a ``segments``-stage distributed pi-ladder RC network.

    Returns ``(spice_lines, tap_nodes)`` where ``tap_nodes[0] == root`` and
    ``tap_nodes[segments]`` is the far end (``far_node`` if supplied).
    """
    taps = [
        root,
        *(f"{root}_r{prefix}_{s}" for s in range(1, segments)),
        far_node if far_node is not None else f"{root}_r{prefix}_{segments}",
    ]
    r_seg = max(total_ohms / segments, 1e-3)
    c_seg = total_ff / segments
    lines: list[str] = []
    for s in range(segments):
        a, b = taps[s], taps[s + 1]
        lines.append(f"R_{prefix}_{s} {a} {b} {r_seg:.4f}")
        if c_seg > 1e-6:
            lines.append(f"C_{prefix}_{s}a {a} {gnd} {0.5 * c_seg:.5f}f")
            lines.append(f"C_{prefix}_{s}b {b} {gnd} {0.5 * c_seg:.5f}f")
    return lines, taps


def _emit_wire(tag: str, a: str, b: str, *, m4: float = 0.0, m5: float = 0.0, tracks: int = 1) -> list[str]:
    """`m4` and `m5` um of wire from `a` to `b` as one pi section (the M5 on
    `tracks` parallel tracks)."""
    ohm = OHM_PER_UM["M4"] * m4 + OHM_PER_UM["M5"] * m5 / tracks
    ff = CAP_M4_FF_PER_UM * m4 + CAP_M5_FF_PER_UM * m5 * tracks
    return [f"R_{tag} {a} {b} {max(ohm, 1.0):.4f}",
            f"C_{tag}_a {a} vss {ff / 2:.5f}f",
            f"C_{tag}_b {b} vss {ff / 2:.5f}f"]  # fmt: skip


class _BandWires:
    """The centre band's ``B`` lines, ``RB`` and long gates in the reduced
    netlist: where each transistor's terminals are on their wires
    (`node`), and the wires (`lines`).  Lengths are `band_wires`'.

    A ``B`` line's four rails are ladders from where their risers land to
    each end, with every word slot's slice at its place on them; with
    `MacroSpec.b_split` each of the line's four driver units is on its own
    nodes.  ``RB``'s two loads are ladders along its M2 track, with
    ``RWLR``'s NAND at the far end of the first."""

    def __init__(self, spec: MacroSpec) -> None:
        self.spec = spec
        self.halves = [h for h, bits in spec.halves.items() if bits]
        self.b = [b_wires(spec, j) for j in range(4)]
        self.stage = len(spec.b_fingers) - 3  # the split lines' last shared one
        self.fingers = {("C", g.out): g.fingers for g in spec.controller.gates}
        for tag, row in (("W", spec.mode), ("N", spec.literals), ("S", spec.select)):
            self.fingers |= {(tag, g.out): g.fingers for g in row.gates}
        for r in range(spec.prechn_rows):  # PRECHN's own gates have `prechn_row_wiring`
            self.fingers |= {(f"P{r}", g.out): g.fingers for g in spec.driver_row.gates if g.out.startswith("SAE")}
        rows = [(0, spec.replica)] if not spec.b_split else split_replica_row(spec)
        for k, (_, row) in enumerate(rows):
            self.fingers |= {(f"R{k or ''}", g.out): g.fingers for g in row.gates}
        for cells in b_driver_rows(spec):
            for side, (_, row, _) in zip(SIDES, cells, strict=True):
                self.fingers |= {(f"D{h}{side}", g.out): g.fingers for h in spec.halves for g in row.gates}
        self.long: dict[str, tuple[str, int]] = {}  # a long gate's node -> its net, its fingers

    def rail_node(self, half: str, side: str, slot: int) -> str:
        """The node of ``B[slot % 4]``'s rail by which `slot`'s slice hangs."""
        j = slot % 4
        at, riser = (slot + 0.5) * SLOT_UM, self.b[j].outer[side]
        way, k = ("o", riser) if at < riser else ("i", self.b[j].inner[side])
        tap = round(abs(at - riser) / k * RAIL_SEGMENTS) if k > 0 else 0
        root = f"b_{j}_f{half}{side}".lower()
        return f"{root}_{way}{tap}" if tap else root

    def node(self, device: str, terminal: str, net: str) -> str:
        """`net`'s node at a `device`'s ``gate`` or its drain and source."""
        m = _GATE_DEV_RE.match(device)
        if m is None:
            return net
        row, out, finger = m[1], m[2], int(m[3])
        unit = row[1:].lower() if self.spec.b_split and re.fullmatch("D[UL][LR]", row) else ""
        if terminal != "gate":
            return f"{net}_o{unit}" if unit and re.fullmatch(r"b_\d", net) else net
        if unit and net.startswith("b_"):
            net = f"{net}_i{unit}"
        elif self.spec.b_split and row.startswith("R"):
            if net == "rb":
                if out == "RPWN":
                    return "rb_end"
                tap = min(finger * RAIL_SEGMENTS // self.fingers[row, out], RAIL_SEGMENTS - 1)
                return f"rb_x0_{RAIL_SEGMENTS - 1 - tap}" if out == "RBX0" else f"rb_x1_{tap}"
            if out != "RWLR" and net == f"rb_t{self.stage}":
                net = f"{net}_w"
        elif row == "R" and net == "rb":
            net = "rb_w"
        elif row.startswith("P") and net == _node(self.spec.sae_link or ""):
            net = f"{net}_w"
        fingers = self.fingers.get((row, out), 0)
        if fingers < LONG_GATE_FINGERS:
            return net
        gate = f"{net}_g{_node(out)}"
        self.long[gate] = (net, fingers)
        return gate

    def lines(self) -> list[str]:
        """Every wire, once `node` has been asked for all the transistors."""
        spec, out = self.spec, []
        for gate, (net, fingers) in self.long.items():
            out.append(f"R_{gate} {net} {gate} {tapped_gate_ohm(fingers) / 2:.4f}")
            out.append(f"C_{gate} {gate} vss {CAP_M2_FF_PER_UM * fingers * GATE_PITCH_NM / 1000:.5f}f")
        for j, w in enumerate(self.b):
            b = f"b_{j}"
            source = f"{b}_t{self.stage}" if spec.b_split else b
            out += _emit_wire(f"{b}_hd", source, f"{b}_hd", m4=w.head)
            for side, um in zip("lr", w.sides, strict=True):
                if not spec.b_split:
                    out += _emit_wire(f"{b}_s{side}", f"{b}_hd", f"{b}_o{side}", m4=um)
                    continue
                for h, link in zip("ul", w.links, strict=True):
                    if h.upper() not in self.halves:
                        continue
                    if side == "l":
                        out += _emit_wire(f"{b}_k{h}", f"{b}_hd", f"{b}_k{h}", m5=link)
                    out += _emit_wire(f"{b}_i{h}{side}", f"{b}_k{h}", f"{source}_i{h}{side}", m4=um)
                if len(self.halves) == 2:
                    out += _emit_wire(f"{b}_v{side}", f"{b}_ou{side}", f"{b}_ol{side}", m5=w.between)
            for h, feed in zip("ul", w.feeds, strict=True):
                if h.upper() not in self.halves:
                    continue
                if spec.b_split:
                    out += _emit_wire(f"{b}_x{h}", f"{b}_o{h}l", f"{b}_o{h}r", m4=w.across)
                for side in "lr":
                    drive, root = f"{b}_o{h if spec.b_split else ''}{side}", f"{b}_f{h}{side}"
                    out += _emit_wire(root, drive, root, m5=feed)
                    for way, um in (("o", w.outer[side.upper()]), ("i", w.inner[side.upper()])):
                        prev = root
                        for k in range(1, RAIL_SEGMENTS + 1) if um > 0 else ():
                            out += _emit_wire(f"{root}_{way}{k}", prev, f"{root}_{way}{k}", m4=um / RAIL_SEGMENTS)
                            prev = f"{root}_{way}{k}"
        if spec.sae_link:
            net = _node(spec.sae_link)
            trunk, riser = sae_link_um(spec)
            out += _emit_wire(f"{net}_w", net, f"{net}_w", m4=trunk, m5=riser, tracks=2)  # one riser to each row
        trunk = replica_trunk_um(spec)
        if not spec.b_split:
            return out + _emit_wire("rb_w", "rb", "rb_w", m4=trunk)
        out += _emit_wire("rb_t_w", f"rb_t{self.stage}", f"rb_t{self.stage}_w", m4=trunk)
        arm, pre = spec.b_unit
        for load, skip in (("x0", 0.0), ("x1", track_ohm(pre + 2))):
            fingers = next(n for (_, g), n in self.fingers.items() if g == f"RB{load.upper()}")
            step, prev = tapped_gate_ohm(fingers) / RAIL_SEGMENTS, "rb"
            for k in range(RAIL_SEGMENTS):
                out.append(f"R_rb_{load}_{k} {prev} rb_{load}_{k} {skip + step * (1 if k else 0.5):.4f}")
                out.append(f"C_rb_{load}_{k} rb_{load}_{k} vss "
                           f"{CAP_M2_FF_PER_UM * fingers * GATE_PITCH_NM / 1000 / RAIL_SEGMENTS:.5f}f")  # fmt: skip
                prev, skip = f"rb_{load}_{k}", 0.0
        out.append(f"R_rb_end rb_x0_{RAIL_SEGMENTS - 1} rb_end {tapped_gate_ohm(fingers) / RAIL_SEGMENTS / 2:.4f}")
        return out


def _emit_gate_load(
    lines: list[str],
    models: set[str],
    tag: str,
    net: str,
    model: str,
    fins: int,
    *,
    bias: Literal["lo", "hi", "split"],
    vdd_node: str,
    gnd_node: str = "0",
    length: str = "20n",
) -> int:
    """Emit 1 or 2 merged BSIM-CMG passive gate-load devices on ``net``."""
    if fins <= 0:
        return 0
    models.add(model)
    bulk = gnd_node if model.startswith("n") else vdd_node
    if bias == "split":
        lo = fins // 2
        hi = fins - lo
        n_emitted = 0
        if lo > 0:
            lines.append(
                f"Nld_{tag}_lo {gnd_node} {net} {gnd_node} {bulk} {model} L={length} NFIN={lo} NF=1"
            )
            n_emitted += 1
        if hi > 0:
            lines.append(
                f"Nld_{tag}_hi {vdd_node} {net} {vdd_node} {bulk} {model} L={length} NFIN={hi} NF=1"
            )
            n_emitted += 1
        return n_emitted
    sd = gnd_node if bias == "lo" else vdd_node
    lines.append(
        f"Nld_{tag} {sd} {net} {sd} {bulk} {model} L={length} NFIN={fins} NF=1"
    )
    return 1


def _distribute_int(total: int, bins: int) -> list[int]:
    if bins <= 0:
        return []
    q, r = divmod(total, bins)
    return [q + (1 if i < r else 0) for i in range(bins)]


def _scaled_bitcell_subckt(name: str, mult: int, *, replica: bool = False) -> str:
    """Emit a 6T bitcell subcircuit with every transistor's ``NFIN`` scaled by ``mult``."""
    if replica:
        return (
            f".SUBCKT {name} wl bl bln vdd vss\n"
            f"N0 q vdd vss vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
            f"N1 vdd q vss vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
            f"N2 q vdd vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
            f"N3 vdd q vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
            f"N4 q wl bl vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
            f"N5 vdd wl bln vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
            f".ENDS {name}\n"
        )
    return (
        f".SUBCKT {name} wl bl bln vdd vss\n"
        f"N0 q qb vss vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
        f"N1 qb q vss vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
        f"N2 q qb vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
        f"N3 qb q vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
        f"N4 q wl bl vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
        f"N5 qb wl bln vss nmos_sram L=20n NFIN={2 * mult} NF=1\n"
        f".ENDS {name}\n"
    )


def _reduced_column_subckt(
    spec: MacroSpec,
    *,
    col_name: str,
    bit_index: int,
    active_slots: tuple[int, ...],
    bottom: bool,
    top: bool,
    wire_model: Literal["rc", "bench", "none"],
) -> tuple[str, int]:
    """Build a reduced instrumented column subcircuit with ``active_slots`` real bitcells.

    Returns ``(subckt_text, transistor_count)``.
    """
    active_set = set(active_slots)
    pins = [
        *(f"wl_{k}" for k in active_slots),
        *(f"wl_r_{k}" for k in active_slots),
        *(f"{net}_{r}" for net in ("ysel", "yseln") for r in range(MUX)),
        "prechn",
        *(f"{net}_r_{r}" for net in ("ysel", "yseln") for r in range(MUX)),
        "prechn_r",
        "sae",
        "d",
        "wrena",
        "wrenan",
        "q",
        "vdd",
        "vss",
    ]
    body: list[str] = []
    n_trans = 0
    w = spec.wordlines
    bl_len_um = w * SLOT_UM + SPINE_ENTRY_UM
    bl_r_ohm = OHM_PER_UM["M2"] * bl_len_um
    bl_c_ff = bitline_ff(spec.column)

    for side_idx, (side_char, suffix) in enumerate((("l", ""), ("r", "_r"))):
        for r in range(MUX):
            bl_root = f"bl{suffix}_{r}"
            bln_root = f"bln{suffix}_{r}"
            if wire_model == "rc":
                rc_bl, bl_taps = _emit_pi_ladder(
                    f"bl{side_char}{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss"
                )
                rc_bln, bln_taps = _emit_pi_ladder(
                    f"bln{side_char}{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss"
                )
                body.extend(rc_bl)
                body.extend(rc_bln)
            else:
                bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
                bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)
                if wire_model == "bench":
                    body.append(f"C_{bl_root} {bl_root} vss {bl_c_ff:.4f}f")
                    body.append(f"C_{bln_root} {bln_root} vss {bl_c_ff:.4f}f")

            def _tap_idx(slot: int) -> int:
                # k=0 is furthest from spine (outer edge -> step LADDER_SEGMENTS);
                # k=wordlines-1 is nearest spine (step 0).
                frac = (w - 1 - slot + 0.5) / w
                return max(0, min(LADDER_SEGMENTS, round(frac * LADDER_SEGMENTS)))

            # Active bitcells.
            for k in active_slots:
                ti = _tap_idx(k)
                body.append(
                    f"X{side_char}_{r}_{k} wl{suffix}_{k} {bl_taps[ti]} {bln_taps[ti]} "
                    f"vdd vss sram_cell_6t_122"
                )
                n_trans += 6

            # Omitted passive bitcells -> exact BSIM-CMG nmos_sram off-pass-gates!
            omit_n0_by_tap: Counter[int] = Counter()
            omit_n1_by_tap: Counter[int] = Counter()
            for k in range(w):
                if k in active_set:
                    continue
                addr = side_idx * (w * MUX) + k * MUX + r
                val = initial_bit(addr, bit_index)
                ti = _tap_idx(k) if wire_model == "rc" else 0
                if val == 0:
                    omit_n0_by_tap[ti] += 1
                else:
                    omit_n1_by_tap[ti] += 1
            for ti in sorted(set(omit_n0_by_tap) | set(omit_n1_by_tap)):
                n0 = omit_n0_by_tap[ti]
                n1 = omit_n1_by_tap[ti]
                if n0 > 0:
                    # Cell stores 0 (Q=0, QB=VDD): BL pass-gate -> VSS, BLN pass-gate -> VDD.
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bl0 {bl_taps[ti]} vss vss vss "
                        f"nmos_sram L=20n NFIN={2 * n0} NF=1"
                    )
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bln0 {bln_taps[ti]} vss vdd vss "
                        f"nmos_sram L=20n NFIN={2 * n0} NF=1"
                    )
                    n_trans += 2
                if n1 > 0:
                    # Cell stores 1 (Q=VDD, QB=0): BL pass-gate -> VDD, BLN pass-gate -> VSS.
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bl1 {bl_taps[ti]} vss vdd vss "
                        f"nmos_sram L=20n NFIN={2 * n1} NF=1"
                    )
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bln1 {bln_taps[ti]} vss vss vss "
                        f"nmos_sram L=20n NFIN={2 * n1} NF=1"
                    )
                    n_trans += 2

            # Cap sits at far end (outer edge), dummy sits near spine.
            body.append(
                f"X{side_char}_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss col_cap_6t"
            )
            body.append(f"X{side_char}_dummy_{r} {bln_taps[0]} vdd vss dummy_6t")
            n_trans += 6

        # End-row active wordline gate loads (2-fin nmos_rvt per end row on each active WL).
        end_mult = int(bottom) + int(top)
        if end_mult > 0:
            for k in active_slots:
                body.append(
                    f"Nend_{side_char}_{k} vss wl{suffix}_{k} vss vss "
                    f"nmos_rvt L=20n NFIN={2 * end_mult} NF=1"
                )
                n_trans += 1

    spine_pins = [
        *(
            tok
            for r in range(MUX)
            for tok in (f"bl_{r}", f"bln_{r}", f"ysel_{r}", f"yseln_{r}")
        ),
        "prechn",
        *(
            tok
            for r in range(MUX)
            for tok in (f"bl_r_{r}", f"bln_r_{r}", f"ysel_r_{r}", f"yseln_r_{r}")
        ),
        "prechn_r",
        "sae",
        "d",
        "wrena",
        "wrenan",
        "q",
        "vdd",
        "vss",
    ]
    body.append(f"Xspine {' '.join(spine_pins)} io6t_spine_block")
    n_trans += _spine_device_count()
    text = f".SUBCKT {col_name} {' '.join(pins)}\n" + "\n".join(body) + f"\n.ENDS {col_name}\n"
    return text, n_trans


def _reduced_replica_subckt(
    spec: MacroSpec,
    *,
    wire_model: Literal["rc", "bench", "none"],
) -> tuple[str, list[str], int, tuple[tuple[str, int], ...]]:
    """Build a reduced ``Xreplica`` subcircuit preserving 100% ``RBLR`` and ``RWLR`` physics.

    Returns ``(subckt_text, extra_subckts, transistor_count, active_replica_cell_paths)``.
    """
    left_slots, right_slots = replica_slots(spec)
    n_rep = len(left_slots)  # spec.replica_cells
    n_extra = len(right_slots)
    w = spec.wordlines
    bl_len_um = w * SLOT_UM + SPINE_ENTRY_UM
    bl_r_ohm = OHM_PER_UM["M2"] * bl_len_um
    bl_c_ff = bitline_ff(spec.column)

    extra_subckts: list[str] = []
    if n_rep > 1:
        extra_subckts.append(_scaled_bitcell_subckt(f"rep_load_l_{n_rep}", n_rep))
    if n_extra > 1:
        extra_subckts.append(_scaled_bitcell_subckt(f"rep_load_r_{n_extra}", n_extra))

    name = f"col6t_replica_red_x{w}_r{n_rep}"
    pins = ("rwlr", "prechn", "rbl", "rpq", "vdd", "vss")
    body: list[str] = []
    n_trans = 0
    active_ic_cells: list[tuple[str, int]] = []

    # Left half: row 0 has replica cells on RBL (far end of M2 BL!), rows 1..3 have normal cells.
    for r in range(MUX):
        bl_root = "rbl" if r == 0 else f"bl_{r}"
        bln_root = f"bln_{r}"
        if wire_model == "rc":
            rc_bl, bl_taps = _emit_pi_ladder(
                f"rbl_l{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss"
            )
            rc_bln, bln_taps = _emit_pi_ladder(
                f"rbln_l{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss"
            )
            body.extend(rc_bl)
            body.extend(rc_bln)
        else:
            bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
            bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)
            if wire_model == "bench" and r == 0:
                # macro_bench adds CRBLR on xm.rblr (only RBLR, matching macro_bench.py:252).
                body.append(f"C_rblr {bl_root} vss {bl_c_ff:.4f}f")

        if r == 0:
            for k in range(n_rep):
                ti = LADDER_SEGMENTS if wire_model == "rc" else 0
                body.append(
                    f"Xl_0_{k} rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {REPLICA_CELL}"
                )
                n_trans += 6
        else:
            ti = LADDER_SEGMENTS if wire_model == "rc" else 0
            sub = f"rep_load_l_{n_rep}" if n_rep > 1 else "sram_cell_6t_122"
            body.append(f"Xl_{r}_rep rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {sub}")
            active_ic_cells.append((f"xm.xreplica.xl_{r}_rep", 0))
            n_trans += 6

        # Omitted (w - n_rep) passive cells on left row r (all initialized with qb=0 -> Q=VDD, QB=0).
        n_omit = w - n_rep
        if n_omit > 0:
            if wire_model == "rc":
                for step, cnt in enumerate(_distribute_int(n_omit, LADDER_SEGMENTS), start=1):
                    if cnt > 0:
                        body.append(
                            f"Npg_l{r}_s{step}_bl {bl_taps[step]} vss vdd vss "
                            f"nmos_sram L=20n NFIN={2 * cnt} NF=1"
                        )
                        body.append(
                            f"Npg_l{r}_s{step}_bln {bln_taps[step]} vss vss vss "
                            f"nmos_sram L=20n NFIN={2 * cnt} NF=1"
                        )
                        n_trans += 2
            else:
                body.append(
                    f"Npg_l{r}_bl {bl_root} vss vdd vss nmos_sram L=20n NFIN={2 * n_omit} NF=1"
                )
                body.append(
                    f"Npg_l{r}_bln {bln_root} vss vss vss nmos_sram L=20n NFIN={2 * n_omit} NF=1"
                )
                n_trans += 2

        body.append(f"Xl_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss col_cap_6t")
        body.append(f"Xl_dummy_{r} {bln_taps[0]} vdd vss dummy_6t")
        n_trans += 6

    # Right half: rows 0..3 have `n_extra` parallel cells on RWLR (all qb=0 -> Q=VDD, QB=0).
    for r in range(MUX):
        bl_root = f"bl_r_{r}"
        bln_root = f"bln_r_{r}"
        if wire_model == "rc":
            rc_bl, bl_taps = _emit_pi_ladder(
                f"rbl_r{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss"
            )
            rc_bln, bln_taps = _emit_pi_ladder(
                f"rbln_r{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss"
            )
            body.extend(rc_bl)
            body.extend(rc_bln)
        else:
            bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
            bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)

        if n_extra > 0:
            ti = LADDER_SEGMENTS if wire_model == "rc" else 0
            sub = f"rep_load_r_{n_extra}" if n_extra > 1 else "sram_cell_6t_122"
            body.append(f"Xr_{r}_rep rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {sub}")
            active_ic_cells.append((f"xm.xreplica.xr_{r}_rep", 0))
            n_trans += 6

        n_omit = w - n_extra
        if n_omit > 0:
            if wire_model == "rc":
                for step, cnt in enumerate(_distribute_int(n_omit, LADDER_SEGMENTS), start=1):
                    if cnt > 0:
                        body.append(
                            f"Npg_r{r}_s{step}_bl {bl_taps[step]} vss vdd vss "
                            f"nmos_sram L=20n NFIN={2 * cnt} NF=1"
                        )
                        body.append(
                            f"Npg_r{r}_s{step}_bln {bln_taps[step]} vss vss vss "
                            f"nmos_sram L=20n NFIN={2 * cnt} NF=1"
                        )
                        n_trans += 2
            else:
                body.append(
                    f"Npg_r{r}_bl {bl_root} vss vdd vss nmos_sram L=20n NFIN={2 * n_omit} NF=1"
                )
                body.append(
                    f"Npg_r{r}_bln {bln_root} vss vss vss nmos_sram L=20n NFIN={2 * n_omit} NF=1"
                )
                n_trans += 2

        body.append(f"Xr_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss col_cap_6t")
        body.append(f"Xr_dummy_{r} {bln_taps[0]} vdd vss dummy_6t")
        n_trans += 6

    # Both bottom and top end rows on left & right halves put 2-fin nmos_rvt on each RWLR slot.
    rwlr_end_fins = 2 * 2 * (n_rep + n_extra)
    if rwlr_end_fins > 0:
        body.append(f"Nend_rwlr vss rwlr vss vss nmos_rvt L=20n NFIN={rwlr_end_fins} NF=1")
        n_trans += 1

    # Spine of replica column (row 0 left selected, SAE/WRENA/D=0, WRENAN=VDD).
    r_nets = replica_nets(spec)

    def _rpin(p: str) -> str:
        v = r_nets[p]
        if v == "VDD":
            return "vdd"
        if v == "VSS":
            return "vss"
        if v == "PRECHN":
            return "prechn"
        if v == "RPQ":
            return "rpq"
        return _node(v)

    spine_pins = [
        *(
            tok
            for r in range(MUX)
            for tok in (
                "rbl" if r == 0 else f"bl_{r}",
                f"bln_{r}",
                _rpin(f"YSEL[{r}]"),
                _rpin(f"YSELN[{r}]"),
            )
        ),
        "prechn",
        *(
            tok
            for r in range(MUX)
            for tok in (
                f"bl_r_{r}",
                f"bln_r_{r}",
                _rpin(f"YSEL_R[{r}]"),
                _rpin(f"YSELN_R[{r}]"),
            )
        ),
        "prechn",
        "vss",
        "vss",
        "vss",
        "vdd",
        "rpq",
        "vdd",
        "vss",
    ]
    body.append(f"Xspine {' '.join(spine_pins)} io6t_spine_block")
    n_trans += _spine_device_count()
    text = f".SUBCKT {name} {' '.join(pins)}\n" + "\n".join(body) + f"\n.ENDS {name}\n"
    return text, extra_subckts, n_trans, tuple(active_ic_cells)


def _fold_parallel_devices(
    devices: Sequence[tuple[str, str, str, str, str, str, int, int]],
) -> list[tuple[str, str, str, str, str, str, int, int]]:
    """Merge identical parallel FinFETs ``(d, g, s, b, model, length)`` by summing ``nfin``.

    Canonicalizes unordered ``(d, s)`` pairs since BSIM-CMG 107 FinFETs are
    drain/source symmetric. Verified to 6 significant digits against unmerged
    fingers in ngspice.
    """
    merged: dict[tuple[str, str, str, str, str, int], list[Any]] = {}
    order: list[tuple[str, str, str, str, str, int]] = []
    for name, d, g, s, b, model, length, fins in devices:
        d_c, s_c = (d, s) if d <= s else (s, d)
        key = (d_c, g, s_c, b, model, length)
        if key not in merged:
            merged[key] = [name, d, g, s, b, model, length, fins]
            order.append(key)
        else:
            merged[key][7] += fins
    return [tuple(merged[k]) for k in order]  # type: ignore[misc]


def reduced_macro_netlist(
    spec: MacroSpec,
    *,
    active_slots: Sequence[int] | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench", "none"] | None = None,
) -> ReducedMacroNetlist:
    """Build a topology-preserving reduced BSIM-CMG 107 netlist for ``spec``.

    Keeps full control/decode periphery, reduced ``Xreplica``, and 2 instrumented
    columns (``Xbit0`` near the band and ``Xbit_far`` at ``ceil(bits/2) - 1``,
    or bit ``1`` in the lower half when ``bits == 2``) with ``active_slots``
    real bitcells per row/side and exact passive loads + wire RC for all omitted
    slots and columns.  Dual supply pins ``vdd_p`` (periphery + replica) and
    ``vdd_c`` (2 instrumented columns + their ``DIN`` latches) enable exact
    ammeter-based dynamic energy scaling.
    """
    wm = _resolve_wire_model(wire_rc, wire_model)
    slots = (
        default_active_slots(spec)
        if active_slots is None
        else tuple(sorted({int(s) for s in active_slots}))
    )
    if not slots or any(not 0 <= s < spec.wordlines for s in slots):
        raise ValueError(f"active_slots {slots!r} outside 0..{spec.wordlines - 1}")
    active_set = set(slots)

    h_u = len(spec.halves["U"])
    h_l = len(spec.halves["L"])
    bit_near = 0
    if spec.bits == 2:
        bit_far = 1
        far_half = "L"
        near_bottom, near_top = True, True
        far_bottom, far_top = True, True
        omitted_u = 0
        omitted_l = 0
    else:
        bit_far = h_u - 1
        far_half = "U"
        near_bottom, near_top = True, False
        far_bottom, far_top = False, True
        omitted_u = h_u - 2
        omitted_l = h_l
    watched_set = {bit_near, bit_far}

    # Map access-latch chunks so we know which (chunk_idx, latch_idx) belong to kept vs omitted DIN.
    din_re = re.compile(r"^DIN<(\d+)>$")
    kept_din_chunk_slots: set[tuple[int, int]] = set()
    # Omitted DIN latches by row and by their node on the row's clock tracks
    # ("" for the tracks as one node, where the wires are not drawn as RC).
    latch_rows = spec.latch_rows
    omitted_din_by_tap: Counter[tuple[int, str]] = Counter()
    for c_idx, chunk in enumerate(spec.access_latches):
        for k_idx, (d_net, _q_net) in enumerate(chunk):
            m = din_re.match(d_net)
            if m is not None:
                b = int(m[1])
                if b in watched_set:
                    kept_din_chunk_slots.add((c_idx, k_idx))
                else:
                    tap = _latch_tap(latch_rows[c_idx], k_idx) if wm == "rc" else ""
                    omitted_din_by_tap[c_idx, tap] += 1

    # The PRECHN driver rows' own wires: each net's far node, where its gates
    # are; and the rest of the band's.
    row_wiring = (spec.prechn_row_wiring or {}) if wm == "rc" else {}
    band = _BandWires(spec) if wm == "rc" else None
    row_wires = {net.lower(): f"{net.lower()}_{tag}" for net, (tag, _, _) in row_wiring.items()}

    # Partition periphery transistors into kept (vdd_p vs vdd_c) and removed -> passive gate loads.
    all_periph = macro_devices(spec)
    raw_kept: list[tuple[str, str, str, str, str, str, int, int]] = []
    slice_gate_loads: Counter[tuple[str, int, str, Literal["lo", "hi"]]] = Counter()
    models: set[str] = {"nmos_rvt", "pmos_rvt", "nmos_sram", "pmos_sram"}

    for d in all_periph:
        # 1. Wordline slices: keep only active_slots (both halves, both sides).
        sm = _SLICE_DEV_RE.match(d.name)
        if sm is not None:
            slot = int(sm[3])
            if slot not in active_set:
                # Only NAND inputs (PS[*] and B[*]) touch live nets.
                if d.gate.startswith(("PS[", "B[")):
                    bias: Literal["lo", "hi"] = "lo" if d.model.startswith("n") else "hi"
                    net = _node(d.gate)
                    if band and d.gate.startswith("B["):
                        net = band.rail_node(sm[1], sm[2], slot)
                    slice_gate_loads[d.model, d.length, net, bias] += d.fins
                continue

        # 2. Access latches: keep ADDR, WEB, all rows' CK inverters, and watched DIN latches (on vdd_c).
        lm = _LATCH_DEV_RE.match(d.name)
        supply_net = "vdd_p"
        if lm is not None:
            c_idx, k_idx = int(lm[1]), int(lm[3])
            d_pin = spec.access_latches[c_idx][k_idx][0]
            dm = din_re.match(d_pin)
            if dm is not None:
                if (c_idx, k_idx) not in kept_din_chunk_slots:
                    continue
                supply_net = "vdd_c"

        def _map_rail(n: str, vdd_target: str = supply_net) -> str:
            if n == "VDD":
                return vdd_target
            if n == "VSS":
                return "vss"
            return _node(n)

        dn, gn, sn, bn = (
            _map_rail(d.drain),
            _map_rail(d.gate),
            _map_rail(d.source),
            _map_rail(d.bulk),
        )
        # The PRECHN driver rows' gates stand behind their wires (rc mode).
        gn = row_wires.get(gn, gn)
        if wm == "rc":
            # A latch's clock gates are on its row's tracks where it stands,
            # and each row's first clock inverter at the far end of LCK's wire.
            if lm is not None and gn in (f"a{c_idx}_ck", f"a{c_idx}_ckp"):
                gn += _latch_tap(latch_rows[c_idx], k_idx)
            elif gn == "lck" and _LATCH_CLOCK_DEV_RE.match(d.name):
                gn = "lck_w"
            if sm is not None and d.gate.startswith("B["):
                gn = band.rail_node(sm[1], sm[2], int(sm[3]))
            dn, gn, sn = (band.node(d.name, t, n) for t, n in (("drain", dn), ("gate", gn), ("source", sn)))
        # Drop any shorted 4-terminal device.
        if len({dn, gn, sn, bn}) == 1:
            continue
        models.add(d.model)
        raw_kept.append((_node(d.name), dn, gn, sn, bn, d.model, d.length, d.fins))

    folded_periph = _fold_parallel_devices(raw_kept)

    # Build base subcircuits (bitcell, replica cell, cap, dummy, spine) via OSDI conversion.
    base_cdl = "\n".join(
        (
            BITCELL_NETLIST,
            REPLICA_CELL_NETLIST,
            CAP_NETLIST,
            DUMMY_NETLIST,
            sideways_block_netlist(io_spec(), name="io6t_spine_block").replace(".END\n", ""),
        )
    )
    base_osdi, base_models = _osdi_netlist(_drop_shorted(base_cdl))
    models.update(base_models)

    col_near_name = f"col6t_red_near_x{spec.wordlines}"
    col_far_name = f"col6t_red_far_x{spec.wordlines}"
    col_near_subckt, n_col_near = _reduced_column_subckt(
        spec,
        col_name=col_near_name,
        bit_index=bit_near,
        active_slots=slots,
        bottom=near_bottom,
        top=near_top,
        wire_model=wm,
    )
    col_far_subckt, n_col_far = _reduced_column_subckt(
        spec,
        col_name=col_far_name,
        bit_index=bit_far,
        active_slots=slots,
        bottom=far_bottom,
        top=far_top,
        wire_model=wm,
    )
    rep_subckt, rep_extras, n_rep_trans, rep_ic_cells = _reduced_replica_subckt(
        spec, wire_model=wm
    )
    rep_subckt_name = f"col6t_replica_red_x{spec.wordlines}_r{spec.replica_cells}"

    # Top-level reduced macro subcircuit pins.
    top_pins = (
        "clk",
        "ceb",
        "web",
        *(f"addr_{k}" for k in range(spec.address_bits)),
        f"din_{bit_near}",
        f"din_{bit_far}",
        f"dout_{bit_near}",
        f"dout_{bit_far}",
        "vdd_p",
        "vdd_c",
        "vss",
    )
    subckt_name = f"{spec.name}_red"
    top_body: list[str] = []
    n_top_trans = 0

    # Emit folded periphery transistors.
    for name, dn, gn, sn, bn, model, length, fins in folded_periph:
        top_body.append(f"N{name} {dn} {gn} {sn} {bn} {model} L={length}n NFIN={fins} NF=1")
        n_top_trans += 1

    # Emit merged passive gate loads for omitted wordline slices (on PS[*] and B[*]).
    for idx, ((model, length, net, bias), fins) in enumerate(sorted(slice_gate_loads.items())):
        n_top_trans += _emit_gate_load(
            top_body,
            models,
            f"sl_{idx}",
            net,
            model,
            fins,
            bias=bias,
            vdd_node="vdd_p",
            gnd_node="vss",
            length=f"{length}n",
        )

    # Emit merged passive gate loads for omitted DIN latches on their rows'
    # two clock nets, A{c}_CK and A{c}_CKP, where they stand on the tracks.
    latch_spec = RomAddressLatchRowSpec(latches=1)
    for (c_idx, tap), n_om in sorted(omitted_din_by_tap.items()):
        for clock in ("ck", "ckp"):
            for flavor, fins, bias in (("p", latch_spec.p_fins, "hi"), ("n", latch_spec.n_fins, "lo")):
                n_top_trans += _emit_gate_load(
                    top_body,
                    models,
                    f"din_{clock}{c_idx}{tap}_{flavor}",
                    f"a{c_idx}_{clock}{tap}",
                    f"{flavor}mos_rvt",
                    n_om * fins,
                    bias=bias,
                    vdd_node="vdd_p",
                    gnd_node="vss",
                )
    if wm == "rc":
        # Each latch row's two clock tracks, from the lead out to both ends,
        # and LCK's wire from the controller's NAND to the rows' leads.
        for c_idx, row in enumerate(latch_rows):
            for clock in ("ck", "ckp"):
                top_body += _latch_track_lines(row, f"a{c_idx}_{clock}")
        top_body += band.lines()
        lck_ohm, lck_ff = spec.lck_wire
        top_body.append(f"R_lck_wire lck lck_w {lck_ohm:.4f}")
        top_body.append(f"C_lck_wire_a lck vss {lck_ff / 2:.5f}f")
        top_body.append(f"C_lck_wire_b lck_w vss {lck_ff / 2:.5f}f")

    # ── Stack interconnect & passive omitted-column loads ────────────────────
    # Maps of pin -> net seen by Xbit0 (near) and Xbit_far (far).
    near_wl: dict[tuple[str, int], str] = {}
    far_wl: dict[tuple[str, int], str] = {}
    near_sae, far_sae = "sae", "sae"
    near_wrena, far_wrena = "wrena", "wrena"
    near_wrenan, far_wrenan = "wrenan", "wrenan"
    near_dl, far_dl = f"dl_{bit_near}", f"dl_{bit_far}"
    near_q, far_q = f"dout_{bit_near}", f"dout_{bit_far}"
    rblr_rep_net = "rblr"

    omitted_total = omitted_u + omitted_l
    ctrl_w_um = spec.control_width_nm / 1000.0
    ctrl_h_um = 5.0 + 0.14 * spec.bits + 0.025 * spec.wordlines
    total_latches = 2 + spec.address_bits + spec.bits

    # Wordlines (both halves, both sides, active slots).
    for half, n_cols_half, n_omit_half in (("U", h_u, omitted_u), ("L", h_l, omitted_l)):
        seg = stack_segments(n_cols_half)
        wl_len_um = n_cols_half * COLUMN_UM
        # By the wordline's drawn width: the bitcell's 18 nm, or the wide line of a tall stack.
        wl_r_ohm = spec.wordline_ohm_per_um * wl_len_um
        wl_c_ff = wl_len_um * spec.wordline_wire_ff_per_um
        for side in SIDES:
            for k in slots:
                root = _node(wordline_net(half, side, k))
                if wm == "rc":
                    rc_lines, taps = _emit_pi_ladder(
                        f"wl_{half.lower()}{side.lower()}_{k}",
                        root,
                        wl_r_ohm,
                        wl_c_ff,
                        segments=seg,
                        gnd="vss",
                    )
                    top_body.extend(rc_lines)
                else:
                    taps = [root] * (seg + 1)
                    if wm == "bench":
                        top_body.append(f"C_{root} {root} vss {wl_c_ff:.4f}f")

                # Attach instrumented columns to near/far taps.
                if half == "U":
                    near_wl[side, k] = taps[0] if spec.bits >= 3 else taps[seg]
                    if far_half == "U":
                        far_wl[side, k] = taps[seg]
                elif far_half == "L":
                    far_wl[side, k] = taps[seg]

                # Passive omitted columns' WL pass-gate loads (16 fins nmos_sram/col, 50/50 lo/hi).
                if n_omit_half > 0:
                    if wm == "rc":
                        # Upper half has Xbit0 at tap 0 & Xbit_far at tap 4 -> distribute across 1..3;
                        # Lower half has all omitted columns -> distribute across 1..4.
                        tap_indices = (
                            list(range(1, seg))
                            if half == "U" and far_half == "U"
                            else list(range(1, seg + 1))
                        )
                        shares = _distribute_int(n_omit_half, len(tap_indices))
                        for ti, cols_here in zip(tap_indices, shares, strict=True):
                            if cols_here > 0:
                                n_top_trans += _emit_gate_load(
                                    top_body,
                                    models,
                                    f"wl_{half.lower()}{side.lower()}{k}_t{ti}",
                                    taps[ti],
                                    "nmos_sram",
                                    cols_here * (MUX * 4),
                                    bias="split",
                                    vdd_node="vdd_p",
                                    gnd_node="vss",
                                )
                    else:
                        n_top_trans += _emit_gate_load(
                            top_body,
                            models,
                            f"wl_{half.lower()}{side.lower()}{k}",
                            root,
                            "nmos_sram",
                            n_omit_half * (MUX * 4),
                            bias="split",
                            vdd_node="vdd_p",
                            gnd_node="vss",
                        )

                # Lower half end-row loads when lower half has no instrumented column (bits >= 3).
                if half == "L" and far_half != "L":
                    n_top_trans += _emit_gate_load(
                        top_body,
                        models,
                        f"wl_end_{half.lower()}{side.lower()}{k}",
                        taps[seg] if wm == "rc" else root,
                        "nmos_rvt",
                        4,
                        bias="lo",
                        vdd_node="vdd_p",
                        gnd_node="vss",
                    )

    #: Each watched column's node on a through-line, where it is not the line's root.
    near_line: dict[str, str] = {}
    far_line: dict[str, str] = {}

    def _feet(net: str) -> tuple[str, str]:
        """A spine line's wires from its driver to each stack's foot
        (`band_wires.spine_wires`), or from its driver rows
        (`MacroSpec.prechn_feed_ohm`, `sae_feed_ohm`): the feet's nodes."""
        feed = {"prechn": spec.prechn_feed_ohm, "sae": spec.sae_feed_ohm}.get(net)
        if feed is not None:
            # The risers run on between the two rows, which drive them both.
            tracks = spec.sae_m5_tracks if net == "sae" else 2 * spec.prechn_m5_tracks
            for half, ohm in zip("ul", feed, strict=True):
                top_body.append(f"R_feed_{half}_{net} {net} {net}_f{half} {ohm:.4f}")
            top_body.append(f"C_feed_{net} {net} vss {tracks * band_height_um(spec) * CAP_M5_FF_PER_UM:.4f}f")
            return f"{net}_fu", f"{net}_fl"
        at = {_node(n): n for n in _spine_nets()}[net]
        w = spine_wires(spec, at)
        top_body.extend(_emit_wire(f"trunk_{net}", net, f"{net}_t", m4=w.trunk_um + TRUNK_JOG_UM))
        for half, um in (("u", w.up_um), ("l", w.down_um)):
            top_body.extend(_emit_wire(f"riser_{half}_{net}", f"{net}_t", f"{net}_f{half}", m5=um, tracks=w.tracks))
        return f"{net}_fu", f"{net}_fl"

    # M5 vertical risers (SAE, wrena, wrenan) + lumped passive column gate loads.
    if wm == "rc":
        u_riser_um = max(0.5, h_u - 1) * COLUMN_UM
        l_riser_um = max(0.5, h_l - 1) * COLUMN_UM
        seg_u, seg_l = stack_segments(h_u), stack_segments(h_l)
        for net, n_fins_col, p_fins_col in (
            ("sae", 6, 12),
            ("wrena", WRENA_FINS_PER_BIT, 0),
            ("wrenan", 6, 6),
        ):
            n_tracks = spec.sae_m5_tracks if net == "sae" else 1
            r_m5_eff = OHM_PER_UM["M5"] / n_tracks
            foot_u, foot_l = _feet(net)
            c_m5_eff = CAP_M5_FF_PER_UM * n_tracks
            # Upper branch
            u_lines, u_taps = _emit_pi_ladder(
                f"m5u_{net}",
                foot_u,
                r_m5_eff * u_riser_um,
                c_m5_eff * u_riser_um,
                segments=seg_u,
                gnd="vss",
            )
            top_body.extend(u_lines)
            if net == "sae":
                near_sae = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_sae = u_taps[seg_u]
            elif net == "wrena":
                near_wrena = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_wrena = u_taps[seg_u]
            else:
                near_wrenan = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_wrenan = u_taps[seg_u]

            if omitted_u > 0:
                shares = _distribute_int(omitted_u, seg_u - 1)
                for idx, cols_here in enumerate(shares, start=1):
                    if cols_here > 0:
                        if n_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body,
                                models,
                                f"{net}_u{idx}_n",
                                u_taps[idx],
                                "nmos_rvt",
                                cols_here * n_fins_col,
                                bias="lo",
                                vdd_node="vdd_p",
                                gnd_node="vss",
                            )
                        if p_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body,
                                models,
                                f"{net}_u{idx}_p",
                                u_taps[idx],
                                "pmos_rvt",
                                cols_here * p_fins_col,
                                bias="hi",
                                vdd_node="vdd_p",
                                gnd_node="vss",
                            )

            # Lower branch
            l_lines, l_taps = _emit_pi_ladder(
                f"m5l_{net}",
                foot_l,
                r_m5_eff * l_riser_um,
                c_m5_eff * l_riser_um,
                segments=seg_l,
                gnd="vss",
            )
            top_body.extend(l_lines)
            if far_half == "L":
                if net == "sae":
                    far_sae = l_taps[seg_l]
                elif net == "wrena":
                    far_wrena = l_taps[seg_l]
                else:
                    far_wrenan = l_taps[seg_l]
            if omitted_l > 0:
                shares = _distribute_int(omitted_l, seg_l)
                for idx, cols_here in enumerate(shares, start=1):
                    if cols_here > 0:
                        if n_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body,
                                models,
                                f"{net}_l{idx}_n",
                                l_taps[idx],
                                "nmos_rvt",
                                cols_here * n_fins_col,
                                bias="lo",
                                vdd_node="vdd_p",
                                gnd_node="vss",
                            )
                        if p_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body,
                                models,
                                f"{net}_l{idx}_p",
                                l_taps[idx],
                                "pmos_rvt",
                                cols_here * p_fins_col,
                                bias="hi",
                                vdd_node="vdd_p",
                                gnd_node="vss",
                            )

        # M5 DL risers (latch -> spine D) and M5 DOUT risers (spine Q -> external DOUT pin).
        dl_near_um = 0.5 * COLUMN_UM
        dl_far_um = max(0.5, h_u - 1) * COLUMN_UM if far_half == "U" else 0.5 * COLUMN_UM
        rc_dln, t_dln = _emit_pi_ladder(
            "dl_near",
            near_dl,
            OHM_PER_UM["M5"] * dl_near_um,
            CAP_M5_FF_PER_UM * dl_near_um,
            gnd="vss",
        )
        rc_dlf, t_dlf = _emit_pi_ladder(
            "dl_far",
            far_dl,
            OHM_PER_UM["M5"] * dl_far_um,
            CAP_M5_FF_PER_UM * dl_far_um,
            gnd="vss",
        )
        top_body.extend(rc_dln)
        top_body.extend(rc_dlf)
        near_dl = t_dln[LADDER_SEGMENTS]
        far_dl = t_dlf[LADDER_SEGMENTS]

        # DOUT M5 vertical risers: Xbit_far carries full-stack h_u * COLUMN_UM (worst-case
        # timing bound); Xbit0 carries 1 * COLUMN_UM so mean(DOUT wire) == (h_u + 1)/2 * COLUMN_UM.
        dout_near_um = 1.0 * COLUMN_UM
        dout_far_um = h_u * COLUMN_UM
        near_q = f"q_int_{bit_near}"
        far_q = f"q_int_{bit_far}"
        rc_qn, _ = _emit_pi_ladder(
            "dout_near",
            near_q,
            OHM_PER_UM["M5"] * dout_near_um,
            CAP_M5_FF_PER_UM * dout_near_um,
            gnd="vss",
            far_node=f"dout_{bit_near}",
        )
        rc_qf, _ = _emit_pi_ladder(
            "dout_far",
            far_q,
            OHM_PER_UM["M5"] * dout_far_um,
            CAP_M5_FF_PER_UM * dout_far_um,
            gnd="vss",
            far_node=f"dout_{bit_far}",
        )
        top_body.extend(rc_qn)
        top_body.extend(rc_qf)

        # Replica M5 riser in the centre band (RBLR tap -> controller READY inverter).
        rblr_um = 2.0
        rc_rbl, t_rbl = _emit_pi_ladder(
            "rblr_band",
            "rblr",
            OHM_PER_UM["M5"] * rblr_um,
            CAP_M5_FF_PER_UM * rblr_um,
            segments=2,
            gnd="vss",
        )
        top_body.extend(rc_rbl)
        rblr_rep_net = t_rbl[2]

        # The spine's through-lines.  PRECHN, YSEL and YSELN run up each
        # stack on the leaves' own M3 tracks, one a spine side, with a
        # column's gates on them every COLUMN_UM: a pi ladder up each stack,
        # as a wordline is one across it.  Both sides' PRECHN tracks are one
        # net, so a stack's two are one ladder of half the resistance.
        def _through_line(net: str, model: str, fins_col: int, ohm_um: float, ff_um: float) -> None:
            nonlocal n_top_trans
            foot_u, foot_l = _feet(net)
            u_lines, u_taps = _emit_pi_ladder(
                f"m3u_{net}", foot_u, ohm_um * u_riser_um, ff_um * u_riser_um, segments=seg_u, gnd="vss"
            )
            l_lines, l_taps = _emit_pi_ladder(
                f"m3l_{net}", foot_l, ohm_um * l_riser_um, ff_um * l_riser_um, segments=seg_l, gnd="vss"
            )
            top_body.extend(u_lines + l_lines)
            for tag, taps, shares in (
                ("u", u_taps, _distribute_int(omitted_u, seg_u - 1)),
                ("l", l_taps, _distribute_int(omitted_l, seg_l)),
            ):
                for idx, cols_here in enumerate(shares, start=1):
                    n_top_trans += _emit_gate_load(
                        top_body, models, f"{net}_{tag}{idx}", taps[idx], model, cols_here * fins_col,
                        bias="hi", vdd_node="vdd_p", gnd_node="vss",
                    )
            near_line[net] = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
            far_line[net] = u_taps[seg_u] if far_half == "U" else l_taps[seg_l]

        m3_ohm = OHM_PER_UM["M3"]
        _through_line(
            "prechn", "pmos_rvt", PRECHN_FINS_PER_BIT,
            wordline_ohm_per_um(spec.prechn_m3_nm) / 2, 2 * m3_line_ff_per_um(spec.prechn_m3_nm),
        )  # fmt: skip
        for net, (tag, ohms, ff) in row_wiring.items():
            near = net.lower()
            top_body.append(f"R_{near}_{tag} {near} {row_wires[near]} {ohms:.4f}")
            top_body.append(f"C_{near}_{tag}_a {near} vss {ff / 2:.5f}f")
            top_body.append(f"C_{near}_{tag}_b {row_wires[near]} vss {ff / 2:.5f}f")
        for side_sfx in ("", "_r"):
            for r in range(MUX):
                _through_line(f"ysel{side_sfx}_{r}", "nmos_rvt", SELECT_FINS_PER_BIT, m3_ohm, CAP_M3_FF_PER_UM)
                _through_line(f"yseln{side_sfx}_{r}", "pmos_rvt", SELECT_FINS_PER_BIT, m3_ohm, CAP_M3_FF_PER_UM)

        # Lumped wire caps on RWLR and control-end input pins.
        n_rep_l, n_rep_r = replica_slots(spec)
        c_rwlr_wire = ((len(n_rep_l) + len(n_rep_r)) * SLOT_UM + 2.0) * CAP_M4_FF_PER_UM
        top_body.append(f"C_rwlr_wire rwlr vss {c_rwlr_wire:.4f}f")

        # Control-end M4/M5 input pin wire capacitance (matches views.py geometry).
        c_clk_wire = (ctrl_w_um + 0.55 * ctrl_h_um) * CAP_M4_FF_PER_UM + 0.03 * total_latches
        c_ceb_wire = (0.35 * ctrl_w_um + 0.5) * CAP_M4_FF_PER_UM
        c_web_wire = (0.45 * ctrl_w_um + 0.5) * CAP_M4_FF_PER_UM
        c_addr_wire = (0.55 * ctrl_w_um + 0.8) * CAP_M4_FF_PER_UM
        c_din_wire = (0.45 * ctrl_w_um + 0.15 * ctrl_h_um) * CAP_M4_FF_PER_UM
        top_body.append(f"C_pin_clk clk vss {c_clk_wire:.4f}f")
        top_body.append(f"C_pin_ceb ceb vss {c_ceb_wire:.4f}f")
        top_body.append(f"C_pin_web web vss {c_web_wire:.4f}f")
        for k in range(spec.address_bits):
            top_body.append(f"C_pin_addr_{k} addr_{k} vss {c_addr_wire:.4f}f")
        for b in (bit_near, bit_far):
            top_body.append(f"C_pin_din_{b} din_{b} vss {c_din_wire:.4f}f")
    else:
        # Bench / none wire models: lump omitted SAE/wrena/wrenan directly on macro nets.
        if omitted_total > 0:
            n_top_trans += _emit_gate_load(
                top_body, models, "sae_n", "sae", "nmos_rvt", omitted_total * 6,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "sae_p", "sae", "pmos_rvt", omitted_total * 12,
                bias="hi", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrena_n", "wrena", "nmos_rvt",
                omitted_total * WRENA_FINS_PER_BIT,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrenan_n", "wrenan", "nmos_rvt", omitted_total * 6,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrenan_p", "wrenan", "pmos_rvt", omitted_total * 6,
                bias="hi", vdd_node="vdd_p", gnd_node="vss",
            )

    # Lumped passive column gate loads on PRECHN and YSEL/YSELN, where the
    # lines are not ladders.
    if omitted_total > 0 and wm != "rc":
        n_top_trans += _emit_gate_load(
            top_body, models, "prechn_col", "prechn", "pmos_rvt", omitted_total * PRECHN_FINS_PER_BIT,
            bias="hi", vdd_node="vdd_p", gnd_node="vss",
        )
        for side_sfx in ("", "_r"):
            for r in range(MUX):
                n_top_trans += _emit_gate_load(
                    top_body, models, f"ysel{side_sfx}_{r}", f"ysel{side_sfx}_{r}",
                    "nmos_rvt", omitted_total * SELECT_FINS_PER_BIT,
                    bias="hi", vdd_node="vdd_p", gnd_node="vss",
                )
                n_top_trans += _emit_gate_load(
                    top_body, models, f"yseln{side_sfx}_{r}", f"yseln{side_sfx}_{r}",
                    "pmos_rvt", omitted_total * SELECT_FINS_PER_BIT,
                    bias="hi", vdd_node="vdd_p", gnd_node="vss",
                )

    # Instantiate Xbit0 (near), Xbit_far (far), and Xreplica.
    def _col_conn(
        wl_map: Mapping[tuple[str, int], str],
        line: Mapping[str, str],
        sae_n: str,
        d_n: str,
        wrena_n: str,
        wrenan_n: str,
        q_n: str,
    ) -> str:
        def at(net: str) -> str:  # the column's own node on a through-line
            return line.get(net, net)

        conns = [
            *(wl_map["L", k] for k in slots),
            *(wl_map["R", k] for k in slots),
            *(at(f"{net}_{r}") for net in ("ysel", "yseln") for r in range(MUX)),
            at("prechn"),
            *(at(f"{net}_r_{r}") for net in ("ysel", "yseln") for r in range(MUX)),
            at("prechn"),
            sae_n,
            d_n,
            wrena_n,
            wrenan_n,
            q_n,
            "vdd_c",
            "vss",
        ]
        return " ".join(conns)

    top_body.append(
        f"Xbit0 {_col_conn(near_wl, near_line, near_sae, near_dl, near_wrena, near_wrenan, near_q)} "
        f"{col_near_name}"
    )
    top_body.append(
        f"Xbit_far {_col_conn(far_wl, far_line, far_sae, far_dl, far_wrena, far_wrenan, far_q)} "
        f"{col_far_name}"
    )
    top_body.append(f"Xreplica rwlr prechn {rblr_rep_net} rpq vdd_p vss {rep_subckt_name}")

    top_subckt = (
        f".SUBCKT {subckt_name} {' '.join(top_pins)}\n"
        + "\n".join(top_body)
        + f"\n.ENDS {subckt_name}\n"
    )
    netlist = "\n".join(
        [base_osdi, *rep_extras, col_near_subckt, col_far_subckt, rep_subckt, top_subckt]
    )

    # Idle-state initial conditions for the controller, output latches, and replica.
    local = {
        "CLKB": 1, "ARMED": 1, "ARMB": 0, "SET": 0, "REQB": 1, "REQ": 0,
        "EN": 1, "PN": 1, "ERN": 1, "EV0": 0, "SN": 1, "DONE": 0,
        "EVB": 1, "READY": 0,
    }
    local |= {f"DL{i}": i % 2 for i in range(spec.done_delay - 1)}
    idle_nodes = {f"xm.c_{k.lower()}": v for k, v in local.items()}
    idle_nodes |= {f"xm.{k.lower()}": v for k, v in prechn_chain_idle(spec).items()}
    idle_nodes |= {f"xm.{far}": idle_nodes[f"xm.{near}"] for near, far in row_wires.items()}
    idle_nodes |= {
        "xm.e_ck": 1,
        "xm.cebl": 1,
        "xm.ce": 0,
        **{f"xm.a{c_idx}_ck": 1 for c_idx in range(len(spec.access_latches))},
        **{f"xm.a{c_idx}_ckp": 0 for c_idx in range(len(spec.access_latches))},
        "xm.lck": 0,
        "xm.prechn": 0,
        "xm.wlen": 0,
        "xm.sample": 0,
        "xm.sae": 0,
        "xm.wrena": 0,
        "xm.wrenan": 1,
        "xm.xbit0.xspine.ol_y2": 0,
        "xm.xbit_far.xspine.ol_y2": 0,
        "xm.rwlr": 0,
        "xm.r_rpwn": 1,
        "xm.rblr": 1,
        "xm.xreplica.xspine.ol_y2": 0,
    }

    full_count = _full_macro_device_count(spec)
    reduced_count = n_top_trans + n_col_near + n_col_far + n_rep_trans
    ratio = 1.0 - reduced_count / full_count
    stats = {
        "full_devices": full_count,
        "reduced_devices": reduced_count,
        "reduction_pct": round(100.0 * ratio, 2),
        "active_slots": list(slots),
        "watched_bits": [bit_near, bit_far],
        "wire_model": wm,
        "sae_fins_per_bit": SAE_FINS_PER_BIT,
        "sae_m5_tracks": spec.sae_m5_tracks,
    }
    return ReducedMacroNetlist(
        spec=spec,
        active_slots=slots,
        bit_near=bit_near,
        bit_far=bit_far,
        wire_model=wm,
        subckt_name=subckt_name,
        pins=top_pins,
        netlist=netlist,
        models=frozenset(models),
        full_device_count=full_count,
        reduced_device_count=reduced_count,
        reduction_ratio=ratio,
        reduction_stats=stats,
        idle_nodes=idle_nodes,
        active_replica_rows=rep_ic_cells,
        far_sae_node=f"xm.{far_sae}",
    )


# ── ngspice BSIM-CMG 107 runner with convergence cascade ─────────────────────


def _pwl_ps(points: Sequence[tuple[float, int]], vdd: float, ramp_ps: float) -> str:
    """Build a ngspice PWL source from ``(time_ps, level)`` pairs with ``ramp_ps`` 0-100% ramp."""
    ordered = sorted(points, key=lambda p: p[0])
    level = ordered[0][1]
    out = [f"0 {level * vdd:g}"]
    last_t = 0.0
    for t, value in ordered[1:]:
        if value == level:
            continue
        t_start = max(float(t), last_t + 0.05)
        out.append(f"{t_start:.4f}p {level * vdd:g}")
        out.append(f"{t_start + ramp_ps:.4f}p {value * vdd:g}")
        last_t = t_start + ramp_ps
        level = value
    return "PWL(" + " ".join(out) + ")"


def _write_models(models: frozenset[str], corner: RomCorner, out: Path) -> None:
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(models)) + "\n"
    )


@dataclass(frozen=True)
class _SimResult:
    time_ps: np.ndarray
    traces: dict[str, np.ndarray]
    vdd: float

    def at(self, name: str, t_ps: float) -> float:
        return float(np.interp(t_ps, self.time_ps, self.traces[name]))

    def crossing(
        self,
        name: str,
        start_ps: float,
        end_ps: float,
        *,
        rising: bool,
        level: float = 0.5,
    ) -> float | None:
        thresh = level * self.vdd
        mask = (self.time_ps >= start_ps) & (self.time_ps <= end_ps)
        t = self.time_ps[mask]
        v = self.traces[name][mask]
        if len(t) < 2:
            return None
        above = v >= thresh
        hits = np.flatnonzero(
            (above[1:] & ~above[:-1]) if rising else (~above[1:] & above[:-1])
        )
        if not len(hits):
            return None
        i = int(hits[0])
        dv = v[i + 1] - v[i]
        if dv == 0.0:
            return float(t[i])
        return float(t[i] + (thresh - v[i]) * (t[i + 1] - t[i]) / dv)


def _run_transient(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    stim_pwl: Mapping[str, str],
    stop_ps: float,
    watch: Sequence[str],
    load_ff: float = 2.0,
    cell_init: Mapping[tuple[int, int], int] | None = None,
    ol_init: Mapping[int, int] | None = None,
    max_step_ps: float = 2.0,
    tmax_ps: float | None = None,
    timeout_s: float = 600.0,
) -> _SimResult:
    """Execute one BSIM-CMG 107 transient on ``red`` with TT/FF/SS solver cascade."""
    out.mkdir(parents=True, exist_ok=True)
    _write_models(red.models, corner, out)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    vdd = corner.vdd
    klu_ok = _supports_klu(simulator)
    init_step = max_step_ps
    if corner.temperature_c < 0:
        # The second attempt keeps the step and loosens the current tolerance:
        # past 16 bits a macro's operating point at -40C (its PRECHN chain and lines)
        # can fail to converge at 1e-12. Try 1e-10 with both shunts. In
        # ngspice 45 the roadmap-wire 1024x128 needs 1e9 at 2 ps, while
        # maximum wires work at 1e8. The 1e9 run agreed within 0.2 ps
        # with a 0.5 ps step and 1e-11 current tolerance.
        attempts: list[tuple[float, str, str, bool]] = [
            (init_step, "1e9", "1e-12", klu_ok),
            (init_step, "1e9", "1e-11", klu_ok),
            (init_step, "1e8", "1e-10", klu_ok),
            (init_step, "1e9", "1e-10", klu_ok),
            (min(init_step, 1.0), "1e9", "1e-12", klu_ok),
            (min(init_step, 1.0), "1e9", "1e-11", klu_ok),
        ]
    else:
        # At 1e-12 a 512x64 or 1024x64 can stop on a time step too small at a
        # node of the controller.  At 1e-10 it runs, 16 times faster than the
        # 1 ps steps without KLU that also pass; where both tolerances run
        # (2048x64) CLK to DOUT is the same to 0.001 ps.
        attempts = [
            (init_step, "1e10", "1e-12", klu_ok),
            (init_step, "1e10", "1e-10", klu_ok),
            (min(init_step, 1.0), "1e9", "1e-11", klu_ok),
        ]
    if klu_ok:
        attempts.append((min(init_step, 1.0), "1e9", "1e-11", False))
    attempts.append((0.5, "1e9", "1e-11", False))

    # Build static body lines shared across solver attempts.
    conn_tokens = [
        "vdd_p" if p == "vdd_p" else "vdd_c" if p == "vdd_c" else "0" if p == "vss" else p
        for p in red.pins
    ]
    ic_lines: list[str] = []
    spec = red.spec
    for slot in red.active_slots:
        for side_idx in range(2):
            for row in range(MUX):
                addr = side_idx * (spec.wordlines * MUX) + slot * MUX + row
                for b in red.watched_bits:
                    val = (
                        cell_init[(addr, b)]
                        if cell_init is not None and (addr, b) in cell_init
                        else initial_bit(addr, b)
                    )
                    inst = red.cell_instance(addr, b)
                    ic_lines.append(f".ic v({inst}.qb)={(1 - val) * vdd:g}")
    for cell_path, qb_level in red.active_replica_rows:
        ic_lines.append(f".ic v({cell_path}.qb)={qb_level * vdd:g}")

    idle_map = dict(red.idle_nodes)
    if ol_init is not None:
        if red.bit_near in ol_init:
            idle_map["xm.xbit0.xspine.ol_y2"] = int(bool(ol_init[red.bit_near]))
        if red.bit_far in ol_init:
            idle_map["xm.xbit_far.xspine.ol_y2"] = int(bool(ol_init[red.bit_far]))
    for node, lvl in idle_map.items():
        ic_lines.append(f".ic v({node})={lvl * vdd:g}")

    def _vec(w: str) -> str:
        wl = w.lower()
        return wl if (wl.startswith("i(") and wl.endswith(")")) else f"v({wl})"

    vec_list = [_vec(w) for w in watch]
    # Split .save / wrdata into chunks of 300 if needed.
    chunk_size = 300
    chunks = [vec_list[i : i + chunk_size] for i in range(0, len(vec_list), chunk_size)]
    wf_names = (
        ["waveform.dat"]
        if len(chunks) == 1
        else [f"waveform_{i}.dat" for i in range(len(chunks))]
    )

    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    last_err = ""
    for attempt_idx, (step_ps, rshunt, abstol, use_klu) in enumerate(attempts):
        eff_tmax = (
            max(step_ps, tmax_ps) if (attempt_idx == 0 and tmax_ps is not None) else step_ps
        )
        opts = (
            f".options reltol=1e-3 abstol={abstol} vntol=1e-6 chgtol=1e-16 "
            f"trtol=3 method=gear rshunt={rshunt}"
        )
        if use_klu:
            opts += " klu"
        lines = [
            f"* {spec.name} reduced transient at {corner.name}",
            ".include models.pm",
            red.netlist,
            f".temp {corner.temperature_c:g}",
            opts,
            # Two independent grounded supplies act as zero-impedance dual ammeters
            # without introducing KLU-hostile series 0V voltage-source loops.
            f"V_vdd_periph vdd_p 0 {vdd:g}",
            f"V_vdd_col vdd_c 0 {vdd:g}",
            f"Xm {' '.join(conn_tokens)} {red.subckt_name}",
        ]
        if load_ff > 0.0:
            lines.append(f"CDOUT_near dout_{red.bit_near} 0 {load_ff:g}f")
            lines.append(f"CDOUT_far dout_{red.bit_far} 0 {load_ff:g}f")
        for pin, pwl_expr in stim_pwl.items():
            lines.append(f"V_{pin} {pin} 0 {pwl_expr}")
        lines.extend(ic_lines)
        for ch in chunks:
            lines.append(".save " + " ".join(ch))
        lines += [
            ".control",
            "set num_threads=1",
            f"pre_osdi {_osdi_command_path(osdi)}",
            "set wr_singlescale",
            "set wr_vecnames",
            "set numdgt=8",
            f"tran {step_ps:g}p {stop_ps:.3f}p 0 {eff_tmax:g}p",
            *(
                f"wrdata {wf} {' '.join(ch)}"
                for wf, ch in zip(wf_names, chunks, strict=True)
            ),
            "quit",
            ".endc",
            ".end",
            "",
        ]
        (out / "run.sp").write_text("\n".join(lines))
        for wf in wf_names:
            (out / wf).unlink(missing_ok=True)
        done = subprocess.run(
            [simulator, "-b", "run.sp"],
            cwd=out,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
        combined = done.stdout + done.stderr
        (out / "run.log").write_text(combined)
        if done.returncode != 0 or _OP_FAILED_RE.search(combined):
            last_err = combined[-400:]
            continue
        if any(not (out / wf).is_file() or (out / wf).stat().st_size == 0 for wf in wf_names):
            last_err = combined[-400:]
            continue
        try:
            tables = [np.loadtxt(out / wf, skiprows=1) for wf in wf_names]
        except (OSError, ValueError):
            last_err = combined[-400:]
            continue
        t_ps = tables[0][:, 0] * 1e12
        if (
            tables[0].ndim != 2
            or not np.isfinite(t_ps).all()
            or t_ps[-1] < stop_ps - _STOP_TOL_NS * 1000.0
        ):
            last_err = f"stopped early at {t_ps[-1]:.2f}/{stop_ps:.2f} ps"
            continue
        traces: dict[str, np.ndarray] = {}
        idx = 0
        for tbl, ch in zip(tables, chunks, strict=True):
            for col_j in range(len(ch)):
                traces[watch[idx]] = tbl[:, col_j + 1]
                idx += 1
        return _SimResult(t_ps, traces, vdd)

    raise RuntimeError(
        f"ngspice failed for {spec.name} at {corner.name} ({out.name}): {last_err}"
    )


def _integrate_window_pj(
    time_ps: np.ndarray,
    current_a: np.ndarray,
    vdd: float,
    t0_ps: float,
    t1_ps: float,
    *,
    subtract_quiet: bool = True,
) -> float:
    """Integrate ``-I(V_supply) * VDD`` over ``[t0_ps, t1_ps]`` in pJ.

    For grounded supplies ``V_vdd_x vdd_x 0 VDD``, negative branch current
    ``-I(V_vdd_x)`` is the current delivered into the circuit.
    """
    inside = (time_ps > t0_ps) & (time_ps < t1_ps)
    ts = np.concatenate(([t0_ps], time_ps[inside], [t1_ps]))
    # Power in W = A * V; integrating over ps gives pJ!
    p_w = -current_a * vdd
    ps = np.concatenate(
        (
            [float(np.interp(t0_ps, time_ps, p_w))],
            p_w[inside],
            [float(np.interp(t1_ps, time_ps, p_w))],
        )
    )
    if subtract_quiet:
        t_q = t0_ps + 0.85 * (t1_ps - t0_ps)
        q_mask = ts >= t_q
        if np.any(q_mask):
            p_quiet = max(0.0, float(np.median(ps[q_mask])))
            ps = ps - p_quiet
    return max(0.0, float(np.trapezoid(ps, ts)))


# ── Reduced-cycle simulation (for reduced-vs-full validation) ─────────────────


@dataclass(frozen=True)
class ReducedCycleResult:
    """Result of running a ``macro_bench.Cycle`` sequence on the reduced netlist."""

    corner: str
    period_ns: float
    reads: list[dict[str, Any]]
    writes: list[dict[str, Any]]
    clk_to_dout_ps: float | None
    min_write_margin_ps: float | None
    read_energy_pj: float | None
    write_energy_pj: float | None
    per_cycle_energy_pj: list[dict[str, float]]
    passed: bool


def run_reduced_cycles(
    spec: MacroSpec,
    cycles: Sequence[Cycle],
    corner: str | RomCorner,
    osdi: Path,
    out: Path,
    *,
    period: float = 2.0,
    slew_ns: float = 0.02,
    load_ff: float = 2.0,
    wire_rc: bool = False,
    wire_model: Literal["rc", "bench", "none"] | None = None,
    active_slots: Sequence[int] | None = None,
    max_step_ps: float = 2.0,
    subtract_quiet_leakage: bool = True,
    measure_sense: bool = False,
    timeout_s: float = 600.0,
) -> ReducedCycleResult:
    """Simulate a ``macro_bench.Cycle`` sequence on ``reduced_macro_netlist``.

    With ``measure_sense``, each read also reports the far column's pulse
    above half VDD and the bitline differential at its leading edge.
    """
    if isinstance(corner, str):
        _, c_obj = _rom_corner(corner)
    else:
        c_obj = corner

    needed_slots = set(default_active_slots(spec) if active_slots is None else active_slots)
    for cyc in cycles:
        for addr in (cyc.write, cyc.read):
            if addr is not None:
                needed_slots.add(int(spec.location(addr)["wordline"]))
    red = reduced_macro_netlist(
        spec, active_slots=sorted(needed_slots), wire_rc=wire_rc, wire_model=wire_model
    )

    period_ps = period * 1000.0
    ramp_ps = slew_ns * 1000.0
    a = spec.address_bits
    steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0)],
        "ceb": [(0.0, 1)],
        "web": [(0.0, 1)],
        **{f"addr_{k}": [(0.0, 0)] for k in range(a)},
        f"din_{red.bit_near}": [(0.0, 0)],
        f"din_{red.bit_far}": [(0.0, 0)],
    }
    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        t_in = edge - 0.5 * period_ps
        steps["clk"] += [(edge, 1), (edge + 0.5 * period_ps, 0)]
        addr = cyc.write if cyc.write is not None else cyc.read
        steps["ceb"].append((t_in, 0 if addr is not None else 1))
        steps["web"].append((t_in, 0 if cyc.write is not None else 1))
        if addr is not None:
            for k in range(a):
                steps[f"addr_{k}"].append((t_in, (addr >> k) & 1))
        if cyc.write is not None:
            for b in red.watched_bits:
                steps[f"din_{b}"].append((t_in, (cyc.data >> b) & 1))
    end_ps = (len(cycles) + 1) * period_ps
    steps["ceb"].append((end_ps - 0.5 * period_ps, 1))
    steps["web"].append((end_ps - 0.5 * period_ps, 1))
    stim_pwl = {pin: _pwl_ps(pts, c_obj.vdd, ramp_ps) for pin, pts in steps.items()}

    watch = [
        "clk",
        f"dout_{red.bit_near}",
        f"dout_{red.bit_far}",
        "i(v_vdd_periph)",
        "i(v_vdd_col)",
        *(
            f"xm.{_node(wordline_net(h, s, sl))}"
            for h in ("U", "L")
            for s in SIDES
            for sl in red.active_slots
        ),
    ]
    watched_addrs = sorted(
        {addr for cyc in cycles for addr in (cyc.write, cyc.read) if addr is not None}
    )
    for addr in watched_addrs:
        for b in red.watched_bits:
            inst = red.cell_instance(addr, b)
            watch.extend((f"{inst}.q", f"{inst}.qb"))

    sense_pairs = {}
    if measure_sense:
        watch.append(red.far_sae_node)
        for addr in watched_addrs:
            loc = spec.location(addr)
            suffix = "_r" if loc["side"] == "R" else ""
            pair = tuple(f"xm.xbit_far.{net}{suffix}_{loc['row']}" for net in ("bl", "bln"))
            sense_pairs[addr] = pair
            watch.extend(node for node in pair if node not in watch)

    stop_ps = (len(cycles) + 1.5) * period_ps
    sim = _run_transient(
        red,
        c_obj,
        osdi,
        out,
        stim_pwl=stim_pwl,
        stop_ps=stop_ps,
        watch=watch,
        load_ff=load_ff,
        max_step_ps=max_step_ps,
        timeout_s=timeout_s,
    )

    half_v = c_obj.vdd / 2.0
    memory = {
        (addr, b): initial_bit(addr, b)
        for addr in watched_addrs
        for b in red.watched_bits
    }
    reads: list[dict[str, Any]] = []
    writes: list[dict[str, Any]] = []
    clk_qs: list[float] = []
    margins: list[float] = []
    cycle_energies: list[dict[str, float]] = []
    read_es: list[float] = []
    write_es: list[float] = []

    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        end = edge + period_ps - 20.0
        t_win_end = edge + period_ps
        e_p = _integrate_window_pj(
            sim.time_ps,
            sim.traces["i(v_vdd_periph)"],
            c_obj.vdd,
            edge - 20.0,
            t_win_end - 20.0,
            subtract_quiet=subtract_quiet_leakage,
        )
        e_2c = _integrate_window_pj(
            sim.time_ps,
            sim.traces["i(v_vdd_col)"],
            c_obj.vdd,
            edge - 20.0,
            t_win_end - 20.0,
            subtract_quiet=subtract_quiet_leakage,
        )
        e_tot = e_p + (spec.bits / 2.0) * e_2c
        cycle_energies.append(
            {"cycle": float(n), "e_periph_pj": e_p, "e_2cols_pj": e_2c, "e_total_pj": e_tot}
        )

        if cyc.read is not None:
            read_es.append(e_tot)
            delays: list[float] = []
            ok = True
            for b in red.watched_bits:
                exp_b = memory[(cyc.read, b)]
                got_b = int(sim.at(f"dout_{b}", end) > half_v)
                ok &= got_b == exp_b
                hits = _crossings(sim.time_ps, sim.traces[f"dout_{b}"], half_v)
                hits = hits[(hits > edge) & (hits < end)]
                if len(hits):
                    delays.append(float(hits[0] - edge))
            clk_qs.extend(delays)
            sense = {}
            if measure_sense:
                up = sim.crossing(red.far_sae_node, edge, end, rising=True)
                down = sim.crossing(red.far_sae_node, up, end, rising=False) if up is not None else None
                bl, bln = sense_pairs[cyc.read]
                sense = {
                    "far_sae_ps": down - up if down is not None else 0.0,
                    "far_split_mv": 1000 * abs(sim.at(bl, up) - sim.at(bln, up)) if up is not None else None,
                }
            reads.append(
                {
                    "cycle": n,
                    "address": cyc.read,
                    **sense,
                    "ok": ok,
                    "clk_to_dout_ps": max(delays) if delays else None,
                    "energy_pj": e_tot,
                }
            )
        if cyc.write is not None:
            write_es.append(e_tot)
            where = spec.location(cyc.write)
            ok = True
            margin: float | None = None
            for b in red.watched_bits:
                want = (cyc.data >> b) & 1
                memory[(cyc.write, b)] = want
                inst = red.cell_instance(cyc.write, b)
                got = int(sim.at(f"{inst}.q", end) > sim.at(f"{inst}.qb", end))
                ok &= got == want
                half_tag = "U" if (b == red.bit_near or spec.bits >= 3) else "L"
                wl_tr = sim.traces[
                    f"xm.{_node(wordline_net(half_tag, str(where['side']), int(where['wordline'])))}"
                ]
                falls = _crossings(sim.time_ps, wl_tr, half_v)
                falls = falls[(falls > edge) & (falls < end)]
                diff = sim.traces[f"{inst}.q"] - sim.traces[f"{inst}.qb"]
                flips = _crossings(sim.time_ps, diff, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(flips) and len(falls) >= 2:
                    m = float(falls[1] - flips[-1])
                    margin = m if margin is None else min(margin, m)
            if margin is not None:
                margins.append(margin)
            writes.append(
                {
                    "cycle": n,
                    "address": cyc.write,
                    "ok": ok,
                    "margin_ps": margin,
                    "energy_pj": e_tot,
                }
            )

    passed = all(r["ok"] for r in reads) and all(w["ok"] for w in writes)
    return ReducedCycleResult(
        corner=c_obj.name,
        period_ns=period,
        reads=reads,
        writes=writes,
        clk_to_dout_ps=max(clk_qs) if clk_qs else None,
        min_write_margin_ps=min(margins) if margins else None,
        read_energy_pj=float(np.mean(read_es)) if read_es else None,
        write_energy_pj=float(np.mean(write_es)) if write_es else None,
        per_cycle_energy_pj=cycle_energies,
        passed=passed,
    )


# ── DC .op static leakage decomposition ───────────────────────────────────────


@dataclass(frozen=True)
class LeakageBreakdown:
    """Kirchhoff-decomposed DC ``.op`` leakage (nW) for ``sram6t``."""

    total_nw: float
    periph_nw: float
    per_spine_nw: float
    per_bitcell_nw: float
    replica_nw: float
    end_rows_nw: float


def _run_dc_op_nw(
    deck_body: str,
    models: frozenset[str],
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    timeout_s: float = 120.0,
) -> float:
    """Measure static DC supply leakage power (nW) of one idle subblock.

    Uses a short settled idle transient (``tran 5n 50n``) with explicit ``.ic``
    on bistable latches and ``rshunt=1e15 gmin=1e-14`` so cross-coupled latches
    (output SR latch, controller NOR latches, 6T bitcells) never settle into a
    metastable midpoint while sub-pA leakage remains uncontaminated by ``rshunt``.
    """
    out.mkdir(parents=True, exist_ok=True)
    _write_models(models, corner, out)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    vdd = corner.vdd
    klu_ok = _supports_klu(simulator)
    # Prefer ngspice's sparse solver on small CCC/spine blocks to eliminate KLU
    # pivot drift on sub-nA leakage currents; at cold FF (-40C), start at
    # rshunt=1e14 (avoids 1e15 source-stepping hangs with <0.05% conductance error).
    if corner.temperature_c < 0:
        configs: list[tuple[str, str, str, bool, str, str]] = [
            ("1e14", "1e-13", "1e-13", False, "tran 5n 50n", "50n"),
            ("1e13", "1e-12", "1e-12", False, "tran 5n 50n", "50n"),
            ("1e13", "1e-12", "1e-12", False, "tran 100p 5n", "5n"),
        ]
    else:
        configs = [
            ("1e15", "1e-14", "1e-14", False, "tran 5n 50n", "50n"),
            ("1e14", "1e-13", "1e-13", False, "tran 5n 50n", "50n"),
            ("1e13", "1e-12", "1e-12", False, "tran 100p 5n", "5n"),
        ]
    if klu_ok:
        configs.append(("1e14", "1e-13", "1e-13", True, "tran 100p 5n", "5n"))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    last_err = ""

    for rsh, gmin, abstol, use_klu, tran_cmd, meas_at in configs:
        opts = (
            f".options reltol=1e-3 abstol={abstol} vntol=1e-6 chgtol=1e-16 "
            f"method=gear rshunt={rsh} gmin={gmin}"
        )
        if use_klu:
            opts += " klu"
        deck = "\n".join(
            [
                f"* sram6t DC leakage at {corner.name}",
                ".include models.pm",
                f".temp {corner.temperature_c:g}",
                opts,
                f"Vsupply vdd 0 {vdd:g}",
                deck_body,
                ".control",
                "set num_threads=1",
                f"pre_osdi {_osdi_command_path(osdi)}",
                tran_cmd,
                f"meas tran i_leak find i(vsupply) at={meas_at}",
                "quit",
                ".endc",
                ".end",
                "",
            ]
        )
        (out / "op.sp").write_text(deck)
        try:
            res = subprocess.run(
                [simulator, "-b", "op.sp"],
                cwd=out,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout_s:g}s (rshunt={rsh})"
            continue
        combined = res.stdout + res.stderr
        (out / "op.log").write_text(combined)
        if res.returncode != 0 or _OP_FAILED_RE.search(combined):
            last_err = combined[-300:]
            continue
        m = re.search(r"^\s*i_leak\s*=\s*([+-]?[0-9.eE+-]+)", combined, re.MULTILINE)
        if m is not None:
            ivdd = float(m.group(1))
            if np.isfinite(ivdd):
                return max(0.0, -ivdd * vdd * 1e9)
        last_err = combined[-300:]

    raise RuntimeError(f"DC leakage failed at {corner.name} ({out.name}): {last_err}")


def _idle_periph_levels(spec: MacroSpec, devs: Sequence[Transistor]) -> dict[str, int]:
    """Propagate exact idle Boolean levels (``CLK=0, CEB=1, WEB=1, ADDR=0, DIN=0``) across ``devs``."""
    fixed: dict[str, int] = {
        "VDD": 1,
        "VSS": 0,
        "CLK": 0,
        "CEB": 1,
        "WEB": 1,
        "RBLR": 1,
        **{f"ADDR<{k}>": 0 for k in range(spec.address_bits)},
        **{f"DIN<{b}>": 0 for b in range(spec.bits)},
    }
    values: dict[str, int] = dict(fixed)
    local = {
        "CLKB": 1, "ARMED": 1, "ARMB": 0, "SET": 0, "REQB": 1, "REQ": 0,
        "EN": 1, "PN": 1, "ERN": 1, "EV0": 0, "SN": 1, "DONE": 0,
        "EVB": 1, "READY": 0,
    }
    local |= {f"DL{i}": i % 2 for i in range(spec.done_delay - 1)}
    values |= {f"C_{k}": v for k, v in local.items()}
    values |= prechn_chain_idle(spec)
    values |= {
        "E_CK": 1,
        "CEBL": 1,
        "CE": 0,
        **{f"A{c_idx}_CK": 1 for c_idx in range(len(spec.access_latches))},
        **{f"A{c_idx}_CKP": 0 for c_idx in range(len(spec.access_latches))},
        "LCK": 0,
        "PRECHN": 0,
        "WLEN": 0,
        "SAMPLE": 0,
        "SAE": 0,
        "wrena": 0,
        "wrenan": 1,
        "RWLR": 0,
        "R_RPWN": 1,
    }
    terminals = {n for d in devs for n in (d.drain, d.gate, d.source)}
    for _ in range(40):
        parent = {n: n for n in terminals}

        def _root(n: str, p: dict[str, str] = parent) -> str:
            while p[n] != n:
                p[n] = p[p[n]]
                n = p[n]
            return n

        for d in devs:
            is_p = d.model.startswith("p")
            if values.get(d.gate) == (0 if is_p else 1):
                parent[_root(d.drain)] = _root(d.source)
        driven: dict[str, set[int]] = {}
        for net, val in fixed.items():
            if net in parent:
                driven.setdefault(_root(net), set()).add(val)
        nxt = dict(values)
        for net in terminals:
            lvls = driven.get(_root(net), set())
            if len(lvls) == 1:
                nxt[net] = next(iter(lvls))
        nxt.update(fixed)
        if nxt == values:
            break
        values = nxt
    return values


def _periph_ccc_signatures(
    spec: MacroSpec, devs: Sequence[Transistor], idle: Mapping[str, int]
) -> Counter[
    tuple[
        tuple[tuple[str, int, int, str, str, str, str], ...],
        tuple[tuple[str, int], ...],
    ]
]:
    """Partition periphery transistors into canonical Channel-Connected Components (CCCs).

    Each CCC is a tiny 2T..10T stage (inverter, NAND, NOR, or latch) whose DC
    leakage converges cleanly at all PVT corners (including cold ``FF -40C``)
    with ``rshunt=1e15`` and zero metastability.
    """
    fixed_pins = {
        "VDD",
        "VSS",
        "CLK",
        "CEB",
        "WEB",
        "RBLR",
        *(f"ADDR<{k}>" for k in range(spec.address_bits)),
        *(f"DIN<{b}>" for b in range(spec.bits)),
    }
    ds_nets = {n for d in devs for n in (d.drain, d.source) if n not in fixed_pins}
    parent = {n: n for n in ds_nets}

    def _root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for d in devs:
        if d.drain not in fixed_pins and d.source not in fixed_pins:
            parent[_root(d.drain)] = _root(d.source)

    comps: dict[str, list[Transistor]] = {}
    for idx, d in enumerate(devs):
        if d.drain not in fixed_pins:
            key = _root(d.drain)
        elif d.source not in fixed_pins:
            key = _root(d.source)
        else:
            key = f"__solo_{idx}"
        comps.setdefault(key, []).append(d)

    def _ext_tok(n: str) -> str:
        if n == "VDD":
            return "V"
        if n == "VSS":
            return "G"
        return "V" if idle.get(n, 0) else "G"

    sig_counts: Counter[
        tuple[
            tuple[tuple[str, int, int, str, str, str, str], ...],
            tuple[tuple[str, int], ...],
        ]
    ] = Counter()
    for c_devs in comps.values():
        local = sorted({n for d in c_devs for n in (d.drain, d.source) if n not in fixed_pins})
        local_set = set(local)
        net_sig: dict[str, tuple[tuple[Any, ...], ...]] = {}
        for n in local:
            t_list = []
            for d in c_devs:
                if d.drain == n or d.source == n or d.gate == n:
                    g_tok = "L" if d.gate in local_set else _ext_tok(d.gate)
                    t_list.append(
                        (d.model, d.fins, d.drain == n or d.source == n, d.gate == n, g_tok, d.bulk)
                    )
            net_sig[n] = tuple(sorted(t_list))
        ordered = sorted(local, key=lambda n: (net_sig[n], idle.get(n, 0), n))
        lmap = {n: f"l{i}" for i, n in enumerate(ordered)}

        def _tok(n: str, lm: Mapping[str, str] = lmap) -> str:
            return lm[n] if n in lm else _ext_tok(n)

        # Fold identical parallel fingers inside each CCC.
        folded: Counter[tuple[str, int, str, str, str, str]] = Counter()
        for d in c_devs:
            dt, gt, st = _tok(d.drain), _tok(d.gate), _tok(d.source)
            bt = "V" if d.bulk == "VDD" else "G"
            if len({dt, gt, st, bt}) == 1:
                continue
            d_c, s_c = (dt, st) if dt <= st else (st, dt)
            folded[d.model, d.length, d_c, gt, s_c, bt] += d.fins
        if not folded:
            continue
        canon_devs = tuple(
            sorted((mod, gl, fins, d_c, gt, s_c, bt) for (mod, gl, d_c, gt, s_c, bt), fins in folded.items())
        )
        local_ic = tuple((lmap[n], idle[n]) for n in ordered if n in idle)
        sig_counts[(canon_devs, local_ic)] += 1

    return sig_counts


def measure_leakage(
    spec: MacroSpec,
    corner: str | RomCorner,
    osdi: Path,
    out: Path,
    *,
    jobs: int = 4,
    timeout_s: float = 120.0,
) -> LeakageBreakdown:
    """Measure exact static leakage via CCC + column Kirchhoff decomposition.

    Decomposes the full macro into exact disjoint idle blocks:
    ``P_leak_total = P_leak_periph + bits * P_leak_spine + words * bits * P_leak_bitcell``
    where ``P_leak_periph`` sums exact deduplicated periphery CCCs plus the
    replica column and end-row fills (matching unreduced ``macro_cdl`` to ``<1%``).
    """
    c_obj = _rom_corner(corner)[1] if isinstance(corner, str) else corner
    vdd = c_obj.vdd
    base_cdl = "\n".join(
        (
            BITCELL_NETLIST,
            REPLICA_CELL_NETLIST,
            CAP_NETLIST,
            DUMMY_NETLIST,
            sideways_block_netlist(io_spec(), name="io6t_spine_block").replace(".END\n", ""),
        )
    )
    base_osdi, base_models = _osdi_netlist(_drop_shorted(base_cdl))
    all_models = frozenset(base_models | {"nmos_rvt", "pmos_rvt", "nmos_sram", "pmos_sram"})

    # 1. Single 6T bitcell in idle (WL=0, BL=VDD, BLN=VDD, Q=0, QB=VDD).
    bitcell_body = "\n".join(
        [
            base_osdi,
            "Xcell 0 vdd vdd vdd 0 sram_cell_6t_122",
            f".ic v(xcell.q)=0 v(xcell.qb)={vdd:g}",
        ]
    )

    # 2. Single replica bitcell in idle (WL=0, BL=VDD, BLN=VDD).
    repcell_body = "\n".join(
        [
            base_osdi,
            f"Xrep 0 vdd vdd vdd 0 {REPLICA_CELL}",
            ".ic v(xrep.q)=0",
        ]
    )

    # 3. Single column spine + 8 col_cap_6t + 8 dummy_6t (averaged over Q=0 and Q=1).
    def _spine_body(ol_val: int) -> str:
        lines = [base_osdi]
        for sfx in ("", "_r"):
            for r in range(MUX):
                lines.append(f"Xcap{sfx}_{r} bln{sfx}_{r} vdd 0 col_cap_6t")
                lines.append(f"Xdum{sfx}_{r} bln{sfx}_{r} vdd 0 dummy_6t")
        # Row 0 left selected (ADDR=0 idle), PRECHN=0, SAE=0, WRENA=0, WRENAN=VDD, D=0.
        sp_pins = [
            "bl_0", "bln_0", "vdd", "0",
            "bl_1", "bln_1", "0", "vdd",
            "bl_2", "bln_2", "0", "vdd",
            "bl_3", "bln_3", "0", "vdd",
            "0",
            "bl_r_0", "bln_r_0", "0", "vdd",
            "bl_r_1", "bln_r_1", "0", "vdd",
            "bl_r_2", "bln_r_2", "0", "vdd",
            "bl_r_3", "bln_r_3", "0", "vdd",
            "0",
            "0", "0", "0", "vdd", "qout", "vdd", "0",
        ]
        lines.append(f"Xsp {' '.join(sp_pins)} io6t_spine_block")
        lines.append(
            f".ic v(xsp.ol_y2)={ol_val * vdd:g} v(xsp.ol_y1)={(1 - ol_val) * vdd:g} "
            f"v(xsp.wd_w)=0 v(xsp.wd_wn)={vdd:g}"
        )
        return "\n".join(lines)

    # 4. Exact CCC-decomposed periphery (all transistors of macro_devices(spec)).
    periph_devs = macro_devices(spec)
    idle_lvls = _idle_periph_levels(spec, periph_devs)
    ccc_counts = _periph_ccc_signatures(spec, periph_devs, idle_lvls)

    def _tok_node(tok: str) -> str:
        return "vdd" if tok == "V" else ("0" if tok == "G" else tok)

    tasks: list[tuple[str, str, int]] = [
        ("bitcell", bitcell_body, 1),
        ("repcell", repcell_body, 1),
        ("spine0", _spine_body(0), 1),
        ("spine1", _spine_body(1), 1),
        ("end_row_1fin", "Nmpt 0 0 0 vdd pmos_rvt L=20n NFIN=1 NF=1", 1),
    ]
    for idx, ((canon_devs, local_ic), mult) in enumerate(sorted(ccc_counts.items())):
        lines = [
            f"Nc{j} {_tok_node(dc)} {_tok_node(gt)} {_tok_node(sc)} {_tok_node(bt)} "
            f"{mod} L={gl}n NFIN={fins} NF=1"
            for j, (mod, gl, fins, dc, gt, sc, bt) in enumerate(canon_devs)
        ]
        if local_ic:
            lines.append(
                ".ic " + " ".join(f"v({ln})={lv * vdd:g}" for ln, lv in local_ic)
            )
        tasks.append((f"ccc_{idx}", "\n".join(lines), mult))

    def _run_one(item: tuple[str, str, int]) -> tuple[str, float, int]:
        tag, body, mult = item
        val = _run_dc_op_nw(
            body, all_models, c_obj, osdi, out / tag, timeout_s=min(timeout_s, 30.0)
        )
        return tag, val, mult

    with ThreadPoolExecutor(max_workers=min(max(1, jobs), len(tasks))) as pool:
        results = list(pool.map(_run_one, tasks))

    by_tag = {tag: val for tag, val, _ in results}
    p_bitcell = by_tag["bitcell"]
    p_repcell = by_tag["repcell"]
    p_spine = 0.5 * (by_tag["spine0"] + by_tag["spine1"])
    p_periph_core = sum(val * mult for tag, val, mult in results if tag.startswith("ccc_"))
    p_replica = (
        p_spine
        + spec.replica_cells * p_repcell
        + (spec.words - spec.replica_cells) * p_bitcell
    )
    p_end_rows = 12 * (2 * spec.wordlines + 3) * by_tag["end_row_1fin"]
    p_periph_total = p_periph_core + p_replica + p_end_rows
    p_total = p_periph_total + spec.bits * p_spine + spec.words * spec.bits * p_bitcell

    return LeakageBreakdown(
        total_nw=round(p_total, 3),
        periph_nw=round(p_periph_total, 3),
        per_spine_nw=round(p_spine, 5),
        per_bitcell_nw=round(p_bitcell, 6),
        replica_nw=round(p_replica, 3),
        end_rows_nw=round(p_end_rows, 5),
    )


# ── Input pin capacitance (charge integral) ──────────────────────────────────


def measure_input_caps(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    timeout_s: float = 300.0,
) -> dict[str, float]:
    """Measure ``CLK``, ``CEB``, ``WEB``, ``ADDR``, ``DIN`` input capacitances (fF).

    Integrates ``|I(V_pin)| dt / VDD`` across both rising and falling transitions
    (with latches transparent for data/address/enable pins to capture worst-case
    active gate + diffusion + wire capacitance, and ``CEB=1`` during ``CLK``).
    """
    spec = red.spec
    vdd = corner.vdd
    ramp_ps = 25.0 / 0.6  # nominal 25 ps 20-80% slew
    # Stagger rise and fall edges cleanly while CLK=0 (latches transparent), then toggle CLK with CEB=1.
    stim_pts: dict[str, list[tuple[float, int]]] = {
        "ceb": [(0.0, 1), (40.0, 0), (140.0, 1)],
        "web": [(0.0, 1), (240.0, 0), (340.0, 1)],
        **{f"addr_{k}": [(0.0, 0)] for k in range(spec.address_bits)},
        f"din_{red.bit_near}": [(0.0, 0)],
        f"din_{red.bit_far}": [(0.0, 0), (640.0, 1), (740.0, 0)],
        "clk": [(0.0, 0), (860.0, 1), (980.0, 0)],
    }
    stim_pts["addr_0"] = [(0.0, 0), (440.0, 1), (540.0, 0)]
    stim_pwl = {p: _pwl_ps(pts, vdd, ramp_ps) for p, pts in stim_pts.items()}

    watch = [
        "i(v_clk)",
        "i(v_ceb)",
        "i(v_web)",
        "i(v_addr_0)",
        f"i(v_din_{red.bit_far})",
    ]
    sim = _run_transient(
        red,
        corner,
        osdi,
        out,
        stim_pwl=stim_pwl,
        stop_ps=1120.0,
        watch=watch,
        load_ff=2.0,
        max_step_ps=1.0,
        timeout_s=timeout_s,
    )

    def _cap_pair_ff(vec: str, t_a: float, t_b: float) -> float:
        vals = []
        for t_edge in (t_a, t_b):
            t0 = max(0.0, t_edge - 5.0)
            t1 = min(float(sim.time_ps[-1]), t_edge + ramp_ps + 45.0)
            mask = (sim.time_ps > t0) & (sim.time_ps < t1)
            ts = np.concatenate(([t0], sim.time_ps[mask], [t1]))
            i_abs = np.abs(sim.traces[vec])
            is_ = np.concatenate(
                (
                    [float(np.interp(t0, sim.time_ps, i_abs))],
                    i_abs[mask],
                    [float(np.interp(t1, sim.time_ps, i_abs))],
                )
            )
            # I (A) * dt (ps) = pC; pC / V * 1000 = fF.
            q_pc = float(np.trapezoid(is_, ts))
            vals.append(q_pc / vdd * 1000.0)
        return round(max(1e-3, float(np.mean(vals))), 4)

    return {
        "CLK": _cap_pair_ff("i(v_clk)", 860.0, 980.0),
        "CEB": _cap_pair_ff("i(v_ceb)", 40.0, 140.0),
        "WEB": _cap_pair_ff("i(v_web)", 240.0, 340.0),
        "ADDR": _cap_pair_ff("i(v_addr_0)", 440.0, 540.0),
        "DIN": _cap_pair_ff(f"i(v_din_{red.bit_far})", 640.0, 740.0),
    }


# ── Mode-separated dynamic energy (idle, read, write, dout_toggle) ───────────


def measure_energy(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    period_ps: float,
    load_ff: float = 2.0,
    slew_ps: float = 25.0,
    jobs: int = 3,
    timeout_s: float = 600.0,
) -> tuple[dict[str, float], float, dict[str, Any]]:
    """Measure dedicated ``idle``, ``read``, and ``write`` dynamic energies (pJ)
    and ``dout_toggle_fj`` via dual-ammeter scaling.

    Subtracts quiescent DC leakage from each cycle and subtracts external
    ``C_load * VDD^2`` switching energy on rising ``DOUT`` edges so OpenSTA does
    not double-count external switching power.
    """
    spec = red.spec
    vdd = corner.vdd
    vdd2 = vdd * vdd
    ramp_ps = slew_ps / 0.6
    a = spec.address_bits
    scale_cols = spec.bits / 2.0

    # Addresses: both at slot=0 (far end of bitline), row=0 and row=1 on left side.
    addr_0 = 0  # stores 0 on both watched bits
    addr_1 = 1  # stores 1 on both watched bits
    cell_init = {
        (addr_0, red.bit_near): 0,
        (addr_0, red.bit_far): 0,
        (addr_1, red.bit_near): 1,
        (addr_1, red.bit_far): 1,
    }

    def _build_stim(
        seq: Sequence[tuple[int, int, int, int]],
    ) -> tuple[dict[str, str], float]:
        """``seq`` entries are ``(ceb, web, addr, din_bit_val)`` per cycle."""
        pts: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0)],
            "ceb": [(0.0, seq[0][0])],
            "web": [(0.0, seq[0][1])],
            **{f"addr_{k}": [(0.0, (seq[0][2] >> k) & 1)] for k in range(a)},
            f"din_{red.bit_near}": [(0.0, seq[0][3])],
            f"din_{red.bit_far}": [(0.0, seq[0][3])],
        }
        for n, (ceb, web, addr, din_v) in enumerate(seq):
            edge = (n + 1) * period_ps
            t_in = edge - 0.5 * period_ps
            pts["clk"] += [(edge, 1), (edge + 0.5 * period_ps, 0)]
            pts["ceb"].append((t_in, ceb))
            pts["web"].append((t_in, web))
            for k in range(a):
                pts[f"addr_{k}"].append((t_in, (addr >> k) & 1))
            pts[f"din_{red.bit_near}"].append((t_in, din_v))
            pts[f"din_{red.bit_far}"].append((t_in, din_v))
        stop = (len(seq) + 0.95) * period_ps
        return {p: _pwl_ps(v, vdd, ramp_ps) for p, v in pts.items()}, stop

    # 1. Idle (CEB=1): 1 cycle (circuit starts in exact idle .ic).
    idle_seq = ((1, 1, addr_0, 0),)
    # 2. Read (CEB=0, WEB=1): (0, 1, 1, 0) starting from ol_init=0 -> covers 0->0, 0->1, 1->1, 1->0!
    read_seq = (
        (0, 1, addr_0, 0),
        (0, 1, addr_1, 0),
        (0, 1, addr_1, 0),
        (0, 1, addr_0, 0),
    )
    # 3. Write (CEB=0, WEB=0): (0, 1, 1, 0) starting from cell=0 -> covers 0->0, 0->1, 1->1, 1->0!
    write_seq = (
        (0, 0, addr_0, 0),
        (0, 0, addr_0, 1),
        (0, 0, addr_0, 1),
        (0, 0, addr_0, 0),
    )

    watch_base = [
        "clk",
        f"dout_{red.bit_near}",
        f"dout_{red.bit_far}",
        "i(v_vdd_periph)",
        "i(v_vdd_col)",
    ]

    def _run_mode(
        item: tuple[str, Sequence[tuple[int, int, int, int]]],
    ) -> tuple[str, _SimResult]:
        tag, seq = item
        stim, stop = _build_stim(seq)
        sim = _run_transient(
            red,
            corner,
            osdi,
            out / tag,
            stim_pwl=stim,
            stop_ps=stop,
            watch=watch_base,
            load_ff=load_ff,
            cell_init=cell_init,
            ol_init={red.bit_near: 0, red.bit_far: 0},
            max_step_ps=2.0,
            tmax_ps=6.0,
            timeout_s=timeout_s,
        )
        return tag, sim

    with ThreadPoolExecutor(max_workers=min(jobs, 3)) as pool:
        sims = dict(
            pool.map(_run_mode, (("idle", idle_seq), ("read", read_seq), ("write", write_seq)))
        )

    def _cycle_parts(sim: _SimResult, cyc_idx: int) -> tuple[float, float]:
        t0 = (cyc_idx + 1) * period_ps - 20.0
        t1 = min(float(sim.time_ps[-1]), (cyc_idx + 2) * period_ps - 20.0)
        ep = _integrate_window_pj(
            sim.time_ps, sim.traces["i(v_vdd_periph)"], vdd, t0, t1, subtract_quiet=True
        )
        ec = _integrate_window_pj(
            sim.time_ps, sim.traces["i(v_vdd_col)"], vdd, t0, t1, subtract_quiet=True
        )
        return ep, ec

    # Verify read simulation actually toggled DOUT properly (0, 1, 1, 0).
    read_sim = sims["read"]
    expected_read = (0, 1, 1, 0)
    for idx, exp in enumerate(expected_read):
        t_chk = min(float(read_sim.time_ps[-1]) - 5.0, (idx + 2) * period_ps - 30.0)
        for b in red.watched_bits:
            v_q = read_sim.at(f"dout_{b}", t_chk)
            if abs(v_q - exp * vdd) > _LEVEL_TOL * vdd:
                raise RuntimeError(
                    f"energy read cycle {idx} bit {b} mismatch: {v_q:.3f}V vs expected {exp}"
                )

    # Idle energy (cycle 0).
    ep_idle, ec_idle = _cycle_parts(sims["idle"], 0)
    e_idle_pj = max(1e-5, ep_idle + scale_cols * ec_idle)

    # Read energy across cycles 0..3 = (0->0, 0->1, 1->1, 1->0).
    r_parts = [_cycle_parts(read_sim, k) for k in range(4)]
    r_ep = [p for p, _ in r_parts]
    r_ec = [c for _, c in r_parts]
    # Non-toggling read cycles: k=0 (0->0) and k=2 (1->1) -> zero external C_load energy!
    e_read_notoggle_pj = 0.5 * (
        (r_ep[0] + scale_cols * r_ec[0]) + (r_ep[2] + scale_cols * r_ec[2])
    )
    # Toggling output energy per bit (excluding external C_load * Vdd^2 on rise):
    # r_ec[1] has BOTH instrumented DOUTs rising 0->1; r_ec[3] has BOTH falling 1->0.
    ext_rise_2cols_pj = 2.0 * load_ff * vdd2 / 1000.0
    e_dout_rise_fj = max(0.0, 0.5 * (r_ec[1] - r_ec[2] - ext_rise_2cols_pj) * 1000.0)
    e_dout_fall_fj = max(0.0, 0.5 * (r_ec[3] - r_ec[0]) * 1000.0)
    dout_toggle_fj = round(max(1e-4, 0.5 * (e_dout_rise_fj + e_dout_fall_fj)), 4)

    # Write energy across cycles 0..3 = (0->0, 0->1, 1->1, 1->0) (DOUT never toggles).
    w_parts = [_cycle_parts(sims["write"], k) for k in range(4)]
    w_tots = [ep + scale_cols * ec for ep, ec in w_parts]
    e_write_pj = float(np.mean(w_tots))

    mode_energy_pj = {
        "idle": round(e_idle_pj, 6),
        "read": round(e_read_notoggle_pj, 6),
        "write": round(e_write_pj, 6),
    }
    breakdown = {
        "idle_periph_pj": round(ep_idle, 6),
        "idle_2cols_pj": round(ec_idle, 6),
        "read_periph_pj": round(float(np.mean(r_ep)), 6),
        "read_2cols_notoggle_pj": round(0.5 * (r_ec[0] + r_ec[2]), 6),
        "read_2cols_toggle_avg_pj": round(float(np.mean(r_ec)), 6),
        "write_periph_pj": round(float(np.mean([p for p, _ in w_parts])), 6),
        "write_2cols_pj": round(float(np.mean([c for _, c in w_parts])), 6),
        "dout_rise_int_fj": round(e_dout_rise_fj, 4),
        "dout_fall_int_fj": round(e_dout_fall_fj, 4),
    }
    return mode_energy_pj, dout_toggle_fj, breakdown


# ── Bracketed parallel search helper ─────────────────────────────────────────


def _search_limit(
    eval_batch: Callable[[Sequence[float]], Sequence[bool]],
    low: float,
    high: float,
    *,
    points: int = 4,
    resolution: float = 3.0,
) -> float:
    """Smallest passing value in ``(low, high]`` via parallel batched bisection."""
    lo, hi = float(low), float(high)
    while hi - lo > resolution:
        step = (hi - lo) / (points + 1)
        cand = [lo + step * (i + 1) for i in range(points)]
        results = list(eval_batch(cand))
        failed = [v for v, ok in zip(cand, results, strict=True) if not ok]
        if failed:
            lo = max(failed)
        passed = [v for v, ok in zip(cand, results, strict=True) if ok and v > lo]
        if passed:
            hi = min(passed)
    return hi


# ── Setup & Hold characterization per input class ────────────────────────────


def _characterize_setup_hold(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    t_prechn_ps: float,
    t_latch_ps: float,
    slew_ps: float = 25.0,
    jobs: int = 4,
    resolution: float = 4.5,
    timeout_s: float = 300.0,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Measure setup & hold per input class (``CEB``, ``WEB``, ``ADDR``, ``DIN``).

    The access latches shut on their rows' buffered ``LCK``, `t_latch_ps`
    after ``CLK`` (`_characterize_clk_q_2d`), not on ``PRECHN``: their
    brackets are about that time.  ``CKP`` is within 0.2 V of the supply, and
    the latch's last pass gate off, 4 to 8 ps after it (64 x 2 to 1024 x 128
    at all three corners), so the hold bracket's top, which `_search_limit`
    returns untested if nothing under it passes, is past a shut latch.

    Checks functional latch capture (``CEBL``, ``RE``, ``AL<k>``, ``DL<k>``)
    across both rising (``0->1``) and falling (``1->0``) directions, reporting
    worst-case per class.  Returns ``(setup_ps, hold_ps, raw_setup_ps, raw_hold_ps)``
    where ``setup_ps`` and ``hold_ps`` are clamped to ``>= 0.0`` for Liberty.
    """
    spec = red.spec
    vdd = corner.vdd
    ramp_ps = slew_ps / 0.6
    edge_start = 100.0  # CLK 0->1 ramp start (ps)
    clk_50 = edge_start + 0.5 * ramp_ps
    a = spec.address_bits
    half_v = 0.5 * vdd
    # Worst-case address bits: LSB (mux row 0) and MSB (side bit / top rank).
    addr_bits_checked = sorted({0, spec.side_bit})

    def _base_stim(
        *,
        ceb_pts: list[tuple[float, int]],
        web_pts: list[tuple[float, int]],
        addr_map: Mapping[int, list[tuple[float, int]]] | None = None,
        din_map: Mapping[int, list[tuple[float, int]]] | None = None,
        clk_high_ps: float = 240.0,
    ) -> dict[str, str]:
        am = addr_map or {}
        dm = din_map or {}
        pts: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0), (edge_start, 1), (edge_start + clk_high_ps, 0)],
            "ceb": ceb_pts,
            "web": web_pts,
            **{f"addr_{k}": list(am.get(k, [(0.0, 0)])) for k in range(a)},
            f"din_{red.bit_near}": list(dm.get(red.bit_near, [(0.0, 0)])),
            f"din_{red.bit_far}": list(dm.get(red.bit_far, [(0.0, 0)])),
        }
        return {p: _pwl_ps(v, vdd, ramp_ps) for p, v in pts.items()}

    def _eval_ceb(kind: Literal["setup", "hold"], init_val: int, t_val: float, tag: str) -> bool:
        target_val = 1 - init_val
        t_tr = max(
            5.0,
            (clk_50 - t_val if kind == "setup" else clk_50 + t_val) - 0.5 * ramp_ps,
        )
        want_cebl = target_val if kind == "setup" else init_val
        t_stop = edge_start + max(130.0, t_prechn_ps + 45.0)
        stim = _base_stim(
            ceb_pts=[(0.0, init_val), (t_tr, target_val)],
            web_pts=[(0.0, 1)],
            clk_high_ps=max(160.0, t_prechn_ps + 65.0),
        )
        try:
            sim = _run_transient(
                red,
                corner,
                osdi,
                out / tag,
                stim_pwl=stim,
                stop_ps=t_stop,
                watch=("clk", "xm.cebl", "xm.prechn"),
                load_ff=2.0,
                max_step_ps=2.0,
                tmax_ps=4.0,
                timeout_s=timeout_s,
            )
        except RuntimeError:
            return False
        v_cebl = sim.at("xm.cebl", t_stop - 15.0)
        ok_latch = abs(v_cebl - want_cebl * vdd) < _LEVEL_TOL * vdd
        prechn_peak = float(np.max(sim.traces["xm.prechn"]))
        ok_ctrl = (prechn_peak > half_v) if want_cebl == 0 else (prechn_peak < half_v)
        return ok_latch and ok_ctrl

    def _eval_web(kind: Literal["setup", "hold"], init_val: int, t_val: float, tag: str) -> bool:
        target_val = 1 - init_val
        t_tr = max(
            5.0,
            (clk_50 - t_val if kind == "setup" else clk_50 + t_val) - 0.5 * ramp_ps,
        )
        want_re = target_val if kind == "setup" else init_val
        t_stop = clk_50 + t_prechn_ps + 80.0
        stim = _base_stim(
            ceb_pts=[(0.0, 0)],
            web_pts=[(0.0, init_val), (t_tr, target_val)],
            clk_high_ps=t_prechn_ps + 100.0,
        )
        try:
            sim = _run_transient(
                red,
                corner,
                osdi,
                out / tag,
                stim_pwl=stim,
                stop_ps=t_stop,
                watch=("clk", "xm.prechn", "xm.re"),
                load_ff=2.0,
                max_step_ps=2.0,
                tmax_ps=4.0,
                timeout_s=timeout_s,
            )
        except RuntimeError:
            return False
        t_samp = t_stop - 10.0
        return abs(sim.at("xm.re", t_samp) - want_re * vdd) < _LEVEL_TOL * vdd

    def _eval_addr_din(
        kind: Literal["setup", "hold"], init_val: int, t_val: float, tag: str
    ) -> tuple[bool, bool]:
        """Evaluate ``ADDR`` and ``DIN`` latch capture jointly in one read-mode transient."""
        target_val = 1 - init_val
        t_tr = max(
            5.0,
            (clk_50 - t_val if kind == "setup" else clk_50 + t_val) - 0.5 * ramp_ps,
        )
        want = target_val if kind == "setup" else init_val
        addr_map = {k: [(0.0, init_val), (t_tr, target_val)] for k in addr_bits_checked}
        din_map = {
            red.bit_near: [(0.0, init_val), (t_tr, target_val)],
            red.bit_far: [(0.0, init_val), (t_tr, target_val)],
        }
        t_stop = clk_50 + t_prechn_ps + 80.0
        stim = _base_stim(
            ceb_pts=[(0.0, 0)],
            web_pts=[(0.0, 1)],
            addr_map=addr_map,
            din_map=din_map,
            clk_high_ps=t_prechn_ps + 100.0,
        )
        watch = [
            "clk",
            "xm.prechn",
            *(f"xm.al_{k}" for k in addr_bits_checked),
            f"xm.dl_{red.bit_near}",
            f"xm.dl_{red.bit_far}",
        ]
        try:
            sim = _run_transient(
                red,
                corner,
                osdi,
                out / tag,
                stim_pwl=stim,
                stop_ps=t_stop,
                watch=watch,
                load_ff=2.0,
                max_step_ps=2.0,
                tmax_ps=4.0,
                timeout_s=timeout_s,
            )
        except RuntimeError:
            return False, False
        t_samp = t_stop - 10.0
        ok_addr = all(
            abs(sim.at(f"xm.al_{k}", t_samp) - want * vdd) < _LEVEL_TOL * vdd
            for k in addr_bits_checked
        )
        ok_din = all(
            abs(sim.at(f"xm.dl_{b}", t_samp) - want * vdd) < _LEVEL_TOL * vdd
            for b in red.watched_bits
        )
        return ok_addr, ok_din

    # Tight 70-75 ps brackets centered on CLK (CEB) and the latch rows' clock
    # (WEB/ADDR/DIN): strictly 2 rounds of 4 points -> <=3.0 ps resolution!
    ceb_su_br = (-15.0, 55.0)
    ceb_ho_br = (-25.0, 45.0)
    acc_su_br = (-t_latch_ps, -t_latch_ps + 75.0)
    acc_ho_br = (t_latch_ps - 55.0, t_latch_ps + 20.0)

    raw_setup: dict[str, float] = {}
    raw_hold: dict[str, float] = {}

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:

        def _search_scalar(
            fn: Callable[[Literal["setup", "hold"], int, float, str], bool],
            cls_name: str,
            kind: Literal["setup", "hold"],
            init_val: int,
            lo: float,
            hi: float,
        ) -> float:
            dir_tag = "rise" if init_val == 0 else "fall"
            cnt = [0]

            def _batch(vals: Sequence[float]) -> list[bool]:
                futs = []
                for v in vals:
                    cnt[0] += 1
                    tag = f"{cls_name.lower()}_{kind}_{dir_tag}_{cnt[0]}"
                    futs.append(pool.submit(fn, kind, init_val, v, tag))
                return [f.result() for f in futs]

            return _search_limit(_batch, lo, hi, points=4, resolution=resolution)

        def _search_addr_din(
            kind: Literal["setup", "hold"], init_val: int, lo: float, hi: float
        ) -> tuple[float, float]:
            """Coarse joint sweep for ADDR+DIN, followed by targeted refinement if needed."""
            dir_tag = "rise" if init_val == 0 else "fall"
            cnt = [0]
            # Round 1: 4 parallel points span (lo, hi) -> shrinks 75ps to 15ps!
            step = (hi - lo) / 5.0
            c1 = [lo + step * (i + 1) for i in range(4)]
            futs = []
            for v in c1:
                cnt[0] += 1
                futs.append(
                    pool.submit(_eval_addr_din, kind, init_val, v, f"ad_{kind}_{dir_tag}_{cnt[0]}")
                )
            res1 = [f.result() for f in futs]

            def _bracket(idx: int) -> tuple[float, float]:
                b_lo, b_hi = lo, hi
                failed = [v for v, pair in zip(c1, res1, strict=True) if not pair[idx]]
                if failed:
                    b_lo = max(failed)
                passed = [v for v, pair in zip(c1, res1, strict=True) if pair[idx] and v > b_lo]
                if passed:
                    b_hi = min(passed)
                return b_lo, b_hi

            a_lo, a_hi = _bracket(0)
            d_lo, d_hi = _bracket(1)

            # Round 2: refine union bracket if overlapping (saves 50% runs), else independently!
            if max(a_lo, d_lo) < min(a_hi, d_hi) and (max(a_hi, d_hi) - min(a_lo, d_lo)) <= 35.0:
                u_lo, u_hi = min(a_lo, d_lo), max(a_hi, d_hi)
                s2 = (u_hi - u_lo) / 5.0
                c2 = [u_lo + s2 * (i + 1) for i in range(4)]
                f2 = []
                for v in c2:
                    cnt[0] += 1
                    f2.append(
                        pool.submit(_eval_addr_din, kind, init_val, v, f"ad_{kind}_{dir_tag}_{cnt[0]}")
                    )
                res2 = [f.result() for f in f2]
                for idx, (blo, bhi) in enumerate(((a_lo, a_hi), (d_lo, d_hi))):
                    failed = [v for v, pair in zip(c2, res2, strict=True) if not pair[idx]]
                    if failed:
                        blo = max(blo, max(failed))
                    passed = [v for v, pair in zip(c2, res2, strict=True) if pair[idx] and v > blo]
                    if passed:
                        bhi = min(bhi, min(passed))
                    if idx == 0:
                        a_hi = bhi
                    else:
                        d_hi = bhi
                return a_hi, d_hi

            def _refine(idx: int, blo: float, bhi: float) -> float:
                def _b(vals: Sequence[float]) -> list[bool]:
                    fs = []
                    for v in vals:
                        cnt[0] += 1
                        fs.append(
                            pool.submit(
                                _eval_addr_din, kind, init_val, v, f"ad{idx}_{kind}_{dir_tag}_{cnt[0]}"
                            )
                        )
                    return [f.result()[idx] for f in fs]

                return _search_limit(_b, blo, bhi, points=3, resolution=resolution)

            return _refine(0, a_lo, a_hi), _refine(1, d_lo, d_hi)

        # CEB and WEB
        for cls_name, fn, su_br, ho_br in (
            ("CEB", _eval_ceb, ceb_su_br, ceb_ho_br),
            ("WEB", _eval_web, acc_su_br, acc_ho_br),
        ):
            su_r = _search_scalar(fn, cls_name, "setup", 0, *su_br)
            su_f = _search_scalar(fn, cls_name, "setup", 1, *su_br)
            ho_r = _search_scalar(fn, cls_name, "hold", 0, *ho_br)
            ho_f = _search_scalar(fn, cls_name, "hold", 1, *ho_br)
            raw_setup[cls_name] = round(max(su_r, su_f), 2)
            raw_hold[cls_name] = round(max(ho_r, ho_f), 2)

        # ADDR + DIN jointly
        a_su_r, d_su_r = _search_addr_din("setup", 0, *acc_su_br)
        a_su_f, d_su_f = _search_addr_din("setup", 1, *acc_su_br)
        a_ho_r, d_ho_r = _search_addr_din("hold", 0, *acc_ho_br)
        a_ho_f, d_ho_f = _search_addr_din("hold", 1, *acc_ho_br)
        raw_setup["ADDR"] = round(max(a_su_r, a_su_f), 2)
        raw_hold["ADDR"] = round(max(a_ho_r, a_ho_f), 2)
        raw_setup["DIN"] = round(max(d_su_r, d_su_f), 2)
        raw_hold["DIN"] = round(max(d_ho_r, d_ho_f), 2)

    setup_ps = {k: round(max(0.0, v), 2) for k, v in raw_setup.items()}
    hold_ps = {k: round(max(0.0, v), 2) for k, v in raw_hold.items()}
    return setup_ps, hold_ps, raw_setup, raw_hold


# ── Min pulse width high / low and min period characterization ───────────────


def _characterize_clock_limits(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    clk_q_nom_ps: float,
    slew_ps: float = 25.0,
    load_ff: float = 2.0,
    jobs: int = 4,
    resolution: float = 8.0,
    timeout_s: float = 600.0,
) -> tuple[float, float, float]:
    """Binary-search ``min_pulse_width_high_ps``, ``min_pulse_width_low_ps``, and ``min_period_ps``.

    Every passing candidate verifies BOTH:
    - functional ``DOUT_far`` read (``0->1`` and ``1->0``), AND
    - functional write cell flip (``0->1`` and ``1->0``) with positive write margin
      (``t_wl_fall - t_cell_flip > 0``).
    """
    spec = red.spec
    vdd = corner.vdd
    half_v = 0.5 * vdd
    a = spec.address_bits
    addr_w = 0
    wl_far_node = (
        f"xm.{_node(wordline_net('U' if spec.bits >= 3 else 'L', 'L', 0))}"
    )
    cell_far = red.cell_instance(addr_w, red.bit_far)
    cell_init = {(addr_w, red.bit_near): 0, (addr_w, red.bit_far): 0}
    watch = [
        "clk",
        f"dout_{red.bit_far}",
        wl_far_node,
        f"{cell_far}.q",
        f"{cell_far}.qb",
    ]

    def _eval_clock_seq(
        t_high: float,
        t_low: float,
        tag: str,
        *,
        clk_slew_ps: float,
        pre_low_inputs: bool = False,
        n_cycles: int = 4,
    ) -> bool:
        ramp_ps = clk_slew_ps / 0.6
        period = t_high + t_low
        if t_high < ramp_ps * 0.6 or t_low < ramp_ps * 0.6:
            return False
        t0 = 120.0
        # 2 cycles (W1 -> R1) for MPW; 4 cycles (W1 -> R1 -> W0 -> R0) for min_period.
        all_ops = (
            (0, 0, 1),
            (0, 1, 1),
            (0, 0, 0),
            (0, 1, 0),
        )
        ops = all_ops[:n_cycles]
        pts: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0)],
            "ceb": [(0.0, 1)],
            "web": [(0.0, 1)],
            **{f"addr_{k}": [(0.0, 0)] for k in range(a)},
            f"din_{red.bit_near}": [(0.0, 0)],
            f"din_{red.bit_far}": [(0.0, 0)],
        }
        edges: list[float] = []
        for idx, (ceb, web, din_v) in enumerate(ops):
            rise = t0 + idx * period
            fall = rise + t_high
            edges.append(rise)
            pts["clk"] += [(rise, 1), (fall, 0)]
            if pre_low_inputs and idx > 0:
                # For mpw_low search: t_high is wide so prior access finished and PRECHN=0;
                # apply WEB/DIN 80 ps before rise so t_low tests pure CLK-low ARMED re-arming.
                t_in = rise - max(t_low + 40.0, 80.0)
            else:
                t_in = rise - min(0.5 * t_low, max(40.0, 0.35 * period))
            pts["ceb"].append((max(10.0, t_in), ceb))
            pts["web"].append((max(10.0, t_in), web))
            pts[f"din_{red.bit_near}"].append((max(10.0, t_in), din_v))
            pts[f"din_{red.bit_far}"].append((max(10.0, t_in), din_v))
        stop_ps = edges[-1] + max(period * 1.05, clk_q_nom_ps * 1.35 + 80.0)
        stim = {p: _pwl_ps(v, vdd, ramp_ps) for p, v in pts.items()}
        try:
            sim = _run_transient(
                red,
                corner,
                osdi,
                out / tag,
                stim_pwl=stim,
                stop_ps=stop_ps,
                watch=watch,
                load_ff=load_ff,
                cell_init=cell_init,
                ol_init={red.bit_near: 0, red.bit_far: 0},
                max_step_ps=2.0,
                tmax_ps=6.0,
                timeout_s=timeout_s,
            )
        except RuntimeError:
            return False

        for idx, (_, web, want) in enumerate(ops):
            edge = edges[idx]
            end = edges[idx + 1] - 10.0 if idx + 1 < len(ops) else stop_ps - 10.0
            if web == 0:
                q_end = sim.at(f"{cell_far}.q", end)
                qb_end = sim.at(f"{cell_far}.qb", end)
                if (q_end > qb_end) != bool(want):
                    return False
                if abs(q_end - qb_end) < 0.6 * vdd:
                    return False
                wl_hits = _crossings(sim.time_ps, sim.traces[wl_far_node], half_v)
                wl_hits = wl_hits[(wl_hits > edge) & (wl_hits < end)]
                diff = sim.traces[f"{cell_far}.q"] - sim.traces[f"{cell_far}.qb"]
                flips = _crossings(sim.time_ps, diff, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(wl_hits) < 2 or not len(flips):
                    return False
                if float(wl_hits[1] - flips[-1]) <= 5.0:
                    return False
            else:
                v_q = sim.at(f"dout_{red.bit_far}", end)
                if abs(v_q - want * vdd) > _LEVEL_TOL * vdd:
                    return False
        return True

    comfy_phase = max(380.0, clk_q_nom_ps * 1.4)
    mpw_slew = 5.0  # Crisp 5 ps 20-80% edge so short CLK pulses do not clip PWL ramps.

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        cnt = [0]

        def _batch_high(vals: Sequence[float]) -> list[bool]:
            futs = []
            for v in vals:
                cnt[0] += 1
                futs.append(
                    pool.submit(
                        _eval_clock_seq,
                        v,
                        comfy_phase,
                        f"mpwh_{cnt[0]}",
                        clk_slew_ps=mpw_slew,
                        n_cycles=2,
                    )
                )
            return [f.result() for f in futs]

        def _batch_low(vals: Sequence[float]) -> list[bool]:
            futs = []
            for v in vals:
                cnt[0] += 1
                futs.append(
                    pool.submit(
                        _eval_clock_seq,
                        comfy_phase,
                        v,
                        f"mpwl_{cnt[0]}",
                        clk_slew_ps=mpw_slew,
                        pre_low_inputs=True,
                        n_cycles=2,
                    )
                )
            return [f.result() for f in futs]

        def _batch_period(vals: Sequence[float]) -> list[bool]:
            futs = []
            for v in vals:
                cnt[0] += 1
                futs.append(
                    pool.submit(
                        _eval_clock_seq,
                        0.5 * v,
                        0.5 * v,
                        f"per_{cnt[0]}",
                        clk_slew_ps=slew_ps,
                        n_cycles=4,
                    )
                )
            return [f.result() for f in futs]

        mpw_hi = _search_limit(
            _batch_high,
            5.0,
            max(95.0, 0.22 * clk_q_nom_ps),
            points=4,
            resolution=5.0,
        )
        mpw_lo = _search_limit(
            _batch_low,
            5.0,
            max(85.0, 0.20 * clk_q_nom_ps),
            points=4,
            resolution=5.0,
        )
        per_lo = max(160.0, clk_q_nom_ps * 0.95)
        per_hi = max(550.0, clk_q_nom_ps * 1.95)
        while not _eval_clock_seq(
            0.5 * per_hi,
            0.5 * per_hi,
            f"per_chk_{int(per_hi)}",
            clk_slew_ps=slew_ps,
            n_cycles=4,
        ):
            per_hi *= 1.5
            if per_hi > 10000.0:
                raise RuntimeError(f"min_period failed even at {per_hi:.0f} ps")
        min_per = _search_limit(
            _batch_period,
            per_lo,
            per_hi,
            points=4,
            resolution=max(resolution, 10.0),
        )

    min_per = max(min_per, mpw_hi + mpw_lo + 10.0, clk_q_nom_ps + 10.0)
    return round(mpw_hi, 2), round(mpw_lo, 2), round(min_per, 2)


# ── 2D (slew x load) CLK -> DOUT characterization ────────────────────────────


def _characterize_clk_q_2d(
    red: ReducedMacroNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    slews_ps: Sequence[float],
    loads_ff: Sequence[float],
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> tuple[
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    tuple[tuple[float, ...], ...],
    float,
    float,
]:
    """Characterize 2D ``(slews x loads)`` ``CLK -> DOUT`` rise/fall delay & 20-80% slew on ``Xbit_far``.

    Also returns the measured nominal ``CLK -> PRECHN`` 50%-to-50% delay (ps)
    and, after it, ``CLK`` to the access latches' clock: the last of their
    rows' ``CKP`` (`_latch_clock_nodes`) rising through half the supply.
    """
    spec = red.spec
    vdd = corner.vdd
    a = spec.address_bits
    addr_0, addr_1 = 0, 1
    latch_clocks = _latch_clock_nodes(red)
    cell_init = {
        (addr_0, red.bit_near): 0,
        (addr_0, red.bit_far): 0,
        (addr_1, red.bit_near): 1,
        (addr_1, red.bit_far): 1,
    }
    corner_mult = 1.45 if corner.name == "slow" else (0.80 if corner.name == "fast" else 1.0)
    base_period_ps = max(750.0, (440.0 + 2.5 * spec.wordlines + 4.5 * spec.bits) * corner_mult)

    def _run_point(
        item: tuple[int, int, float, float],
    ) -> tuple[int, int, float, float, float, float, float]:
        si, li, slew, load = item
        ramp_ps = slew / 0.6
        period_ps = base_period_ps + load * 18.0 * corner_mult + slew * 1.8
        e0 = 120.0
        e1 = e0 + period_ps
        t_in0 = 20.0
        t_in1 = e1 - min(160.0, 0.30 * period_ps)

        pts: dict[str, list[tuple[float, int]]] = {
            "clk": [
                (0.0, 0),
                (e0, 1),
                (e0 + 0.5 * period_ps, 0),
                (e1, 1),
                (e1 + 0.5 * period_ps, 0),
            ],
            "ceb": [(0.0, 1), (t_in0, 0)],
            "web": [(0.0, 1)],
            **{f"addr_{k}": [(0.0, 0)] for k in range(a)},
            f"din_{red.bit_near}": [(0.0, 0)],
            f"din_{red.bit_far}": [(0.0, 0)],
        }
        pts["addr_0"] = [(0.0, 0), (t_in0, 1), (t_in1, 0)]
        stim_pwl = {p: _pwl_ps(v, vdd, ramp_ps) for p, v in pts.items()}
        stop_ps = e1 + 0.85 * period_ps
        sim = _run_transient(
            red,
            corner,
            osdi,
            out / f"s{si}_l{li}",
            stim_pwl=stim_pwl,
            stop_ps=stop_ps,
            watch=("clk", f"dout_{red.bit_far}", "xm.prechn", *latch_clocks),
            load_ff=load,
            cell_init=cell_init,
            ol_init={red.bit_near: 0, red.bit_far: 0},
            max_step_ps=2.0,
            tmax_ps=6.0,
            timeout_s=timeout_s,
        )

        t_clk0 = sim.crossing("clk", e0 - 5.0, e0 + ramp_ps + 5.0, rising=True, level=0.5)
        t_pre0 = sim.crossing("xm.prechn", e0, e1, rising=True, level=0.5)
        t_lat0 = [sim.crossing(node, e0, e1, rising=True, level=0.5) for node in latch_clocks]
        t_r50 = sim.crossing(f"dout_{red.bit_far}", e0, e1, rising=True, level=0.5)
        t_r20 = sim.crossing(f"dout_{red.bit_far}", e0, e1, rising=True, level=0.2)
        t_r80 = sim.crossing(f"dout_{red.bit_far}", e0, e1, rising=True, level=0.8)

        t_clk1 = sim.crossing("clk", e1 - 5.0, e1 + ramp_ps + 5.0, rising=True, level=0.5)
        t_f50 = sim.crossing(f"dout_{red.bit_far}", e1, stop_ps, rising=False, level=0.5)
        t_f80 = sim.crossing(f"dout_{red.bit_far}", e1, stop_ps, rising=False, level=0.8)
        t_f20 = sim.crossing(f"dout_{red.bit_far}", e1, stop_ps, rising=False, level=0.2)

        if None in (t_clk0, t_pre0, t_r50, t_r20, t_r80, t_clk1, t_f50, t_f80, t_f20, *t_lat0):
            raise RuntimeError(
                f"2D CLK->DOUT transition missing at slew={slew}ps load={load}fF ({corner.name})"
            )
        cq_r = round(float(t_r50 - t_clk0), 2)  # type: ignore[operator]
        cq_f = round(float(t_f50 - t_clk1), 2)  # type: ignore[operator]
        sl_r = round(abs(float(t_r80 - t_r20)), 2)  # type: ignore[operator]
        sl_f = round(abs(float(t_f20 - t_f80)), 2)  # type: ignore[operator]
        t_pre = float(t_pre0 - t_clk0)  # type: ignore[operator]
        t_lat = float(max(t_lat0) - t_clk0)  # type: ignore[operator, type-var]
        return si, li, cq_r, cq_f, sl_r, sl_f, t_pre, t_lat

    ns, nl = len(slews_ps), len(loads_ff)
    grid_items = [
        (si, li, float(s), float(c))
        for si, s in enumerate(slews_ps)
        for li, c in enumerate(loads_ff)
    ]
    cq_r_g = [[0.0] * nl for _ in range(ns)]
    cq_f_g = [[0.0] * nl for _ in range(ns)]
    sl_r_g = [[0.0] * nl for _ in range(ns)]
    sl_f_g = [[0.0] * nl for _ in range(ns)]
    prechn_nom = 80.0
    latch_nom = 55.0
    nom_si = min(1, ns - 1)
    nom_li = min(1, nl - 1)

    with ThreadPoolExecutor(max_workers=min(jobs, len(grid_items))) as pool:
        for si, li, cq_r, cq_f, sl_r, sl_f, t_pre, t_lat in pool.map(_run_point, grid_items):
            cq_r_g[si][li] = cq_r
            cq_f_g[si][li] = cq_f
            sl_r_g[si][li] = sl_r
            sl_f_g[si][li] = sl_f
            if si == nom_si and li == nom_li:
                prechn_nom = t_pre
                latch_nom = t_lat

    return (
        tuple(tuple(r) for r in cq_r_g),
        tuple(tuple(r) for r in cq_f_g),
        tuple(tuple(r) for r in sl_r_g),
        tuple(tuple(r) for r in sl_f_g),
        prechn_nom,
        latch_nom,
    )


# ── Top-level single-corner & multi-corner characterization ────────────────────


def characterize_corner(
    spec: MacroSpec,
    corner: str = "tt",
    *,
    osdi: Path | None = None,
    out: Path | None = None,
    active_slots: Sequence[int] | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench", "none"] | None = None,
    slews_ps: Sequence[float] = INDEX_SLEWS_PS,
    loads_ff: Sequence[float] = INDEX_LOADS_FF,
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> SramCornerTiming:
    """Characterize one PVT corner of ``spec`` in BSIM-CMG 107 SPICE.

    Returns an :class:`~chipforge_asap7.sram_liberty.SramCornerTiming` with
    ``source="spice"`` and full provenance metadata.
    """
    short, c_obj = _rom_corner(corner)
    red = reduced_macro_netlist(
        spec, active_slots=active_slots, wire_rc=wire_rc, wire_model=wire_model
    )
    osdi_path = Path(osdi).resolve() if osdi is not None else resolve_osdi(out)

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"sram6t_{spec.name}_{short}_") if out is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out) / short
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. 2D (slew x load) CLK -> DOUT rise/fall delay & 20-80% transition.
        clk_q_rise, clk_q_fall, slew_rise, slew_fall, t_prechn_ps, t_latch_ps = _characterize_clk_q_2d(
            red,
            c_obj,
            osdi_path,
            work_dir / "clk_q_2d",
            slews_ps=slews_ps,
            loads_ff=loads_ff,
            jobs=jobs,
            timeout_s=timeout_s,
        )
        nom_si = min(1, len(slews_ps) - 1)
        nom_li = min(1, len(loads_ff) - 1)
        clk_q_nom = max(clk_q_rise[nom_si][nom_li], clk_q_fall[nom_si][nom_li])

        # 2. Input pin capacitances, DC leakage, and mode energy in parallel.
        nom_slew = float(slews_ps[nom_si])
        nom_load = float(loads_ff[nom_li])
        energy_period_ps = max(900.0, clk_q_nom * 2.2 + 200.0)

        with ThreadPoolExecutor(max_workers=min(max(1, jobs), 3)) as sub_pool:
            f_caps = sub_pool.submit(
                measure_input_caps,
                red,
                c_obj,
                osdi_path,
                work_dir / "input_caps",
                timeout_s=timeout_s,
            )
            f_leak = sub_pool.submit(
                measure_leakage,
                spec,
                c_obj,
                osdi_path,
                work_dir / "leakage",
                jobs=max(1, jobs // 2),
                timeout_s=timeout_s,
            )
            f_eng = sub_pool.submit(
                measure_energy,
                red,
                c_obj,
                osdi_path,
                work_dir / "energy",
                period_ps=energy_period_ps,
                load_ff=nom_load,
                slew_ps=nom_slew,
                jobs=min(max(1, jobs), 3),
                timeout_s=timeout_s,
            )
            input_caps_ff = f_caps.result()
            leakage = f_leak.result()
            mode_energy_pj, dout_toggle_fj, energy_breakdown = f_eng.result()

        # 3. Bracketed setup & hold per input class.
        setup_ps, hold_ps, raw_setup_ps, raw_hold_ps = _characterize_setup_hold(
            red,
            c_obj,
            osdi_path,
            work_dir / "setup_hold",
            t_prechn_ps=t_prechn_ps,
            t_latch_ps=t_latch_ps,
            slew_ps=nom_slew,
            jobs=jobs,
            timeout_s=timeout_s,
        )

        # 4. Binary-searched MPW high, MPW low, and min_period.
        mpw_hi, mpw_lo, min_per = _characterize_clock_limits(
            red,
            c_obj,
            osdi_path,
            work_dir / "clock_limits",
            clk_q_nom_ps=clk_q_nom,
            slew_ps=nom_slew,
            load_ff=nom_load,
            jobs=jobs,
            timeout_s=timeout_s,
        )

        # ``LCK = NAND(CLKB, PN)``: CLK has to stay high until ``PN`` is low, or
        # the access latches open again inside the access.  The search holds
        # its inputs through the pulse and does not see that.
        mpw_hi = max(mpw_hi, round(t_prechn_ps + LATCH_REOPEN_GUARD_PS, 2))

        max_slew = max(slew_rise[-1][-1], slew_fall[-1][-1])
        max_cap_ff = round(max(64.0, 2.0 * float(loads_ff[-1])), 3)
        max_tran_ps = round(max(250.0, 1.35 * max_slew), 2)

        card_path = c_obj.model_card()
        provenance: dict[str, Any] = {
            "simulator": "ngspice-bsimcmg107",
            "osdi_path": str(osdi_path),
            "osdi_sha256": _file_sha256(osdi_path),
            "model_card": card_path.name,
            "model_card_sha256": _file_sha256(card_path),
            "spec": {
                "name": spec.name,
                "wordlines": spec.wordlines,
                "bits": spec.bits,
                "words": spec.words,
                "address_bits": spec.address_bits,
                "done_delay": spec.done_delay,
                "control_fingers": spec.control_fingers,
                "sae_m5_tracks": spec.sae_m5_tracks,
                "replica_cells": spec.replica_cells,
            },
            "reduction_stats": dict(red.reduction_stats),
            "clk_to_prechn_ps": round(t_prechn_ps, 2),
            "clk_to_latch_clock_ps": round(t_latch_ps, 2),
            "raw_setup_ps": raw_setup_ps,
            "raw_hold_ps": raw_hold_ps,
            "leakage_breakdown_nw": {
                "total_nw": leakage.total_nw,
                "periph_nw": leakage.periph_nw,
                "per_spine_nw": leakage.per_spine_nw,
                "per_bitcell_nw": leakage.per_bitcell_nw,
                "replica_nw": leakage.replica_nw,
                "end_rows_nw": leakage.end_rows_nw,
            },
            "energy_breakdown_pj": energy_breakdown,
        }

        return SramCornerTiming(
            corner=short,
            clk_q_rise=clk_q_rise,
            clk_q_fall=clk_q_fall,
            slew_rise=slew_rise,
            slew_fall=slew_fall,
            min_period_ps=min_per,
            min_pulse_width_high_ps=mpw_hi,
            min_pulse_width_low_ps=mpw_lo,
            setup_ps=setup_ps,
            hold_ps=hold_ps,
            input_caps_ff=input_caps_ff,
            max_capacitance_ff=max_cap_ff,
            max_transition_ps=max_tran_ps,
            leakage_nw=leakage.total_nw,
            mode_energy_pj=mode_energy_pj,
            dout_toggle_fj=dout_toggle_fj,
            source="spice",
            provenance=provenance,
            slews_ps=tuple(float(s) for s in slews_ps),
            loads_ff=tuple(float(c) for c in loads_ff),
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def characterize_macro(
    spec: MacroSpec,
    *,
    corners: Sequence[str] = ("tt", "ff", "ss"),
    osdi: Path | None = None,
    out: Path | None = None,
    active_slots: Sequence[int] | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench", "none"] | None = None,
    slews_ps: Sequence[float] = INDEX_SLEWS_PS,
    loads_ff: Sequence[float] = INDEX_LOADS_FF,
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> dict[str, SramCornerTiming]:
    """Characterize ``spec`` across ``corners`` in BSIM-CMG 107 SPICE.

    Parallelizes across corners and inner SPICE sweeps using ``jobs`` threads.
    """
    canon_corners = tuple(dict.fromkeys(normalize_corner(c) for c in corners))
    if not canon_corners:
        raise ValueError("corners must contain at least one corner")
    osdi_path = Path(osdi).resolve() if osdi is not None else resolve_osdi(out)

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"sram6t_{spec.name}_") if out is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if len(canon_corners) > 1 and jobs >= len(canon_corners):
            per_corner_jobs = max(1, jobs // len(canon_corners))

            def _run_c(c_key: str) -> tuple[str, SramCornerTiming]:
                return (
                    c_key,
                    characterize_corner(
                        spec,
                        c_key,
                        osdi=osdi_path,
                        out=work_dir,
                        active_slots=active_slots,
                        wire_rc=wire_rc,
                        wire_model=wire_model,
                        slews_ps=slews_ps,
                        loads_ff=loads_ff,
                        jobs=per_corner_jobs,
                        timeout_s=timeout_s,
                    ),
                )

            with ThreadPoolExecutor(max_workers=len(canon_corners)) as pool:
                results = dict(pool.map(_run_c, canon_corners))
        else:
            results = {
                c_key: characterize_corner(
                    spec,
                    c_key,
                    osdi=osdi_path,
                    out=work_dir,
                    active_slots=active_slots,
                    wire_rc=wire_rc,
                    wire_model=wire_model,
                    slews_ps=slews_ps,
                    loads_ff=loads_ff,
                    jobs=max(1, jobs),
                    timeout_s=timeout_s,
                )
                for c_key in canon_corners
            }
        return {c_key: results[c_key] for c_key in canon_corners}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ── CLI (ready for `asap7 sram 6t-characterize`) ─────────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``asap7 sram 6t-characterize``."""
    parser = argparse.ArgumentParser(
        description="Scalable reduced-netlist BSIM-CMG 107 SPICE Liberty characterizer for split-6T 1RW SRAM."
    )
    parser.add_argument(
        "--wordlines",
        type=int,
        default=8,
        help="word slots per side (4..512 power of two; 8*wordlines words total)",
    )
    parser.add_argument("--bits", type=int, default=8, help="data word width")
    parser.add_argument(
        "--corners",
        nargs="+",
        default=list(SRAM_CORNERS),
        help="PVT corners to characterize (tt/ff/ss or typical/fast/slow)",
    )
    parser.add_argument("--jobs", type=int, default=4, help="parallel ngspice worker threads")
    parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        type=Path,
        default=Path("build/sram6t/characterize"),
        help="output directory for JSON timing report and scratch decks",
    )
    parser.add_argument(
        "--wire-model",
        choices=("rc", "bench", "none"),
        default="rc",
        help="interconnect parasitic model (default: rc)",
    )
    parser.add_argument(
        "--done-delay",
        type=int,
        default=None,
        help="optional override for MacroSpec.done_delay (odd >= 3)",
    )
    parser.add_argument(
        "--control-fingers",
        type=int,
        default=None,
        help="optional override for MacroSpec.control_fingers",
    )
    parser.add_argument(
        "--write-lib",
        action="store_true",
        help="also render <name>_<corner>.lib Liberty files in --out",
    )
    args = parser.parse_args(argv)

    spec_kwargs: dict[str, Any] = {}
    if args.done_delay is not None:
        spec_kwargs["done_delay"] = args.done_delay
    if args.control_fingers is not None:
        spec_kwargs["control_fingers"] = args.control_fingers
    spec = MacroSpec(args.wordlines, args.bits, **spec_kwargs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    osdi = resolve_osdi(out_dir)

    timings = characterize_macro(
        spec,
        corners=args.corners,
        osdi=osdi,
        out=out_dir / "work",
        wire_model=args.wire_model,
        jobs=args.jobs,
    )
    sample_prov = next(iter(timings.values())).provenance
    report_path = save_sram_timing_report(
        out_dir / f"{spec.name}_timing.json",
        cell_name=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        corners=timings,
        provenance={
            "osdi_sha256": sample_prov.get("osdi_sha256"),
            "spec": sample_prov.get("spec"),
            "reduction_stats": sample_prov.get("reduction_stats"),
        },
    )
    print(f"report   {report_path}")

    area_um2 = estimate_area_um2(spec)
    for c_key, ct in timings.items():
        print(
            f"  {c_key:<2}  clk_q={ct.nominal_clk_q_ps:6.1f} ps  "
            f"min_per={ct.min_period_ps:6.1f} ps  "
            f"mpw={ct.min_pulse_width_high_ps:.1f}/{ct.min_pulse_width_low_ps:.1f} ps  "
            f"E(i/r/w)={ct.mode_energy_pj['idle']:.4f}/{ct.mode_energy_pj['read']:.4f}/"
            f"{ct.mode_energy_pj['write']:.4f} pJ  "
            f"leak={ct.leakage_nw:.2f} nW"
        )
        if args.write_lib:
            lib_path = out_dir / f"{spec.name}_{c_key}.lib"
            lib_path.write_text(macro_liberty(spec, c_key, area_um2, timing=ct))
            print(f"  lib    {lib_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
