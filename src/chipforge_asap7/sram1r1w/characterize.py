"""Scalable reduced-netlist BSIM-CMG 107 SPICE Liberty characterizer for 8T 1R1W SRAM.

Constructs the exact ``io1r1w_write_block`` and ``io1r1w_read_block`` netlists
100% ``gdstk``-free (verified transistor-for-transistor identical to
:func:`chipforge_asap7.sram1r1w.column.column_netlist`), then reduces an
arbitrary :class:`~chipforge_asap7.sram1r1w.periphery.MacroSpec` to:

- the full dual-port periphery (enable latches, write & read self-timed
  controllers, address latches, literal inverters, write & read select and rank
  rows, active wordline slice drivers, and ``DIN`` row clock inverters);
- ``Xreplica`` (with active ``REPLICA_ROW`` cells on ``RBLR`` + exact passive
  loads for omitted wordline slots);
- 2 instrumented data columns (``Xbit0`` near the centre band and ``Xbit_far``
  at ``ceil(bits / 2) - 1``, the far end of the upper stack; or bit 1 on the
  lower half when ``bits == 2``), keeping ``active_slots`` real 8T bitcells per
  mux row (covering addressed slots ``0``, ``1``, and ``wordlines - 1``) plus
  exact merged BSIM-CMG passive loads for omitted ``(bits - 2)`` columns,
  omitted wordline slices, omitted ``DIN`` latches, and omitted bitcell slots;
- dual-ammeter supply rails (``V_vdd_periph vdd_p 0 {vdd}`` for periphery +
  ``Xreplica`` and ``V_vdd_col vdd_c 0 {vdd}`` for the 2 instrumented columns +
  their 2 ``DIN`` latches) so one transient scales cleanly across ``bits``:
  ``E_mode(bits) = E_periph + (bits / 2) * E_2cols - E_ext_load``.

Supports both realistic distributed ASAP7 interconnect RC (``wire_rc=True`` /
``wire_model="rc"``) and the lumped bitline/wordline capacitance model of
:mod:`chipforge_asap7.sram1r1w.macro_bench` (``wire_rc=False`` /
``wire_model="bench"``) for apples-to-apples reduced-vs-full validation.

Measures across ``tt`` (0.70 V, 25 C), ``ff`` (0.77 V, -40 C), and ``ss``
(0.63 V, 125 C) via BSIM-CMG 107 OSDI + ngspice:

- 2D ``(3 slews x 4 loads)`` ``CLK -> DOUT`` rise & fall delay (50%->50%) and
  20%..80% output transition on ``Xbit_far`` during simultaneous R+W;
- charge-integral input pin capacitances (``CLK``, ``WEB``, ``REB``, ``WADDR``,
  ``RADDR``, ``DIN``);
- bracketed setup & hold sweeps per input class (``WEB``, ``REB``, ``WADDR``,
  ``RADDR``, ``DIN``) across rise & fall directions;
- binary-searched ``min_pulse_width_high``, ``min_pulse_width_low``, and
  ``min_period`` verifying simultaneous R+W functional pass and positive write
  flip margin;
- 4-mode dynamic energy (``idle``, ``read``, ``write``, ``rw``), internal
  ``dout_toggle_fj``, and exact DC ``.op`` leakage decomposition
  (``P_leak_total = P_leak_periph + bits * P_leak_io + words * bits * P_leak_8t_bitcell``).

Emits :class:`~chipforge_asap7.sram_liberty.SramCornerTiming` records
(``source="spice"``) and ``chipforge_asap7.sram_timing.v1`` JSON reports
directly consumable by :func:`chipforge_asap7.sram1r1w.views.macro_liberty`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..devices.bitline_mux import BitlineMuxSpec
from ..devices.io_column import (
    IoColumnSpec,
    _block_devices,
    block_netlist,
    io_column_pins,
)
from ..devices.rom_netlist import Transistor
from ..devices.rom_timing import (
    CORNERS,
    STACK_CAP_FF_PER_UM,
    RomCorner,
)
from ..devices.rom_timing import (
    default_osdi as _rom_default_osdi,
)
from ..devices.rom_wire import OHM_PER_UM
from ..devices.spice import _osdi_command_path, translate_asap7_model
from ..sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    SramCornerTiming,
    normalize_corner,
    save_sram_timing_report,
)
from ..verification.stack import wire_ohm_per_um
from .array import (
    MUX_ROWS,
    REPLICA_CELL,
    REPLICA_CELL_NETLIST,
    TAP_SLOTS,
    WORDLINE_M3_NM,
    default_tap_pitch,
)
from .column import BITCELL_NETLIST, ColumnSpec, _pin_name, column_pins
from .column_bench import SLOT_UM, bitline_ff
from .macro_bench import REPLICA_ROUTE_UM, Cycle, idle_state, initial_bit
from .periphery import (
    COLUMN_UM,
    REPLICA_ROW,
    MacroSpec,
    macro_devices,
    macro_pins,
    replica_nets,
)
from .views import (
    analytical_min_period_ps,
    clk_bar_um,
    control_end_height_um,
    latch_clock_bus_um,
    macro_liberty,
)

__all__ = [
    "BITCELL_8T_BITLINE_ENTRIES",
    "BITCELL_8T_FIN_GRID_OFFSET",
    "CAP_FF_PER_UM",
    "Cycle",
    "LeakageBreakdown",
    "ModeEnergyBreakdown",
    "ReducedNetlist",
    "characterize_corner",
    "characterize_macro",
    "column_cdl",
    "default_active_slots",
    "default_io_specs",
    "estimated_area_um2",
    "full_macro_cdl",
    "main",
    "measure_2d_delay_slew",
    "measure_input_caps",
    "measure_leakage",
    "measure_mode_energies",
    "measure_mpw_min_period",
    "measure_setup_hold",
    "reduced_macro_netlist",
    "resolve_corner",
    "resolve_osdi",
    "run_full_reference_cycles",
    "run_reduced_cycles",
]

#: Fixed bitline entry heights (nm from row bottom) of OpenFinRAM's ``sram_cell_8t``.
BITCELL_8T_BITLINE_ENTRIES: dict[str, tuple[float, float]] = {
    "A": (348.5, 245.5),
    "B": (510.0, 126.0),
}
#: Fixed fin-grid offset (nm) aligning chipforge IO rows onto ``sram_cell_8t``.
BITCELL_8T_FIN_GRID_OFFSET: float = 13.5

#: FasterCap-calibrated ASAP7 interconnect capacitances (fF/um).
CAP_FF_PER_UM: dict[str, float] = {
    "M2": 0.2000,  # dense M2 write bitline pitch (matches views.py / macro_bench)
    "M3": STACK_CAP_FF_PER_UM["M3_dense"],  # 0.1180 fF/um write wordline
    "M4": STACK_CAP_FF_PER_UM["M4"],  # 0.1592 fF/um read bitline & M4 pin bars
    "M5": STACK_CAP_FF_PER_UM["M5"],  # 0.1350 fF/um read wordline & stack risers
}
_R_V1 = 19.53
_R_V3 = 19.53
_R_V4 = 17.00
_LADDER_SEGS = 4
_STOP_TOLERANCE_PS = 0.5

_OPERATING_POINT_FAILED = re.compile(
    r"operating point could not be simulated|Timestep too small|"
    r"tran simulation\(s\) aborted|run simulation\(s\) aborted",
    re.IGNORECASE,
)
_CORNER_TO_ROM = {"tt": "typical", "ff": "fast", "ss": "slow"}
_MOS_LINE_RE = re.compile(r"^M(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$")
_SLICE_DEV_RE = re.compile(r"^M([WR])W([SD])([UL])(\d+)_")
_DIN_LATCH_RE = re.compile(r"^M(D[LU])A(\d+)_([PN][A-Z]+)(\d*)$")

# ── Corner, OSDI, and ngspice Helpers ─────────────────────────────────────────


def resolve_corner(corner: str) -> tuple[str, RomCorner]:
    """Resolve ``tt``/``ff``/``ss`` (or aliases) to ``(short_key, RomCorner)``."""
    short = normalize_corner(corner)
    return short, CORNERS[_CORNER_TO_ROM[short]]


def _git_common_root() -> Path | None:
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
    """Locate a prebuilt ``BSIMCMG107.osdi`` (worktree-aware) or compile it."""
    env = os.environ.get("BSIMCMG107_OSDI")
    if env and Path(env).is_file():
        return Path(env).resolve()
    candidates: list[Path] = []
    if build is not None:
        candidates.append(Path(build) / "BSIMCMG107.osdi")
        candidates.append(Path(build) / "model" / "BSIMCMG107.osdi")
    repo_root = Path(__file__).resolve().parents[3]
    for base in (repo_root, _git_common_root()):
        if base is None:
            continue
        candidates.extend(
            (
                base / "build" / "brom_timing" / "model" / "BSIMCMG107.osdi",
                base / "build" / "sram1r1w" / "macro" / "BSIMCMG107.osdi",
                base / "build" / "rom_timing" / "1024x148ft" / "BSIMCMG107.osdi",
            )
        )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    target = Path(build) if build is not None else repo_root / "build" / "sram1r1w" / "osdi"
    return _rom_default_osdi(target)


@cache
def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def _supports_klu(simulator: str) -> bool:
    res = subprocess.run([simulator, "--version"], check=False, capture_output=True, text=True)
    return "Compiled with KLU" in (res.stdout + res.stderr)


def _find_ngspice() -> str:
    sim = shutil.which("ngspice")
    if sim is None:
        raise FileNotFoundError("ngspice was not found in PATH")
    return sim


def _node(name: str) -> str:
    return re.sub(r"[\[<](\d+)[\]>]", r"_\1", name).lower()


def _cdl_to_osdi(cdl: str) -> tuple[str, set[str]]:
    """Translate CDL ``M...`` devices to BSIM-CMG 107 OSDI ``N...`` instances."""
    models: set[str] = set()
    lines: list[str] = []
    for line in cdl.splitlines():
        if line.strip().upper() == ".END":
            continue
        match = _MOS_LINE_RE.match(line)
        if match is None:
            lines.append(" ".join(_node(t) if t[0] not in ".*" else t for t in line.split()))
            continue
        name, d, g, s, b, model, params = match.groups()
        values = {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*(\S+)", params)}
        length = "20n" if values["l"] in ("2e-08", "20n") else values["l"]
        models.add(model)
        nodes = " ".join(_node(n) for n in (d, g, s, b))
        lines.append(f"N{_node(name)} {nodes} {model} L={length} NFIN={values['nfin']} NF=1")
    return "\n".join(lines) + "\n", models


def _subckts(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    current: list[str] = []
    name: str | None = None
    for line in text.splitlines():
        if line.upper().startswith(".SUBCKT"):
            name, current = line.split()[1], [line]
        elif name is not None:
            current.append(line)
            if line.upper().startswith(".ENDS"):
                out[name] = "\n".join(current) + "\n"
                name = None
    return out


# ── gdstk-Free Exact IO / Column / Macro CDL ──────────────────────────────────


def default_io_specs() -> dict[str, IoColumnSpec]:
    """Exact 8T 1R1W ``write`` and ``read`` :class:`IoColumnSpec` without ``gdstk``.

    Matches :func:`chipforge_asap7.sram1r1w.column.io_specs` identically for
    OpenFinRAM's ``sram_cell_8t``.
    """
    specs: dict[str, IoColumnSpec] = {}
    for role, port, layer in (("write", "A", "M2"), ("read", "B", "M4")):
        mux = BitlineMuxSpec(
            rows=2,
            selects=MUX_ROWS,
            bitline_entry=BITCELL_8T_BITLINE_ENTRIES[port],
            bitline_layer=layer,
            grid_offset=BITCELL_8T_FIN_GRID_OFFSET,
        )
        specs[role] = IoColumnSpec(mux=mux, one_sense_phase=True, role=role)
    return specs


def column_cdl(spec: ColumnSpec | None = None) -> str:
    """Exact column CDL without ``gdstk`` (byte-identical to ``column.column_netlist``)."""
    spec = spec or ColumnSpec()
    specs = default_io_specs()
    lines = [BITCELL_NETLIST] + ([REPLICA_CELL_NETLIST] if spec.replica_row is not None else [])
    blocks: dict[str, tuple[str, tuple[str, ...]]] = {}
    for role, io_spec in specs.items():
        name = f"io1r1w_{role}_block"
        blocks[role] = (name, io_column_pins(io_spec))
        lines.append(block_netlist(io_spec, name=name).replace(".END\n", ""))
    lines.append(f".SUBCKT {spec.name} {' '.join(column_pins(spec))}")
    for k in range(MUX_ROWS):
        for i in range(spec.wordlines):
            lines.append(
                f"Xcell_{k}_{i} WWL[{i}] RWL[{i}] WBL[{k}] WBLN[{k}] RBL[{k}] RBLN[{k}] "
                f"VDD VSS {REPLICA_CELL if k == spec.replica_row else 'sram_cell_8t'}"
            )
    for role, (name, pins) in blocks.items():
        lines.append(f"X{role} {' '.join(_pin_name(role, p) for p in pins)} {name}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)


def full_macro_cdl(spec: MacroSpec) -> str:
    """Exact unreduced macro CDL without ``gdstk`` (byte-identical to ``periphery.macro_cdl``)."""
    column, replica = spec.column, spec.replica_column
    blocks: dict[str, str] = {}
    for c in (column, replica):
        for name, text in _subckts(column_cdl(c)).items():
            blocks.setdefault(name, text)
    lines = [*blocks.values()]
    devices = macro_devices(spec)
    lines.append(f".SUBCKT {spec.name} {' '.join(macro_pins(spec))}")
    lines += [d.cdl() for d in devices]
    shared = {"oe": "VDD", "oeb": "VSS"}
    for i in range(spec.bits):
        half = spec.half_of(i)
        nets = {**shared, "D": f"DL<{i}>", "Q": f"DOUT<{i}>"}
        for w in range(spec.wordlines):
            nets[f"WWL[{w}]"] = f"WWL{half}[{w}]"
            nets[f"RWL[{w}]"] = f"RWL{half}[{w}]"
        lines.append(
            f"Xbit{i} {' '.join(nets.get(p, p) for p in column_pins(column))} {column.name}"
        )
    nets = replica_nets(spec)
    lines.append(f"Xreplica {' '.join(nets.get(p, p) for p in column_pins(replica))} {replica.name}")
    lines += [f".ENDS {spec.name}", ".END", ""]
    return "\n".join(lines)


def estimated_area_um2(spec: MacroSpec) -> float:
    """``gdstk``-free physical footprint area estimate (um^2) for ``spec``."""
    width_um = spec.column_width_nm / 1000.0
    # Upper stack (h + 1 columns incl. replica) + lower stack (l columns) + centre band.
    stack_h_um = (spec.bits + 1) * COLUMN_UM
    # Centre band: 2 strip pairs + 2 rank rows + control end rows (~8.5..13.5 um).
    n_latch_rows = 1 + sum(len(chunks) for chunks in spec.access_latches.values())
    band_h_um = 6.2 + 0.72 * n_latch_rows + 0.14 * len(spec.slice.inverter.rows)
    return round(width_um * (stack_h_um + band_h_um + 0.096), 4)


# ── Topology-Preserving Reduced Macro Netlist ─────────────────────────────────


def default_active_slots(spec: MacroSpec) -> tuple[int, ...]:
    """Default active wordline slots covering near/next/far array positions."""
    return tuple(sorted({0, 1, spec.wordlines - 1}))


@dataclass(frozen=True)
class ReducedNetlist:
    """Reduced 8T 1R1W BSIM-CMG 107 SPICE netlist with dual power rails."""

    spec: MacroSpec
    active_slots: tuple[int, ...]
    bit0: int
    bit_far: int
    far_half: str
    wire_model: Literal["rc", "bench"]
    spice_text: str
    models: frozenset[str]
    full_devices: int
    reduced_devices: int
    active_devices: int
    passive_load_devices: int
    rc_elements: int
    pins: tuple[str, ...]

    @property
    def reduction_pct(self) -> float:
        return 100.0 * (1.0 - self.reduced_devices / max(1, self.full_devices))


def _io_control_gate_loads() -> dict[str, list[tuple[str, int, str, int]]]:
    """Gate loads per column pin from ``io1r1w_write_block`` and ``io1r1w_read_block``.

    Returns ``{col_pin_lower: [(model, length_nm, bias_kind, fins), ...]}`` where
    ``bias_kind`` is ``"lo"`` (D=S=VSS), ``"hi"`` (D=S=VDD), or ``"split"``
    (50/50 pass-gate bias).
    """
    io_specs = default_io_specs()
    accum: Counter[tuple[str, str, int, str]] = Counter()
    for role, io_spec in io_specs.items():
        n_band, p_band = io_spec.mux.bands
        for _name, drain, gate, source, flavor, fins, _tag in _block_devices(io_spec):
            # Only external control pins (not internal nodes, D, Q, OE, OEB, BL, supplies).
            if gate in ("VDD", "VSS", "D", "Q", "OE", "OEB", "SA", "SAN", "QA", "QAN") or gate.startswith(
                ("BL", "sa_", "wd_", "ol_")
            ):
                continue
            col_pin = _node(_pin_name(role, gate))
            band = n_band if flavor == "n" else p_band
            model = band.spec.model
            length = band.spec.gate_length
            if drain in ("VDD", "VSS") or source in ("VDD", "VSS"):
                bias = "hi" if flavor == "p" else "lo"
            else:
                bias = "split"
            accum[(col_pin, model, length, bias)] += fins
    out: dict[str, list[tuple[str, int, str, int]]] = {}
    for (col_pin, model, length, bias), fins in sorted(accum.items()):
        out.setdefault(col_pin, []).append((model, length, bias, fins))
    return out


def _emit_passive_gate(
    lines: list[str],
    counter: list[int],
    net: str,
    model: str,
    length: int,
    fins: int,
    bias: str,
    vdd_net: str,
) -> None:
    if fins <= 0:
        return
    bulk = "0" if model.startswith("n") else vdd_net

    def _add(term: str, f_cnt: int) -> None:
        if f_cnt <= 0:
            return
        idx = counter[0]
        counter[0] += 1
        lines.append(
            f"Nload{idx} {term} {net} {term} {bulk} {model} L={length}n NFIN={f_cnt} NF=1"
        )

    if bias == "lo":
        _add("0", fins)
    elif bias == "hi":
        _add(vdd_net, fins)
    else:
        lo = fins // 2
        hi = fins - lo
        _add("0", lo)
        _add(vdd_net, hi)


def _emit_passive_drain(
    lines: list[str],
    counter: list[int],
    net: str,
    model: str,
    length: int,
    fins: int,
    source_net: str,
    vdd_net: str,
) -> None:
    """Off-transistor drain cap + subthreshold leakage onto ``net``."""
    if fins <= 0:
        return
    bulk = "0" if model.startswith("n") else vdd_net
    gate = "0" if model.startswith("n") else vdd_net
    idx = counter[0]
    counter[0] += 1
    lines.append(
        f"Nload{idx} {net} {gate} {source_net} {bulk} {model} L={length}n NFIN={fins} NF=1"
    )


def _add_pi_segment(
    lines: list[str],
    rc_count: list[int],
    tag: str,
    a: str,
    b: str,
    ohms: float,
    ff: float,
) -> None:
    if ohms > 0.0:
        lines.append(f"R{tag} {a} {b} {ohms:.4f}")
        rc_count[0] += 1
    else:
        lines.append(f"R{tag} {a} {b} 1e-3")
        rc_count[0] += 1
    if ff > 0.0:
        lines.append(f"C{tag}_a {a} 0 {0.5 * ff:.5f}f")
        lines.append(f"C{tag}_b {b} 0 {0.5 * ff:.5f}f")
        rc_count[0] += 2


def _build_reduced_column_subckt(
    spec: MacroSpec,
    active_slots: tuple[int, ...],
    *,
    is_replica: bool,
    wire_model: Literal["rc", "bench"],
    subckt_name: str,
) -> tuple[str, list[str], int, int, int]:
    """Build a reduced 8T column subcircuit keeping ``active_slots`` real cells per row.

    Returns ``(osdi_subckt_text, pin_names, active_dev_count, passive_dev_count, rc_count)``.
    """
    col_spec = spec.replica_column if is_replica else spec.column
    io_specs = default_io_specs()
    pins = [
        *(f"wwl_{i}" for i in active_slots),
        *(f"rwl_{i}" for i in active_slots),
        *(f"wysel_{k}" for k in range(MUX_ROWS)),
        *(f"wyseln_{k}" for k in range(MUX_ROWS)),
        "wprechn",
        "wrena",
        "wrenan",
        "d",
        *(f"rysel_{k}" for k in range(MUX_ROWS)),
        *(f"ryseln_{k}" for k in range(MUX_ROWS)),
        "rprechn",
        "sae",
        "oe",
        "oeb",
        "q",
        *(("rbl_0",) if is_replica else ()),
        "vdd",
        "vss",
    ]
    lines = [f".SUBCKT {subckt_name} {' '.join(pins)}"]
    load_cnt = [0]
    rc_cnt = [0]

    n_omit = spec.wordlines - len(active_slots)
    slots_phys = spec.wordlines + TAP_SLOTS * (spec.wordlines // default_tap_pitch(spec.wordlines))
    array_w_um = slots_phys * SLOT_UM
    lumped_bl_ff = bitline_ff(col_spec)

    # Map each active slot to its bitline tap node along x (0=Write IO, 1=Read IO).
    def _slot_zone(slot_i: int) -> str:
        if slot_i < spec.wordlines // 3:
            return "near"
        if slot_i < (2 * spec.wordlines) // 3:
            return "mid"
        return "far"

    # Bitline networks per mux row k.
    w_io_pins: dict[str, str] = {}
    r_io_pins: dict[str, str] = {}
    if wire_model == "bench":
        for k in range(MUX_ROWS):
            w_io_pins[f"wbl_{k}"] = f"wbl_{k}"
            w_io_pins[f"wbln_{k}"] = f"wbln_{k}"
            r_io_pins[f"rbl_{k}"] = f"rbl_{k}"
            r_io_pins[f"rbln_{k}"] = f"rbln_{k}"
            for prefix in ("wbl", "wbln", "rbl", "rbln"):
                if is_replica and prefix == "rbl" and k == REPLICA_ROW:
                    continue  # CRBLR attached at macro level (matches macro_bench)
                lines.append(f"C{prefix}_{k} {prefix}_{k} 0 {lumped_bl_ff:.4f}f")
                rc_cnt[0] += 1
        # Passive omitted bitcell drain loads on each bitline.
        if n_omit > 0:
            for k in range(MUX_ROWS):
                if is_replica and k == REPLICA_ROW:
                    # Replica cells hold Q=0, QB=1.
                    _emit_passive_drain(lines, load_cnt, f"wbl_{k}", "nmos_sram", 20, 2 * n_omit, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbl_{k}", "nmos_sram", 20, 2 * n_omit, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"wbln_{k}", "nmos_sram", 20, 2 * n_omit, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbln_{k}", "nmos_sram", 20, 2 * n_omit, "vdd", "vdd")
                elif is_replica:
                    # Non-replica rows of Xreplica hold Q=1, QB=0.
                    _emit_passive_drain(lines, load_cnt, f"wbl_{k}", "nmos_sram", 20, 2 * n_omit, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbl_{k}", "nmos_sram", 20, 2 * n_omit, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"wbln_{k}", "nmos_sram", 20, 2 * n_omit, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbln_{k}", "nmos_sram", 20, 2 * n_omit, "0", "vdd")
                else:
                    n_zero = n_omit // 2
                    n_one = n_omit - n_zero
                    _emit_passive_drain(lines, load_cnt, f"wbl_{k}", "nmos_sram", 20, 2 * n_zero, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"wbl_{k}", "nmos_sram", 20, 2 * n_one, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbl_{k}", "nmos_sram", 20, 2 * n_zero, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbl_{k}", "nmos_sram", 20, 2 * n_one, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"wbln_{k}", "nmos_sram", 20, 2 * n_one, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"wbln_{k}", "nmos_sram", 20, 2 * n_zero, "vdd", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbln_{k}", "nmos_sram", 20, 2 * n_one, "0", "vdd")
                    _emit_passive_drain(lines, load_cnt, f"rbln_{k}", "nmos_sram", 20, 2 * n_zero, "vdd", "vdd")
    else:
        # Realistic distributed RC pi-ladders: M2 for WBL/WBLN (IO at left=near),
        # M4 for RBL/RBLN (IO at right=far).
        w_io_um = 0.216 + 0.55  # cap + write-mux entry stub
        r_io_um = 0.55  # read-mux entry stub
        r_w_io = OHM_PER_UM["M2"] * w_io_um + _R_V1
        c_w_io = (w_io_um + 0.75) * CAP_FF_PER_UM["M2"]
        r_w_half = 0.5 * OHM_PER_UM["M2"] * array_w_um
        c_w_half = 0.5 * array_w_um * CAP_FF_PER_UM["M2"]

        r_r_io = OHM_PER_UM["M4"] * r_io_um + _R_V3
        c_r_io = (r_io_um + 0.75) * CAP_FF_PER_UM["M4"]
        r_r_half = 0.5 * OHM_PER_UM["M4"] * array_w_um
        c_r_half = 0.5 * array_w_um * CAP_FF_PER_UM["M4"]

        for k in range(MUX_ROWS):
            for pfx in ("wbl", "wbln"):
                io_n, near_n, mid_n, far_n = f"{pfx}_{k}_io", f"{pfx}_{k}_near", f"{pfx}_{k}_mid", f"{pfx}_{k}_far"
                w_io_pins[f"{pfx}_{k}"] = io_n
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_0", io_n, near_n, r_w_io, c_w_io)
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_1", near_n, mid_n, r_w_half, c_w_half)
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_2", mid_n, far_n, r_w_half, c_w_half)
            for pfx in ("rbl", "rbln"):
                # Replica exposes rbl_0 at the right (IO) end of row 0.
                io_n = "rbl_0" if (is_replica and pfx == "rbl" and k == REPLICA_ROW) else f"{pfx}_{k}_io"
                far_n, mid_n, near_n = f"{pfx}_{k}_far", f"{pfx}_{k}_mid", f"{pfx}_{k}_near"
                r_io_pins[f"{pfx}_{k}"] = io_n
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_0", io_n, far_n, r_r_io, c_r_io)
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_1", far_n, mid_n, r_r_half, c_r_half)
                _add_pi_segment(lines, rc_cnt, f"{pfx}{k}_2", mid_n, near_n, r_r_half, c_r_half)

            # Distribute omitted passive bitcell drain loads across near/mid/far (25%/50%/25%).
            if n_omit > 0:
                q_near = n_omit // 4
                q_far = n_omit // 4
                q_mid = n_omit - q_near - q_far
                for zone, cnt in (("near", q_near), ("mid", q_mid), ("far", q_far)):
                    if cnt <= 0:
                        continue
                    if is_replica and k == REPLICA_ROW:
                        _emit_passive_drain(lines, load_cnt, f"wbl_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbl_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"wbln_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbln_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "vdd", "vdd")
                    elif is_replica:
                        _emit_passive_drain(lines, load_cnt, f"wbl_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbl_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"wbln_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbln_{k}_{zone}", "nmos_sram", 20, 2 * cnt, "0", "vdd")
                    else:
                        n_zero = cnt // 2
                        n_one = cnt - n_zero
                        _emit_passive_drain(lines, load_cnt, f"wbl_{k}_{zone}", "nmos_sram", 20, 2 * n_zero, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"wbl_{k}_{zone}", "nmos_sram", 20, 2 * n_one, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbl_{k}_{zone}", "nmos_sram", 20, 2 * n_zero, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbl_{k}_{zone}", "nmos_sram", 20, 2 * n_one, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"wbln_{k}_{zone}", "nmos_sram", 20, 2 * n_one, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"wbln_{k}_{zone}", "nmos_sram", 20, 2 * n_zero, "vdd", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbln_{k}_{zone}", "nmos_sram", 20, 2 * n_one, "0", "vdd")
                        _emit_passive_drain(lines, load_cnt, f"rbln_{k}_{zone}", "nmos_sram", 20, 2 * n_zero, "vdd", "vdd")

    # Instantiate active 8T bitcells.
    active_devs = 0
    for k in range(MUX_ROWS):
        cell_sub = REPLICA_CELL if (is_replica and k == REPLICA_ROW) else "sram_cell_8t"
        for i in active_slots:
            if wire_model == "bench":
                wbl, wbln, rbl, rbln = f"wbl_{k}", f"wbln_{k}", f"rbl_{k}", f"rbln_{k}"
            else:
                z = _slot_zone(i)
                wbl, wbln, rbl, rbln = f"wbl_{k}_{z}", f"wbln_{k}_{z}", f"rbl_{k}_{z}", f"rbln_{k}_{z}"
            lines.append(
                f"Xcell_{k}_{i} wwl_{i} rwl_{i} {wbl} {wbln} {rbl} {rbln} vdd vss {cell_sub}"
            )
            active_devs += 8

    # Instantiate write and read IO blocks.
    for role, io_spec in io_specs.items():
        bname = f"io1r1w_{role}_block"
        bl_map = w_io_pins if role == "write" else r_io_pins
        mapped: list[str] = []
        for p in io_column_pins(io_spec):
            cname = _node(_pin_name(role, p))
            mapped.append(bl_map.get(cname, cname))
        lines.append(f"X{role} {' '.join(mapped)} {bname}")
        active_devs += len(_block_devices(io_spec))

    lines.append(f".ENDS {subckt_name}")
    return "\n".join(lines) + "\n", pins, active_devs, load_cnt[0], rc_cnt[0]


def reduced_macro_netlist(
    spec: MacroSpec,
    *,
    active_slots: Sequence[int] | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench"] | None = None,
) -> ReducedNetlist:
    """Build the topology-preserving reduced BSIM-CMG 107 SPICE netlist for ``spec``.

    Args:
        spec: 8T 1R1W macro specification.
        active_slots: wordline slots kept as real bitcells & slice drivers
            (defaults to ``(0, 1, spec.wordlines - 1)``).
        wire_rc: if ``True`` (default), insert realistic distributed ASAP7
            M2/M3/M4/M5 wire RC ladders; if ``False``, match ``macro_bench``'s
            lumped ``bitline_ff`` + ``wordline_ff`` model.
        wire_model: explicit override ``"rc"`` or ``"bench"``.
    """
    resolved_model: Literal["rc", "bench"] = (
        wire_model if wire_model is not None else ("rc" if wire_rc else "bench")
    )
    if resolved_model not in ("rc", "bench"):
        raise ValueError(f"wire_model must be 'rc' or 'bench', got {resolved_model!r}")

    slots_tuple = (
        default_active_slots(spec)
        if active_slots is None
        else tuple(sorted(dict.fromkeys(int(s) for s in active_slots)))
    )
    if not slots_tuple or any(not (0 <= s < spec.wordlines) for s in slots_tuple):
        raise ValueError(f"active_slots {slots_tuple!r} out of range 0..{spec.wordlines - 1}")
    active_slot_set = set(slots_tuple)

    h = len(spec.halves["U"])
    l_cnt = len(spec.halves["L"])
    bit0 = 0
    if spec.bits == 2:
        bit_far = 1
        far_half = "L"
        n_omit_u = 0
        n_omit_l = 0
    else:
        bit_far = h - 1
        far_half = "U"
        n_omit_u = h - 2
        n_omit_l = l_cnt
    kept_bits = (bit0, bit_far)
    kept_bit_set = set(kept_bits)

    # 1. Reusable leaf subcircuits (bitcell, replica cell, write IO, read IO).
    io_specs = default_io_specs()
    leaf_cdl_parts = [BITCELL_NETLIST, REPLICA_CELL_NETLIST]
    for role, io_spec in io_specs.items():
        leaf_cdl_parts.append(block_netlist(io_spec, name=f"io1r1w_{role}_block").replace(".END\n", ""))
    leaf_osdi, models = _cdl_to_osdi("\n".join(leaf_cdl_parts))

    # 2. Reduced data and replica column subcircuits.
    col_data_name = f"col1r1w_red_x{spec.wordlines}"
    col_rep_name = f"col1r1w_red_x{spec.wordlines}_rep"
    col_data_txt, col_data_pins, col_data_act, col_data_pas, col_data_rc = _build_reduced_column_subckt(
        spec, slots_tuple, is_replica=False, wire_model=resolved_model, subckt_name=col_data_name
    )
    col_rep_txt, col_rep_pins, col_rep_act, col_rep_pas, col_rep_rc = _build_reduced_column_subckt(
        spec, slots_tuple, is_replica=True, wire_model=resolved_model, subckt_name=col_rep_name
    )

    # 3. Full device count for reduction reporting.
    periph_all = macro_devices(spec)
    io_dev_per_col = sum(len(_block_devices(s)) for s in io_specs.values())
    full_col_devs = MUX_ROWS * spec.wordlines * 8 + io_dev_per_col
    full_devices = len(periph_all) + (spec.bits + 1) * full_col_devs

    # 4. Build bit index map for DIN latch rows (group, chunk_idx, local_k) -> data bit index.
    din_bit_map: dict[tuple[str, int, int], int] = {}
    for group in ("DL", "DU"):
        for c_idx, chunk in enumerate(spec.access_latches[group]):
            for local_k, (d_net, _q_net) in enumerate(chunk):
                bit_idx = int(d_net[4:-1])
                din_bit_map[(group, c_idx, local_k)] = bit_idx

    # 5. Filter periphery devices: keep core periphery, active wordline slices,
    #    DIN row CK inverters (vdd_p), and the 2 kept DIN latches (vdd_c);
    #    accumulate exact passive gate loads for omitted slices & omitted DIN latches.
    a_bits = spec.address_bits
    top_pins = (
        "clk",
        "web",
        *(f"waddr_{k}" for k in range(a_bits)),
        f"din_{bit0}",
        f"din_{bit_far}",
        "reb",
        *(f"raddr_{k}" for k in range(a_bits)),
        f"dout_{bit0}",
        f"dout_{bit_far}",
        "vdd_p",
        "vdd_c",
        "vss",
    )

    pin_bar_nets: set[str] = set()
    if resolved_model == "rc":
        pin_bar_nets = {
            "clk",
            "web",
            "reb",
            *(f"waddr_{k}" for k in range(a_bits)),
            *(f"raddr_{k}" for k in range(a_bits)),
            f"din_{bit0}",
            f"din_{bit_far}",
        }

    # Internal control-end nets with series RC (single driver -> load bus) in rc mode.
    ctrl_bus_nets: set[str] = set()
    if resolved_model == "rc":
        ctrl_bus_nets = {"wlck", "rlck", *(f"wb_{j}" for j in range(4)), *(f"rb_{j}" for j in range(4))}

    top_name = f"{spec.name}_red"
    top_lines = [f".SUBCKT {top_name} {' '.join(top_pins)}"]
    load_cnt = [0]
    rc_cnt = [0]
    active_periph_devs = 0

    omitted_slice_loads: Counter[tuple[str, str, int, str]] = Counter()
    omitted_din_loads: Counter[tuple[str, str, int, str]] = Counter()

    def _map_periph_net(raw_net: str, *, vdd_rail: str, is_drain: bool, dev_name: str) -> str:
        if raw_net == "VDD":
            return vdd_rail
        if raw_net == "VSS":
            return "vss"
        n = _node(raw_net)
        if n in pin_bar_nets:
            return f"{n}_int"
        if (
            n in ctrl_bus_nets
            and is_drain
            and (
                (n == "wlck" and dev_name.startswith("MCW_"))
                or (n == "rlck" and dev_name.startswith("MCR_"))
                or (n.startswith("wb_") and dev_name.startswith("MWS_"))
                or (n.startswith("rb_") and dev_name.startswith("MRS_"))
            )
        ):
            return f"{n}_drv"
        return n

    for d in periph_all:
        models.add(d.model)
        # Check wordline slice devices.
        sm = _SLICE_DEV_RE.match(d.name)
        if sm is not None:
            slot_i = int(sm.group(4))
            if slot_i not in active_slot_set:
                if sm.group(2) == "S":
                    # Slice NAND input gate on PS[s] or B[j] (skip VDD if upper_bits==0).
                    g_net = _node(d.gate)
                    if g_net != "vdd":
                        bias = "lo" if d.model.startswith("n") else "hi"
                        omitted_slice_loads[(g_net, d.model, d.length, bias)] += d.fins
                continue

        # Check DIN latch row devices.
        dm = _DIN_LATCH_RE.match(d.name)
        vdd_rail = "vdd_p"
        if dm is not None:
            grp, c_idx_s, _kind, k_s = dm.groups()
            c_idx = int(c_idx_s)
            if k_s == "":
                # Row's shared CK inverter (PC/NC): keep on vdd_p!
                vdd_rail = "vdd_p"
            else:
                local_k = int(k_s)
                bit_idx = din_bit_map[(grp, c_idx, local_k)]
                if bit_idx not in kept_bit_set:
                    # Prune omitted DIN latch; preserve exact gate load on wlck & row CK.
                    g_net = _node(d.gate)
                    if g_net == "wlck" or g_net == _node(f"{grp}A{c_idx}_CK"):
                        omitted_din_loads[(g_net, d.model, d.length, "split")] += d.fins
                    continue
                vdd_rail = "vdd_c"

        dn = _map_periph_net(d.drain, vdd_rail=vdd_rail, is_drain=True, dev_name=d.name)
        gn = _map_periph_net(d.gate, vdd_rail=vdd_rail, is_drain=False, dev_name=d.name)
        sn = _map_periph_net(d.source, vdd_rail=vdd_rail, is_drain=False, dev_name=d.name)
        bn = _map_periph_net(d.bulk, vdd_rail=vdd_rail, is_drain=False, dev_name=d.name)
        top_lines.append(
            f"N{_node(d.name)} {dn} {gn} {sn} {bn} {d.model} L={d.length}n NFIN={d.fins} NF=1"
        )
        active_periph_devs += 1

    # Emit merged passive loads for omitted wordline slices & omitted DIN latches.
    for (net, model, length, bias), fins in sorted(omitted_slice_loads.items()):
        _emit_passive_gate(top_lines, load_cnt, net, model, length, fins, bias, "vdd_p")
    for (net, model, length, bias), fins in sorted(omitted_din_loads.items()):
        _emit_passive_gate(top_lines, load_cnt, net, model, length, fins, bias, "vdd_p")

    # 6. Interconnect & omitted-column loads between periphery and columns.
    io_gate_loads = _io_control_gate_loads()
    io_ctrl_nets = tuple(sorted(io_gate_loads))
    ctrl_w_um = spec.control_width_nm / 1000.0
    ctrl_h_um = control_end_height_um(spec)
    slots_phys = spec.wordlines + TAP_SLOTS * (spec.wordlines // default_tap_pitch(spec.wordlines))
    array_w_um = slots_phys * SLOT_UM

    rep_nets: dict[str, str] = {"oe": "vdd_p", "oeb": "vss", "d": "vss", "q": "rpq"}
    b0_nets: dict[str, str] = {"oe": "vdd_c", "oeb": "vss", "q": f"dout_{bit0}"}
    bf_nets: dict[str, str] = {"oe": "vdd_c", "oeb": "vss", "q": f"dout_{bit_far}"}

    if resolved_model == "bench":
        # Exact lumped capacitances matching sram1r1w/macro_bench.py.
        rblr_ff = bitline_ff(spec.column) + REPLICA_ROUTE_UM * spec.model.wire_cap_fF_per_um
        top_lines.append(f"Crblr rblr 0 {rblr_ff:.4f}f")
        rc_cnt[0] += 1
        rep_nets["rbl_0"] = "rblr"
        b0_nets["d"] = f"dl_{bit0}"
        bf_nets["d"] = f"dl_{bit_far}"

        wl_u_ff = (h + 1) * COLUMN_UM * spec.model.wire_cap_fF_per_um
        wl_l_ff = l_cnt * COLUMN_UM * spec.model.wire_cap_fF_per_um
        for i in slots_tuple:
            for wl in ("wwl", "rwl"):
                u_net, l_net = f"{wl}u_{i}", f"{wl}l_{i}"
                top_lines.append(f"C{u_net} {u_net} 0 {wl_u_ff:.4f}f")
                top_lines.append(f"C{l_net} {l_net} 0 {wl_l_ff:.4f}f")
                rc_cnt[0] += 2
                if n_omit_u > 0:
                    _emit_passive_gate(top_lines, load_cnt, u_net, "nmos_sram", 20, 16 * n_omit_u, "split", "vdd_p")
                if n_omit_l > 0:
                    _emit_passive_gate(top_lines, load_cnt, l_net, "nmos_sram", 20, 16 * n_omit_l, "split", "vdd_p")
                rep_nets[f"{wl}_{i}"] = u_net
                b0_nets[f"{wl}_{i}"] = u_net
                bf_nets[f"{wl}_{i}"] = u_net if far_half == "U" else l_net

        n_omit_cols = spec.bits - 2
        for net in io_ctrl_nets:
            if n_omit_cols > 0:
                for model, length, bias, fins_per_col in io_gate_loads[net]:
                    _emit_passive_gate(
                        top_lines, load_cnt, net, model, length, fins_per_col * n_omit_cols, bias, "vdd_p"
                    )
            rep_nets[net] = net
            b0_nets[net] = net
            bf_nets[net] = net
    else:
        # Realistic distributed ASAP7 interconnect RC.
        # (a) Macro input M4 pin bars.
        pin_lengths_um: dict[str, float] = {
            "clk": clk_bar_um(spec),
            "web": 0.45 * ctrl_w_um + 0.6,
            "reb": 0.45 * ctrl_w_um + 0.6,
            **{f"waddr_{k}": 0.55 * ctrl_w_um + 0.8 for k in range(a_bits)},
            **{f"raddr_{k}": 0.55 * ctrl_w_um + 0.8 for k in range(a_bits)},
            f"din_{bit0}": 0.50 * ctrl_w_um + 0.15 * ctrl_h_um,
            f"din_{bit_far}": 0.50 * ctrl_w_um + 0.15 * ctrl_h_um,
        }
        for pnet, lum in sorted(pin_lengths_um.items()):
            _add_pi_segment(
                top_lines,
                rc_cnt,
                f"pin_{pnet}",
                pnet,
                f"{pnet}_int",
                OHM_PER_UM["M4"] * lum + _R_V3,
                CAP_FF_PER_UM["M4"] * lum,
            )

        # (b) Internal control-end buses (wlck, rlck, WB[j], RB[j]).
        wlck_um = latch_clock_bus_um(spec, "W")
        rlck_um = latch_clock_bus_um(spec, "R")
        _add_pi_segment(
            top_lines,
            rc_cnt,
            "bus_wlck",
            "wlck_drv",
            "wlck",
            0.5 * OHM_PER_UM["M4"] * wlck_um + _R_V3,
            CAP_FF_PER_UM["M4"] * wlck_um,
        )
        _add_pi_segment(
            top_lines,
            rc_cnt,
            "bus_rlck",
            "rlck_drv",
            "rlck",
            0.5 * OHM_PER_UM["M4"] * rlck_um + _R_V3,
            CAP_FF_PER_UM["M4"] * rlck_um,
        )
        b_um = array_w_um + 3.0
        for pfx in ("wb", "rb"):
            for j in range(4):
                _add_pi_segment(
                    top_lines,
                    rc_cnt,
                    f"bus_{pfx}_{j}",
                    f"{pfx}_{j}_drv",
                    f"{pfx}_{j}",
                    0.5 * OHM_PER_UM["M4"] * b_um + _R_V4,
                    CAP_FF_PER_UM["M4"] * b_um,
                )

        # (c) Replica RBLR M5 route from Xreplica.rbl_0 down into read controller.
        rblr_r = OHM_PER_UM["M5"] * REPLICA_ROUTE_UM + 2.0 * _R_V4
        rblr_c = CAP_FF_PER_UM["M5"] * REPLICA_ROUTE_UM
        _add_pi_segment(top_lines, rc_cnt, "rblr_0", "rblr_col", "rblr_mid", 0.5 * rblr_r, 0.5 * rblr_c)
        _add_pi_segment(top_lines, rc_cnt, "rblr_1", "rblr_mid", "rblr", 0.5 * rblr_r, 0.5 * rblr_c)
        rep_nets["rbl_0"] = "rblr_col"

        # (d) Active wordlines: WWL on M3 (36 nm wide past 32 bits), RWL on M5.
        for i in slots_tuple:
            for wl, layer in (("wwl", "M3"), ("rwl", "M5")):
                if wl == "wwl" and spec.wordline_m3 > WORDLINE_M3_NM:
                    r_per_um = wire_ohm_per_um("M3", spec.wordline_m3)
                    c_per_um = CAP_FF_PER_UM["M3"] * 1.28
                else:
                    r_per_um = OHM_PER_UM[layer]
                    c_per_um = CAP_FF_PER_UM[layer]
                # Upper half: driver -> Xreplica (0.5 col) -> Xbit0 (1.0 col) -> 4-seg ladder -> Xbit_far.
                u_drv = f"{wl}u_{i}"
                u_rep = f"{wl}u_{i}_rep"
                u_b0 = f"{wl}u_{i}_b0"
                _add_pi_segment(
                    top_lines, rc_cnt, f"{u_drv}_s0", u_drv, u_rep,
                    0.5 * COLUMN_UM * r_per_um, 0.5 * COLUMN_UM * c_per_um,
                )
                _add_pi_segment(
                    top_lines, rc_cnt, f"{u_drv}_s1", u_rep, u_b0,
                    1.0 * COLUMN_UM * r_per_um, 1.0 * COLUMN_UM * c_per_um,
                )
                rep_nets[f"{wl}_{i}"] = u_rep
                b0_nets[f"{wl}_{i}"] = u_b0
                if far_half == "U":
                    span_um = (h - 1) * COLUMN_UM
                    prev = u_b0
                    share, rest = divmod(16 * n_omit_u, _LADDER_SEGS)
                    for step in range(_LADDER_SEGS):
                        nxt = f"{u_drv}_far" if step == _LADDER_SEGS - 1 else f"{u_drv}_m{step}"
                        _add_pi_segment(
                            top_lines,
                            rc_cnt,
                            f"{u_drv}_l{step}",
                            prev,
                            nxt,
                            (span_um / _LADDER_SEGS) * r_per_um,
                            (span_um / _LADDER_SEGS) * c_per_um,
                        )
                        fins_step = share + (1 if step < rest else 0)
                        if fins_step > 0:
                            _emit_passive_gate(
                                top_lines, load_cnt, nxt, "nmos_sram", 20, fins_step, "split", "vdd_p"
                            )
                        prev = nxt
                    bf_nets[f"{wl}_{i}"] = prev

                # Lower half: driver -> 2-seg ladder across l_cnt columns (or to Xbit_far if bits==2).
                l_drv = f"{wl}l_{i}"
                if far_half == "L":
                    l_far = f"{l_drv}_far"
                    _add_pi_segment(
                        top_lines, rc_cnt, f"{l_drv}_s0", l_drv, l_far,
                        0.5 * COLUMN_UM * r_per_um, 0.5 * COLUMN_UM * c_per_um,
                    )
                    bf_nets[f"{wl}_{i}"] = l_far
                else:
                    l_span = l_cnt * COLUMN_UM
                    l_mid, l_end = f"{l_drv}_m0", f"{l_drv}_end"
                    _add_pi_segment(
                        top_lines, rc_cnt, f"{l_drv}_s0", l_drv, l_mid,
                        0.5 * l_span * r_per_um, 0.5 * l_span * c_per_um,
                    )
                    _add_pi_segment(
                        top_lines, rc_cnt, f"{l_drv}_s1", l_mid, l_end,
                        0.5 * l_span * r_per_um, 0.5 * l_span * c_per_um,
                    )
                    half_f = (16 * n_omit_l) // 2
                    rem_f = 16 * n_omit_l - half_f
                    _emit_passive_gate(top_lines, load_cnt, l_mid, "nmos_sram", 20, half_f, "split", "vdd_p")
                    _emit_passive_gate(top_lines, load_cnt, l_end, "nmos_sram", 20, rem_f, "split", "vdd_p")

        # (e) Vertical M5 IO control risers (upper branch + lower branch).
        # Full 4-segment ladder on the 5 timing-critical trunks (`sae`, `wprechn`,
        # `rprechn`, `wrena`, `wrenan`); 2 segments on pre-decoded mux selects.
        r_m5 = OHM_PER_UM["M5"]
        c_m5 = CAP_FF_PER_UM["M5"]
        band_riser_um = 2.0
        critical_io_nets = frozenset({"sae", "wprechn", "rprechn", "wrena", "wrenan"})
        for net in io_ctrl_nets:
            loads_per_col = io_gate_loads[net]
            n_segs = _LADDER_SEGS if net in critical_io_nets else 2
            n_tracks = (
                spec.sae_m5_tracks
                if net == "sae"
                else {"wprechn": spec.wprechn_m5_tracks, "rprechn": spec.rprechn_m5_tracks}.get(net, 1)
            )
            r_net = r_m5 / n_tracks
            c_net = c_m5 * n_tracks
            r_v4_net = _R_V4 / n_tracks
            # Upper branch: band -> Xreplica -> Xbit0 -> n_segs ladder -> Xbit_far.
            u_rep = f"{net}_urep"
            u_b0 = f"{net}_ub0"
            _add_pi_segment(
                top_lines, rc_cnt, f"{net}_u0", net, u_rep,
                (band_riser_um + 0.5 * COLUMN_UM) * r_net + r_v4_net,
                (band_riser_um + 0.5 * COLUMN_UM) * c_net,
            )
            _add_pi_segment(
                top_lines, rc_cnt, f"{net}_u1", u_rep, u_b0,
                1.0 * COLUMN_UM * r_net, 1.0 * COLUMN_UM * c_net,
            )
            rep_nets[net] = u_rep
            b0_nets[net] = u_b0
            if far_half == "U":
                span_um = (h - 1) * COLUMN_UM
                prev = u_b0
                for step in range(n_segs):
                    nxt = f"{net}_ufar" if step == n_segs - 1 else f"{net}_um{step}"
                    _add_pi_segment(
                        top_lines, rc_cnt, f"{net}_ul{step}", prev, nxt,
                        (span_um / n_segs) * r_net, (span_um / n_segs) * c_net,
                    )
                    if n_omit_u > 0:
                        for model, length, bias, fins_pc in loads_per_col:
                            tot_f = fins_pc * n_omit_u
                            f_step = tot_f // n_segs + (1 if step < (tot_f % n_segs) else 0)
                            _emit_passive_gate(top_lines, load_cnt, nxt, model, length, f_step, bias, "vdd_p")
                    prev = nxt
                bf_nets[net] = prev

            # Lower branch: band -> 2-seg M5 ladder across l_cnt columns.
            if far_half == "L":
                l_far = f"{net}_lfar"
                _add_pi_segment(
                    top_lines, rc_cnt, f"{net}_l0", net, l_far,
                    (band_riser_um + 0.5 * COLUMN_UM) * r_net + r_v4_net,
                    (band_riser_um + 0.5 * COLUMN_UM) * c_net,
                )
                bf_nets[net] = l_far
            else:
                l_span = band_riser_um + l_cnt * COLUMN_UM
                l_mid, l_end = f"{net}_lm0", f"{net}_lend"
                _add_pi_segment(
                    top_lines, rc_cnt, f"{net}_l0", net, l_mid,
                    0.5 * l_span * r_net + r_v4_net, 0.5 * l_span * c_net,
                )
                _add_pi_segment(
                    top_lines, rc_cnt, f"{net}_l1", l_mid, l_end,
                    0.5 * l_span * r_net, 0.5 * l_span * c_net,
                )
                if n_omit_l > 0:
                    for model, length, bias, fins_pc in loads_per_col:
                        tot_f = fins_pc * n_omit_l
                        f0 = tot_f // 2
                        _emit_passive_gate(top_lines, load_cnt, l_mid, model, length, f0, bias, "vdd_p")
                        _emit_passive_gate(top_lines, load_cnt, l_end, model, length, tot_f - f0, bias, "vdd_p")

        # (f) DL<bit0> and DL<bit_far> M5 risers from DIN latches to column Write IO D.
        # Overflow bits past 16 per half jog over array tap tracks on M4 to Write IO D.
        dl0_um = band_riser_um + 1.5 * COLUMN_UM
        dlf_um = band_riser_um + ((h + 0.5) if far_half == "U" else 0.5) * COLUMN_UM
        jog_um = ((h - 16) // 4 + 1) * 18 * SLOT_UM if h > 16 else 0.0
        for tag, bit_i, lum, j_um, target_map in (
            ("dl0", bit0, dl0_um, 0.0, b0_nets),
            ("dlf", bit_far, dlf_um, jog_um, bf_nets),
        ):
            src = f"dl_{bit_i}"
            mid, dst = f"{src}_m", f"{src}_col"
            _add_pi_segment(top_lines, rc_cnt, f"{tag}_0", src, mid, 0.5 * lum * r_m5 + _R_V4, 0.5 * lum * c_m5)
            _add_pi_segment(
                top_lines,
                rc_cnt,
                f"{tag}_1",
                mid,
                dst,
                0.5 * lum * r_m5 + OHM_PER_UM["M4"] * j_um + _R_V3,
                0.5 * lum * c_m5 + CAP_FF_PER_UM["M4"] * j_um,
            )
            target_map["d"] = dst

        # (g) DOUT<bit0> and DOUT<bit_far> M4 pin bars from Read IO Q to macro right edge.
        dout_bar_um = 0.65
        for tag, bit_i, target_map in (("q0", bit0, b0_nets), ("qf", bit_far, bf_nets)):
            q_int = f"dout_{bit_i}_int"
            _add_pi_segment(
                top_lines,
                rc_cnt,
                f"dout_{tag}",
                q_int,
                f"dout_{bit_i}",
                OHM_PER_UM["M4"] * dout_bar_um + _R_V3,
                CAP_FF_PER_UM["M4"] * dout_bar_um,
            )
            target_map["q"] = q_int

    # 7. Instantiate Xbit0 (vdd_c), Xbit_far (vdd_c), and Xreplica (vdd_p).
    b0_nets["vdd"], b0_nets["vss"] = "vdd_c", "vss"
    bf_nets["vdd"], bf_nets["vss"] = "vdd_c", "vss"
    rep_nets["vdd"], rep_nets["vss"] = "vdd_p", "vss"

    top_lines.append(f"Xbit0 {' '.join(b0_nets[p] for p in col_data_pins)} {col_data_name}")
    top_lines.append(f"Xbit_far {' '.join(bf_nets[p] for p in col_data_pins)} {col_data_name}")
    top_lines.append(f"Xreplica {' '.join(rep_nets[p] for p in col_rep_pins)} {col_rep_name}")
    top_lines.append(f".ENDS {top_name}")

    active_total = active_periph_devs + 2 * col_data_act + col_rep_act
    passive_total = load_cnt[0] + 2 * col_data_pas + col_rep_pas
    rc_total = rc_cnt[0] + 2 * col_data_rc + col_rep_rc

    spice_text = "\n".join([leaf_osdi, col_data_txt, col_rep_txt, "\n".join(top_lines) + "\n"])
    return ReducedNetlist(
        spec=spec,
        active_slots=slots_tuple,
        bit0=bit0,
        bit_far=bit_far,
        far_half=far_half,
        wire_model=resolved_model,
        spice_text=spice_text,
        models=frozenset(models),
        full_devices=full_devices,
        reduced_devices=active_total + passive_total,
        active_devices=active_total,
        passive_load_devices=passive_total,
        rc_elements=rc_total,
        pins=top_pins,
    )


# ── SPICE Deck Rendering & Robust Solver Cascade ──────────────────────────────


def _pwl_ps(points: Sequence[tuple[float, int]], vdd: float, ramp_ps: float) -> str:
    """Build a ngspice PWL source from ``(time_ps, logic_level)`` transitions."""
    ordered = sorted(points, key=lambda p: p[0])
    level = ordered[0][1]
    out = [f"0 {level * vdd:g}"]
    last_t = 0.0
    for t, val in ordered[1:]:
        if val == level:
            continue
        t0 = max(t, last_t + 0.05)
        out.append(f"{t0:.3f}p {level * vdd:g}")
        out.append(f"{t0 + ramp_ps:.3f}p {val * vdd:g}")
        last_t = t0 + ramp_ps
        level = val
    return "PWL(" + " ".join(out) + ")"


def _write_models(out: Path, corner: RomCorner, models: Iterable[str]) -> None:
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(set(models))) + "\n"
    )


@dataclass(frozen=True)
class _Waveforms:
    time_ps: np.ndarray
    traces: dict[str, np.ndarray]
    vdd: float

    def at(self, net: str, t_ps: float) -> float:
        return float(np.interp(t_ps, self.time_ps, self.traces[net]))

    def crossing(
        self,
        net: str,
        start_ps: float,
        end_ps: float,
        *,
        rising: bool,
        level_frac: float = 0.5,
    ) -> float | None:
        mask = (self.time_ps >= start_ps) & (self.time_ps <= end_ps)
        t = self.time_ps[mask]
        v = self.traces[net][mask]
        if len(t) < 2:
            return None
        thresh = level_frac * self.vdd
        above = v >= thresh
        hits = np.flatnonzero(above[1:] & ~above[:-1] if rising else ~above[1:] & above[:-1])
        if not len(hits):
            return None
        i = int(hits[0])
        dv = v[i + 1] - v[i]
        if dv == 0.0:
            return float(t[i])
        return float(t[i] + (thresh - v[i]) * (t[i + 1] - t[i]) / dv)

    def zero_crossings(self, trace: np.ndarray, start_ps: float, end_ps: float) -> np.ndarray:
        mask = (self.time_ps >= start_ps) & (self.time_ps <= end_ps)
        t = self.time_ps[mask]
        v = trace[mask]
        if len(t) < 2:
            return np.array([], dtype=float)
        above = v >= 0.0
        hits = np.flatnonzero(above[1:] != above[:-1])
        if not len(hits):
            return np.array([], dtype=float)
        return t[hits] + (0.0 - v[hits]) * (t[hits + 1] - t[hits]) / (v[hits + 1] - v[hits])


def _reduced_ic_lines(
    red: ReducedNetlist,
    vdd: float,
    init_cells: Mapping[tuple[str, int, int], int],
    *,
    ol_y2_init: Mapping[str, int] | None = None,
) -> list[str]:
    """Generate minimal contention-free ``.ic`` lines (one node per cell & output latch)."""
    lines: list[str] = []
    # Controller idle state (matching macro_bench.idle_state).
    for net, lvl in idle_state(red.spec).items():
        if ".xbit" in net:
            continue
        lines.append(f".ic v({net})={lvl * vdd:g}")
    # Output latches: one node per latch (ol_y2).
    ol_map = ol_y2_init or {"xbit0": 0, "xbit_far": 0, "xreplica": 0}
    for inst in ("xbit0", "xbit_far", "xreplica"):
        lines.append(f".ic v(xm.{inst}.xread.ol_y2)={ol_map.get(inst, 0) * vdd:g}")
    # Data columns: set qb alone per active cell.
    for inst in ("xbit0", "xbit_far"):
        for slot_i in red.active_slots:
            for k in range(MUX_ROWS):
                bit_val = init_cells.get((inst, slot_i, k), 0)
                lines.append(f".ic v(xm.{inst}.xcell_{k}_{slot_i}.qb)={(1 - bit_val) * vdd:g}")
    # Replica non-replica rows hold 1 (qb = 0); REPLICA_ROW has qb hardwired to VDD.
    for slot_i in red.active_slots:
        for k in range(MUX_ROWS):
            if k != REPLICA_ROW:
                lines.append(f".ic v(xm.xreplica.xcell_{k}_{slot_i}.qb)=0")
    return lines


def _run_transient_deck(
    *,
    deck_body: Sequence[str],
    models: Iterable[str],
    corner: RomCorner,
    osdi: Path,
    out: Path,
    watch: Sequence[str],
    stop_ps: float,
    max_step_ps: float = 2.0,
    timeout_s: float = 600.0,
    tag: str = "sim",
) -> _Waveforms:
    """Run one ngspice BSIM-CMG 107 transient with KLU-first fallback cascade."""
    out.mkdir(parents=True, exist_ok=True)
    _write_models(out, corner, models)
    simulator = _find_ngspice()
    klu_ok = _supports_klu(simulator)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    # Cold FF (-40C) switches sharper and converges cleanly with <=1.5p max step.
    step0 = min(max_step_ps, 1.5) if corner.temperature_c < 0 else max_step_ps
    attempts: list[tuple[bool, float, str, str]] = [
        (klu_ok, step0, "1e10", "1e-12"),
        (klu_ok, min(step0, 1.0), "1e10", "1e-12"),
        (klu_ok, min(step0, 1.0), "1e9", "1e-11"),
    ]
    if klu_ok:
        attempts.append((False, min(step0, 1.0), "1e10", "1e-12"))
        attempts.append((False, min(step0, 1.0), "1e9", "1e-11"))

    def _vec(w: str) -> str:
        wl = w.lower()
        return wl if (wl.startswith("i(") and wl.endswith(")")) else f"v({wl})"

    vec_str = " ".join(_vec(w) for w in watch)
    sp_path = out / f"{tag}.sp"
    dat_path = out / f"{tag}.dat"
    log_path = out / f"{tag}.log"

    last_log = ""
    for use_klu, step_ps, rshunt, abstol in attempts:
        klu_tok = " klu" if use_klu else ""
        opts = (
            f".options reltol=1e-3 abstol={abstol} vntol=1e-6 chgtol=1e-16 "
            f"trtol=3 method=gear rshunt={rshunt} itl4=100{klu_tok}"
        )
        lines = [
            f"* sram1r1w transient ({tag}) at {corner.name}",
            ".include models.pm",
            f".temp {corner.temperature_c:g}",
            opts,
            *deck_body,
            ".control",
            "set num_threads=1",
            f"pre_osdi {_osdi_command_path(osdi)}",
            "set wr_singlescale",
            "set wr_vecnames",
            "set numdgt=7",
            f"save {vec_str}",
            f"tran {step_ps:g}p {stop_ps:g}p 0 {step_ps:g}p",
            f"wrdata {dat_path.name} {vec_str}",
            "quit",
            ".endc",
            ".end",
            "",
        ]
        sp_path.write_text("\n".join(lines))
        dat_path.unlink(missing_ok=True)
        res = subprocess.run(
            [simulator, "-b", sp_path.name],
            cwd=out,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
        combined = res.stdout + res.stderr
        log_path.write_text(combined)
        last_log = combined
        if res.returncode or not dat_path.is_file() or dat_path.stat().st_size == 0:
            continue
        if _OPERATING_POINT_FAILED.search(combined):
            continue
        try:
            data = np.loadtxt(dat_path, skiprows=1)
        except (OSError, ValueError):
            continue
        if (
            data.ndim == 2
            and data.shape[1] == len(watch) + 1
            and np.isfinite(data).all()
            and data[-1, 0] * 1e12 >= stop_ps - _STOP_TOLERANCE_PS
        ):
            time_ps = data[:, 0] * 1e12
            traces = {w: data[:, j + 1] for j, w in enumerate(watch)}
            return _Waveforms(time_ps=time_ps, traces=traces, vdd=corner.vdd)

    raise RuntimeError(
        f"ngspice transient ({tag}) failed at {corner.name} after {len(attempts)} attempts; "
        f"last log tail: {last_log[-400:]}"
    )


def _run_dc_op_leakage_nw(
    *,
    deck_body: Sequence[str],
    models: Iterable[str],
    corner: RomCorner,
    osdi: Path,
    out: Path,
    tag: str,
    internal_nodes: Sequence[str] = (),
    timeout_s: float = 30.0,
) -> float:
    """Run DC ``.op`` on a circuit powered by ``Vsupply vdd 0 {vdd}`` and return leakage in nW."""
    out.mkdir(parents=True, exist_ok=True)
    _write_models(out, corner, models)
    simulator = _find_ngspice()
    klu_ok = _supports_klu(simulator)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    vdd = corner.vdd

    rshunts = (
        ("1e15", "1e12", "1e11", "1e10")
        if corner.temperature_c < 0
        else ("1e15", "1e12", "1e10")
    )
    attempts: list[tuple[str, bool]] = []
    for rsh in rshunts:
        attempts.append((rsh, False))
        if klu_ok:
            attempts.append((rsh, True))

    sp_path = out / f"{tag}.sp"
    log_path = out / f"{tag}.log"
    last_err = ""
    for rshunt, use_klu in attempts:
        rsh_val = float(rshunt)
        subtract_shunt = rsh_val < 1e14
        print_vecs = ["i(vsupply)"]
        if subtract_shunt and internal_nodes:
            print_vecs += [f"v({n})" for n in internal_nodes]
        klu_tok = " klu" if use_klu else ""
        lines = [
            f"* sram1r1w DC OP leakage ({tag}) at {corner.name}",
            ".include models.pm",
            f".temp {corner.temperature_c:g}",
            f".options reltol=1e-3 abstol=1e-14 vntol=1e-6 rshunt={rshunt} gmin=1e-14{klu_tok}",
            f"Vsupply vdd 0 {vdd:g}",
            *deck_body,
            ".control",
            "set num_threads=1",
            f"pre_osdi {_osdi_command_path(osdi)}",
            "op",
            "print " + " ".join(print_vecs),
            "quit",
            ".endc",
            ".end",
            "",
        ]
        sp_path.write_text("\n".join(lines))
        try:
            res = subprocess.run(
                [simulator, "-b", sp_path.name],
                cwd=out,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired:
            last_err = f"timeout ({timeout_s}s) at rshunt={rshunt}, klu={use_klu}"
            continue
        combined = res.stdout + res.stderr
        log_path.write_text(combined)
        if (
            res.returncode
            or "aborted" in combined.lower()
            or "failed" in combined.lower()
            or _OPERATING_POINT_FAILED.search(combined)
        ):
            last_err = combined[-300:]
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
            elif subtract_shunt and lhs.startswith("v("):
                v_sum += max(0.0, float(rhs_tok))
        if ivdd is not None:
            i_shunt = (v_sum / rsh_val) if subtract_shunt else 0.0
            return max(0.0, (-ivdd - i_shunt) * vdd * 1e9)
    raise RuntimeError(f"DC OP leakage ({tag}) failed at {corner.name}: {last_err}")


# ── Bench periods ─────────────────────────────────────────────────────────────

#: The macro the benches' periods, stop times and search limits were set on;
#: every macro of 128 words or fewer cycles within them.
_TUNED_SPEC = MacroSpec(32, 28)


@cache
def _bench_stretch(spec: MacroSpec, corner: str) -> float:
    """How many times longer `spec`'s cycle is than the 128x28 macro's at
    `corner`, by the analytical minimum period (`analytical_min_period_ps`),
    and at least 1.

    The benches' periods, stop times and search limits were set at 128 words.
    A 256- to 1024-word macro's access, write pulse and precharge take
    longer, and its wider control end closes the access latches later, so
    each bench stretches them by this factor to keep the slack it had there.
    The analytical period overstates deep macros' (by up to 2.2 times at
    1024 words, so the Liberty takes theirs from this characterizer), which
    leaves the benches the room they were tuned with: an energy bench too
    near the minimum period reads low."""
    ref = analytical_min_period_ps(_TUNED_SPEC, corner)
    return max(1.0, analytical_min_period_ps(spec, corner) / ref)


# ── Parallel Batched Binary Search ────────────────────────────────────────────


def _search_limit(
    passes: Callable[[Sequence[float]], Sequence[bool]],
    low: float,
    high: float,
    *,
    points: int = 4,
    resolution: float = 5.0,
    max_high: float | None = None,
) -> float:
    """Smallest passing value in ``(low, high]`` via parallel batched bisection."""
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
        elif max_high is not None and high < max_high:
            high = min(max_high, high + max(high - low, 100.0))
    return high


# ── Stimulus & Reduced-vs-Full Cycle Simulator ────────────────────────────────


def _cycle_stimulus_reduced(
    red: ReducedNetlist,
    cycles: Sequence[Cycle],
    *,
    period_ps: float,
    high_ps: float | None = None,
    first_edge_ps: float | None = None,
    clk_ramp_ps: float = 20.0,
    sig_ramp_ps: float = 20.0,
) -> tuple[dict[str, list[tuple[float, int]]], list[float], float]:
    """Generate pin PWL schedules for ``cycles`` on ``red`` (times in ps).

    Returns ``(steps_by_pin, edge_times_ps, stop_ps)``.
    """
    spec = red.spec
    a = spec.address_bits
    t_high = period_ps / 2.0 if high_ps is None else high_ps
    t_first = period_ps if first_edge_ps is None else first_edge_ps

    steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0)],
        "web": [(0.0, 1)],
        "reb": [(0.0, 1)],
        **{f"waddr_{k}": [(0.0, 0)] for k in range(a)},
        **{f"raddr_{k}": [(0.0, 0)] for k in range(a)},
        f"din_{red.bit0}": [(0.0, 0)],
        f"din_{red.bit_far}": [(0.0, 0)],
    }
    edges: list[float] = []
    for n, cyc in enumerate(cycles):
        edge = t_first + n * period_ps
        edges.append(edge)
        steps["clk"] += [(edge, 1), (edge + t_high, 0)]
        t_setup = max(0.0, edge - min(period_ps / 2.0, 350.0))
        steps["web"].append((t_setup, 0 if cyc.write is not None else 1))
        steps["reb"].append((t_setup, 0 if cyc.read is not None else 1))
        if cyc.write is not None:
            for k in range(a):
                steps[f"waddr_{k}"].append((t_setup, (cyc.write >> k) & 1))
            steps[f"din_{red.bit0}"].append((t_setup, (cyc.data >> red.bit0) & 1))
            steps[f"din_{red.bit_far}"].append((t_setup, (cyc.data >> red.bit_far) & 1))
        if cyc.read is not None:
            for k in range(a):
                steps[f"raddr_{k}"].append((t_setup, (cyc.read >> k) & 1))
    end_edge = t_first + len(cycles) * period_ps
    steps["web"].append((max(0.0, end_edge - min(period_ps / 2.0, 350.0)), 1))
    steps["reb"].append((max(0.0, end_edge - min(period_ps / 2.0, 350.0)), 1))
    stop_ps = end_edge + max(0.25 * period_ps, 150.0)
    return steps, edges, stop_ps


def _render_reduced_body(
    red: ReducedNetlist,
    corner: RomCorner,
    steps: Mapping[str, Sequence[tuple[float, int]]],
    init_cells: Mapping[tuple[str, int, int], int],
    *,
    load_ff: float = 2.0,
    clk_ramp_ps: float = 20.0,
    sig_ramp_ps: float = 20.0,
    ol_y2_init: Mapping[str, int] | None = None,
) -> list[str]:
    vdd = corner.vdd
    top_name = f"{red.spec.name}_red"
    inst_nodes = ["0" if p == "vss" else p for p in red.pins]
    body = [
        red.spice_text,
        f"V_vdd_periph vdd_p 0 {vdd:g}",
        f"V_vdd_col vdd_c 0 {vdd:g}",
        f"Xm {' '.join(inst_nodes)} {top_name}",
    ]
    if load_ff > 0.0:
        body.append(f"CDOUT0 dout_{red.bit0} 0 {load_ff:g}f")
        body.append(f"CDOUT_far dout_{red.bit_far} 0 {load_ff:g}f")
    for pin, pts in steps.items():
        ramp = clk_ramp_ps if pin == "clk" else sig_ramp_ps
        body.append(f"V_{pin} {pin} 0 {_pwl_ps(pts, vdd, ramp)}")
    body.extend(_reduced_ic_lines(red, vdd, init_cells, ol_y2_init=ol_y2_init))
    return body


def _integrate_window_pj(
    time_ps: np.ndarray,
    power_w: np.ndarray,
    t0_ps: float,
    t1_ps: float,
    *,
    subtract_quiet: bool = True,
) -> float:
    """Integrate power (W) over ``[t0_ps, t1_ps]`` (ps) -> energy in pJ."""
    inside = (time_ps > t0_ps) & (time_ps < t1_ps)
    ts = np.concatenate(([t0_ps], time_ps[inside], [t1_ps]))
    ps = np.concatenate(
        (
            [float(np.interp(t0_ps, time_ps, power_w))],
            power_w[inside],
            [float(np.interp(t1_ps, time_ps, power_w))],
        )
    )
    if subtract_quiet and t1_ps > t0_ps:
        t_q = t0_ps + 0.92 * (t1_ps - t0_ps)
        p_quiet = float(np.median(np.interp(np.linspace(t_q, t1_ps, 33), ts, ps)))
        ps = ps - max(0.0, p_quiet)
    # W * ps = 1e-12 J = 1 pJ!
    return max(0.0, float(np.trapezoid(ps, ts)))


def _wwl_col_node(red: ReducedNetlist, inst: str, slot_i: int) -> str:
    """Actual ``WWL`` node seen at instrumented column ``inst`` (``xbit0`` or ``xbit_far``)."""
    half_tag = "u" if (inst == "xbit0" or red.far_half == "U") else "l"
    base = f"xm.wwl{half_tag}_{slot_i}"
    if red.wire_model != "rc":
        return base
    return f"{base}_b0" if inst == "xbit0" else f"{base}_far"


def run_reduced_cycles(
    spec: MacroSpec,
    corner: str | RomCorner,
    osdi: Path,
    out: Path,
    cycles: Sequence[Cycle],
    *,
    period_ps: float = 1500.0,
    load_ff: float = 2.0,
    wire_model: Literal["rc", "bench"] = "bench",
    clk_ramp_ps: float = 20.0,
    sig_ramp_ps: float = 20.0,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Simulate ``cycles`` on the reduced netlist; return timing, write margin, & scaled energy."""
    c_obj = resolve_corner(corner)[1] if isinstance(corner, str) else corner
    used_slots = sorted(
        {
            addr >> 2
            for cyc in cycles
            for addr in (cyc.write, cyc.read)
            if addr is not None
        }
        | {0}
    )
    red = reduced_macro_netlist(spec, active_slots=used_slots, wire_model=wire_model)
    init_cells: dict[tuple[str, int, int], int] = {}
    for inst, bit_i in (("xbit0", red.bit0), ("xbit_far", red.bit_far)):
        for slot_i in red.active_slots:
            for k in range(MUX_ROWS):
                addr = (slot_i << 2) | k
                init_cells[(inst, slot_i, k)] = initial_bit(addr, bit_i)

    steps, edges, stop_ps = _cycle_stimulus_reduced(
        red, cycles, period_ps=period_ps, clk_ramp_ps=clk_ramp_ps, sig_ramp_ps=sig_ramp_ps
    )
    body = _render_reduced_body(
        red, c_obj, steps, init_cells, load_ff=load_ff, clk_ramp_ps=clk_ramp_ps, sig_ramp_ps=sig_ramp_ps
    )
    wwl_watch = sorted(
        {
            _wwl_col_node(red, inst, s)
            for inst in ("xbit0", "xbit_far")
            for s in red.active_slots
        }
    )
    watch = [
        "clk",
        f"dout_{red.bit0}",
        f"dout_{red.bit_far}",
        "i(v_vdd_periph)",
        "i(v_vdd_col)",
        *wwl_watch,
        *(
            f"xm.{inst}.xcell_{k}_{s}.{n}"
            for inst in ("xbit0", "xbit_far")
            for s in red.active_slots
            for k in range(MUX_ROWS)
            for n in ("q", "qb")
        ),
    ]
    w = _run_transient_deck(
        deck_body=body,
        models=red.models,
        corner=c_obj,
        osdi=osdi,
        out=out,
        watch=watch,
        stop_ps=stop_ps,
        max_step_ps=2.0,
        timeout_s=timeout_s,
        tag="red_cycles",
    )

    vdd = c_obj.vdd
    p_periph = -w.traces["i(v_vdd_periph)"] * vdd
    p_col = -w.traces["i(v_vdd_col)"] * vdd

    mem = {
        (inst, s, k): init_cells[(inst, s, k)]
        for inst in ("xbit0", "xbit_far")
        for s in red.active_slots
        for k in range(MUX_ROWS)
    }
    clk_q_ps: list[float] = []
    write_margins_ps: list[float] = []
    cycle_energies_pj: list[float] = []
    cycle_energies_total_pj: list[float] = []
    read_ok = True
    write_ok = True

    for n, cyc in enumerate(cycles):
        edge = edges[n]
        t_clk50 = w.crossing("clk", edge - 5.0, edge + clk_ramp_ps + 10.0, rising=True) or (
            edge + 0.5 * clk_ramp_ps
        )
        end = edge + period_ps - 20.0
        # Energy over [edge - 20p, edge + period_ps - 20p]
        e_p_dyn = _integrate_window_pj(w.time_ps, p_periph, edge - 20.0, end, subtract_quiet=True)
        e_c_dyn = _integrate_window_pj(w.time_ps, p_col, edge - 20.0, end, subtract_quiet=True)
        cycle_energies_pj.append(e_p_dyn + (spec.bits / 2.0) * e_c_dyn)
        e_p_tot = _integrate_window_pj(w.time_ps, p_periph, edge - 20.0, end, subtract_quiet=False)
        e_c_tot = _integrate_window_pj(w.time_ps, p_col, edge - 20.0, end, subtract_quiet=False)
        cycle_energies_total_pj.append(e_p_tot + (spec.bits / 2.0) * e_c_tot)

        if cyc.read is not None and cyc.read != cyc.write:
            s_r, k_r = cyc.read >> 2, cyc.read & 3
            for inst, bit_i in (("xbit0", red.bit0), ("xbit_far", red.bit_far)):
                exp = mem[(inst, s_r, k_r)]
                got = int(w.at(f"dout_{bit_i}", end) > vdd / 2.0)
                if got != exp:
                    read_ok = False
                for rising in (True, False):
                    hit = w.crossing(f"dout_{bit_i}", t_clk50, end, rising=rising)
                    if hit is not None:
                        clk_q_ps.append(hit - t_clk50)
        if cyc.write is not None:
            s_w, k_w = cyc.write >> 2, cyc.write & 3
            for inst, bit_i in (("xbit0", red.bit0), ("xbit_far", red.bit_far)):
                want = (cyc.data >> bit_i) & 1
                mem[(inst, s_w, k_w)] = want
                q_end = w.at(f"xm.{inst}.xcell_{k_w}_{s_w}.q", end)
                qb_end = w.at(f"xm.{inst}.xcell_{k_w}_{s_w}.qb", end)
                if int(q_end > qb_end) != want:
                    write_ok = False
                wwl_net = _wwl_col_node(red, inst, s_w)
                wl_rise = w.crossing(wwl_net, t_clk50, end, rising=True)
                wl_fall = (
                    w.crossing(wwl_net, wl_rise, end, rising=False) if wl_rise is not None else None
                )
                diff = (
                    w.traces[f"xm.{inst}.xcell_{k_w}_{s_w}.q"]
                    - w.traces[f"xm.{inst}.xcell_{k_w}_{s_w}.qb"]
                )
                flips = w.zero_crossings(diff, t_clk50, end)
                if len(flips) and wl_fall is not None:
                    write_margins_ps.append(float(wl_fall - flips[-1]))

    return {
        "passed": read_ok and write_ok,
        "clk_q_max_ps": max(clk_q_ps) if clk_q_ps else None,
        "clk_q_all_ps": clk_q_ps,
        "min_write_margin_ps": min(write_margins_ps) if write_margins_ps else None,
        "cycle_energies_pj": cycle_energies_pj,
        "cycle_energies_total_pj": cycle_energies_total_pj,
        "reduced_devices": red.reduced_devices,
        "full_devices": red.full_devices,
    }


def run_full_reference_cycles(
    spec: MacroSpec,
    corner: str | RomCorner,
    osdi: Path,
    out: Path,
    cycles: Sequence[Cycle],
    *,
    period_ps: float = 1500.0,
    load_ff: float = 2.0,
    clk_ramp_ps: float = 20.0,
    sig_ramp_ps: float = 20.0,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run unreduced ``full_macro_cdl`` (``macro_bench`` lumped model, ``gdstk``-free) for accuracy checks."""
    c_obj = resolve_corner(corner)[1] if isinstance(corner, str) else corner
    netlist, models = _cdl_to_osdi(full_macro_cdl(spec))
    vdd = c_obj.vdd
    pins = macro_pins(spec)
    wire = bitline_ff(spec.column)
    a = spec.address_bits

    steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0)],
        "web": [(0.0, 1)],
        "reb": [(0.0, 1)],
        **{f"waddr_{k}": [(0.0, 0)] for k in range(a)},
        **{f"raddr_{k}": [(0.0, 0)] for k in range(a)},
        **{f"din_{b}": [(0.0, 0)] for b in range(spec.bits)},
    }
    edges: list[float] = []
    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        edges.append(edge)
        steps["clk"] += [(edge, 1), (edge + period_ps / 2.0, 0)]
        t_setup = max(0.0, edge - min(period_ps / 2.0, 350.0))
        steps["web"].append((t_setup, 0 if cyc.write is not None else 1))
        steps["reb"].append((t_setup, 0 if cyc.read is not None else 1))
        if cyc.write is not None:
            for k in range(a):
                steps[f"waddr_{k}"].append((t_setup, (cyc.write >> k) & 1))
            for b in range(spec.bits):
                steps[f"din_{b}"].append((t_setup, (cyc.data >> b) & 1))
        if cyc.read is not None:
            for k in range(a):
                steps[f"raddr_{k}"].append((t_setup, (cyc.read >> k) & 1))
    end_edge = (len(cycles) + 1) * period_ps
    steps["web"].append((max(0.0, end_edge - min(period_ps / 2.0, 350.0)), 1))
    steps["reb"].append((max(0.0, end_edge - min(period_ps / 2.0, 350.0)), 1))
    stop_ps = end_edge + max(0.25 * period_ps, 150.0)

    inst_terms = " ".join("vdd" if p == "VDD" else "0" if p == "VSS" else _node(p) for p in pins)
    body = [
        netlist,
        f"Vsupply vdd 0 {vdd:g}",
        f"Xm {inst_terms} {spec.name}",
        *(f"CDOUT{b} dout_{b} 0 {load_ff:g}f" for b in range(spec.bits)),
        f"CRBLR xm.rblr 0 {wire + REPLICA_ROUTE_UM * spec.model.wire_cap_fF_per_um:.4f}f",
    ]
    for pin, pts in steps.items():
        ramp = clk_ramp_ps if pin == "clk" else sig_ramp_ps
        body.append(f"V_{pin} {pin} 0 {_pwl_ps(pts, vdd, ramp)}")
    for b in range(spec.bits):
        for pfx in ("wbl", "wbln", "rbl", "rbln"):
            for k in range(MUX_ROWS):
                body.append(f"C{pfx}{b}_{k} xm.xbit{b}.{pfx}_{k} 0 {wire:.4f}f")
    for pfx in ("wbl", "wbln", "rbl", "rbln"):
        for k in range(MUX_ROWS):
            if (pfx, k) != ("rbl", REPLICA_ROW):
                body.append(f"C{pfx}r_{k} xm.xreplica.{pfx}_{k} 0 {wire:.4f}f")
    for half, bits_r in spec.halves.items():
        cols = len(bits_r) + (half == "U")
        wl_ff = cols * COLUMN_UM * spec.model.wire_cap_fF_per_um
        for i in range(spec.wordlines):
            for wl in ("wwl", "rwl"):
                net = f"{wl}{half.lower()}_{i}"
                body.append(f"C{net} xm.{net} 0 {wl_ff:.4f}f")
    for addr in range(spec.words):
        for b in range(spec.bits):
            val = initial_bit(addr, b)
            body.append(f".ic v(xm.xbit{b}.xcell_{addr & 3}_{addr >> 2}.qb)={(1 - val) * vdd:g}")
    for addr in range(spec.words):
        if (addr & 3) != REPLICA_ROW:
            body.append(f".ic v(xm.xreplica.xcell_{addr & 3}_{addr >> 2}.qb)=0")
    for net, lvl in idle_state(spec).items():
        body.append(f".ic v({net})={lvl * vdd:g}")

    used_wls = sorted({c.write >> 2 for c in cycles if c.write is not None})
    used_w_addrs = sorted({c.write for c in cycles if c.write is not None})
    watch = [
        "clk",
        "i(vsupply)",
        *(f"dout_{b}" for b in range(spec.bits)),
        *(f"xm.wwl{h.lower()}_{i}" for h in spec.halves for i in used_wls),
        *(
            f"xm.xbit{b}.xcell_{addr & 3}_{addr >> 2}.{n}"
            for addr in used_w_addrs
            for b in range(spec.bits)
            for n in ("q", "qb")
        ),
    ]
    w = _run_transient_deck(
        deck_body=body,
        models=models,
        corner=c_obj,
        osdi=osdi,
        out=out,
        watch=watch,
        stop_ps=stop_ps,
        max_step_ps=2.0,
        timeout_s=timeout_s,
        tag="full_cycles",
    )

    p_tot = -w.traces["i(vsupply)"] * vdd
    mem = {(addr, b): initial_bit(addr, b) for addr in range(spec.words) for b in range(spec.bits)}
    clk_q_ps: list[float] = []
    write_margins_ps: list[float] = []
    cycle_energies_pj: list[float] = []
    cycle_energies_total_pj: list[float] = []
    read_ok = True
    write_ok = True

    for n, cyc in enumerate(cycles):
        edge = edges[n]
        t_clk50 = w.crossing("clk", edge - 5.0, edge + clk_ramp_ps + 10.0, rising=True) or (
            edge + 0.5 * clk_ramp_ps
        )
        end = edge + period_ps - 20.0
        cycle_energies_pj.append(_integrate_window_pj(w.time_ps, p_tot, edge - 20.0, end, subtract_quiet=True))
        cycle_energies_total_pj.append(_integrate_window_pj(w.time_ps, p_tot, edge - 20.0, end, subtract_quiet=False))
        if cyc.read is not None and cyc.read != cyc.write:
            for b in range(spec.bits):
                exp = mem[(cyc.read, b)]
                got = int(w.at(f"dout_{b}", end) > vdd / 2.0)
                if got != exp:
                    read_ok = False
                for rising in (True, False):
                    hit = w.crossing(f"dout_{b}", t_clk50, end, rising=rising)
                    if hit is not None:
                        clk_q_ps.append(hit - t_clk50)
        if cyc.write is not None:
            s_w, k_w = cyc.write >> 2, cyc.write & 3
            for b in range(spec.bits):
                want = (cyc.data >> b) & 1
                mem[(cyc.write, b)] = want
                q_end = w.at(f"xm.xbit{b}.xcell_{k_w}_{s_w}.q", end)
                qb_end = w.at(f"xm.xbit{b}.xcell_{k_w}_{s_w}.qb", end)
                if int(q_end > qb_end) != want:
                    write_ok = False
                wwl_net = f"xm.wwl{spec.half_of(b).lower()}_{s_w}"
                wl_rise = w.crossing(wwl_net, t_clk50, end, rising=True)
                wl_fall = (
                    w.crossing(wwl_net, wl_rise, end, rising=False) if wl_rise is not None else None
                )
                diff = (
                    w.traces[f"xm.xbit{b}.xcell_{k_w}_{s_w}.q"]
                    - w.traces[f"xm.xbit{b}.xcell_{k_w}_{s_w}.qb"]
                )
                flips = w.zero_crossings(diff, t_clk50, end)
                if len(flips) and wl_fall is not None:
                    write_margins_ps.append(float(wl_fall - flips[-1]))

    return {
        "passed": read_ok and write_ok,
        "clk_q_max_ps": max(clk_q_ps) if clk_q_ps else None,
        "clk_q_all_ps": clk_q_ps,
        "min_write_margin_ps": min(write_margins_ps) if write_margins_ps else None,
        "cycle_energies_pj": cycle_energies_pj,
        "cycle_energies_total_pj": cycle_energies_total_pj,
    }


# ── 1. 2D (3 Slews x 4 Loads) CLK -> DOUT Delay & 20-80% Slew ─────────────────


def _init_cells_standard(red: ReducedNetlist) -> dict[tuple[str, int, int], int]:
    """Deterministic complementary initial cell values on active slots.

    - ``addr_r0 = 0`` (slot 0, row 0 — worst-case M4 RBL RC):
      ``Xbit_far = 1``, ``Xbit0 = 0``.
    - ``addr_r1 = 1`` (slot 0, row 1 — worst-case M4 RBL RC):
      ``Xbit_far = 0``, ``Xbit0 = 1``.
    - ``addr_w0 = (W-1)*4 + 2`` (slot W-1, row 2 — worst-case M2 WBL RC):
      ``Xbit_far = 0``, ``Xbit0 = 1``.
    - ``addr_w1 = (W-1)*4 + 3`` (slot W-1, row 3):
      ``Xbit_far = 1``, ``Xbit0 = 0``.
    """
    cells: dict[tuple[str, int, int], int] = {}
    for slot_i in red.active_slots:
        for k in range(MUX_ROWS):
            # Alternating pattern: (slot 0, row 0) -> xbit0=0, xbit_far=1;
            # (slot 0, row 1) -> xbit0=1, xbit_far=0.
            far_val = 1 if (slot_i + k) % 2 == 0 else 0
            cells[("xbit_far", slot_i, k)] = far_val
            cells[("xbit0", slot_i, k)] = 1 - far_val
    # Force known values on the standard test addresses when those slots are active.
    active_set = set(red.active_slots)
    if 0 in active_set:
        cells[("xbit_far", 0, 0)] = 1
        cells[("xbit0", 0, 0)] = 0
        cells[("xbit_far", 0, 1)] = 0
        cells[("xbit0", 0, 1)] = 1
    w_slot = red.spec.wordlines - 1
    if w_slot in active_set:
        cells[("xbit_far", w_slot, 2)] = 0
        cells[("xbit0", w_slot, 2)] = 1
        cells[("xbit_far", w_slot, 3)] = 1
        cells[("xbit0", w_slot, 3)] = 0
    return cells


def _data_word(red: ReducedNetlist, bit0_val: int, bit_far_val: int) -> int:
    return ((bit0_val & 1) << red.bit0) | ((bit_far_val & 1) << red.bit_far)


def measure_2d_delay_slew(
    red: ReducedNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    slews_ps: Sequence[float] = INDEX_SLEWS_PS,
    loads_ff: Sequence[float] = INDEX_LOADS_FF,
    jobs: int = 6,
    timeout_s: float = 600.0,
    _pool: ThreadPoolExecutor | None = None,
) -> dict[str, Any]:
    """Measure 2D ``(len(slews_ps) x len(loads_ff))`` ``CLK -> DOUT`` delay & 20-80% slew on ``Xbit_far``.

    Executes 2 simultaneous Read+Write cycles on distinct addresses (slot 0 read
    with worst-case M4 RBL RC + slot ``wordlines-1`` write with worst-case M2
    WBL RC), measuring both ``0->1`` and ``1->0`` ``DOUT`` transitions on
    ``Xbit_far`` and verifying write-cell-flip correctness.
    """
    if corner.name == "slow":
        period_ps = 1550.0 if red.spec.bits >= 16 else 1350.0
    elif corner.name == "typical":
        period_ps = 1050.0 if red.spec.bits >= 16 else 950.0
    else:
        period_ps = 900.0 if red.spec.bits >= 16 else 800.0
    period_ps *= _bench_stretch(red.spec, corner.name)
    w_addr = (red.spec.wordlines - 1) * MUX_ROWS + 2
    # Cycle 0: read addr 0 (Xbit_far: 0->1) + write w_addr (flip Xbit_far 0->1, Xbit0 1->0).
    # Cycle 1: read addr 1 (Xbit_far: 1->0) + write w_addr (flip Xbit_far 1->0, Xbit0 0->1).
    cycles = (
        Cycle(write=w_addr, data=_data_word(red, 0, 1), read=0),
        Cycle(write=w_addr, data=_data_word(red, 1, 0), read=1),
    )
    init_cells = _init_cells_standard(red)
    dout_far = f"dout_{red.bit_far}"
    dout_0 = f"dout_{red.bit0}"
    w_slot = red.spec.wordlines - 1
    wwl_far = _wwl_col_node(red, "xbit_far", w_slot)

    def _run_pt(pt: tuple[int, int, float, float]) -> tuple[int, int, float, float, float, float, float]:
        si, li, slew_20_80, load_c = pt
        clk_ramp_ps = slew_20_80 / 0.6  # 0-100% linear PWL ramp so 20-80% == slew_20_80
        sig_ramp_ps = 20.0
        steps, edges, _ = _cycle_stimulus_reduced(
            red,
            cycles,
            period_ps=period_ps,
            first_edge_ps=max(140.0, clk_ramp_ps + 60.0),
            clk_ramp_ps=clk_ramp_ps,
            sig_ramp_ps=sig_ramp_ps,
        )
        stop_ps = edges[1] + 0.90 * period_ps
        body = _render_reduced_body(
            red, corner, steps, init_cells, load_ff=load_c, clk_ramp_ps=clk_ramp_ps, sig_ramp_ps=sig_ramp_ps
        )
        watch = [
            "clk",
            dout_far,
            dout_0,
            wwl_far,
            f"xm.xbit_far.xcell_2_{w_slot}.q",
            f"xm.xbit_far.xcell_2_{w_slot}.qb",
        ]
        w = _run_transient_deck(
            deck_body=body,
            models=red.models,
            corner=corner,
            osdi=osdi,
            out=out / f"s{si}_l{li}",
            watch=watch,
            stop_ps=stop_ps,
            max_step_ps=4.0,
            timeout_s=timeout_s,
            tag=f"dly_s{si}_l{li}",
        )
        vdd = corner.vdd
        # Cycle 0: rising DOUT_far (0 -> 1)
        e0 = edges[0]
        c0_end = edges[1] - 10.0
        clk0 = w.crossing("clk", e0 - 5.0, e0 + clk_ramp_ps + 20.0, rising=True, level_frac=0.5)
        r50 = w.crossing(dout_far, e0, c0_end, rising=True, level_frac=0.5)
        r20 = w.crossing(dout_far, e0, c0_end, rising=True, level_frac=0.2)
        r80 = w.crossing(dout_far, e0, c0_end, rising=True, level_frac=0.8)
        if None in (clk0, r50, r20, r80):
            raise RuntimeError(f"2D delay rise missing crossing at s={slew_20_80}, C={load_c}")
        if w.at(dout_far, c0_end) < 0.8 * vdd:
            raise RuntimeError(f"Cycle 0 read 1 failed on {dout_far} at s={slew_20_80}, C={load_c}")
        if w.at(f"xm.xbit_far.xcell_2_{w_slot}.q", c0_end) <= w.at(f"xm.xbit_far.xcell_2_{w_slot}.qb", c0_end):
            raise RuntimeError(f"Cycle 0 simultaneous write 1 failed at s={slew_20_80}, C={load_c}")

        # Cycle 1: falling DOUT_far (1 -> 0)
        e1 = edges[1]
        c1_end = stop_ps - 10.0
        clk1 = w.crossing("clk", e1 - 5.0, e1 + clk_ramp_ps + 20.0, rising=True, level_frac=0.5)
        f50 = w.crossing(dout_far, e1, c1_end, rising=False, level_frac=0.5)
        f80 = w.crossing(dout_far, e1, c1_end, rising=False, level_frac=0.8)
        f20 = w.crossing(dout_far, e1, c1_end, rising=False, level_frac=0.2)
        if None in (clk1, f50, f80, f20):
            raise RuntimeError(f"2D delay fall missing crossing at s={slew_20_80}, C={load_c}")
        if w.at(dout_far, c1_end) > 0.2 * vdd:
            raise RuntimeError(f"Cycle 1 read 0 failed on {dout_far} at s={slew_20_80}, C={load_c}")
        if w.at(f"xm.xbit_far.xcell_2_{w_slot}.q", c1_end) >= w.at(f"xm.xbit_far.xcell_2_{w_slot}.qb", c1_end):
            raise RuntimeError(f"Cycle 1 simultaneous write 0 failed at s={slew_20_80}, C={load_c}")

        # Write margin on Cycle 0
        wl_r = w.crossing(wwl_far, e0, c0_end, rising=True)
        wl_f = w.crossing(wwl_far, wl_r, c0_end, rising=False) if wl_r is not None else None
        diff = w.traces[f"xm.xbit_far.xcell_2_{w_slot}.q"] - w.traces[f"xm.xbit_far.xcell_2_{w_slot}.qb"]
        flips = w.zero_crossings(diff, e0, c0_end)
        w_margin = float(wl_f - flips[-1]) if (wl_f is not None and len(flips)) else 0.0

        return (
            si,
            li,
            round(float(r50 - clk0), 2),
            round(float(f50 - clk1), 2),
            round(float(abs(r80 - r20)), 2),
            round(float(abs(f20 - f80)), 2),
            round(w_margin, 2),
        )

    pts = [
        (si, li, float(s), float(ld))
        for si, s in enumerate(slews_ps)
        for li, ld in enumerate(loads_ff)
    ]
    if _pool is not None:
        results = [f.result() for f in [_pool.submit(_run_pt, p) for p in pts]]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(pts))) as pool:
            results = list(pool.map(_run_pt, pts))

    ns, nl = len(slews_ps), len(loads_ff)
    cq_r = [[0.0] * nl for _ in range(ns)]
    cq_f = [[0.0] * nl for _ in range(ns)]
    sl_r = [[0.0] * nl for _ in range(ns)]
    sl_f = [[0.0] * nl for _ in range(ns)]
    margins: list[float] = []
    for si, li, dr, df, sr, sf, wm in results:
        cq_r[si][li] = dr
        cq_f[si][li] = df
        sl_r[si][li] = sr
        sl_f[si][li] = sf
        margins.append(wm)

    return {
        "clk_q_rise": tuple(tuple(row) for row in cq_r),
        "clk_q_fall": tuple(tuple(row) for row in cq_f),
        "slew_rise": tuple(tuple(row) for row in sl_r),
        "slew_fall": tuple(tuple(row) for row in sl_f),
        "min_write_margin_ps": min(margins),
    }


# ── 2. Input Pin Capacitances (Charge Integral) ───────────────────────────────


def measure_input_caps(
    red: ReducedNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    timeout_s: float = 300.0,
) -> dict[str, float]:
    """Measure input pin capacitances (fF) via ``integral(I_pin dt) / Vdd``.

    Sweeps each input class (``CLK``, ``WEB``, ``REB``, ``WADDR``, ``RADDR``,
    ``DIN``) sequentially in one short transient so every class sees its real
    BSIM-CMG transparent-latch / Miller-loaded gate + M4 pin-bar capacitance.
    """
    ramp_ps = 25.0
    a = red.spec.address_bits
    din_pin = f"din_{red.bit_far}"
    # Staggered rise+fall pulses while CLK=0 (all latches transparent); then CLK pulse
    # with WEB=0, REB=0 (capturing active CLKB Miller load on CLK).
    steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0), (1300.0, 1), (1550.0, 0)],
        "web": [(0.0, 1), (100.0, 0), (220.0, 1), (1200.0, 0)],
        "reb": [(0.0, 1), (340.0, 0), (460.0, 1), (1200.0, 0)],
        "waddr_0": [(0.0, 0), (580.0, 1), (700.0, 0)],
        "raddr_0": [(0.0, 0), (820.0, 1), (940.0, 0)],
        din_pin: [(0.0, 0), (1040.0, 1), (1140.0, 0)],
        **{f"waddr_{k}": [(0.0, 0)] for k in range(1, a)},
        **{f"raddr_{k}": [(0.0, 0)] for k in range(1, a)},
        f"din_{red.bit0}": [(0.0, 0)],
    }
    init_cells = _init_cells_standard(red)
    body = _render_reduced_body(
        red, corner, steps, init_cells, load_ff=2.0, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps
    )
    pin_map = {
        "WEB": ("web", (100.0, False), (220.0, True)),
        "REB": ("reb", (340.0, False), (460.0, True)),
        "WADDR": ("waddr_0", (580.0, True), (700.0, False)),
        "RADDR": ("raddr_0", (820.0, True), (940.0, False)),
        "DIN": (din_pin, (1040.0, True), (1140.0, False)),
        "CLK": ("clk", (1300.0, True), (1550.0, False)),
    }
    watch = [f"i(v_{pin})" for pin, _, _ in pin_map.values()]
    w = _run_transient_deck(
        deck_body=body,
        models=red.models,
        corner=corner,
        osdi=osdi,
        out=out,
        watch=watch,
        stop_ps=1720.0,
        max_step_ps=2.5,
        timeout_s=timeout_s,
        tag="input_caps",
    )

    def _edge_cap_ff(src_vec: str, t_start: float, rising: bool) -> float:
        t0 = max(0.0, t_start - 5.0)
        t1 = min(float(w.time_ps[-1]), t_start + ramp_ps + 55.0)
        t = w.time_ps
        # In SPICE, current leaving V_pin(+) into the circuit is -I(V_pin).
        i_in = -w.traces[src_vec] if rising else w.traces[src_vec]
        inside = (t > t0) & (t < t1)
        ts = np.concatenate(([t0], t[inside], [t1]))
        is_ = np.concatenate(
            ([float(np.interp(t0, t, i_in))], i_in[inside], [float(np.interp(t1, t, i_in))])
        )
        # Subtract tiny residual DC baseline from last 10% of window.
        tail = ts >= (t1 - 8.0)
        i_dc = float(np.median(is_[tail])) if np.any(tail) else 0.0
        # I (A) * dt (ps) = pC; pC / V * 1000 = fF.
        q_pc = float(np.trapezoid(is_ - i_dc, ts))
        return max(0.0, q_pc / corner.vdd * 1000.0)

    caps: dict[str, float] = {}
    for cls_name, (pin, (t_a, r_a), (t_b, r_b)) in pin_map.items():
        vec = f"i(v_{pin})"
        c_a = _edge_cap_ff(vec, t_a, r_a)
        c_b = _edge_cap_ff(vec, t_b, r_b)
        caps[cls_name] = round(max(0.05, 0.5 * (c_a + c_b)), 3)
    return caps


# ── 3. Bracketed Setup & Hold Sweeps (All 5 Input Classes, Rise & Fall) ──────


def _search_pair(
    eval_pair: Callable[[Sequence[float]], Sequence[tuple[bool, bool]]],
    low: float,
    high: float,
    *,
    points: int = 4,
    resolution: float = 5.0,
    max_high: float | None = None,
) -> tuple[float, float]:
    """Simultaneously bisect two independent monotonic limits sharing one SPICE deck."""
    lo_a, hi_a = low, high
    lo_b, hi_b = low, high
    # Phase 1: joint parallel bisection while brackets overlap significantly.
    while (hi_a - lo_a > resolution) and (hi_b - lo_b > resolution):
        lo = min(lo_a, lo_b)
        hi = max(hi_a, hi_b)
        step = (hi - lo) / (points + 1)
        values = [lo + step * (i + 1) for i in range(points)]
        res = list(eval_pair(values))
        for idx, (lo_cur, hi_cur) in enumerate(((lo_a, hi_a), (lo_b, hi_b))):
            flags = [r[idx] for r in res]
            failed = [v for v, ok in zip(values, flags, strict=True) if not ok]
            if failed:
                lo_cur = max(lo_cur, max(failed))
            passed = [v for v, ok in zip(values, flags, strict=True) if ok and v > lo_cur]
            if passed:
                hi_cur = min(hi_cur, min(passed))
            elif not any(flags) and max_high is not None and hi_cur < max_high:
                hi_cur = min(max_high, hi_cur + max(hi_cur - lo_cur, 100.0))
            if idx == 0:
                lo_a, hi_a = lo_cur, hi_cur
            else:
                lo_b, hi_b = lo_cur, hi_cur
        # If the two brackets have separated cleanly, finish each independently.
        if hi_a <= lo_b or hi_b <= lo_a:
            break
    if hi_a - lo_a > resolution:
        hi_a = _search_limit(
            lambda vs: [r[0] for r in eval_pair(vs)],
            lo_a,
            hi_a,
            points=points,
            resolution=resolution,
            max_high=max_high,
        )
    if hi_b - lo_b > resolution:
        hi_b = _search_limit(
            lambda vs: [r[1] for r in eval_pair(vs)],
            lo_b,
            hi_b,
            points=points,
            resolution=resolution,
            max_high=max_high,
        )
    return hi_a, hi_b


def measure_setup_hold(
    red: ReducedNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    resolution: float = 5.0,
    jobs: int = 6,
    timeout_s: float = 300.0,
    _pool: ThreadPoolExecutor | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Measure setup & hold times (ps) per input class across rise & fall directions.

    Packs rise + fall into 2-cycle transients and co-simulates the independent
    dual ports (``WEB``+``REB``, ``WADDR``+``RADDR``) while tracking each pin's
    pass/fail bracket independently, giving ~4x fewer ngspice runs with zero
    crosstalk or accuracy loss:
    - ``WEB``, ``REB`` (latched directly on ``CLK`` in ``E_``, checking both
      enable-firing ``1->0`` and disable-blocking ``0->1``);
    - ``WADDR`` (latched on ``wlck`` + rank/wordline decode);
    - ``RADDR`` (latched on ``rlck`` + rank/wordline decode);
    - ``DIN`` (latched on ``wlck`` + write-driver capture on ``Xbit_far``).
    """
    vdd = corner.vdd
    ramp_ps = 20.0
    stretch = _bench_stretch(red.spec, corner.name)
    cyc_p = stretch * (1100.0 if corner.name == "slow" else (740.0 if corner.name == "typical" else 620.0))
    clk_high = 0.45 * cyc_p
    # The address and DIN latches close on their port's LCK, which a wider
    # control end delays: their hold searches start and may reach further.
    latch_hold_hi, hold_max = 60.0 * stretch, 140.0 * stretch
    a = red.spec.address_bits
    addr_msb = a - 1
    w_slot_msb = (1 << (addr_msb - 2)) if addr_msb >= 2 else 0

    sh_red_1 = reduced_macro_netlist(red.spec, active_slots=(0,), wire_model=red.wire_model)
    sh_init_1 = _init_cells_standard(sh_red_1)
    sh_slots_2 = tuple(sorted({0, w_slot_msb}))
    sh_red_2 = (
        sh_red_1
        if sh_slots_2 == (0,)
        else reduced_macro_netlist(red.spec, active_slots=sh_slots_2, wire_model=red.wire_model)
    )
    sh_init_2 = _init_cells_standard(sh_red_2)

    def _two_cycle_steps(e0: float) -> tuple[dict[str, list[tuple[float, int]]], float, float]:
        e1 = e0 + cyc_p
        stop_ps = e1 + cyc_p
        steps: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0), (e0, 1), (e0 + clk_high, 0), (e1, 1), (e1 + clk_high, 0)],
            "web": [(0.0, 1)],
            "reb": [(0.0, 1)],
            **{f"waddr_{k}": [(0.0, 0)] for k in range(a)},
            **{f"raddr_{k}": [(0.0, 0)] for k in range(a)},
            f"din_{sh_red_1.bit0}": [(0.0, 0)],
            f"din_{sh_red_1.bit_far}": [(0.0, 0)],
        }
        return steps, e1, stop_ps

    def _run_sh_sim(
        tag: str,
        steps: Mapping[str, Sequence[tuple[float, int]]],
        watch: Sequence[str],
        *,
        use_red: ReducedNetlist,
        use_init: Mapping[tuple[str, int, int], int],
        stop_ps: float,
    ) -> _Waveforms:
        body = _render_reduced_body(
            use_red, corner, steps, use_init, load_ff=2.0, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps
        )
        return _run_transient_deck(
            deck_body=body,
            models=use_red.models,
            corner=corner,
            osdi=osdi,
            out=out / tag,
            watch=watch,
            stop_ps=stop_ps,
            max_step_ps=4.0,
            timeout_s=timeout_s,
            tag=tag,
        )

    def _eval_batch(fn: Callable[[int, float], Any], values: Sequence[float]) -> list[Any]:
        items = list(enumerate(values))
        if _pool is not None:
            return [f.result() for f in [_pool.submit(fn, i, v) for i, v in items]]
        with ThreadPoolExecutor(max_workers=min(jobs, len(items))) as pool:
            return list(pool.map(lambda iv: fn(iv[0], iv[1]), items))

    # Nominal reference delays for 15% delay-pushout setup criterion (1-cycle sim).
    nom_e0 = 140.0
    nom_stop = nom_e0 + cyc_p
    nom_steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0), (nom_e0, 1), (nom_e0 + clk_high, 0)],
        "web": [(0.0, 0)],
        "reb": [(0.0, 0)],
        **{f"waddr_{k}": [(0.0, 0)] for k in range(a)},
        **{f"raddr_{k}": [(0.0, 0)] for k in range(a)},
        f"din_{sh_red_2.bit0}": [(0.0, 0)],
        f"din_{sh_red_2.bit_far}": [(0.0, 0)],
    }
    nom_w = _run_sh_sim(
        "nom",
        nom_steps,
        ["clk", "xm.wprechn", "xm.rprechn", "xm.wwlu_0", "xm.rwlu_0"],
        use_red=sh_red_2,
        use_init=sh_init_2,
        stop_ps=nom_stop,
    )
    nom_c50 = nom_w.crossing("clk", nom_e0 - 5.0, nom_e0 + ramp_ps + 10.0, rising=True) or (nom_e0 + 0.5 * ramp_ps)
    nom_wpre = (nom_w.crossing("xm.wprechn", nom_c50, nom_stop, rising=True) or (nom_c50 + 80.0)) - nom_c50
    nom_rpre = (nom_w.crossing("xm.rprechn", nom_c50, nom_stop, rising=True) or (nom_c50 + 80.0)) - nom_c50
    nom_wwl = (nom_w.crossing("xm.wwlu_0", nom_c50, nom_stop, rising=True) or (nom_c50 + 130.0)) - nom_c50
    nom_rwl = (nom_w.crossing("xm.rwlu_0", nom_c50, nom_stop, rising=True) or (nom_c50 + 120.0)) - nom_c50

    # ── 1. Enable setup & hold (WEB + REB co-simulated, 2 cycles = rise + fall) ─
    def _en_setup() -> tuple[float, float]:
        it = [0]
        e0 = 190.0

        def _chk(idx: int, t_su: float) -> tuple[bool, bool]:
            t0 = e0 - t_su
            if t0 < 5.0:
                return False, False
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t1 = e1 - t_su
            # C0: WEB 1->0 (enable), REB 0->1 (disable); C1: WEB 0->1 (disable), REB 1->0 (enable).
            steps["web"] = [(0.0, 1), (t0, 0), (t1, 1)]
            steps["reb"] = [(0.0, 0), (t0, 1), (t1, 0)]
            w = _run_sh_sim(
                f"en_su_{it[0]}_{idx}",
                steps,
                ["clk", "xm.webl", "xm.rebl", "xm.wprechn", "xm.rprechn"],
                use_red=sh_red_1,
                use_init=sh_init_1,
                stop_ps=stop_ps,
            )
            c0 = w.crossing("clk", e0 - 5.0, e0 + ramp_ps + 10.0, rising=True) or (e0 + 0.5 * ramp_ps)
            c1 = w.crossing("clk", e1 - 5.0, e1 + ramp_ps + 10.0, rising=True) or (e1 + 0.5 * ramp_ps)
            m0 = (w.time_ps >= e0) & (w.time_ps <= e1 - 10.0)
            m1 = (w.time_ps >= e1) & (w.time_ps <= stop_ps)
            w_r = w.crossing("xm.wprechn", c0, e1 - 10.0, rising=True)
            ok_web = (
                w_r is not None
                and (w_r - c0) <= nom_wpre * 1.15 + 5.0
                and w.at("xm.webl", e0 + 0.5 * clk_high) <= 0.2 * vdd
                and w.at("xm.webl", e1 + 0.5 * clk_high) >= 0.8 * vdd
                and float(np.max(w.traces["xm.wprechn"][m1])) <= 0.2 * vdd
            )
            r_r = w.crossing("xm.rprechn", c1, stop_ps, rising=True)
            ok_reb = (
                r_r is not None
                and (r_r - c1) <= nom_rpre * 1.15 + 5.0
                and w.at("xm.rebl", e0 + 0.5 * clk_high) >= 0.8 * vdd
                and float(np.max(w.traces["xm.rprechn"][m0])) <= 0.2 * vdd
                and w.at("xm.rebl", e1 + 0.5 * clk_high) <= 0.2 * vdd
            )
            return ok_web, ok_reb

        def _batch(vs: Sequence[float]) -> Sequence[tuple[bool, bool]]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        w_su, r_su = _search_pair(_batch, -10.0, 90.0, points=4, resolution=resolution, max_high=160.0)
        return round(max(0.0, w_su), 2), round(max(0.0, r_su), 2)

    def _en_hold() -> tuple[float, float]:
        it = [0]
        e0 = 120.0

        def _chk(idx: int, t_ho: float) -> tuple[bool, bool]:
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t0 = e0 + t_ho
            t1 = e1 + t_ho
            # C0: WEB 0->1 (must enable), REB 1->0 (must disable); C1: WEB 1->0 (disable), REB 0->1 (enable).
            steps["web"] = [(0.0, 0), (t0, 1), (t1, 0)]
            steps["reb"] = [(0.0, 1), (t0, 0), (t1, 1)]
            w = _run_sh_sim(
                f"en_ho_{it[0]}_{idx}",
                steps,
                ["xm.webl", "xm.rebl", "xm.wprechn", "xm.rprechn"],
                use_red=sh_red_1,
                use_init=sh_init_1,
                stop_ps=stop_ps,
            )
            m0 = (w.time_ps >= e0) & (w.time_ps <= e1 - 10.0)
            m1 = (w.time_ps >= e1) & (w.time_ps <= stop_ps)
            ok_web = (
                w.at("xm.webl", e0 + 0.5 * clk_high) <= 0.2 * vdd
                and float(np.max(w.traces["xm.wprechn"][m0])) >= 0.8 * vdd
                and w.at("xm.webl", e1 + 0.5 * clk_high) >= 0.8 * vdd
                and float(np.max(w.traces["xm.wprechn"][m1])) <= 0.2 * vdd
            )
            ok_reb = (
                w.at("xm.rebl", e0 + 0.5 * clk_high) >= 0.8 * vdd
                and float(np.max(w.traces["xm.rprechn"][m0])) <= 0.2 * vdd
                and w.at("xm.rebl", e1 + 0.5 * clk_high) <= 0.2 * vdd
                and float(np.max(w.traces["xm.rprechn"][m1])) >= 0.8 * vdd
            )
            return ok_web, ok_reb

        def _batch(vs: Sequence[float]) -> Sequence[tuple[bool, bool]]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        w_ho, r_ho = _search_pair(_batch, -10.0, 60.0, points=4, resolution=resolution, max_high=hold_max)
        return round(max(0.0, w_ho), 2), round(max(0.0, r_ho), 2)

    # ── 2. Address setup & hold (WADDR + RADDR co-simulated, 2 cycles = r+f) ─
    wa_net, ra_net = f"waddr_{addr_msb}", f"raddr_{addr_msb}"
    wal_net, ral_net = f"xm.wal_{addr_msb}", f"xm.ral_{addr_msb}"
    wwl0, wwl1 = "xm.wwlu_0", f"xm.wwlu_{w_slot_msb}"
    rwl0, rwl1 = "xm.rwlu_0", f"xm.rwlu_{w_slot_msb}"

    def _addr_setup() -> tuple[float, float]:
        it = [0]
        e0 = 190.0

        def _chk(idx: int, t_su: float) -> tuple[bool, bool]:
            t0 = e0 - t_su
            if t0 < 5.0:
                return False, False
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t1 = e1 - t_su
            steps["web"] = [(0.0, 0)]
            steps["reb"] = [(0.0, 0)]
            steps[wa_net] = [(0.0, 0), (t0, 1), (t1, 0)]
            steps[ra_net] = [(0.0, 0), (t0, 1), (t1, 0)]
            w = _run_sh_sim(
                f"addr_su_{it[0]}_{idx}",
                steps,
                ["clk", wal_net, ral_net, wwl0, wwl1, rwl0, rwl1],
                use_red=sh_red_2,
                use_init=sh_init_2,
                stop_ps=stop_ps,
            )
            c0 = w.crossing("clk", e0 - 5.0, e0 + ramp_ps + 10.0, rising=True) or (e0 + 0.5 * ramp_ps)
            c1 = w.crossing("clk", e1 - 5.0, e1 + ramp_ps + 10.0, rising=True) or (e1 + 0.5 * ramp_ps)
            m0 = (w.time_ps >= e0) & (w.time_ps <= e1 - 10.0)
            m1 = (w.time_ps >= e1) & (w.time_ps <= stop_ps)
            tw1 = w.crossing(wwl1, c0, e1 - 10.0, rising=True)
            tw0 = w.crossing(wwl0, c1, stop_ps, rising=True)
            ok_wa = (
                w.at(wal_net, c0 + 120.0) >= 0.8 * vdd
                and float(np.max(w.traces[wwl0][m0])) <= 0.2 * vdd
                and tw1 is not None
                and (tw1 - c0) <= nom_wwl * 1.15 + 8.0
                and w.at(wal_net, c1 + 120.0) <= 0.2 * vdd
                and float(np.max(w.traces[wwl1][m1])) <= 0.2 * vdd
                and tw0 is not None
                and (tw0 - c1) <= nom_wwl * 1.15 + 8.0
            )
            tr1 = w.crossing(rwl1, c0, e1 - 10.0, rising=True)
            tr0 = w.crossing(rwl0, c1, stop_ps, rising=True)
            ok_ra = (
                w.at(ral_net, c0 + 120.0) >= 0.8 * vdd
                and float(np.max(w.traces[rwl0][m0])) <= 0.2 * vdd
                and tr1 is not None
                and (tr1 - c0) <= nom_rwl * 1.15 + 8.0
                and w.at(ral_net, c1 + 120.0) <= 0.2 * vdd
                and float(np.max(w.traces[rwl1][m1])) <= 0.2 * vdd
                and tr0 is not None
                and (tr0 - c1) <= nom_rwl * 1.15 + 8.0
            )
            return ok_wa, ok_ra

        def _batch(vs: Sequence[float]) -> Sequence[tuple[bool, bool]]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        wa_su, ra_su = _search_pair(_batch, -15.0, 100.0, points=4, resolution=resolution, max_high=180.0)
        return round(max(0.0, wa_su), 2), round(max(0.0, ra_su), 2)

    def _addr_hold() -> tuple[float, float]:
        it = [0]
        e0 = 120.0

        def _chk(idx: int, t_ho: float) -> tuple[bool, bool]:
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t0 = e0 + t_ho
            t1 = e1 + t_ho
            steps["web"] = [(0.0, 0)]
            steps["reb"] = [(0.0, 0)]
            steps[wa_net] = [(0.0, 0), (t0, 1), (t1, 0)]
            steps[ra_net] = [(0.0, 0), (t0, 1), (t1, 0)]
            w = _run_sh_sim(
                f"addr_ho_{it[0]}_{idx}",
                steps,
                [wal_net, ral_net, wwl0, wwl1, rwl0, rwl1],
                use_red=sh_red_2,
                use_init=sh_init_2,
                stop_ps=stop_ps,
            )
            m0 = (w.time_ps >= e0) & (w.time_ps <= e1 - 10.0)
            m1 = (w.time_ps >= e1) & (w.time_ps <= stop_ps)
            ok_wa = (
                w.at(wal_net, e0 + 140.0) <= 0.2 * vdd
                and float(np.max(w.traces[wwl0][m0])) >= 0.8 * vdd
                and float(np.max(w.traces[wwl1][m0])) <= 0.2 * vdd
                and w.at(wal_net, e1 + 140.0) >= 0.8 * vdd
                and float(np.max(w.traces[wwl1][m1])) >= 0.8 * vdd
                and float(np.max(w.traces[wwl0][m1])) <= 0.2 * vdd
            )
            ok_ra = (
                w.at(ral_net, e0 + 140.0) <= 0.2 * vdd
                and float(np.max(w.traces[rwl0][m0])) >= 0.8 * vdd
                and float(np.max(w.traces[rwl1][m0])) <= 0.2 * vdd
                and w.at(ral_net, e1 + 140.0) >= 0.8 * vdd
                and float(np.max(w.traces[rwl1][m1])) >= 0.8 * vdd
                and float(np.max(w.traces[rwl0][m1])) <= 0.2 * vdd
            )
            return ok_wa, ok_ra

        def _batch(vs: Sequence[float]) -> Sequence[tuple[bool, bool]]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        wa_ho, ra_ho = _search_pair(
            _batch, -10.0, latch_hold_hi, points=4, resolution=resolution, max_high=hold_max
        )
        return round(max(0.0, wa_ho), 2), round(max(0.0, ra_ho), 2)

    # ── 3. DIN setup & hold (2 cycles = fall + rise writing addr 0 & addr 1) ─
    din_far = f"din_{sh_red_1.bit_far}"
    dl_far = f"xm.dl_{sh_red_1.bit_far}"
    c0_q, c0_qb = "xm.xbit_far.xcell_0_0.q", "xm.xbit_far.xcell_0_0.qb"  # starts 1
    c1_q, c1_qb = "xm.xbit_far.xcell_1_0.q", "xm.xbit_far.xcell_1_0.qb"  # starts 0

    def _din_setup() -> float:
        it = [0]
        e0 = 190.0

        def _chk(idx: int, t_su: float) -> bool:
            t0 = e0 - t_su
            if t0 < 5.0:
                return False
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t1 = e1 - t_su
            steps["web"] = [(0.0, 0)]
            steps["waddr_0"] = [(0.0, 0), (e0 + 0.55 * cyc_p, 1)]
            # C0 writes 0 into addr 0 (starts 1); C1 writes 1 into addr 1 (starts 0).
            steps[din_far] = [(0.0, 1), (t0, 0), (t1, 1)]
            w = _run_sh_sim(
                f"din_su_{it[0]}_{idx}",
                steps,
                [dl_far, c0_q, c0_qb, c1_q, c1_qb],
                use_red=sh_red_1,
                use_init=sh_init_1,
                stop_ps=stop_ps,
            )
            return (
                w.at(dl_far, e0 + 140.0) <= 0.2 * vdd
                and w.at(c0_q, e1 - 10.0) < w.at(c0_qb, e1 - 10.0)
                and w.at(dl_far, e1 + 140.0) >= 0.8 * vdd
                and w.at(c1_q, stop_ps - 10.0) > w.at(c1_qb, stop_ps - 10.0)
            )

        def _batch(vs: Sequence[float]) -> Sequence[bool]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        return round(
            max(0.0, _search_limit(_batch, -15.0, 100.0, points=4, resolution=resolution, max_high=180.0)), 2
        )

    def _din_hold() -> float:
        it = [0]
        e0 = 120.0

        def _chk(idx: int, t_ho: float) -> bool:
            steps, e1, stop_ps = _two_cycle_steps(e0)
            t0 = e0 + t_ho
            t1 = e1 + t_ho
            steps["web"] = [(0.0, 0)]
            steps["waddr_0"] = [(0.0, 0), (e0 + 0.55 * cyc_p, 1)]
            # C0: din 0->1 after CLK (must write 0 into addr 0); C1: din 1->0 after CLK (must write 1 into addr 1).
            steps[din_far] = [(0.0, 0), (t0, 1), (t1, 0)]
            w = _run_sh_sim(
                f"din_ho_{it[0]}_{idx}",
                steps,
                [dl_far, c0_q, c0_qb, c1_q, c1_qb],
                use_red=sh_red_1,
                use_init=sh_init_1,
                stop_ps=stop_ps,
            )
            return (
                w.at(dl_far, e0 + 140.0) <= 0.2 * vdd
                and w.at(c0_q, e1 - 10.0) < w.at(c0_qb, e1 - 10.0)
                and w.at(dl_far, e1 + 140.0) >= 0.8 * vdd
                and w.at(c1_q, stop_ps - 10.0) > w.at(c1_qb, stop_ps - 10.0)
            )

        def _batch(vs: Sequence[float]) -> Sequence[bool]:
            it[0] += 1
            return _eval_batch(_chk, vs)

        return round(
            max(
                0.0,
                _search_limit(
                    _batch, -10.0, latch_hold_hi, points=4, resolution=resolution, max_high=hold_max
                ),
            ),
            2,
        )

    # Run all 6 setup/hold sweeps concurrently (leaf SPICE calls share `_pool`).
    with ThreadPoolExecutor(max_workers=6) as sh_pool:
        f_en_su = sh_pool.submit(_en_setup)
        f_en_ho = sh_pool.submit(_en_hold)
        f_ad_su = sh_pool.submit(_addr_setup)
        f_ad_ho = sh_pool.submit(_addr_hold)
        f_di_su = sh_pool.submit(_din_setup)
        f_di_ho = sh_pool.submit(_din_hold)

        web_su, reb_su = f_en_su.result()
        web_ho, reb_ho = f_en_ho.result()
        wa_su, ra_su = f_ad_su.result()
        wa_ho, ra_ho = f_ad_ho.result()
        din_su = f_di_su.result()
        din_ho = f_di_ho.result()

    setup_ps = {"WEB": web_su, "REB": reb_su, "WADDR": wa_su, "RADDR": ra_su, "DIN": din_su}
    hold_ps = {"WEB": web_ho, "REB": reb_ho, "WADDR": wa_ho, "RADDR": ra_ho, "DIN": din_ho}
    return setup_ps, hold_ps


# ── 4. Binary-Searched min_pulse_width_high, min_pulse_width_low, min_period ─


def measure_mpw_min_period(
    red: ReducedNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    resolution: float = 5.0,
    jobs: int = 6,
    timeout_s: float = 400.0,
    _pool: ThreadPoolExecutor | None = None,
) -> tuple[float, float, float]:
    """Binary-search ``(min_pulse_width_high_ps, min_pulse_width_low_ps, min_period_ps)``.

    Every probe verifies simultaneous Read+Write functional correctness on
    ``Xbit_far`` and positive write-cell-flip margin on the far wordline slot.
    """
    vdd = corner.vdd
    ramp_ps = 20.0
    init_cells = _init_cells_standard(red)
    w_slot = red.spec.wordlines - 1
    w_addr = w_slot * MUX_ROWS + 2
    dout_far = f"dout_{red.bit_far}"
    wwl_far = _wwl_col_node(red, "xbit_far", w_slot)
    cell_q = f"xm.xbit_far.xcell_2_{w_slot}.q"
    cell_qb = f"xm.xbit_far.xcell_2_{w_slot}.qb"
    a = red.spec.address_bits

    def _eval_batch(fn: Callable[[int, float], bool], values: Sequence[float]) -> list[bool]:
        items = list(enumerate(values))
        if _pool is not None:
            return [f.result() for f in [_pool.submit(fn, i, v) for i, v in items]]
        with ThreadPoolExecutor(max_workers=min(jobs, len(items))) as pool:
            return list(pool.map(lambda iv: fn(iv[0], iv[1]), items))

    # ── (a) min_pulse_width_high ─────────────────────────────────────────────
    # Simultaneous R+W with a narrow CLK high pulse of width `t_high`; verify:
    # 1) both wlck & rlck stay cleanly latched (>0.75*VDD) through handover from CLKB to PN
    #    (no mid-access latch reopening when CLK falls!);
    # 2) DOUT_far reads 1 cleanly (>0.8*VDD);
    # 3) Xbit_far flips 0->1 with positive write margin (>= 10 ps before WWL falls).
    mpwh_iter = [0]
    stretch = _bench_stretch(red.spec, corner.name)
    if red.spec.bits > 16:
        mpwh_stop = 1350.0 if corner.name == "slow" else 900.0
    else:
        mpwh_stop = 1050.0 if corner.name == "slow" else 720.0
    mpwh_stop *= stretch

    def _check_mpwh(idx: int, t_high: float) -> bool:
        edge = 120.0
        steps: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0), (edge, 1), (edge + t_high, 0)],
            "web": [(0.0, 0)],
            "reb": [(0.0, 0)],
            **{f"waddr_{k}": [(0.0, (w_addr >> k) & 1)] for k in range(a)},
            **{f"raddr_{k}": [(0.0, 0)] for k in range(a)},
            f"din_{red.bit0}": [(0.0, 0)],
            f"din_{red.bit_far}": [(0.0, 1)],
        }
        # Also switch DIN_far back to 0 right after CLK falls to expose any wlck glitch!
        steps[f"din_{red.bit_far}"].append((edge + t_high + 15.0, 0))
        body = _render_reduced_body(red, corner, steps, init_cells, load_ff=2.0, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps)
        watch = ["clk", dout_far, wwl_far, "xm.wlck", "xm.rlck", "xm.wprechn", "xm.rprechn", cell_q, cell_qb]
        try:
            w = _run_transient_deck(
                deck_body=body,
                models=red.models,
                corner=corner,
                osdi=osdi,
                out=out / f"mpwh_{mpwh_iter[0]}_{idx}",
                watch=watch,
                stop_ps=mpwh_stop,
                max_step_ps=4.0,
                timeout_s=timeout_s,
                tag="mpwh",
            )
        except RuntimeError:
            return False
        if w.at(dout_far, mpwh_stop - 20.0) < 0.8 * vdd:
            return False
        if w.at(cell_q, mpwh_stop - 20.0) <= w.at(cell_qb, mpwh_stop - 20.0):
            return False
        # Verify wlck & rlck did not glitch low between rising and wprechn/rprechn finishing.
        for lck_net, pre_net in (("xm.wlck", "xm.wprechn"), ("xm.rlck", "xm.rprechn")):
            l_rise = w.crossing(lck_net, edge, mpwh_stop, rising=True, level_frac=0.8)
            p_rise = w.crossing(pre_net, edge, mpwh_stop, rising=True, level_frac=0.5)
            p_fall = w.crossing(pre_net, p_rise, mpwh_stop, rising=False, level_frac=0.5) if p_rise else None
            if l_rise is None or p_fall is None:
                return False
            in_win = (w.time_ps >= l_rise) & (w.time_ps <= p_fall)
            if np.any(in_win) and float(np.min(w.traces[lck_net][in_win])) < 0.75 * vdd:
                return False
        # Verify positive write margin.
        wl_r = w.crossing(wwl_far, edge, mpwh_stop, rising=True)
        wl_f = w.crossing(wwl_far, wl_r, mpwh_stop, rising=False) if wl_r else None
        flips = w.zero_crossings(w.traces[cell_q] - w.traces[cell_qb], edge, mpwh_stop)
        return wl_f is not None and len(flips) > 0 and float(wl_f - flips[-1]) >= 10.0

    def _mpwh_batch(vals: Sequence[float]) -> Sequence[bool]:
        mpwh_iter[0] += 1
        return _eval_batch(_check_mpwh, vals)

    hi_bound = 220.0 if corner.name == "slow" else 150.0

    # ── (b) min_pulse_width_low ──────────────────────────────────────────────
    # 2 back-to-back simultaneous R+W cycles with generous high pulse (460/680 ps)
    # and variable low gap `t_low` between Cycle 0 fall and Cycle 1 rise; inputs
    # switch at CLK fall so Cycle 1 must re-arm, re-open latches, and pass both R & W.
    mpwl_iter = [0]
    if red.spec.bits > 16:
        t_high_gen = 820.0 if corner.name == "slow" else 540.0
    else:
        t_high_gen = 680.0 if corner.name == "slow" else 460.0
    t_high_gen *= stretch

    def _check_mpwl(idx: int, t_low: float) -> bool:
        e0 = 120.0
        f0 = e0 + t_high_gen
        e1 = f0 + t_low
        stop = e1 + t_high_gen + 180.0
        steps: dict[str, list[tuple[float, int]]] = {
            "clk": [(0.0, 0), (e0, 1), (f0, 0), (e1, 1), (e1 + t_high_gen, 0)],
            "web": [(0.0, 0)],
            "reb": [(0.0, 0)],
            **{f"waddr_{k}": [(0.0, (w_addr >> k) & 1)] for k in range(a)},
            "raddr_0": [(0.0, 0), (f0 + 5.0, 1)],  # Cycle 0 reads addr 0 (1), Cycle 1 reads addr 1 (0)
            **{f"raddr_{k}": [(0.0, 0)] for k in range(1, a)},
            f"din_{red.bit0}": [(0.0, 0), (f0 + 5.0, 1)],
            f"din_{red.bit_far}": [(0.0, 1), (f0 + 5.0, 0)],  # Cycle 0 writes 1, Cycle 1 writes 0
        }
        body = _render_reduced_body(red, corner, steps, init_cells, load_ff=2.0, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps)
        watch = ["clk", dout_far, wwl_far, cell_q, cell_qb]
        try:
            w = _run_transient_deck(
                deck_body=body,
                models=red.models,
                corner=corner,
                osdi=osdi,
                out=out / f"mpwl_{mpwl_iter[0]}_{idx}",
                watch=watch,
                stop_ps=stop,
                max_step_ps=4.0,
                timeout_s=timeout_s,
                tag="mpwl",
            )
        except RuntimeError:
            return False
        if w.at(dout_far, e1 - 5.0) < 0.8 * vdd:
            return False
        if w.at(dout_far, stop - 20.0) > 0.2 * vdd:
            return False
        if w.at(cell_q, stop - 20.0) >= w.at(cell_qb, stop - 20.0):
            return False
        wl_r1 = w.crossing(wwl_far, e1, stop, rising=True)
        wl_f1 = w.crossing(wwl_far, wl_r1, stop, rising=False) if wl_r1 else None
        flips1 = w.zero_crossings(w.traces[cell_q] - w.traces[cell_qb], e1, stop)
        return wl_f1 is not None and len(flips1) > 0 and float(wl_f1 - flips1[-1]) >= 10.0

    def _mpwl_batch(vals: Sequence[float]) -> Sequence[bool]:
        mpwl_iter[0] += 1
        return _eval_batch(_check_mpwl, vals)

    lo_bound_hi = 250.0 if corner.name == "slow" else 160.0
    # Run mpw_high and mpw_low searches concurrently on `_pool` (2 batches with points=5).
    with ThreadPoolExecutor(max_workers=2) as mpw_pool:
        f_hi = mpw_pool.submit(
            _search_limit, _mpwh_batch, 25.0, hi_bound, points=5, resolution=resolution,
            max_high=450.0 * stretch,
        )  # fmt: skip
        f_lo = mpw_pool.submit(
            _search_limit, _mpwl_batch, 25.0, lo_bound_hi, points=5, resolution=resolution,
            max_high=500.0 * stretch,
        )  # fmt: skip
        mpw_high = round(f_hi.result(), 2)
        mpw_low = round(f_lo.result(), 2)

    # ── (c) min_period (50% duty cycle, 2 back-to-back simultaneous R+W cycles) ──
    per_iter = [0]
    cycles_per = (
        Cycle(write=w_addr, data=_data_word(red, 0, 1), read=0),  # far read 0->1, write 0->1
        Cycle(write=w_addr, data=_data_word(red, 1, 0), read=1),  # far read 1->0, write 1->0
    )

    def _check_period(idx: int, period_ps: float) -> bool:
        if period_ps < mpw_high + mpw_low + 20.0:
            return False
        steps, edges, _ = _cycle_stimulus_reduced(
            red,
            cycles_per,
            period_ps=period_ps,
            first_edge_ps=160.0,
            clk_ramp_ps=ramp_ps,
            sig_ramp_ps=ramp_ps,
        )
        stop_ps = edges[-1] + period_ps + 40.0
        body = _render_reduced_body(red, corner, steps, init_cells, load_ff=2.0, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps)
        watch = ["clk", dout_far, wwl_far, "xm.wprechn", "xm.rprechn", cell_q, cell_qb]
        try:
            w = _run_transient_deck(
                deck_body=body,
                models=red.models,
                corner=corner,
                osdi=osdi,
                out=out / f"per_{per_iter[0]}_{idx}",
                watch=watch,
                stop_ps=stop_ps,
                max_step_ps=4.0,
                timeout_s=timeout_s,
                tag="per",
            )
        except RuntimeError:
            return False
        for n, (exp_q, exp_w) in enumerate(((1, 1), (0, 0))):
            e = edges[n]
            end = (edges[n + 1] - 5.0) if (n + 1 < len(edges)) else (e + period_ps - 5.0)
            q_v = w.at(dout_far, end)
            if (q_v < 0.8 * vdd) if exp_q else (q_v > 0.2 * vdd):
                return False
            c_diff = w.at(cell_q, end) - w.at(cell_qb, end)
            if (c_diff <= 0.3 * vdd) if exp_w else (c_diff >= -0.3 * vdd):
                return False
            # Precharge must return low before next edge.
            if w.at("xm.wprechn", end) > 0.2 * vdd or w.at("xm.rprechn", end) > 0.2 * vdd:
                return False
            # Positive write margin.
            wl_r = w.crossing(wwl_far, e, end, rising=True)
            wl_f = w.crossing(wwl_far, wl_r, end, rising=False) if wl_r else None
            flips = w.zero_crossings(w.traces[cell_q] - w.traces[cell_qb], e, end)
            if wl_f is None or not len(flips) or float(wl_f - flips[-1]) < 10.0:
                return False
        return True

    def _per_batch(vals: Sequence[float]) -> Sequence[bool]:
        per_iter[0] += 1
        return _eval_batch(_check_period, vals)

    per_lo = max(200.0, mpw_high + mpw_low)
    per_hi = stretch * (1100.0 if corner.name == "slow" else (800.0 if corner.name == "typical" else 650.0))
    min_period = round(
        _search_limit(
            _per_batch, per_lo, per_hi, points=4, resolution=resolution, max_high=2400.0 * stretch
        ),
        2,
    )
    return mpw_high, mpw_low, min_period


# ── 5. 4-Mode Dynamic Energy (Dual-Ammeter Scaling) + dout_toggle_fj ─────────


@dataclass(frozen=True)
class ModeEnergyBreakdown:
    """Dual-ammeter scaled 4-mode dynamic energies (pJ) and ``DOUT`` toggle energy (fJ)."""

    idle_pj: float
    read_pj: float
    write_pj: float
    rw_pj: float
    dout_toggle_fj: float
    periph_pj: dict[str, float]
    two_cols_pj: dict[str, float]


def measure_mode_energies(
    red: ReducedNetlist,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    load_ff: float = 2.0,
    jobs: int = 4,
    timeout_s: float = 600.0,
    _pool: ThreadPoolExecutor | None = None,
) -> ModeEnergyBreakdown:
    """Measure ``idle``, ``read``, ``write``, and ``rw`` dynamic energies (pJ) + ``dout_toggle_fj``.

    Uses dual-ammeter supply rails (``V_vdd_periph`` + ``V_vdd_col``), subtracts
    each cycle's quiescent DC leakage floor (preventing 125 C double-counting
    with ``cell_leakage_power``), and separates ``DOUT`` external switching
    energy (``C_load * Vdd^2``) and per-bit internal toggle energy
    (``dout_toggle_fj``) cleanly from the ``CLK`` mode tables.
    """
    spec = red.spec
    vdd = corner.vdd
    vdd2 = vdd * vdd
    if corner.name == "slow":
        period_ps = 1600.0 if spec.bits >= 16 else 1400.0
    elif corner.name == "typical":
        period_ps = 1100.0 if spec.bits >= 16 else 1000.0
    else:
        period_ps = 950.0 if spec.bits >= 16 else 850.0
    period_ps *= _bench_stretch(spec, corner.name)
    ramp_ps = 20.0
    init_cells = _init_cells_standard(red)
    w_slot = spec.wordlines - 1
    w0 = w_slot * MUX_ROWS + 2  # starts (bit0=1, far=0)
    w1 = w_slot * MUX_ROWS + 3  # starts (bit0=0, far=1)
    d_01 = _data_word(red, 0, 1)  # bit0=0, far=1
    d_10 = _data_word(red, 1, 0)  # bit0=1, far=0

    # Dedicated sequences (cycle 0 is warmup; cycles 1..2 are averaged):
    # - idle: 2 idle cycles (REB=1, WEB=1), steady addresses & DIN -> measure cycle 1.
    # - read: (r0, r0, r1) -> cycle 1 is non-toggling DOUT, cycle 2 toggles BOTH DOUT
    #   bits symmetrically (1 rising + 1 falling => exact 1 * C_load * Vdd^2 ext energy!).
    # - write: (w0:d_01, w0:d_01, w1:d_10) -> cycle 1 no-flip + cycle 2 both-flip => exact 50% flip!
    # - rw: simultaneous read (r0, r0, r1) + write (w0:d_01, w0:d_01, w1:d_10).
    mode_cycles: dict[str, tuple[Cycle, ...]] = {
        "idle": (Cycle(), Cycle()),
        "read": (Cycle(read=0), Cycle(read=0), Cycle(read=1)),
        "write": (
            Cycle(write=w0, data=d_01),
            Cycle(write=w0, data=d_01),
            Cycle(write=w1, data=d_10),
        ),
        "rw": (
            Cycle(write=w0, data=d_01, read=0),
            Cycle(write=w0, data=d_01, read=0),
            Cycle(write=w1, data=d_10, read=1),
        ),
    }

    def _run_mode(mode: str) -> tuple[str, list[float], list[float]]:
        cycs = mode_cycles[mode]
        steps, edges, _ = _cycle_stimulus_reduced(
            red,
            cycs,
            period_ps=period_ps,
            first_edge_ps=160.0,
            clk_ramp_ps=ramp_ps,
            sig_ramp_ps=ramp_ps,
        )
        stop_ps = edges[-1] + period_ps + 40.0
        body = _render_reduced_body(
            red, corner, steps, init_cells, load_ff=load_ff, clk_ramp_ps=ramp_ps, sig_ramp_ps=ramp_ps
        )
        watch = ["clk", f"dout_{red.bit0}", f"dout_{red.bit_far}", "i(v_vdd_periph)", "i(v_vdd_col)"]
        w = _run_transient_deck(
            deck_body=body,
            models=red.models,
            corner=corner,
            osdi=osdi,
            out=out / mode,
            watch=watch,
            stop_ps=stop_ps,
            max_step_ps=4.0,
            timeout_s=timeout_s,
            tag=f"eng_{mode}",
        )
        p_periph = -w.traces["i(v_vdd_periph)"] * vdd
        p_col = -w.traces["i(v_vdd_col)"] * vdd
        ep_list: list[float] = []
        ec_list: list[float] = []
        for n in range(len(cycs)):
            t0 = edges[n] - 20.0
            t1 = edges[n] + period_ps - 20.0
            ep_list.append(_integrate_window_pj(w.time_ps, p_periph, t0, t1, subtract_quiet=True))
            ec_list.append(_integrate_window_pj(w.time_ps, p_col, t0, t1, subtract_quiet=True))
        return mode, ep_list, ec_list

    modes_order = ("idle", "read", "write", "rw")
    if _pool is not None:
        raw = [f.result() for f in [_pool.submit(_run_mode, m) for m in modes_order]]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(modes_order))) as pool:
            raw = list(pool.map(_run_mode, modes_order))

    ep_by = {m: ep for m, ep, _ in raw}
    ec_by = {m: ec for m, _, ec in raw}
    scale = spec.bits / 2.0

    # Idle: settled cycle 1.
    ep_idle = float(ep_by["idle"][1])
    ec_idle = float(ec_by["idle"][1])
    e_idle = ep_idle + scale * ec_idle

    # Read: cycle 1 is non-toggling DOUT; cycle 2 toggles BOTH DOUT bits
    # (1 rising + 1 falling => exact 1 * C_load * Vdd^2 external load energy from vdd_c).
    ep_read = float(np.mean(ep_by["read"][1:3]))
    ec_read_notog = float(ec_by["read"][1])
    ec_read_tog = float(ec_by["read"][2])
    ext_1rise_pj = load_ff * vdd2 / 1000.0
    # Per-bit internal DOUT toggle energy (average of 1 rise + 1 fall across the 2 toggling bits).
    dout_toggle_fj = max(0.05, ((ec_read_tog - ec_read_notog) - ext_1rise_pj) * 1000.0 / 2.0)
    # CLK internal_power("read") excludes DOUT output-stage toggle & external C_load
    # because OpenSTA adds pin(DOUT[i]) internal_power + switching_power separately!
    e_read = ep_read + scale * ec_read_notog

    # Write: average cycles 1..2 (50% flip, 50% DIN/WADDR toggle, 0 DOUT toggle).
    ep_write = float(np.mean(ep_by["write"][1:3]))
    ec_write = float(np.mean(ec_by["write"][1:3]))
    e_write = ep_write + scale * ec_write

    # Simultaneous R+W: subtract external + internal DOUT toggle from cycle 2,
    # then average cycles 1..2 (50% write flip + full simultaneous read & write).
    ep_rw = float(np.mean(ep_by["rw"][1:3]))
    ec_rw = 0.5 * (
        ec_by["rw"][1] + max(0.0, ec_by["rw"][2] - ext_1rise_pj - 2.0 * dout_toggle_fj / 1000.0)
    )
    e_rw = ep_rw + scale * ec_rw

    return ModeEnergyBreakdown(
        idle_pj=round(e_idle, 6),
        read_pj=round(e_read, 6),
        write_pj=round(e_write, 6),
        rw_pj=round(e_rw, 6),
        dout_toggle_fj=round(dout_toggle_fj, 4),
        periph_pj={
            "idle": round(ep_idle, 6),
            "read": round(ep_read, 6),
            "write": round(ep_write, 6),
            "rw": round(ep_rw, 6),
        },
        two_cols_pj={
            "idle": round(ec_idle, 6),
            "read": round(ec_read_notog, 6),
            "write": round(ec_write, 6),
            "rw": round(ec_rw, 6),
        },
    )


# ── 6. Exact DC .op Leakage Decomposition ─────────────────────────────────────


@dataclass(frozen=True)
class LeakageBreakdown:
    """DC ``.op`` standby leakage decomposition (nW)."""

    total_nw: float
    periph_nw: float  # periphery core + Xreplica
    periph_core_nw: float
    replica_nw: float
    io_per_bit_nw: float
    bitcell_8t_nw: float
    replica_cell_nw: float


def _propagate_idle_rails(
    devices: Sequence[Transistor],
    seeds: Mapping[str, int],
) -> dict[str, int]:
    """Propagate digital ``0``/``1`` steady-state idle rails across CMOS networks."""
    vals = dict(seeds)
    for _ in range(100):
        changed = False
        pu: set[str] = set()
        pd: set[str] = set()
        for d in devices:
            g = vals.get(d.gate)
            if g is None:
                continue
            if d.model.startswith("p") and g == 0:
                if vals.get(d.source) == 1:
                    pu.add(d.drain)
                if vals.get(d.drain) == 1:
                    pu.add(d.source)
                if d.source in vals and d.drain not in vals:
                    vals[d.drain] = vals[d.source]
                    changed = True
                elif d.drain in vals and d.source not in vals:
                    vals[d.source] = vals[d.drain]
                    changed = True
            elif d.model.startswith("n") and g == 1:
                if vals.get(d.source) == 0:
                    pd.add(d.drain)
                if vals.get(d.drain) == 0:
                    pd.add(d.source)
                if d.source in vals and d.drain not in vals:
                    vals[d.drain] = vals[d.source]
                    changed = True
                elif d.drain in vals and d.source not in vals:
                    vals[d.source] = vals[d.drain]
                    changed = True
        for n in pu - pd:
            if n not in vals:
                vals[n] = 1
                changed = True
        for n in pd - pu:
            if n not in vals:
                vals[n] = 0
                changed = True
        if not changed:
            break
    return vals


_CccSig = tuple[
    tuple[tuple[str, int, int, str, str, str, str], ...],
    tuple[tuple[str, int], ...],
]


def _partition_cccs(
    devices: Sequence[Transistor],
    fixed_pins: Iterable[str],
    idle_vals: Mapping[str, int],
) -> Counter[_CccSig]:
    """Partition CMOS transistors into canonical deduplicated Channel-Connected Components."""
    rails = {"VDD", "VSS"} | set(fixed_pins)
    ds_nets = {n for d in devices for n in (d.drain, d.source) if n not in rails}
    parent = {n: n for n in ds_nets}

    def _root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for d in devices:
        if d.drain not in rails and d.source not in rails:
            parent[_root(d.drain)] = _root(d.source)

    comps: dict[str, list[Transistor]] = defaultdict(list)
    for idx, d in enumerate(devices):
        if d.drain not in rails:
            key = _root(d.drain)
        elif d.source not in rails:
            key = _root(d.source)
        else:
            key = f"__solo_{idx}"
        comps[key].append(d)

    sig_counts: Counter[_CccSig] = Counter()
    for cdevs in comps.values():
        merged: Counter[tuple[str, int, str, str, str, str]] = Counter()
        for d in cdevs:
            a, b = (d.drain, d.source) if d.drain <= d.source else (d.source, d.drain)
            merged[(d.model, d.length, a, d.gate, b, d.bulk)] += d.fins
        mdevs = [
            Transistor(f"M{i}", a, g, b, blk, mod, ln, fins)
            for i, ((mod, ln, a, g, b, blk), fins) in enumerate(sorted(merged.items()))
        ]
        local = sorted({n for d in mdevs for n in (d.drain, d.source) if n not in rails})
        lset = set(local)

        def _ext(n: str) -> str:
            if n == "VDD":
                return "V"
            if n == "VSS":
                return "G"
            return "V" if idle_vals.get(n, 0) else "G"

        nsig: dict[str, tuple[tuple[Any, ...], ...]] = {}
        for n in local:
            tl = []
            for d in mdevs:
                if n in (d.drain, d.source, d.gate):
                    gt = "L" if d.gate in lset else _ext(d.gate)
                    tl.append(
                        (d.model, d.length, d.fins, d.drain == n, d.source == n, d.gate == n, gt, d.bulk)
                    )
            nsig[n] = tuple(sorted(tl))
        ol = sorted(local, key=lambda n: (nsig[n], n))
        lmap = {n: f"l{i}" for i, n in enumerate(ol)}

        def _tok(n: str, lmap: dict[str, str] = lmap) -> str:
            return lmap[n] if n in lmap else _ext(n)

        c_devs = tuple(
            sorted(
                (
                    d.model,
                    d.length,
                    d.fins,
                    _tok(d.drain),
                    _tok(d.gate),
                    _tok(d.source),
                    "V" if d.bulk == "VDD" else "G",
                )
                for d in mdevs
            )
        )
        local_ns = tuple((lmap[n], idle_vals[n]) for n in ol if n in idle_vals)
        sig_counts[(c_devs, local_ns)] += 1
    return sig_counts


@cache
def _io_column_transistors() -> tuple[Transistor, ...]:
    """Flat transistor list for one column's write + read IO blocks."""
    io_specs = default_io_specs()
    out: list[Transistor] = []
    for role, s in io_specs.items():
        pin_set = set(io_column_pins(s))
        for name, dr, g, sr, pol, fins, _grp in _block_devices(s):
            out.append(
                Transistor(
                    f"{role}_{name}",
                    _pin_name(role, dr) if dr in pin_set else f"{role}_{dr}",
                    _pin_name(role, g) if g in pin_set else f"{role}_{g}",
                    _pin_name(role, sr) if sr in pin_set else f"{role}_{sr}",
                    "VDD" if pol == "p" else "VSS",
                    "pmos_rvt" if pol == "p" else "nmos_rvt",
                    20,
                    fins,
                )
            )
    return tuple(out)


def measure_leakage(
    spec: MacroSpec,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    jobs: int = 4,
    timeout_s: float = 180.0,
    _pool: ThreadPoolExecutor | None = None,
) -> LeakageBreakdown:
    """Measure exact full-macro DC ``.op`` leakage (nW) via CCC Kirchhoff decomposition.

    ``P_leak_total = P_leak_periph + bits * P_leak_io + words * bits * P_leak_8t_bitcell``
    where ``P_leak_periph`` includes the full ``macro_devices(spec)`` periphery
    plus ``Xreplica`` (1 IO pair + ``wordlines`` replica cells + ``3 * wordlines``
    8T cells).

    Periphery and IO blocks are partitioned into canonical Channel-Connected
    Components (CCCs — loop-free 2..16-device CMOS stages evaluated at their
    exact digital idle rail inputs), eliminating bistable SR-latch metastability
    in DC ``.op`` while scaling in <1 s to arbitrary macro dimensions.
    """
    vdd = corner.vdd

    # 1. Single 8T bitcell and 8T replica cell DC .op.
    cell_osdi, cell_models = _cdl_to_osdi(BITCELL_NETLIST)
    cell_body = [
        cell_osdi,
        "Xcell 0 0 vdd vdd vdd vdd vdd 0 sram_cell_8t",
        f".nodeset v(xcell.q)=0 v(xcell.qb)={vdd:g}",
    ]
    rep_osdi, rep_models = _cdl_to_osdi(REPLICA_CELL_NETLIST)
    rep_body = [
        rep_osdi,
        f"Xrep 0 0 vdd vdd vdd vdd vdd 0 {REPLICA_CELL}",
        ".nodeset v(xrep.q)=0",
    ]

    # 2. Single column's IO blocks (write + read IO) via CCC decomposition
    #    averaged over (D=0, ol_Y2=0) and (D=1, ol_Y2=1).
    io_devs = _io_column_transistors()
    io_sig_maps: dict[str, Counter[_CccSig]] = {}
    for tag, dv, olv in (("io_00", 0, 0), ("io_11", 1, 1)):
        io_fix = {
            "VDD": 1,
            "VSS": 0,
            "wprechn": 0,
            "rprechn": 0,
            "wrena": 0,
            "wrenan": 1,
            "sae": 0,
            "oe": 1,
            "oeb": 0,
            "D": dv,
            **{f"wysel[{k}]": 1 if k == 0 else 0 for k in range(MUX_ROWS)},
            **{f"wyseln[{k}]": 0 if k == 0 else 1 for k in range(MUX_ROWS)},
            **{f"rysel[{k}]": 1 if k == 0 else 0 for k in range(MUX_ROWS)},
            **{f"ryseln[{k}]": 0 if k == 0 else 1 for k in range(MUX_ROWS)},
        }
        io_idle = _propagate_idle_rails(io_devs, {**io_fix, "read_ol_Y2": olv, "read_ol_Y1": 1 - olv})
        io_sig_maps[tag] = _partition_cccs(io_devs, io_fix.keys(), io_idle)

    # 3. Full periphery (macro_devices(spec)) via CCC decomposition.
    periph_devs = list(macro_devices(spec))
    upper_map = {_node(n): n for d in periph_devs for n in (d.drain, d.gate, d.source)}
    fixed_p = {
        "VDD": 1,
        "VSS": 0,
        "CLK": 0,
        "WEB": 1,
        "REB": 1,
        "RBLR": 1,
        **{f"WADDR<{k}>": 0 for k in range(spec.address_bits)},
        **{f"RADDR<{k}>": 0 for k in range(spec.address_bits)},
        **{f"DIN<{b}>": 0 for b in range(spec.bits)},
    }
    p_seeds = dict(fixed_p)
    for k, v in idle_state(spec).items():
        if ".xbit" in k:
            continue
        nk = k.removeprefix("xm.")
        if nk in upper_map:
            p_seeds[upper_map[nk]] = v
    idle_p = _propagate_idle_rails(periph_devs, p_seeds)
    periph_sigs = _partition_cccs(periph_devs, fixed_p.keys(), idle_p)

    # Deduplicate all unique CCC signatures across io_00, io_11, and periph so each runs once.
    all_sigs = sorted(set(periph_sigs) | set(io_sig_maps["io_00"]) | set(io_sig_maps["io_11"]))
    sig_index = {sig: idx for idx, sig in enumerate(all_sigs)}

    def _run_cell(tag: str, body: list[str], mods: set[str]) -> tuple[str, float]:
        val = _run_dc_op_leakage_nw(
            deck_body=body,
            models=mods,
            corner=corner,
            osdi=osdi,
            out=out / tag,
            tag=tag,
            timeout_s=min(timeout_s, 30.0),
        )
        return tag, val

    def _run_ccc(idx: int, sig: _CccSig) -> tuple[int, float]:
        c_devs, local_ns = sig
        mods = {dev[0] for dev in c_devs}
        local_nodes = sorted(
            {n for _, _, _, dr, g, sr, _ in c_devs for n in (dr, g, sr) if n not in ("V", "G")}
        )
        body: list[str] = [f".nodeset v({ln})={lv * vdd:g}" for ln, lv in local_ns]
        for j, (mod, gl, fins, dr, g, sr, b) in enumerate(c_devs):
            dn = "vdd" if dr == "V" else ("0" if dr == "G" else dr)
            gn = "vdd" if g == "V" else ("0" if g == "G" else g)
            sn = "vdd" if sr == "V" else ("0" if sr == "G" else sr)
            bn = "vdd" if b == "V" else "0"
            body.append(f"N{j} {dn} {gn} {sn} {bn} {mod} L={gl}n NFIN={fins} NF=1")
        val = _run_dc_op_leakage_nw(
            deck_body=body,
            models=mods,
            corner=corner,
            osdi=osdi,
            out=out / f"ccc_{idx}",
            tag=f"ccc_{idx}",
            internal_nodes=local_nodes,
            timeout_s=min(timeout_s, 15.0),
        )
        return idx, val

    cell_tasks = [
        ("cell_8t", cell_body, cell_models),
        ("cell_rep", rep_body, rep_models),
    ]
    if _pool is not None:
        cell_futs = [_pool.submit(_run_cell, t, b, m) for t, b, m in cell_tasks]
        ccc_futs = [_pool.submit(_run_ccc, idx, sig) for idx, sig in enumerate(all_sigs)]
        cell_map = dict(f.result() for f in cell_futs)
        ccc_vals = dict(f.result() for f in ccc_futs)
    else:
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            cell_futs = [pool.submit(_run_cell, t, b, m) for t, b, m in cell_tasks]
            ccc_futs = [pool.submit(_run_ccc, idx, sig) for idx, sig in enumerate(all_sigs)]
            cell_map = dict(f.result() for f in cell_futs)
            ccc_vals = dict(f.result() for f in ccc_futs)

    def _sum_sigs(counts: Counter[_CccSig]) -> float:
        return sum(ccc_vals[sig_index[sig]] * wt for sig, wt in counts.items())

    p_cell = cell_map["cell_8t"]
    p_rep_cell = cell_map["cell_rep"]
    p_io_00 = _sum_sigs(io_sig_maps["io_00"])
    p_io_11 = _sum_sigs(io_sig_maps["io_11"])
    p_io = 0.5 * (p_io_00 + p_io_11)
    p_periph_core = _sum_sigs(periph_sigs)
    p_replica = p_io_00 + spec.wordlines * p_rep_cell + (MUX_ROWS - 1) * spec.wordlines * p_cell
    p_periph = p_periph_core + p_replica
    p_total = p_periph + spec.bits * p_io + spec.words * spec.bits * p_cell

    return LeakageBreakdown(
        total_nw=round(p_total, 4),
        periph_nw=round(p_periph, 4),
        periph_core_nw=round(p_periph_core, 4),
        replica_nw=round(p_replica, 4),
        io_per_bit_nw=round(p_io, 4),
        bitcell_8t_nw=round(p_cell, 6),
        replica_cell_nw=round(p_rep_cell, 6),
    )


# ── 7. Full Corner & Multi-Corner Characterizers ──────────────────────────────


def characterize_corner(
    spec: MacroSpec,
    corner: str = "tt",
    *,
    osdi: Path | None = None,
    out: Path | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench"] | None = None,
    slews_ps: Sequence[float] = INDEX_SLEWS_PS,
    loads_ff: Sequence[float] = INDEX_LOADS_FF,
    resolution: float = 5.0,
    jobs: int = 6,
    timeout_s: float = 600.0,
    _pool: ThreadPoolExecutor | None = None,
) -> SramCornerTiming:
    """Characterize one PVT corner (``tt``/``ff``/``ss``) in BSIM-CMG 107 SPICE."""
    c_short, c_rom = resolve_corner(corner)
    red = reduced_macro_netlist(spec, wire_rc=wire_rc, wire_model=wire_model)

    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"sram1r1w_{spec.name}_{c_short}_") if out is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out)
    work_dir.mkdir(parents=True, exist_ok=True)
    osdi_path = resolve_osdi(work_dir) if osdi is None else Path(osdi).resolve()

    try:
        sim_pool_owned = _pool is None
        sim_pool = ThreadPoolExecutor(max_workers=max(1, jobs)) if sim_pool_owned else _pool
        assert sim_pool is not None
        try:
            # Strict 2-level DAG: lightweight phase coordinator threads submit only leaf
            # SPICE jobs to `sim_pool`, guaranteeing zero thread-pool deadlock at any `jobs`.
            with ThreadPoolExecutor(max_workers=6) as phase_pool:
                fut_caps = sim_pool.submit(
                    measure_input_caps, red, c_rom, osdi_path, work_dir / "caps", timeout_s=timeout_s
                )
                fut_leak = phase_pool.submit(
                    measure_leakage,
                    spec,
                    c_rom,
                    osdi_path,
                    work_dir / "leakage",
                    jobs=min(4, max(1, jobs)),
                    timeout_s=timeout_s,
                    _pool=None,
                )
                fut_2d = phase_pool.submit(
                    measure_2d_delay_slew,
                    red,
                    c_rom,
                    osdi_path,
                    work_dir / "delay_2d",
                    slews_ps=slews_ps,
                    loads_ff=loads_ff,
                    jobs=jobs,
                    timeout_s=timeout_s,
                    _pool=sim_pool,
                )
                fut_eng = phase_pool.submit(
                    measure_mode_energies,
                    red,
                    c_rom,
                    osdi_path,
                    work_dir / "energy",
                    load_ff=2.0,
                    jobs=jobs,
                    timeout_s=timeout_s,
                    _pool=sim_pool,
                )
                fut_sh = phase_pool.submit(
                    measure_setup_hold,
                    red,
                    c_rom,
                    osdi_path,
                    work_dir / "setup_hold",
                    resolution=resolution,
                    jobs=jobs,
                    timeout_s=timeout_s,
                    _pool=sim_pool,
                )
                fut_mpw = phase_pool.submit(
                    measure_mpw_min_period,
                    red,
                    c_rom,
                    osdi_path,
                    work_dir / "mpw_period",
                    resolution=resolution,
                    jobs=jobs,
                    timeout_s=timeout_s,
                    _pool=sim_pool,
                )

                caps = fut_caps.result()
                leak = fut_leak.result()
                d2d = fut_2d.result()
                eng = fut_eng.result()
                setup_ps, hold_ps = fut_sh.result()
                mpw_hi, mpw_lo, min_per = fut_mpw.result()
        finally:
            if sim_pool_owned:
                sim_pool.shutdown(wait=True)

        max_slew = max(
            max(v for row in d2d["slew_rise"] for v in row),
            max(v for row in d2d["slew_fall"] for v in row),
        )
        max_transition_ps = round(max(250.0, 1.35 * max_slew), 2)

        return SramCornerTiming(
            corner=c_short,
            clk_q_rise=d2d["clk_q_rise"],
            clk_q_fall=d2d["clk_q_fall"],
            slew_rise=d2d["slew_rise"],
            slew_fall=d2d["slew_fall"],
            min_period_ps=min_per,
            min_pulse_width_high_ps=mpw_hi,
            min_pulse_width_low_ps=mpw_lo,
            setup_ps=setup_ps,
            hold_ps=hold_ps,
            input_caps_ff=caps,
            max_capacitance_ff=64.0,
            max_transition_ps=max_transition_ps,
            leakage_nw=round(leak.total_nw, 3),
            mode_energy_pj={
                "idle": eng.idle_pj,
                "read": eng.read_pj,
                "write": eng.write_pj,
                "rw": eng.rw_pj,
            },
            dout_toggle_fj=eng.dout_toggle_fj,
            source="spice",
            slews_ps=tuple(float(s) for s in slews_ps),
            loads_ff=tuple(float(c) for c in loads_ff),
            provenance={
                "characterizer": "chipforge_asap7.sram1r1w.characterize",
                "simulator": "ngspice-bsimcmg107",
                "osdi_sha256": _file_sha256(osdi_path)[:16],
                "model_card": c_rom.card,
                "wordlines": spec.wordlines,
                "bits": spec.bits,
                "words": spec.words,
                "write_delay": spec.write_delay,
                "read_delay": spec.read_delay,
                "control_fingers": spec.control_fingers,
                "sae_fingers": list(spec.sae_fingers),
                "sae_m5_tracks": spec.sae_m5_tracks,
                "rprechn_m5_tracks": spec.rprechn_m5_tracks,
                "wire_model": red.wire_model,
                "active_slots": list(red.active_slots),
                "full_devices": red.full_devices,
                "reduced_devices": red.reduced_devices,
                "reduction_pct": round(red.reduction_pct, 2),
                "min_write_margin_ps": d2d["min_write_margin_ps"],
                "leakage_breakdown_nw": {
                    "periph": leak.periph_nw,
                    "io_per_bit": leak.io_per_bit_nw,
                    "bitcell_8t": leak.bitcell_8t_nw,
                },
            },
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
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench"] | None = None,
    slews_ps: Sequence[float] = INDEX_SLEWS_PS,
    loads_ff: Sequence[float] = INDEX_LOADS_FF,
    resolution: float = 5.0,
    jobs: int = 6,
    timeout_s: float = 600.0,
) -> dict[str, SramCornerTiming]:
    """Characterize ``spec`` across ``corners`` (default ``tt``, ``ff``, ``ss``)."""
    canon_corners = tuple(dict.fromkeys(normalize_corner(c) for c in corners))
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"sram1r1w_{spec.name}_") if out is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out)
    work_dir.mkdir(parents=True, exist_ok=True)
    osdi_path = resolve_osdi(work_dir) if osdi is None else Path(osdi).resolve()

    try:
        # Use a shared ngspice thread pool sized by `jobs` across all corners & sub-sweeps.
        # Reserve an outer coordinator thread per corner so inner task submissions never deadlock.
        out_map: dict[str, SramCornerTiming] = {}
        with (
            ThreadPoolExecutor(max_workers=max(1, jobs)) as sim_pool,
            ThreadPoolExecutor(max_workers=len(canon_corners)) as corner_pool,
        ):
            futs = {
                c: corner_pool.submit(
                    characterize_corner,
                    spec,
                    c,
                    osdi=osdi_path,
                    out=work_dir / c,
                    wire_rc=wire_rc,
                    wire_model=wire_model,
                    slews_ps=slews_ps,
                    loads_ff=loads_ff,
                    resolution=resolution,
                    jobs=jobs,
                    timeout_s=timeout_s,
                    _pool=sim_pool,
                )
                for c in canon_corners
            }
            for c in canon_corners:
                out_map[c] = futs[c].result()
        return out_map
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# ── CLI Entrypoint (`asap7 sram 1r1w-characterize`) ──────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scalable reduced-netlist BSIM-CMG 107 SPICE Liberty characterizer for 8T 1R1W SRAM."
    )
    parser.add_argument("--wordlines", type=int, default=32, help="Wordline slots (e.g. 16 or 32)")
    parser.add_argument("--bits", type=int, default=28, help="Word width in bits (2..28)")
    parser.add_argument(
        "--corners",
        nargs="+",
        default=["tt", "ff", "ss"],
        help="Corners to characterize (tt/ff/ss or typical/fast/slow)",
    )
    parser.add_argument("--jobs", type=int, default=6, help="Parallel ngspice worker threads")
    parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        type=Path,
        default=Path("build/sram1r1w/characterize"),
        help="Output directory for timing JSON, optional .lib files, and SPICE scratch",
    )
    parser.add_argument(
        "--write-lib",
        action="store_true",
        help="Also render OpenSTA-clean <name>_<corner>.lib files in --out",
    )
    parser.add_argument(
        "--wire-model",
        choices=("rc", "bench"),
        default="rc",
        help="Interconnect model: distributed ASAP7 'rc' (default) or macro_bench lumped 'bench'",
    )
    parser.add_argument("--resolution", type=float, default=5.0, help="Binary search resolution (ps)")
    parser.add_argument(
        "--control-fingers",
        type=int,
        default=None,
        help="Optional override for MacroSpec.control_fingers (default: auto)",
    )
    parser.add_argument(
        "--read-delay",
        type=int,
        default=None,
        help="Optional override for MacroSpec.read_delay (odd integer, default: auto)",
    )
    args = parser.parse_args(argv)

    spec_kwargs: dict[str, Any] = {}
    if args.control_fingers is not None:
        spec_kwargs["control_fingers"] = args.control_fingers
    if args.read_delay is not None:
        spec_kwargs["read_delay"] = args.read_delay
    spec = MacroSpec(args.wordlines, args.bits, **spec_kwargs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    osdi = resolve_osdi(out_dir)
    timings = characterize_macro(
        spec,
        corners=args.corners,
        osdi=osdi,
        out=out_dir / "spice",
        wire_model=args.wire_model,
        resolution=args.resolution,
        jobs=args.jobs,
    )
    report_path = save_sram_timing_report(
        out_dir / f"{spec.name}_timing.json",
        cell_name=spec.name,
        family="sram1r1w",
        words=spec.words,
        bits=spec.bits,
        corners=timings,
        provenance={
            "characterizer": "chipforge_asap7.sram1r1w.characterize",
            "wire_model": args.wire_model,
            "osdi_sha256": _file_sha256(osdi)[:16],
        },
    )
    print(f"timing   {report_path}")
    area = estimated_area_um2(spec)
    for c_key, ct in timings.items():
        print(
            f"  {c_key}: clk_q={ct.nominal_clk_q_ps:.2f} ps (max {ct.max_clk_q_ps:.2f} ps), "
            f"Tmin={ct.min_period_ps:.2f} ps, MPW={ct.min_pulse_width_high_ps:.1f}/{ct.min_pulse_width_low_ps:.1f} ps, "
            f"E(idle/r/w/rw)={ct.mode_energy_pj['idle']:.4f}/{ct.mode_energy_pj['read']:.4f}/"
            f"{ct.mode_energy_pj['write']:.4f}/{ct.mode_energy_pj['rw']:.4f} pJ, "
            f"leak={ct.leakage_nw:.2f} nW"
        )
        if args.write_lib:
            lib_path = out_dir / f"{spec.name}_{c_key}.lib"
            lib_path.write_text(macro_liberty(spec, c_key, area, timing=ct))
            print(f"  lib    {lib_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
