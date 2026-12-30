"""BSIM-CMG 107 SPICE signoff analyses for the ASAP7 poly-wordline NOR ROM.

Use `rom_self_timed.check_self_timed` or `--analysis self-timed --manifest ...` for a
flow-through macro. This reads the actual pointer, replica, local sampling
clocks and output latch at 0, +5 and +6 sigma, always including FF with
maximum wire resistance. The isolated hero sweeps below characterize device
drive or leakage with the latch transparent. They cannot qualify capture.

Two physical signoff benches built directly from the drawn geometries of
:mod:`chipforge_asap7.devices.rom_bitcell`, :mod:`rom_sense`, :mod:`rom_lane`,
and :mod:`rom_decoder`:

1. **1-Fin vs 2-Fin ``sigma(Vt)`` Mismatch & FF/SS Leakage-Droop**:
   - *Mode 1 (Programmed ``1`` weak-drive)*: shifts the active read bitcell's
     threshold voltage by ``+DeltaVt`` (``0..240 mV``, i.e. ``0..6 sigma`` for
     1-fin) via a series gate-voltage source ``Vshift``, optionally combined
     with Pelgrom-scaled ``+k * sigma_mux`` on the column-mux pass-NMOS
     (``mux = 2, 4, 8``). Measures ``t_sense``, ``t_d``, ``clk_q``, ``V(SAL)``
     droop, and maximum ``k * sigma`` before read failure across TT, FF-hot,
     SS-hot, and low-VDD SS-hot corners.
   - *Mode 2 (Unprogrammed ``0`` leakage-droop)*: models ``W_half - 1``
     programmed leaking bitcells on the selected bitline plus ``M - 1``
     unselected bitlines discharged to ``0 V`` leaking out of ``SAL`` through
     off pass-NMOS devices. Supports both uniform ``-DeltaVt`` sweeps and
     statistical outlier+population leakage, with and without a post-mux
     two-stack PMOS keeper on ``SAL``, over ``1 ns``, ``5 ns``, and ``20 ns``
     windows.

2. **Power-Grid (``VSS``/``VDD``) Dynamic IR Drop**:
   - Constructs a physical 2D distributed R-mesh of the drawn array ``M1`` VSS
     columns (18 nm, 162 nm tile pitch), ``M2`` VSS strap rows
     (``strap_every = 16, 32, 64``), ``V1`` strap vias, top/bottom ``M2`` VSS
     bars, ``M3`` outer/lane/latch supply straps, ``M4`` VDD stripe, and ``M5``
     edge supply pins using the exact ASAP7 stack sheet and via resistances.
   - Simulates 148-bit (or full physical-wordline) simultaneous all-``1``
     bitline discharge plus wordline-driver and sense-leaf switching using real
     BSIM-CMG 107 transistors coupled directly to the local mesh nodes,
     reporting peak ``VSS`` ground bounce, peak ``VDD`` droop, worst-case
     spatial location, and read-delay degradation across three PDN boundary
     tiers (``edge_pins``, ``m3_ring``, and reinforced ``m5_mesh``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from ..layout.grid import GATE_WIDTH
from ..layout.rules import CONTACT_SIZE
from ..verification.stack import STACK_CONDUCTORS, WIRE_OHM_PER_UM, wire_ohm_per_um
from .rom_bitcell import (
    STRAP_VSS_Y,
    RomArraySpec,
    RomBitcellSpec,
)
from .rom_decoder import RomDecoderSpec
from .rom_read_spice import (
    DEFAULT_WIRE_FF_PER_UM,
    GATE_FF_PER_FIN_ESTIMATE,
    M3_OHM_PER_UM,
    POLY_OHM_PER_UM,
    strap_stack_ohm,
)
from .rom_wire import OHM_PER_UM
from .spice import (
    _osdi_command_path,
    compile_bsimcmg107,
    find_default_bsimcmg107_source,
    find_default_model_card,
    translate_asap7_model,
)

__all__ = [
    "DEFAULT_DVTH_SWEEP_MV",
    "HERO_GEOMETRIES",
    "SIGMA_VT_1FIN_MV",
    "SIGMA_VT_2FIN_MV",
    "SIGNOFF_CORNERS",
    "HeroGeometry",
    "IrDropResult",
    "LeakageDroopPoint",
    "LeakageDroopSweep",
    "PowerGridMesh",
    "SignoffCorner",
    "WeakDrivePoint",
    "WeakDriveSweep",
    "build_hero_spec",
    "build_power_grid_mesh",
    "find_model_card",
    "find_osdi",
    "render_ir_drop_deck",
    "render_leakage_droop_deck",
    "render_weak_drive_deck",
    "run_ir_drop_analysis",
    "run_ir_drop_matrix",
    "run_leakage_droop_point",
    "run_leakage_droop_sweep",
    "run_weak_drive_point",
    "run_weak_drive_sweep",
    "sigma_vt_mv",
]

# ── ASAP7 stack electrical constants (from verification/stack.py) ─────────────
_STACK = {c.name: c for c in STACK_CONDUCTORS}
M1_OHM_PER_UM = wire_ohm_per_um("M1", CONTACT_SIZE)
M2_OHM_PER_UM = OHM_PER_UM["M2"]
M4_OHM_PER_UM = OHM_PER_UM["M4"]
M5_OHM_PER_UM = OHM_PER_UM["M5"]
M6_OHM_PER_UM = OHM_PER_UM["M6"]
V0_OHM = float(_STACK["Local"].via_resistance_ohm or 19.3796)
V1_OHM = float(_STACK["M1"].via_resistance_ohm or 19.5347)
V2_OHM = float(_STACK["M2"].via_resistance_ohm or 19.5347)
V3_OHM = float(_STACK["M3"].via_resistance_ohm or 19.5347)
V4_OHM = float(_STACK["M4"].via_resistance_ohm or 17.0)
V5_OHM = float(_STACK["M5"].via_resistance_ohm or 17.0)
WIRE_FF_PER_UM = DEFAULT_WIRE_FF_PER_UM

#: Realistic 7nm FinFET random Vt mismatch standard deviation (Pelgrom scaling).
#: 1-fin ~40 mV (range 35-45 mV); 2-fin ~28.3 mV (range 25-32 mV).
SIGMA_VT_1FIN_MV = 40.0
SIGMA_VT_2FIN_MV = round(SIGMA_VT_1FIN_MV / math.sqrt(2.0), 2)

#: Explicit Delta-Vt sweep points (0..240 mV, i.e., 0..6 sigma for 1-fin).
DEFAULT_DVTH_SWEEP_MV: tuple[float, ...] = (
    0.0,
    40.0,
    80.0,
    120.0,
    160.0,
    200.0,
    240.0,
)

#: Droop limit matching rom_timing.py (V(SAL) >= 2/3 VDD and V(D) <= 0.2 VDD).
DROOP_LIMIT_FRAC = 2.0 / 3.0
LEVEL_TOLERANCE = 0.2

#: Solver options tuned for fast, ring-free BSIM-CMG 107 transients.
SOLVER_OPTIONS = (
    ".options reltol=1e-3 abstol=1e-11 vntol=1e-5 method=trap rshunt=1e10 itl4=100\n"
)
_FALLBACK_SOLVER_OPTIONS = (
    ".options reltol=3e-3 abstol=1e-11 vntol=1e-5 method=gear "
    "trtol=7 rshunt=1e10 itl4=200 bypass=0\n"
)

_MEASURE_RE = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s*=\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)",
    re.MULTILINE,
)
_TRAN_ABORTED_RE = re.compile(
    r"(?:run|tran)\s+simulation\(s\)\s+aborted|Timestep too small",
    re.IGNORECASE,
)


@lru_cache(maxsize=4)
def _supports_klu(simulator: str) -> bool:
    """Detect optional KLU sparse solver support in ngspice."""
    res = subprocess.run(
        [simulator, "--version"], check=False, capture_output=True, text=True
    )
    return "Compiled with KLU" in (res.stdout + res.stderr)


def sigma_vt_mv(fins: int, sigma_1fin_mv: float = SIGMA_VT_1FIN_MV) -> float:
    """Pelgrom-scaled ``sigma(Vt)`` in mV for an ``fins``-fin 7nm FinFET."""
    if fins < 1:
        raise ValueError(f"fins must be >= 1, got {fins}")
    return sigma_1fin_mv / math.sqrt(fins)


# ── Corners & Hero Geometries ─────────────────────────────────────────────────
@dataclass(frozen=True)
class SignoffCorner:
    """Process, voltage, and temperature corner for signoff simulation."""

    name: str
    card: str
    vdd: float
    temperature_c: float
    subthreshold_se_mv: float  # natural-log subthreshold slope S_sub / ln(10)


SIGNOFF_CORNERS: dict[str, SignoffCorner] = {
    "TT_0.70V_25C": SignoffCorner("TT_0.70V_25C", "7nm_TT_160803.pm", 0.70, 25.0, 28.0),
    "FF_0.77V_125C": SignoffCorner(
        "FF_0.77V_125C", "7nm_FF_160803.pm", 0.77, 125.0, 38.0
    ),
    "SS_0.63V_125C": SignoffCorner(
        "SS_0.63V_125C", "7nm_SS_160803.pm", 0.63, 125.0, 38.0
    ),
    "SS_0.60V_125C": SignoffCorner(
        "SS_0.60V_125C", "7nm_SS_160803.pm", 0.60, 125.0, 38.0
    ),
    "SS_0.55V_125C": SignoffCorner(
        "SS_0.55V_125C", "7nm_SS_160803.pm", 0.55, 125.0, 38.0
    ),
}


@dataclass(frozen=True)
class HeroGeometry:
    """Named LLM NOR-ROM macro configuration."""

    name: str
    words: int
    bits: int
    mux: int
    banks: int

    @property
    def wl_words(self) -> int:
        return self.words // self.mux

    @property
    def half_words(self) -> int:
        return self.wl_words // 2


HERO_GEOMETRIES: tuple[HeroGeometry, ...] = (
    HeroGeometry("1024x148_m2_b1", 1024, 148, 2, 1),
    HeroGeometry("4096x148_m4_b1", 4096, 148, 4, 1),
    HeroGeometry("8192x148_m8_b2", 8192, 148, 8, 2),
    HeroGeometry("16384x148_m8_b2", 16384, 148, 8, 2),
)


@lru_cache(maxsize=64)
def build_hero_spec(
    words: int,
    bits: int,
    mux: int,
    banks: int,
    *,
    fins: int = 2,
    strap_every: int = 16,
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt",
    selective_precharge: bool = False,
    prech_delay: int | None = None,
    chip_enable: bool = False,
    m5_mesh: bool = False,
    m5_mesh_pitch_um: float = 10.0,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = None,
    skew_sense: bool = False,
) -> RomDecoderSpec:
    """Build the drawn ``RomDecoderSpec`` for a hero NOR ROM geometry."""
    array = RomArraySpec(
        words=words,
        bits=bits,
        bitcell=RomBitcellSpec(fins=fins, vt=vt),
        strap_every=strap_every,
    )
    return RomDecoderSpec(
        array=array,
        mux=mux,
        banks=banks,
        flow_through=True,
        edge_pins=True,
        selective_precharge=selective_precharge,
        prech_delay=prech_delay,
        chip_enable=chip_enable,
        m5_mesh=m5_mesh,
        m5_mesh_pitch_um=m5_mesh_pitch_um,
        periph_vt=periph_vt,
        skew_sense=skew_sense,
    )


# ── Host / Worktree EDA Discovery ─────────────────────────────────────────────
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


def find_model_card(card_name: str = "7nm_TT_160803.pm") -> Path:
    """Locate an ASAP7 HSPICE model card across env vars, sibling repo, and worktree."""
    candidates: list[Path] = []
    if env := os.environ.get("ASAP7_MODEL_CARD"):
        p = Path(env).expanduser()
        candidates.append(p.with_name(card_name) if p.is_file() else p / card_name)
    default = find_default_model_card()
    if default is not None:
        candidates.append(default.with_name(card_name))
    root = _git_common_root()
    if root is not None:
        candidates.append(
            root.parent / "asap7/asap7_pdk_r1p7/models/hspice" / card_name
        )
    candidates.append(
        Path("/home/jeff/iv4/repos/asap7/asap7_pdk_r1p7/models/hspice") / card_name
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"ASAP7 model card {card_name!r} not found; set ASAP7_MODEL_CARD"
    )


def find_osdi(build_dir: Path | None = None) -> Path:
    """Locate a prebuilt BSIM-CMG 107 OSDI binary, compiling only if unavailable."""
    candidates: list[Path] = []
    if env := os.environ.get("BSIMCMG107_OSDI"):
        candidates.append(Path(env).expanduser())
    if build_dir is not None:
        candidates.append(build_dir / "BSIMCMG107.osdi")
        candidates.append(build_dir / "bsimcmg107.osdi")
    rel_paths = (
        Path("build/brom_timing/model/BSIMCMG107.osdi"),
        Path("build/bsimcmg107.osdi"),
    )
    candidates.extend(rel_paths)
    root = _git_common_root()
    if root is not None:
        candidates.extend(root / rel for rel in rel_paths)
    candidates.extend(
        (
            Path("/home/jeff/iv4/repos/chipforge_asap7/build/brom_timing/model/BSIMCMG107.osdi"),
            Path("/home/jeff/iv4/repos/chipforge_asap7/build/bsimcmg107.osdi"),
        )
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    # Fall back to compiling from Verilog-A source if available.
    src = find_default_bsimcmg107_source()
    if src is None and root is not None:
        cand_src = root.parent / "Xyce/utils/ADMS/examples/bsimcmg_107.0.0/code"
        if cand_src.is_dir():
            src = cand_src
    if src is None:
        cand_src = Path("/home/jeff/iv4/repos/Xyce/utils/ADMS/examples/bsimcmg_107.0.0/code")
        if cand_src.is_dir():
            src = cand_src
    if src is None:
        raise FileNotFoundError(
            "BSIMCMG107.osdi not found and BSIM-CMG 107 source unavailable"
        )
    out = (build_dir or Path("build/rom_signoff")) / "BSIMCMG107.osdi"
    return compile_bsimcmg107(src, out)


def _spec_vts(spec: RomDecoderSpec) -> tuple[str, ...]:
    """Return unique device threshold flavors required by ``spec``."""
    return tuple(
        dict.fromkeys(
            (
                spec.half.bitcell.vt,
                spec.effective_periph_vt,
                spec.sense_lane.device_vt("MNA0", "n"),
            )
        )
    )


def _write_corner_models(
    corner: SignoffCorner,
    vt: str | Sequence[str],
    out_path: Path,
    model_card: Path | None = None,
) -> Path:
    card_path = model_card or find_model_card(corner.card)
    card = card_path.read_text()
    vts = (vt,) if isinstance(vt, str) else tuple(dict.fromkeys(vt))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(
            translate_asap7_model(card, f"{flavor}_{flavor_vt}")
            for flavor_vt in vts
            for flavor in ("nmos", "pmos")
        )
    )
    return out_path


def _run_ngspice_measures(
    deck_path: Path,
    deck_text: str,
    ngspice: str = "ngspice",
    timeout_s: float = 120.0,
) -> dict[str, float | None]:
    """Run an ngspice batch deck and parse ``.measure`` numeric results.

    Detects transient aborts (which ngspice can exit 0 on) and automatically
    retries with KLU / relaxed fallback options before raising.
    """
    sim = shutil.which(ngspice) if not Path(ngspice).is_file() else ngspice
    if sim is None:
        raise FileNotFoundError(f"ngspice not found: {ngspice!r}")
    deck_path.parent.mkdir(parents=True, exist_ok=True)
    use_klu = _supports_klu(str(sim))

    base_opts = SOLVER_OPTIONS.strip()
    trap_opts = _FALLBACK_SOLVER_OPTIONS.strip() + (" klu" if use_klu else "")
    attempts: list[str] = [
        deck_text.replace(base_opts, f"{base_opts} klu") if use_klu else deck_text,
        deck_text.replace(base_opts, trap_opts),
        re.sub(
            r"^\.tran\s+\S+",
            ".tran 2p",
            deck_text.replace(
                base_opts,
                ".options reltol=3e-3 abstol=1e-11 vntol=1e-5 method=trap "
                "rshunt=1e9 cshunt=1e-16 itl4=200 bypass=0"
                + (" klu" if use_klu else ""),
            ),
            flags=re.MULTILINE,
        ),
    ]
    log_text = ""
    returncode = 0
    for variant in attempts:
        deck_path.write_text(variant)
        done = subprocess.run(
            [str(sim), "-b", deck_path.name],
            cwd=deck_path.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        returncode = done.returncode
        log_text = done.stdout + "\n" + done.stderr
        deck_path.with_suffix(".log").write_text(log_text)
        if returncode == 0 and not _TRAN_ABORTED_RE.search(log_text):
            break
    if returncode != 0 or _TRAN_ABORTED_RE.search(log_text):
        raise RuntimeError(
            f"ngspice transient failed (exit {returncode}) on {deck_path.name}; "
            f"see {deck_path.with_suffix('.log')}"
        )
    measures: dict[str, float | None] = {}
    for match in _MEASURE_RE.finditer(log_text):
        name = match.group(1).lower()
        try:
            measures[name] = float(match.group(2))
        except ValueError:
            measures[name] = None
    return measures


# ── Shared Circuit Helpers (Analysis 1) ───────────────────────────────────────
def _sense_and_driver_params(spec: RomDecoderSpec) -> dict[str, Any]:
    """Extract drawn array, bitline, wordline, mux, and sense parameters."""
    lane = spec.sense_lane
    half = spec.half
    (nn, np_), (dn, dp) = spec.cell_fins[:2]
    nand_n = nn * spec.nand_fingers
    nand_p = np_ * spec.nand_fingers
    drv_n = dn * spec.driver_fingers
    drv_p = dp * spec.driver_fingers
    bank_phys_bits = spec.bot_phys_data_bits + (1 if spec.control else 0)
    half_w_um = half.width / 1000.0
    lane_w_um = (spec.right_x - half.width) / 1000.0
    bank_h_um = spec.cells.height / 1000.0
    strap_pitch_um = (
        half.strap_height + half.strap_every * half.bitcell.height
    ) / 1000.0
    return {
        "cell_fins": half.bitcell.fins,
        "vt": half.bitcell.vt,
        "periph_vt": spec.effective_periph_vt,
        "skew_sense": spec.skew_sense,
        "half_words": half.words,
        "mux": spec.mux,
        "banks": spec.banks,
        "strap_every": half.strap_every,
        "sense_n_fins": lane.n_fins,
        "sense_p_fins": lane.p_fins,
        "sense_nand_n_fins": lane.row_spec(1).sense_n_fins,
        "sense_nand_n_vt": lane.device_vt("MNA0", "n"),
        "nand_n": nand_n,
        "nand_p": nand_p,
        "drv_n": drv_n,
        "drv_p": drv_p,
        "bank_phys_bits": bank_phys_bits,
        "half_w_um": half_w_um,
        "lane_w_um": lane_w_um,
        "bank_h_um": bank_h_um,
        "strap_pitch_um": strap_pitch_um,
        "bl_m2_ohm": half_w_um * M2_OHM_PER_UM,
        "bl_m2_ff": half_w_um * WIRE_FF_PER_UM,
        "bl_lane_ohm": (lane_w_um / 2.0) * M4_OHM_PER_UM,
        "bl_lane_ff": (lane_w_um / 2.0) * WIRE_FF_PER_UM,
        "wl_m3_ohm": bank_h_um * M3_OHM_PER_UM,
        "wl_m3_ff": bank_h_um * WIRE_FF_PER_UM,
        "wl_strap_ohm": strap_stack_ohm(half.bitcell.fins),
        "wl_poly_half_ohm": (strap_pitch_um / 2.0) * POLY_OHM_PER_UM,
        "wl_poly_half_ff": (strap_pitch_um / 2.0) * WIRE_FF_PER_UM,
    }


def _wordline_driver_and_rc_lines(
    p: dict[str, Any],
    *,
    nmos: str,
    pmos: str,
    vdd: float,
    t_wl_ns: float,
    slew_ps: float,
    cell_nmos: str | None = None,
    vdd_node: str = "VDD",
    vss_node: str = "0",
) -> list[str]:
    """Drawn postdecode NAND + WL inverter + M3/strap/poly RC to the worst row."""
    sl_ns = slew_ps / 1000.0
    arr_nmos = cell_nmos or nmos
    lines = [
        f"Vpa PA 0 PWL(0 0 {t_wl_ns:g}n 0 {t_wl_ns + sl_ns:g}n {vdd:g})",
        f"Vpb PB 0 {vdd:g}",
        f"ND_NA nandout PA nmid {vss_node} {nmos} L={GATE_WIDTH}n NFIN={p['nand_n']} NF=1",
        f"ND_NB nmid PB {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={p['nand_n']} NF=1",
        f"ND_PA nandout PA {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={p['nand_p']} NF=1",
        f"ND_PB nandout PB {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={p['nand_p']} NF=1",
        f"ND_DN WL_TOP nandout {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={p['drv_n']} NF=1",
        f"ND_DP WL_TOP nandout {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={p['drv_p']} NF=1",
    ]
    # 4-segment M3 wordline down one bank (and parallel second bank load if banks=2)
    segs = 4
    r_seg = p["wl_m3_ohm"] / segs
    c_seg = p["wl_m3_ff"] / segs
    # Distribute bank_phys_bits - 1 wordline gate loads along M3
    other_bits = max(p["bank_phys_bits"] - 1, 1)
    q, rem = divmod(other_bits, segs)
    for k in range(segs):
        a = "WL_TOP" if k == 0 else f"WL_M{k}"
        b = f"WL_M{k + 1}"
        lines.append(f"RWL_M{k} {a} {b} {r_seg:.4f}")
        lines.append(f"CWL_M{k} {b} {vss_node} {c_seg:.4f}f")
        nf_k = q + (1 if k < rem else 0)
        if nf_k > 0:
            lines.append(
                f"NWL_LOAD{k} {vss_node} {b} {vss_node} {vss_node} {arr_nmos} "
                f"L={GATE_WIDTH}n NFIN={p['cell_fins']} NF={nf_k}"
            )
    if p["banks"] == 2:
        # Parallel top-bank M3 branch loading the same central WL driver
        for k in range(segs):
            a = "WL_TOP" if k == 0 else f"WLT_M{k}"
            b = f"WLT_M{k + 1}"
            lines.append(f"RWLT_M{k} {a} {b} {r_seg:.4f}")
            lines.append(f"CWLT_M{k} {b} {vss_node} {c_seg:.4f}f")
            nf_k = q + (1 if k < rem else 0)
            if nf_k > 0:
                lines.append(
                    f"NWLT_LOAD{k} {vss_node} {b} {vss_node} {vss_node} {arr_nmos} "
                    f"L={GATE_WIDTH}n NFIN={p['cell_fins']} NF={nf_k}"
                )
    # Worst-case strap stack + half-strap poly segment to the far row gate WL_FAR
    lines.append(f"RWL_STRAP WL_M{segs} WL_POLY {p['wl_strap_ohm']:.4f}")
    lines.append(f"RWL_POLY WL_POLY WL_FAR {p['wl_poly_half_ohm']:.4f}")
    lines.append(f"CWL_POLY WL_FAR {vss_node} {p['wl_poly_half_ff']:.4f}f")
    return lines


def _sense_leaf_and_latch_lines(
    p: dict[str, Any],
    *,
    nmos: str,
    pmos: str,
    vdd: float,
    sense_nmos: str | None = None,
    post_mux_keeper: bool = False,
    keeper_fins: int = 1,
    keeper_stack: int = 2,
    t_keeper_on_ns: float = 1.1,
    slew_ps: float = 40.0,
    vdd_node: str = "VDD",
    vss_node: str = "0",
) -> list[str]:
    """Drawn post-mux precharge, NAND2 sensor, sample latch, and optional keeper."""
    nf, pf = p["sense_n_fins"], p["sense_p_fins"]
    snf = p.get("sense_nand_n_fins", nf)
    sn_model = sense_nmos or nmos
    lines = [
        # Post-mux sense-node precharge PMOS (SAL & SAR)
        f"NMPL SAL PRECHN {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NMPR SAR PRECHN {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        # Reference side SAR holds high (unselected half-array stays precharged)
        f"CSAR SAR {vss_node} 1.0f",
        # NAND2 sensor
        f"NMPA D SAL {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NMPB D SAR {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NMNA XN SAL {vss_node} {vss_node} {sn_model} L={GATE_WIDTH}n NFIN={snf} NF=1",
        f"NMNB D SAR XN {vss_node} {sn_model} L={GATE_WIDTH}n NFIN={snf} NF=1",
        # Isolated sense/IR diagnostic only. The closed-loop deck in
        # check_self_timed drives both pins from the placed controller.
        f"VSAMPL SAMPLEL 0 {vdd:g}",
        "VSAMPB SAMPLEB 0 0",
        f"NML_NT D SAMPLEL LX {vss_node} {nmos} L={GATE_WIDTH}n NFIN={nf} NF=1",
        f"NML_PT LX SAMPLEB D {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NML_PI LY LX {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NML_NI LY LX {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={nf} NF=1",
        f"NML_PO Q LY {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NML_NO Q LY {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={nf} NF=1",
        f"NML_PF Q SAMPLEL LX {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={pf} NF=1",
        f"NML_NF LX SAMPLEB Q {vss_node} {nmos} L={GATE_WIDTH}n NFIN={nf} NF=1",
        f"CQ Q {vss_node} 1.0f",
    ]
    if post_mux_keeper:
        sl_ns = slew_ps / 1000.0
        # Keeper enable K_ENB falls from VDD -> 0 at t_keeper_on_ns (zero eval contention).
        lines.append(
            f"VKEN K_ENB 0 PWL(0 {vdd:g} {t_keeper_on_ns:g}n {vdd:g} "
            f"{t_keeper_on_ns + sl_ns:g}n 0)"
        )
        nodes = ["SAL", *(f"KSAL_{i}" for i in range(keeper_stack - 1)), vdd_node]
        for i in range(keeper_stack):
            gate = "K_ENB" if i == keeper_stack - 1 else "D"
            lines.append(
                f"NMK_SAL{i} {nodes[i]} {gate} {nodes[i + 1]} {vdd_node} {pmos} "
                f"L={GATE_WIDTH}n NFIN={keeper_fins} NF=1"
            )
    return lines


def _bitline_ladder_lines(
    prefix: str,
    sense_node: str,
    p: dict[str, Any],
    *,
    nmos: str,
    off_cells: int,
    leak_gate_node: str = "0",
    outlier_gate_node: str | None = None,
    segments: int = 16,
    vss_node: str = "0",
) -> tuple[list[str], str]:
    """Distributed M2+lane bitline ladder; returns ``(lines, far_node)``."""
    lines: list[str] = []
    # Lane M4 wire from mux sense node to array edge
    edge_node = f"{prefix}_EDGE"
    lines.append(f"R{prefix}_LANE {sense_node} {edge_node} {p['bl_lane_ohm']:.4f}")
    lines.append(f"C{prefix}_LANE {sense_node} {vss_node} {p['bl_lane_ff'] / 2.0:.4f}f")
    lines.append(f"C{prefix}_EDGE {edge_node} {vss_node} {p['bl_lane_ff'] / 2.0:.4f}f")

    r_seg = p["bl_m2_ohm"] / segments
    c_seg = p["bl_m2_ff"] / segments
    regular_cells = off_cells - (1 if outlier_gate_node is not None and off_cells > 0 else 0)
    q, rem = divmod(max(regular_cells, 0), segments)
    prev = edge_node
    for s in range(segments):
        cur = f"{prefix}_{s + 1}"
        lines.append(f"R{prefix}_{s} {prev} {cur} {r_seg:.4f}")
        lines.append(f"C{prefix}_{s} {cur} {vss_node} {c_seg:.4f}f")
        nf_s = q + (1 if s < rem else 0)
        if nf_s > 0:
            lines.append(
                f"N{prefix}_OFF{s} {cur} {leak_gate_node} {vss_node} {vss_node} "
                f"{nmos} L={GATE_WIDTH}n NFIN={p['cell_fins']} NF={nf_s}"
            )
        prev = cur
    if outlier_gate_node is not None and off_cells > 0:
        # Worst-case single low-Vt outlier sits at the sense edge of the bitline
        lines.append(
            f"N{prefix}_OUTLIER {edge_node} {outlier_gate_node} {vss_node} {vss_node} "
            f"{nmos} L={GATE_WIDTH}n NFIN={p['cell_fins']} NF=1"
        )
    return lines, prev


# ── Analysis 1A: Programmed '1' Weak-Drive Sigma(Vt) Mismatch ─────────────────
@dataclass(frozen=True)
class WeakDrivePoint:
    """Single weak-drive mismatch operating point."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    cell_fins: int
    mux: int
    half_words: int
    dvth_cell_mv: float
    dvth_mux_mv: float
    k_sigma: float
    sal_pre_v: float | None
    sal_min_v: float | None
    sal_droop_mv: float | None
    t_wl_ps: float | None
    t_sense_100mv_ps: float | None
    t_sal_half_ps: float | None
    t_d_ps: float | None
    clk_q_ps: float | None
    q_end_v: float | None
    passed_1ns: bool
    passed_2ns: bool
    passed_4ns: bool


@dataclass(frozen=True)
class WeakDriveSweep:
    """Sweep of weak-drive mismatch from 0 to +240 mV for one geometry & corner."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    cell_fins: int
    mux: int
    half_words: int
    sigma_cell_mv: float
    sigma_mux_mv: float
    points: tuple[WeakDrivePoint, ...]
    max_dvth_pass_2ns_mv: float
    max_k_sigma_pass_2ns: float
    max_dvth_pass_4ns_mv: float
    max_k_sigma_pass_4ns: float


def render_weak_drive_deck(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    dvth_cell_mv: float = 0.0,
    dvth_mux_mv: float = 0.0,
    window_ns: float = 4.0,
    slew_ps: float = 40.0,
    step_ps: float = 2.0,
) -> str:
    """Isolated programmed-``1`` drive diagnostic with a transparent latch."""
    if spec.sequential:
        raise ValueError("use check_self_timed for a sequential ROM")
    p = _sense_and_driver_params(spec)
    vdd = corner.vdd
    half = vdd / 2.0
    cell_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    sense_nmos = f"nmos_{p['sense_nand_n_vt']}"
    t_pre_ns = 0.5
    t_wl_ns = 0.6
    end_ns = t_wl_ns + window_ns
    sl_ns = slew_ps / 1000.0
    dv_cell_v = dvth_cell_mv / 1000.0
    dv_mux_v = dvth_mux_mv / 1000.0

    lines = [
        (f"* NOR ROM weak-drive mismatch: {spec.array.words}x{spec.array.bits} "
        f"M={spec.mux} b={spec.banks} f={p['cell_fins']} {corner.name} "
        f"dVt_cell={dvth_cell_mv:g}mV dVt_mux={dvth_mux_mv:g}mV"),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD 0 {vdd:g}",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
        f"Vysel0 YSEL0 0 {vdd:g}",
        # Series gate-voltage offset on pass-NMOS (higher Vt -> lower effective Vg)
        f"Vshift_mux YSEL0 YSEL0_EFF {dv_mux_v:g}",
    ]
    lines += _wordline_driver_and_rc_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        cell_nmos=cell_nmos,
        vdd=vdd,
        t_wl_ns=t_wl_ns,
        slew_ps=slew_ps,
    )
    # Precharge PMOS + pass-NMOS on selected bitline BL0
    lines += [
        f"NMPM_SEL BL0_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['sense_p_fins']} NF=1",
        f"NMNM_SEL SAL YSEL0_EFF BL0_S 0 {nmos} L={GATE_WIDTH}n NFIN={p['sense_n_fins']} NF=1",
    ]
    # Selected bitline distributed RC ladder + W_half - 1 off programmed cells
    bl_lines, far_node = _bitline_ladder_lines(
        "BL0", "BL0_S", p, nmos=cell_nmos, off_cells=p["half_words"] - 1
    )
    lines += bl_lines
    # Active far-end read bitcell with series gate-voltage Vt offset (+dvth_cell_mv)
    lines += [
        f"Vshift_cell WL_FAR WL_SEL_EFF {dv_cell_v:g}",
        f"Ncell_sel {far_node} WL_SEL_EFF 0 0 {cell_nmos} L={GATE_WIDTH}n NFIN={p['cell_fins']} NF=1",
    ]
    # Unselected M - 1 mux ways (off pass-NMOS + discharging unselected bitline)
    if p["mux"] > 1:
        unselected_mux_nf = p["mux"] - 1
        lines += [
            (f"NMPM_UNS BLU_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n "
            f"NFIN={p['sense_p_fins']} NF={unselected_mux_nf}"),
            (f"NMNM_UNS SAL 0 BLU_S 0 {nmos} L={GATE_WIDTH}n "
            f"NFIN={p['sense_n_fins']} NF={unselected_mux_nf}"),
            f"RBLU_L BLU_S BLU_F {(p['bl_lane_ohm'] + p['bl_m2_ohm']) / unselected_mux_nf:.4f}",
            f"CBLU_S BLU_S 0 {(p['bl_lane_ff'] + p['bl_m2_ff'] / 2.0) * unselected_mux_nf:.4f}f",
            f"CBLU_F BLU_F 0 {(p['bl_m2_ff'] / 2.0) * unselected_mux_nf:.4f}f",
            (f"NBLU_SEL BLU_F WL_FAR 0 0 {cell_nmos} L={GATE_WIDTH}n "
            f"NFIN={p['cell_fins']} NF={unselected_mux_nf}"),
        ]
    lines += _sense_leaf_and_latch_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        sense_nmos=sense_nmos,
        vdd=vdd,
        post_mux_keeper=False,
        slew_ps=slew_ps,
    )
    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        f".measure tran sal_pre FIND v(SAL) AT={t_wl_ns:g}n",
        f".measure tran sal_min MIN v(SAL) FROM={t_wl_ns:g}n TO={end_ns:g}n",
        f".measure tran t_wl TRIG v(PA) VAL={half:g} RISE=1 TARG v(WL_FAR) VAL={half:g} RISE=1",
        (f".measure tran t_sense_100mv TRIG v(WL_FAR) VAL={half:g} RISE=1 "
        f"TARG v(SAL) VAL={vdd - 0.1:g} FALL=1"),
        (f".measure tran t_sal_half TRIG v(WL_FAR) VAL={half:g} RISE=1 "
        f"TARG v(SAL) VAL={half:g} FALL=1"),
        f".measure tran t_d TRIG v(PA) VAL={half:g} RISE=1 TARG v(D) VAL={half:g} RISE=1",
        f".measure tran clk_q TRIG v(PA) VAL={half:g} RISE=1 TARG v(Q) VAL={half:g} RISE=1",
        f".measure tran q_1ns FIND v(Q) AT={t_wl_ns + 1.0:g}n",
        f".measure tran q_2ns FIND v(Q) AT={t_wl_ns + 2.0:g}n",
        f".measure tran q_end FIND v(Q) AT={end_ns:g}n",
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "run",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines)


def run_weak_drive_point(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_cell_mv: float = 0.0,
    dvth_mux_mv: float | None = None,
    include_mux_mismatch: bool = True,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    window_ns: float = 4.0,
    ngspice: str = "ngspice",
) -> WeakDrivePoint:
    """Run one weak-drive BSIM-CMG 107 SPICE simulation."""
    osdi_path = osdi or find_osdi()
    cell_fins = spec.half.bitcell.fins
    mux_fins = spec.sense_lane.n_fins
    sig_cell = sigma_vt_mv(cell_fins)
    k_sig = dvth_cell_mv / sig_cell
    if dvth_mux_mv is None:
        dvth_mux_mv = (
            round(k_sig * sigma_vt_mv(mux_fins), 2) if include_mux_mismatch else 0.0
        )

    def _exec(td: Path) -> WeakDrivePoint:
        models = _write_corner_models(
            corner, _spec_vts(spec), td / f"{corner.name}.pm"
        )
        deck = render_weak_drive_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            dvth_cell_mv=dvth_cell_mv,
            dvth_mux_mv=dvth_mux_mv,
            window_ns=window_ns,
        )
        tag = f"wd_{geometry_name}_{corner.name}_f{cell_fins}_dv{round(dvth_cell_mv)}.sp"
        m = _run_ngspice_measures(td / tag, deck, ngspice=ngspice)
        sal_pre = m.get("sal_pre")
        sal_min = m.get("sal_min")
        droop_mv = (
            round((sal_pre - sal_min) * 1000.0, 2)
            if sal_pre is not None and sal_min is not None
            else None
        )
        t_wl = None if m.get("t_wl") is None else round(m["t_wl"] * 1e12, 2)
        t_s100 = (
            None
            if m.get("t_sense_100mv") is None
            else round(m["t_sense_100mv"] * 1e12, 2)
        )
        t_shalf = (
            None
            if m.get("t_sal_half") is None
            else round(m["t_sal_half"] * 1e12, 2)
        )
        t_d = None if m.get("t_d") is None else round(m["t_d"] * 1e12, 2)
        clk_q = None if m.get("clk_q") is None else round(m["clk_q"] * 1e12, 2)
        q_1ns = m.get("q_1ns")
        q_2ns = m.get("q_2ns")
        q_end = m.get("q_end")
        v_hi = (1.0 - LEVEL_TOLERANCE) * corner.vdd
        return WeakDrivePoint(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            temperature_c=corner.temperature_c,
            cell_fins=cell_fins,
            mux=spec.mux,
            half_words=spec.half.words,
            dvth_cell_mv=round(dvth_cell_mv, 2),
            dvth_mux_mv=round(dvth_mux_mv, 2),
            k_sigma=round(k_sig, 2),
            sal_pre_v=None if sal_pre is None else round(sal_pre, 4),
            sal_min_v=None if sal_min is None else round(sal_min, 4),
            sal_droop_mv=droop_mv,
            t_wl_ps=t_wl,
            t_sense_100mv_ps=t_s100,
            t_sal_half_ps=t_shalf,
            t_d_ps=t_d,
            clk_q_ps=clk_q,
            q_end_v=None if q_end is None else round(q_end, 4),
            passed_1ns=bool(
                clk_q is not None and clk_q <= 1000.0 and q_1ns is not None and q_1ns >= v_hi
            ),
            passed_2ns=bool(
                clk_q is not None and clk_q <= 2000.0 and q_2ns is not None and q_2ns >= v_hi
            ),
            passed_4ns=bool(
                clk_q is not None and clk_q <= 4000.0 and q_end is not None and q_end >= v_hi
            ),
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="rom_wd_") as tmp:
        return _exec(Path(tmp))


def run_weak_drive_sweep(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_values_mv: Sequence[float] = DEFAULT_DVTH_SWEEP_MV,
    include_mux_mismatch: bool = True,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> WeakDriveSweep:
    """Sweep ``+DeltaVt`` from 0 to +240 mV for one geometry and corner."""
    osdi_path = osdi or find_osdi()
    cell_fins = spec.half.bitcell.fins
    mux_fins = spec.sense_lane.n_fins
    sig_cell = sigma_vt_mv(cell_fins)
    sig_mux = sigma_vt_mv(mux_fins)

    def _run_all(base: Path) -> list[WeakDrivePoint]:
        def one(idx_dv: tuple[int, float]) -> WeakDrivePoint:
            idx, dv = idx_dv
            return run_weak_drive_point(
                spec,
                corner,
                geometry_name=geometry_name,
                dvth_cell_mv=dv,
                include_mux_mismatch=include_mux_mismatch,
                osdi=osdi_path,
                work_dir=base / f"pt_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            return list(pool.map(one, enumerate(dvth_values_mv)))

    if work_dir is not None:
        pts = _run_all(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rom_wd_sweep_") as tmp:
            pts = _run_all(Path(tmp))

    pass2 = [pt.dvth_cell_mv for pt in pts if pt.passed_2ns]
    pass4 = [pt.dvth_cell_mv for pt in pts if pt.passed_4ns]
    max2 = max(pass2) if pass2 else -1.0
    max4 = max(pass4) if pass4 else -1.0
    return WeakDriveSweep(
        geometry=geometry_name,
        corner=corner.name,
        vdd=corner.vdd,
        temperature_c=corner.temperature_c,
        cell_fins=cell_fins,
        mux=spec.mux,
        half_words=spec.half.words,
        sigma_cell_mv=round(sig_cell, 2),
        sigma_mux_mv=round(sig_mux, 2),
        points=tuple(pts),
        max_dvth_pass_2ns_mv=max2,
        max_k_sigma_pass_2ns=round(max2 / sig_cell, 2) if max2 >= 0 else 0.0,
        max_dvth_pass_4ns_mv=max4,
        max_k_sigma_pass_4ns=round(max4 / sig_cell, 2) if max4 >= 0 else 0.0,
    )


# ── Analysis 1B: Unprogrammed '0' Leakage-Droop Characterization ──────────────
@dataclass(frozen=True)
class LeakageDroopPoint:
    """Single unprogrammed-``0`` leakage-droop operating point."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    cell_fins: int
    mux: int
    half_words: int
    mismatch_mode: Literal["uniform", "statistical"]
    dvth_leak_mv: float
    k_sigma: float
    post_mux_keeper: bool
    bl_pre_v: float | None
    sal_pre_v: float | None
    bl_droop_1ns_mv: float | None
    bl_droop_5ns_mv: float | None
    bl_droop_20ns_mv: float | None
    sal_droop_1ns_mv: float | None
    sal_droop_5ns_mv: float | None
    sal_droop_20ns_mv: float | None
    d_1ns_v: float | None
    d_5ns_v: float | None
    d_20ns_v: float | None
    i_leak_bl_ua: float | None
    i_leak_mux_ua: float | None
    pass_1ns: bool
    pass_5ns: bool
    pass_20ns: bool


@dataclass(frozen=True)
class LeakageDroopSweep:
    """Leakage-droop sweep across ``-DeltaVt`` for one geometry, corner, and keeper setting."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    cell_fins: int
    mux: int
    half_words: int
    mismatch_mode: Literal["uniform", "statistical"]
    post_mux_keeper: bool
    points: tuple[LeakageDroopPoint, ...]
    needs_post_mux_keeper_hold: bool
    needs_post_mux_keeper_read: bool


def render_leakage_droop_deck(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    dvth_leak_mv: float = 0.0,
    mismatch_mode: Literal["uniform", "statistical"] = "uniform",
    post_mux_keeper: bool = False,
    keeper_fins: int = 1,
    keeper_stack: int = 2,
    window_ns: float = 20.0,
    slew_ps: float = 40.0,
    step_ps: float = 10.0,
) -> str:
    """Render BSIM-CMG 107 deck for unprogrammed-``0`` leakage droop.

    ``dvth_leak_mv >= 0`` specifies the magnitude of negative Vt shift (lower Vt
    -> higher subthreshold leakage, modelled by raising off-device gates by
    ``+dvth_leak_mv`` above VSS).
    """
    if dvth_leak_mv < 0:
        raise ValueError(f"dvth_leak_mv magnitude must be >= 0, got {dvth_leak_mv}")
    p = _sense_and_driver_params(spec)
    vdd = corner.vdd
    cell_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    sense_nmos = f"nmos_{p['sense_nand_n_vt']}"
    t_pre_ns = 0.5
    t_wl_ns = 0.6
    end_ns = t_wl_ns + window_ns
    sl_ns = slew_ps / 1000.0
    sig_cell = sigma_vt_mv(p["cell_fins"])
    sig_mux = sigma_vt_mv(p["sense_n_fins"])
    k_sig = dvth_leak_mv / sig_cell

    if mismatch_mode == "uniform":
        # Explicit global -DeltaVt applied to all W_half - 1 leaking bitcells
        # and Pelgrom-scaled shift on the M - 1 off pass-NMOS mux devices.
        bg_shift_v = dvth_leak_mv / 1000.0
        outlier_shift_v: float | None = None
        mux_off_shift_v = (k_sig * sig_mux) / 1000.0
    elif mismatch_mode == "statistical":
        # Realistic random per-cell N(0, sigma^2) population:
        # E[exp(-dVt/Se)] = exp(sigma^2 / (2*Se^2)) => effective uniform shift
        # DeltaVt_eff = sigma^2 / (2*Se), plus 1 worst-case -k*sigma outlier cell!
        eff_mean_mv = (sig_cell**2) / (2.0 * corner.subthreshold_se_mv)
        bg_shift_v = eff_mean_mv / 1000.0 if dvth_leak_mv > 0 else 0.0
        outlier_shift_v = dvth_leak_mv / 1000.0
        mux_off_shift_v = (k_sig * sig_mux) / 1000.0
    else:
        raise ValueError(f"unknown mismatch_mode: {mismatch_mode!r}")

    lines = [
        (f"* NOR ROM leakage droop: {spec.array.words}x{spec.array.bits} "
        f"M={spec.mux} b={spec.banks} f={p['cell_fins']} {corner.name} "
        f"mode={mismatch_mode} dVt=-{dvth_leak_mv:g}mV keeper={post_mux_keeper}"),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD 0 {vdd:g}",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
        f"Vysel0 YSEL0 0 {vdd:g}",
        # Gate bias sources implementing -DeltaVt shifts on leaking devices
        f"Vleak_bg G_LEAK_BG 0 {bg_shift_v:g}",
        f"Vmux_off G_MUX_OFF 0 {mux_off_shift_v:g}",
    ]
    if outlier_shift_v is not None:
        lines.append(f"Vleak_out G_LEAK_OUT 0 {outlier_shift_v:g}")

    # Zero-volt ammeters measuring BL-cell leakage vs off-pass-NMOS leakage out of SAL
    lines += [
        f"NMPM_SEL BL0_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['sense_p_fins']} NF=1",
        "Vmeas_bl SAL SAL_BL 0",
        f"NMNM_SEL SAL_BL YSEL0 BL0_S 0 {nmos} L={GATE_WIDTH}n NFIN={p['sense_n_fins']} NF=1",
    ]
    bl_lines, _ = _bitline_ladder_lines(
        "BL0",
        "BL0_S",
        p,
        nmos=cell_nmos,
        off_cells=p["half_words"] - 1,
        leak_gate_node="G_LEAK_BG",
        outlier_gate_node="G_LEAK_OUT" if outlier_shift_v is not None else None,
    )
    lines += bl_lines

    # M - 1 unselected bitlines: precharged to VDD, then discharged to 0 V when WL fires
    # (worst case: every unselected way on the active wordline is programmed '1').
    if p["mux"] > 1:
        unselected = p["mux"] - 1
        lines += [
            "Vmeas_mux SAL SAL_MUX 0",
            (f"Vbl_uns BL_UNS 0 PWL(0 {vdd:g} {t_wl_ns:g}n {vdd:g} "
            f"{t_wl_ns + 0.15:g}n 0)"),
            (f"NMNM_UNS SAL_MUX G_MUX_OFF BL_UNS 0 {nmos} L={GATE_WIDTH}n "
            f"NFIN={p['sense_n_fins']} NF={unselected}"),
        ]
    else:
        lines += [
            "Vmeas_mux SAL SAL_MUX 0",
            "Rdummy_mux SAL_MUX SAL 1e12",
        ]

    lines += _sense_leaf_and_latch_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        sense_nmos=sense_nmos,
        vdd=vdd,
        post_mux_keeper=post_mux_keeper,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
        t_keeper_on_ns=t_wl_ns + 0.4,
        slew_ps=slew_ps,
    )
    t1 = t_wl_ns + 1.0
    t5 = min(t_wl_ns + 5.0, end_ns)
    t20 = end_ns
    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        f".measure tran bl_pre FIND v(BL0_S) AT={t_wl_ns:g}n",
        f".measure tran sal_pre FIND v(SAL) AT={t_wl_ns:g}n",
        f".measure tran bl_1ns FIND v(BL0_S) AT={t1:g}n",
        f".measure tran bl_5ns FIND v(BL0_S) AT={t5:g}n",
        f".measure tran bl_20ns FIND v(BL0_S) AT={t20:g}n",
        f".measure tran sal_1ns FIND v(SAL) AT={t1:g}n",
        f".measure tran sal_5ns FIND v(SAL) AT={t5:g}n",
        f".measure tran sal_20ns FIND v(SAL) AT={t20:g}n",
        f".measure tran d_1ns FIND v(D) AT={t1:g}n",
        f".measure tran d_5ns FIND v(D) AT={t5:g}n",
        f".measure tran d_20ns FIND v(D) AT={t20:g}n",
        f".measure tran i_leak_bl FIND i(Vmeas_bl) AT={t1:g}n",
        f".measure tran i_leak_mux FIND i(Vmeas_mux) AT={t1:g}n",
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "run",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines)


def run_leakage_droop_point(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_leak_mv: float = 0.0,
    mismatch_mode: Literal["uniform", "statistical"] = "uniform",
    post_mux_keeper: bool = False,
    keeper_fins: int = 1,
    keeper_stack: int = 2,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    window_ns: float = 20.0,
    ngspice: str = "ngspice",
) -> LeakageDroopPoint:
    """Run one unprogrammed-``0`` leakage-droop BSIM-CMG 107 SPICE simulation."""
    osdi_path = osdi or find_osdi()
    cell_fins = spec.half.bitcell.fins
    sig_cell = sigma_vt_mv(cell_fins)
    k_sig = dvth_leak_mv / sig_cell

    def _exec(td: Path) -> LeakageDroopPoint:
        models = _write_corner_models(
            corner, _spec_vts(spec), td / f"{corner.name}.pm"
        )
        deck = render_leakage_droop_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            dvth_leak_mv=dvth_leak_mv,
            mismatch_mode=mismatch_mode,
            post_mux_keeper=post_mux_keeper,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
            window_ns=window_ns,
        )
        ktag = "k1" if post_mux_keeper else "k0"
        tag = f"ld_{geometry_name}_{corner.name}_f{cell_fins}_{mismatch_mode}_{ktag}_dv{round(dvth_leak_mv)}.sp"
        m = _run_ngspice_measures(td / tag, deck, ngspice=ngspice)

        def droop(pre: float | None, val: float | None) -> float | None:
            if pre is None or val is None:
                return None
            return round(max(0.0, (pre - val) * 1000.0), 2)

        bl_pre, sal_pre = m.get("bl_pre"), m.get("sal_pre")
        sal_1, sal_5, sal_20 = m.get("sal_1ns"), m.get("sal_5ns"), m.get("sal_20ns")
        d_1, d_5, d_20 = m.get("d_1ns"), m.get("d_5ns"), m.get("d_20ns")
        sal_floor = DROOP_LIMIT_FRAC * corner.vdd
        d_ceil = LEVEL_TOLERANCE * corner.vdd

        def ok(sal_v: float | None, d_v: float | None) -> bool:
            return (
                sal_v is not None
                and d_v is not None
                and sal_v >= sal_floor
                and d_v <= d_ceil
            )

        i_bl = m.get("i_leak_bl")
        i_mux = m.get("i_leak_mux")
        return LeakageDroopPoint(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            temperature_c=corner.temperature_c,
            cell_fins=cell_fins,
            mux=spec.mux,
            half_words=spec.half.words,
            mismatch_mode=mismatch_mode,
            dvth_leak_mv=round(dvth_leak_mv, 2),
            k_sigma=round(k_sig, 2),
            post_mux_keeper=post_mux_keeper,
            bl_pre_v=None if bl_pre is None else round(bl_pre, 4),
            sal_pre_v=None if sal_pre is None else round(sal_pre, 4),
            bl_droop_1ns_mv=droop(bl_pre, m.get("bl_1ns")),
            bl_droop_5ns_mv=droop(bl_pre, m.get("bl_5ns")),
            bl_droop_20ns_mv=droop(bl_pre, m.get("bl_20ns")),
            sal_droop_1ns_mv=droop(sal_pre, sal_1),
            sal_droop_5ns_mv=droop(sal_pre, sal_5),
            sal_droop_20ns_mv=droop(sal_pre, sal_20),
            d_1ns_v=None if d_1 is None else round(d_1, 4),
            d_5ns_v=None if d_5 is None else round(d_5, 4),
            d_20ns_v=None if d_20 is None else round(d_20, 4),
            i_leak_bl_ua=None if i_bl is None else round(i_bl * 1e6, 4),
            i_leak_mux_ua=None if i_mux is None else round(i_mux * 1e6, 4),
            pass_1ns=ok(sal_1, d_1),
            pass_5ns=ok(sal_5, d_5),
            pass_20ns=ok(sal_20, d_20),
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="rom_ld_") as tmp:
        return _exec(Path(tmp))


def run_leakage_droop_sweep(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_values_mv: Sequence[float] = (0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0),
    mismatch_mode: Literal["uniform", "statistical"] = "statistical",
    post_mux_keeper: bool = False,
    keeper_fins: int = 1,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> LeakageDroopSweep:
    """Sweep ``-DeltaVt`` leakage droop for one geometry, corner, and keeper setting."""
    osdi_path = osdi or find_osdi()
    cell_fins = spec.half.bitcell.fins

    def _run_all(base: Path) -> list[LeakageDroopPoint]:
        def one(idx_dv: tuple[int, float]) -> LeakageDroopPoint:
            idx, dv = idx_dv
            return run_leakage_droop_point(
                spec,
                corner,
                geometry_name=geometry_name,
                dvth_leak_mv=dv,
                mismatch_mode=mismatch_mode,
                post_mux_keeper=post_mux_keeper,
                keeper_fins=keeper_fins,
                osdi=osdi_path,
                work_dir=base / f"pt_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            return list(pool.map(one, enumerate(dvth_values_mv)))

    if work_dir is not None:
        pts = _run_all(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="rom_ld_sweep_") as tmp:
            pts = _run_all(Path(tmp))

    needs_read = any(not pt.pass_1ns for pt in pts)
    needs_hold = any(not pt.pass_5ns or not pt.pass_20ns for pt in pts)
    return LeakageDroopSweep(
        geometry=geometry_name,
        corner=corner.name,
        vdd=corner.vdd,
        temperature_c=corner.temperature_c,
        cell_fins=cell_fins,
        mux=spec.mux,
        half_words=spec.half.words,
        mismatch_mode=mismatch_mode,
        post_mux_keeper=post_mux_keeper,
        points=tuple(pts),
        needs_post_mux_keeper_hold=needs_hold,
        needs_post_mux_keeper_read=needs_read,
    )


# ── Analysis 2: Physical Distributed Power-Grid (VSS/VDD) IR-Drop R-Mesh ─────
PdnTier = Literal["edge_pins", "m3_ring", "m5_mesh"]


@dataclass(frozen=True)
class PowerGridMesh:
    """Physical distributed R-C mesh of the drawn NOR-ROM VSS and VDD grids."""

    geometry: str
    words: int
    bits: int
    mux: int
    banks: int
    cell_fins: int
    strap_every: int
    pdn_tier: PdnTier
    simultaneous_logical_bits: int
    simultaneous_physical_bits: int
    unselected_density: float
    active_tile: int
    active_x_um: float
    macro_width_um: float
    macro_height_um: float
    half_width_um: float
    bank_height_um: float
    lane_width_um: float
    tiles_per_half: int
    strap_count: int
    x_slice_tiles: tuple[int, ...]
    x_slice_centers_um: tuple[float, ...]
    active_slice_idx: int
    strap_ys_um: tuple[float, ...]
    resistors: tuple[tuple[str, str, str, float], ...]  # (name, n1, n2, ohms)
    capacitors: tuple[tuple[str, str, str, float], ...]  # (name, n1, n2, ff)
    #: ``(node, phys_bl_weight, sense_leaf_weight, y_um)`` per injection cluster.
    vss_injection_nodes: tuple[tuple[str, int, int, float], ...]
    vss_mid_strap_node: str
    vss_mid_strap_y_um: float
    vdd_decoder_node: str
    vdd_lane_node: str
    r_vss_pin_equiv_ohm: float
    r_vdd_pin_equiv_ohm: float
    r_active_m1_strap_span_ohm: float


def _graded_tile_slices(
    total_tiles: int, active_tile: int
) -> tuple[list[int], int]:
    """Partition ``total_tiles`` into geometric slices keeping 1-tile resolution at ``active_tile``."""
    if not 0 <= active_tile < total_tiles:
        raise ValueError(f"active_tile {active_tile} outside 0..{total_tiles - 1}")

    def expand(count: int) -> list[int]:
        out: list[int] = []
        rem = count
        step = 1
        while rem > 0:
            take = min(step, rem)
            out.append(take)
            rem -= take
            step = min(step * 2, 64)
        return out

    left = list(reversed(expand(active_tile)))
    right = expand(total_tiles - 1 - active_tile)
    slices = left + [1] + right
    assert sum(slices) == total_tiles
    return slices, len(left)


def _apportion_integer_weights(total: int, capacities: Sequence[int]) -> list[int]:
    """Apportion ``total`` integer items proportionally across ``capacities``."""
    if total <= 0:
        return [0] * len(capacities)
    cap_sum = sum(capacities)
    if cap_sum <= 0:
        raise ValueError("capacities must sum to a positive integer")
    raw = [total * c / cap_sum for c in capacities]
    floors = [math.floor(x) for x in raw]
    rem = total - sum(floors)
    order = sorted(
        range(len(capacities)),
        key=lambda i: (raw[i] - floors[i], capacities[i]),
        reverse=True,
    )
    for i in order[:rem]:
        floors[i] += 1
    assert sum(floors) == total
    return floors


def _resolve_unselected_density(
    spec: RomDecoderSpec, unselected_density: float | None
) -> float:
    """Resolve ``unselected_density`` from ``spec.selective_precharge`` when ``None``."""
    if unselected_density is None:
        return 0.0 if spec.selective_precharge else 1.0
    if not 0.0 <= unselected_density <= 1.0:
        raise ValueError(
            f"unselected_density must be in [0.0, 1.0], got {unselected_density}"
        )
    return float(unselected_density)


def _resolve_pdn_tier_and_pitch(
    spec: RomDecoderSpec,
    pdn_tier: PdnTier | None,
    m5_strap_pitch_um: float | None,
) -> tuple[PdnTier, float]:
    """Resolve ``pdn_tier`` and ``m5_strap_pitch_um`` from ``spec.m5_mesh`` when omitted."""
    resolved_tier: PdnTier = (
        ("m5_mesh" if spec.m5_mesh else "m3_ring") if pdn_tier is None else pdn_tier
    )
    resolved_pitch = (
        (float(spec.m5_mesh_pitch_um) if spec.m5_mesh else 10.0)
        if m5_strap_pitch_um is None
        else float(m5_strap_pitch_um)
    )
    if not math.isfinite(resolved_pitch) or resolved_pitch <= 0.0:
        raise ValueError(
            f"m5_strap_pitch_um must be a finite positive float, got {resolved_pitch}"
        )
    return resolved_tier, resolved_pitch


def build_power_grid_mesh(
    spec: RomDecoderSpec,
    *,
    geometry_name: str,
    pdn_tier: PdnTier | None = None,
    active_tile: int | None = None,
    simultaneous_bits: int = 148,
    unselected_density: float | None = None,
    m5_strap_pitch_um: float | None = None,
    m5_strap_width_nm: float = 192.0,
) -> PowerGridMesh:
    """Build the distributed VSS + VDD R-C mesh directly from drawn ``RomDecoderSpec``.

    In the drawn column-muxed NOR ROM (`rom_sense.py`), global precharge
    (``spec.selective_precharge=False``) precharges all ``mux`` physical
    bitlines per logical bit so an active wordline discharges up to
    ``(bits // banks) * mux`` physical bitlines in parallel, whereas
    ``spec.selective_precharge=True`` precharges only the 1 selected way:

    - ``unselected_density = None`` (default): auto-resolves to ``0.0`` when
      ``spec.selective_precharge=True`` and ``1.0`` when
      ``spec.selective_precharge=False``.
    - ``unselected_density = 1.0``: worst-case all-``1`` physical wordline
      (all ``simultaneous_bits * mux`` physical bitlines discharge).
    - ``unselected_density = 0.5``: all-``1`` selected logical bits plus 50%
      programmed unselected mux ways (typical dense LLM weights).
    - ``unselected_density = 0.0``: selected logical bits only (selective
      precharge).

    Sense-leaf ``D`` switching is always decoupled to the ``simultaneous_bits``
    selected logical leaves (unselected ways are isolated by off pass-NMOS).
    """
    resolved_density = _resolve_unselected_density(spec, unselected_density)
    resolved_tier, resolved_pitch = _resolve_pdn_tier_and_pitch(
        spec, pdn_tier, m5_strap_pitch_um
    )
    half = spec.half
    tiles = half.tiles
    t_sel = tiles // 2 if active_tile is None else active_tile
    tile_um = half.bitcell.width / 1000.0
    half_w_um = half.width / 1000.0
    lane_w_um = (spec.right_x - half.width) / 1000.0
    bank_h_um = spec.cells.height / 1000.0
    lo_x, hi_x = spec.rows_span
    macro_w_um = (hi_x - lo_x) / 1000.0
    macro_h_um = (
        (spec.top_array_y + spec.top_cells.height) / 1000.0
        if spec.banks == 2
        else (spec.y0 + spec.height) / 1000.0
    )
    vdd_stripe_y_um = spec.vdd_stripe_y / 1000.0
    strap_ys_um = tuple((y + STRAP_VSS_Y) / 1000.0 for y in half.strap_ys)
    n_straps = len(strap_ys_um)
    # Y-levels: all M2 VSS strap rows (0..n_straps-1) + top M2 VSS bar (n_straps).
    y_levels = [*strap_ys_um, bank_h_um]

    slices, active_idx = _graded_tile_slices(tiles, t_sel)
    centers: list[float] = []
    cursor = 0
    for count in slices:
        centers.append((cursor + count / 2.0) * tile_um)
        cursor += count
    active_x_um = centers[active_idx]

    resistors: list[tuple[str, str, str, float]] = []
    capacitors: list[tuple[str, str, str, float]] = []

    def add_r(name: str, a: str, b: str, ohm: float) -> None:
        resistors.append((name, a, b, max(ohm, 1e-3)))

    def add_c(name: str, a: str, b: str, ff: float) -> None:
        if ff > 0:
            capacitors.append((name, a, b, ff))

    # ── 1. Array 2D VSS mesh: M1 vertical columns + V1 vias + M2 horizontal straps ──
    # Active tile's bottom strap span gets an explicit midpoint node to capture
    # exact intra-strap-group parabolic M1 IR drop (critical for strap_every=16/32/64!).
    has_mid = n_straps >= 2
    y_mid_um = (
        (y_levels[0] + y_levels[1]) / 2.0 if has_mid else (y_levels[0] + bank_h_um) / 2.0
    )
    mid_node = f"vss_m1_c{active_idx}_mid"
    r_span_m1 = (y_levels[1] - y_levels[0]) * M1_OHM_PER_UM if has_mid else bank_h_um * M1_OHM_PER_UM

    for j, count in enumerate(slices):
        for k in range(len(y_levels)):
            m1_n = f"vss_m1_c{j}_r{k}"
            m2_n = f"vss_m2_c{j}_r{k}"
            # V1 array connecting M1 column(s) to horizontal M2 strap / top VSS bar
            add_r(f"RV1_c{j}_r{k}", m1_n, m2_n, V1_OHM / count)
            if k + 1 < len(y_levels):
                dy = y_levels[k + 1] - y_levels[k]
                next_m1 = f"vss_m1_c{j}_r{k + 1}"
                if j == active_idx and k == 0:
                    # Split active column's bottom strap span at mid_node
                    add_r(f"RM1_c{j}_r0a", m1_n, mid_node, (dy / 2.0) * M1_OHM_PER_UM)
                    add_r(f"RM1_c{j}_r0b", mid_node, next_m1, (dy / 2.0) * M1_OHM_PER_UM)
                else:
                    add_r(f"RM1_c{j}_r{k}", m1_n, next_m1, (dy * M1_OHM_PER_UM) / count)
                # Intrinsic M1 wire capacitance to substrate
                add_c(f"CM1_c{j}_r{k}", m1_n, "0", dy * WIRE_FF_PER_UM * count)

    for k in range(len(y_levels)):
        for j in range(len(slices) - 1):
            dx = centers[j + 1] - centers[j]
            add_r(
                f"RM2_r{k}_s{j}",
                f"vss_m2_c{j}_r{k}",
                f"vss_m2_c{j + 1}_r{k}",
                dx * M2_OHM_PER_UM,
            )
            add_c(f"CM2_r{k}_s{j}", f"vss_m2_c{j}_r{k}", "0", dx * WIRE_FF_PER_UM)

    # ── 2. Top M2 VSS bar connections to outer & center-lane M3 VSS straps ──
    top_r = len(y_levels) - 1
    left_edge_bar = f"vss_m2_c0_r{top_r}"
    right_edge_bar = f"vss_m2_c{len(slices) - 1}_r{top_r}"
    # Outer left M3 VSS strap sits ~0.2 um past x=0; lane M3 VSS strap sits across lane_w/2
    r_bar_left = max(centers[0], 0.162) * M2_OHM_PER_UM + V2_OHM
    r_bar_lane = max(half_w_um - centers[-1] + lane_w_um / 2.0, 0.5) * M2_OHM_PER_UM + V2_OHM
    add_r("RBAR_VSS_L", left_edge_bar, "vss_m3_outer", r_bar_left)
    add_r("RBAR_VSS_LANE", right_edge_bar, "vss_m3_lane", r_bar_lane)

    # For banks=2, both banks share the outer & lane M3 VSS straps (symmetric load ->
    # effective strap impedance seen by one half-bank doubles along shared pins/straps).
    shared_bank_scale = 2.0 if spec.banks == 2 else 1.0

    # Drawn M5 edge pin riser resistance (24 nm M5 from y=0 up to VSS strap landing + V3 + V4)
    r_m5_vss_outer = (bank_h_um * M5_OHM_PER_UM + V3_OHM + V4_OHM) * shared_bank_scale
    # Center lane has 2 VSS M3 straps (lane + latch row), shared by left & right halves
    r_m5_vss_lane = (
        ((bank_h_um * 0.5) * M5_OHM_PER_UM + V3_OHM + V4_OHM)
        * shared_bank_scale
        / 2.0
    )

    if resolved_tier == "edge_pins":
        # Exact as-drawn macro bottom-edge M5 VSS pins
        add_r("RM5_VSS_OUTER", "vss_m3_outer", "vss_ext_ret", r_m5_vss_outer)
        add_r("RM5_VSS_LANE", "vss_m3_lane", "vss_ext_ret", r_m5_vss_lane)
        r_vss_pin_eq = 1.0 / (1.0 / r_m5_vss_outer + 1.0 / r_m5_vss_lane)
    elif resolved_tier == "m3_ring":
        # Ideal external PDN tied directly to the macro's M3 VSS straps (top bar V2 already included)
        add_r("RPDN_VSS_OUTER", "vss_m3_outer", "vss_ext_ret", 0.5)
        add_r("RPDN_VSS_LANE", "vss_m3_lane", "vss_ext_ret", 0.5)
        r_vss_pin_eq = 0.25
    elif resolved_tier == "m5_mesh":
        # Phase-2 reinforced over-array vertical M5/M6 VSS straps every resolved_pitch,
        # landing via V4+V3+V2 stacks onto every M2 VSS strap row (or every other strap row).
        add_r("RPDN_VSS_OUTER", "vss_m3_outer", "vss_ext_ret", 0.5)
        add_r("RPDN_VSS_LANE", "vss_m3_lane", "vss_ext_ret", 0.5)
        r_m5_wide_per_um = wire_ohm_per_um("M5", m5_strap_width_nm)
        r_via_stack = V2_OHM + V3_OHM + V4_OHM  # 1 via stack per strap crossing (56.1 Ohm)
        # Drop vertical M5 straps with an even count so x = 0 and x = half_w_um
        # are strapped while x = half_w_um / 2 (default active tile) sits at
        # true worst-case mid-pitch between adjacent M5 straps (no odd/even aliasing).
        n_straps_x = max(2, round(half_w_um / resolved_pitch) + 1)
        if n_straps_x % 2 == 1:
            n_straps_x += 1
        strap_xs = [i * half_w_um / (n_straps_x - 1) for i in range(n_straps_x)]
        chosen_js = sorted(
            {min(range(len(centers)), key=lambda j: abs(centers[j] - sx)) for sx in strap_xs}
        )
        for j in chosen_js:
            # Top & bottom ends of each vertical M5 strap tie to external M6/M7 PDN ring
            for k in range(len(y_levels)):
                m5_n = f"vss_m5_c{j}_r{k}"
                add_r(f"RVSTACK_c{j}_r{k}", f"vss_m2_c{j}_r{k}", m5_n, r_via_stack)
                if k + 1 < len(y_levels):
                    dy = y_levels[k + 1] - y_levels[k]
                    add_r(
                        f"RM5MESH_c{j}_r{k}",
                        m5_n,
                        f"vss_m5_c{j}_r{k + 1}",
                        dy * r_m5_wide_per_um,
                    )
            add_r(f"RPDN_M5TOP_c{j}", f"vss_m5_c{j}_r{top_r}", "vss_ext_ret", 0.5)
            add_r(f"RPDN_M5BOT_c{j}", f"vss_m5_c{j}_r0", "vss_ext_ret", 0.5)
        r_vss_pin_eq = 0.5 / max(len(chosen_js), 1)
    else:
        raise ValueError(f"unknown pdn_tier: {resolved_tier!r}")

    # ── 3. VDD grid: M5 pins -> M4 VDD stripe -> M3 outer/lane straps -> M1 decoder/lane rails ──
    # Distance from active WL driver (at active_x_um) along decoder M1 VDD rail to nearest M3 VDD strap
    dist_dec_m1_um = min(active_x_um, half_w_um - active_x_um)
    # Two parallel paths along the decoder row's M1 VDD rail (to outer M3 & lane M3 via M4 stripe)
    r_dec_m1_outer = max(active_x_um, 0.5) * M1_OHM_PER_UM + V1_OHM + V2_OHM
    r_dec_m1_lane = max(half_w_um - active_x_um, 0.5) * M1_OHM_PER_UM + V1_OHM + V2_OHM
    # M3 VDD strap from decoder rail down to M4 VDD stripe (height ~ dec_h/2)
    r_dec_m3 = (spec.height / 2000.0) * M3_OHM_PER_UM + V3_OHM
    # Sense-lane M3 VDD strap (half height of lane)
    r_lane_m3 = (bank_h_um / 2.0) * M3_OHM_PER_UM + V3_OHM
    # M4 VDD stripe bridging outer M3 VDD strap to center-lane M3 VDD strap
    r_m4_stripe = half_w_um * M4_OHM_PER_UM
    # M5 edge pins landing onto the M4 VDD stripe (4 pins across macro: 2 per half-macro)
    r_m5_vdd_pin = (vdd_stripe_y_um * M5_OHM_PER_UM + V4_OHM) * shared_bank_scale

    vdd_dec = "vdd_dec_local"
    vdd_lane = "vdd_lane_local"
    add_r("RDEC_M1_L", vdd_dec, "vdd_m3_outer", r_dec_m1_outer)
    add_r("RDEC_M1_R", vdd_dec, "vdd_m3_lane_top", r_dec_m1_lane)
    add_r("RDEC_M3_L", "vdd_m3_outer", "vdd_stripe_outer", r_dec_m3)
    add_r("RDEC_M3_R", "vdd_m3_lane_top", "vdd_stripe_lane", r_dec_m3)
    add_r("RM4_VDD_STRIPE", "vdd_stripe_outer", "vdd_stripe_lane", r_m4_stripe)
    add_r("RLANE_M3_VDD", vdd_lane, "vdd_stripe_lane", r_lane_m3)

    if resolved_tier == "edge_pins":
        add_r("RM5_VDD_OUTER", "vdd_stripe_outer", "VDD_EXT", r_m5_vdd_pin)
        add_r("RM5_VDD_LANE", "vdd_stripe_lane", "VDD_EXT", r_m5_vdd_pin / 2.0)
        r_vdd_pin_eq = 1.0 / (1.0 / r_m5_vdd_pin + 2.0 / r_m5_vdd_pin)
    elif resolved_tier == "m3_ring":
        add_r("RPDN_VDD_OUTER", "vdd_stripe_outer", "VDD_EXT", 0.5)
        add_r("RPDN_VDD_LANE", "vdd_stripe_lane", "VDD_EXT", 0.5)
        r_vdd_pin_eq = 0.25
    else:  # m5_mesh: reinforced dual wide M5/M6 VDD straps over decoder & sense lane
        r_m5_wide_vdd = (
            wire_ohm_per_um("M5", 2.0 * m5_strap_width_nm)
        ) * (bank_h_um / 4.0) + (V3_OHM + V4_OHM) / 4.0
        add_r("RPDN_VDD_OUTER", "vdd_stripe_outer", "VDD_EXT", 0.5)
        add_r("RPDN_VDD_LANE", "vdd_stripe_lane", "VDD_EXT", 0.5)
        add_r("RM5_VDD_DEC_LOCAL", vdd_dec, "VDD_EXT", min(r_m5_wide_vdd, 10.0))
        add_r("RM5_VDD_LANE_LOCAL", vdd_lane, "VDD_EXT", min(r_m5_wide_vdd, 10.0))
        r_vdd_pin_eq = 0.2

    # Intrinsic VDD-to-VSS decoupling capacitance from idle decoder & sense-lane fins
    (nn, np_), (dn, dp) = spec.cell_fins[:2]
    decoder_fins = spec.wl_words * (
        (nn + np_) * 2 * spec.nand_fingers + (dn + dp) * spec.driver_fingers
    )
    lane_fins = spec.array.bits * (
        (spec.sense_lane.n_fins + spec.sense_lane.p_fins) * (6 + 2 * spec.mux)
    )
    c_dec_decap_ff = decoder_fins * GATE_FF_PER_FIN_ESTIMATE * 0.5
    c_lane_decap_ff = lane_fins * GATE_FF_PER_FIN_ESTIMATE * 0.5
    add_c("CDECAP_DEC", vdd_dec, "vss_m3_outer", c_dec_decap_ff)
    add_c("CDECAP_LANE", vdd_lane, "vss_m3_lane", c_lane_decap_ff)
    _ = dist_dec_m1_um  # documented geometry metric

    # ── 4. Distribute mux-aware physical BL discharge & logical sense-leaf weights ──
    # Logical selected bits per bank (switching sense-leaf D outputs):
    logical_this_bank = max(1, -(-simultaneous_bits // spec.banks))
    # Physical discharging bitlines per bank on the active wordline:
    # selected logical bits (all '1') + resolved_density * (mux - 1) * logical_this_bank
    phys_this_bank = max(
        logical_this_bank,
        round(logical_this_bank * (1.0 + resolved_density * (spec.mux - 1))),
    )
    total_phys_bits = phys_this_bank * spec.banks
    # Proportional to actual physical bit rows inside each strap group g:
    bank_phys_rows = half.bits
    group_rows = [
        min(half.strap_every, max(bank_phys_rows - g * half.strap_every, 1))
        for g in range(n_straps)
    ]
    phys_per_group = _apportion_integer_weights(phys_this_bank, group_rows)
    sense_per_group = _apportion_integer_weights(logical_this_bank, group_rows)

    injection: list[tuple[str, int, int, float]] = []
    for g in range(n_straps):
        pw = phys_per_group[g]
        sw = sense_per_group[g]
        if pw <= 0 and sw <= 0:
            continue
        if g == 0 and has_mid and pw >= 2:
            pw_mid = pw // 2
            pw_bot = pw - pw_mid
            sw_mid = sw // 2
            sw_bot = sw - sw_mid
            injection.append((f"vss_m1_c{active_idx}_r0", pw_bot, sw_bot, y_levels[0]))
            injection.append((mid_node, pw_mid, sw_mid, y_mid_um))
        else:
            injection.append((f"vss_m1_c{active_idx}_r{g}", pw, sw, y_levels[g]))

    return PowerGridMesh(
        geometry=geometry_name,
        words=spec.array.words,
        bits=spec.array.bits,
        mux=spec.mux,
        banks=spec.banks,
        cell_fins=half.bitcell.fins,
        strap_every=half.strap_every,
        pdn_tier=resolved_tier,
        simultaneous_logical_bits=simultaneous_bits,
        simultaneous_physical_bits=total_phys_bits,
        unselected_density=resolved_density,
        active_tile=t_sel,
        active_x_um=round(active_x_um, 3),
        macro_width_um=round(macro_w_um, 2),
        macro_height_um=round(macro_h_um, 2),
        half_width_um=round(half_w_um, 2),
        bank_height_um=round(bank_h_um, 2),
        lane_width_um=round(lane_w_um, 2),
        tiles_per_half=tiles,
        strap_count=n_straps,
        x_slice_tiles=tuple(slices),
        x_slice_centers_um=tuple(round(c, 3) for c in centers),
        active_slice_idx=active_idx,
        strap_ys_um=tuple(round(y, 3) for y in strap_ys_um),
        resistors=tuple(resistors),
        capacitors=tuple(capacitors),
        vss_injection_nodes=tuple(injection),
        vss_mid_strap_node=mid_node,
        vss_mid_strap_y_um=round(y_mid_um, 3),
        vdd_decoder_node=vdd_dec,
        vdd_lane_node=vdd_lane,
        r_vss_pin_equiv_ohm=round(r_vss_pin_eq, 2),
        r_vdd_pin_equiv_ohm=round(r_vdd_pin_eq, 2),
        r_active_m1_strap_span_ohm=round(r_span_m1, 2),
    )


@dataclass(frozen=True)
class IrDropResult:
    """Dynamic IR-drop and read-delay-degradation result for one configuration."""

    geometry: str
    corner: str
    vdd: float
    cell_fins: int
    strap_every: int
    pdn_tier: PdnTier
    simultaneous_bits: int
    simultaneous_physical_bits: int
    unselected_density: float
    macro_size_um: str
    active_x_um: float
    worst_vss_location: str
    peak_vss_bounce_mv: float
    peak_vss_bounce_pct: float
    peak_vss_top_bar_mv: float
    peak_vss_m3_strap_mv: float
    peak_vdd_droop_dec_mv: float
    peak_vdd_droop_lane_mv: float
    peak_vdd_droop_mv: float
    peak_vdd_droop_pct: float
    peak_total_vss_current_ma: float
    t_sense_ideal_ps: float | None
    t_sense_ir_ps: float | None
    delay_degradation_ps: float | None
    delay_degradation_pct: float | None
    passed_5pct_ir: bool


def render_ir_drop_deck(
    spec: RomDecoderSpec,
    mesh: PowerGridMesh,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    ideal_supply: bool = False,
    window_ns: float = 2.0,
    slew_ps: float = 40.0,
    step_ps: float = 5.0,
) -> str:
    """Render coupled BSIM-CMG 107 + distributed R-mesh dynamic IR-drop deck."""
    p = _sense_and_driver_params(spec)
    vdd = corner.vdd
    half = vdd / 2.0
    cell_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    sense_nmos = f"nmos_{p['sense_nand_n_vt']}"
    t_pre_ns = 0.4
    t_wl_ns = 0.5
    end_ns = t_wl_ns + window_ns
    sl_ns = slew_ps / 1000.0

    lines = [
        (f"* NOR ROM dynamic IR drop: {mesh.geometry} f={mesh.cell_fins} "
        f"s={mesh.strap_every} tier={mesh.pdn_tier} ideal={ideal_supply} {corner.name}"),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD_EXT 0 {vdd:g}",
        "Vmeas_vss vss_ext_ret 0 0",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
    ]

    if ideal_supply:
        # Short every injection/local rail node directly to ideal 0 / VDD_EXT
        # so we get an apples-to-apples ideal-grid t_sense reference!
        vdd_dec = "VDD_EXT"
        vdd_lane = "VDD_EXT"
        vss_dec = "0"
        vss_lane = "0"
    else:
        for name, a, b, ohm in mesh.resistors:
            lines.append(f"{name} {a} {b} {ohm:.4f}")
        for name, a, b, ff in mesh.capacitors:
            lines.append(f"{name} {a} {b} {ff:.4f}f")
        vdd_dec = mesh.vdd_decoder_node
        vdd_lane = mesh.vdd_lane_node
        vss_dec = "vss_m3_outer"
        vss_lane = "vss_m3_lane"

    # Wordline driver (on local decoder VDD/VSS) driving full WL RC load
    lines += _wordline_driver_and_rc_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        cell_nmos=cell_nmos,
        vdd=vdd,
        t_wl_ns=t_wl_ns,
        slew_ps=slew_ps,
        vdd_node=vdd_dec,
        vss_node=vss_dec,
    )

    # Bitline discharge clusters coupled directly to local VSS mesh injection nodes.
    # Physical Kirchhoff loop:
    # - Active bitcells (NACT_C*) sit on the active tile's single 18nm M1 column
    #   (`local_vss`), injecting 100% of bitline discharge current into that column.
    # - The bitline wire capacitance (CBL_*) and W_half-1 off bitcells (NOFF_C*)
    #   span all OTHER quiet tiles of the half-array and the sense lane, so their
    #   reference plates sit on the quiet outer/lane mesh columns (`quiet_vss` and
    #   `vss_lane`) rather than shorting back to `local_vss`!
    # - Sense-leaf NAND2 switching (NMP_D / NMN_D) sits in the center sense lane
    #   between `vdd_lane` and `vss_lane`.
    dist_to_lane_um = max(mesh.half_width_um - mesh.active_x_um, 1.0)
    r_bl_active = dist_to_lane_um * M2_OHM_PER_UM + p["bl_lane_ohm"]
    c_bl_total = p["bl_m2_ff"] + p["bl_lane_ff"]
    off_per_bl = p["half_words"] - 1

    probe_bl_node = ""
    probe_cluster_idx = 0
    for idx, (vss_n, phys_w, sense_w, y_um) in enumerate(mesh.vss_injection_nodes):
        local_vss = "0" if ideal_supply else vss_n
        # Nearest quiet outer-edge mesh node at the same strap row for bitline return
        if ideal_supply:
            quiet_vss = "0"
        else:
            row_tag = "r0" if vss_n == mesh.vss_mid_strap_node else vss_n.split("_")[-1]
            quiet_vss = f"vss_m1_c0_{row_tag}"
        bl_s = f"BLC_{idx}_S"
        bl_f = f"BLC_{idx}_F"
        lines += [
            (
                f"* Cluster {idx}: {phys_w} physical discharging BLs "
                f"({sense_w} selected sense leaves) at y={y_um:.2f}um"
            ),
            (
                f"NMPRE_C{idx} {bl_s} PRECHN {vdd_lane} {vdd_lane} {pmos} "
                f"L={GATE_WIDTH}n NFIN={p['sense_p_fins']} NF={phys_w}"
            ),
            f"RBL_C{idx} {bl_s} {bl_f} {r_bl_active / phys_w:.4f}",
            f"CBL_C{idx}S {bl_s} {vss_lane} {(c_bl_total * 0.35) * phys_w:.4f}f",
            f"CBL_C{idx}F {bl_f} {quiet_vss} {(c_bl_total * 0.65) * phys_w:.4f}f",
            # Exact unclamped off-bitcell drain loading across W_half - 1 quiet tiles
            (
                f"NOFF_C{idx} {bl_f} {quiet_vss} {quiet_vss} {quiet_vss} {cell_nmos} "
                f"L={GATE_WIDTH}n NFIN={p['cell_fins']} NF={off_per_bl * phys_w}"
            ),
            # Active discharging bitcells on the selected wordline tile (with ammeter)
            f"VACT_M{idx} {bl_f} BLC_{idx}_ACT 0",
            (
                f"NACT_C{idx} BLC_{idx}_ACT WL_FAR {local_vss} {local_vss} {cell_nmos} "
                f"L={GATE_WIDTH}n NFIN={p['cell_fins']} NF={phys_w}"
            ),
        ]
        # Decoupled sense-leaf NAND2 switching: ONLY selected logical leaves switch D
        # (M - 1 unselected ways are isolated by off pass-NMOS and do not load vdd_lane).
        if sense_w > 0:
            lines += [
                (
                    f"NMP_D{idx} DC_{idx} {bl_s} {vdd_lane} {vdd_lane} {pmos} "
                    f"L={GATE_WIDTH}n NFIN={p['sense_p_fins']} NF={sense_w}"
                ),
                (
                    f"NMN_D{idx} DC_{idx} {bl_s} {vss_lane} {vss_lane} {sense_nmos} "
                    f"L={GATE_WIDTH}n NFIN={p['sense_nand_n_fins']} NF={sense_w}"
                ),
                f"CD_C{idx} DC_{idx} {vss_lane} {2.0 * sense_w:.4f}f",
            ]
        if vss_n == mesh.vss_mid_strap_node or idx == 0:
            probe_bl_node = bl_s
            probe_cluster_idx = idx

    top_bar_node = f"vss_m2_c{mesh.active_slice_idx}_r{mesh.strap_count}"
    bot_strap_node = f"vss_m1_c{mesh.active_slice_idx}_r0"

    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        (f".measure tran t_sense TRIG v(PA) VAL={half:g} RISE=1 "
        f"TARG v({probe_bl_node}) VAL={half:g} FALL=1"),
        f".measure tran i_vdd_min MIN i(Vsupply) FROM={t_wl_ns:g}n TO={end_ns:g}n",
        (f".measure tran i_act_probe MAX i(VACT_M{probe_cluster_idx}) "
        f"FROM={t_wl_ns:g}n TO={end_ns:g}n"),
    ]
    if not ideal_supply:
        lines += [
            f".measure tran i_vss_peak MAX i(Vmeas_vss) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_mid_peak MAX v({mesh.vss_mid_strap_node}) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_bot_peak MAX v({bot_strap_node}) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_bar_peak MAX v({top_bar_node}) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_m3_outer_peak MAX v(vss_m3_outer) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_m3_lane_peak MAX v(vss_m3_lane) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vdd_dec_min MIN v({vdd_dec}) FROM={t_wl_ns:g}n TO={end_ns:g}n",
            f".measure tran vdd_lane_min MIN v({vdd_lane}) FROM={t_wl_ns:g}n TO={end_ns:g}n",
        ]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "run",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines)


def run_ir_drop_analysis(
    spec: RomDecoderSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    pdn_tier: PdnTier | None = None,
    simultaneous_bits: int = 148,
    unselected_density: float | None = None,
    active_tile: int | None = None,
    m5_strap_pitch_um: float | None = None,
    m5_strap_width_nm: float = 192.0,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    ngspice: str = "ngspice",
) -> IrDropResult:
    """Run paired ideal-supply vs distributed R-mesh dynamic IR-drop SPICE simulations."""
    osdi_path = osdi or find_osdi()
    mesh = build_power_grid_mesh(
        spec,
        geometry_name=geometry_name,
        pdn_tier=pdn_tier,
        active_tile=active_tile,
        simultaneous_bits=simultaneous_bits,
        unselected_density=unselected_density,
        m5_strap_pitch_um=m5_strap_pitch_um,
        m5_strap_width_nm=m5_strap_width_nm,
    )

    def _exec(td: Path) -> IrDropResult:
        models = _write_corner_models(
            corner, _spec_vts(spec), td / f"{corner.name}.pm"
        )
        ideal_deck = render_ir_drop_deck(
            spec, mesh, corner, models=models, osdi=osdi_path, ideal_supply=True
        )
        ir_deck = render_ir_drop_deck(
            spec, mesh, corner, models=models, osdi=osdi_path, ideal_supply=False
        )
        tag = f"ir_{geometry_name}_f{mesh.cell_fins}_s{mesh.strap_every}_{mesh.pdn_tier}"
        m_ideal = _run_ngspice_measures(td / f"{tag}_ideal.sp", ideal_deck, ngspice=ngspice)
        m_ir = _run_ngspice_measures(td / f"{tag}_mesh.sp", ir_deck, ngspice=ngspice)

        vss_mid = (m_ir.get("vss_mid_peak") or 0.0) * 1000.0
        vss_bot = (m_ir.get("vss_bot_peak") or 0.0) * 1000.0
        vss_bar = (m_ir.get("vss_bar_peak") or 0.0) * 1000.0
        vss_m3 = max(
            m_ir.get("vss_m3_outer_peak") or 0.0,
            m_ir.get("vss_m3_lane_peak") or 0.0,
        ) * 1000.0
        peak_vss = max(vss_mid, vss_bot, vss_bar, vss_m3)
        if vss_mid >= vss_bot and vss_mid >= vss_bar:
            worst_loc = (
                f"active M1 mid-strap (x={mesh.active_x_um:.1f}um, "
                f"y={mesh.vss_mid_strap_y_um:.2f}um)"
            )
        elif vss_bot >= vss_bar:
            worst_loc = (
                f"bottom M2 strap (x={mesh.active_x_um:.1f}um, "
                f"y={mesh.strap_ys_um[0]:.2f}um)"
            )
        else:
            worst_loc = (
                f"top M2 VSS bar (x={mesh.active_x_um:.1f}um, "
                f"y={mesh.bank_height_um:.2f}um)"
            )

        vdd_dec_min = m_ir.get("vdd_dec_min")
        vdd_lane_min = m_ir.get("vdd_lane_min")
        vdd_droop_dec = (
            max(0.0, (corner.vdd - vdd_dec_min) * 1000.0)
            if vdd_dec_min is not None
            else 0.0
        )
        vdd_droop_lane = (
            max(0.0, (corner.vdd - vdd_lane_min) * 1000.0)
            if vdd_lane_min is not None
            else 0.0
        )
        peak_vdd = max(vdd_droop_dec, vdd_droop_lane)
        t_ideal = (
            None
            if m_ideal.get("t_sense") is None
            else round(m_ideal["t_sense"] * 1e12, 2)
        )
        t_ir = (
            None if m_ir.get("t_sense") is None else round(m_ir["t_sense"] * 1e12, 2)
        )
        deg_ps = (
            round(t_ir - t_ideal, 2)
            if t_ideal is not None and t_ir is not None
            else None
        )
        deg_pct = (
            round(100.0 * deg_ps / t_ideal, 2)
            if deg_ps is not None and t_ideal and t_ideal > 0
            else None
        )
        # Total peak bitline discharge current injected into active M1 VSS column:
        # scale probe cluster's measured peak current by total bank physical BLs / probe weight.
        probe_weight = next(
            (
                pw
                for n, pw, _, _ in mesh.vss_injection_nodes
                if n == mesh.vss_mid_strap_node
            ),
            mesh.vss_injection_nodes[0][1],
        )
        total_bank_phys = sum(pw for _, pw, _, _ in mesh.vss_injection_nodes)
        i_act_bank = abs(m_ir.get("i_act_probe") or 0.0) * (
            total_bank_phys / max(probe_weight, 1)
        )
        i_vss = abs(m_ir.get("i_vss_peak") or 0.0)
        i_vdd = abs(m_ir.get("i_vdd_min") or 0.0)
        i_peak_ma = round(max(i_act_bank * mesh.banks, i_vss, i_vdd) * 1000.0, 3)
        vss_pct = round(100.0 * peak_vss / (corner.vdd * 1000.0), 2)
        vdd_pct = round(100.0 * peak_vdd / (corner.vdd * 1000.0), 2)
        return IrDropResult(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            cell_fins=mesh.cell_fins,
            strap_every=mesh.strap_every,
            pdn_tier=mesh.pdn_tier,
            simultaneous_bits=simultaneous_bits,
            simultaneous_physical_bits=mesh.simultaneous_physical_bits,
            unselected_density=mesh.unselected_density,
            macro_size_um=f"{mesh.macro_width_um:.1f}x{mesh.macro_height_um:.1f}",
            active_x_um=mesh.active_x_um,
            worst_vss_location=worst_loc,
            peak_vss_bounce_mv=round(peak_vss, 2),
            peak_vss_bounce_pct=vss_pct,
            peak_vss_top_bar_mv=round(vss_bar, 2),
            peak_vss_m3_strap_mv=round(vss_m3, 2),
            peak_vdd_droop_dec_mv=round(vdd_droop_dec, 2),
            peak_vdd_droop_lane_mv=round(vdd_droop_lane, 2),
            peak_vdd_droop_mv=round(peak_vdd, 2),
            peak_vdd_droop_pct=vdd_pct,
            peak_total_vss_current_ma=i_peak_ma,
            t_sense_ideal_ps=t_ideal,
            t_sense_ir_ps=t_ir,
            delay_degradation_ps=deg_ps,
            delay_degradation_pct=deg_pct,
            passed_5pct_ir=(vss_pct <= 5.0 and vdd_pct <= 5.0),
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="rom_ir_") as tmp:
        return _exec(Path(tmp))


def run_ir_drop_matrix(
    geometries: Sequence[HeroGeometry] = HERO_GEOMETRIES,
    *,
    corner: SignoffCorner = SIGNOFF_CORNERS["TT_0.70V_25C"],
    cell_fins: int = 2,
    strap_everys: Sequence[int] = (16, 32, 64),
    pdn_tiers: Sequence[PdnTier] | None = None,
    simultaneous_bits: int = 148,
    unselected_density: float | None = None,
    m5_strap_pitch_um: float | None = None,
    selective_precharge: bool = False,
    prech_delay: int | None = None,
    chip_enable: bool = False,
    m5_mesh: bool = False,
    periph_vt: Literal["rvt", "lvt", "slvt"] | None = None,
    skew_sense: bool = False,
    osdi: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> list[IrDropResult]:
    """Run the IR-drop sweep across geometries, ``strap_every``, and PDN tiers."""
    osdi_path = osdi or find_osdi()
    resolved_tiers: Sequence[PdnTier] = (
        (("m5_mesh",) if m5_mesh else ("edge_pins", "m3_ring", "m5_mesh"))
        if pdn_tiers is None
        else pdn_tiers
    )
    spec_pitch = float(m5_strap_pitch_um) if m5_strap_pitch_um is not None else 10.0
    tasks = [
        (g, s, tier)
        for g in geometries
        for s in strap_everys
        for tier in resolved_tiers
    ]

    with tempfile.TemporaryDirectory(prefix="rom_ir_mat_") as tmp:
        base = Path(tmp)

        def one(idx_task: tuple[int, tuple[HeroGeometry, int, PdnTier]]) -> IrDropResult:
            idx, (g, s, tier) = idx_task
            spec = build_hero_spec(
                g.words,
                g.bits,
                g.mux,
                g.banks,
                fins=cell_fins,
                strap_every=s,
                selective_precharge=selective_precharge,
                prech_delay=prech_delay,
                chip_enable=chip_enable,
                m5_mesh=m5_mesh,
                m5_mesh_pitch_um=spec_pitch,
                periph_vt=periph_vt,
                skew_sense=skew_sense,
            )
            return run_ir_drop_analysis(
                spec,
                corner,
                geometry_name=g.name,
                pdn_tier=tier,
                simultaneous_bits=simultaneous_bits,
                unselected_density=unselected_density,
                m5_strap_pitch_um=m5_strap_pitch_um,
                osdi=osdi_path,
                work_dir=base / f"run_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            return list(pool.map(one, enumerate(tasks)))


# ── CLI Entry Point ───────────────────────────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    """Run NOR ROM Phase 1B mismatch, leakage-droop, and IR-drop signoff."""
    parser = argparse.ArgumentParser(
        description="NOR ROM BSIM-CMG 107 sigma(Vt) mismatch, leakage-droop, and IR-drop signoff."
    )
    parser.add_argument(
        "--analysis",
        choices=("all", "self-timed", "weak-drive", "leakage", "ir-drop"),
        default="all",
    )
    parser.add_argument("--fins", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--strap-every", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument(
        "--corners",
        nargs="+",
        help="Named SIGNOFF_CORNERS, also typical, slow or fast for self-timed.",
    )
    parser.add_argument(
        "--pdn-tiers",
        nargs="+",
        default=None,
        choices=("edge_pins", "m3_ring", "m5_mesh"),
    )
    parser.add_argument("--simultaneous-bits", type=int, default=148)
    parser.add_argument("--unselected-density", type=float, default=None)
    parser.add_argument("--selective-precharge", action="store_true")
    parser.add_argument("--prech-delay", type=int, default=None)
    parser.add_argument("--chip-enable", action="store_true")
    parser.add_argument("--m5-mesh", action="store_true")
    parser.add_argument("--m5-strap-pitch-um", type=float, default=None)
    parser.add_argument(
        "--periph-vt",
        choices=("rvt", "lvt", "slvt"),
        default=None,
    )
    parser.add_argument("--skew-sense", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--osdi", type=Path)
    parser.add_argument("--manifest", type=Path, help="ROM package manifest.json")
    parser.add_argument("--clock-period-ps", type=float)
    parser.add_argument("--read-interval-cycles", type=int, default=1)
    parser.add_argument("--capture-cycles", type=int, default=1)
    parser.add_argument("--carry-spacing-cycles", type=int)
    parser.add_argument("--guard-ps", type=float, default=30.0)
    parser.add_argument("--wires", nargs="+", choices=tuple(WIRE_OHM_PER_UM))
    args = parser.parse_args(argv)

    if args.analysis == "self-timed" or args.manifest is not None:
        if args.analysis not in ("self-timed", "weak-drive"):
            parser.error("--manifest requires --analysis self-timed or weak-drive")
        if not args.manifest or not args.out or args.clock_period_ps is None:
            parser.error("self-timed needs --manifest, --clock-period-ps and --out")
        from ..verification.stack import WIRE_CORNER
        from .rom_package import spec_from_record
        from .rom_self_timed import check_self_timed

        package = json.loads(args.manifest.read_text())
        spec = spec_from_record(package["spec"])
        if package["abstract"]["cell"] != spec.macro_name:
            parser.error("manifest and rebuilt macro names disagree")
        if args.out.resolve() == args.manifest.resolve():
            parser.error("--out must differ from --manifest")
        result = check_self_timed(
            spec,
            args.osdi or find_osdi(),
            args.out.with_suffix(".work"),
            period=args.clock_period_ps,
            every=args.read_interval_cycles,
            capture=args.capture_cycles,
            carry_every=args.carry_spacing_cycles,
            corners=args.corners or ("typical", "slow", "fast"),
            wires=args.wires or (WIRE_CORNER,),
            guard_ps=args.guard_ps,
            jobs=args.jobs,
        )
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return 0 if result["passed"] else 1
    if args.wires or args.clock_period_ps is not None:
        parser.error("--wires and --clock-period-ps need a self-timed manifest")
    args.corners = args.corners or list(SIGNOFF_CORNERS)
    if set(args.corners) - SIGNOFF_CORNERS.keys():
        parser.error(f"isolated corners must be one of {list(SIGNOFF_CORNERS)}")
    osdi = args.osdi or find_osdi()
    spec_pitch = (
        float(args.m5_strap_pitch_um) if args.m5_strap_pitch_um is not None else 10.0
    )
    report: dict[str, Any] = {
        "osdi": str(osdi),
        "sigma_vt_1fin_mv": SIGMA_VT_1FIN_MV,
        "sigma_vt_2fin_mv": SIGMA_VT_2FIN_MV,
    }

    if args.analysis in ("all", "weak-drive"):
        wd_results = []
        for g in HERO_GEOMETRIES:
            for f in args.fins:
                spec = build_hero_spec(
                    g.words,
                    g.bits,
                    g.mux,
                    g.banks,
                    fins=f,
                    selective_precharge=args.selective_precharge,
                    prech_delay=args.prech_delay,
                    chip_enable=args.chip_enable,
                    m5_mesh=args.m5_mesh,
                    m5_mesh_pitch_um=spec_pitch,
                    periph_vt=args.periph_vt,
                    skew_sense=args.skew_sense,
                )
                for cname in args.corners:
                    wd_results.append(
                        asdict(
                            run_weak_drive_sweep(
                                spec,
                                SIGNOFF_CORNERS[cname],
                                geometry_name=g.name,
                                osdi=osdi,
                                jobs=args.jobs,
                            )
                        )
                    )
        report["weak_drive"] = wd_results
        report["weak_drive_scope"] = "isolated transparent latch"
        report["self_timed_checked"] = False

    if args.analysis in ("all", "leakage"):
        ld_results = []
        for g in HERO_GEOMETRIES:
            for f in args.fins:
                spec = build_hero_spec(
                    g.words,
                    g.bits,
                    g.mux,
                    g.banks,
                    fins=f,
                    selective_precharge=args.selective_precharge,
                    prech_delay=args.prech_delay,
                    chip_enable=args.chip_enable,
                    m5_mesh=args.m5_mesh,
                    m5_mesh_pitch_um=spec_pitch,
                    periph_vt=args.periph_vt,
                    skew_sense=args.skew_sense,
                )
                for cname in args.corners:
                    for mode in ("uniform", "statistical"):
                        for keeper in (False, True):
                            ld_results.append(
                                asdict(
                                    run_leakage_droop_sweep(
                                        spec,
                                        SIGNOFF_CORNERS[cname],
                                        geometry_name=g.name,
                                        mismatch_mode=mode,  # type: ignore[arg-type]
                                        post_mux_keeper=keeper,
                                        osdi=osdi,
                                        jobs=args.jobs,
                                    )
                                )
                            )
        report["leakage_droop"] = ld_results

    if args.analysis in ("all", "ir-drop"):
        ir_all: list[dict[str, Any]] = []
        for f in args.fins:
            ir_res = run_ir_drop_matrix(
                HERO_GEOMETRIES,
                corner=SIGNOFF_CORNERS["TT_0.70V_25C"],
                cell_fins=f,
                strap_everys=args.strap_every,
                pdn_tiers=args.pdn_tiers,  # type: ignore[arg-type]
                simultaneous_bits=args.simultaneous_bits,
                unselected_density=args.unselected_density,
                m5_strap_pitch_um=args.m5_strap_pitch_um,
                selective_precharge=args.selective_precharge,
                prech_delay=args.prech_delay,
                chip_enable=args.chip_enable,
                m5_mesh=args.m5_mesh,
                periph_vt=args.periph_vt,
                skew_sense=args.skew_sense,
                osdi=osdi,
                jobs=args.jobs,
            )
            ir_all.extend(asdict(r) for r in ir_res)
        report["ir_drop"] = ir_all

    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    else:
        print(payload)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
