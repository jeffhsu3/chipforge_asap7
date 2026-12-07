"""BSIM-CMG 107 SPICE electrical signoff analyses for the ASAP7 blocked ROM (B-ROM).

Three physical signoff benches mirroring :mod:`chipforge_asap7.devices.rom_signoff`
and calibrated directly to B-ROM's drawn geometry (:mod:`chipforge_asap7.brom.selector`,
:mod:`dense_macro`, :mod:`dense_cgen`, :mod:`dense_bank`, :mod:`output_register`)
and post-layout PEX extraction (:mod:`chipforge_asap7.brom.extraction`):

1. **Bench 1 — ``6σ(Vt)`` Pelgrom Weak-Drive Mismatch**
   (:func:`run_brom_weak_drive_signoff`, :func:`run_brom_weak_drive_sweep`,
   :func:`run_brom_weak_drive_point`):
   - Sweeps ``+0..240 mV`` (``0σ..6σ`` for 1-fin) threshold shift on the active
     far-end B-ROM selector pull-down NMOS (with optional Pelgrom-scaled CGEN
     pull-up and readout-sense PMOS mismatch) across ``1-fin``, ``2-fin``, and
     ``3-fin`` selectors and corners ``TT (0.70 V, 25 °C)``,
     ``FF-hot (0.77 V, 125 °C)``, ``SS-hot (0.63 V, 125 °C)``, and low-VDD
     ``SS-hot (0.60 V / 0.55 V, 125 °C)``.
   - Uses FasterCap-calibrated B-ROM interconnect parasitics from
     :data:`~chipforge_asap7.brom.extraction.DEFAULT_BROM_STACK_CAP_FF_PER_UM`
     (``M3`` bitlines ``100.9 aF/µm``, ``M2`` candidate rails ``133.3 aF/µm``)
     and ASAP7 conductor sheet/via resistances.

2. **Bench 2 — ``FF 125 °C`` Unselected-Selector Leakage Droop & Keeper Sizing**
   (:func:`run_brom_leakage_droop_signoff`, :func:`run_brom_leakage_droop_sweep`,
   :func:`run_brom_leakage_droop_point`):
   - Simulates worst-case unselected selector leakage (all blocks programmed:
     ``2 * replica_blocks`` off NMOS drains per bitline, plus dual-bank
     ``BL_BOT``/``BL_TOP`` ``NAND2`` merge when ``banks == 2``) under uniform or
     statistical (``-2σ`` / ``-3σ`` low-Vt outlier + log-normal population mean)
     mismatch across ``1 / 5 / 20 ns`` hold windows on ``ways ∈ {1, 4, 8}`` and
     ``banks ∈ {1, 2}``.
   - Compares keeperless (``keeper_fins = 0``) against drawn feedback keepers
     (``keeper_fins = 1``, ``keeper_stack ∈ {1, 2, 3}``) and delayed-enable
     zero-contention keepers (``keeper_mode = "gated"``), pairing each point
     with a read-``1`` evaluation contention measurement.

3. **Bench 3 — 2D Distributed M1–M5 PDN Simultaneous-Switching IR-Drop Mesh**
   (:func:`run_brom_ir_drop_analysis`, :func:`run_brom_ir_drop_matrix`,
   :func:`build_brom_power_grid_mesh`):
   - Constructs a physical 2D distributed M1–M5 ``VSS``/``VDD`` RC mesh matching
     :mod:`dense_macro` (108 nm vertical array M1 source columns, periodic
     horizontal M2 substrate tap bars every 64 blocks + top bar, outer-edge M3
     risers, M4 bank header, and single-pin M5 escape vs periodic over-array
     ``m5_mesh`` straps at ``20 µm`` / ``10 µm`` pitch), calibrated to
     :mod:`brom.extraction`'s extracted ``2.0–4.1 kΩ`` edge-pin supply
     resistance.
   - Simulates 148-bit simultaneous bitline discharge + active-block CGEN +
     rising-edge output-register switching with real BSIM-CMG 107 transistors
     coupled directly to the local mesh nodes, comparing ``edge_pin`` vs
     ``m5_mesh`` (``20 µm`` / ``10 µm``) and ``global`` precharge (``1,184`` BLs
     on ``m8``) vs way-gated ``selective_precharge`` (``148`` BLs on ``m8``).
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
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..devices.rom_read_spice import GATE_FF_PER_FIN_ESTIMATE
from ..devices.spice import (
    _osdi_command_path,
    compile_bsimcmg107,
    find_default_bsimcmg107_source,
    find_default_model_card,
    translate_asap7_model,
)
from ..layout.grid import GATE_WIDTH
from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.stack import STACK_CONDUCTORS
from .compiler import BromSpec
from .extraction import DEFAULT_BROM_STACK_CAP_FF_PER_UM
from .selector import array_height, block_y, default_selector_plan, mid_tap_ys
from .views import _estimated_geometry_um

__all__ = [
    "BROM_HERO_GEOMETRIES",
    "DEFAULT_DVTH_SWEEP_MV",
    "DROOP_LIMIT_FRAC",
    "LEVEL_TOLERANCE",
    "M1_FF_PER_UM",
    "M1_OHM_PER_UM",
    "M2_CGEN_FF_PER_UM",
    "M2_OHM_PER_UM",
    "M3_BL_FF_PER_UM",
    "M3_GB_FF_PER_UM",
    "M3_OHM_PER_UM",
    "M4_CGEN_FF_PER_UM",
    "M4_OHM_PER_UM",
    "M5_OHM_PER_UM",
    "M5_SPINE_FF_PER_UM",
    "M6_BANK_FF_PER_UM",
    "M6_OHM_PER_UM",
    "SIGMA_VT_1FIN_MV",
    "SIGMA_VT_2FIN_MV",
    "SIGMA_VT_3FIN_MV",
    "SIGNOFF_CORNERS",
    "V0_OHM",
    "V1_OHM",
    "V2_OHM",
    "V3_OHM",
    "V4_OHM",
    "V5_OHM",
    "BromHeroGeometry",
    "BromIrDropResult",
    "BromKeeperEvalResult",
    "BromLeakageDroopPoint",
    "BromLeakageDroopSweep",
    "BromPdnTier",
    "BromPowerGridMesh",
    "BromWeakDrivePoint",
    "BromWeakDriveSweep",
    "SignoffCorner",
    "build_brom_hero_spec",
    "build_brom_power_grid_mesh",
    "find_model_card",
    "find_osdi",
    "main",
    "render_brom_ir_drop_deck",
    "render_brom_keeper_eval_deck",
    "render_brom_leakage_droop_deck",
    "render_brom_weak_drive_deck",
    "run_brom_ir_drop_analysis",
    "run_brom_ir_drop_matrix",
    "run_brom_keeper_eval_point",
    "run_brom_leakage_droop_point",
    "run_brom_leakage_droop_signoff",
    "run_brom_leakage_droop_sweep",
    "run_brom_weak_drive_point",
    "run_brom_weak_drive_signoff",
    "run_brom_weak_drive_sweep",
    "sigma_vt_mv",
]

# ── ASAP7 stack & FasterCap-calibrated B-ROM interconnect constants ───────────
_STACK = {c.name: c for c in STACK_CONDUCTORS}
M1_OHM_PER_UM = _STACK["M1"].sheet_resistance_ohm * 1000.0 / CONTACT_SIZE
M2_OHM_PER_UM = _STACK["M2"].sheet_resistance_ohm * 1000.0 / CONTACT_SIZE
M3_OHM_PER_UM = _STACK["M3"].sheet_resistance_ohm * 1000.0 / CONTACT_SIZE
M4_OHM_PER_UM = _STACK["M4"].sheet_resistance_ohm * 1000.0 / M4_WIDTH
M5_OHM_PER_UM = _STACK["M5"].sheet_resistance_ohm * 1000.0 / 24.0
M6_OHM_PER_UM = _STACK["M6"].sheet_resistance_ohm * 1000.0 / 32.0
V0_OHM = float(_STACK["Local"].via_resistance_ohm or 19.3796)
V1_OHM = float(_STACK["M1"].via_resistance_ohm or 19.5347)
V2_OHM = float(_STACK["M2"].via_resistance_ohm or 19.5347)
V3_OHM = float(_STACK["M3"].via_resistance_ohm or 19.5347)
V4_OHM = float(_STACK["M4"].via_resistance_ohm or 17.0)
V5_OHM = float(_STACK["M5"].via_resistance_ohm or 17.0)

#: FasterCap 3-D BEM calibrated per-layer wire capacitances (fF/um) from
#: ``chipforge_asap7.brom.extraction.DEFAULT_BROM_STACK_CAP_FF_PER_UM``.
M1_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M1"]
M2_CGEN_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M2"]
M3_BL_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3"]  # 0.1009 fF/um (100.9 aF/um)
M3_GB_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M3_gb"]
M4_CGEN_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M4"]
M5_SPINE_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M5"]
M6_BANK_FF_PER_UM = DEFAULT_BROM_STACK_CAP_FF_PER_UM["M6"]

#: Realistic 7nm FinFET random Vt mismatch standard deviation (Pelgrom scaling).
#: 1-fin ~40 mV; 2-fin ~28.28 mV; 3-fin ~23.09 mV.
SIGMA_VT_1FIN_MV = 40.0
SIGMA_VT_2FIN_MV = round(SIGMA_VT_1FIN_MV / math.sqrt(2.0), 2)
SIGMA_VT_3FIN_MV = round(SIGMA_VT_1FIN_MV / math.sqrt(3.0), 2)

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

#: Droop limit matching reduced_timing.py & rom_signoff.py (V(BL) >= 2/3 VDD, V(DOUT) <= 0.2 VDD).
DROOP_LIMIT_FRAC = 2.0 / 3.0
LEVEL_TOLERANCE = 0.2

#: Solver options tuned for fast, ring-free BSIM-CMG 107 transients.
SOLVER_OPTIONS = (
    ".options reltol=1e-3 abstol=1e-11 vntol=1e-5 method=trap rshunt=1e11 itl4=100\n"
)
_LEAKAGE_SOLVER_OPTIONS = (
    ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt=1e12 itl4=120\n"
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


def _ceil_grid(n: int, grid: int) -> int:
    return ((int(n) + grid - 1) // grid) * grid


@lru_cache(maxsize=4)
def _supports_klu(simulator: str) -> bool:
    """Detect optional KLU sparse solver support in ngspice."""
    res = subprocess.run(
        [simulator, "--version"], check=False, capture_output=True, text=True
    )
    return "Compiled with KLU" in (res.stdout + res.stderr)


def sigma_vt_mv(fins: int, sigma_1fin_mv: float = SIGMA_VT_1FIN_MV) -> float:
    """Pelgrom-scaled ``sigma(Vt)`` in mV for a ``fins``-fin 7nm FinFET."""
    if fins < 1:
        raise ValueError(f"fins must be >= 1, got {fins}")
    return sigma_1fin_mv / math.sqrt(fins)


# ── Corners & Hero B-ROM Geometries ───────────────────────────────────────────
@dataclass(frozen=True)
class SignoffCorner:
    """Process, voltage, and temperature corner for electrical signoff."""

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
class BromHeroGeometry:
    """Named ASAP7 B-ROM macro shape for signoff characterization."""

    name: str
    depth: int
    bits: int
    ways: int
    banks: int

    @property
    def blocks(self) -> int:
        return self.depth // (4 * self.ways)

    @property
    def replica_blocks(self) -> int:
        return self.blocks if self.banks == 1 else self.blocks // 2

    @property
    def columns(self) -> int:
        return self.bits * self.ways

    @property
    def half_columns(self) -> int:
        left = (self.bits // 2) * self.ways
        return max(left, self.columns - left)


BROM_HERO_GEOMETRIES: tuple[BromHeroGeometry, ...] = (
    BromHeroGeometry("64x16_m4_b1", 64, 16, 4, 1),
    BromHeroGeometry("1024x148_m4_b2", 1024, 148, 4, 2),
    BromHeroGeometry("4096x148_m8_b1", 4096, 148, 8, 1),
    BromHeroGeometry("4096x148_m8_b2", 4096, 148, 8, 2),
)


@lru_cache(maxsize=128)
def build_brom_hero_spec(
    depth: int,
    bits: int,
    ways: int,
    banks: int,
    *,
    fins: int = 2,
    vt: str = "rvt",
    keeper_fins: int = 0,
    keeper_stack: int = 2,
    registered_output: bool = True,
) -> BromSpec:
    """Build the :class:`~chipforge_asap7.brom.compiler.BromSpec` for a B-ROM hero shape."""
    return BromSpec(
        depth=depth,
        bits=bits,
        ways=ways,
        fins=fins,
        vt=vt,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
        registered_output=registered_output,
        banks=banks,
    )


# ── Host / Worktree EDA Discovery & ngspice Execution ─────────────────────────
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
            Path(
                "/home/jeff/iv4/repos/chipforge_asap7/build/brom_timing/model/BSIMCMG107.osdi"
            ),
            Path("/home/jeff/iv4/repos/chipforge_asap7/build/bsimcmg107.osdi"),
        )
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    src = find_default_bsimcmg107_source()
    if src is None and root is not None:
        cand_src = root.parent / "Xyce/utils/ADMS/examples/bsimcmg_107.0.0/code"
        if cand_src.is_dir():
            src = cand_src
    if src is None:
        cand_src = Path(
            "/home/jeff/iv4/repos/Xyce/utils/ADMS/examples/bsimcmg_107.0.0/code"
        )
        if cand_src.is_dir():
            src = cand_src
    if src is None:
        raise FileNotFoundError(
            "BSIMCMG107.osdi not found and BSIM-CMG 107 source unavailable"
        )
    out = (build_dir or Path("build/brom_signoff")) / "BSIMCMG107.osdi"
    return compile_bsimcmg107(src, out)


def _resolve_periph_vt(spec: BromSpec, periph_vt: str | None = None) -> str:
    """Resolve effective periphery Vt, honoring optional ``spec.periph_vt`` when present."""
    if periph_vt is not None:
        return periph_vt
    spec_pvt = getattr(spec, "periph_vt", None)
    return str(spec_pvt) if spec_pvt else spec.vt


def _spec_vts(spec: BromSpec, periph_vt: str | None = None) -> tuple[str, ...]:
    """Return unique device threshold flavors needed for ``spec``."""
    return tuple(dict.fromkeys((spec.vt, _resolve_periph_vt(spec, periph_vt))))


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
    *,
    ngspice: str = "ngspice",
    timeout_s: float = 120.0,
    base_options: str = SOLVER_OPTIONS,
) -> dict[str, float | None]:
    """Run an ngspice batch deck and parse ``.measure`` numeric results.

    Detects transient aborts (which ngspice may exit 0 on) and automatically
    retries across KLU, Gear fallback, and SPARSE solvers before raising.
    """
    sim = shutil.which(ngspice) if not Path(ngspice).is_file() else ngspice
    if sim is None:
        raise FileNotFoundError(f"ngspice not found: {ngspice!r}")
    deck_path.parent.mkdir(parents=True, exist_ok=True)
    use_klu = _supports_klu(str(sim))

    base_opts = base_options.strip()
    gear_klu = _FALLBACK_SOLVER_OPTIONS.strip() + (" klu" if use_klu else "")
    gear_sparse = _FALLBACK_SOLVER_OPTIONS.strip()
    attempts: list[str] = [
        deck_text.replace(base_opts, f"{base_opts} klu") if use_klu else deck_text,
        deck_text.replace(base_opts, gear_klu),
        deck_text.replace(base_opts, gear_sparse),
        re.sub(
            r"^\.tran\s+\S+",
            ".tran 2p",
            deck_text.replace(
                base_opts,
                ".options reltol=3e-3 abstol=1e-11 vntol=1e-5 method=trap "
                "rshunt=1e9 cshunt=1e-16 itl4=200 bypass=0",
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


# ── Shared B-ROM Physical Geometry & Circuit Helpers ──────────────────────────
def _brom_electrical_params(
    spec: BromSpec,
    *,
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Extract drawn B-ROM array, bitline, CGEN, spine, and periphery RC parameters."""
    cap = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if wire_cap_ff_per_um:
        cap.update(wire_cap_ff_per_um)
    plan = default_selector_plan(spec.fins, spec.vt)
    bl_blocks = spec.replica_blocks
    top_blocks = spec.top_blocks
    bl_um = array_height(plan, bl_blocks) / 1000.0
    bl_top_um = array_height(plan, top_blocks) / 1000.0
    half_um = spec.half_columns * plan.width / 1000.0
    left_um = spec.left_columns * plan.width / 1000.0
    right_um = (spec.columns - spec.left_columns) * plan.width / 1000.0

    # Exact dense_cgen / dense_macro horizontal geometry (nm -> um).
    array_x_nm = 2916  # dual-NOR2 lane cells (2484) + 3 support cells (324) + 108 gap
    lane_w_nm = _ceil_grid(array_x_nm + plan.width * spec.half_columns + 660, 108)
    half_macro_w_nm = _ceil_grid(lane_w_nm + 432, 432)
    if bl_blocks >= 3:
        n_local = max(1, (bl_blocks - 1).bit_length())
        lo_count = 1 << (n_local // 2)
        hi_count = (bl_blocks + lo_count - 1) >> (n_local // 2)
        max_risers = lo_count + hi_count
        spine_slot_nm = 648
    else:
        max_risers = bl_blocks
        spine_slot_nm = 0
    middle_nm = _ceil_grid(spine_slot_nm + (max_risers + 4) * 48, 432)
    center_nm = half_macro_w_nm + 216 if spec.left_columns > 0 else 0
    right_origin_nm = _ceil_grid(center_nm + middle_nm, 432)
    footprint_nm = right_origin_nm + half_macro_w_nm
    replica_extra_nm = 108 + 540 + 324  # 1-col replica strip + margins
    macro_w_um = max(10.0, (footprint_nm + replica_extra_nm) / 1000.0)

    est_bw, est_bh, _, _, _ = _estimated_geometry_um(
        spec,
        self_timed=True,
        registered_output=spec.registered_output,
        replica_share=4 if spec.bits >= 64 else 1,
        extra_blocks=1,
    )
    bank_w_um = max(macro_w_um, est_bw)
    bank_h_um = est_bh
    total_h_um = (
        bank_h_um + bl_um + bl_top_um + 0.6 if spec.banks == 2 else bank_h_um + bl_um + 0.4
    )

    # Calibrated M3 bitline RC (matching brom/reduced_timing.py & brom/extraction.py).
    bl_via_r = 2.0 * (V0_OHM + V1_OHM + V2_OHM)
    bl_m3_ohm = (
        bl_um * M3_OHM_PER_UM
        + 0.35 * M2_OHM_PER_UM
        + 0.35 * M3_OHM_PER_UM
        + bl_via_r
        + 20.0
    )
    bl_m3_ff = (
        bl_um * cap["M3"] + 0.35 * cap["M2"] + 0.35 * cap["M3"]
    )

    # Worst-case M2 candidate rail RC (k in 1..7 dual-NOR2 path across half_um).
    cand_m2_ohm = (
        half_um * M2_OHM_PER_UM
        + 0.60 * M4_OHM_PER_UM
        + 2.0 * (V0_OHM + V1_OHM)
        + V2_OHM
    )
    cand_m2_ff = half_um * cap["M2"] + 0.60 * cap["M4"]

    # Spine SELB<b> local horizontal M4/M2 RC across CGEN lanes.
    cgen_lane_um = 2.916 if spec.left_columns > 0 else 1.8
    selb_ohm = (
        cgen_lane_um * M4_OHM_PER_UM
        + 0.50 * M2_OHM_PER_UM
        + 2.0 * (V0_OHM + V1_OHM + V2_OHM + V3_OHM)
    )
    selb_ff = cgen_lane_um * cap["M4"] + 0.50 * cap["M2"]

    tap_ys_nm = (*mid_tap_ys(plan, bl_blocks), array_height(plan, bl_blocks))
    tap_ys_um = tuple((ty + 81) / 1000.0 for ty in tap_ys_nm)

    return {
        "fins": spec.fins,
        "vt": spec.vt,
        "periph_vt": _resolve_periph_vt(spec, periph_vt),
        "ways": spec.ways,
        "banks": spec.banks,
        "bits": spec.bits,
        "depth": spec.depth,
        "blocks": spec.blocks,
        "replica_blocks": bl_blocks,
        "top_blocks": top_blocks,
        "columns": spec.columns,
        "left_columns": spec.left_columns,
        "right_columns": spec.columns - spec.left_columns,
        "half_columns": spec.half_columns,
        "keeper_fins": spec.keeper_fins,
        "keeper_stack": spec.keeper_stack,
        "registered_output": spec.registered_output,
        "spine_fingers": 2 if spec.left_columns > 0 else 1,
        "plan": plan,
        "bl_um": bl_um,
        "bl_top_um": bl_top_um,
        "half_um": half_um,
        "left_um": left_um,
        "right_um": right_um,
        "array_x_um": array_x_nm / 1000.0,
        "lane_w_um": lane_w_nm / 1000.0,
        "half_macro_w_um": half_macro_w_nm / 1000.0,
        "macro_w_um": macro_w_um,
        "bank_w_um": bank_w_um,
        "bank_h_um": bank_h_um,
        "total_h_um": total_h_um,
        "tap_ys_um": tap_ys_um,
        "bl_m3_ohm": bl_m3_ohm,
        "bl_m3_ff": bl_m3_ff,
        "cand_m2_ohm": cand_m2_ohm,
        "cand_m2_ff": cand_m2_ff,
        "selb_ohm": selb_ohm,
        "selb_ff": selb_ff,
        "cgen_lane_um": cgen_lane_um,
        "cap_table": cap,
    }


def _cgen_and_spine_lines(
    p: Mapping[str, Any],
    *,
    nmos: str,
    pmos: str,
    arr_nmos: str,
    vdd: float,
    t_eval_ns: float,
    slew_ps: float,
    dvth_cgen_mv: float = 0.0,
    vdd_spine: str = "VDD",
    vss_spine: str = "0",
    vdd_cgen: str = "VDD",
    vss_cgen: str = "0",
) -> list[str]:
    """Drawn center-spine NAND2 + dual-NOR2 CGEN + M2 candidate rail RC to ``C_FAR``."""
    fins = p["fins"]
    sf = p["spine_fingers"]
    sl_ns = slew_ps / 1000.0
    dv_cgen_v = dvth_cgen_mv / 1000.0

    # Active candidate dual-NOR2 has GB<k> = 0, SELB<b> falling VDD -> 0.
    # Spine NAND2 drives 14 NOR2s + 1 INV on each side of the center spine.
    other_cgen_gates = (29 if p["left_columns"] > 0 else 14) * fins
    lines = [
        f"Vevh EVH 0 PWL(0 0 {t_eval_ns:g}n 0 {t_eval_ns + sl_ns:g}n {vdd:g})",
        f"Vblkl BLKL 0 {vdd:g}",
        # Center-spine NAND2: SELB = NAND2(EVH, BLKL)
        f"NSP_PA SELB EVH {vdd_spine} {vdd_spine} {pmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_PB SELB BLKL {vdd_spine} {vdd_spine} {pmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_NA SELB EVH sp_mid {vss_spine} {nmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_NB sp_mid BLKL {vss_spine} {vss_spine} {nmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        # SELB horizontal M4/M2 route into CGEN lane + unselected CGEN gate loads
        f"RSELB SELB SELB_L {p['selb_ohm']:.4f}",
        f"CSELB SELB_L {vss_cgen} {p['selb_ff']:.4f}f",
        f"NCGEN_SELP {vdd_cgen} SELB_L {vdd_cgen} {vdd_cgen} {pmos} L={GATE_WIDTH}n NFIN={fins} NF={other_cgen_gates // fins}",
        f"NCGEN_SELN {vss_cgen} SELB_L {vss_cgen} {vss_cgen} {nmos} L={GATE_WIDTH}n NFIN={fins} NF={other_cgen_gates // fins}",
    ]
    # Dual-NOR2 CGEN pull-up PMOS (optional +dvth_cgen_mv reduces Vsg via +dV on PMOS gates)
    if dv_cgen_v != 0.0:
        lines += [
            f"Vshift_cgen_g GB_PEFF {vss_cgen} {dv_cgen_v:g}",
            f"Vshift_cgen_s SELB_PEFF SELB_L {dv_cgen_v:g}",
            f"NCG_P1 cg_pm GB_PEFF {vdd_cgen} {vdd_cgen} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NCG_P2 C_OUT SELB_PEFF cg_pm {vdd_cgen} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        ]
    else:
        lines += [
            f"NCG_P1 cg_pm {vss_cgen} {vdd_cgen} {vdd_cgen} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NCG_P2 C_OUT SELB_L cg_pm {vdd_cgen} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        ]
    lines += [
        f"NCG_N1 C_OUT SELB_L {vss_cgen} {vss_cgen} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NCG_N2 C_OUT {vss_cgen} {vss_cgen} {vss_cgen} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
    ]
    # 4-segment M2 candidate rail RC ladder with half_columns - 1 selector gate loads.
    segs = 4
    r_seg = p["cand_m2_ohm"] / segs
    c_seg = p["cand_m2_ff"] / segs
    other_cols = max(p["half_columns"] - 1, 0)
    q, rem = divmod(other_cols, segs)
    prev = "C_OUT"
    for k in range(segs):
        nxt = "C_FAR" if k == segs - 1 else f"C_M{k + 1}"
        lines.append(f"RCAND_{k} {prev} {nxt} {r_seg:.4f}")
        lines.append(f"CCAND_{k} {nxt} {vss_cgen} {c_seg:.4f}f")
        nf_k = q + (1 if k < rem else 0)
        if nf_k > 0:
            lines.append(
                f"NCAND_LOAD{k} {vss_cgen} {nxt} {vss_cgen} {vss_cgen} {arr_nmos} "
                f"L={GATE_WIDTH}n NFIN={fins} NF={nf_k}"
            )
        prev = nxt
    return lines


def _brom_bitline_ladder_lines(
    prefix: str,
    near_node: str,
    p: Mapping[str, Any],
    *,
    arr_nmos: str,
    off_devices: int,
    leak_gate_node: str = "0",
    outlier_gate_node: str | None = None,
    segments: int = 16,
    vss_node: str = "0",
) -> tuple[list[str], str]:
    """Distributed M3 B-ROM bitline RC ladder (calibrated 100.9 aF/um); returns ``(lines, far_node)``."""
    lines: list[str] = []
    r_seg = p["bl_m3_ohm"] / segments
    c_seg = p["bl_m3_ff"] / segments
    fins = p["fins"]
    regular = off_devices - (1 if outlier_gate_node is not None and off_devices > 0 else 0)
    q, rem = divmod(max(regular, 0), segments)
    prev = near_node
    for s in range(segments):
        cur = f"{prefix}_{s + 1}"
        lines.append(f"R{prefix}_{s} {prev} {cur} {r_seg:.4f}")
        lines.append(f"C{prefix}_{s} {cur} {vss_node} {c_seg:.4f}f")
        nf_s = q + (1 if s < rem else 0)
        if nf_s > 0:
            lines.append(
                f"N{prefix}_OFF{s} {cur} {leak_gate_node} {vss_node} {vss_node} "
                f"{arr_nmos} L={GATE_WIDTH}n NFIN={fins} NF={nf_s}"
            )
        prev = cur
    if outlier_gate_node is not None and off_devices > 0:
        # Worst-case single low-Vt outlier sits at the near (readout) edge of the bitline.
        lines.append(
            f"N{prefix}_OUTLIER {near_node} {outlier_gate_node} {vss_node} {vss_node} "
            f"{arr_nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
    return lines, prev


def _keeper_lines(
    prefix: str,
    bl_node: str,
    dout_node: str,
    *,
    pmos: str,
    keeper_fins: int,
    keeper_stack: int,
    keeper_mode: Literal["feedback", "gated"] = "feedback",
    vdd_source: str = "VDD",
    vdd_bulk: str = "VDD",
    k_enb_node: str = "K_ENB",
) -> list[str]:
    """Emit B-ROM bitline PMOS keeper stack (drawn feedback or delayed-enable gated)."""
    if keeper_fins <= 0:
        return []
    lines: list[str] = []
    nodes = [bl_node, *(f"{prefix}_K{i}" for i in range(keeper_stack - 1)), vdd_source]
    for i in range(keeper_stack):
        if keeper_mode == "gated" and i == keeper_stack - 1:
            gate = k_enb_node
        else:
            gate = dout_node
        lines.append(
            f"N{prefix}_KP{i} {nodes[i]} {gate} {nodes[i + 1]} {vdd_bulk} {pmos} "
            f"L={GATE_WIDTH}n NFIN={keeper_fins} NF=1"
        )
    return lines


def _post_sense_mux_and_latch_lines(
    p: Mapping[str, Any],
    *,
    dout_node: str,
    nmos: str,
    pmos: str,
    vdd: float,
    vdd_node: str = "VDD",
    vss_node: str = "0",
) -> list[str]:
    """Drawn B-ROM static post-sense column mux (ways=1/2/4/8) + transparent 8T latch -> ``Q``."""
    fins = p["fins"]
    ways = p["ways"]
    lines: list[str] = []

    def add_inv(tag: str, inp: str, out: str) -> None:
        lines.append(
            f"N{tag}_P {out} {inp} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_N {out} {inp} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )

    def add_nand2(tag: str, a: str, b: str, out: str) -> None:
        mid = f"{tag}_mid"
        lines.append(
            f"N{tag}_PA {out} {a} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_PB {out} {b} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_NA {out} {a} {mid} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_NB {mid} {b} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )

    def add_aoi22(tag: str, a: str, b: str, c: str, d: str, out: str) -> None:
        l_n, r_n, m_p = f"{tag}_ln", f"{tag}_rn", f"{tag}_mp"
        lines.append(
            f"N{tag}_NA {out} {a} {l_n} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_NB {l_n} {b} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_NC {out} {c} {r_n} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_ND {r_n} {d} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_PA {m_p} {a} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_PB {m_p} {b} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_PC {out} {c} {m_p} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )
        lines.append(
            f"N{tag}_PD {out} {d} {m_p} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1"
        )

    if ways == 1:
        mux_out = dout_node
    elif ways == 2:
        add_aoi22("MX2", dout_node, vdd_node, vss_node, vss_node, "MX2_B")
        add_inv("MX2I", "MX2_B", "MUX_OUT")
        mux_out = "MUX_OUT"
    elif ways == 4:
        add_aoi22("MX4A", dout_node, vdd_node, vss_node, vss_node, "MX4_A")
        add_aoi22("MX4B", vss_node, vss_node, vss_node, vss_node, "MX4_B")
        add_nand2("MX4N", "MX4_A", "MX4_B", "MUX_OUT")
        mux_out = "MUX_OUT"
    else:  # ways == 8: mux4 + mux2 (matching compiler.py:add_mux8)
        add_aoi22("MX8A", dout_node, vdd_node, vss_node, vss_node, "MX8_A")
        add_aoi22("MX8B", vss_node, vss_node, vss_node, vss_node, "MX8_B")
        add_nand2("MX8L", "MX8_A", "MX8_B", "MX8_LO")
        add_aoi22("MX8H", "MX8_LO", vdd_node, vss_node, vss_node, "MX8_HB")
        add_inv("MX8I", "MX8_HB", "MUX_OUT")
        mux_out = "MUX_OUT"

    # Transparent 8T sample latch (SAMPLE=VDD, SAMPLEB=0 during eval) -> Q
    lines += [
        f"VSAMP SAMPLE 0 {vdd:g}",
        "VSAMPB SAMPLEB 0 0",
        f"NML_NT LX SAMPLE {mux_out} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_PT LX SAMPLEB {mux_out} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_PI LY LX {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_NI LY LX {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_PO Q LY {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_NO Q LY {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_PF LX SAMPLE Q {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"NML_NF LX SAMPLEB Q {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        f"CQ Q {vss_node} 1.0f",
    ]
    return lines


def _readout_sense_lines(
    p: Mapping[str, Any],
    *,
    bl_node: str,
    bl_other_node: str | None,
    dout_node: str,
    nmos: str,
    pmos: str,
    dvth_sense_mv: float = 0.0,
    vdd_node: str = "VDD",
    vss_node: str = "0",
) -> list[str]:
    """Emit B-ROM readout sense gate (INV for banks=1, NAND2 for banks=2)."""
    fins = p["fins"]
    dv_s = dvth_sense_mv / 1000.0
    lines: list[str] = []
    if dv_s != 0.0:
        bl_p_gate = f"{bl_node}_SEFF"
        lines.append(f"Vshift_sense {bl_p_gate} {bl_node} {dv_s:g}")
    else:
        bl_p_gate = bl_node

    if p["banks"] == 2:
        other = bl_other_node or "BL_UNSEL"
        lines += [
            f"NRO_PA {dout_node} {bl_p_gate} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NRO_PB {dout_node} {other} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NRO_NA {dout_node} {bl_node} ro_xn {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NRO_NB ro_xn {other} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        ]
    else:
        lines += [
            f"NRO_P {dout_node} {bl_p_gate} {vdd_node} {vdd_node} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
            f"NRO_N {dout_node} {bl_node} {vss_node} {vss_node} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
        ]
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# BENCH 1: 6-Sigma(Vt) Pelgrom Weak-Drive Mismatch
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class BromWeakDrivePoint:
    """Single B-ROM weak-drive mismatch operating point."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    fins: int
    ways: int
    banks: int
    replica_blocks: int
    vt: str
    periph_vt: str
    keeper_fins: int
    keeper_stack: int
    dvth_sel_mv: float
    dvth_cgen_mv: float
    dvth_sense_mv: float
    k_sigma: float
    bl_pre_v: float | None
    bl_min_v: float | None
    bl_swing_mv: float | None
    t_cgen_ps: float | None
    t_bl_100mv_ps: float | None
    t_bl_half_ps: float | None
    t_dout_ps: float | None
    clk_q_ps: float | None
    q_end_v: float | None
    passed_1ns: bool
    passed_2ns: bool
    passed_4ns: bool


@dataclass(frozen=True)
class BromWeakDriveSweep:
    """Sweep of ``+DeltaVt`` (0..240 mV) for one B-ROM geometry, fin count & corner."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    fins: int
    ways: int
    banks: int
    replica_blocks: int
    vt: str
    periph_vt: str
    sigma_sel_mv: float
    sigma_cgen_mv: float
    sigma_sense_mv: float
    include_cgen_sense_mismatch: bool
    points: tuple[BromWeakDrivePoint, ...]
    max_dvth_pass_1ns_mv: float
    max_k_sigma_pass_1ns: float
    max_dvth_pass_2ns_mv: float
    max_k_sigma_pass_2ns: float
    max_dvth_pass_4ns_mv: float
    max_k_sigma_pass_4ns: float
    passed_6sigma_2ns: bool
    passed_6sigma_4ns: bool


def render_brom_weak_drive_deck(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    dvth_sel_mv: float = 0.0,
    dvth_cgen_mv: float = 0.0,
    dvth_sense_mv: float = 0.0,
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    window_ns: float = 4.0,
    slew_ps: float = 40.0,
    step_ps: float = 2.0,
) -> str:
    """Render BSIM-CMG 107 deck for B-ROM programmed-``1`` weak-drive mismatch."""
    p = _brom_electrical_params(
        spec, periph_vt=periph_vt, wire_cap_ff_per_um=wire_cap_ff_per_um
    )
    vdd = corner.vdd
    half = vdd / 2.0
    arr_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    t_pre_ns = 0.5
    t_eval_ns = 0.6
    end_ns = t_eval_ns + window_ns
    sl_ns = slew_ps / 1000.0
    dv_sel_v = dvth_sel_mv / 1000.0

    lines = [
        (
            f"* B-ROM weak-drive mismatch: {spec.depth}x{spec.bits} m={spec.ways} "
            f"b={spec.banks} f={spec.fins} {corner.name} "
            f"dVt_sel={dvth_sel_mv:g}mV dVt_cgen={dvth_cgen_mv:g}mV dVt_sense={dvth_sense_mv:g}mV"
        ),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD 0 {vdd:g}",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
    ]
    lines += _cgen_and_spine_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        arr_nmos=arr_nmos,
        vdd=vdd,
        t_eval_ns=t_eval_ns,
        slew_ps=slew_ps,
        dvth_cgen_mv=dvth_cgen_mv,
    )
    # Precharge PMOS + optional feedback keeper on selected bitline BL_S
    lines.append(
        f"NMPRE BL_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1"
    )
    lines += _keeper_lines(
        "BL",
        "BL_S",
        "DOUT",
        pmos=pmos,
        keeper_fins=p["keeper_fins"],
        keeper_stack=p["keeper_stack"],
        keeper_mode="feedback",
    )
    # Distributed M3 bitline ladder (100.9 aF/um) + (2 * replica_blocks - 1) off NMOS
    bl_lines, far_node = _brom_bitline_ladder_lines(
        "BL",
        "BL_S",
        p,
        arr_nmos=arr_nmos,
        off_devices=max(2 * p["replica_blocks"] - 1, 0),
    )
    lines += bl_lines
    # Active far-end B-ROM selector pull-down NMOS with +dvth_sel_mv gate shift
    lines += [
        f"Vshift_sel C_FAR C_SEL_EFF {dv_sel_v:g}",
        f"Nsel_act {far_node} C_SEL_EFF 0 0 {arr_nmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1",
    ]
    if p["banks"] == 2:
        # Unselected half-bank bitline stays precharged at VDD
        lines += [
            f"NMPRE_U BL_UNSEL PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1",
            f"CBL_U BL_UNSEL 0 {max(p['bl_m3_ff'], 1.0):.4f}f",
        ]
    lines += _readout_sense_lines(
        p,
        bl_node="BL_S",
        bl_other_node="BL_UNSEL" if p["banks"] == 2 else None,
        dout_node="DOUT",
        nmos=nmos,
        pmos=pmos,
        dvth_sense_mv=dvth_sense_mv,
    )
    lines += _post_sense_mux_and_latch_lines(p, dout_node="DOUT", nmos=nmos, pmos=pmos, vdd=vdd)
    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        f".measure tran bl_pre FIND v(BL_S) AT={t_eval_ns:g}n",
        f".measure tran bl_min MIN v(BL_S) FROM={t_eval_ns:g}n TO={end_ns:g}n",
        f".measure tran t_cgen TRIG v(EVH) VAL={half:g} RISE=1 TARG v(C_FAR) VAL={half:g} RISE=1",
        (
            f".measure tran t_bl_100mv TRIG v(C_FAR) VAL={half:g} RISE=1 "
            f"TARG v(BL_S) VAL={vdd - 0.1:g} FALL=1"
        ),
        (
            f".measure tran t_bl_half TRIG v(C_FAR) VAL={half:g} RISE=1 "
            f"TARG v(BL_S) VAL={half:g} FALL=1"
        ),
        f".measure tran t_dout TRIG v(EVH) VAL={half:g} RISE=1 TARG v(DOUT) VAL={half:g} RISE=1",
        f".measure tran clk_q TRIG v(EVH) VAL={half:g} RISE=1 TARG v(Q) VAL={half:g} RISE=1",
        f".measure tran q_1ns FIND v(Q) AT={t_eval_ns + 1.0:g}n",
        f".measure tran q_2ns FIND v(Q) AT={t_eval_ns + 2.0:g}n",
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


def run_brom_weak_drive_point(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_sel_mv: float = 0.0,
    dvth_cgen_mv: float | None = None,
    dvth_sense_mv: float | None = None,
    include_cgen_sense_mismatch: bool = False,
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    window_ns: float = 4.0,
    ngspice: str = "ngspice",
) -> BromWeakDrivePoint:
    """Run one B-ROM weak-drive BSIM-CMG 107 SPICE simulation."""
    osdi_path = osdi or find_osdi()
    sig_sel = sigma_vt_mv(spec.fins)
    sig_cgen = sigma_vt_mv(2 * spec.fins)  # 2 series PMOS pull-up in dual-NOR2 CGEN
    sig_sense = sigma_vt_mv(spec.fins)
    k_sig = dvth_sel_mv / sig_sel
    # Peripheral stages have ~100x fewer instances than array selectors -> ~0.5*k_sigma (capped 3σ).
    k_periph = min(0.5 * k_sig, 3.0)
    if dvth_cgen_mv is None:
        dvth_cgen_mv = round(k_periph * sig_cgen, 2) if include_cgen_sense_mismatch else 0.0
    if dvth_sense_mv is None:
        dvth_sense_mv = round(k_periph * sig_sense, 2) if include_cgen_sense_mismatch else 0.0
    eff_pvt = _resolve_periph_vt(spec, periph_vt)

    def _exec(td: Path) -> BromWeakDrivePoint:
        models = _write_corner_models(
            corner, _spec_vts(spec, eff_pvt), td / f"{corner.name}.pm"
        )
        deck = render_brom_weak_drive_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            dvth_sel_mv=dvth_sel_mv,
            dvth_cgen_mv=dvth_cgen_mv,
            dvth_sense_mv=dvth_sense_mv,
            periph_vt=eff_pvt,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
            window_ns=window_ns,
        )
        tag = f"brom_wd_{geometry_name}_{corner.name}_f{spec.fins}_dv{round(dvth_sel_mv)}.sp"
        m = _run_ngspice_measures(td / tag, deck, ngspice=ngspice)
        bl_pre = m.get("bl_pre")
        bl_min = m.get("bl_min")
        swing_mv = (
            round((bl_pre - bl_min) * 1000.0, 2)
            if bl_pre is not None and bl_min is not None
            else None
        )
        t_cgen = None if m.get("t_cgen") is None else round(m["t_cgen"] * 1e12, 2)
        t_100 = None if m.get("t_bl_100mv") is None else round(m["t_bl_100mv"] * 1e12, 2)
        t_half = None if m.get("t_bl_half") is None else round(m["t_bl_half"] * 1e12, 2)
        t_dout = None if m.get("t_dout") is None else round(m["t_dout"] * 1e12, 2)
        clk_q = None if m.get("clk_q") is None else round(m["clk_q"] * 1e12, 2)
        q_1ns = m.get("q_1ns")
        q_2ns = m.get("q_2ns")
        q_end = m.get("q_end")
        v_hi = (1.0 - LEVEL_TOLERANCE) * corner.vdd
        return BromWeakDrivePoint(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            temperature_c=corner.temperature_c,
            fins=spec.fins,
            ways=spec.ways,
            banks=spec.banks,
            replica_blocks=spec.replica_blocks,
            vt=spec.vt,
            periph_vt=eff_pvt,
            keeper_fins=spec.keeper_fins,
            keeper_stack=spec.keeper_stack,
            dvth_sel_mv=round(dvth_sel_mv, 2),
            dvth_cgen_mv=round(dvth_cgen_mv, 2),
            dvth_sense_mv=round(dvth_sense_mv, 2),
            k_sigma=round(k_sig, 2),
            bl_pre_v=None if bl_pre is None else round(bl_pre, 4),
            bl_min_v=None if bl_min is None else round(bl_min, 4),
            bl_swing_mv=swing_mv,
            t_cgen_ps=t_cgen,
            t_bl_100mv_ps=t_100,
            t_bl_half_ps=t_half,
            t_dout_ps=t_dout,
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
    with tempfile.TemporaryDirectory(prefix="brom_wd_") as tmp:
        return _exec(Path(tmp))


def run_brom_weak_drive_sweep(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_values_mv: Sequence[float] = DEFAULT_DVTH_SWEEP_MV,
    include_cgen_sense_mismatch: bool = False,
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> BromWeakDriveSweep:
    """Sweep ``+DeltaVt`` from 0 to +240 mV for one B-ROM geometry, fin count & corner."""
    osdi_path = osdi or find_osdi()
    sig_sel = sigma_vt_mv(spec.fins)
    sig_cgen = sigma_vt_mv(2 * spec.fins)
    sig_sense = sigma_vt_mv(spec.fins)
    eff_pvt = _resolve_periph_vt(spec, periph_vt)

    def _run_all(base: Path) -> list[BromWeakDrivePoint]:
        def one(idx_dv: tuple[int, float]) -> BromWeakDrivePoint:
            idx, dv = idx_dv
            return run_brom_weak_drive_point(
                spec,
                corner,
                geometry_name=geometry_name,
                dvth_sel_mv=dv,
                include_cgen_sense_mismatch=include_cgen_sense_mismatch,
                periph_vt=eff_pvt,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                osdi=osdi_path,
                work_dir=base / f"pt_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            return list(pool.map(one, enumerate(dvth_values_mv)))

    if work_dir is not None:
        pts = _run_all(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="brom_wd_sweep_") as tmp:
            pts = _run_all(Path(tmp))

    pass1 = [pt.dvth_sel_mv for pt in pts if pt.passed_1ns]
    pass2 = [pt.dvth_sel_mv for pt in pts if pt.passed_2ns]
    pass4 = [pt.dvth_sel_mv for pt in pts if pt.passed_4ns]
    max1 = max(pass1) if pass1 else -1.0
    max2 = max(pass2) if pass2 else -1.0
    max4 = max(pass4) if pass4 else -1.0
    target_6s = round(6.0 * sig_sel, 2) - 1e-6
    return BromWeakDriveSweep(
        geometry=geometry_name,
        corner=corner.name,
        vdd=corner.vdd,
        temperature_c=corner.temperature_c,
        fins=spec.fins,
        ways=spec.ways,
        banks=spec.banks,
        replica_blocks=spec.replica_blocks,
        vt=spec.vt,
        periph_vt=eff_pvt,
        sigma_sel_mv=round(sig_sel, 2),
        sigma_cgen_mv=round(sig_cgen, 2),
        sigma_sense_mv=round(sig_sense, 2),
        include_cgen_sense_mismatch=include_cgen_sense_mismatch,
        points=tuple(pts),
        max_dvth_pass_1ns_mv=max1,
        max_k_sigma_pass_1ns=round(max1 / sig_sel, 2) if max1 >= 0 else 0.0,
        max_dvth_pass_2ns_mv=max2,
        max_k_sigma_pass_2ns=round(max2 / sig_sel, 2) if max2 >= 0 else 0.0,
        max_dvth_pass_4ns_mv=max4,
        max_k_sigma_pass_4ns=round(max4 / sig_sel, 2) if max4 >= 0 else 0.0,
        passed_6sigma_2ns=(max2 >= target_6s),
        passed_6sigma_4ns=(max4 >= target_6s),
    )


def run_brom_weak_drive_signoff(
    geometries: Sequence[BromHeroGeometry] = BROM_HERO_GEOMETRIES,
    *,
    fins_list: Sequence[int] = (1, 2, 3),
    corners: Sequence[str] = tuple(SIGNOFF_CORNERS),
    dvth_values_mv: Sequence[float] = DEFAULT_DVTH_SWEEP_MV,
    include_cgen_sense_mismatch: bool = False,
    vt: str = "rvt",
    periph_vt: str | None = None,
    keeper_fins: int = 0,
    keeper_stack: int = 2,
    osdi: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> list[BromWeakDriveSweep]:
    """Run Bench 1 ``6σ(Vt)`` weak-drive signoff across geometries, fin counts, and corners."""
    osdi_path = osdi or find_osdi()
    results: list[BromWeakDriveSweep] = []
    for g in geometries:
        for f in fins_list:
            spec = build_brom_hero_spec(
                g.depth,
                g.bits,
                g.ways,
                g.banks,
                fins=f,
                vt=vt,
                keeper_fins=keeper_fins,
                keeper_stack=keeper_stack,
            )
            for cname in corners:
                results.append(
                    run_brom_weak_drive_sweep(
                        spec,
                        SIGNOFF_CORNERS[cname],
                        geometry_name=g.name,
                        dvth_values_mv=dvth_values_mv,
                        include_cgen_sense_mismatch=include_cgen_sense_mismatch,
                        periph_vt=periph_vt,
                        osdi=osdi_path,
                        jobs=jobs,
                        ngspice=ngspice,
                    )
                )
    return results


# ══════════════════════════════════════════════════════════════════════════════
# BENCH 2: FF 125 C Unselected-Selector Leakage Droop & Keeper Sizing
# ══════════════════════════════════════════════════════════════════════════════
KeeperMode = Literal["feedback", "gated"]


@dataclass(frozen=True)
class BromKeeperEvalResult:
    """Read-``1`` evaluation contention measurement paired with a keeper setting."""

    corner: str
    keeper_fins: int
    keeper_stack: int
    keeper_mode: KeeperMode
    t_dout_base_ps: float | None
    t_dout_keeper_ps: float | None
    eval_delay_penalty_ps: float | None
    eval_delay_penalty_pct: float | None
    peak_contention_ua: float
    bl_end_v: float | None
    dout_end_v: float | None
    eval_passed: bool
    zero_eval_contention: bool


@dataclass(frozen=True)
class BromLeakageDroopPoint:
    """Single B-ROM read-``0`` unselected-selector leakage-droop operating point."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    fins: int
    ways: int
    banks: int
    replica_blocks: int
    off_devices_per_bl: int
    mismatch_mode: Literal["uniform", "statistical"]
    dvth_leak_mv: float
    k_sigma: float
    keeper_fins: int
    keeper_stack: int
    keeper_mode: KeeperMode
    bl_pre_v: float | None
    bl_droop_1ns_mv: float | None
    bl_droop_5ns_mv: float | None
    bl_droop_20ns_mv: float | None
    dout_1ns_v: float | None
    dout_5ns_v: float | None
    dout_20ns_v: float | None
    noise_margin_20ns_mv: float | None
    i_leak_bl_ua: float | None
    i_keeper_hold_ua: float | None
    pass_1ns: bool
    pass_5ns: bool
    pass_20ns: bool
    eval_contention: BromKeeperEvalResult | None = None


@dataclass(frozen=True)
class BromLeakageDroopSweep:
    """Leakage-droop sweep across ``-DeltaVt`` for one B-ROM geometry, corner & keeper."""

    geometry: str
    corner: str
    vdd: float
    temperature_c: float
    fins: int
    ways: int
    banks: int
    replica_blocks: int
    mismatch_mode: Literal["uniform", "statistical"]
    keeper_fins: int
    keeper_stack: int
    keeper_mode: KeeperMode
    points: tuple[BromLeakageDroopPoint, ...]
    needs_keeper_read: bool
    needs_keeper_hold: bool
    eval_contention: BromKeeperEvalResult | None = None


def render_brom_leakage_droop_deck(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    dvth_leak_mv: float = 0.0,
    mismatch_mode: Literal["uniform", "statistical"] = "statistical",
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    keeper_mode: KeeperMode = "feedback",
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    window_ns: float = 20.0,
    slew_ps: float = 40.0,
    step_ps: float = 10.0,
) -> str:
    """Render BSIM-CMG 107 deck for B-ROM read-``0`` unselected-selector leakage droop.

    Models worst-case all-blocks-programmed bitline leakage (``2 * replica_blocks``
    off NMOS drains per bitline: every live selector plus every grounded isolation
    transistor). For ``banks == 2``, both ``BL_BOT`` and ``BL_TOP`` float and leak
    into the 4T ``NAND2`` dual-bank readout simultaneously.

    ``dvth_leak_mv >= 0`` specifies the magnitude of negative Vt shift (lower Vt ->
    exponentially higher subthreshold leakage, modeled via ``+dvth_leak_mv`` gate bias).
    """
    if dvth_leak_mv < 0:
        raise ValueError(f"dvth_leak_mv magnitude must be >= 0, got {dvth_leak_mv}")
    p = _brom_electrical_params(
        spec, periph_vt=periph_vt, wire_cap_ff_per_um=wire_cap_ff_per_um
    )
    k_fins = spec.keeper_fins if keeper_fins is None else int(keeper_fins)
    k_stack = spec.keeper_stack if keeper_stack is None else int(keeper_stack)
    vdd = corner.vdd
    arr_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    t_pre_ns = 0.5
    t_ref_ns = 0.6
    end_ns = t_ref_ns + window_ns
    sl_ns = slew_ps / 1000.0
    sig_sel = sigma_vt_mv(p["fins"])
    off_devices = 2 * p["replica_blocks"]

    if mismatch_mode == "uniform":
        bg_shift_v = dvth_leak_mv / 1000.0
        outlier_shift_v: float | None = None
    elif mismatch_mode == "statistical":
        # Per-device random N(0, sigma^2) population mean: E[exp(-dVt/Se)] = exp(sigma^2/(2*Se^2))
        eff_mean_mv = (sig_sel**2) / (2.0 * corner.subthreshold_se_mv)
        bg_shift_v = eff_mean_mv / 1000.0 if dvth_leak_mv > 0 else 0.0
        outlier_shift_v = dvth_leak_mv / 1000.0
    else:
        raise ValueError(f"unknown mismatch_mode: {mismatch_mode!r}")

    lines = [
        (
            f"* B-ROM leakage droop: {spec.depth}x{spec.bits} m={spec.ways} "
            f"b={spec.banks} f={spec.fins} {corner.name} mode={mismatch_mode} "
            f"dVt=-{dvth_leak_mv:g}mV k={k_fins}s{k_stack}({keeper_mode})"
        ),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD 0 {vdd:g}",
        "Vmeas_keeper VDD VDD_KP 0",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
        f"Vleak_bg G_LEAK_BG 0 {bg_shift_v:g}",
    ]
    if outlier_shift_v is not None:
        lines.append(f"Vleak_out G_LEAK_OUT 0 {outlier_shift_v:g}")
    if k_fins > 0 and keeper_mode == "gated":
        t_kon = t_ref_ns + 0.35
        lines.append(
            f"Vken K_ENB 0 PWL(0 {vdd:g} {t_kon:g}n {vdd:g} {t_kon + sl_ns:g}n 0)"
        )

    # Zero-volt ammeter measuring bitline leakage current leaving BL_S into array ladder
    lines += [
        f"NMPRE BL_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1",
        "Vmeas_bl BL_S BL_ARR 0",
    ]
    lines += _keeper_lines(
        "BL",
        "BL_S",
        "DOUT",
        pmos=pmos,
        keeper_fins=k_fins,
        keeper_stack=k_stack,
        keeper_mode=keeper_mode,
        vdd_source="VDD_KP",
        vdd_bulk="VDD",
    )
    bl_lines, _ = _brom_bitline_ladder_lines(
        "BL",
        "BL_ARR",
        p,
        arr_nmos=arr_nmos,
        off_devices=off_devices,
        leak_gate_node="G_LEAK_BG",
        outlier_gate_node="G_LEAK_OUT" if outlier_shift_v is not None else None,
    )
    lines += bl_lines

    if p["banks"] == 2:
        # Both bottom and top half-bitlines float and leak simultaneously into NAND2(BL_BOT, BL_TOP)
        lines.append(
            f"NMPRE_TOP BL_TOP_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1"
        )
        lines += _keeper_lines(
            "BLT",
            "BL_TOP_S",
            "DOUT",
            pmos=pmos,
            keeper_fins=k_fins,
            keeper_stack=k_stack,
            keeper_mode=keeper_mode,
            vdd_source="VDD",
            vdd_bulk="VDD",
        )
        top_lines, _ = _brom_bitline_ladder_lines(
            "BLT",
            "BL_TOP_S",
            p,
            arr_nmos=arr_nmos,
            off_devices=2 * p["top_blocks"],
            leak_gate_node="G_LEAK_BG",
            outlier_gate_node=None,
        )
        lines += top_lines

    lines += _readout_sense_lines(
        p,
        bl_node="BL_S",
        bl_other_node="BL_TOP_S" if p["banks"] == 2 else None,
        dout_node="DOUT",
        nmos=nmos,
        pmos=pmos,
    )
    lines += _post_sense_mux_and_latch_lines(p, dout_node="DOUT", nmos=nmos, pmos=pmos, vdd=vdd)
    t1 = t_ref_ns + 1.0
    t5 = min(t_ref_ns + 5.0, end_ns)
    t20 = end_ns
    lines += [
        _LEAKAGE_SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        f".measure tran bl_pre FIND v(BL_S) AT={t_ref_ns:g}n",
        f".measure tran bl_1ns FIND v(BL_S) AT={t1:g}n",
        f".measure tran bl_5ns FIND v(BL_S) AT={t5:g}n",
        f".measure tran bl_20ns FIND v(BL_S) AT={t20:g}n",
        f".measure tran dout_1ns FIND v(DOUT) AT={t1:g}n",
        f".measure tran dout_5ns FIND v(DOUT) AT={t5:g}n",
        f".measure tran dout_20ns FIND v(DOUT) AT={t20:g}n",
        f".measure tran i_leak_bl FIND i(Vmeas_bl) AT={t1:g}n",
        f".measure tran i_keeper_hold FIND i(Vmeas_keeper) AT={t20:g}n",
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


def render_brom_keeper_eval_deck(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    keeper_fins: int,
    keeper_stack: int = 2,
    keeper_mode: KeeperMode = "feedback",
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    window_ns: float = 2.0,
    slew_ps: float = 40.0,
    step_ps: float = 2.0,
) -> str:
    """Render BSIM-CMG 107 read-``1`` deck quantifying keeper evaluation contention."""
    p = _brom_electrical_params(
        spec, periph_vt=periph_vt, wire_cap_ff_per_um=wire_cap_ff_per_um
    )
    vdd = corner.vdd
    half = vdd / 2.0
    arr_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    t_pre_ns = 0.5
    t_eval_ns = 0.6
    end_ns = t_eval_ns + window_ns
    sl_ns = slew_ps / 1000.0

    lines = [
        (
            f"* B-ROM keeper read-1 contention: {spec.depth}x{spec.bits} m={spec.ways} "
            f"b={spec.banks} f={spec.fins} {corner.name} k={keeper_fins}s{keeper_stack}({keeper_mode})"
        ),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD 0 {vdd:g}",
        "Vmeas_keeper VDD VDD_KP 0",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
    ]
    if keeper_fins > 0 and keeper_mode == "gated":
        # Delayed keeper turns on only AFTER evaluation completes -> zero eval contention!
        t_kon = t_eval_ns + 1.4
        lines.append(
            f"Vken K_ENB 0 PWL(0 {vdd:g} {t_kon:g}n {vdd:g} {t_kon + sl_ns:g}n 0)"
        )
    lines += _cgen_and_spine_lines(
        p,
        nmos=nmos,
        pmos=pmos,
        arr_nmos=arr_nmos,
        vdd=vdd,
        t_eval_ns=t_eval_ns,
        slew_ps=slew_ps,
    )
    lines.append(
        f"NMPRE BL_S PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1"
    )
    lines += _keeper_lines(
        "BL",
        "BL_S",
        "DOUT",
        pmos=pmos,
        keeper_fins=keeper_fins,
        keeper_stack=keeper_stack,
        keeper_mode=keeper_mode,
        vdd_source="VDD_KP",
        vdd_bulk="VDD",
    )
    bl_lines, far_node = _brom_bitline_ladder_lines(
        "BL",
        "BL_S",
        p,
        arr_nmos=arr_nmos,
        off_devices=max(2 * p["replica_blocks"] - 1, 0),
    )
    lines += bl_lines
    lines.append(
        f"Nsel_act {far_node} C_FAR 0 0 {arr_nmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1"
    )
    if p["banks"] == 2:
        lines += [
            f"NMPRE_U BL_UNSEL PRECHN VDD VDD {pmos} L={GATE_WIDTH}n NFIN={p['fins']} NF=1",
            f"CBL_U BL_UNSEL 0 {max(p['bl_m3_ff'], 1.0):.4f}f",
        ]
    lines += _readout_sense_lines(
        p,
        bl_node="BL_S",
        bl_other_node="BL_UNSEL" if p["banks"] == 2 else None,
        dout_node="DOUT",
        nmos=nmos,
        pmos=pmos,
    )
    lines += _post_sense_mux_and_latch_lines(p, dout_node="DOUT", nmos=nmos, pmos=pmos, vdd=vdd)
    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        f".measure tran t_dout TRIG v(EVH) VAL={half:g} RISE=1 TARG v(DOUT) VAL={half:g} RISE=1",
        f".measure tran i_kp_peak MAX i(Vmeas_keeper) FROM={t_eval_ns:g}n TO={t_eval_ns + 1.2:g}n",
        f".measure tran bl_end FIND v(BL_S) AT={end_ns:g}n",
        f".measure tran dout_end FIND v(DOUT) AT={end_ns:g}n",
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


def run_brom_keeper_eval_point(
    spec: BromSpec,
    corner: SignoffCorner = SIGNOFF_CORNERS["SS_0.63V_125C"],
    *,
    keeper_fins: int,
    keeper_stack: int = 2,
    keeper_mode: KeeperMode = "feedback",
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    ngspice: str = "ngspice",
) -> BromKeeperEvalResult:
    """Measure read-``1`` delay penalty and peak contention current for one keeper configuration."""
    osdi_path = osdi or find_osdi()
    eff_pvt = _resolve_periph_vt(spec, periph_vt)

    def _exec(td: Path) -> BromKeeperEvalResult:
        models = _write_corner_models(
            corner, _spec_vts(spec, eff_pvt), td / f"{corner.name}.pm"
        )
        base_deck = render_brom_keeper_eval_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            keeper_fins=0,
            keeper_stack=keeper_stack,
            keeper_mode=keeper_mode,
            periph_vt=eff_pvt,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
        )
        m_base = _run_ngspice_measures(td / "eval_base.sp", base_deck, ngspice=ngspice)
        t_base = None if m_base.get("t_dout") is None else round(m_base["t_dout"] * 1e12, 2)

        if keeper_fins <= 0:
            bl_end = m_base.get("bl_end")
            dout_end = m_base.get("dout_end")
            passed = bool(
                t_base is not None
                and bl_end is not None
                and dout_end is not None
                and bl_end <= LEVEL_TOLERANCE * corner.vdd
                and dout_end >= (1.0 - LEVEL_TOLERANCE) * corner.vdd
            )
            return BromKeeperEvalResult(
                corner=corner.name,
                keeper_fins=0,
                keeper_stack=keeper_stack,
                keeper_mode=keeper_mode,
                t_dout_base_ps=t_base,
                t_dout_keeper_ps=t_base,
                eval_delay_penalty_ps=0.0 if t_base is not None else None,
                eval_delay_penalty_pct=0.0 if t_base is not None else None,
                peak_contention_ua=0.0,
                bl_end_v=None if bl_end is None else round(bl_end, 4),
                dout_end_v=None if dout_end is None else round(dout_end, 4),
                eval_passed=passed,
                zero_eval_contention=True,
            )

        kp_deck = render_brom_keeper_eval_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
            keeper_mode=keeper_mode,
            periph_vt=eff_pvt,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
        )
        m_kp = _run_ngspice_measures(
            td / f"eval_k{keeper_fins}s{keeper_stack}_{keeper_mode}.sp",
            kp_deck,
            ngspice=ngspice,
        )
        t_kp = None if m_kp.get("t_dout") is None else round(m_kp["t_dout"] * 1e12, 2)
        pen_ps = (
            round(t_kp - t_base, 2)
            if t_kp is not None and t_base is not None
            else None
        )
        pen_pct = (
            round(100.0 * pen_ps / t_base, 2)
            if pen_ps is not None and t_base and t_base > 0
            else None
        )
        i_kp_ua = round(max(0.0, (m_kp.get("i_kp_peak") or 0.0) * 1e6), 4)
        bl_end = m_kp.get("bl_end")
        dout_end = m_kp.get("dout_end")
        passed = bool(
            t_kp is not None
            and bl_end is not None
            and dout_end is not None
            and bl_end <= LEVEL_TOLERANCE * corner.vdd
            and dout_end >= (1.0 - LEVEL_TOLERANCE) * corner.vdd
        )
        return BromKeeperEvalResult(
            corner=corner.name,
            keeper_fins=keeper_fins,
            keeper_stack=keeper_stack,
            keeper_mode=keeper_mode,
            t_dout_base_ps=t_base,
            t_dout_keeper_ps=t_kp,
            eval_delay_penalty_ps=pen_ps,
            eval_delay_penalty_pct=pen_pct,
            peak_contention_ua=i_kp_ua,
            bl_end_v=None if bl_end is None else round(bl_end, 4),
            dout_end_v=None if dout_end is None else round(dout_end, 4),
            eval_passed=passed,
            zero_eval_contention=(i_kp_ua < 0.25),
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="brom_keval_") as tmp:
        return _exec(Path(tmp))


def run_brom_leakage_droop_point(
    spec: BromSpec,
    corner: SignoffCorner,
    *,
    geometry_name: str,
    dvth_leak_mv: float = 0.0,
    mismatch_mode: Literal["uniform", "statistical"] = "statistical",
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    keeper_mode: KeeperMode = "feedback",
    check_eval_contention: bool = False,
    eval_corner: SignoffCorner = SIGNOFF_CORNERS["SS_0.63V_125C"],
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    window_ns: float = 20.0,
    ngspice: str = "ngspice",
) -> BromLeakageDroopPoint:
    """Run one B-ROM read-``0`` leakage-droop BSIM-CMG 107 SPICE simulation."""
    osdi_path = osdi or find_osdi()
    k_fins = spec.keeper_fins if keeper_fins is None else int(keeper_fins)
    k_stack = spec.keeper_stack if keeper_stack is None else int(keeper_stack)
    sig_sel = sigma_vt_mv(spec.fins)
    k_sig = dvth_leak_mv / sig_sel
    eff_pvt = _resolve_periph_vt(spec, periph_vt)

    def _exec(td: Path) -> BromLeakageDroopPoint:
        models = _write_corner_models(
            corner, _spec_vts(spec, eff_pvt), td / f"{corner.name}.pm"
        )
        deck = render_brom_leakage_droop_deck(
            spec,
            corner,
            models=models,
            osdi=osdi_path,
            dvth_leak_mv=dvth_leak_mv,
            mismatch_mode=mismatch_mode,
            keeper_fins=k_fins,
            keeper_stack=k_stack,
            keeper_mode=keeper_mode,
            periph_vt=eff_pvt,
            wire_cap_ff_per_um=wire_cap_ff_per_um,
            window_ns=window_ns,
        )
        tag = (
            f"brom_ld_{geometry_name}_{corner.name}_f{spec.fins}_"
            f"{mismatch_mode}_k{k_fins}s{k_stack}_{keeper_mode}_dv{round(dvth_leak_mv)}.sp"
        )
        m = _run_ngspice_measures(
            td / tag, deck, ngspice=ngspice, base_options=_LEAKAGE_SOLVER_OPTIONS
        )

        def droop(pre: float | None, val: float | None) -> float | None:
            if pre is None or val is None:
                return None
            return round(max(0.0, (pre - val) * 1000.0), 2)

        bl_pre = m.get("bl_pre")
        bl_1, bl_5, bl_20 = m.get("bl_1ns"), m.get("bl_5ns"), m.get("bl_20ns")
        d_1, d_5, d_20 = m.get("dout_1ns"), m.get("dout_5ns"), m.get("dout_20ns")
        bl_floor = DROOP_LIMIT_FRAC * corner.vdd
        d_ceil = LEVEL_TOLERANCE * corner.vdd

        def ok(bl_v: float | None, d_v: float | None) -> bool:
            return (
                bl_v is not None
                and d_v is not None
                and bl_v >= bl_floor
                and d_v <= d_ceil
            )

        nm_20 = (
            round((bl_20 - bl_floor) * 1000.0, 2) if bl_20 is not None else None
        )
        i_bl = m.get("i_leak_bl")
        i_kp = m.get("i_keeper_hold")
        eval_res = (
            run_brom_keeper_eval_point(
                spec,
                eval_corner,
                keeper_fins=k_fins,
                keeper_stack=k_stack,
                keeper_mode=keeper_mode,
                periph_vt=eff_pvt,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                osdi=osdi_path,
                work_dir=td / "eval",
                ngspice=ngspice,
            )
            if check_eval_contention
            else None
        )
        return BromLeakageDroopPoint(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            temperature_c=corner.temperature_c,
            fins=spec.fins,
            ways=spec.ways,
            banks=spec.banks,
            replica_blocks=spec.replica_blocks,
            off_devices_per_bl=2 * spec.replica_blocks,
            mismatch_mode=mismatch_mode,
            dvth_leak_mv=round(dvth_leak_mv, 2),
            k_sigma=round(k_sig, 2),
            keeper_fins=k_fins,
            keeper_stack=k_stack,
            keeper_mode=keeper_mode,
            bl_pre_v=None if bl_pre is None else round(bl_pre, 4),
            bl_droop_1ns_mv=droop(bl_pre, bl_1),
            bl_droop_5ns_mv=droop(bl_pre, bl_5),
            bl_droop_20ns_mv=droop(bl_pre, bl_20),
            dout_1ns_v=None if d_1 is None else round(d_1, 4),
            dout_5ns_v=None if d_5 is None else round(d_5, 4),
            dout_20ns_v=None if d_20 is None else round(d_20, 4),
            noise_margin_20ns_mv=nm_20,
            i_leak_bl_ua=None if i_bl is None else round(i_bl * 1e6, 4),
            i_keeper_hold_ua=None if i_kp is None else round(max(0.0, i_kp * 1e6), 4),
            pass_1ns=ok(bl_1, d_1),
            pass_5ns=ok(bl_5, d_5),
            pass_20ns=ok(bl_20, d_20),
            eval_contention=eval_res,
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="brom_ld_") as tmp:
        return _exec(Path(tmp))


def run_brom_leakage_droop_sweep(
    spec: BromSpec,
    corner: SignoffCorner = SIGNOFF_CORNERS["FF_0.77V_125C"],
    *,
    geometry_name: str,
    outlier_sigmas: Sequence[float] = (0.0, 2.0, 3.0),
    dvth_values_mv: Sequence[float] | None = None,
    mismatch_mode: Literal["uniform", "statistical"] = "statistical",
    keeper_fins: int | None = None,
    keeper_stack: int | None = None,
    keeper_mode: KeeperMode = "feedback",
    check_eval_contention: bool = True,
    eval_corner: SignoffCorner = SIGNOFF_CORNERS["SS_0.63V_125C"],
    periph_vt: str | None = None,
    wire_cap_ff_per_um: Mapping[str, float] | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> BromLeakageDroopSweep:
    """Sweep ``-DeltaVt`` (default ``0σ, -2σ, -3σ`` statistical outlier) + eval contention."""
    osdi_path = osdi or find_osdi()
    k_fins = spec.keeper_fins if keeper_fins is None else int(keeper_fins)
    k_stack = spec.keeper_stack if keeper_stack is None else int(keeper_stack)
    sig_sel = sigma_vt_mv(spec.fins)
    dvs = (
        tuple(float(x) for x in dvth_values_mv)
        if dvth_values_mv is not None
        else tuple(round(s * sig_sel, 2) for s in outlier_sigmas)
    )
    eff_pvt = _resolve_periph_vt(spec, periph_vt)

    def _run_all(base: Path) -> tuple[list[BromLeakageDroopPoint], BromKeeperEvalResult | None]:
        def one(idx_dv: tuple[int, float]) -> BromLeakageDroopPoint:
            idx, dv = idx_dv
            return run_brom_leakage_droop_point(
                spec,
                corner,
                geometry_name=geometry_name,
                dvth_leak_mv=dv,
                mismatch_mode=mismatch_mode,
                keeper_fins=k_fins,
                keeper_stack=k_stack,
                keeper_mode=keeper_mode,
                check_eval_contention=False,
                periph_vt=eff_pvt,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                osdi=osdi_path,
                work_dir=base / f"pt_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            pts = list(pool.map(one, enumerate(dvs)))
        ev = (
            run_brom_keeper_eval_point(
                spec,
                eval_corner,
                keeper_fins=k_fins,
                keeper_stack=k_stack,
                keeper_mode=keeper_mode,
                periph_vt=eff_pvt,
                wire_cap_ff_per_um=wire_cap_ff_per_um,
                osdi=osdi_path,
                work_dir=base / "eval",
                ngspice=ngspice,
            )
            if check_eval_contention
            else None
        )
        return pts, ev

    if work_dir is not None:
        pts, ev = _run_all(work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="brom_ld_sweep_") as tmp:
            pts, ev = _run_all(Path(tmp))

    needs_read = any(not pt.pass_1ns for pt in pts)
    needs_hold = any(not pt.pass_5ns or not pt.pass_20ns for pt in pts)
    return BromLeakageDroopSweep(
        geometry=geometry_name,
        corner=corner.name,
        vdd=corner.vdd,
        temperature_c=corner.temperature_c,
        fins=spec.fins,
        ways=spec.ways,
        banks=spec.banks,
        replica_blocks=spec.replica_blocks,
        mismatch_mode=mismatch_mode,
        keeper_fins=k_fins,
        keeper_stack=k_stack,
        keeper_mode=keeper_mode,
        points=tuple(pts),
        needs_keeper_read=needs_read,
        needs_keeper_hold=needs_hold,
        eval_contention=ev,
    )


def run_brom_leakage_droop_signoff(
    *,
    depth: int = 1024,
    bits: int = 148,
    ways_list: Sequence[int] = (1, 4, 8),
    banks_list: Sequence[int] = (1, 2),
    fins: int = 2,
    corner: SignoffCorner = SIGNOFF_CORNERS["FF_0.77V_125C"],
    eval_corner: SignoffCorner = SIGNOFF_CORNERS["SS_0.63V_125C"],
    keeper_configs: Sequence[tuple[int, int, KeeperMode]] = (
        (0, 2, "feedback"),
        (1, 1, "feedback"),
        (1, 2, "feedback"),
        (1, 3, "feedback"),
        (1, 2, "gated"),
    ),
    outlier_sigmas: Sequence[float] = (0.0, 2.0, 3.0),
    mismatch_mode: Literal["uniform", "statistical"] = "statistical",
    vt: str = "rvt",
    periph_vt: str | None = None,
    osdi: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> list[BromLeakageDroopSweep]:
    """Run Bench 2 ``FF 125 °C`` leakage droop & keeper sizing matrix across ways & banks."""
    osdi_path = osdi or find_osdi()
    results: list[BromLeakageDroopSweep] = []
    for ways in ways_list:
        for banks in banks_list:
            spec = build_brom_hero_spec(
                depth, bits, ways, banks, fins=fins, vt=vt
            )
            gname = f"{depth}x{bits}_m{ways}_b{banks}"
            for k_fins, k_stack, k_mode in keeper_configs:
                results.append(
                    run_brom_leakage_droop_sweep(
                        spec,
                        corner,
                        geometry_name=gname,
                        outlier_sigmas=outlier_sigmas,
                        mismatch_mode=mismatch_mode,
                        keeper_fins=k_fins,
                        keeper_stack=k_stack,
                        keeper_mode=k_mode,
                        check_eval_contention=True,
                        eval_corner=eval_corner,
                        periph_vt=periph_vt,
                        osdi=osdi_path,
                        jobs=jobs,
                        ngspice=ngspice,
                    )
                )
    return results


# ══════════════════════════════════════════════════════════════════════════════
# BENCH 3: 2D Distributed M1-M5 PDN Simultaneous-Switching IR-Drop Mesh
# ══════════════════════════════════════════════════════════════════════════════
BromPdnTier = Literal["edge_pin", "m5_mesh"]


@dataclass(frozen=True)
class BromPowerGridMesh:
    """Physical 2D distributed M1-M5 ``VSS``/``VDD`` RC mesh for a dense B-ROM macro."""

    geometry: str
    depth: int
    bits: int
    ways: int
    banks: int
    fins: int
    pdn_tier: BromPdnTier
    m5_strap_pitch_um: float
    m5_strap_width_nm: float
    selective_precharge: bool
    simultaneous_logical_bits: int
    simultaneous_physical_bits: int
    unselected_density: float
    active_block: int
    active_y_um: float
    macro_width_um: float
    macro_height_um: float
    bank_width_um: float
    bank_height_um: float
    half_array_width_um: float
    array_height_um: float
    tap_ys_um: tuple[float, ...]
    x_centers_um: tuple[float, ...]
    m5_strap_xs_um: tuple[float, ...]
    resistors: tuple[tuple[str, str, str, float], ...]
    capacitors: tuple[tuple[str, str, str, float], ...]
    #: ``(side, slice_idx, vss_act_node, vss_tap_node, vdd_bank_node, vss_bank_node, phys_bls, logical_bits, x_um)``
    injection_clusters: tuple[tuple[str, int, str, str, str, str, int, int, float], ...]
    worst_probe_vss_node: str
    worst_probe_tap_node: str
    worst_probe_x_um: float
    r_vss_edge_max_ohm: float
    r_vdd_edge_max_ohm: float
    r_vss_pin_equiv_ohm: float
    r_vdd_pin_equiv_ohm: float
    r_active_m1_single_col_ohm: float


def _apportion_integer_weights(total: int, weights: Sequence[float]) -> list[int]:
    """Apportion ``total`` integer items proportionally across ``weights``."""
    if total <= 0:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0:
        raise ValueError("weights must sum to a positive number")
    raw = [total * w / w_sum for w in weights]
    floors = [math.floor(x) for x in raw]
    rem = total - sum(floors)
    order = sorted(
        range(len(weights)),
        key=lambda i: (raw[i] - floors[i], weights[i]),
        reverse=True,
    )
    for i in order[:rem]:
        floors[i] += 1
    assert sum(floors) == total
    return floors


def _solve_dc_effective_r(
    resistors: Sequence[tuple[str, str, str, float]],
    ground_node: str,
    probe_nodes: Sequence[str],
) -> dict[str, float]:
    """Solve exact 2-terminal DC resistance from ``ground_node`` to each ``probe_nodes``."""
    adj: dict[str, dict[str, float]] = {}
    for _, a, b, ohm in resistors:
        if a == b:
            continue
        g = 1.0 / max(ohm, 1e-6)
        adj.setdefault(a, {})[b] = adj.get(a, {}).get(b, 0.0) + g
        adj.setdefault(b, {})[a] = adj.get(b, {}).get(a, 0.0) + g
    if ground_node not in adj:
        return {}
    # Reachable component from ground_node
    visited = {ground_node}
    stack = [ground_node]
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                stack.append(v)
    valid_probes = [n for n in probe_nodes if n in visited and n != ground_node]
    if not valid_probes:
        return {}
    free = sorted(visited - {ground_node})
    idx = {n: i for i, n in enumerate(free)}
    m = len(free)
    gmat = np.zeros((m, m), dtype=np.float64)
    for u in free:
        iu = idx[u]
        for v, gv in adj[u].items():
            gmat[iu, iu] += gv
            iv = idx.get(v)
            if iv is not None:
                gmat[iu, iv] -= gv
    rhs = np.zeros((m, len(valid_probes)), dtype=np.float64)
    for col, pn in enumerate(valid_probes):
        rhs[idx[pn], col] = 1.0
    sol = np.linalg.solve(gmat, rhs)
    return {pn: float(sol[idx[pn], col]) for col, pn in enumerate(valid_probes)}


def _resolve_selective_and_density(
    spec: BromSpec,
    selective_precharge: bool | None,
    unselected_density: float | None,
) -> tuple[bool, float]:
    spec_sel = bool(getattr(spec, "selective_precharge", False))
    resolved_sel = spec_sel if selective_precharge is None else bool(selective_precharge)
    if unselected_density is None:
        return resolved_sel, (0.0 if resolved_sel else 1.0)
    if not 0.0 <= unselected_density <= 1.0:
        raise ValueError(
            f"unselected_density must be in [0.0, 1.0], got {unselected_density}"
        )
    return resolved_sel, float(unselected_density)


def _resolve_pdn_tier_and_pitch(
    spec: BromSpec,
    pdn_tier: BromPdnTier | None,
    m5_strap_pitch_um: float | None,
) -> tuple[BromPdnTier, float]:
    spec_mesh = bool(getattr(spec, "m5_mesh", False))
    spec_pitch = float(getattr(spec, "m5_mesh_pitch_um", 10.0))
    resolved_tier: BromPdnTier = (
        ("m5_mesh" if spec_mesh else "edge_pin") if pdn_tier is None else pdn_tier
    )
    resolved_pitch = (
        (spec_pitch if spec_mesh else 10.0)
        if m5_strap_pitch_um is None
        else float(m5_strap_pitch_um)
    )
    if not math.isfinite(resolved_pitch) or resolved_pitch <= 0.0:
        raise ValueError(
            f"m5_strap_pitch_um must be a finite positive float, got {resolved_pitch}"
        )
    return resolved_tier, resolved_pitch


def build_brom_power_grid_mesh(
    spec: BromSpec,
    *,
    geometry_name: str,
    pdn_tier: BromPdnTier | None = None,
    selective_precharge: bool | None = None,
    simultaneous_bits: int | None = None,
    unselected_density: float | None = None,
    active_block: int | Literal["bottom", "mid", "top"] = "top",
    m5_strap_pitch_um: float | None = None,
    m5_strap_width_nm: float = 192.0,
    tap_every_blocks: int | None = None,
    periph_vt: str | None = None,
) -> BromPowerGridMesh:
    """Build the physical 2D distributed M1-M5 ``VSS``/``VDD`` RC mesh for a B-ROM macro.

    Models exact :mod:`dense_macro` + :mod:`dense_bank` + :mod:`selector` power
    delivery:
    - Vertical 18 nm M1 source columns at 108 nm pitch across both left and right
      array halves, tapped horizontally by 18 nm M2 substrate tap bars at
      :func:`~chipforge_asap7.brom.selector.mid_tap_ys` (every 64 blocks) plus
      the top tap bar.
    - Under ``pdn_tier="edge_pin"``: 1 bottom-right M5 ``VDD`` pin and 1 bottom-right
      M5 ``VSS`` pin feeding a horizontal M4 bank header, single-end-tapped bank
      M1 rows, and outer-edge 18 nm M3 ``VDD``/``VSS`` risers (matching
      :mod:`brom.extraction`'s extracted ``2.0–4.1 kΩ`` supply resistance!).
    - Under ``pdn_tier="m5_mesh"``: periodic full-height wide M5 ``VDD`` and
      ``VSS`` straps every ``m5_strap_pitch_um`` (e.g., ``20 µm`` or ``10 µm``)
      across both array halves, CGEN lanes, and bank periphery, landing via
      ``V4+V3+V2`` via stacks onto horizontal M2 array tap bars and bank/CGEN
      supply rails.
    """
    resolved_tier, resolved_pitch = _resolve_pdn_tier_and_pitch(
        spec, pdn_tier, m5_strap_pitch_um
    )
    resolved_sel, resolved_density = _resolve_selective_and_density(
        spec, selective_precharge, unselected_density
    )
    if resolved_tier not in ("edge_pin", "m5_mesh"):
        raise ValueError(f"unknown pdn_tier: {resolved_tier!r}")

    p = _brom_electrical_params(spec, periph_vt=periph_vt)
    plan = p["plan"]
    bl_blocks = p["replica_blocks"]
    array_h_um = p["bl_um"]
    half_arr_w_um = p["half_um"]
    macro_w_um = p["macro_w_um"]
    bank_w_um = p["bank_w_um"]
    bank_h_um = p["bank_h_um"]
    total_h_um = p["total_h_um"]

    # Horizontal M2 VSS tap bar Y levels (exact selector.py mid_tap_ys + top bar,
    # or optional finer tap_every_blocks for architectural exploration).
    if tap_every_blocks is None:
        tap_ys_um = list(p["tap_ys_um"])
    else:
        if tap_every_blocks < 1:
            raise ValueError(f"tap_every_blocks must be >= 1, got {tap_every_blocks}")
        ys = [
            round((b * plan.height + 81) / 1000.0, 4)
            for b in range(0, bl_blocks, tap_every_blocks)
        ]
        top_y = round((array_height(plan, bl_blocks) + 81) / 1000.0, 4)
        if not ys or abs(ys[-1] - top_y) > 0.1:
            ys.append(top_y)
        tap_ys_um = ys

    # Resolve active block index and its vertical position y_act_um.
    if active_block == "bottom":
        act_blk = 0
    elif active_block == "mid":
        act_blk = bl_blocks // 2
    elif active_block == "top":
        # Adjacent to the primary tap bar (highest current injected into M2/M3/M4/M5 PDN!)
        act_blk = bl_blocks - 1
    elif isinstance(active_block, int):
        if not 0 <= active_block < bl_blocks:
            raise ValueError(
                f"active_block {active_block} outside 0..{bl_blocks - 1}"
            )
        act_blk = active_block
    else:
        raise ValueError(f"invalid active_block: {active_block!r}")
    active_y_um = block_y(plan, act_blk, bl_blocks) / 1000.0 + plan.drain_y / 1000.0

    # Build X-coordinates across each half-array (0 = inner CGEN edge, half_arr_w_um = outer edge).
    # For m5_mesh, place explicit nodes at every M5 strap X AND every mid-pitch X!
    if resolved_tier == "m5_mesh":
        n_straps_x = max(2, math.ceil(half_arr_w_um / resolved_pitch) + 1)
        strap_xs = [i * half_arr_w_um / (n_straps_x - 1) for i in range(n_straps_x)]
        x_nodes: list[float] = []
        for i, sx in enumerate(strap_xs):
            x_nodes.append(sx)
            if i + 1 < len(strap_xs):
                x_nodes.append(0.5 * (sx + strap_xs[i + 1]))
        strap_indices = [2 * i for i in range(len(strap_xs))]
    else:
        strap_xs = []
        strap_indices = []
        n_pts = max(4, min(10, max(p["half_columns"], 4)))
        x_nodes = [i * half_arr_w_um / (n_pts - 1) for i in range(n_pts)]

    nx = len(x_nodes)
    # Width owned by each X-node (Voronoi partition of [0, half_arr_w_um])
    x_spans: list[float] = []
    for j in range(nx):
        lo_x = 0.0 if j == 0 else 0.5 * (x_nodes[j - 1] + x_nodes[j])
        hi_x = half_arr_w_um if j == nx - 1 else 0.5 * (x_nodes[j] + x_nodes[j + 1])
        x_spans.append(max(hi_x - lo_x, 1e-4))

    logical_total = (
        spec.bits if simultaneous_bits is None else max(1, min(int(simultaneous_bits), spec.bits))
    )
    phys_total = max(
        logical_total,
        round(logical_total * (1.0 + resolved_density * (spec.ways - 1))),
    )
    # Note: on banks == 2, only the selected half-bank evaluates (EVAL_BOT or EVAL_TOP),
    # so all active BL discharge happens inside the 1 active half-bank (both L & R halves).
    sides_info: list[tuple[str, int, int, int]] = []
    if p["left_columns"] > 0:
        l_log = logical_total // 2
        r_log = logical_total - l_log
        l_phys = phys_total // 2
        r_phys = phys_total - l_phys
        sides_info.append(("L", p["left_columns"], l_phys, l_log))
        sides_info.append(("R", p["right_columns"], r_phys, r_log))
    else:
        sides_info.append(("R", p["right_columns"], phys_total, logical_total))

    resistors: list[tuple[str, str, str, float]] = []
    capacitors: list[tuple[str, str, str, float]] = []

    def add_r(name: str, a: str, b: str, ohm: float) -> None:
        resistors.append((name, a, b, max(ohm, 1e-3)))

    def add_c(name: str, a: str, b: str, ff: float) -> None:
        if ff > 0:
            capacitors.append((name, a, b, ff))

    # ── 1. Vertical M1 & horizontal M2 array VSS mesh (both L and R halves) ───
    # Find enclosing tap bar(s) around active_y_um
    below_taps = [k for k, ty in enumerate(tap_ys_um) if ty <= active_y_um]
    above_taps = [k for k, ty in enumerate(tap_ys_um) if ty > active_y_um]
    tap_below = below_taps[-1] if below_taps else None
    tap_above = above_taps[0] if above_taps else (len(tap_ys_um) - 1)

    # Exact single-column M1 resistance from active block to nearest tap bar(s)
    r_m1_paths: list[float] = []
    if tap_above is not None:
        dy_up = max(abs(tap_ys_um[tap_above] - active_y_um), 0.1)
        r_m1_paths.append(dy_up * M1_OHM_PER_UM + V1_OHM + V0_OHM)
    if tap_below is not None and tap_below != tap_above:
        dy_dn = max(abs(active_y_um - tap_ys_um[tap_below]), 0.1)
        r_m1_paths.append(dy_dn * M1_OHM_PER_UM + V1_OHM + V0_OHM)
    r_active_m1_single = 1.0 / sum(1.0 / r for r in r_m1_paths)

    # Outer M2 tap-bar extension from array end to outer M3 riser (dense_macro.py:1031)
    outer_m2_ext_um = 0.756 + 0.288  # 756 nm lane tail + 288 nm VSS riser offset
    outer_vdd_jog_um = half_arr_w_um + 0.756 + 0.096

    # ── 2. External PDN ties, M4 header, outer M3 risers, bank & CGEN rails ───
    pin_len_um = bank_h_um + (array_h_um if spec.banks == 2 else 0.0)
    r_m5_pin = pin_len_um * M5_OHM_PER_UM + V4_OHM
    r_m5_wide_per_um = _STACK["M5"].sheet_resistance_ohm * 1000.0 / m5_strap_width_nm
    r_via_stack = V2_OHM + V3_OHM + V4_OHM  # 56.07 Ohm per M2<->M5 crossing
    n_bank_rows = max(4, round(bank_h_um / 0.432))

    # Bank periphery horizontal rails: partitioned into L and R halves matching x_nodes
    # Under edge_pin: single right-edge pin feeds M4 header + single-end bank M1 rails
    # Under m5_mesh: periodic wide M5 VDD & VSS straps tap every M2 tap bar, CGEN, & bank!
    if resolved_tier == "edge_pin":
        # Single bottom-right M5 VSS and VDD pins (exact dense_bank.py:143, 650-652)
        add_r("RM5_VSS_PIN", "vss_pin_hdr", "vss_ext_ret", r_m5_pin)
        add_r("RM5_VDD_PIN", "vdd_pin_hdr", "VDD_EXT", r_m5_pin)
        r_vss_pin_eq = r_m5_pin
        r_vdd_pin_eq = r_m5_pin

        # Horizontal M4 bank header from right-edge pin to right outer riser, center, & left outer riser
        add_r(
            "RM4_VSS_HDR_R",
            "vss_pin_hdr",
            "vss_hdr_R",
            1.2 * M4_OHM_PER_UM + V3_OHM,
        )
        add_r(
            "RM4_VSS_HDR_MID",
            "vss_hdr_R",
            "vss_hdr_mid",
            max(0.5 * macro_w_um - 1.2, 1.0) * M4_OHM_PER_UM,
        )
        add_r(
            "RM4_VSS_HDR_L",
            "vss_hdr_mid",
            "vss_hdr_L",
            max(0.5 * macro_w_um, 1.0) * M4_OHM_PER_UM + V3_OHM,
        )
        add_r(
            "RM4_VDD_HDR_R",
            "vdd_pin_hdr",
            "vdd_hdr_R",
            1.2 * M4_OHM_PER_UM + V3_OHM,
        )
        add_r(
            "RM4_VDD_HDR_MID",
            "vdd_hdr_R",
            "vdd_hdr_mid",
            max(0.5 * macro_w_um - 1.2, 1.0) * M4_OHM_PER_UM,
        )
        add_r(
            "RM4_VDD_HDR_L",
            "vdd_hdr_mid",
            "vdd_hdr_L",
            max(0.5 * macro_w_um, 1.0) * M4_OHM_PER_UM + V3_OHM,
        )
        # Spine VDD/VSS from bank header midpoint
        add_r("RSPINE_VSS", "vss_spine", "vss_hdr_mid", (active_y_um + 0.5) * M3_OHM_PER_UM + V2_OHM)
        add_r("RSPINE_VDD", "vdd_spine", "vdd_hdr_mid", (active_y_um + 0.5) * M3_OHM_PER_UM + V2_OHM)

        # Single-end-tapped bank periphery M1 rails (n_bank_rows in parallel, right-end tapped)
        add_r(
            "RBANK_VSS_TAP",
            "vss_bank_R_end",
            "vss_pin_hdr",
            (bank_h_um * 0.5) * M3_OHM_PER_UM / max(n_bank_rows * 0.5, 1.0)
            + (V1_OHM + V2_OHM + V3_OHM) / n_bank_rows,
        )
        add_r(
            "RBANK_VDD_TAP",
            "vdd_bank_R_end",
            "vdd_pin_hdr",
            (bank_h_um * 0.5) * M3_OHM_PER_UM / max(n_bank_rows * 0.5, 1.0)
            + (V1_OHM + V2_OHM + V3_OHM) / n_bank_rows,
        )
    else:
        # m5_mesh: external M6/M7 PDN ring ties every vertical M5 strap at top & bottom
        n_total_straps = len(strap_indices) * len(sides_info) + 2  # array straps + center/outer
        r_vss_pin_eq = 0.5 / max(n_total_straps, 1)
        r_vdd_pin_eq = 0.5 / max(n_total_straps, 1)
        add_r("RPDN_VSS_HDR_L", "vss_hdr_L", "vss_ext_ret", 0.5)
        add_r("RPDN_VSS_HDR_R", "vss_hdr_R", "vss_ext_ret", 0.5)
        add_r("RPDN_VSS_HDR_M", "vss_hdr_mid", "vss_ext_ret", 0.5)
        add_r("RPDN_VDD_HDR_L", "vdd_hdr_L", "VDD_EXT", 0.5)
        add_r("RPDN_VDD_HDR_R", "vdd_hdr_R", "VDD_EXT", 0.5)
        add_r("RPDN_VDD_HDR_M", "vdd_hdr_mid", "VDD_EXT", 0.5)
        # Center-spine dedicated over-spine M5 VDD/VSS strap pair
        r_m5_sp = (array_h_um * 0.25) * r_m5_wide_per_um + r_via_stack / 2.0
        add_r("RM5_SPINE_VSS", "vss_spine", "vss_ext_ret", min(r_m5_sp, 18.0))
        add_r("RM5_SPINE_VDD", "vdd_spine", "VDD_EXT", min(r_m5_sp, 18.0))

    injection_clusters: list[tuple[str, int, str, str, str, str, int, int, float]] = []
    probe_vss_candidates: list[str] = []
    probe_vdd_candidates: list[str] = ["vdd_spine"]

    for side, side_cols, side_phys_bls, side_log_bits in sides_info:
        cols_per_slice = _apportion_integer_weights(side_cols, x_spans)
        phys_per_slice = _apportion_integer_weights(side_phys_bls, x_spans)
        log_per_slice = _apportion_integer_weights(side_log_bits, x_spans)

        # Horizontal M2 substrate tap bars across x_nodes (0=inner .. nx-1=outer)
        for k, ty in enumerate(tap_ys_um):
            for j in range(nx - 1):
                dx = max(x_nodes[j + 1] - x_nodes[j], 1e-3)
                add_r(
                    f"RM2_{side}_t{k}_s{j}",
                    f"vss_m2_{side}_c{j}_t{k}",
                    f"vss_m2_{side}_c{j + 1}_t{k}",
                    dx * M2_OHM_PER_UM,
                )
                add_c(
                    f"CM2_{side}_t{k}_s{j}",
                    f"vss_m2_{side}_c{j}_t{k}",
                    "0",
                    dx * M2_CGEN_FF_PER_UM,
                )
            # Connect outer end of horizontal M2 tap bar to outer-edge M3 VSS riser
            outer_tap = f"vss_m2_{side}_c{nx - 1}_t{k}"
            riser_node = f"vss_m3out_{side}_t{k}"
            add_r(
                f"RM2EXT_{side}_t{k}",
                outer_tap,
                riser_node,
                outer_m2_ext_um * M2_OHM_PER_UM + V2_OHM,
            )
            # Vertical outer-edge M3 VSS riser segments
            if k == 0:
                add_r(
                    f"RM3OUT_{side}_b",
                    f"vss_hdr_{side}",
                    riser_node,
                    (ty + 0.4) * M3_OHM_PER_UM,
                )
            else:
                dy_tap = max(ty - tap_ys_um[k - 1], 0.1)
                add_r(
                    f"RM3OUT_{side}_t{k}",
                    f"vss_m3out_{side}_t{k - 1}",
                    riser_node,
                    dy_tap * M3_OHM_PER_UM,
                )

        # Vertical M1 columns in each slice j: active columns connect y_act_um -> tap bar(s),
        # passive columns connect consecutive tap bars in parallel.
        for j in range(nx):
            nc = max(cols_per_slice[j], 1)
            na = phys_per_slice[j]
            act_node = f"vss_m1_{side}_c{j}_act"
            # Passive inter-tap vertical M1 conductance
            for k in range(len(tap_ys_um) - 1):
                dy_t = max(tap_ys_um[k + 1] - tap_ys_um[k], 0.1)
                add_r(
                    f"RM1P_{side}_c{j}_t{k}",
                    f"vss_m2_{side}_c{j}_t{k}",
                    f"vss_m2_{side}_c{j}_t{k + 1}",
                    (dy_t * M1_OHM_PER_UM + 2.0 * V1_OHM) / nc,
                )
            # Active block vertical M1 legs (strictly na active columns, never idle columns!)
            n_m1_eff = max(na, 1)
            if tap_above is not None:
                dy_u = max(abs(tap_ys_um[tap_above] - active_y_um), 0.1)
                add_r(
                    f"RM1A_{side}_c{j}_u",
                    act_node,
                    f"vss_m2_{side}_c{j}_t{tap_above}",
                    (dy_u * M1_OHM_PER_UM + V1_OHM + V0_OHM) / n_m1_eff,
                )
            if tap_below is not None and tap_below != tap_above:
                dy_d = max(abs(active_y_um - tap_ys_um[tap_below]), 0.1)
                add_r(
                    f"RM1A_{side}_c{j}_d",
                    act_node,
                    f"vss_m2_{side}_c{j}_t{tap_below}",
                    (dy_d * M1_OHM_PER_UM + V1_OHM + V0_OHM) / n_m1_eff,
                )
            add_c(
                f"CM1_{side}_c{j}",
                act_node,
                "0",
                array_h_um * M1_FF_PER_UM * n_m1_eff * 0.5,
            )

            # Bank periphery VDD & VSS nodes aligned with slice j
            vdd_b = f"vdd_bank_{side}_c{j}"
            vss_b = f"vss_bank_{side}_c{j}"
            if j > 0:
                dx = max(x_nodes[j] - x_nodes[j - 1], 1e-3)
                add_r(
                    f"RBM1_VDD_{side}_{j}",
                    f"vdd_bank_{side}_c{j - 1}",
                    vdd_b,
                    dx * M1_OHM_PER_UM / n_bank_rows,
                )
                add_r(
                    f"RBM1_VSS_{side}_{j}",
                    f"vss_bank_{side}_c{j - 1}",
                    vss_b,
                    dx * M1_OHM_PER_UM / n_bank_rows,
                )

            if na > 0 or log_per_slice[j] > 0:
                injection_clusters.append(
                    (
                        side,
                        j,
                        act_node,
                        f"vss_m2_{side}_c{j}_t{tap_above}",
                        vdd_b,
                        vss_b,
                        na,
                        log_per_slice[j],
                        round(x_nodes[j], 3),
                    )
                )
                probe_vss_candidates.append(act_node)
                probe_vdd_candidates.append(vdd_b)

        # Periodic over-array M5 VDD & VSS straps when pdn_tier == "m5_mesh"
        if resolved_tier == "m5_mesh":
            for j in strap_indices:
                # Full-height wide M5 VSS strap tapping every horizontal M2 tap bar + bank
                for k, ty in enumerate(tap_ys_um):
                    m5_n = f"vss_m5_{side}_c{j}_t{k}"
                    add_r(
                        f"RVST_VSS_{side}_c{j}_t{k}",
                        f"vss_m2_{side}_c{j}_t{k}",
                        m5_n,
                        r_via_stack,
                    )
                    if k == 0:
                        add_r(
                            f"RM5_VSS_{side}_c{j}_b",
                            f"vss_m5b_{side}_c{j}",
                            m5_n,
                            max(ty, 0.5) * r_m5_wide_per_um,
                        )
                    else:
                        dy_t = max(ty - tap_ys_um[k - 1], 0.5)
                        add_r(
                            f"RM5_VSS_{side}_c{j}_t{k}",
                            f"vss_m5_{side}_c{j}_t{k - 1}",
                            m5_n,
                            dy_t * r_m5_wide_per_um,
                        )
                top_m5 = f"vss_m5_{side}_c{j}_t{len(tap_ys_um) - 1}"
                bot_m5 = f"vss_m5b_{side}_c{j}"
                add_r(f"RPDN_M5VT_{side}_c{j}", top_m5, "vss_ext_ret", 0.5)
                add_r(f"RPDN_M5VB_{side}_c{j}", bot_m5, "vss_ext_ret", 0.5)
                # Tap bank periphery VSS rows along each M5 strap
                add_r(
                    f"RBM5_VSS_{side}_c{j}",
                    f"vss_bank_{side}_c{j}",
                    bot_m5,
                    (bank_h_um * 0.25) * r_m5_wide_per_um
                    + r_via_stack / max(n_bank_rows * 0.5, 1.0),
                )
                # Paired wide M5 VDD strap tapping bank periphery VDD rows every strap pitch
                add_r(
                    f"RBM5_VDD_{side}_c{j}",
                    f"vdd_bank_{side}_c{j}",
                    "VDD_EXT",
                    0.5
                    + (bank_h_um * 0.25) * r_m5_wide_per_um
                    + r_via_stack / max(n_bank_rows * 0.5, 1.0),
                )

        # CGEN lane VDD & VSS nodes for active block on side L / R
        vdd_cgen = f"vdd_cgen_{side}"
        vss_cgen = f"vss_cgen_{side}"
        probe_vdd_candidates.append(vdd_cgen)
        if resolved_tier == "edge_pin":
            # Exact dense_macro.py:983-993: CGEN M1 (2.8 um) -> V1/V2/V3 -> M4 jog across array
            # -> outer M3 VDD/VSS riser -> bank M4 header!
            r_cgen_m1 = p["cgen_lane_um"] * 0.5 * M1_OHM_PER_UM + V0_OHM + V1_OHM + V2_OHM + V3_OHM
            r_cgen_jog = outer_vdd_jog_um * M4_OHM_PER_UM + V3_OHM
            r_cgen_m3 = (active_y_um + 0.4) * M3_OHM_PER_UM
            add_r(f"RCGEN_VDD_{side}", vdd_cgen, f"vdd_hdr_{side}", r_cgen_m1 + r_cgen_jog + r_cgen_m3)
            add_r(f"RCGEN_VSS_{side}", vss_cgen, f"vss_hdr_{side}", r_cgen_m1 + r_cgen_jog + r_cgen_m3)
        else:
            # m5_mesh drops a vertical M5 VDD/VSS strap pair directly over each CGEN lane
            # tied at both top & bottom to the external M6/M7 PDN ring.
            r_up_cg = max(array_h_um - active_y_um, 0.2) * r_m5_wide_per_um + 0.5
            r_dn_cg = max(active_y_um, 0.2) * r_m5_wide_per_um + 0.5
            r_m5_vert = (r_up_cg * r_dn_cg) / (r_up_cg + r_dn_cg)
            r_m5_cg = (
                r_m5_vert
                + r_via_stack / 2.0
                + (p["cgen_lane_um"] * 0.125) * M1_OHM_PER_UM
            )
            add_r(f"RM5_CGEN_VDD_{side}", vdd_cgen, "VDD_EXT", r_m5_cg)
            add_r(f"RM5_CGEN_VSS_{side}", vss_cgen, "vss_ext_ret", r_m5_cg)

    # Connect L and R bank M1 rails across center spine; tie right end under edge_pin
    if p["left_columns"] > 0:
        center_gap_um = max(macro_w_um - 2.0 * half_arr_w_um, 2.0) * 0.5
        add_r(
            "RBM1_VDD_CENTER",
            "vdd_bank_L_c0",
            "vdd_bank_R_c0",
            center_gap_um * M1_OHM_PER_UM / n_bank_rows,
        )
        add_r(
            "RBM1_VSS_CENTER",
            "vss_bank_L_c0",
            "vss_bank_R_c0",
            center_gap_um * M1_OHM_PER_UM / n_bank_rows,
        )
    if resolved_tier == "edge_pin":
        add_r(
            "RBM1_VDD_REND",
            f"vdd_bank_R_c{nx - 1}",
            "vdd_bank_R_end",
            0.5 * M1_OHM_PER_UM / n_bank_rows,
        )
        add_r(
            "RBM1_VSS_REND",
            f"vss_bank_R_c{nx - 1}",
            "vss_bank_R_end",
            0.5 * M1_OHM_PER_UM / n_bank_rows,
        )

    # Intrinsic VDD-to-VSS decoupling capacitance from idle CGEN, spine, and bank fins
    cgen_idle_fins = max(spec.blocks - 1, 1) * (15 * 4) * spec.fins * (2 if p["left_columns"] else 1)
    bank_idle_fins = (spec.columns * 4 + spec.bits * (16 if spec.registered_output else 8)) * spec.fins
    c_cgen_decap = 0.5 * cgen_idle_fins * GATE_FF_PER_FIN_ESTIMATE
    c_bank_decap = 0.5 * bank_idle_fins * GATE_FF_PER_FIN_ESTIMATE
    for side, *_ in sides_info:
        add_c(f"CDECAP_CGEN_{side}", f"vdd_cgen_{side}", f"vss_cgen_{side}", c_cgen_decap / len(sides_info))
        mid_j = nx // 2
        add_c(
            f"CDECAP_BANK_{side}",
            f"vdd_bank_{side}_c{mid_j}",
            f"vss_bank_{side}_c{mid_j}",
            c_bank_decap / len(sides_info),
        )

    # Exact DC pin-to-worst-node resistance audit (for calibration against brom/extraction.py!)
    # Add 1-single-column worst-case DC probe R (b=0, col=0) so calibration matches KPEX single-terminal R!
    if resolved_tier == "edge_pin":
        dc_vss = _solve_dc_effective_r(
            resistors, "vss_ext_ret", [f"vss_m2_{sides_info[0][0]}_c0_t{len(tap_ys_um) - 1}"]
        )
        tap_r_worst = max(dc_vss.values(), default=0.0)
        # Worst array device terminal (block 0, single M1 column up to first tap bar)
        dy_worst_m1 = tap_ys_um[0]
        r_vss_edge_max = tap_r_worst + dy_worst_m1 * M1_OHM_PER_UM + V1_OHM + V0_OHM
        dc_vdd = _solve_dc_effective_r(resistors, "VDD_EXT", probe_vdd_candidates)
        r_vdd_edge_max = max(dc_vdd.values(), default=0.0)
    else:
        dc_vss = _solve_dc_effective_r(resistors, "vss_ext_ret", probe_vss_candidates)
        dc_vdd = _solve_dc_effective_r(resistors, "VDD_EXT", probe_vdd_candidates)
        r_vss_edge_max = max(dc_vss.values(), default=0.0)
        r_vdd_edge_max = max(dc_vdd.values(), default=0.0)

    # Pick worst-case VSS spatial probe cluster:
    # Under edge_pin: left-half inner column (c0, furthest from right-edge pin & outer riser).
    # Under m5_mesh: mid-pitch midpoint slice (j = 1, halfway between strap 0 and strap 1!).
    worst_side = "L" if p["left_columns"] > 0 else "R"
    worst_j = 1 if (resolved_tier == "m5_mesh" and nx >= 3) else 0
    worst_probe_vss = f"vss_m1_{worst_side}_c{worst_j}_act"
    worst_probe_tap = f"vss_m2_{worst_side}_c{worst_j}_t{tap_above}"
    worst_probe_x = round(x_nodes[worst_j], 3)

    return BromPowerGridMesh(
        geometry=geometry_name,
        depth=spec.depth,
        bits=spec.bits,
        ways=spec.ways,
        banks=spec.banks,
        fins=spec.fins,
        pdn_tier=resolved_tier,
        m5_strap_pitch_um=resolved_pitch,
        m5_strap_width_nm=m5_strap_width_nm,
        selective_precharge=resolved_sel,
        simultaneous_logical_bits=logical_total,
        simultaneous_physical_bits=phys_total,
        unselected_density=resolved_density,
        active_block=act_blk,
        active_y_um=round(active_y_um, 3),
        macro_width_um=round(macro_w_um, 2),
        macro_height_um=round(total_h_um, 2),
        bank_width_um=round(bank_w_um, 2),
        bank_height_um=round(bank_h_um, 2),
        half_array_width_um=round(half_arr_w_um, 2),
        array_height_um=round(array_h_um, 2),
        tap_ys_um=tuple(round(y, 3) for y in tap_ys_um),
        x_centers_um=tuple(round(x, 3) for x in x_nodes),
        m5_strap_xs_um=tuple(round(x, 3) for x in strap_xs),
        resistors=tuple(resistors),
        capacitors=tuple(capacitors),
        injection_clusters=tuple(injection_clusters),
        worst_probe_vss_node=worst_probe_vss,
        worst_probe_tap_node=worst_probe_tap,
        worst_probe_x_um=worst_probe_x,
        r_vss_edge_max_ohm=round(r_vss_edge_max, 2),
        r_vdd_edge_max_ohm=round(r_vdd_edge_max, 2),
        r_vss_pin_equiv_ohm=round(r_vss_pin_eq, 2),
        r_vdd_pin_equiv_ohm=round(r_vdd_pin_eq, 2),
        r_active_m1_single_col_ohm=round(r_active_m1_single, 2),
    )


@dataclass(frozen=True)
class BromIrDropResult:
    """Simultaneous-switching PDN IR-drop & delay-degradation result for a B-ROM macro."""

    geometry: str
    corner: str
    vdd: float
    fins: int
    ways: int
    banks: int
    pdn_tier: BromPdnTier
    m5_strap_pitch_um: float
    selective_precharge: bool
    simultaneous_bits: int
    simultaneous_physical_bits: int
    unselected_density: float
    active_block: int
    macro_size_um: str
    worst_vss_location: str
    peak_vss_bounce_mv: float
    peak_vss_bounce_pct: float
    peak_vss_m1_local_mv: float
    peak_vss_m2_tap_mv: float
    peak_vss_bank_mv: float
    peak_vdd_droop_cgen_mv: float
    peak_vdd_droop_bank_mv: float
    peak_vdd_droop_mv: float
    peak_vdd_droop_pct: float
    peak_total_vss_current_ma: float
    peak_total_vdd_current_ma: float
    r_vss_edge_max_ohm: float
    r_vdd_edge_max_ohm: float
    t_sense_ideal_ps: float | None
    t_sense_ir_ps: float | None
    delay_degradation_ps: float | None
    delay_degradation_pct: float | None
    passed_5pct_ir: bool


def render_brom_ir_drop_deck(
    spec: BromSpec,
    mesh: BromPowerGridMesh,
    corner: SignoffCorner,
    *,
    models: Path,
    osdi: Path,
    ideal_supply: bool = False,
    include_cgen_switching: bool = True,
    include_register_switching: bool = True,
    periph_vt: str | None = None,
    window_ns: float = 2.0,
    slew_ps: float = 40.0,
    step_ps: float = 5.0,
) -> str:
    """Render coupled BSIM-CMG 107 + 2D M1-M5 PDN dynamic IR-drop SPICE deck."""
    p = _brom_electrical_params(spec, periph_vt=periph_vt)
    vdd = corner.vdd
    half = vdd / 2.0
    fins = p["fins"]
    arr_nmos = f"nmos_{p['vt']}"
    nmos, pmos = f"nmos_{p['periph_vt']}", f"pmos_{p['periph_vt']}"
    t_pre_ns = 0.4
    t_eval_ns = 0.5
    t_reg_ns = 0.62  # Output-register clock edge overlaps BL discharge/readout peak
    end_ns = t_eval_ns + window_ns
    sl_ns = slew_ps / 1000.0

    lines = [
        (
            f"* B-ROM dynamic IR drop: {mesh.geometry} f={mesh.fins} tier={mesh.pdn_tier} "
            f"pitch={mesh.m5_strap_pitch_um:g}um sel_pre={mesh.selective_precharge} "
            f"ideal={ideal_supply} {corner.name}"
        ),
        f'.include "{models.resolve()}"',
        f".temp {corner.temperature_c:g}",
        f"Vsupply VDD_EXT 0 {vdd:g}",
        "Vmeas_vss vss_ext_ret 0 0",
        f"Vprechn PRECHN 0 PWL(0 0 {t_pre_ns:g}n 0 {t_pre_ns + sl_ns:g}n {vdd:g})",
        f"Vevh EVH 0 PWL(0 0 {t_eval_ns:g}n 0 {t_eval_ns + sl_ns:g}n {vdd:g})",
        f"Vblkl BLKL 0 {vdd:g}",
    ]
    if include_register_switching and spec.registered_output:
        lines.append(
            f"Vregclk REG_CLK 0 PWL(0 0 {t_reg_ns:g}n 0 {t_reg_ns + sl_ns:g}n {vdd:g})"
        )

    if ideal_supply:
        vdd_sp = "VDD_EXT"
        vss_sp = "0"
    else:
        for name, a, b, ohm in mesh.resistors:
            lines.append(f"{name} {a} {b} {ohm:.4f}")
        for name, a, b, ff in mesh.capacitors:
            lines.append(f"{name} {a} {b} {ff:.4f}f")
        vdd_sp = "vdd_spine"
        vss_sp = "vss_spine"

    # 1. Center-spine block decoder NAND2 driving SELB
    sf = p["spine_fingers"]
    lines += [
        f"NSP_PA SELB EVH {vdd_sp} {vdd_sp} {pmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_PB SELB BLKL {vdd_sp} {vdd_sp} {pmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_NA SELB EVH sp_mid {vss_sp} {nmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"NSP_NB sp_mid BLKL {vss_sp} {vss_sp} {nmos} L={GATE_WIDTH}n NFIN={fins} NF={sf}",
        f"CSELB SELB {vss_sp} {p['selb_ff']:.4f}f",
    ]

    # 2. Active-block CGEN switching (8 active candidates per half: 7 NOR2 + 1 INV)
    # In any 4-word B-ROM block, exactly 8 of 16 candidates evaluate high (7 NOR2 + 1 INV),
    # collectively driving all `side_cols` selector gates across 8 parallel M2/M4 candidate rails.
    # Unselected-way columns under selective_precharge remain as passive selector gate load so
    # CGEN switching load and candidate slew are physically identical across precharge modes.
    sides_present = list(dict.fromkeys(c[0] for c in mesh.injection_clusters))
    active_by_side: dict[str, int] = {s: 0 for s in sides_present}
    for c_item in mesh.injection_clusters:
        active_by_side[c_item[0]] += c_item[6]

    cand_nodes: dict[str, str] = {}
    for side in sides_present:
        vdd_cg = "VDD_EXT" if ideal_supply else f"vdd_cgen_{side}"
        vss_cg = "0" if ideal_supply else f"vss_cgen_{side}"
        c_drv = f"CAND_{side}"
        c_far = f"CAND_{side}_FAR"
        cand_nodes[side] = c_far
        side_cols = p["left_columns"] if side == "L" else p["right_columns"]
        passive_cols = max(side_cols - active_by_side[side], 0)
        if include_cgen_switching:
            # 8 parallel active candidate drivers (7 dual-NOR2 + 1 INV) driving 8 parallel rails
            lines += [
                f"NCG_{side}_P1 cgpm_{side} {vss_cg} {vdd_cg} {vdd_cg} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=7",
                f"NCG_{side}_P2 {c_drv} SELB cgpm_{side} {vdd_cg} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=7",
                f"NCG_{side}_PI {c_drv} SELB {vdd_cg} {vdd_cg} {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
                f"NCG_{side}_N1 {c_drv} SELB {vss_cg} {vss_cg} {nmos} L={GATE_WIDTH}n NFIN={fins} NF=8",
                f"RCAND_{side} {c_drv} {c_far} {p['cand_m2_ohm'] / 8.0:.4f}",
                f"CCAND_{side} {c_far} {vss_cg} {p['cand_m2_ff'] * 8.0:.4f}f",
            ]
            if passive_cols > 0:
                lines.append(
                    f"NCAND_PASS_{side} {vss_cg} {c_far} {vss_cg} {vss_cg} {arr_nmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={passive_cols}"
                )
        else:
            lines += [
                f"NCG_{side}_P1 cgpm_{side} {vss_cg} VDD_EXT VDD_EXT {pmos} L={GATE_WIDTH}n NFIN={fins} NF=7",
                f"NCG_{side}_P2 {c_drv} SELB cgpm_{side} VDD_EXT {pmos} L={GATE_WIDTH}n NFIN={fins} NF=7",
                f"NCG_{side}_PI {c_drv} SELB VDD_EXT VDD_EXT {pmos} L={GATE_WIDTH}n NFIN={fins} NF=1",
                f"NCG_{side}_N1 {c_drv} SELB 0 0 {nmos} L={GATE_WIDTH}n NFIN={fins} NF=8",
                f"RCAND_{side} {c_drv} {c_far} {p['cand_m2_ohm'] / 8.0:.4f}",
                f"CCAND_{side} {c_far} 0 {p['cand_m2_ff'] * 8.0:.4f}f",
            ]
            if passive_cols > 0:
                lines.append(
                    f"NCAND_PASS_{side} 0 {c_far} 0 0 {arr_nmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={passive_cols}"
                )

    # 3. Distributed array bitline discharge + readout + output-register switching clusters
    bl_r_eff = max(
        (mesh.active_y_um / max(mesh.array_height_um, 0.432)) * p["bl_m3_ohm"], 250.0
    )
    bl_c_tot = p["bl_m3_ff"]
    off_per_bl = max(2 * p["replica_blocks"] - 1, 0)
    probe_bl_node = ""
    probe_vdd_bank_nodes: list[str] = []
    probe_vss_bank_nodes: list[str] = []

    for idx, (
        side,
        slice_j,
        vss_act_n,
        vss_tap_n,
        vdd_b_n,
        vss_b_n,
        phys_w,
        log_w,
        _x_um,
    ) in enumerate(mesh.injection_clusters):
        local_vss = "0" if ideal_supply else vss_act_n
        quiet_vss = "0" if ideal_supply else vss_tap_n
        local_vdd_b = "VDD_EXT" if ideal_supply else vdd_b_n
        local_vss_b = "0" if ideal_supply else vss_b_n
        probe_vdd_bank_nodes.append(vdd_b_n)
        probe_vss_bank_nodes.append(vss_b_n)

        if phys_w > 0:
            bl_s = f"BLC_{idx}_S"
            bl_f = f"BLC_{idx}_F"
            c_gate = cand_nodes[side]
            lines += [
                f"* Cluster {idx} ({side} slice {slice_j}): {phys_w} phys BLs, {log_w} logical bits",
                (
                    f"NMPRE_C{idx} {bl_s} PRECHN {local_vdd_b} {local_vdd_b} {pmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={phys_w}"
                ),
                f"RBL_C{idx} {bl_s} {bl_f} {bl_r_eff / phys_w:.4f}",
                f"CBL_C{idx}S {bl_s} {local_vss_b} {(bl_c_tot * 0.35) * phys_w:.4f}f",
                f"CBL_C{idx}F {bl_f} {quiet_vss} {(bl_c_tot * 0.65) * phys_w:.4f}f",
                (
                    f"NOFF_C{idx} {bl_f} {quiet_vss} {quiet_vss} {quiet_vss} {arr_nmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={off_per_bl * phys_w}"
                ),
                (
                    f"NACT_C{idx} {bl_f} {c_gate} {local_vss} {local_vss} {arr_nmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={phys_w}"
                ),
                # Every discharging bitline switches its per-column readout gate (INV / NAND2)
                (
                    f"NRO_P{idx} DOUT_{idx} {bl_s} {local_vdd_b} {local_vdd_b} {pmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={phys_w}"
                ),
                (
                    f"NRO_N{idx} DOUT_{idx} {bl_s} {local_vss_b} {local_vss_b} {nmos} "
                    f"L={GATE_WIDTH}n NFIN={fins} NF={phys_w}"
                ),
                f"CDOUT_{idx} DOUT_{idx} {local_vss_b} {1.2 * phys_w:.4f}f",
            ]
            if vss_act_n == mesh.worst_probe_vss_node or not probe_bl_node:
                probe_bl_node = bl_s

        # Rising-edge 2x-strength output-register switching for the log_w logical bits in slice
        if include_register_switching and spec.registered_output and log_w > 0:
            reg_fins = 2 * fins
            # Output-register slave driver switching Q[bit] (1.0 fF + M5 pin escape ~0.5 fF)
            # plus internal master/slave interlock buffer load (~0.8 fF/bit)
            lines += [
                (
                    f"NREG_PI{idx} reg_yb_{idx} REG_CLK {local_vdd_b} {local_vdd_b} {pmos} "
                    f"L={GATE_WIDTH}n NFIN={reg_fins} NF={log_w}"
                ),
                (
                    f"NREG_NI{idx} reg_yb_{idx} REG_CLK {local_vss_b} {local_vss_b} {nmos} "
                    f"L={GATE_WIDTH}n NFIN={reg_fins} NF={log_w}"
                ),
                f"CREG_INT{idx} reg_yb_{idx} {local_vss_b} {0.8 * log_w:.4f}f",
                (
                    f"NREG_PO{idx} reg_q_{idx} reg_yb_{idx} {local_vdd_b} {local_vdd_b} {pmos} "
                    f"L={GATE_WIDTH}n NFIN={reg_fins} NF={log_w}"
                ),
                (
                    f"NREG_NO{idx} reg_q_{idx} reg_yb_{idx} {local_vss_b} {local_vss_b} {nmos} "
                    f"L={GATE_WIDTH}n NFIN={reg_fins} NF={log_w}"
                ),
                f"CREG_Q{idx} reg_q_{idx} {local_vss_b} {1.5 * log_w:.4f}f",
            ]

    # Pick representative bank & CGEN nodes to measure worst-case VDD droop & VSS bounce
    worst_bank_vdd = probe_vdd_bank_nodes[0]
    worst_bank_vss = probe_vss_bank_nodes[0]
    mid_bank_vdd = probe_vdd_bank_nodes[len(probe_vdd_bank_nodes) // 2]
    mid_bank_vss = probe_vss_bank_nodes[len(probe_vss_bank_nodes) // 2]
    worst_cgen_vdd = f"vdd_cgen_{sides_present[0]}"

    lines += [
        SOLVER_OPTIONS.strip(),
        f".tran {step_ps:g}p {end_ns + 0.05:g}n",
        (
            f".measure tran t_sense TRIG v(EVH) VAL={half:g} RISE=1 "
            f"TARG v({probe_bl_node}) VAL={half:g} FALL=1"
        ),
        f".measure tran i_vdd_min MIN i(Vsupply) FROM={t_eval_ns:g}n TO={end_ns:g}n",
    ]
    if not ideal_supply:
        lines += [
            f".measure tran i_vss_peak MAX i(Vmeas_vss) FROM={t_eval_ns:g}n TO={end_ns:g}n",
            (
                f".measure tran vss_m1_peak MAX v({mesh.worst_probe_vss_node}) "
                f"FROM={t_eval_ns:g}n TO={end_ns:g}n"
            ),
            (
                f".measure tran vss_tap_peak MAX v({mesh.worst_probe_tap_node}) "
                f"FROM={t_eval_ns:g}n TO={end_ns:g}n"
            ),
            f".measure tran vss_bank_l_peak MAX v({worst_bank_vss}) FROM={t_eval_ns:g}n TO={end_ns:g}n",
            f".measure tran vss_bank_m_peak MAX v({mid_bank_vss}) FROM={t_eval_ns:g}n TO={end_ns:g}n",
            f".measure tran vdd_cgen_min MIN v({worst_cgen_vdd}) FROM={t_eval_ns:g}n TO={end_ns:g}n",
            f".measure tran vdd_bank_l_min MIN v({worst_bank_vdd}) FROM={t_eval_ns:g}n TO={end_ns:g}n",
            f".measure tran vdd_bank_m_min MIN v({mid_bank_vdd}) FROM={t_eval_ns:g}n TO={end_ns:g}n",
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


def run_brom_ir_drop_analysis(
    spec: BromSpec,
    corner: SignoffCorner = SIGNOFF_CORNERS["TT_0.70V_25C"],
    *,
    geometry_name: str,
    pdn_tier: BromPdnTier | None = None,
    selective_precharge: bool | None = None,
    simultaneous_bits: int | None = None,
    unselected_density: float | None = None,
    active_block: int | Literal["bottom", "mid", "top"] = "top",
    m5_strap_pitch_um: float | None = None,
    m5_strap_width_nm: float = 192.0,
    tap_every_blocks: int | None = None,
    include_cgen_switching: bool = True,
    include_register_switching: bool = True,
    periph_vt: str | None = None,
    osdi: Path | None = None,
    work_dir: Path | None = None,
    ngspice: str = "ngspice",
) -> BromIrDropResult:
    """Run paired ideal-supply vs 2D M1-M5 PDN mesh dynamic IR-drop SPICE simulations."""
    osdi_path = osdi or find_osdi()
    eff_pvt = _resolve_periph_vt(spec, periph_vt)
    mesh = build_brom_power_grid_mesh(
        spec,
        geometry_name=geometry_name,
        pdn_tier=pdn_tier,
        selective_precharge=selective_precharge,
        simultaneous_bits=simultaneous_bits,
        unselected_density=unselected_density,
        active_block=active_block,
        m5_strap_pitch_um=m5_strap_pitch_um,
        m5_strap_width_nm=m5_strap_width_nm,
        tap_every_blocks=tap_every_blocks,
        periph_vt=eff_pvt,
    )

    def _exec(td: Path) -> BromIrDropResult:
        models = _write_corner_models(
            corner, _spec_vts(spec, eff_pvt), td / f"{corner.name}.pm"
        )
        ideal_deck = render_brom_ir_drop_deck(
            spec,
            mesh,
            corner,
            models=models,
            osdi=osdi_path,
            ideal_supply=True,
            include_cgen_switching=include_cgen_switching,
            include_register_switching=include_register_switching,
            periph_vt=eff_pvt,
        )
        ir_deck = render_brom_ir_drop_deck(
            spec,
            mesh,
            corner,
            models=models,
            osdi=osdi_path,
            ideal_supply=False,
            include_cgen_switching=include_cgen_switching,
            include_register_switching=include_register_switching,
            periph_vt=eff_pvt,
        )
        stag = "sel" if mesh.selective_precharge else "glob"
        tag = (
            f"brom_ir_{geometry_name}_f{mesh.fins}_{mesh.pdn_tier}_"
            f"p{round(mesh.m5_strap_pitch_um)}_{stag}"
        )
        m_ideal = _run_ngspice_measures(td / f"{tag}_ideal.sp", ideal_deck, ngspice=ngspice)
        m_ir = _run_ngspice_measures(td / f"{tag}_mesh.sp", ir_deck, ngspice=ngspice)

        vss_m1 = (m_ir.get("vss_m1_peak") or 0.0) * 1000.0
        vss_tap = (m_ir.get("vss_tap_peak") or 0.0) * 1000.0
        vss_bank = (
            max(
                m_ir.get("vss_bank_l_peak") or 0.0,
                m_ir.get("vss_bank_m_peak") or 0.0,
            )
            * 1000.0
        )
        peak_vss = max(vss_m1, vss_tap, vss_bank)
        if vss_m1 >= vss_tap and vss_m1 >= vss_bank:
            worst_loc = (
                f"array M1 active block {mesh.active_block} "
                f"(x={mesh.worst_probe_x_um:.1f}um, y={mesh.active_y_um:.2f}um)"
            )
        elif vss_tap >= vss_bank:
            worst_loc = (
                f"array M2 tap bar (x={mesh.worst_probe_x_um:.1f}um, "
                f"y={mesh.tap_ys_um[-1]:.2f}um)"
            )
        else:
            worst_loc = f"bank periphery M1/M4 rail (x={mesh.worst_probe_x_um:.1f}um)"

        vdd_cgen_min = m_ir.get("vdd_cgen_min")
        vdd_bank_min = min(
            v
            for v in (
                m_ir.get("vdd_bank_l_min"),
                m_ir.get("vdd_bank_m_min"),
                corner.vdd,
            )
            if v is not None
        )
        vdd_cgen_droop = (
            max(0.0, (corner.vdd - vdd_cgen_min) * 1000.0)
            if vdd_cgen_min is not None
            else 0.0
        )
        vdd_bank_droop = max(0.0, (corner.vdd - vdd_bank_min) * 1000.0)
        peak_vdd = max(vdd_cgen_droop, vdd_bank_droop)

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
        i_vss_ma = round(abs(m_ir.get("i_vss_peak") or 0.0) * 1000.0, 3)
        i_vdd_ma = round(abs(m_ir.get("i_vdd_min") or 0.0) * 1000.0, 3)
        vss_pct = round(100.0 * peak_vss / (corner.vdd * 1000.0), 2)
        vdd_pct = round(100.0 * peak_vdd / (corner.vdd * 1000.0), 2)
        return BromIrDropResult(
            geometry=geometry_name,
            corner=corner.name,
            vdd=corner.vdd,
            fins=mesh.fins,
            ways=mesh.ways,
            banks=mesh.banks,
            pdn_tier=mesh.pdn_tier,
            m5_strap_pitch_um=mesh.m5_strap_pitch_um,
            selective_precharge=mesh.selective_precharge,
            simultaneous_bits=mesh.simultaneous_logical_bits,
            simultaneous_physical_bits=mesh.simultaneous_physical_bits,
            unselected_density=mesh.unselected_density,
            active_block=mesh.active_block,
            macro_size_um=f"{mesh.macro_width_um:.1f}x{mesh.macro_height_um:.1f}",
            worst_vss_location=worst_loc,
            peak_vss_bounce_mv=round(peak_vss, 2),
            peak_vss_bounce_pct=vss_pct,
            peak_vss_m1_local_mv=round(vss_m1, 2),
            peak_vss_m2_tap_mv=round(vss_tap, 2),
            peak_vss_bank_mv=round(vss_bank, 2),
            peak_vdd_droop_cgen_mv=round(vdd_cgen_droop, 2),
            peak_vdd_droop_bank_mv=round(vdd_bank_droop, 2),
            peak_vdd_droop_mv=round(peak_vdd, 2),
            peak_vdd_droop_pct=vdd_pct,
            peak_total_vss_current_ma=i_vss_ma,
            peak_total_vdd_current_ma=i_vdd_ma,
            r_vss_edge_max_ohm=mesh.r_vss_edge_max_ohm,
            r_vdd_edge_max_ohm=mesh.r_vdd_edge_max_ohm,
            t_sense_ideal_ps=t_ideal,
            t_sense_ir_ps=t_ir,
            delay_degradation_ps=deg_ps,
            delay_degradation_pct=deg_pct,
            passed_5pct_ir=(vss_pct <= 5.0 and vdd_pct <= 5.0),
        )

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="brom_ir_") as tmp:
        return _exec(Path(tmp))


def run_brom_ir_drop_matrix(
    geometries: Sequence[BromHeroGeometry] = (
        BROM_HERO_GEOMETRIES[1],  # 1024x148_m4_b2
        BROM_HERO_GEOMETRIES[2],  # 4096x148_m8_b1
        BROM_HERO_GEOMETRIES[3],  # 4096x148_m8_b2
    ),
    *,
    corner: SignoffCorner = SIGNOFF_CORNERS["TT_0.70V_25C"],
    fins: int = 2,
    pdn_configs: Sequence[tuple[BromPdnTier, float]] = (
        ("edge_pin", 20.0),
        ("m5_mesh", 20.0),
        ("m5_mesh", 10.0),
    ),
    selective_precharge_modes: Sequence[bool] = (False, True),
    simultaneous_bits: int | None = None,
    active_block: int | Literal["bottom", "mid", "top"] = "top",
    m5_strap_width_nm: float = 192.0,
    tap_every_blocks: int | None = None,
    vt: str = "rvt",
    periph_vt: str | None = None,
    registered_output: bool = True,
    osdi: Path | None = None,
    jobs: int = 4,
    ngspice: str = "ngspice",
) -> list[BromIrDropResult]:
    """Run Bench 3 PDN IR-drop matrix across hero shapes, PDN tiers/pitches, and precharge modes."""
    osdi_path = osdi or find_osdi()
    tasks = [
        (g, tier, pitch, sel_pre)
        for g in geometries
        for tier, pitch in pdn_configs
        for sel_pre in selective_precharge_modes
    ]

    with tempfile.TemporaryDirectory(prefix="brom_ir_mat_") as tmp:
        base = Path(tmp)

        def one(
            idx_task: tuple[int, tuple[BromHeroGeometry, BromPdnTier, float, bool]]
        ) -> BromIrDropResult:
            idx, (g, tier, pitch, sel_pre) = idx_task
            spec = build_brom_hero_spec(
                g.depth,
                g.bits,
                g.ways,
                g.banks,
                fins=fins,
                vt=vt,
                registered_output=registered_output,
            )
            return run_brom_ir_drop_analysis(
                spec,
                corner,
                geometry_name=g.name,
                pdn_tier=tier,
                selective_precharge=sel_pre,
                simultaneous_bits=simultaneous_bits,
                active_block=active_block,
                m5_strap_pitch_um=pitch,
                m5_strap_width_nm=m5_strap_width_nm,
                tap_every_blocks=tap_every_blocks,
                periph_vt=periph_vt,
                osdi=osdi_path,
                work_dir=base / f"run_{idx}",
                ngspice=ngspice,
            )

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
            return list(pool.map(one, enumerate(tasks)))


# ── CLI Entry Point (ready for `asap7 rom brom-signoff`) ──────────────────────
def _select_geometries(names: Sequence[str] | None) -> tuple[BromHeroGeometry, ...]:
    if not names:
        return BROM_HERO_GEOMETRIES
    by_name = {g.name: g for g in BROM_HERO_GEOMETRIES}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SystemExit(
            f"unknown hero geometry {missing!r}; choices: {', '.join(by_name)}"
        )
    return tuple(by_name[n] for n in names)


def main(argv: Sequence[str] | None = None) -> int:
    """Run B-ROM BSIM-CMG 107 weak-drive mismatch, leakage-droop, and PDN IR-drop signoff."""
    parser = argparse.ArgumentParser(
        description=(
            "B-ROM BSIM-CMG 107 6-sigma(Vt) weak-drive mismatch, FF 125C "
            "leakage-droop/keeper sizing, and 2D M1-M5 PDN IR-drop signoff."
        )
    )
    parser.add_argument(
        "--analysis",
        choices=("all", "weak-drive", "leakage", "ir-drop"),
        default="all",
    )
    parser.add_argument(
        "--geometries",
        nargs="+",
        default=None,
        choices=[g.name for g in BROM_HERO_GEOMETRIES],
    )
    parser.add_argument("--fins", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--corners",
        nargs="+",
        default=list(SIGNOFF_CORNERS),
        choices=list(SIGNOFF_CORNERS),
    )
    parser.add_argument("--include-cgen-sense-mismatch", action="store_true")
    parser.add_argument("--ways", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--banks", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--leakage-depth", type=int, default=1024)
    parser.add_argument("--leakage-bits", type=int, default=148)
    parser.add_argument(
        "--mismatch-mode",
        choices=("statistical", "uniform"),
        default="statistical",
    )
    parser.add_argument(
        "--pdn-tiers",
        nargs="+",
        default=["edge_pin", "m5_mesh"],
        choices=("edge_pin", "m5_mesh"),
    )
    parser.add_argument(
        "--m5-pitches-um",
        type=float,
        nargs="+",
        default=[20.0, 10.0],
    )
    parser.add_argument("--selective-precharge", action="store_true")
    parser.add_argument("--compare-precharge", action="store_true", default=True)
    parser.add_argument("--no-compare-precharge", action="store_false", dest="compare_precharge")
    parser.add_argument("--simultaneous-bits", type=int, default=None)
    parser.add_argument(
        "--active-block",
        choices=("bottom", "mid", "top"),
        default="top",
    )
    parser.add_argument("--tap-every-blocks", type=int, default=None)
    parser.add_argument("--periph-vt", choices=("rvt", "lvt", "slvt"), default=None)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    osdi = find_osdi()
    geos = _select_geometries(args.geometries)
    report: dict[str, Any] = {
        "osdi": str(osdi),
        "sigma_vt_1fin_mv": SIGMA_VT_1FIN_MV,
        "sigma_vt_2fin_mv": SIGMA_VT_2FIN_MV,
        "sigma_vt_3fin_mv": SIGMA_VT_3FIN_MV,
        "m3_bl_ff_per_um": M3_BL_FF_PER_UM,
    }

    if args.analysis in ("all", "weak-drive"):
        wd = run_brom_weak_drive_signoff(
            geos,
            fins_list=args.fins,
            corners=args.corners,
            include_cgen_sense_mismatch=args.include_cgen_sense_mismatch,
            periph_vt=args.periph_vt,
            osdi=osdi,
            jobs=args.jobs,
        )
        report["weak_drive"] = [asdict(r) for r in wd]

    if args.analysis in ("all", "leakage"):
        ld_all: list[dict[str, Any]] = []
        for f in args.fins:
            ld = run_brom_leakage_droop_signoff(
                depth=args.leakage_depth,
                bits=args.leakage_bits,
                ways_list=args.ways,
                banks_list=args.banks,
                fins=f,
                mismatch_mode=args.mismatch_mode,
                periph_vt=args.periph_vt,
                osdi=osdi,
                jobs=args.jobs,
            )
            ld_all.extend(asdict(r) for r in ld)
        report["leakage_droop"] = ld_all

    if args.analysis in ("all", "ir-drop"):
        pdn_configs: list[tuple[BromPdnTier, float]] = []
        for tier in args.pdn_tiers:
            if tier == "edge_pin":
                pdn_configs.append(("edge_pin", float(args.m5_pitches_um[0])))
            else:
                for pitch in args.m5_pitches_um:
                    pdn_configs.append(("m5_mesh", float(pitch)))
        sel_modes = (
            (False, True)
            if args.compare_precharge and not args.selective_precharge
            else (bool(args.selective_precharge),)
        )
        ir_geos = (
            geos
            if args.geometries is not None
            else (BROM_HERO_GEOMETRIES[1], BROM_HERO_GEOMETRIES[2], BROM_HERO_GEOMETRIES[3])
        )
        ir_all: list[dict[str, Any]] = []
        for f in args.fins:
            ir_res = run_brom_ir_drop_matrix(
                ir_geos,
                corner=SIGNOFF_CORNERS["TT_0.70V_25C"],
                fins=f,
                pdn_configs=pdn_configs,
                selective_precharge_modes=sel_modes,
                simultaneous_bits=args.simultaneous_bits,
                active_block=args.active_block,
                tap_every_blocks=args.tap_every_blocks,
                periph_vt=args.periph_vt,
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
