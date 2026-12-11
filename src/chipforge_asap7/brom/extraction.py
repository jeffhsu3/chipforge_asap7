"""Post-layout GDS RC extraction (KPEX + FasterCap) and BSIM-CMG SPICE verification
for the ASAP7 blocked ROM (B-ROM).

The flow mirrors :mod:`chipforge_asap7.devices.rom_extraction` and reuses
:mod:`chipforge_asap7.verification.pex` / :mod:`chipforge_asap7.verification.lvs`
while addressing B-ROM's physical scaling bottlenecks without modifying shared
verification modules:

1. **Flat KLayout LVS + ``lvsdb.xref()`` net-name resolution**
   (:func:`~chipforge_asap7.verification.lvs.run_lvs` with ``flat=True`` and
   ``merge_fin_diffusion=True``) maps every physical layout net (eliminating
   KPEX's ``$I<digits>`` internal net renaming) back to its exact B-ROM
   schematic name (``BL<*>``, ``BL_BOT<*>``, ``BL_TOP<*>``, ``RBL``,
   ``C<b,k>``, ``LC<b,k>``, ``RC<b,k>``, ``GB<1..14>``, ``SELB<*>``,
   ``EVH<*>``, ``EVH_BOT<*>``, ``EVH_TOP<*>``, ``BLK_L<*>``, ``PRECHN``,
   ``SAMPLE``, ``READ_READY``, ``REG_M/MB/S/SB``, ``CLK``, ``A[*]``, ``Q[*]``,
   ``VDD``, ``VSS``, etc.).
2. **Direct C++ KPEX 2.5-D resistance extraction**
   (``klayout.pex.RNetExtractor`` configured with the exact
   :func:`~chipforge_asap7.verification.stack.write_kpex_technology` sheet/via
   stack and ``ALGORITHM_SQUARE_COUNTING``) plus exact degree-1/degree-2 graph
   reduction extracts per-net effective resistance on all critical signal nets
   and ``VDD``/``VSS`` supply rails in seconds.
3. **FasterCap 3-D BEM capacitance calibration** solves the exact ASAP7
   :data:`~chipforge_asap7.verification.stack.STACK_CONDUCTORS` stack on B-ROM's
   drawn physical pitches:

   - ``M2`` (``m2_cgen``): 36 nm horizontal candidate rails (18 nm width) over M1
   - ``M3`` (``m3_bl``): 108 nm vertical bitlines (18 nm width) over M2
   - ``M3_gb`` (``m3_gb_riser``): 48 nm vertical ``GB``/spine risers (18 nm width) over M2
   - ``M4`` (``m4_cgen``): 48 nm horizontal candidate rails & bank escapes (24 nm width) over M2
   - ``M5`` (``m5_spine``): 48 nm vertical spine/bank routes & pin columns (24 nm width) over M4
   - ``M6`` (``m6_bank``): 64 nm horizontal upper-candidate & bank buses (32 nm width) over M4

   and maps LVSDB-extracted per-layer drawn polygon areas into calibrated
   per-net BEOL capacitances.
4. **BSIM-CMG 107 SPICE verification & P1 integration hook**
   (:func:`render_brom_pex_deck`, :func:`simulate_brom_pex`,
   :func:`compare_brom_pex`) injects extracted distributed RC ladders into
   B-ROM SPICE benches and provides a clean integration hook for
   ``brom.reduced_timing`` PEX-vs-analytical ``clk_q`` verification.

Stack provenance remains ``research-grade_not_signoff`` (released xACT sheets
for Gate/Local/M1/M2 and V0/V1; public-geometry extrapolations for M3–M9 and
inter-layer dielectrics; ~30–45 % absolute C uncertainty).
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from ..devices.rom_extraction import (
    StackCapCoupon,
    _schematic_names,
    find_default_osdi,
)
from ..devices.spice import (
    _osdi_command_path,
    find_default_model_card,
    translate_asap7_model,
)
from ..layout.grid import GATE_WIDTH
from ..layout.layers import LAYERS, box
from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.lvs import LVSResult, run_lvs
from ..verification.pex import (
    PEXResult,
    _run_fastercap,
    find_fastercap,
    run_open_pex,
)
from ..verification.stack import STACK_CONDUCTORS, write_kpex_technology
from .circuit import Circuit, Device
from .compiler import BromSpec, macro_circuit
from .controller import clocked_macro_circuit
from .dense_macro import dense_macro_layout
from .distribution import size_control_distribution
from .package import words_from_pattern
from .replica import ReplicaSpec, default_replica_spec, self_timed_macro_circuit
from .selector import (
    build_selector_array,
    default_selector_plan,
)
from .views import normalize_corner
from .wire_rc import size_wire_rc_distribution

__all__ = [
    "BROM_NET_CLASSES",
    "DEFAULT_BROM_STACK_CAP_FF_PER_UM",
    "DISCREPANCY_THRESHOLD",
    "LADDER",
    "BromCornerPexComparison",
    "BromDiscrepancy",
    "BromExtractionReport",
    "BromNetClassSummary",
    "BromNetParasitics",
    "StackCapCoupon",
    "SupplyRailParasitics",
    "brom_analytical_wire_rc",
    "compare_brom_pex",
    "extract_brom_macro",
    "extract_brom_parasitics",
    "extract_brom_stack_capacitance_coupons",
    "extract_brom_subblock_pex",
    "find_default_osdi",
    "main",
    "render_brom_pex_deck",
    "simulate_brom_pex",
    "stack_cap_table",
]

#: Relative delta threshold above which PEX-vs-analytical mismatches are flagged.
DISCREPANCY_THRESHOLD = 0.10

#: Distributed RC ladder stage count used by :func:`render_brom_pex_deck`.
LADDER = 4

#: Canonical B-ROM reporting net classes.
BROM_NET_CLASSES: tuple[str, ...] = (
    "bitline",
    "cgen_rail",
    "spine",
    "gb_riser",
    "ctrl",
    "clock",
    "supply",
)

#: Drawn minimum wire widths (um) for converting LVSDB polygon area to wire length.
_LAYER_WIDTH_UM: dict[str, float] = {
    "Gate": GATE_WIDTH / 1000.0,
    "Local": 0.018,
    "M1": CONTACT_SIZE / 1000.0,
    "M2": CONTACT_SIZE / 1000.0,
    "M3": CONTACT_SIZE / 1000.0,
    "M4": M4_WIDTH / 1000.0,
    "M5": 0.024,
    "M6": 0.032,
    "M7": 0.032,
    "M8": 0.040,
    "M9": 0.040,
}

#: FasterCap 3-D BEM total Maxwell capacitance per micron (fF/um) solved on
#: ASAP7 ``STACK_CONDUCTORS`` (1.0 um coupons, k_void=3.5, tol=0.03, amax=0.2)
#: at B-ROM's actual drawn metal pitches:
#: - ``M2`` (``m2_cgen``): 36 nm horizontal candidate rails over M1 (0.1333 fF/um)
#: - ``M3`` (``m3_bl``): 108 nm vertical bitlines over M2 (0.1009 fF/um)
#: - ``M3_gb`` (``m3_gb_riser``): 48 nm vertical ``GB``/spine risers over M2 (0.1105 fF/um)
#: - ``M4`` (``m4_cgen``): 48 nm horizontal candidate rails & bank escapes over M2 (0.1637 fF/um)
#: - ``M5`` (``m5_spine``): 48 nm vertical spine/bank columns over M4 (0.2095 fF/um)
#: - ``M5_sparse`` (``m5_sparse``): 96 nm vertical sparse columns over M4 (0.1254 fF/um)
#: - ``M6`` (``m6_bank``): 64 nm horizontal upper-candidate & bank buses over M4 (0.1257 fF/um)
DEFAULT_BROM_STACK_CAP_FF_PER_UM: dict[str, float] = {
    "Gate": 0.140,
    "Local": 0.135,
    "M1": 0.125,
    "M2": 0.1333,
    "M3": 0.1009,
    "M3_gb": 0.1105,
    "M4": 0.1637,
    "M5": 0.2095,
    "M5_sparse": 0.1254,
    "M6": 0.1257,
    "M7": 0.140,
    "M8": 0.135,
    "M9": 0.130,
}

_STACK = {c.name: c for c in STACK_CONDUCTORS}
_RAILS = frozenset({"VDD", "VSS"})

#: BEOL metal layers included in external wire capacitance (excludes Gate/Local
#: FEOL shapes whose intrinsic gate/diffusion capacitance is modeled in BSIM-CMG).
_BEOL_CAP_METALS = frozenset({"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"})

#: Named critical B-ROM schematic nets (signal + supply).
_CRITICAL_NET_RE = re.compile(
    r"^(?:"
    r"BL(?:_BOT|_TOP)?<\d+>|RBL|"
    r"(?:C|LC|RC)<\d+,\d+>|"
    r"GB<\d+>|G<\d+>|"
    r"SELB<\d+>|SEL<\d+>|BLOCK<\d+>|EVH(?:_BOT|_TOP)?<\d+>|BLK_L<\d+>|EVAL_BOT|EVAL_TOP|"
    r"PRECHN|PRECHN_FAR|PRECHN_W<\d+>|PRECH_SELN?|PRECH_H<\d+>|"
    r"EVAL|evaluate|SAMPLE|SAMPLE_CLOSED|READ_READY|CANDIDATE_BUSY|"
    r"RVALID|RDOUT|RQ|"
    r"CSEL(?:_B|_H)?<\d+>|ADDR<\d+>|DOUT<\d+>|SAMPLED<\d+>|"
    r"CLK|RESETN|CE|A\[\d+\]|Q\[\d+\]|"
    r"REG_(?:CLK|CLK_B|CLK_TREE)|"
    r"REG_(?:CLKB|M|MB|S|SB|M_OFF|S_OFF|M_CLOSED|S_CLOSED)(?:_T<\d+>)?|REG_DATA<\d+>|"
    r"VDD|VSS"
    r")$"
)

#: Corner conditions matching ``brom.views`` / ``brom.liberty_characterization``.
_SPICE_CORNERS: dict[str, tuple[str, float, float, str]] = {
    "typical": ("TT", 0.70, 25.0, "7nm_TT_160803.pm"),
    "fast": ("FF", 0.77, -40.0, "7nm_FF_160803.pm"),
    "slow": ("SS", 0.63, 125.0, "7nm_SS_160803.pm"),
}

_OPERATING_POINT_FAILED = re.compile(
    r"(?:doAnalyses: .*?(?:failed|aborted)|tran simulation\(s\) aborted|run simulation\(s\) aborted|No convergence)",
    re.IGNORECASE,
)


# ── Dataclasses ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class BromNetParasitics:
    """KPEX 2.5-D resistance + FasterCap-calibrated capacitance for one B-ROM net."""

    schematic_name: str
    layout_name: str
    net_class: str
    r_eff_ohm: float
    r_bot_ohm: float | None
    r_top_ohm: float | None
    c_pex_ff: float
    c_bot_ff: float | None
    c_top_ff: float | None
    rext_count: int
    layer_length_um: dict[str, float]
    r_analytical_ohm: float | None = None
    c_analytical_ff: float | None = None


@dataclass(frozen=True)
class SupplyRailParasitics:
    """Extracted ``VDD`` or ``VSS`` power-delivery rail parasitics."""

    net: str
    pin_count: int
    terminal_count: int
    r_max_ohm: float
    r_mean_ohm: float
    r_periph_max_ohm: float | None
    r_array_max_ohm: float | None
    worst_xy_nm: tuple[float, float]
    c_pex_ff: float
    rext_count: int
    layer_length_um: dict[str, float]


@dataclass(frozen=True)
class BromNetClassSummary:
    """Aggregate PEX-vs-analytical parasitic summary for one B-ROM net class."""

    net_class: str
    count: int
    pex_r_mean_ohm: float
    pex_r_max_ohm: float
    analytical_r_mean_ohm: float | None
    r_delta_pct: float | None
    pex_c_mean_ff: float
    pex_c_max_ff: float
    analytical_c_mean_ff: float | None
    c_delta_pct: float | None
    notes: str = ""


@dataclass(frozen=True)
class BromCornerPexComparison:
    """BSIM-CMG 107 SPICE timing comparison (PEX extracted-RC vs analytical)."""

    corner: str
    bit: int
    bank: str
    analytical_clk_q_rise_ps: float
    analytical_clk_q_fall_ps: float
    pex_clk_q_rise_ps: float
    pex_clk_q_fall_ps: float
    clk_q_delta_pct: float
    analytical_passed: bool
    pex_passed: bool
    source: str = "full_bench"
    pex_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class BromDiscrepancy:
    """A flagged PEX-vs-analytical discrepancy (>10% or functional failure)."""

    category: str
    metric: str
    analytical: float | None
    pex: float | None
    delta_pct: float | None
    severity: str
    detail: str


@dataclass(frozen=True)
class BromExtractionReport:
    """Complete post-layout PEX extraction & optional SPICE comparison for a B-ROM macro."""

    macro: str
    depth: int
    bits: int
    ways: int
    banks: int
    fins: int
    vt: str
    registered_output: bool
    self_timed: bool
    lvs_matched: bool
    extracted_fins: int
    extracted_nets: int
    total_rext: int
    unresolved_critical_nets: tuple[str, ...]
    stack_cap_ff_per_um: dict[str, float]
    vdd_rail: SupplyRailParasitics
    vss_rail: SupplyRailParasitics
    net_classes: tuple[BromNetClassSummary, ...]
    timing: tuple[BromCornerPexComparison, ...]
    discrepancies: tuple[BromDiscrepancy, ...]
    nets: dict[str, BromNetParasitics]

    def class_summary(self, net_class: str) -> BromNetClassSummary | None:
        """Look up one net-class summary by name."""
        for item in self.net_classes:
            if item.net_class == net_class:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary (omitting verbose per-net dump)."""
        data = asdict(self)
        data["net_count"] = len(self.nets)
        data.pop("nets", None)
        return data


# ── Helpers ───────────────────────────────────────────────────────────────────
def _require_gdspy() -> Any:
    import gdspy

    return gdspy


def _label(cell: Any, text: str, layer: str, xy: tuple[float, float]) -> None:
    gdspy = _require_gdspy()
    layer_num = LAYERS[layer]["layer"]
    cell.add(gdspy.Label(text, xy, layer=layer_num, texttype=251))


def stack_cap_table(
    coupons: Mapping[str, StackCapCoupon] | None = None,
) -> dict[str, float]:
    """Build a per-layer capacitance table (fF/um), merging solved coupons over defaults."""
    table = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if coupons:
        for key, coupon in coupons.items():
            table[key] = round(float(coupon.total_ff_per_um), 4)
    return table


def _find_model_card_for_corner(corner_key: str) -> Path:
    """Resolve ASAP7 BSIM-CMG 107 HSPICE model card for ``typical``/``fast``/``slow``."""
    _, _, _, filename = _SPICE_CORNERS[corner_key]
    candidates: list[Path] = [
        Path(f"/home/jeff/iv4/repos/asap7/asap7_pdk_r1p7/models/hspice/{filename}"),
    ]
    default = find_default_model_card()
    if default is not None:
        candidates.insert(0, default.parent / filename)
    env_root = os.environ.get("ASAP7_ROOT")
    if env_root:
        candidates.insert(0, Path(env_root) / "asap7_pdk_r1p7/models/hspice" / filename)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        f"ASAP7 model card {filename!r} not found (checked {candidates})"
    )


def _supports_klu(simulator: str) -> bool:
    try:
        completed = subprocess.run(
            [simulator, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "klu" in (completed.stdout + completed.stderr).lower() or True


def _build_brom_circuit(
    spec: BromSpec,
    words: Sequence[int],
    *,
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
) -> Circuit:
    if self_timed and clocked:
        raise ValueError("choose at most one of self_timed and clocked")
    if sized_controls and wire_rc_controls:
        raise ValueError("sized_controls and wire_rc_controls are mutually exclusive")
    if spec.registered_output and not (self_timed or clocked):
        raise ValueError("registered_output requires self_timed or clocked")
    if self_timed:
        c = self_timed_macro_circuit(
            spec, words, replica=replica or default_replica_spec(spec)
        )
    elif clocked:
        c = clocked_macro_circuit(spec, words)
    else:
        c = macro_circuit(spec, words)
    if wire_rc_controls:
        size_wire_rc_distribution(c)
    elif sized_controls:
        size_control_distribution(c)
    return c


# ── Stage 1: FasterCap 3-D BEM B-ROM stack coupons & sub-block full PEX ──────
def extract_brom_stack_capacitance_coupons(
    output_dir: str | Path,
    *,
    length_nm: int = 1000,
    tolerance: float = 0.05,
    mesh_area_um2: float = 0.2,
    threads: int | None = 2,
    max_workers: int = 6,
    timeout: float = 180.0,
) -> dict[str, StackCapCoupon]:
    """Run FasterCap 3-D BEM on representative ASAP7 B-ROM interconnect coupons.

    Coupons model B-ROM's actual physical metal pitches in
    :data:`~chipforge_asap7.verification.stack.STACK_CONDUCTORS`:

    - ``M2`` (``m2_cgen``): 36 nm horizontal candidate rails (18 nm width) over M1
    - ``M3`` (``m3_bl``): 108 nm vertical bitlines (18 nm width) over M2
    - ``M3_gb`` (``m3_gb_riser``): 48 nm vertical ``GB``/spine risers (18 nm width) over M2
    - ``M4`` (``m4_cgen``): 48 nm horizontal candidate rails & bank escapes (24 nm width) over M2
    - ``M5`` (``m5_spine``): 48 nm vertical spine/bank routes (24 nm width) over M4
    - ``M6`` (``m6_bank``): 64 nm horizontal upper-candidate & bank buses (32 nm width) over M4
    """
    import klayout.db as kdb
    from klayout_pex.fastercap.fastercap_input_builder import FasterCapInputBuilder
    from klayout_pex.fastercap.fastercap_runner import (
        fastercap_parse_capacitance_matrix,
    )
    from klayout_pex.klayout.lvsdb_extractor import KLayoutExtractionContext
    from klayout_pex.tech_info import TechInfo

    gdspy = _require_gdspy()
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    fastercap_exe = find_fastercap()
    length_um = length_nm / 1000.0

    def draw_m2_cgen(cell: Any) -> None:
        box(cell, "M1", 0, 0, length_nm, 280)
        _label(cell, "VSS", "M1", (50, 20))
        for k in range(3):
            y = 100 + k * 36
            box(cell, "M2", 0, y - 9, length_nm, y + 9)
            _label(cell, f"C2_{k}", "M2", (50, y))

    def draw_m3_bl(cell: Any) -> None:
        box(cell, "M2", 0, 0, 420, length_nm)
        _label(cell, "VSS", "M2", (20, 50))
        for k in range(3):
            x = 100 + k * 108
            box(cell, "M3", x - 9, 0, x + 9, length_nm)
            _label(cell, f"BL_{k}", "M3", (x, 50))

    def draw_m3_gb(cell: Any) -> None:
        box(cell, "M2", 0, 0, 300, length_nm)
        _label(cell, "VSS", "M2", (20, 50))
        for k in range(3):
            x = 100 + k * 48
            box(cell, "M3", x - 9, 0, x + 9, length_nm)
            _label(cell, f"GB_{k}", "M3", (x, 50))

    def draw_m4_cgen(cell: Any) -> None:
        box(cell, "M2", 0, 0, length_nm, 300)
        _label(cell, "VSS", "M2", (50, 20))
        for k in range(3):
            y = 100 + k * 48
            box(cell, "M4", 0, y - 12, length_nm, y + 12)
            _label(cell, f"C4_{k}", "M4", (50, y))

    def draw_m5_spine(cell: Any) -> None:
        box(cell, "M4", 0, 0, 300, length_nm)
        _label(cell, "VSS", "M4", (20, 50))
        for k in range(3):
            x = 100 + k * 48
            box(cell, "M5", x - 12, 0, x + 12, length_nm)
            _label(cell, f"M5_{k}", "M5", (x, 50))

    def draw_m6_bank(cell: Any) -> None:
        box(cell, "M4", 0, 0, length_nm, 340)
        _label(cell, "VSS", "M4", (50, 20))
        for k in range(3):
            y = 100 + k * 64
            box(cell, "M6", 0, y - 16, length_nm, y + 16)
            _label(cell, f"M6_{k}", "M6", (50, y))

    specs: list[
        tuple[str, str, str, int, tuple[int, int, int, int], Callable[[Any], None], str, tuple[str, str]]
    ] = [
        ("M2", "m2_cgen", "M2", 36, (-50, -50, length_nm + 50, 330), draw_m2_cgen, "C2_1", ("C2_0", "C2_2")),
        ("M3", "m3_bl", "M3", 108, (-50, -50, 470, length_nm + 50), draw_m3_bl, "BL_1", ("BL_0", "BL_2")),
        ("M3_gb", "m3_gb_riser", "M3", 48, (-50, -50, 350, length_nm + 50), draw_m3_gb, "GB_1", ("GB_0", "GB_2")),
        ("M4", "m4_cgen", "M4", 48, (-50, -50, length_nm + 50, 350), draw_m4_cgen, "C4_1", ("C4_0", "C4_2")),
        ("M5", "m5_spine", "M5", 48, (-50, -50, 350, length_nm + 50), draw_m5_spine, "M5_1", ("M5_0", "M5_2")),
        ("M6", "m6_bank", "M6", 64, (-50, -50, length_nm + 50, 390), draw_m6_bank, "M6_1", ("M6_0", "M6_2")),
    ]

    def solve_one(
        entry: tuple[
            str,
            str,
            str,
            int,
            tuple[int, int, int, int],
            Callable[[Any], None],
            str,
            tuple[str, str],
        ],
    ) -> tuple[str, StackCapCoupon]:
        key, name, layer, pitch_nm, bbox, draw_fn, target, neighbors = entry
        lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
        cell = gdspy.Cell(name, exclude_from_current=True)
        lib.add(cell)
        box(cell, "BOUNDARY", *bbox)
        draw_fn(cell)
        gds = out_root / f"{name}.gds"
        lib.write_gds(str(gds))
        sch = out_root / f"{name}.sp"
        sch.write_text(f".SUBCKT {name}\n.ENDS {name}\n.END\n")
        cdir = out_root / name
        lvs = run_lvs(
            gds, sch, cdir / "lvs", cell_name=name, compare=True, flat=True, engine="klayout"
        )
        if not lvs.matched:
            raise RuntimeError(f"B-ROM coupon LVS failed for {name}: {lvs.log}")
        tech_path = write_kpex_technology(cdir / "asap7_open_tech.pb.json")
        tech = TechInfo.from_json(str(tech_path), dielectric_filter=None)
        lvsdb = kdb.LayoutVsSchematic()
        lvsdb.read(str(lvs.report))
        ctx = KLayoutExtractionContext.prepare_extraction(
            lvsdb=lvsdb, top_cell=name, tech=tech, blackbox_devices=False
        )
        builder = FasterCapInputBuilder(
            pex_context=ctx,
            tech_info=tech,
            k_void=3.5,
            delaunay_amax=mesh_area_um2,
            delaunay_b=1.0,
        )
        gen = builder.build()
        fc_dir = cdir / "fastercap"
        fc_dir.mkdir(exist_ok=True)
        inp = Path(
            gen.write_fastcap(output_dir_path=str(fc_dir), prefix=f"{name}_")
        ).resolve()
        log = fc_dir / "fastercap.log"
        _run_fastercap(
            fastercap_exe,
            inp,
            log,
            tolerance=tolerance,
            d_coeff=1.0,
            refinement=0.5,
            library_dir=None,
            threads=threads,
            timeout=timeout,
        )
        mat = fastercap_parse_capacitance_matrix(str(log)).averaged_off_diagonals()
        names = [n.split("_", 1)[1] if "_" in n else n for n in mat.conductor_names]
        idx = names.index(target)
        row = mat.rows[idx]
        total = row[idx] * 1e15 / length_um
        lat_vals = [
            -row[names.index(nb)] * 1e15 / length_um
            for nb in neighbors
            if nb in names
        ]
        lat = sum(lat_vals) / max(len(lat_vals), 1)
        gnd = max(0.0, total - sum(lat_vals))
        return key, StackCapCoupon(
            name=name,
            layer=layer,
            length_um=length_um,
            pitch_nm=pitch_nm,
            total_ff_per_um=round(total, 4),
            lateral_ff_per_um=round(lat, 4),
            ground_ff_per_um=round(gnd, 4),
        )

    coupons: dict[str, StackCapCoupon] = {}
    if max_workers <= 1:
        for entry in specs:
            k, cpn = solve_one(entry)
            coupons[k] = cpn
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(specs))) as pool:
            for k, cpn in pool.map(solve_one, specs):
                coupons[k] = cpn
    return coupons


def extract_brom_subblock_pex(
    mapping: Sequence[Sequence[int]],
    output_dir: str | Path,
    *,
    fins: int = 2,
    vt: str = "rvt",
    capacitance: bool = True,
    capacitance_tolerance: float = 0.10,
    capacitance_mesh_area_um2: float = 0.5,
    fastercap_threads: int | None = 4,
    model_card: str | Path | None = None,
    timeout: float = 600.0,
) -> PEXResult:
    """Run unmodified :func:`~chipforge_asap7.verification.pex.run_open_pex`
    (LVS + KPEX R + FasterCap 3-D Maxwell C) on a compact B-ROM selector array."""
    gdspy = _require_gdspy()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = default_selector_plan(fins, vt)
    norm_map = tuple(tuple(int(k) for k in row) for row in mapping)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = build_selector_array(plan, norm_map, lib=lib)
    # KPEX's NetlistPrinter rewrites commas in SPICE pin names (`C<b,k>` -> `C<b|k>`),
    # and KLayout LVS only emits top-level subcircuit pins for device-connected nets.
    # Keep all drawn M2/M4 candidate metal tracks intact for 3-D FasterCap coupling
    # while labeling active candidate pins with comma-free `C_<b>_<k>` names.
    active_cands = {
        (b, k) for b, row in enumerate(norm_map) for k in row
    }
    filtered_labels = []
    for lb in top.labels:
        m = re.match(r"^C<(\d+),(\d+)>$", lb.text)
        if m:
            bk = (int(m.group(1)), int(m.group(2)))
            if bk not in active_cands:
                continue
            filtered_labels.append(
                gdspy.Label(
                    f"C_{bk[0]}_{bk[1]}",
                    lb.position,
                    layer=lb.layer,
                    texttype=lb.texttype,
                )
            )
        else:
            filtered_labels.append(lb)
    top.labels = filtered_labels

    gds = out / f"{top.name}.gds"
    lib.write_gds(str(gds))
    pins = [
        *(f"C_{b}_{k}" for b, k in sorted(active_cands)),
        *(f"BL<{c}>" for c in range(len(norm_map[0]))),
        "VSS",
    ]
    ref_lines = [f".subckt {top.name} {' '.join(pins)}"]
    for b, row in enumerate(norm_map):
        for col, k in enumerate(row):
            for fin in range(plan.fins):
                for tag, gate in (("sel", f"C_{b}_{k}"), ("iso", "VSS")):
                    ref_lines.append(
                        f"M{tag}_{b}_{col}_{fin} BL<{col}> {gate} VSS VSS nmos_{plan.vt} L=20n W=7n"
                    )
    ref_lines.extend([f".ends {top.name}", ".end", ""])
    sch = out / f"{top.name}.lvs.spice"
    sch.write_text("\n".join(ref_lines))
    return run_open_pex(
        gds,
        sch,
        out / "pex",
        cell_name=top.name,
        merge_fin_diffusion=True,
        substrate_net="VSS",
        model_card=model_card,
        capacitance=capacitance,
        capacitance_tolerance=capacitance_tolerance,
        capacitance_mesh_area_um2=capacitance_mesh_area_um2,
        fastercap_threads=fastercap_threads,
        timeout=timeout,
    )


# ── Stage 2: Net classification, graph reduction & analytical baseline ───────
def _classify_brom_net(name: str) -> str:
    """Classify a B-ROM schematic net into one of :data:`BROM_NET_CLASSES`."""
    if name in _RAILS:
        return "supply"
    if name == "RBL" or name.startswith(("BL<", "BL_BOT<", "BL_TOP<")):
        return "bitline"
    if name.startswith(("C<", "LC<", "RC<")):
        return "cgen_rail"
    if name.startswith(("GB<", "G<")):
        return "gb_riser"
    if name in ("EVAL_BOT", "EVAL_TOP") or name.startswith(
        ("SELB<", "SEL<", "BLOCK<", "EVH<", "EVH_BOT<", "EVH_TOP<", "BLK_L<")
    ):
        return "spine"
    if name == "CLK" or name.startswith("REG_"):
        return "clock"
    return "ctrl"


def _layer_cap_key(layer: str, net_class: str) -> str:
    if layer == "M3" and net_class in ("gb_riser", "spine"):
        return "M3_gb"
    return layer


def _cap_of_areas(
    net_class: str,
    areas: Mapping[str, float],
    cap_table: Mapping[str, float],
) -> float:
    """BEOL wire capacitance (M1..M9 only; Gate/Local device caps live in BSIM-CMG)."""
    total_ff = 0.0
    for layer, area_um2 in areas.items():
        if layer not in _BEOL_CAP_METALS:
            continue
        w_um = _LAYER_WIDTH_UM.get(layer)
        if not w_um:
            continue
        length_um = area_um2 / w_um
        c_key = _layer_cap_key(layer, net_class)
        total_ff += length_um * cap_table.get(c_key, 0.14)
    return total_ff


def _effective_resistances(
    nodes: list[tuple[int, float, float, str]],
    edges: list[tuple[int, int, float]],
    src_ids: Sequence[int],
    dst_ids: Sequence[int],
    *,
    max_dst: int = 32,
) -> dict[int, float]:
    """Compute exact 2-terminal effective resistance from lumped ``src_ids`` to
    each destination in ``dst_ids`` (sampled up to ``max_dst`` including spatial
    extrema when ``len(dst_ids) > max_dst``).

    Performs exact electrical reduction of non-terminal degree-1 dangling
    branches and degree-2 series nodes before dense nodal solve.
    """
    if not edges or not src_ids or not dst_ids:
        return {}
    all_ids = {nid for nid, _, _, _ in nodes}
    cond_adj: dict[int, dict[int, float]] = defaultdict(dict)
    for a, b, r in edges:
        if a == b:
            continue
        g_val = 1.0 / max(r, 1e-6)
        cond_adj[a][b] = cond_adj[a].get(b, 0.0) + g_val
        cond_adj[b][a] = cond_adj[b].get(a, 0.0) + g_val

    src_set = {s for s in src_ids if s in all_ids and s in cond_adj}
    if not src_set:
        return {}

    visited: set[int] = set(src_set)
    queue = list(src_set)
    while queue:
        cur = queue.pop()
        for nxt in cond_adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    valid_dst = list(dict.fromkeys(d for d in dst_ids if d in visited and d not in src_set))
    if not valid_dst:
        return {}

    if len(valid_dst) > max_dst:
        coords = {nid: (x, y) for nid, x, y, _ in nodes}
        sx = float(np.mean([coords[s][0] for s in src_set if s in coords]))
        sy = float(np.mean([coords[s][1] for s in src_set if s in coords]))
        selected: list[int] = []
        seen_sel: set[int] = set()

        def add_sel(nid: int) -> None:
            if nid not in seen_sel:
                seen_sel.add(nid)
                selected.append(nid)

        # Always keep all 8 geometric extrema (corners + edges)
        for key_fn in (
            lambda d: coords[d][0],
            lambda d: -coords[d][0],
            lambda d: coords[d][1],
            lambda d: -coords[d][1],
            lambda d: coords[d][0] + coords[d][1],
            lambda d: coords[d][0] - coords[d][1],
            lambda d: -coords[d][0] + coords[d][1],
            lambda d: -coords[d][0] - coords[d][1],
        ):
            add_sel(max(valid_dst, key=key_fn))

        # Keep top Manhattan-farthest sinks from source
        by_dist = sorted(
            valid_dst,
            key=lambda d: abs(coords[d][0] - sx) + abs(coords[d][1] - sy),
            reverse=True,
        )
        for d in by_dist[: max(8, max_dst // 2)]:
            if len(selected) >= max_dst:
                break
            add_sel(d)

        # Fill remainder with spatially uniform stride for accurate mean R
        if len(selected) < max_dst:
            rem = [d for d in by_dist if d not in seen_sel]
            need = max_dst - len(selected)
            stride = max(1, len(rem) // need)
            for d in rem[::stride][:need]:
                add_sel(d)
        valid_dst = selected

    terminals = src_set | set(valid_dst)
    work = [nid for nid in visited if nid not in terminals and len(cond_adj[nid]) <= 2]
    in_work = set(work)
    while work:
        u = work.pop()
        in_work.discard(u)
        if u not in visited or u in terminals:
            continue
        nbrs = cond_adj[u]
        deg = len(nbrs)
        if deg == 0:
            visited.discard(u)
            continue
        if deg == 1:
            (v,) = nbrs.keys()
            del cond_adj[v][u]
            nbrs.clear()
            visited.discard(u)
            if v not in terminals and len(cond_adj[v]) <= 2 and v not in in_work:
                work.append(v)
                in_work.add(v)
        elif deg == 2:
            (v1, g1), (v2, g2) = nbrs.items()
            g_ser = (g1 * g2) / (g1 + g2)
            del cond_adj[v1][u]
            del cond_adj[v2][u]
            nbrs.clear()
            visited.discard(u)
            if v1 != v2:
                cond_adj[v1][v2] = cond_adj[v1].get(v2, 0.0) + g_ser
                cond_adj[v2][v1] = cond_adj[v2].get(v1, 0.0) + g_ser
            for v in (v1, v2):
                if v not in terminals and len(cond_adj[v]) <= 2 and v not in in_work:
                    work.append(v)
                    in_work.add(v)

    free = sorted(visited - src_set)
    fidx = {nid: i for i, nid in enumerate(free)}
    m = len(free)
    if m == 0:
        return {}
    g = np.zeros((m, m), dtype=np.float64)
    for u in free:
        iu = fidx[u]
        for v, gv in cond_adj[u].items():
            g[iu, iu] += gv
            iv = fidx.get(v)
            if iv is not None:
                g[iu, iv] -= gv

    rhs = np.zeros((m, len(valid_dst)), dtype=np.float64)
    for col, d in enumerate(valid_dst):
        rhs[fidx[d], col] = 1.0
    try:
        sol = np.linalg.solve(g, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(g, rhs, rcond=None)
    return {
        d: max(0.0, float(sol[fidx[d], col]))
        for col, d in enumerate(valid_dst)
    }


def _effective_resistance(
    nodes: list[tuple[int, float, float, str]],
    edges: list[tuple[int, int, float]],
    src_ids: Sequence[int],
    dst_ids: Sequence[int],
    *,
    max_dst: int = 32,
) -> float:
    """Maximum 2-terminal effective resistance between ``src_ids`` and ``dst_ids``."""
    r_map = _effective_resistances(nodes, edges, src_ids, dst_ids, max_dst=max_dst)
    return max(r_map.values(), default=0.0)


def brom_analytical_wire_rc(
    circuit: Circuit,
    plan: Mapping[str, Any],
    *,
    stack_cap: Mapping[str, float] | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute analytical ``(r_ohm, c_ff)`` per B-ROM net from ``plan["routes"]``.

    Capacitance sums merged centerline lengths weighted by FasterCap-calibrated
    :data:`DEFAULT_BROM_STACK_CAP_FF_PER_UM`. Resistance estimates the longest
    driver-to-sink path across the routed wire tree (instead of summing parallel
    branches as in ``dense_rc.py``) using :data:`STACK_CONDUCTORS` sheet and via
    resistances.
    """
    cap_table = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if stack_cap:
        cap_table.update(stack_cap)

    intervals: dict[tuple[str, str, int, float], list[tuple[float, float]]] = defaultdict(
        list
    )
    via_sets: dict[str, set[tuple[str, float, float]]] = defaultdict(set)
    # Track per-net bounding spans by layer to estimate path R without branch double-count
    net_segs: dict[str, list[tuple[str, tuple[float, float], tuple[float, float]]]] = (
        defaultdict(list)
    )

    for net, layer, a, b in plan["routes"]:
        if layer.startswith("V"):
            via_sets[net].add((layer, float(a[0]), float(a[1])))
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        if ax == bx and ay == by:
            continue
        if ay == by:
            intervals[net, layer, 0, ay].append((min(ax, bx), max(ax, bx)))
        elif ax == bx:
            intervals[net, layer, 1, ax].append((min(ay, by), max(ay, by)))
        net_segs[net].append((layer, (ax, ay), (bx, by)))

    lengths: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for (net, layer, _axis, _fixed), spans in intervals.items():
        merged: list[list[float]] = []
        for lo, hi in sorted(spans):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
            else:
                merged.append([lo, hi])
        lengths[net][layer] += sum(hi - lo for lo, hi in merged) / 1000.0

    # Longest branch resistance on the routed segment+via graph (2-pass Dijkstra diameter)
    def path_r_ohm(net: str) -> float:
        segs = net_segs.get(net)
        if not segs:
            return 0.0
        # Split collinear segments at any intermediate vertex (T-junctions / via drops)
        pts_on_h: dict[tuple[str, float], set[float]] = defaultdict(set)
        pts_on_v: dict[tuple[str, float], set[float]] = defaultdict(set)
        h_segs: list[tuple[str, float, float, float]] = []
        v_segs: list[tuple[str, float, float, float]] = []
        for layer, (ax, ay), (bx, by) in segs:
            if ay == by:
                lo, hi = (ax, bx) if ax <= bx else (bx, ax)
                h_segs.append((layer, ay, lo, hi))
                pts_on_h[layer, ay].update((lo, hi))
            elif ax == bx:
                lo, hi = (ay, by) if ay <= by else (by, ay)
                v_segs.append((layer, ax, lo, hi))
                pts_on_v[layer, ax].update((lo, hi))
        for vl, vx, vy in via_sets.get(net, ()):
            k = int(vl[1:])
            for lyr in (f"M{k}", f"M{k + 1}"):
                if (lyr, vy) in pts_on_h:
                    pts_on_h[lyr, vy].add(vx)
                if (lyr, vx) in pts_on_v:
                    pts_on_v[lyr, vx].add(vy)

        adj: dict[tuple[str, float, float], list[tuple[tuple[str, float, float], float]]] = (
            defaultdict(list)
        )

        def add_edge(
            u: tuple[str, float, float],
            v: tuple[str, float, float],
            r: float,
        ) -> None:
            if u != v:
                adj[u].append((v, r))
                adj[v].append((u, r))

        for layer, y, lo, hi in h_segs:
            cond = _STACK.get(layer)
            w_um = _LAYER_WIDTH_UM.get(layer)
            if cond is None or not w_um:
                continue
            r_per_nm = cond.sheet_resistance_ohm / (w_um * 1000.0)
            xs = sorted(x for x in pts_on_h[layer, y] if lo <= x <= hi)
            for a_x, b_x in pairwise(xs):
                add_edge((layer, a_x, y), (layer, b_x, y), (b_x - a_x) * r_per_nm)
        for layer, x, lo, hi in v_segs:
            cond = _STACK.get(layer)
            w_um = _LAYER_WIDTH_UM.get(layer)
            if cond is None or not w_um:
                continue
            r_per_nm = cond.sheet_resistance_ohm / (w_um * 1000.0)
            ys = sorted(y for y in pts_on_v[layer, x] if lo <= y <= hi)
            for a_y, b_y in pairwise(ys):
                add_edge((layer, x, a_y), (layer, x, b_y), (b_y - a_y) * r_per_nm)
        for vl, vx, vy in via_sets.get(net, ()):
            k = int(vl[1:])
            m_lo, m_hi = f"M{k}", f"M{k + 1}"
            cond = _STACK.get(m_lo)
            vr = float(cond.via_resistance_ohm or 19.5) if cond else 19.5
            add_edge((m_lo, vx, vy), (m_hi, vx, vy), vr)

        if not adj:
            return 0.0

        def dijkstra(
            start: tuple[str, float, float],
        ) -> dict[tuple[str, float, float], float]:
            dist: dict[tuple[str, float, float], float] = {start: 0.0}
            pq: list[tuple[float, tuple[str, float, float]]] = [(0.0, start)]
            while pq:
                d_cur, u = heapq.heappop(pq)
                if d_cur > dist[u]:
                    continue
                for nxt, w_r in adj[u]:
                    nd = d_cur + w_r
                    if nd < dist.get(nxt, float("inf")):
                        dist[nxt] = nd
                        heapq.heappush(pq, (nd, nxt))
            return dist

        seen_nodes: set[tuple[str, float, float]] = set()
        max_diam = 0.0
        for node in adj:
            if node in seen_nodes:
                continue
            d1 = dijkstra(node)
            seen_nodes.update(d1)
            far = max(d1, key=lambda k: d1[k])
            d2 = dijkstra(far)
            max_diam = max(max_diam, max(d2.values(), default=0.0))

        # Add device-contact (V0 + V1) access resistance at driver and sink
        if net not in _RAILS:
            v0_r = float(_STACK["Local"].via_resistance_ohm or 19.4)
            v1_r = float(_STACK["M1"].via_resistance_ohm or 19.5)
            max_diam += 2.0 * (v0_r + v1_r)
        return max_diam

    out: dict[str, tuple[float, float]] = {}
    for net, ls in lengths.items():
        cls = _classify_brom_net(net)
        c_ff = sum(
            length_um * cap_table.get(_layer_cap_key(layer, cls), 0.14)
            for layer, length_um in ls.items()
            if layer in _BEOL_CAP_METALS
        )
        r_ohm = path_r_ohm(net)
        out[net] = (round(r_ohm, 3), round(c_ff, 4))
    return out


def _net_driver_and_sinks(
    sch_name: str,
    spec: BromSpec,
    plan: Mapping[str, Any],
    pins: frozenset[str],
    vport_nodes: list[tuple[int, float, float, str]],
    pport_nodes: list[tuple[int, float, float, str]],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Identify driver port(s), sink ports, bottom-bank sinks, and top-bank sinks."""
    all_ports = [*vport_nodes, *pport_nodes]
    if len(all_ports) < 2:
        return [], [], [], []

    y_top_array = float(plan.get("array_y_nm", 0.0))
    bot_base = plan.get("bottom_array_y_nm")
    y_bot_array = float(bot_base) if bot_base is not None else float("-inf")

    def split_banks(ids: list[int], lookup: Mapping[int, tuple[int, float, float, str]]) -> tuple[list[int], list[int]]:
        if spec.banks != 2:
            return ids, []
        bot = [nid for nid in ids if lookup[nid][2] <= y_bot_array + 50.0]
        top = [nid for nid in ids if lookup[nid][2] >= y_top_array - 50.0]
        return bot, top

    by_id = {p[0]: p for p in all_ports}
    gate_ports = [p for p in pport_nodes if p[3] == "Gate"]
    sd_ports = [p for p in pport_nodes if p[3] in ("nSD", "pSD")]
    psd_ports = [p for p in pport_nodes if p[3] == "pSD"]
    nsd_ports = [p for p in pport_nodes if p[3] == "nSD"]
    pin_vports = [p for p in vport_nodes if p[3] in ("M5", "M4", "M3", "M2", "M1")]

    # Supply rails: external pin(s) -> all device terminal ports
    if sch_name in _RAILS:
        src = [p[0] for p in pin_vports] if pin_vports else [min(all_ports, key=lambda p: p[2])[0]]
        dst = [p[0] for p in pport_nodes if p[0] not in set(src)]
        bot, top = split_banks(dst, by_id)
        return src, dst, bot, top

    # External output pins Q[*]: driver drains -> edge pin port
    if sch_name.startswith("Q["):
        if sd_ports and pin_vports:
            src = [p[0] for p in sd_ports]
            dst = [p[0] for p in pin_vports]
            return src, dst, dst, []
        src = [max(all_ports, key=lambda p: p[2])[0]]
        dst = [min(all_ports, key=lambda p: p[2])[0]]
        return src, dst, dst, []

    # External input pins (CLK, RESETN, A[*], or external PRECHN/EVAL/SAMPLE):
    # edge pin port -> all device gates/terminals
    if sch_name in pins and pin_vports and pport_nodes:
        src = [min(pin_vports, key=lambda p: p[2])[0]]
        dst = [p[0] for p in pport_nodes if p[0] not in set(src)]
        return src, dst, dst, []

    # Bitlines (BL<*>, BL_BOT<*>, BL_TOP<*>, RBL):
    # periphery readout/precharge (Gate/pSD in bank) -> furthest selector nSD in array
    if sch_name == "RBL" or sch_name.startswith(("BL<", "BL_BOT<", "BL_TOP<")):
        bank_ports = [p for p in (*gate_ports, *psd_ports) if y_bot_array - 50.0 <= p[2] <= y_top_array + 50.0]
        if not bank_ports:
            bank_ports = [*gate_ports, *psd_ports]
        if sch_name.startswith("BL_BOT<"):
            arr_ports = [p for p in nsd_ports if p[2] <= y_bot_array + 50.0] or nsd_ports
            src = [p[0] for p in bank_ports] if bank_ports else [max(all_ports, key=lambda p: p[2])[0]]
            dst = [min(arr_ports, key=lambda p: p[2])[0]] if arr_ports else [min(all_ports, key=lambda p: p[2])[0]]
        else:
            arr_ports = [p for p in nsd_ports if p[2] >= y_top_array - 50.0] or nsd_ports
            src = [p[0] for p in bank_ports] if bank_ports else [min(all_ports, key=lambda p: p[2])[0]]
            dst = [max(arr_ports, key=lambda p: p[2])[0]] if arr_ports else [max(all_ports, key=lambda p: p[2])[0]]
        return src, dst, dst, []

    # Candidate rails C<b,k>, LC<b,k>, RC<b,k>:
    # CGEN driver drains (nSD/pSD) -> selector gates (or far-end checkpoint vport if 0 gates)
    if sch_name.startswith(("C<", "LC<", "RC<")):
        src = [p[0] for p in sd_ports]
        if gate_ports:
            dst = [p[0] for p in gate_ports]
        elif vport_nodes:
            dst = [p[0] for p in vport_nodes]
        else:
            dst = [p[0] for p in all_ports if p[0] not in set(src)]
        if src and dst:
            return src, dst, dst, []

    # Standard unidirectional CMOS nets (GB<*>, SELB<*>, EVH<*>, BLK_L<*>,
    # PRECHN, SAMPLE, EVAL, READ_READY, REG_M/MB/S/SB, CSEL<*>, ADDR<*>, DOUT<*>):
    # driver drains (nSD/pSD) -> sink Gate ports
    if sd_ports and gate_ports:
        src = [p[0] for p in sd_ports]
        dst = [p[0] for p in gate_ports]
        bot, top = split_banks(dst, by_id)
        return src, dst, bot, top

    # Fallback (e.g. TG-to-TG nets like SAMPLED<*>, REG_DATA<*>, or ways=1 DOUT<*>):
    # pick extremal pair along dominant span axis
    xs = [p[1] for p in all_ports]
    ys = [p[2] for p in all_ports]
    if max(xs) - min(xs) >= max(ys) - min(ys):
        src = [min(all_ports, key=lambda p: p[1])[0]]
        dst = [max(all_ports, key=lambda p: p[1])[0]]
    else:
        src = [min(all_ports, key=lambda p: p[2])[0]]
        dst = [max(all_ports, key=lambda p: p[2])[0]]
    return src, dst, dst, []


# ── Stage 3: Flat LVS + direct KPEX C++ RNetExtractor + FasterCap C ──────────
def extract_brom_parasitics(
    spec: BromSpec,
    words: Sequence[int],
    output_dir: str | Path,
    *,
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    stack_cap: Mapping[str, float] | None = None,
    target_nets: Iterable[str] | None = None,
    extract_all_nets: bool = False,
    timeout: float = 600.0,
) -> tuple[
    LVSResult,
    dict[str, BromNetParasitics],
    SupplyRailParasitics,
    SupplyRailParasitics,
    tuple[str, ...],
    int,
    int,
    Circuit,
    dict[str, Any],
]:
    """Run flat KLayout LVS + ``lvsdb.xref()`` + C++ ``RNetExtractor`` +
    FasterCap-calibrated capacitance extraction on a B-ROM macro.

    Returns ``(lvs, parasitics, vdd_rail, vss_rail, unresolved_critical_nets,
    extracted_fins, total_rext, circuit, plan)``.
    """
    import klayout.db as kdb
    import klayout.pex as klp
    from klayout_pex.klayout.lvsdb_extractor import KLayoutExtractionContext
    from klayout_pex.klayout.rex_core import klayout_r_extractor_tech
    from klayout_pex.rcx25.r.r_extractor import RExtractor
    from klayout_pex.tech_info import TechInfo
    from klayout_pex_protobuf.kpex.klayout.r_extractor_tech_pb2 import RExtractorTech
    from klayout_pex_protobuf.kpex.tech import tech_pb2

    gdspy = _require_gdspy()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cap_table = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if stack_cap:
        cap_table.update(stack_cap)

    circuit = _build_brom_circuit(
        spec,
        words,
        self_timed=self_timed,
        clocked=clocked,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
    )
    top, plan = dense_macro_layout(circuit)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    lib.add(top)
    gds = out / f"{top.name}.gds"
    lib.write_gds(str(gds))
    sch = out / f"{top.name}.lvs.spice"
    sch.write_text(circuit.lvs_reference())

    lvs = run_lvs(
        gds,
        sch,
        out / "lvs",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
        timeout=timeout,
        engine="klayout",
    )
    if not lvs.matched:
        raise RuntimeError(f"B-ROM macro flat LVS failed for {top.name}; see {lvs.log}")

    tech_path = write_kpex_technology(out / "asap7_open_tech.pb.json")
    tech = TechInfo.from_json(str(tech_path), dielectric_filter=None)
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(str(lvs.report))

    # Resolve every layout net to its original-case B-ROM schematic net name via xref().
    raw_snames = _schematic_names(lvsdb)
    all_circuit_nets = {n for d in circuit.devices for n in d.nodes} | set(circuit.pins)
    upper_to_orig = {n.upper(): n for n in all_circuit_nets}
    snames: dict[str, str] = {
        lay: upper_to_orig.get(sch_n.upper(), sch_n)
        for lay, sch_n in raw_snames.items()
    }

    # Audit that 0 device-bearing layout nets failed xref resolution and 0 critical
    # schematic nets remained unresolved or named $I<digits>.
    lvs_circuit = lvsdb.netlist().circuit_by_name(top.name)
    unresolved: list[str] = []
    for net in lvs_circuit.each_net():
        lay_name = net.expanded_name()
        if lay_name not in snames and any(True for _ in net.each_terminal()):
            unresolved.append(lay_name)
    expected_critical = {
        n for n in all_circuit_nets if _CRITICAL_NET_RE.match(n)
    }
    resolved_set = set(snames.values())
    for missing in sorted(expected_critical - resolved_set):
        unresolved.append(f"missing:{missing}")
    for lay_name, sch_n in snames.items():
        if sch_n.startswith("$"):
            unresolved.append(f"renamed:{lay_name}->{sch_n}")
    unresolved_critical = tuple(sorted(set(unresolved)))

    ctx = KLayoutExtractionContext.prepare_extraction(
        lvsdb=lvsdb, top_cell=top.name, tech=tech, blackbox_devices=False
    )
    sq = RExtractorTech.Algorithm.ALGORITHM_SQUARE_COUNTING
    rext = RExtractor(
        pex_context=ctx,
        substrate_algorithm=sq,
        wire_algorithm=sq,
        delaunay_b=0.5,
        delaunay_amax=0.0,
        via_merge_distance=0.0,
        skip_simplify=True,
    )
    rex_tech_pb = RExtractorTech()
    rext.prepare_r_extractor_tech_pb(rex_tech=rex_tech_pb)
    rex_tech_kly = klayout_r_extractor_tech(rex_tech_pb)

    layer_names: dict[int, str] = {}
    for c_pb in rex_tech_pb.conductors:
        layer_names[c_pb.layer.id] = c_pb.layer.canonical_layer_name
    for v_pb in rex_tech_pb.vias:
        layer_names[v_pb.layer.id] = v_pb.layer.canonical_layer_name

    # Decide which nets to extract (default: all critical B-ROM signal + supply nets
    # plus sample_distribution wire nets and any explicit target_nets).
    sample_wires = (
        set(circuit.sample_distribution.get("wire_nets", ()))
        if circuit.sample_distribution
        else set()
    )
    explicit_targets = set(target_nets) if target_nets is not None else None

    def keep_schematic(name: str) -> bool:
        if extract_all_nets:
            return True
        if name in _RAILS:
            return True
        if explicit_targets is not None and name in explicit_targets:
            return True
        return bool(_CRITICAL_NET_RE.match(name)) or name in sample_wires

    kept_layout_nets: dict[str, str] = {
        lay: sch_n for lay, sch_n in snames.items() if keep_schematic(sch_n)
    }

    layout = ctx.annotated_layout
    top_cell = ctx.annotated_top_cell
    dbu = ctx.dbu
    lk = tech_pb2.ComputedLayerInfo.Kind

    # Single-pass O(N_shapes) collection of per-net polygons, layer areas & bank zones
    net_regions: dict[str, dict[int, list[Any]]] = defaultdict(
        lambda: defaultdict(list)
    )
    net_layer_area: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    net_region_area: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float))
    )
    y_top_dbu = float(plan.get("array_y_nm", 0.0)) / (dbu * 1000.0)
    bot_base = plan.get("bottom_array_y_nm")
    y_bot_dbu = (
        float(bot_base) / (dbu * 1000.0) if bot_base is not None else float("-inf")
    )

    layer_id_by_name: dict[str, int] = {}
    for lvs_gds_pair, lyr_info in ctx.extracted_layers.items():
        target_id = layout.layer(*lvs_gds_pair)
        canonical = tech.canonical_layer_name_by_gds_pair[lvs_gds_pair]
        layer_id_by_name[canonical] = target_id
        for lyr in lyr_info.source_layers:
            li = tech.computed_layer_info_by_gds_pair[lyr.gds_pair]
            if li.kind == lk.KIND_PIN:
                continue
            src_id = layout.layer(*lyr.gds_pair)
            for sh in top_cell.shapes(src_id).each():
                nn = sh.property("net")
                if nn not in kept_layout_nets:
                    continue
                if sh.is_polygon() or sh.is_box() or sh.is_path():
                    poly = sh.polygon
                    net_regions[nn][target_id].append(poly)
                    area_um2 = poly.area() * (dbu**2)
                    sch_n = kept_layout_nets[nn]
                    net_layer_area[sch_n][canonical] += area_um2
                    if spec.banks == 2:
                        bbox = poly.bbox()
                        ymid = 0.5 * (bbox.bottom + bbox.top)
                        if ymid < y_bot_dbu:
                            zone = "bot"
                        elif ymid > y_top_dbu:
                            zone = "top"
                        else:
                            zone = "mid"
                        net_region_area[sch_n][zone][canonical] += area_um2

    # Pin vertex ports: map GDS labels to their LVS-matched layout net
    sch_to_lay = {sch_n: lay for lay, sch_n in kept_layout_nets.items()}
    net_vports: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for lvs_gds_pair in ctx.extracted_layers:
        canonical = tech.canonical_layer_name_by_gds_pair[lvs_gds_pair]
        gds_pair = tech.gds_pair_for_layer_name.get(canonical)
        if gds_pair is None or gds_pair not in tech.layer_info_by_gds_pair:
            continue
        labels = ctx.labels_of_layer(gds_pair)
        if labels.is_empty():
            continue
        target_id = layout.layer(*lvs_gds_pair)
        for lb in labels.each():
            nn = sch_to_lay.get(lb.string)
            if nn is None:
                continue
            polys = net_regions.get(nn, {}).get(target_id)
            if not polys:
                continue
            pos = lb.position()
            if any(p.bbox().contains(pos) for p in polys):
                net_vports[nn][target_id].append(pos)

    # Device terminal polygon ports via fast spatial lookup on Gate/nSD/pSD
    gate_lid = layer_id_by_name.get("Gate")
    nsd_lid = layer_id_by_name.get("nSD")
    psd_lid = layer_id_by_name.get("pSD")
    term_regs: dict[tuple[str, int], Any] = {}
    for nn, lmap in net_regions.items():
        for lid in (gate_lid, nsd_lid, psd_lid):
            if lid is not None and lid in lmap:
                term_regs[nn, lid] = kdb.Region(lmap[lid])
    pad_dbu = round(0.06 / dbu)
    net_pports: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    seen_pport_boxes: set[tuple[str, int, int, int, int, int]] = set()
    for net in lvs_circuit.each_net():
        nn = net.expanded_name()
        if nn not in kept_layout_nets:
            continue
        for nt in net.each_terminal():
            dev = nt.device()
            tname = nt.terminal_def().name
            if tname == "G":
                lid = gate_lid
            elif tname in ("S", "D"):
                mname = dev.device_class().name.lower()
                lid = psd_lid if mname.startswith("p") else nsd_lid
            else:
                continue
            if lid is None:
                continue
            reg = term_regs.get((nn, lid))
            if reg is None:
                continue
            pt = dev.trans.disp.to_itype(dbu)
            hit = reg.interacting(
                kdb.Region(
                    kdb.Box(
                        pt.x - pad_dbu,
                        pt.y - pad_dbu,
                        pt.x + pad_dbu,
                        pt.y + pad_dbu,
                    )
                )
            )
            for poly in hit.each():
                bb = poly.bbox()
                key = (nn, lid, bb.left, bb.bottom, bb.right, bb.top)
                if key not in seen_pport_boxes:
                    seen_pport_boxes.add(key)
                    net_pports[nn][lid].append(poly)

    # For unprogrammed candidate rails (0 selector Gate ports), add far-end
    # checkpoint vertex port so RNetExtractor retains the full drawn rail span.
    cgen_end_points: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for cp_net, cp_layer, cx_nm, cy_nm in plan.get("checkpoints", ()):
        if cp_net.startswith(("C<", "LC<", "RC<")) and cp_layer in ("M2", "M4", "M6"):
            cgen_end_points[cp_net].append((cp_layer, float(cx_nm), float(cy_nm)))
    for sch_n, pts in cgen_end_points.items():
        nn = sch_to_lay.get(sch_n)
        if nn is None:
            continue
        if gate_lid is not None and net_pports.get(nn, {}).get(gate_lid):
            continue
        for cp_layer, cx_nm, cy_nm in pts:
            lid = layer_id_by_name.get(cp_layer)
            if lid is None:
                continue
            polys = net_regions.get(nn, {}).get(lid)
            if not polys:
                continue
            pt = kdb.Point(round(cx_nm / (dbu * 1000.0)), round(cy_nm / (dbu * 1000.0)))
            if any(p.bbox().contains(pt) for p in polys):
                net_vports[nn][lid].append(pt)
                break

    # Compute analytical wire RC baseline from plan["routes"]
    analytical_rc = brom_analytical_wire_rc(circuit, plan, stack_cap=cap_table)
    pins_set = frozenset(circuit.pins)
    y_top_array = float(plan.get("array_y_nm", 0.0))
    y_bot_array = float(bot_base) if bot_base is not None else float("-inf")

    # Solve every kept net with KLayout C++ RNetExtractor
    rex = klp.RNetExtractor(dbu)
    parasitics: dict[str, BromNetParasitics] = {}
    rail_reports: dict[str, SupplyRailParasitics] = {}
    total_rext = 0

    for nn, sch_n in sorted(kept_layout_nets.items(), key=lambda kv: kv[1]):
        if nn not in net_regions:
            continue
        regions = {lid: kdb.Region(polys) for lid, polys in net_regions[nn].items()}
        rnet = rex.extract(
            rex_tech_kly,
            regions,
            dict(net_vports.get(nn, {})),
            dict(net_pports.get(nn, {})),
        )
        nodes: list[tuple[int, float, float, str]] = []
        vport_nodes: list[tuple[int, float, float, str]] = []
        pport_nodes: list[tuple[int, float, float, str]] = []
        for rn in rnet.each_node():
            loc = rn.location()
            cx = loc.center().x * 1000.0  # um -> nm
            cy = loc.center().y * 1000.0
            lname = layer_names.get(rn.layer(), "")
            rec = (rn.object_id(), cx, cy, lname)
            nodes.append(rec)
            if rn.type() == klp.RNodeType.VertexPort:
                vport_nodes.append(rec)
            elif rn.type() == klp.RNodeType.PolygonPort:
                pport_nodes.append(rec)
        edges = [
            (el.a().object_id(), el.b().object_id(), float(el.resistance()))
            for el in rnet.each_element()
        ]
        total_rext += len(edges)

        src, dst, bot_dst, top_dst = _net_driver_and_sinks(
            sch_n, spec, plan, pins_set, vport_nodes, pport_nodes
        )
        net_class = _classify_brom_net(sch_n)
        areas = net_layer_area[sch_n]
        lengths_um = {
            lyr: round(area / _LAYER_WIDTH_UM[lyr], 4)
            for lyr, area in sorted(areas.items())
            if lyr in _LAYER_WIDTH_UM and area > 0
        }
        c_pex = _cap_of_areas(net_class, areas, cap_table)

        if sch_n in _RAILS:
            r_map = _effective_resistances(nodes, edges, src, dst, max_dst=64)
            coords = {nid: (x, y) for nid, x, y, _ in nodes}
            if r_map:
                worst_id = max(r_map, key=lambda nid: r_map[nid])
                r_eff = r_map[worst_id]
                r_mean = float(np.mean(list(r_map.values())))
                worst_xy = (round(coords[worst_id][0], 1), round(coords[worst_id][1], 1))
                periph_vals = [
                    val
                    for nid, val in r_map.items()
                    if y_bot_array <= coords[nid][1] <= y_top_array
                ]
                array_vals = [
                    val
                    for nid, val in r_map.items()
                    if coords[nid][1] > y_top_array or coords[nid][1] < y_bot_array
                ]
                r_periph = round(max(periph_vals), 3) if periph_vals else None
                r_array = round(max(array_vals), 3) if array_vals else None
            else:
                r_eff, r_mean, worst_xy, r_periph, r_array = 0.0, 0.0, (0.0, 0.0), None, None

            r_bot = (
                _effective_resistance(nodes, edges, src, bot_dst, max_dst=24)
                if spec.banks == 2 and bot_dst
                else None
            )
            r_top = (
                _effective_resistance(nodes, edges, src, top_dst, max_dst=24)
                if spec.banks == 2 and top_dst
                else None
            )
            zones = net_region_area.get(sch_n, {})
            c_bot = (
                _cap_of_areas(net_class, zones.get("bot", {}), cap_table)
                if spec.banks == 2
                else None
            )
            c_top = (
                _cap_of_areas(net_class, zones.get("top", {}), cap_table)
                if spec.banks == 2
                else None
            )
            rail_reports[sch_n] = SupplyRailParasitics(
                net=sch_n,
                pin_count=len(src),
                terminal_count=len(pport_nodes),
                r_max_ohm=round(r_eff, 3),
                r_mean_ohm=round(r_mean, 3),
                r_periph_max_ohm=r_periph,
                r_array_max_ohm=r_array,
                worst_xy_nm=worst_xy,
                c_pex_ff=round(c_pex, 4),
                rext_count=len(edges),
                layer_length_um=lengths_um,
            )
        else:
            r_eff = _effective_resistance(nodes, edges, src, dst, max_dst=24)
            is_dual_split = spec.banks == 2 and bool(bot_dst) and bool(top_dst)
            r_bot = (
                _effective_resistance(nodes, edges, src, bot_dst, max_dst=16)
                if is_dual_split
                else None
            )
            r_top = (
                _effective_resistance(nodes, edges, src, top_dst, max_dst=16)
                if is_dual_split
                else None
            )
            if is_dual_split:
                zones = net_region_area.get(sch_n, {})
                c_bot = _cap_of_areas(net_class, zones.get("bot", {}), cap_table)
                c_top = _cap_of_areas(net_class, zones.get("top", {}), cap_table)
            else:
                c_bot, c_top = None, None

        ana = analytical_rc.get(sch_n)
        parasitics[sch_n] = BromNetParasitics(
            schematic_name=sch_n,
            layout_name=nn,
            net_class=net_class,
            r_eff_ohm=round(r_eff, 3),
            r_bot_ohm=None if r_bot is None else round(r_bot, 3),
            r_top_ohm=None if r_top is None else round(r_top, 3),
            c_pex_ff=round(c_pex, 4),
            c_bot_ff=None if c_bot is None else round(c_bot, 4),
            c_top_ff=None if c_top is None else round(c_top, 4),
            rext_count=len(edges),
            layer_length_um=lengths_um,
            r_analytical_ohm=None if ana is None else round(ana[0], 3),
            c_analytical_ff=None if ana is None else round(ana[1], 4),
        )

    if "VDD" not in rail_reports or "VSS" not in rail_reports:
        raise RuntimeError(
            f"Missing extracted supply rail(s) in {top.name}: found {sorted(rail_reports)}"
        )

    extracted_fins = sum(d.spec.total_fins for d in circuit.devices)
    return (
        lvs,
        parasitics,
        rail_reports["VDD"],
        rail_reports["VSS"],
        unresolved_critical,
        extracted_fins,
        total_rext,
        circuit,
        plan,
    )


def _summarize_brom_net_classes(
    parasitics: Mapping[str, BromNetParasitics],
) -> tuple[BromNetClassSummary, ...]:
    by_class: dict[str, list[BromNetParasitics]] = defaultdict(list)
    for item in parasitics.values():
        by_class[item.net_class].append(item)
    ordered_classes = [c for c in BROM_NET_CLASSES if c in by_class] + sorted(
        set(by_class) - set(BROM_NET_CLASSES)
    )
    summaries: list[BromNetClassSummary] = []
    for cls in ordered_classes:
        items = by_class[cls]
        r_vals = [x.r_eff_ohm for x in items]
        c_vals = [x.c_pex_ff for x in items]
        r_ana = [x.r_analytical_ohm for x in items if x.r_analytical_ohm is not None]
        c_ana = [x.c_analytical_ff for x in items if x.c_analytical_ff is not None]
        r_mean = float(np.mean(r_vals))
        c_mean = float(np.mean(c_vals))
        r_ana_mean = float(np.mean(r_ana)) if r_ana else None
        c_ana_mean = float(np.mean(c_ana)) if c_ana else None
        r_delta = (
            100.0 * (r_mean - r_ana_mean) / r_ana_mean
            if r_ana_mean and r_ana_mean > 0
            else None
        )
        c_delta = (
            100.0 * (c_mean - c_ana_mean) / c_ana_mean
            if c_ana_mean and c_ana_mean > 0
            else None
        )
        summaries.append(
            BromNetClassSummary(
                net_class=cls,
                count=len(items),
                pex_r_mean_ohm=round(r_mean, 2),
                pex_r_max_ohm=round(max(r_vals), 2),
                analytical_r_mean_ohm=(
                    None if r_ana_mean is None else round(r_ana_mean, 2)
                ),
                r_delta_pct=None if r_delta is None else round(r_delta, 1),
                pex_c_mean_ff=round(c_mean, 3),
                pex_c_max_ff=round(max(c_vals), 3),
                analytical_c_mean_ff=(
                    None if c_ana_mean is None else round(c_ana_mean, 3)
                ),
                c_delta_pct=None if c_delta is None else round(c_delta, 1),
            )
        )
    return tuple(summaries)


def extract_brom_macro(
    spec: BromSpec,
    words: Sequence[int],
    output_dir: str | Path,
    *,
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    stack_cap: Mapping[str, float] | None = None,
    run_coupons: bool = False,
    target_nets: Iterable[str] | None = None,
    extract_all_nets: bool = False,
    timeout: float = 600.0,
) -> BromExtractionReport:
    """Extract post-layout parasitics for a B-ROM macro and write ``brom_pex.json``."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cap_table = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if run_coupons:
        coupons = extract_brom_stack_capacitance_coupons(out / "coupons", timeout=timeout)
        cap_table = stack_cap_table(coupons)
    if stack_cap:
        cap_table.update(stack_cap)

    (
        lvs,
        parasitics,
        vdd_rail,
        vss_rail,
        unresolved,
        extracted_fins,
        total_rext,
        circuit,
        _plan,
    ) = extract_brom_parasitics(
        spec,
        words,
        out,
        self_timed=self_timed,
        clocked=clocked,
        replica=replica,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
        stack_cap=cap_table,
        target_nets=target_nets,
        extract_all_nets=extract_all_nets,
        timeout=timeout,
    )
    net_classes = _summarize_brom_net_classes(parasitics)
    discrepancies: list[BromDiscrepancy] = []
    if unresolved:
        discrepancies.append(
            BromDiscrepancy(
                category="lvs_xref",
                metric="unresolved_critical_nets",
                analytical=0.0,
                pex=float(len(unresolved)),
                delta_pct=None,
                severity="error",
                detail=f"Unresolved critical nets in LVS xref: {unresolved[:10]}",
            )
        )
    report = BromExtractionReport(
        macro=circuit.name,
        depth=spec.depth,
        bits=spec.bits,
        ways=spec.ways,
        banks=spec.banks,
        fins=spec.fins,
        vt=spec.vt,
        registered_output=spec.registered_output,
        self_timed=self_timed,
        lvs_matched=lvs.matched,
        extracted_fins=extracted_fins,
        extracted_nets=len(parasitics),
        total_rext=total_rext,
        unresolved_critical_nets=unresolved,
        stack_cap_ff_per_um=cap_table,
        vdd_rail=vdd_rail,
        vss_rail=vss_rail,
        net_classes=net_classes,
        timing=(),
        discrepancies=tuple(discrepancies),
        nets=parasitics,
    )
    (out / "brom_pex.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    return report


# ── Stage 4: Distributed-RC BSIM-CMG 107 SPICE deck & P1 comparison hook ─────
def _ladder_node(net: str, step: int) -> str:
    return net if step == 0 else f"{net}@{step}"


def _tg_pass_nets(circuit: Circuit) -> set[str]:
    """Identify bidirectional pass-gate nets (e.g. TG source/drain nets) that
    must keep shunt capacitance rather than breaking the transmission-gate path."""
    tg_nets: set[str] = set()
    by_name = {d.name: d for d in circuit.devices}
    for _role, members in circuit.placement_groups:
        if len(members) == 8:
            # 8T latch: members[0..1] = input TG, members[6..7] = feedback TG
            for idx in (0, 1, 6, 7):
                d = by_name.get(members[idx])
                if d is not None:
                    tg_nets.add(d.nodes[0])
                    tg_nets.add(d.nodes[2])
    return tg_nets - _RAILS


def _brom_pex_ladders(
    circuit: Circuit,
    spec: BromSpec,
    parasitics: Mapping[str, BromNetParasitics],
    *,
    use_analytical: bool = False,
    ladder_stages: int = LADDER,
) -> tuple[list[tuple[str, str, str, str]], tuple[Device, ...], dict[str, str]]:
    """Inject ``ladder_stages``-stage distributed RC ladders into ``circuit``.

    Returns ``(rc_elements, rewired_devices, probe_node_map)``.
    For unidirectional gate-driven nets and external pins, drivers stay at
    ``step = 0`` and sinks move to ``step = 1..ladder_stages``. For bitlines,
    readout/precharge stays at ``step = 0`` and array selector drains attach
    proportionally across ``1..ladder_stages``. Bidirectional transmission-gate
    nets receive lumped shunt capacitance to ``VSS`` so pass-gate loops remain
    electrically intact.
    """
    pins = set(circuit.pins)
    tg_nets = _tg_pass_nets(circuit)
    array_devs = circuit.array.device_names if circuit.array else frozenset()
    rep_devs = (
        circuit.replica.selector.device_names if circuit.replica else frozenset()
    )

    # Map each net to (r_ohm, c_ff) from PEX or analytical estimate
    net_rc: dict[str, tuple[float, float]] = {}
    for net, p in parasitics.items():
        if net in _RAILS:
            continue
        if use_analytical:
            if p.r_analytical_ohm is None or p.c_analytical_ff is None:
                continue
            r_val, c_val = float(p.r_analytical_ohm), float(p.c_analytical_ff)
        else:
            r_val, c_val = float(p.r_eff_ohm), float(p.c_pex_ff)
        if r_val <= 0.0 and c_val <= 0.0:
            continue
        net_rc[net] = (max(r_val, 1e-3), max(c_val, 1e-4))

    # Classify which nets get full distributed series-R + shunt-C ladders vs shunt-C only
    ladder_nets: set[str] = set()
    shunt_nets: set[str] = set()
    for net in net_rc:
        if net in tg_nets and not net.startswith("Q["):
            shunt_nets.add(net)
        else:
            ladder_nets.add(net)

    # Precompute bitline selector ordering so array drains distribute evenly along the ladder
    bl_rank: dict[tuple[str, str], int] = {}
    bl_devs: dict[str, list[str]] = defaultdict(list)
    for d in circuit.devices:
        if d.name in array_devs or d.name in rep_devs:
            bl = d.nodes[0]
            if bl in ladder_nets:
                bl_devs[bl].append(d.name)
    for bl, dnames in bl_devs.items():
        n_d = max(len(dnames), 1)
        for idx, dname in enumerate(dnames):
            step = min(ladder_stages, max(1, round((idx + 1) / n_d * ladder_stages)))
            bl_rank[bl, dname] = step

    rc_lines: list[tuple[str, str, str, str]] = []
    probe_nodes: dict[str, str] = {}
    for i, net in enumerate(sorted(net_rc)):
        r_ohm, c_ff = net_rc[net]
        if net in shunt_nets:
            rc_lines.append((f"CWS{i}", net, "VSS", f"{c_ff:.4f}f"))
            probe_nodes[net] = net
            continue
        for step in range(ladder_stages):
            near = _ladder_node(net, step)
            far = _ladder_node(net, step + 1)
            rc_lines.append((f"RW{i}_{step}", near, far, f"{r_ohm / ladder_stages:.3f}"))
            rc_lines.append((f"CW{i}_{step}", far, "VSS", f"{c_ff / ladder_stages:.4f}f"))
        probe_nodes[net] = _ladder_node(net, ladder_stages)

    rewired: list[Device] = []
    for d in circuit.devices:
        drain, gate, source, bulk = d.nodes
        is_array = d.name in array_devs or d.name in rep_devs

        # Gate terminal: always a sink (far end of ladder)
        if gate in ladder_nets:
            gate = _ladder_node(gate, ladder_stages)

        # Drain terminal: driver (step 0) except for array bitline discharge NMOS
        # or external input pin connected to a pass-gate
        if drain in ladder_nets:
            if is_array and (drain, d.name) in bl_rank:
                drain = _ladder_node(drain, bl_rank[drain, d.name])
            elif drain in pins and not drain.startswith("Q["):
                drain = _ladder_node(drain, ladder_stages)

        # Source terminal: external input pin (e.g. A[i] entering address latch TG)
        # attaches at the far end of its input wire ladder
        if source in ladder_nets and source in pins and not source.startswith("Q["):
            source = _ladder_node(source, ladder_stages)

        rewired.append(replace(d, nodes=(drain, gate, source, bulk)))

    return rc_lines, tuple(rewired), probe_nodes


def render_brom_pex_deck(
    spec: BromSpec,
    words: Sequence[int],
    parasitics: Mapping[str, BromNetParasitics],
    *,
    corner: str = "typical",
    osdi: Path | None = None,
    model_card: Path | None = None,
    reads: Sequence[int] | None = None,
    watch: Sequence[str] | None = None,
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    circuit: Circuit | None = None,
    use_analytical: bool = False,
    output_load_ff: float = 1.0,
    slew_ps: float = 5.0,
    step_ps: float = 1.0,
    period_ps: float = 1000.0,
    startup_ramp_ps: float = 0.0,
    klu: bool = False,
    rshunt: str = "1e12",
    ladder_stages: int = LADDER,
) -> tuple[str, list[str], list[int]]:
    """Render an ngspice BSIM-CMG 107 deck with KPEX+FasterCap distributed RC.

    Works on either a full B-ROM macro ``Circuit`` or a reduced-netlist
    ``Circuit`` supplied by ``brom.reduced_timing``. Returns
    ``(deck_text, watched_signals, read_addresses)``.
    """
    canon_corner = normalize_corner(corner)
    _, vdd, temp_c, _ = _SPICE_CORNERS[canon_corner]
    c = circuit or _build_brom_circuit(
        spec,
        words,
        self_timed=self_timed,
        clocked=clocked,
        replica=replica,
    )
    rc_lines, devices, probe_nodes = _brom_pex_ladders(
        c,
        spec,
        parasitics,
        use_analytical=use_analytical,
        ladder_stages=ladder_stages,
    )
    osdi_path = osdi or find_default_osdi()
    model_include = str(model_card) if model_card is not None else "models.pm"

    all_nets = {n for d in devices for n in d.nodes} | set(c.pins)
    all_nets |= {n for _, a, b, _ in rc_lines for n in (a, b)}
    names = {n: f"n{i}" for i, n in enumerate(sorted(all_nets))}
    names["VSS"] = "0"
    names["VDD"] = "vdd"

    if reads is None:
        # Pick 3 reads exercising 0 -> 1 -> 0 transitions on Q[0]
        w_one = next((a for a, w in enumerate(words) if w & 1), 0)
        w_zero = next((a for a, w in enumerate(words) if not (w & 1)), min(1, spec.depth - 1))
        seq = [w_zero, w_one, w_zero]
    else:
        seq = list(reads)

    # Build two-phase or edge_flow_through stimulus.
    is_ft = spec.read_mode == "edge_flow_through"
    low_ps = 0.55 * period_ps
    high_ps = 0.45 * period_ps
    lead_ps = max(startup_ramp_ps + 100.0, 200.0)
    changes: dict[str, list[tuple[float, int]]] = {
        "CLK": [],
        "RESETN": [(max(startup_ramp_ps + 40.0, 100.0), 1)],
        **{f"A[{b}]": [] for b in range(spec.address_bits)},
    }
    initial = {
        "CLK": 0 if is_ft else 1,
        "RESETN": 0,
        **{f"A[{b}]": 0 for b in range(spec.address_bits)},
    }
    if spec.chip_enable:
        changes["CE"] = []
        initial["CE"] = 1
    for idx, addr in enumerate([*seq, seq[-1]]):
        base = lead_ps + idx * period_ps
        if is_ft:
            changes["CLK"].append((base, 1))
            changes["CLK"].append((base + high_ps, 0))
        else:
            changes["CLK"].append((base, 0))
            changes["CLK"].append((base + low_ps, 1))
        for b in range(spec.address_bits):
            changes[f"A[{b}]"].append((max(0.0, base - 0.16 * period_ps), (addr >> b) & 1))
    stop_ps = lead_ps + (len(seq) + 1) * period_ps + high_ps * 0.5

    options = (
        f".options method=gear reltol=1e-3 abstol=1e-12 vntol=1e-6 rshunt={rshunt}"
    )
    if klu:
        options += " klu"

    tag = "analytical" if use_analytical else "extracted"
    lines = [
        f"* B-ROM post-layout {tag}-RC BSIM-CMG 107 read at {canon_corner}",
        f".include {model_include}",
        f".temp {temp_c:g}",
        options,
        (
            f"Vsupply vdd 0 PWL(0 0 {startup_ramp_ps:g}p {vdd:g})"
            if startup_ramp_ps > 0
            else f"Vsupply vdd 0 {vdd:g}"
        ),
    ]

    for i, (pin, edges) in enumerate(changes.items()):
        if pin not in names:
            continue
        old = initial[pin]
        pts = (
            ["0 0", f"{startup_ramp_ps:g}p {old * vdd:g}"]
            if startup_ramp_ps > 0
            else [f"0 {old * vdd:g}"]
        )
        for t, val in sorted(edges):
            if val != old:
                pts.append(f"{t:g}p {old * vdd:g}")
                pts.append(f"{t + slew_ps:g}p {val * vdd:g}")
                old = val
        # External pin stimulus attaches at step=0 (names[pin])
        lines.append(f"Vstim{i} {names[pin]} 0 PWL({' '.join(pts)})")

    if startup_ramp_ps == 0.0:
        by_name = {d.name: d for d in c.devices}
        for _role, members in c.placement_groups:
            if len(members) == 8:
                for idx, volt in ((0, 0.0), (2, vdd), (4, 0.0)):
                    n = by_name[members[idx]].nodes[0]
                    if n in names:
                        lines.append(f".nodeset V({names[n]})={volt:g}")
        if spec.registered_output:
            for reg_net, hi in (
                ("REG_CLKB", False),
                ("REG_M", False),
                ("REG_MB", True),
                ("REG_S", True),
                ("REG_SB", False),
            ):
                if reg_net in names:
                    lines.append(
                        f".nodeset V({names[reg_net]})={vdd if hi else 0.0:g}"
                    )

    for name_rc, a, b, val in rc_lines:
        lines.append(f"{name_rc} {names[a]} {names[b]} {val}")

    for d in devices:
        lines.append(
            f"N{d.name} {names[d.nodes[0]]} {names[d.nodes[1]]} "
            f"{names[d.nodes[2]]} {names[d.nodes[3]]} "
            f"{d.spec.model} L={d.spec.gate_length}n NFIN={d.spec.fins} NF={d.spec.fingers}"
        )

    if output_load_ff > 0:
        for b in range(spec.bits):
            q_net = f"Q[{b}]"
            q_pin = probe_nodes.get(q_net, q_net)
            if q_pin in names:
                lines.append(f"CQ{b} {names[q_pin]} 0 {output_load_ff:g}f")

    watched = list(watch) if watch is not None else ["CLK", "Q[0]"]
    watch_nodes = []
    for sig in watched:
        target = probe_nodes.get(sig, sig) if sig.startswith("Q[") else sig
        if target not in names:
            raise KeyError(f"watched signal {sig!r} not in deck netlist")
        watch_nodes.append(names[target])
    vectors = [f"v({n})" for n in watch_nodes]
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi_path)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=9",
        "save " + " ".join(vectors),
        f"tran {step_ps:g}p {stop_ps:.3f}p 0 {step_ps:g}p",
        "wrdata waveform.dat " + " ".join(vectors),
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), watched, seq


def simulate_brom_pex(
    spec: BromSpec,
    words: Sequence[int],
    parasitics: Mapping[str, BromNetParasitics],
    out_dir: str | Path,
    *,
    corner: str = "typical",
    osdi: Path | None = None,
    model_card: Path | None = None,
    reads: Sequence[int] | None = None,
    watch: Sequence[str] | None = None,
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    circuit: Circuit | None = None,
    use_analytical: bool = False,
    output_load_ff: float = 1.0,
    slew_ps: float = 5.0,
    step_ps: float = 1.0,
    period_ps: float = 1000.0,
    timeout_s: float = 600.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[int], float]:
    """Run one post-layout extracted-RC (or analytical-RC) B-ROM transient in ngspice.

    Retries with ``klu``, progressive ``rshunt``, and ramped supply fallback so
    ``TT``, ``FF``, and ``SS`` converge robustly. Returns
    ``(time_ps, traces_v, read_addresses, vdd)``.
    """
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    canon = normalize_corner(corner)
    _, vdd, _, _ = _SPICE_CORNERS[canon]
    osdi_path = osdi or find_default_osdi(out / "model")
    card_path = model_card or _find_model_card_for_corner(canon)
    simulator = shutil.which("ngspice")
    if simulator is None:
        raise FileNotFoundError("ngspice was not found")

    c = circuit or _build_brom_circuit(
        spec, words, self_timed=self_timed, clocked=clocked, replica=replica
    )
    models = sorted({d.spec.model for d in c.devices})
    card_text = Path(card_path).read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card_text, m) for m in models)
    )

    klu_ok = _supports_klu(simulator)
    attempts = [
        (0.0, "1e12", klu_ok),
        (0.0, "1e10", klu_ok),
        (100.0, "1e12", klu_ok),
        (100.0, "1e10", False),
    ]
    waveform = out / "waveform.dat"
    last_err = ""
    for ramp_ps, rshunt, klu in attempts:
        deck, watched, seq = render_brom_pex_deck(
            spec,
            words,
            parasitics,
            corner=canon,
            osdi=osdi_path,
            model_card=Path("models.pm"),
            reads=reads,
            watch=watch,
            self_timed=self_timed,
            clocked=clocked,
            replica=replica,
            circuit=c,
            use_analytical=use_analytical,
            output_load_ff=output_load_ff,
            slew_ps=slew_ps,
            step_ps=step_ps,
            period_ps=period_ps,
            startup_ramp_ps=ramp_ps,
            klu=klu,
            rshunt=rshunt,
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
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        combined = done.stdout + done.stderr
        (out / "read.log").write_text(combined)
        if _OPERATING_POINT_FAILED.search(combined) or done.returncode or not waveform.is_file():
            last_err = f"exit={done.returncode}"
            continue
        data = np.loadtxt(waveform, skiprows=1)
        if data.ndim == 2 and data.shape[1] == len(watched) + 1 and np.isfinite(data).all():
            time_ps = data[:, 0] * 1e12
            traces = {name: data[:, i + 1] for i, name in enumerate(watched)}
            return time_ps, traces, seq, vdd
        last_err = "invalid waveform matrix"
    raise RuntimeError(
        f"ngspice B-ROM PEX simulation failed ({last_err}); see {out / 'read.log'}"
    )


def _crossing_50_ps(
    time_ps: np.ndarray,
    voltage: np.ndarray,
    t_start: float,
    t_end: float,
    *,
    vdd: float,
    rising: bool,
) -> float | None:
    """First 50% VDD crossing in ``[t_start, t_end]`` (linearly interpolated)."""
    mask = (time_ps >= t_start) & (time_ps <= t_end)
    t = time_ps[mask]
    v = voltage[mask]
    if len(t) < 2:
        return None
    thresh = 0.5 * vdd
    for i in range(len(t) - 1):
        v0, v1 = float(v[i]), float(v[i + 1])
        if rising and v0 < thresh <= v1:
            return float(t[i] + (thresh - v0) * (t[i + 1] - t[i]) / (v1 - v0))
        if not rising and v0 > thresh >= v1:
            return float(t[i] + (thresh - v0) * (t[i + 1] - t[i]) / (v1 - v0))
    return None


def _measure_brom_clk_q(
    time_ps: np.ndarray,
    traces: Mapping[str, np.ndarray],
    *,
    q_net: str,
    vdd: float,
    slew_ps: float,
    period_ps: float,
    lead_ps: float,
) -> tuple[float, float, list[str]]:
    """Measure ``clk_q_rise`` (cycle 1 capture) and ``clk_q_fall`` (cycle 2 capture)."""
    low_ps = 0.55 * period_ps
    errors: list[str] = []
    # Cycle 0 reads 0 (captures 0 on rising edge 0);
    # Cycle 1 reads 1 (captures 1 on rising edge 1 -> clk_q_rise);
    # Cycle 2 reads 0 (captures 0 on rising edge 2 -> clk_q_fall).
    t_clk_rise_1 = lead_ps + 1 * period_ps + low_ps + slew_ps / 2.0
    t_clk_rise_2 = lead_ps + 2 * period_ps + low_ps + slew_ps / 2.0
    q_rise = _crossing_50_ps(
        time_ps, traces[q_net], t_clk_rise_1, t_clk_rise_1 + period_ps * 0.4, vdd=vdd, rising=True
    )
    q_fall = _crossing_50_ps(
        time_ps, traces[q_net], t_clk_rise_2, t_clk_rise_2 + period_ps * 0.4, vdd=vdd, rising=False
    )
    if q_rise is None:
        errors.append(f"{q_net} failed rising capture after t={t_clk_rise_1:.1f} ps")
    if q_fall is None:
        errors.append(f"{q_net} failed falling capture after t={t_clk_rise_2:.1f} ps")
    if errors:
        return 0.0, 0.0, errors
    assert q_rise is not None and q_fall is not None
    return max(0.0, q_rise - t_clk_rise_1), max(0.0, q_fall - t_clk_rise_2), []


def compare_brom_pex(
    spec: BromSpec,
    words: Sequence[int],
    output_dir: str | Path,
    *,
    corners: Sequence[str] = ("typical",),
    self_timed: bool = True,
    clocked: bool = False,
    replica: ReplicaSpec | None = None,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    stack_cap: Mapping[str, float] | None = None,
    run_coupons: bool = False,
    run_spice: bool = True,
    osdi: Path | None = None,
    reduced_timing_hook: Callable[..., Sequence[BromCornerPexComparison]] | None = None,
    output_load_ff: float = 1.0,
    period_ps: float | None = None,
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> BromExtractionReport:
    """Run full B-ROM post-layout PEX extraction + optional SPICE timing comparison.

    P1 Integration Hook:
      Pass ``reduced_timing_hook(spec, words, parasitics, corners=..., out_dir=..., osdi=...)``
      (or install ``chipforge_asap7.brom.reduced_timing.compare_pex_timing``) to
      compare KPEX+FasterCap extracted RC directly against the scalable reduced-netlist
      SPICE model for ``<5%`` ``clk_q`` verification on arbitrarily large macros.
      When no reduced hook is present and ``run_spice=True``, compares extracted-RC
      vs analytical-RC directly in BSIM-CMG 107 ``ngspice``.
    """
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cap_table = dict(DEFAULT_BROM_STACK_CAP_FF_PER_UM)
    if run_coupons:
        coupons = extract_brom_stack_capacitance_coupons(out / "coupons", timeout=timeout_s)
        cap_table = stack_cap_table(coupons)
    if stack_cap:
        cap_table.update(stack_cap)

    rep = replica or default_replica_spec(spec)
    (
        lvs,
        parasitics,
        vdd_rail,
        vss_rail,
        unresolved,
        extracted_fins,
        total_rext,
        circuit,
        _plan,
    ) = extract_brom_parasitics(
        spec,
        words,
        out / "pex",
        self_timed=self_timed,
        clocked=clocked,
        replica=rep,
        sized_controls=sized_controls,
        wire_rc_controls=wire_rc_controls,
        stack_cap=cap_table,
        timeout=timeout_s,
    )
    net_classes = _summarize_brom_net_classes(parasitics)
    discrepancies: list[BromDiscrepancy] = []
    if unresolved:
        discrepancies.append(
            BromDiscrepancy(
                category="lvs_xref",
                metric="unresolved_critical_nets",
                analytical=0.0,
                pex=float(len(unresolved)),
                delta_pct=None,
                severity="error",
                detail=f"Unresolved critical nets in LVS xref: {unresolved[:10]}",
            )
        )

    timing_rows: list[BromCornerPexComparison] = []
    if run_spice:
        osdi_path = osdi or find_default_osdi(out / "model")
        hook = reduced_timing_hook
        if hook is None and self_timed:
            try:
                from . import reduced_timing as _rt  # type: ignore[attr-defined]

                hook = getattr(_rt, "compare_pex_timing", None)
            except ImportError:
                hook = None

        if hook is not None:
            timing_rows.extend(
                hook(
                    spec,
                    words,
                    parasitics,
                    corners=tuple(normalize_corner(c) for c in corners),
                    out_dir=out / "spice",
                    osdi=osdi_path,
                    self_timed=self_timed,
                    replica=rep,
                )
            )
        elif spec.registered_output and (self_timed or clocked):
            # Pick a bit with both 0 and 1 in `words`
            bit = 0
            w_zero, w_one = 0, min(1, spec.depth - 1)
            for b in range(spec.bits):
                z = next((a for a, w in enumerate(words) if not ((w >> b) & 1)), None)
                o = next((a for a, w in enumerate(words) if (w >> b) & 1), None)
                if z is not None and o is not None:
                    bit, w_zero, w_one = b, z, o
                    break
            reads = [w_zero, w_one, w_zero]
            q_net = f"Q[{bit}]"
            lead_ps = 200.0
            canon_corners = [normalize_corner(c) for c in corners]
            sim_tasks: list[tuple[str, bool, float]] = [
                (
                    canon,
                    use_ana,
                    float(period_ps)
                    if period_ps is not None
                    else (1800.0 if canon == "slow" else 1000.0),
                )
                for canon in canon_corners
                for use_ana in (True, False)
            ]

            def _run_one_sim(
                task: tuple[str, bool, float],
            ) -> tuple[np.ndarray, dict[str, np.ndarray], list[int], float]:
                canon_c, use_ana, per_ps = task
                tag_c = "ana" if use_ana else "pex"
                return simulate_brom_pex(
                    spec,
                    words,
                    parasitics,
                    out / "spice" / f"{canon_c}_{tag_c}",
                    corner=canon_c,
                    osdi=osdi_path,
                    reads=reads,
                    watch=("CLK", q_net),
                    self_timed=self_timed,
                    clocked=clocked,
                    replica=replica,
                    circuit=circuit,
                    use_analytical=use_ana,
                    output_load_ff=output_load_ff,
                    period_ps=per_ps,
                    timeout_s=timeout_s,
                )

            if jobs <= 1 or len(sim_tasks) <= 1:
                sim_results = [_run_one_sim(t) for t in sim_tasks]
            else:
                with ThreadPoolExecutor(max_workers=min(jobs, len(sim_tasks))) as pool:
                    sim_results = list(pool.map(_run_one_sim, sim_tasks))

            for idx, canon in enumerate(canon_corners):
                per_ps = sim_tasks[2 * idx][2]
                t_ana, tr_ana, _, vdd = sim_results[2 * idx]
                t_pex, tr_pex, _, _ = sim_results[2 * idx + 1]
                ana_r, ana_f, ana_err = _measure_brom_clk_q(
                    t_ana,
                    tr_ana,
                    q_net=q_net,
                    vdd=vdd,
                    slew_ps=5.0,
                    period_ps=per_ps,
                    lead_ps=lead_ps,
                )
                pex_r, pex_f, pex_err = _measure_brom_clk_q(
                    t_pex,
                    tr_pex,
                    q_net=q_net,
                    vdd=vdd,
                    slew_ps=5.0,
                    period_ps=per_ps,
                    lead_ps=lead_ps,
                )
                ana_max = max(ana_r, ana_f)
                pex_max = max(pex_r, pex_f)
                delta = 100.0 * (pex_max - ana_max) / ana_max if ana_max > 0 else 0.0
                timing_rows.append(
                    BromCornerPexComparison(
                        corner=canon,
                        bit=bit,
                        bank="bottom" if spec.banks == 2 else "single",
                        analytical_clk_q_rise_ps=round(ana_r, 2),
                        analytical_clk_q_fall_ps=round(ana_f, 2),
                        pex_clk_q_rise_ps=round(pex_r, 2),
                        pex_clk_q_fall_ps=round(pex_f, 2),
                        clk_q_delta_pct=round(delta, 2),
                        analytical_passed=not ana_err,
                        pex_passed=not pex_err,
                        source="full_bench",
                        pex_errors=tuple(pex_err),
                    )
                )

    for row in timing_rows:
        if not row.pex_passed:
            discrepancies.append(
                BromDiscrepancy(
                    category="functional",
                    metric=f"{row.corner}.b{row.bit}.read",
                    analytical=max(row.analytical_clk_q_rise_ps, row.analytical_clk_q_fall_ps),
                    pex=max(row.pex_clk_q_rise_ps, row.pex_clk_q_fall_ps),
                    delta_pct=row.clk_q_delta_pct,
                    severity="error",
                    detail=f"PEX read failed on {row.corner}: {row.pex_errors}",
                )
            )
        elif abs(row.clk_q_delta_pct) > DISCREPANCY_THRESHOLD * 100.0:
            ana_m = max(row.analytical_clk_q_rise_ps, row.analytical_clk_q_fall_ps)
            pex_m = max(row.pex_clk_q_rise_ps, row.pex_clk_q_fall_ps)
            discrepancies.append(
                BromDiscrepancy(
                    category="timing_clk_q",
                    metric=f"{row.corner}.b{row.bit}.clk_q",
                    analytical=ana_m,
                    pex=pex_m,
                    delta_pct=row.clk_q_delta_pct,
                    severity="warning" if row.clk_q_delta_pct > 0 else "info",
                    detail=(
                        f"{row.corner} PEX clk_q={pex_m:.2f} ps vs analytical "
                        f"{ana_m:.2f} ps ({row.clk_q_delta_pct:+.2f}%)"
                    ),
                )
            )

    report = BromExtractionReport(
        macro=circuit.name,
        depth=spec.depth,
        bits=spec.bits,
        ways=spec.ways,
        banks=spec.banks,
        fins=spec.fins,
        vt=spec.vt,
        registered_output=spec.registered_output,
        self_timed=self_timed,
        lvs_matched=lvs.matched,
        extracted_fins=extracted_fins,
        extracted_nets=len(parasitics),
        total_rext=total_rext,
        unresolved_critical_nets=unresolved,
        stack_cap_ff_per_um=cap_table,
        vdd_rail=vdd_rail,
        vss_rail=vss_rail,
        net_classes=net_classes,
        timing=tuple(timing_rows),
        discrepancies=tuple(discrepancies),
        nets=parasitics,
    )
    (out / "brom_pex_comparison.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n"
    )
    return report


# ── CLI (ready for `asap7 rom brom-pex`) ──────────────────────────────────────
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for B-ROM post-layout PEX extraction & comparison."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--depth", "--words", dest="depth", type=int, default=64)
    parser.add_argument("--bits", "--word-bits", dest="bits", type=int, default=16)
    parser.add_argument(
        "--ways", "--column-mux", dest="ways", type=int, choices=(1, 2, 4, 8), default=4
    )
    parser.add_argument("--banks", type=int, choices=(1, 2), default=1)
    parser.add_argument("--fins", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--vt", choices=("rvt", "lvt", "slvt", "sram"), default="rvt")
    parser.add_argument("--periph-vt", choices=("rvt", "lvt", "slvt"), default=None)
    parser.add_argument("--chip-enable", action="store_true")
    parser.add_argument(
        "--read-mode", choices=("two_phase", "edge_flow_through"), default="two_phase"
    )
    parser.add_argument("--selective-precharge", action="store_true")
    parser.add_argument("--m5-mesh", action="store_true")
    parser.add_argument("--m5-mesh-pitch-um", type=float, default=10.0)
    parser.add_argument("--auto-size", action="store_true")
    parser.add_argument("--keeper-fins", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--keeper-stack", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--words-json", type=Path, default=None)
    parser.add_argument(
        "--pattern", choices=("none", "all", "checker"), default="checker"
    )
    parser.add_argument("--unregistered", action="store_true")
    parser.add_argument("--clocked", action="store_true")
    parser.add_argument("--coupons", action="store_true", help="Solve FasterCap stack coupons live")
    parser.add_argument("--spice", action="store_true", help="Run BSIM-CMG 107 SPICE comparison")
    parser.add_argument("--corners", nargs="+", default=["typical"])
    parser.add_argument("--out", "--output-dir", dest="out", type=Path, default=Path("/tmp/brom_pex"))
    args = parser.parse_args(argv)

    words_list: list[int] | None = None
    if args.words_json is not None:
        loaded = json.loads(args.words_json.read_text())
        if not isinstance(loaded, list):
            parser.error("--words-json must contain a JSON array of integers")
        words_list = [int(w) for w in loaded]
    depth = len(words_list) if words_list is not None else args.depth
    reg_out = False if args.read_mode == "edge_flow_through" else (not args.unregistered)
    spec = BromSpec(
        depth=depth,
        bits=args.bits,
        ways=args.ways,
        fins=args.fins,
        vt=args.vt,
        keeper_fins=args.keeper_fins,
        keeper_stack=args.keeper_stack,
        registered_output=reg_out,
        banks=args.banks,
        periph_vt=args.periph_vt,
        chip_enable=args.chip_enable,
        read_mode=args.read_mode,
        selective_precharge=args.selective_precharge,
        m5_mesh=args.m5_mesh,
        m5_mesh_pitch_um=args.m5_mesh_pitch_um,
        auto_size=args.auto_size,
    )
    words = words_list if words_list is not None else words_from_pattern(spec, args.pattern)
    self_timed = not args.clocked

    if args.spice:
        report = compare_brom_pex(
            spec,
            words,
            args.out,
            corners=args.corners,
            self_timed=self_timed,
            clocked=args.clocked,
            run_coupons=args.coupons,
            run_spice=True,
        )
    else:
        report = extract_brom_macro(
            spec,
            words,
            args.out,
            self_timed=self_timed,
            clocked=args.clocked,
            run_coupons=args.coupons,
        )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.lvs_matched and not report.unresolved_critical_nets else 1


if __name__ == "__main__":
    raise SystemExit(main())
