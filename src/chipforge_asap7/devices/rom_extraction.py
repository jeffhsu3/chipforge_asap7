"""Post-layout GDS RC extraction (KPEX + FasterCap) and BSIM-CMG SPICE verification
for the poly-wordline NOR ROM.

The flow follows :mod:`chipforge_asap7.verification.pex` and
:mod:`chipforge_asap7.sram6t.extraction` while addressing two NOR-ROM-specific
scaling bottlenecks without modifying the shared verification modules:

1. **Flat KLayout LVS** (:func:`~chipforge_asap7.verification.lvs.run_lvs` with
   ``flat=True`` and :func:`~chipforge_asap7.verification.rom_macro_lvs.label_floating_drains`)
   avoids KLayout 0.30's hierarchical-extraction stall on NOR arrays and yields
   an exact LVS cross-reference (``lvs.xref()``) mapping every layout net back
   to its schematic name (``WL<w>``, ``BLL<b>``, ``BLR<b>``, ``BLLT<b>``,
   ``BLRT<b>``, ``PA<i>``, ``PB<i>``, ``PRECHN``, ``SAMPLE``, ``YSEL<w>``,
   ``READY``, ``CLK``, ``A[i]``, ``Q[b]``, etc.).
2. **Direct C++ KPEX 2.5-D resistance extraction**
   (``klayout.pex.RNetExtractor`` configured with the exact same
   :func:`~chipforge_asap7.verification.stack.write_kpex_technology` sheet/via
   stack and ``ALGORITHM_SQUARE_COUNTING``) bypasses KPEX's ``O(N^2)`` Python
   protobuf preparation loop while computing bit-identical distributed resistor
   graphs on every routed signal net in seconds.
3. **FasterCap 3-D BEM capacitance calibration** solves the exact ASAP7
   :data:`~chipforge_asap7.verification.stack.STACK_CONDUCTORS` dielectric and
   metal stack on representative NOR ROM interconnect coupons (M2 f1 bitlines,
   M3 wordlines, M3 dense control columns, stacked M4+M6 decoder/lane rails,
   and M5 vertical bank bridges) and maps the solved per-micron capacitances
   onto every net's LVSDB-extracted per-layer drawn geometry.

For compact sub-blocks (e.g. a ``4 x 3`` NOR ROM array), :func:`extract_array_subblock_pex`
also drives :func:`~chipforge_asap7.verification.pex.run_open_pex` end-to-end
with full 3-D FasterCap Maxwell capacitance extraction.

Stack provenance remains ``research-grade_not_signoff`` (released xACT sheets
for Gate/Local/M1/M2 and V0/V1; public-geometry extrapolations for M3–M9 and
inter-layer dielectrics; ~30–45 % absolute C uncertainty).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..layout.grid import GATE_WIDTH
from ..layout.layers import LAYERS, box
from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.lvs import LVSResult, render_rom_array_lvs_schematic, run_lvs
from ..verification.pex import (
    PEXResult,
    _run_fastercap,
    find_fastercap,
    run_open_pex,
)
from ..verification.rom_macro_lvs import label_floating_drains, rom_macro_reference
from ..verification.stack import STACK_CONDUCTORS, write_kpex_technology
from .rom_bitcell import RomArraySpec, RomBitcellSpec, build_rom_array
from .rom_decoder import M5_WIDTH, M6_WIDTH, RomDecoderSpec, build_rom
from .rom_timing import (
    CORNERS,
    LADDER,
    NOMINAL_LOAD_FF,
    RAILS,
    STOP_TOLERANCE_PS,
    Load,
    ReadPath,
    RomCorner,
    Stimulus,
    Waveforms,
    _along,
    _ladders,
    _node,
    _supports_klu,
    default_osdi,
    read_errors,
    read_path,
    read_sites,
    render_deck,
    search_limit,
    simulate,
    wire_estimates,
)
from .spice import _osdi_command_path, translate_asap7_model

__all__ = [
    "DEFAULT_STACK_CAP_FF_PER_UM",
    "DISCREPANCY_THRESHOLD",
    "BankBridgeParasitics",
    "CornerPexComparison",
    "Discrepancy",
    "MacroPexReport",
    "NetClassComparison",
    "NetParasitics",
    "StackCapCoupon",
    "compare_macro_pex",
    "extract_array_subblock_pex",
    "extract_macro_parasitics",
    "extract_stack_capacitance_coupons",
    "find_default_osdi",
    "render_pex_deck",
    "simulate_pex",
]

#: Relative delta threshold above which PEX-vs-analytical mismatches are flagged.
DISCREPANCY_THRESHOLD = 0.10

#: Drawn minimum wire widths (um) for converting LVSDB polygon area to wire length.
_LAYER_WIDTH_UM: dict[str, float] = {
    "Gate": GATE_WIDTH / 1000.0,
    "Local": 0.018,
    "M1": CONTACT_SIZE / 1000.0,
    "M2": CONTACT_SIZE / 1000.0,
    "M3": CONTACT_SIZE / 1000.0,
    "M4": M4_WIDTH / 1000.0,
    "M5": M5_WIDTH / 1000.0,
    "M6": M6_WIDTH / 1000.0,
    "M7": 0.032,
    "M8": 0.040,
    "M9": 0.040,
}

#: FasterCap 3-D BEM total Maxwell capacitance per micron (fF/um) solved on
#: ASAP7 ``STACK_CONDUCTORS`` (2.0 um coupons, k_void=3.5, tol=0.05):
#: - ``M2``: 1-fin bitlines at 54 nm pitch over M1 (0.1163 fF/um)
#: - ``M3``: wordlines at 81 nm pitch over M2 (0.1048 fF/um)
#: - ``M3_dense``: sense-lane control columns at 36 nm pitch over M1 (0.1180 fF/um)
#: - ``M4``: decoder/lane rails at 48 nm pitch under M6 over M2 (0.1592 fF/um)
#: - ``M5``: vertical bank bridge at 96 nm pitch over M4 (0.1350 fF/um)
#: - ``M6``: decoder/lane rails at 64 nm pitch over M4 (0.1492 fF/um)
#: - ``M6_isolated``: M6 at 64 nm pitch over M2 with no M4 beneath (0.1223 fF/um)
#: These predate the stack's published via heights and a converged solve: see
#: docs/verification.md#process-stack.
DEFAULT_STACK_CAP_FF_PER_UM: dict[str, float] = {
    "Gate": 0.140,
    "Local": 0.135,
    "M1": 0.125,
    "M2": 0.1163,
    "M3": 0.1048,
    "M3_dense": 0.1180,
    "M4": 0.1592,
    "M5": 0.1350,
    "M6": 0.1492,
    "M6_isolated": 0.1223,
    "M7": 0.140,
    "M8": 0.135,
    "M9": 0.130,
}

_STACK = {c.name: c for c in STACK_CONDUCTORS}
#: BEOL metal layers included in external wire capacitance (excludes Gate/Local
#: FEOL shapes whose intrinsic gate/diffusion capacitance is modeled in BSIM-CMG).
_BEOL_CAP_METALS = frozenset({"M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"})
_DENSE_M3_RE = re.compile(r"^(?:PRECHN|PRECH_SELN|SAMPLE|SAMPLE_ACKB|YSEL<\d+>)$")
_ROUTED_NET_RE = re.compile(
    r"^(?:WL<\d+>|BL[LR]T?<\d+>|PA<\d+>|PB<\d+>|ALN?<\d+>|A<\d+>|AN<\d+>|"
    r"EVAL|PRECHN|PRECH_SELN|SAMPLE|SAMPLE_ACKB|YSEL<\d+>|READY|CLK|RESETN|CE|A\[\d+\]|Q\[\d+\]|"
    r"ST?_(?:SAMPLE[BL]|PRECHN[BL]|PRECH_SELL|PRECHNSA|PRECHNL\d+|YSEL[BL]\d+)_R\d+|"
    r"ST?_(?:SAL|SAR)\d+|ST?_(?:SAL|SAR|D|DB)_B\d+|D\d+_\d+<\d+>)$"
)


# ── Dataclasses ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class StackCapCoupon:
    """FasterCap 3-D BEM capacitance result for one ASAP7 interconnect coupon."""

    name: str
    layer: str
    length_um: float
    pitch_nm: int
    total_ff_per_um: float
    lateral_ff_per_um: float
    ground_ff_per_um: float
    vertical_ff_per_um: float = 0.0


@dataclass(frozen=True)
class NetParasitics:
    """KPEX 2.5-D resistance + FasterCap-calibrated capacitance for one macro net."""

    schematic_name: str
    layout_name: str
    net_class: str
    r_eff_ohm: float
    r_bot_ohm: float | None
    r_top_ohm: float | None
    r_bridge_ohm: float | None
    c_pex_ff: float
    c_bot_ff: float | None
    c_top_ff: float | None
    c_bridge_ff: float | None
    rext_count: int
    layer_length_um: dict[str, float]
    r_analytical_ohm: float | None = None
    c_analytical_ff: float | None = None


@dataclass(frozen=True)
class BankBridgeParasitics:
    """Isolated ``banks=2`` vertical M5 bridge parasitics (``PRECHN``/``PRECH_SELN``, ``SAMPLE``, ``YSEL``)."""

    net: str
    m5_length_um: float
    bridge_r_ohm: float
    bridge_c_ff: float
    bot_r_eff_ohm: float
    top_r_eff_ohm: float
    analytical_branch_r_ohm: float
    analytical_branch_c_ff: float
    top_r_delta_pct: float
    top_c_delta_pct: float


@dataclass(frozen=True)
class NetClassComparison:
    """Aggregate PEX-vs-analytical parasitic comparison for one net class."""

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
class CornerPexComparison:
    """BSIM-CMG 107 SPICE timing comparison (PEX extracted-RC vs analytical)."""

    corner: str
    bit: int
    bank: str
    mux_way: int
    bitline_layer: str
    analytical_clk_q_rise_ps: float
    analytical_clk_q_fall_ps: float
    pex_clk_q_rise_ps: float
    pex_clk_q_fall_ps: float
    clk_q_delta_pct: float
    analytical_min_period_ps: float | None
    pex_min_period_ps: float | None
    min_period_delta_pct: float | None
    analytical_passed: bool
    pex_passed: bool
    pex_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Discrepancy:
    """A flagged PEX-vs-analytical discrepancy (>10% or functional failure)."""

    category: str
    metric: str
    analytical: float | None
    pex: float | None
    delta_pct: float | None
    severity: str
    detail: str


@dataclass(frozen=True)
class MacroPexReport:
    """Complete post-layout PEX extraction & SPICE comparison for one NOR ROM macro."""

    macro: str
    words: int
    bits: int
    fins: int
    mux: int
    banks: int
    lvs_matched: bool
    extracted_fins: int
    extracted_signal_nets: int
    total_rext: int
    stack_cap_ff_per_um: dict[str, float]
    net_classes: tuple[NetClassComparison, ...]
    bank_bridges: tuple[BankBridgeParasitics, ...]
    timing: tuple[CornerPexComparison, ...]
    discrepancies: tuple[Discrepancy, ...]
    nets: dict[str, NetParasitics]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary (omitting verbose per-net dump by default)."""
        data = asdict(self)
        data["net_count"] = len(self.nets)
        data.pop("nets", None)
        return data


# ── Tool & path helpers ───────────────────────────────────────────────────────
def find_default_osdi(build_dir: Path | None = None) -> Path:
    """Locate a prebuilt BSIM-CMG 107 OSDI binary or compile one into ``build_dir``."""
    candidates = [
        Path("build/brom_timing/model/BSIMCMG107.osdi"),
        Path("build/bsimcmg107.osdi"),
        Path("/home/jeff/iv4/repos/chipforge_asap7/build/brom_timing/model/BSIMCMG107.osdi"),
        Path("/home/jeff/iv4/repos/chipforge_asap7/build/bsimcmg107.osdi"),
    ]
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        repo_root = Path(common).resolve().parent
        candidates.insert(0, repo_root / "build/brom_timing/model/BSIMCMG107.osdi")
        candidates.insert(1, repo_root / "build/bsimcmg107.osdi")
    except (OSError, subprocess.CalledProcessError):
        pass
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return default_osdi(build_dir or Path("build/rom_extraction"))


def _require_gdspy() -> Any:
    import gdspy

    return gdspy


def _label(cell: Any, text: str, layer: str, xy: tuple[float, float]) -> None:
    gdspy = _require_gdspy()
    layer_num = LAYERS[layer]["layer"]
    cell.add(gdspy.Label(text, xy, layer=layer_num, texttype=251))


# ── Stage 1: FasterCap 3-D stack coupons & small array sub-block open PEX ────
def extract_stack_capacitance_coupons(
    output_dir: str | Path,
    *,
    length_nm: int = 2000,
    tolerance: float = 0.05,
    mesh_area_um2: float = 0.2,
    threads: int | None = 4,
    timeout: float = 180.0,
) -> dict[str, StackCapCoupon]:
    """Run FasterCap 3-D BEM on representative ASAP7 NOR ROM interconnect coupons.

    Coupons cover the drawn NOR ROM metal pitches in :data:`STACK_CONDUCTORS`:
    ``m2_bl`` (54 nm f1 bitlines), ``m3_wl`` (81 nm wordlines), ``m3_ctrl``
    (36 nm sense-lane control columns), ``m4_m6_stack`` (48 nm M4 + 64 nm M6
    decoder/lane rails), ``m5_bridge`` (96 nm vertical bank bridges), and
    ``m6_isolated`` (64 nm M6 over M2 without M4).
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

    def solve_coupon(name: str, draw_fn: Any) -> Any:
        lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
        gdspy.current_library = lib
        cell = lib.new_cell(name)
        box(cell, "BOUNDARY", -200, -200, length_nm + 400, length_nm + 400)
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
            raise RuntimeError(f"Coupon LVS failed for {name}: {lvs.log}")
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
        return fastercap_parse_capacitance_matrix(str(log)).averaged_off_diagonals()

    def parse_line(
        mat: Any,
        target: str,
        neighbors: Sequence[str],
        vertical_neighbors: Sequence[str] = (),
    ) -> tuple[float, float, float, float]:
        names = [n.split("_", 1)[1] if "_" in n else n for n in mat.conductor_names]
        idx = names.index(target)
        row = mat.rows[idx]
        total = row[idx] * 1e15 / length_um
        lat_vals = [
            -row[names.index(nb)] * 1e15 / length_um for nb in neighbors if nb in names
        ]
        lat = sum(lat_vals) / max(len(lat_vals), 1)
        vert = sum(
            -row[names.index(vb)] * 1e15 / length_um
            for vb in vertical_neighbors
            if vb in names
        )
        gnd = max(0.0, total - sum(lat_vals) - vert)
        return total, lat, gnd, vert

    coupons: dict[str, StackCapCoupon] = {}

    def draw_m2_bl(cell: Any) -> None:
        box(cell, "M1", 0, 0, length_nm, 600)
        _label(cell, "VSS", "M1", (100, 50))
        for k in range(5):
            y = 100 + k * 54
            box(cell, "M2", 0, y - 9, length_nm, y + 9)
            _label(cell, f"BL_{k}", "M2", (100, y))

    m2_mat = solve_coupon("m2_bl", draw_m2_bl)
    tot, lat, gnd, _ = parse_line(m2_mat, "BL_2", ("BL_1", "BL_3"))
    coupons["M2"] = StackCapCoupon("m2_bl", "M2", length_um, 54, tot, lat, gnd)

    def draw_m3_wl(cell: Any) -> None:
        box(cell, "M2", 0, 0, 600, length_nm)
        _label(cell, "VSS", "M2", (50, 100))
        for k in range(5):
            x = 100 + k * 81
            box(cell, "M3", x - 9, 0, x + 9, length_nm)
            _label(cell, f"WL_{k}", "M3", (x, 100))

    m3_mat = solve_coupon("m3_wl", draw_m3_wl)
    tot, lat, gnd, _ = parse_line(m3_mat, "WL_2", ("WL_1", "WL_3"))
    coupons["M3"] = StackCapCoupon("m3_wl", "M3", length_um, 81, tot, lat, gnd)

    def draw_m3_ctrl(cell: Any) -> None:
        box(cell, "M1", 0, 0, 600, length_nm)
        _label(cell, "VSS", "M1", (50, 100))
        for k in range(5):
            x = 100 + k * 36
            box(cell, "M3", x - 9, 0, x + 9, length_nm)
            _label(cell, f"C_{k}", "M3", (x, 100))

    m3d_mat = solve_coupon("m3_ctrl", draw_m3_ctrl)
    tot, lat, gnd, _ = parse_line(m3d_mat, "C_2", ("C_1", "C_3"))
    coupons["M3_dense"] = StackCapCoupon("m3_ctrl", "M3", length_um, 36, tot, lat, gnd)

    def draw_m4_m6(cell: Any) -> None:
        box(cell, "M2", 0, 0, length_nm, 600)
        _label(cell, "VSS", "M2", (100, 300))
        for k in range(5):
            y = 100 + k * 48
            box(cell, "M4", 0, y - 12, length_nm, y + 12)
            _label(cell, f"M4_{k}", "M4", (100, y))
        for k in range(4):
            y = 100 + k * 64
            box(cell, "M6", 0, y - 16, length_nm, y + 16)
            _label(cell, f"M6_{k}", "M6", (100, y))

    m46_mat = solve_coupon("m4_m6_stack", draw_m4_m6)
    tot4, lat4, gnd4, vert4 = parse_line(
        m46_mat, "M4_2", ("M4_1", "M4_3"), ("M6_0", "M6_1", "M6_2", "M6_3")
    )
    coupons["M4"] = StackCapCoupon(
        "m4_m6_stack", "M4", length_um, 48, tot4, lat4, gnd4, vert4
    )
    tot6, lat6, gnd6, vert6 = parse_line(
        m46_mat, "M6_1", ("M6_0", "M6_2"), ("M4_0", "M4_1", "M4_2", "M4_3", "M4_4")
    )
    coupons["M6"] = StackCapCoupon(
        "m4_m6_stack", "M6", length_um, 64, tot6, lat6, gnd6, vert6
    )

    def draw_m5_bridge(cell: Any) -> None:
        box(cell, "M4", 0, 0, 600, length_nm)
        _label(cell, "VSS", "M4", (50, 100))
        for k in range(3):
            x = 100 + k * 96
            box(cell, "M5", x - 12, 0, x + 12, length_nm)
            _label(cell, f"M5_{k}", "M5", (x, 100))

    m5_mat = solve_coupon("m5_bridge", draw_m5_bridge)
    tot5, lat5, gnd5, _ = parse_line(m5_mat, "M5_1", ("M5_0", "M5_2"))
    coupons["M5"] = StackCapCoupon("m5_bridge", "M5", length_um, 96, tot5, lat5, gnd5)

    return coupons


def extract_array_subblock_pex(
    array_spec: RomArraySpec,
    programmed: Iterable[tuple[int, int]],
    output_dir: str | Path,
    *,
    capacitance: bool = True,
    capacitance_tolerance: float = 0.08,
    capacitance_mesh_area_um2: float = 0.2,
    fastercap_threads: int | None = 4,
    model_card: str | Path | None = None,
    timeout: float = 600.0,
) -> PEXResult:
    """Run the full unmodified :func:`run_open_pex` flow (LVS + KPEX R + FasterCap 3-D C)
    on a compact NOR ROM array sub-block (e.g. ``4 x 3``).
    """
    gdspy = _require_gdspy()
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    sites = set(programmed)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    top = build_rom_array(array_spec, sites, lib=lib)
    # Flatten to one cell keeping only top-level pin labels, matching sram6t/extraction.py
    top_labels = list(top.labels)
    flat = top.copy(f"{top.name}_flat", deep_copy=True)
    flat.flatten()
    flat.labels = [
        gdspy.Label(lb.text, lb.position, layer=lb.layer, texttype=lb.texttype)
        for lb in top_labels
    ]
    flat.name = top.name
    out_lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    out_lib.add(flat)
    gds = out / f"{top.name}.gds"
    out_lib.write_gds(str(gds))
    sch = out / f"{top.name}.lvs.spice"
    sch.write_text(render_rom_array_lvs_schematic(array_spec, sites))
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


# ── Stage 2: Fast flat LVS + direct KPEX 2.5-D R + drawn-geometry C ──────────
def _schematic_names(lvsdb: Any) -> dict[str, str]:
    """Map every extracted layout net name to its schematic net name via LVS xref."""
    xref = lvsdb.xref()
    names: dict[str, str] = {}
    for cp in xref.each_circuit_pair():
        for pair in xref.each_net_pair(cp):
            lay, sch = pair.first(), pair.second()
            if lay is not None and sch is not None:
                names[lay.expanded_name()] = sch.name or sch.expanded_name()
    return names


def _classify_net(name: str, spec: RomDecoderSpec) -> str:
    """Bucket a schematic net name into its reporting class."""
    if name.startswith("WL<"):
        return "wordline"
    if name.startswith(("BLL<", "BLR<", "BLLT<", "BLRT<")):
        m = re.match(r"^BL[LR](T?)<(\d+)>$", name)
        if m:
            is_top, phys = bool(m.group(1)), int(m.group(2))
            lane = spec.top_sense_lane if (is_top and spec.banks == 2) else spec.sense_lane
            layer = next((p.layer for p in lane.plan if p.bit == phys), "M4")
            return f"bitline_{layer}"
        return "bitline_M4"
    if name.startswith(("PA<", "PB<")):
        layers = {
            spec.segment_layers[p, line]
            for (p, line) in spec.segment_layers
            if line == name
        }
        if layers == {"M6"}:
            return "decoder_M6"
        if layers == {"M4", "M6"}:
            return "decoder_M4_M6"
        return "decoder_M4"
    if name.startswith(("AL<", "ALN<", "A<", "AN<", "D")) or name == "EVAL":
        return "predecode_local"
    if name in ("PRECHN", "PRECH_SELN", "SAMPLE", "SAMPLE_ACKB") or name.startswith("YSEL<"):
        return "lane_ctrl"
    if name.startswith(("S_", "ST_")):
        if (
            "_SAMPLE" in name
            or "_PRECHN" in name
            or "_PRECH_SELL" in name
            or "_YSEL" in name
        ):
            return "row_clock"
        if "_SAL" in name or "_SAR" in name:
            return "mux_sense_node"
        return "sense_internal"
    if name == "READY":
        return "ready"
    if name in ("CLK", "CE") or name.startswith("A["):
        return "input_pin"
    if name.startswith("Q["):
        return "output_pin"
    return "other"


def _analytical_net_rc(
    spec: RomDecoderSpec,
) -> tuple[list[tuple[re.Pattern[str], tuple[float, float]]], dict[str, tuple[float, float]]]:
    """Compiled regex patterns from ``rom_timing.wire_estimates(spec)``."""
    raw = dict(wire_estimates(spec))
    patterns = [(re.compile(rf"^(?:{k})$"), v) for k, v in raw.items()]
    if spec.chip_enable and spec.edge_pins and _match_analytical("CE", patterns) is None:
        clk_rc = _match_analytical("CLK", patterns)
        if clk_rc is not None:
            raw["CE"] = clk_rc
            patterns.append((re.compile(r"^CE$"), clk_rc))
    return patterns, raw


def _match_analytical(
    name: str, patterns: Sequence[tuple[re.Pattern[str], tuple[float, float]]]
) -> tuple[float, float] | None:
    for pat, val in patterns:
        if pat.match(name):
            return val
    return None


def _effective_resistance(
    nodes: list[tuple[int, float, float, str]],
    edges: list[tuple[int, int, float]],
    src_ids: Sequence[int],
    dst_ids: Sequence[int],
) -> float:
    """Compute exact 2-terminal effective resistance between ``src_ids`` and ``dst_ids``
    (taking the max over ``dst_ids`` relative to the lumped ``src_ids`` ground).

    Before calling linear algebra, performs exact electrical reduction of degree-1
    dangling branches and degree-2 series nodes (excluding terminal ports), which
    shrinks typical wire-ladder resistor networks from ~500 nodes to <20 nodes and
    eliminates BLAS thread-contention overhead.
    """
    if not edges or not src_ids or not dst_ids:
        return 0.0
    all_ids = {nid for nid, _, _, _ in nodes}
    # Build conductance graph merging parallel edges
    cond_adj: dict[int, dict[int, float]] = defaultdict(dict)
    for a, b, r in edges:
        if a == b:
            continue
        g_val = 1.0 / max(r, 1e-6)
        cond_adj[a][b] = cond_adj[a].get(b, 0.0) + g_val
        cond_adj[b][a] = cond_adj[b].get(a, 0.0) + g_val

    src_set = {s for s in src_ids if s in all_ids and s in cond_adj}
    if not src_set:
        return 0.0

    # BFS from src_set to restrict to reachable connected component
    visited: set[int] = set(src_set)
    queue = list(src_set)
    while queue:
        cur = queue.pop()
        for nxt in cond_adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    valid_dst = [d for d in dst_ids if d in visited and d not in src_set]
    if not valid_dst:
        return 0.0
    if len(valid_dst) > 16:
        coords = {nid: (x, y) for nid, x, y, _ in nodes}
        sx = float(np.mean([coords[s][0] for s in src_set if s in coords]))
        sy = float(np.mean([coords[s][1] for s in src_set if s in coords]))
        valid_dst = sorted(
            valid_dst,
            key=lambda d: abs(coords[d][0] - sx) + abs(coords[d][1] - sy),
            reverse=True,
        )[:16]

    terminals = src_set | set(valid_dst)
    # Exact electrical reduction of non-terminal degree-1 (dangling) and degree-2 (series) nodes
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
        return 0.0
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
    r_vals = [float(sol[fidx[d], col]) for col, d in enumerate(valid_dst)]
    return max(0.0, max(r_vals))


def _net_driver_and_sinks(
    sch_name: str,
    spec: RomDecoderSpec,
    port_nodes: list[tuple[int, float, float, str]],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Identify driver port(s), all sink ports, bottom-bank sinks, and top-bank sinks
    from port ``(node_id, x_nm, y_nm, layer_name)`` coordinates."""
    if len(port_nodes) < 2:
        return [], [], [], []
    y_split_bot = float(spec.cells.height)
    y_split_top = float(spec.top_array_y) if spec.banks == 2 else float("inf")
    x_lane_lo = float(spec.half.width)
    x_lane_hi = float(spec.right_x)
    x_mid = 0.5 * (x_lane_lo + x_lane_hi)

    # Select driver anchor port by net topology
    if sch_name.startswith("WL<"):
        # Decoder driver sits in the decoder band [cells.height, top_array_y]
        dec_ports = [
            p for p in port_nodes if y_split_bot - 50 <= p[2] <= y_split_top + 50
        ]
        if dec_ports:
            src = [min(dec_ports, key=lambda p: abs(p[2] - spec.y0))[0]]
        else:
            src = [max(port_nodes, key=lambda p: p[2])[0]]
        bot = [p[0] for p in port_nodes if p[2] < y_split_bot]
        top = [p[0] for p in port_nodes if p[2] > y_split_top] if spec.banks == 2 else []
        return src, [p[0] for p in port_nodes if p[0] not in src], bot, top

    if sch_name.startswith(("BLL<", "BLLT<")):
        # Sense leaf is in the center lane (highest X); bitcell far end is X=0
        src = [max(port_nodes, key=lambda p: p[1])[0]]
        dst = [min(port_nodes, key=lambda p: p[1])[0]]
        return src, dst, dst, []

    if sch_name.startswith(("BLR<", "BLRT<")):
        # Sense leaf is in the center lane (lowest X); bitcell far end is max X
        src = [min(port_nodes, key=lambda p: p[1])[0]]
        dst = [max(port_nodes, key=lambda p: p[1])[0]]
        return src, dst, dst, []

    if sch_name.startswith(("PA<", "PB<")):
        # Predecoder driver sits in the center lane
        src = [min(port_nodes, key=lambda p: abs(p[1] - x_mid))[0]]
        dst = [p[0] for p in port_nodes if p[0] not in src]
        return src, dst, dst, []

    if sch_name == "PRECHN" and spec.selective_precharge:
        # Under selective precharge, PRECHN is strictly local AL_HOLD between
        # controller row 0 and the address-latch row in the central gap.
        if spec.control:
            x_drv = float(spec.control_pin_x("PRECHN"))
            drv_ports = [p for p in port_nodes if p[3] in ("nSD", "pSD")] or port_nodes
            src = [min(drv_ports, key=lambda p: abs(p[1] - x_drv))[0]]
        else:
            src = [min(port_nodes, key=lambda p: p[1])[0]]
        dst = [p[0] for p in port_nodes if p[0] not in src]
        return src, dst, dst, []

    if sch_name in ("PRECHN", "PRECH_SELN", "SAMPLE") or sch_name.startswith("YSEL<"):
        # Controller sits in the latch/control band above cells.height (between banks)
        y_ctrl = float(spec.latch_y) if spec.latch else y_split_bot
        ctrl_ports = [
            p for p in port_nodes if y_split_bot - 50 <= p[2] <= y_split_top + 50
        ]
        if ctrl_ports:
            if spec.control:
                x_drv = float(spec.control_pin_x(sch_name))
                drv_ports = [p for p in ctrl_ports if p[3] in ("nSD", "pSD")] or ctrl_ports
                src = [
                    min(
                        drv_ports,
                        key=lambda p: abs(p[1] - x_drv) + abs(p[2] - y_ctrl),
                    )[0]
                ]
            else:
                src = [min(ctrl_ports, key=lambda p: abs(p[2] - y_ctrl))[0]]
        else:
            src = [min(port_nodes, key=lambda p: abs(p[2] - y_ctrl))[0]]
        bot = [p[0] for p in port_nodes if p[2] < y_split_bot]
        top = [p[0] for p in port_nodes if p[2] > y_split_top] if spec.banks == 2 else []
        dst = [p[0] for p in port_nodes if p[0] not in src]
        return src, dst, bot, top

    if sch_name == "READY":
        # Replica leaf in bottom lane drives controller above cells.height.
        rep_drv = [
            p for p in port_nodes if p[2] < y_split_bot and p[3] in ("pSD", "nSD")
        ]
        ctrl_sinks = [
            p for p in port_nodes if p[2] >= y_split_bot - 50 and p[3] == "Gate"
        ]
        src = [min(rep_drv or port_nodes, key=lambda p: p[2])[0]]
        dst = (
            [p[0] for p in ctrl_sinks]
            if ctrl_sinks
            else [max(port_nodes, key=lambda p: p[2])[0]]
        )
        return src, dst, dst, []

    if sch_name in ("CLK", "CE") or sch_name.startswith(("A[", "Q[")):
        # Anchor edge pins on their bottom-edge M5 port (or internal M3 pin when
        # edge_pins=False) against internal device terminals.
        m5_ports = [
            p[0]
            for p in sorted(
                (p for p in port_nodes if p[3] == "M5"),
                key=lambda p: (p[2], p[1]),
            )
        ]
        dev_ports = [p[0] for p in port_nodes if p[3] in ("Gate", "nSD", "pSD")]
        if m5_ports and dev_ports:
            return m5_ports[:1], dev_ports, dev_ports, []
        m3_ports = [
            p[0]
            for p in sorted(
                (p for p in port_nodes if p[3] == "M3"),
                key=lambda p: (-p[2], p[1]),
            )
        ]
        if m3_ports and dev_ports:
            return m3_ports[:1], dev_ports, dev_ports, []
        xs = [p[1] for p in port_nodes]
        ys = [p[2] for p in port_nodes]
        if max(xs) - min(xs) >= max(ys) - min(ys):
            src = [min(port_nodes, key=lambda p: p[1])[0]]
            dst = [max(port_nodes, key=lambda p: p[1])[0]]
        else:
            src = [min(port_nodes, key=lambda p: p[2])[0]]
            dst = [max(port_nodes, key=lambda p: p[2])[0]]
        return src, dst, dst, []

    if sch_name.startswith(("S_", "ST_")):
        xs = [p[1] for p in port_nodes]
        ys = [p[2] for p in port_nodes]
        if max(xs) - min(xs) >= max(ys) - min(ys):
            src = [min(port_nodes, key=lambda p: p[1])[0]]
            dst = [max(port_nodes, key=lambda p: p[1])[0]]
        else:
            src = [min(port_nodes, key=lambda p: p[2])[0]]
            dst = [max(port_nodes, key=lambda p: p[2])[0]]
        return src, dst, dst, []

    # Default: extremal pair
    src = [port_nodes[0][0]]
    dst = [p[0] for p in port_nodes[1:]]
    return src, dst, dst, []


def extract_macro_parasitics(
    spec: RomDecoderSpec,
    output_dir: str | Path,
    *,
    programmed: Iterable[tuple[int, int]] | None = None,
    stack_cap: Mapping[str, float] | None = None,
    target_nets: Iterable[str] | None = None,
    timeout: float = 600.0,
) -> tuple[LVSResult, dict[str, NetParasitics], list[BankBridgeParasitics], int, int]:
    """Run flat KLayout LVS + direct KPEX 2.5-D R extraction + FasterCap-calibrated C
    extraction on a complete NOR ROM macro.

    Returns ``(lvs_result, net_parasitics, bank_bridges, extracted_fins, total_rext)``.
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
    cap_table = dict(DEFAULT_STACK_CAP_FF_PER_UM)
    if stack_cap:
        cap_table.update(stack_cap)

    sites = list(read_sites(spec) if programmed is None else programmed)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    top = build_rom(spec, sites, lib=lib)
    label_floating_drains(spec, sites, top)
    gds = out / f"{top.name}.gds"
    lib.write_gds(str(gds))
    ref = rom_macro_reference(spec, sites, name_floating=True)
    sch = out / f"{top.name}.lvs.spice"
    sch.write_text(ref.render(top.name))

    lvs = run_lvs(
        gds, sch, out / "lvs", cell_name=top.name, flat=True, timeout=timeout, engine="klayout"
    )
    if not lvs.matched:
        raise RuntimeError(f"NOR ROM macro LVS failed for {top.name}; see {lvs.log}")

    tech_path = write_kpex_technology(out / "asap7_open_tech.pb.json")
    tech = TechInfo.from_json(str(tech_path), dielectric_filter=None)
    lvsdb = kdb.LayoutVsSchematic()
    lvsdb.read(str(lvs.report))
    snames = _schematic_names(lvsdb)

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
    for c in rex_tech_pb.conductors:
        layer_names[c.layer.id] = c.layer.canonical_layer_name
    for v in rex_tech_pb.vias:
        layer_names[v.layer.id] = v.layer.canonical_layer_name

    # Decide which signal nets to extract (default: all routed macro signal nets)
    explicit_targets = set(target_nets) if target_nets is not None else None

    def keep_schematic(name: str) -> bool:
        if name in RAILS:
            return False
        if explicit_targets is not None:
            return name in explicit_targets or bool(_ROUTED_NET_RE.match(name))
        return bool(_ROUTED_NET_RE.match(name))

    kept_layout_nets: dict[str, str] = {}
    for lay, sch_n in snames.items():
        if keep_schematic(sch_n):
            kept_layout_nets[lay] = sch_n

    layout = ctx.annotated_layout
    top_cell = ctx.annotated_top_cell
    dbu = ctx.dbu
    lk = tech_pb2.ComputedLayerInfo.Kind

    # Single-pass O(N_shapes) collection of polygons + per-layer area + Z-region split
    net_regions: dict[str, dict[int, list[Any]]] = defaultdict(
        lambda: defaultdict(list)
    )
    net_layer_area: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    # Also track bottom-bank / top-bank / bridge-region area for banks=2 split nets
    net_region_area: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float))
    )
    y_bot_dbu = spec.cells.height / (dbu * 1000.0)
    y_top_dbu = (
        spec.top_array_y / (dbu * 1000.0) if spec.banks == 2 else float("inf")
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
                    bbox = poly.bbox()
                    ymid = 0.5 * (bbox.bottom + bbox.top)
                    if ymid < y_bot_dbu:
                        zone = "bot"
                    elif ymid > y_top_dbu:
                        zone = "top"
                    else:
                        zone = "mid"
                    net_region_area[sch_n][zone][canonical] += area_um2

    # Pin vertex ports: map each label directly to its LVS-matched layout net
    # (Region.interacting drops KLayout shape properties, so match by schematic name
    # and verify the label point lies inside that net's polygons on the layer).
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

    # Device terminal polygon ports via fast O(N_terminals) spatial lookup on
    # per-net Gate/nSD/pSD regions (avoids slow global lvsdb.shapes_of_terminal).
    circuit = lvsdb.netlist().circuit_by_name(top.name)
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
    for net in circuit.each_net():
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
                    kdb.Box(pt.x - pad_dbu, pt.y - pad_dbu, pt.x + pad_dbu, pt.y + pad_dbu)
                )
            )
            for poly in hit.each():
                bb = poly.bbox()
                key = (nn, lid, bb.left, bb.bottom, bb.right, bb.top)
                if key not in seen_pport_boxes:
                    seen_pport_boxes.add(key)
                    net_pports[nn][lid].append(poly)

    # Solve every kept signal net with KLayout C++ RNetExtractor
    rex = klp.RNetExtractor(dbu)
    ana_patterns, _ = _analytical_net_rc(spec)
    parasitics: dict[str, NetParasitics] = {}
    bridges: list[BankBridgeParasitics] = []
    total_rext = 0

    def cap_of_areas(sch_n: str, areas: Mapping[str, float]) -> float:
        """BEOL wire capacitance (M1..M9 only; Gate/Local device caps live in BSIM-CMG)."""
        total_ff = 0.0
        for layer, area_um2 in areas.items():
            if layer not in _BEOL_CAP_METALS:
                continue
            w_um = _LAYER_WIDTH_UM.get(layer)
            if not w_um:
                continue
            length_um = area_um2 / w_um
            c_key = "M3_dense" if (layer == "M3" and _DENSE_M3_RE.match(sch_n)) else layer
            total_ff += length_um * cap_table.get(c_key, 0.14)
        return total_ff

    # Bank-split nets only: the coarse ring's clock bridges have a single load.
    bridge_set = set(spec.lane_bridge_nets) if spec.banks == 2 else set()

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
        port_nodes: list[tuple[int, float, float, str]] = []
        for rn in rnet.each_node():
            loc = rn.location()
            cx = loc.center().x * 1000.0  # um -> nm
            cy = loc.center().y * 1000.0
            lname = layer_names.get(rn.layer(), "")
            rec = (rn.object_id(), cx, cy, lname)
            nodes.append(rec)
            if rn.type() in (klp.RNodeType.VertexPort, klp.RNodeType.PolygonPort):
                port_nodes.append(rec)
        edges = [
            (el.a().object_id(), el.b().object_id(), float(el.resistance()))
            for el in rnet.each_element()
        ]
        total_rext += len(edges)

        src, dst, bot_dst, top_dst = _net_driver_and_sinks(sch_n, spec, port_nodes)
        r_eff = _effective_resistance(nodes, edges, src, dst)
        r_bot: float | None = None
        r_top: float | None = None
        r_bridge: float | None = None
        if spec.banks == 2 and (sch_n.startswith("WL<") or sch_n in bridge_set):
            r_bot = _effective_resistance(nodes, edges, src, bot_dst)
            r_top = _effective_resistance(nodes, edges, src, top_dst)
            if sch_n in bridge_set and top_dst:
                # Bridge resistance = incremental resistance from bottom controller
                # launch to the top-bank lane entry (top_r_near - 0).
                coords = {nid: (x, y) for nid, x, y, _ in nodes}
                near_top = [min(top_dst, key=lambda nid: coords[nid][1])]
                r_bridge = _effective_resistance(nodes, edges, src, near_top)

        # Per-layer wire lengths (um) and FasterCap-calibrated capacitances (fF)
        areas = net_layer_area[sch_n]
        lengths_um = {
            lyr: round(area / _LAYER_WIDTH_UM[lyr], 4)
            for lyr, area in sorted(areas.items())
            if lyr in _LAYER_WIDTH_UM and area > 0
        }
        c_pex = cap_of_areas(sch_n, areas)
        c_bot: float | None = None
        c_top: float | None = None
        c_bridge: float | None = None
        if spec.banks == 2 and (sch_n.startswith("WL<") or sch_n in bridge_set):
            zones = net_region_area[sch_n]
            c_bot = cap_of_areas(sch_n, zones.get("bot", {}))
            c_top = cap_of_areas(sch_n, zones.get("top", {}))
            c_bridge = cap_of_areas(sch_n, zones.get("mid", {}))

        ana = _match_analytical(sch_n, ana_patterns)
        r_ana = ana[0] if ana else None
        c_ana = ana[1] if ana else None

        parasitics[sch_n] = NetParasitics(
            schematic_name=sch_n,
            layout_name=nn,
            net_class=_classify_net(sch_n, spec),
            r_eff_ohm=round(r_eff, 3),
            r_bot_ohm=None if r_bot is None else round(r_bot, 3),
            r_top_ohm=None if r_top is None else round(r_top, 3),
            r_bridge_ohm=None if r_bridge is None else round(r_bridge, 3),
            c_pex_ff=round(c_pex, 4),
            c_bot_ff=None if c_bot is None else round(c_bot, 4),
            c_top_ff=None if c_top is None else round(c_top, 4),
            c_bridge_ff=None if c_bridge is None else round(c_bridge, 4),
            rext_count=len(edges),
            layer_length_um=lengths_um,
            r_analytical_ohm=None if r_ana is None else round(r_ana, 3),
            c_analytical_ff=None if c_ana is None else round(c_ana, 4),
        )

        if sch_n in bridge_set and r_top is not None and r_bot is not None:
            m5_um = lengths_um.get("M5", 0.0)
            br_r = r_bridge if r_bridge is not None else max(0.0, r_top - r_bot)
            br_c = c_bridge or 0.0
            top_total_c = (c_top or 0.0) + br_c
            ana_r = ana[0] if ana is not None else 0.0
            ana_c = ana[1] if ana is not None else 0.0
            r_delta = 100.0 * (r_top - ana_r) / ana_r if ana_r > 0 else 0.0
            c_delta = 100.0 * (top_total_c - ana_c) / ana_c if ana_c > 0 else 0.0
            bridges.append(
                BankBridgeParasitics(
                    net=sch_n,
                    m5_length_um=round(m5_um, 3),
                    bridge_r_ohm=round(br_r, 3),
                    bridge_c_ff=round(br_c, 4),
                    bot_r_eff_ohm=round(r_bot, 3),
                    top_r_eff_ohm=round(r_top, 3),
                    analytical_branch_r_ohm=round(ana_r, 3),
                    analytical_branch_c_ff=round(ana_c, 4),
                    top_r_delta_pct=round(r_delta, 1),
                    top_c_delta_pct=round(c_delta, 1),
                )
            )

    return lvs, parasitics, bridges, ref.fins, total_rext


# ── Stage 3: Extracted-RC BSIM-CMG 107 ngspice simulation ────────────────────
def _pex_ladders(
    spec: RomDecoderSpec,
    path: ReadPath,
    parasitics: Mapping[str, NetParasitics],
) -> tuple[list[tuple[str, str, str, str]], tuple[Any, ...], list[Load]]:
    """Replace ``rom_timing._ladders`` analytical wire estimates with KPEX-extracted
    resistances and FasterCap-calibrated capacitances per net (including asymmetric
    top-bank M5 bridge R+C on ``banks=2`` macros)."""
    _, _, _ = _ladders(spec, path)  # sanity-check analytical path parity
    ana_patterns, _ = _analytical_net_rc(spec)
    nets = {n for d in path.devices for n in (d.drain, d.gate, d.source)} - RAILS

    # Determine per-net (bot_r, bot_c, top_r, top_c, bridge_r, bridge_c)
    wired: dict[str, tuple[float, float]] = {}
    top_branch: dict[str, tuple[float, float, float, float]] = {}
    split_nets: set[str] = set()

    for net in sorted(nets):
        p = parasitics.get(net)
        ana = _match_analytical(net, ana_patterns)
        if p is None and ana is None:
            continue
        is_split = spec.banks == 2 and (
            net.startswith("WL<") or net in spec.lane_bridge_nets
        )
        if p is not None:
            if is_split:
                split_nets.add(net)
                r_b = p.r_bot_ohm if p.r_bot_ohm is not None else p.r_eff_ohm
                c_b = p.c_bot_ff if p.c_bot_ff is not None else p.c_pex_ff / 2.0
                r_t = p.r_top_ohm if p.r_top_ohm is not None else r_b
                c_t = p.c_top_ff if p.c_top_ff is not None else c_b
                br_r = p.r_bridge_ohm if p.r_bridge_ohm is not None else 0.0
                br_c = p.c_bridge_ff if p.c_bridge_ff is not None else 0.0
                # Top branch total R = bridge_r + lane_r_top; avoid double counting
                lane_r_t = max(1e-3, r_t - br_r)
                wired[net] = (max(1e-3, r_b), max(1e-4, c_b))
                top_branch[net] = (
                    max(0.0, br_r),
                    max(0.0, br_c),
                    lane_r_t,
                    max(1e-4, c_t),
                )
            else:
                wired[net] = (max(1e-3, p.r_eff_ohm), max(1e-4, p.c_pex_ff))
        elif ana is not None:
            wired[net] = ana
            if is_split:
                split_nets.add(net)
                top_branch[net] = (0.0, 0.0, ana[0], ana[1])

    lines: list[tuple[str, str, str, str]] = []
    top_start: dict[str, str] = {}
    for i, (net, (ohms, ff)) in enumerate(wired.items()):
        for step in range(LADDER):
            near, far = _node(net, step), _node(net, step + 1)
            lines.append((f"RW{i}_{step}", near, far, f"{ohms / LADDER:.3f}"))
            lines.append((f"CW{i}_{step}", far, "VSS", f"{ff / LADDER:.4f}f"))
        if net in split_nets:
            br_r, br_c, t_ohms, t_ff = top_branch[net]
            # Explicit M5 vertical bridge lump between central controller and top lane!
            if br_r > 0.0 or br_c > 0.0:
                start_node = f"{net}@BR"
                lines.append((f"RBR{i}", net, start_node, f"{max(br_r, 1e-3):.3f}"))
                if br_c > 0.0:
                    lines.append((f"CBR{i}_a", net, "VSS", f"{br_c / 2:.4f}f"))
                    lines.append((f"CBR{i}_b", start_node, "VSS", f"{br_c / 2:.4f}f"))
            else:
                start_node = net
            top_start[net] = start_node
            for step in range(LADDER):
                near = start_node if step == 0 else f"{net}@T{step}"
                far = f"{net}@T{step + 1}"
                lines.append((f"RWT{i}_{step}", near, far, f"{t_ohms / LADDER:.3f}"))
                lines.append((f"CWT{i}_{step}", far, "VSS", f"{t_ff / LADDER:.4f}f"))

    if spec.sample_feedback:
        lane = spec.sense_lane
        fb_p = parasitics.get("SAMPLE_ACKB")
        if fb_p is not None:
            ohms, ff = max(1e-3, fb_p.r_eff_ohm), max(1e-4, fb_p.c_pex_ff)
        else:
            from .rom_wire import wire_rc

            ohms, ff = wire_rc(spec.sample_return_segments)
        for step in range(LADDER):
            near = _node("SAMPLE_ACKB", step) if step else lane.feedback_net
            far = _node("SAMPLE_ACKB", step + 1)
            lines.append((f"RACK{step}", near, far, f"{ohms / LADDER:.3f}"))
            lines.append((f"CACK{step}", far, "VSS", f"{ff / LADDER:.4f}f"))

    def moved(d: Any) -> Any:
        is_top_dev = d.name.startswith(("MATL_", "MATR_", "MST_"))

        def at(net: str) -> str:
            if (
                spec.sample_feedback
                and d.name.startswith("MC_")
                and net == spec.sense_lane.feedback_net
            ):
                return _node("SAMPLE_ACKB", LADDER)
            if net not in wired:
                return net
            step = round(_along(spec, d, net) * LADDER)
            if is_top_dev and net in split_nets:
                return top_start[net] if step == 0 else f"{net}@T{step}"
            return _node(net, step)

        return replace(d, drain=at(d.drain), gate=at(d.gate), source=at(d.source))

    loads: list[Load] = []
    for load in path.loads:
        if load.net not in wired:
            loads.append(load)
            continue
        if load.net in split_nets:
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


def _ce_pwl(
    rt_mod: Any, stimulus: Stimulus, vdd: float, *, edge: bool | None = None
) -> str:
    """Render PWL stimulus string for ``CE`` (defaulting to active-high ``VDD``)."""
    pwl_fn = rt_mod._pwl
    ce_fn = getattr(rt_mod, "_ce", None)
    if callable(ce_fn):
        pts = ce_fn(stimulus) if edge is None else ce_fn(stimulus, edge=edge)
        return pwl_fn(pts, vdd, stimulus.slew)
    ce_reads = getattr(stimulus, "ce_reads", None)
    ce_hold = getattr(stimulus, "ce_hold", None)
    if ce_reads is not None or ce_hold is not None:
        use_edge = stimulus.edge if edge is None else edge
        ce_setup = getattr(stimulus, "ce_setup", None)
        if ce_setup is None:
            ce_setup = stimulus.setup
        val = (lambda r: int(bool(ce_reads[r]))) if ce_reads is not None else (lambda _r: 1)
        points = [(0.0, val(0))]
        for read in range(len(stimulus.reads)):
            centre = (stimulus.rise(read) if use_edge else stimulus.fall(read)) + stimulus.slew / 2
            points.append((centre - ce_setup - stimulus.slew / 2, val(read)))
            if ce_hold is not None:
                points.append((centre + ce_hold - stimulus.slew / 2, 1 - val(read)))
        return pwl_fn(points, vdd, stimulus.slew)
    return pwl_fn([(0.0, 1)], vdd, stimulus.slew)


def render_pex_deck(
    spec: RomDecoderSpec,
    path: ReadPath,
    parasitics: Mapping[str, NetParasitics],
    stimulus: Stimulus,
    corner: RomCorner,
    osdi: Path,
    watch: Sequence[str],
    *,
    q_nodeset: float | None = None,
    klu: bool = False,
    rshunt: str = "1e10",
) -> tuple[str, list[str]]:
    """Render an ngspice BSIM-CMG 107 deck using KPEX+FasterCap extracted RC."""
    rc, devices, loads = _pex_ladders(spec, path, parasitics)
    nets = {n for d in devices for n in (d.drain, d.gate, d.source, d.bulk)}
    nets |= {load.net for load in loads}
    nets |= {net for _, a, b, _ in rc for net in (a, b)}
    names = {net: f"n{i}" for i, net in enumerate(sorted(nets))}
    pins = {
        net: names.get(_node(net, LADDER), node)
        for net, node in names.items()
        if net.startswith("Q[") and "@" not in net
    }
    names.update(VSS="0", VDD="vdd")
    vdd = corner.vdd
    fast_solver = spec.sample_feedback or spec.selective_precharge
    options = (
        f".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt={rshunt}"
    )
    if fast_solver:
        options += " itl4=100 bypass=0"
    if klu:
        options += " klu"

    from . import rom_timing as _rt
    from .rom_timing import _address, _clock, _pwl

    lines = [
        f"* NOR ROM post-layout extracted-RC read at the {corner.name} corner",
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
    if spec.chip_enable and "CE" in names:
        lines.append(
            f"VCE {names['CE']} 0 {_ce_pwl(_rt, stimulus, vdd, edge=spec.flow_through)}"
        )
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


def simulate_pex(
    spec: RomDecoderSpec,
    path: ReadPath,
    parasitics: Mapping[str, NetParasitics],
    stimulus: Stimulus,
    corner: RomCorner,
    osdi: Path,
    watch: Sequence[str],
    out: Path,
    *,
    timeout_s: float = 600.0,
) -> Waveforms:
    """Run one post-layout extracted-RC transient in ``ngspice``."""
    from .rom_timing import OPERATING_POINT_FAILED, Q_NODESETS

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
    fast_solver = spec.sample_feedback or spec.selective_precharge
    guesses = (0.0, 1.0) if fast_solver else (None, *Q_NODESETS)
    klu_ok = fast_solver and _supports_klu(simulator)
    attempts = [
        *((q_nodeset, "1e10", klu_ok) for q_nodeset in guesses),
        (guesses[0], "1e9", klu_ok),
    ]
    done = None
    data: np.ndarray | None = None
    for q_nodeset, rshunt, klu in attempts:
        deck, _ = render_pex_deck(
            spec,
            path,
            parasitics,
            stimulus,
            corner,
            osdi,
            watch,
            q_nodeset=q_nodeset,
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
        )
        combined = done.stdout + done.stderr
        (out / "read.log").write_text(combined)
        if OPERATING_POINT_FAILED.search(combined):
            continue
        if not fast_solver:
            break
        if not done.returncode and waveform.is_file():
            cand = np.loadtxt(waveform, skiprows=1)
            if cand.ndim == 2 and cand[-1, 0] * 1e12 >= stimulus.stop - STOP_TOLERANCE_PS:
                data = cand
                break
    assert done is not None
    if done.returncode or not waveform.is_file():
        raise RuntimeError(
            f"ngspice PEX run failed (exit {done.returncode}); see {out}/read.log"
        )
    if data is None:
        data = np.loadtxt(waveform, skiprows=1)
    if data.ndim != 2 or data[-1, 0] * 1e12 < stimulus.stop - STOP_TOLERANCE_PS:
        raise RuntimeError(f"incomplete PEX transient; see {out}/read.log")
    traces = {name: data[:, i + 1] for i, name in enumerate(watch)}
    return Waveforms(data[:, 0] * 1e12, traces, corner.vdd)


def _simulate_analytical(
    spec: RomDecoderSpec,
    path: ReadPath,
    stimulus: Stimulus,
    corner: RomCorner,
    osdi: Path,
    watch: Sequence[str],
    out: Path,
    *,
    timeout_s: float = 600.0,
) -> Waveforms:
    """Run the analytical wire-RC deck, injecting ``VCE`` only if absent upstream."""
    if not spec.chip_enable:
        return simulate(
            spec, path, stimulus, corner, osdi, watch, out, timeout_s=timeout_s
        )
    probe_deck, _ = render_deck(spec, path, stimulus, corner, osdi, watch)
    if "\nVCE " in probe_deck:
        return simulate(
            spec, path, stimulus, corner, osdi, watch, out, timeout_s=timeout_s
        )
    from . import rom_timing as _rt
    from .rom_timing import OPERATING_POINT_FAILED, Q_NODESETS

    _, (ce_node,) = render_deck(spec, path, stimulus, corner, osdi, ("CE",))
    vce_line = f"VCE {ce_node} 0 {_ce_pwl(_rt, stimulus, corner.vdd)}"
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
    fast_solver = spec.sample_feedback or spec.selective_precharge
    guesses = (0.0, 1.0) if fast_solver else (None, *Q_NODESETS)
    klu_ok = fast_solver and _supports_klu(simulator)
    attempts = [
        *((q_nodeset, "1e10", klu_ok) for q_nodeset in guesses),
        (guesses[0], "1e9", klu_ok),
    ]
    done = None
    data: np.ndarray | None = None
    for q_nodeset, rshunt, klu in attempts:
        deck, _ = render_deck(
            spec,
            path,
            stimulus,
            corner,
            osdi,
            watch,
            q_nodeset=q_nodeset,
            klu=klu,
            rshunt=rshunt,
        )
        deck_lines = deck.splitlines()
        insert_at = next(
            (i + 1 for i, ln in enumerate(deck_lines) if ln.startswith("VRESETN ")),
            len(deck_lines),
        )
        deck_lines.insert(insert_at, vce_line)
        (out / "read.sp").write_text("\n".join(deck_lines) + "\n")
        waveform.unlink(missing_ok=True)
        done = subprocess.run(
            [simulator, "-b", "read.sp"],
            cwd=out,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = done.stdout + done.stderr
        (out / "read.log").write_text(combined)
        if OPERATING_POINT_FAILED.search(combined):
            continue
        if not fast_solver:
            break
        if not done.returncode and waveform.is_file():
            cand = np.loadtxt(waveform, skiprows=1)
            if cand.ndim == 2 and cand[-1, 0] * 1e12 >= stimulus.stop - STOP_TOLERANCE_PS:
                data = cand
                break
    assert done is not None
    if done.returncode or not waveform.is_file():
        raise RuntimeError(
            f"ngspice analytical run failed (exit {done.returncode}); see {out}/read.log"
        )
    if data is None:
        data = np.loadtxt(waveform, skiprows=1)
    if data.ndim != 2 or data[-1, 0] * 1e12 < stimulus.stop - STOP_TOLERANCE_PS:
        raise RuntimeError(f"incomplete analytical transient; see {out}/read.log")
    traces = {name: data[:, i + 1] for i, name in enumerate(watch)}
    return Waveforms(data[:, 0] * 1e12, traces, corner.vdd)


# ── Stage 4: End-to-end PEX-vs-analytical comparison & discrepancy report ────
def _measure_clk_q(
    w: Waveforms, stimulus: Stimulus, net: str
) -> tuple[float, float]:
    """Measure ``clk_q_rise`` (read 2) and ``clk_q_fall`` (read 1) on ``net``."""
    settle = stimulus.slew / 2.0
    t_fall = w.crossing(net, stimulus.rise(1) + settle, stimulus.rise(2), rising=False)
    t_rise = w.crossing(net, stimulus.rise(2) + settle, stimulus.stop, rising=True)
    if t_rise is None or t_fall is None:
        raise RuntimeError(f"{net} failed to switch both edges (rise={t_rise}, fall={t_fall})")
    return t_rise - (stimulus.rise(2) + settle), t_fall - (stimulus.rise(1) + settle)


_BOT_ARRAY_RE = re.compile(r"^MA[LR]_W\d+_B(\d+)$")


def _pex_read_path(
    spec: RomDecoderSpec,
    programmed: Iterable[tuple[int, int]],
    words: Sequence[int],
    bits: Sequence[int],
) -> ReadPath:
    """Reduce a macro to reads of ``words`` watching ``bits``, ensuring bottom-bank
    data bitlines use ``lane.phys_bit_of(bit, way)`` even when upstream
    ``rom_timing.read_path`` has not yet shifted by ``lane.data_phys_offset``."""
    sites = list(programmed)
    path = read_path(spec, sites, words, bits)
    if not spec.control:
        return path
    lane = spec.sense_lane
    if lane.data_phys_offset == 0:
        return path
    bot_bits = [b for b in bits if b < spec.bot_bits]
    if not bot_bits:
        return path
    kept_wls = {spec.map_site(w, 0)[0] for w in words}
    expected_bot_phys = {
        lane.phys_bit_of(b, way) for b in bot_bits for way in range(spec.mux)
    } | {spec.replica_bit}
    site_set = set(sites)
    need_phys = {
        spec.map_site(w, b)[1]
        for w, b in site_set
        if b in bot_bits and spec.map_site(w, b)[0] in kept_wls
    }
    kept_bot_phys = {
        int(m[1]) for d in path.devices if (m := _BOT_ARRAY_RE.match(d.name))
    }
    if kept_bot_phys <= expected_bot_phys and need_phys <= kept_bot_phys:
        return path

    from .rom_netlist import rom_macro_devices
    from .rom_timing import _ARRAY, _DECODER, _LEAF, _ROW

    every = rom_macro_devices(spec, sites)
    bot_leaves = set(bot_bits) | {lane.replica_leaf}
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
            top_lane.phys_bit_of(leaf, way)
            for leaf in top_leaves
            for way in range(spec.mux)
        }
        top_rows = {top_lane.leaf_plan[leaf].row for leaf in top_leaves}
    lines = {f"WL<{wl}>" for wl in kept_wls}

    def keep(d: Any) -> bool:
        if match := _ARRAY.match(d.name):
            is_top = match[1].startswith("T")
            phys = int(match[2])
            return d.gate in lines and phys in (
                top_phys_bits if is_top else expected_bot_phys
            )
        if (
            d.name.startswith(("MAL_ISO", "MAR_ISO", "MATL_ISO", "MATR_ISO"))
            or d.gate.endswith("_EDGE_G")
        ):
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


def _sites_for_bit_way(
    spec: RomDecoderSpec, bit: int, way: int
) -> tuple[list[tuple[int, int]], tuple[int, int, int], tuple[int, int, int]]:
    """Program worst-case bitline image for logical ``bit`` on mux ``way``."""
    wl_words = spec.wl_words
    w_one = (way << spec.wl_address_bits) | 0
    w_zero = (way << spec.wl_address_bits) | (wl_words - 1)
    sites = [
        (w, b)
        for w in range(spec.array.words)
        for b in range(spec.array.bits)
        if not (b == bit and w == w_zero)
    ]
    return sites, (w_one, w_zero, w_one), (1, 0, 1)


def _search_min_periods(
    *,
    spec: RomDecoderSpec,
    path: ReadPath,
    parasitics: Mapping[str, NetParasitics],
    base_stim: Stimulus,
    base_half: float,
    expected: Sequence[int],
    corner: RomCorner,
    osdi_path: Path,
    q_net: str,
    spice_dir: Path,
    tag: str,
    resolution_ps: float,
    jobs: int,
    timeout_s: float,
) -> tuple[float, float, float | None]:
    """Search 50%-duty ``min_period`` for both analytical and extracted-RC decks."""
    hi_per = 2.0 * base_half
    lo_per = max(2.0 * base_stim.slew, 150.0)
    counter = [0]

    def run_one(args: tuple[str, int, float]) -> bool:
        mode, idx, v = args
        st = replace(base_stim, low=v / 2.0, high=v / 2.0, tail=base_half)
        run_dir = spice_dir / f"{tag}_{mode}_p{idx}"
        try:
            if mode == "ana":
                wf = _simulate_analytical(
                    spec, path, st, corner, osdi_path, (q_net,), run_dir,
                    timeout_s=timeout_s,
                )
            else:
                wf = simulate_pex(
                    spec, path, parasitics, st, corner, osdi_path, (q_net,), run_dir,
                    timeout_s=timeout_s,
                )
            return not read_errors(wf, st, expected, net=q_net)
        except (RuntimeError, subprocess.TimeoutExpired):
            return False

    def make_checker(mode: str):
        def check(vals: Sequence[float]) -> list[bool]:
            tasks = []
            for v in vals:
                counter[0] += 1
                tasks.append((mode, counter[0], v))
            if jobs <= 1 or len(tasks) <= 1:
                return [run_one(t) for t in tasks]
            with ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
                return list(pool.map(run_one, tasks))

        return check

    pts = max(2, jobs)
    ana_per = round(
        search_limit(make_checker("ana"), lo_per, hi_per, points=pts, resolution=resolution_ps),
        1,
    )
    pex_per = round(
        search_limit(make_checker("pex"), lo_per, hi_per, points=pts, resolution=resolution_ps),
        1,
    )
    per_delta = (
        round(100.0 * (pex_per - ana_per) / ana_per, 1) if ana_per > 0 else None
    )
    return ana_per, pex_per, per_delta


def _summarize_net_classes(
    parasitics: Mapping[str, NetParasitics],
) -> tuple[NetClassComparison, ...]:
    by_class: dict[str, list[NetParasitics]] = defaultdict(list)
    for p in parasitics.values():
        by_class[p.net_class].append(p)
    out: list[NetClassComparison] = []
    for cls in sorted(by_class):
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
        out.append(
            NetClassComparison(
                net_class=cls,
                count=len(items),
                pex_r_mean_ohm=round(r_mean, 2),
                pex_r_max_ohm=round(max(r_vals), 2),
                analytical_r_mean_ohm=None if r_ana_mean is None else round(r_ana_mean, 2),
                r_delta_pct=None if r_delta is None else round(r_delta, 1),
                pex_c_mean_ff=round(c_mean, 3),
                pex_c_max_ff=round(max(c_vals), 3),
                analytical_c_mean_ff=None if c_ana_mean is None else round(c_ana_mean, 3),
                c_delta_pct=None if c_delta is None else round(c_delta, 1),
            )
        )
    return tuple(out)


def compare_macro_pex(
    spec: RomDecoderSpec,
    output_dir: str | Path,
    *,
    corners: Sequence[str] = ("typical", "slow"),
    osdi: Path | None = None,
    stack_cap: Mapping[str, float] | None = None,
    measure_min_period: bool = True,
    period_resolution_ps: float = 20.0,
    check_both_banks: bool = True,
    check_mux_ways: Sequence[int] | None = None,
    jobs: int = 4,
    timeout_s: float = 600.0,
) -> MacroPexReport:
    """Run full post-layout PEX extraction + BSIM-CMG SPICE timing comparison
    against :mod:`~chipforge_asap7.devices.rom_timing` analytical wire-RC."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    osdi_path = osdi or find_default_osdi(out / "model")

    lvs, parasitics, bridges, extracted_fins, total_rext = extract_macro_parasitics(
        spec, out / "pex", stack_cap=stack_cap, timeout=timeout_s
    )
    net_classes = _summarize_net_classes(parasitics)

    # Determine which (bit, bank, mux_way) probes to run
    bits_to_check: list[tuple[int, str]] = [(0, "bottom")]
    if check_both_banks and spec.banks == 2:
        bits_to_check.append((spec.bot_bits, "top"))
    if check_mux_ways is None:
        ways = (0, spec.mux - 1) if spec.mux > 1 else (0,)
    else:
        ways = tuple(check_mux_ways)

    timing_rows: list[CornerPexComparison] = []
    discrepancies: list[Discrepancy] = []

    # Flag >10% parasitic class discrepancies
    for nc in net_classes:
        if nc.r_delta_pct is not None and abs(nc.r_delta_pct) > DISCREPANCY_THRESHOLD * 100:
            discrepancies.append(
                Discrepancy(
                    category="parasitic_R",
                    metric=f"{nc.net_class}.R_eff",
                    analytical=nc.analytical_r_mean_ohm,
                    pex=nc.pex_r_mean_ohm,
                    delta_pct=nc.r_delta_pct,
                    severity="warning" if nc.r_delta_pct > 0 else "info",
                    detail=(
                        f"{nc.net_class} extracted R ({nc.pex_r_mean_ohm:.1f} ohm) differs "
                        f"by {nc.r_delta_pct:+.1f}% from rom_timing analytical "
                        f"({nc.analytical_r_mean_ohm:.1f} ohm)"
                    ),
                )
            )
        if nc.c_delta_pct is not None and abs(nc.c_delta_pct) > DISCREPANCY_THRESHOLD * 100:
            discrepancies.append(
                Discrepancy(
                    category="parasitic_C",
                    metric=f"{nc.net_class}.C_total",
                    analytical=nc.analytical_c_mean_ff,
                    pex=nc.pex_c_mean_ff,
                    delta_pct=nc.c_delta_pct,
                    severity="warning" if nc.c_delta_pct > 0 else "info",
                    detail=(
                        f"{nc.net_class} extracted C ({nc.pex_c_mean_ff:.3f} fF) differs "
                        f"by {nc.c_delta_pct:+.1f}% from rom_timing analytical "
                        f"({nc.analytical_c_mean_ff:.3f} fF)"
                    ),
                )
            )

    # Flag >10% dual-bank M5 bridge discrepancies
    for br in bridges:
        if (
            br.analytical_branch_r_ohm > 0
            and abs(br.top_r_delta_pct) > DISCREPANCY_THRESHOLD * 100
        ):
            discrepancies.append(
                Discrepancy(
                    category="bank_bridge_R",
                    metric=f"{br.net}.top_bank_R",
                    analytical=br.analytical_branch_r_ohm,
                    pex=br.top_r_eff_ohm,
                    delta_pct=br.top_r_delta_pct,
                    severity="warning" if br.top_r_delta_pct > 0 else "info",
                    detail=(
                        f"banks=2 M5 bridge on {br.net} (L_M5={br.m5_length_um:.2f} um, "
                        f"R_bridge={br.bridge_r_ohm:.1f} ohm) yields top-bank R="
                        f"{br.top_r_eff_ohm:.1f} ohm vs analytical {br.analytical_branch_r_ohm:.1f} ohm "
                        f"({br.top_r_delta_pct:+.1f}%)"
                    ),
                )
            )

    # Run BSIM-CMG 107 SPICE comparisons across corners, banks, and mux ways
    edge = spec.flow_through
    probe_specs: list[
        tuple[int, str, int, str, ReadPath, tuple[int, int, int], str, RomCorner, float, Stimulus, str]
    ] = []
    for bit, bank in bits_to_check:
        lane = spec.top_sense_lane if bank == "top" else spec.sense_lane
        leaf = bit - spec.bot_bits if bank == "top" else bit
        for way in ways:
            phys = lane.phys_bit_of(leaf, way)
            bl_layer = next((p.layer for p in lane.plan if p.bit == phys), "M4")
            sites, reads, expected = _sites_for_bit_way(spec, bit, way)
            path = _pex_read_path(spec, sites, (reads[0], reads[1]), (bit,))
            q_net = f"Q[{bit}]"
            for corner_name in corners:
                corner = CORNERS[corner_name]
                base_half = 800.0 if corner_name == "slow" else 600.0
                base_stim = Stimulus(
                    reads,
                    low=base_half,
                    high=base_half,
                    load_ff=NOMINAL_LOAD_FF,
                    tail=base_half,
                    edge=edge,
                )
                tag = f"{corner_name}_{bank}_b{bit}_w{way}"
                probe_specs.append(
                    (
                        bit,
                        bank,
                        way,
                        bl_layer,
                        path,
                        expected,
                        q_net,
                        corner,
                        base_half,
                        base_stim,
                        tag,
                    )
                )

    def _run_sim_task(
        task: tuple[str, ReadPath, Stimulus, RomCorner, str]
    ) -> Waveforms:
        mode, path, stim, corner, tag = task
        if mode == "ana":
            return _simulate_analytical(
                spec,
                path,
                stim,
                corner,
                osdi_path,
                (q_net_for_tag[tag],),
                out / "spice" / f"{tag}_ana",
                timeout_s=timeout_s,
            )
        return simulate_pex(
            spec,
            path,
            parasitics,
            stim,
            corner,
            osdi_path,
            (q_net_for_tag[tag],),
            out / "spice" / f"{tag}_pex",
            timeout_s=timeout_s,
        )

    q_net_for_tag = {p[10]: p[6] for p in probe_specs}
    sim_tasks = [
        (mode, p[4], p[9], p[7], p[10])
        for p in probe_specs
        for mode in ("ana", "pex")
    ]
    if jobs <= 1 or len(sim_tasks) <= 1:
        sim_results = [_run_sim_task(t) for t in sim_tasks]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(sim_tasks))) as pool:
            sim_results = list(pool.map(_run_sim_task, sim_tasks))

    for idx, (
        bit,
        bank,
        way,
        bl_layer,
        path,
        expected,
        q_net,
        corner,
        base_half,
        base_stim,
        tag,
    ) in enumerate(probe_specs):
        corner_name = corner.name
        w_ana = sim_results[2 * idx]
        w_pex = sim_results[2 * idx + 1]
        ana_errs = read_errors(w_ana, base_stim, expected, net=q_net)
        ana_rise, ana_fall = _measure_clk_q(w_ana, base_stim, q_net)
        pex_errs = read_errors(w_pex, base_stim, expected, net=q_net)
        pex_rise, pex_fall = _measure_clk_q(w_pex, base_stim, q_net)

        ana_max = max(ana_rise, ana_fall)
        pex_max = max(pex_rise, pex_fall)
        cq_delta = 100.0 * (pex_max - ana_max) / ana_max if ana_max > 0 else 0.0

        ana_per: float | None = None
        pex_per: float | None = None
        per_delta: float | None = None
        if measure_min_period and edge and way == ways[0]:
            ana_per, pex_per, per_delta = _search_min_periods(
                spec=spec,
                path=path,
                parasitics=parasitics,
                base_stim=base_stim,
                base_half=base_half,
                expected=expected,
                corner=corner,
                osdi_path=osdi_path,
                q_net=q_net,
                spice_dir=out / "spice",
                tag=tag,
                resolution_ps=period_resolution_ps,
                jobs=jobs,
                timeout_s=timeout_s,
            )

        timing_rows.append(
            CornerPexComparison(
                corner=corner_name,
                bit=bit,
                bank=bank,
                mux_way=way,
                bitline_layer=bl_layer,
                analytical_clk_q_rise_ps=round(ana_rise, 2),
                analytical_clk_q_fall_ps=round(ana_fall, 2),
                pex_clk_q_rise_ps=round(pex_rise, 2),
                pex_clk_q_fall_ps=round(pex_fall, 2),
                clk_q_delta_pct=round(cq_delta, 1),
                analytical_min_period_ps=ana_per,
                pex_min_period_ps=pex_per,
                min_period_delta_pct=per_delta,
                analytical_passed=not ana_errs,
                pex_passed=not pex_errs,
                pex_errors=tuple(pex_errs),
            )
        )

        if pex_errs:
            discrepancies.append(
                Discrepancy(
                    category="functional",
                    metric=f"{tag}.read",
                    analytical=ana_max,
                    pex=pex_max,
                    delta_pct=cq_delta,
                    severity="error",
                    detail=f"PEX read error on {tag}: {pex_errs[0]}",
                )
            )
        elif abs(cq_delta) > DISCREPANCY_THRESHOLD * 100:
            discrepancies.append(
                Discrepancy(
                    category="timing_clk_q",
                    metric=f"{tag}.clk_q",
                    analytical=round(ana_max, 2),
                    pex=round(pex_max, 2),
                    delta_pct=round(cq_delta, 1),
                    severity="warning" if cq_delta > 0 else "info",
                    detail=(
                        f"{tag} PEX clk_q={pex_max:.1f} ps vs analytical "
                        f"{ana_max:.1f} ps ({cq_delta:+.1f}%)"
                    ),
                )
            )
        if (
            per_delta is not None
            and abs(per_delta) > DISCREPANCY_THRESHOLD * 100
        ):
            discrepancies.append(
                Discrepancy(
                    category="timing_min_period",
                    metric=f"{tag}.min_period",
                    analytical=ana_per,
                    pex=pex_per,
                    delta_pct=per_delta,
                    severity="warning" if per_delta > 0 else "info",
                    detail=(
                        f"{tag} PEX min_period={pex_per:.1f} ps vs analytical "
                        f"{ana_per:.1f} ps ({per_delta:+.1f}%)"
                    ),
                )
            )

    report = MacroPexReport(
        macro=spec.macro_name,
        words=spec.array.words,
        bits=spec.array.bits,
        fins=spec.array.bitcell.fins,
        mux=spec.mux,
        banks=spec.banks,
        lvs_matched=lvs.matched,
        extracted_fins=extracted_fins,
        extracted_signal_nets=len(parasitics),
        total_rext=total_rext,
        stack_cap_ff_per_um=dict(DEFAULT_STACK_CAP_FF_PER_UM, **(stack_cap or {})),
        net_classes=net_classes,
        bank_bridges=tuple(bridges),
        timing=tuple(timing_rows),
        discrepancies=tuple(discrepancies),
        nets=parasitics,
    )
    (out / "pex_comparison.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for NOR ROM post-layout PEX vs analytical verification."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--words", type=int, default=64)
    parser.add_argument("--bits", type=int, default=16)
    parser.add_argument("--fins", type=int, default=1)
    parser.add_argument("--mux", type=int, default=1)
    parser.add_argument("--banks", type=int, default=1)
    parser.add_argument("--selective-precharge", action="store_true")
    parser.add_argument("--prech-delay", type=int, default=None)
    parser.add_argument("--chip-enable", action="store_true")
    parser.add_argument("--m5-mesh", action="store_true")
    parser.add_argument("--m5-mesh-pitch-um", type=float, default=10.0)
    parser.add_argument(
        "--periph-vt",
        choices=("rvt", "lvt", "slvt"),
        default=None,
    )
    parser.add_argument("--skew-sense", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("/tmp/nor_rom_pex"))
    parser.add_argument("--corners", nargs="+", default=["typical", "slow"])
    parser.add_argument("--no-min-period", action="store_true")
    args = parser.parse_args(argv)

    spec = RomDecoderSpec(
        RomArraySpec(args.words, args.bits, RomBitcellSpec(fins=args.fins)),
        mux=args.mux,
        banks=args.banks,
        flow_through=True,
        edge_pins=True,
        selective_precharge=args.selective_precharge,
        prech_delay=args.prech_delay,
        chip_enable=args.chip_enable,
        m5_mesh=args.m5_mesh,
        m5_mesh_pitch_um=args.m5_mesh_pitch_um,
        periph_vt=args.periph_vt,
        skew_sense=args.skew_sense,
    )
    report = compare_macro_pex(
        spec,
        args.out,
        corners=args.corners,
        measure_min_period=not args.no_min_period,
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
