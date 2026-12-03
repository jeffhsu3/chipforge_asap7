"""A programmed B-ROM macro's deliverables, and the part that programming leaves alone.

Mirrors ``chipforge_asap7.devices.rom_package`` for the blocked-ROM compiler:
writes deterministic ``macro.gds``, data-site-V2/V3-stripped ``abstract.gds``,
``macro.lef``, ``abstract.lef``, ``macro.v``, ``macro_{tt,ff,ss}.lib``,
``macro.cdl``, and ``manifest.json`` (including ``read`` contract, per-corner
``timing`` & ``power``, ``artifacts.macro.liberty``, and data-site-scoped
``frozen_geometry_sha256``), running ``flat=True`` KLayout LVS by default.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from ..layout.layers import LAYERS, require_gdspy
from .abstract import (
    PROGRAMMING_LAYERS,
    abstract_name,
    frozen_geometry_sha256,
    is_data_selector_cell,
    strip_data_vias,
)
from .compact import compact_periphery
from .compiler import (
    BromSpec,
    cgen_circuit,
    decoder_circuit,
    macro_circuit,
    output_circuit,
    selector_map,
)
from .controller import clocked_macro_circuit, controller_circuit
from .dense_macro import dense_macro_layout, verify_dense_routes
from .distribution import size_control_distribution
from .output_register import output_register_circuit
from .periphery import build_periphery, periphery_plan
from .pruned_macro import pruned_macro_circuit
from .replica import ReplicaSpec, default_replica_spec, self_timed_macro_circuit
from .selector import default_selector_plan
from .views import (
    CORNERS,
    MEASURED_MARGIN,
    BromTimingEstimate,
    _pin_column_um,
    brom_macro_views,
    estimate_timing,
    macro_lef,
    normalize_corner,
    rename_lef_macro,
)
from .wire_rc import size_wire_rc_distribution

__all__ = [
    "PROGRAMMING_LAYERS",
    "frozen_geometry_sha256",
    "load_timing_report",
    "read_contract",
    "words_from_pattern",
    "write_brom_package",
]

#: Written into each GDS, so one input gives one file byte for byte.
_TIMESTAMP = datetime(2000, 1, 1, tzinfo=UTC)

#: How long `run_lvs` may take on large macros.
_LVS_TIMEOUT_S = 4 * 3600


def read_contract(
    spec: BromSpec,
    *,
    self_timed: bool = True,
    clocked: bool = False,
) -> dict[str, Any] | None:
    """The read contract kept by the macro, in the terms of chipforge's
    ``ROMMacroInterface``; ``None`` when the macro lacks ``registered_output``
    and ``read_mode='edge_flow_through'``, or uses external read phases.

    With ``registered_output=True`` on a clocked or self-timed B-ROM, it is a
    two-phase read: ``CLK`` high precharges, ``CLK`` falling latches ``A`` and
    evaluates during ``CLK`` low, and ``Q`` updates on the next ``CLK`` rise
    (``latency=1``, ``addr_hold_edge="fall"``, active-low ``RESETN``).
    With ``read_mode="edge_flow_through"``, ``CLK`` rising latches ``A`` and
    starts a self-ending read whose output holds directly in the sample latches
    (``latency=1``, ``addr_hold_edge="rise"``, active-low ``RESETN``).
    """
    if not (self_timed or clocked):
        return None
    if spec.read_mode == "edge_flow_through":
        contract, hold = "edge_flow_through", "rise"
    elif spec.registered_output:
        contract, hold = "two_phase", "fall"
    else:
        return None
    out: dict[str, Any] = {
        "contract": contract,
        "latency": 1,
        "addr_hold_edge": hold,
        "reset": {"pin": "RESETN", "active": "low"},
    }
    if spec.chip_enable:
        out["chip_enable"] = {"pin": "CE", "active": "high"}
    return out


def words_from_pattern(
    spec: BromSpec, pattern: Literal["none", "all", "checker"] = "checker"
) -> list[int]:
    """Generate deterministic test words for `spec` matching ``rom_package`` patterns."""
    if pattern == "none":
        return [0] * spec.depth
    mask = (1 << spec.bits) - 1
    if pattern == "all":
        return [mask] * spec.depth
    if pattern == "checker":
        return [
            sum((1 << b) for b in range(spec.bits) if (w + b) % 2)
            for w in range(spec.depth)
        ]
    raise ValueError(f"unknown pattern {pattern!r}; expected none, all, or checker")


def load_timing_report(
    path: Path, spec: BromSpec | None = None
) -> dict[str, Any]:
    """Load a B-ROM characterization timing JSON keyed by canonical corner names.

    Accepts both:
    - Multi-corner reports: ``{"corners": {"typical": ..., "fast": ..., "slow": ...}}``
      (also accepting ``tt``/``ff``/``ss`` keys and optional ``spec`` check).
    - Single-corner ``brom.liberty_characterization`` reports:
      ``{"corner": "TT"|"FF"|"SS", "clk_to_q": {...}, ...}``.
    """
    from .liberty_characterization import _characterization_from_report

    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise TypeError(f"timing report {path} must contain a JSON object")
    if spec is not None and "spec" in raw and isinstance(raw["spec"], dict):
        expected = asdict(spec)
        for key, value in raw["spec"].items():
            if key in expected and expected[key] != value:
                raise ValueError(
                    f"timing report spec mismatch on {key}: "
                    f"report has {value!r}, macro has {expected[key]!r}"
                )
    out: dict[str, Any] = {}
    if "corners" in raw and isinstance(raw["corners"], dict):
        for cname, entry in raw["corners"].items():
            canon = normalize_corner(str(cname))
            if not isinstance(entry, dict):
                raise TypeError(f"corner {cname!r} entry must be a JSON object")
            if "clk_to_q" in entry:
                out[canon] = _characterization_from_report(entry)
            else:
                out[canon] = entry
        if not out:
            raise ValueError(f"timing report {path} has empty corners dict")
        return out
    if "clk_to_q" in raw and "corner" in raw:
        canon = normalize_corner(str(raw["corner"]))
        out[canon] = _characterization_from_report(raw)
        return out
    raise ValueError(
        f"unrecognized B-ROM timing report schema in {path}: "
        "expected 'corners' dict or single-corner 'corner'+'clk_to_q'"
    )


def _write_abstract_gds_from_lib(
    spec: BromSpec,
    top: Any,
    lib: Any,
    abstract_cell: str,
    path: Path,
) -> None:
    """Derive the unprogrammed abstract GDS directly from the built image `lib`.

    Strips ONLY selector-array data-site V2/V3 polygons from the data selector
    array child cells (leaving fixed drain/gate V2s, replica V2/V3s, and all
    periphery V2/V3s untouched), renames `top` and data selector array cells to
    stable content-free names, and writes with ``_TIMESTAMP`` for determinism.
    """
    plan = default_selector_plan(spec.fins, spec.vt)
    old_top = top.name
    rename: dict[str, str] = {}
    for cell_name in lib.cells:
        if cell_name == old_top:
            rename[cell_name] = abstract_cell
        elif cell_name.startswith(f"{old_top}_"):
            rename[cell_name] = abstract_cell + cell_name.removeprefix(old_top)
    for ref in top.references:
        if hasattr(ref, "columns"):
            continue
        child = ref.ref_cell
        suffix = is_data_selector_cell(child.name)
        if suffix is None:
            continue
        is_bot = suffix.startswith("bot_")
        side = suffix[-1]
        blocks = spec.bottom_blocks if is_bot else spec.top_blocks
        columns = spec.left_columns if side == "L" else (spec.columns - spec.left_columns)
        strip_data_vias(child, plan, blocks, columns)
        rename[child.name] = f"{abstract_cell}_selector_{suffix}"
    for old, new in rename.items():
        if old in lib.cells:
            lib.cells[old].name = new
    lib.cells = dict(
        sorted((rename.get(key, key), cell) for key, cell in lib.cells.items())
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(path), timestamp=_TIMESTAMP)


def _write_abstract(
    spec: BromSpec,
    circuit_name: str,
    top: Any,
    lib: Any,
    out: Path,
    *,
    lef: str,
    write_files: bool = True,
) -> dict[str, Any]:
    """Compute abstract metadata and optionally write ``abstract.lef`` & ``abstract.gds``."""
    name = abstract_name(circuit_name)
    frozen = frozen_geometry_sha256(top, spec=spec)
    abstract_lef = rename_lef_macro(lef, circuit_name, name)
    if write_files:
        (out / "abstract.lef").write_text(abstract_lef)
        _write_abstract_gds_from_lib(spec, top, lib, name, out / "abstract.gds")
    return {
        "cell": name,
        "lef": "abstract.lef",
        "gds": "abstract.gds",
        "lef_sha256": sha256(abstract_lef.encode()).hexdigest(),
        "frozen_geometry_sha256": frozen,
        "programming_layers": {
            layer: [LAYERS[layer]["layer"], LAYERS[layer]["datatype"]]
            for layer in PROGRAMMING_LAYERS
        },
    }


def _timing_corner_entry(
    corner: str,
    est: BromTimingEstimate,
    measured: Any | None,
    report_sha: str | None,
) -> dict[str, Any]:
    c_est = est.at(corner)
    if measured is None:
        return {
            "source": "estimate",
            "report_sha256": None,
            "clk_q_ps": round(c_est.clk_q, 3),
            "min_low_ps": round(c_est.min_low, 3),
            "min_high_ps": round(c_est.min_high, 3),
            "min_period_ps": round(c_est.min_period, 3),
            "setup_ps": round(c_est.setup, 3),
            "hold_ps": round(c_est.hold, 3),
        }
    if hasattr(measured, "clk_to_q"):
        from .liberty import INDEX_LOADS_FF, INDEX_SLEWS_PS

        mid_slew = INDEX_SLEWS_PS[1]
        nom_load = INDEX_LOADS_FF[1]
        r_val = measured.clk_to_q.value(mid_slew, nom_load, "rise")
        f_val = measured.clk_to_q.value(mid_slew, nom_load, "fall")
        clk_q = MEASURED_MARGIN * max(float(r_val or 0.0), float(f_val or 0.0))
        min_lo = (
            MEASURED_MARGIN * float(measured.mpw_low_ps)
            if measured.mpw_low_ps is not None
            else c_est.min_low
        )
        min_hi = (
            MEASURED_MARGIN * float(measured.mpw_high_ps)
            if measured.mpw_high_ps is not None
            else c_est.min_high
        )
        mp = getattr(measured, "min_period_ps", None)
        min_p = MEASURED_MARGIN * float(mp) if mp is not None else min_lo + min_hi
        setup = (
            max(float(measured.setup_ps) * MEASURED_MARGIN, 10.0)
            if measured.setup_ps is not None
            else c_est.setup
        )
        hold = (
            max(float(measured.hold_ps) * MEASURED_MARGIN, 10.0)
            if measured.hold_ps is not None
            else c_est.hold
        )
        return {
            "source": "spice",
            "report_sha256": report_sha,
            "clk_q_ps": round(clk_q, 3),
            "min_low_ps": round(min_lo, 3),
            "min_high_ps": round(min_hi, 3),
            "min_period_ps": round(min_p, 3),
            "setup_ps": round(setup, 3),
            "hold_ps": round(hold, 3),
        }
    # 1-D CornerTiming-style dict/record
    get = measured.get if isinstance(measured, dict) else lambda k, d=None: getattr(measured, k, d)
    rise = get("clk_q_rise")
    fall = get("clk_q_fall")
    nom_idx = 1 if rise and len(rise) > 1 else 0
    clk_q = MEASURED_MARGIN * max(float(rise[nom_idx]), float(fall[nom_idx]))
    min_lo = MEASURED_MARGIN * float(get("min_low"))
    min_hi = MEASURED_MARGIN * float(get("min_high"))
    mp = get("min_period")
    min_p = MEASURED_MARGIN * float(mp) if mp is not None else min_lo + min_hi
    setup = max(float(get("setup")) * MEASURED_MARGIN, 10.0)
    hold = max(float(get("hold")) * MEASURED_MARGIN, 10.0)
    return {
        "source": "spice",
        "report_sha256": report_sha,
        "clk_q_ps": round(clk_q, 3),
        "min_low_ps": round(min_lo, 3),
        "min_high_ps": round(min_hi, 3),
        "min_period_ps": round(min_p, 3),
        "setup_ps": round(setup, 3),
        "hold_ps": round(hold, 3),
    }


def _power_corner_entry(
    spec: BromSpec,
    corner: str,
    est: BromTimingEstimate,
    measured: Any | None,
) -> dict[str, Any]:
    c_est = est.at(corner)
    if measured is not None:
        get = measured.get if isinstance(measured, dict) else lambda k, d=None: getattr(measured, k, d)
        read_e = get("read_energy_pj")
        leak_uw = get("leakage_uw")
        if leak_uw is None and get("leakage_nw") is not None:
            leak_uw = float(get("leakage_nw")) / 1000.0
        if read_e is not None:
            re_f = float(read_e)
            lk_f = float(leak_uw) if leak_uw is not None else c_est.leakage_uw
            mp = get("min_period") or get("min_period_ps") or c_est.min_period
            active_mw = re_f / float(mp) * 1000.0 + lk_f * 1e-3
            return {
                "source": "measured",
                "read_energy_pj": round(re_f, 4),
                "fj_per_bit": round(re_f * 1000.0 / spec.bits, 4),
                "leakage_uw": round(lk_f, 6),
                "active_power_mw": round(active_mw, 4),
            }
    return {
        "source": "estimated",
        "read_energy_pj": round(c_est.read_energy_pj, 4),
        "fj_per_bit": round(c_est.bit_energy_fj, 4),
        "leakage_uw": round(c_est.leakage_uw, 6),
        "active_power_mw": round(
            c_est.read_energy_pj / c_est.min_period * 1000.0 + c_est.leakage_uw * 1e-3,
            4,
        ),
    }


def _run_drc(gds: Path, cell: str, out: Path, role: str, record: dict[str, Any]) -> bool:
    from ..verification.drc import drc_counts, run_gdscheck

    violations = run_gdscheck(gds, out / "drc" / role, cell_name=cell)
    record["drc"] = dict(drc_counts(violations))
    return bool(violations)


def _run_lvs(
    gds: Path,
    reference: Path,
    cell: str,
    pins_expected: Sequence[str],
    out: Path,
    role: str,
    record: dict[str, Any],
    *,
    flat: bool = True,
) -> bool:
    from ..verification.lvs import run_lvs
    from ..verification.lvs_report import summarize_lvsdb

    try:
        result = run_lvs(
            gds,
            reference,
            out / "lvs" / role,
            cell_name=cell,
            merge_fin_diffusion=True,
            flat=flat,
            timeout=_LVS_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        record["lvs"] = "timed_out"
        record["periphery_route_connectivity"] = "timed_out"
        if role == "macro":
            record["array_route_connectivity"] = "timed_out"
        return True
    summary = summarize_lvsdb(result.report)
    renamed = [p for c in summary["circuits"] for p in c["renamed_pins"]]
    pins = {
        line.removeprefix("* pin ").strip()
        for line in result.extracted_netlist.read_text().splitlines()
        if line.startswith("* pin ")
    }
    missing = sorted(set(pins_expected) - pins)
    extra = sorted(pins - set(pins_expected))
    record["missing_pins"] = missing
    record["extra_pins"] = extra
    matched = result.matched and not renamed and not missing and not extra
    record["lvs"] = "passed" if matched else "failed"
    record["periphery_route_connectivity"] = record["lvs"]
    if role == "macro":
        record["array_route_connectivity"] = record["lvs"]
    record["renamed_pins"] = renamed
    return not matched


def write_brom_package(
    spec: BromSpec,
    words: Sequence[int],
    out: Path,
    *,
    self_timed: bool = True,
    clocked: bool = False,
    pruned: bool = False,
    pruned_periphery_vt: str | None = None,
    pruned_crit_vt: str | None = None,
    replica: ReplicaSpec | None = None,
    compact: bool = False,
    sized_controls: bool = False,
    wire_rc_controls: bool = False,
    drc: bool = False,
    lvs: bool = False,
    flat_lvs: bool = True,
    timing: Path | None = None,
    timing_report: Path | None = None,
    corners: Sequence[str] = ("typical", "fast", "slow"),
    write_abstract: bool = True,
    emit_subcells: bool = False,
    _layout_fn: Any | None = None,
    _lef_fn: Any | None = None,
) -> bool:
    """Write a complete B-ROM macro package to `out`; returns True if DRC/LVS failed.

    Writes deterministic ``macro.gds``, data-site-V2/V3-stripped ``abstract.gds``
    (unless ``write_abstract=False`` or ``pruned=True``), ``macro.lef``,
    ``abstract.lef``, ``macro.v``, ``macro_{tt,ff,ss}.lib`` (when
    ``spec.registered_output`` is True), ``macro.cdl``, ``macro.lvs.spice``,
    and ``manifest.json``.

    KLayout LVS runs with ``flat=True`` by default (matching ``rom_package.py``).
    """
    if sum(bool(flag) for flag in (self_timed, clocked, pruned)) > 1:
        raise ValueError("choose at most one of self_timed, clocked, pruned")
    if sized_controls and wire_rc_controls:
        raise ValueError("sized_controls and wire_rc_controls are mutually exclusive")
    if spec.registered_output and not (self_timed or clocked):
        raise ValueError("registered_output requires self_timed or clocked")
    if spec.read_mode == "edge_flow_through" and not (self_timed or clocked):
        raise ValueError("edge_flow_through requires self_timed or clocked")
    if spec.chip_enable and not (self_timed or clocked):
        raise ValueError("chip_enable requires self_timed or clocked")
    if spec.selective_precharge and not (self_timed or clocked):
        raise ValueError("selective_precharge requires self_timed or clocked")
    if pruned and (
        spec.read_mode != "two_phase"
        or spec.chip_enable
        or spec.selective_precharge
        or spec.m5_mesh
        or spec.periph_vt is not None
        or spec.auto_size
    ):
        raise ValueError(
            "pruned mode does not support read_mode, chip_enable, selective_precharge, "
            "m5_mesh, periph_vt, or auto_size (use --pruned-periphery-vt / --pruned-crit-vt)"
        )

    corner_keys: list[str] = []
    for raw_c in corners:
        canon = normalize_corner(raw_c)
        if canon not in corner_keys:
            corner_keys.append(canon)
    if not corner_keys:
        corner_keys = list(CORNERS)

    rep = replica or default_replica_spec(spec)
    macro = (
        self_timed_macro_circuit(spec, words, replica=rep)
        if self_timed
        else clocked_macro_circuit(spec, words)
        if clocked
        else pruned_macro_circuit(
            spec,
            words,
            periphery_vt=pruned_periphery_vt,
            crit_vt=pruned_crit_vt,
        )
        if pruned
        else macro_circuit(spec, words)
    )
    if compact:
        compact_periphery(macro)
    if wire_rc_controls:
        size_wire_rc_distribution(macro)
    elif sized_controls:
        size_control_distribution(macro)

    # Validate timing attachments before touching `out`.
    measured = load_timing_report(timing, spec) if timing is not None else {}
    timing_sha = sha256(Path(timing).read_bytes()).hexdigest() if timing is not None else None
    estimate_report = None
    if timing_report is not None:
        from .timing_estimate import attach_estimate

        estimate_report = attach_estimate(timing_report, macro, spec, words)

    circuits: dict[str, Any] = {"macro": macro}
    if emit_subcells and not pruned:
        pvt = spec.effective_periph_vt
        circuits.update(
            {
                "cgen": cgen_circuit(spec.fins, pvt),
                "decoder": decoder_circuit(spec),
                "output": output_circuit(
                    spec.fins,
                    pvt,
                    keeper_fins=spec.keeper_fins,
                    keeper_stack=spec.keeper_stack,
                ),
            }
        )
        if spec.registered_output:
            circuits["output_register"] = output_register_circuit(
                spec.bits, spec.fins, pvt
            )
        if clocked or self_timed:
            circuits["controller"] = controller_circuit(
                spec.fins,
                pvt,
                chip_enable=spec.chip_enable,
                read_mode=spec.read_mode,
                selective_precharge=spec.selective_precharge,
                register_clock=(
                    spec.chip_enable
                    and spec.registered_output
                    and spec.read_mode == "two_phase"
                ),
            )
        if compact:
            for role, circuit in circuits.items():
                if role != "macro":
                    compact_periphery(circuit)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "manifest.json"
    report_path.unlink(missing_ok=True)

    layout_fn = _layout_fn or dense_macro_layout
    macro_top, physical = layout_fn(macro)
    macro_name = macro.name

    est = estimate_timing(
        spec,
        "typical",
        self_timed=self_timed,
        replica=rep if self_timed else None,
        column_um=_pin_column_um(macro, macro_top, physical),
    )
    all_corners = list(CORNERS)
    report: dict[str, Any] = {
        "architecture": "brom",
        "platform": "asap7",
        "depth": spec.depth,
        "num_words": spec.depth,
        "word_bits": spec.bits,
        "physical_word_bits": spec.columns,
        "column_mux": spec.ways,
        "column_mux_in_macro": spec.ways > 1,
        "banks": spec.banks,
        "address_bits": spec.address_bits,
        "spec": asdict(spec),
        "top_cell": macro_name,
        "selector_map": selector_map(spec, words),
        "pins": list(macro.pins),
        "controller": (
            "replica_feedback"
            if self_timed
            else "external_completion_handshake"
            if clocked
            else "external_phases"
        ),
        "registered_output": bool(macro.output_register),
        "output_register": macro.output_register,
        "control_distribution": macro.distribution,
        "sample_distribution": macro.sample_distribution,
        "keeper": (
            {
                "fins": spec.keeper_fins,
                "series_devices": spec.keeper_stack,
                "replica_matched": bool(macro.replica),
                "timing_qualified": False,
            }
            if spec.keeper_fins
            else None
        ),
        "replica_integrated": bool(macro.replica),
        "replica": (
            {
                "blocks": len(macro.replica.selector.mapping),
                "columns": len(macro.replica.selector.mapping[0]),
                "candidate_gates": macro.replica.dummy_loads + 1,
                "dummy_loads": macro.replica.dummy_loads,
                "guard_pairs": macro.replica.guard_pairs,
                "extra_blocks": macro.replica.extra_blocks,
                "latches_per_sample_receiver": max(
                    len(bank["latch_groups"])
                    for bank in macro.sample_distribution["banks"]
                ),
                "candidate": 15,
                "selector_devices": len(macro.replica.selector.device_names) // 2,
                "isolation_devices": len(macro.replica.selector.device_names) // 2,
                "feedback_timing_qualified": False,
            }
            if macro.replica
            else None
        ),
        "layout": "pruned_dense_cmos" if pruned else "dense_cmos_split_selector",
        "selector_plan": asdict(macro.array.plan),
        "array_core_nm": [spec.columns * 108, spec.array_height_nm],
        "periphery_layout": "shared_diffusion_cmos",
        "physical_plan": physical,
        "physical_sha256": physical["physical_sha256"],
        "selector_devices": spec.blocks * spec.columns,
        "isolation_devices": spec.blocks * spec.columns,
        "periphery_devices": len(macro.devices)
        - len(macro.array.device_names)
        - (len(macro.replica.selector.device_names) if macro.replica else 0),
        "periph_vt": spec.effective_periph_vt,
        "read_mode": spec.read_mode,
        "chip_enable": spec.chip_enable,
        "selective_precharge": spec.selective_precharge,
        "auto_size": spec.auto_size,
        "sizing": (
            asdict(macro.brom_sizing)
            if getattr(macro, "brom_sizing", None) is not None
            else None
        ),
        "m5_mesh": physical.get("m5_mesh"),
        "read": read_contract(spec, self_timed=self_timed, clocked=clocked),
        "timing_qualified": False,
        "timing": {
            "report_sha256": timing_sha,
            "wires": "ideal" if measured else None,
            "corners": {
                c: _timing_corner_entry(c, est, measured.get(c), timing_sha)
                for c in all_corners
            },
        },
        "power": {
            "corners": {
                c: _power_corner_entry(spec, c, est, measured.get(c))
                for c in all_corners
            }
        },
        "interface": (
            (
                "CLK rising latches A and starts a self-ending read; "
                + ("selective way precharge; " if spec.selective_precharge else "")
                + ("CE active high; " if spec.chip_enable else "")
                + "Q holds in sample latches; RESETN active low; "
                + (
                    "internal replica feedback"
                    if self_timed
                    else "four external completion inputs"
                )
            )
            if spec.read_mode == "edge_flow_through" and (self_timed or clocked)
            else (
                (
                    "CLK falling latches A, selectively precharges addressed way, and reads; "
                    if spec.selective_precharge
                    else "CLK high precharges, low requests read; "
                )
                + ("CE active high; " if spec.chip_enable else "")
                + "RESETN active low; "
                + (
                    "internal replica feedback"
                    if self_timed
                    else "four external completion inputs"
                )
            )
            if (self_timed or clocked)
            else "PRECHN active low; EVAL and SAMPLE active high; nonoverlapping read phases"
        ),
        "frozen_geometry_sha256": None,
        "artifacts": {},
        "abstract": None,
    }
    if estimate_report is not None:
        report["timing_estimate"] = estimate_report

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    failed = False
    for role, circuit in circuits.items():
        lib = require_gdspy().GdsLibrary(unit=1e-9, precision=1e-10)
        if role == "macro":
            verify_dense_routes(macro_top, physical["checkpoints"])
            lib.add(macro_top)
            top = macro_top
        else:
            top = build_periphery(circuit, lib=lib)
        cell_name = top.name
        lib.cells = dict(sorted(lib.cells.items()))
        gds = out / f"{role}.gds"
        lib.write_gds(str(gds), timestamp=_TIMESTAMP)
        (out / f"{role}.cdl").write_text(circuit.netlist())
        reference = out / f"{role}.lvs.spice"
        reference.write_text(circuit.lvs_reference())
        bounds = top.get_bounding_box()
        plan = periphery_plan(circuit) if role != "macro" else None
        record: dict[str, Any] = {
            "placement_certificates": (
                physical["placement_certificates"]
                if role == "macro"
                else plan.certificates
            ),
            "routing_certificates": (
                physical["routing_certificates"]
                if role == "macro"
                else plan.routing_certificates
            ),
            "cell": cell_name,
            "transistors": len(circuit.devices),
            "gds": gds.name,
            "cdl": f"{role}.cdl",
            "width_nm": float(bounds[1, 0] - bounds[0, 0]),
            "height_nm": float(bounds[1, 1] - bounds[0, 1]),
            "periphery_route_connectivity": "pending_lvs",
            "drc": "not_run",
            "lvs": "not_run",
        }
        if role == "macro":
            record["array_route_connectivity"] = "pending_lvs"
            views = brom_macro_views(
                circuit,
                spec,
                words,
                top,
                plan=physical,
                timing=measured,
                corners=corner_keys,
                _lef_fn=_lef_fn or macro_lef,
            )
            for filename, text in views.items():
                (out / filename).write_text(text)
            record["lef"] = "macro.lef"
            record["verilog"] = "macro.v"
            record["liberty"] = {
                filename.removesuffix(".lib").removeprefix("macro_"): filename
                for filename in views
                if filename.endswith(".lib")
            }
            if not pruned:
                abstract = _write_abstract(
                    spec,
                    cell_name,
                    top,
                    lib,
                    out,
                    lef=views["macro.lef"],
                    write_files=write_abstract,
                )
                report["abstract"] = abstract
                report["frozen_geometry_sha256"] = abstract["frozen_geometry_sha256"]
        report["artifacts"][role] = record
        save()
        if drc:
            failed |= _run_drc(gds, cell_name, out, role, record)
            save()
        if lvs:
            failed |= _run_lvs(
                gds,
                reference,
                cell_name,
                circuit.pins,
                out,
                role,
                record,
                flat=flat_lvs,
            )
            save()
    return failed
