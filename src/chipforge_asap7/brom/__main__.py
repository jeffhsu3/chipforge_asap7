"""Emit a programmed BROM macro package, views, and optional shape search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import BromSpec, ReplicaSpec, auto_guard_pairs
from .dense_macro import dense_macro_layout
from .package import words_from_pattern, write_brom_package
from .search import BROM_SEARCH_OBJECTIVES, search_brom_shapes
from .views import macro_lef, normalize_corner


def _parse_corners(values: list[str] | None) -> tuple[str, ...]:
    if not values:
        return ("typical", "fast", "slow")
    corners: list[str] = []
    for item in values:
        for token in item.split(","):
            tok = token.strip()
            if not tok:
                continue
            canon = normalize_corner(tok)
            if canon not in corners:
                corners.append(canon)
    if not corners:
        raise ValueError("at least one Liberty corner is required")
    return tuple(corners)


def _parse_int_list(values: list[str] | None) -> tuple[int, ...] | None:
    if not values:
        return None
    out: list[int] = []
    for item in values:
        for token in item.split(","):
            tok = token.strip()
            if tok:
                out.append(int(tok))
    return tuple(out) if out else None


def _parse_str_list(values: list[str] | None) -> tuple[str, ...] | None:
    if not values:
        return None
    out: list[str] = []
    for item in values:
        for token in item.split(","):
            tok = token.strip()
            if tok:
                out.append(tok)
    return tuple(out) if out else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # Flag names follow chipforge_gt2n's `gt2n rom brom`; the old ASAP7 names
    # (--bits, --ways, --out and the positional words file) still work.
    parser.add_argument(
        "words",
        type=Path,
        nargs="?",
        help="JSON array of unsigned integer words (or --words-json)",
    )
    parser.add_argument(
        "--words-json", type=Path, help="JSON array of unsigned integer words"
    )
    parser.add_argument(
        "--pattern",
        choices=("none", "all", "checker"),
        help="Deterministic test programming pattern (requires --depth; replaces --words-json)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        help="Logical word count (used with --pattern or --search)",
    )
    parser.add_argument(
        "--word-bits",
        "--bits",
        dest="bits",
        type=int,
        required=True,
        help="logical word width (--bits is the old name)",
    )
    parser.add_argument(
        "--column-mux",
        "--ways",
        dest="ways",
        type=int,
        choices=(1, 2, 4, 8),
        default=1,
        help="logical words per physical row; the macro selects the word "
        "(--ways is the old name)",
    )
    parser.add_argument(
        "--banks",
        type=int,
        choices=(1, 2),
        default=1,
        help="selector array banks sharing central periphery (1 or 2)",
    )
    parser.add_argument("--fins", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--vt", choices=("rvt", "lvt", "slvt", "sram"), default="rvt")
    parser.add_argument(
        "--periph-vt",
        choices=("rvt", "lvt", "slvt"),
        default=None,
        help="Threshold flavor for periphery, center spine, and CGEN lanes "
        "(keeps selector array, replica strip, and selective-precharge delay tail at --vt)",
    )
    parser.add_argument(
        "--chip-enable",
        action="store_true",
        help="Add synchronous active-high CE input pin (requires --clocked or --self-timed)",
    )
    parser.add_argument(
        "--read-mode",
        choices=("two_phase", "edge_flow_through"),
        default="two_phase",
        help="Read timing contract: two_phase (default) or edge_flow_through "
        "(rising-edge pulse FSM, omits output register)",
    )
    parser.add_argument(
        "--selective-precharge",
        action="store_true",
        help="Way-gated selective bitline precharge (requires --column-mux > 1 and "
        "--clocked or --self-timed)",
    )
    parser.add_argument(
        "--m5-mesh",
        action="store_true",
        help="Add periodic full-height over-array M5 VDD/VSS supply straps and multi-PORT LEF",
    )
    parser.add_argument(
        "--m5-mesh-pitch-um",
        type=float,
        default=10.0,
        help="Target horizontal pitch (um) between M5 VDD/VSS mesh strap pairs (default 10.0)",
    )
    parser.add_argument(
        "--auto-size",
        action="store_true",
        help="Enable analytical FasterCap Elmore auto-sizing (hi-skewed CGEN/sense, "
        "tiled register clock buffers, 8-fin Q drivers, auto guard_pairs)",
    )
    parser.add_argument(
        "--keeper-fins",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="Feedback keeper fins; 0 disables",
    )
    parser.add_argument(
        "--keeper-stack",
        type=int,
        choices=(1, 2, 3, 4),
        default=2,
        help="Series keeper PMOS count",
    )
    parser.add_argument(
        "--registered-output",
        action="store_true",
        help="Rising-edge Q register; requires --clocked or --self-timed",
    )
    parser.add_argument(
        "--compact-periphery",
        action="store_true",
        help="Deprecated no-op: dense CMOS is always enabled (requires optimize extra)",
    )
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument(
        "--wire-rc-controls",
        action="store_true",
        help="Optimize control sizing/placement with routed-length RC estimates",
    )
    sizing.add_argument(
        "--sized-controls",
        action="store_true",
        help="Insert gate-load-sized tapered control buffers (experimental)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--self-timed",
        action="store_true",
        help="Experimental internal selector-replica feedback",
    )
    parser.add_argument("--replica-guard-pairs", type=int)
    parser.add_argument("--replica-extra-blocks", type=int)
    parser.add_argument(
        "--replica-share",
        type=int,
        help="Output latches per local SAMPLE receiver (default 1)",
    )
    mode.add_argument(
        "--clocked",
        action="store_true",
        help="Integrate clock controller; completion feedback remains external",
    )
    mode.add_argument(
        "--pruned",
        action="store_true",
        help="Data-pruned dual-slot CGEN and decoupled-BL custom-mask macro",
    )
    parser.add_argument(
        "--pruned-periphery-vt",
        choices=("rvt", "lvt", "slvt", "sram"),
        help="Threshold flavor for off-critical pruned periphery and CGEN (requires --pruned)",
    )
    parser.add_argument(
        "--pruned-crit-vt",
        choices=("rvt", "lvt", "slvt", "sram"),
        help="Threshold flavor for critical EVAL/BL/Q path in --pruned mode",
    )
    parser.add_argument(
        "--output-dir",
        "--out",
        dest="out",
        type=Path,
        help="directory for the GDS, views, Liberty, and manifest (--out is the old name)",
    )
    parser.add_argument(
        "--drc",
        action="store_true",
        help="Run full ASAP7 gdscheck on every emitted top",
    )
    parser.add_argument(
        "--lvs",
        action="store_true",
        help="Run unit-fin KLayout flat LVS on every emitted top",
    )
    parser.add_argument(
        "--timing",
        type=Path,
        help="Characterization timing report JSON for Liberty views",
    )
    parser.add_argument(
        "--characterize",
        action="store_true",
        help="Run scalable reduced-netlist BSIM-CMG SPICE characterization "
        "across --corners and feed measured timing/energy/leakage into macro_*.lib",
    )
    parser.add_argument(
        "--osdi",
        type=Path,
        default=None,
        help="Path to BSIMCMG107.osdi for --characterize (auto-discovered if omitted)",
    )
    parser.add_argument(
        "--characterize-jobs",
        type=int,
        default=6,
        help="Parallel ngspice workers for --characterize (default 6)",
    )
    parser.add_argument(
        "--characterize-resolution",
        type=float,
        default=10.0,
        help="Bisection resolution in ps for --characterize (default 10)",
    )
    parser.add_argument(
        "--no-wire-rc",
        action="store_true",
        help="Disable FasterCap-calibrated distributed wire RC ladders during --characterize",
    )
    parser.add_argument(
        "--corners",
        nargs="+",
        help="Liberty corners to emit (e.g. tt,ff,ss or typical fast slow)",
    )
    parser.add_argument(
        "--timing-report",
        type=Path,
        help="Attach a matching completed timing-estimate JSON",
    )
    parser.add_argument(
        "--search",
        action="store_true",
        help="Search B-ROM (ways, banks, fins, replica_share) shapes via brom.search",
    )
    parser.add_argument(
        "--search-ways",
        nargs="+",
        help="Column-mux ways to explore with --search (default: 1,2,4,8)",
    )
    parser.add_argument(
        "--search-banks",
        nargs="+",
        help="Bank counts to explore with --search (default: 1,2)",
    )
    parser.add_argument(
        "--search-fins",
        nargs="+",
        help="Selector fin counts to explore with --search (default: current --fins)",
    )
    parser.add_argument(
        "--search-replica-shares",
        nargs="+",
        help="Replica SAMPLE receiver shares to explore with --search",
    )
    parser.add_argument(
        "--search-objective",
        choices=BROM_SEARCH_OBJECTIVES,
        default="area",
        help="Multi-objective ranking criterion for --search (default: area)",
    )
    parser.add_argument(
        "--search-corner",
        default="typical",
        help="Analytical timing/power corner for --search (tt/ff/ss/typical/fast/slow)",
    )
    parser.add_argument(
        "--search-read-modes",
        nargs="+",
        help="Read modes to explore with --search (e.g. two_phase,edge_flow_through)",
    )
    parser.add_argument(
        "--search-periph-vts",
        nargs="+",
        help="Peripheral Vt flavors to explore with --search (e.g. rvt,lvt,slvt)",
    )
    parser.add_argument(
        "--search-selective-precharge",
        action="store_true",
        help="Explore both global and way-gated selective_precharge with --search",
    )
    parser.add_argument(
        "--search-auto-size",
        action="store_true",
        help="Explore both default and FasterCap auto_size with --search",
    )
    parser.add_argument(
        "--search-m5-mesh",
        action="store_true",
        help="Explore both standard and m5_mesh supply grids with --search",
    )
    parser.add_argument(
        "--search-report",
        type=Path,
        help="Optional path to write --search JSON report",
    )
    parser.add_argument(
        "--verify-layout",
        action="store_true",
        help="Verify exact dense_macro_layout bounds during --search",
    )
    args = parser.parse_args(argv)

    try:
        corners = _parse_corners(args.corners)
    except ValueError as exc:
        parser.error(f"--corners: {exc}")

    if not args.search and args.out is None:
        parser.error("the following arguments are required: --output-dir/--out")

    if not args.self_timed and not args.search and (
        args.replica_guard_pairs is not None
        or args.replica_extra_blocks is not None
        or args.replica_share is not None
    ):
        parser.error("replica options require --self-timed")
    if args.registered_output and not (args.clocked or args.self_timed or args.search):
        parser.error("--registered-output requires --clocked or --self-timed")
    if args.read_mode == "edge_flow_through":
        if args.registered_output:
            parser.error(
                "--read-mode edge_flow_through cannot be combined with --registered-output"
            )
        if not (args.clocked or args.self_timed or args.search):
            parser.error(
                "--read-mode edge_flow_through requires --clocked or --self-timed"
            )
    if args.chip_enable and not (args.clocked or args.self_timed or args.search):
        parser.error("--chip-enable requires --clocked or --self-timed")
    if args.selective_precharge:
        if not (args.clocked or args.self_timed or args.search):
            parser.error("--selective-precharge requires --clocked or --self-timed")
        if not args.search and args.ways == 1:
            parser.error("--selective-precharge requires --column-mux > 1")
    if args.pruned and (
        args.read_mode != "two_phase"
        or args.chip_enable
        or args.selective_precharge
        or args.m5_mesh
        or args.periph_vt is not None
        or args.auto_size
    ):
        parser.error(
            "--pruned cannot combine with --read-mode edge_flow_through, "
            "--chip-enable, --selective-precharge, --m5-mesh, --periph-vt, or --auto-size"
        )
    if not args.pruned and (
        args.pruned_periphery_vt is not None or args.pruned_crit_vt is not None
    ):
        parser.error("--pruned-periphery-vt and --pruned-crit-vt require --pruned")
    if args.pruned and (args.wire_rc_controls or args.sized_controls):
        parser.error(
            "--pruned sizes its own controls and cannot combine with --sized-controls/--wire-rc-controls"
        )
    if args.pruned and not args.search and args.ways not in (1, 4):
        parser.error("--pruned currently supports only --column-mux 1 or 4")
    if args.pruned and not args.search and args.banks != 1:
        parser.error("--pruned currently supports only --banks 1")
    if args.pruned and args.keeper_fins and args.ways != 1:
        parser.error("--pruned ways=4 uses gated tristate sense without bitline keeper")

    if args.characterize and args.timing is not None:
        parser.error("--characterize cannot be combined with --timing")
    if args.characterize and args.pruned:
        parser.error("--characterize currently requires --self-timed (not --pruned)")
    if args.characterize and not (args.self_timed or args.search):
        parser.error("--characterize requires --self-timed")

    has_words_file = args.words is not None or args.words_json is not None
    if args.words is not None and args.words_json is not None:
        parser.error("give the words file once: positionally or as --words-json")
    if args.pattern is not None and has_words_file:
        parser.error("--pattern cannot be combined with a words file or --words-json")

    words: list[int] | None = None
    if has_words_file:
        words = json.loads((args.words or args.words_json).read_text())
        if not isinstance(words, list):
            parser.error("words must contain a JSON array")

    ways = args.ways
    banks = args.banks
    fins = args.fins
    replica_share = 1 if args.replica_share is None else args.replica_share
    self_timed = args.self_timed
    registered_output = args.registered_output
    periph_vt = args.periph_vt
    read_mode = args.read_mode
    selective_precharge = args.selective_precharge
    m5_mesh = args.m5_mesh
    auto_size = args.auto_size

    if args.search:
        depth = len(words) if words is not None else args.depth
        if depth is None:
            parser.error("--search requires --depth or a words JSON file")
        use_st = (not args.pruned) if (not args.self_timed and not args.clocked) else args.self_timed
        try:
            s_ways = _parse_int_list(args.search_ways) or (1, 2, 4, 8)
            s_banks = _parse_int_list(args.search_banks) or (1, 2)
            s_fins = _parse_int_list(args.search_fins) or (args.fins,)
            s_shares = _parse_int_list(args.search_replica_shares)
            s_read_modes = _parse_str_list(args.search_read_modes) or (args.read_mode,)
            raw_pvts = _parse_str_list(args.search_periph_vts)
            s_periph_vts: tuple[str | None, ...] = (
                tuple(None if v.lower() == "none" else v for v in raw_pvts)
                if raw_pvts is not None
                else (args.periph_vt,)
            )
            s_sp = (False, True) if args.search_selective_precharge else (args.selective_precharge,)
            s_sz = (False, True) if args.search_auto_size else (args.auto_size,)
            s_mesh = (False, True) if args.search_m5_mesh else (args.m5_mesh,)
            s_corner = normalize_corner(args.search_corner)
        except ValueError as exc:
            parser.error(f"invalid --search-* option: {exc}")
        use_reg: bool | None = True if args.registered_output else None
        try:
            search = search_brom_shapes(
                depth,
                args.bits,
                ways=s_ways,
                banks=s_banks,
                fins=s_fins,
                replica_shares=s_shares,
                vt=args.vt,
                keeper_fins=args.keeper_fins,
                keeper_stack=args.keeper_stack,
                self_timed=use_st,
                registered_output=use_reg,
                pruned=args.pruned,
                replica_guard_pairs=args.replica_guard_pairs,
                replica_extra_blocks=(
                    1 if args.replica_extra_blocks is None else args.replica_extra_blocks
                ),
                read_modes=s_read_modes,
                periph_vts=s_periph_vts,
                selective_precharges=s_sp,
                auto_sizes=s_sz,
                m5_meshes=s_mesh,
                chip_enable=args.chip_enable,
                objective=args.search_objective,
                corner=s_corner,
                verify_layout=args.verify_layout,
                words=words,
            )
        except (TypeError, ValueError) as exc:
            parser.error(f"--search: {exc}")
        search_payload = json.dumps(search.report(), indent=2) + "\n"
        if args.search_report is not None:
            args.search_report.parent.mkdir(parents=True, exist_ok=True)
            args.search_report.write_text(search_payload)
        if args.out is None:
            print(search_payload, end="")
            return
        args.out.mkdir(parents=True, exist_ok=True)
        if args.search_report is None:
            (args.out / "search.json").write_text(search_payload)
        if words is None and args.pattern is None:
            print(f"{search.best.cell_name}: {args.out / 'search.json'}")
            return
        best = search.best
        ways = best.metrics.ways
        banks = best.metrics.banks
        fins = best.metrics.fins
        replica_share = best.metrics.replica_share
        self_timed = best.metrics.self_timed
        registered_output = best.metrics.registered_output
        periph_vt = best.metrics.periph_vt
        read_mode = best.metrics.read_mode
        selective_precharge = best.metrics.selective_precharge
        m5_mesh = best.metrics.m5_mesh
        auto_size = best.metrics.auto_size
    else:
        if words is None:
            if args.pattern is None:
                parser.error("give the words file once: positionally or as --words-json")
            if args.depth is None:
                parser.error("--pattern requires --depth")

    depth_final = len(words) if words is not None else args.depth
    try:
        spec = BromSpec(
            depth_final,
            args.bits,
            ways,
            fins,
            args.vt,
            args.keeper_fins,
            args.keeper_stack,
            registered_output,
            banks,
            periph_vt=periph_vt,
            chip_enable=args.chip_enable,
            read_mode=read_mode,
            selective_precharge=selective_precharge,
            m5_mesh=m5_mesh,
            m5_mesh_pitch_um=args.m5_mesh_pitch_um,
            auto_size=auto_size,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if words is None:
        words = words_from_pattern(spec, args.pattern)

    default_gp = auto_guard_pairs(spec) if spec.auto_size else 4
    replica = (
        ReplicaSpec(
            default_gp if args.replica_guard_pairs is None else args.replica_guard_pairs,
            1 if args.replica_extra_blocks is None else args.replica_extra_blocks,
            replica_share,
        )
        if self_timed
        else None
    )
    timing_path = args.timing
    if args.characterize:
        if not self_timed:
            parser.error("--characterize requires --self-timed")
        from .reduced_timing import characterize_brom

        char_dir = args.out / "timing"
        report = characterize_brom(
            spec,
            corners=corners,
            osdi=args.osdi,
            out=char_dir,
            replica=replica,
            sized_controls=args.sized_controls,
            wire_rc_controls=args.wire_rc_controls,
            wires=not args.no_wire_rc,
            jobs=args.characterize_jobs,
            resolution=args.characterize_resolution,
        )
        if report.get("failed"):
            parser.error(f"--characterize failed on corners: {report['failed']}")
        timing_path = char_dir / "timing.json"
    try:
        failed = write_brom_package(
            spec,
            words,
            args.out,
            self_timed=self_timed,
            clocked=args.clocked,
            pruned=args.pruned,
            pruned_periphery_vt=args.pruned_periphery_vt,
            pruned_crit_vt=args.pruned_crit_vt,
            replica=replica,
            compact=args.compact_periphery,
            sized_controls=args.sized_controls,
            wire_rc_controls=args.wire_rc_controls,
            drc=args.drc,
            lvs=args.lvs,
            flat_lvs=True,
            timing=timing_path,
            timing_report=args.timing_report,
            corners=corners,
            write_abstract=True,
            emit_subcells=not args.pruned,
            _layout_fn=dense_macro_layout,
            _lef_fn=macro_lef,
        )
    except (OSError, TypeError, ValueError) as exc:
        if args.timing_report is not None:
            parser.error(f"--timing-report {args.timing_report}: {exc}")
        if timing_path is not None:
            parser.error(f"--timing {timing_path}: {exc}")
        parser.error(str(exc))

    manifest = json.loads((args.out / "manifest.json").read_text())
    print(f"{manifest['top_cell']}: {args.out / 'manifest.json'}")
    if failed:
        raise SystemExit("BROM physical checks failed; see manifest.json and reports")


if __name__ == "__main__":
    main()
