#!/usr/bin/env python3
"""Fit the NOR ROM's estimated Liberty to SPICE anchors.

    # Add characterized macros to the anchors (each NAME|FLAGS line is a
    # macro, REPORT_DIR/NAME/timing.json its --characterize report):
    uv run python scripts/fit_rom_timing_calibration.py collect \\
        build/rom_calibration/anchors.txt build/rom_calibration \\
        --extra-flags "--array.bitcell.fins 1 --array.strap-every 64" \\
        --compiler 32893ff

    # Fit them and write ROM_TIMING_CALIBRATION into rom_views.py:
    uv run python scripts/fit_rom_timing_calibration.py fit --write

See `chipforge_asap7.devices.rom_calibration` for the fit.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

from chipforge_asap7.devices import rom_views
from chipforge_asap7.verification.stack import WIRE_CORNER
from chipforge_asap7.devices.rom_calibration import (
    ANCHORS_FORMAT,
    ANCHORS_PATH,
    anchor_spec,
    collect_anchor,
    fit_calibration,
    format_calibration,
    load_anchors,
    measured_limits,
)
from chipforge_asap7.devices.rom_views import (
    estimate_timing,
    estimated_pin_columns,
    liberty_timing,
)

_BLOCK = re.compile(
    r"(# BEGIN fitted ROM_TIMING_CALIBRATION\n).*?(# END fitted ROM_TIMING_CALIBRATION\n)",
    re.DOTALL,
)


def _collect(args: argparse.Namespace) -> int:
    path = args.anchors
    data = (
        load_anchors(path)
        if path.is_file()
        else {"format": ANCHORS_FORMAT, "anchors": []}
    )
    if data.setdefault("wire_corner", WIRE_CORNER) != WIRE_CORNER:
        raise SystemExit("cannot combine measurements from different wire corners")
    by_name = {a["name"]: a for a in data["anchors"]}
    extra = shlex.split(args.extra_flags)
    for line in args.list.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, flags = line.partition("|")
        report = args.reports / name / "timing.json"
        if not report.is_file():
            print(f"skip {name}: no {report}", file=sys.stderr)
            continue
        anchor = collect_anchor(
            name, [*shlex.split(flags), *extra], report, compiler=args.compiler
        )
        by_name[name] = anchor
        print(f"{name}: {anchor['macro']} {sorted(anchor['corners'])}")
    data["anchors"] = sorted(by_name.values(), key=lambda a: a["name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return 0


def _fit(args: argparse.Namespace) -> int:
    anchors = load_anchors(args.anchors)
    if anchors.get("wire_corner", WIRE_CORNER) != WIRE_CORNER:
        raise SystemExit("ASAP7_WIRE_CORNER must match the anchors being fitted")
    if args.write and WIRE_CORNER != "roadmap":
        raise SystemExit("the shipped calibration is for the roadmap wires (`stack.FITTED_CORNER`)")
    cal = fit_calibration(anchors)
    source = format_calibration(cal)
    print(source)
    print(
        f"{'anchor':24} {'corner':8} {'limit':16} {'spice*m':>9} {'calibrated':>10} ratio"
    )
    for anchor in anchors["anchors"]:
        spec = anchor_spec(anchor["argv"])
        est = estimate_timing(spec, estimated_pin_columns(spec), calibration=cal)
        for corner, measured in anchor["corners"].items():
            want = measured_limits(measured)
            got = liberty_timing(spec, corner, est)
            for key, value in (("clk_q", got.clk_q), ("period", got.required_period)):
                print(
                    f"{anchor['name']:24} {corner:8} {key:16} {want[key]:9.1f} "
                    f"{value:10.1f} {value / want[key]:.3f}"
                )
    if args.write:
        path = Path(rom_views.__file__)
        text = path.read_text()
        if not _BLOCK.search(text):
            raise SystemExit(f"no fitted block markers in {path}")
        path.write_text(_BLOCK.sub(lambda m: m[1] + source + m[2], text, count=1))
        print(f"wrote {path}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--anchors", type=Path, default=ANCHORS_PATH)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="add characterized macros to the anchors")
    c.add_argument("list", type=Path, help="NAME|FLAGS lines")
    c.add_argument("reports", type=Path, help="holds NAME/timing.json")
    c.add_argument("--extra-flags", default="", help="flags every macro was built with")
    c.add_argument("--compiler", help="the compiler revision that characterized them")
    c.set_defaults(run=_collect)
    f = sub.add_parser("fit", help="fit the anchors and print the calibration")
    f.add_argument("--write", action="store_true", help="write it into rom_views.py")
    f.set_defaults(run=_fit)
    args = p.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
