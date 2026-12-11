"""Field-solve a split-6T wordline's M3 capacitance per um at each drawn width.

`sram6t.periphery.WIDE_WORDLINE_CAP_RATIO` is this script's ratio of the wide
wordline's figure to the bitcell's.  The solve (FasterCap) takes one wordline
among its neighbours in eight bitcells of a row, the array's own M1 and M2
under it and each column's two M4 supply ties over it, at the open stack's
heights (`verification.stack`) in a uniform k = 2.7.  Everything but the
wordline is grounded, a group a layer.  One and two columns of height are
solved; their difference is 1.08 um of wordline without its end effects.

No gate, contact or M5 is in the model, so the absolute figure is low; the
ratio of two widths is what the constant takes.

    python scripts/sram6t_wordline_cap.py --out build/sram6t/wordline_cap
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import gdstk

from chipforge_asap7.sram6t.array import WORDLINE_M3_NM, build_array
from chipforge_asap7.sram6t.cells import load_cells
from chipforge_asap7.sram6t.periphery import COLUMN_UM, MUX, WIDE_WORDLINE_M3_NM
from chipforge_asap7.sram6t.supply import TIE_Y
from chipforge_asap7.verification.pex import find_fastercap
from chipforge_asap7.verification.stack import STACK_CONDUCTORS

Z = {c.name: (c.z_um, c.z_um + c.thickness_um) for c in STACK_CONDUCTORS}
LAYERS = {19: "M1", 20: "M2", 30: "M3"}
WORDLINES, VICTIM, PITCH_UM, K = 8, 3, 0.108, 2.7
M4_UM = 0.024


def _groups(flat, columns: int) -> dict[str, list]:
    """Each conductor group's merged shapes over the bitcells, `columns` columns tall."""
    x_lo, x_hi, victim_x = 0.0, WORDLINES * PITCH_UM, VICTIM * PITCH_UM + PITCH_UM / 2
    groups: dict[str, list] = {"victim": [], "m3": [], "m2": [], "m1": [], "m4": []}
    clip = gdstk.rectangle((x_lo, -1.0), (x_hi, columns * COLUMN_UM + 1.0))
    for gds_layer, name in LAYERS.items():
        shapes = []
        for j in range(columns):
            for p in flat.polygons:
                if (p.layer, p.datatype) == (gds_layer, 0):
                    shapes.append(p.copy().translate(0.0, j * COLUMN_UM))
        for merged in gdstk.boolean(shapes, clip, "and", precision=1e-4):
            (ax, _), (bx, _) = merged.bounding_box()
            on_victim = name == "M3" and ax < victim_x < bx
            groups["victim" if on_victim else name.lower()].append(merged)
    for j in range(columns):
        for y in TIE_Y.values():
            mid = j * COLUMN_UM + y / 1000
            groups["m4"].append(
                gdstk.rectangle((x_lo, mid - M4_UM / 2), (x_hi, mid + M4_UM / 2))
            )
    return groups


def _panels(poly, z0: float, z1: float) -> list[tuple]:
    """A rectilinear prism's surface: its top and bottom in slabs, a wall an edge."""
    points = [(round(float(x), 5), round(float(y), 5)) for x, y in poly.points]
    quads = []
    ys = sorted({y for _, y in points})
    for ya, yb in zip(ys, ys[1:]):
        for piece in gdstk.boolean(
            poly, gdstk.rectangle((-10, ya), (10, yb)), "and", precision=1e-5
        ):
            (ax, ay), (bx, by) = piece.bounding_box()
            quads += [
                ((ax, ay, z), (bx, ay, z), (bx, by, z), (ax, by, z)) for z in (z0, z1)
            ]
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
        quads.append(((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1)))
    return quads


def _solve(flat, columns: int, out: Path, fastercap: Path, tolerance: float) -> float:
    """The wordline's total capacitance (fF), `columns` columns tall."""
    out.mkdir(parents=True, exist_ok=True)
    groups = _groups(flat, columns)
    order = [g for g in groups if groups[g]]
    listing = ["* a split-6T wordline in its array"]
    for g in order:
        layer = "M3" if g in ("victim", "m3") else g.upper()
        lines = [f"0 {g}"]
        for poly in groups[g]:
            for quad in _panels(poly, *Z[layer]):
                lines.append(
                    f"Q {g} " + " ".join(f"{v:.5f}" for point in quad for v in point)
                )
        (out / f"{g}.geo").write_text("\n".join(lines) + "\n")
        listing.append(f"C {g}.geo {K} 0 0 0")
    (out / "wordline.lst").write_text("\n".join(listing) + "\n")
    run = subprocess.run(
        [str(fastercap), "-b", f"-a{tolerance:g}", "-ap", "wordline.lst"],
        cwd=out, capture_output=True, text=True, timeout=3600, check=False,
    )  # fmt: skip
    (out / "fastercap.log").write_text(run.stdout + run.stderr)
    if "Capacitance matrix is:" not in run.stdout:
        raise RuntimeError(f"FasterCap gave no matrix; see {out / 'fastercap.log'}")
    rows = run.stdout[run.stdout.rindex("Capacitance matrix is:") :].splitlines()[
        2 : 2 + len(order)
    ]
    row = next(
        r.split() for r in rows if re.sub(r"^g\d+_", "", r.split()[0]) == "victim"
    )
    names = [re.sub(r"^g\d+_", "", r.split()[0]) for r in rows]
    # The geometry is in um, so the matrix is in uF.
    return float(row[1 + names.index("victim")]) * 1e9


def wordline_ff_per_um(width_nm: int, out: Path, *, tolerance: float = 0.03) -> float:
    cells = load_cells()
    array = build_array(cells, WORDLINES, MUX, width_nm)
    flat = array.copy(f"{array.name}_flat", deep_copy=True).flatten()
    fastercap = find_fastercap()
    one, two = (
        _solve(flat, n, out / f"w{width_nm}_c{n}", fastercap, tolerance) for n in (1, 2)
    )
    return (two - one) / COLUMN_UM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("build/sram6t/wordline_cap"))
    parser.add_argument(
        "--widths", type=int, nargs="+", default=[WORDLINE_M3_NM, WIDE_WORDLINE_M3_NM]
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.03,
        help="FasterCap's relative error (a 1%% run takes hours)",
    )
    args = parser.parse_args()
    result = {
        w: round(wordline_ff_per_um(w, args.out, tolerance=args.tolerance), 4)
        for w in args.widths
    }
    report = {"tolerance": args.tolerance, "fF_per_um": result}
    if WORDLINE_M3_NM in result:
        report["ratio_to_18nm"] = {
            w: round(v / result[WORDLINE_M3_NM], 3) for w, v in result.items()
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
