"""Estimate width-dependent ROM wire capacitance with FasterCap.

Use the 1-fin array's alternating 72/90 nm wordline pitches or the lane's
54 nm control pitch, over orthogonal 18 nm bitline tracks. Model SAMPLE's
intermittent neighbours as continuous. The acknowledgement has no immediate
neighbour on the left. Subtract two lengths to remove end effects. Only the
width ratios are applied to the existing stack calibration.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
from pathlib import Path

from chipforge_asap7.verification.pex import find_fastercap
from chipforge_asap7.verification.stack import STACK_CONDUCTORS


def solve(kind: str, width: int, rows: int, out: Path) -> tuple[float, float]:
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[str]] = {}

    def strip(net, metal, x0, y0, x1, y1):
        layer = next(c for c in STACK_CONDUCTORS if c.name == metal)
        z = layer.z_um
        corners = list(
            itertools.product(
                (x0 / 1000, x1 / 1000),
                (y0 / 1000, y1 / 1000),
                (z, z + layer.thickness_um),
            )
        )
        for face in ("0132", "4576", "0154", "2376", "0264", "1375"):
            coords = " ".join(f"{v:.6f}" for i in face for v in corners[int(i)])
            groups.setdefault(net, []).append(f"Q {net} {coords}")

    for i in range(-4, 5):
        x = 162 * (i // 2) + 72 * (i % 2) if kind == "wl" else 54 * i
        if kind == "ack" and i == -1:
            continue
        half = width / 2 if i == 0 or kind == "wl" else 9
        net = {0: "line", 1: "neighbour"}.get(i, "ground")
        strip(net, "M3", x - half, 0, x + half, 54 * rows)
    for i in range(rows):
        strip("ground", "M2", -380, 54 * i + 18, 380, 54 * i + 36)
    listing = ["* ROM M3"]
    for name, panels in groups.items():
        (out / f"{name}.geo").write_text("\n".join([f"0 {name}", *panels, ""]))
        listing.append(f"C {name}.geo 2.7 0 0 0")
    (out / "wire.lst").write_text("\n".join(listing) + "\n")
    result = subprocess.run(
        [str(find_fastercap()), "-b", "-a0.03", "-ap", "wire.lst"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    (out / "solve.log").write_text(result.stdout + result.stderr)
    matrix = result.stdout.rsplit("Capacitance matrix is:", 1)[1].splitlines()[2:5]
    names = [r.split()[0].split("_")[-1] for r in matrix]
    row = matrix[names.index("line")].split()[1:]
    return float(row[names.index("line")]) * 1e9, -float(
        row[names.index("neighbour")]
    ) * 1e9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/rom_cap"))
    parser.add_argument("kind", choices=("wl", "sample", "ack"))
    args = parser.parse_args()
    for width in (18, 36):
        a, b = (
            solve(args.kind, width, n, args.out / f"{args.kind}_{width}_{n}")
            for n in (10, 20)
        )
        print(
            args.kind,
            width,
            "total and nearest coupling (fF/um)",
            [(y - x) / 0.54 for x, y in zip(a, b, strict=True)],
            flush=True,
        )
