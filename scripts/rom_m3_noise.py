"""Check coupling from a switching ROM wordline onto its held-low neighbour.

Use both branches of the timing bench's ladder, the real inverters, and
distributed off-array gate loads. Transfer the nearest-neighbour mutual C
from each line's ground C to inter-line capacitors. The 72 nm spacing is
the tighter of the two pitches. Drive the aggressor inverter with a 5 ps edge.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec
from chipforge_asap7.devices import rom_timing as rt
from chipforge_asap7.devices.rom_netlist import _driver
from chipforge_asap7.devices.spice import _osdi_command_path, translate_asap7_model


def probe(out: Path, osdi: Path, vt: str, width: int, corner: rt.RomCorner):
    s = replace(
        nor_rom_spec(
            4096,
            355,
            column_mux=4,
            banks=2,
            fins=1,
            strap_every=64,
            sequential=True,
            ce_paced=True,
            selective_precharge=False,
            control_inset_cpp=57,
            periph_vt=vt,
            skew_sense=vt == "lvt",
            wordline_m3=width,
            sample_m3=width,
        ),
        driver_fins=(6, 6),
        driver_fingers=4,
    )
    out.mkdir(parents=True, exist_ok=True)
    drivers = [
        d for d in _driver(s.word_slot.inverter, "in", "wl", "DW_") if d.drain == "wl"
    ]
    card = corner.model_card().read_text()
    models = sorted({d.model for d in drivers} | {"nmos_rvt"})
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in models)
    )
    v = corner.vdd
    lines = [
        "* Coupled ROM wordlines",
        ".include models.pm",
        f".temp {corner.temperature_c}",
        ".options method=gear rshunt=1e10 cshunt=1e-16",
        f"Vsupply vdd 0 {v}",
        f"Vstep drive 0 PULSE({v} 0 100p 5p 5p 1n 2n)",
    ]
    for name, gate in (("a", "drive"), ("b", "vdd")):
        for i, d in enumerate(drivers):
            rail = "vdd" if d.source == "VDD" else "0"
            lines.append(
                f"N{name}{i} {name} {gate} {rail} {rail} {d.model} L={d.length}n NFIN={d.fins} NF=1"
            )
    watch = ["a", "b"]
    bottom = rt.wire_estimates(s)[r"WL<\d+>"]
    top = rt._bridge_rc(s)["WL"][2:]
    for tag, array, (r, c) in (("bot", s.cells, bottom), ("top", s.top_cells, top)):
        # Use the full 36 nm coupling even at the short narrow landings.
        mutual = {18: 0.02521, 36: 0.03875}[width] * array.height / 1000
        share, rest = divmod(array.bits, rt.LADDER)
        for i in range(rt.LADDER):
            suffix = f"{tag}{i}"
            for name in ("a", "b"):
                node = name + suffix
                near = name + f"{tag}{i - 1}" if i else name
                lines += [
                    f"R{node} {near} {node} {r / rt.LADDER}",
                    f"C{node} {node} 0 {(c - mutual) / rt.LADDER}f",
                    f"N{node} 0 {node} 0 0 nmos_rvt L=20n NFIN={share + (i < rest)} NF=1",
                ]
                if name == "b":
                    watch.append(node)
            lines.append(f"Ccouple{suffix} a{suffix} b{suffix} {mutual / rt.LADDER}f")
    vectors = " ".join(f"v({n})" for n in watch)
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "tran 1p 2n 0 1p",
        f"wrdata noise.dat {vectors}",
        "quit",
        ".endc",
        ".end",
    ]
    (out / "noise.sp").write_text("\n".join(lines) + "\n")
    with (out / "noise.log").open("w") as log:
        subprocess.run(
            ["ngspice", "-b", "noise.sp"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=180,
        )
    data = np.loadtxt(out / "noise.dat")
    if data[-1, 0] < 1.999e-9 or data[:, 1].max() < 0.9 * v:
        raise RuntimeError("Incomplete wordline transition")
    print(
        vt,
        width,
        corner.name,
        "peak held WL (mV)",
        round(data[:, 2:].max() * 1000, 2),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/rom_noise"))
    parser.add_argument("--osdi", type=Path, required=True)
    args = parser.parse_args()
    for vt in ("rvt", "lvt"):
        for width in (18, 36):
            for corner in rt.CORNERS.values():
                probe(
                    args.out / f"{vt}_{width}_{corner.name}",
                    args.osdi,
                    vt,
                    width,
                    corner,
                )
