"""Walk both ends of a loaded sequential ROM through carry and REWIND.

For example, run scripts/rom_m3_reads.py --osdi PATH --shape 4096x355
--interval 1600 --carry-every 4. Set ASAP7_WIRE_CORNER before launch.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec
from chipforge_asap7.devices import rom_timing as timing
from chipforge_asap7.verification.stack import WIRE_CORNER

# words, bits, column mux, banks, controller inset in CPP
SHAPES = {
    "4096x355": (4096, 355, 4, 2, 57),
    "2048x355": (2048, 355, 2, 1, 50),
    "4096x532": (4096, 532, 2, 1, 54),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osdi", type=Path, required=True)
    parser.add_argument("--shape", choices=SHAPES, default="4096x355")
    parser.add_argument("--variant", choices=("baseline", "rvt", "lvt"), default="rvt")
    parser.add_argument("--corner", choices=timing.CORNERS, default="slow")
    parser.add_argument("--reads", type=int, help="stop early, before REWIND")
    parser.add_argument(
        "--interval", type=int, default=2000, help="ordinary interval in ps"
    )
    parser.add_argument("--every", type=int, choices=(1, 2), default=1)
    parser.add_argument("--carry-every", type=int, default=4)
    parser.add_argument("--strap-every", type=int)
    parser.add_argument("--slew", type=float, default=5)
    parser.add_argument("--single", action="store_true", help="watch only Q[0]")
    parser.add_argument("--out", type=Path, default=Path("build/rom_m3_reads"))
    args = parser.parse_args()

    width = 18 if args.variant == "baseline" else 36
    lvt = args.variant == "lvt"
    depth, bits, mux, banks, inset = SHAPES[args.shape]
    spec = nor_rom_spec(
        depth,
        bits,
        column_mux=mux,
        banks=banks,
        fins=1,
        strap_every=args.strap_every or (256 if mux == 4 else 128),
        sequential=True,
        ce_paced=True,
        selective_precharge=False,
        control_inset_cpp=inset,
        wordline_m3=width,
        sample_m3=width,
        periph_vt="lvt" if lvt else None,
        skew_sense=lvt,
    )
    if banks == 2 and width == 18:
        spec = replace(spec, driver_fins=(6, 6), driver_fingers=4)
    group = spec.interleave * spec.mux
    if args.reads is not None and not 1 <= args.reads <= group + 2:
        parser.error(f"--reads must be in 1..{group + 2}")
    words = tuple(range(args.reads or group + 2))
    data = [int(w % 2 == 0) for w in words]
    if len(words) > group:
        # Distinguish a carry from a wrap back to words 0 and 1.
        data[group - 2 :] = [0, 1, 0, 1][: len(words) - group + 2]
    outputs = (0,) if args.single else (0, bits - 1)
    zeros = {(w, b) for j, b in enumerate(outputs) for w in words if data[w] == j}
    sites = ((w, b) for w in range(depth) for b in range(bits) if (w, b) not in zeros)
    path = timing.read_path(spec, sites, words, outputs)
    gaps = timing.carry_gaps(spec, len(words), args.every, args.carry_every)
    slots = [
        w if i == 0 else None
        for w, gap in zip(words, gaps, strict=True)
        for i in range(gap)
    ]
    rewind = None
    if args.reads is None:
        rewind = len(slots) + 1
        slots.extend([None] * 4)
        for w in range(3):
            slots.extend([w] + [None] * (args.every - 1))
    slots.append(None)
    half = args.interval / args.every / 2
    stim = timing.Stimulus(
        tuple(w or 0 for w in slots),
        low=half,
        high=half,
        edge=True,
        max_step=4,
        tail=half,
        slew=args.slew,
        ce_reads=tuple(int(w is not None) for w in slots),
        rewind_reads=tuple(int(i == rewind) for i in range(len(slots))),
    )
    case = (
        f"{spec.macro_name}_{WIRE_CORNER}_{args.corner}_{args.interval}"
        f"_{args.every}_{args.carry_every}_{args.reads}_{args.slew}_{len(outputs)}"
    )
    nets = tuple(f"Q[{b}]" for b in outputs)
    wave = timing.simulate(
        spec,
        path,
        stim,
        timing.CORNERS[args.corner],
        args.osdi.resolve(),
        (*nets, "SAMPLE", "COARSE<0>", "COARSE<1>"),
        args.out / case,
        timeout_s=14400,
    )
    events = [(i, w) for i, w in enumerate(slots) if w is not None]
    edges = [stim.rise(i) for i, _ in events] + [stim.stop]
    above = wave.traces["SAMPLE"] >= wave.vdd / 2
    pulses = wave.time[1:][above[1:] & ~above[:-1]]
    errors = []
    for n, (i, w) in enumerate(events):
        if w in (0, group):
            for stage in range(2):
                value = wave.at(f"COARSE<{stage}>", edges[n]) / wave.vdd
                if abs(value - int(stage == w // group)) > timing.LEVEL_TOLERANCE:
                    errors.append(f"clock {i} word {w} wrong COARSE<{stage}>")
        if np.count_nonzero((pulses >= edges[n]) & (pulses < edges[n + 1])) != 1:
            errors.append(f"clock {i} expected one SAMPLE")
        for j, net in enumerate(nets):
            for t in (stim.rise(i + args.every), edges[n + 1]):
                if (
                    abs(wave.at(net, t) / wave.vdd - (data[w] ^ j))
                    > timing.LEVEL_TOLERANCE
                ):
                    errors.append(f"clock {i} word {w} wrong {net} at {t:g} ps")
    if errors:
        raise SystemExit("\n".join(errors))
    print(case, len(events), "reads passed", timing.sample_delays(wave, edges))


if __name__ == "__main__":
    main()
