# SRAM wire comparison

Each table shows the original compiler at `7e06ace` with its original wires
on the left of each arrow, and the revised compiler on the right. Area is
drawn width times height in µm². TT CLK to DOUT is the maximum measured
delay in ps. Period is the estimated TT Liberty minimum in ps, without
a period sweep. Energies are mean TT read/write pJ. The last three columns
give independent minima across TT, FF, SS for the original and those same
corners plus FF and SS with maximum wires for the revision. Split is the
absolute voltage difference at the far amplifier when its SAE crosses half
supply, pulse is time above half supply, and write margin is the time left
after the cell flips before wordline deassertion. The 64×28 original 8T
netlist simulates but the control end ran out of M5 tracks in layout.

**The original 8T failed to write zero at 64×28 and 128×28 at FF.**
The write margin in those rows describes only cells that flipped. The
revision passed all 115 device/wire/size combinations. Each run checks
stored values as well as crossing times.

The reduced RC decks use 2 ns cycles, 20 ps edges and 2 fF output loads.
Write ones, read, write zeros, read at address zero. The 8T also overlaps
a write to the last word with a read at address one, then exchanges
addresses. The 8T delay and write margin include both concurrent cycles.
Sense measurements use the two dedicated reads. The 6T characterizer
counts delay from ramp start and the 8T uses the half-supply crossing.
These results use the centre-band and stack wiring in the reduced models,
with unchanged capacitances and via resistances. They do not include
full extracted transistor parasitics.

These runs are on `roadmap` wires, which were called typical until 2026-12-25,
and on `maximum` ones ([corners](verification.md#process-stack)). Minimum-width M1–3,
M4–5, M6–7 and M8–9 have 133, 56, 24 and 13.3 Ω/µm in the first and 188, 77, 32 and
17.7 Ω/µm in the second. A 54 nm M3 line has 22.4 and 27.4 Ω/µm. Start a fresh process
with `ASAP7_WIRE_CORNER` set to repeat either. The original compiler used
233, 95, 53 and 34 Ω/µm at minimum width.

The tables here include switching. The Liberty CLK mode energies remove
the estimated DOUT switching contribution, since Liberty accounts for
output toggles and external loading separately. On the dedicated reads
each modeled output rises once and falls once. Remove half of
`(C_internal + 2 fF) × VDD²` per bit per read, using the output latch and
wire capacitance from each compiler's `estimate_timing`. On the two
simultaneous accesses each observed output rises once, so remove half
of `(C_internal / 2 + 2 fF) × VDD²` per bit per cycle. This separation is
an estimate. Write energies use the measured mean directly.

## Split 6T

Area falls at eight sizes and stays flat at 64×16. That smallest macro
also has the only TT delay regression, 11.5 ps. The largest area saving
is 5.7% at 512×32. At 512×64 the smaller layout and 31 ps delay reduction
come with about 9% more read energy and 10% more write energy.

| Words × bits | Area | CLK to DOUT | Period | Read/write | Split mV | SAE ps | Write ps |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64×16 | 175.1 → 175.1 | 286.4 → 297.9 | 530.3 → 543.5 | 0.164/0.125 → 0.164/0.124 | 625.5 → 602.2 | 33.7 → 34.9 | 103.8 → 106.4 |
| 256×32 | 565.0 → 550.9 | 368.2 → 334.3 | 695.0 → 640.8 | 0.460/0.373 → 0.426/0.338 | 596.0 → 578.9 | 39.0 → 39.7 | 138.4 → 109.9 |
| 512×32 | 940.2 → 886.5 | 355.5 → 347.2 | 720.6 → 705.9 | 0.551/0.466 → 0.555/0.471 | 481.4 → 499.3 | 38.9 → 39.7 | 118.0 → 118.6 |
| 512×64 | 1653.9 → 1607.9 | 439.0 → 408.1 | 871.5 → 818.7 | 1.110/0.924 → 1.211/1.014 | 588.1 → 556.7 | 43.4 → 43.4 | 179.6 → 189.1 |
| 1024×32 | 1671.7 → 1658.1 | 391.7 → 385.3 | 863.8 → 854.1 | 0.803/0.735 → 0.746/0.673 | 388.6 → 384.0 | 39.0 → 39.8 | 130.5 → 128.3 |
| 1024×64 | 2940.9 → 2900.0 | 476.3 → 445.3 | 1013.8 → 965.5 | 1.602/1.437 → 1.474/1.309 | 510.2 → 509.2 | 43.3 → 43.3 | 198.2 → 179.2 |
| 1024×128 | 5438.3 → 5342.8 | 642.0 → 550.2 | 1340.7 → 1185.0 | 3.373/2.909 → 2.999/2.560 | 524.0 → 556.0 | 54.0 → 52.5 | 200.0 → 176.3 |
| 2048×64 | 5540.4 → 5463.6 | 586.1 → 514.3 | 1341.5 → 1251.3 | 2.751/2.648 → 2.326/2.231 | 411.9 → 392.7 | 43.2 → 43.3 | 271.4 → 216.0 |
| 2048×128 | 10249.1 → 10070.0 | 766.3 → 620.4 | 1677.5 → 1472.6 | 6.138/5.748 → 4.768/4.440 | 406.7 → 417.6 | 53.8 → 52.4 | 303.5 → 211.7 |

The largest SS maximum-wire delay relative to slow Liberty was 84.0% at 2048×128 (874.0 ps against 1040.6 ps).

## 8T 1R1W

The new controller and slice sizing save area on the wider words but add
one 0.432 µm row at 128×4. The largest TT delay increase is 3.7 ps at
64×16. The period changes include replacing the old analytical delay
model with measured anchors, so they cannot be attributed to circuit
changes alone.

| Words × bits | Area | CLK to DOUT | Period | Read/write | Split mV | SAE ps | Write ps |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64×2 | 114.7 → 114.7 | 244.4 → 242.8 | 476.0 → 462.2 | 0.053/0.047 → 0.053/0.047 | 639.0 → 639.1 | 28.6 → 28.6 | 50.7 → 46.6 |
| 64×4 | 139.3 → 139.3 | 257.5 → 255.7 | 479.6 → 482.1 | 0.071/0.059 → 0.071/0.058 | 637.2 → 637.3 | 27.2 → 27.2 | 49.3 → 45.4 |
| 64×8 | 193.1 → 193.1 | 278.4 → 277.3 | 488.5 → 515.6 | 0.103/0.082 → 0.104/0.081 | 636.0 → 636.2 | 24.7 → 24.9 | 44.9 → 41.6 |
| 64×16 | 302.8 → 300.6 | 304.4 → 308.1 | 513.3 → 564.8 | 0.168/0.129 → 0.171/0.127 | 632.6 → 633.4 | 14.3 → 22.5 | 30.8 → 29.9 |
| 64×18 | 340.9 → 329.7 | 292.6 → 294.8 | 525.7 → 547.0 | 0.207/0.155 → 0.203/0.149 | 632.3 → 633.3 | 33.3 → 29.2 | 53.5 → 47.9 |
| 64×20 | 367.8 → 361.1 | 294.8 → 296.8 | 534.0 → 551.1 | 0.224/0.165 → 0.220/0.159 | 632.3 → 633.6 | 32.7 → 28.7 | 49.8 → 45.0 |
| 64×28 | — → 473.0 | 305.2 → 305.5 | 574.4 → 568.6 | 0.268/0.217 → 0.288/0.211 | 626.4 → 629.6 | 29.7 → 26.6 | 54.9 → 47.1 |
| 128×2 | 151.6 → 151.6 | 258.4 → 256.2 | 526.2 → 503.6 | 0.064/0.056 → 0.064/0.056 | 622.2 → 622.3 | 28.6 → 28.6 | 52.5 → 48.5 |
| 128×4 | 185.4 → 188.5 | 271.1 → 268.7 | 529.8 → 522.8 | 0.084/0.071 → 0.084/0.070 | 621.1 → 621.2 | 27.2 → 27.2 | 51.2 → 47.3 |
| 128×8 | 262.4 → 262.4 | 291.9 → 290.3 | 538.8 → 556.3 | 0.122/0.099 → 0.122/0.098 | 622.8 → 623.0 | 24.6 → 24.9 | 46.7 → 43.5 |
| 128×16 | 413.3 → 410.2 | 318.1 → 321.1 | 563.6 → 605.5 | 0.196/0.155 → 0.199/0.154 | 623.2 → 624.0 | 14.3 → 22.5 | 34.6 → 33.3 |
| 128×18 | 462.6 → 453.3 | 305.4 → 307.9 | 575.0 → 587.9 | 0.237/0.187 → 0.233/0.181 | 619.2 → 620.6 | 33.3 → 29.2 | 53.7 → 50.6 |
| 128×20 | 499.5 → 490.3 | 307.7 → 309.9 | 583.3 → 592.0 | 0.256/0.200 → 0.253/0.194 | 618.5 → 620.3 | 32.7 → 28.7 | 51.7 → 48.8 |
| 128×28 | 653.5 → 638.1 | 318.7 → 318.7 | 624.7 → 609.6 | 0.312/0.261 → 0.329/0.257 | 611.7 → 615.9 | 29.7 → 26.5 | 56.5 → 51.9 |

The largest SS maximum-wire delay relative to slow Liberty was 80.3% at 128×2 (371.2 ps against 462.4 ps).

[Per-corner results](sram_wire_results.csv) include concurrent energy for the 8T.

## Additional checks

- At FF with maximum wires the split macro also read addresses 0, 4,
  8 and 12 on each side, wrote zero then ones to the final address and
  read it back. All nine sizes passed. Across that sweep the lowest
  split was 348 mV at 2048×128. No pulse fell below 34 ps.
- The 8T simultaneous write/read pair from the characterization test
  passed at both 28-bit depths at all five corners. The minimum far
  write margin in this separate test was 44 ps.
- The 6T Liberty model uses 138 regular runs plus six delay anchors for
  the long replica trunk. Thirteen other shapes/corners test interpolation,
  with another three at 512×48. The 8T uses 42 runs. At 1024×128 FF,
  6T roadmap wires, ngspice 45 needed a 1 GΩ shunt and 100 pA absolute
  current tolerance at 2 ps steps. A second run at 0.5 ps and 10 pA gave
  440.01 ps against 440.16 ps.
- At every size in both tables, whole-macro DRC found only the documented
  column rules. A metal connectivity extraction without virtual supply
  joins found one root per supply. Centre-band LVS matched at 512×64
  and 1024×128 for 6T and at 64×16, 64×20, 64×28 and 128×28 for 8T.
  Whole-macro LVS matched at 6T 64×16 and 8T 64×2. The latter compares
  data columns by pin and checks the replica column separately, following
  the compiler's macro test.
