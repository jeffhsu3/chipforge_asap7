# NOR ROM wire comparison

The baseline is commit `7e06ace` with the new stack substituted so both
compilers see the same wires. The baseline uses the shipped calibration
and its automatic drivers. Both columns use the same depth, mux, bank
count, controller inset and bitcell. Sequential baselines have 64-row
straps and 18 nm M3. The new streams use global precharge, 36 nm WL and
SAMPLE and [the selected strap pitch](rom.md#dense-sequential-streams).
Addressed macros use 64-row straps and minimum-width M3 throughout.
M denotes column mux, B denotes bank count. Unmarked rows use M1 B1.
The 592-bit addressed burst uses paced reads.

Each entry gives **baseline → revised**. Area is the compiled footprint
in µm². Times are SS Liberty limits in ps including margin, using the
reference 1 fF output load. The ordinary interval is the 50% duty
required period for addressed unpaced reads. Carry is the entire gap
from the last read of a group to the next read. The carry occurs every
32 reads at M4 and every 16 at M2. Energy is the analytical SS estimate
in pJ per read. Values for baseline and addressed timing are estimates.
Revised sequential limits use the [dense SPICE walks](rom_timing.md#wire-corners-and-read-pacing).
The baseline burst failed maximum-wire FF, so its model timing does not
describe a usable part at that corner.

Roadmap wires were the `typical` corner until 2026-12-25
([corners](verification.md#process-stack)).

## Roadmap wires

| Shape | Area | CLK to Q | Ordinary | Carry | Energy |
|---|---:|---:|---:|---:|---:|
| 4096 × 355 M4 B2 | 8311.02 → 8200.85 | 2481.62 → 1613.75 | 2723.52 → 1875.00 | 5409.83 → 5625.00 | 12.103 → 11.855 |
| 2048 × 355 M2 B1 | 4420.69 → 4360.70 | 2441.39 → 1572.50 | 2742.88 → 2000.00 | 4608.06 → 4000.00 | 6.849 → 6.788 |
| 4096 × 532 M2 B1 | 12069.48 → 11838.53 | 4461.23 → 2671.25 | 4935.16 → 3375.00 | 9760.55 → 10125.00 | 16.965 → 16.729 |
| 256 × 148 | 399.14 | 784.28 → 789.39 | 927.45 → 940.86 | — | 0.478 → 0.476 |
| 512 × 148 | 685.20 | 1070.86 → 1103.70 | 1274.96 → 1318.29 | — | 0.639 → 0.636 |
| 1024 × 148 | 1327.32 | 1645.51 → 1788.27 | 1971.92 → 2127.75 | — | 0.963 → 0.958 |
| 1024 × 592 B2 | 3787.64 → 3838.62 | 1917.74 → 2201.21 | 2350.88 → 2714.98 | — | 3.899 → 3.944 |

## Maximum wires

| Shape | Area | CLK to Q | Ordinary | Carry | Energy |
|---|---:|---:|---:|---:|---:|
| 4096 × 355 M4 B2 | 8311.02 → 8200.85 | 2648.09 → 1703.75 | 2952.26 → 1875.00 | 6281.62 → 5625.00 | 12.103 → 11.855 |
| 2048 × 355 M2 B1 | 4420.69 → 4360.70 | 2645.06 → 1675.00 | 3031.61 → 2000.00 | 5283.16 → 4000.00 | 6.849 → 6.788 |
| 4096 × 532 M2 B1 | 12069.48 → 11838.53 | 4911.11 → 2973.75 | 5566.08 → 4000.00 | 11636.38 → 16000.00 | 16.965 → 16.729 |
| 256 × 148 | 399.14 | 793.41 → 803.51 | 936.18 → 954.51 | — | 0.478 → 0.476 |
| 512 × 148 | 685.20 | 1079.99 → 1130.37 | 1283.69 → 1344.07 | — | 0.639 → 0.636 |
| 1024 × 148 | 1327.32 | 1654.63 → 1862.57 | 1980.65 → 2199.57 | — | 0.963 → 0.958 |
| 1024 × 592 B2 | 3787.64 → 3838.62 | 1952.23 → 2302.41 | 2383.87 → 2812.81 | — | 3.899 → 3.944 |

For the 4096 × 355 stream, SS allows a 2 ns clock with two disabled
edges after word 31 and each following group. The maximum-wire FF
rewind needs at least 1125 ps of CLK high including margin. Its 50% duty
clock therefore needs 2250 ps. A 2 ns SS result alone cannot qualify a
2 ns clock over every corner. See the per-corner walks for the pilot's
longer reset and the FF convergence settings.

The estimates use distributed BL resistance and bank-local WL and
SAMPLE RC. Differences between the two timing columns include changes
to calibration and pacing in addition to layout changes. The three 148-bit layouts are
unchanged. Their energy estimates changed because SAMPLE now uses
its own routed length in the switching load. For circuit
comparisons under the same load, use the three-read sizing measurements
in [ROM timing](rom_timing.md#loaded-sequential-reads).
