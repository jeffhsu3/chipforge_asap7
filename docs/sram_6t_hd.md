# 6T 1:1:1 High-Density (HD) SRAM Bitcell and Array

`chipforge_asap7.sram6t_hd` compiles an all-Python, self-contained ASAP7 6T
1:1:1 high-density (HD) bitcell (`sram_cell_6t_111`, **108 × 216 nm =
0.023328 µm²/bit**, **42.87 Mbit/mm²** raw) and its full array cell family
(replica, row dummy, column cap, well/substrate tap, edge filler, and top/bottom
dummy end rows), with no external OpenFinRAM GDS dependency.

Compared to the 1:2:2 cell (`sram_cell_6t_122`, 108 × 270 nm = 0.029160 µm²/bit,
34.29 Mbit/mm²) in [sram_6t.md](sram_6t.md):

| Metric | `sram_cell_6t_122` (1:2:2 HC/HP) | `sram_cell_6t_111` (1:1:1 HD) | Change |
|---|---:|---:|---:|
| Footprint | 108 × 270 nm | **108 × 216 nm** | **−20.0% area** |
| Area / bit | 0.029160 µm² | **0.023328 µm²** | **1.25× denser** |
| Raw bitcell density | 34.29 Mbit/mm² | **42.87 Mbit/mm²** | 1.16× TSMC N7 HD (0.027 µm²) |
| Fins / cell (PU:PD:PG) | 10 (1:2:2) | **6 (1:1:1)** | **−40% fins** |
| 4:1 mux column height | 1,080 nm (22.5 M4 tracks) | **864 nm (18.0 M4 tracks)** | Exact integer M4 pitch |
| TT standby leakage (0.70 V, 25 °C) | 29.22 pA | **17.05 pA** | **−41.6%** |
| TT Read SNM / Write Margin | 148.8 / 295.3 mV | **156.5 / 225.6 mV** | +7.7 mV RSNM, no assist needed |

## Grid and topology

- **Exact multi-grid alignment:** 216 nm is `8 × 27 nm` (fin pitch) and
  `6 × 36 nm` (M2 pitch), so all six M2 tracks sit on an exact 36 nm grid with
  18 nm width and 18 nm spacing (`y = 0` WL pad, `36` VSS, `72` BLN, `108` VDD,
  `144` BL, `180` VSS, `216` WL pad). Four rows (`864 nm`) are an exact
  `18 × 48 nm` M4 pitch, eliminating the two-phase M4 track alternation needed
  at 1,080 nm.
- **180° point-symmetric FEOL:** four separate N/P/P/N 1-fin ACTIVE bands on fin
  tracks `f1, f3, f5, f7` (centres 27, 81, 135, 189 nm; 10 nm enclosure → 27 nm
  band height) with empty separation tracks `f0, f2, f4, f6, f8`. N-well spans
  `y ∈ [54, 162] nm`, giving exact 13.5 nm clearance/enclosure (`SRAM.ACTIVE.WELL.S.5`
  and `SRAM.ACTIVE.WELL.EN.2`).
- **Clean array perimeter:** `col_cap_6t_111`, `dummy_sram_6t_111`,
  `tapcell_sram_6t_111`, `filler_edge_6t_111`, and the 216 nm dummy end row
  (`dummy_vertical_6t_111`, `dummy_corner_6t_111`, `dummy_cap_corner_6t_111`,
  `tapcell_dummy_6t_111`) tie every dummy device off with zero floating nodes
  and keep 46 nm of ACTIVE clearance before tap implant transitions.
- **Replica cell (`sram_cell_6t_111_rep`):** drops a V0/M1 strap tying internal
  `QB` (`x = 54` LISD) up to the `VDD` M1 bar (`y = 108 nm`) so the cell always
  discharges `BL` on read.

## Verification

- **DRC (`gdscheck --process asap7 --suite main`):** **0 violations** on all 11
  leaf cells (including `tapcell_cap_6t_111`), `array_x2x4_6t_111`,
  `sramcol_x4_6t_111`, `sramcol_x4_6t_111_rep2`, `array_x4x4_6t_111_full`,
  `end_row_x4_6t_111`, `half_x4x4_6t_111` (both 18 nm and 54 nm wide M3
  wordlines), `half_x16x4_6t_111_wl54`, `half_x256x4_6t_111_wl54` (2,048 words),
  and `half_x512x4_6t_111_wl54` (4,096 words, using outer `tapcell_cap_6t_111`
  to stay within `ACTIVE.LUP.1` 30 µm latch-up reach).
- **LVS (KLayout `asap7.lvs`):** exact netlist match on `half_x4x4_6t_111_noend`,
  `half_x4x4_6t_111`, `half_x4x4_6t_111_wl54`, `half_x16x4_6t_111_wl54`, and
  `sramcol_x4_6t_111_rep2`.
- **Conditional minimum-area proof (`verification/sram_6t_hd_minimum.py`):**
  Z3 proves `108 × 216 nm = 0.023328 µm²/bit` is the exact lower bound under the
  retained 1/1/1/1 template and 10 nm ACTIVE enclosure (`proved_for_retained_6t_111_template`):

```bash
uv run --with gdstk python -m chipforge_asap7.verification.sram_6t_hd_minimum \
  --gdscheck-root ../gdscheck --out build/sram_6t_hd_minimum
```

- **BSIM-CMG 107 SPICE (`sram6t_hd/array_bench.py`):**

| Corner | Hold SNM | Read SNM | Write Margin | `I_read` | `I_leak` | 256-WL (`10.65 fF`) write flip | 256-WL 300 ps BL split | Min half-select hold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `typical` (0.70 V, 25 °C) | 304.7 mV | 156.5 mV | 225.6 mV | 15.29 µA | 17.05 pA | 45.0 ps | 387.2 mV | 581.1 mV |
| `slow` (0.63 V, 125 °C) | 255.8 mV | 139.1 mV | 212.9 mV | 8.22 µA | 463.39 pA | 61.0 ps | 211.3 mV | 528.3 mV |
| `fast` (0.77 V, −40 °C) | 344.9 mV | 168.6 mV | 228.6 mV | 27.00 µA | 19.78 pA | 35.0 ps | 628.3 mV | 625.7 mV |

No wordline underdrive or negative bitline write assist is required at nominal
supply across corners.

## 216 nm Pitch-Matched Column IO Spine & Split Column

`chipforge_asap7.sram6t_hd` also provides a pitch-matched **864 nm-tall
(`4 × 216 nm = 18 × 48 nm` exact M4 pitch)** two-sided 4:1 column IO spine
([bitline_mux_216.py](../src/chipforge_asap7/sram6t_hd/bitline_mux_216.py),
[spine.py](../src/chipforge_asap7/sram6t_hd/spine.py)) and full split column
([column.py](../src/chipforge_asap7/sram6t_hd/column.py)) exposing the identical
pin contract as `chipforge_asap7.sram6t.column`:

```text
←─ left half array                                                 right half array ─→
│mrg│tap│ L mux(4x216) │gap│ WriteDrv │ SenseAmp │ OutLatch▼ │tap│gap│ R mux │tap│mrg│
│108│108│     540      │162│   648    │   702    │    756    │108│162│  540  │108│108│
```

- **216 nm 2-fin bitline precharge + 4:1 mux leaf (`SidewaysMux216Spec`, `540 × 216 nm`):**
  two 2-fin RVT strips (`y ∈ [27, 81]` and `[135, 189]` nm) separated by a 54 nm
  gate-contact channel (`seam = 108 nm`), `grid_offset = 0.0` (all fins on
  ASAP7's canonical `13.5 + 27·k` nm grid — eliminating `FIN.S.1`), all five
  interior M2 tracks on the exact 36 nm M2 pitch (`SAN=36`, `BLN=72`,
  `PRECHN/YSELN=108`, `BL/YSEL=144`, `SA=180`), and zero vertical bitline jog
  at the array seam. Odd leaves are `swapped=True` to match y-mirrored odd array
  rows.
- **Two-sided 864 nm column IO spine (`SplitIoColumn216Spec`, `4,050 × 864 nm = 3.4992 µm²`):**
  **6.25% smaller** than the compact 270 nm split spine (`3,456 × 1,080 nm = 3.7325 µm²`)
  while using full DRC-clean `(162, 162)` 648 nm logic cells (`WriteDriverSpec`,
  `SenseAmpRowSpec`, y-mirrored `OutputLatchSpec(fingers=2)`) at `logic_y = 54 nm`,
  integrated 2-CPP N-well taps (`mux_nwell_tap216_x4`) abutting both mux NWELLs,
  dual-sided supply straps tying `VDD`/`VSS` across the entire spine, internal
  `OE = VDD` / `OEB = VSS` M4 ties (`tie_oe=True`, always-driven `Q`), and all
  six M4 routes on exact `m4_grid = (0, 12)` 48 nm tracks (`y = 60, 108, 156,
  204, 732, 780 nm`).
- **Unified column supply seam:** two vertical M3 tie bars inside each 108 nm
  entry margin (`VSS` at 24 nm, `VDD` at 66 nm from the array edge) stitch each
  half's tapcell M2 rails (`36/108/180 nm`) directly to the spine's leaf M2
  rails (`0/216/432/648/864 nm`) with zero added width.

### Split column area comparison (`1:1:1 HD` vs `1:2:2`)

| Macro depth (words/bit) | `sram6t` (1:2:2, 1.080 µm pitch) | `sram6t_hd` (1:1:1, 0.864 µm pitch) | Area savings |
|---|---:|---:|---:|
| Spine only | 3.456 × 1.080 = 3.733 µm² | **4.050 × 0.864 = 3.499 µm²** | **−6.3%** |
| 256 words (32 WL/half) | 11.232 × 1.080 = 12.131 µm² | **11.826 × 0.864 = 10.218 µm²** | **−15.8%** |
| 512 words (64 WL/half) | 18.144 × 1.080 = 19.596 µm² | **18.738 × 0.864 = 16.190 µm²** | **−17.4%** |
| 1,024 words (128 WL/half) | 31.968 × 1.080 = 34.525 µm² | **32.562 × 0.864 = 28.134 µm²** | **−18.5%** |
| 2,048 words (256 WL/half) | 59.616 × 1.080 = 64.385 µm² | **60.210 × 0.864 = 52.021 µm²** | **−19.2%** |

### Spine & split column verification

- **DRC (`gdscheck --process asap7 --suite main`):** **0 total violations**
  (zero waivers — fixing all five `sram6t` tile waivers `FIN.S.1`, `M4.AUX.1`,
  `M4.AUX.2`, `M2.S.4`, `SRAM.LISD.S.4`) on `SplitIoColumn216Spec` (`tie_oe=True`
  and `tie_oe=False`), 2-column vertical spine stack (`4,050 × 1,728 nm`),
  `col6t_hd_split_x4x4`, `col6t_hd_split_x4x4_noend`,
  `col6t_hd_split_x4x4_wl54_pc36`, `col6t_hd_split_x16x4_wl54`, 2-column split
  stack, `col6t_hd_split_x128x4_wl54_pc36` (1,024 words, 1.68 s), and
  `col6t_hd_split_x256x4_wl54_pc36` (2,048 words, 2.87 s).
- **LVS (`gdsbend` native ASAP7 LVS, `engine="gdsbend"`, `CHIPFORGE_LVS_FALLBACK=fail`):**
  100% match (`layout.gdsbend.json`) on `bitline_mux216_s0of4`,
  `bitline_mux216_s1of4_sw`, `bitline_mux216_x4` (`tie_bodies=True`), and with
  **physical body taps (`tie_bodies=False`)** on `half_x4x4_6t_111_wl54`,
  `SplitIoColumn216Spec` (`tie_oe=True`/`False`), `col6t_hd_split_x4x4`,
  `col6t_hd_split_x4x4_noend`, `col6t_hd_split_x4x4_wl54_pc36`,
  `col6t_hd_split_x16x4_wl54`, `col6t_hd_split_x128x4_wl54_pc36` (18.1 s), and
  `col6t_hd_split_x256x4_wl54_pc36` (45.2 s).
- **BSIM-CMG 107 SPICE transient bench on Boat.dev (`sram6t_hd/column_bench.py`,
  8 cycles exercising L & R writes `0→1`/`1→0`, reads, twin-cell isolation, and
  all 64 cells monitored for half-select disturb):**

| Workload | Corner | `C_BL` / rail | Pass | Write flip (`0→1` / `1→0`) | `|ΔBL|` at `SAE` | `SAE → Q` | Min hold margin |
|---|---|---:|:---:|---:|---:|---:|---:|
| `x8` native | `typical` (0.70 V, 25 °C) | 0.32 fF | Pass | 37.3 / 34.3 ps | 709.5–714.1 mV | 40.7–45.0 ps | 583.5 mV |
| `x8` native | `slow` (0.63 V, 125 °C) | 0.32 fF | Pass | 48.6 / 44.0 ps | 637.0–639.0 mV | 53.6–59.0 ps | 530.0 mV |
| `x8` native | `fast` (0.77 V, −40 °C) | 0.32 fF | Pass | 30.3 / 28.6 ps | 779.5–786.4 mV | 35.6 ps | 629.9 mV |
| 1,024-word load | `typical` (0.70 V, 25 °C) | 7.82 fF | Pass | 146.7 / 143.4 ps | 480.3–482.0 mV | 40.8–44.9 ps | 581.3 mV |
| 1,024-word load | `slow` (0.63 V, 125 °C) | 7.82 fF | Pass | 223.1 / 217.4 ps | 269.4–282.0 mV | 53.7–59.1 ps | 528.5 mV |
| 1,024-word load | `fast` (0.77 V, −40 °C) | 7.82 fF | Pass | 101.6 / 99.8 ps | 698.7–699.3 mV | 35.6 ps | 626.1 mV |

## Full Macro Compiler (`sram6t_hd`)

`chipforge_asap7.sram6t_hd` compiles complete single-port 1RW macros
`sram6t_hd_<words>x<bits>` (`32..4096` words × `2..128` bits, up to **64 KiB /
524,288 bits**) with the identical
pin and behavioural contract as `chipforge_asap7.sram6t` (`CLK`, `CEB`, `WEB`,
`ADDR`, `DIN`, `DOUT`, `VDD`, `VSS`):

- **Modules:**
  [periphery.py](../src/chipforge_asap7/sram6t_hd/periphery.py),
  [strips.py](../src/chipforge_asap7/sram6t_hd/strips.py),
  [supply.py](../src/chipforge_asap7/sram6t_hd/supply.py),
  [replica.py](../src/chipforge_asap7/sram6t_hd/replica.py),
  [stack.py](../src/chipforge_asap7/sram6t_hd/stack.py),
  [centre.py](../src/chipforge_asap7/sram6t_hd/centre.py),
  [macro.py](../src/chipforge_asap7/sram6t_hd/macro.py),
  [macro_bench.py](../src/chipforge_asap7/sram6t_hd/macro_bench.py),
  [reduced_bench.py](../src/chipforge_asap7/sram6t_hd/reduced_bench.py),
  [views.py](../src/chipforge_asap7/sram6t_hd/views.py), and
  [chipforge_backend/sram6t_hd.py](../src/chipforge_asap7/chipforge_backend/sram6t_hd.py).
- **Exact multi-grid stack alignment:**
  - `END = 216 + 54 = 270 nm` (`10 × 27 nm`) keeps every fin across the centre
    band, replica, and upper/lower stacks locked on ASAP7's `13.5 + 27·k` nm
    grid (0 `FIN.S.1` macro-wide).
  - `COLUMN = 864 nm` (`18 × 48 nm`) puts every stacked column on ONE M4 phase
    (single spine variant per stack, zero alternating M4 jogs).
  - Extended `Q` M3 stub (`y ∈ [54, 836] nm`) lets `stack.py` drop `Q` in
    `[636, 820] nm`, cleanly above `D`/`WRENA`/`WRENAN` (`[252, 396] nm`) and
    the full-width M4 supply ties (`VSS=444`, `VDD=492 nm`), with `≥ 144 nm`
    M5 gap between `DL<i>` and `DOUT<i>`.
  - Native `sram_cell_6t_111_rep` (`replica_cells=2`) tracks the 1-fin cell
    read current cleanly across TT/FF/SS without `SRAM.LISD.S.4` violations.
  - **64 KiB (`512` wordlines/half = `4096` words) architecture:**
    - Outer cap tapcell (`tapcell_cap_6t_111`, `pass_bl=False`, extended M2
      supply rails) between `filler_edge_6t_111` and `col_cap_6t_111` (plus
      `tapcell_dummy_6t_111` in end rows) keeps 512-WL arrays within
      `ACTIVE.LUP.1` 30 µm latch-up reach with zero floating bitline stubs.
    - Two-tap wordline strips (`ONE_TAP_STRIP_UM = 28 µm` per tap, inner tap in
      the spine's 108 nm entry margin outside `SRAMDRC`, zero added width).
    - 14-track `486 nm` rank band (`GateRowSpec.pin_at` M3 pins for the four
      mutually disjoint top predecode nets `G2[0..3]`/`G2[4..7]`, sharing one
      M2 track with `left_tap=True`), plus 2-row tap-limited `b_driver_rows`.
    - Dual parallel M5 risers (`wrena_m5_tracks = 2`) for `wrena` / `wrenan`
      above 256 wordlines and 64 bits so the far write driver finishes 56 µm
      bitline discharge before WL rises even at FF + 188 Ω/µm maximum wires.
  - GDS export preserves `precision = 2.5e-10` (0.25 nm database grid) for
    half-nm 1:1:1 coordinates.

### Full macro area comparison (`1:1:1 HD` vs `1:2:2`)

| Macro | `sram6t` (`1:2:2`) | `sram6t_hd` (`1:1:1 HD`) | Macro Area Delta | LEF Pins |
|---|---:|---:|---:|---:|
| `32x2` | 4.81 × 14.04 = 67.5 µm² | 5.99 × 12.53 = 75.1 µm² | +11.3% (spine-width dominated) | 14 / 14 |
| `64x2` | 5.67 × 14.04 = 79.6 µm² | 6.86 × 12.96 = 88.9 µm² | +11.6% | 15 / 15 |
| `128x4` | 7.40 × 16.20 = 119.8 µm² | 8.59 × 14.69 = 126.1 µm² | +5.2% | 20 / 20 |
| `256x16` | 10.85 × 30.02 = 325.9 µm² | **12.04 × 25.92 = 312.1 µm²** | **−4.2%** | 45 / 45 |
| `512x32` | 17.77 × 49.90 = 886.5 µm² | **18.95 × 41.90 = 794.2 µm²** | **−10.4%** | 78 / 78 |
| `1024x64` | 31.59 × 91.80 = 2,900.0 µm² | **32.78 × 76.03 = 2,492.2 µm²** | **−14.1%** | 143 / 143 |
| `2048x64` | 59.24 × 92.23 = 5,463.6 µm² | **60.43 × 76.46 = 4,620.4 µm²** | **−15.4%** | 144 / 144 |
| `1024x128` | 31.59 × 169.13 = 5,342.8 µm² | **32.78 × 139.10 = 4,559.6 µm²** | **−14.7%** | 271 / 271 |
| `2048x128` (32 KiB) | 59.24 × 169.99 = 10,070.0 µm² | **60.43 × 139.10 = 8,405.5 µm²** | **−16.5%** | 272 / 272 |
| `4096x64` (32 KiB) | — | **115.94 × 78.19 = 9,065.4 µm²** | 0.03458 µm²/bit | 145 / 145 |
| **`4096x128` (64 KiB)** | 114.53 × 172.15 = 19,717.3 µm² | **115.94 × 141.70 = 16,428.0 µm²** | **−16.7%** (**31.91 Mbit/mm²**, 74.5% eff.) | 273 / 273 |

### Physical & electrical verification

- **DRC (`gdscheck --process asap7 --suite main`):** **0 total violations**
  (vs 390 on `sram6t_32x2`) across `sram6t_hd_32x2` (1.3 s), `64x2` (1.6 s),
  `128x4` (2.5 s), `256x16` (7.8 s), `512x32` (24.2 s, exercising
  `prechn_rows=2`, `prechn_strap=126`, 2 `SAE` risers), `1024x64` (61.5 s,
  exercising `wordline_m3=54` and `b_split=True`), `2048x128` (119.7 s, 32 KiB),
  `4096x2` (21.8 s), and **`4096x128`** (282.3 s, **64 KiB / 524,288 bits**,
  115.94 × 141.70 = 16,428.0 µm², 1.22:1 aspect ratio, 31.91 Mbit/mm²).
- **LVS (`gdsbend` native ASAP7 LVS, `engine="gdsbend"`, `CHIPFORGE_LVS_FALLBACK=fail`, `tie_bodies=False`):**
  **100% match** against **both** hierarchical `macro.netlist` and flat
  `periphery.macro_cdl(spec)` on `sram6t_hd_32x2` (3.7 / 3.1 s), `64x2`
  (7.4 / 7.7 s), `128x4` (26.9 / 22.9 s), `256x16` (136.2 / 129.2 s), and
  `4096x2` (33.3 / 47.3 s), plus `sram6t_hd_centre_4096x128` (45.5 s, with
  supply straps).
- **Clocked BSIM-CMG 107 macro SPICE on Boat.dev:**
  - Full-macro benches (`sram6t_hd/macro_bench.py`, `replica_cells=2`, 2.0 ns period, KLU):

| Macro | Corner | Pass | `CLK → DOUT` (vs `1:2:2`) | Write Margin | `E_read` (vs `1:2:2`) | `E_write` (vs `1:2:2`) | Final Cell Errors |
|---|---|:---:|---:|---:|---:|---:|---:|
| `sram6t_hd_64x2` | `typical` (0.70 V, 25 °C) | Pass | **226.54 ps** (−1.5%) | 148.33 ps | **0.04485 pJ** (−13.4%) | **0.04022 pJ** (−20.0%) | 0 / 128 |
| `sram6t_hd_64x2` | `fast` (0.77 V, −40 °C) | Pass | **170.10 ps** (−1.1%) | 110.09 ps | **0.06287 pJ** (−12.2%) | **0.05648 pJ** (−17.9%) | 0 / 128 |
| `sram6t_hd_64x2` | `slow` (0.63 V, 125 °C) | Pass | **319.65 ps** (−1.3%) | 211.95 ps | **0.03454 pJ** (−11.2%) | **0.03108 pJ** (−18.0%) | 0 / 128 |
| `sram6t_hd_256x2` | `typical` (0.70 V, 25 °C) | Pass | **243.62 ps** (−1.9%) | 165.00 ps | **0.07817 pJ** (−10.1%) | **0.07283 pJ** (−14.9%) | 0 / 512 |
| `sram6t_hd_256x2` | `fast` (0.77 V, −40 °C) | Pass | **181.35 ps** (−0.4%) | 121.94 ps | **0.10847 pJ** (−10.1%) | **0.10241 pJ** (−13.2%) | 0 / 512 |
| `sram6t_hd_256x2` | `slow` (0.63 V, 125 °C) | Pass | **345.28 ps** (−2.8%) | 235.95 ps | **0.06082 pJ** (−6.9%) | **0.05741 pJ** (−10.7%) | 0 / 512 |
| `sram6t_hd_64x8` | `typical` (0.70 V, 25 °C) | Pass | **251.72 ps** (−5.8%) | 148.87 ps | **0.07757 pJ** (−14.0%) | **0.06106 pJ** (−24.6%) | 0 / 512 |

  - Deep/wide distributed-RC reduced benches (`sram6t_hd/reduced_bench.py`, `wire_model="rc"`, full M2/M3/M4/M5 pi-ladder RC + centre-band wires + dual-ammeter scaling, watching near bit `0` and far bit `63` at 55.3 µm):

| Macro (Reduced RC) | Corner | Pass | `CLK → DOUT` (vs `1:2:2`) | Write Margin | Far `\|ΔBL\|` at `SAE` | Far `SAE` Pulse | `E_read` (vs `1:2:2`) | `E_write` (vs `1:2:2`) |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| `sram6t_hd_2048x2` | `typical` (0.70 V, 25 °C) | Pass | **386.72 ps** (+11.2%) | 169.99 ps | 275.7 mV | 49.63 ps | **0.29919 pJ** (+1.8%) | **0.27495 pJ** (−7.8%) |
| `sram6t_hd_2048x128` | `typical` (0.70 V, 25 °C) | Pass | **629.75 ps** (+1.5%) | 319.90 ps | 378.8 mV | 112.70 ps | **3.59301 pJ** (−16.8%) | **3.24657 pJ** (−26.9%) |
| `sram6t_hd_2048x128` | `fast` (0.77 V, −40 °C) | Pass | **493.51 ps** (−1.4%) | 238.63 ps | 435.7 mV | 76.84 ps | **4.96759 pJ** (−16.5%) | **4.52707 pJ** (−25.5%) |
| `sram6t_hd_2048x128` | `slow` (0.63 V, 125 °C) | Pass | **871.94 ps** (+4.7%) | 463.42 ps | 321.5 mV | 164.28 ps | **2.65117 pJ** (−17.4%) | **2.39058 pJ** (−27.6%) |
| `sram6t_hd_4096x2` | `typical` (0.70 V, 25 °C, typ wires) | Pass | **515.56 ps** | 178.30 ps | 247.9 mV | 49.70 ps | **0.48074 pJ** | **0.48835 pJ** |
| **`sram6t_hd_4096x128`** (addr 0) | `typical` (0.70 V, 25 °C, typ wires) | Pass | **740.66 ps** | 404.26 ps | 289.7 mV | 115.71 ps | **5.37778 pJ** | **5.44986 pJ** |
| **`sram6t_hd_4096x128`** (addr 4095) | `typical` (0.70 V, 25 °C, typ wires) | Pass | **740.59 ps** | 467.05 ps | 287.4 mV | 115.81 ps | **5.47577 pJ** | **5.50790 pJ** |
| **`sram6t_hd_4096x128`** (addr 0) | `fast` (0.77 V, −40 °C, typ wires) | Pass | **565.48 ps** | 303.96 ps | 329.5 mV | 83.85 ps | **7.91536 pJ** | **7.90693 pJ** |
| **`sram6t_hd_4096x128`** (addr 0) | `slow` (0.63 V, 125 °C, typ wires) | Pass | **1047.26 ps** | 527.05 ps | 248.5 mV | 165.68 ps | **3.77896 pJ** | **3.87671 pJ** |
| **`sram6t_hd_4096x128`** (addr 0) | `fast` (0.77 V, −40 °C, **max wires**) | Pass | **717.68 ps** | 258.33 ps | 298.6 mV | 66.54 ps | **9.28000 pJ** | **9.67385 pJ** |
| **`sram6t_hd_4096x128`** (addr 0) | `slow` (0.63 V, 125 °C, **max wires**) | Pass | **1187.81 ps** | 548.62 ps | 251.3 mV | 162.37 ps | **4.30914 pJ** | **4.39913 pJ** |

- **Flow collateral, OpenROAD & OpenSTA:** `write_views` emits `.gds`, `.cdl`,
  `.lef` (OpenROAD `read_lef` clean with 0 warnings on `4096x128`), `.v`,
  `_{tt,ff,ss}.lib` (OpenSTA `read_liberty` clean with 0 warnings across
  `64x8` and `4096x128`; −36.2% static leakage at `1024x64` TT: `2,378.9 nW` vs
  `3,725.9 nW`; `17.17 µW` at 64 KiB `4096x128` TT = `32.7 pW/bit`), and
  `manifest.json` (`family: "sram6t_hd"`, `ports: "1rw"`, `timing_qualified: false`
  since Liberty uses the SPICE-anchored analytical model rather than full
  extracted PEX signoff).

### Usage

Generate all flow views for a 64 KiB macro:

```bash
uv run --with gdstk python -m chipforge_asap7.sram6t_hd.views \
  --wordlines 512 --bits 128 --output-dir build/sram6t_hd_4096x128
```

Use as a ChipForge single-port SRAM provider (auto-registered on `import chipforge_asap7`):

```python
import chipforge_asap7  # registers "asap7_sram6t_hd"
from chipforge.memory.factory import get_provider

provider = get_provider("asap7_sram6t_hd")
mem = provider.create_sram(depth=4096, total_bits=128)  # -> sram6t_hd_4096x128 (64 KiB)
```
