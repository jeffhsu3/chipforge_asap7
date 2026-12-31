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
[din_latch.py](../src/chipforge_asap7/sram6t_hd/din_latch.py),
[spine.py](../src/chipforge_asap7/sram6t_hd/spine.py)) and full split column
([column.py](../src/chipforge_asap7/sram6t_hd/column.py)) with an integrated
pitch-matched 1-bit `DIN` latch (`DinLatchSpec`, 432 × 648 nm):

```text
←─ left half array                                                            right half array ─→
│mrg│tap│ L mux(4x216) │gap│ DinLatch │ WriteDrv │ SenseAmp │ OutLatch▼ │tap│gap│ R mux │tap│mrg│
│108│108│     540      │162│   432    │   648    │   702    │    756    │108│162│  540  │108│108│
```

- **216 nm 2-fin bitline precharge + 4:1 mux leaf (`SidewaysMux216Spec`, `540 × 216 nm`):**
  two 2-fin RVT strips (`y ∈ [27, 81]` and `[135, 189]` nm) separated by a 54 nm
  gate-contact channel (`seam = 108 nm`), `grid_offset = 0.0` (all fins on
  ASAP7's canonical `13.5 + 27·k` nm grid — eliminating `FIN.S.1`), all five
  interior M2 tracks on the exact 36 nm M2 pitch (`SAN=36`, `BLN=72`,
  `PRECHN/YSELN=108`, `BL/YSEL=144`, `SA=180`), and zero vertical bitline jog
  at the array seam. Odd leaves are `swapped=True` to match y-mirrored odd array
  rows.
- **Pitch-matched 1-bit `DIN` latch (`DinLatchSpec`, `dinlatch_2n2p_h162x162`, `432 × 648 nm`):**
  8 CPP (`lcm(24, 36, 48, 54, 108)` — preserving every M3/M4/M5/CPP/fin grid
  phase), `(162, 162)` 2-row `RowStack` matching `WriteDriverSpec`, 8T 2-fin
  static transmission-gate D-latch clocked by dual-phase `DLCK`/`DLCKB` risers,
  strictly M1–M3 only. Bridges internal `Q → WriteDriver.D` (`DL`) on M4 inside
  the spine, removing all `bits` `DIN` latches and `DL<i>` vertical M5 risers
  from the centre band (`control_end`).
- **Two-sided 864 nm column IO spine (`SplitIoColumn216Spec`, `4,482 × 864 nm = 3.872 µm²`):**
  integrates `DinLatchSpec` (`432 nm`) left of `WriteDriverSpec` (`648 nm`),
  `SenseAmpRowSpec` (`702 nm`), and y-mirrored `OutputLatchSpec(fingers=2)`
  (`756 nm`) at `logic_y = 54 nm`, with 2-CPP N-well taps (`mux_nwell_tap216_x4`)
  abutting both mux NWELLs, dual-sided supply straps, internal `OE = VDD` /
  `OEB = VSS` M4 ties (`tie_oe=True`), and all M4 routes on exact
  `m4_grid = (0, 12)` 48 nm tracks. On the replica column, `DinLatch` is tied
  transparent (`DIN = VSS`, `DLCK = VSS`, `DLCKB = VDD`) to prevent floating
  nodes in BSIM-CMG DC operating-point analysis.
- **Unified column supply seam:** two vertical M3 tie bars inside each 108 nm
  entry margin (`VSS` at 24 nm, `VDD` at 66 nm from the array edge) stitch each
  half's tapcell M2 rails (`36/108/180 nm`) directly to the spine's leaf M2
  rails (`0/216/432/648/864 nm`) with zero added width.

### Split column area comparison (`1:1:1 HD` vs `1:2:2`)

| Macro depth (words/bit) | `sram6t` (1:2:2, 1.080 µm pitch) | `sram6t_hd` (1:1:1 HD, 0.864 µm pitch, incl. `DinLatch`) | Area savings |
|---|---:|---:|---:|
| Spine only | 3.456 × 1.080 = 3.733 µm² | **4.482 × 0.864 = 3.872 µm²** (incl. 1-bit `DinLatch`) | +3.7% (saves `DIN` latch row in centre band) |
| 256 words (32 WL/half) | 11.232 × 1.080 = 12.131 µm² | **12.258 × 0.864 = 10.591 µm²** | **−12.7%** |
| 512 words (64 WL/half) | 18.144 × 1.080 = 19.596 µm² | **19.170 × 0.864 = 16.563 µm²** | **−15.5%** |
| 1,024 words (128 WL/half) | 31.968 × 1.080 = 34.525 µm² | **32.994 × 0.864 = 28.507 µm²** | **−17.4%** |
| 2,048 words (256 WL/half) | 59.616 × 1.080 = 64.385 µm² | **60.642 × 0.864 = 52.395 µm²** | **−18.6%** |
| 4,096 words (512 WL/half) | — | **116.154 × 0.864 = 100.357 µm²** | 0.02450 µm²/bit |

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
  [din_latch.py](../src/chipforge_asap7/sram6t_hd/din_latch.py),
  [periphery.py](../src/chipforge_asap7/sram6t_hd/periphery.py),
  [strips.py](../src/chipforge_asap7/sram6t_hd/strips.py),
  [supply.py](../src/chipforge_asap7/sram6t_hd/supply.py),
  [replica.py](../src/chipforge_asap7/sram6t_hd/replica.py),
  [stack.py](../src/chipforge_asap7/sram6t_hd/stack.py),
  [control_end.py](../src/chipforge_asap7/sram6t_hd/control_end.py),
  [band_wires.py](../src/chipforge_asap7/sram6t_hd/band_wires.py),
  [wing_blocks.py](../src/chipforge_asap7/sram6t_hd/wing_blocks.py),
  [centre.py](../src/chipforge_asap7/sram6t_hd/centre.py),
  [macro.py](../src/chipforge_asap7/sram6t_hd/macro.py),
  [macro_bench.py](../src/chipforge_asap7/sram6t_hd/macro_bench.py),
  [reduced_bench.py](../src/chipforge_asap7/sram6t_hd/reduced_bench.py),
  [views.py](../src/chipforge_asap7/sram6t_hd/views.py), and
  [chipforge_backend/sram6t_hd.py](../src/chipforge_asap7/chipforge_backend/sram6t_hd.py).
- **Exact multi-grid stack alignment & Option A1 in-spine `DIN` architecture:**
  - `END = 216 + 54 = 270 nm` (`10 × 27 nm`) keeps every fin across the centre
    band, replica, wing decap arrays, and upper/lower stacks locked on ASAP7's
    `13.5 + 27·k` nm grid (0 `FIN.S.1` macro-wide).
  - `COLUMN = 864 nm` (`18 × 48 nm`) puts every stacked column on ONE M4 phase
    (single spine variant per stack, zero alternating M4 jogs).
  - **Right-edge horizontal M4 `DIN<i>` inputs:** each 864 nm stack column has
    18 M4 tracks (only 2 used for `VSS = 462` / `VDD = 510 nm` supply ties), so
    `DIN<i>` enters horizontally on M4 from the right macro edge (`vss_tie.x1`,
    `0 mod 24`, `≥ 192 nm` / 3 empty tracks clear of `VDD`/`VSS` M4 OBS) direct
    into `DinLatch.DIN` (`y ∈ [660, 732] nm`). `macro_lef` promotes every stack
    `DIN[i]` pin cleanly with zero changes to `sram6t/views.py`.
  - **Shared dual-phase `DLCK`/`DLCKB` clock risers:** `hd_mode_row` adds
    `DLCKB = NOT(LCK)` and `DLCK = NOT(DLCKB)` (`DLCK_FANOUT = 8`, 4 fins/bit
    per phase) routed on `dlck_m5_tracks` (`1` up to 64 bits, `2` past 64 bits)
    into the spine (`[252, 426] nm` lower window alongside `WRENA`/`WRENAN`),
    leaving all `DOUT<i>` M5 tracks strictly inside the 4,482 nm spine
    (`≤ 76 / 93` tracks on 128-bit macros).
  - Native `sram_cell_6t_111_rep` (`replica_cells=2`) tracks the 1-fin cell
    read current cleanly across TT/FF/SS without `SRAM.LISD.S.4` violations.
  - **Compacted centre band & wing MOSCAP decoupling (`control_end.py`, `centre.py`, `wing_blocks.py`):**
    - With all `DIN` latches moved into the column spine, `control_end` holds
      only the `6..13` `ADDR`/`WEB` latches in a single row and compacts all
      control/decode/B-driver/replica logic into **4–6 tight rows (2–3 M4
      channels)**, cutting 64 KiB `4096x128` centre-band height from `30.024 µm`
      to **`15.768 µm` (−47.5%)** and total macro area from `16,428.0 µm²` to
      **`14,830.2 µm²` (−9.7%, `35.35 Mbit/mm²`, `82.5%` array efficiency)**.
    - Keeps `b_rows = 2` on `4096x128` (zero B-rail RC regression) with a
      symmetric `±648 nm` nudge opening 378 nm flanking inner M3+M5 supply
      corridors (inner M3 stops strictly at `block_top`; inner M5 ties up to
      the replica column's M4 supply bars) stiffened by dense balanced
      horizontal M4 supply bridges and periodic wing M5 strap pairs (`~4.32 µm`
      pitch), cutting central-logic VDD+VSS loop resistance from `~635 Ω` to
      **`48.8 Ω`** typical (`115.3 Ω` maximum wires) on `4096x128` and
      **`49.2 Ω`** on `4096x64`.
    - **Wing MOSCAP decoupling (`DecapCellSpec` / `sram6t_hd_decap_cell`,
      `1,080 × 486 nm`, 192 RVT fins, M1–M3 only):** split-poly wiring
      (`G_n = VDD`, `G_p = VSS`, zero 4-terminal shorted FETs so BSIM-CMG 107
      at −40 °C is NaN-free) with integrated 2-CPP body taps (`ACTIVE.LUP.1`),
      `2.16 µm` internal M3 mesh (`m3_strap_pitch_cols=2`), and M4/M5 top-level
      supply stitching, tiled automatically into open wing pockets
      (`decap=True` default, `decap=False` opt-out yielding `*_nodecap` variant
      names) — adding **`458` tiles (`5.80 pF` total BSIM-CMG TT, `5.52 pF / 95%`
      effective at 1 GHz, `2.76 pF / 47%` effective at 5 GHz, wing RC `15–42 ps`)**
      on `4096x128` and **`595` tiles (`7.54 pF` total, `7.03 pF / 93%` at 1 GHz)**
      on `4096x64`.
    - **Standalone PMOS power-gating sleep header cell (`PgHeaderSpec` /
      `sram6t_hd_pg_header`, `1,080 × 486 nm`, 192 PMOS fins, M1–M3 only):**
      DRC/LVS/SPICE-verified `VDD → VVDD` cell (`41 Ω` TT / `27 Ω` FF / `70 Ω` SS;
      `4.3 nA` TT / `241 nA` SS off current) provided as a standalone building
      block only; full gated macro integration (`VVDD` grid, well separation,
      output isolation, staged wake-up) is not yet wired, so
      `MacroSpec(..., power_gate=True)` raises `NotImplementedError`.
  - **64 KiB (`512` wordlines/half = `4096` words) array & periphery:**
    - Outer cap tapcell (`tapcell_cap_6t_111`, `pass_bl=False`, extended M2
      supply rails) between `filler_edge_6t_111` and `col_cap_6t_111` (plus
      `tapcell_dummy_6t_111` in end rows) keeps 512-WL arrays within
      `ACTIVE.LUP.1` 30 µm latch-up reach with zero floating bitline stubs.
    - Two-tap wordline strips (`ONE_TAP_STRIP_UM = 28 µm` per tap, inner tap in
      the spine's 108 nm entry margin outside `SRAMDRC`, zero added width).
    - 14-track `486 nm` rank band (`GateRowSpec.pin_at` M3 pins for the four
      mutually disjoint top predecode nets `G2[0..3]`/`G2[4..7]`, sharing one
      M2 track with `left_tap=True`), plus 2-row tap-limited `b_driver_rows`.
    - Dual parallel M5 risers (`wrena_m5_tracks = 2`, `dlck_m5_tracks = 2`)
      above 256 wordlines / 64 bits so far write drivers and pitch-matched
      `DinLatch` clocks close cleanly even at FF + 188 Ω/µm maximum wires.
  - GDS export preserves `precision = 2.5e-10` (0.25 nm database grid) for
    half-nm 1:1:1 coordinates.

### Full macro area comparison (`1:1:1 HD` vs `1:2:2`)

| Macro | `sram6t` (`1:2:2`) | `sram6t_hd` (`1:1:1 HD`, compacted + wing decap) | Macro Area Delta | Band / Wing Decap | LEF Pins |
|---|---:|---:|---:|---:|---:|
| `32x2` | 4.81 × 14.04 = 67.5 µm² | 6.43 × 12.10 = 77.7 µm² | +15.2% (spine-width dominated) | 9.29 µm / 0 tiles | 14 / 14 |
| `64x2` | 5.67 × 14.04 = 79.6 µm² | 7.29 × 11.66 = 85.0 µm² | +6.8% | 8.86 µm / 0 tiles | 15 / 15 |
| `128x4` | 7.40 × 16.20 = 119.8 µm² | 9.02 × 13.82 = 124.7 µm² | +4.0% | 9.29 µm / 0 tiles | 20 / 20 |
| `256x16` | 10.85 × 30.02 = 325.9 µm² | **12.47 × 25.06 = 312.5 µm²** | **−4.1%** | 10.15 µm / 0 tiles | 45 / 45 |
| `512x32` | 17.77 × 49.90 = 886.5 µm² | **19.39 × 39.31 = 762.1 µm²** | **−14.0%** | 10.58 µm / 0 tiles | 78 / 78 |
| `1024x64` | 31.59 × 91.80 = 2,900.0 µm² | **33.21 × 69.98 = 2,324.2 µm²** | **−19.9%** (`28.20 Mbit/mm²`) | 13.61 µm / 24 tiles | 143 / 143 |
| `2048x64` | 59.24 × 92.23 = 5,463.6 µm² | **60.86 × 70.85 = 4,311.7 µm²** | **−21.1%** (`30.40 Mbit/mm²`) | 14.47 µm / 325 tiles | 144 / 144 |
| `1024x128` | 31.59 × 169.13 = 5,342.8 µm² | **33.21 × 128.30 = 4,261.0 µm²** | **−20.2%** (`30.76 Mbit/mm²`) | 16.63 µm / 12 tiles | 271 / 271 |
| `2048x128` (32 KiB) | 59.24 × 169.99 = 10,070.0 µm² | **60.86 × 127.44 = 7,755.7 µm²** | **−23.0%** (`33.80 Mbit/mm²`, 78.8% eff.) | 15.77 µm / 18 tiles | 272 / 272 |
| `4096x64` (32 KiB) | — | **116.37 × 71.28 = 8,294.9 µm²** | `0.03164 µm²/bit` (`31.60 Mbit/mm²`) | 14.90 µm / 595 tiles | 145 / 145 |
| **`4096x128` (64 KiB)** | 114.53 × 172.15 = 19,717.3 µm² | **116.37 × 127.44 = 14,830.2 µm²** | **−24.8%** (**`35.35 Mbit/mm²`**, **82.5% eff.**) | **15.77 µm / 458 tiles** | 273 / 273 |

### Physical & electrical verification

- **DRC (`gdscheck --process asap7 --suite main`):** **0 total violations**
  (vs 390 on `sram6t_32x2`) across `sram6t_hd_32x2`, `64x2`, `64x8`, `128x4`,
  `256x16`, `512x32` (`prechn_rows=2`, `prechn_strap=126`, 2 `SAE` risers),
  `1024x64`, `2048x2`, `2048x16`, `2048x128`, `4096x2` (`decap=True/False`),
  and **`4096x128`** (**64 KiB / 524,288 bits**, `116.37 × 127.44 = 14,830.2 µm²`,
  1.10:1 aspect ratio, `35.35 Mbit/mm²`, `82.5%` array eff., `458` MOSCAP decap
  tiles, `decap=True` and `decap=False`), plus standalone `sram6t_hd_decap_cell`,
  `sram6t_hd_pg_header`, and `dinlatch_2n2p_h162x162`.
- **LVS (`gdsbend` native ASAP7 LVS + independent KLayout 0.30.2 `asap7.lvs`, `tie_bodies=False`):**
  - `gdsbend` (`CHIPFORGE_LVS_FALLBACK=fail`, `tie_bodies=False`): **100% match**
    against both hierarchical `macro.netlist` and flat `macro_cdl(spec)` across
    `32x2`, `32x7`, `64x2`, `64x8`, `128x4`, `2048x2` (`224` tiles), `2048x16`,
    `4096x2` (`338` tiles, `decap=True/False`), plus compacted centre bands
    through `4096x128` (`decap=True` 458 tiles and `_nodecap`), `4096x64` (595
    tiles), `4096x112` (459 tiles), `2048x64` (325 tiles), `2048x96`, `2048x128`,
    and standalone `sram6t_hd_decap_cell`, `sram6t_hd_pg_header`, and
    `dinlatch_2n2p_h162x162`.
  - KLayout 0.30.2 (`asap7.lvs`, `tie_bodies=False`, unblanked): **100% match**
    on full assembled macros `32x2`, `32x7`, `64x2`, `128x4`, `256x16`, `512x32`,
    `1024x64`, `2048x16` (`224` tiles), and full **64 KiB `sram6t_hd_4096x128`**
    (`458` decap tiles, `517,304` extracted unique unit-fin MOS4 devices).
- **Extracted PDN & Decap RC (`sram6t_hd/pdn.py`):** nodal solver over drawn
  `M1..M5` + `V1..V4` supply polygons verifies `central_loop_ohm = 48.8 Ω`
  (`4096x128`), `49.2 Ω` (`4096x64`), and `29.0 Ω` (`2048x64`) on typical wires
  (`17 Ω` vias), with `> 93%` of total wing capacitance usable at 1 GHz and
  `44–75%` usable at 5 GHz.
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

  - Deep/wide distributed-RC reduced benches (`sram6t_hd/reduced_bench.py`, `wire_model="rc"`, full M2/M3/M4/M5 pi-ladder RC + compacted HD centre-band wires + 59.35 µm M4 `DIN` trunks + dual `DLCK`/`DLCKB` M5 risers + dual-ammeter scaling, watching near bit `0` and far bit `63` at 55.3 µm). Baseline table below uses ideal supplies (`supply_rc=False`); pass `supply_rc=True` (or explicit `supply_loop_ohm` + `wing_decap_rc`) to include extracted central-logic PDN resistance and wing MOSCAP RC:

| Macro (Reduced RC) | Corner | Pass | `CLK → DOUT` (vs `1:2:2`) | Write Margin | Far `\|ΔBL\|` at `SAE` | Far `SAE` Pulse | `E_read` (vs `1:2:2`) | `E_write` (vs `1:2:2`) |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| `sram6t_hd_2048x2` | `typical` (0.70 V, 25 °C) | Pass | **386.72 ps** (+11.2%) | 169.99 ps | 275.7 mV | 49.63 ps | **0.29919 pJ** (+1.8%) | **0.27495 pJ** (−7.8%) |
| `sram6t_hd_2048x128` | `typical` (0.70 V, 25 °C) | Pass | **629.75 ps** (+1.5%) | 319.90 ps | 378.8 mV | 112.70 ps | **3.59301 pJ** (−16.8%) | **3.24657 pJ** (−26.9%) |
| `sram6t_hd_2048x128` | `fast` (0.77 V, −40 °C) | Pass | **493.51 ps** (−1.4%) | 238.63 ps | 435.7 mV | 76.84 ps | **4.96759 pJ** (−16.5%) | **4.52707 pJ** (−25.5%) |
| `sram6t_hd_2048x128` | `slow` (0.63 V, 125 °C) | Pass | **871.94 ps** (+4.7%) | 463.42 ps | 321.5 mV | 164.28 ps | **2.65117 pJ** (−17.4%) | **2.39058 pJ** (−27.6%) |
| `sram6t_hd_4096x2` | `typical` (0.70 V, 25 °C, typ wires) | Pass | **515.56 ps** | 178.30 ps | 247.9 mV | 49.70 ps | **0.48074 pJ** | **0.48835 pJ** |
| **`sram6t_hd_4096x128`** (compacted) | `typical` (0.70 V, 25 °C, typ wires) | Pass | **750.43 ps** | 419.46 ps | 304.1 mV | 115.57 ps | **5.23710 pJ** | **5.38271 pJ** |
| **`sram6t_hd_4096x128`** (compacted) | `fast` (0.77 V, −40 °C, typ wires) | Pass | **578.00 ps** | 344.83 ps | 359.1 mV | 83.44 ps | **7.74812 pJ** | **7.82308 pJ** |
| **`sram6t_hd_4096x128`** (compacted) | `slow` (0.63 V, 125 °C, typ wires) | Pass | **1056.31 ps** | 552.14 ps | 255.5 mV | 166.11 ps | **3.64418 pJ** | **3.81736 pJ** |
| **`sram6t_hd_4096x128`** (compacted) | `fast` (0.77 V, −40 °C, **max wires**, 188 Ω/µm M2) | Pass | **741.61 ps** | 253.28 ps | 353.4 mV | 66.56 ps | **9.08685 pJ** | **9.60850 pJ** |

  - Non-ideal central-logic PDN + wing MOSCAP decap SPICE on `cephla` (`sram6t_hd_4096x128`, `wire_model="rc"`, `ngspice-45+` KLU + `BSIMCMG107.osdi`, extracted via `solve_band_pdn`, idle-referenced energies):

| Variant / Corner (`sram6t_hd_4096x128`, 2.0 ns unless noted) | PDN Loop | Wing Decap | Pass | `CLK → DOUT` (Δ vs Ideal) | Write Margin | Far `\|ΔBL\|` | Far `SAE` | Peak / Avg Droop | `E_rd` / `E_wr` |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| **TT ideal** (`0.70 V, 25 °C`, typ wires) | `0 Ω` | `0 pF` | Pass | `750.28 ps` (—) | `418.41 ps` | `304.1 mV` | `115.5 ps` | `0 / 0 mV` | `5.37 / 5.46 pJ` |
| **TT pre-fix H1** (no decap) | `635 Ω` | `0 pF` | **Fail** | `1700.87 ps` (`+950.6 ps`) | `796.92 ps` | `639.8 mV` | `226.3 ps` | **`360.8 / 243.6 mV`** | `2.68 / 3.93 pJ` |
| **TT pre-fix H1 + slow H2 decap** | `635 Ω` | `5.80 pF` (old) | Pass | `1528.65 ps` (`+778.4 ps`) | `684.73 ps` | `580.8 mV` | `188.2 ps` | **`297.0 / 188.3 mV`** | `4.27 / 4.00 pJ` |
| **TT post-fix H1 only (`_nodecap`)** | `66.9 Ω` | `0 pF` | Pass | `847.46 ps` (`+97.2 ps`) | `459.21 ps` | `350.5 mV` | `124.5 ps` | `166.6 / 54.7 mV` | `5.32 / 5.37 pJ` |
| **TT post-fix H1 + H2 (`decap=True`)** | **`48.8 Ω`** | **`5.80 pF`** | **Pass** | **`818.12 ps` (`+67.8 ps`)** | **`461.20 ps`** | `341.5 mV` | `124.6 ps` | **`93.9 / 44.0 mV`** | `5.38 / 5.39 pJ` |
| **TT `1.2 ns` (`833 MHz`) `_nodecap`** | `66.9 Ω` | `0 pF` | Pass | `833.39 ps` | `421.96 ps` | `395.4 mV` | `126.6 ps` | `178.9 / 76.1 mV` | `5.15 / 4.38 pJ` |
| **TT `1.2 ns` (`833 MHz`) `decap=True`** | **`48.8 Ω`** | **`5.80 pF`** | **Pass** | **`821.86 ps`** | **`438.34 ps`** | `372.9 mV` | `127.5 ps` | **`116.3 / 60.9 mV`** | `5.19 / 4.63 pJ` |
| **FF post-fix H1 + H2** (`0.77 V, −40 °C`, typ) | **`48.8 Ω`** | **`7.38 pF`** | **Pass** | **`636.77 ps` (`+59.1 ps`)** | **`388.94 ps`** | `412.6 mV` | `91.3 ps` | **`125.2 / 59.3 mV`** | `7.62 / 7.53 pJ` |
| **SS post-fix H1 + H2** (`0.63 V, 125 °C`, typ) | **`48.8 Ω`** | **`4.77 pF`** | **Pass** | **`1131.49 ps` (`+76.8 ps`)** | **`582.53 ps`** | `280.6 mV` | `175.0 ps` | **`81.7 / 35.6 mV`** | `3.81 / 3.84 pJ` |
| **SS max wires + H1 + H2** (`188 Ω/µm` M2) | `115.3 Ω` | `4.77 pF` | **Pass** | **`1378.20 ps` (`+179.8 ps`)** | **`667.30 ps`** | `341.3 mV` | `191.7 ps` | `130.4 / 78.6 mV` | `4.05 / 3.77 pJ` |
| **FF max wires + H1 + H2** (`188 Ω/µm` M2) | `115.3 Ω` | `7.38 pF` | **Fail (write)** | `896.59 ps` (`+155.0 ps`) | — | `494.5 mV` | `85.6 ps` | `185.9 / 120.5 mV` | `8.42 / 8.77 pJ` |

  Stiffening the inner-strap PDN + wing decap cuts TT peak transient droop `3.84×` vs. pre-fix (`360.8 → 93.9 mV`, and `−43.6%` vs. `166.6 mV` without decap) and keeps all three typical-wire corners well inside the analytical Liberty `CLK → DOUT` bounds (`+14.8%` to `+16.9%` headroom: FF `636.8 vs 743.8 ps`, TT `818.1 vs 939.1 ps`, SS `1131.5 vs 1322.2 ps`). Under the extreme `maximum`-wire corner (`2.36×` higher sheet resistance, `10.4 kΩ` 512-WL bitline + `115.3 Ω` central loop), SS passes cleanly (`667.3 ps` write margin), while FF (`−40 °C`) hits a far-slot write limit (`185.9 mV` central droop lowers `YSEL`/`WRENA` overdrive against an ideal `0.77 V` bitcell supply; closing that corner requires either wider M4/M5 or M6 top-level PDN strapping to pull max-wire loop R below ~`70 Ω`).

- **Flow collateral, OpenROAD & OpenSTA:** `write_views` emits `.gds`, `.cdl`,
  `.lef` (OpenROAD `read_lef` clean with 0 warnings / 273 MTERMS on `4096x128`,
  including right-edge M4 stack `DIN[0..127]` pins), `.v`,
  `_{tt,ff,ss}.lib` (OpenSTA `read_liberty` clean with 0 warnings across
  `64x8` and `4096x128`; −36.4% static leakage at `1024x64` TT: `2,369.4 nW` vs
  `3,725.9 nW`; `17.15 µW` at 64 KiB `4096x128` TT = `32.7 pW/bit`), and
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
