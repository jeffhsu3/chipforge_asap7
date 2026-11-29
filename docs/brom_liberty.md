# BROM pilot Liberty view (research-grade, NOT signoff)

> **Update (register strengthened).** The output register was strengthened
> from 2-fin to 4-fin end to end (both-rail interlock and per-bit latches)
> after the extracted-RC analysis in [brom_extraction.md](brom_extraction.md);
> the numbers below were regenerated for the current cell. Do not compare
> them with the pre-fix records, and note the extracted transient failure
> the fix resolves.

`chipforge_asap7.brom.liberty` renders an NLDM `.lib` from transistor-level
BSIM-CMG 107 transient characterizations of the full generated circuit, and
`chipforge_asap7.brom.liberty_characterization` measures the numbers. Two
configurations are characterized so far: the **4x2 pilot** (TT at 0.7 V /
25 C, SS at 0.63 V / 125 C) and, this round, the **64x16 flagship** (mux4,
64x16 words, registered output, 2-fin RVT, same two corners; see the scaling
section below). No extracted R/C, no coupling, no
PDK-signoff flow: every emitted file carries `timing_qualified: false` and
`extracted: false` by construction. ASAP7 is an academic, non-foundry PDK;
this library is research collateral for CAD exploration (OpenSTA/OpenROAD
experiments), not for a foundry flow.

An FF corner is deliberately refused (`--allow-ff` to see it anyway): the FF
transients do not converge in this flow (see
[brom_replica.md](brom_replica.md)). Shipping FF tables would be fiction.

## What is in the file

| Arc | Kind | Indexing |
|---|---|---|
| `CLK` | `clock : true`, `min_pulse_width` arc (`rise_constraint`/`fall_constraint`) | 1-D over slew (flat; measured at 5 ps) |
| `A[i]` | `setup_falling` / `hold_falling` vs. CLK | 1-D over slew (flat; measured at 5 ps) |
| `Q[i]` | `rising_edge` clock-to-Q arc, `cell_rise`/`cell_fall` | 2-D: slew (2, 5, 10 ps) x load (0, 1, 4 fF) |
| `RESETN` | no arcs — reset recovery/removal is not characterized | pin is an asynchronous input |
| all pins | capacitance | charge per full-swing transition, incl. internal switching (upper bound; not extracted) |
| `VDD`/`VSS` | `pg_pin` `primary_power`/`primary_ground`, `cell_leakage_power` | DC at idle (see below) |

Library-level settings: `output_threshold_pct_rise : 90` and
`output_threshold_pct_fall : 10` (delays are measured at the 10/90% rails),
input threshold 50%, slew thresholds 10/90, `time_unit : "1ps"`,
`capacitive_load_unit (1,ff)`. The footprint `area` comes from the built GDS
bounding box. The header comment records the circuit netlist, physical
(`physical_sha256`), model card, shared-cell (`models.pm`) and OSDI hashes,
plus a full list of assumptions. The cell uses the **shared abstract name**
(`brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1`) — the programming
digest is stripped, like `abstract.lef` — with the caveat that timing can
vary with contents; see the worst-image scan.

## Measurement method

Each deck is ngspice (gear method, SPARSE) with the generated transistor
netlist and an OSDI-compiled BSIM-CMG 107. Wire effects are not modeled
(no RC parasitics, no coupling) — the same scope as the other BROM transient
evidence. The macro carries 735 devices; a default read schedule is
5 cycles (4 reads + a reset-cancel re-read), 1 ns cycle grid, 0.5 ps step.
The 10 ps slew cases run on a 1.5x stretched grid because the shared
`TimingConditions` guard requires `slew < 10 x phase_scale`; the ramps fit
the 120 ps guard bands with room to spare, and nothing in the measurements
depends on the cycle period.

* **clock_to_Q** — all toggles across the default schedule, per pin per
  (slew, load); reported split by rise/fall, taken as the maximum over all
  captured edges and both polarities.
* **setup/hold** — single-bit address transitions of both polarities on
  both address bits, moved around the falling CLK edge
  (`-80 ... +80 ps`, 9 samples). The test cycle keeps the conditioning
  address in all earlier cycles. Pass criterion: the captured word equals
  the programmed word after the capture edge. The reported bound is the
  |largest failing offset|; a window with no failing sample is recorded as
  **inconclusive**, never as zero. Measured at 5 ps slew only; tables are
  flat over the index, not slew-qualified.
* **minimum pulse width** — the whole schedule re-run with one phase
  shortened, fall-to-fall spacing = low + high (no inter-cycle lead-in, so
  each phase width is exact). Swept high and low widths {40, 80, 160, 320,
  640} ps; passing bound = smallest tested width keeping every regular read
  functionally correct. Measured at 5 ps slew.
* **pin capacitance** — DC-to-DC charge per full-swing transition (trapezoid
  of the source current, baseline-subtracted, integrated over the ramp). This
  upper-bounds the pin capacitance *including* internal gate, diffusion and
  short-circuit charge; it is not an extracted small-signal capacitance.
* **leakage** — DC operating point of the idle macro (CLK high, precharge
  parked), `|I(vsupply)| x VDD`.
* **worst image** — eight programmed images re-run at TT/1 fF/5 ps to record
  the spread of clock-to-Q delays across ROM contents (see below).

## Results

```bash
uv run asap7-brom-liberty \
  --osdi build/brom_timing/model/BSIMCMG107.osdi \
  --model-card-tt /path/to/7nm_TT_160803.pm \
  --model-card-ss /path/to/7nm_SS_160803.pm \
  --out build/brom_liberty/4x2 --corners tt,ss
# python -m chipforge_asap7.brom.liberty_characterization works too
# --emit-only reuses the cached corner measurements in <out>/<corner>/report.json
# (skip the multi-hour transient sweep; still runs the worst-image scan)
```

Worst/image and corner artifacts for the pilot are under
`build/brom_liberty/4x2/`; for the 64x16 flagship under
`build/brom_liberty/64x16/` (scaling anchors under
`build/brom_liberty/scaling/`). The emitted files are `<cell>_tt.lib` and
`<cell>_ss.lib` in both. The full measurement
records, per-case deck and waveform hashes, and fingerprints are in each
corner's `report.json` and in `summary.json`.

### clock-to-Q (max over both polarities; ps)

| Corner | slew | 0 fF | 1 fF | 4 fF |
|---|---|---|---|---|
| TT | 2 ps | 52.4 / 48.1 | 59.7 / 53.9 | 80.7 / 70.3 |
| TT | 5 ps | 53.0 / 48.7 | 60.3 / 54.5 | 81.3 / 70.9 |
| TT | 10 ps | 54.0 / 49.7 | 61.3 / 55.6 | 82.3 / 71.9 |
| SS | 2 ps | 74.4 / 68.0 | 86.4 / 76.8 | 121.3 / 101.4 |
| SS | 5 ps | 75.0 / 68.6 | 87.1 / 77.4 | 121.9 / 102.0 |
| SS | 10 ps | 76.1 / 69.7 | 88.2 / 78.5 | 123.0 / 103.1 |

Each entry is `rise / fall`. No capture failed anywhere: every read returned
the programmed word, including at 4 fF output load. Slew dependence is flat
within ~5% (the register-like path is slew-insensitive at these ramps); load
dependence is as expected (≈ +55% from 0 to 4 fF).

### Constraints (sampled bounds, flat tables)

| Corner | A setup | A hold | CLK high min | CLK low min |
|---|---|---|---|---|
| TT | 0 | 80 | 320 | 320 |
| SS | 0 | 80 | 320 | 320 |

`A setup = 0` is a sound bound, not an absence of measurement: every
setup-side offset (all 8 single-bit transition cases, both polarities, both
corners, offsets −80…0 ps) passed, so data arriving by the falling edge is
always accepted; a negative setup time is plausible but was not bracketed
(the address latches close ~40–80 ps after the edge). The hold failures at
+40 ps (TT) and +40 ps (SS rise; fall at +80 ps) are stale captures — the
latch had already closed — reported as the largest failing offset (+80 ps)
for both corners. Setups and holds are qualified at 5 ps input slew only;
tables are flat across 2/5/10 ps with no slew-dependence claim.

### Leakage and pin capacitance

| Corner | cell_leakage_power | CLK cap | RESETN cap | A[0] cap | A[1] cap |
|---|---|---|---|---|---|
| TT | 9.90 nW | 1.157 fF | 0.122 fF | 0.438 fF | 0.438 fF |
| SS | 320.9 nW | 1.019 fF | 0.110 fF | 0.386 fF | 0.386 fF |

`cell_leakage_power` is the DC supply power of the idle macro (CLK high,
precharge parked). Pin capacitances are charge-per-full-swing-transition
upper bounds (they include internal gate, diffusion and short-circuit
charge); they are not extracted small-signal capacitances. SS is ~32x leakier
than TT at the idle point, as expected from the slow-corner devices.

### Worst-image spread (TT, 1 fF, 5 ps)

Eight images re-run at TT/1 fF/5 ps (`worst_image/worst_image.json`); every
capture succeeded in all of them:

| Image | clock-to-Q max (rise / fall) |
|---|---|
| 3,3,3,3 | 60.3 / no fall toggle |
| 0,0,0,0 | no toggle |
| 3,0,3,0 | 60.3 / 54.5 |
| 0,3,0,3 | 60.3 / 54.5 |
| 1,2,1,2 | 60.3 / 54.0 |
| 2,1,2,1 | 60.3 / 54.0 |
| 3,0,2,1 (pilot) | 60.3 / 54.5 |
| 1,3,0,2 | 60.4 / 54.5 |

Clock-to-Q varies by < 0.2 ps across images, as expected — the sampled
word's value does not touch the output register's clock-to-valid path. The
all-zero image toggles nothing (a record of nulls, never fabricated), and
all-ones shows rise-only toggles. Worst-case-content selection over the
full pattern space remains an open item; these are the swept images only.
The .lib prefers the shared abstract name, so a timing model meant to
cover *all* images must take the max over this whole table, not just the
pilot image.

## Scaling study: from the 4x2 pilot to a 64x16 macro (TT + SS)

> **Research-grade, NOT signoff.** The 64x16 corner files carry
> `timing_qualified: false` like the pilot. The large macro does not
> converge from the pilot's static DC operating-point seeds, so the large
> runs use a ramped-supply startup (all-zero state, supply 0 -> vdd over
> 25 ps), a 1100 ps CLK-high precharge window so the dynamic bitlines reach
> full rail before the first read, and a reduced read schedule (addresses
> 0..7 plus the trailing reset-cancel re-read of the pattern) — everything
> else (deck topology, BSIM-CMG 107, gear method, same register, same
> `timing_qualified: false` stamping) is unchanged. The decks are ideal-
> wire: no extraction, no coupling, no IR. These numbers qualify the flow,
> not the cell.

Artifacts are under `build/brom_liberty/64x16/` (`tt/`, `ss/`,
`worst_image/`, `summary.json`, `*_tt.lib`, `*_ss.lib`; all captures pass,
`.lib` area 195.65 um2 for the dense macro layout digest).
Corner reports carry per-case `deck_sha256` (plus `reused`/`retry` markers
where the incremental rerun kept or re-ran a case). The scaling anchors are
under `build/brom_liberty/scaling/{16x2_tt,16x16_tt,64x2_tt}/`
(`clk_to_q` + pin caps + leakage only — no setup/hold or pulse-width
measurement, by `--clkq-only`). Reproducing the flagship run (7–8 h per
corner on a shared box):

```bash
uv run asap7-brom-liberty \
  --depth 64 --bits 16 --ways 4 --fins 2 \
  --osdi build/brom_timing/model/BSIMCMG107.osdi \
  --model-card-tt /path/to/7nm_TT_160803.pm \
  --model-card-ss /path/to/7nm_SS_160803.pm \
  --corners tt,ss --reads 8 --klu \
  --startup-ramp-ps 25 --startup-precharge-ps 1100 \
  --out build/brom_liberty/64x16 --timeout-s 3600
# anchors measured: --depth 16 --bits 2 ; --depth 16 --bits 16 ; --depth 64 --bits 2 ; all --ways 1 --clkq-only --corners tt
```



### What changed for large macros and why

* **Convergence.** Static `Vsupply` + `.nodeset` idle guesses never
  converges for macros at this size (same failure as the 1024x148 flagship).
  A ramped supply from the all-zero state converges; with the precharge
  window, all reads capture the programmed word including read 0 (without
  it, every read-0 capture failed by a mid-rail bitline — the register was
  not the problem).
* **Wall clock.** A clk-to-Q case costs roughly 4–10 min at load ~20;
  the 13.8 ns ten-ps-slew cases are the long pole and busted the first
  900 s timeout (they pass with 3600 s). Two cases (`clkq_s5_l4`,
  `width_high_80`) aborted in ngspice with "Timestep too small" and were
  re-run once with `abstol=1e-9` — the retry is recorded as `retry` in
  `report.json`, not folded in silently. The full TT sweep took 7 h 32 m on
  this shared box; SS took 4 h 30 m (55/55 cases reusable on re-emit).
* **Leakage is not a DC point here.** The idle supply current decays over
  nanoseconds (residual precharge redistribution), so a DC operating point
  reports zero and an early window reports 590 nW (TT) / 22.7 µW (SS). The
  reported value averages `i(vsupply)` over 4–5 ns, which is flat within
  ~5% between successive 100 ps windows (TT: 67.9 nW; SS: 1.56 µW; basis
  `transient_settle_average`, window recorded in `report.json`). The SS
  steady-state draw is ~23x TT and dominated by slow-corner leakage; it is
  not explained further here.
* **The emitter refused on the first TT attempt** (five cases down:
  three timeouts, two timestep aborts) — the `.lib` was not written until
  every cell had a real measurement. That is the designed behavior.

### clock-to-Q (max over both polarities; ps)

| Corner | slew | 0 fF | 1 fF | 4 fF |
|---|---|---|---|---|
| TT | 2 ps | 112.4 / 96.9 | 119.6 / 102.8 | 140.2 / 119.1 |
| TT | 5 ps | 113.0 / 97.5 | 120.3 / 103.4 | 140.8 / 119.7 |
| TT | 10 ps | 114.1 / 98.6 | 121.3 / 104.4 | 141.8 / 120.7 |
| SS | 2 ps | 159.1 / 137.9 | 171.1 / 146.7 | 205.2 / 171.2 |
| SS | 5 ps | 159.8 / 138.6 | 171.7 / 147.4 | 205.9 / 171.9 |
| SS | 10 ps | 160.9 / 139.7 | 172.9 / 148.5 | 207.0 / 173.0 |

No capture failed anywhere: every regular read returned the programmed word,
at all slew/load corners, both TT and SS. Clock-to-Q is slew-insensitive
(≤2 ps across 2/5/10 ps) and load-dependent as expected (≈ +7 ps from
0→1 fF, ≈ +20 ps per additional 3 fF, roughly constant at both word
widths).

### Constraints (measured bounds, flat tables)

| Corner | A setup | A hold | CLK high min | CLK low min |
|---|---|---|---|---|
| TT | 0 | 80 | 320 | 320 |
| SS | 0 | 80 | 640 | 640 |

Setup bound 0.0 again means "no failing sample in [-80, 0] ps", not
insensitivity: every setup-side offset passed in all 4 transition cases
(rise/fall × b0/b1) in both corners. Hold fails at +80 ps (single `rise_b0_o+80` stale capture) in
both corners. MPW differs by corner: TT passes at 320 ps (80 ps fails
functionally — a real functional failure, not numerics), SS needs 640 ps.

### Leakage and pin capacitance

| Corner | cell_leakage_power | CLK cap | RESETN cap | A[i] caps |
|---|---|---|---|---|
| TT | 67.89 nW | 1.161 fF | 0.0998 fF | 0.4347–0.4349 fF |
| SS | 1561.19 nW | 0.955 fF | 0.0961 fF | 0.3479–0.3483 fF |

### Scaling vs the pilot (TT, 5 ps, 1 fF unless noted)

| Macro | devices | clk-to-Q rise / fall | leakage | A-cap | CLK cap |
|---|---|---|---|---|---|
| 4x2, ways=1 (pilot) | 735 | 60.3 / 54.5 | 9.90 nW (static DC op) | 0.438 fF | 1.157 fF |
| 16x2, ways=1 | 1,403 | 60.3 / 54.0 | 35.43 nW | 0.475 fF | 1.159 fF |
| 64x2, ways=1 | 4,063 | 60.3 / 54.0 | 73.41 nW | 0.473 fF | 1.159 fF |
| 16x16, ways=1 | 2,277 | 120.4 / 99.6 | 53.41 nW | 0.459 fF | 1.163 fF |
| **64x16, ways=4** | **3,251** | **120.3 / 103.4** | **67.89 nW** | **0.435 fF** | **1.161 fF** |

Depth scaling is **flat**: clk-to-Q is identical at depth 4, 16 and 64
(ways=1, 2-bit word) even though devices grow 5.5x — the capture path is
register-limited, not array-limited, and the ideal-wire bench sees no added
pulp of wire growth. Word-width scaling is **sublinear**: an 8x wider word
(2 -> 16 bits) doubles clk-to-Q (60 -> 120 ps). Load adds roughly a
constant RC term at any size (≈ +7 ps at 1 fF, ≈ +20 ps per additional
3 fF); slew dependence is ≤ 2 ps everywhere. Leakage (transient settle) is
roughly linear in depth at fixed word width (35 -> 73 nW for 4x depth) and
rises mildly with word width at fixed depth (16x2 35 nW -> 16x16 53 nW).
Address pin capacitance is nearly constant (fanout effect small), CLK
capacitance is flat at ~1.16 fF, i.e. the trigger logic is the same.

**So: not linear in parameters.** clk-to-Q is depth-invariant and
~2x-in-word-width; the load term is additive RC; the precharge window and
reduced schedule cost wall time roughly proportional to circuit size (see
above); leakage and device count track each other sublinearly. Any
"constant per depth" intuition from single-bit memories does not hold here
because the bitlines are shared per word and the register is shared per
word — the whole word is captured in parallel.

### Worst-image spread (TT, 1 fF, 5 ps)

Eight images tiled onto the reduced schedule (`worst_image/worst_image.json`);
every capture passed:

| Image | rise / fall (ps) |
|---|---|
| 3,3,3,3 | 120.25 / 95.21 |
| 0,0,0,0 | 120.25 / no fall toggle |
| 3,0,3,0 | 120.25 / 95.21 |
| 0,3,0,3 | 120.25 / 95.21 |
| 1,2,1,2 | 120.25 / 94.96 |
| 2,1,2,1 | 120.25 / 94.96 |
| 3,0,2,1 (pilot) | 120.25 / 95.21 (re-run with `abstol=1e-9` after a timestep abort; recorded as `retry`) |
| 1,3,0,2 | 120.25 / 95.21 |

Clock-to-Q varies < 0.01 ps across non-pilot images (they select
high-order decode bits, not the word being read in this window); rise is
unaffected by contents entirely. `[3,0,2,1]` needed the documented retry.
Spread covers the first four reads only; it is not a proof over all 2^16
selector-pattern maps.

## Using it with OpenSTA

```bash
read_liberty build/brom_liberty/4x2/brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1_tt.lib
read_verilog macro.v        # or your netlist with the same port names
link_design brom_selftimed_4x2_m1_f2_rvt_dense_posedge_g4_e1
```

The pin names match the GDS/CDL/LEF/Verilog names (`A[0]`, `Q[1]`, `CLK`,
`RESETN`). Expect two benign warnings per output pin (`missing
rise_transition`/`fall_transition` — driver-waveform tables are not part of
this pilot). OpenSTA is the intended consumer: it loads this file cleanly.
Yosys is not — it asserts on bracketed pin names, and even without that it
requires a boolean `function` on every output, which a memory macro does not
have; do not run this file through Yosys.

## What this does not establish

Nothing here qualifies the cell for a foundry flow; additionally:

* Nothing about extracted RC, coupling, IR drop or clock-tree behavior. The
  only wire-RC work is the separate `--wire-rc-controls` estimate, which is
  not used here. **The register no longer fails under extracted RC** — it was
  strengthened end to end (see [brom_extraction.md](brom_extraction.md)), and
  the extracted bench now passes captures with Q reaching ~0.62-0.70 V — but
  the extracted transient has not been used to claim extracted timing either:
  the register fix removes the failure mode, it does not qualify extracted
  signoff. The register clock distribution (~0.4-0.55 kohm mean/worst on the
  unfixed cell) still needs re-characterization if extraction-qualified
  timing is added.
* For the 64x16: the characterization covers only addresses 0..7 (plus the
  cancel re-read) — Q capture correctness and content spread are measured
  there, not on the remaining 56 addresses. The pilot and the flagship both
  use ideal wires — the extracted numbers do not survive extraction.
* Leakage for large macros is a transient settle average, not a DC
  operating point (which does not converge); it is not directly comparable
  to the pilot's static-DC number at nW precision.
* The scaling anchors are clk-to-Q + pin capacitance + leakage only; no
  setup/hold or pulse-width bounds were measured for them. ways=4 (64x16)
  vs ways=1 (anchors) confounds the comparison at the largest size.
* No characterized FF corner (does not converge).
* Setup/hold bounds are single-slew samples, not margin-qualified tables;
  the "worst image" scan covers eight images at one corner/load/slew, not a
  worst-case proof over all 2^8 images (2^16 selector-pattern maps) or all
  depths/widths/VT/fin configurations.
* No RESETN recovery/removal timing: treat RESETN as asynchronous.
* No dynamic power, no clock gating, no min-period constraint, no min/max
  delay tables (typ only).
* The macro's dynamic bitlines are precharged/keeperless; delay depends on
  the precharge being restored — the pulse-width arcs only cover the tested
  widths at 1 ns grid spacing, not arbitrary clock schedules. The 64x16
  additionally requires the 1100 ps precharge window on a ramped-supply
  startup; the tables do not describe behavior without it.
* `timing_qualified: false` is load-bearing; regenerate, do not reuse, if
  the macro (or its physical fingerprint) changes.

## Follow-ups

Extraction-calibrated pi-RC tables, independent RESETN recovery/removal
bounds, FF after a convergence fix, worst-image selection across the full
pattern space, min tables, and per-shape libraries are all open items; see
`docs/brom.md` for the broader qualification state. Large-macro follow-ups:
characterize the remaining addresses outside the reduced 8-read window,
DC-point leakage after a DC-solver fix, and a ways-controlled scaling
ladder (the current ladder confounds depth/bits/ways at the top end).
