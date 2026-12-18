# Stacked delay chains: `chipforge_asap7.devices.delay_cell`

A sequential NOR ROM uses `DONE` to close the read and `P2DONE` to end the
shift pulse. The default `done_delay` is an odd inverter count sized for the
bank geometry. At mux 1 the timer starts at `SN`, the input of the `SAMPLE`
driver. With a column mux it starts when the far sample row returns
`SAMPLE_ACKB`. An explicit `--done-delay` selects a fixed count. The shift
timer starts at `S2`, after the far end of the coarse ring opens on a carry.
Each plain inverter takes two layout columns. [Coarse-carry timing](rom_timing.md#sequential-reads-the-coarse-carry)

![Fused DONE and P2DONE timer paths, their widths in layout columns, and the six transistors in one 3-high inverter stage.](images/sequential_rom_fused_delay_cells.png)

## The stage

A stage of height *h* is *h* series pFETs over *h* series nFETs on one gate
net. A low input connects the output to VDD and a high input connects it to
VSS. Every stage therefore inverts, regardless of height. An odd number of
stages gives `DONE` the polarity of the odd reference chain, and an even
number gives `P2DONE` the polarity of its even reference chain. All 62
checked-in timer chains matched their plain inverter references in a
transistor switch-level check with the input driven low, high, low and high.

Stacking raises the stage resistance and input capacitance by roughly a
factor of *h*. One stage driving another of height *h′* takes about
*h·(α·h′ + β)* plain inverter delays, with α = 0.69 and β = 0.30. That fit
comes from BSIM-CMG 107 chains of 4-fin RVT stages with no wire, and it does
not undershoot TT, SS or FF. Chains of 2-, 3- and 4-high stages measure 3.4,
7.2 and 12.5 inverters a stage.

A stage takes *h* + 1 columns. A stage whose output faces left shares its
supply column with the next stage when that one faces right. Any other pair
has a one-column diffusion break between them. A 4-3-2 chain is 16.5
inverters in 12 columns, where 15 inverters took 30.

## Where a chain sits

A chain's delay also depends on what drives it and what it drives.
`DelaySite(drive, load)` holds both. `load` is the chain's output load, in
inverter inputs. `drive` is the delay the chain's driver adds, in stage
units, for each inverter of input load past one: a stage *h* high loads its
driver *h* times as much as an inverter. `SITES` holds the controller's
three sites, keyed by the timer's input net, and `fo1`, one inverter driving
one, which is the stage fit's own setting:

| Site | Timer | Driver, then load | `drive` | `load` |
| :--- | :--- | :--- | ---: | ---: |
| `sn` | `DONE` at mux 1 | `SN`, a 1-finger NAND3 that also drives the 4-finger `SAMPLE` inverter; `REQ`'s 1-finger NOR3 | 2.5 | 0.75 |
| `ack` | `DONE` with a column mux | `SAMPLE_ACKB` from the sense lane over a long wire; `REQ` | 0 | 0.75 |
| `s2` | `P2DONE` | `S2`, a 1-finger NOR2 that drives only the chain; `SARM`'s 1-finger NOR3 | 0 | 1 |

`sn` is fitted to BSIM-CMG 107 runs of four plain chains and fifteen stacked
chains between those gates, on the edge that ends the timer, at TT, SS and
FF. With a delay of *c₀ + τ·units* at each corner (τ = 2.92, 4.06 and
2.17 ps), the fit is within 0.9% RMS and 1.8% at worst. The other two
drivers are not fitted. A driver taken as `drive` 0 undercounts a tall first
stage in the delay model. Each chain targets a 3% margin (`DELAY_MARGIN`).
The mux-1 fit uses a 1-finger `SN` and a 4-finger `SAMPLE`. Wider macros can
use larger drivers, and `SN` drives both the timer and the sample inverter.
The capture check therefore measures the open window at the far latch and
verifies the word on `Q` in the macro.

The driver term matters. Without it, 15 inverters became 4-3-2, which
measured 43% slower than the plain chain behind the 1-finger `SN`. With it
they become 3-3-1, in 10 columns instead of 12, which measures 5.4%, 3.4% and
4.4% slower than the plain chain at TT, SS and FF.

## Two solves

1. **`compose` (OR-tools CP-SAT)** picks the stage heights (1 to 4) and which
   stages face left. It minimizes width first, then delay, subject to:
   - a delay at least the target;
   - the target's polarity (an odd number of stages for `DONE`);
   - a first stage at least 2 high that faces right, so the controller's
     input contact clears its output;
   - a last stage at most 2 high, so `Y` drives the controller's load as a
     plain gate would.
2. **`route` (CPCell's `BandRouter`)** wires every internal net on candidate
   LIG, V0 and M1 shapes against the ASAP7 spacings, the rails, and the
   controller's own input and output contacts. Each stage's drains rise on one
   M1 column, jog along the seam, and land a V0 on the LIG strap over the next
   stage's gates. A LIG strap may cross an output column at the seam and run
   over the dummy gates of a break. No internal net reaches the controller's
   M2 tracks or M3 columns, which limit how narrow a sequential controller
   can be.

A placement that does not route is cut from `compose` and the next best is
solved.

## The checked-in table

The solved chains are in `src/chipforge_asap7/devices/delay_cells.json`, so
building a ROM needs neither OR-tools nor CPCell. The table holds even
targets 2 to 24 (non-inverting, for `P2DONE` at `s2`) and odd targets 3 to
51 (inverting, for `DONE` at `sn` and at `ack`), for the 270/270 band the
sequential controller uses. It also holds the odd `DONE` targets 3 to 51 at
`sn` and `ack` for the 243/243 band the address-decoded controller shares
with the address latches (`ADDRESSED_FRAME`). A key names the target, the
site and the band, for example `15i@d2.5L0.75@90,270,450,540,127,407` and
`15i@d2.5L0.75@63,243,396,486,100,344`. The address-decoded chains were
solved with OR-tools 9.15.6755, the locked version. They have the same
stages and widths as the sequential band's.
To solve them again, which needs the `cpcell` extra:

```bash
uv sync --extra cpcell
uv run python -m chipforge_asap7.devices.delay_cell              # every default target
uv run python -m chipforge_asap7.devices.delay_cell --units 26 --site s2   # one more
uv run python -m chipforge_asap7.devices.delay_cell --units 17 --inverting --site sn --frame addressed
```

A geometry-sized read timer outside the table uses the corresponding plain
inverters, including when a manifest supplies its resolved count. CPCell
can solve a missing entry for a custom count that differs from the geometry
default. A single-inverter read timer uses one plain inverter.

## In the controller

`RomControlSpec(stacked_done=..., stacked_shift=...)` draws each timer as one
gate of kind `"dly"` (cell name tag `_sdd`, `_sds` or `_sdds`). A chain is
used only where it is narrower than its inverters. `RomDecoderSpec.stacked_delay`
(`--stacked-delay`) is on by default for sequential and flow-through macros.
An address-decoded controller stacks only its `DONE` timer, in its own rows'
frame; its choice is part of the latch and controller fold
([folding](rom.md#folding-the-address-latches-and-controller)). For a
sequential macro, the decoder tries
the available combinations and keeps the narrowest controller at the selected
row count. Its width depends on where M2 tracks cross between rows. A
4096x148 mux-4 controller with a fixed read target of 15 stacked both, in
84 columns against 101.

| Macro | Controller columns | Macro width (µm) |
| :--- | :--- | :--- |
| 64x32 | 139 → 121 | 20.628 → 19.494 |
| 1024x72 mux 4 | 101 → 87 | 37.320 → 36.672 |
| 1024x148 | 142 → 124 | 98.232 → 97.254 |

These measurements used a fixed read target of 15, 1-fin cells, straps every
64 rows and the coarse carry's return gates. Each pair has the same height.
The stacked builds are DRC clean and match their netlists, as
are 256x32 and 1024x148 with two banks.

The controller's row packer splits its gate list into rows in order, and
every net that crosses rows takes M2 tracks. So `_seq_shift_gates` lists
gates that share nets next to each other: each phase's raw gate, buffers
and clock gates, then that phase's carry gates. Against the logic's own
order, this saves 22 columns at 64x32 and 11 at 1024x72 mux 4.

With a column mux, the select buffers (`YSELB<i>` and `YSEL<i>`) end the
gate list, so they fill the last row. The placer also tries them
immediately before `P1_RAW` and immediately before the `DONE` timer. It
keeps the narrowest order that fits the M2 tracks, and a tie keeps the
earlier order. The two-row mux-2 controllers take the first, and the cell
name gains `_ysel_first`. Most three-row controllers take the second once
the geometry-sized timer is short, and the name gains `_ysel_early`. At
1024x72 mux 4 (target 3) the controller narrows from 106 to 89 columns and
the macro from 37.638 to 36.672 µm. At 4096x148 mux 8 with two banks
(target 5) the controller narrows from 105 to 93 columns and the macro from
62.424 to 61.776 µm.
The timer comparisons below used two controller rows, M2 coarse clocks
and the original return-path model. The 64 × 32 sequential ROM had 2-fin
cells and array straps every 16 rows. Area is the full GDS bounding box.
The `REQ` pulse was measured on the second read at the typical corner
and a 750 ps clock.
[Carry timing with the updated clock model and M4 straps](rom_timing.md#sequential-reads-the-coarse-carry)

| Select buffers | Read target | Controller columns | Area (µm²) | `REQ` high (ps) |
| --- | ---: | ---: | ---: | ---: |
| At the end of the controller | 15 | 164 | 241.11 | 325.2 |
| Before `P1_RAW` | 15 | 121 | 214.18 | 323.1 |
| Before `P1_RAW` | 3 | 115 | 210.33 | 269.0 |

Holding the new select-buffer order and target of 3 fixed, the 64 × 32
macro occupies 210.33 µm² with either a fused or plain shift timer. The
shorter shift cell fits inside the same controller width. For the 1024 × 192
mux-1 ROM, both layouts used targets of 27 for `DONE` and 10 for `P2DONE`.
Fusing both timers reduced the controller from 166 to 125 columns and GDS
area from 2232.54 to 2181.15 µm² (2.3%). At FF and a 3 ns clock, both
versions returned all ten expected values on `Q[0]` through the first
coarse carry. On the second read, the far latch opened for 83.6 ps with
plain timers and 67.7 ps with fused timers.

The `Q[0]` carry test on the two-row, geometry-sized 64 × 32 macro passed all
18 reads at 750 ps at FF, TT and SS. With the original return-path model at
TT and 50% duty, the shortest tested period that
passed both a dense three-read pattern and the carry walk was 414.1 ps
(406.25 ps failed). With the former defaults it was 484.4 ps (476.6 ps failed).

With all 64 words and all 32 outputs in the circuit, mean supply energy fell
from 243.30 to 238.68 fJ per read (1.9%). The BSIM-CMG test averaged four
word transitions at TT, a 1.5 ns clock, 5 ps input slew and 1 fF per output.
It checked every output bit. With `CE` low in the final held state, settled
supply power was 0.375 µW before the change and 0.373 µW after it. Both
decks used 10 GΩ numerical shunts. Their current contributes to these
settled readings, so intrinsic device leakage requires a separate measurement.

To isolate fusion, a second pair used the new select-buffer order and read
target of 3 in both layouts. The only circuit change was the six-inverter
`P2DONE` timer. The plain timer measured 242.86 fJ/read and the 3–2 stack
measured 242.04 fJ/read, a saving of 0.82 fJ (0.34%). Both decks in this
pair used 1 GΩ numerical shunts to converge on an operating point and ran
the same four transitions and load as the first pair.

`estimate_timing` charges a stacked timer as its delay at its site, in
units of one controller inverter driving its twin. Against plain chains,
stacked timers move a sequential macro's estimated `min_period` by −35 to
+25 ps.

## Selecting controller rows

For sequential mux-1 and mux-2 ROMs with global precharge, the generator
tries both two and three rows. At each row count it keeps the narrowest
controller that routes internally. It then compares the full routed macro
envelopes, including the controller row ends, routing channel, coarse ring
and pin space. A third row must reduce macro area and meet the two-row
layout's estimated clock period through a coarse carry at the typical
corner and 50% duty. For a paced macro, whose clock limit is only its
pulse widths, the comparison uses `min_period`, the read interval. Equal
areas keep the two-row layout. Mux-4, mux-8
and selective-precharge controllers use three rows.

These pairs use identical ROM contents, 2-fin bitcells and array straps
every 16 rows. Area is the bounding box of the generated GDS. Both
three-row layouts passed gdscheck DRC and KLayout LVS against their
programmed transistor netlists.
[SPICE carry checks](rom_timing.md#sequential-reads-the-coarse-carry)

| Macro | Controller columns, 2 → 3 rows | GDS area, 2 → 3 rows (µm²) | Area saved | Estimated TT period, 2 → 3 rows (ps) |
| --- | ---: | ---: | ---: | ---: |
| 64 × 32, mux 2 | 115 → 88 | 210.33 → 203.11 | 3.43% | 799 → 759 |
| 1024 × 192, mux 1 | 125 → 77 | 2181.15 → 2171.04 | 0.46% | 3763 → 3661 |

On a 256 × 8 mux-1 ROM the extra row height outweighs the narrower
controller, so the generator selects two rows. When the selected fold
changes, regenerate the timing report for the new layout.
