# Stacked delay chains: `chipforge_asap7.devices.delay_cell`

A sequential NOR ROM's controller times two things with inverter chains:
`DONE`, `done_delay` inverters after the sample opens (15 by default), and
`P2DONE`, `shift_delay` inverters after the shift pulse starts (6 to 10).
The shift timer starts at `S2`, which is `PHI2` held back during a carry
until the far end of the coarse ring has opened ([Sequential reads: the
coarse carry](rom_timing.md#sequential-reads-the-coarse-carry)). At two
columns an inverter they take 30 and 12 to 20 of the controller's columns. A
stacked delay chain does the same work in far fewer.

## The stage

A stage of height *h* is *h* series pFETs over *h* series nFETs on one gate
net: an inverter *h* times as resistive, with *h* times the input
capacitance. One stage driving another of height *h′* takes about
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
stage, which can only make the chain slower than its target. Every chain
aims 3% (`DELAY_MARGIN`) past its target, so despite the fit's error it is at
least as slow as the plain chain at every corner.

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
sequential controller uses. A key names the target, the site and the band,
for example `15i@d2.5L0.75@90,270,450,540,127,407`.
To solve them again, which needs the `cpcell` extra:

```bash
uv sync --extra cpcell
uv run python -m chipforge_asap7.devices.delay_cell              # every default target
uv run python -m chipforge_asap7.devices.delay_cell --units 26 --site s2   # one more
```

A target not in the table is solved on the spot when CPCell is installed;
otherwise the build stops and names the command.

## In the controller

`RomControlSpec(stacked_done=..., stacked_shift=...)` draws each timer as one
gate of kind `"dly"` (cell name tag `_sdd`, `_sds` or `_sdds`). A chain is
used only where it is narrower than its inverters. `RomDecoderSpec.stacked_delay`
(`--stacked-delay`) is on by default for sequential macros. The decoder builds
all four combinations and keeps the narrowest controller, because the width is
set by where M2 congestion falls between rows. A 4096x148 mux-4 controller
stacks both, in 84 columns against 101.

| Macro | Controller columns | Macro width (µm) |
| :--- | :--- | :--- |
| 64x32 | 139 → 121 | 20.628 → 19.494 |
| 1024x72 mux 4 | 101 → 87 | 37.320 → 36.672 |
| 1024x148 | 142 → 124 | 98.232 → 97.254 |

All three are 1-fin, strap-64 macros with the coarse carry's return gates,
and heights do not change. The stacked builds are DRC clean and match their netlists, as
are 256x32 and 1024x148 with two banks.

The controller's row packer splits its gate list into rows in order, and
every net that crosses rows takes M2 tracks. So `_seq_shift_gates` lists
gates that share nets next to each other: each phase's raw gate, buffers
and clock gates, then that phase's carry gates. Against the logic's own
order, this saves 22 columns at 64x32 and 11 at 1024x72 mux 4.

`estimate_timing` charges a stacked timer as its delay at its site, in
units of one controller inverter driving its twin. Against plain chains,
stacked timers move a sequential macro's estimated `min_period` by −35 to
+25 ps.
