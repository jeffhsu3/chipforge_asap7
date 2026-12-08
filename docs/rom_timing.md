# NOR ROM read timing

`asap7-rom --characterize REPORT` simulates a macro's read in ngspice with
BSIM-CMG and writes what it measured. `--timing REPORT` then builds the macro's
Liberty from those numbers:

```sh
asap7-rom --array.words 1024 --array.bits 148 --flow-through \
    --characterize out/timing.json --jobs 6 --resolution 20

asap7-rom --array.words 1024 --array.bits 148 --flow-through \
    --words words.json --package out/macro --timing out/timing.json
```

`--flow-through` turns on the read path it stands on (`--control`, and with
it `--enable`, `--latch`, `--sample` and `--sense`), and `--characterize`,
`--package` and `--views` turn on `--edge_pins`. Spelling them out still
works.

The macro reads one of two ways, and core's bank script builds the first:

- **`--flow-through`** (`edge_flow_through` in core's
  `docs/rom_macro_contract.md`): `CLK` rising latches `A` and starts a
  self-timed read. When the replica says the read is done, the sample latches
  open for `done_delay` inverters, then close, and the bitlines precharge.
  `Q` holds until the next read changes it. There is no register and no keeper.
- **`--register`** (`two_phase`): `CLK` high precharges, `CLK` falling latches
  `A`, the read runs while `CLK` is low, and a register shows the word from the
  next rise. `--keeper` holds its bitlines while `CLK` stays low.

Both have a latency of one cycle. Most of this page measures the two-phase
read, which came first; [the flow-through read](#the-flow-through-read) has
its own numbers.

Version 2 reports include the corrected output ladder and mux-way droop measurement.
Regenerate earlier timing reports before using them for Liberty.
A report belongs to one shape and one circuit: `--timing` refuses a report whose
macro name differs, or whose `circuit_sha256` no longer matches the macro's
transistors. A shape's name stays the same when its circuit changes, so the name
alone wouldn't catch a stale report. Working files go in `out/timing.work`.

**This is simulation, not sign-off.** Wire resistance and capacitance are
estimates from drawn length, local wiring has none, the supplies are ideal, and
nothing is extracted. `timing_qualified` stays `false`.

## What it simulates

A 1024x148 macro has a quarter of a million transistors, nearly all idle in one
read. `read_path` keeps what a read of one bit uses and replaces the rest with
what the kept nets feel of them: gate load, and off devices that leak as the
originals do. That leaves about 1,900 devices at 1024x148. At 16x6, the only
size compared so far, the reduced netlist agrees with the flat one within about
4%, on the slow side.

It measures bit 0, the far end of its wordline and of the `PRECHN` and `SAMPLE`
columns, reading the two words furthest from the lane, with every other word of
that bit programmed. The registered droop run probes the physical bitline pair selected
by the high address bits. It uses the first crossing of 2/3 VDD when observed
and otherwise extrapolates each line separately. Each read takes `Q[0]` the other way: words 0, W-1, 0.

## What it measures

| Field | Meaning |
|---|---|
| `clk_q_rise`, `clk_q_fall` | `CLK` rising to `Q` at 50%, per load in `loads_ff` |
| `q_rise_slew`, `q_fall_slew` | `Q`'s 20% to 80% time, per load |
| `setup`, `hold` | How close to `CLK` falling (rising, flow-through) the address can change; setup can be negative |
| `min_low`, `min_high` | The shortest `CLK` pulses that still read correctly |
| `min_period` | Flow-through only: the shortest period at 50% duty that still reads correctly |
| `droop` | The worst bitline's fall in mV/ns while `CLK` is low, on a line nothing discharges |
| `max_low` | How long `CLK` can stay low before that line reaches 2/3 of VDD, in ps |
| `aborted` | Searched simulations that did not finish; they count as failures |

A read is correct if `Q` holds its word when the next `CLK` rise arrives, so a
word that gets through the register early counts as wrong.

Each limit is searched with the others relaxed. A failure above a pass moves the
search above that failure, so a limit that isn't monotonic comes out safe. A
separate run put all of them together, both pulses at their minimums, setup at
5 ps and hold at the limit plus 5 ps, and also at the Liberty's numbers. All three
reads were correct at every corner at 16x6 and at 1024x148. That was one bit at
1 fF, reading words 0, W-1, 0.

| Corner | VDD | Temperature |
|---|---|---|
| `typical` | 0.70 V | 25 °C |
| `fast` | 0.77 V | −40 °C |
| `slow` | 0.63 V | 125 °C |

Solver settings matter here: `rshunt=1e10` is what lets the fast corner find an
operating point, and a time step above 1 ps aborts at the fast and typical
corners. Where larger steps finished at 64x16, they moved results under 1 ps.
With keepers, 1024x148 still found no operating point at the fast corner
without help. When ngspice says so, `simulate` runs the deck again with a first
guess for each `Q` pin, VDD and then 0. `Q` may start at either rail, and the
first read overwrites it, so the guess doesn't change what is measured.
Muxed flow-through runs try the low initial output first and evaluate devices
at every Newton iteration during the far row’s sample transition. These
runs select KLU when the ngspice build advertises it. `rshunt=1e9` also
worked, but it leaks about 0.8 nA from every node.

## Measured results

Bare measurements at a 5 ps input slew, before the Liberty's margin, all in ps.
`clk_q` is at 1 fF. Both shapes finished with no aborted simulation.

| | 16x6 tt | 16x6 ff | 16x6 ss | 1024x148 tt | 1024x148 ff | 1024x148 ss |
|---|---:|---:|---:|---:|---:|---:|
| `clk_q_rise` | 80.8 | 60.0 | 116.0 | 119.5 | 95.8 | 158.9 |
| `clk_q_fall` | 58.6 | 44.0 | 83.6 | 99.2 | 80.5 | 128.4 |
| `setup` | −20.4 | −12.2 | −28.6 | −22.4 | −16.0 | −56.0 |
| `hold` | 28.6 | 20.4 | 36.7 | 49.7 | 31.0 | 95.4 |
| `min_low` | 150 | 110 | 207 | 745 | 608 | 995 |
| `min_high` | 61 | 45 | 78 | 303 | 231 | 411 |
| `max_low` (ns) | 230 | 262 | 45 | 264 | 334 | 17 |

`min_low` is what limits the clock. With a 50% duty cycle the period is twice
`min_low`, not the Liberty's `min_period`, which is the sum of the two pulses.
After the margin, 1024x148 at 50% duty needs 1863 ps at typical and 2488 ps at
slow.

The logical-effort estimate is not a safe stand-in for these. At typical, with
its own 1.5 margin:

| | 16x6 estimate | 16x6 measured | 1024x148 estimate | 1024x148 measured |
|---|---:|---:|---:|---:|
| `clk_q` | 152 | 80.8 | 305 | 119.5 |
| `setup` | 10 | −20.4 | 18 | −22.4 |
| `hold` | 59 | 28.6 | 263 | 49.7 |
| `min_low` | **117** | 150 | 811 | 745 |
| `min_high` | 75 | 61 | 399 | 303 |

It is pessimistic everywhere except `min_low`, where it is below the measured
number at 16x6 and only 9% above it at 1024x148, less than the 1.25 margin the
measured Liberty applies.

## Liberty

A measured corner's arcs are the measurement times 1.25, because of what the
simulation leaves out. Setup and hold have a 10 ps floor. `Q`'s arcs are tables
over load. Pin capacitances are still estimates. A corner the report doesn't
have keeps the estimate, and each file's header says which it is. The manifest
records the report's hash and each corner's source and `max_low_ps`.

## The calibrated estimate

Without a `--timing` report, a Liberty's read delays come from the estimate
scaled to SPICE rather than from its 1.5 margin. That covers `clk_q`, `Q`'s
slew, `min_period` and the pulse widths. Setup, hold and the chip-enable
constraints keep the 1.5 margin.

The scales are fitted to anchors: macros the compiler built and `rom_timing`
characterized, kept in `tests/data/rom_timing_anchors.json`. Each scale is the
smallest that puts every anchor's estimate at least 1.05 times the Liberty its
measurement would ship, which is the measurement times 1.25.
`scripts/fit_rom_timing_calibration.py collect` gathers anchors from
`--characterize` reports, and `fit --write` refits and writes
`ROM_TIMING_CALIBRATION` into `rom_views.py`.

The scales are per family: the read, and whether the macro has a column mux.
One scale for every shape doesn't fit. The estimate is optimistic for a shallow
mux-1 macro, which is mostly periphery. It is pessimistic for a deep muxed
one, which is mostly bitline and the sample handshake. A single safe scale
made every deep macro slower than the old margin did.

The scales at typical / slow:

| Family | Anchors | `clk_q` | Period |
|---|---|---:|---:|
| Flow-through, mux > 1 | 4096x72 m4 (also with selective precharge), 4096x148 m4 lvt+skew, 4096x148 m8 b2, 8192x72 m8 b2, 16384x72 m8 b2 | 1.60 / 2.07 | 1.27 / 1.65 |
| Flow-through, mux 1 | 256x148, 1024x592 b2 (`--done-delay 25`) | 1.78 / 2.52 | 1.76 / 2.41 |
| Two-phase, mux > 1 | 1024x148 m2 | 1.55 / 1.89 | 1.44 / 2.00 |
| Margin alone, before | | 1.50 / 2.16 | 1.50 / 2.16 |

- **Deep muxed macros** now ship a period 15% shorter at typical and 24% shorter
  at slow. Across their anchors the Liberty is 1.05–1.32 times the measurement
  times 1.25.
- **Mux-1 flow-through macros** ship 11–19% slower than before. The old margin
  had them above the bare measurement but under the measurement times 1.25.
  256x148 sets the scales. At 1024x592 the Liberty is 1.12–1.29 times the
  measurement times 1.25.
- **Selective precharge** has its own scale, 0.41.
- **A corner no anchor measured** takes typical's scale times 0.80 (fast) or
  1.44 (slow).
- **Macros outside the anchors.** A macro outside its family's anchored words
  and bits gets scales 10% larger, and its Liberty header and manifest say it
  is extrapolated. A family with no anchors keeps the 1.5 margin; two-phase
  mux 1 is the one family without anchors.

## Limits to design around

**Without `--keeper`, don't stop `CLK` low for long.** While `CLK` is low, a
bitline reading 0 floats and every programmed bit on it leaks, so it droops
until the leaf reads 1. `max_low` is a straight-line extrapolation, which is on
the safe side because the rate falls with voltage. It is shortest at the slow
corner, which is the hot one. A direct 20 ns run at 1024x148 there left the
bitline at 0.39 V of 0.63 V and `D` at 7% of VDD.

`--keeper` adds two pFETs in series from VDD to each bitline, one gated by the
leaf's output `D` and one by `SAMPLEB`. They are off while the line evaluates,
so they don't fight a discharge, and they hold a line that read 0 from `SAMPLE`
rising until `CLK` rises. A line that holds reports a `droop` under
0.01 mV/ns and no `max_low`. A keeper sized only to be weak doesn't work here:
in the 4-fin band, two in series held the line at 0.49 V against the 2-fin
cell, and the read never finished.

At 1024x148, with the timing measured without keepers, a read with keepers was
correct at all three corners. It was also correct with a card made from the
slow NMOS and fast PMOS models, at both temperatures, where a keeper fights
hardest. The PDK has no such corner. `clk_q` rose
about 10% later, from the extra load on `SAMPLEB`: 175.4 ps against 158.9 ps at
slow, 105.9 against 95.8 at fast. Characterizing macros with keepers gives their
own numbers:

| | 16x6 tt | 16x6 ff | 16x6 ss | 1024x148 tt | 1024x148 ff | 1024x148 ss |
|---|---:|---:|---:|---:|---:|---:|
| `clk_q_rise` | 94.8 | 70.3 | 136.6 | 131.0 | 102.2 | 175.4 |
| `clk_q_fall` | 71.3 | 54.0 | 101.3 | 109.6 | 82.5 | 142.4 |
| `setup` | −8.0 | −8.0 | −24.0 | −29.0 | −19.0 | −58.8 |
| `hold` | 32.0 | 24.0 | 40.0 | 49.1 | 36.8 | 84.8 |
| `min_low` | 163 | 131 | 226 | 766 | 614 | 1018 |
| `min_high` | 68 | 52 | 84 | 307 | 226 | 409 |

These are bare measurements at 1 fF, in ps. The bitline holds at every corner:
`droop` is 0 and there is no `max_low`. Against the keeperless macro, `clk_q`
is 17–23% later at 16x6 and 3–11% later at 1024x148, from the extra load on
`SAMPLEB`. `min_low` and `min_high` grow 8–20% at 16x6, but at 1024x148,
where they limit the clock, they change by under 3%. No simulation aborted.
At 1024x148 typical, one simulation stalled past the default one-hour timeout
(the 409 ps hold check). Rerun with a longer timeout, it finished in 22
minutes. The report records that rerun.

**The first read's `Q` is unknown.** Reset doesn't initialize the register or
the sample latches. `Q` is X in the Verilog model, and either rail in SPICE,
until the first read with `RESETN` high: for the two-phase read, the first
`CLK` rise that follows a `CLK` low; for the flow-through read, the first `CLK`
rise.

## The flow-through read

`CLK` rising sets a request latch, `REQ`, which turns the precharge off
(`PRECHN` rises) and then the wordlines on (`EVAL`). The address latches close
as `PRECHN` rises, just after the rise, so `A` is held to the rise. The
replica bitline's fall raises `SAMPLE`, which opens one latch per bit. A chain
of `done_delay` inverters raises `DONE`, which resets `REQ`. In a muxed
flow-through macro the chain starts from the inverted sample clock at the
farthest populated row. Its return wire holds the read open until that row
receives the pulse. Once the controller clears the request,
`SAMPLE` falls, the latches close on the word, and the bitlines precharge.
`CLK` must fall between reads to arm the next one, but only for a few gates.

**`done_delay` is 15.** It sets how long the latches stay open, and at 3,
about 20 ps, the latches did not flip `Q` at 256x148. At 9 they did at
typical, and 15, about 60 ps, read at every corner up to 1024x148.
`RomControlSpec.done_delay` and `RomDecoderSpec.done_delay` default to 15.
A wide mux-1 bank needs more at the fast corner, where the chain is quickest
and the wire to the far latch is not: see "Wide mux-1 banks" below.

The 4:1 muxed 4096 × 148 macro with one-fin bitcells and a 64-row strap
interval passed the reduced BSIM-CMG read at the following estimated Liberty
periods. With a 1 fF output load, 5 ps clock slew and 50% duty cycle, each
read drove the far bit through 1, 0, 1 for addresses 0, 4095, 0.

| Corner | Tested period (ps) | Peak far-row SAMPLE (V) |
|---|---:|---:|
| Fast | 1729.61 | 0.609 |
| Typical | 2306.14 | 0.594 |
| Slow | 3320.85 | 0.563 |

The same typical-corner sequence also passed at 1592 ps, the period at which
the far latch previously missed the read. These runs used estimated wire RC.
The new GDS passed full DRC at 94.992 × 39.771 µm, up from 94.992 × 39.627 µm
before the feedback route.

The shortest period at 50% duty against the two-phase read's, in ps, bare, at
148 bits. A two-phase period is twice `min_low`:

| Words | two-phase tt | flow-through tt | flow-through ff | flow-through ss | flow-through `clk_q` tt |
|---:|---:|---:|---:|---:|---:|
| 256 | 745.6 | 569.6 | 417.3 | 804.9 | 446.6 |
| 512 | 956.8 | 710.4 | 535.0 | 990.1 | 550.5 |
| 1024 | 1496.0 | 1078.4 | 800.0 | 1449.9 | 832.4 |

The flow-through read is 24–28% shorter at typical. These searched only
`min_period`, with the address set up and held well clear of the rise, so
setup and hold for this read are still the estimate's.

**`clk_q` is most of the period.** `Q` changes only once the read is done, so
whatever takes `Q` gets the period less `clk_q`: 246 ps at 1024x148 typical,
at the shortest period, against nearly the whole cycle behind the two-phase
read's register. A path from `Q` longer than that sets the period instead.

**The estimate is safe for this read.** At typical, with its 1.5 margin, the
Liberty's estimate is at or above the measurement at each size: `clk_q` 448
against 446.6 at 256x148 and 942 against 832.4 at 1024x148, `min_period` 650
against 569.6 and 1319 against 1078.4. Without the margin it is 25–35% short.
Against the measurement times 1.25, which a measured Liberty ships, the margin
fell short, so the calibration now gives mux-1 macros larger scales (see "The
calibrated estimate").

The flow-through read has no register, so it has no keeper either: the
bitlines are precharged except while a read runs.

## Wide mux-1 banks

A mux-1 bank much wider than 148 bits, such as a slice near core's 280-bit
limit or a paced macro holding several words per row, meets two limits that
the estimate can't see. The fast corner sets both. Each run below read words
0, 1023 and 0 on `Q[0]` in the reduced netlist, at 1024 words and 3 ns per
read.

**Precharge.** At mux 1 the controller's `PRECHN` drives every bitline's
precharge pFET with no buffer. When its far end rises too late, the near
replica ends the read while the far bitlines are still precharging, and no
`done_delay` saves it. `estimate_timing` refuses a mux-1 macro whose `PRECHN`
RC, from `wire_estimates`, is over 235 ps
(`rom_timing.MUX1_PRECHN_RC_LIMIT_PS`), and the search then picks two banks
or a mux.

| Shape | `PRECHN` RC (ps) | Result |
|---|---:|---|
| 592 bits, 2 banks, 1 fin | 159 | reads at every corner |
| 280 bits, 2 fins, 64-row straps | 187 | reads at every corner |
| 280 bits, 2 fins, 16-row straps | 229 | reads at fast |
| 400 bits, 1 fin | 251 | reads at typical and slow; fails at fast, far latch fully open |
| 480 bits, 1 fin | 339 | fails at typical |
| 592 bits, 1 fin | 480 | never reads |

**`done_delay`.** Without the far-row handshake the chain must outlast
`SAMPLE` reaching the farthest latch. Fast's chain is shortest and the wire
isn't faster, so a short chain there leaves the far latch partly or wholly
shut:

| Shape | Bank (µm) | `done_delay` at fast |
|---|---:|---|
| 148 bits, 2 fins | 12.4 | 15 reads |
| 198 bits, 1 fin | 11.3 | 15 reads |
| 198 bits, 2 fins | 16.5 | 15 reads |
| 222 bits, 2 fins, 16-row straps | 19.3 | 15 fails, far latch shut |
| 280 bits, 2 fins | 23.3 | 15 fails, far latch shut; 27, 31, 41 read |
| 592 bits, 2 banks, 1 fin | 16.7 | 21 and 23 fail; 25 and 27 read |

`auto_done_delay` (`--auto-done-delay`) is fitted to fast for mux 1: 27 at
1024x592 b2 and 35 at 1024x280 with 2 fins. Otherwise a macro keeps the
`done_delay` it is given, 15 by default, **so a mux-1 bank of more than about
200 bits at 2 fins does not read at fast with the default.** Pass
`--auto-done-delay`, or a `--done-delay`, for one.

## A clock target

`--target-period-ps T` has the compiler choose the shape for a clock:

```sh
asap7-rom --array.words 4096 --array.bits 148 --flow-through \
    --array.bitcell.fins 1 --array.strap-every 64 \
    --target-period-ps 2000 --plan-only

asap7-rom --array.words 4096 --array.bits 148 --flow-through \
    --array.bitcell.fins 1 --array.strap-every 64 \
    --target-period-ps 2000 --words words.json --package out/macro
```

**Meeting `T`** means the Liberty the macro ships with needs no more than `T`
at 50% duty, at `--target-corner` (slow by default, where core signs off):
`max(min_period, 2*min_pulse_width_low, 2*min_pulse_width_high) <= T`. For a
two-phase read that is twice the longer pulse. The numbers are the shipped
ones: the estimate at search time, and the measurement if `--timing` gives one.

**What the compiler may change** is what leaves the macro's interface alone:
column mux, banks, bitcell fins (only the spec's own by default), the
periphery's threshold flavour and the sense skew, upward from the spec's own,
and, only if nothing meets `T` with it, selective precharge. The read
contract, pins, chip enable, M5 mesh, strap interval and interleave stay as
given. Among the shapes that meet `T` it takes the smallest area, then the
fewest fins, the lowest mux and the fewest banks, and the cheapest periphery
(rvt, rvt+skew, lvt, lvt+skew, slvt, slvt+skew) that meets it. Shapes with
more than 2048 wordlines are not tried; they are slow to plan and never
faster.

`--plan-only` prints the plan as JSON (the shape chosen, its numbers, every
candidate and why the rest were rejected) and builds nothing. Otherwise the
plan goes to `--search-report`, or `target.json` beside the package, and the
manifest gets a `target` block: the period, corner, `required_period_ps`,
`clk_q_ps`, slack, whether it was met and where the numbers came from. A
macro that misses `T` (with `--timing`, say) is still written, but the run
fails.

When nothing meets `T` the compiler exits 1 with the fastest period any shape
reaches and the deepest macro that would meet `T` ("banks of 2048 words would
meet it"), so the caller can bank. `--search`, `--pack` and the sizing flags
are refused with a target: it chooses the shape itself.

In Python, `rom_search.plan_rom_target(spec, T, corner=..., max_clk_q_ps=...)`
returns the plan (`max_clk_q_ps` reserves time after `Q` for logic), and
`max_words_for_target` the deepest macro that meets it. For core,
`chipforge_backend.nor_rom.plan_nor_rom(words, bits, target_period_ps=T)`
gives the chosen geometry in the bank script's flag names, and
`nor_rom_max_words(bits, target_period_ps=T)` the bank depth. Core opts in
with `LlamaChipSpec.rom_meet_clock` (or `NorRomOptions.target_period_ps`, or
`--target-period-ps` on `scripts/asap7_nor_rom_bank.py`): it banks a lane
into the deepest banks that meet the clock, builds each with the planner's
shape, and checks the built macro's `required_period_ps` against the target.

**The estimate is what the search sees.** It is the calibrated estimate (see
"The calibrated estimate"). Across the deep muxed anchors it is 5–32% over the
measurement times 1.25. A target the estimate misses may still be met by a
measured Liberty, which `--timing` then ships.

## Paced reads

`--ce-paced` ships a flow-through macro with chip enable for a clock faster
than its read. The circuit is the same; the name gains `_cp`. The design
raises `CE` only on edges at least a read interval `R` apart, `S` edges at a
clock period `T`, and takes `Q` `C` edges after the edge that started the
read. Core's burst adapter keeps that contract for a macro holding `m` words
per row.

```sh
asap7-rom --array.words 1024 --array.bits 592 --banks 2 --flow-through \
    --ce-paced --array.bitcell.fins 1 --array.strap-every 64 \
    --target-period-ps 630 --read-interval-cycles 4 --capture-cycles 4 \
    --capture-margin-ps 80 --words words.json --package out/macro
```

**What the controller does with the extra edges.** An edge with `CE` low
starts nothing: the `CE` latch is transparent while `CLK` is low and `SET`
needs it. An edge with `CE` high during a read is absorbed by the request
latch. `tests/test_rom_control.py` checks both at the switch level. In SPICE,
the paced read (`rom_timing.find_read_interval`) puts the other word's address
on every `CE`-low edge, so a read started there would flip `Q`.

**The Liberty.** `CLK` keeps its pulse widths and loses `min_period`. The cell
carries `R` as `rom_read_interval`, declared with
`define (rom_read_interval, cell, float)`, and the header says the macro is
paced. `Q`'s arc is still `clk_q` from a `CE`-high edge, and STA has to treat
that path as a `C`-cycle multicycle. Nothing in the Liberty lets STA check the
spacing, so the design keeps it by construction. The model checks it when
compiled with `+define+ROM_READ_EDGES=S`: a read sooner than `S` edges after the
last prints an error and leaves `Q` unknown.

**The target rule.** A paced macro meets `T` when
`max(2*min_pulse_width_low, 2*min_pulse_width_high, R/S) <= T` and, with
`--capture-cycles C`, `clk_q + --capture-margin-ps <= C*T`. The search
(`plan_rom_target(..., read_interval_cycles=S)`) and the manifest's `target`
block use that rule. A plain macro refuses `S > 1`.

**Measured.** At 1024x592 mux 1, 2 banks, `--done-delay 25`, the shortest read
interval was the same with `CE` high on every edge, every second and every
fourth: 1276 ps at typical and 1771 ps at slow. `clk_q` was about 990 and
1330 ps. At each `S`, `S-1` edges at `S`'s clock failed. With the
measurement's 1.25, `S = 4` gives about 560 ps at slow. That is the burst
shape for 4096x148 at `m = 4`, whose best plain macro ships about 1775 ps.
`--characterize` on a paced macro also measures `R` with `CE` high every other
edge, and its Liberty ships the longer of that and `min_period`.

A paced macro is wide, `m` words per row at mux 1, since a column mux would
widen the array again. See "Wide mux-1 banks": its `done_delay` is at least
`auto_done_delay`'s, and the search gives it two banks where one bank's
`PRECHN` would be too slow.

## Sequential reads: the coarse carry

A sequential macro (`--sequential`) reads words in order from two shift
rings. The fine ring picks one of the eight interleaved rows and shifts on
every read. The coarse ring picks the group of eight and shifts only when
the fine ring wraps: a carry, once every `8 * mux` reads. Each ring stage is
a master latch on `P1`/`P1B` and a slave on `P2`/`P2B`. The coarse ring's
local inverters sit in its lead block, and their M2 `CK`/`CKB` tracks cross
the whole coarse row, loaded by every stage's transmission gates.

**The problem.** The controller timed the shift pulse with a fixed timer,
which does not see the coarse row's RC. On a long row the far latches barely
opened before the pulse ended. At FF the carry failed at 256x32 and at
1024x148, where the far end of `CPHI1` peaked at 0.11 V. It passed at 256x32
TT and SS, and at 64x16 FF.

**The return line.** Each `CKB` track continues past the last stage to a tap.
From the tap an M3 column and an M4 track carry it back to the lead block as
a pin: `P1B` returns as `CRB1` and `P2B` as `CRB2`. They are the last points
of the coarse clocks to switch: the far end of each track, behind its local
inverter. The coarse row gains `RETURN_COLUMNS` (3) columns, and the macro
routes both nets to the controller with the coarse clocks
(`rom_decoder.COARSE_RETURNS`).

**The controller** (`rom_control._seq_shift_gates`) waits on them only
during a carry:

- `PHI1` holds until `CRB1` falls (`H1`), so every master is open before
  `PHI1` ends.
- `CPHI2` waits until `CRB1` rises again (`G2`), so the two coarse clocks
  never overlap at the far end.
- The shift timer starts at `S2`, which waits for `CRB2` to fall (`H2`).

`K2N` says no carry is due. It settles during `PHI1`, so none of the gates
can glitch. Without a carry, `CRB1` and `CRB2` stay high and the phases run
as before. `tests/test_rom_control.py` checks both cases at the switch
level, with the returns held.

**Characterization** walks a carry, `interleave * mux + 2` reads with the
last two words flipped. It ships the longer of that period and the period of
the first three reads, which never reached a carry.

**What it costs.** A carry's shift now includes two round trips across the
coarse row, and the estimate (`rom_views._carry_tail`) charges them.
Typical-corner `min_period`, 1-fin, strap 64, stacked timers, in ps:

| Macro | Without the carry | With the carry |
| :--- | ---: | ---: |
| 64x16 | 610 | 848 |
| 256x32 | 807 | 1295 |
| 1024x72 mux 4 | 1011 | 1436 |
| 1024x148 | 1568 | 3750 |
| 1024x148, 2 banks | 1552 | 3816 |

Most of each trip is the `CK`/`CKB` tracks' own RC: about 9 kΩ of M2
loading every stage's gates at 1024x148. A shorter or wider track, or
straps on M4, would cut it. Driving the masters one read early would take
`CPHI1`'s trip off the carry, because a master can load during any read
before the slave transfers.
