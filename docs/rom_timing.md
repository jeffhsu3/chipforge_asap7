# NOR ROM read timing

`asap7-rom --characterize REPORT` simulates a macro's read in ngspice with
BSIM-CMG and writes what it measured. `--timing REPORT` then builds the macro's
Liberty from it:

```sh
asap7-rom --array.words 1024 --array.bits 148 --flow-through \
    --characterize out/timing.json --jobs 6 --resolution 20

asap7-rom --array.words 1024 --array.bits 148 --flow-through \
    --words words.json --package out/macro --timing out/timing.json
```

`--characterize` needs `--flow-through` or `--register`, and, like `--package`
and `--views`, turns on `--edge_pins`. `--corners`, `--jobs` and
`--resolution` set the corners, how many simulations run at once, and how
closely each limit is bracketed, in ps. Working files go beside the report, in
`out/timing.work`.

The macro reads one of two ways, both with a latency of one cycle:

- **`--flow-through`** (`edge_flow_through` in core's
  `docs/rom_macro_contract.md`), which core's bank script builds: `CLK` rising
  latches `A` and starts a self-timed read. When the replica says the read is
  done, the sample latches open for `done_delay` inverters, then close, and the
  bitlines precharge. `Q` holds until the next read changes it. It turns on
  `--control`, and with it `--enable`, `--latch`, `--sample` and `--sense`.
- **`--register`** (`two_phase`): `CLK` high precharges, `CLK` falling latches
  `A`, the read runs while `CLK` is low, and a register shows the word from the
  next rise. `--keeper` holds its bitlines while `CLK` stays low.

`--timing` refuses a report that is not `chipforge-asap7-rom-timing/2`, that
measured another macro, or whose `circuit_sha256` no longer matches the
macro's transistors. Format 2 corrected the output ladder and the mux-way
droop measurement; the two-phase tables and the 148-bit flow-through periods
below were measured before it.

**This is simulation, not sign-off.** Wire resistance and capacitance are
estimates from drawn length, local wiring has none, the supplies are ideal, and
nothing is extracted. `timing_qualified` stays `false`.

## What it simulates

`read_path` keeps what a read of one bit uses and replaces the rest with what
the kept nets feel of it: gate load, and off devices that leak as the
originals do. At 1024x148 that leaves about 1,900 of a quarter of a million
transistors. At 16x6, the only size compared, the reduced netlist agrees with
the flat one within about 4%, on the slow side. It reads bit 0 at the far end
of its wordline and of the `PRECHN` and `SAMPLE` columns, with every other
word of that bit programmed, as words 0, W-1, 0.

| Corner | VDD | Temperature |
|---|---|---|
| `typical` | 0.70 V | 25 °C |
| `fast` | 0.77 V | −40 °C |
| `slow` | 0.63 V | 125 °C |

`rshunt=1e10` lets the fast corner find an operating point (`1e9` leaks about
0.8 nA from every node), and a time step above 1 ps aborts at the fast and
typical corners. A deck with no operating point runs again with each `Q`
guessed at VDD and then 0. Muxed flow-through runs use KLU when ngspice has
it.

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

A read is correct if `Q` holds its word when the next `CLK` rise arrives. Each
limit is searched with the others relaxed, and a failure above a pass moves
the search above it, so a limit that isn't monotonic comes out safe. With
every limit applied at once, and again at the Liberty's numbers, all three
reads were correct at every corner at 16x6 and 1024x148.

## Measured results

Two-phase, bare, at a 5 ps input slew and 1 fF, in ps. No simulation aborted.

| | 16x6 tt | 16x6 ff | 16x6 ss | 1024x148 tt | 1024x148 ff | 1024x148 ss |
|---|---:|---:|---:|---:|---:|---:|
| `clk_q_rise` | 80.8 | 60.0 | 116.0 | 119.5 | 95.8 | 158.9 |
| `clk_q_fall` | 58.6 | 44.0 | 83.6 | 99.2 | 80.5 | 128.4 |
| `setup` | −20.4 | −12.2 | −28.6 | −22.4 | −16.0 | −56.0 |
| `hold` | 28.6 | 20.4 | 36.7 | 49.7 | 31.0 | 95.4 |
| `min_low` | 150 | 110 | 207 | 745 | 608 | 995 |
| `min_high` | 61 | 45 | 78 | 303 | 231 | 411 |
| `max_low` (ns) | 230 | 262 | 45 | 264 | 334 | 17 |

`min_low` limits the clock: at 50% duty the period is twice `min_low`, not the
Liberty's `min_period`, which is the sum of the two pulses. After the margin,
1024x148 at 50% duty needs 1863 ps at typical and 2488 ps at slow.

## Liberty

A measured corner's arcs are the measurement times 1.25, for what the
simulation leaves out, with a 10 ps floor on setup and hold. `Q`'s arcs are
tables over load. Pin capacitances are still estimates. A corner the report
doesn't have keeps the estimate, and each file's header says which it is. The
manifest records the report's hash and each corner's source and `max_low_ps`.

## Wire corners and read pacing

[Baseline and revised area, SS delays, carry gaps and energy](rom_wire_results.md)
cover the seven layouts at both wire corners.

The stack chooses [wires](verification.md#process-stack) once at import. Run each
corner in a fresh process. The measurements in this document are on `roadmap` wires,
which were called typical until 2026-12-25, and on `maximum` ones. Minimum-width M1–M3,
M4–M5, M6–M7 and M8–M9 have respectively 133, 56, 24 and 13.3 Ω/µm in the first, and
188, 77, 32 and 17.7 Ω/µm in the second. A 36 nm M3 segment has 38 or 47 Ω/µm.
The Liberty estimates and the automatic timers keep the roadmap wires they were
fitted on when the corner is `typical`. A `--timing` report has to be of the corner
in use: load an earlier one with `ASAP7_WIRE_CORNER=roadmap`.
The wire corner leaves capacitance and vias alone. Widening M3 still
changes capacitance. The compiler charges the actual widened spans,
including their extra SAMPLE load in the read energy estimate.

### Loaded sequential reads

Use 1-fin RVT arrays, global precharge and the geometry-specific strap
pitch and inset in [the layout table](rom.md#dense-sequential-streams).
For the 4096 × 355 stream the complete configuration is

```python
from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec

spec = nor_rom_spec(
    4096, 355, column_mux=4, banks=2, fins=1, strap_every=256,
    sequential=True, ce_paced=True, selective_precharge=False,
    control_inset_cpp=57, wordline_m3=36, sample_m3=36,
)
```

The reduced BSIM-CMG 107 decks observe both end bits with 1 fF each.
All other bit positions are programmed. Adjacent addresses normally
alternate and the last four reads around the carry distinguish it from
a wrap. After the first K + 2 reads the bench drives CE low, asserts
REWIND on one clock, waits two further idle clocks and reads words
0, 1 and 2 again. K is interleave × mux. A pass requires one SAMPLE
pulse per enabled read, the intended coarse state, and both outputs
within 0.2 VDD of the right rail at the next clock and the next enabled
edge. Replay a walk with

```sh
ASAP7_WIRE_CORNER=maximum python scripts/rom_m3_reads.py --osdi PATH \
    --shape 4096x355 --corner slow --interval 1500 --carry-every 3
```

The table gives passing schedules in ps, without margin. CLK to Q is
the largest observed 50% transition rounded up across passing walks
for that layout and corner. The carry column is the full spacing from
read K − 1 to read K. Subtract one clock from the count to get the
number of disabled edges. These simulations bound the spacing for the tested images. They do not establish minimum periods for arbitrary images.

| Macro | Wires | PVT | CLK to Q | Ordinary | Carry |
|---|---|---|---:|---:|---:|
| 4096 × 355 | roadmap | SS | 1291 | 1500 | 4500 |
| 4096 × 355 | roadmap | TT | 1025 | 1400 | 4200 |
| 4096 × 355 | roadmap | FF | 879 | 1400 | 4200 |
| 4096 × 355 | maximum | SS | 1363 | 1500 | 4500 |
| 4096 × 355 | maximum | FF | 981 | 1800 | 5400 |
| 2048 × 355 | roadmap | SS | 1258 | 1600 | 3200 |
| 2048 × 355 | roadmap | TT | 1024 | 1350 | 4050 |
| 2048 × 355 | roadmap | FF | 893 | 1200 | 3600 |
| 2048 × 355 | maximum | SS | 1340 | 1600 | 3200 |
| 2048 × 355 | maximum | FF | 996 | 1600 | 4800 |
| 4096 × 532 | roadmap | SS | 2137 | 2700 | 8100 |
| 4096 × 532 | roadmap | TT | 1842 | 3200 | 12800 |
| 4096 × 532 | roadmap | FF | 1686 | 3200 | 12800 |
| 4096 × 532 | maximum | SS | 2379 | 3200 | 12800 |
| 4096 × 532 | maximum | FF | 2000 | 4800 | 19200 |

The estimated Liberty uses these bounds only for matching layout names
and wire corners. For unmeasured maximum-wire TT, each field takes the
larger of the SS and FF bounds. A different driver, timer, layer width,
bank split, fold or inset returns to the general model. `rom_normal_read_interval`
and `rom_read_interval` take 1.25 times the two spacings, and
`rom_carry_period` is K. CLK to Q takes the same margin at the reference
load. The rest of the Liberty remains estimated. A full characterization
supplies its own read arcs and spacing.

REWIND asserts the internal pointer reset only during CLK high. A short
high pulse can reset the fine ring while leaving the coarse ring on its
second stage. On maximum wires the 4096 × 532 pilot failed to rewind at
3,000 ps SS and 4,200 ps FF, even with idle clocks. It passed at 3,200
and 4,800 ps respectively. The Liberty therefore also bounds the high
phase by the tested half-period with margin, including for a timing
report whose phase search did not exercise rewind. Keep that pulse
width when pacing CE. The fast runs use extra convergence shunts, so
their observed rewind bound can be longer than slow's.

**Solver conditions.** The walks used 50% duty and 5 ps input edges,
with 35 ps edges for some FF retries. SS used 4 ps maximum steps on
the sequential decks and 2 ps on addressed decks. Some TT and FF
cases needed a supply ramp, Gear integration and 2 ps steps. The
nominal numerical shunt was 0.1 fF per node. Convergence retries used
up to 0.35 fF on passing walks and resistance down to 100 MΩ. Aborted
transients were excluded. The geometry-based RC model omits coupling
between switching nets. These are simulations on a predictive process.

**Sizing.** SS trials on the 4096 × 355 two-bank design used 128-row
strap pitch, roadmap wires and the dense load above. The last row
comes from a carry walk. The other trials used three reads each.

| WL / SAMPLE (nm) | WL fingers × fins | CLK to Q (ps) |
|---|---|---:|
| 18 / 18 | 4 × 6 | 1317 |
| 36 / 18 | 4 × 6 | 1327 |
| 18 / 36 | 4 × 6 | 1286 |
| 36 / 36 | 4 × 3 | 1368 |
| 36 / 36 | 4 × 6 | 1296 |

SAMPLE gives most of the benefit at typical. Wide WL adds load on
short paths. Keep both as options and use both for the measured streams
where they have been walked on maximum wires. With one bank the
4096 × 355 trial took 1502 ps. Two shorter branches meet the target.
The 2048 × 355 and 4096 × 532 mux-2 streams meet their measured schedules
with one bank. Splitting them at fixed inset and pitch increases the
footprint from 4361 to 4444 µm² and from 11839 to 12066 µm² respectively.
At 4096 × 355 the one-bank alternative at 256-row pitch is 8021 µm²,
but its estimated SS ordinary interval is over 3 ns. Its 1502 ps
three-read measurement above used 128-row pitch and a stronger driver.

The muxed acknowledgement already traverses the far SAMPLE row before starting DONE, so five stages suffice in all three
streams. Keep eight SAMPLE fingers. A larger burst SAMPLE driver on its
own did not repair the loss of a programmed bit at FF.

**Selective precharge.** Use the fitted corner's M2 resistance in the distributed
tail calculation. At one fin and 256 words per half, one and two banks
take 10 and 14 stages on roadmap wires. At 512 words per half they take
18 and 22 roadmap, or 22 and 26 maximum. The typical corner keeps the roadmap
counts: on its lighter wires the formula takes two stages off 22 of the 62
shapes from 256 to 4096 words, when maximum wires call for longer timers.
Keep the dual-bank allowance for bridge skew and refuse automatic tails
beyond 512 words per half or 28 stages. The 40 µm sequential banks at 512
words per half require an additional guard. At both FF wire corners the
automatic counts lost word 1 on both 355-bit streams with selective
precharge, even when given 3 ns. Automatic sizing refuses that combination.
An explicit timer remains available for layout experiments.

### Addressed flow-through checks

The 1-fin mux-1 layouts use 64-row straps. The first three use one bank
and DONE 15. The burst uses the two-bank paced controller described
[below](#wide-mux-1-banks). Each passed the sequence 0, last address, 0
at SS, TT and FF with roadmap wires and at SS and FF with maximum wires.
The two end bits carry complementary data. Times are bare ps.

| Macro | Tested interval | SS CLK to Q roadmap / maximum |
|---|---:|---:|
| 256 × 148 | 1000 | 617 / 614 |
| 512 × 148 | 1300 | 771 / 771 |
| 1024 × 148 | 1900 | 1040 / 1054 |
| 1024 × 592 | 2100 | 1239 / 1262 |

## The calibrated estimate

Without a `--timing` report, the Liberty's `clk_q`, `Q` slew, `min_period` and
pulse widths come from the estimate scaled to SPICE. Setup, hold and the
chip-enable constraints keep a 1.5 margin.

Each scale is the smallest that puts every anchor's estimate at least 1.05
times its measurement times 1.25. The anchors are in
`tests/data/rom_timing_anchors.json`. The nine anchors use roadmap wires
(133 Ω/µm M2 and M3). Their circuit digests include wire resistance.
Run the fit in a process with `ASAP7_WIRE_CORNER=roadmap`. For the shipped
fit, the reduced decks ran dense 1–0–1 reads with 5 ps edges and a
1 fF load. A bisection bracketed each limit within 8 ps. The flow-through
SS searches used KLU with a 4 ps maximum step. TT used 2 ps, or 3 ps
for the 16384-word anchor. The two-phase anchor used 2 ps at both
corners. Some searches required ramped supplies and shunts to converge. `scripts/fit_rom_timing_calibration.py
collect` gathers them from `--characterize` reports, and `fit --write` refits
`ROM_TIMING_CALIBRATION` in `rom_views.py`. The scales are per read and per
mux family: the estimate is optimistic for a shallow mux-1 macro, which is
mostly periphery, and pessimistic for a deep muxed one, which is mostly
bitline and the sample handshake. At typical / slow:

| Family | Anchors | `clk_q` | Period |
|---|---|---:|---:|
| Flow-through, mux > 1 | 4096x72 m4 (also with selective precharge), 4096x148 m4 lvt+skew, 4096x148 m8 b2, 8192x72 m8 b2, 16384x72 m8 b2 | 1.340 / 1.910 | 1.102 / 1.533 |
| Flow-through, mux 1 | 256x148, 1024x592 b2 (`--done-delay 25`) | 1.741 / 2.495 | 1.726 / 2.412 |
| Two-phase, mux > 1 | 1024x148 m2 | 1.460 / 1.827 | 1.352 / 1.893 |
| No anchors: the 1.5 margin | | 1.50 / 2.16 | 1.50 / 2.16 |

- Across the deep muxed anchors the Liberty is 1.05–1.30 times the
  measurement times 1.25. At 1024x592 mux 1 it is 1.18–1.40 times.
- Selective precharge has its own scale, 0.557. A corner no anchor measured
  takes typical's scale times 0.80 (fast) or 1.44 (slow).
- A macro outside its family's anchored words and bits gets scales 10% larger,
  and its Liberty header and manifest say it is extrapolated.
- Two-phase mux 1 has no anchors and keeps the 1.5 margin, which can be
  short: compared at 16x6 typical, its `min_low` was 117 ps against 150
  measured.

## Limits to design around

**Without `--keeper`, don't stop `CLK` low for long.** While `CLK` is low, a
bitline reading 0 floats and every programmed bit on it leaks, so it droops
until the leaf reads 1. `max_low` is a straight-line extrapolation, on the
safe side because the rate falls with voltage. It is shortest at the hot slow
corner: 17 ns at 1024x148, where a direct 20 ns run left the bitline at 0.39 V
of 0.63 V.

`--keeper` adds two pFETs in series from VDD to each bitline, gated by the
leaf's output `D` and by `SAMPLEB`. They are off while the line evaluates, and
hold a line that read 0 from `SAMPLE` rising until `CLK` rises. A keeper sized
only to be weak doesn't work: in the 4-fin band, two in series held the line
at 0.49 V against the 2-fin cell. At 1024x148 a read with keepers was correct
at all three corners, and on a slow-NMOS, fast-PMOS card at both
temperatures, which the PDK lacks. Two-phase with keepers, bare at 1 fF, in
ps:

| | 16x6 tt | 16x6 ff | 16x6 ss | 1024x148 tt | 1024x148 ff | 1024x148 ss |
|---|---:|---:|---:|---:|---:|---:|
| `clk_q_rise` | 94.8 | 70.3 | 136.6 | 131.0 | 102.2 | 175.4 |
| `clk_q_fall` | 71.3 | 54.0 | 101.3 | 109.6 | 82.5 | 142.4 |
| `setup` | −8.0 | −8.0 | −24.0 | −29.0 | −19.0 | −58.8 |
| `hold` | 32.0 | 24.0 | 40.0 | 49.1 | 36.8 | 84.8 |
| `min_low` | 163 | 131 | 226 | 766 | 614 | 1018 |
| `min_high` | 68 | 52 | 84 | 307 | 226 | 409 |

The bitline holds at every corner: `droop` is 0 and there is no `max_low`.
`clk_q` is 17–23% later than without keepers at 16x6 and 3–11% later at
1024x148, from the extra load on `SAMPLEB`. At 1024x148, where they limit the
clock, `min_low` and `min_high` change by under 3%.

**The first read's `Q` is unknown.** Reset initializes neither the register
nor the sample latches. `Q` is X in the Verilog model, and either rail in
SPICE, until the first read with `RESETN` high: the first `CLK` rise after a
`CLK` low (two-phase), or the first `CLK` rise (flow-through).

## The flow-through read

`CLK` rising sets a request latch, `REQ`, which turns the precharge off
(`PRECHN` rises) and then the wordlines on (`EVAL`). The address latches close
as `PRECHN` rises, so `A` is held to the rise. The replica bitline's fall
raises `SAMPLE`, which opens one latch per bit, and `done_delay` inverters
later `DONE` resets `REQ`. In a muxed macro that chain starts from the
farthest populated row's sample clock. Then `SAMPLE` falls, the latches close
on the word, and the bitlines precharge. `CLK` must fall between reads, but
only for a few gates. With no register there is no keeper.

Addressed flow-through macros default to **`done_delay=15`**, about 60 ps
on the measured macros. This read at every corner up to 1024x148. A count
of 3, about 20 ps, failed to flip `Q` at 256x148. Sequential macros size
the read timer for the geometry by default. [Wide mux-1 banks](#wide-mux-1-banks)

Earlier results for the shortest period at 50% duty, bare, at 148 bits, in ps. A two-phase period
is twice `min_low`:

| Words | two-phase tt | flow-through tt | flow-through ff | flow-through ss | flow-through `clk_q` tt |
|---:|---:|---:|---:|---:|---:|
| 256 | 745.6 | 569.6 | 417.3 | 804.9 | 446.6 |
| 512 | 956.8 | 710.4 | 535.0 | 990.1 | 550.5 |
| 1024 | 1496.0 | 1078.4 | 800.0 | 1449.9 | 832.4 |

The flow-through read is 24–28% shorter at typical. Only `min_period` was
searched, so setup and hold for this read are still the estimate's. `Q`
changes only once the read is done, so `clk_q` is most of the period: logic
after `Q` gets 246 ps at 1024x148 typical, at the shortest period.

A 4:1 muxed 4096 × 148 macro with one-fin bitcells and 64-row straps,
94.992 × 39.771 µm and DRC clean, read the far bit through 1, 0, 1 at its
estimated Liberty periods: 1729.61 ps at fast, 2306.14 at typical and 3320.85
at slow. That was with estimated wire RC, a 1 fF load, 5 ps clock slew and
50% duty.

## Wide mux-1 banks

A mux-1 bank much wider than 148 bits, such as a slice near core's 280-bit
limit or a paced macro, meets two limits the estimate can't see, both set by
the fast corner. Each run below read words 0, 1023 and 0 on `Q[0]` in the
reduced netlist, at 1024 words and 3 ns per read.

**Precharge.** At mux 1 the controller's `PRECHN` drives every precharge pFET
with no buffer. When its far end rises too late, the near replica ends the
read while the far bitlines are still precharging. `estimate_timing` refuses a
mux-1 macro whose `PRECHN` RC on the fitted corner's wires exceeds 190 ps
(`rom_timing.MUX1_PRECHN_RC_LIMIT_PS`). At FF the 400-bit one-bank layout
failed even at 205.9 ps on roadmap wires. The 280-bit two-fin layout with
16-row straps read at 182.8 ps and failed on maximum wires at 254.7 ps.
The 592-bit two-bank burst is at 130.8 and 181.8 ps respectively.

The following earlier measurements used 168 Ω/µm M2 and M3.

| Shape | `PRECHN` RC (ps) | Result |
|---|---:|---|
| 592 bits, 2 banks, 1 fin | 159 | reads at every corner |
| 280 bits, 2 fins, 64-row straps | 187 | reads at every corner |
| 280 bits, 2 fins, 16-row straps | 229 | reads at fast |
| 400 bits, 1 fin | 251 | reads at typical and slow; fails at fast, far latch fully open |
| 480 bits, 1 fin | 339 | fails at typical |
| 592 bits, 1 fin | 480 | never reads |

**`done_delay`.** Without the far-row handshake the chain must outlast
`SAMPLE` reaching the farthest latch. At fast the chain is shortest and the
wire no faster, so a short chain leaves the far latch partly or wholly shut:

| Shape | Bank (µm) | `done_delay` at fast |
|---|---:|---|
| 148 bits, 2 fins | 12.4 | 15 reads |
| 198 bits, 1 fin | 11.3 | 15 reads |
| 198 bits, 2 fins | 16.5 | 15 reads |
| 222 bits, 2 fins, 16-row straps | 19.3 | 15 fails, far latch shut |
| 280 bits, 2 fins | 23.3 | 15 fails, far latch shut; 27, 31, 41 read |
| 592 bits, 2 banks, 1 fin | 16.7 | 21 and 23 fail; 25 and 27 read |

`--auto-done-delay` (`auto_done_delay`, which `--auto-size` also applies to a
flow-through macro) is fitted to fast for mux 1. The original fit gives 27
at 1024x592 b2 and 35 at 1024x280 with 2 fins. For paced two-bank mux-1
bursts with at least 256 bits in the lower bank, the compiler now uses at
least 35 stages, eight controller fingers and two WL driver fingers.
At maximum-wire FF, a longer timer alone still lost the first programmed
read even at 45 stages. The revised 592-bit layout passed all five corners. **With a fixed count of 15, a mux-1 bank over about
200 bits at 2 fins can fail at fast.** Addressed flow-through macros can
select automatic sizing with `--auto-done-delay`.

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
`max(min_period, 2*min_pulse_width_low, 2*min_pulse_width_high) <= T`. The
numbers are the estimate at search time, or the measurement if `--timing`
gives one.

**What the compiler may change** leaves the macro's interface alone: column
mux, banks, bitcell fins (only the spec's own by default), the periphery's
threshold flavour and the sense skew, upward from the spec's own, and, only if
nothing else meets `T`, selective precharge. The read contract, pins, chip
enable, M5 mesh, strap interval and interleave stay as given. Among the shapes
that meet `T` it takes the smallest area, then the fewest fins, the lowest mux,
the fewest banks and the cheapest periphery (rvt, rvt+skew, lvt, lvt+skew,
slvt, slvt+skew). It does not try shapes with more than 2048 wordlines, which
are slow to plan and never faster. `--search`, `--pack` and the sizing flags
are refused with a target.

`--plan-only` prints the plan as JSON, with every candidate and why the rest
were rejected, and builds nothing. Otherwise the plan goes to
`--search-report`, or `target.json` beside the package, and the manifest gets
a `target` block: the period, corner, `required_period_ps`, `clk_q_ps`, slack,
whether it was met and where the numbers came from. A macro that misses `T` is
still written, but the run fails. When nothing meets `T` the compiler exits 1
with the fastest period any shape reaches and the deepest macro that would
meet `T`, so the caller can bank.

In Python, `rom_search.plan_rom_target(spec, T, corner=..., max_clk_q_ps=...)`
returns the plan (`max_clk_q_ps` reserves time after `Q` for logic), and
`max_words_for_target` the deepest macro that meets it. For core,
`chipforge_backend.nor_rom.plan_nor_rom(words, bits, target_period_ps=T)`
gives the chosen geometry in the bank script's flag names, and
`nor_rom_max_words(bits, target_period_ps=T)` the bank depth. Core opts in
with `LlamaChipSpec.rom_meet_clock`, `NorRomOptions.target_period_ps` or
`--target-period-ps` on `scripts/asap7_nor_rom_bank.py`, and checks each built
macro's `required_period_ps` against the target.

The search sees [the calibrated estimate](#the-calibrated-estimate). Across
the deep muxed anchors it is 5–32% over the measurement times 1.25, so a
target the estimate misses may still be met by a measured Liberty.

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
widen the array again. See [Wide mux-1 banks](#wide-mux-1-banks): its
`done_delay` is at least `auto_done_delay`'s, and the search gives it two banks
where one bank's `PRECHN` would be too slow.

## Bitline isolation on paced SRAMVT banks

On the following physical depths the clock planner selects a fixed
two-bank layout with an inset of 54 CPP, RVT periphery, one-fin SRAMVT
cells, interleave eight, global precharge and straps every 64 rows.
The dimensions include the power pin escapes.

| Words × bits | Mux | READY / DONE | Physical size (µm) | Area (µm²) |
| --- | ---: | ---: | --- | ---: |
| 1,536 × 532 | 1 | 1,416 / 49 | 160.440 × 43.330 | 6,951.87 |
| 3,840 × 276 | 2 | 1,488 / 3 | 190.566 × 45.085 | 8,591.67 |

Use `plan_nor_rom` with `sequential=True`, `ce_paced=True`,
`bitcell_vt="sram"`, `fins=1` and `strap_every=64`. Allow two capture
cycles at 10 ns. The two plans carry every 8 and 16 reads respectively.
An incompatible clock target never retries the same layout without its
guards. A different carry schedule, explicit controller placement or
custom wire widths can select a different family. Check the returned
spec before using these dimensions. Raw specs default to the previous
geometry for package replay. Preserve the resolved controls including
`bitline_isolation=True` (`--bitline-isolation`) on the new masters.

Every guard is a grounded M2 line occupying one extra fin pitch. The
first group places one between the far replica and data bit zero. The
remaining groups protect alternating gaps between data lines. The
programming grid follows these gaps. Fixed V1 ground ties and replica
contacts remain in the blank layout. Regenerate the LEF, route the new
pin positions and use the corresponding programming grid.

Mux one has a two-device evaluation keeper on each NAND input, including
the replica. The line-side pMOS senses the line itself and the other
pMOS senses D. Both are one-fin RVT. Mux two omits this stack because
feedback opposed the weakest programmed ones in an interior read. It
retains the compact latch and held evaluation. This feedback differs
from the SAMPLEB keeper on two-phase ROMs.

The longer mux-one PRECHN trunk uses 36 nm M3 between row taps with
18 nm landings. With the dense SAMPLE wire coupon as a capacitance
proxy, the fitted trunk RC falls from 200.10 to 136.05 ps, below the
190 ps check. The maximum-wire estimate is 182.22 ps. Mux two retains
its 18 ns slow-corner minimum READY recovery interval on ordinary and
carry reads.

**Qualification is pending.** The programmed layouts passed both DRC
decks and hierarchical connectivity LVS. Timing and power in generated
views remain estimates. The new spacing changes mutual capacitance.
Check extracted weak zeros and ones at the replica and interior, SAMPLE
pulse widths at FF with maximum wires, and READY recovery before using
these banks for timing closure.

## Sequential self-timing

`far_replica=True` moves the replica to the outermost wordline tap.
`ready_delay` inserts an even number of inverter units before SAMPLE
opens. The odd `done_delay` controls the sampling window separately.
Both the arrival of the weak data and the return of READY before the
next request matter. Recheck both when changing the depth, mux, array
threshold, controller placement or read cadence.

`taper_sample` limits the pass and feedback transmission gates to two
fins. At mux two or four, `compact_latch` also limits both latch
inverters to two fins. With global precharge and a mux, `hold_eval`
keeps the wordline and way selected until the distant latch returns
the sample acknowledgment. Those banks use at least 100 ps of setup
and hold on CE and REWIND in the generated Liberty.

For the one-fin, two-bank 480 × 532 and 944 × 532 paced RVT layouts,
request `control_inset_cpp="auto"` in the planner to consider matched
drivers and replica timing. The measured ordinary and carry intervals
apply only to the exact placed masters and the fitted wire models.
They use a 2,600 ps input clock with two edges per ordinary read and
three on a carry, before the measured margin. Other layouts use the
general estimate. Standby estimates separate the SRAMVT array from
the peripheral logic and use per-corner off currents for the array.
Use the leakage bench for the actual device and image distribution.

The [64 × 32 example](rom_package.md#sequential-sramvt-arrays) can be
checked with the installed timing dependencies, ngspice, ASAP7 model
cards and a compiled BSIM-CMG 107 OSDI library.

```sh
python -m chipforge_asap7.devices.rom_signoff --analysis self-timed \
  --manifest out/stream/manifest.json --out out/stream-check.json \
  --osdi "$OSDI" --clock-period-ps 3500 --read-interval-cycles 2 \
  --capture-cycles 1 --corners typical --wires typical
```

This runs nominal, +5σ and +6σ programmed data at bit 0. The offset
is applied only to the selected data device. The replica, controller,
local transmission gates and output latch remain in the loop. The
checker always includes cold FF with maximum wire resistance, even
when only TT was requested. It checks the lead to qualified READY,
the local sample window, the pulses and Q across a rewind. The default
lead requirement is 30 ps. An isolated weak-drive sweep with the
latch open measures discharge and cannot establish capture margin.

For delayed replicas, the period search, paced reads and coarse carry
walk also check the signal at the SAMPLE gate. A correct Q can hide an
extra SAMPLE pulse when READY from the previous read is still high.
Between enabled reads, qualified READY must start low, cross 50% once
in each direction, reach 80% of VDD and return below 20%. Idle CE
cycles count toward recovery. A simulation tail for observing Q does
not extend the recovery window.

The ordinary, paced and coarse-carry period searches reserve 30 ps of
low time on the nominal delayed replica before the next enabled edge.
This covers the small change in discharge time on the first word after
REWIND. The timing report records this fitting allowance as
`ready_rearm_reserve_ps`. A walk at a supplied frequency checks the
actual edge spacing. The separate weak-cell check still measures
recovery and capture in the closed loop.

Sequential flow-through characterization records the last return to
20% for each read in `ready_rearm_ps`. The closed-loop check uses a
1 ps maximum step and consecutive reads at the longest measured read
interval, before the Liberty margin. Importing measured Liberty data
requires a matching interval and a complete passing report.
Recharacterize older reports that lack these checks. Timing
and power estimates remain available without running SPICE. The
closed-loop check uses modeled wires and a reduced read path. It does
not qualify all output pins, supply droop or extracted timing.

## Sequential reads: the coarse carry

A sequential macro (`--sequential`) reads words in order from two shift
rings. The fine ring picks one of the eight interleaved rows and shifts on
every read. The coarse ring picks the group of eight and shifts only when
the fine ring wraps: a carry, once every `8 * mux` reads. Each ring stage is
a master latch on `P1`/`P1B` and a slave on `P2`/`P2B`. The coarse ring's
local inverters sit in its lead block, and their M2 `CK`/`CKB` tracks cross
the whole coarse row, loaded by every stage's transmission gates.

**Why the carry waits.** A fixed shift timer does not see the coarse row's RC.
On a long row the far latches barely open before the pulse ends. With a fixed
timer the carry failed at FF at 256x32 and at 1024x148, where the far end of
`CPHI1` peaked at 0.11 V. It passed at 256x32 TT and SS, and at 64x16 FF.

**The return line.** Each `CKB` track continues past the last stage to a tap.
From the tap an M3 column and an M4 track carry it back to the lead block as
a pin: `P1B` returns as `CRB1` and `P2B` as `CRB2`. They are the last points
of the coarse clocks to switch: the far end of each track, behind its local
inverter. The coarse row gains `rom_shift.RETURN_COLUMNS` (3) columns, and the
macro routes both nets to the controller with the coarse clocks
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
unchanged. `tests/test_rom_control.py` checks both cases at the switch
level, with the returns held.

**Characterization** walks a carry, `interleave * mux + 2` reads. The last
two words differ from the first two, and each of the last three differs from
the word before it. It ships the longer of that period and the period of
the first three reads, which never reach a carry.
[What the walk leaves out](#pacing-around-the-carry)

**Far-latch capture.** The read timer holds the far sample latch open.
On the 1024 × 192 mux-1 ROM with 2-fin cells and array straps every 16
rows, the original M2 coarse-clock layout returned stale data at FF with
a fixed fused target of 15. At a 3 ns clock, the far `SAMPLEB` pulse was
only 13.4 ps. The geometry-sized target of 27 uses a 4–4–2 stack and
widened that pulse to 67.7 ps. It captured the dense 1–0–1 read and
increased macro area from 2177.50 to 2181.15 µm².
[Timer schematic and measurements](delay_cells.md)

**M4 clock straps.** A coarse row with at least 16 stages adds M4 in
parallel with each of its four M2 clock tracks (`RomShiftRowSpec.clk_straps`).
The parallel path reduces track resistance from 133 to 39.4 Ω/µm on roadmap
wires and from 188 to 54.6 Ω/µm on maximum ones.

- Row 0's two straps sit under its return tracks, and Row 1's under its ring
  tracks, so every M4 track in the row is two tracks from the next.
- They come down on M3 at three columns per stage that no row uses: the
  slave's `c[0]` and `c[2]`, and the master's `c[7]`. Those columns take
  `P1` and `P1B` in turn on Row 0, and `P2` and `P2B` on Row 1.
- Each strap also lands on its driver's M3 column and on the far tap.

Below 16 stages a strap's capacitance costs more than its resistance saves,
20 to 30 ps in the estimate, so short rings go without.

**Carry period.** A carry makes two round trips across the coarse row.
Each trip goes out along a `CK` track, through the local inverter, along
the `CKB` track to its tap, and back on the return line. The estimate
(`rom_views._carry_tail`) and the SPICE deck now include the resistance
and capacitance of both clock tracks. The original model treated `CKB`
as an ideal wire and underestimated the carry period. A sequential
`--timing` report from that model can have the same transistor digest.
Rerun `--characterize` on those macros to include the return-track load
in the reported period.

The table gives typical-corner `min_period` estimates in ps before controller
row-count selection, for 1-fin bitcells, array straps every 64 rows and
stacked timers. The first three
timing columns hold the read target at 15 to show what the M4 straps
change. The final column uses the geometry-sized read timer and the
16-stage strap threshold.

| Macro | Coarse stages | No carry, target 15 | Carry on M2, target 15 | Carry on M2 + M4, target 15 | Carry with geometry-sized timer |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 64x16 | 8 | 610 | 933 | — | 927 |
| 256x32 | 32 | 807 | 1501 | 1377 | 1376 |
| 1024x72 mux 4 | 32 | 1011 | 1600 | 1502 | 1421 |
| 1024x148 | 128 | 1568 | 5092 | 3784 | 3784 |
| 1024x148, 2 banks | 128 | 1552 | 5158 | 3838 | 3831 |

These estimates predate modelling the M4 channel run from the controller to
each coarse-clock riser. Including it raises the final column to 961, 1432,
1489, 3893 and 3941 ps.

The TT SPICE search with a fixed read target of 15 found the following
shortest passing carry periods in ps, at a resolution of 25 to 100 ps.

| Macro | No straps | Straps |
| :--- | ---: | ---: |
| 256x32 | 650 | 650 |
| 1024x148 | 2100 | 1800 |

At 1024x148 the straps shortened the tested period by 300 ps (14%).
At FF, the strapped 1024x148 passed at 2000 ps and the 256x32 passed at
600 ps.

**Geometry-sized carry checks.** Both ROMs below used 2-fin bitcells and
array straps every 16 rows. The SPICE simulations used 50% clock duty and
a 1 fF load on `Q[0]`. The original two-row controllers and the selected
three-row controllers read every expected bit through the first coarse
carry at FF, TT and SS at the tested periods.
[Controller selection and GDS areas](delay_cells.md#selecting-controller-rows)

| Macro | Read target | Coarse clock tracks | Reads checked | Clock period |
| :--- | ---: | :--- | ---: | ---: |
| 64 × 32, mux 2 | 3 | 4 stages, M2 | 18 | 750 ps |
| 1024 × 192, mux 1 | 27 | 128 stages, M2 + M4 | 10 | 3 ns |

At 414.1 ps and TT, the 64 × 32 three-row layout also passed the dense
1–0–1 read and all 18 reads through the carry. With the same wire model
and load the two-row layout passed the dense read and missed word 17 on
the carry walk. Both 1024 × 192 layouts also passed the ten-read carry
walk at 2.55 ns and TT. Using identical BSIM-CMG 107 decks, ngspice 45+
on Boat reproduced the six three-row corner checks and all six tighter
TT runs, including the two-row miss at word 17.

On the wide ROM's second read, the far latch stayed open for 67.7, 98.3
and 145.1 ps with two rows and for 69.8, 99.0 and 145.3 ps with three
rows at FF, TT and SS respectively. At FF the two-row plain-inverter
reference also passed at 3 ns, with an 83.6 ps pulse. At 1.5 ns both
two-row versions missed word 9, as they had in the original M2-only simulations.

**Controller inside the decoder.** At 50% duty and a 1 fF load on
`Q[0]`, the 64 × 32 inset layout passed all 18 carry-walk reads at
750 ps and the 1024 × 192 inset layout passed all ten at 3 ns, at FF,
TT and SS. At TT the small ROM also passed the dense 1–0–1 pattern and
the carry walk at 414.1 ps. The wide ROM passed the carry walk at
2.55 ns. Boat ran all nine cases with ngspice 45+ and BSIM-CMG 107 using
the routed geometry for the wire model. The wide FF transient required
a standard operating-point retry. These checks establish read correctness
at the stated periods. [Floorplans and measured GDS areas](rom.md#placing-the-sequential-controller-inside-the-decoder)

The 64 × 32 three-row layouts in these checks had a 93-column controller.
Moving its select buffers ahead of the `DONE` timer narrowed it to 88
columns, and that layout has not yet been simulated.
[Controller order](delay_cells.md#in-the-controller)

Driving the masters one read early would take `CPHI1`'s trip off the carry,
because a master can load during any read before the slave transfers.

### Pacing around the carry

Only one read in `K = 8 * mux` carries, so a paced sequential macro
(`--sequential --ce-paced`) states two read intervals. A reader that counts
its reads can then space most of them `S` edges apart and wait `S_carry` edges
only after a read that carries.

**Which read carries.** The read of the last word of each coarse group: read
`K - 1` counted from reset or `REWIND`, and every `K` reads after it. Its
shift turns the coarse ring, so the long gap goes between that read and the
next. `rom_timing.carry_gaps` gives the gaps, and
`tests/test_rom_sequential.py` checks on the extracted macro that the ring has
turned once that read's cycle settles and not a read sooner, from reset and
after a rewind. Nothing in the macro reports the carry: the reader keeps the
count.

**A read during the carry.** A read whose edge comes before the carry has
ended is not lost. The controller holds the request and starts the read when
the carry ends, so its word arrives late by as long as the carry still had to
run. The read after that one is lost if its edge comes while the held read is
under way. So the gap after a read that carries has to cover the whole carry:
a shorter one makes the next word later than `clk_q` says.

**The Liberty.** `rom_read_interval` stays the carry read's interval `R`, so a
reader that ignores the rest is still safe. Two more cell attributes say what
the other reads need:

| Attribute | Meaning |
| :--- | :--- |
| `rom_read_interval` | `R`: from a read that carries to the next read |
| `rom_normal_read_interval` | `R_n`: from any other read to the next |
| `rom_carry_period` | `K`: reads from one carry to the next |

**The target rule.** With `--carry-spacing-cycles S_carry`, a paced sequential
macro meets `T` when
`max(2*min_pulse_width_low, 2*min_pulse_width_high, R_n/S, R/S_carry) <= T`,
and the capture rule is unchanged. `plan_rom_target(...,
carry_spacing_cycles=S_carry)`, the backend's `plan_nor_rom` and the
manifest's `target` block use it; the manifest's `read` block lists
`normal_read_interval_ps` per corner and `carry_period`. The search may change
the mux, and with it `K`, so read `K` from the plan or the Liberty rather than
assuming it.

**Measured.** `--characterize` already searches the period of reads 0 to 2,
which do not carry, before its walk through the first carry lengthens
`min_period`. The report keeps the first as `normal_min_period`, and the
Liberty ships `R_n` as 1.25 times the longer of that and the paced interval.

The walk reads at every edge and judges each word at the next edge, so it
passes on a period shorter than the carry while the held read still lands in
time. The report therefore also gives `carry_time`: the walk's period plus how
much later `SAMPLE` rose in the read after the carry than in the reads before
it. A paced macro's Liberty ships `R` as 1.25 times the longest of
`min_period`, the paced interval and `carry_time`. A report from before these
fields has no `R_n`, every read is held to `R`, and `R` is the walk's.

1024x16 mux 1 has the same 128 coarse stages as 4096x355 mux 4 and a walk of
only 10 reads. These measurements are of its inset layout, where the automatic
inset selected 50 CPP. At the slow corner, with ngspice 47 and BSIM-CMG 107, a
normal read's `SAMPLE` rose about 955 ps after its edge. The walk at every
edge, in ps:

| Period | Walk | Read after the carry held back | Period + held |
| ---: | :--- | ---: | ---: |
| 1800 | fails | — | — |
| 2000 | passes | 750 | 2750 |
| 2200 | passes | 554 | 2754 |
| 2600 | passes | 159 | 2759 |

So the carry keeps this macro 2750 to 2760 ps, and the walk passes about
750 ps short of that. The estimate of its carry read at this corner is 2914 ps
before the margin. The side-by-side layout is 2.6 µm wider and its carry takes
about 2920 ps: its walk failed at 2000 ps and passed at 2200 ps. The inset
macro read two edges apart on an 800 ps clock:

| Gap after the read that carries | Result |
| :--- | :--- |
| 4 edges, 3200 ps | Passes. The next read is on time, within 20 ps. |
| 2 edges, 1600 ps | Fails. The next read is held 1130 ps, past its capture, and the one after is lost. |
| 2 edges, and 4 after the next read instead | Fails. The next read is held 1130 ps, past its capture. |

A 64x16 macro has 8 coarse stages and a much shorter carry. On its inset
layout, at 35 CPP, both spacings passed on a 300 ps clock. At 250 ps the
4-edge gap passed and the 2-edge gap failed. Its slow
corner, characterized to 25 ps, gave a `normal_min_period` of 493 ps, a
`min_period` of 570 ps and a `carry_time` of 691 ps.

**Estimates.** 4096x355, mux 4, two banks, RVT periphery, global precharge,
1-fin bitcells, array straps every 64 rows and the automatic controller inset,
in ps. `K` is 32. The last column is the clock the rule above needs at
`S = 2` and `S_carry = 4`.

| Corner | `clk_q` | `R_n` | `R` | Clock at `S = 2`, `S_carry = 4` |
| :--- | ---: | ---: | ---: | ---: |
| slow | 2521 | 2872 | 6586 | 1647 |
| typical | 1955 | 2213 | 5075 | 1269 |
| fast | 1565 | 1771 | 4063 | 1016 |

At `S_carry = 3` the slow corner needs 2195 ps. Without carry spacing it needs
3293 ps, because every read is held to `R`.

**The check at the reader's clock.** `--check-carry-pacing` runs the
[closed-loop checks](#sequential-self-timing) and a walk through the
first carry for each corner. The walk makes `K + 2` reads on a
`--clock-period-ps` clock with `CE` high `S` edges apart and `S_carry` after
read `K - 1`. A corner passes when every word is on `Q[0]` `C` edges after
its read (`--capture-cycles`, `S` if not given), is still there at the next
read's edge, and `SAMPLE` pulsed once per read. The walk's words differ on
each side of the carry, so a held read shows as the word before it. The
result, written as JSON, also lists when each read sampled
(`sample_delays_ps`) and how long the read after the carry was held
(`late_after_carry_ps`, about zero when the gap covers the carry). The command
exits 1 if a corner fails. It is a check at one clock, not a search:
`--characterize` finds the limits.

```sh
asap7-rom --sequential --flow-through --ce-paced --array.words 4096 \
    --array.bits 355 --array.bitcell.fins 1 --array.strap-every 64 --mux 4 \
    --banks 2 --control-inset-cpp auto --check-carry-pacing carry.json \
    --clock-period-ps 2000 --read-interval-cycles 2 --carry-spacing-cycles 4
```

### Wider M3 for sequential reads

The comparison below used the previous 233 Ω/µm stack and 64-row straps.
For the current recipes see [wire corners and read pacing](#wire-corners-and-read-pacing).

For the 4096 × 355 stream, set `wordline_m3=36` and `sample_m3=36` in
`nor_rom_spec`. The first sets `RomArraySpec.wordline_m3` in both banks.
The second sets `RomDecoderSpec.sample_m3` on both SAMPLE columns and the
lower lane's SAMPLE_ACKB return. Both default to 18 nm. A wide route adds
`_wl36` or `_smp36` to the cell name and changes the characterization digest.

```python
from dataclasses import replace
from chipforge_asap7.chipforge_backend.nor_rom import nor_rom_spec

spec = replace(
    nor_rom_spec(
        4096, 355, column_mux=4, banks=2, fins=1, strap_every=64,
        sequential=True, ce_paced=True, selective_precharge=False,
        control_inset_cpp=57, wordline_m3=36, sample_m3=36,
        periph_vt="lvt", skew_sense=True,
    ),
    driver_fins=(6, 6), driver_fingers=4,
)
```

Omit `periph_vt` and `skew_sense` for the RVT version. Both use 1-fin RVT
bitcells and occupy 8,435.4 µm². The CE protocol is unchanged. Word 31
carries, as does every 32nd read thereafter. Four clocks from that edge
to the next read means three intervening edges with CE low.

**Geometry and loading.** The wider metal fits on the existing tracks.
Each strap and row tap keeps 54 nm of narrow M3 centred on its V2. Both
the estimate and the reduced deck use the actual widened lengths. These
are 39.041 µm of the lower wordline, 35.613 µm of the lower SAMPLE column
and 38.592 µm of its return. The decoder channel, bridge and end landings
keep their original widths. That stack gave 233.19 Ω/µm at 18 nm and about
59 Ω/µm at 36 nm. M3 uses the M1/M2 resistance curve by assumption.

Run `python scripts/rom_m3_cap.py wl` and repeat with `sample` and `ack`.
The FasterCap coupons use the alternating 72/90 nm array pitch or the
54 nm lane pitch, grounded neighbours and orthogonal M2 strips. The lane
model treats intermittent neighbours as continuous. Subtracting two
lengths removes end effects. The ratios below scale only the widened
part of each wire in its existing capacitance model.

| Route | 18 nm (fF/µm) | 36 nm (fF/µm) | Ratio used |
| --- | ---: | ---: | ---: |
| Wordline | 0.1136 | 0.1490 | 1.311 |
| SAMPLE | 0.1188 | 0.1888 | 1.590 |
| Return | 0.1103 | 0.1557 | 1.412 |

At 72 nm pitch the nearest wordline coupling rises from 0.0252 to
0.03875 fF/µm. `python scripts/rom_m3_noise.py --osdi PATH` moves this
part of each ladder's ground capacitance between two lines, drives one
inverter with a 5 ps edge and holds the other wordline low through its
inverter. Across both peripheries and all three corners, the highest
positive excursion was 18.34 mV (LVT, FF), up from 12.95 mV at 18 nm.
This is a two-line coupling check with distributed bitcell gate loads.

**Loaded reads.** Using the resistance curve above, 1 fF outputs and 5 ps
slew, the reduced SS deck gave the following three-read bounds. For each
entry, the first value fails and the second passes, both with CE high
every edge and with CE high every other edge at twice that clock rate.
The last column applies the existing 1.25 margin to the passing interval
with both banks observed. All times are in ps.

| Periphery and routes | Calibrated estimate | Q[0] | Q[0] and Q[354] | With margin |
| --- | ---: | ---: | ---: | ---: |
| RVT, 18 nm | 3026 | 1700–1710 | 1700–1710 | 2137.5 |
| RVT, 36 nm | 2487 | 1495–1500 | 1495–1500 | 1875 |
| LVT with skew, 36 nm | 2129 | 1170–1180 | 1200–1210 | 1512.5 |

The first three words read 1, 0, 1 at Q[0] with every other site on that
bit programmed. The two-output check reads the complement at Q[354].
At 1200 ps the LVT deck with both outputs reached just 0.387 V on Q[0]
at the first deadline. The single-output deck started high and therefore
didn't have to switch on that read. Its 1180 ps result gives 1475 ps
with margin. Use the two-output bound when budgeting the interval.
These are focused SPICE measurements. The estimate-only Liberty path
still uses the calibrated estimate. No energy or constraint tables were
regenerated for this comparison.

Run `python scripts/rom_m3_reads.py --osdi PATH --variant lvt --reads 3
--interval 1210` and repeat with `--every 2`. Use `--single` for Q[0]
alone, `--variant baseline` for the original routes or `--variant rvt`
for wide RVT. Both wide variants passed six alternating reads on a
2000 ps clock at slow, typical and fast. Use `--reads 34 --interval 2000`
for the walk from reset. It changes the final four words to 0, 1, 0, 1
on Q[0] to distinguish a successful carry from a wrap to word zero.

At 50% duty the LVT walk passed all 34 reads from reset at SS, TT and
FF. The RVT walk passed at SS and TT. At FF the RVT check initialized
the pointer to word 30 after reset and released it before the first
clock. Words 30–33 and the coarse pointer transition passed. The full
RVT FF walk from reset was stopped before completion. In each carry
check the outputs had to be valid one clock after the carry read and
again four clocks after it, with one SAMPLE pulse per enabled read.

### Earlier sequential reads at Llama build sizes

Boat ran ngspice 45+ with BSIM-CMG 107, the geometry-based read-path model,
50% clock duty and 1 fF per observed output. A sample passed when its voltage
was within 0.2 × VDD of the expected supply rail. The programmed data alternated
between adjacent words and reversed polarity at each coarse group. This
exposes a missed carry even when the fine or way ring continues to advance.
The dual-bank cases used complementary data on the first and last outputs.
The 355-bit slices used a 2 ns clock with CE asserted on alternate rising
edges, giving 4 ns per read. The 16 × 104 and 16384 × 72 cases enabled a
read on every clock. [Physical configurations and GDS dimensions](rom.md#llama-3b-build-geometries)

| Sequential layout | Outputs sampled | Clock and read window | Boat result |
| --- | --- | --- | --- |
| 16 × 104, global precharge | `Q[0]` | 1 ns, words 0–15 then 0 and 1 | All 18 reads passed at FF, TT and SS, including wraparound. |
| 2048 × 355, mux-2, 20-stage selective precharge | `Q[0]` | 2 ns, words 0–17 | SS passed all 18 reads. At TT and FF all nine programmed zeros read high in both floorplans. |
| 2048 × 355, mux-2, 32-stage selective precharge | `Q[0]` | 2 ns, words 0–17 | TT and SS passed all 18 reads. At FF all nine programmed zeros still read high. |
| 2048 × 355, mux-2, global precharge | `Q[0]` | 2 ns, words 0–17 | All 18 reads through the first coarse carry passed at FF, TT and SS. |
| 4096 × 355, mux-4, two banks, 24-stage selective precharge | `Q[0]`, `Q[354]` | 2 ns, words 0–33 at SS and 0–2 at TT and FF | Both banks passed all 34 reads at SS. At TT and FF, `Q[0]` missed the zero at word 1 and the upper bank passed. The side-by-side layout reproduced the same miss at TT. |
| 4096 × 355, mux-4, two banks, 32-stage selective precharge | `Q[0]`, `Q[354]` | 2 ns, words 0–2 | Both banks passed at TT. At FF the lower bank again missed word 1 and the upper bank passed. |
| 16384 × 72, mux-8, two banks, global precharge | `Q[0]`, `Q[71]` | 6 ns, words 0–2 | Both banks passed at TT. The first coarse carry occurs at word 64, beyond this check. |

Except for 16 × 104, these simulations predate moving the select buffers
ahead of the `DONE` timer, which narrows each of these controllers.

On word 1 of the 2048 × 355 TT run, the 20-stage timer held `PRECH_SELN`
low for 169 ps. The selected bitline `BLL<1>` peaked at 0.004 V and `Q[0]`
stayed high at 0.70 V. At 32 stages, the pulse widened to 209 ps, the
bitline reached 0.647 V and `Q[0]` went low. With `--prech-delay 32` the
automatic inset moved from 51 to 53 CPP. The GDS kept its 96.288 × 45.733 µm
footprint and passed full-macro DRC and LVS. On the 4096 × 355 layout the
same timer selected 50 CPP, held the 97.584 × 86.611 µm footprint and passed
DRC. The 34-read TT run with the 24-stage timer reached its 90-minute
simulator limit. The completed three-read TT waveform captures the failure
on the second read.

Global precharge on the 2048 × 355 slice puts the controller at 50 CPP.
Its inset measures 96.606 × 45.760 µm, 0.39% more area than the selective
inset. It saves 3.48% against the 98.232 × 46.624 µm side-by-side layout
with the same global precharge. The global inset passed DRC and LVS.

```sh
asap7-rom --sequential --flow-through --ce-paced --array.words 2048 \
    --array.bits 355 --array.bitcell.fins 1 --array.strap-every 64 --mux 2 \
    --control-inset-cpp auto --words words.json --package out --drc --lvs
```
