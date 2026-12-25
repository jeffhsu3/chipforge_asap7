# 8T 1R1W SRAM

`chipforge_asap7.sram1r1w` compiles a one-read, one-write SRAM macro,
structured like GT2N's rd8t macro (`chipforge_gt2n/sram/rd8t_*`). Its cell
is the ASAP7 8T cell `sram_cell_8t`, a true dual-port cell of 108 x 594 nm.
Port A of the cell is the write port and port B is the read port.

It draws the cells (`cells.py`), one data bit's column of them (`column.py`),
the periphery as a netlist and as layout (`periphery.py`, `strips.py`,
`band.py`, `control_end.py`), the macro tile (`macro.py`), its views for a flow
(`views.py`), and a provider for chipforge core's 1R1W contract
(`chipforge_backend/sram1r1w.py`).

```
write IO | edge cap | array: N wordlines x 4 mux rows, a tap every gcd(N,16) | read IO
(port A, mirrored)                                                             (port B)
```

## Commands

| command | module | what it does |
|---|---|---|
| `asap7 sram 1r1w --wordlines 32 --bits 16 --output-dir out` | `views` | draws the macro and writes its views (`write_views(spec, out)`) |
| `asap7 sram macro-bench --wordlines 32 --bits 2` | `macro_bench` | ngspice transient on `macro_cdl`; `--hold` runs `run_hold_bench` |
| `asap7 sram column-bench --wordlines 32` | `column_bench` | ngspice transient on one column's CDL |
| `asap7 sram 1r1w-characterize --wordlines 32 --bits 28` | `characterize` | reduced-netlist SPICE characterization into a timing report |

A drawn macro has 8 to 256 wordlines (`32` to `1024` words, `MACRO_WORDS`)
of 2 to 32 bits through 128 words, or 2 to 64 bits at 256 to 1024 words
(`MAX_BITS_BY_WORDS`). The benches take `--corners` (`typical`, `fast`,
`slow`) and `--output-dir`.
`asap7 sram 1r1w` also takes `--characterize`, which runs the reduced-netlist
characterizer first and writes `<name>_timing.json` (with `--corners`,
`--wire-model rc|bench` and `--characterize-jobs`), or `--timing <report>`, a
saved `chipforge_asap7.sram_timing.v1` report. Without either, the Liberty
is estimated (see [Pins and views](#pins-and-views)).

The characterizer's benches were set on macros of 128 words. A deeper or
wider macro's access, write pulse and precharge take longer, so each bench
stretches its periods, stop times and search limits by `_bench_stretch`:
how many times longer the macro's analytical minimum period
(`views.analytical_min_period_ps`) is than 128x28's, at least 1. That is
1.3 to 1.7 at 512 words and 2.0 to 2.6 at 1024 words; macros of 128 words
up to 28 bits keep the old benches. The analytical period overstates deep
macros' (the Liberty takes theirs from this characterizer, see
[Past 128 words](#past-128-words)), which leaves the benches the room they
were tuned with. At
1024×64, typical, the delay bench's CLK to `DOUT` (505 ps) is the same
either way. On the old 1,100 ps period the energy bench gave 7% less read
energy (1.64 pJ, not 1.77).

## Interface and timing contract

`MacroSpec(wordlines, bits)` (`periphery.py`) is a macro of `4 * wordlines`
words by `bits`, named `sram1r1w_<words>x<bits>`.

| pin | |
|---|---|
| `CLK` | the one clock; each port's access starts at its rise |
| `WEB`, `WADDR<k>`, `DIN<i>` | write enable (active low), address, data |
| `REB`, `RADDR<k>` | read enable (active low), address |
| `DOUT<i>` | the word read; held until the next read |
| `VDD`, `VSS` | supplies |

Address bits 0 and 1 choose the mux row and the rest choose the wordline
slot. A read and a write may share a cycle, on any two addresses. When both
name the same word, the read returns X.

`WEB` and `REB` are latched on `CLK`, open while `CLK` is low. The address
and `DIN` are latched on the port's `LCK = NAND(CLKB, PN)`, with
`CLKB = NAND(CLK, WE)` and `PN` the complement of `PRECHN`. They close two
gates after `CLK` rises with the port enabled and stay closed until the
access ends. An idle port's latches stay open.

The flow's names use square brackets (`DIN[3]`); the layout and CDL keep
angle brackets.

## The cell and the column

`build_cell_library()` (`cells.py`) draws every leaf cell from nanometre
coordinates, as [`sram6t_hd`](sram_6t_hd.md) draws its own. It reads no GDS, so
a macro needs no OpenFinRAM checkout and no `OPENFINRAM_ROOT`.

| master | size, nm | where |
|---|---|---|
| `sram_cell_8t` | 108 x 594 | a row's even slots |
| `sram_cell_8t_b` | 108 x 594 | its odd slots, mirrored in x; the `WLB` landings take other M4 tracks |
| `sram_cell_8t_b_end` | 108 x 594 | the last slot of a row without taps |
| `tapcell_sram_8t` | 216 x 594 | the well and substrate tap |
| `dummy_topbot_8t_v1`, `_v2` | 108 x 594 | the edge cap of the upright rows and of the mirrored ones |
| `FILLER_cgedge_8t` | 108 x 2376 | fins and poly outside the caps, four rows of `FILLER_BLANK_8t` |

The cell uses SRAM-Vt devices: two-fin pull-downs, one-fin pull-ups, and
two-fin access transistors on both ports. It is the published ASAP7 6T cell
`sram_cell_6t_122` with a port-B access transistor added below it and above it.
Its boundary runs from y = -162 to 432 nm, with the 6T cell at 0 to 270:

| metal | tracks (centre, nm) |
|---|---|
| M2 | `VSS` 36, `BLAN` 83.5, `VDD` 135, `BLA` 186.5, `VSS` 234 |
| M3 | `WLA` at x = 54 |
| M4 | `BLBN` -36, `BLB` 348, and the `WLB` landings: -132 and 396, or 12 and 300 in `_b` |
| M5 | `WLB` at x = 60 |

The cells were OpenFinRAM's generated GDS until 2026-12-24. Drawing them here
moved no shape, so the timing, DRC and LVS results below still hold.
`tests/test_sram1r1w.py` pins each master's geometry (`CELL_DIGESTS`, taken from
OpenFinRAM's), and checks its grids and its extracted circuit. A change that
moves a digest needs the macros characterized again.

`build_array(library, cells, wordlines)` tiles the cell as OpenFinRAM does:
one cell per wordline, 108 nm apart, along each row's bitlines (`BLA`/`BLAN`,
`BLB`/`BLBN`). Four rows form one bit's 4:1 group, 2376 nm tall. A two-slot
tap goes after every `gcd(wordlines, 16)` cells.

Each port's IO is an `IoColumnSpec` (`verification.sram.io_block_specs`)
whose `role` keeps only what the port needs. Port A uses M2 bitlines, at the
left; port B uses M4 bitlines, at the right.

| block | role | keeps | width |
|---|---|---|---|
| write (A) | `write` | 4:1 mux, precharge, write driver | 1404 nm |
| read (B) | `read` | 4:1 mux, precharge, sense amplifier (one phase), output latch | 1620 nm |

`build_column(cells, ColumnSpec(wordlines))` assembles the column as
OpenFinRAM's `build_colgrp` does. `column_netlist` is its CDL. Its pins:

| pin | |
|---|---|
| `WWL[i]`, `RWL[i]` | write and read wordline of slot `i` (M3, M5) |
| `wysel[k]`, `wyseln[k]`, `rysel[k]`, `ryseln[k]` | write and read mux select of row `k`, and complements |
| `wprechn`, `rprechn` | write and read bitline precharge, active low |
| `wrena`, `wrenan` | write driver enable, and its complement |
| `sae` | sense enable; low resets the amplifier |
| `oe`, `oeb` | output enable for `Q`, and its complement |
| `D`, `Q` | the bit written and the bit read |

### Column checks

At 32 wordlines (7128 x 2376 nm), DRC (gdscheck v0.2.1) finds only the IO
cells' known findings: `M1.S.2` (103) and `M2.S.2` (93), which the 297 nm
rows have no room for; `M4.AUX.1/2` (25), the M4 grid; and 8 `GATE.S.3` on
the column's open edges, which a macro's end rows close. The 8T cells add only
those `GATE.S.3`, at the taps: the bitcells, the edge caps and an array without
taps are clean on their own.

Whole columns match their CDL in LVS at 4 wordlines (12 s, in
`tests/test_sram1r1w.py`) and 8 wordlines (4 min). KLayout's compare slows
steeply with identical cells: 32 wordlines reaches the 1-hour timeout.

The column bench drives the controls directly on a 2 ns cycle, with `sae`
300 ps after the wordlines. It writes and reads both values, writes and
reads two words on one wordline in one cycle, and checks every untargeted
cell throughout.

| corner | write, WWL to flip | SAE to Q | bitline swing at SAE | worst hold margin |
|---|---|---|---|---|
| typical (TT, 0.70 V, 25 C) | 47–51 ps | 40–45 ps | 718 mV | 530 mV |
| fast (FF, 0.77 V, −40 C) | 37–39 ps | 32–36 ps | 788 mV | 566 mV |
| slow (SS, 0.63 V, 125 C) | 63–69 ps | 53–59 ps | 640 mV | 484 mV |

The hold margin is `q - qb`, signed by the stored value. The worst case is a
cell read in the cycle that also writes its wordline, so a read and a write
may share a wordline.

## The periphery

### Floorplan: two mirrored half words

Bits `[0, h)` sit above a centre band and bits `[h, bits)` below it, with
`h = ceil(bits / 2)`. Each half has its own wordline strips (`WWLU`/`RWLU`
and `WWLL`/`RWLL`), so each driver sees half the word's load. Everything
else is in the centre band, once for both halves:

```
── upper half: columns of bits [0, h) ──
   WWLU / RWLU strips
   PS rank: one gate per slice, shared by both halves
   RWLL / WWLL strips (mirrored)
── lower half: columns of bits [h, bits) ──
```

### Controllers and replica

Per port, the band holds an enable latch on `CLK`, a controller
(`control_row`), the access latches on `LCK`, and a select row. The
controller is the NOR ROM's edge-triggered controller
(`chipforge_asap7.devices.rom_control`), with the port's clock gate as its
first gate and no reset. It latches a request at the rise, raises three
phases in order, and lowers them in reverse once its `DONE` falls:

| controller output | write port | read port |
|---|---|---|
| `PRECHN` | `wprechn`: bitline precharge off | `rprechn`: bitline precharge off |
| `EVAL` | `wrena`: write driver on (`wrenan` is its `EVB` node) | `REN`: read wordline enable |
| `SAMPLE` | `WEN`: write wordline enable | `sae`: sense, once `READY` is high |
| `READY` | none | the replica bitline, inverted |
| `DONE` delay | `write_delay`: the write pulse | `read_delay`: how long `sae` stays high |

`write_delay` defaults to 19 inverters through 16 bits, 27 through 20, 39
through 28, 47 through 32, and 83 past 32 bits (with floors of 45, 65, and 95
inverters at 256 wordlines); `read_delay` defaults to 7 inverters through 12
bits, 9 through 28, 11 through 32, and 51 past 32 bits. Past 32 bits
(`WIDE_WORDLINE_BITS`), `control_fingers` increases to 12, both controllers
use `WIDE_CTRL_CHAIN = (3, 8, 24)` on `PRECHN` (and write `EVAL`), and `PN`
uses `WIDE_PN_FINGERS = 4`. A write turns its wordline off before its
driver, and its driver off before the precharge. The output latch takes the
word at `sae` and holds it until the next read.

A read's sense is timed by a replica column (`MacroSpec.replica_column`) at
the foot of the upper half, on its real wordlines. Every cell in its row 0
has `QB` tied to VDD and reads 0 onto `RBLR`. Whatever word a read selects,
one replica cell is on its wordline, so `sae` fires once a real bitline has
fallen about as far, near `VDD / 2`.

### Decode

From the latched address bit `AL<k>` and its complement `ALN<k>` (the
latch's own `Y` node), each port makes:
- `ysel[k]` and `yseln[k]`, from bits 0 and 1: `NAND2 -> INV -> INV`;
- `B[j] = EN . a2 . a3`: a `NAND3`, then an odd chain of inverters that
  tapers up by at most 4 per stage. `EN` is `WEN` or `REN`;
- `PS[s]`, one AND of the remaining bits per slice: up to three bits
  directly, past three in groups of two or three that the select row
  predecodes;
- in each half's strip, `WL[4s + j] = PS[s] . B[j]`.

The enable is on the four `B` lines, so the `PS` lines are static through an
access. A slow `PS` line adds to the address setup, not to the access.

Every gate is sized for its load. A wordline's load is 0.181 fF per cell,
wire included (OpenFinRAM's figure), or `0.207 fF` per cell past 32 bits where
`WWL` (`WLA`) widens to a `36 nm` M3 strap (`WIDE_WORDLINE_FF_PER_CELL`),
times `4 * h` cells. `size_decoder` sizes the slices for it, with at most 12
active fins per slice device.

`macro_cdl(spec, cells)` is the macro's netlist: flat outside the columns,
one transistor per device, and one `column_netlist` instance per bit.

### Gate rows

`GateRowSpec` (`chipforge_asap7.devices.gate_row`) generalises the NOR ROM's
controller row to any set of gates (`inv`, `nand2`, `nor2`, `nand3`,
`nor3`). Each gate is one diffusion island with a gap column after it, its
inputs poly stripes and its output an M3 column. Every net with two or more
terminals gets an M2 track, in seven levels 36 nm apart. A track is at least
40 nm long, and a one-terminal net has no track: a short stub fails
`M2.S.2` against the next level, 36 nm away.

### Wordline strips

`build_strip_pair(cells, column, slice)` (`strips.py`) lays out both ports'
drivers as OpenFinRAM's `build_wordline_strips` does: two strips on a shared
VSS rail, below the column stack, one slice per four wordlines on the
array's 108 nm pitch.

```
── column stack: WWL[i] on M3, RWL[i] on M5 ──
   port A strip: drivers, then NANDs       WWL on M3 straight up
══ shared VSS rail ══
   port B strip, flipped: NANDs, then drivers
   RWL: V3 + V4 on the driver's output, M5 straight up
```

The pair takes its decode from its bottom edge: `B[j]` on M4 rails to pins
`B_A[j]` and `B_B[j]` at the right end, and each slice's `SEL_B[k]` (M3)
and `SEL_A[k]` (M5).

Rules:
- Each strip has one tap past a filler beyond the array's left end through 128
  wordlines (`28 um`), and two taps at 256 wordlines (`56 um`, split into
  `wl_strip_a_*` / `wl_strip_b_*` halves with Port A's overhanging right-end
  tap aligned `+13.5 nm` onto the IO top rail); a tap beside a slice or under
  the array breaks DRC (`ACTIVE.LUP.1` allows 30 um to a tap).
- Every M4 and M5 shape is on a routing track (`M4.AUX.2`, `M5.AUX.2`): 12 nm
  past a multiple of 48 nm, in the column's frame.

### The `PS` rank and the wordline core

`build_wordline_core(spec, cells)` (`band.py`) is the middle of the macro:

```
── upper half's columns ──
   upper strip pair (bottom edge: the slice's top rail)
   write rank row: NAND3, gap, INV per slice; a tap at the right end
   read rank row: the same, sharing the other rail with the write row
   lower strip pair, mirrored
── lower half's columns, mirrored ──
```

Each rank row is a `GateRowSpec` with its gates placed (`at`) under their
slices, 8 gate columns a slice (`left_tap=True`, left edge aligned to the
strip pair). The read row's `PS` runs on M3 into both pairs' `SEL_B`; the
write row's goes up to the slice's `SEL_A` M5 track. The literals come in on
M2 from each row's right edge (`GateRowSpec.right`). `RANK_BITS` spans two to
six upper address bits (`8..256` wordlines, `32..1024` words): direct decode
at 8 wordlines, two groups at 16–128 wordlines, and three `(2, 2, 2)`
predecoded groups at 256 wordlines (12 lines, 13 M2 levels). Other sizes
raise `NotImplementedError`.

Rules:
- `MacroSpec.slice` gives the driver an even number of rows
  (`periphery.even_driver_rows`), so the band's edge rail is always VSS. A
  VDD edge shorts VDD to VSS on M1 at every seam with the stacks.
- `rank_bands(P)` and `band_foot(P)` size and place the band from the
  pair's height P so that both halves' M4 stay on the same tracks.
- A rank gate's supply contact must not land under one of the pair's M1
  stubs (`V0.M1.AUX.3`), so each NAND3 takes the first of four placements
  that fits.
- Each rank row ends in a 2 CPP tap (`GateRowSpec(tap=True)`), or it fails
  `ACTIVE.LUP.1`.

### Periphery checks

Each port's gate and latch rows are DRC clean when terminated and match
their netlists. The
wordline core (32x2) and the strips (32 wordlines) match in LVS and add no
DRC finding beside a column. `test_each_decoder_selects_one_row_and_one_wordline`
checks each port's decode at 8 to 256 wordlines: one `ysel`, one wordline in
each half, and none without the enable.

## The macro tile

`build_macro(spec, cells)` (`macro.py`) stacks each half's columns on the
centre band (`centre.build_centre_band`): the upper half's stand on it, and
the lower half's hang from it, turned over.

```
── upper stack: bits [0, h), column 0 on the band ──     DOUT<i> -> right edge (M4)
── centre band: strip pairs, rank rows, control end ──   inputs  -> right edge (M4)
── lower stack, turned over ──                           DOUT<i> -> right edge (M4)
   VSS, VDD M5 straps at each side, the macro's full height
```

### The control end

The control end (`control_end.py`) stands left of the strips. It holds the
latches, both controllers, the literal row and both select rows, as
`periphery.macro_devices` does, and is routed by the 6T's router
(`sram6t.control_end.route_control_end`). Its rows run bottom to top: the
lower half's `DIN` latches, the enable latches, the address latches, the
gate rows, and the upper half's `DIN` latches.

Rules:
- Two latch rows on different clocks never stand back to back: their clock
  M3 would meet.
- With `partial` risers, the router keeps two risers off adjacent tracks
  when one ends going down in the channel where the other starts going up
  (`M5.S.3`).
- Each column line leaves the band on M5 over its IO block, and an upper and
  a lower `DL` share a track. Past 32 bits (`WIDE_WORDLINE_BITS`), `wprechn`
  uses two M5 tracks (`wprechn_m5_tracks`), `DL<0..31>` take the 16 write-IO
  tracks, and overflow `DL<i>` lines route vertically on free M5 tracks over
  the internal array taps before jogging on M4 (`256..1024` words leave enough
  tap-column M5 tracks for up to `MAX_BITS = 64`; `32..128` words cap at
  `32` bits in `MAX_BITS_BY_WORDS`).
- The input pins are two M4 tracks (96 nm) apart
  (`control_end.INPUT_PIN_PITCH`), or their V4s and M5 break DRC. This makes
  the band 0.9 µm taller at 128x16 and 1.3 µm at 128x28.
- Past `RANK_BITS` the read select rows, the controller and literal rows,
  and the write select rows are packed apart, and each pack is told the
  others' inputs. A net made in one pack and taken in another (`WALN<k>`,
  `RALN<k>`, `WEN`, `REN`) must leave its row on an output pin, or the
  select rows' pins for it are wired to nothing. The router counts a net as
  driven only where a row's pin carries it, so such a net fails the build
  ("nets with no driver").

### The column stacks

`build_stack` (`stack.py`) stands a half's columns one on another, every
column the same way up. Each IO control is an M5 line up the stack, dropping
into each column's pin through an M4 jog. Each `DL<i>` drops into its own
column's `D`, and `Q` leaves on M4 to the right edge as `DOUT<i>`. `oe` and
`oeb` are tied to the supplies, so the output latch is transparent while it
reads.

The jogs are packed on M4 tracks by `sram6t.jogs.pack_on_tracks`. A column
is 49.5 tracks tall, so stacked columns alternate between two M4 phases
(`ColumnSpec.m4_track`, `IoColumnSpec.m4_grid`).

Past 32 bits `rprechn` takes three M5 lines up each stack
(`MacroSpec.rprechn_m5_tracks`). With one line, the read precharge let go of
the far column too late. At 256×64, fast corner, it released there 319 ps
after `CLK`, against 60 ps at the near column, and `sae` had fired at 261 ps.
The far bitline was still held high, and its sense amplifier saw a 62 mV
split. On the reduced RC bench with roadmap wires a second line releases it
at 203 ps, for a 407 mV split; a third gains only 30 mV more there, because
the far read wordline's own 42 ps lag then sets the limit.

With maximum wires the precharge still sets it at two lines: they let go of
the far column at 256 ps, 72 ps after its wordline rose and 29 ps before
`sae`, for a 216 mV split (one line: 39 mV). Three let go of it at 204 ps,
20 ps after its wordline, for 377 mV. Reads that every other cell on the
bitlines leaks against (2 ns, maximum wires, fast corner at −40 and 125 °C)
split the far column by at least 311 mV at 256×64, 304 at 512×64
and 312 at 1024×64 with three lines; two lines gave 147, 205 and 274,
and one 44 to 88. Every read and write was right. The lines cost every read
a little: the read controller raises `EVAL` only once `PRECHN` is high at
its output, which now drives three lines, so the third adds 6.5 ps to CLK
to `DOUT` at slow (about 1%), 2.5 at typical and 1.2 at fast.

Past 512 words the band has no M5 track to spare for a second riser: its
predecode lines fill them. Those lines stay in the band, so their tracks are
free in the stacks. The band hands over one `rprechn` riser, and
`macro._rprechn_parallel` puts the other two lines on the nearest free
tracks, at least two tracks from it and from each other, since the drop in
each column puts a V4 on every line (`V4.S.2`). The lines start below the
first column's drop, clear of the band, and every column's drop joins them to
the riser's line.

### Supplies

Four M5 straps run the macro's full height, VSS outside VDD at each side
(`sram6t.supply.straps`), as pins `VDD` and `VSS`. The band's M1 rails run on
to M3 straps under them (`sram6t.supply.tie_band`). Each column ties its IO
blocks' M3 supply straps to the M5 straps with short M4 ties, except the
left `VSS` strap, which is too near the edge for a V3's M4 pad.

The outer M1 VSS rail extends 13.5 nm beyond the placement boundary.
At an interior seam the adjacent column supplies its contact. Each stack
now finishes the last rail with a V1/M2/V2 landing on the right M3 strap.
Without these contacts the two outside rails were separate metal roots.

### Pins and views

| pin | layer | where |
|---|---|---|
| `CLK`, `WEB`, `WADDR<k>`, `DIN<i>`, `REB`, `RADDR<k>` | M4 | the band's right edge, two tracks apart |
| `DOUT<i>` | M4 | the right edge, by its column |
| `VDD`, `VSS` | M5 | two straps each, full height |

`write_views(spec, out)` writes `<name>.gds`, `.cdl`, `.lef`, `.v`,
`_{tt,ff,ss}.lib` and `manifest.json` (and `<name>_timing.json` with
`--characterize`).
- The LEF's signal pins are the last 24 nm of each M4 bar at the right edge
  (`PIN_DEPTH`), as fakeram7's are, so the router cannot end wires inside the
  macro. M1–M4 are blocked over the whole footprint and M5 where it is
  drawn, so M6 and up route over it.
- The Verilog is a behavioural model; a same-word read returns X.
- Without a timing report, `estimate_timing` uses the [RC runs](#macro-timing)
  for delay and energy and the [RC bench's latch hold](#access-latch-hold)
  for the `WADDR`, `RADDR` and `DIN` hold. Setup starts from a 30 ps
  estimate (`SETUP`), and the pin capacitances are estimated from the gates
  each pin drives and its M4 wire.

### Tile checks

- **DRC** at 128x4, 64x20 and 128x28 (`tests/test_sram1r1w.py`), and by
  hand at 64x2 and 128x16, finds only the IO cells' `M1.S.2` and `M2.S.2`.
- **LVS**: `test_the_macro_matches_its_netlist` matches the whole macro at
  64x2 (the smallest the rank lays out) in about 12 s, with the columns
  compared by their pins (`blank_circuits`) and the replica column on its
  own. The test's GDS copy adds a GCUT over each gate piece at a column's top
  and bottom edges, so stacked columns' dummy gates do not become pins.
- The Liberty times every pin in OpenSTA, and the model returns X on a
  same-word read in Icarus.

## Macro timing

The decoder uses stage effort 5 to reduce strip height. Keep the original
wordline pitch, precharge gates, B taper and two-row drivers. A single SAE
riser at 64×28 failed the fast maximum-wire read. At 16 bits the original
seven-stage read delay left under 16 ps at the far end, so nine stages
start above 12 bits. The write path uses 19 stages through 16 bits, 27
through 20 and 39 above. At 64×28, FF with maximum wires, the far cell
held its old one when writing zero with 27 stages. With 39 it flips with
47 ps to spare. Checking the stored word matters because a cell that never
flips contributes no crossing to the minimum write margin.

The two-cycle simultaneous read/write stimulus in
`test_default_28_bit_rc_passes_reads_and_writes_all_three_corners` also
passed at both depths and all five wire/device combinations. It writes
both polarities in the last slot. At FF with maximum wires the SAE peak
was 79% of supply and the far write margins were 44 and 47 ps.

At 64×28 a full-height internal bus may have no free M5 track. In that
case route it over the span of its pins, allowing disjoint spans to reuse
the same track.

[The comparison](sram_wire_results.md) lists results by depth and width.
`views._RUNS` records CLK to DOUT and separate read, write and concurrent
energy from RC transients at both depths. Read energy can exceed write
energy because reads discharge the read port and drive the outputs.
The Liberty interpolates within a depth and uses the same 1.25 delay
margin as the split macro; past 128 words it follows the characterizer
(below). Pin loads, setup, slew, leakage and idle energy remain estimates,
as does the minimum period up to 128 words; the hold is fitted to the RC
bench (below).

The 64-bit runs were made with one `rprechn` line. They now carry what
three lines changed on the characterizer's benches at 64 and 128 words: 4 ps
more CLK to `DOUT` at typical, 11 at slow and about the same at fast, and at
fast a quarter less read energy. With one line, precharge and the read stack
fought in the far columns.

### Past 128 words

Until 2026-12-16 the Liberty carried the 64- and 128-word runs to deeper
macros along their slope, plus a wire term that grew with the square of the
wordlines past 32. At 1024 words that put CLK to `DOUT` 29 to 45% over the
characterizer's, and the minimum period 1.7 to 2.2 times over its search:
2,065 ps at 1024×64, slow, against a 959 ps search (1,199 ps with the
margin).

Past 128 words the Liberty now follows the characterizer
(`characterize.characterize_corner`, [roadmap wires](verification.md#process-stack)). It ran at 1024 words
for 2, 32 and 64 bits, and its delay and energy benches ran at 128 and 512
words for the same widths:
- CLK to `DOUT` and the read, write and simultaneous energies are the
  128-word run (`_RUNS`) plus what the characterizer's benches gained from
  128 words (`_DEPTH_RUNS`). The gain is linear in wordlines between 128,
  512 and 1024 words, and in bits between the three widths. Only the gain
  is taken: the benches use another stimulus, and at 128 words `_RUNS`'
  reads cost 10 to 27% more than theirs and its writes 3 to 10% less.
- The minimum period runs from the analytical one at 128 words
  (`analytical_min_period_ps`, unchanged) to the search at 1024 words
  (`_DEPTH_PERIODS`), linear in wordlines. It is never under the searches
  at 256 and 1024 words, linear between them, so a deeper macro is never
  faster than a shallower one of the same width. Narrow macros keep part of
  the analytical period's surplus: at 512×2 the Liberty is 12 to 13% over
  the searches, at 512×64 3 to 4%.
- The minimum pulse widths stay fractions of the period: past 128 words
  they are at least 1.5 times the searches before the margin.

At 1024 words, before the margin (characterizer / Liberty / the Liberty
before 2026-12-16):

| Macro | Corner | CLK to `DOUT`, ps | Minimum period, ps | Read, write energy, pJ |
|---|---|---:|---:|---:|
| 1024×2 | ff | 291 / 293 / 423 | 346 / 346 / 748 | 0.21, 0.21 / 0.22, 0.21 / 0.30, 0.25 |
| 1024×2 | tt | 404 / 406 / 579 | 470 / 470 / 1021 | 0.15, 0.15 / 0.16, 0.15 / 0.21, 0.19 |
| 1024×2 | ss | 589 / 591 / 813 | 684 / 684 / 1443 | 0.11, 0.11 / 0.12, 0.11 / 0.16, 0.14 |
| 1024×32 | ff | 341 / 342 / 473 | 401 / 401 / 817 | 1.19, 1.13 / 1.28, 1.09 / 1.31, 1.29 |
| 1024×32 | tt | 471 / 472 / 629 | 559 / 559 / 1093 | 0.91, 0.84 / 0.98, 0.81 / 1.03, 1.01 |
| 1024×32 | ss | 694 / 695 / 894 | 835 / 835 / 1558 | 0.68, 0.60 / 0.73, 0.58 / 0.79, 0.78 |
| 1024×64 | ff | 387 / 389 / 540 | 486 / 486 / 906 | 2.30, 2.50 / 2.51, 2.44 / 2.58, 2.55 |
| 1024×64 | tt | 510 / 511 / 698 | 664 / 664 / 1188 | 1.75, 1.81 / 1.86, 1.77 / 1.89, 2.01 |
| 1024×64 | ss | 719 / 719 / 956 | 959 / 959 / 1652 | 1.26, 1.04 / 1.30, 1.02 / 1.40, 1.55 |

Checks between the anchors:
- The read probes' far `DOUT`, a separate bench, lies within 1.5% of the
  Liberty's CLK to `DOUT` at 256, 512 and 1024 words, where the old Liberty
  was 3 to 16% over at 256 and 512 words (`SRAM1R1W_DEPTH_CHECKS` in
  `tests/test_sram_liberty.py`).
- At 512 words the Liberty's period is 3 to 13% over the searches, typical
  and slow.
- The characterizer at 256 words (256×64 typical, 256×32 fast) lies
  within 0.6% of the line through 128 and 512 words on CLK to `DOUT`, and
  within 4.4% on energy.

With the margin, the 1024-word macros' slow periods are 855 to 1,199 ps,
inside a 500 MHz clock. Searched with maximum wires at slow, 1024×2 and
×32 need 689 and 824 ps, and 1024×64 with one `rprechn` line 947 ps, all
inside the roadmap-wire Liberty's margin.

### Access latch hold

`WADDR` and `DIN` latch on the write port's `LCK`, and `RADDR` on the read
port's. Each holds until its `LCK` has shut the latches. Until 2026-12-15
the Liberty took every macro's hold from `run_hold_bench` at 128×28, which
has no wires: `WADDR` and `DIN` 15, 10 and 25 ps at tt, ff and ss, and
`RADDR` 10, 5 and 20. On the reduced RC bench
(`characterize.measure_setup_hold`, wire model `rc`), the `CLK` bar, the
controller's wires and the `LCK` bus delay `LCK`, and more so as the control
end widens with depth. Raw ps, from 5 ps search steps:

| macro | corner | `WEB`, `REB` | `WADDR` | `RADDR` | `DIN` |
|---|---|---|---|---|---|
| 128×28 | ff / tt / ss | 1.2 / 1.2 / 1.2 | 20.8 / 26.4 / 34.8 | 15.2 / 20.8 / 26.4 | 23.6 / 26.4 / 37.6 |
| 512×64 | ff / tt / ss | 9.6 / 6.8 / 6.8 | 34.5 / 37.2 / 51.7 | 25.8 / 28.6 / 39.3 | 34.5 / 41.4 / 51.7 |
| 1024×64 | ff / tt / ss | 15.2 / 12.4 / 12.4 | 44.9 / 50.5 / 64.4 | 34.3 / 42.8 / 47.9 | 44.9 / 50.5 / 63.9 |

`tests/test_sram_liberty.py` (`SRAM1R1W_HOLD_RUNS`) lists all 20 runs, from
64×4 to 1024×64. `latch_hold_ps` adds three parts:
- 128×28's hold (`_LATCH_HOLD_PS`).
- How much later the macro's `LCK` arrives (`latch_clock_delay_ps`): 0.6 ps
  per µm of `CLK` bar past 128×28's, and, for a narrow deep macro, its small
  `LCK` NAND on a long bus (`_LATCH_DRIVE_PS`). These are fitted, within
  about 1 ps, to `LCK` in one-cycle runs from 64×4 to 1024×64. A smaller
  macro's `LCK` arrives at most a few ps sooner, so it keeps 128×28's hold.
- From 256 words, where the control end predecodes the upper address bits,
  the most any run held beyond that (`_PREDECODED_HOLD_PS`): 4.9 ps for the
  write port at tt, 7.2 at ss.

So every run is bounded before the 1.25 margin. At 1024×64 the Liberty's
`WADDR` hold is 56, 66 and 81 ps at ff, tt and ss, where it was 13, 20 and
34. `WEB` and `REB` latch on `CLK` itself and held at most 15 ps, within
their 20 ps estimate (`ENABLE_HOLD`). The bench's `LCK` bus at 1024×64 is
100 µm of M4. The drawn `wlck` is about 73 µm of M1 to M5, 32 µm of it M2.

## The chipforge backend

chipforge core's 1R1W contract (`chipforge.memory.two_port`) is one write
port and one read port on one clock. `we`, `wr_adr` and `dat_w` write at the
rising edge. `re` and `rd_adr` read at the same edge, and `dat_r` shows the
word after it (`read_latency = 1`) and holds it until the next read. A read
of the word written at the same edge is undefined.

Importing `chipforge_asap7` with that chipforge registers the `"asap7"`
provider, so `get_two_port_provider("asap7").create_1r1w_sram(depth, bits)`
returns a grid of these macros (`plan`):
- each macro holds `32`, `64`, `128`, `256`, `512` or `1024` words
  (`MACRO_WORDS`), at most `max_words` (the provider's and `plan`'s, default
  `DEFAULT_MAX_WORDS` = 1024). At ss the 1024-word macros' Liberty period is
  855 to 1,199 ps and the 512-word ones' 781 to 1,076 ps (see
  [Past 128 words](#past-128-words)), so a smaller `max_words` buys a faster
  clock for about 10% more area per bit (0.109 against 0.099 µm² at 64 bits);
- per-depth widths cap at `MAX_BITS_BY_WORDS` (`32` bits through 128 words and
  `64` bits from 256 to 1024 words); wider words split evenly into minimum
  slices (for example, a Llama-3.2-3B / Llama-3.1-8B KV head `1024x128` plans
  as `1 bank` of two `sram1r1w_1024x64` slices, or `2 banks` of two
  `sram1r1w_512x64` with `max_words=512`, while `512x64`, `1024x32` and
  `1024x64` fit in single macros);
- deeper memories are banks of the deepest macro allowed, picked by the high
  address bits through `WEB` or `REB`; `dat_r` takes the bank of the last
  read;
- a one-bit memory uses a two-bit macro.

Elaboration only names the macros (`macro_names`). `macro_views(name)` draws
one and writes its views under `rom_macros_dir() / "asap7_sram1r1w"` the
first time. The provider owns its macro names for core's flow (`owns_macro`,
`macro_collateral`).

Core's `scripts/synthesis/macros/synthesize_1r1w_sram.py --backend asap7
--depth 128 --bits 16` places and routes one memory between registers. At
128x16 it closes timing (closure mode, 2 ns) with no detailed-routing DRC
errors: setup slack 1.54 ns, hold slack 17 ps after repair (130 hold
buffers). Before repair, the 32 register-to-macro paths miss hold by 35 to
52 ps, mostly the flow's 50 ps hold uncertainty. The bench's inputs have a
minimum input delay of 150 ps (`--input-min-delay-ns`), standing for a flop
on the same clock tree. Explore mode skips hold repair. The flow needs
Yosys 0.55; 0.69 dropped `abc -fast`.

`tests/test_sram1r1w_backend.py` checks the grid with core's
`check_two_port` and in Icarus against a reference memory.

## Next

- Characterise the Liberty from the drawn macro's extraction (as the 6T's
  `sram6t/extraction.py`), for its setup, hold, pin loads and `CLK` to
  `DOUT`.
- A chipforge consumer of `create_1r1w_sram`.
- Redraw the IO cells on taller rows for gdscheck v0.2.1's `M1.S.2`/`M2.S.2`.
