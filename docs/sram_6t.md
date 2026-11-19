# 6T SRAM: split arrays and a sense spine

`chipforge_asap7.sram6t` is the start of a 6T 1RW SRAM compiler structured
like chipforge_gt2n's clocked 6T macro (`chipforge_gt2n/sram/spec.py`,
`array_layout="split"`). Its cell is the ASAP7 academic 6T cell
`sram_cell_6t_122` (108 x 270 nm), as OpenFinRAM's released bank
(`tech/gds/srambank_32b_boundary_2.gds`) draws it. Like GT2N's cell, it runs
BL/BLN across the row on M2 and the wordline up the column on M3. So the
column IO can sit in the middle of the bitlines, as GT2N's does:

```
edge | cap | left array ... dummy tap | IO spine | tap dummy ... right array | cap | edge
             WL[k]                       (shared)                WL_R[k]
```

OpenFinRAM's own 6T macro puts the IO at one end of the bitlines. Here one
data bit's word slots are split between two half arrays that face one shared
sense amplifier, write driver and output latch. Each half's bitlines are half
as long as one array's of the same depth.

The first milestone is one data bit's column, DRC checked, LVS checked and
simulated. The second adds the decode, the controller and the wordline driver
strips: the macro's netlist is simulated whole, and the strips are drawn and
checked under a column. The centered macro's layout (GT2N's two mirrored half
words around one address and control band) comes next.

## The spine

`devices/io_column_270_split.py`, `SplitIoColumnSpec`. The left half is
`SidewaysIoColumnSpec`'s compact 4:1 block as it stands: a leaf column, a
supply gap, the sense amplifier over the write driver, a tap column and the
output latch. The right half is a second leaf column, mirrored in x, with its
own supply gap past the latch. The two leaf columns share `SA`/`SAN`: the
compact block's `SA` line (M4, y = 461 nm) and upper `SAN` line (y = 509 nm)
carry on rightwards to the mirrored column's tracks. `SAN` runs two M4 grid
steps past `SA`'s end, as on the left; one step left an M4.S.4 finding.

The right column's pins carry `_R` (`BL_R[i]`, `YSEL_R[i]`, `PRECHN_R`), as
`IoColumnSpec`'s two-sided block names them. `io_column_pins` and
`block_devices` therefore describe it unchanged. The block is 2754 nm wide,
against 1998 for the one-sided block, and 1080 nm tall. Only the compact 4:1
block is two-sided so far.

A cycle accesses one side. The other side keeps its precharge on and its
selects off, so its bitlines never reach the sense lines.

## The column

`sram6t/array.py` ports OpenFinRAM's 6T tile (`generate_asap7_6t_iocolumn.py`)
without its IO:
- a row is `wordlines` cells, alternate ones mirrored, then the row's dummy
  and tap;
- four rows (alternate ones mirrored in y) and their column caps make a half;
- the edge filler stands left of the caps;
- dummy end rows close the half below and above.

`sram6t/column.py` places a half, the spine, and the half again mirrored in x.
Each half's bitlines cross its dummy and tap on M2 straps into the spine.

Logical word `a` of `2 x wordlines x 4`:
- side: `a // (4 * wordlines)`;
- word slot: `(a // 4) % wordlines`;
- mux row: `a % 4`.

`load_cells` refuses any bank file whose SHA-256 is not the recorded one.

| Word slots a side | Words | Column (um) | Area / bit |
|---|---|---|---|
| 4 | 32 | 4.482 x 1.728 | 0.242 um^2 |
| 16 | 128 | 7.074 x 1.728 | 0.0955 um^2 |

In the 1.728 um height, 1.080 um is the four rows. The rest is the dummy end
rows, which a stack of columns needs only at its two ends.

## Checks

- **DRC (gdscheck).** It finds nothing beyond OpenFinRAM's one-sided 6T tile's
  own findings, once for each half:
  - FIN.S.1 at the leaves standing alone;
  - M4.AUX with no M4 grid given;
  - M2.S.4 at the leaves' supply gap;
  - SRAM.LISD.S.4 at the cap;
  - one M1.S.4 and one V0.M1.AUX.3 in the logic.

  `colgrp_x4x4_6t` and `colgrp_x32x4_6t` show the same set.
- **LVS (KLayout, hierarchical).** It matches at 4 and 16 word slots a side
  (3.6 s). The reference includes the released cells' own devices:
  - each column cap row: an off two-fin nFET on BLN and two tied fills;
  - each row's dummy: an off pass gate on BLN, and a pull-down and pull-up
    tied on.

  With its dummy end rows, the reference adds one `end_row_6t_x{w}` per half
  and end (`column.end_row_netlist`), as KLayout extracts the row:
  - a two-fin nFET on each wordline, both ends on VSS;
  - `6w + 12` fins of nFET with every terminal on VSS;
  - `2w + 3` fins of pFET gated, sourced and drained by VSS.

  These counts were measured at 4, 8 and 16 word slots, top and bottom alike.
  The column matches with both end rows at 4 and 16.
- **Bench.** `python -m chipforge_asap7.sram6t.column_bench --wordlines 8`
  simulates the column's own CDL (the LVS reference) in ngspice with lumped
  bitline wire (0.2 fF/um). It writes and reads both values on both sides, and
  after each write it reads the twin cell (same word slot and row, other side).
  It also checks every unaddressed cell's hold margin throughout.

  Its solver options are the 1R1W macro bench's (`chgtol=1e-16 trtol=3`).
  With the defaults, ngspice's step collapsed when the output latch flipped
  (typical, 14.7 ns). The bench now raises when a run stops early, instead
  of reading the last sample.

At 8 word slots a side, 2 ns cycle, wordline 300 ps before sense:

| Corner | Result | Least hold margin | Write (WL rise to cell flip) | SAE to Q | Bitline split at SAE |
|---|---|---|---|---|---|
| typical | pass | 587 mV | 38 ps | 48 ps | 718 mV |
| slow | pass | 533 mV | 49–50 ps | 58–63 ps | 642 mV |
| fast | pass | 635 mV | 31 ps | 38 ps | 788 mV |

The bench gives the wordline 300 ps before sensing, so the bitlines are near
full swing at SAE; it does not yet search for the shortest sense delay.

## Decode and control

`sram6t/periphery.py` is the macro's netlist: `MacroSpec(wordlines, bits)`,
`2 x wordlines x 4` words, one split column per data bit. It follows the 1R1W
macro's periphery (`sram1r1w/periphery.py`) with one port. Pins: `CLK`, `CEB`,
`WEB`, `ADDR<k>`, `DIN<i>`, `DOUT<i>`.

- **Enable latch.** One address latch on `CLK` holds `CEB` while CLK is high.
- **Controller.** The NOR ROM's edge controller, as the 1R1W read port uses
  it. CLK's rise with `CE` latches a request. `PRECHN` rises (precharge off),
  then `WLEN` (the wordline enable). Once the replica bitline falls, `SAMPLE`
  rises, and `DONE`, `done_delay` inverters later, ends the request.
- **Mode gates.** `wrena = WLEN . WE` (and `wrenan`): a write drives its
  bitlines for the whole wordline pulse. `SAE = SAMPLE . RE`: a read senses
  once.
- **Address, `WEB` and `DIN` latches** on `PRECHN`, held through the access.
- **Literal inverters.** `CE`, `WE` and each `ALN<k>` are inverters on the
  latches' `Q`. The latch row's layout has no pin on its internal complement
  node, so the netlist no longer uses it. The macro bench gives the same
  timing as before (typical 1 ns: 214 ps; slow 1 ns: 300 ps).
- **Decode.** From the latched address, with the side as its top bit:
  - `YSEL[r]` and `YSEL_R[r]`: bits 0 and 1 and the side. The other side's
    selects stay off.
  - `B[j] = WLEN . a2 . a3`, shared by both sides.
  - `PS[v]`: the upper bits and the side, one line per four word slots of
    either side.
  - Each half's slices: `WL{U,L}[4s + j] = PS[s] . B[j]` on the left, and
    `WL{U,L}_R[4s + j] = PS[slices + s] . B[j]` on the right.
- **Shared precharge.** Both sides share `PRECHN`. The side not accessed has
  no wordline and no select on, so its bitlines float at the precharge.
- **Replica.** `replica_cells` cells read 0 onto a bitline loaded like one
  side's. Their wordline is loaded like a half's and driven through a slice
  from `WLEN`. `SAMPLE` waits for it.

A switch-level test settles the decode at 4 to 128 word slots a side. It
checks that the addressed side gets one select row and one wordline in each
half, the other side gets nothing, and there is no wordline without `WLEN`.

### Wordline strips

`sram6t/strips.py` puts one strip of `DriverSliceSpec` slices under each half
array, with the left one mirrored to the right. Nothing goes under the spine;
the centre band will use that room. The slices are the 1R1W macro's, on the
same 108 nm wordline pitch, drawn as its port A strip: NANDs at the bottom,
drivers on top, each output straight up on M3.

- `B[j]` and `B_R[j]` join on M4 rails along each strip, with their pins at
  its inner end, by the spine.
- `SEL[k]` and `SEL_R[k]` are each slice's own M3, carried straight down to
  the bottom edge. The NAND is the slice's bottom row, so nothing is in the
  way.

With the slice the sizing picks for a 2-bit word (a 4n2p NAND, a 2n2p
driver), a strip is 0.756 um tall; at 32 bits (6n3p, 11n11p) it is 1.188 um.
The strips match their netlist (KLayout, 2.4 s at 8 word slots a side, 2.8 s
at 32). Under a column, DRC adds only M4 grid (AUX) findings, because no grid
is given yet.

### Wordline core

`sram6t/band.py`, `build_wordline_core(spec, cells)`, is the middle of the
macro, as the 1R1W core is. The upper strips stand on the rank band, and the
lower strips hang from it, mirrored. The upper half's columns stand on the
upper strips, and the lower half's hang, mirrored, from the lower strips.

```
── upper strips: left │ (spine) │ right ─────────────
   left rank row      │
                      │   right rank row
── lower strips (mirrored) ─────────────────────────
```

- **Two rows.** The strips' bottom rail is VSS, so the band is two
  `GateRowSpec` rows, each with VSS outward, sharing a VDD rail along the
  middle. Each slice gets a `PSN` NAND and a `PS` inverter, lined up under
  it, with the inverter's output column on the slice's `SEL` x.
- **Left row.** It holds the left side's gates and runs from the left strip's
  outer end to the macro's centre.
- **Right row.** It is the same placement turned a half turn about the
  centre, with the right side's gates. The right strip is the left one
  mirrored, so its `SEL` lines and its M1 source ties fall where the left
  one's do, mirrored. Each NAND keeps its outer supply contacts off those
  ties (as the 1R1W rank does).
- **PS lines.** Each `PS` line runs on M3 the band's full height, straight into
  both halves' strips. A left line crosses the band's lower-left quarter,
  which the right row leaves empty; a right line crosses the upper-right.
- **Literals.** The address literals reach each row on M2 at its spine end.
  Until the control end is drawn they are pins of their own (the right row's
  prefixed `R_`), as are each half's and side's `B` rails (`B_U[j]`,
  `B_U_R[j]`, `B_L[j]`, `B_L_R[j]`).
- **Height.** `rank_bands` and `band_foot` (from the 1R1W core) size the rows
  (648 nm each at a 0.756 um strip) and place the band. Both halves' strips
  then keep their M4 on the tracks.

| Word slots a side x bits | Core (um) | LVS |
|---|---|---|
| 4 x 2 | 4.698 x 2.808 | match |
| 8 x 2 | 5.562 x 2.808 | match (19 s) |
| 16 x 2 | 7.290 x 2.808 | match |
| 32 x 2 | 10.746 x 2.808 | match |
| 16 x 32 | 7.290 x 4.104 | match |

With a column on the upper strips and one, mirrored, under the lower, DRC
finds nothing in the core. Every finding is one of the two columns' own tile
findings.

A row's M2 levels hold the literals of up to 32 word slots a side. At 64 the
build stops with `NotImplementedError`; a larger rank needs its literals on
other layers, as the 1R1W core does.

### Macro bench

`python -m chipforge_asap7.sram6t.macro_bench --wordlines 8 --corners typical`
simulates `macro_cdl` whole: 64 words x 2 bits. Only CLK, `CEB`, `WEB`, the
address and `DIN` are driven, and the inputs change half a period before each
rise. The cycles:
- write and read both sides;
- read a word after a write to its twin on the other side;
- read the last word and the first.

The bench checks every read's `DOUT` before the next rise, every written word,
and every cell at the end. The netlist has lumped bitline and wordline wire
(0.2 fF/um).

At typical and 2 ns, everything passes. Read path, from CLK's rise:
- `PRECHN` off at 68 ps;
- `WLEN` at 90 ps;
- replica bitline at half VDD at 134 ps;
- `SAMPLE` at 159 ps and `SAE` at 172 ps;
- `DOUT` at 211–214 ps;
- all off again by 252 ps.

A write holds `wrena` from 104 to 242 ps. The written cell flips 125 ps
before its wordline falls.

Across corners (64 words x 2 bits), every check passes:

| Corner | Periods run | CLK to DOUT | Write margin |
|---|---|---|---|
| typical | 2, 1, 0.5 ns | 214 ps | 125 ps |
| slow | 2, 1 ns | 300 ps | 177 ps |
| fast | 2, 0.5 ns | 161 ps | 94 ps |

The timing does not move with the period: an access is over by about 250 ps
at typical, inside half of a 0.5 ns cycle. The bench has not yet looked for
the shortest period, which the input setup (half a period) also limits.

## The centre band

### Control end

`sram6t/control_end.py`, `build_control_end`, lays out everything else the
band holds: the latches, the controller, the mode gates, the literal
inverters and the select row.

- **Rows.** All those gates are packed, in order, into `GateRowSpec` rows no
  wider than the macro. A gate starts a new row when the row would be too
  wide, or when its nets would not fit the row's seven M2 levels. The access
  latches are cut into `RomAddressLatchRowSpec` rows the same way. Each latch
  row ends in the gate rows' 2 CPP well and substrate tap; the NOR ROM's
  latches take theirs from the lane beside them.
- **Channels.** The rows stand in pairs facing a channel: the lower row
  upright, the upper turned over, so both rows' M3 pins face it. Each net in
  a channel is an M4 trunk on a track, and each pin an M3 stub through a V3.
  Tracks are given by the left-edge algorithm, under one vertical
  constraint: where pins of two nets face each other on a column, the lower
  row's net sits two or more tracks below the upper row's.
- **M4 rules.** Trunk ends sit half a column past a pin column, on one 54 nm
  grid. That keeps line ends on neighbouring tracks aligned or at least 54 nm
  apart, and their overlaps 0 or 54 nm or more (M4.S.4, M4.S.5). It also keeps
  trunks 44 nm or longer (M4.W.5). The track assignment keeps one track's end
  off a neighbour's start (M4.S.3).
- **Risers.** A net in more than one channel, or one the band takes, is an M5
  riser running the block's full height, so the ends of neighbouring risers
  line up at its edges (M5.S.3 to M5.S.5). Risers keep off the `PS` lines'
  tracks and their neighbours. A riser that will carry a via stack also keeps
  its own neighbours free.
- **Edge pins.** The macro's inputs, and the replica's `RB` and `RBLR`, are M4
  trunks run out to the right edge.

Each row cell is its own subcircuit in the reference. The access latches are
cut into rows of their own, each with its own `CK` inverter, where
`macro_cdl` has one row; this is the one way the band's netlist differs from
the simulated one.

### Assembly

`sram6t/centre.py`, `build_centre_band`, stands the control end between the
two rank rows, in the 1R1W core's frame:

```
── upper strips ─────────────────────────────────────
   left rank row (R1)          │ R1's literal stacks
── gap 1: one M4 track ──────────────────────────────
   control end
── gap 2: one M4 track ──────────────────────────────
   R2's literal stacks │       right rank row (R2)
── lower strips (mirrored) ──────────────────────────
```

- **PS lines.** Each leaves its rank row on M3. In the gap on that side it
  changes to M5 (a V3, an M4 jog onto the nearest M5 track, a V4). It crosses
  the control end on M5 and comes back to M3 in the far gap.
- **Literals.** Each rank row's literals leave its spine end on M2. Each runs
  on to its own riser, then up a V2 and an M3 column to the gap's track, and
  through a V3 and a V4 onto the riser.
- **B lines.** Each `B[j]` rises on M5 just inside each strip's inner end, to
  that strip's rail in each half.
- **Column lines.** Each spine line (`YSEL`, `YSELN`, `PRECHN`, `SAE`, `wrena`,
  `wrenan`, both sides') rises on M5 near its spine pin, into the strips'
  empty space under the spine.
  - `YSEL`, `YSELN` and `PRECHN` run through every spine on M3. Each drops to
    M3 there through an M4 jog (`jogs.pack_jogs`) and leaves the band on M3
    at its pin.
  - `SAE`, `wrena` and `wrenan` go on to both of the band's edges on M5.
  - Each `DL<i>` goes on to its own half's edge on M5. Its riser is placed
    right of the spine's `D`, so its drops into the columns stay clear of
    `WRENA`'s.
- **M5 ends.** Every internal M5 end is 36 nm above or 60 nm below an M4
  track: a multiple of 48 nm. Ends on neighbouring tracks are then aligned or
  48 nm apart.
- **Height.** The gap above the control end is sized so that the upper
  strips' top (the upper columns' foot) is a multiple of 48 nm, which keeps
  both halves' strips on the M4 tracks.

| Word slots a side x bits | Band (um) | Control end height | LVS |
|---|---|---|---|
| 4 x 2 | 4.698 x 7.992 | 5.292 | match |
| 8 x 2 | 5.562 x 8.424 | 5.481 | match (2.6 s) |
| 16 x 2 | 7.290 x 8.424 | 5.778 | match |
| 32 x 2 | 10.746 x 8.856 | 5.967 | match |
| 16 x 32 | 7.290 x 13.176 | 9.018 | match (3.9 s) |

With a column above the band and one, mirrored, below it, DRC finds nothing
in the band at any of these sizes. Every finding is one of the two columns'
own tile findings.

The control end takes most of the band's height. It is not yet packed
tightly: the one-latch enable row and the last gate row's few gates each
take a whole row.

Not yet in the band:
- the replica (`RB` out, `RBLR` in, for now at the right edge);
- supply straps between the rows' rails (the LVS deck joins supplies by
  name);
- a rank past 32 word slots a side.

## The column stack

`sram6t/stack.py`, `build_stack`, stands one half word's columns on the band,
spine over spine, 1.080 um apart. The dummy end rows close the stack below
its first column and above its last. The lower half's stack is the same
drawing turned over.

- **Through-lines.** The wordlines and the spine's `YSEL`, `YSELN` and
  `PRECHN` run up every column on M3. The stack carries the spine's lines
  across the bottom end row from the band.
- **Shared drops.** `SAE`, `wrena` and `wrenan` stop in each spine. Each is an
  M5 line up the stack, with a drop into every column: an M4 jog from the
  line to a V3 on the column's pin.
- **Data.** Each bit's `DL<i>` is an M5 line up to its own column, dropping
  into `D`. Above that, on the same track, its `Q` rises on M5 to the
  stack's far edge as `DOUT<i>`.
- **Output latch.** `OE` and `OEB` are tied in each column, on M4, to the
  spine's own `VDD` and `VSS` lines beside them.

The drops go where the spine leaves M4 free. `WRENAN`, `WRENA` and `D` reach
only below its first M4 row, 0.145–0.235 um up the column. `SAE`, `Q`, `OE`
and `OEB` reach only above its last, 0.81–1.08 um. `jogs.pack_jogs` places
each jog on a track there, clear of the spine's M4 and of the other jogs.

- **Jog ends.** A jog's ends sit on the control end's 54 nm trunk-end grid.
  Each candidate is also checked directly against M4.S.1 to M4.S.5. The
  spine's own M4 is not on that grid.
- **Fixes.** A jog that breaks a rule is lengthened a grid step at either
  end, then tried on the next track.
- **M5 ends.** M5 line ends in a column sit on a 48 nm lattice from the
  column's foot.

## The macro

`sram6t/macro.py`, `build_macro`, places the band and both stacks:

```
── DOUT of the upper half (M5) ──
   upper stack: bits 0 .. ceil(b/2) - 1
── band: inputs on M4 at its right edge ──
   lower stack, turned over
── DOUT of the lower half (M5) ──
```

The reference is the band's netlist and the two stacks', one instance each.
The band joins both sides' `PRECHN`; the stacks keep them apart. Until the
replica is drawn, `RB` and `RBLR` are macro pins.

| Words x bits | Word slots a side | Macro (um) | Area | um^2/bit | LVS |
|---|---|---|---|---|---|
| 32 x 2 | 4 | 4.698 x 11.448 | 53.8 um^2 | 0.840 | match (2.8 s) |
| 64 x 2 | 8 | 5.562 x 11.880 | 66.1 um^2 | 0.516 | match (3.4 s) |
| 64 x 3 | 8 | 5.562 x 12.960 | 72.1 um^2 | 0.375 | match (4.1 s) |
| 128 x 8 | 16 | 7.290 x 18.792 | 137.0 um^2 | 0.134 | match (30 s) |
| 256 x 2 | 32 | 10.746 x 12.312 | 132.3 um^2 | 0.258 | match (10 s) |
| 128 x 32 | 16 | 7.290 x 49.032 | 357.4 um^2 | 0.087 | match (239 s) |

DRC (gdscheck) on the whole macro finds only the categories of the columns'
own tile findings. M4.AUX also counts the stack's jogs, which are off the
48 nm M4 grid, as the spine's own M4 is.

The band is the fixed cost: about 8.4 um of height at 2 bits, 13.2 um at 32.
Each further bit adds 0.54 um of height (one column on each side for every
two bits).

## Next

- The replica column, and the supply grid. Today the band's rows and the
  stacks' columns are joined into one `VDD` and one `VSS` only by their
  labels, which the LVS deck joins by name.
- The drawn macro's netlist against `macro_cdl`, the simulated one. They
  differ in how the access latches are cut into rows, each with its own `CK`
  inverter. Then the macro bench on the drawn netlist, and on its
  extraction.
- An M4 grid for the macro's DRC: the spine's M4 and the stack's jogs are off
  it today.
- A rank past 32 word slots a side.
- LEF, Liberty and the chipforge backend, and a dashboard row.
