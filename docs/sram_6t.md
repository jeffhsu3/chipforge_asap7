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
- **Replica.** `replica_cells` cells read 0 onto `RBLR`, a real column's
  bitline (the replica column, below). Their wordline `RWLR` is loaded about
  as a half's and driven from `RB` as a slice drives one (`replica_row`).
  `SAMPLE` waits for `RBLR`.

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

Each strip has one well and substrate tap, at its outer end. ACTIVE.LUP.1
wants every active within 30 um of its tap; `build_strips` holds the reach
from the tap to the far end of the last slice within 28 um
(`ONE_TAP_STRIP_UM`). The fillers past the last slice, under the half's dummy
and tap, have no active. At 256 word slots a side the reach is 27.97 um, and
DRC on 2048 x 2 and 2048 x 64 finds no ACTIVE.LUP.1. Past 256 a strip needs a
second tap.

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
| 64 x 2 | 17.658 x 2.808 | match |
| 16 x 32 | 7.290 x 4.104 | match |

With a column on the upper strips and one, mirrored, under the lower, DRC
finds nothing in the core. Every finding is one of the two columns' own tile
findings.

A row's M2 levels hold the literals of up to 256 word slots a side. Each
rank row's bands grow by fin pitches until its M2 levels fit between their
via rows (`rank_band_height`):

| Word slots a side | Literals per row | M2 levels | Bands |
|---|---|---|---|
| up to 32 | up to 6 | 7 | 243 nm |
| 64 | 8 | 9 | 324 nm |
| 128 | 12 | 13 | 459 nm |
| 256 | 12 | 13 | 459 nm |

At 64, predecoding puts the side bit in the larger group (`(2, 3)` instead
of `(3, 2)`): 4 shared literals and 4 of the row's side, plus 1 local `PSN`
track. At 128 the groups are `(3, 3)` (8 shared, 4 a side); at 256 they are
`(2, 2, 3)`, NAND3 ranks. At 512 a row needs 17 levels, past
`MAX_RANK_M2_LEVELS` (13), and the build stops with `NotImplementedError`.

At 256 word slots a side one tap still serves each strip (see "Wordline
strips").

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

With the drawn replica column (below), at typical and 1 ns, everything
passes. Read path, from CLK's rise:
- `PRECHN` off at 71 ps;
- `WLEN` at 93 ps;
- `RBLR` at half VDD at 148 ps;
- `SAMPLE` at 175 ps and `SAE` at 188 ps;
- `DOUT` at 226–230 ps;
- `PRECHN` on again at 269 ps.

A written cell flips 139 ps before its wordline falls.

Across corners (64 words x 2 bits, 1 ns), every check passes:

| Corner | CLK to DOUT | Write margin | Before the drawn replica |
|---|---|---|---|
| typical | 230 ps | 139 ps | 214 ps, 125 ps |
| slow | 324 ps | 197 ps | 300 ps, 177 ps |
| fast | 172 ps | 103 ps | 161 ps, 94 ps |

At 64 word slots a side (512 words x 2 bits, 1.5 ns, 7 cycles across both
sides, twins, and word 511, `--klu --max-step-ps 5`), every check passes with
zero cell errors across all 1,024 bitcells:

| Corner | CLK to DOUT | Write margin | Column bench hold margin |
|---|---|---|---|
| typical | 262.5 ps | 157.8 ps | 583 mV |
| slow | 373.0 ps | 224.6 ps | 530 mV |
| fast | 195.3 ps | 117.9 ps | 629 mV |

At 128 word slots a side (1024 words x 2 bits, 1.5 ns, the same cycles with
words 517, 1022 and 1023), every check passes with zero cell errors across
all 2,048 bitcells. Typical needs `--max-step-ps 2`: at 5 ps ngspice stops
at 3.2 ns (timestep too small at the enable latch's clock).

| Corner | CLK to DOUT | Write margin | Estimate before the bench |
|---|---|---|---|
| typical | 287.6 ps | 158.2 ps | 290.4 ps |
| slow | 411.1 ps | 224.4 ps | 415.0 ps |
| fast | 212.4 ps | 120.2 ps | 215.3 ps |

These are `views.CORNERS_WL128`, the third anchor of `estimate_timing`.

At 256 word slots a side (2048 words x 2 bits, 1.5 ns, the same cycles with
words 1029, 2046 and 2047), every check passes with zero cell errors across
all 4,096 bitcells. Typical ran at `--max-step-ps 2` and slow and fast at 5,
all with `--klu`. One corner's ngspice run outlasts the default two-hour
limit (typical 2 h 40 min, fast 2 h, slow 1 h 15 min), so pass
`--timeout-s 21600`.

| Corner | CLK to DOUT | Write margin | Extrapolated before the bench |
|---|---|---|---|
| typical | 324.1 ps | 142.5 ps | 361.9 ps |
| slow | 469.3 ps | 201.6 ps | 523.9 ps |
| fast | 235.9 ps | 110.2 ps | 263.0 ps |

These are `views.CORNERS_WL256`, the fourth anchor. Extrapolating past the
1024 x 2 anchor overestimated by about 11%. The write margin is 10–23 ps
less than at 1024 words, but still more than 100 ps at every corner.

The drawn replica is about 15 ps slower to `RBLR`'s half-VDD point than the
lumped model was. Its bitline carries the spine's mux, sense amplifier and
write driver, which the model's did only in part. The earlier runs (2, 1 and
0.5 ns at typical) found the same timing at every period.

An access is over by about 270 ps at typical. That is now just past half of
a 0.5 ns cycle, and 0.5 ns has not been rerun with the drawn replica. The
bench has not yet looked for the shortest period, which the input setup
(half a period) also limits.

### Word width

The macro bench checks every bit of a 2-bit macro, and the full benches stay
2 bits wide. A wide one cannot be checked the same way:
- **No small wide macro exists.** 64-word macros stop at 16 bits: at 64 bits
  the control end finds no M5 track for `DL<44>`.
- **The bench cannot see the far column.** It puts each wordline's wire on
  one node as a lumped capacitance. Every column sees the wordline at the same
  time, however far from the band it is.

`characterize.run_reduced_cycles` with `wire_model="rc"` can. It keeps the
whole periphery and two real columns: bit 0 next to the band, and bit
`ceil(bits/2) - 1` at the far end of the upper stack. The wordline is a
distributed RC ladder, and so are the M5 risers for `SAE`, `WRENA`, `DL` and
`DOUT`. The cycles are the macro bench's, with data words that flip both
columns.

With lumped wires (`wire_model="bench"`), the reduced netlist matches the full
bench:

| Typical | Reduced, CLK to DOUT | Full bench | Reduced, write margin | Full bench |
|---|---|---|---|---|
| 512 x 2 | 262.2 ps | 262.5 ps | 157.7 ps | 157.8 ps |
| 2048 x 2 | 323.7 ps | 324.1 ps | 142.2 ps | 142.5 ps |

At 64 bits, with the RC, every read and write passes at every corner. Two
results stand out:
- **The far column's wordline arrives 42–45 ps late.** That is the RC the
  estimate predicted (43 ps).
- **The far column still has hundreds of millivolts.** The table gives
  `|BL - BLN|` when each column's `SAE` crosses half VDD. `SAE` also reaches
  the far column 24–29 ps later, which gives back part of the loss.

| Macro | Corner | CLK to DOUT, near / far | Wordline at half VDD, near / far | Bitline split at SAE, near / far | Write margin |
|---|---|---|---|---|---|
| 512 x 64 | typical | 423 / 494 ps | 234 / 276 ps | 685–690 / 495–512 mV | 157.6 ps |
| 512 x 64 | fast | 314 / 375 ps | 178 / 222 ps | 757–763 / 449–472 mV | 64.5 ps |
| 512 x 64 | slow | 606 / 698 ps | 328 / 370 ps | 606–610 / 510–520 mV | 280.6 ps |
| 2048 x 64 | typical | 502 / 573 ps | 244 / 287 ps | 470–523 / 295–356 mV | 164.7 ps |
| 2048 x 64 | fast | 374 / 434 ps | 186 / 230 ps | 550–626 / 280–373 mV | 79.0 ps |
| 2048 x 64 | slow | 719 / 812 ps | 342 / 385 ps | 391–423 / 298–332 mV | 282.8 ps |

The write margin is measured from the wordline's fall at the band, so for the
far column it is approximate. At fast it is 64.5–79 ps, against 103–120 ps
in the 2-bit benches.

**The width anchors.** Wire RC is not most of the cost of width. With lumped
wires, 512 x 64 at typical is already 155 ps slower than 512 x 2 (417.8 ps);
the RC adds another 76 ps. `estimate_timing`'s old width terms, built from
geometry, gave about 70% of the total. With the 1.25 margin, its Liberty was
6–10% above these runs at 64 bits and at most 5% above at 16 and 32 bits; at
64 x 16 slow it was 0.5% below.

Width now comes from a sweep of these runs, `views._WIDTH_ANCHORS`. The sweep
covers 2, 8, 16, 32 and 64 bits at 8, 64 and 256 word slots a side, at every
corner; 64 x 32 and 64 x 64 are simulated only to interpolate. Each anchor is
the far column's CLK to DOUT less the same netlist's at 2 bits:

| Word slots a side | Corner | At 2 bits | +8 bits | +16 bits | +32 bits | +64 bits |
|---|---|---|---|---|---|---|
| 8 | typical / fast / slow | 240.9 / 180.0 / 341.5 ps | 35.0 / 26.2 / 52.0 | 73.8 / 55.4 / 109.6 | 115.7 / 89.8 / 164.5 | 199.1 / 156.3 / 277.1 |
| 64 | typical / fast / slow | 273.0 / 202.4 / 388.8 ps | 34.1 / 25.7 / 51.3 | 73.4 / 55.1 / 108.8 | 119.6 / 93.0 / 169.3 | 221.2 / 172.1 / 309.5 |
| 256 | typical / fast / slow | 353.7 / 261.8 / 507.4 ps | 33.9 / 25.4 / 50.1 | 72.7 / 54.5 / 107.4 | 117.1 / 91.6 / 163.8 | 219.1 / 171.7 / 304.2 |

The estimate adds the anchor for its width, interpolated in columns and in
depth, to the 2-bit depth anchor. Its Liberty is now 15–23% above the reduced
runs at every width, depth and corner. Some sample values:

| Macro | Typical, before / after | Reduced run | Min period at slow, before / after |
|---|---|---|---|
| 64 x 16 | 319.5 / 379.8 ps | 314.7 ps | 677 / 787 ps |
| 512 x 16 | 360.1 / 419.9 ps | 346.4 ps | 862 / 971 ps |
| 512 x 64 | 537.0 / 604.6 ps | 494.2 ps | 1187 / 1320 ps |
| 2048 x 64 | 614.0 / 679.0 ps | 572.8 ps | 1718 / 1843 ps |

Liberty values are at 20 ps slew and 2 fF.

What it still leaves out:
- **Bitline RC in the 2-bit anchors.** The full benches lump the bitlines'
  wire too. With the RC, the reduced netlist at 2 bits is 11, 11 and 30 ps
  slower than the full benches at 64, 512 and 2048 words (typical). That is
  why the Liberty is less than 1.25 times the runs, and least so at 2048 words.
- **Extracted wires.** The RC is the per-um estimate that `estimate_timing`
  uses, not an extraction.

## The centre band

### Control end

`sram6t/control_end.py`, `build_control_end`, lays out everything else the
band holds: the latches, the controller, the mode gates, the literal
inverters and the select row.

- **Rows.** All those gates are packed, in order, into `GateRowSpec` rows no
  wider than the macro, and no wider than 28 um (`ROW_TAP_REACH_NM`). A gate
  starts a new row when the row would be too wide, or when its nets would not
  fit the row's seven M2 levels. The access latches are cut into
  `RomAddressLatchRowSpec` rows the same way. Each latch row ends in the gate
  rows' 2 CPP well and substrate tap; the NOR ROM's latches take theirs from
  the lane beside them.
- **Tap reach.** A row's one tap is at its end, and ACTIVE.LUP.1 wants every
  active within 30 um of it. Past 128 word slots a side the macro is wider
  than that: at 256 x 2, rows as wide as the macro (59 um) gave 21 ACTIVE.LUP.1
  findings. Rows of 28 um or less give none. The replica's `RB` load (`RBX`) grows
  with the slices and the word: past 400 fingers (`MAX_LOAD_FINGERS`) it is
  cut into equal gates, `RBX0`, `RBX1`, ..., which fit those rows (two at 128
  x 64, three at 256 x 64).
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
- **Edge pins.** The macro's inputs are M4 trunks run out to the right edge.
- **Replica.** The replica's driver (`RB` to `RWLR`) is in the gate rows.
  `RWLR` and `RBLR` are risers up the control end's top edge to the replica
  column. `RBLR` has no driver in the control end: its riser is a target the
  core drives.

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
| 64 x 2 | 17.658 x 11.016 | 5.967 | match |
| 128 x 2 | 31.590 x 12.312 | 6.291 | match |
| 256 x 2 | 59.238 x 13.176 | 7.290 | match |
| 16 x 32 | 7.290 x 13.176 | 9.018 | match (3.9 s) |

With a column above the band and one, mirrored, below it, DRC finds nothing
in the band at any of these sizes. Every finding is one of the two columns'
own tile findings.

The control end takes most of the band's height. It is not yet packed
tightly: the one-latch enable row and the last gate row's few gates each
take a whole row.

Not yet in the band: a rank past 256 word slots a side.

### Replica column

`sram6t/replica.py`, `build_replica_column`, puts a real split column (both
end rows) in the band, over the control end. Its row 0, left side, is
`RBLR`: the controller's `SAMPLE` waits for it to fall to half VDD. So
`RBLR` has a real bitline's cells, precharge, mux, sense amplifier and
write driver. Its wordline `RWLR` comes up from the control end.

- **Replica cell.** The released bitcell with a V0 and a short M1 from its
  `BLN`-side storage node's LISD to the cell's VDD bar
  (`sram_cell_6t_122_rep`). The `BL` side's pull-down is then always on, so
  the cell reads 0 onto `BL`. The first `replica_cells` (2) word slots of
  row 0, left side, are replica cells.
- **`RWLR`.** It drives those slots, and as many of the right side's as make
  its load about a real wordline's: one cell per row of each upper column
  (`replica_slots`). Every other slot's wordline is on VSS.
- **Spine.** `RBLR`'s select is held on (`YSEL[0]` on VDD, `YSELN[0]` on VSS)
  and the others off. With every select off, the sense amplifier's nodes
  float (about 0.2 V) and the transient stalls. Its precharge is on the
  macro's `PRECHN`. `SAE`, `WRENA`, `D` and `OEB` are on VSS; `WRENAN` and
  `OE` are on VDD. `Q` is left open.
- **Wiring.** The bottom end row has no M4 of its own, so each tie gathers on
  an M4 strap there:
  - the VSS slots, the selects held off and the spine's VSS line;
  - the selects held on and the spine's VDD line;
  - both `PRECHN` lines, landed on the band's `PRECHN` riser;
  - the `RWLR` slots, landed on its riser;
  - `RBLR`'s M3, from a V2 on row 0's `BL` strap beside the spine, to its
    riser.

  The spine's own pins are tied on M4 jogs inside the spine, where the stack
  drops its lines.
- **Placement.** The column's foot is on the band's 48 nm M4 lattice and its
  fins in phase with the stacks' columns. It sits 72 nm over the control
  end, and the gap track above it moves up to clear it.

The reference is `replica_column_netlist`: the column's netlist with the
replica cells swapped in and row 0's left `BL` brought out as `RBL`. It
matches alone and in the band. Its DRC findings are a plain column's, moved
up by the end row's 324 nm: the tie adds none.

The macro bench simulates the replica column itself (`Xreplica` in
`macro_cdl`). Seeded like a bit's column, its other cells hold 1. The bench
drops every transistor that ends up with all four terminals on one net, such
as the end rows' fills, through each instance's pin mapping
(`_drop_shorted`). They carry nothing, and the BSIM-CMG model stops the
transient on one: on the 60-fin fill at typical, and on the fills of the
wordlines tied to VSS at fast.

What the replica does not match yet:
- `RWLR` runs only across the replica column, not a half's width of strips,
  so its wire is shorter than a real wordline's;
- past `wordlines + replica_cells` columns in the upper half, its cell load
  is short.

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
only below its first M4 row, 0.144–0.240 um up the column. `SAE`, `Q`, `OE`
and `OEB` reach only above its last, 0.81–1.08 um. `jogs.pack_on_tracks`
places each window's jogs on the macro's M4 tracks there, clear of the
spine's M4 and of each other (see the M4 grid, below).

- **Jog ends.** A jog's ends sit on the control end's 54 nm trunk-end grid.
  Each candidate is also checked directly against M4.S.1 to M4.S.5.
- **Fixes.** A jog that breaks a rule is lengthened a grid step at either
  end, then tried at the next height.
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
The band joins both sides' `PRECHN`; the stacks keep them apart. The pins are
the inputs, each `DOUT` and the supplies.

| Words x bits | Word slots a side | Macro (um) | Area | um^2/bit | LVS |
|---|---|---|---|---|---|
| 32 x 2 | 4 | 4.698 x 14.040 | 66.0 um^2 | 1.031 | match (3.8 s) |
| 64 x 2 | 8 | 5.562 x 14.040 | 78.1 um^2 | 0.610 | match (4.7 s) |
| 64 x 3 | 8 | 5.562 x 15.120 | 84.1 um^2 | 0.438 | match (5.7 s) |
| 128 x 8 | 16 | 7.290 x 20.952 | 152.7 um^2 | 0.149 | match (38 s) |
| 256 x 2 | 32 | 10.746 x 14.472 | 155.5 um^2 | 0.304 | match (18 s) |
| 512 x 2 | 64 | 17.658 x 14.472 | 255.5 um^2 | 0.250 | match |
| 512 x 64 | 64 | 17.658 x 91.800 | 1621.0 um^2 | 0.0495 | DRC + MetalGraph clean |
| 1024 x 3 | 128 | 31.482 x 16.848 | 530.4 um^2 | 0.173 | match |
| 1024 x 64 | 128 | 31.482 x 91.800 | 2890.0 um^2 | 0.0441 | DRC + MetalGraph clean |
| 2048 x 3 | 256 | 59.130 x 17.712 | 1047.3 um^2 | 0.170 | match (45 min) |
| 2048 x 64 | 256 | 59.130 x 96.984 | 5734.7 um^2 | 0.0438 | DRC + MetalGraph clean |
| 128 x 32 | 16 | 7.290 x 51.192 | 373.2 um^2 | 0.091 | match (426 s) |

The replica column adds 1.7 to 2.2 um of height to the band: its 1.728 um,
plus clearances that depend on where the control end's top falls on the
lattice.

DRC (gdscheck) on the whole macro finds only the columns' own tile findings,
less M4.AUX: the macro's M4 is all on the M4 grid (below).

The band is the fixed cost: about 10.6 um of height at 2 bits, 15.3 um at 32.
Each further bit adds 0.54 um of height (one column on each side for every
two bits).

## The simulated netlist

`macro_cdl`, which the bench simulates, is the drawn macro's netlist
flattened, device for device:
- **End rows.** Each bit's column has the dummy end rows of its place in its
  half's stack (`MacroSpec.column_of`): below the column next to the band, and
  above the last. Each end row puts a 2-fin nFET gate on every wordline of
  its half.
- **Latch rows.** The access latches are cut into the rows the control end
  holds (`MacroSpec.access_latches`), each with its own clock inverter: two
  rows at 32x8, three at 128x32. The cut follows from the control end's
  width, which `MacroSpec.control_width_nm` works out from the cell widths;
  the band raises an error if the drawn width differs.

`test_the_simulated_netlist_is_the_drawn_one` compares the two flat with
KLayout's netlist comparer at 64x2 and 32x8. The comparer reads each `nf=K`
device as K parallel ones, since its SPICE reader ignores `nf`. They also
match at 32x2, 128x8 and 128x32.

## The supply grid

`sram6t/supply.py` joins every supply piece in the macro into one `VDD` and
one `VSS` in metal, not just by label:

- **M5 straps.** Four straps run the macro's full height, `VSS` outside
  `VDD` at each edge, on M5 tracks whose on-grid M4 pads stay inside the
  macro. They are its supply pins, as the NOR ROM's M5 straps are.
- **Column ties.** Each column, in the stacks and the replica, has two M4
  ties across the macro's full width: `VSS` about 0.396 um and `VDD` about
  0.760 um above its foot, in the two gaps the spine's M4 leaves clear across
  its width, each on the M4 track there nearest those heights. Each
  takes a V3 on both of its net's spine M3 lines and a V4 on both of its
  straps. The stack's jogs pack around the ties.
- **Band.** The control end is 0.108 um narrower on the left, so each edge
  of the band has room for an M3 strap under each M5 strap. Every M1 rail in
  the band runs on to the band's edges where nothing on M1 is in the way, and
  takes a V1, an M2 pad and a V2 on each strap of its net. The M3 straps run
  40 nm past the band, so the edge rails' V2s have their end enclosure.
  V3/V4 drops on the M4 tracks join each M3 strap to its M5 strap about
  every micron. The band raises an error if any labelled rail reaches no
  strap.
- **Spine rails.** At each spine's bottom and top edge, the output latch's
  piece of the `VSS` rail stopped short of the pieces with vias onto the
  spine's `VSS` lines; it reached `VSS` only through its tap. The column now
  fills those gaps on M1.

Checks. An extraction of metal and vias only, with every supply label
renamed apart, finds one `VDD` and one `VSS` net at 64x2, 32x6 and 128x8.
The new M4 is on the M4 grid, so it adds no M4.AUX finding.

The narrower control end makes the band 0.432 um taller at 32x2 and 128x32,
and leaves the other sizes unchanged.

## The M4 grid

ASAP7's M4 grid rules apply to y only: every M4 edge on a 24 nm grid
(M4.AUX.1), and each line's centre on a track, 12 nm past a multiple of
48 (M4.AUX.2). They check M4 that does not touch the SRAM marker, which
covers the arrays but not the spines. A probe of single lines confirms it:
a line centred on a track is clean, any other is flagged.

All of the macro's M4 is on those tracks:
- **Spines.** A column is 1080 nm tall, 22.5 tracks, so in a stack every
  other column's foot is 24 nm off the track lattice. Each column takes the
  phase of its foot (`ColumnSpec.m4_track`). Its spine then draws its M4 lines
  on the macro's tracks (`SidewaysIoColumnSpec.m4_grid`), so even and odd
  columns are two spine variants. Their netlists are the same. The replica's
  foot is on a multiple of 48, so its spine's tracks are 12 nm above it.
- **Jogs.** Each window's jogs (the stack's drops, the replica's ties) take
  tracks where they can. A depth-first search over each jog's heights,
  tracks first, keeps the packing with the most on tracks
  (`jogs.pack_on_tracks`). Every jog lands on a track at every size so far.
- **Ties, band.** The column ties take the tracks nearest their heights. The
  band's trunks, risers' pads and supply drops were already on tracks.

Each half's stack frame has its tracks 12 nm past a multiple of 48: the band's
top is on a multiple of 48 and its bottom 24 nm past one, and the lower stack
is turned over (`macro.build_macro` passes each stack its phase).

## Next

- The macro bench on the macro's extraction.
- Bitline RC in the 2-bit depth anchors (11–30 ps at typical, from the reduced
  netlist).
- Past 256 word slots a side (4096 words): a rank on more M2 levels or other
  layers, and a second strip tap.
- A dashboard row.
