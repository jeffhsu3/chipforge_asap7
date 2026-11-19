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

  The column is compared without its dummy end rows. Those hang a two-fin
  nFET on each wordline (gate on `WL[k]`, source and drain on VSS) and are
  not yet in the reference.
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

- `B[j]` and `B_R[j]` join on M4 rails out to each strip's outer end.
- `SEL[k]` and `SEL_R[k]` come up on M5 from the bottom edge.

With the slice the sizing picks (a 4n2p NAND, a 2n2p driver), a strip is
0.756 um tall. The strips match their netlist (KLayout, 2.4 s at 8 word slots
a side, 2.8 s at 32). Under a column, DRC adds only M4 and M5 grid (AUX)
findings, because no grid is given yet.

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

## Next

- The centre band's layout: latches, controller, select and rank rows, and
  the replica, as the 1R1W band (`sram1r1w/band.py`) lays its out. Then the
  centered macro: two mirrored half words around one captured-address
  and control band. Then LEF, Liberty and the chipforge backend.
- The dummy end rows in the LVS reference, and the M4 grid for macro DRC.
