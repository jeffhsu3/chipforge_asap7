# 6T SRAM: split arrays and a sense spine

`chipforge_asap7.sram6t` compiles a 6T 1RW SRAM macro structured like
chipforge_gt2n's clocked 6T macro (`chipforge_gt2n/sram/spec.py`,
`array_layout="split"`). Its cell is the ASAP7 academic 6T cell
`sram_cell_6t_122` (108 x 270 nm), as OpenFinRAM's released bank
(`tech/gds/srambank_32b_boundary_2.gds`) draws it. Like GT2N's cell, it runs
BL/BLN across the row on M2 and the wordline up the column on M3, so the
column IO can sit in the middle of the bitlines. One data bit's word slots
are split between two half arrays that face one shared sense amplifier,
write driver and output latch: the spine. Each half's bitlines are half as
long as one array's of the same depth.

```
edge | cap | left array ... dummy tap | IO spine | tap dummy ... right array | cap | edge
             WL[k]                       (shared)                WL_R[k]
```

It builds the split column (`column.py`), the periphery netlist
(`periphery.py`), the centre band (`band.py`, `control_end.py`, `centre.py`,
`replica.py`), the column stacks (`stack.py`), the macro (`macro.py`), its
views (`views.py`), and a chipforge provider (`chipforge_backend/sram6t.py`).

## Commands

| command | module | what it does |
|---|---|---|
| `asap7 sram 6t --wordlines 64 --bits 16 --output-dir out` | `views` | draws the macro and writes GDS, CDL, LEF, Verilog, a Liberty per corner and `manifest.json` |
| `asap7 sram 6t-bench --wordlines 8 --corners typical` | `macro_bench` | ngspice transient on `macro_cdl` |
| `python -m chipforge_asap7.sram6t.column_bench --wordlines 8` | `column_bench` | ngspice transient on one column's CDL |
| `asap7 sram 6t-characterize` | `characterize` | reduced-netlist SPICE characterization |

`--wordlines` is word slots a side, 4 to 256: `8 * wordlines` words.
`asap7 sram 6t` takes `--timing` and `--characterize` as the 1R1W views do
([1R1W commands](sram_1r1w.md#commands)). `6t-bench` also takes `--period`,
`--max-step-ps`, `--klu`, `--timeout-s` and `--extraction none|r|rc`.

The provider registers as `"asap7_sram6t"` behind chipforge's single-port
`SRAMProvider` contract. One macro holds 32 to 2048 words (`MACRO_WORDS`),
of up to 16 bits at 32 and 64 words, 32 at 128, 64 at 256 and 512, and 128
at 1024 and 2048 (`MAX_BITS_BY_WORDS`). Larger memories tile in width slices
and depth banks. A stack past 64 bits is built differently and is slower
([Past 64 bits](#past-64-bits)).

## Interface and timing contract

`MacroSpec(wordlines, bits)` (`periphery.py`) is `2 x wordlines x 4` words,
one split column per data bit. Pins: `CLK`, `CEB`, `WEB`, `ADDR<k>`,
`DIN<i>`, `DOUT<i>`, `VDD`, `VSS`.

An access starts at `CLK`'s rise if `CEB` was low; `WEB` low makes it a
write. A read drives `DOUT`; writes and idle cycles hold it. The enable latch
holds `CEB` while `CLK` is high. The address, `WEB` and `DIN` latches shut
a few gates after `CLK`'s rise and stay shut through the access
([Access latches](#access-latches)).

Logical word `a` is on side `a // (4 * wordlines)`, word slot
`(a // 4) % wordlines`, mux row `a % 4`.

## The spine

`SplitIoColumnSpec` (`devices/io_column_270_split.py`). The left half is
`SidewaysIoColumnSpec`'s compact 4:1 block: a leaf column, a supply gap, the
sense amplifier over the write driver, a tap column and the output latch.
The right half is a second leaf column, mirrored in x, sharing `SA`/`SAN` on
M4. Its pins carry `_R` (`BL_R[i]`, `YSEL_R[i]`, `PRECHN_R`). The block is
2754 nm wide and 1080 nm tall.

A cycle accesses one side. The other side keeps its precharge on and its
selects off, so its bitlines never reach the sense lines.

## The column

`sram6t/array.py` ports OpenFinRAM's 6T tile without its IO: rows of
`wordlines` cells with a dummy and tap, four rows and their caps to a half,
and dummy end rows below and above. `sram6t/column.py` places a half, the
spine, and the half again mirrored. `load_cells` refuses any bank file whose
SHA-256 is not the recorded one.

| Word slots a side | Words | Column (um) | Area / bit |
|---|---|---|---|
| 4 | 32 | 4.482 x 1.728 | 0.242 um^2 |
| 16 | 128 | 7.074 x 1.728 | 0.0955 um^2 |

In the 1.728 um height, 1.080 um is the four rows. The rest is the dummy end
rows, which a stack needs only at its two ends.

- **DRC (gdscheck)** finds only OpenFinRAM's one-sided 6T tile's own
  findings, once for each half: FIN.S.1 at the leaves standing alone; M4.AUX
  with no M4 grid given; M2.S.4 at the leaves' supply gap; SRAM.LISD.S.4 at
  the cap.
- **LVS (KLayout)** matches at 4 and 16 word slots a side, with both end
  rows. The reference includes the released cells' own tied devices and one
  `end_row_6t_x{w}` per half and end (`column.end_row_netlist`).
- **Bench.** `column_bench` simulates the column's CDL with lumped bitline
  wire (0.2 fF/um). It writes and reads both values on both sides, reads the
  twin cell after each write, and checks every unaddressed cell's hold
  margin. It uses `chgtol=1e-16 trtol=3`.

At 8 word slots a side, 2 ns cycle, wordline 300 ps before sense:

| Corner | Result | Least hold margin | Write (WL rise to cell flip) | SAE to Q | Bitline split at SAE |
|---|---|---|---|---|---|
| typical | pass | 587 mV | 38 ps | 48 ps | 718 mV |
| slow | pass | 533 mV | 49–50 ps | 58–63 ps | 642 mV |
| fast | pass | 635 mV | 31 ps | 38 ps | 788 mV |

## Decode and control

`sram6t/periphery.py` follows the 1R1W macro's periphery with one port:
- **Controller.** The NOR ROM's edge controller. `CLK`'s rise with `CE`
  latches a request. `PRECHN` rises (precharge off), then `WLEN`. Once the
  replica bitline falls, `SAMPLE` rises, and `DONE`, `done_delay` inverters
  later (11 through 32 bits, 15 through 64, 21 through 96, then 29),
  ends the request. `PRECHN` is one inverter on `EN` through 16 bits.
  Wider words use three or five stages, the last two or three in driver rows
  ([Precharge](#precharge)).
- **Latch clock.** `LCK = NAND(CLKB, PN)` clocks the address, `WEB` and
  `DIN` latches, with `CLKB = NAND(CLK, CE)` and `PN` the complement of
  `PRECHN` ([Access latches](#access-latches)).
- **Mode gates.** `wrena = WLEN . WE` (and `wrenan`): a write drives its
  bitlines for the whole wordline pulse. `SAE = SAMPLE . !WE`.
- **Literal inverters.** `CE`, `WE` and each `ALN<k>` are inverters on the
  latches' `Q`.
- **Decode**, with the side as the address's top bit: `YSEL[r]` and
  `YSEL_R[r]` from bits 0 and 1 and the side; `B[j] = WLEN . a2 . a3`,
  shared by both sides; `PS[v]`, one line per four word slots of either
  side; `WL{U,L}[4s + j] = PS[s] . B[j]` on the left and
  `WL{U,L}_R[4s + j] = PS[slices + s] . B[j]` on the right.
- **Shared precharge.** Both sides share `PRECHN`. The side not accessed
  floats at the precharge.
- **Replica.** `replica_cells` cells read 0 onto `RBLR` (see
  [Replica column](#replica-column)), on a wordline `RWLR` driven from `RB`
  (`replica_row`).

A switch-level test settles the decode at 4 to 128 word slots a side: one
select row and one wordline in each half on the addressed side, nothing on
the other, and no wordline without `WLEN`.

### Access latches

The address, `WEB` and `DIN` latches shut on `LCK = NAND(CLKB, PN)`
(`MacroSpec.latch_rows`). `CLKB` falls two gates after an enabled `CLK`'s
rise, so `LCK` rises and the latches shut. `PN` goes low once `PRECHN` is up
and keeps them shut until the access ends.

On `PRECHN` they shut far too late. `PRECHN` is the last net of a long
chain, and one small inverter in each latch row drove up to 73 latches. At
the slow corner the latches of a 512 x 64 macro shut 277 to 301 ps after
`CLK`, and those of a 512 x 16 one 228 ps after, so an input that moved
inside that time changed the access under way.

- **Buffers.** Each row makes its own two clocks from `LCK`: `CK`, then
  `CKP`, its complement, at a fanout of five (`LATCH_CLOCK_FANOUT`). The
  lead stands in the middle of the row, so a clock track reaches half the
  row's latches a side.
- **Rows.** The latches are shared equally between the fewest rows that
  hold them: one to 32 bits at 512 words, two at 64, three at 128.
- **Position.** A row stands centred under the spine, where its latched
  `DIN` nets rise, if its tap still reaches (`RomAddressLatchRowSpec.offset`).
  A row to the spine's left takes two channel tracks a latch instead of one:
  at 1024 x 64 that was 141 tracks against 85. From 1024 words the control
  end is wider than a row may be, and its rows stand in its middle, under the
  spine (`MacroSpec.row_x_nm`).

The RC runs in `SRAM6T_LATCH_RUNS` in `tests/test_sram_liberty.py`
measure closure when the last `CKP` reaches VDD − 0.2 V, and `PN` low
at 0.2 V, relative to the 50% clock crossing.

- **Hold.** `WEB`, `ADDR` and `DIN` hold is 1.25 times a model that is at or
  above the tested shapes
  (`views._LATCH_CLOSE_PS`, `_LATCH_DRIVE_PS` and `latch_clock_wire_ps`).
  On the layout before this one, at 1024 x 128 and the slow corner, an input
  that moved 55 ps after `CLK` still corrupted the access.
- **`CLK` high.** `CLK` has to stay high until `PN` is low. If it falls
  sooner `LCK` falls with it, and the latches can open inside the access. The
  Liberty `min_pulse_width_high` covers this (`views.clk_to_pn_ps`); half of
  the minimum period is above it at every size and corner. On the layout
  before this one, at 512 x 64 and the slow corner, with `WEB` or `ADDR`
  moving at the Liberty hold time, the accesses failed with `CLK` high for 45
  or 60 ps and passed at 80 ps (`WEB`) and 145 ps (all three pins); with no
  input moving 45 ps passed too.
- **Characterizer.** `characterize` brackets the access pins' setup and hold
  about the last latch row's `CKP` (`clk_to_latch_clock_ps` in its report):
  the hold bracket ends past a latch that is fully shut. It floors
  `min_pulse_width_high` 30 ps after `PRECHN` is up (`LATCH_REOPEN_GUARD_PS`).
  At the slow corner it finds 51 ps of hold on all three pins at 512 x 16
  and 48 ps at 512 x 64.

### Wordline strips

`sram6t/strips.py` puts one strip of `DriverSliceSpec` slices under each half
array, the left one mirrored to the right. The slices are the 1R1W macro's:
NANDs at the bottom, drivers on top, each output straight up on M3. `B[j]`
and `B_R[j]` join on M4 rails, pinned at the inner end. `SEL[k]` and
`SEL_R[k]` are each slice's own M3.

The driver rows and the post-decode NAND are limited to 12 fins per
ACTIVE, within the public runset. Start at stage effort 5.5, increasing in
steps of 0.25 only if the NAND would be taller. This reduces both strip
height and the load presented to each B driver. The smaller NAND also
changes the replica load, so the sense timing must be checked again.

Each strip has one tap, at its outer end, up to 256 word slots a side
(`ONE_TAP_STRIP_UM = 28 um`, under ACTIVE.LUP.1's 30 um; 27.97 um at 256).
At 512 word slots a side (up to `2 * ONE_TAP_STRIP_UM`), `build_strips`
places a second tap at the inner end (inside the spine entry margin, outside
`SRAMDRC`), keeping every slice within 28 um of a tap with zero added macro
width.

### Wordline core

`sram6t/band.py`, `build_wordline_core(spec, cells)`: the upper strips stand
on the rank band and the lower strips hang from it, mirrored.

```
── upper strips: left │ (spine) │ right ─────────────
   left rank row      │
                      │   right rank row
── lower strips (mirrored) ─────────────────────────
```

The band is two `GateRowSpec` rows, VSS outward, sharing a VDD rail. Each
slice gets a `PSN` NAND and a `PS` inverter under it, the inverter's output
on the slice's `SEL` x. The right row is the left row's placement turned a
half turn about the centre. Each `PS` line runs on M3 the band's full height
into both halves' strips. `rank_band_height` and `band_foot` size the rows
and place the band so both halves' strips keep their M4 on the tracks.

The literals reach each row on M2 at its spine end. A row's bands grow by fin
pitches until its M2 levels fit:

| Word slots a side | Literals per row | M2 levels | Bands |
|---|---|---|---|
| up to 32 | up to 6 | 7 | 243 nm |
| 64 | 8 | 9 | 324 nm |
| 128 | 12 | 13 | 459 nm |
| 256 | 12 | 13 | 459 nm |
| 512 | 12 spine + 4 M3-pinned (`G2[*]`) | 14 | 486 nm |

The predecode groups are `(2, 3)` at 64, `(3, 3)` at 128, `(2, 2, 3)` at
256, and `(2, 3, 3)` at 512. At 512 word slots a side the four top-group nets
(`G2[0..3]` left, `G2[4..7]` right) drive mutually disjoint contiguous slice
quarters, so entering them via per-block M3 pins (`GateRowSpec.pin_at`) lets
all four share one M2 track (14 levels in a 486 nm band, under the 540 nm
18-fin ACTIVE limit), with `left_tap=True` keeping the wide rank row within
ACTIVE.LUP.1 reach. Full 64 KiB (`4096 x 128`) arrays with an outer cap tap
are compiled by [`sram6t_hd`](sram_6t_hd.md).

## The centre band

### Control end

`sram6t/control_end.py`, `build_control_end`, lays out the latches, the
controller, the mode gates, the literal inverters and the select row.

- **Rows.** The gates are packed in order into `GateRowSpec` rows, and the
  access latches into `RomAddressLatchRowSpec` rows, each no wider than the
  macro or 28 um (`ROW_TAP_REACH_NM`) and each ending in a 2 CPP tap.
  ACTIVE.LUP.1 wants every active within 30 um of it.
- **Long gates.** One strip of local interconnect feeds an inverter's gate,
  about 20 Ohm a finger, and its output is one M2 bar a band, 9 Ohm a finger.
  An inverter or NAND2 past 16 fingers (`LONG_GATE_FINGERS`) takes a gate
  contact and an output column on M3 every 8 (`Gate.taps`, `GATE_TAPS`).
- **Channels.** The rows stand in pairs facing a channel. Each net is an M4
  trunk on a track, given by the left-edge algorithm; where two nets' pins
  face each other on a column, the lower row's net sits at least two tracks
  below. The rows turn their N-wells to the channel, so it is at least
  108 nm tall (`CHANNEL_MIN`, WELL.S.1): a channel of one track would
  otherwise be 81 or 108 nm by its track's phase.
- **M4 rules.** Trunk ends sit on one 54 nm grid, half a column past a pin
  column (M4.S.4, M4.S.5, M4.W.5). The track assignment keeps one track's
  end off a neighbour's start (M4.S.3).
- **Risers.** A net in more than one channel, or one the band takes, is an M5
  riser the block's full height (M5.S.3 to M5.S.5), off the `PS` lines'
  tracks.
- **Edges.** The inputs are M4 trunks to the right edge. `RWLR` and `RBLR`
  rise from the top edge to the replica column.
- **Driver rows.** Past 16 bits two more rows drive `PRECHN` and `SAE`
  (`MacroSpec.driver_row`): one over the enable latch at the foot and one at
  the top, the gap between the two lines' last stages under the spine
  ([Precharge](#precharge), [The sense pulse](#the-sense-pulse)). The enable
  latch stays at the foot because its row's clock column reaches the row's
  outer edge: only a row on the same clock could stand back to back with it,
  and the other latches' clock is `LCK`.
- **`B` drivers.** Past 64 fingers the `B` lines' last stages are rows by the
  strips ([B drivers](#b-drivers)).

### B drivers

Each `B` line drives four M4 rails. Split the last two stages into
four local units when the output would exceed 64 fingers. Above 512 words
and 26 bits the limit is 32. At 512×32 and 512×64 the smaller NAND now
allows one driver, saving the local rows. At 1024×32 the longer rails
still benefit from four units.

```
[ B/8 ][ T3/4 ][ B/8 ]      one unit: an arm each side of the stage before
```

Each unit drives its own rail. The line's earlier stages stay in the select
row, and `B[j]_T2` reaches the units on an M5 riser and an M4 trunk in each
half's driver row. With the 12-fin NAND limit all four units on a side
fit in one row at 1024 and 2048 words, even at 128 bits.

The replica times the same wire. `RB` drives one rail's slice inputs, not all
four (`periphery.split_replica_row`), through a copy of one unit:

```
[RWLR][RPWN][RBX0][ RB ][RB_T3][RBX1]
```

The two loads hang on `RB`'s M2 track every 8 fingers, as far in RC from the
driver as the slices are on half a rail, and `RWLR`'s NAND stands at the far
end, as a strip's last slice does.

With one driver, the replica drives a dummy load representing the other
inputs of the entire line. Its placement in the gate rows affects the
replica delay as well as its gate count.

At 512 words and 43–53 bits, the driver and load stand in different
rows with 14–15 µm of M4 between them. At 54 bits they fit in one row
again. Liberty interpolates delay separately over this interval.
At 512×48, between the 44- and 52-bit runs, it predicts 431 ps before
margin against 429 ps measured at TT. Interpolation between 34 and
64 bits underestimated 512×50 by 11%.

### Assembly

`sram6t/centre.py`, `build_centre_band`, stands the control end between the
two rank rows:

```
── upper strips ─────────────────────────────────────
   left rank row (R1)          │ R1's literal stacks
── gap 1: one M4 track ──────────────────────────────
   control end
── gap 2: one M4 track ──────────────────────────────
   R2's literal stacks │       right rank row (R2)
── lower strips (mirrored) ──────────────────────────
```

- **PS lines** cross the control end on M5, changing from and back to M3 in
  the gaps.
- **Literals** leave each rank row's spine end on M2 and climb to their
  risers.
- **Column lines** (`YSEL`, `YSELN`, `PRECHN`, `SAE`, `wrena`, `wrenan`, both
  sides') rise on M5 into the strips' empty space under the spine. `YSEL`,
  `YSELN` and `PRECHN` drop to M3 (`jogs.pack_jogs`); `SAE`, `wrena` and
  `wrenan` go on to both edges on M5; each `DL<i>` to its own half's edge.
- **M5 ends.** Every internal M5 end is 36 nm above or 60 nm below an M4
  track, so neighbouring ends are aligned or 48 nm apart.

With a column above and one below, DRC finds nothing in the band. The control
end takes most of the band's height and is not yet packed tightly.

### Replica column

`sram6t/replica.py`, `build_replica_column`, puts a real split column in the
band, over the control end. Its row 0, left side, is `RBLR`, so `RBLR` has a
real bitline's cells, precharge, mux, sense amplifier and write driver.

- **Replica cell** (`sram_cell_6t_122_rep`): the released bitcell with its
  `BLN`-side storage node tied to VDD, so it reads 0 onto `BL`. The first
  `replica_cells` (2) word slots of row 0, left side, are replica cells.
- **`RWLR`** drives those slots and as many of the right side's as make its
  load about a real wordline's (`replica_slots`).
- **Spine.** `RBLR`'s select is held on; with every select off, the sense
  amplifier's nodes float and the transient stalls.

The reference is `replica_column_netlist`; it matches alone and in the band.
The macro bench drops every transistor with all four terminals on one net
(`_drop_shorted`), because the BSIM-CMG model stops the transient on them.

Not yet matched: `RWLR`'s wire is shorter than a real wordline's, and past
`wordlines + replica_cells` columns in the upper half its cell load is short.

## The column stack

`sram6t/stack.py`, `build_stack`, stands one half word's columns on the band,
spine over spine, 1.080 um apart. The wordlines and `YSEL`, `YSELN` and
`PRECHN` run up every column on M3. `SAE`, `wrena`, `wrenan` and each
`DL<i>` are M5 lines with M4 jogs into the columns' pins. Each `Q` rises on
M5 to the stack's far edge as `DOUT<i>`. The output latch always drives its
`DOUT`, through a two-finger inverter (`OutputLatch270Spec(output="inverter")`)
where the block's default, a tristate, would have its enables tied.
`SAE` takes one riser to 16 bits, two to 64 and four
past that (`MacroSpec.sae_m5_tracks`). Past 16 bits each `PRECHN` track
takes a 126 nm strap ([Precharge](#precharge)); past 32 bits the wordlines
are drawn 54 nm wide ([The wide wordline](#the-wide-wordline)).

The jogs go where the spine leaves M4 free: `WRENAN`, `WRENA` and `D`
0.144–0.240 um up the column, and `SAE` and `Q` 0.81–1.08 um up.
`jogs.pack_on_tracks` packs them on the M4 tracks, ends on the 54 nm
trunk-end grid, checked against M4.S.1 to M4.S.5.

## The macro

`sram6t/macro.py`, `build_macro`, places the band and both stacks:

```
── DOUT of the upper half (M5) ──
   upper stack: bits 0 .. ceil(b/2) - 1
── band: inputs on M4 at its right edge ──
   lower stack, turned over
── DOUT of the lower half (M5) ──
```

The reference is the band's netlist and the two stacks'. The band joins both
sides' `PRECHN`.

See [measured macro areas and margins](sram_wire_results.md). The
band is a fixed cost at each geometry. Each additional pair of bits adds
one 1.08 µm column to each stack.

## The simulated netlist

`macro_cdl` is the drawn macro's netlist flattened, device for device. Each
bit's column has the dummy end rows of its place in its stack
(`MacroSpec.column_of`). The access latches are cut into the control end's
rows (`MacroSpec.access_latches`), each with its own clock inverter, by
`MacroSpec.control_width_nm`; the band raises an error if the drawn width
differs. `test_the_simulated_netlist_is_the_drawn_one` compares the two flat
at 64x2 and 32x8; they also match at 32x2, 128x8 and 128x32.

## The supply grid

`sram6t/supply.py` joins every supply piece into one `VDD` and one `VSS` in
metal, not just by label. Four M5 straps run the macro's full height, `VSS`
outside `VDD` at each edge, as its supply pins. Each column has two M4 ties
across the macro's width, `VSS` about 0.396 um and `VDD` about 0.760 um above
its foot, with vias to its spine's M3 and to the straps. Each band edge has
an M3 strap under each M5 strap, which every band M1 rail reaches; the band
raises an error if any labelled rail reaches no strap. A metal-only
extraction finds one `VDD` and one `VSS` net at 64x2, 32x6 and 128x8.

## The M4 grid

ASAP7's M4 grid rules apply to y only: every M4 edge on a 24 nm grid
(M4.AUX.1), and each line's centre 12 nm past a multiple of 48 (M4.AUX.2),
outside the SRAM marker. All of the macro's M4 is on those tracks. A column
is 22.5 tracks tall, so each column takes the phase of its foot
(`ColumnSpec.m4_track`) and its spine draws its M4 on the macro's tracks
(`SidewaysIoColumnSpec.m4_grid`): even and odd columns are two spine
variants with one netlist. `jogs.pack_on_tracks` keeps the packing with the
most jogs on tracks; every jog lands on one at every size so far.

## Macro bench

`macro_bench` simulates `macro_cdl` whole, with lumped bitline and wordline
wire (0.2 fF/um). Only the macro's inputs are driven, changing half a period
before each rise. The cycles write and read both sides, read a word after a
write to its twin on the other side, and read the last word and the first.
The bench checks every read's `DOUT`, every written word, and every cell at
the end.

With the drawn replica column, every check passes with zero cell errors. These
runs predate the [`B` drivers](#b-drivers) and the output inverter; the
Liberty is taken from the reduced netlist instead ([Word
width](#word-width)):

| Words x bits | Period | CLK to DOUT, typical / slow / fast | Write margin, typical / slow / fast |
|---|---|---|---|
| 64 x 2 | 1 ns | 230 / 324 / 172 ps | 139 / 197 / 103 ps |
| 512 x 2 | 1.5 ns | 262.5 / 373.0 / 195.3 ps | 157.8 / 224.6 / 117.9 ps |
| 1024 x 2 | 1.5 ns | 287.6 / 411.1 / 212.4 ps | 158.2 / 224.4 / 120.2 ps |
| 2048 x 2 | 1.5 ns | 324.1 / 469.3 / 235.9 ps | 142.5 / 201.6 / 110.2 ps |

The write margin is how long the written cell has flipped before its
wordline falls. At 64 x 2, typical, 1 ns, the read path from `CLK`'s rise:

| `PRECHN` off | `WLEN` | `RBLR` at half VDD | `SAMPLE` | `SAE` | `DOUT` | `PRECHN` on |
|---|---|---|---|---|---|---|
| 71 ps | 93 ps | 148 ps | 175 ps | 188 ps | 226–230 ps | 269 ps |

512 x 2 ran with `--klu --max-step-ps 5`. 1024 x 2 at typical needs
`--max-step-ps 2`: at 5 ps ngspice stops at 3.2 ns. 2048 x 2 ran with
`--klu`, typical at `--max-step-ps 2`; one corner outlasts the default
two-hour limit (typical 2 h 40 min), so pass `--timeout-s 21600`.

An access is over by about 270 ps at typical. 0.5 ns has not been rerun with
the drawn replica, and the shortest period, which the input setup (half a
period) also limits, has not been searched for.

## Word width

The full benches stay 2 bits wide: 64-word macros stop at 16 bits, and the
bench lumps each wordline on one node, so every column sees it at once.

`characterize.run_reduced_cycles` with `wire_model="rc"` keeps the whole
periphery and two real columns: bit 0 next to the band, and bit
`ceil(bits/2) - 1` at the far end of the upper stack. The wordlines, the
bitlines and the M5 risers for `SAE`, `WRENA`, `DL` and `DOUT` are
distributed RC. So are the centre band's own wires (`sram6t/band_wires.py`):
each `B` line's trunks, risers and four rails, the replica's, the spine
lines' trunks, the driver rows' feeds and the long gates' strips. They are
computed without a layout, and a test holds them to drawn bands.

The band's wires matter. With the band's wires and long gates taken as ideal,
the first layout read at every size; with them in the netlist, neither of the
two layouts before this one does.

- **One driver a `B` line, its gates contacted at one end.** With the `B`
  lines' band wiring alone in the netlist, 1024 x 64 fails at typical and
  fast, 1024 x 128 at every corner, and 2048 x 128 at typical, the only corner
  it was run at. 256 x 32 (typical and fast) and 512 x 64 pass. The gates
  alone, without the wires, fail 1024 x 128 and 2048 x 128 at fast. The
  [`B` drivers](#b-drivers) are split, and [long gates](#control-end)
  contacted every 8 fingers, for this.
- **Split drivers, `SAE` driven from the mode row.** With every line's wiring,
  1024 x 128 and 2048 x 128 fail at typical and fast, and 256 x 32, 512 x 32,
  512 x 64, 1024 x 32, 1024 x 64 and 2048 x 32 at fast. [The sense
  pulse](#the-sense-pulse) is the answer to that.

With lumped wires (`wire_model="bench"`) the reduced netlist matches the full
bench, here before those changes; `tests/test_sram6t_characterize.py` holds
the two within 5% at 64 x 2 and 128 x 8:

| Typical | Reduced, CLK to DOUT | Full bench | Reduced, write margin | Full bench |
|---|---|---|---|---|
| 512 x 2 | 262.2 ps | 262.5 ps | 157.7 ps | 157.8 ps |
| 2048 x 2 | 323.7 ps | 324.1 ps | 142.2 ps | 142.5 ps |

### Precharge

Above 16 bits each precharge line has a 126 nm M3 strap and two M5
feeds. A driver row next to each stack shares the last stages. The final
stage takes eight fingers of load per finger. This keeps a three-stage
chain at 64 bits and cuts the area of wider drivers. Long gates retain
contacts every eight fingers.

`scripts/sram6t_band_feed.py` solves the drawn metal and vias. We used
the upper and lower means separately and rounded toward the high end of
each group. For example at 512×64 the PRECHN means were 79/60 Ω typical,
118/84 Ω roadmap and 152/106 Ω maximum, and SAE 146/106, 240/172 and 322/228 Ω. Short output bars
need separate estimates because there are fewer parallel taps. At 512×18
PRECHN was 122/116, 177/168 and 225/214 Ω. At 512×34 it was 124/78, 197/114 and
261/144 Ω, and SAE was 154/98, 256/151 and 344/198 Ω. The driver feeds follow the same
import-time wire corner as the distributed ladders.

### The sense pulse

Keep the tapered SAE chain and move its last two stages into the driver
rows above 16 bits. One M5 track serves up to 16 bits, two through 64,
and four beyond. The inverter count from SAMPLE to DONE sets the pulse
at its source. The far amplifier sees a narrower pulse after the riser.
`run_reduced_cycles(..., measure_sense=True)` reports the far differential
at the rising half-supply crossing and the interval until the falling one.

With fast devices and maximum wires, moving the driver rows past 32 bits
left 23.4 ps at 256×32 and 25.6 ps at 1024×32. Both passed, but keeping
the rows gave almost 40 ps at each size. Nine delay stages at 2048×16
left 23.8 ps. Eleven keep more headroom there. One B driver at 1024×32
left only 197 mV of split. The split design gives 422 mV or more on the
additional sweep of the four B lines on both sides and the last address.
The split replica subtracts both tied inputs of its wordline NAND from
the dummy load where they exceed 5% of a rail.

### Past 64 bits

Two tracks failed at both 128-bit depths at fast devices with maximum
wire resistance. Keep four and use 21 delay stages through 96 bits and
29 above. The extra stages cover pulse loss even when the near column
has already latched.

### The wide wordline

Keep 18 nm through 32 bits and 54 nm above. At 64 columns a 69.12 µm
line drops from 4.61 to 1.54 kΩ typical, 9.19 to 1.55 kΩ roadmap or 13.0 to
1.89 kΩ maximum.
The wider line costs 1.55 times the wire capacitance. The 512×64
fast maximum-wire experiment with a narrow line reduced the far-column
split from 666 to 163 mV and write margin from 189 to 57 ps. The wide
line stays on the same pitch.

### The Liberty model

[The comparison](sram_wire_results.md) gives the stimulus, measured
delays, margins, energies and estimated periods. `views._RUNS` uses
roadmap wires at each device corner. The 1.25 timing margin covers the
maximum-wire slow runs separately checked at the nominal load and ramp.
The delay and energy tests include independent samples between anchors.
The slow 64×16 PN crossing exceeded the old unguarded clock-high estimate
by 7.7 ps. Raising the base by 6 ps before corner scaling covers it and
the 2048×18 crossing. The latch-close estimate still bounds the runs.

## Minimum-area proof for the bitcell

`chipforge_asap7.verification.sram_6t_minimum` proves that the retained
`sram_cell_6t_122` template needs at least **108 × 270 nm = 0.02916
µm²/bit**, and that the reference cell attains it. This is the
placement-boundary area of one bit, without taps, dummies, array edges or
periphery. It uses the same pinned gdscheck and SMT helpers as the
[NOR ROM proof](rom.md#minimum-area-proof-for-this-topology).

**Its condition.** The cell has an `SRAMDRC` marker, and in the pinned
gdscheck PDK the ordinary gate/fin lattice and ACTIVE enclosure rules exclude
that region. So the proof takes these as template assumptions, not as rules:
- two gate columns on a 54 nm lattice, 20 nm gate length;
- four separate ACTIVE bands in N/P/P/N order, fin counts 2/1/1/2
  (PU/PD/PG sizing of 1/2/2);
- a 27 nm fin lattice, 7 nm fins, and 10 nm ACTIVE enclosure of the outer
  fins;
- rectangular periodic tiling, with the bands separate across the boundary.

The [rule manifest](../src/chipforge_asap7/verification/sram_6t_minimum_rules.json)
separates applicable rules from these policies. Two gate columns give 108 nm.
A fin plus two enclosures is one fin pitch (`7 + 2 × 10 = 27 nm`), so each
band needs one unused fin track: `10 × 27 = 270 nm`. With the 10 nm
enclosure removed, Z3 finds a **108 × 216 nm** abstract model, so this is
not a minimum over all SRAM-rule layouts.

**What is checked.** UNSAT queries exclude a smaller width, height, or
either, and a SAT query binds the model to the actual GDS. Connectivity
extraction requires exactly the six transistors and their 1/2/2 fins, and
ideal-switch checks cover hold and read for both values. Full pinned
gdscheck runs must pass on the leaf and its array (`array_x2x4`). Read
stability, write margin, timing, leakage and PVT are outside the proof, and
the saved Z3 proof terms are not independently checked.

**Running it.** Install Z3 and build gdscheck at revision
`0b383c3b07edd6247586aca812e392928dc3b872`:

```bash
uv run --with gdstk python -m chipforge_asap7.verification.sram_6t_minimum \
  --gds ../OpenFinRAM/tech/gds/srambank_32b_boundary_2.gds \
  --gdscheck-root ../gdscheck --out build/sram_6t_minimum
```

`--z3` and `--gdscheck` select executables; `--cell` and `--array-cell`
select the witnesses. The runner rejects changes to any of the 35 pinned
ASAP7 PDK files. The output holds `report.json`, the SMT queries and solver
outputs, `witness.gds` and the DRC reports. A successful report has status
`proved_for_retained_6t_122_template`.

## Next

- The shortest period a macro runs at: the Liberty's is a formula over `CLK`
  to `DOUT`, and has only been shown to pass.
- A whole-macro LVS at 128 bits.
- 512 x 128: M5 tracks for its data lines. 256 x 60, 62 and 64 do not route
  either (`no M5 track for G1[0]`), though `MAX_BITS_BY_WORDS` offers them.
- Bench results on the macro's extraction (`6t-bench --extraction r|rc`).
- Full benches on the present layout.
- Past 256 word slots a side (4096 words) on the 1:2:2 OpenFinRAM array: the
  shared rank, strips, and centre band already support 512 word slots a side
  (used by `sram6t_hd_4096x128`); only the legacy 1:2:2 `sram6t/array.py`
  still lacks an outer cap tapcell.
- A dashboard row.
