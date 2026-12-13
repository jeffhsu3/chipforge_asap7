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
  later (9, 13 past 32 bits, 21 past 64), ends the request. `PRECHN` is one
  inverter on `EN`; past 32 bits it is a chain of three or five, the last
  two or three in rows of their own ([Precharge](#precharge)).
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

Reduced-netlist SPICE, ps after `CLK`'s rise, as typical / fast / slow. A
latch is shut when `CKP` is within 0.2 V of the supply, the later of its two
clocks:

| Macro | Latches shut | Liberty hold | `PN` low | Liberty min `CLK` high |
|---|---|---|---|---|
| 64 x 2 | 42 / 31 / 57 | 61 / 46 / 85 | 70 / 50 / 100 | 97 / 73 / 137 |
| 512 x 16 | 52 / 41 / 71 | 70 / 54 / 97 | 76 / 52 / 127 | 130 / 97 / 183 |
| 1024 x 16 | 57 / 45 / 78 | 76 / 59 / 107 | 71 / 51 / 112 | 151 / 115 / 214 |
| 256 x 18 | 50 / 38 / 69 | 64 / 49 / 89 | 94 / 68 / 135 | 129 / 98 / 179 |
| 256 x 34 | 47 / 36 / 63 | 65 / 50 / 90 | 91 / 66 / 135 | 146 / 114 / 200 |
| 512 x 34 | 50 / 39 / 68 | 69 / 54 / 95 | 94 / 68 / 139 | 150 / 114 / 211 |
| 1024 x 34 | 57 / 49 / 76 | 83 / 67 / 114 | 100 / 74 / 144 | 178 / 135 / 250 |
| 1024 x 66 | 61 / 52 / 79 | 83 / 68 / 113 | 96 / 75 / 134 | 203 / 158 / 279 |
| 2048 x 98 | 68 / 60 / 82 | 95 / 80 / 127 | 100 / 79 / 135 | 313 / 256 / 414 |

- **Hold.** `WEB`, `ADDR` and `DIN` hold is 1.25 times a model that is at or
  above every run, 40 shapes from 32 x 2 to 2048 x 128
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
  input moving 45 ps passed too. Liberty now asks for 239 ps there.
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
`SEL_R[k]` are each slice's own M3. A strip is 0.756 um tall at 2 bits,
1.404 um at 32, 2.700 um at 64 and 4.644 um at 128.

The slice is sized for its half's wordline at a stage effort of 4
(`MacroSpec.slice`). The driver's rows are cut at 12 fins, the tallest
ACTIVE the public KLayout runset lists. The post-decode NAND is not cut: it
is 12 fins at 64 bits and takes up to 18 (`SLICE_NAND_FINS`, the tallest
device in the released collateral) past that. ACTIVE.W.2 asks only for a
whole number of fins, which gdscheck checks; the public runset reports a NAND
past 12 fins falsely, so such a slice is not `drc_verifiable` there. Where an
effort of 4 would ask for more than 18 fins, from 86 bits, the effort rises:
5.0 at 128 bits.

Each strip has one tap, at its outer end. `build_strips` holds the reach
from the tap to the far end of the last slice within 28 um
(`ONE_TAP_STRIP_UM`), under ACTIVE.LUP.1's 30 um. At 256 word slots a side
the reach is 27.97 um. Past 256 a strip needs a second tap.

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

The predecode groups are `(2, 3)` at 64, `(3, 3)` at 128 and `(2, 2, 3)` at
256. At 512 a row needs 17 levels, past `MAX_RANK_M2_LEVELS` (13), and the
build stops with `NotImplementedError`.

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

A `B` line is an M4 rail along each of the four strips, 1.3 kOhm at 128 word
slots a side, and the trunk and risers to them, 0.3 to 3 kOhm more. From one
driver in the gate rows the rails of 1024 words wait up to 300 ps on that
wire, whatever the driver's size. So where a line's last stage is past 64
fingers, or past 32 in a macro wider than 26 bits (`MacroSpec.b_split`: from
28 bits at 512 and 1024 words, at every width at 2048), its last two stages
are four units, one by each strip (`periphery.b_driver_rows`). At 256 words
and fewer the line keeps one driver, 36 fingers at most: from 56 bits there
are no M5 tracks in the band for the units.

```
[ B/8 ][ T3/4 ][ B/8 ]      one unit: an arm each side of the stage before
```

Each unit drives its own rail. The line's earlier stages stay in the select
row, and `B[j]_T2` reaches the units on an M5 riser and an M4 trunk in each
half's driver row. A half's units stand in one row where a side's four fit
over its strip, else in two (past 66 bits at 1024 words, from about 80 at 2048).

The replica times the same wire. `RB` drives one rail's slice inputs, not all
four (`periphery.split_replica_row`), through a copy of one unit:

```
[RWLR][RPWN][RBX0][ RB ][RB_T3][RBX1]
```

The two loads hang on `RB`'s M2 track every 8 fingers, as far in RC from the
driver as the slices are on half a rail, and `RWLR`'s NAND stands at the far
end, as a strip's last slice does.

With one driver, `RB` drives a load as heavy as the rest of a whole `B` line,
up to 190 fingers, from whichever gate row it was packed into. At 512 words
that put it 11 to 14 um from its load at 28 to 38 and at 60 bits, and `RWLR`
rose 45 to 60 ps after the wordlines. The split took 57 ps off `CLK` to
`DOUT` at 512 x 32 and 73 ps at 512 x 60 (typical), for 1 to 3% more area. At
256 words that wire still costs some widths up to 20 ps. Narrow macros read
8 to 9 ps faster with one driver.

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

| Words x bits | Word slots a side | Macro (um) | Area | um^2/bit | LVS |
|---|---|---|---|---|---|
| 32 x 2 | 4 | 4.806 x 14.040 | 67.5 um^2 | 1.054 | match (9 s) |
| 64 x 2 | 8 | 5.670 x 14.040 | 79.6 um^2 | 0.622 | match (11 s) |
| 64 x 3 | 8 | 5.670 x 15.120 | 85.7 um^2 | 0.447 | match (12 s) |
| 128 x 8 | 16 | 7.398 x 20.952 | 155.0 um^2 | 0.151 | match (65 s) |
| 256 x 2 | 32 | 10.854 x 14.040 | 152.4 um^2 | 0.298 | match (29 s) |
| 512 x 2 | 64 | 17.766 x 14.040 | 249.4 um^2 | 0.244 | match (84 s) |
| 512 x 64 | 64 | 17.766 x 92.664 | 1646.3 um^2 | 0.0502 | DRC + MetalGraph clean |
| 1024 x 3 | 128 | 31.590 x 16.416 | 518.6 um^2 | 0.169 | match (17 min) |
| 1024 x 64 | 128 | 31.590 x 92.664 | 2927.3 um^2 | 0.0447 | DRC + MetalGraph clean |
| 1024 x 128 | 128 | 31.590 x 172.152 | 5438.3 um^2 | 0.0415 | DRC + MetalGraph clean |
| 2048 x 3 | 256 | 59.238 x 17.712 | 1049.2 um^2 | 0.171 | match (64 min) |
| 2048 x 64 | 256 | 59.238 x 93.096 | 5514.8 um^2 | 0.0421 | DRC + MetalGraph clean |
| 2048 x 128 | 256 | 59.238 x 173.016 | 10249.1 um^2 | 0.0391 | DRC + MetalGraph clean |
| 128 x 32 | 16 | 7.398 x 51.624 | 381.9 um^2 | 0.0932 | match (17 min) |

The sizes are the LEF's. DRC on the whole macro finds only the columns' own
tile findings, less M4.AUX. The band is the fixed cost. Its height is
10.6 um at 64 x 2, and at 1024 words 11.9 um at 3 bits, 22.3 um at 64 and
32.6 um at 128. The replica column adds 1.7 to 2.2 um to the band. Each
further bit adds 1.08 um of height, one column in one of the two stacks.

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

The tables from here on, and the Liberty's (`views._RUNS`), are still from
runs with M1 to M3 at 168 Ohm/um and an 18 nm wordline to 64 bits. With both
changed, eight sizes from 1024 x 16 to 2048 x 128 at the three corners read up
to 8% slower, inside the Liberty's 25% margin.

With the RC, every read and write passes at every corner, at every size in the
tables below. `CLK` to `DOUT` at the far column, typical / fast / slow, in ps,
at a 2 ns period, 20 ps slew and 2 fF:

| Words | 2 bits | 8 bits | 16 bits | 18 bits | 32 bits | 34 bits | 64 bits |
|---|---|---|---|---|---|---|---|
| 64 | 236 / 175 / 335 | 258 / 189 / 370 | 289 / 211 / 419 | 301 / 225 / 427 | 313 / 238 / 440 |  |  |
| 128 | 242 / 179 / 345 | 264 / 194 / 379 | 290 / 213 / 423 | 309 / 231 / 439 | 324 / 246 / 458 |  |  |
| 256 | 247 / 181 / 354 | 289 / 219 / 410 | 292 / 216 / 429 | 341 / 262 / 474 | 370 / 289 / 507 | 391 / 308 / 534 | 410 / 323 / 562 |
| 512 | 259 / 190 / 372 | 278 / 205 / 405 | 295 / 220 / 433 | 332 / 247 / 473 | 356 / 270 / 501 | 375 / 286 / 526 | 438 / 348 / 597 |
| 1024 | 287 / 215 / 411 | 306 / 230 / 438 | 325 / 248 / 463 | 366 / 274 / 518 | 391 / 296 / 549 | 408 / 312 / 572 | 473 / 376 / 642 |
| 2048 | 354 / 266 / 502 | 373 / 284 / 529 | 392 / 302 / 554 | 434 / 330 / 610 | 460 / 357 / 639 | 478 / 372 / 662 | 570 / 467 / 757 |

The steps in width are the generator's: the driver rows and a second `SAE`
riser at 18 bits, and a longer `SAE` pulse at 34, 66 and 98. 64 words past 16
bits are simulated only to interpolate; 256 x 64 does not route
([Next](#next)).

Inside some of the widest macros the wordlines, bitlines and `SAE` meet like
this, in ps after `CLK`. The bitline split is `|BL - BLN|` when each column's
`SAE` crosses half VDD:

| Macro | Corner | CLK to DOUT, near / far | Wordline at half VDD, near / far | Bitline split at SAE, near / far | Write margin |
|---|---|---|---|---|---|
| 512 x 64 | typical | 383 / 438 ps | 206–207 / 249–250 ps | 684–687 / 510–517 mV | 183 ps |
| 512 x 64 | fast | 290 / 348 ps | 166–168 / 210–212 ps | 752–753 / 453–470 mV | 89 ps |
| 512 x 64 | slow | 540 / 597 ps | 277–278 / 319–320 ps | 610–612 / 527–531 mV | 310 ps |
| 2048 x 64 | typical | 514 / 570 ps | 285–312 / 328–354 ps | 371–431 / 210–268 mV | 307 ps |
| 2048 x 64 | fast | 409 / 467 ps | 251–282 / 296–327 ps | 365–479 / 134–229 mV | 215 ps |
| 2048 x 64 | slow | 700 / 757 ps | 353–377 / 395–419 ps | 345–377 / 258–289 mV | 430 ps |
| 1024 x 128 | typical | 506 / 633 ps | 254–292 / 322–359 ps | 631–666 / 417–532 mV | 247 ps |
| 1024 x 128 | fast | 402 / 532 ps | 215–258 / 285–329 ps | 682–741 / 382–587 mV | 136 ps |
| 1024 x 128 | slow | 687 / 818 ps | 325–358 / 392–425 ps | 561–584 / 445–501 mV | 405 ps |
| 2048 x 128 | typical | 610 / 737 ps | 360–368 / 427–436 ps | 454–468 / 272–289 mV | 350 ps |
| 2048 x 128 | fast | 500 / 631 ps | 331–344 / 401–415 ps | 467–508 / 229–268 mV | 231 ps |
| 2048 x 128 | slow | 807 / 938 ps | 425–430 / 491–496 ps | 408–413 / 306–312 mV | 508 ps |

The smallest far split of any macro is 2048 x 64's at the fast corner, 134 mV.
The write margin is measured from the wordline's fall at the band, so for
the far column it is approximate.

### The Liberty model

`estimate_timing` takes `CLK` to `DOUT` and the read and write energies from
these runs (`views._RUNS`), interpolated in columns within one kind of stack
and in depth, with a margin of 1.25 (`MARGIN`) on the delay. At shapes it is
not given it is within 3% below and 5% above the run before the margin
(`SRAM6T_CHECK_RUNS` in `tests/test_sram_liberty.py`). Some values, at 20 ps
slew and 2 fF:

| Macro | Liberty, typical | Reduced run | Liberty min period, typical / fast / slow |
|---|---|---|---|
| 64 x 16 | 361 ps | 289 ps | 530 / 389 / 766 ps |
| 512 x 16 | 368 ps | 295 ps | 620 / 462 / 899 ps |
| 512 x 32 | 445 ps | 356 ps | 721 / 545 / 1014 ps |
| 512 x 64 | 548 ps | 438 ps | 871 / 683 / 1194 ps |
| 1024 x 64 | 591 ps | 473 ps | 1014 / 794 / 1390 ps |
| 2048 x 64 | 712 ps | 570 ps | 1341 / 1065 / 1819 ps |
| 1024 x 128 | 791 ps | 633 ps | 1341 / 1098 / 1767 ps |
| 2048 x 128 | 921 ps | 737 ps | 1677 / 1381 / 2202 ps |

Load costs 2.0 / 1.3 / 3.3 ps a fF at the column's foot, and up to 4 ps more
at the far end of a 64-column stack, whose `DOUT` riser is 6.5 kOhm. Against
runs at 0.5 to 32 fF (512 x 16) and at 8 and 32 fF (1024 x 128) the tables are
25 to 32% above in delay and 7% or more above in transition time.

Energy, read / write, in pJ, with no `DOUT` moving (the Liberty adds that per
pin). A read costs a little more than a write: it swings the bitline pairs of
all four mux columns of each bit.

| Macro | Typical | Fast | Slow |
|---|---|---|---|
| 64 x 16 | 0.15 / 0.13 | 0.20 / 0.18 | 0.11 / 0.10 |
| 512 x 32 | 0.52 / 0.48 | 0.70 / 0.65 | 0.40 / 0.37 |
| 512 x 64 | 1.07 / 0.99 | 1.54 / 1.43 | 0.79 / 0.73 |
| 1024 x 64 | 1.63 / 1.55 | 2.38 / 2.27 | 1.18 / 1.13 |
| 1024 x 128 | 3.28 / 3.03 | 4.95 / 4.57 | 2.34 / 2.17 |
| 2048 x 128 | 6.22 / 6.00 | 9.92 / 9.60 | 4.17 / 4.04 |

The estimate still leaves out extracted wires: the RC is a per-um estimate.

The minimum period is a formula over `CLK` to `DOUT`, not a measured limit.
Eleven macros from 64 x 16 to 2048 x 128 read and write correctly when clocked
at it, at all three corners, in the same reduced netlist and with the same
`CLK` to `DOUT` as at 2 ns to within 1.1 ps. How much shorter they would run was
not searched.

### Precharge

`PRECHN` drives 48 fins a bit and the controller's interlock: 3,136 fins at
64 bits, 6,216 at 128. To 16 bits it is one inverter among the controller's
gates. Past that, three things are in the way:

- **The line up a stack.** The leaves' 18 nm M3 track is 16.1 kOhm at 64
  columns, 8.1 kOhm for a stack's two.
- **The band.** From the one driver among the controller's gates the net
  crosses the control end on 24 nm M4 and M5 and 18 nm M3: 2.0 to 2.4 kOhm
  to each stack's lines.
- **The driver.** One 12-finger inverter, at a fanout near 90 at 128 bits.

With the line and the band's wiring in the reduced netlist, a 128-bit macro
built that way does not read its far column at typical: `PRECHN` at the
upper stack's foot crosses half VDD 399 ps after `CLK`, the far bitlines
never fall below 0.54 V and have split 100 mV when `SAE` fires. Built
that way, 512 x 64 and 1024 x 64 do not read theirs at the fast corner. At 32
bits they read, but the far column's precharge turns off 50 to 110 ps after
its wordline rises, at 1024 words after `SAE`. So past 16 bits
(`PRECHN_ROWS_BITS`, `MacroSpec.prechn_rows`):

- **Strap.** A 126 nm M3 strap stands 18 nm from each `PRECHN` track, on the
  array's side, in the columns, the end rows and the band's stub. It is
  joined to the track everywhere but beside a leaf's V2: a V2 has to be
  flush with its M3 on a pair of sides, so the join stops 18 nm short of
  each via. A stack's two lines are about 0.5 kOhm at 64 columns.
- **Chain.** `EN` to `PRECHN` is three or five inverters, tapered to a last
  stage at a fanout of 6 (`PRECHN_FANOUT`): 3, 8 and 20 fingers at 18 bits,
  3, 12 and 36 at 34, 2, 5, 12, 30 and 66 at 64, and 3, 7, 20, 50 and 130 at
  128.
- **Rows.** The last three stages of five, or two of three, are drawn in the
  two [driver rows](#control-end), half in each (6, 15 and 33 fingers at 64
  bits, 10, 25 and 65 at 128), one at the control end's foot and one at its
  top, the last stage beside the spine's middle.
- **Risers.** Each of the spine's two lines takes two M5 risers.

From a row's output bars to its stack's lines the timing model takes 220 ohm
up and 180 down (`PRECHN_FEED_OHM`). `scripts/sram6t_band_feed.py`, a resistor
network of the net's M2 to M5 in a built macro's band, gives 160 to 218 and 120
to 179 over 26 sizes from 64 x 18 to 2048 x 128.

Past 16 bits the reduced netlist keeps this wiring: `PRECHN`, `YSEL` and
`YSELN` up each stack as ladders with the columns' gates on their taps, the
band's feed to each stack's foot (`MacroSpec.prechn_feed_ohm`), the
net that reaches the rows and each row's track onto its last stage's gates
(`MacroSpec.prechn_row_wiring`). At 1024 x 128, ps after `CLK`:

| Corner | `PRECHN` off at the driver / the stack's foot / the far column | Wordline, near / far | Far bitline split at `SAE` |
|---|---|---|---|
| typical | 106 / 121 / 221 ps | 254–292 / 322–359 ps | 417–532 mV |
| fast | 88 / 103 / 220 ps | 215–258 / 285–329 ps | 382–587 mV |
| slow | 138 / 154 / 245 ps | 325–358 / 392–425 ps | 445–501 mV |

### The sense pulse

`SAE` is a pulse: it rises at `SAMPLE` and falls `done_delay` inverters later,
at `DONE`. It thins on its way up a stack, a line of 24 nm M5 with a sense
amplifier's 18 fins on it every um, and an amplifier needs about 20 ps of it
over half the supply to latch: at the fast corner every run whose far pulse
had 11 ps or less failed, and every one with 18 ps or more read. Its peak does
not tell them apart. Driven from the mode row through the band's
trunk and risers, the pulse did not reach the far column of several macros at
the fast corner. Two things fix it:

- **Driver rows.** Past 16 bits `SAE`'s last two stages stand beside
  `PRECHN`'s in the two driver rows, one by each stack
  (`SAE_ROW_STAGES`). Only the stage before crosses the control end. A row's
  feed to its stack is 400 ohm up and 310 down on two risers, 295 and 245 on
  four (`SAE_FEED_OHM`).
- **Length.** `auto_done_delay` grows with the stack.

| Bits | `done_delay` | `SAE` risers a stack | At the driver, fast corner | At the far column, fast corner |
|---|---|---|---|---|
| to 16 | 11 | 1, from the mode row | 38 ps | 25 to 37 ps |
| 18 to 32 | 11 | 2 | 43 ps | 38 to 42 ps |
| 34 to 64 | 17 | 2 | 61 ps | 43 to 58 ps |
| 66 to 96 | 27 | 4 | 82 ps | 59 to 76 ps |
| 98 to 128 | 35 | 4 | 100 ps | 54 to 81 ps |

The fast corner is the hardest, because the delay chain is at its quickest
there. Shorter pulses fail it: 13 inverters at 256 x 32 from the mode row, and
25 at 1024 x 128. 15 pass at 512 x 64 and 29 at 1024 x 128. At
1024 x 16 and 2048 x 16, where the far pulse is the shortest (25 ps), 9
inverters read and 7 do not.

### Past 64 bits

At 1024 and 2048 words a macro goes to 128 bits. A 128-bit stack is 64
columns a half: 69 um of wordline and of `SAE` riser. Built as a 64-bit
stack is, it fails the reduced-RC run at typical. The far bit never reads,
and a far write of 0 fails:

- The bitcell's 18 nm wordline is 16.1 kOhm from end to end. Even at the
  11.6 kOhm it was first taken for, a 340 ps wordline pulse peaks at 0.55 V
  at the far column.
- `SAE`, then a pulse of about 70 ps on two M5 risers, reaches the far column
  at 0.32 V.

A longer sense delay alone, or more risers alone, does not recover the read:
the far bitlines have split 53 to 93 mV when `SAE` fires, because the
wordline is late. So a stack past 64 bits has the wide wordline, and
(`periphery.WIDE_STACK_BITS`) changes these too:

| | To 64 bits | Past 64 bits |
|---|---|---|
| `done_delay` | 11, or 17 past 32 bits | 27, or 35 past 96 |
| `SAE` risers on M5 | 1, or 2 past 16 bits | 4 |

### The wide wordline

Past 32 bits (`periphery.WIDE_WORDLINE_BITS`) the wordline is 54 nm of M3,
drawn over the bitcell's 18 (`ColumnSpec.wordline_m3`). A 64-bit stack reads
without it, but at the fast corner with little to spare:

| Fast corner | Far bitline split at `SAE`, 18 / 54 nm | Write margin | CLK to DOUT |
|---|---|---|---|
| 512 x 64 | 254 / 741 mV | 30 / 185 ps | 350 / 351 ps |
| 1024 x 64 | 127 / 602 mV | 52 / 223 ps | 382 / 387 ps |
| 2048 x 64 | 96 / 412 mV | 150 / 353 ps | 486 / 503 ps |

From 60 to 64 bits its load would ask the post-decode NAND for 14 fins; a
stage effort of 4.25 holds it at 12, the tallest the public runset lists. (The
runs above had 14.)

The wide wordline is three bitcell widths on the same track, in the rows and
across the end rows, 54 nm from the next wordline. The deck does not check
M3 under the SRAM marker, so a test measures it on a drawn macro: each
wordline is one line the height of its half, and no other M3 comes within
72 nm of it (the deck's M3 spaces are 18 to 31 nm).

Its resistance is 37 Ohm/um against 233: the released extraction takes 5 nm
off a wire's drawn width and gives wide copper a lower resistivity
(`verification.stack.wire_ohm_per_um`). Its capacitance is the 0.2 fF/um wire
figure times 1.55
(`WIDE_WORDLINE_CAP_RATIO`): the ratio of the two widths in a field solve
(`scripts/sram6t_wordline_cap.py`, FasterCap) of one wordline among its
neighbours, over the array's own M1 and M2 and under the columns' M4 ties,
0.185 against 0.119 fF/um. The wordline driver is sized for the same wire:
37.4 fF a half at 128 bits (see [Wordline strips](#wordline-strips) for its
NAND).

Past 64 bits every read and write of the reduced-RC run passes at every
corner, far column:

| Macro | CLK to DOUT, typical / fast / slow | Write margin, typical / fast / slow |
|---|---|---|
| 1024 x 66 | 472 / 372 / 644 ps | 301 / 222 / 429 ps |
| 1024 x 96 | 542 / 440 / 721 ps | 282 / 192 / 420 ps |
| 1024 x 98 | 550 / 448 / 730 ps | 310 / 212 / 458 ps |
| 1024 x 128 | 633 / 532 / 818 ps | 247 / 136 / 405 ps |
| 2048 x 66 | 580 / 475 / 769 ps | 403 / 327 / 524 ps |
| 2048 x 96 | 677 / 573 / 872 ps | 405 / 319 / 540 ps |
| 2048 x 98 | 693 / 589 / 889 ps | 469 / 371 / 618 ps |
| 2048 x 128 | 737 / 631 / 938 ps | 350 / 231 / 507 ps |

One macro of 128 bits is smaller than two of 64 and slower. At 1024 words it
is 5438.3 um^2 against 5854.5 (7% less), and its Liberty `CLK` to `DOUT` at
typical is 791 ps against 591. The provider takes the one macro: a word of
65 to 128 bits at 1024 or 2048 words is a single slice, and a wider word is
cut evenly (148 bits is two slices of 74).

What is checked at 128 bits, at 1024 and 2048 words: DRC (the columns' own
findings only), one root a supply, each right-strip `B` rail on the control
end's, and the M3 clearance above; the centre band's LVS; and the column's LVS
with the wide wordline. The whole macro's LVS is not run past 3 bits at these
depths. 512 x 128 does not route: its stacks have no M5 tracks left for the
data lines (512 x 96 does).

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

- `B` drivers at 256 words. Split there too, 256 x 32 reads 32 ps faster at
  typical and 256 x 60 28 ps, and 256 x 64 7 ps slower. Where one driver
  stays, packing `RB` beside its load would take up to 20 ps off some widths,
  256 x 8 among them.
- Thin margins, both at the fast corner: 2048 x 64's far bitlines have split
  134 mV when `SAE` fires, and to 16 bits at 1024 and 2048 words the far
  column's pulse is 25 ps, one step of `done_delay` above the shortest that
  reads.
- The shortest period a macro runs at: the Liberty's is a formula over `CLK`
  to `DOUT`, and has only been shown to pass.
- A whole-macro LVS at 128 bits.
- 512 x 128: M5 tracks for its data lines. 256 x 60, 62 and 64 do not route
  either (`no M5 track for G1[0]`), though `MAX_BITS_BY_WORDS` offers them.
- Bench results on the macro's extraction (`6t-bench --extraction r|rc`).
- Full benches on the present layout.
- Past 256 word slots a side (4096 words): a rank on more M2 levels or other
  layers, and a second strip tap.
- A dashboard row.
