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
  the cap; one M1.S.4 and one V0.M1.AUX.3 in the logic.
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
  at 1024 x 64 that was 141 tracks against 85. At 2048 words the spine is out
  of a row's reach and the rows stand at the left.

Reduced-netlist SPICE, ps after `CLK`'s rise, as typical / fast / slow. A
latch is shut when `CKP` is within 0.2 V of the supply, the later of its two
clocks:

| Macro | Latches shut | Liberty hold | `PN` low | Liberty min `CLK` high |
|---|---|---|---|---|
| 64 x 2 | 40 / 30 / 55 | 57 / 43 / 81 | 68 / 51 / 97 | 97 / 73 / 137 |
| 512 x 16 | 51 / 40 / 70 | 64 / 51 / 90 | 115 / 86 / 164 | 158 / 118 / 222 |
| 512 x 32 | 50 / 41 / 67 | 72 / 58 / 99 | 118 / 88 / 169 | 155 / 116 / 219 |
| 256 x 34 | 46 / 36 / 62 | 62 / 48 / 87 | 88 / 63 / 130 | 140 / 106 / 199 |
| 512 x 64 | 54 / 45 / 72 | 72 / 59 / 100 | 89 / 68 / 127 | 188 / 142 / 264 |
| 1024 x 64 | 62 / 53 / 80 | 82 / 68 / 112 | 96 / 74 / 134 | 213 / 161 / 301 |
| 1024 x 128 | 72 / 65 / 87 | 97 / 83 / 131 | 106 / 87 / 141 | 288 / 221 / 401 |

- **Hold.** `WEB`, `ADDR` and `DIN` hold is 1.25 times a model that is at or
  above every run in the table (`views._LATCH_CLOSE_PS` and
  `latch_clock_wire_ps`). At 1024 x 128 and the slow corner an input that
  moves 55 ps after `CLK` still corrupts the access.
- **`CLK` high.** `CLK` has to stay high until `PN` is low. If it falls
  sooner `LCK` falls with it, and the latches can open inside the access. The
  Liberty `min_pulse_width_high` covers this (`views.clk_to_pn_ps`); half of
  the minimum period is above it at every size and corner. At 512 x 64 and
  the slow corner, with `WEB` or `ADDR` moving at the Liberty hold time, the
  accesses fail with `CLK` high for 45 or 60 ps and pass at 80 ps (`WEB`) and
  145 ps (all three pins); Liberty asks for 264 ps. With no input moving
  45 ps passes too.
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
  ACTIVE.LUP.1 wants every active within 30 um of it. The replica's `RB`
  load is cut past 400 fingers (`MAX_LOAD_FINGERS`), or past what a narrower
  row holds (320 at 64 word slots a side), into `RBX0`, `RBX1`, ... to fit
  those rows.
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
- **Precharge rows.** Past 32 bits two more rows drive `PRECHN`
  (`MacroSpec.prechn_row`): one over the enable latch at the foot and one at
  the top, each with its last stage centred under the spine
  ([Precharge](#precharge)). The enable latch stays at the foot because
  its row's clock column reaches the row's outer edge: only a row on the
  same clock could stand back to back with it, and the other latches' clock
  is `LCK`.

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
M5 to the stack's far edge as `DOUT<i>`. `OE` and `OEB` are tied to the
spine's supply lines. `SAE` takes one riser to 32 bits, two to 64 and four
past that (`MacroSpec.sae_m5_tracks`). Past 32 bits each `PRECHN` track
takes a 126 nm strap ([Precharge](#precharge)); past 64 bits the wordlines
are drawn 54 nm wide ([Past 64 bits](#past-64-bits)).

The jogs go where the spine leaves M4 free: `WRENAN`, `WRENA` and `D`
0.144–0.240 um up the column, and `SAE`, `Q`, `OE` and `OEB` 0.81–1.08 um
up. `jogs.pack_on_tracks` packs them on the M4 tracks, ends on the 54 nm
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
| 32 x 2 | 4 | 4.806 x 14.040 | 67.5 um^2 | 1.054 | match (4 s) |
| 64 x 2 | 8 | 5.670 x 14.040 | 79.6 um^2 | 0.622 | match (5 s) |
| 64 x 3 | 8 | 5.670 x 15.120 | 85.7 um^2 | 0.447 | match (5.7 s) |
| 128 x 8 | 16 | 7.398 x 20.952 | 155.0 um^2 | 0.151 | match (31 s) |
| 256 x 2 | 32 | 10.854 x 14.040 | 152.4 um^2 | 0.298 | match (15 s) |
| 512 x 2 | 64 | 17.766 x 14.472 | 257.1 um^2 | 0.251 | match (51 s) |
| 512 x 64 | 64 | 17.766 x 91.800 | 1630.9 um^2 | 0.0498 | DRC + MetalGraph clean |
| 1024 x 3 | 128 | 31.590 x 16.416 | 518.6 um^2 | 0.169 | match |
| 1024 x 64 | 128 | 31.590 x 93.096 | 2940.9 um^2 | 0.0449 | DRC + MetalGraph clean |
| 1024 x 128 | 128 | 31.590 x 173.016 | 5465.6 um^2 | 0.0417 | DRC + MetalGraph clean |
| 2048 x 3 | 256 | 59.238 x 17.712 | 1049.2 um^2 | 0.171 | match (72 min) |
| 2048 x 64 | 256 | 59.238 x 98.280 | 5821.9 um^2 | 0.0444 | DRC + MetalGraph clean |
| 2048 x 128 | 256 | 59.238 x 182.088 | 10786.5 um^2 | 0.0411 | DRC + MetalGraph clean |
| 128 x 32 | 16 | 7.398 x 50.760 | 375.5 um^2 | 0.0917 | match (500 s) |

The sizes are the LEF's. DRC on the whole macro finds only the columns' own
tile findings, less M4.AUX. The band is the fixed cost. Its height is
10.6 um at 64 x 2, and at 1024 words 11.9 um at 3 bits, 22.7 um at 64 and
33.5 um at 128. The replica column adds 1.7 to 2.2 um to the band. Each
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
the end. These runs are `estimate_timing`'s depth anchors (`views.CORNERS`,
`CORNERS_WL64`, `CORNERS_WL128`, `CORNERS_WL256`).

With the drawn replica column, every check passes with zero cell errors:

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
`ceil(bits/2) - 1` at the far end of the upper stack. The wordline and the
M5 risers for `SAE`, `WRENA`, `DL` and `DOUT` are distributed RC. With
lumped wires (`wire_model="bench"`) it matches the full bench:

| Typical | Reduced, CLK to DOUT | Full bench | Reduced, write margin | Full bench |
|---|---|---|---|---|
| 512 x 2 | 262.2 ps | 262.5 ps | 157.7 ps | 157.8 ps |
| 2048 x 2 | 323.7 ps | 324.1 ps | 142.2 ps | 142.5 ps |

At 64 bits, with the RC, every read and write passes at every corner. The
far column's wordline arrives 42–45 ps late, and `SAE` 24–28 ps late. The
bitline split is `|BL - BLN|` when each column's `SAE` crosses half VDD:

| Macro | Corner | CLK to DOUT, near / far | Wordline at half VDD, near / far | Bitline split at SAE, near / far | Write margin |
|---|---|---|---|---|---|
| 512 x 64 | typical | 370 / 441 ps | 180 / 223 ps | 687–690 / 497–501 mV | 157.9 ps |
| 512 x 64 | fast | 275 / 335 ps | 138 / 183 ps | 759–761 / 451–455 mV | 64.8 ps |
| 512 x 64 | slow | 530 / 622 ps | 251 / 293 ps | 609–611 / 513–517 mV | 281.1 ps |
| 2048 x 64 | typical | 469 / 540 ps | 210 / 253 ps | 471–473 / 296–297 mV | 164.8 ps |
| 2048 x 64 | fast | 355 / 415 ps | 167 / 212 ps | 551–554 / 280–282 mV | 79.1 ps |
| 2048 x 64 | slow | 662 / 754 ps | 285 / 327 ps | 391–393 / 298–300 mV | 283.0 ps |

The write margin is measured from the wordline's fall at the band, so for
the far column it is approximate. Wire RC is not most of the cost of width.
Before the precharge rows, 512 x 64 at typical was 155 ps slower than 512 x 2
with lumped wires, and the RC added another 76 ps.

`views._WIDTH_ANCHORS` (to 32 bits) and `views._STRAPPED_WIDTH_ANCHORS` (34
to 64, with the [precharge rows](#precharge)) hold a sweep of these runs at
every corner. Each anchor is the far column's `CLK` to `DOUT` less the same
netlist's at 2 bits (at 8 slots, 32 bits and over are simulated only to
interpolate):

| Word slots a side | Corner | At 2 bits | +8 bits | +16 bits | +32 bits | +34 bits | +64 bits |
|---|---|---|---|---|---|---|---|
| 8 | typical / fast / slow | 237.9 / 177.7 / 336.9 ps | 33.2 / 24.7 / 49.0 | 73.8 / 55.5 / 109.2 | 113.2 / 87.8 / 161.1 | 98.5 / 73.9 / 146.1 | 148.6 / 118.4 / 206.3 |
| 64 | typical / fast / slow | 269.4 / 199.8 / 383.3 ps | 36.5 / 27.4 / 53.5 | 73.6 / 55.5 / 108.6 | 119.8 / 92.9 / 170.4 | 106.8 / 80.6 / 156.8 | 171.1 / 135.2 / 238.8 |
| 256 | typical / fast / slow | 349.8 / 259.1 / 501.0 ps | 36.2 / 27.2 / 53.3 | 72.9 / 55.1 / 107.9 | 117.3 / 91.6 / 165.7 | 124.5 / 99.5 / 173.1 | 189.8 / 156.3 / 253.3 |

From 34 to 64 bits the delay is a straight line in width: 512 x 48, 56 and 62
at typical are within 1.5 ps of it.

`estimate_timing` adds the anchor for its width, interpolated in columns and
depth, to the 2-bit depth anchor, with a margin of 1.25 (`MARGIN`). Its
Liberty is 14–23% above the reduced runs at every width, depth and corner.
Some values, at 20 ps slew and 2 fF:

| Macro | Liberty, typical | Reduced run | Liberty min period, slow |
|---|---|---|---|
| 64 x 16 | 379.8 ps | 311.7 ps | 786 ps |
| 512 x 16 | 420.1 ps | 343.0 ps | 971 ps |
| 512 x 64 | 542.0 ps | 440.5 ps | 1216 ps |
| 2048 x 64 | 642.4 ps | 539.6 ps | 1768 ps |

The estimate still leaves out bitline RC in the 2-bit anchors (with it, the
reduced netlist at 2 bits is 8, 7, 12 and 26 ps slower than the full benches
at 64, 512, 1024 and 2048 words, typical) and extracted wires: the RC is a
per-um estimate. The full benches behind those anchors predate the access
latches' move to `LCK`, which made the reduced 2-bit runs 2 to 6 ps faster.

### Precharge

`PRECHN` drives 48 fins a bit and the controller's interlock: 3,136 fins at
64 bits, 6,216 at 128. To 32 bits it is one inverter among the controller's
gates. Past that, three things are in the way:

- **The line up a stack.** The leaves' 18 nm M3 track is 11.6 kOhm at 64
  columns, 5.8 kOhm for a stack's two.
- **The band.** From the one driver among the controller's gates the net
  crosses the control end on 24 nm M4 and M5 and 18 nm M3: 2.0 to 2.4 kOhm
  to each stack's lines.
- **The driver.** One 12-finger inverter, at a fanout near 90 at 128 bits.

With the line and the band's wiring in the reduced netlist, a 128-bit macro
built that way does not read its far column at typical: `PRECHN` at the
upper stack's foot crosses half VDD 399 ps after `CLK`, the far bitlines
never fall below 0.54 V and have split 100 mV when `SAE` fires. Built
that way, 512 x 64 and 1024 x 64 do not read theirs at the fast corner. So
past 32 bits (`MacroSpec.prechn_rows`):

- **Strap.** A 126 nm M3 strap stands 18 nm from each `PRECHN` track, on the
  array's side, in the columns, the end rows and the band's stub. It is
  joined to the track everywhere but beside a leaf's V2: a V2 has to be
  flush with its M3 on a pair of sides, so the join stops 18 nm short of
  each via. A stack's two lines are about 0.7 kOhm at 64 columns.
- **Chain.** `EN` to `PRECHN` is three or five inverters, tapered to a last
  stage at a fanout of 6 (`PRECHN_FANOUT`): 3, 12 and 36 fingers at 34 bits,
  2, 5, 12, 30 and 66 at 64, and 3, 7, 20, 50 and 130 at 128.
- **Rows.** The last three stages of five, or two of three, are drawn in two
  rows, half in each (6, 15 and 33 fingers at 64 bits, 10, 25 and 65 at
  128), one at the control end's foot and one at its top, the last stage
  centred under the spine. A long inverter's gate is one strip of local
  interconnect, about 20 Ohm a finger, and its output one M2 bar a band,
  9 Ohm a finger, so these gates take a gate contact and an output column on
  M3 every 8 fingers (`Gate.taps`).
- **Risers.** Each of the spine's two lines takes two M5 risers.

From a row's output bars to its stack's lines, the drawn band is under the
figures the timing model uses (`MacroSpec.prechn_feed_ohm`), in ohm from
`scripts/sram6t_band_feed.py`, a resistor network of the net's M2 to M5 in a
built macro's band:

| Macro | Upper stack, drawn / model | Lower stack, drawn / model |
|---|---|---|
| 256 x 34 | 181–200 / 220 | 123–141 / 153 |
| 512 x 34 | 160–179 / 220 | 127–146 / 153 |
| 512 x 64 | 146–157 / 187 | 108–119 / 128 |
| 1024 x 64 | 148–160 / 187 | 114–125 / 128 |
| 2048 x 64 | 164–175 / 187 | 114–126 / 128 |
| 1024 x 128 | 154–160 / 165 | 102–108 / 111 |

Past 32 bits the reduced netlist keeps this wiring: `PRECHN`, `YSEL` and
`YSELN` up each stack as ladders with the columns' gates on their taps, the
band's feed to each stack's foot (`MacroSpec.prechn_feed_ohm`), the
net that reaches the rows and each row's track onto its last stage's gates
(`MacroSpec.prechn_row_wiring`). At 1024 x 128, ps after `CLK`:

| Corner | `PRECHN` off at the driver / the stack's foot / the far column | Wordline, near / far | Far bitline split at `SAE` |
|---|---|---|---|
| typical | 109 / 119 / 214 ps | 209 / 277 ps | 442 mV |
| fast | 92 / 101 / 211 ps | 167 / 237 ps | 428 mV |
| slow | 140 / 151 / 239 ps | 282 / 349 ps | 454 mV |

To 32 bits the netlist takes these wires as capacitance, as its anchors are
taken; see [Next](#next).

### Past 64 bits

At 1024 and 2048 words a macro goes to 128 bits. A 128-bit stack is 64
columns a half: 69 um of wordline and of `SAE` riser. Built as a 64-bit
stack is, it fails the reduced-RC run at typical. The far bit never reads,
and a far write of 0 fails:

- The bitcell's 18 nm wordline is 11.6 kOhm from end to end. A 340 ps
  wordline pulse peaks at 0.55 V at the far column.
- `SAE` is a pulse of about 70 ps on two M5 risers and reaches the far
  column at 0.32 V.

A longer sense delay alone, or more risers alone, does not recover the read:
the far bitlines have split 53 to 93 mV when `SAE` fires, because the
wordline is late. So a stack past 64 bits (`periphery.WIDE_WORDLINE_BITS`)
changes these together:

| | To 64 bits | Past 64 bits |
|---|---|---|
| Wordline on M3 | the bitcell's 18 nm | 54 nm, drawn over it (`ColumnSpec.wordline_m3`) |
| `done_delay` | 9, or 13 past 32 bits | 21 |
| `SAE` risers on M5 | 1, or 2 past 32 bits | 4 |

The wide wordline is three bitcell widths on the same track, in the rows and
across the end rows, 54 nm from the next wordline. The deck does not check
M3 under the SRAM marker, so a test measures it on a drawn macro: each
wordline is one line the height of its half, and no other M3 comes within
72 nm of it (the deck's M3 spaces are 18 to 31 nm).

Its resistance is the layer's sheet resistance over its width, 56 Ohm/um
against 168. Its capacitance is the 0.2 fF/um wire figure times 1.55
(`WIDE_WORDLINE_CAP_RATIO`): the ratio of the two widths in a field solve
(`scripts/sram6t_wordline_cap.py`, FasterCap) of one wordline among its
neighbours, over the array's own M1 and M2 and under the columns' M4 ties,
0.185 against 0.119 fF/um. The wordline driver is sized for the same wire:
37.4 fF a half at 128 bits (see [Wordline strips](#wordline-strips) for its
NAND).

Every read and write of the reduced-RC run passes at every corner, far
column:

| Macro | CLK to DOUT, typical / fast / slow | Write margin, typical / fast / slow |
|---|---|---|
| 1024 x 66 | 471.5 / 356.1 / 668.4 ps | 239.6 / 162.0 / 364.2 ps |
| 1024 x 96 | 537.8 / 412.6 / 753.3 ps | 213.4 / 122.9 / 349.8 ps |
| 1024 x 128 | 615.0 / 481.0 / 849.3 ps | 166.0 / 50.1 / 316.5 ps |
| 2048 x 66 | 537.7 / 410.8 / 755.8 ps | 224.0 / 150.2 / 340.8 ps |
| 2048 x 96 | 606.1 / 469.2 / 842.7 ps | 201.1 / 111.5 / 334.9 ps |
| 2048 x 128 | 686.1 / 541.2 / 941.0 ps | 153.1 / 43.2 / 302.4 ps |

At 66 bits the delay is within a few ps of 64 bits': the later `SAE` takes
what the faster wordline gives. The fast corner's write margin at 128 bits,
43 to 50 ps, is the least of any macro (512 x 64 has 64.8 ps).

`views._WIDE_WIDTH_ANCHORS` holds these runs less the 2-bit ones. It is a
table of its own, because the delay does not carry on from the 64-bit column:

| Word slots a side | Corner | At 2 bits | +66 bits | +96 bits | +128 bits |
|---|---|---|---|---|---|
| 128 | typical / fast / slow | 299.1 / 221.2 / 427.0 ps | 172.4 / 135.0 / 241.4 | 238.7 / 191.5 / 326.2 | 315.9 / 259.8 / 422.3 |
| 256 | typical / fast / slow | 349.8 / 259.1 / 501.0 ps | 187.9 / 151.7 / 254.7 | 256.2 / 210.1 / 341.7 | 336.2 / 282.1 / 440.0 |

The Liberty is 18 to 23% above these runs:

| Macro | Liberty, typical | Reduced run | Liberty min period, typical / fast / slow |
|---|---|---|---|
| 1024 x 66 | 575.0 ps | 471.5 ps | 998 / 753 / 1408 ps |
| 1024 x 128 | 754.4 ps | 615.0 ps | 1297 / 1009 / 1790 ps |
| 2048 x 66 | 640.0 ps | 537.7 ps | 1258 / 950 / 1773 ps |
| 2048 x 128 | 825.4 ps | 686.1 ps | 1565 / 1214 / 2161 ps |

The runs above are clocked at 2000 ps. Clocked at the Liberty's minimum
period instead, these macros pass at every corner, their delays within
1.5 ps and their write margins within 1 ps of the runs above. So do
512 x 2, 512 x 32, 256 x 34 and the 64-bit macros at 512, 1024 and 2048
words.

One macro of 128 bits is smaller than two of 64 and slower. At 1024 words it
is 5465.6 um^2 against 5881.8 (7% less), and its Liberty `CLK` to `DOUT` at
typical is 754 ps against 579. The provider takes the one macro: a word of
65 to 128 bits at 1024 or 2048 words is a single slice, and a wider word is
cut evenly (148 bits is two slices of 74).

What is checked at 128 bits, at 1024 and 2048 words: DRC (the columns' own
findings only), one root a supply, each right-strip `B` rail on the control
end's, and the M3 clearance above; the centre band's LVS at 1024 x 128; and
the column's LVS with the wide wordline. The whole macro's LVS is not run
past 3 bits at these depths. 512 x 128 does not route: its stacks have no M5
tracks left for the data lines (512 x 96 does).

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

- Long gates. `B[j]` and `RB` are inverters of 72 to 432 fingers on one gate
  contact and one output column, about 20 Ohm of gate strip and 9 Ohm of
  output bar a finger, and the netlist takes them as ideal. `Gate.taps`
  contacts and taps a gate every few fingers.
- A whole-macro LVS at 128 bits.
- 512 x 128: M5 tracks for its data lines. 256 x 64 does not route either
  (`no M5 track for G1[0]`), though `MAX_BITS_BY_WORDS` offers it.
- Bench results on the macro's extraction (`6t-bench --extraction r|rc`).
- Bitline RC in the 2-bit depth anchors (7–26 ps at typical, from the
  reduced netlist), and the benches behind them on the present latch clock.
- Past 256 word slots a side (4096 words): a rank on more M2 levels or other
  layers, and a second strip tap.
- A dashboard row.
