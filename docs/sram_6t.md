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
holds `CEB` while `CLK` is high. The address, `WEB` and `DIN` latches are on
`PRECHN`, held through the access.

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
  later (9, 13 past 32 bits, 21 past 64), ends the request.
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
past that (`MacroSpec.sae_m5_tracks`); past 64 bits the wordlines are drawn
54 nm wide ([Past 64 bits](#past-64-bits)).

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
| 32 x 2 | 4 | 4.806 x 14.040 | 67.5 um^2 | 1.054 | match (3.8 s) |
| 64 x 2 | 8 | 5.670 x 14.040 | 79.6 um^2 | 0.622 | match (4.7 s) |
| 64 x 3 | 8 | 5.670 x 15.120 | 85.7 um^2 | 0.447 | match (5.7 s) |
| 128 x 8 | 16 | 7.398 x 20.952 | 155.0 um^2 | 0.151 | match (38 s) |
| 256 x 2 | 32 | 10.854 x 14.472 | 157.1 um^2 | 0.307 | match (18 s) |
| 512 x 2 | 64 | 17.766 x 14.472 | 257.1 um^2 | 0.251 | match |
| 512 x 64 | 64 | 17.766 x 91.368 | 1623.2 um^2 | 0.0495 | DRC + MetalGraph clean |
| 1024 x 3 | 128 | 31.590 x 16.848 | 532.2 um^2 | 0.173 | match |
| 1024 x 64 | 128 | 31.590 x 91.368 | 2886.3 um^2 | 0.0440 | DRC + MetalGraph clean |
| 1024 x 128 | 128 | 31.590 x 171.720 | 5424.6 um^2 | 0.0414 | DRC + MetalGraph clean |
| 2048 x 3 | 256 | 59.238 x 17.712 | 1049.2 um^2 | 0.171 | match (45 min) |
| 2048 x 64 | 256 | 59.238 x 96.984 | 5745.1 um^2 | 0.0438 | DRC + MetalGraph clean |
| 2048 x 128 | 256 | 59.238 x 179.496 | 10633.0 um^2 | 0.0406 | DRC + MetalGraph clean |
| 128 x 32 | 16 | 7.398 x 51.192 | 378.7 um^2 | 0.0925 | match (426 s) |

The sizes are the LEF's. DRC on the whole macro finds only the columns' own
tile findings, less M4.AUX. The band is the fixed cost: about 10.6 um of
height at 2 bits, 15.3 um at 32, 21.0 um at 64 and 32.2 um at 128 (1024
words). The replica column adds 1.7 to 2.2 um to the band. Each further bit
adds 0.54 um of height (one column on each side for every two bits).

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
far column's wordline arrives 42–45 ps late, and `SAE` 24–29 ps late. The
bitline split is `|BL - BLN|` when each column's `SAE` crosses half VDD:

| Macro | Corner | CLK to DOUT, near / far | Wordline at half VDD, near / far | Bitline split at SAE, near / far | Write margin |
|---|---|---|---|---|---|
| 512 x 64 | typical | 423 / 494 ps | 234 / 276 ps | 685–690 / 495–512 mV | 157.6 ps |
| 512 x 64 | fast | 314 / 375 ps | 178 / 222 ps | 757–763 / 449–472 mV | 64.5 ps |
| 512 x 64 | slow | 606 / 698 ps | 328 / 370 ps | 606–610 / 510–520 mV | 280.6 ps |
| 2048 x 64 | typical | 502 / 573 ps | 244 / 287 ps | 470–523 / 295–356 mV | 164.7 ps |
| 2048 x 64 | fast | 374 / 434 ps | 186 / 230 ps | 550–626 / 280–373 mV | 79.0 ps |
| 2048 x 64 | slow | 719 / 812 ps | 342 / 385 ps | 391–423 / 298–332 mV | 282.8 ps |

The write margin is measured from the wordline's fall at the band, so for
the far column it is approximate. Wire RC is not most of the cost of width:
with lumped wires, 512 x 64 at typical is already 155 ps slower than 512 x 2
(417.8 ps), and the RC adds another 76 ps.

`views._WIDTH_ANCHORS` holds a sweep of these runs at every corner. Each
anchor is the far column's `CLK` to `DOUT` less the same netlist's at 2 bits
(at 8 slots, 32 and 64 bits are simulated only to interpolate):

| Word slots a side | Corner | At 2 bits | +8 bits | +16 bits | +32 bits | +64 bits |
|---|---|---|---|---|---|---|
| 8 | typical / fast / slow | 240.9 / 180.0 / 341.5 ps | 35.0 / 26.2 / 52.0 | 73.8 / 55.4 / 109.6 | 115.7 / 89.8 / 164.5 | 199.1 / 156.3 / 277.1 |
| 64 | typical / fast / slow | 273.0 / 202.4 / 388.8 ps | 34.1 / 25.7 / 51.3 | 73.4 / 55.1 / 108.8 | 119.6 / 93.0 / 169.3 | 221.2 / 172.1 / 309.5 |
| 256 | typical / fast / slow | 353.7 / 261.8 / 507.4 ps | 33.9 / 25.4 / 50.1 | 72.7 / 54.5 / 107.4 | 117.1 / 91.6 / 163.8 | 219.1 / 171.7 / 304.2 |

`estimate_timing` adds the anchor for its width, interpolated in columns and
depth, to the 2-bit depth anchor, with a margin of 1.25 (`MARGIN`). Its
Liberty is 15–23% above the reduced runs at every width, depth and corner.
Some values, at 20 ps slew and 2 fF:

| Macro | Liberty, typical | Reduced run | Liberty min period, slow |
|---|---|---|---|
| 64 x 16 | 379.8 ps | 314.7 ps | 787 ps |
| 512 x 16 | 419.9 ps | 346.4 ps | 971 ps |
| 512 x 64 | 604.6 ps | 494.2 ps | 1320 ps |
| 2048 x 64 | 679.0 ps | 572.8 ps | 1843 ps |

The estimate still leaves out bitline RC in the 2-bit anchors (with it, the
reduced netlist at 2 bits is 11, 11 and 30 ps slower than the full benches at
64, 512 and 2048 words, typical) and extracted wires: the RC is a per-um
estimate.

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
changes three things together, and a macro of 64 bits or fewer is, cell for
cell, what it was:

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
| 1024 x 66 | 520.2 / 389.4 / 741.6 ps | 239.6 / 162.0 / 363.9 ps |
| 1024 x 96 | 611.8 / 463.5 / 866.0 ps | 213.3 / 123.0 / 349.4 ps |
| 1024 x 128 | 713.8 / 548.6 / 1001.9 ps | 165.9 / 50.3 / 316.1 ps |
| 2048 x 66 | 571.5 / 428.5 / 815.1 ps | 224.0 / 150.2 / 340.7 ps |
| 2048 x 96 | 664.1 / 503.1 / 940.8 ps | 201.1 / 111.8 / 334.8 ps |
| 2048 x 128 | 767.4 / 589.4 / 1077.8 ps | 153.2 / 44.5 / 302.4 ps |

At 66 bits the delay is within a few ps of 64 bits': the later `SAE` takes
what the faster wordline gives. The fast corner's write margin at 128 bits,
45 to 50 ps, is the least of any macro (512 x 64 has 64.5 ps).

`views._WIDE_WIDTH_ANCHORS` holds these runs less the 2-bit ones, as
`_WIDTH_ANCHORS` does to 64 bits. It is a table of its own, because the
delay does not carry on from the 64-bit column:

| Word slots a side | Corner | At 2 bits | +66 bits | +96 bits | +128 bits |
|---|---|---|---|---|---|
| 128 | typical / fast / slow | 302.7 / 223.9 / 432.8 ps | 217.5 / 165.5 / 308.8 | 309.1 / 239.6 / 433.2 | 411.1 / 324.7 / 569.1 |
| 256 | typical / fast / slow | 353.7 / 261.8 / 507.4 ps | 217.8 / 166.7 / 307.7 | 310.4 / 241.3 / 433.4 | 413.7 / 327.6 / 570.4 |

The Liberty is 17 to 22% above these runs:

| Macro | Liberty, typical | Reduced run | Liberty min period, typical / fast / slow |
|---|---|---|---|
| 1024 x 66 | 631.4 ps | 520.2 ps | 1064 / 798 / 1508 ps |
| 1024 x 128 | 873.4 ps | 713.8 ps | 1438 / 1105 / 2006 ps |
| 2048 x 66 | 677.4 ps | 571.5 ps | 1302 / 972 / 1851 ps |
| 2048 x 128 | 922.2 ps | 767.4 ps | 1679 / 1282 / 2353 ps |

The runs above are clocked at 2000 ps. Clocked at the Liberty's minimum
period instead, the 66- and 128-bit macros pass at every corner with the
same delays and margins (slow at 128 bits stays at 2000 ps, which is under
its minimum), and the 96-bit ones pass at fast, the corner with the least
write margin.

One macro of 128 bits is smaller than two of 64 and slower. At 1024 words it
is 5424.6 um^2 against 5772.6 (6% less), and its Liberty `CLK` to `DOUT` at
typical is 873 ps against 635. The provider takes the one macro: a word of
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

- A whole-macro LVS at 128 bits.
- 512 x 128: M5 tracks for its data lines. 256 x 64 does not route either
  (`no M5 track for G1[0]`), though `MAX_BITS_BY_WORDS` offers it.
- Bench results on the macro's extraction (`6t-bench --extraction r|rc`).
- Bitline RC in the 2-bit depth anchors (11–30 ps at typical, from the
  reduced netlist).
- Past 256 word slots a side (4096 words): a rank on more M2 levels or other
  layers, and a second strip tap.
- A dashboard row.
