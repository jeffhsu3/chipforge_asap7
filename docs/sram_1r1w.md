# 8T 1R1W SRAM

`chipforge_asap7.sram1r1w` compiles a one-read, one-write SRAM macro,
structured like GT2N's rd8t macro (`chipforge_gt2n/sram/rd8t_*`). Its cell
is OpenFinRAM's ASAP7 8T cell `sram_cell_8t`, a true dual-port cell of 108 x
594 nm. Port A of the cell is the write port and port B is the read port.

It builds one data bit's column (`column.py`), the periphery as a netlist
and as layout (`periphery.py`, `strips.py`, `band.py`, `control_end.py`),
the macro tile (`macro.py`), its views for a flow (`views.py`), and a
provider for chipforge core's 1R1W contract (`chipforge_backend/sram1r1w.py`).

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

A drawn macro has 16 or 32 wordlines (64 or 128 words) of 2 to 28 bits. The
benches take `--corners` (`typical`, `fast`, `slow`) and `--output-dir`.
`asap7 sram 1r1w` also takes `--characterize`, which runs the reduced-netlist
characterizer first and writes `<name>_timing.json` (with `--corners`,
`--wire-model rc|bench` and `--characterize-jobs`), or `--timing <report>`, a
saved `chipforge_asap7.sram_timing.v1` report. Without either, the Liberty
is estimated (see [Pins and views](#pins-and-views)).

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

OpenFinRAM builds the 8T cells, edge caps, filler and tap; git keeps only
their geometry digests (`tech/gds/digests.json`). `load_cell_library()`
reads them from `$OPENFINRAM_ROOT/tech/gds`, or from an OpenFinRAM checkout
beside this repository, and refuses any library whose digest is not the
recorded one. The cell uses SRAM-Vt devices: two-fin pull-downs, one-fin
pull-ups, and two-fin access transistors on both ports.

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
the column's open edges, which a macro's end rows close.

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

`write_delay` defaults to 21 inverters (31 past 16 bits) and `read_delay` to
7 (11 past 16 bits). A write turns its wordline off before its driver, and
its driver off before the precharge. The output latch takes the word at
`sae` and holds it until the next read.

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
wire included (OpenFinRAM's figure), times `4 * h` cells. `size_decoder`
sizes the slices for it, with at most 12 active fins per slice device.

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
- Each strip has one tap, past a filler beyond the array's left end; a tap
  beside a slice or under the array breaks DRC. `ACTIVE.LUP.1` allows 30 um
  to a tap, about 256 wordlines. A longer strip is refused until it has a
  second tap.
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
slices, 8 gate columns a slice. The read row's `PS` runs on M3 into both
pairs' `SEL_B`; the write row's goes up to the slice's `SEL_A` M5 track.
The literals come in on M2 from each row's right edge (`GateRowSpec.right`).
Six literals and the `PSN` nets fill a row's seven M2 levels, so the rank
takes two or three upper address bits: 16 or 32 wordlines, 64 or 128 words.
Other sizes raise `NotImplementedError`.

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
checks each port's decode at 4 to 128 wordlines: one `ysel`, one wordline in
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
  a lower `DL` share a track. The write IO has 25 M5 tracks: 11 for the
  write port's column lines and 14 for `DL` pairs. So a macro holds at most
  `MAX_BITS = 28` bits.
- The input pins are two M4 tracks (96 nm) apart
  (`control_end.INPUT_PIN_PITCH`), or their V4s and M5 break DRC. This makes
  the band 0.9 µm taller at 128x16 and 1.3 µm at 128x28.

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

### Supplies

Four M5 straps run the macro's full height, VSS outside VDD at each side
(`sram6t.supply.straps`), as pins `VDD` and `VSS`. The band's M1 rails run on
to M3 straps under them (`sram6t.supply.tie_band`). Each column ties its IO
blocks' M3 supply straps to the M5 straps with short M4 ties, except the
left `VSS` strap, which is too near the edge for a V3's M4 pad.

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
- Without a timing report, the Liberty is **estimated** (`estimate_timing`):
  anchored to the 128x2 macro bench (`CORNERS`: `CLK` to `DOUT` 272, 201
  and 390 ps at typical, fast and slow) and the 128x28 hold bench, scaled
  with depth and width, with a margin of 1.25 (`MARGIN`). Setup starts from
  a 30 ps estimate (`SETUP`), and the pin capacitances are estimated from
  the gates each pin drives and its M4 wire.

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

The macro bench (`macro_bench`) is an ngspice transient on `macro_cdl` at
128 words by 2 bits, with BSIM-CMG OSDI devices and lumped wire capacitance.
It drives only the macro's pins over 11 cycles, including a read and a write
on one wordline and a read of the word being written (must return X), and
checks every read and every cell. A full run takes about 40 min at 2 ns, so
run the decoder test first.

With the replica column, every check passes:

| corner | period | CLK to `DOUT` | write margin |
|---|---|---|---|
| typical | 0.5 ns | 252–272 ps | 66–67 ps |
| fast | 1 ns | 185–201 ps | 51–52 ps |
| slow | 1 ns | 364–390 ps | 91–93 ps |

Rerun at typical with the two-row drivers and the latches on `LCK`
(2026-11-20), every check passes: `CLK` to `DOUT` 253–272 ps, write margin
69–70 ps. The fast and slow corners have not been rerun. The write margin is
how long the written cell has flipped before its wordline falls. The minimum
period has not been searched for.

The bench sets each cell's start on `qb` only, with an `.ic`, and each
output latch's on one node; holding both does not converge. It runs with
`chgtol=1e-16 trtol=3`, because with ngspice's defaults the typical
timestep collapses where a write and a read switch at once.

`run_hold_bench` (`--hold`) measures the hold on the periphery's netlist. It
sweeps each input's change from −20 to 60 ps after `CLK`'s rise in 5 ps
steps, with 10 fF of estimated wire on each `LCK` and `PRECHN`. At 128x28,
the earliest change every latch ignored:

| corner | write port | read port | `CLK` to `LCK` / `PRECHN` |
|---|---|---|---|
| typical | 15 ps | 10 ps | 24 / 64 ps |
| fast | 10 ps | 5 ps | 18 / 47 ps |
| slow | 25 ps | 20 ps | 33 / 91 ps |

## The chipforge backend

chipforge core's 1R1W contract (`chipforge.memory.two_port`) is one write
port and one read port on one clock. `we`, `wr_adr` and `dat_w` write at the
rising edge. `re` and `rd_adr` read at the same edge, and `dat_r` shows the
word after it (`read_latency = 1`) and holds it until the next read. A read
of the word written at the same edge is undefined.

Importing `chipforge_asap7` with that chipforge registers the `"asap7"`
provider, so `get_two_port_provider("asap7").create_1r1w_sram(depth, bits)`
returns a grid of these macros (`plan`):
- each macro holds 64 or 128 words (`MACRO_WORDS`);
- a word wider than 28 bits is cut into slices as even as can be (60 bits
  are three 20-bit macros);
- deeper memories are banks of 128-word macros, picked by the high address
  bits through `WEB` or `REB`; `dat_r` takes the bank of the last read;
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

- A rank for other than two or three upper address bits (16 or 32
  wordlines), for more words per macro.
- Characterise the Liberty from the drawn macro's extraction (as the 6T's
  `sram6t/extraction.py`), for its setup, hold, pin loads and `CLK` to
  `DOUT`.
- Re-bench the fast and slow corners with the two-row drivers and `LCK`
  (typical is rerun).
- A chipforge consumer of `create_1r1w_sram`.
- Redraw the IO cells on taller rows for gdscheck v0.2.1's `M1.S.2`/`M2.S.2`.
