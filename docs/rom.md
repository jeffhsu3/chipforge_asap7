# NOR ROM bitcell, array and decoder

A via-programmed NOR-ROM tile whose wordline is the gate poly itself. With two
fins a bit is 81 x 81 nm. This page covers the bitcell, the array and the
wordline decoder. The read periphery's timing is in
[rom_timing.md](rom_timing.md), and the packaged macro in
[rom_package.md](rom_package.md).

```python
from chipforge_asap7.devices import (
    RomArraySpec, RomBitcellSpec, build_rom_array, build_rom_bitcell,
)

cell = RomBitcellSpec(fins=2)       # cell "rom_bitcell_f2"
cell.width, cell.height             # 162, 81: two words by one bit
tile = build_rom_bitcell(cell)      # unprogrammed; V1s are added by the array

spec = RomArraySpec(words=8, bits=6, bitcell=cell, strap_every=4)
spec.row_y(4), spec.site(5, 3)      # 540, (427.0, 378): rows step over straps
spec.wordline_x(5)                  # 423: WL<5>'s M3 strap
array = build_rom_array(spec, programmed={(0, 0), (5, 3)})
```

## Bitcell layout

A gate contact per bitcell, up to a horizontal M2 wordline, does not fit an
ASAP7 row near 81 nm. The LIG may not sit on the channel (LIG.GATE.S.10), must
stay 14 nm from the SDT, which covers the whole ACTIVE height (LIG.SDT.S.8,
SDT.W.2, SDT.ACTIVE.OV.1), and its gate cut needs 5 nm of clearance and 17 nm
of width (LIG.GCUT.S.11, GCUT.W.1). That adds up to `27 * fins + 57` nm per
row: 108 nm for one fin, 135 nm for two.

So the array is turned on its side. Gate poly runs the full height of the
array and is the wordline. Each fin row is one bit, and its bitline runs along
the row on M2:

```text
x:   0    27    54    81   108   135   162
     D    WLa   S    WLb    D    ISO    D ...
     [== one ACTIVE strip per row, never broken ==]   BL<b> (M2)
               VSS (M1 column)
```

- **Source:** the two word transistors share their source. A continuous M1
  column carries it to VSS.
- **Drains:** each word transistor has its own drain, with a 28 x 18 nm M1
  stub along the row (M1.A.1).
- **Programming:** one V1 on the stub ties the drain to the bitline. A clear
  bit leaves the drain floating. Either way it's a one-mask edit.
- **Isolation:** `ISO` separates one tile's last drain from the next tile's
  first and is held at VSS.
- **Diffusion:** it is never broken. A break between different nets costs
  92 nm (ACTIVE.S.2A).
- **Row height:** each row is `fins + 1` fin pitches. The empty pitch is the
  27 nm that ACTIVE.S.1 requires between rows.

| fins | bit (nm) | area (nm²) |
| ---: | --- | ---: |
| 1 | 81 x 54 | 4374 |
| 2 | 81 x 81 | 6561 |
| 3 | 81 x 108 | 8748 |

## Density compared with SRAM and BROM

Measured on 2026-11-02 from the generators in this repository. Bitcell areas
are placement-boundary areas per stored bit; they exclude taps, edges and
periphery.

| Bitcell | Tile (nm) | Bits per tile | µm² per bit | Bits per µm² |
| --- | --- | ---: | ---: | ---: |
| NOR-ROM, 1 fin | 162 x 54 | 2 | 0.004374 | 228.6 |
| NOR-ROM, 2 fins (default) | 162 x 81 | 2 | 0.006561 | 152.4 |
| NOR-ROM, 3 fins | 162 x 108 | 2 | 0.008748 | 114.3 |
| BROM selector core ([brom.md](brom.md)) | 108 x 432 | 4 | 0.011664 | 85.7 |
| 6T SRAM `sram_cell_6t_122` ([sram_6t.md](sram_6t.md)) | 108 x 270 | 1 | 0.029160 | 34.3 |
| 8T SRAM `sram_cell_8t` (dual port) | 108 x 594 | 1 | 0.064152 | 15.6 |

The two-fin NOR-ROM bit is 1.8× denser than the BROM selector core,
4.4× denser than the 6T bitcell and 9.8× denser than the 8T bitcell. With
its strap row every 16 bit rows, the tap row and the closed edges, a
two-fin NOR-ROM array still stores 136.7 bits/µm² (0.007313 µm² per bit at
64 × 32 and 256 × 32).

## Read electrically: 1 fin against 2

`asap7-rom-read` (`chipforge_asap7.devices.rom_read_spice`) simulates one bit
row's read in ngspice, every word a BSIM-CMG 107 transistor, at TT, RVT,
0.7 V. Two bitlines share one precharge and one wordline pulse. `BLP` reads a
programmed bit beside `words - 1` other programmed words, the most drain
capacitance it can have. `BLU` reads an unprogrammed bit beside the same
words, so only their leakage pulls it down. The bitline is an M2 RC ladder
(66.7 Ω/µm typical or 188 Ω/µm maximum, an assumed 0.2 fF/µm), read from its
far word. The comparison below used the earlier 168 Ω/µm assumption.
See [current macro measurements](rom_timing.md#wire-corners-and-read-pacing)
for the `roadmap` and `maximum` wire corners.

By default the bench also draws the selected wordline (M3 strap, strap-row via
stack, gate poly and every row's gate), the decoder's NAND and wordline
inverter, the predecoders, a released `BUFx4_ASAP7_75t_R` on each address pin,
and predecode rails coupled to their neighbours. `--no-wordline-rc`,
`--driver {ideal,default,sized}`, `--no-predecode`, `--address-driver` and
`--rail-coupling {switching,quiet,off}` turn these off or change them.

`t_sense` is when `BLP` has fallen 100 mV (a sense-amplifier read), and
`t_half` when it crosses VDD/2 (an inverter read). `split` is `BLU` minus
`BLP` at `t_sense`. A case fails when leakage takes more than half of either
margin.

```bash
uv run asap7-rom-read --fins 1 2 --words 16 64 256 1024 4096 --temperature-c 125
```

`t_sense` at 25 °C, 256 words per bitline, strap every 16 rows, in ps. Each
row's time runs from the edge that starts it: the wordline's, the decoder
output's, `PA`'s, or the pin buffer's input.

| Wordline and driver | Bits | 1 fin | 2 fins |
| --- | ---: | ---: | ---: |
| Ideal edge on the gate (`--no-wordline-rc`) | — | 33.1 | 29.1 |
| Ideal edge at the top of the M3 strap (`--driver ideal`) | 16 | 33.5 | 30.3 |
| Ideal edge at the top of the M3 strap (`--driver ideal`) | 256 | 53.1 | 73.2 |
| Drawn decoder driver, ideal `PA` edge (`--no-predecode`) | 256 | 100.4 | 136.9 |
| Drawn decoder from `BUFx4` pins, M4-only rails, switching | 64 | 199.6 | 206.4 |
| Drawn decoder from `BUFx4` pins, M4-only rails, switching | 256 | 247.3 | 283.6 |

The last two rows predate the M6 predecode routes. What the runs show:

- **Bitline.** Every depth to 1024 words passes at 25 °C and 125 °C with
  both fin counts. At 1024 words the 14 kΩ line, not the cell, sets the sense
  time: about 150 ps for both. At 125 °C 1024 words keep 94 mV (1 fin) and
  91 mV (2 fins) of the 100 mV split. 4096 words pass at 25 °C, but at 125 °C
  both fail the sense margin.
- **Wordline.** Every bit row hangs a gate on the wordline, so a second fin
  doubles its load, and the 2-fin gate arrives 2-3x later. At 256 bits the M3
  strap sets the wordline delay: strapping every 64 rows instead of 16 adds
  only 0.5 ps (1 fin) and 1.9 ps (2 fins).
- **Driver.** The drawn driver (6/6/6/6 fins, NAND n/p then inverter n/p)
  does not grow with width, and at 256 bits it nearly doubles the sense time.
  Wide arrays need `--auto-size` (see [Automatic sizing](#automatic-sizing)).
- **Decoder.** The predecoders, not the cell, set the read time. With the
  drawn decoder, ideal address edges and grounded 0.2 fF/µm rails, `PB<0>`
  reaches the word's NAND 130.3 ps after the address at 64 bits. A released
  pin buffer adds 10-19 ps more.
- **Rails.** The solved rail capacitance, about 0.155 fF/µm against the
  assumed 0.2, makes the read 12 ps faster. Switching neighbours move it by
  only 1 ps more. `switching` couples each rail section to its same-layer
  neighbours at 0.0655 fF/µm (`RAIL_COUPLING_FF_PER_UM`), with 0.0233 fF/µm to
  ground.

**Which to pick.** Two fins is the default (`RomBitcellSpec(fins=2)`). One fin
uses one-third less core area, halves the wordline's load, and from 64 bits
wide is no slower; at 256 bits it is clearly faster. Two fins senses 1-3 ps
sooner at 16 and 64 bits with default straps and an ideal driver, keeps the
faster inverter read up to 64 bits, and averages its read current over two
fins: a single fin's varies more.

The bench leaves out:

- corners beyond TT, and mismatch. `chipforge_asap7.devices.rom_signoff` has
  a σ(Vt) mismatch and leakage-droop bench for 1 and 2 fins;
- address steps other than all ones to zero. `asap7-rom-address-search`
  searches for a slower step, which is a search, not a proof;
- coupling on the M3 stubs, joins and wordline straps, and between adjacent
  wordlines;
- the decoder's wiring from its inverter across the gap to the M3 strap, the
  V1/M1 stubs and the isolation gates;
- the read periphery. `--characterize` simulates the macro's whole read
  ([rom_timing.md](rom_timing.md)).

## Minimum-area proof for this topology

`chipforge_asap7.verification.rom_minimum` proves the minimum periodic core
area **at a fixed fin count, for this topology**: two word transistors sharing
a grounded source, two separately V1-programmed drains, and a grounded
isolation gate between tiles. Diffusion is continuous along X, each bit row
has its own ACTIVE strip, and ordinary ASAP7 rules apply, without an SRAMDRC
marker. It makes no claim about other NOR-ROM architectures or a complete
macro. The two-fin default is not the smallest geometry: one fin uses
one-third less core area (see [the read bench](#read-electrically-1-fin-against-2)).

The lower bound uses these rules from gdscheck:

| Rule | Constraint used |
| --- | --- |
| `GATE.W.1`, `GATE.S.2` | 20 nm gate width plus 34 nm edge spacing |
| `FIN.W.1`, `FIN.S.1` | 7 nm fin width; distinct parallel fins at least 27 nm apart |
| `ACTIVE.FIN.EX.1` | ACTIVE encloses the outer fins by 10 nm at both ends |
| `ACTIVE.S.1` | Adjacent bit rows have at least 27 nm of ACTIVE separation |

With gate centers `a`, `b`, `i` and tile width `W`, the spacings **including
the next tile** are `b-a >= 54`, `i-b >= 54` and `a+W-i >= 54`, so
`W >= 162` nm. For `f` fins the ACTIVE is at least `27*f` nm tall, and the row
separation gives `H >= 27*(f+1)` nm. With two bits per tile,
`A_bit = W*H/2 >= 2187*(f+1)` nm². The SMT-LIB model relaxes grid membership
and omits contacts and routing, so an UNSAT result is a valid lower bound. Z3
checks that `W < 162`, `H < 27*(f+1)` and their disjunction are each UNSAT.

**Routing.** A second block models the contacts and wiring with the pinned
LISD, V0, M1, V1 and M2 rules. The area bound does not depend on it. Its
`routed_drawn_witness` query fixes every drawn routing coordinate and must be
SAT, so the drawn wiring fits the minimum tile: the drain stubs stand 26 nm
off the VSS column (M1.S.2 asks 25) and 36 nm from the next tile's stub
(M1.S.4 asks 31). The routing rules alone also hold the row pitch of a 162 nm
tile: gates 54 nm apart leave an LISD bar at most 34 nm wide, whose `mid`
edges need LISD.S.3's 27 nm to the next row's bar.

**Witness and controls.** A SAT query fixes the generator's drawn polygons and
must attain both bounds. The runner writes a four-word array with all 16
programming patterns, runs gdscheck's `main` suite, and extracts the GDS to
check the transistors, fin counts, grounded sources and isolation gates, and
programmed and floating drains. Removing the gate wraparound, ACTIVE
separation, fin enclosure or fin spacing must make a smaller model SAT;
removing isolation from the switch model must give a programming
counterexample; and a GDS missing a programming via must fail. The tests break
each routing rule's witness in its own way.

Run it with Z3 on `PATH` and a gdscheck checkout at the revision pinned in
`src/chipforge_asap7/verification/rom_minimum_rules.json`. The runner needs
`gdspy` and `gdstk`; `--with gdstk` supplies the latter:

```bash
uv run --with gdstk python -m chipforge_asap7.verification.rom_minimum \
  --gdscheck-root ../gdscheck --fins 1 2 3 --out build/rom_minimum
```

`--z3` and `--gdscheck` select explicit executables. The rules file records
the audited rule facts, the gdscheck revision and SHA-256 hashes of 35 ASAP7
PDK files; the runner refuses changed rule sources and passes their
`pdk.yml` to gdscheck. Each `fN/` directory holds the SMT queries, Z3 proof
terms, witness model, GDS, DRC report and `report.json`. Missing tools and
inconclusive solver results never count as a proof.

The trusted boundary is the rule transcription, the topology-to-constraint
mapping, Z3 and the geometry tools; the saved proof terms are not checked by
an independent checker. The witness does not certify every array size or
programmed image. Leakage, timing, PVT, noise margins, straps, taps, edges and
periphery are outside the claim.

## Strap row

The poly wordline is strapped to M3 by a 108 nm strap row. The array starts
with one, then adds another under every `strap_every` bit rows. Every 162 nm
tile of it contacts all three gates:

- **Wordlines:** `WLa` and `WLb` each get an LIG reaching from the gate to a
  V0 at its far end. An M1 bar, V1, an M2 landing and V2 then take it to the
  word's M3 wordline, at x = 9 and 99 in the tile.
- **Isolation tie:** `ISO`'s LIG sits on a lower level, with an M1 bar down to
  an M2 VSS track across the row. A V1 joins that track to the VSS column.

The two LIG levels are 31 nm apart (LIG.S.4). The row is 108 nm, not 81,
because a one-fin tile's drain stubs come within 32 nm of its bottom edge and
each M1 bar has to keep 31 nm from them. At `strap_every=16` the row adds 8%
to a two-fin array's height.

```text
y (strap row)
 55   WLa LIG-V0-M1-V1-M2-V2 -> M3        WLb ... -> M3
  9   ======================= M2 VSS track ========================
  8                                                ISO LIG-V0-M1-V1 -^
x:    9    27        54        81    99         135
```

## Tap row

An 81 nm tap row along the top of the array ties the substrate to VSS
(ACTIVE.LUP.1). Each tile's tie is its source column again, now p+:

- **Tie:** a 16 x 54 nm p+ ACTIVE between `WLa` and `WLb`, 9 nm clear of each
  (ACTIVE.W.3, GATE.ACTIVE.S.4). Its two fin pitches are what ACTIVE.A.1A's
  864 nm² needs at that width.
- **Contact:** LISD and a V0 onto the VSS column, which already runs through
  the row.
- **Gates:** no gate crosses the tie, so the wordline poly runs on through
  untouched.
- **Select:** the bottom fin pitch is empty, because the last bit row's NSELECT
  reaches 27 nm past its ACTIVE. The array's frame is PSELECT beside and above
  the tap row, and NSELECT elsewhere.

One tap row covers an array up to 30 µm tall (`LATCHUP_REACH`). A taller array
gets a 108 nm intermediate p+ tap row under selected strap rows, so every bit
row stays within `TAP_MAX_REACH` (28.5 µm) of a tap. `RomArraySpec` refuses a
strap interval that leaves no strap boundary within reach.

## Wordline decoder

```python
from chipforge_asap7.devices import RomDecoderSpec, build_rom

array = RomArraySpec(words=64, bits=8)
decoder = RomDecoderSpec(array=array)   # interleave=8, (3, 3)-fin cells
decoder.pa_bits, decoder.pair_rails     # 4, 8: PA takes 4 of the 6 address bits
decoder.lines(21)                       # ('PA<5>', 'PB<1>')
rom = build_rom(decoder, programmed={(0, 0), (21, 3)})   # pins A<0>..A<5>
decoder.half.words, decoder.right_x     # 32, 6156: words 32..63 sit right of the lane
```

The decoder sits above the array. Each word gets an AND gate: a `NandSpec`
and an `InverterSpec` driver on a 270 nm row. Its output drops down the
word's own M3 track into the array's wordline.

An AND gate is 378 nm wide and a word is 81, so the gates are spread over
`interleave` rows. Word `w` sits in row `w % interleave`, in a slot
`interleave * 81` nm wide: 648 nm, or 12 CPP, at the default of 8. The slot
holds the NAND, the driver and a filler.

```text
pair 1   row 3 (flipped)  [NAND INV fill][NAND INV fill] ...   M4 rails
         row 2            [NAND INV fill][NAND INV fill] ...   over each pair
         -- 54 nm gap --
pair 0   row 1 (flipped)  [NAND INV fill][NAND INV fill] ...
         row 0            [NAND INV fill][NAND INV fill] ...
           |  |  |  |  |  |  |  |    WL<w> on M3, down into the array
```

- **Address:** the interleave is a power of two, so a word's row is its low
  address bits. `PA` takes the low `split` bits and `PB` the rest, and
  `WL<w> = PA<w mod 2^split> . PB<w >> split>`.
- **Rails:** a row only sees the `PA` lines that are its own row modulo the
  interleave. A pair of rows therefore needs two shares of `PA` and all of
  `PB`: 8 rails for 64 words and 16 for 256. With 6 rows, every row would need
  every line, which is why the interleave is 8 and not 6.
- **Rail placement:** the rails sit on the absolute M4 track lattice
  (M4.AUX.1, M4.AUX.2), so the decoder is drawn in array coordinates,
  `effective_gap` above the array.
- **Inputs:** `A` and `B` reach their rails on M3 stubs, on free tracks 36 nm
  from every wordline, so the wordlines of the rows above pass between them.
- **Pairs:** the two rows of a pair share a VDD rail and stand slot over slot.
  At any other offset a filler's rail contact lands on the other row's source
  stub (V0.M1.AUX.3). The two words share their `PB` line and one B stub. A
  54 nm gap separates pairs.
- **Joins:** each `PB` line has a copy over every pair. One M3 per line, in
  the center lane, joins the copies.
- **Row ends:** rows are padded with filler to one common span, and each ends
  in `filler tap filler` on the left and `tap filler` on the right.

### Center lane

The words grow along X, so a deeper ROM makes the bitlines and the decoder
rows longer, not the wordlines. `lane=True`, the default, splits the array
in two with a lane down the middle:

```text
        decoder rows      |  joins  predecoders  joins  |     decoder rows
  [ends][slots, words     |                             | slots, words     ][ends]
          0 .. N/2-1      |                             |   N/2 .. N-1
  [ left half array    ]==BLL<b>                 BLR<b>==[ right half array   ]
```

- **Halves:** `half` is the array of `N/2` words on each side. Each half is
  its own cell, with its own edges, strap rows and tap row. The right half
  stands at `right_x`, a whole number of tiles along.
- **Bitlines:** the left half's `BLL<b>` leave its right edge and the right
  half's `BLR<b>` its left edge, both into the lane, so a bitline spans half
  the words. The top address bit picks the half. Beside the array the lane
  holds the read leaves, one per bit (`chipforge_asap7.devices.rom_lane`).
- **Lane:** above the array the lane holds the predecoders and the join
  columns, and the address pins `A<i>` are labelled there.

The lane needs at least `2 * interleave` words, so that each half has a slot
in every row. `lane=False` puts the predecoders at the rows' left end and the
bitlines `BL<b>` out of the array's left edge, with `_edge` in the cell name.
It is the only floorplan at 8 words.

### Non-power-of-two addressed depths (mux 1, 2, 4, 8)

An addressed decoder's depth may be any positive multiple of
`(2 * interleave if lane else interleave) * mux`, matching the sequential
compiler's granularity (`2 * interleave * mux` with `lane=True`). Unused
`PB` lines above `ceil(wl_words / 2^pa_bits)` and unused wordline slots above
`wl_words` are omitted, so out-of-range addresses `A >= words` raise no
wordline.

For non-power-of-two `wl_words` with `mux > 1`, logical addresses place the
`log2(mux)` column-select bits in the low bits `A[mux_bits-1:0]` (`AMUX`) and
the physical wordline index in `A[address_bits-1:mux_bits]`
(`wl = A >> mux_bits`, `way = A & (mux - 1)`). Because
`address_bits == wl_address_bits + mux_bits` for every `wl_words` and power-of-two
`mux`, logical addresses `0 .. words - 1` stay contiguous with zero holes while
`A >= words` maps cleanly to `wl >= wl_words`. Power-of-two addressed muxed
macros keep their existing high-bit `AMUX` layout unchanged. `nor_rom_depth(...,
exact=True)` rounds up to `2 * interleave * column_mux` at all mux ratios.

| Non-pow2 macro | µm² | Next pow2 macro | µm² | Area change |
|---|---:|---|---:|---:|
| 192×64, 1 fin, mux 4 | 285.94 | 256×64, 1 fin, mux 4 | 308.40 | −7.3% |
| 480×128, 1 fin, mux 2 | 617.91 | 512×128, 1 fin, mux 2 | 654.12 | −5.5% |
| 768×64, 1 fin, mux 4 | 507.10 | 1024×64, 1 fin, mux 4 | 626.34 | −19.0% |
| 3072×64, 1 fin, mux 8 | 1,602.18 | 4096×64, 1 fin, mux 8 | 1,965.85 | −18.5% |

### Folding the address latches and controller

An address-decoded macro's address latches and controller share one band
above the lane, side by side. Two latch rows (`--latch-rows 2`) and a
controller in two or three rows (`--control-rows`) narrow that band and
make it taller. A stacked `DONE` timer (`--stacked-delay`, see
[delay cells](delay_cells.md)) narrows the controller itself: a
15-inverter timer takes 10 columns instead of 30, and a 35-inverter one 19
instead of 70.

By default (`latch_rows=None`) the generator lays out each legal pair: one
or two latch rows, with each controller fold that builds beside them. Each
fold takes its narrowest controller that routes, so the `DONE` timer is
stacked where that is narrower. The generator keeps the smallest macro if
its typical read is no slower than the first pair's (one latch row and the
first fold that builds). The sequential controller's fold follows the same
rule. The cell name gains `_lr2` for folded latches, `_cr<n>` for a
controller fold other than the first that builds, and `_sd` for a stacked
timer. With the latch rows given (`--latch-rows 1` keeps one), the
controller takes its first fold that builds. `--stacked-delay False` keeps
the inverter timer. The manifest records the rows and the timer a macro was
built with.

Against the earlier layout (one latch row, the first fold that builds, an
inverter timer):

| Macro | Earlier µm² | Chosen rows | µm² | Change | Typical period, ps |
|---|---:|---|---:|---:|---:|
| 64x32, 2 fins, mux 2 | 113.68 | 1 latch, 1 controller | 104.63 | −8.0% | 435 → 450 |
| 64x16, 2 fins, mux 2, chip enable | 85.38 | 1 latch, 2 controller | 78.55 | −8.0% | 402 → 408 |
| 512x532, 1 fin, 2 banks, paced | 1,959.45 | 1 latch, 2 controller | 1,862.58 | −4.9% | 1,337 → 1,309 |
| 480x532, 1 fin, 2 banks, paced | 1,861.22 | 1 latch, 2 controller | 1,763.69 | −5.2% | 1,303 → 1,275 |
| 1024x148, 1 fin, mux 4 | 1,358.48 | 2 latch, 2 controller | 1,356.71 | −0.1% | 1,121 → 1,125 |
| 4096x148, 1 fin, mux 4 | 4,064.93 | 2 latch, 2 controller | 4,052.10 | −0.3% | 1,560 → 1,562 |
| 256x148, 1 fin, mux 1 | 425.86 | 1 latch, 1 controller | 423.67 | −0.5% | 679 → 685 |
| 512x64, 2 fins, mux 1 | 534.39 | 1 latch, 1 controller | 531.02 | −0.6% | 994 → 1,003 |

Every chosen layout stacks its timer. A stacked chain is sized at least 3%
over its inverters' delay, so `DONE` never comes early, and the typical
read period grows by up to 3.4% unless the narrower macro shortens the
wires: the two-bank macros read 2% faster. With inverter timers, folding
alone makes 64x32 mux 2 3.4% smaller (two latch rows, two controller rows).
It would make 256x148 2.7% larger and 512x64 3.5% larger, so they keep one
row.

Each choice is judged on the macro with its edge pins, so the same spec
without them makes the same choice. The timing calibration's anchors were
measured with one latch row and an inverter timer, and an anchor that gives
neither `--latch-rows` nor `--stacked-delay` is read that way.

### Placing the sequential controller inside the decoder

In the side-by-side floorplan, the FINE ring, optional YSEL ring and read
controller sit end to end above the bit arrays. The right array must clear
their row ends so its wordlines can reach the decoder on M3. This sets the
spine width even when the sense rows and bitline connections need less room.

For a sequential ROM with one or two banks, the generator moves the
controller into the filler between the left and right wordline drivers in
the first three decoder row pairs, where that makes the macro smaller. This
is the default (`--control-inset-cpp auto`); `--control-inset-cpp 0` keeps
the controller beside the decoder. An integer places the controller's left edge
that many 54 nm gate pitches from the inner edge of the left array. The FINE and YSEL
rings stay next to the array. Mirroring the controller vertically brings
its pins down to the rings. The band above the arrays then accommodates
the rings and their M4 channel. A dual-bank macro carries the coarse clocks
and sense controls across the upper array on its M5 bridges.

With `auto`, the generator tries gate columns between the decoder risers and the first
right-hand wordline slot. It checks the channel, row ends and well taps,
then picks the smallest estimated area that fits within the estimated
width and height of the side-by-side layout. A tie keeps that layout. The
package manifest records the selected integer offset, or `null` for
side-by-side. An explicit integer reproduces a particular placement.

The wordlines keep their M3 drops into the arrays. Four decoder segments
cross the controller on M4 in the 64 × 32 layout and five in the
1024 × 192 layout. The channel router orders its M4 tracks to keep M3
pins approaching from opposite directions clear of one another. Each cut
decoder well gets a tap. Two local M3 straps tie the controller to the
supply rails of the fourth decoder pair.

![Two 64 × 32 GDS floorplans at the same scale. Moving the controller into the decoder reduces the spine from 12.96 to 8.10 µm.](images/sequential_rom_controller_floorplan.png)

The figure shows the earlier 93-column controller, before its select
buffers moved ahead of the `DONE` timer. The table gives the current
88-column layouts.

| Sequential macro | Inset (CPP) | Spine, before → after (µm) | Gap above arrays, before → after (µm) | Full GDS, width × height (µm) | Area saved |
| --- | ---: | ---: | ---: | --- | ---: |
| 64 × 32, mux-2 | 34 | 12.636 → 7.776 | 3.078 → 2.241 | 16.254 × 12.496 → 11.400 × 11.632 | 34.71% |
| 1024 × 192, mux-1 | 50 | 10.206 → 7.938 | 2.619 → 2.079 | 94.176 × 23.053 → 91.908 × 22.540 | 4.58% |

Each pair uses the same ROM contents, three-row controller, 2-fin bitcells,
and straps every 16 rows. Both inset macros passed gdscheck DRC and KLayout
LVS against their programmed transistor netlists, including all signal and
supply pins.
Omit the option for the side-by-side floorplan.
[Electrical checks](rom_timing.md#sequential-reads-the-coarse-carry)

```sh
asap7-rom --sequential --array.words 64 --array.bits 32 --mux 2 \
    --array.bitcell.fins 2 --array.strap-every 16 --control-inset-cpp auto \
    --words words.json --package out --drc --lvs
```

#### Llama 3B build geometries

The ChipForge build inventories list 14 physical NOR-ROM sizes in 17
configurations across the full, mini and sequential-mini Llama 3B builds.
The sequential mini build instantiates the 16 × 104 macro 256 times.
The other entries use an address bus in their original builds. The table
compares two **sequential** implementations of each geometry. Applying the
same savings to an addressed build would require a separate interface change.

The 28-layer 500 MHz build instantiates 2,048 of the 2048 × 354 mux-2
dual-bank slice, 4,096 of the 2048 × 355 mux-2 single-bank slice, 16 of
the 4096 × 256 mux-4 dual-bank slice, and 2,048 and 4,096 of the
4096 × 354 and 4096 × 355 mux-4 dual-bank slices, respectively. These
counts come from `macros.json` under
`build/llama32_3b_hier_full_28layer_roma_parity_m2_500mhz`. The sequential
mini inventory is in `build/llama_seq_mini_roma/macros.json`.

Weighting the five sequential comparisons by those 12,304 instances gives
83.74 mm² of side-by-side macro area and 79.22 mm² with the inset, a 5.39%
reduction before top-level placement and routing.

Both sides of each comparison use the current generator, the same controller,
the same ROM contents and routed edge pins. The array uses the build's 1-fin
bitcells and 64-row strap setting. The mini case preserves the build's read
and shift delay targets of 15 and 6 and its all-zero physical image. The other
pairs use geometry-sized sequential timers and three programmed sites spanning
the two halves. Dimensions are bounding boxes of emitted GDS, including pin
escape. The M4 pin pads added up to 12 nm to the estimated width in these
48 layouts. All 24 inset layouts passed full-macro gdscheck DRC. Of those,
21 shrank along both axes, two shrank only in height, and one shrank only
in width.

The archived sequential mini GDS measures 15.606 × 11.821 µm. Its current
inset implementation measures 12.216 × 11.794 µm, 21.90% smaller than
that archive. The 12.27% in the table isolates placement by using the
current controller fold on both sides.

KLayout flat LVS matched the 16 × 104, 256 × 266, 2048 × 355 mux-2
and 4096 × 355 mux-4 dual-bank inset layouts to their respective CDLs.
The last two comparisons matched 1,217,808 and 2,344,496 extracted devices.
All four matched every named signal and supply pin. A separate 128 × 33
dual-bank test also passed DRC and LVS with selective precharge and an M5
power mesh.

The 355-bit sequential slices also need a selective-precharge timing check.
On the 2048 × 355 slice the side-by-side and inset layouts both missed zeros
at the fast and typical corners with the usual 20-stage timer. Increasing
the timer to 32 stages kept the same GDS dimensions and recovered the
typical corner. The fast corner still missed zeros. With global precharge,
the inset passed through the first carry at all three corners and saved
3.48% against the global-precharge side-by-side layout. Using global precharge
for those 4,096 copies on both sides gives 83.46 → 79.29 mm² across the
five shapes, a 4.99% area reduction. The default 4096 × 355 selective slice
still missed the second read on its lower bank at the typical and fast
corners. [Boat read results](rom_timing.md#sequential-reads-at-llama-build-sizes)

| Words × bits | Mux | Banks | Precharge | Inset (CPP) | Side-by-side GDS (µm) | Inset GDS (µm) | Area saved |
| --- | ---: | ---: | --- | ---: | --- | --- | ---: |
| 16 × 104 | 1 | 1 | global | 34 | 13.344 × 12.307 | 12.216 × 11.794 | 12.27% |
| 32 × 52 | 1 | 1 | global | 34 | 14.958 × 9.445 | 14.958 × 8.797 | 6.86% |
| 64 × 64 | 1 | 1 | global | 35 | 17.064 × 10.147 | 15.768 × 9.634 | 12.27% |
| 128 × 52 | 1 | 1 | global | 38 | 22.734 × 9.445 | 22.734 × 8.851 | 6.29% |
| 256 × 52 | 1 | 1 | global | 42 | 35.208 × 8.851 | 33.102 × 8.851 | 5.98% |
| 256 × 266 | 1 | 1 | global | 42 | 32.616 × 21.379 | 31.320 × 20.866 | 6.28% |
| 512 × 266 | 1 | 1 | global | 50 | 53.352 × 21.379 | 52.056 × 20.866 | 4.77% |
| 2048 × 266 | 4 | 1 | selective | 62 | 60.648 × 66.496 | 56.430 × 65.551 | 8.28% |
| 2048 × 354 | 2 | 2 | selective | 51 | 99.846 × 47.353 | 96.606 × 46.489 | 5.01% |
| 2048 × 355 | 2 | 1 | selective | 51 | 99.684 × 46.624 | 96.288 × 45.733 | 5.25% |
| 4096 × 256 | 4 | 1 | selective | 55 | 102.276 × 64.336 | 97.902 × 63.391 | 5.68% |
| 4096 × 256 | 4 | 2 | global | 51 | 99.048 × 65.173 | 94.344 × 64.309 | 6.01% |
| 4096 × 266 | 4 | 1 | selective | 55 | 102.276 × 66.496 | 97.902 × 65.551 | 5.64% |
| 4096 × 354 | 2 | 1 | global | 71 | 182.304 × 47.245 | 179.064 × 46.975 | 2.34% |
| 4096 × 354 | 4 | 2 | selective | 52 | 102.120 × 87.394 | 97.584 × 86.422 | 5.50% |
| 4096 × 355 | 2 | 1 | global | 54 | 182.472 × 47.407 | 179.550 × 47.056 | 2.33% |
| 4096 × 355 | 4 | 2 | selective | 52 | 102.120 × 87.583 | 97.584 × 86.611 | 5.50% |

These layouts predate trying the select buffers ahead of the `DONE` timer
([controller order](delay_cells.md#in-the-controller)). That order now narrows the controllers of
the 2048 × 266 and 2048 × 355 slices, the single-bank 4096 × 256 and
4096 × 266 slices, and the mux-4 4096 × 354 and 4096 × 355 slices. Their
rows and the area totals above need regenerating.

#### Dense sequential streams

For the current 1-fin RVT streams, use global precharge, the stacked
controller, the strap pitches below and both 36 nm M3 options. The active array
uses the existing via landings, so the wider wires do not change the
track count. The area savings below come from fewer strap rows and
the resulting controller placement. Areas are compiler footprints in µm².
The 64-row comparison holds the WL driver size fixed.

| Words × bits | Mux | Banks | Inset (CPP) | WL fingers × fins | 64 rows | Selected pitch | Area |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 × 355 | 4 | 2 | 57 | 4 × 6 | 8435.38 | 256 | 8200.85 |
| 2048 × 355 | 2 | 1 | 50 | 4 × 3 | 4420.69 | 128 | 4360.70 |
| 4096 × 532 | 2 | 1 | 54 | 2 × 6 | 12069.48 | 128 | 11838.53 |

Each uses an eight-finger SAMPLE driver. The two banks share one WL
driver. At 640 or more physical bit rows per lower bank a widened
sequential two-bank WL gets six fins per finger by default. Explicit
driver sizes still take precedence. Narrow M3 remains the general
default because the wider routes add capacitance and the measured
benefit depends on the length of the line. See
[wire corners and read pacing](rom_timing.md#wire-corners-and-read-pacing).

#### Larger reference geometries

These seven sequential pairs use array geometries from the addressed timing
anchors, including both precharge modes and the LVT skewed sense variant.
Each inset GDS passed full-macro gdscheck DRC. Flat LVS matched 987,164
devices at 8192 × 72 and 1,951,276 devices at 16384 × 72. Both layouts
preserved every named signal and supply pin. Wide shift-ring lanes can
leave the last decoder well tap too far from the right end when a four-finger
wordline driver fills its slot. The generator moves the existing lane tap
in its filler to bring both ends within reach. [Timing anchors](../tests/data/rom_timing_anchors.json)

At 1024 × 592, flat LVS exposed a short in both floorplans. The pointer-reset
wire shared an M5 track with 32 upper-bank bitlines where they connect to M6.
The router now leaves two M5 pitches between these landings and any coarse
clock, reset or data wire crossing the upper bank. Moving reset by 96 nm
preserved the compact macro's 93.864 × 39.766 µm footprint. Both corrected
floorplans matched all 1,013,496 devices and every named pin in flat LVS.

| Words × bits | Mux | Banks | Precharge | Inset (CPP) | Side-by-side GDS (µm) | Inset GDS (µm) | Area saved |
| --- | ---: | ---: | --- | ---: | --- | --- | ---: |
| 1024 × 592 | 1 | 2 | global | 50 | 94.824 × 40.333 | 93.864 × 39.766 | 2.40% |
| 4096 × 72 | 4 | 1 | global | 50 | 99.846 × 23.107 | 94.176 × 22.243 | 9.21% |
| 4096 × 72 | 4 | 1 | selective | 50 | 101.952 × 23.107 | 97.584 × 22.243 | 7.86% |
| 4096 × 148 | 4 | 1 | global, LVT/skew | 50 | 99.360 × 40.252 | 94.992 × 39.280 | 6.70% |
| 4096 × 148 | 8 | 2 | global | 64 | 62.424 × 74.893 | 57.240 × 73.894 | 9.53% |
| 8192 × 72 | 8 | 2 | global | 79 | 103.572 × 40.819 | 97.254 × 39.712 | 8.65% |
| 16384 × 72 | 8 | 2 | global | 55 | 186.030 × 42.115 | 180.198 × 41.008 | 5.68% |

These layouts also predate that select-buffer order. It narrows the
controllers of every row except 1024 × 592 and the mux-4 4096 × 148.

### Predecoders

The predecoders (`rom_predecoder.py`) turn the address pins `A<i>` into the
`PA` and `PB` lines. They stand in the decoder's own rows, in the center lane:

```text
[ends][left slots][joins][predecoder columns][joins][right slots][ends]
```

- **Gates:** each gate is a slot like a word's: a NAND and its driver for an
  AND2, or a driver alone for an address bit's complement `AN<i>`. The slot
  is 486 nm, 9 CPP, since no wordline passes through it.
- **Logic:** a group of bits is decoded as a tree, its low half and high half
  meeting in one AND2 per line. `PA` splits at the row bits instead,
  `PA<r + k m> = R<r> . M<m>`, because `R<r>` is only needed in row `r`'s
  pair. A one-bit group is a buffer, an AND2 with both inputs on one literal.
- **Placement:** a `PA` gate goes to the pair whose rails carry its line.
  Every other gate goes where most of the gates it drives are, or else to
  the pair with the fewest gates. Gates fill columns of two, one per row. A
  pair with an odd number of gates gets a second copy of its most loaded gate,
  in parallel, so that no gate stands across from a filler (V0.M1.AUX.3).
- **Routing:** each pin reaches its line on an M3 stub. Over each pair, a line
  is a horizontal segment on M4 (48 nm tracks) or M6 (64 nm tracks); an M4
  pad, M5 jog and vias connect an M3 stub to M6. Segment ends sit on a 48 nm
  grid (M4.S.2, S.4, S.5). Pairs grow a fin pitch at a time until every
  segment finds a track.
- **Joins:** a line used in more than one pair has an M3 join column beside
  the predecoders. Lines whose pairs don't overlap share a column.

They need at least `2 * interleave` words, so that `PB` has a bit. At 8
words, `predecode=False` leaves the `PA` and `PB` rails as pins.

### Supply grid

The outer filler at each row end carries an M3 strap for each supply, VSS
outside and VDD a track in. A V1, an M2 pad and a V2 tie each strap to every
rail of its net, so every row's VDD and VSS are one net each. The VSS straps
run on down to an M2 bar along the array's top edge, which `build_rom` lands
on every tile's VSS column in both halves. The straps are labelled `VDD` and
`VSS` on M3.

`m5_mesh` adds M3 VSS risers on the array's source columns and full-height
M5 VSS and VDD straps over the array. `chipforge_asap7.devices.rom_signoff`
simulates dynamic IR drop on the drawn supply mesh.

### Independent cell sizes

The four roles can be sized independently. Counts are **(n, p) fins per
finger**, and each role also has an even `*_fingers` count:

```python
decoder = RomDecoderSpec(
    array=RomArraySpec(words=64, bits=64),
    nand_fins=(4, 2),                 # postdecode NAND, per input
    driver_fins=(8, 8),               # final wordline inverter
    predecoder_nand_fins=(6, 3),
    predecoder_driver_fins=(12, 12),   # output and address-complement inverters
)
```

An omitted fin override uses `rows`, whose default is `((3, 3),)`. `rows`
also sets the minimum band heights, which every role, filler and tap shares so
their power rails and wells align. Sizes and finger counts are part of cell
identity, so differently sized decoders can share a GDS library.

### Automatic sizing

`size_rom_decoder` sizes the four roles of this ROM's PA/PB tree. It is
separate from `size_decoder`, the SRAM's. Each predecoder role keeps one size,
so cells stay interchangeable in the placement, and `split` and `interleave`
are preserved. It has two modes:

- **Routed RC, the default.** With no `wl_load_fF`, it minimizes the Elmore
  delay from the address and `EVAL` drivers through the predecoders and M4/M6
  rails to the far end of the M3 wordline. Wire capacitance uses FasterCap
  per-layer coefficients, and resistance the drawn sheet, width and via
  resistances. Fingers and fin heights stay within the slot, lane and
  row-pair budgets. For a flow-through macro it also applies
  `auto_done_delay` (`tune_done_delay`).
- **Capacitance only.** With `wl_load_fF` (or `routed_rc=False`), it iterates
  logical effort at `stage_effort` over gate and estimated wire capacitance,
  rounding up to fins and folding into fingers until the sizes stop growing.
  If the cells do not fit, it raises instead of clipping drive. Past 1024
  fingers per role (`MAX_FINGERS`) it stops with an error: in this mode a
  512-word, 256-bit, 2-fin decoder at interleave 16 or 32 never converges.

```python
from chipforge_asap7.devices import size_rom_decoder

base = RomDecoderSpec(array=RomArraySpec(words=64, bits=64))
sizing = size_rom_decoder(base)
print(sizing.summary())
rom = build_rom(sizing.spec, programmed={(0, 0)})

sizing = size_rom_decoder(
    base,
    wl_load_fF=8.0,                   # TOTAL gates + wire, worst wordline
    wire_load_fF={"PB<0>": 1.2},     # WIRE ONLY; other nets are estimated
)
```

The default calibration is TT/RVT at 0.7 V; another VT needs an explicit
`LogicalEffortModel`. `sizing.stages` reports each role's fins, load and
effort, and `routed_elmore_delay_ps` the routed path delay.
`line_load_fF`, `wire_load_fF`, `fanout`, `supplied_wire_nets`,
`address_input_cap_fF` and `supplied_wl_load` expose the load accounting.
Wire overrides may also name `post_nand` and `pre_nand`. These are estimates,
not PEX.

```bash
uv run asap7-rom --array.words 64 --array.bits 64 --auto-size --out build/rom.gds
uv run asap7-rom --array.words 64 --array.bits 64 --wl-load-ff 8 --out build/rom.gds
```

Without either option the cells keep their drawn sizes. `--stage-effort`
(default 4) sets the capacitance-only target.

### Shape search and routing-aware packing

`search_rom_shapes` searches the address split, decoder interleave, strap
interval, fin count, column mux and bank count at a fixed word count and bit
width, and packs each candidate's predecoders. By default it keeps the spec's
strap interval, fins, mux and banks, tries its interleave plus 8 and 16, and
tries every legal split; an explicit `base.split` restricts the split.

```python
from chipforge_asap7.devices import (
    RomArraySpec, RomDecoderSpec, search_rom_shapes, build_rom,
)

base = RomDecoderSpec(RomArraySpec(words=64, bits=32))
search = search_rom_shapes(base, interleaves=(8, 16), packing_evaluations=64)
chosen = search.best
print(chosen.metrics.area_um2, chosen.metrics.wire_length_um)
rom = build_rom(chosen.spec, programmed={(0, 0), (63, 31)})
```

- **Objective:** the generated envelope area, including the lane, joins and
  routed tracks, with estimated predecode wire length breaking ties. It is
  not polygon area. `search.pareto` keeps the area/wire-length trade-offs.
  `search.rejected` lists unsupported shapes with their reasons, and
  `search.best` raises when none fit.
- **Packing:** the packer starts from the existing placement and keeps an
  incumbent whose cost never worsens. It swaps and reorders gates in a pair
  and moves non-`PA` gates between pairs, under the ASAP7 routing clearances.
  The default budget is 64 unique placement evaluations per shape, seed 0; a
  budget of one keeps the baseline.
- **Sizing:** device sizes are kept by default. `sizing={}` runs
  `size_rom_decoder` on every trial, or pass its options, such as
  `sizing={"wl_load_fF": 8.0, "stage_effort": 4.0}`.

```bash
uv run asap7-rom --array.words 64 --array.bits 32 --search \
  --search-interleaves 8 16 --out build/rom_search.gds
```

`--search-straps`, `--search-fins`, `--search-muxes` and `--search-banks`
widen the search, and `--auto-size` re-sizes every trial. `--pack` keeps the
shape and packs only its predecoders (`--packing-evaluations`,
`--search-seed`). The report goes beside the GDS with the suffix
`.search.json` (`--search-report` overrides it): the selected shape, its spec
and placement, candidate metrics, rejected shapes and the Pareto front. Search
does not certify timing.

With default device sizes, strap interval 16, seed zero and 64 placement
evaluations per shape, the default interleave/split search gives:

| Words × bits | Baseline envelope (µm²) | Selected envelope (µm²) | Area reduction | Predecode wire, baseline → selected (µm) | Selected split / interleave |
| --- | ---: | ---: | ---: | --- | --- |
| 64 × 32 | 60.433 | 57.355 | 5.1% | 324.522 → 289.795 | 3+3 / 8 |
| 256 × 32 | 226.890 | 212.336 | 6.4% | 1586.210 → 1377.755 | 4+4 / 8 |

`chipforge_asap7.optimization` holds the seeded bounded search and Pareto
selection, without process rules; `devices.rom_search` supplies the ROM's
mutations, costs and sizing policy.

## Array LVS

The array is electrically complete: the tap row ties the substrate, and the
strap rows tie every wordline to M3 and every ISO gate to VSS. So it can be
compared against a flat unit-fin reference, one MOS per FIN x GATE channel:

```python
from chipforge_asap7.verification import render_rom_array_lvs_schematic, run_lvs

reference = tmp_path / "rom_array.lvs.spice"
reference.write_text(render_rom_array_lvs_schematic(spec, sites))
result = run_lvs(gds, reference, out, cell_name=top.name,
                 merge_fin_diffusion=True)
```

- **Devices:** every word transistor (`M_W<w>_B<b>_f<fin>`) and every tile's
  `ISO` device (`M_ISO_T<t>_B<b>_f<fin>`). The strap and tap rows contribute
  none.
- **Nets:** a word's drain is on its bitline exactly when that bit is
  programmed, otherwise on its own floating net `F_W<w>_B<b>`. Bodies are
  `VSS` through the tap row's p+ ties, so a broken tap shows up as a body-net
  mismatch. The last tile's ISO far diffusion is the dangling net
  `F_ISO_END_B<b>`.
- The reference is flat, because the rows' ACTIVE strips touch across tile
  boundaries. `first_word` and `bitline` mirror `build_rom_array`'s labels for
  the half-array builds.

`tests/test_rom_lvs.py` compares 1- and 2-fin RVT arrays and a 1-fin LVT
array, and pins the extracted pin set to `WL<*>`, `BL<*>` and `VSS`. A
reference that programs one extra bit, and one whose two floating nets are
bridged, both fail. The whole macro is compared by `--package ... --lvs`
([rom_package.md](rom_package.md#checks)).

## Checks

gdscheck reports no violations on:

- the array (`build_rom_array`, with its strap rows, tap row and closed edges):
  1 to 3 fins with no bits, every bit or a checkerboard programmed; LVT and
  SLVT tiles; arrays up to 128 x 33;
- the ROM with its decoder and predecoders: 1 to 3 fins; 16 to 512 words with
  the center lane, and the decoder alone at 512; an interleave of 8 or 16;
  RVT, LVT and SLVT tiles; `predecode=False` at 16 and 256 words with the lane
  and at 8 without; `lane=False` at 16 words; a decoder sized by
  `size_rom_decoder`;
- the two selected, checkerboard-programmed shapes in the search table above.

The tests extract nets and check them:

- `test_straps_wire_every_gate`: each word transistor's gate is on its
  `WL<w>`; every source, `ISO` gate and tap tie is on `VSS`; a drain is on
  `BL<b>` exactly when its bit is programmed. It needs gdstk, which isn't a
  project dependency, and skips without it.
- `test_each_wordline_is_the_and_of_its_lines`: each `WL<w>` is driven by one
  inverter between `VDD` and `VSS`, whose input pull-ups are gated by exactly
  `w`'s `PA` and `PB` lines; every pin is one net and no two pins short.
- `test_each_address_raises_its_own_wordline`: simulating the extracted
  transistors at switch level from the address pins, every address raises
  exactly its own wordline, and only that word's programmed bits pull a
  bitline to `VSS`, in the word's own half. The search tests check the same
  on searched 16- and 64-word layouts.

Packaged macros are checked with `--drc --lvs`
([rom_package.md](rom_package.md#checks)). Their timing is simulated with
estimated wires; nothing in the read is extracted
([rom_timing.md](rom_timing.md)).
