# NOR ROM macro package

`asap7-rom --package DIR` writes everything a flow needs to place one programmed
NOR ROM, and can check it:

```sh
asap7-rom --array.words 1024 --array.bits 148 --flow-through \
    --words words.json --package out/ --drc --lvs
```

`--register --keeper` packages the two-phase read instead. `--keeper` keeps each
bitline that read 0 from drooping while `CLK` stays low, and costs three columns
per bit slice. See [the read's limits](rom_timing.md#limits-to-design-around).

`words.json` is a JSON array with one unsigned integer per word. Bit `b` of word
`w` set means a V1 at that bit's site, and that bit reads back as 1. Without
`--words`, `--pattern` fills the array as usual.

`--package` turns on `--edge_pins` and replaces `--out`, `--cdl` and `--views`.
The command exits non-zero if a check it ran failed.

## What it writes

| File | Contents |
|---|---|
| `macro.gds` | The programmed macro, named by its contents |
| `macro.cdl` | Its flat netlist, sized by `nfin` |
| `macro.lef`, `macro.v` | Its abstract and behavioral model |
| `macro_{tt,ff,ss}.lib` | Timing, with `--register` or `--flow-through`: estimated, or measured with `--timing` |
| `abstract.gds`, `abstract.lef` | The shape, under a stable name |
| `manifest.json` | The record of all of the above |

The same input gives the same files byte for byte, in any process.

## Which shapes it can build

A sweep built a registered macro at every width from 2 to 200 bits at 16 to
1024 words, and a latched one up to 167 bits at those depths; some wider
latched widths are refused with a clear error. Core's backend
(`chipforge_backend.nor_rom`) builds 16 to 16384 words (16384 at mux 8), slices
a word into macros of up to 280 bits, and takes paced macros up to 592 bits.
An array taller than 30 µm gets intermediate tap rows
([rom.md](rom.md#tap-row)).

The pins set a second limit on width, because every lane row's outputs leave at
the same few x positions and each needs its own M5 column down to the bottom
edge. A mux-2 lane has six such positions, so a 2048 × 532 macro stacks 104
outputs at each. The pin escape (`devices/rom_pins.py`) tries two orders:

- **Nearest column first.** Each pin gets the column that moves it least, and a
  pin that is shut out goes first on the next of up to 40 passes. This routes
  every shape that built before, and draws it as before. A 2048 × 444 mux-2
  macro takes all 40 passes.
- **Bottom row first.** A taller lane routes from the bottom row up, each
  output to the free column nearest it. The lowest rows fill the lane's own M5
  and the rest cross on M6 to columns over the arrays, up to 15 µm away at 532
  bits. This takes one pass.

A macro that needs the second order runs the 40 passes of the first before it.
Both together take about 10 s at 532 bits and 30 s at 1064.

| Mux-2 sequential macro | Banks | Pin order | Full-macro DRC | Flat LVS |
|---|---:|---|---|---|
| 2048 × 444 | 1 | nearest column, 40 passes | not run | not run |
| 2048 × 532 | 1 | bottom row | clean | matches |
| 2048 × 532 | 2 | bottom row | clean | matches |
| 2048 × 1064 | 2 | bottom row | clean | matches |

LVS of a 532-bit macro compares 1.67 million transistors and takes about half
an hour. The 1064-bit macro has 3.32 million; its LVS took 68 minutes and
21 GB of memory, on another machine. None of these has been simulated. Their timing is an extrapolated
estimate, and its output wire is the M5 column alone: it leaves out the M6 or
M4 run from the lane to the column.

A narrow array adds strap rows to make room for another lane row, which is the
only way the lane gets more tracks: 8 bits draws a strap every 8 rows, 3 bits
every 2, and 2 bits every row. The manifest's `strap_every` records what was
drawn. A 1-bit array is refused because even a strap on every row leaves no
room for one lane row.

Building is not the same as checking. DRC and LVS have run on a sample of these
shapes, so use `--drc --lvs` on any shape you ship.

## Sequential SRAMVT arrays

The backend accepts `bitcell_vt="sram"` on a sequential bank. RVT remains
the default. SRAMVT changes the array, its isolation devices and the
permanently programmed replica. The controller, decoder, pointer rings and
sense lane start at RVT. A clock-target search may choose a faster
peripheral threshold. Inspect `spec.array.bitcell.vt` and
`spec.effective_periph_vt` on the chosen bank.

The following small example exercises the native package and physical checks.

```sh
asap7-rom --sequential --flow-through --ce-paced --banks 2 \
  --array.words 64 --array.bits 32 --array.strap-every 64 \
  --array.bitcell.fins 1 --array.bitcell.vt sram --control-inset-cpp 0 \
  --far-replica --ready-delay 96 --taper-sample --pattern checker \
  --package out/stream --drc --lvs
```

With the ChipForge backend installed, use the same controls on
`chipforge_asap7.chipforge_backend.nor_rom.nor_rom_spec` or
`plan_nor_rom`. For a successful search, rebuild from
`nor_rom_spec(plan.words, plan.bits, **plan.spec_kwargs)`. For a fixed
bank, `nor_plan_geometry(spec)` returns the CLI geometry and the backend
arguments. Logical depth is independent of threshold. Both halves must
contain whole coarse stages, so the quantum in words is
`2 * interleave * column_mux`. Use `nor_rom_depth(n, mux, exact=True)`
to round up to that boundary.

A far replica occupies physical bit 0 on the lower bank. Each lower data
bitline moves up one site. The upper bank keeps its original mapping.
Generate the V1 sites from `spec.map_bank_site` for the selected macro.
Each implant, replica location, qualifier length and latch option is part
of the physical identity. Reuse an abstract only for the same frozen
geometry. The V1 programming step cannot change a threshold marker.

For timing limits and the weak-cell check, see
[Sequential self-timing](rom_timing.md#sequential-self-timing).

## Sharing one abstract

Programming only adds V1s at the array's bit sites, so every image of one shape
has the same footprint, pins and other shapes. A flow can harden a block once
against the abstract and swap each unit's image in afterwards.

- **Names.** `abstract.*` uses `spec.macro_name`, which depends only on the
  shape. An image is `<macro_name>_p<digest>`, and its two array halves are
  `<image>_left` and `<image>_right`. Those three are the only cells whose names
  depend on the contents, so units merged into one chip GDS cannot clash.
- **Abstract GDS.** It is the macro with no data bits set, so it is the same
  file for every image. A block built on it reads all zeros until its image is
  swapped in.
- **Fingerprints.** The manifest's `abstract` record holds `cell`, `lef_sha256`,
  `frozen_geometry_sha256` and `programming_layers`. A flow should refuse an
  image whose record differs from the one it hardened against.

V1 is also the periphery's via, so `frozen_geometry_sha256` leaves out only a V1
centred on a data bit's site, not the whole layer as the B-ROM's does for V2 and
V3. A V1 anywhere else is frozen, including the replica row's.
`programming_layers` still names V1, so a layer-based XOR of two images passes
on any V1 change; the fingerprint is what catches a periphery V1 changing.

## The read it keeps

The manifest's `read` record names the read in the terms of chipforge's
`ROMMacroInterface` (its `docs/rom_macro_contract.md`). With `--register`:

```json
"read": {"contract": "two_phase", "latency": 1, "addr_hold_edge": "fall",
         "reset": {"pin": "RESETN", "active": "low"}}
```

`CLK` high precharges, `CLK` falling latches `A`, and `Q` takes the word just
after the next rise. With `--flow-through` the contract is `edge_flow_through`
and `addr_hold_edge` is `rise`: `CLK` rising latches `A` and starts the read,
and `Q` takes the word before the next rise. Chip enable adds a `chip_enable`
record (`CE`, active high), and a sequential macro adds `"sequential": true`
and a `rewind` record (`REWIND`, active high). With neither `--register` nor
`--flow-through`, `Q` follows the sample latches into the next cycle, which is
no read core supports, and `read` is `null`. Core's bank script refuses a macro
whose record differs from the interface it declares.

A paced macro (`--ce-paced`, see [Paced reads](rom_timing.md#paced-reads))
says so, with each corner's read interval (here estimated, at 1024x592 b2):

```json
"read": {"contract": "edge_flow_through", "latency": 1, "addr_hold_edge": "rise",
         "reset": {"pin": "RESETN", "active": "low"},
         "chip_enable": {"pin": "CE", "active": "high"}, "ce_paced": true,
         "read_interval_ps": {"typical": 1824.3, "fast": 1459.9, "slow": 2500.3}}
```

Its clock target may give `read_interval_cycles` (`S`), `capture_cycles`
(`C`) and `capture_margin_ps`. The `target` block then adds
`edge_period_ps`, `read_interval_ps` and, with `C`, `capture_slack_ps`, and
`required_period_ps` is the period that `S` edges between reads need.

## Checks

| Flag | Runs | Recorded in `artifacts.macro` |
|---|---|---|
| `--drc` | gdscheck on `macro.gds` | `drc`: count per rule, `{}` when clean |
| `--lvs` | KLayout on `macro.gds` against `macro.cdl` | `lvs`: `passed`, `failed` or `timed_out`, with `renamed_pins`, `missing_pins`, `extra_pins` once it finishes |

Both start as `not_run`. Any older `manifest.json` is deleted before the build,
so a run that dies leaves no earlier result behind.

LVS runs on a copy in `lvs/labelled.gds` with its unprogrammed drains labelled,
which makes the compare about 10x faster. Those labels are not in `macro.gds`.
KLayout compares pins by topology, so a pass also requires every expected label
to be present under its own name. LVS reads a label only as a name, so it can't
tell a VDD column labelled VSS; the connectivity tests in
`tests/test_rom_views.py` cover that, not `--lvs`.

`timing_qualified` is `false`. Without `--timing` the Liberty is
[the calibrated estimate](rom_timing.md#the-calibrated-estimate). Two-phase
mux-1 macros have no anchors and keep a 1.5 margin, which SPICE shows can be
optimistic: at 16x6 it gives a shorter `CLK` low than the read needs. A report
from [`--characterize`](rom_timing.md) is simulation with estimated wires, so
`timing_qualified` stays `false` with it too.
