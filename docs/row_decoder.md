# Row decoder and standard-cell row logic

The cells between a decoded address and a wordline driven on the bitcell
pitch. They share the standard-cell row style of `RowStack`: shared
diffusion, continuous poly, rows of alternating orientation and abutting
power rails. DRC here is gdscheck; LVS matches unit-fin references.

## Stacked-band inverter

`InverterSpec` reproduces the released decoder inverter
`dec_inv_62f_halved_AND` (`asap7_sram_0p0/gds/srambank_32b.gds`). Where
`build_finfet` draws a self-contained island, this is a dense peripheral
cell:

```python
from chipforge_asap7.devices import InverterSpec, build_inverter, build_inverter_row

spec = InverterSpec(rows=((18, 18), (13, 13)), fingers=2)
spec.cell_name            # "inv_fin_18n18p_13n13p_2f"
spec.width, spec.height   # (162, 1890) nm -- the released tile, exactly
spec.row_ys               # (0, 1080, 1890): three rails, two standard-cell rows
spec.pull_down_fins       # 62  (the "62f" the released cell is named after)
spec.drc_verifiable       # False -- 13- and 18-fin bands are past the deck's list

row = build_inverter_row(spec, 4)   # the four wordline drivers, as ASU place them
spec.row_placements(4)    # ((0, False), (216, True), (216, False), (432, True))
```

Four bands share one continuous poly and one output strap: 18-fin nFET and
pFET, then a flipped row of 13-fin pFET and nFET. Rows alternate orientation,
so each rail lies between two bands of one polarity. The output crosses a
rail on M1→M2→M3→M2→M1; past two fingers a row's two drain columns tie on M2.
Each band is a `FinFETSpec` drawn by `build_device_band`, shared with
`build_finfet`.

`abut=True` (the default) is the released array style: ACTIVE and implant
overhang the tile so neighbours merge, and each tile draws one more gate than
it owns. `row_placements` mirrors alternate instances so that gate lands on
the neighbour's outermost finger, and `count` tiles become one 54 nm array
with `count` independent inputs and outputs. `abut=False` draws an island
with its own dummy gates and a full select enclosure.

Neither style has a body tap; the released cell has none either. Alone, a
cell reports `ACTIVE.LUP.1`. An abutting row is also 37 nm short of the
row-end enclosure (`ACTIVE.WELL.EN.1`, `NSELECT.ACTIVE.EN.1`,
`PSELECT.ACTIVE.EN.1`) at its two outer edges. `tests/test_inverter_drc.py`
asserts that exact residual set, with the same count for a four-wide row as
for one tile. `tests/test_inverter_lvs.py` matches rows of one, two and four
against that many independent inverters. `tests/test_reference_validation.py`
compares the base layers with the released cell shape for shape.

### Input metal

The released cell draws a tall M1 input strap and a gate contact in every
row. A parent that lands once needs less:

```python
InverterSpec(rows=((4, 6), (3, 3)), input_rows=(0,))                         # one landing, in row 0
InverterSpec(rows=((4, 6), (3, 3)), input_rows=(0,), input_reach=(14, 14))   # ... cut to the via pad
```

| `(4, 6), (3, 3)`, isolated | switched cost | A-Y coupling | worst gate R |
| --- | --- | --- | --- |
| default: full strap, every row | 1.214 fF | 0.196 fF | 126 ohm |
| `input_rows=(0,)` | 1.168 (-3.8 %) | 0.186 | 126 |
| ... and `input_reach=(14, 14)` | 1.093 (-10.0 %) | 0.168 (-14 %) | 126 |

`input_reach` is `(below, above)` the seam in nm; `None` is the full strap.
Both knobs move metal only; the netlist and LVS reference do not change.
Neither removes a row's LIG strap, which ties the fingers' gates at that seam
(without it the worst gate resistance goes from 126 to 199 ohm). A landing
under 36 nm long answers to M1.S.2 (25 nm to a neighbour, not 18), so it
stops 2 nm further from the via rows; the spec rejects that on a one-fin
band, which has no room. `DriverSliceSpec` applies these knobs by default;
they came from [layout reduction](verification.md#layout-reduction).

```bash
uv run asap7-inverter --rows 18 18 13 13 --fingers 2 --out build/inv.gds
uv run asap7-inverter --rows 4 6 3 3 --input-rows 0 --input-reach 14 14 --no-abut
```

## Row support — tap, filler, decap

Two rules are not properties of a logic cell. Latch-up needs a body tie
within 30 µm, and logic cells carry no tap. Implant enclosure needs 46 nm past
the outermost ACTIVE, and an abutting cell stops at 9 nm because the rest
comes from its neighbour. On a four-wide inverter row:

| arrangement | violations |
|---|---|
| `row` | 8 — 2× LUP, 2× WELL.EN, 2× NSELECT.EN, 2× PSELECT.EN |
| `filler row filler` | 2 — LUP only |
| `filler row filler tap filler` | **0** |

```python
from chipforge_asap7.devices import InverterSpec, RowSupportSpec, build_row_support

inverter = InverterSpec(rows=((18, 18), (13, 13)), fingers=2)
tap = RowSupportSpec(stack=inverter.stack, kind="tap")   # same stack, by construction
build_row_support(tap)
tap.width, tap.height   # (108, 1890)
```

`RowStack` owns each band's position, height, polarity and facing rail.
`InverterSpec.stack` and `RowSupportSpec.stack` are the same object, so a tap
cannot half-fit its row. A band defaults to its fins' height (a 2-fin row is
216 nm). `RowStack(rows=((2, 2),), band_height=135)` pins every band to
135 nm, so a row of any legal fin count, and its tap and filler, sit on the
released 270 nm 7.5-track rails. The pinned height is in the stack's `code`
(`2n2p_h135`) and so in its cell names.

**The order matters.** A filler carries the row's implant and extends its
enclosure; a tap carries the opposite. A tap straight against a logic cell
fixes latch-up and leaves the enclosure violation
(`test_row_support_drc.py::test_a_tap_next_to_logic_does_not_replace_a_filler`).

On a 3-fin/3-fin stack, two 135 nm bands, the generated tap and filler are
identical to `TAPCELL_ASAP7_75t_R` and `FILLER_ASAP7_75t_R` on every layer,
including the 16 nm LI rail under each power rail
(`tests/test_reference_validation.py`).

`decap` is the only support cell with devices. The two bands of a row share
one floating gate, so their capacitors sit back to back between VDD and VSS:
half the capacitance of a grounded-gate pair. Stacked rows get their own
plate nets, because the poly is cut at every rail.

`test_row_support_lvs.py` runs LVS with the deck's global body tie off, so
every body terminal must reach its rail through drawn geometry: a terminated
row matches and the same row without its tap does not.

```bash
uv run asap7-row-support --kind tap --stack.rows 18 18 13 13 --out build/tap.gds
```

## Parametric NAND2

`NandSpec` is the released post-decode gate
`dec_nand_12f_12f_for_and_size_reduced_post_decode_P1N1`, in the same
tapless, abutting, shared-diffusion style as the decoder inverter. In the bank
it is the last NAND of the wordline AND tree, `WL<i> = INV62(NAND(PA·WLENA,
PB·PC<i>))`, and feeds `dec_inv_62f_halved_AND`:

```python
from chipforge_asap7.devices import NandSpec, build_nand, build_nand_row

spec = NandSpec(rows=((14, 7),), fingers=2)   # the released tile
spec.width, spec.height        # (216, 675) nm
spec.gate_roles                # ('B', 'A', 'A', 'B')
spec.column_roles("n")         # ('S', 'x', 'Y', 'x', 'S'): rail, series node, output
spec.column_roles("p")         # ('S', 'Y', 'S', 'Y', 'S')
spec.netlist()                 # one series pair and two pull-ups per finger
```

Gates run `B A A B`, so every A gate is on the output side of its series stack
and every B gate on the rail side; in the decoder, A carries the late,
wordline-enable-gated select. The A gates share one LIG pad. `build_nand`
joins the B gates with an M2 bar (flush with the outer vias, so butted tiles
keep 36 nm between ties), which the released cell leaves to its parent.
`fingers` is per input; more than two puts A on M2 as well. `abut=False`
draws an island with edge dummies; `NandSpec(rows=((3, 3),), fingers=1,
abut=False)` is the NAND2xp33 footprint on the 270 nm row. One row only.

`tests/test_nand_drc.py` holds it to the inverter's DRC contract, for two and
four fingers and a `band_height=135` row. `tests/test_nand_lvs.py` matches
tiles and butted rows of one, two and four against unit-fin references, with
the uncontacted series node one net per fin. `tests/test_reference_validation.py`
compares it with the released tile.

```bash
uv run asap7-nand --rows 14 7 --fingers 2 --out build/nand.gds
```

## Decoder sizing and the four-wordline driver slice

`size_decoder` sizes every gate from an address bit to the wordline by
logical effort, in fins. It is arithmetic only and needs nothing installed.
The wordline load sizes the driver; the depth decides how the address splits
into predecode groups and how many gates hang on each predecode line:

```python
from chipforge_asap7.devices import DriverSliceSpec, build_driver_slice, size_decoder

sizing = size_decoder(wl_load_fF=22.8, depth=32, stage_effort=4.43)
sizing.stages["driver"].drive      # 62   -> dec_inv_62f_halved_AND
sizing.nand_rows, sizing.driver_rows   # ((14, 7),)  ((18, 18), (13, 13))
sizing.groups                      # {'PC': 2, 'PB': 2, 'PA': 1}, the released 5-to-32 split
print(sizing.summary())            # every stage: fins, load, effort achieved, delay

spec = DriverSliceSpec.from_sizing(sizing)   # == DriverSliceSpec(), the released slice
spec.width, spec.height            # (432, 3240) nm
spec.wordline_xs                   # [54, 162, 270, 378]: M3 on the 108 nm bitcell pitch
```

`LogicalEffortModel` holds numbers measured with Xyce on the ASAP7 TT
BSIM-CMG card (0.7 V, RVT): tau 1.76 ps, inverter parasitic 0.59, FO4 8.1 ps,
41.7 aF of gate per fin, and a NAND2 logical effort of 1.44. With them a
22.8 fF wordline at the released stage effort reproduces the released driver
and NAND exactly. A deeper decoder at the same stage effort costs
address-input capacitance, not delay. The wire capacitance default is an
assumption, and the wordline's own RC is left to the caller.

`DriverSliceSpec` is the upper 3.24 µm of the released
`post_Decode_and_size_reduced_x1` slice: two rows of two `NandSpec` tiles, the
upper row mirrored, under four `InverterSpec` drivers interleaved as
`build_inverter_row` places them. `WL<i> = SEL . B<i>`. SEL runs on an M2
bar along each NAND row's seam, joined by one M3; each NAND output climbs to
its driver on M3, since M1 cannot cross the VSS rail; each wordline leaves the
driver's top drain contact, on the bitcell pitch, up M3 to the slice edge.
The gates that make SEL and B<i> from the predecode lines are standard cells
in the released slice and are not drawn here.

The drivers carry only the input metal the routing lands on (`spec.driver`),
which on the released size cuts each driver's input M1 from 1.62 µm in two
straps to 0.49 µm in one. `trim_driver_input=False` keeps the full straps for
a custom `router=`; `input_strap_y` reports what is drawn.
`build_driver_slice_support` stacks the filler, tap or decap of both row
stacks into one full-height column.

`tests/test_driver_slice_physical.py` checks the slice alone (tap and row-end
enclosure only), one and two butted slices between support columns (clean),
the released size terminated (clean), and LVS against four ANDs sharing SEL,
with a private-select reference failing.

```bash
uv run asap7-wl-slice --wl-load-ff 22.8 --depth 32 --stage-effort 4.43 --out build/slice.gds
```

---

See also:
- [Cell generators index](devices.md)
- [Parametric FinFET](finfet.md)
- [Column IO and bitline periphery](column_io.md)
- [Simulation and verification](verification.md)
