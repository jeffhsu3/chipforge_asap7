# Column IO and bitline periphery

Bitline precharge, column mux, sense amplifier, write driver and output
latch, on the `rowcell` substrate (`chipforge_asap7.devices.rowcell`): a
594 nm row pair, one 8T bitcell row, with VDD shared in the middle,
full-height M3 tracks for data and control, and M4 across the block.

DRC is gdscheck. The 297 nm row's 135 nm n band has no room for gdscheck's
25 nm clearances, so its cells put a via pad's end 18 nm from its rail
(M1.S.2) and the first M2 track 21 nm from the landings below (M2.S.2). Their
DRC tests allow these two, `rowcell.RUNSET_RESIDUAL_RULES`, and nothing else.
On an n band of 162 nm or more the cells take the 25 nm clearances
(`tip_clearances`) and are clean of both.

## Parametric bitline leaf: precharge and column mux

`BitlineMuxSpec` is the part of a column IO that repeats at the bitline pitch:
two precharge pFETs and a transmission-gate column select, six transistors per
bitline pair, as the released `sram_prech_ymux_6t112`. The default row is
297 nm, half an 8T bitcell row, with unequal bands
(`RowStack(band_height=(135, 162))`; one integer still means both).

```python
from chipforge_asap7.devices import (
    BitlineMuxSpec, build_bitline_mux, build_bitline_mux_group,
)

spec = BitlineMuxSpec(n_fins=3, p_fins=3, selects=4, select=0)
spec.cell_name            # "blmux_3n3p_h135x162_s0of4"
spec.width, spec.height   # (702, 297) nm
spec.tracks_y             # {"BL": 80, "BLN": 116, "YSEL": 152, "YSELN": 188}  M2
spec.track_x              # SA, SAN, PRECHN, YSEL[0..3], YSELN[0..3]           M3
leaf = build_bitline_mux(spec)
mux = build_bitline_mux_group(spec)   # four leaves, 702 x 1188 nm, a 4:1 mux
```

No nFET shares a gate with the pFET above it: the transmission gate wants
`YSEL` below and `YSELN` above, and precharge has no nFET. So every n-only or
p-only device gets its own gate column:

```
column   xa   Ga   x0   G0   x1   G1   x2   G2   x3   G3   x4   Gb   xb
p band         .   SA  YSELN BL  PRECHN VDD PRECHN BLN YSELN SAN   .
n band   BL  YSEL  SA    .    .    .    .    .    .    .   SAN YSEL BLN
```

`SA`, `SAN` and `PRECHN` run through every leaf on full-height M3, with all
`selects` select pairs on 36 nm tracks either side; a leaf taps its own. Each
select costs 36 nm a side: 486 nm wide at 2:1, 702 at 4:1, 918 at 8:1.
`build_bitline_mux_group` stacks the leaves, alternate ones flipped so
neighbours share a rail; that is the whole of the mux routing. Bitlines enter
on M2 at the left edge.

`tests/test_bitline_mux_drc.py`: a leaf alone reports only `ACTIVE.LUP.1`;
inside `filler leaf filler tap filler` it is clean; stacking adds nothing.
`tests/test_bitline_mux_lvs.py` matches leaves against a unit-fin reference
and a group against `render_bitline_mux_group_lvs_schematic` (`SA`, `SAN`,
`PRECHN` one net each, each select reaching only its leaf). Two leaves on one
select fail, as does a wrong fin count.

```bash
uv run asap7-bitline-mux --selects 4 --group --out build/blmux/group4.gds
```

### Two rows, and bitlines where the array puts them

Two ports' leaves cannot share a strip (their M3 tracks sit at the same x), so
each port gets a strip at its own end of the bitlines and the whole 594 nm
bitcell row per pair. `rows=2` places the row twice, the second mirrored
about the VDD rail, in parallel: twice the fins for one gate pitch of width.

`bitline_entry=(y_BL, y_BLN)` is where the pair crosses the leaf's left edge,
and `bitline_layer` its metal. Two M3 columns outside the select tracks take
each bitline to its M2 track in both rows; on M4 the column ends in an
18 x 24 nm V3 under a 24 nm stub. For OpenFinRAM's `sram_cell_8t`, port A on
M2 and port B on M4:

```python
port_a = BitlineMuxSpec(rows=2, bitline_entry=(348.5, 245.5))                     # 756 x 594 nm
port_b = BitlineMuxSpec(rows=2, bitline_entry=(510, 78), bitline_layer="M4")
```

An entry that puts two nets' M2 within a space of each other is rejected.
Alternate leaves in a group are flipped, as an array flips alternate rows.
Port A's strip goes on the left of the array mirrored in x, port B's on the
right as drawn.

`grid_offset=13.5` shifts the leaf up its row onto the bitcell's fin grid (a
standard cell centres a fin space on its edge, a bitcell a fin), so it abuts
the array as the released bank's periphery does. `bitline_entry` stays
measured from the row, and `for_row(i)` moves a flipped leaf's landings to
match.

The DRC and LVS tests cover these alone, terminated and stacked; a leaf whose
upper row has lost its V2 must fail.

## Write driver and output latch

The other two per-column IO cells, drawn on two leaf rows (594 nm) so the
three abut. Both keep the released bank's topology and take fins, band height
and VT as parameters.

```python
from chipforge_asap7.devices import WriteDriverSpec, OutputLatchSpec

WriteDriverSpec(n_fins=3, p_fins=3, keeper_fins=1)   # 648 x 594 nm, "wrdrv_3n3p_k1_h135x162"
OutputLatchSpec(n_fins=3, p_fins=3, fingers=2)        # 756 x 594 nm, "outlatch_3n3p_f2_h135x162"
```

`WriteDriverSpec` is the released `write_driver_sram`. Two nFET pass gates
load `(D, DN)` into a cross-coupled latch while write enable is low; two
transmission gates put the latch on `SA`/`SAN` while it is high, so the
latch's pull-downs write the bitline. The latch's pFET keepers
(`keeper_fins`, one by default) are their own narrow island so a pass gate
can overwrite them. `SA`, `SAN` are full-height M3 tracks; `D`, `WRENA`,
`WRENAN` are M3 stubs from the bottom edge.

`OutputLatchSpec` is the released latch and driver: two NAND2s cross-coupled
as an SR latch set by the sense amplifier's `QA`/`QAN` (both high while it
precharges, the hold state), an inverter, and a tristate inverter onto the
data pin enabled by `OE`/`OEB`. The tristate is drawn in pairs of fingers
(`fingers` must be even), because its nFET and pFET enable stripes cannot
share poly. `QA`/`QAN` leave on M3 at the bottom, `OE`/`OEB`/`Q` at the top.

`tests/test_write_driver_physical.py` and `tests/test_output_latch_physical.py`
match every variant against a unit-fin LVS reference and find only
`ACTIVE.LUP.1` alone and nothing inside a filler/tap row; a stronger keeper
or more fingers than drawn fails. The three IO cells abutted on one row pair,
terminated, report nothing.

```bash
uv run asap7-write-driver --keeper-fins 1 --out build/io/wrdrv.gds
uv run asap7-output-latch --fingers 4 --out build/io/outlatch.gds
```

## Sense amplifier on the IO row

`SenseAmpRowSpec` is the released amplifier drawn as an IO cell, 702 x 594 nm
at the defaults, so the four column cells abut. A current-latched
differential pair: `SA`/`SAN` gate the input nFETs, `SAE` the tail, the drains
feed a cross-coupled nFET pair under a cross-coupled pFET pair, and `SAPRECHN`
precharges and equalizes the outputs. The released cell's four output dummies
are not drawn.

```python
from chipforge_asap7.devices import SenseAmpRowSpec

SenseAmpRowSpec(n_fingers=2, tail_fingers=2)   # "sarow_3n3p_f2t2_h135x162", 702 x 594 nm
SenseAmpRowSpec(n_fingers=4, tail_fingers=4)   # 1242 x 594 nm
```

The bottom row's n band is one interleaved chain, `52 57 QAN 57 52 VSS 52 58
QA 58 52` under `SA QA QA SA SAE SAE SAN QAN QAN SAN`, with the cross-coupled
pFETs above it on the `QA`/`QAN` stripes. The row above holds the precharge
and equalizer on one `SAPRECHN` pad. `SA`, `SAN`, `SAE` leave on M3 at the
bottom; `SAPRECHN`, `QA`, `QAN` at the top.

`tests/test_sense_amp_row_physical.py` holds every variant to the write
driver's contract; a longer tail than drawn fails. In Xyce (TT, 0.7 V, 20 fF
a side) the netlist resolves 10 mV of either polarity 13 ps after `SAE`, 3 ps
behind the released amplifier.

```bash
uv run asap7-sense-amp-row --n-fingers 4 --tail-fingers 4 --out build/io/sarow.gds
```

## The column IO block

`IoColumnSpec` places and joins the four cells for one port and one data bit:
the mux group on the left, and beside it a logic column of one row pair per
cell (sense amplifier, output latch, a tap with fillers, write driver). It is
1620 x 2376 nm for a 4:1 group of two-row leaves. The logic column is as wide
as its widest cell, widened if need be so every spare is at least a support
cell wide.

```python
from chipforge_asap7.devices import IoColumnSpec, BitlineMuxSpec, build_io_column

port_a = IoColumnSpec()   # BitlineMuxSpec(rows=2, bitline_entry=(348.5, 245.5)), defaults elsewhere
port_b = IoColumnSpec(mux=BitlineMuxSpec(rows=2, bitline_entry=(510, 78), bitline_layer="M4"))
cell = build_io_column(port_a)
port_a.routes       # {"SA": [(96, [270, 810]), (1878, [270, 918])], ...}
```

The cells are joined on M4, which none of them use, with an 18 x 24 V3 on
each M3 a wire meets: `SA`/`SAN` from the group's tracks to the amplifier and
driver, `QA`/`QAN` from the amplifier into the latch above. Every other pin
is a cell's own metal, labelled once: per-leaf bitlines and selects,
`PRECHN`, `SAE`, `SAPRECHN`, `D`, `WRENA`, `WRENAN`, `OE`, `OEB`, `Q` and
each rail. Controls leave on M3 at the block's top and bottom edges, clear of
its M4, for a macro router.

| Option | Effect |
| --- | --- |
| `one_sense_phase=True` | Straps `SAPRECHN` to `SAE` on M3 and leaves one `SAE` pin, on the top stub |
| `role="read"` | Amplifier and latch only, support fill elsewhere; name gains `_rd`; 1620 nm wide |
| `role="write"` | Write driver only, support fill elsewhere; name gains `_wr`; 1404 nm wide |
| `two_sided=True` | A second group, mirrored, on the logic column's right; must read and write |

The 1R1W column ([sram_1r1w.md](sram_1r1w.md)) uses one read and one write
block. A two-sided block shares one amplifier, driver and latch between two
facing arrays, of which a cycle accesses one, by carrying the `SA`/`SAN` M4
lines across to the second group. Each group keeps its own precharge and
selects; the second's pins take `_R` (`BL_R[i]`, `YSEL_R[i]`, `PRECHN_R`).
The four-leaf block is 2376 nm wide instead of two blocks' 3240, and its
sense lines also carry the second group's unselected leaves.

`block_netlist(spec)` is the whole block as one flat BSIM-CMG subcircuit;
OpenFinRAM's `iocol_sram_8t_a/b` are this block and its deck instantiates
that netlist. Two blocks built into one gdspy library share their logic cells
and supports.

`tests/test_io_column_physical.py` holds port-A, port-B, two-sided and an 8:1
block with a bigger amplifier and latch to gdscheck (nothing beyond the
residual rules; without the tap, `ACTIVE.LUP.1` alone) and to a flat unit-fin
LVS reference (`render_io_column_lvs_schematic`). A reference with `QA` and
`QAN` crossed fails, as does a two-sided one whose second group has its own
sense lines.

```bash
uv run asap7-io-column --mux.selects 4 --out build/io/iocol_port_a.gds
uv run asap7-io-column --mux.bitline-entry 510 78 --mux.bitline-layer M4 --out build/io/iocol_port_b.gds
```

---

See also:
- [Cell generators index](devices.md)
- [Parametric FinFET](finfet.md)
- [Row decoder and standard-cell row logic](row_decoder.md)
- [Simulation and verification](verification.md)
