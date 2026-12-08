# Parametric FinFET: `chipforge_asap7.devices.finfet`

A four-terminal, multi-finger ASAP7 FinFET built on the grid primitives of
`chipforge_asap7.layout` (see the [README](../README.md#chipforge_asap7layout)).
A FinFET's drive comes in whole fins, so the device takes three discrete
counts instead of a width, and is named after them.

```python
from chipforge_asap7.devices import FinFETSpec, nmos_fin, pmos_fin

cell = nmos_fin(fins=1, fingers=2, multipliers=2)  # cell.name == "nmos_fin_122"
spec = FinFETSpec(flavor="p", fins=3, fingers=4)  # "pmos_fin_341"
spec.width, spec.height  # 432, 216  (nm), including tap/routing geometry
spec.gate_xs, spec.sd_xs  # [189, 243, 297, 351], [162, 216, 270, 324, 378]
spec.total_fins  # 12
spec.netlist()  # M0 D G S B pmos_rvt nfin=3 l=20n nf=4 m=1
lvt = FinFETSpec(vt="lvt")  # model nmos_lvt, cell nmos_lvt_fin_111
```

`nmos_fin_122` reads *1 fin, 2 fingers, 2 multipliers*, the same nomenclature
as OpenFinRAM's `sram_cell_6t_122` (`nfin_pu=1, nfin_pd=2, nfin_pg=2`).
Counts of 10 or more switch to `_`-separated fields (`12_2_1`) so `1,12,1` and
`11,2,1` cannot collide.

Fins sit on the 27 nm fin pitch, gates on the 54 nm contacted-poly pitch, and
source/drain columns midway between gates; fingers share the column between
them. Multipliers fold into extra physical fingers, keeping
`fins * fingers * multipliers` channel intersections in one interdigitated
row. LIG joins every active gate, and M1 ties all source columns and all
drain columns. A separate opposite-polarity tap column exposes the real B
terminal, so the cell has four independent M1 pins: D, G, S and B.

The geometry follows the released `INVxp33_ASAP7_75t_R` and
`TAPCELL_ASAP7_75t_R`: full FIN/GATE grids, edge dummy gates, fin-quantized
ACTIVE, legal select/well enclosure, split gate cuts, 24 nm LISD, matching
24 nm SDT, 18 nm V0 and minimum-area M1 landings. The drain M1 is an 18 nm
strip flush with its V0s top and bottom (V0.M1.AUX.3), at least 38 nm long so
its lower edge is a long edge 18 nm from the source rail (M1.S.2 asks 25 nm
of a ≤36 nm edge). RVT is the default; `vt="lvt"`, `"slvt"` and `"sram"`
select the matching model and marker.

```bash
uv run asap7-finfet --fins 2 --fingers 2 --multipliers 2 --out build/nmos_fin_222.gds
```

## FinFET showcase

Six inspection devices at a common scale:

![ASAP7 Parametric FinFET Inspection Showcase](images/finfet_showcase.png)

| Device | Configuration | Size (nm) | Model / VT | Notes |
| --- | --- | ---: | --- | --- |
| `nmos_fin_111` | 1 fin, 1 finger, 1 multiplier | 108 × 81 | `nmos_rvt` | Minimal unit FinFET; 1 channel intersection, edge dummy gates |
| `nmos_fin_231` | 2 fins, 3 fingers, 1 multiplier | 216 × 108 | `nmos_rvt` | 3 shared fingers; interdigitated source/drain columns on M1 |
| `nmos_lvt_fin_342` | 3 fins, 4 fingers, 2 multipliers | 270 × 270 | `nmos_lvt` | Multipliers folded into 8 physical fingers; LVT marker layer |
| `pmos_fin_221` | 2 fins, 2 fingers, 1 multiplier | 162 × 108 | `pmos_rvt` | PMOS device with NWELL enclosure and PSELECT implant |
| `pmos_slvt_fin_332` | 3 fins, 3 fingers, 2 multipliers | 216 × 270 | `pmos_slvt` | 3-fin PMOS with folded multipliers and SLVT marker layer |
| `nmos_sram_fin_212` | 2 fins, 1 finger, 2 multipliers | 108 × 216 | `nmos_sram` | Folded multiplier NMOS with SRAMVT threshold marker |

## Limits and DRC

The generator accepts only the DRC-legal device grid: 20 nm gate length, one
54 nm CPP, 1 to `MAX_FINS` (18) fins, and no arbitrary `sd_dx`. `row_height`
may grow only in whole fin pitches and must leave enough select enclosure for
the body tap. Invalid requests raise instead of producing dirty GDS.

`MAX_FINS` is the tallest device in the released collateral; the released
SRAM banks ship 13-, 14- and 18-fin devices. `MAX_VERIFIABLE_FINS` (12) is
where the public KLayout runset stops: it enumerates `ACTIVE.W.2` /
`SDT.W.3` heights up to twelve fins and reports anything taller as a false
violation. `FinFETSpec.drc_verifiable` reports which side of that line a
device falls on. Neither limits gdscheck, which is this project's DRC
authority.

`tests/test_finfet_drc.py` runs an NMOS/PMOS, VT, fin, finger, multiplier and
row-height matrix through gdscheck and requires it clean, including legal 13-
and 18-fin devices. It finds gdscheck in the workspace or through `GDSCHECK`;
`ASAP7_REQUIRE_TOOLS=1` turns a missing tool into a failure.
`tests/test_finfet_connectivity.py` independently subtracts GCUT, traces
LI/V0/M1 connectivity, proves D/G/S/B are separate, and checks the channel
count.

---

See also:
- [Cell generators index](devices.md)
- [Row decoder and standard-cell row logic](row_decoder.md)
- [Column IO and bitline periphery](column_io.md)
- [Simulation and verification](verification.md)
