# Simulation and verification

The checks the generators and macros are held to, and how to run each one.
DRC is gdscheck (`chipforge_asap7.verification.drc.run_drc`, found through
`GDSCHECK`, `PATH` or the usual checkouts). LVS is gdsbend where a checkout is
found and KLayout elsewhere ([below](#lvs-engine)). The SPICE benches are
compact-model tests, not post-layout proofs, and the extraction flow is research
grade, not sign-off.

`asap7 verify` (also `asap7-verify`) runs `chipforge_asap7.verification`:

| Subcommand | What it does |
| --- | --- |
| `lvs` | LVS of one cell against a schematic |
| `pex` | LVS, KPEX resistance and FasterCap capacitance |
| `validate` | Compare an extracted `INVxp33` to the released views |
| `reference-inverter` | Extract and correlate the released `INVxp33` end to end |

`asap7 reduce` (also `asap7-reduce`) runs [layout reduction](#layout-reduction).

## SPICE benches

Every bench runs ngspice with BSIM-CMG 107 through OSDI. Put an OSDI-capable
`ngspice` and the `openvaf` compiler on `PATH`; `uv` installs neither.
OpenVAF compiles the Verilog-A source (`--bsimcmg-source`) into an OSDI
library. `--osdi /path/to/BSIMCMG107.osdi` uses a compiled one instead and
needs no OpenVAF. `--ngspice` and `--openvaf` name executables outside `PATH`.
Without `--model-card` and `--bsimcmg-source`, the benches read
`ASAP7_MODEL_CARD` and `BSIMCMG107_SOURCE`, then look for sibling `asap7` and
`Xyce` checkouts.

| Bench | Command | Output |
| --- | --- | --- |
| One FinFET, DC | `python -m chipforge_asap7.devices.spice` | `build/finfet_spice/` |
| Sense amplifier | `python -m chipforge_asap7.devices.sense_amp_spice` | `build/sense_amp_spice/` |
| 6T SRAM read, clock to Q | `asap7-sram6t-read`, `asap7 sram 6t-read` | `build/sram6t_read/` |
| NOR-ROM bitline read | `asap7-rom-read`, `asap7 rom nor-read` | `build/rom_read/` |

Each writes its decks, logs and `results.json` to its output directory.

### One FinFET

Id-Vg and Id-Vd of one FinFET, then a resistor-loaded switch. The card's
model-level `L=21 nm` default is removed: the DUT uses the drawn
`FinFETSpec.gate_length`, 20 nm. Allow for that when comparing with
simulations at the card's default length.

```bash
uv run python -m chipforge_asap7.devices.spice \
  --model-card /path/to/7nm_TT_160803.pm \
  --bsimcmg-source /path/to/bsimcmg_107.0.0/code \
  --out build/finfet_spice
```

### Sense amplifier

A transient bench for OpenFinRAM's 16-transistor `sense_amp_sram`
(`sense_amp_transistors()`: the circuit `SenseAmpRowSpec` draws, plus four
output dummies). It precharges `QA`/`QAN`, releases active-low `SAPRECHN`,
asserts `SAE` 20 ps later, and runs both input polarities. A case passes only
if the expected output ends above 80 % of VDD, its complement below 20 %, and
the output differential reaches 80 % of VDD. Defaults, each a CLI option: 100
mV input differential, 12-fin nFETs, 4-fin pFETs, 1 fF output loads. It also
reports resolution delays, peak currents and energy.

### 6T SRAM read path, clock to Q

`asap7-sram6t-read` (`chipforge_asap7.devices.sram6t_read_spice`) is
OpenFinRAM's Table III read bench, moved from Xyce to ngspice. A
`sram_cell_6t_122` cell reads onto a bitline loaded with 0.06 fF per cell,
through OpenFinRAM's precharge and column mux, the 16T sense amplifier, an
`io_nand` latch and the tristate output buffer. SAE fires the measured
wordline-to-100 mV bitline access after CLK, plus an 85 ps guard. Two cycles
read a 1 then a 0.

```bash
uv run asap7-sram6t-read --words 128 256 512 1024 \
  --model-card ../asap7/asap7_pdk_r1p7/models/hspice/7nm_TT.pm
```

At the MOST report's stimulus point (0.04 ns input slew, 46.08 fF output
load, TT, 0.7 V, 25 °C), in ns:

| Words per bitline | Bitline access | Cell rise | Cell fall | Rise / fall transition | OpenFinRAM Xyce rise / fall |
|---|---:|---:|---:|---:|---:|
| 128 | 0.028 | 0.183 | 0.186 | 0.061 / 0.046 | — |
| 256 | 0.054 | 0.209 | 0.211 | 0.061 / 0.046 | 0.217 / 0.221 |
| 512 | 0.104 | 0.259 | 0.261 | 0.061 / 0.046 | 0.272 / 0.274 |
| 1024 | 0.205 | 0.361 | 0.362 | 0.061 / 0.046 | 0.383 / 0.385 |

These run 4-6 % below OpenFinRAM's Xyce transients, with matching
transitions (Xyce 0.063 / 0.048 ns). The ASAP7 SRAM add-on's `.lib` gives
0.189 / 0.182 ns at 128 words and 0.198 / 0.191 ns at 256. Unlike
OpenFinRAM's deck, the output latch starts holding 0, so the first rise is a
real read rather than the buffer enable (36 ps).

Limits: the column is a lumped capacitance without wire resistance, so the
deepest columns overstate a banked array's delay; SAE timing is a fixed
guard, not a replica; and it is one corner of one model card.

### NOR-ROM bitline read

`asap7-rom-read` (`chipforge_asap7.devices.rom_read_spice`) reads one NOR-ROM
bit row: a distributed M2 bitline with `words - 1` programmed off transistors
on it and the selected word at the far end, driven through the drawn
wordline, decoder and predecoders. The model, results and limits are in
[rom.md](rom.md#read-electrically-1-fin-against-2).

### Plots and waveforms

The FinFET and sense-amplifier benches take `--plot` (needs the `plot` extra)
and draw the run, pass or fail, with its pass criteria, to `dc.png` or
`transient.png` beside `results.json`.
`python -m chipforge_asap7.devices.spice_plots RUN_DIR...` re-plots finished
runs. Each deck also saves every node, internal ones included, to a `.raw`
file (`transfer.raw`, `sa_high.raw`, ...) for a waveform viewer, `spicelib`
or ngspice (`load sa_high.raw`, then `plot v(qa) v(qan)`).

## Open LVS and PEX

An open alternative to the unpublished sign-off decks:

1. KLayout extracts unit-fin MOS4 devices and proves D/G/S/B topology against
   CDL. Released standard-cell `NFIN` devices are normalized to one device per
   fin.
2. FasterCap solves a 3-D capacitance matrix for diffusion, gate, LI, vias and
   BEOL.
3. KPEX/2.5D extracts distributed sheet and via resistance. The merger
   reconnects each MOS terminal to its resistance-port node, which KPEX 0.3.x's
   stock expander does not.
4. The results combine with one BSIM-CMG `NFIN=1` instance per channel.
   Zero-ohm port aliases become 1 mOhm in the runnable SPICE; the CSV and
   protobuf keep raw values.
5. `INVxp33_ASAP7_75t_R` is correlated against the released xACT3D netlist,
   TT NLDM Liberty table and a BSIM-CMG 107 transient.

Requirements: Python 3.12 or newer (KPEX 0.3.12), the KLayout executable 0.30
or newer on `PATH` or in `KLAYOUT_BIN`, and for the reference timing check the
ngspice and OSDI setup above plus `7z` on `PATH` for the compressed Liberty.

```bash
uv sync --python 3.12 --extra gds --extra pex
# FasterCap is LGPL-2.1, built from three pinned upstream repositories.
# Needs cmake, g++, git, wxWidgets development headers and Eigen.
scripts/build_fastercap.sh build/fastercap
```

`find_fastercap` looks in that build location, on `PATH` and at
`/opt/FasterCap/FasterCap`; `FASTERCAP_EXE` points it elsewhere.
`tests/test_pex.py` runs the field-solve regression when it finds a solver;
`ASAP7_REQUIRE_TOOLS=1` turns a missing tool into a failure.

```bash
uv run python -m chipforge_asap7.verification pex \
  --gds build/nmos_fin_111.gds --schematic build/nmos_fin_111.cdl \
  --cell nmos_fin_111 --substrate-net B \
  --model-card /path/to/7nm_TT_160803.pm --out build/pex/nmos_fin_111

uv run python -m chipforge_asap7.verification reference-inverter \
  --asap7-root /path/to/asap7 --model-card /path/to/7nm_TT_160803.pm \
  --bsimcmg-source /path/to/bsimcmg_107.0.0/code --out build/pex/reference_inv
```

`--osdi` can replace `--bsimcmg-source`; `--smoke` selects a coarse field mesh
for CI. Each run keeps every intermediate (LVS database, KPEX technology,
FasterCap matrices, distributed-R CSV, post-layout SPICE) and a JSON report.

On the reference run, topology matched, BSIM rise and fall delays were about
0.89x the nearest Liberty entries, total wire capacitance was 0.93x xACT and
open A-Y field coupling 0.44x.

### Process stack

`verification/stack.py` is the stack the open flow solves, labeled
`research-grade_not_signoff`. `verification/asap7.itf` is the same stack as an
Interconnect Technology Format file, for extraction tools that read one, such as
StarRC and OpenROAD's `read_itf`. Its header lists the sources.

From M1 up, both have the ASAP7 authors' heights: a metal is twice as thick as
its minimum width, and a via is 1.1 times as tall as the metal under it is
thick. V0's height is not published; it has V1's. They differ in the dielectric:
k = 2.7 in `stack.py`, and the authors' 2.9 with a hard mask of 4.2 on each metal
in `asap7.itf`.

`stack.py` has three sets of wire resistance, chosen once at import by
`ASAP7_WIRE_CORNER`. In Ω/µm at minimum width:

| Corner | M1–M3 | M4–M5 | M6–M7 | M8–M9 | What it is |
| --- | ---: | ---: | ---: | ---: | --- |
| `typical` | 66.7 | 32.1 | 15.6 | 9.0 | The authors' sheet resistance, as in `asap7.itf` |
| `roadmap` | 133 | 56 | 24 | 13.3 | The industry roadmaps' copper for a real 7 nm process |
| `maximum` | 188 | 77 | 32 | 17.7 | The same copper 10% narrower and 10% thinner, to sign off setup on |

`typical` and `maximum` are the PEX corners of our lambdapdk fork. `typical` was
the `roadmap` table until 2026-12-25, and the SPICE runs stored in the package were
made with it. What is fitted to those runs keeps those wires (`stack.FITTED_CORNER`):
the Liberty estimates of every macro, and the NOR ROM's delay counts and `PRECHN`
limit. So no layout or Liberty file changed with the table. New simulations and
extractions use the corner's own wires. A NOR ROM timing report from before then loads
only with `ASAP7_WIRE_CORNER=roadmap`.

Five of the PDK's cells that route on M2 (`FAx1`, `DFFHQNx1`, `SDFHx1`,
`DFFASRHQNx1`, `ICGx4`), solved in 3-D and compared with their released xACT
netlists:

| Stack | M2 to M2 coupling | M1 to M2 coupling |
| --- | ---: | ---: |
| `stack.py` | +2% | +10% |
| `asap7.itf` | +14% | +24% |
| `stack.py` with its earlier gaps of 18 to 48 nm | −6% | +73% |

OpenROAD 26Q4 reads `asap7.itf` without a warning. Its own field solver gives
+11% and +31% on `FAx1`, where this solve gives +10% and +31%.

Some wire capacitances in the macro models were solved on those earlier gaps, and
coarsely. They stay, because the timing calibration was fitted with them. In
fF/µm:

| NOR ROM wire | In use | Converged on today's stack |
| --- | ---: | ---: |
| M2, 54 nm pitch | 0.116 | 0.109 |
| M3, 81 nm pitch | 0.105 | 0.088 |
| M3, 36 nm pitch | 0.118 | 0.157 |
| M4, 48 nm pitch | 0.159 | 0.160 |
| M5, 96 nm pitch | 0.135 | 0.092 |
| M6, 64 nm pitch | 0.149 | 0.159 |

With the right-hand column, a loaded read at the slow corner is 1.5% faster:
1,240 ps instead of 1,260 for 2048 × 355, and 1,276 instead of 1,294 for
4096 × 355.

## LVS engine

`run_hierarchical_lvs`, `asap7 verify lvs` and the ROM and BROM packages run in
gdsbend, a separate engine that is not public, if `CHIPFORGE_GDSBEND` names a
checkout or one lies beside this repository as `../gdsbend`, and in KLayout if
not. gdsbend compares a 512 x 64 SRAM in about 16 s.

A plain `run_lvs` call runs in KLayout, since its caller may read the `.lvsdb` or
the extracted netlist. `engine="auto"` asks for the choice above and returns the
verdict, the pins and gdsbend's report. `CHIPFORGE_LVS_ENGINE` set to `klayout`,
`gdsbend` or `shadow` (both, with a log of the differences) decides for every call
that does not name an engine itself.

KLayout still does what gdsbend cannot decide: references that name the inside of
a stack once per fin, custom decks, `blank_circuits` and extraction without a
comparison. Under `auto` it also decides where the port names differ, since
gdsbend pairs ports by the labels of the layout's top cell and KLayout by
structure. `lvs_engine.py` documents the other settings.

## LVS of an assembled macro

`run_lvs` proves a generated cell against a reference written for it.
`run_hierarchical_lvs` is for a layout this package did not draw: released
standard cells, hard IP and an SRAM array, against the designer's netlist.

```python
from chipforge_asap7.verification import run_hierarchical_lvs

result = run_hierarchical_lvs("sram.gds", "sram.sp", "build/lvs", cell_name="sram_x4x2x1",
                              flatten_circuits=("sram_cell_*",))
result.matched, result.failing, result.series_order_cells
print(result.describe())
```

Three options of `run_lvs` and of the deck make such a comparison meaningful:

- **`merge_fin_diffusion`.** The generated cells' references name the
  uncontacted node inside a series stack once per fin. The ASAP7 Calibre deck,
  and so every released CDL, takes source/drain as the whole ACTIVE outside
  the gate, one net. Without this option no standard cell with a stack matches
  its CDL; with it, all 24 in OpenFinRAM's controller do except the two below.
- **`flatten_circuits`.** A bitcell's transistors are completed by its
  neighbours: the layout's `sram_cell_8t` holds 3 devices and its schematic 14.
- **Series order.** Released cells can order a series stack differently in
  GDS and CDL (`AOI211xp5`'s pull-up, `AO21x1`'s pull-down). KLayout then
  fails the cell, or matches it by swapping pins and breaks the parent.
  `summarize_lvsdb` reports such pairings (`renamed_pins`) and decides
  `series_order_only`: both sides reduce to equal series/parallel trees with
  unordered series and equal fins per input. A cell proven that way is
  compared by pin name (`blank_circuits`) in a second pass and listed in
  `series_order_cells`. A NOR offered for a NAND, or a cell one fin short, is
  not excused.

A failing circuit also gets `supply_shorts`: instance pins on a supply net in
the layout and not in the reference. `double_implant_is_tap=False` shows past
one error, ACTIVE under both implants acting as a well tap; it is not for
passing with it. The report reader runs inside KLayout's own Python and needs
nothing else.

## Layout reduction

`reduce_layout` removes shapes a cell does not need: delete or shrink a piece,
and keep the edit if the cell is still right. Its output is a list of findings
to promote into spec knobs; `InverterSpec.input_rows`, `input_reach` and
`DriverSliceSpec.trim_driver_input` came from it.

"Still right" is three checks, cheapest first:

1. **LVS matches and every reference pin is still extracted.** KLayout pairs
   nets by topology, so a label that has lost its metal still matches. The
   shape under each top-level pin label is never deleted, only shrunk to a
   landing around the label.
2. **No DRC category is worse** than in the unedited layout
   (`verification.drc.run_drc`).
3. **Extraction agrees.** Each net's worst resistance (pin to each device
   terminal, or, without a pin, driving diffusion to each gate) must stay at
   or below `R_baseline * (1 + r_tolerance) + 0.05 ohm`. The
   switched-capacitance cost, with signal coupling counted as Miller
   capacitance, may exceed the best cost so far by `cost_tolerance`. The
   defaults are 5 % and 3 %: set them with `--r-tolerance` and
   `--cost-tolerance` or the `ReductionConfig` fields.

Deletion runs over vias, then metals, then LIG, to a fixed point. Then each
surviving wire's ends are pulled in by a k-section search. Shapes touching the
cell's `BOUNDARY` are never edited, and a wire end under other metal is left
alone.

```bash
asap7-reduce --gds inv.gds --schematic inv.sp --cell INV --out build/reduce
asap7-reduce ... --no-capacitance   # resistance floors only, no field solver
```

```python
from chipforge_asap7.verification.reduce import ReductionConfig, reduce_layout

result = reduce_layout("inv.gds", "inv.sp", "build/reduce", cell_name="INV")
print(result.summary())           # edits per layer, what extraction refused, before/after
result.gds, result.report         # INV_reduced.gds, reduction.json
```

FasterCap must converge to compare layouts: `pex_tolerance` defaults to 0.02,
where at 0.08-0.15 the same edits read as anything from -56 % to +6 %. So the
field solve runs three times (before, after deleting, after shrinking), and
`run_open_pex(capacitance=False)`, exact and seconds long, gates every batch.
Reduce a cell in the parent that uses it, since a leaf reduced alone gives up
landings its parent needs; the report names the cell each edit belongs to.

On `InverterSpec(rows=((4, 6), (3, 3)), fingers=2, abut=False)`, with its one
pin on row 0, three edits survive (234 probes and three field solves, 5
minutes on 8 cores):

| Edit | Shape | Why it could go |
| --- | --- | --- |
| delete | row-1 M1 input strap, 18 x 134 | a second landing nothing uses |
| delete | the V0 under it | only fed the strap |
| shrink | row-0 M1 input strap, 242 nm to 36 nm | the landing at the contact is enough |

Cost falls 1.214 to 1.096 fF (-9.7 %) and A-Y coupling 0.196 to 0.169 fF,
with every pin-to-device resistance unchanged. The row-1 LIG pad stays: LVS
and DRC would let it go, but it ties the two fingers' gates at the far end,
and without it the worst gate resistance goes 126 to 199 ohm.

Reducing a whole `DriverSliceSpec` (`--no-capacitance`, 1223 probes, 9
minutes on 12 cores) deletes the same strap and V0, shortens the row-0 strap
only to 68-171 where the slice router lands, trims three NAND input bars, and
keeps the row-1 LIG because the NAND-to-inverter net `int[B0,SEL,WL0]` would
go 384 to 457 ohm.
