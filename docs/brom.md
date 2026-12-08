# ASAP7 blocked ROM

`chipforge_asap7.brom` implements the four-word BROM architecture used in
`chipforge_gt2n`, separately from the poly-wordline NOR-ROM compiler. It
generates transistor CDL, unit-fin LVS references and routed GDS for the
macro, CGEN, address decoder and precharge/output leaf, plus LEF, Verilog
and Liberty views of the macro.

```python
from chipforge_asap7.brom import BromSpec, macro_circuit, build_macro

spec = BromSpec(depth=16, bits=8, ways=1, fins=2, vt="rvt")
circuit = macro_circuit(spec, list(range(16)))
cdl = circuit.netlist()
cell = build_macro(circuit)  # nanometre coordinates
```

Nothing here is timing-qualified: manifests, bench reports and the
`asap7-brom-liberty` files record `timing_qualified: false`.

## Building a macro

Compile a JSON array of unsigned integer words:

```bash
asap7 rom brom --words-json words.json --word-bits 8 \
  --output-dir build/my_brom --drc --lvs
```

`asap7-brom` and `python -m chipforge_asap7.brom` run the same code; the old
names (a positional words file, `--bits`, `--ways`, `--out`) still work.
Install `chipforge-asap7[gds,optimize]`.

The output directory holds `macro.gds`, `macro.cdl`, `macro.lvs.spice`,
`macro.lef`, `macro.v`, `abstract.gds`, `abstract.lef` and `manifest.json`.
Registered and edge-flow-through macros add `macro_{tt,ff,ss}.lib`.
Non-pruned builds also write standalone `cgen`, `decoder` and `output`
cells, plus `controller` and `output_register` when the macro has them.

`--drc` runs the full ASAP7 gdscheck suite on every top. `--lvs` runs the
packaged KLayout unit-fin extractor flat, with body connections and exact
pin names and inventory; shared diffusion needs `merge_fin_diffusion=True`.
A failed check fails the command, and skipped checks are recorded as
`not_run`. The manifest records the read contract, placement and routing
certificates, device inventories, the physical plan and geometry
fingerprints. A timing attachment must match both the circuit and physical
fingerprints.

| Option | Default | Effect |
|---|---|---|
| `--word-bits` | required | Word width |
| `--column-mux` | 1 | Words per physical row: 1, 2, 4 or 8 |
| `--banks` | 1 | Selector arrays sharing the periphery: 1 or 2 |
| `--fins`, `--vt` | 2, `rvt` | 1–3 fins; `rvt`, `lvt`, `slvt` or `sram` |
| `--periph-vt` | `--vt` | Flavor for periphery, centre spine and CGEN lanes |
| `--pattern`, `--depth` | | Test pattern (`none`, `all`, `checker`) instead of words |
| `--clocked`, `--self-timed`, `--pruned` | off | Interface; at most one |
| `--registered-output` | off | Rising-edge Q register |
| `--read-mode` | `two_phase` | Or `edge_flow_through` |
| `--chip-enable`, `--selective-precharge` | off | `CE` pin; precharge only the addressed way |
| `--replica-guard-pairs`, `--replica-extra-blocks`, `--replica-share` | 4, 1, 1 | Replica tuning |
| `--keeper-fins`, `--keeper-stack` | 0, 2 | Bitline keeper |
| `--sized-controls`, `--wire-rc-controls`, `--auto-size` | off | Control sizing |
| `--m5-mesh`, `--m5-mesh-pitch-um` | off, 10.0 | M5 supply straps over the array |
| `--corners`, `--timing`, `--characterize` | all three corners | Liberty corners and data source |
| `--timing-report` | | Attach a timing estimate |
| `--search` | off | Rank shapes analytically |
| `--compact-periphery` | | Deprecated no-op |

`--sized-controls` and `--wire-rc-controls` exclude each other. `--registered-output`,
`--read-mode edge_flow_through`, `--chip-enable` and `--selective-precharge`
need a controller (`--clocked` or `--self-timed`). Replica options and
`--characterize` need `--self-timed`.

`--search` (also `asap7 rom brom-search`) enumerates ways, banks, fins,
replica share, read mode, peripheral VT, selective precharge, auto-sizing and
the M5 mesh at a fixed depth and width, and ranks them by analytical area,
delay, energy or energy-delay product (`--search-objective`) without building
GDS. Given words and an output directory, it then builds the best shape.

| Python entry point | Purpose |
|---|---|
| `macro_circuit`, `clocked_macro_circuit`, `self_timed_macro_circuit(..., replica=ReplicaSpec())`, `pruned_macro_circuit` | Build a circuit from `(spec, words)` |
| `size_control_distribution`, `size_wire_rc_distribution` | Size its controls in place |
| `build_macro(circuit)`; `brom.dense_macro.dense_macro_layout(circuit)` | Routed cell; cell and physical plan |
| `build_periphery(circuit)`; `brom.periphery.periphery_plan(circuit)` | Standalone peripheral cell; its bank, ports, routes and checkpoints |
| `write_brom_package(spec, words, out, ...)` | Everything the CLI writes |
| `brom.views.macro_lef`, `macro_verilog`, `brom_macro_liberty`, `estimate_timing` | Views and analytical timing |

## Circuit and programming

Each block encodes four words. For output column `c`, its selector index is
`k = sum(bit(word[offset], c) << offset)`, for offsets 0 through 3.
The decoder generates `G[k] = (k >> offset) & 1`, and each block's CGEN
generates `C[block,k] = SEL[block] & G[k]`. One NMOS per block and physical
column discharges the bitline when its programmed candidate is high.

The sixteen G functions follow GT2N's literal/NOR/NAND/AND/OR/XOR mapping.
The CGEN has sixteen six-transistor AND2s, with SEL at the ground side of
each NAND stack. Block decoding uses a shared binary prefix tree. `SEL` is
gated by both EVAL and PRECHN, so precharge suppresses selection even if EVAL
is asserted; this does not replace timing margins.

Each readout cell has a PMOS precharger, a CMOS inverter and the optional
keeper. At 4:1, four columns feed each output through a static one-hot mux of
two AOI22 gates and a NAND2 (20T), tested over its full 256-entry truth
table. An eight-transistor transmission-gate latch holds each output while
the next read precharges. Address latches are transparent during precharge
and hold the address throughout evaluation.

Depth is a positive multiple of `4 * ways`; non-power-of-two depths are
allowed, and unused address codes select no block. The lowest `log2(ways)`
address bits select the way, the next two the word offset, and the rest the
block. Physical column `bit * ways + way` belongs to output `bit`.

## Read interface

Without a controller the macro exposes `A[i]`, `PRECHN`, `EVAL`, `SAMPLE`,
`Q[i]`, VDD and VSS. PRECHN is active low; EVAL and SAMPLE are active high.

1. Keep SAMPLE low. Deassert EVAL and let all candidates fall before
   asserting precharge (`PRECHN=0`). Apply the next address.
2. Let the bitlines restore and the decoder settle. Deassert precharge
   (`PRECHN=1`) to close the address latches before asserting EVAL.
   Respect address setup/hold around that transition.
3. Let the selected bitline discharge and the readout/mux settle.
   Assert SAMPLE to open the output latches.
4. Deassert SAMPLE to hold the result, then deassert EVAL before the next
   precharge. Q is unspecified until the first completed sample.

SAMPLE is a level-sensitive latch enable, not a clock. GT2N's clock delays,
replica sizing and cycle numbers do not apply to these devices and wires.

## Clocked controller

`--clocked` (`clocked_macro_circuit`) adds a static CMOS controller
(`controller_circuit()`) that generates PRECHN, EVAL and SAMPLE internally
from CLK, RESETN and four completion acknowledgments. CLK high requests
precharge, CLK low a read; RESETN is active low. The manifest records
`controller: external_completion_handshake` and `replica_integrated: false`.

| Feedback input | Required meaning |
|---|---|
| PRECHN_FAR | High only when precharge is off at the receiving precharge gates; follows the physical far end of PRECHN. |
| READ_READY | High after the selected read data, including the mux, is valid. Low during precharge; retain it through sampling. |
| SAMPLE_CLOSED | High only when all output latch input transmission gates have closed. It must acknowledge the receiving gates, not merely invert the controller's SAMPLE output. |
| CANDIDATE_BUSY | High while any candidate can still activate a selector; a qualified replica may conservatively approximate this. |

Do not tie these to constants to simulate completion.

```
request = RESETN & ~CLK
sampling = SAMPLE | ~SAMPLE_CLOSED
EVAL = PRECHN_FAR & (request | sampling)
SAMPLE = request & EVAL & READ_READY
PRECHN = request | EVAL | sampling | CANDIDATE_BUSY
```

On CLK falling, PRECHN rises and closes the address latches; EVAL waits for
PRECHN_FAR, and SAMPLE for READ_READY. On CLK rising or RESETN falling,
SAMPLE falls first; EVAL falls after SAMPLE_CLOSED; precharge resumes after
CANDIDATE_BUSY falls. A stalled acknowledgment holds the current phase.

CLK high must allow shutdown and full precharge, and CLK low must cover read
completion and the sampling aperture. Release RESETN with CLK high and
complete a precharge before lowering CLK. Keeperless bitlines have bounded
retention, so do not stop CLK low indefinitely. RESETN cancels a read
through the same shutdown; it does not clear Q or bypass stuck feedback. A
read canceled before READ_READY keeps the previous word on Q; one canceled
after sampling may leave the new word. Q follows the latches during CLK low
unless the register is enabled.

## Self-timed replica

`--self-timed` (`self_timed_macro_circuit`) closes the four acknowledgments
with a physical selector replica. The public pins are address, CLK, RESETN,
Q, VDD and VSS. The manifest records `controller: replica_feedback`,
`replica_integrated: true` and `replica.feedback_timing_qualified: false`.

The replica is a one-column selector strip with the data array's geometry,
fins, flavor, isolation devices and keeper. Its bitline `RBL` spans the data
blocks plus `--replica-extra-blocks` more. Every block keeps a selector and
isolation gate on `RBL`; only the last block's selector is live, on
`RC<last,15>`. The replica candidate also drives `half_columns - 1` dummy
selector gates, eight to a `replica_candidate_load_*` bank cell, matching the
most gates a real candidate carries. `RBL` feeds a matching mux path, a real
latch load and four buffer pairs before READ_READY; there is no behavioral
delay. CANDIDATE_BUSY covers pending control stages and a guarded return
path, so a cancellation cannot miss an in-flight transition.

Each data latch and the replica latch has a local SAMPLE receiver:

```
mid        = ~SAMPLE
enable     = ~mid
complement = ~enable
off        = ~enable
quiet      = mid & off
closed     = quiet & complement
```

An AND tree of every `closed` returns through two buffer pairs as
SAMPLE_CLOSED, recorded in the manifest's `sample_distribution`. This
replaced a global observer that acknowledged closure before the loaded rails
settled. Unused strip devices are removed, not grounded: fully grounded
devices left undriven BSIM-CMG internal nodes and a singular matrix.

`--replica-guard-pairs` (4, or `auto_guard_pairs` with `--auto-size`) and
`--replica-extra-blocks` (1) set the delay guard and padding. Changing
either needs new timing checks.

### Shared SAMPLE receivers

`--replica-share N` (`ReplicaSpec(share=N)`) has one receiver drive N
adjacent output latches, with its output and complement inverters at N/2
times the base fins, rounded up. The replica latch keeps its own receiver.
Shared macros carry `_sN` in their name and `latches_per_sample_receiver` in
the manifest. Sharing passed the TT replica bench with smaller margins than
one receiver per latch, so it stays off by default until slow and fast
corners and extracted RC are checked. At a 2 ps step the registered 4x4
bench stalls ("Timestep too small"); use `--step-ps 1`.

## Registered output

`--registered-output` (`BromSpec(..., registered_output=True)`) needs a
controller. It keeps the SAMPLE latches on internal `SAMPLED<i>` nets and
adds a master/slave register driving each `Q[i]`; the master opens during
CLK low, the slave during CLK high.

An address applied after rising edge t0 is held through the low phase,
sampled when the replica is ready, and published on Q after rising edge t1.
Q holds until the next rising edge. Sampling must finish before the
register's setup/hold aperture; there is no ready or stall output. This
matches LUnit's `clocked=True, registered_output=True` contract, so an
adapter should not add another register. Q is unspecified before the first
capture. RESETN does not reset or gate the register: a read canceled after
sampling can still publish at the next rising edge.

Each latch opens only after both controls of the other latch's transmission
gate confirm closure:

```
REG_M_CLOSED = ~REG_M & REG_MB
REG_S_CLOSED = ~REG_S & REG_SB
REG_M = ~CLK & REG_S_CLOSED
REG_MB = ~REG_M
REG_S = CLK & REG_M_CLOSED
REG_SB = ~REG_S
```

Sensing only the complement let master and slave overlap under routed clock
RC. The register adds 16 transistors per bit and 34 shared. Its interlock,
drivers and latches use twice the base fin count
(`add_register_bank(..., strength=2)`): at the base count, Q floated
mid-rail under extracted RC; strength 3 measured no better.

## Read mode, chip enable and selective precharge

These are described from `brom/controller.py`; no measurements are recorded.

- `--read-mode edge_flow_through` uses a rising-edge pulse FSM
  (`ARMED/SET/REQ/DONE`) that starts a self-ending read on CLK rising. Q
  holds in the sample latches, so there is no register.
- `--chip-enable` adds an active-high `CE`, sampled by a static NOR latch on
  CLK falling (`two_phase`) or rising (`edge_flow_through`). Idle `CE=0`
  cycles gate the register clock in registered `two_phase` mode.
- `--selective-precharge` precharges only the addressed way, after the
  address latches close. It needs `--column-mux` above 1.

## Bitline keeper

`--keeper-fins 1` (`BromSpec(..., keeper_fins=1, keeper_stack=2)`) puts a
PMOS path from VDD to every data and replica bitline, gated by the bitline
inverter output, so it holds a high bitline until a selector pulls it down.
The default enabled keeper is two series one-fin PMOS. Names gain
`_k<fins>s<stack>`. Fins 1–3 and stacks 1–4 are legal layouts, but a
three-fin single-device keeper stops a one-fin selector from completing a TT
read.

`brom.keeper_timing` simulates one bitline (two NMOS drains per block,
precharger, inverter, keeper, 1 fF load, ideal wires, model leakage only)
for 100 ns. Retention is the first BL crossing below 90% of VDD; ≥99.995 ns
means none:

| Corner / selector / blocks | Keeperless 90% retention | Keeper retention | DOUT valid delay, off → on |
|---|---:|---:|---:|
| TT 0.70 V / 25 °C, two fins, 16 blocks | 59.0 ns | ≥99.995 ns | 27.5 → 30.6 ps |
| SS 0.63 V / 125 °C, one fin, 16 blocks | 2.30 ns | ≥99.995 ns | 64.1 → 76.2 ps |
| SS 0.63 V / 125 °C, one fin, 68 blocks | 1.52 ns | ≥99.995 ns | 91.3 → 110.9 ps |
| SS 0.63 V / 125 °C, two fins, 68 blocks | 1.52 ns | ≥99.995 ns | 66.8 → 74.2 ps |

RVT, two series one-fin keeper PMOS. The 68-block one-fin SS keeper draws
about 7.38 µA peak during discharge and about 71 nA per bitline late in
retention.

## Control sizing

`--sized-controls` (`size_control_distribution(circuit, DistributionSpec())`,
name suffix `_dist4`) appends noninverting tapered buffer chains, once all
peripheral logic exists. A driver may see at most four times its input,
counting gate fins only: no wire, diffusion or Miller load. It sizes nets
with one inverter driver and only gate loads (phase controls, complements,
selects, decoder signals, candidates) and buffers heavily loaded external
PRECHN/EVAL/SAMPLE inputs. The manifest's `control_distribution` lists every
stage and added device.

`--wire-rc-controls` (`size_wire_rc_distribution(circuit, WireRCSpec())`,
suffix `_wirerc`) starts from that result and searches buffer placement and
size using routed lengths from the physical plan, resistance from
`verification.stack.STACK_CONDUCTORS`, and assumed 0.2 fF/µm wire and
0.0417 fF/fin gate capacitance. Total net resistance bounds each path. The
cost is a heuristic, not a delay, and the model is not extraction.
`stage_effort_target_met: false` means the effort target of four was missed.

`--auto-size` (name tag `_sz`) sizes devices from FasterCap-calibrated
Elmore estimates in `brom.sizing`: hi-skewed CGEN and sense gates, a tiled
register clock, 8-fin Q drivers and tuned guard pairs. No measurements are
recorded for it here.

## Data-pruned macro

When contents are fixed and no shared abstract is needed, `--pruned`
(`pruned_macro_circuit(spec, words, *, periphery_vt=None, crit_vt=None)`)
trades frozen base layers for area, delay and energy:

- **CGEN.** Active `k = 1..14` candidates pair by block co-occurrence into
  shared-`SELB` 324 nm dual-`NOR2` slots; singletons and `k = 15` take
  216 nm. Unused pair members get no dummy transistors.
- **Array.** Unprogrammed selectors tie locally to VSS. Candidate tracks are
  trimmed to each block's active columns, and bitlines end above each
  column's highest programmed block.
- **Read path.** `PRECHN` folds into the low block predecoder, and only
  non-zero blocks get `SELB` drivers. At 4 ways, precharge, sense and 4:1
  selection merge into a 5T gated-tristate receiver. `--pruned-periphery-vt`
  and `--pruned-crit-vt` set separate flavors for off-critical logic and the
  `EVAL -> Q` path.

The manifest records `"layout": "pruned_dense_cmos"` and `"abstract": null`.
It supports only `--column-mux` 1 or 4 and one bank, sizes its own controls,
and has no keeper at 4 ways. It excludes the other read modes, `--chip-enable`,
`--selective-precharge`, `--m5-mesh`, `--periph-vt`, `--auto-size` and
`--characterize`.

## Integration views

- **LEF** (5.8, `CLASS BLOCK`, `macro_lef`) is read off the built GDS. Its
  origin is the boundary's lower-left corner; `FOREIGN` gives that origin in
  GDS coordinates. Each pin is the metal under its label: an M5 column
  reaching the bottom edge, or an M4 bar reaching a side. VDD and VSS are one
  M5 column each, at the bank's row ends; `--m5-mesh` instead adds
  full-height M5 strap pairs at about `--m5-mesh-pitch-um`, each a pin port.
  M1–M3 are blocked over the whole footprint, M4–M6 only where drawn.
- **Verilog** (`macro_verilog`) is a zero-delay model with the contents
  inline. It follows the transistors: dynamic bitlines, unused codes reading
  zero, transparent Q latches while SAMPLE is high, and the register when
  present. Under `SYNTHESIS` it is a black box. Tests compare it under Icarus
  with the switch-level model on random reads.
- **Liberty** (`brom_macro_liberty`) is written for registered and
  edge-flow-through macros, per `--corners`. Values come from
  `estimate_timing`, an analytical logical-effort model, unless `--timing`
  supplies a measured report or `--characterize` runs the reduced-netlist
  SPICE flow first.

Bus pins are `A[3]` and `Q[3]` in every view, so chip-level LVS needs no pin
map. Every cell is named by its contents: the macro and selector array by a
hash of their programming, each dense peripheral cell (`brom_dense_<hash>`)
by a hash of its devices and layout plan. Merged macros cannot clash.

### Shared abstract

Programming only moves V2 and V3 cuts, so a flow can place and route one
abstract and swap each unit's programmed macro in afterwards. `abstract.lef`
and `abstract.gds` are the macro under its name without the programming
digest (`brom_selftimed_64x32_m1_f2_rvt_dense_posedge_g4_e1`). The
manifest's `abstract` record holds that name, the LEF hash, a hash of all
other geometry (`frozen_geometry_sha256`) and the `programming_layers`. A
swap must refuse an image whose record does not match; the name alone proves
nothing. Timing varies with contents, so a shared timing model must cover
the worst image.

## Physical implementation

### Selector array

Each four-bit selector is **108 × 432 nm**, 0.011664 µm² per logical bit, at
one, two and three fins. It has one live NMOS and one grounded isolation
NMOS on continuous diffusion. Candidates use eight M2 and eight M4 tracks;
bitlines use M3. Programming adds one V2 or V3 per selector. The packaged
`selector_plans.json` holds the track plans.

`chipforge_asap7.verification.brom_minimum` proves with CP-SAT that no
smaller period exists for this topology, and builds a two-block witness per
fin count that must pass DRC, LVS with exact pin inventory, a connectivity
audit, switch-level reads and negative controls. The pin inventory matters:
KLayout can match a floating gate after its programming via is removed. The
proof covers the array core only.

```bash
uv run --with ortools==9.15.6755 --with gdstk python \
  -m chipforge_asap7.verification.brom_minimum \
  --gdscheck-root ../gdscheck --fins 1 2 3 --out build/brom_minimum/qualified
```

Selectors must stay within ASAP7's 30 µm latch-up reach of a tap. Up to 69
blocks use one top tap row; larger arrays get a 432 nm p+ mid-tap row every
64 blocks (`selector.mid_tap_blocks`). The pruned array has no mid-taps. The
largest macro measured here is 1088x148 m4. `--banks 2` splits the blocks
between two arrays sharing the periphery.

### Peripheral bank

The two selector halves flank a central CGEN spine, and the decoder, address
latches, controller, readout and register sit in a bottom bank. The replica
strip occupies the far edge.

The bank is dense shared-diffusion CMOS: paired NMOS/PMOS rows on a 54 nm
gate grid, abutting on a 432 nm pitch with mirrored rows sharing rails.
CP-SAT places transistors with shared diffusion and gate columns, then routes
M1/M2 access and M3 trunks. Spacers, fillers and taps close every gap.

Placement tries three forms. **Function bands** stack readouts, mux, SAMPLE
receivers with latches, and register latches under the bitlines, with the
control logic in the free space. **Bit tiles** give each bit's chain one row
of a tile. **Flat rows** use quadratic placement and Abacus legalization. A
word of 64 or more bits keeps the cheaper of bands and tiles; a smaller bank
keeps the cheaper of bands and flat rows. Failed tiles try a joint CP-SAT
repair of cell positions, M5 columns and M6 buses in the most congested
region, recorded in `joint_optimization`. If nothing routes inside the array
footprint, the bank falls back to wider electrical-order rows.

Most bank ports are anchored under their array drops, and macro pins are M5
columns run to the bottom edge. M4 channels try greedy assignment, then up to
200 seeded sweeps against the interval-clique bound, then CP-SAT. Each
artifact's `routing_certificates` record intervals, tracks, method, solver
status and bound; `optimal` means the bound was met. These prove channel
width, not minimum area. `pytest --runslow tests/test_brom_compact.py` checks
the tracks against CP-SAT on a real build.

### Measured areas

Drawn bounding boxes, two-fin RVT:

| Macro | Size | Area |
|---|---|---:|
| Standalone 96T CGEN | | 3.149 µm² |
| Registered self-timed 4×4 | | 45.489 µm² |
| External-phase 16×3 mux4 | 16.416 × 1.907 µm | 31.305 µm² |
| External-phase 16×4 mux4 | 16.416 × 2.339 µm | 38.397 µm² |
| External-phase 64×16 mux4 | 21.600 × 4.499 µm | 97.178 µm² |
| External-phase 1024×16 mux4 | 38.496 × 36.899 µm | 1,420.464 µm² |

Registered self-timed macros, two-fin RVT, random words, no keeper:

| Macro | Size | Area | Notes |
|---|---|---:|---|
| 256x30 m4, share 1 | 29.81 × 11.41 µm | 340 µm² | function bands; DRC and LVS pass |
| 256x30 m4, share 4 | 29.81 × 10.98 µm | 327 µm² | function bands |
| 16x148 m1 | 33.264 × 19.187 µm | 638.236 µm² | DRC and LVS pass |
| 64x148 m4 | 85.968 × 9.683 µm | 832.428 µm² | DRC and LVS pass |
| 1024x148 m4 | 83.376 × 40.787 µm | 3400.657 µm² | bit tiles, seven repairs; DRC and LVS pass (205,838 devices) |
| 1024x148 m4, share 4 | 83.38 × 42.52 µm | 3545 µm² | bit tiles |
| 1088x148 m4 | 83.376 × 46.835 µm | 3904.915 µm² | 34 rows, five repairs; DRC and LVS pass (217,858 devices) |

A 256x30 1-way macro is 861 µm², because its CGEN lanes set its size. The
dense shape matrix (`tests/test_brom_dense.py`) runs DRC and LVS from 4×1
mux1 up to 64×8 mux8, with 1024×16, 64×30 and 256×30 as slow tests.

## Timing and characterization

The benches need ngspice with OSDI and a BSIM-CMG 107 library with L, NFIN
and NF as instance parameters. Install the `timing` extra and build the
library from the sibling Xyce source:

```python
from pathlib import Path
from chipforge_asap7.devices.spice import (
    compile_bsimcmg107, find_default_bsimcmg107_source,
)
compile_bsimcmg107(
    find_default_bsimcmg107_source(),
    Path("build/brom_timing/model/BSIMCMG107.osdi"),
)
```

| Module | What it simulates |
|---|---|
| `brom.timing` (`asap7-brom-timing`) | Full external-phase macro, ideal wires |
| `brom.controller_timing` | Clocked macro with scheduled acknowledgments |
| `brom.replica_timing` | Closed-loop self-timed macro driven only by A, CLK and RESETN |
| `brom.keeper_timing` | One bitline with its keeper |
| `brom.register_characterization` | Standalone register setup, hold and pulse width |
| `brom.timing_estimate` | Complete self-timed schedules at several clock scales |
| `brom.liberty_characterization` (`asap7-brom-liberty`) | Liberty data, full or reduced netlist |
| `brom.reduced_timing` (`asap7 rom brom-reduced-timing`) | One watched bit with calibrated wire RC, TT/FF/SS |
| `brom.signoff` (`asap7 rom brom-signoff`) | Vt mismatch, leakage droop, PDN IR drop |
| `brom.extraction` (`asap7 rom brom-pex`) | Post-layout extraction |

TT is 0.70 V/25 °C, SS 0.63 V/125 °C and FF 0.77 V/−40 °C. Each run keeps
its deck, waveform and JSON report with model, OSDI and deck hashes. An
incomplete transient fails, and a numerical error is never a timing bound.

`replica_timing` checks restored bitlines, data valid before SAMPLE, retained
Q, latch closure before EVAL ends, candidates off before precharge, canceled
reads and, with a register, master/slave non-overlap. `--wire-rc-controls`
adds a pi section of estimated R and wire C to each sized control, SAMPLE
and clock net; all receivers of a net share one node. `--startup-ramp-ps`
ramps the supply from zero.

`timing_estimate` scales clock and address timing together, so it cannot
isolate a minimum period or limiting constraint. Attach its report with
`--timing-report`; the compiler checks the spec, words and netlist hash, and
a register report must match `register_cell_sha256`.

### Liberty characterization results

Full-netlist `asap7-brom-liberty` results for two registered self-timed
macros, the 4x2 m1 pilot (735 devices) and 64x16 m4 (3,251 devices): RVT,
two fins, ideal wires, TT and SS.

```bash
asap7-brom-liberty --osdi build/brom_timing/model/BSIMCMG107.osdi \
  --model-card-tt /path/to/7nm_TT_160803.pm \
  --model-card-ss /path/to/7nm_SS_160803.pm \
  --out build/brom_liberty/4x2 --corners tt,ss
```

The 64x16 runs add `--depth 64 --bits 16 --ways 4 --reads 8 --klu
--startup-ramp-ps 25 --startup-precharge-ps 1100 --timeout-s 3600`, and now
need `--mode full`, since `auto` picks the reduced netlist above depth 16.
That macro does not converge from static DC seeds, so it ramps the supply,
precharges for 1100 ps, and reads addresses 0–7 plus a canceled read. These
files measure delay at the 10%/90% rails. RESETN has no arcs.

Clock-to-Q, maximum over both polarities, 5 ps slew, rise / fall in ps:

| Macro | Corner | 0 fF | 1 fF | 4 fF |
|---|---|---:|---:|---:|
| 4x2 | TT | 53.0 / 48.7 | 60.3 / 54.5 | 81.3 / 70.9 |
| 4x2 | SS | 75.0 / 68.6 | 87.1 / 77.4 | 121.9 / 102.0 |
| 64x16 | TT | 113.0 / 97.5 | 120.3 / 103.4 | 140.8 / 119.7 |
| 64x16 | SS | 159.8 / 138.6 | 171.7 / 147.4 | 205.9 / 171.9 |

Across 2, 5 and 10 ps slews these stay within about 5% at 4x2 and within
2 ps at 64x16. No capture failed.

| Macro | Corner | A setup | A hold | CLK high min | CLK low min | Leakage | CLK cap | A[i] cap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4x2 | TT | 0 | 80 | 320 | 320 | 9.90 nW | 1.157 fF | 0.438 fF |
| 4x2 | SS | 0 | 80 | 320 | 320 | 320.9 nW | 1.019 fF | 0.386 fF |
| 64x16 | TT | 0 | 80 | 320 | 320 | 67.89 nW | 1.161 fF | 0.4347–0.4349 fF |
| 64x16 | SS | 0 | 80 | 640 | 640 | 1561.19 nW | 0.955 fF | 0.3479–0.3483 fF |

Constraints are in ps, sampled from −80 to +80 ps around the falling edge at
5 ps slew. Setup 0 means every setup-side offset passed; hold is the largest
failing offset. Pin capacitance is charge per full-swing transition, an upper
bound. Leakage is the idle DC point at 4x2 and a 4–5 ns transient average at
64x16, where the DC point does not converge.

At TT, 5 ps and 1 fF, clock-to-Q (rise / fall) is 60.3 / 54.0 ps for 16x2
and 64x2 mux1 and 120.4 / 99.6 ps for 16x16 mux1: flat in depth, doubled by
an 8x wider word. Across eight programmed images it varied by less than
0.2 ps at 4x2. OpenSTA reads these files; Yosys rejects the bracketed pins.

### Extracted RC and coupling

`chipforge_asap7.verification.pex` (`run_open_pex`) chains KLayout LVS, KPEX
distributed resistance and FasterCap; `brom.extraction` builds the B-ROM flow
on it. The stack is research grade, about 0.87x the released delays and
0.41x the released coupling on a reference inverter, so treat values as
±30–50%. On the 4x2 registered self-timed macro, LVS and resistance
extraction complete, and with the 4-fin register the extracted transient
captures every read. Whole-macro FasterCap did not finish within an hour.

Coupling on calibration cells (aF/µm, L = 1.8 µm unless noted):

| Cell | VSS | N1 (M2 candidate) | N2 (M3 bitline) | N3 (M4 candidate) | Signal total |
|---|---:|---:|---:|---:|---:|
| Line alone over an M1 plate | 61.3 | — | — | — | 78.8 |
| Bitline with neighbours | 22.6 | 33.6 | 5.6 | 27.0 | 97.9 |
| Bitline with neighbours, L = 3.6 µm | 26.4 | 28.5 | 4.2 | 19.1 | 79.6 |
| End effect subtracted (3.6 − 1.8 µm) | 30.1 | 23.4 | 2.8 | 11.1 | 61.2 |

A line with neighbours sees about 80–98 aF/µm, so `WireRCSpec`'s 0.2 fF/µm is
2.0–2.6x pessimistic. `brom.reduced_timing` keeps calibrated per-layer values
in `BROM_WIRE_C_FF_PER_UM`.

## Known limits and open issues

- No timing qualification. `timing_qualified`, `extracted` and
  `setup_hold_qualified` stay false; nothing covers extracted RC timing,
  receiver skew, coupling, IR drop or the clock tree.
- The Liberty characterization is the only closed-loop timing recorded for
  the current 4-fin register. The controller, replica, register, sizing and
  schedule benches need fresh runs before their margins can be quoted.
- FF has no full-netlist data: full-macro FF transients have not converged
  from a static DC start.
- Address setup/hold, duty cycle, PVT, loads, slews, shapes and worst-case
  contents are not broadly characterized.
- Liberty: no RESETN recovery or removal, no min tables, and 64x16 covers
  addresses 0–7 under the ramped startup only.
- Keeperless bitlines bound how long CLK can stay low.
- At 1024x148 no band placement routes: M4 escapes crowd the 15 µm gap
  between the selector arrays. The 1024×16 mux4 bank does not fit its
  24.6 µm array width and uses the 38.496 µm fallback.
- No result proves minimum macro area. Parameterized placement templates
  across depth, width, mux and cell geometry remain to be built and swept.
- Reusing the output latch as the register master would save about 56 µm of
  row length at 1024x148.
