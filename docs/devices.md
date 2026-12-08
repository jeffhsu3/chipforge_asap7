# Cell generators: `chipforge_asap7.devices`

`chipforge_asap7.devices` holds parametric ASAP7 FinFET cell generators for
logic and memory-compiler periphery. Each generator is a frozen `*Spec`
dataclass, whose parameters are whole fin and finger counts and
architectural options, and a `build_*` function that draws it with gdspy.

Every generator has a command (`asap7-finfet`, `asap7-inverter`, ..., or
`asap7 cell <name>` and `asap7 lane <name>`) whose options
[tyro](https://github.com/brentyi/tyro) derives from the spec's types,
defaults and docstrings:
- Tuples are space-separated (`--rows 18 18 13 13`).
- Nested spec fields are prefixed with their field name (`--mux.selects 8`, `--stack.rows 4 6`).
- Boolean flags that default to `True` are inverted with `--no-<field>` (`--no-abut`).
- `--out` (or `--output`) is the output GDS path, `<cell_name>.gds` by default.
- `--help` lists every flag and its default.

## Generators

| Spec | Command | What it draws |
| :--- | :--- | :--- |
| [`FinFETSpec`](finfet.md) | `asap7-finfet` | One four-terminal multi-finger FinFET with body tap |
| [`InverterSpec`](row_decoder.md#stacked-band-inverter) | `asap7-inverter` | Stacked-band inverter, abutting or isolated (`dec_inv_62f_halved_AND`) |
| [`RowSupportSpec`](row_decoder.md#row-support--tap-filler-decap) | `asap7-row-support` | Tap, filler, and decap cells sharing the logic's `RowStack` |
| [`NandSpec`](row_decoder.md#parametric-nand2) | `asap7-nand` | Parametric NAND2, the released post-decode gate |
| [`DriverSliceSpec`](row_decoder.md#decoder-sizing-and-the-four-wordline-driver-slice) | `asap7-wl-slice` | Four-wordline decoder slice, sized by `size_decoder` |
| [`BitlineMuxSpec`](column_io.md#parametric-bitline-leaf-precharge-and-column-mux) | `asap7-bitline-mux` | Precharge and column-mux leaf, stacked into an N:1 mux |
| [`WriteDriverSpec`](column_io.md#write-driver-and-output-latch) | `asap7-write-driver` | Write driver on the IO row with cross-coupled latch |
| [`OutputLatchSpec`](column_io.md#write-driver-and-output-latch) | `asap7-output-latch` | SR latch and tri-state data output driver |
| [`SenseAmpRowSpec`](column_io.md#sense-amplifier-on-the-io-row) | `asap7-sense-amp-row` | Current-latched differential sense amplifier on IO row |
| [`DelayChain`](delay_cells.md) | `python -m chipforge_asap7.devices.delay_cell` | Stacked-inverter delay chains for the sequential ROM controller, placed with OR-tools and routed with CPCell |
| [`IoColumnSpec`](column_io.md#the-column-io-block) | `asap7-io-column` | Complete column IO block (mux group, SA, latch, write driver) |
| [`RomBitcellSpec`](rom.md) | `asap7-rom-bitcell` | Via-programmed NOR-ROM bitcell and array |
| [`RomDecoderSpec`](rom.md#wordline-decoder) | `asap7-rom` | NOR ROM array with its wordline decoder and predecoders |

## Docs

| Doc | What it covers |
| :--- | :--- |
| [finfet.md](finfet.md) | `FinFETSpec`: naming, grid, VT flavours, DRC limits, showcase |
| [row_decoder.md](row_decoder.md) | `RowStack`, stacked-band inverter, tap/filler/decap, NAND2, decoder sizing and the driver slice |
| [column_io.md](column_io.md) | `rowcell` substrate, bitline leaf and mux, write driver, output latch, sense amplifier, column IO block |
| [delay_cells.md](delay_cells.md) | Stacked-inverter delay chains for the sequential NOR ROM controller |
| [rom.md](rom.md) | NOR-ROM bitcell, wordline decoder, electrical read, minimum-area proof, array LVS |
| [rom_timing.md](rom_timing.md) | NOR ROM read timing: SPICE characterization, Liberty, the calibrated estimate, read modes |
| [rom_package.md](rom_package.md) | NOR ROM macro package (`asap7-rom --package`): views, shapes, checks |
| [brom.md](brom.md) | Four-word B-ROM compiler (`chipforge_asap7.brom`), its views and timing |
| [sram_6t.md](sram_6t.md) | Split 6T 1RW SRAM, including the 6T bitcell minimum-area proof |
| [sram_1r1w.md](sram_1r1w.md) | 8T 1R1W SRAM: column, periphery, macro tile, chipforge backend |
| [verification.md](verification.md) | SPICE benches, open LVS and PEX, hierarchical LVS, layout reduction |

## Verification

Every cell generator is checked with open flows:
- **DRC**: gdscheck (`chipforge_asap7.verification.drc`), the project's DRC authority.
- **LVS**: KLayout extraction of unit-fin transistors, matched against CDL references.
- **SPICE**: ngspice with BSIM-CMG 107 through OSDI. The decoder sizing model and the sense amplifier's resolution were measured with Xyce.
