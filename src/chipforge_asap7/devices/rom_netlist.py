"""The NOR ROM macro's transistors, and its CDL netlist.

`build_rom` places abutting cells -- array tiles, decoder slots, lane rows,
latch and controller rows -- whose diffusion and gate poly merge across their
edges, so no block is a subcircuit of its own: the netlist is flat.  Each
`Transistor` is one physical device (one finger of a gate), sized by fins,
on the macro's own net names.

Two views come from the one list:

* the CDL (`rom_macro_cdl`): one BSIM-CMG instance per transistor, sized by
  ``nfin``, as the B-ROM writes its own and as released ASAP7 CDL is.  Its
  pins are the macro's interface (`rom_macro_ports`);
* the unit-fin LVS reference (`chipforge_asap7.verification.rom_macro_lvs`):
  one MOS per FIN x GATE channel.

They differ only in the uncontacted diffusion a series stack's inner node,
a driver's floating edge finger or the array's last ISO gate ends in.  The
CDL makes it one net, as a schematic does; the unit-fin view splits it per
fin, as the extractor sees it without ``merge_fin_diffusion``.  Such nets are
the transistor's `split` set.

Nets the macro labels keep their names (``WL<w>``, ``BLL<b>``, ``PA<i>``,
``A<i>``, ``Q<b>``, ``CLK``, ...).  Each block's internal nets are prefixed
so that two blocks' local names cannot meet.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from io import StringIO
from typing import Any, TextIO

from ..layout.grid import FIN_WIDTH, GATE_WIDTH
from .inverter import InverterSpec
from .nand import NandSpec
from .rom_bitcell import ROM_TILE_WORDS, RomArraySpec
from .rom_decoder import COARSE_RETURNS, RomDecoderSpec

__all__ = [
    "Transistor",
    "rom_macro_cdl",
    "rom_macro_devices",
    "rom_macro_halves",
    "rom_macro_pins",
    "rom_macro_ports",
    "write_rom_macro_cdl",
]


@dataclass(frozen=True)
class Transistor:
    """One physical transistor: a gate finger over `fins` fins."""

    name: str
    drain: str
    gate: str
    source: str
    bulk: str
    model: str
    length: int
    fins: int
    #: Terminal nets that are uncontacted diffusion: one net per fin to an
    #: extractor that does not merge fin diffusion.
    split: frozenset[str] = field(default=frozenset())

    def cdl(self) -> str:
        """The CDL instance line, sized by ``nfin``."""
        return (
            f"{self.name} {self.drain} {self.gate} {self.source} {self.bulk} "
            f"{self.model} nfin={self.fins} l={self.length}n nf=1 m=1"
        )

    def unit_fins(self) -> list[str]:
        """One unit MOS line per fin, the `split` nets suffixed by fin."""

        def net(name: str, fin: int) -> str:
            return f"{name}_f{fin}" if name in self.split else name

        return [
            f"{self.name}_f{fin} {net(self.drain, fin)} {self.gate} "
            f"{net(self.source, fin)} {self.bulk} {self.model} "
            f"L={self.length}n W={FIN_WIDTH}n"
            for fin in range(self.fins)
        ]


# ── Blocks ────────────────────────────────────────────────────────────────────
def _array(
    spec: RomArraySpec,
    sites: set[tuple[int, int]],
    bitline: str,
    first_word: int,
    tag: str,
    columns: Iterable[int] | None = None,
) -> list[Transistor]:
    """One half's bit transistors and ISO transistors.

    A word's drain is on its bitline when that bit is programmed, else a
    floating net of its own (its M1 stub contacts every fin).  Each tile's
    ISO joins its word 1 drain to the next tile's word 0 drain; the last one
    ends in uncontacted diffusion.
    """
    bitcell = spec.bitcell
    model = f"nmos_{bitcell.vt}"

    def drain(word: int, bit: int) -> str:
        if (word, bit) in sites:
            return f"{bitline}<{bit}>"
        return f"{tag}F_W{word}_B{bit}"

    out = []
    for bit in range(spec.bits) if columns is None else columns:
        for word in range(spec.words):
            out.append(
                Transistor(
                    f"M{tag}W{word}_B{bit}",
                    drain(word, bit),
                    f"WL<{first_word + word}>",
                    "VSS",
                    "VSS",
                    model,
                    GATE_WIDTH,
                    bitcell.fins,
                )
            )
        for tile in range(spec.tiles):
            left = drain(ROM_TILE_WORDS * tile + 1, bit)
            right_word = ROM_TILE_WORDS * tile + 2
            end = right_word >= spec.words
            right = f"{tag}F_END_B{bit}" if end else drain(right_word, bit)
            out.append(
                Transistor(
                    f"M{tag}ISO_T{tile}_B{bit}",
                    left,
                    "VSS",
                    right,
                    "VSS",
                    model,
                    GATE_WIDTH,
                    bitcell.fins,
                    frozenset({right}) if end else frozenset(),
                )
            )
    return out


def _rows(
    devices: Iterable[tuple[str, str, str, str, str, int]],
    bands: dict,
    prefix: str,
    rename: dict[str, str],
    local: set[str],
    series: set[str],
    *,
    device_vt: Callable[[str, str], str] | None = None,
) -> list[Transistor]:
    """A row cell's ``(name, drain, gate, source, flavor, fins)`` on macro nets.

    `rename` maps the cell's ports to macro nets; nets in `local` are the
    cell's own and take `prefix`; nets in `series` are uncontacted.
    """

    def net(name: str) -> str:
        if name in rename:
            return rename[name]
        if name in local or name in series:
            return f"{prefix}{name}"
        return name

    split = frozenset(net(n) for n in series)
    out = []
    for device, drain, gate, source, flavor, fins in devices:
        band = bands[flavor].spec
        model_name = (
            f"{'n' if flavor == 'n' else 'p'}mos_{device_vt(device, flavor)}"
            if device_vt is not None
            else band.model
        )
        bulk = "VSS" if flavor == "n" else "VDD"
        out.append(
            Transistor(
                f"M{prefix}{device}",
                net(drain),
                net(gate),
                net(source),
                bulk,
                model_name,
                band.gate_length,
                fins,
                split & {net(drain), net(source)},
            )
        )
    return out


def _nand(spec: NandSpec, a: str, b: str, y: str, prefix: str) -> list[Transistor]:
    """A NAND2 of `spec.fingers` stacks: each an n series pair whose inner
    node is uncontacted, and two parallel p pull-ups."""
    n, p = spec.n_band.spec, spec.p_band.spec
    out = []
    for stack in range(spec.fingers):
        node = f"{prefix}N{stack}"
        series = frozenset({node})
        out += [
            Transistor(f"M{prefix}NA{stack}", y, a, node, "VSS", n.model,
                       n.gate_length, n.fins, series),
            Transistor(f"M{prefix}NB{stack}", node, b, "VSS", "VSS", n.model,
                       n.gate_length, n.fins, series),
            Transistor(f"M{prefix}PA{stack}", y, a, "VDD", "VDD", p.model,
                       p.gate_length, p.fins),
            Transistor(f"M{prefix}PB{stack}", y, b, "VDD", "VDD", p.model,
                       p.gate_length, p.fins),
        ]  # fmt: skip
    return out


def _driver(spec: InverterSpec, a: str, y: str, prefix: str) -> list[Transistor]:
    """A slot's driver, one finger per transistor, and its edge finger.

    The driver is one unmirrored inverter: its extra edge gate has no
    neighbour to claim it, so it is one more finger per band, on floating
    poly, against uncontacted diffusion (as
    `chipforge_asap7.verification.lvs.render_inverter_row_lvs_schematic`
    models an odd row).
    """
    out = []
    for index, band in enumerate(spec.bands):
        rail, model = band.rail_net, band.spec
        for finger in range(spec.fingers):
            out.append(
                Transistor(
                    f"M{prefix}D{index}_{finger}",
                    y,
                    a,
                    rail,
                    rail,
                    model.model,
                    model.gate_length,
                    band.fins,
                )
            )
        stub = f"{prefix}EDGE_D{index}"
        out.append(
            Transistor(
                f"M{prefix}EDGE{index}",
                stub,
                f"{prefix}EDGE_G",
                rail,
                rail,
                model.model,
                model.gate_length,
                band.fins,
                frozenset({stub}),
            )
        )
    return out


def _decoder(spec: RomDecoderSpec) -> list[Transistor]:
    """Each wordline's NAND and driver, then each placed predecoder gate's."""
    out: list[Transistor] = []
    slot = spec.word_slot
    for w in range(spec.wl_words):
        a, b = spec.lines(w)
        out += _nand(slot.nand, a, b, f"DW{w}_N", f"DW{w}_")
        out += _driver(slot.inverter, f"DW{w}_N", f"WL<{w}>", f"DW{w}_")
    pre = spec.pre_slot
    for p in spec.predecoder:
        tag = f"DP{p.pair}_{p.row}_{p.column}_"
        gate = p.gate
        if gate.kind == "and":
            a, b = gate.ins
            out += _nand(pre.nand, a, b, f"{tag}N", tag)
            driven = f"{tag}N"
        else:
            driven = gate.ins[0]
        out += _driver(pre.inverter, driven, gate.out, tag)
    return out


def _lane_block(lane: Any, prefix: str) -> list[Transistor]:
    devices = lane.devices()
    nets = {n for d in devices for n in d[1:4]}
    series = {n for n in nets if re.fullmatch(r"X\d+|K[LR]\d+_\d+|PN\d+_R\d+", n)}
    local = {
        n
        for n in nets
        if n == "Q_REPLICA"
        or re.fullmatch(
            r"(LX|LY|LQ|RX|RY|SAL|SAR)\d+|(SAMPLE|PRECHN)[BL]_R\d+"
            r"|PRECH_SELL_R\d+|PRECHNSA_R\d+|PRECHNL\d+_R\d+|YSEL[BL]\d+_R\d+",
            n,
        )
    }
    return _rows(
        devices,
        lane.row_spec(1).bands,
        prefix,
        {},
        local,
        series,
        device_vt=lane.device_vt,
    )


def _lane(spec: RomDecoderSpec) -> list[Transistor]:
    out = _lane_block(spec.sense_lane, "S_")
    if spec.banks == 2:
        out += _lane_block(spec.top_sense_lane, "ST_")
    return out


def _latches(spec: RomDecoderSpec) -> list[Transistor]:
    rs = spec.latch_row
    rename = {}
    for k in range(rs.latches):
        rename[f"D<{k}>"] = f"A<{k}>"
        rename[f"Q<{k}>"] = f"AL<{k}>"
    nets = {n for d in rs.devices for n in d[1:4]}
    local = {n for n in nets if n == "CK" or re.fullmatch(r"[XY]\d+", n)}
    return _rows(rs.devices, rs.bands, "LA_", rename, local, set())


def _shift_rings(spec: RomDecoderSpec) -> list[Transistor]:
    """Transistors of the sequential walking-1 rings (FINE, optional YSEL, COARSE)."""
    out: list[Transistor] = []

    def add_ring(ring: Any, prefix: str, rename: dict[str, str], shared: set[str]) -> None:
        nets = {n for d in ring.devices for n in d[1:4]}
        local = nets - shared - set(rename) - {"VDD", "VSS"}
        out.extend(
            _rows(
                ring.devices,
                ring.bands,
                prefix,
                rename,
                local,
                set(ring.series_nodes),
            )
        )

    fr = spec.fine_row
    add_ring(
        fr,
        "SF_",
        {
            "P1": "FPHI1" if spec.mux > 1 else "PHI1",
            "P2": "FPHI2" if spec.mux > 1 else "PHI2",
            "RSTN": "PTR_RSTN",
        },
        {*(f"FINE<{r}>" for r in range(spec.interleave)), "FINE_M<0>"},
    )
    if spec.ysel_row is not None:
        add_ring(
            spec.ysel_row,
            "SY_",
            {
                "P1": "PHI1",
                "P2": "PHI2",
                "RSTN": "PTR_RSTN",
                "YSEL_Q_M<0>": "YSEL_M<0>",
            },
            {f"YSEL_Q<{w}>" for w in range(spec.mux)},
        )
    add_ring(
        spec.coarse_row,
        "SC_",
        {
            "P1": "CPHI1",
            "P2": "CPHI2",
            "RSTN": "PTR_RSTN",
            **{pin: net for net, pin in COARSE_RETURNS.items()},
        },
        {f"COARSE<{g}>" for g in range(spec.coarse_stages)},
    )
    return out


def _controller(spec: RomDecoderSpec) -> list[Transistor]:
    cs = spec.control_row
    ports = {"CLK", "RESETN", "READY", "PRECHN", "EVAL", "SAMPLE", "VDD", "VSS"}
    if spec.chip_enable:
        ports.add("CE")
    if spec.selective_precharge:
        ports.add("PRECH_SELN")
    if spec.mux > 1:
        ports |= {f"YSEL<{w}>" for w in range(spec.mux)}
    if spec.sequential:
        ports |= {
            "REWIND",
            "PTR_RSTN",
            "PHI1",
            "PHI2",
            "CPHI1",
            "CPHI2",
            *COARSE_RETURNS,
            "FINE<7>",
            "FINE_M<0>",
        }
        if spec.mux > 1:
            ports |= {
                "FPHI1",
                "FPHI2",
                "YSEL_M<0>",
                *(f"YSEL_Q<{w}>" for w in range(spec.mux)),
            }
        rename = {}
    else:
        rename = {
            f"AMUX<{i}>": f"AL<{spec.mux_bit_offset + i}>"
            for i in range(spec.mux_bits)
        }
    if spec.sample_feedback:
        rename["SAMPLE_ACKB"] = spec.sense_lane.feedback_net
    nets = {n for d in cs.devices for n in d[1:4]}
    return _rows(
        cs.devices,
        cs.bands,
        "C_",
        rename,
        nets - ports - set(rename),
        set(cs.series_nodes),
        device_vt=cs.device_vt,
    )


# ── The macro ─────────────────────────────────────────────────────────────────
def rom_macro_halves(spec: RomDecoderSpec, programmed: Iterable[tuple[int, int]]):
    """``(array, sites, bitline, first_word, tag, x)`` for each array cell
    `build_rom` places, its sites in that cell's own physical word numbering;
    with ``control`` the replica bit is programmed in every physical wordline.

    With ``banks == 2`` the bottom halves come first (``AL_``, ``AR_`` on
    ``BLL``/``BLR``), followed by the x-reflected top halves (``ATL_``,
    ``ATR_`` on ``BLLT``/``BLRT``).
    """
    bot_sites: set[tuple[int, int]] = set()
    top_sites: set[tuple[int, int]] = set()
    for w, b in programmed:
        bank, wl, phys_bit = spec.map_bank_site(w, b)
        (top_sites if bank else bot_sites).add((wl, phys_bit))
    if spec.control:
        bot_sites |= {(w, spec.replica_bit) for w in range(spec.wl_words)}
    if not spec.lane:
        return [(spec.cells, bot_sites, "BL", 0, "", 0)]
    n = spec.half.words
    halves = [
        (
            spec.half,
            {(w - side * n, b) for w, b in bot_sites if (w >= n) == side},
            label,
            side * n,
            f"A{label[2]}_",
            (0, spec.right_x)[side],
        )
        for side, label in enumerate(("BLL", "BLR"))
    ]
    if spec.banks == 2:
        halves += [
            (
                spec.top_half,
                {(w - side * n, b) for w, b in top_sites if (w >= n) == side},
                label,
                side * n,
                f"AT{label[2]}_",
                (0, spec.right_x)[side],
            )
            for side, label in enumerate(("BLLT", "BLRT"))
        ]
    return halves


def rom_macro_devices(
    spec: RomDecoderSpec, programmed: Iterable[tuple[int, int]] = ()
) -> tuple[Transistor, ...]:
    """Every transistor of ``build_rom(spec, programmed)``."""
    out: list[Transistor] = []
    for array, sites, bitline, first_word, tag, _ in rom_macro_halves(spec, programmed):
        out += _array(array, sites, bitline, first_word, tag)
    # Only peripheral devices touch A and Q, the ports that require renaming.
    out.extend(_periphery(spec))
    return tuple(out)


def _periphery(spec: RomDecoderSpec) -> tuple[Transistor, ...]:
    out = list(_decoder(spec))
    if spec.sense:
        out += _lane(spec)
    if spec.latch:
        out += _latches(spec)
    if spec.sequential:
        out += _shift_rings(spec)
    if spec.control:
        out += _controller(spec)
    names = spec.port_names
    if names:
        out = [
            replace(
                d,
                drain=names.get(d.drain, d.drain),
                gate=names.get(d.gate, d.gate),
                source=names.get(d.source, d.source),
            )
            for d in out
        ]
    return tuple(out)


def rom_macro_pins(spec: RomDecoderSpec) -> tuple[str, ...]:
    """Every net `build_rom` labels, in a fixed order: the interface and the
    internal nets it names for LVS."""
    words, bits = range(spec.wl_words), range(spec.cells.bits)
    pins = [f"WL<{w}>" for w in words]
    if spec.lane:
        pins += [f"BLL<{b}>" for b in bits] + [f"BLR<{b}>" for b in bits]
        if spec.banks == 2:
            tbits = range(spec.top_cells.bits)
            pins += [f"BLLT<{b}>" for b in tbits] + [f"BLRT<{b}>" for b in tbits]
    else:
        pins += [f"BL<{b}>" for b in bits]
    lines = sorted(
        {line for w in words for line in spec.lines(w)}
        | {p.gate.out for p in spec.predecoder},
        key=_natural,
    )
    if spec.sequential:
        pins += [f"FE<{r}>" for r in range(spec.interleave)]
        pins += [f"FINE<{r}>" for r in range(spec.interleave)]
        pins += [f"COARSE<{g}>" for g in range(spec.coarse_stages)]
    else:
        pins += [ln for ln in lines if ln[:2] in ("PA", "PB")]
        if not spec.latch:
            pins += [f"A<{i}>" for i in range(spec.address_bits)]
    if spec.enable:
        pins.append("EVAL")
    if spec.sense:
        lane = spec.sense_lane
        pins += [p for p in lane.pins if p not in pins and p not in ("VDD", "VSS")]
        if spec.banks == 2:
            top_lane = spec.top_sense_lane
            pins += [
                p for p in top_lane.pins if p not in pins and p not in ("VDD", "VSS")
            ]
    if spec.latch:
        pins += [f"A<{i}>" for i in range(spec.address_bits)]
    if spec.control:
        pins += ["CLK", "RESETN"]
        if spec.chip_enable:
            pins.append("CE")
        if spec.sequential:
            pins.append("REWIND")
    names = spec.port_names
    return (*dict.fromkeys(names.get(p, p) for p in pins), "VDD", "VSS")


def rom_macro_ports(spec: RomDecoderSpec) -> tuple[str, ...]:
    """The macro's interface: what a design that places it connects.

    The address (omitted when ``sequential=True``), then the timing the macro
    does not make itself -- ``CLK``, ``RESETN`` (plus ``CE`` and ``REWIND``)
    with ``control``, otherwise ``PRECHN``, ``EVAL`` and ``SAMPLE`` as far as
    it has them -- then the data: ``Q<b>`` with ``sample``, the leaves'
    ``D<b>`` with only ``sense``, else the bitlines.  The replica bit is not data.
    """
    ports = [] if spec.sequential else [f"A<{i}>" for i in range(spec.address_bits)]
    if spec.control:
        ports += ["CLK", "RESETN"]
        if spec.chip_enable:
            ports.append("CE")
        if spec.sequential:
            ports.append("REWIND")
    else:
        ports += ["PRECHN"] if spec.sense else []
        ports += ["EVAL"] if spec.enable else []
        ports += ["SAMPLE"] if spec.sample else []
    bits = range(spec.array.bits)
    if spec.sample:
        ports += [f"Q<{b}>" for b in bits]
    elif spec.sense:
        ports += [f"D<{b}>" for b in bits]
    elif spec.lane:
        ports += [f"BLL<{b}>" for b in bits] + [f"BLR<{b}>" for b in bits]
    else:
        ports += [f"BL<{b}>" for b in bits]
    names = spec.port_names
    return (*(names.get(p, p) for p in ports), "VDD", "VSS")


def rom_macro_cdl(
    spec: RomDecoderSpec,
    programmed: Iterable[tuple[int, int]] = (),
    *,
    name: str,
) -> str:
    """The macro's flat CDL: one instance per transistor, sized by ``nfin``.

    `name` is the subcircuit's, normally the `build_rom` cell's.
    """
    with StringIO() as buf:
        write_rom_macro_cdl(spec, programmed, name=name, file=buf)
        return buf.getvalue()


def write_rom_macro_cdl(
    spec: RomDecoderSpec, programmed: Iterable[tuple[int, int]], *, name: str, file: TextIO
) -> int:
    """Stream the exact flat CDL one column at a time, even for multi-Mbit banks."""
    halves = rom_macro_halves(spec, programmed)
    periphery = _periphery(spec)
    count = len(periphery)
    fins = sum(d.fins for d in periphery)
    for array, *_ in halves:
        cells = array.bits * (array.words + array.tiles)
        count += cells
        fins += cells * array.bitcell.fins
    file.write(f"* ASAP7 NOR ROM macro {name}: {count} transistors, {fins} fins\n")
    file.write(f".subckt {name} {' '.join(rom_macro_ports(spec))}\n")
    for array, sites, bitline, first, tag, _ in halves:
        for bit in range(array.bits):
            column = _array(array, sites, bitline, first, tag, (bit,))
            file.writelines(d.cdl() + "\n" for d in column)
    file.writelines(d.cdl() + "\n" for d in periphery)
    file.write(f".ends {name}\n")
    return count


def _natural(name: str) -> tuple:
    head, _, tail = name.partition("<")
    return head, int(tail.rstrip(">") or 0)
