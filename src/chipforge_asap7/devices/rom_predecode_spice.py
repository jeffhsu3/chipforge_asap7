"""The NOR-ROM decoder's predecode path to one word, as a SPICE netlist.

`predecode_network` turns a `RomDecoderSpec` into the transistors and wiring
between the address pins and one word's postdecode NAND:

* the predecoder gates whose outputs that word's ``PA`` and ``PB`` lines
  depend on (:func:`~chipforge_asap7.devices.rom_predecoder.network`): every
  AND2 slot as its NAND and inverter, every ``AN<i>`` as its inverter, each
  placed copy separately at its own column, all at the spec's drawn sizes;
* every net on those trees as the routed RC tree the decoder draws: its M4 or M6
  segment over each pair of rows it is in, the M3 column joining them, and
  each pin's M3 stub, vias and M4/M5 access to M6;
* every gate input on those nets that is not on the path -- the other words'
  NAND inputs and the other predecoder gates -- as a BSIM-CMG gate load at
  its own stub;
* each rail's lateral coupling to the rails on its adjacent tracks
  (`RAIL_COUPLING_FF_PER_UM`, from a FasterCap cross-section), with the
  previous address's ``PA``/``PB`` trees simulated as the falling aggressors
  and every other neighbour a quiet AC ground.

Each address pin enters at its M4 label on a rail or on the first M6 access pad,
either as an ideal edge or driven by one of the released ASAP7 buffers
(`ADDRESS_BUFFERS`), its input on the edge.  The postdecode NAND, the
wordline driver and everything after it are
:mod:`~chipforge_asap7.devices.rom_read_spice`'s.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from ..layout.rules import M4_PITCH, M4_WIDTH, V3_M4_ENCLOSURE
from ..verification.stack import STACK_CONDUCTORS
from .rom_decoder import M6_PITCH, M6_WIDTH
from .rom_wire import OHM_PER_UM

__all__ = [
    "ADDRESS_BUFFERS",
    "M4_M6_VERTICAL_COUPLING_FF_PER_UM",
    "RAIL_COUPLING_BY_LAYER",
    "RAIL_COUPLING_FF_PER_UM",
    "RAIL_GROUND_BY_LAYER",
    "RAIL_GROUND_FF_PER_UM",
    "RAIL_PITCH_BY_LAYER",
    "PredecodeNetwork",
    "predecode_network",
]

#: The released RVT buffers (asap7sc7p5t_28 ``BUFx*_ASAP7_75t_R``): fins of
#: the input inverter and of the output inverter, n and p alike.
ADDRESS_BUFFERS: dict[str, tuple[int, int]] = {
    "BUFx2": (2, 6),
    "BUFx3": (3, 9),
    "BUFx4": (2, 12),
    "BUFx4f": (4, 12),
    "BUFx5": (3, 15),
    "BUFx6f": (6, 18),
    "BUFx8": (4, 24),
    "BUFx10": (6, 30),
    "BUFx12": (6, 36),
    "BUFx12f": (12, 36),
    "BUFx16f": (12, 48),
    "BUFx24": (12, 72),
}

_STACK = {s.name: s for s in STACK_CONDUCTORS}
V4_OHM = _STACK["M4"].via_resistance_ohm
V5_OHM = _STACK["M5"].via_resistance_ohm
V2_OHM = _STACK["M2"].via_resistance_ohm
V3_OHM = _STACK["M3"].via_resistance_ohm
#: M4 rails on the 48 nm decoder tracks, per um, from a FasterCap 2-D solve of
#: seven 24 x 48 nm lines in k = 2.7 over a ground plane at the M2 top (dense
#: cell wiring below; nothing above): 0.0655 fF/um to each adjacent rail, and
#: 0.0169 to ground plus 0.0032 to each second neighbour, counted as ground.
#: Without the plane the coupling is 0.0673; over a solid M3, 0.0600.
#: The plane was 78 nm down.  At the 115 nm of the stack's published heights a
#: rail's total is 1% lower.
#: In the same 2-D model, M6 over the M4 ground plane is a 4/3 scale
#: copy of M4 over M2: width/thickness/pitch/plane clearance are
#: 32/64/64/104 vs 24/48/48/78 nm. Capacitance per unit length is scale invariant.
#: Full 3-D FasterCap BEM on ASAP7 ``STACK_CONDUCTORS`` (2.0 um stacked M4 @ 48 nm
#: pitch + M6 @ 64 nm pitch over M2) confirms 0.0693 fF/um M4-M4 lateral,
#: 0.0660 fF/um M6-M6 lateral, and ~0.0110 fF/um vertical M4<->M6 overlap coupling.
RAIL_COUPLING_FF_PER_UM = 0.0655
RAIL_GROUND_FF_PER_UM = 0.0169 + 2 * 0.0032
RAIL_COUPLING_BY_LAYER: dict[str, float] = {
    "M4": RAIL_COUPLING_FF_PER_UM,
    "M6": RAIL_COUPLING_FF_PER_UM,
}
RAIL_GROUND_BY_LAYER: dict[str, float] = {
    "M4": RAIL_GROUND_FF_PER_UM,
    "M6": RAIL_GROUND_FF_PER_UM,
}
RAIL_PITCH_BY_LAYER: dict[str, int] = {
    "M4": M4_PITCH,
    "M6": M6_PITCH,
}
#: Vertical M4<->M6 overlap coupling per um (3-D FasterCap BEM on STACK_CONDUCTORS).
M4_M6_VERTICAL_COUPLING_FF_PER_UM = 0.0110
_M4_M6_OVERLAP_HALF = (M4_WIDTH + M6_WIDTH) // 2
_M4_M6_MIN_WIDTH = min(M4_WIDTH, M6_WIDTH)


@dataclass(frozen=True)
class PredecodeNetwork:
    """The netlist, its address edges, and where the word's NAND inputs land."""

    lines: tuple[str, ...]
    #: ``(node, rises)`` of each switching address pin's ideal edge.
    sources: tuple[tuple[str, bool], ...]
    #: The selected word's postdecode NAND A (``PA``) and B (``PB``) pins.
    pa_pin: str
    pb_pin: str
    word: int
    #: Every net simulated: the address pins and the gates on the path.
    tree: tuple[str, ...]
    gates: int
    loads: int
    couplers: int = 0
    #: ``(node, high)`` of each address pin that does not switch.
    held: tuple[tuple[str, bool], ...] = ()
    previous: int | None = None
    #: Explicit vertical M4<->M6 couplers emitted when ``vertical_coupling=True``.
    vertical_couplers: int = 0


def _name(line: str) -> str:
    """A SPICE-safe net name: ``PA<3>`` -> ``PAv3``, ``D1_2<0>`` -> ``D1_2v0``."""
    return line.replace("<", "v").replace(">", "")


def _fins(cell: Any) -> tuple[int, int]:
    """Total (n, p) fins of one input of a NAND/inverter cell."""
    n, p = cell.rows[0]
    return n * cell.fingers, p * cell.fingers


def predecode_network(
    spec: Any,
    word: int,
    *,
    nmos: str,
    pmos: str,
    wire_ff_per_um: float,
    address_buffer: str | None = None,
    coupling: bool = True,
    aggressors: bool = True,
    previous: int | None = None,
    vertical_coupling: bool = False,
) -> PredecodeNetwork:
    """The address-to-NAND path of `word` in `spec`, see the module docstring.

    The physical wordline address steps from `previous` to `word`; by default `previous` is
    `word`'s complement, so every bit switches: a bit of `word` that is 0
    falls and its ``AN`` inverter is on the path.  Bits the step leaves alone
    are held at their level (`PredecodeNetwork.held`).

    With `coupling`, every rail section couples to the rails on the
    adjacent same-layer tracks (`RAIL_PITCH_BY_LAYER`: 48 nm for M4, 64 nm for M6)
    over their shared length (`RAIL_COUPLING_BY_LAYER`), and its ground share is
    `RAIL_GROUND_BY_LAYER`; a side with no rail beside it puts its share to ground.
    With `vertical_coupling` as well, vertically overlapping M4 and M6 rails in
    the same pair also reallocate `M4_M6_VERTICAL_COUPLING_FF_PER_UM` from ground
    into cross-layer mutual couplers when both rails are active in `tree`.
    The previous address's ``PA`` and ``PB`` trees
    are simulated as well: they fall as `word`'s rise, the opposing switching
    that coupling makes worst.  Without it, rails carry `wire_ff_per_um` to
    ground like the stubs do.  `aggressors` False keeps the coupled
    capacitance but holds every neighbour quiet, as an AC ground, and does not
    simulate the previous address: the same capacitance with no crosstalk.
    """
    if not spec.predecode:
        raise ValueError("the decoder spec has no predecoders")
    full = spec.wl_words - 1
    if previous is None:
        previous = full - word
    if not (0 <= word <= full and 0 <= previous <= full) or previous == word:
        raise ValueError(
            f"an address step needs two different addresses in 0..{full}; "
            f"got {previous} -> {word}"
        )
    pa, pb = spec.lines(word)
    by_line = defaultdict(list)
    for index, placed in enumerate(spec.predecoder):
        by_line[placed.gate.out].append(index)
    tree: set[str] = set()

    def visit(line: str) -> None:
        if line in tree:
            return
        tree.add(line)
        for index in by_line.get(line, ()):
            for source in spec.predecoder[index].gate.ins:
                visit(source)

    visit(pa)
    visit(pb)
    if coupling and aggressors:
        for line in spec.lines(previous):
            visit(line)
    on_path = {i for line in tree for i in by_line.get(line, ())}

    # Every pin on a tree net: (pair, x, pin y, what is there).
    pins: dict[str, list[tuple[int, int, int, tuple]]] = defaultdict(list)
    for w in range(spec.wl_words):
        row = spec.row_of(w)
        for pin, line in zip(("A", "B"), spec.lines(w)):
            if line in tree:
                x = spec.slot_x(w) + spec.stubs(w % 2)[pin]
                pins[line].append((row // 2, x, spec.pin_y(row, pin), ("post", w, pin)))
    for index, placed in enumerate(spec.predecoder):
        row = 2 * placed.pair + placed.row
        for pin, line in spec.pre_pins(placed.gate):
            if line in tree:
                x = spec.pre_x(placed.column) + spec.pre_tracks[placed.row][pin]
                y = spec.pin_y(row, pin, predecode=True)
                pins[line].append((placed.pair, x, y, ("pre", index, pin)))

    lines: list[str] = []
    counter = iter(range(10**9))

    def resistor(a: str, b: str, ohm: float) -> None:
        lines.append(f"RQ{next(counter)} {a} {b} {ohm:g}")

    caps: dict[str, float] = defaultdict(float)

    def wire_cap(node: str, length_nm: float) -> None:
        caps[node] += length_nm / 1000 * wire_ff_per_um

    pin_node: dict[tuple, str] = {}
    sources = []
    rail_nodes: dict[tuple[str, int], list[int]] = {}
    for line in sorted(tree):
        net = _name(line)
        pairs = sorted(p for p, name in spec.segments if name == line)
        join = spec.joins.get(line)

        def rail(pair: int, x: int, net: str = net) -> str:
            return f"{net}_p{pair}_x{x}"

        # M3 nodes at the bottom of each V3. Pins and inter-pair joins
        # that share a landing also share its via stack and access wires.
        landings = {}
        for pair in pairs:
            key = pair, line
            y, x0, x1 = spec.segments[key]
            m6 = spec.segment_layers[key] == "M6"
            taps = {x for p, x, _, _ in pins[line] if p == pair}
            if join is not None:
                taps.add(join)
            input_pin = pair == pairs[0] and line not in by_line
            drops = spec.m6_drops.get(key, ())
            xs = {x0, x1}
            if m6:
                for i, (x, y4, pad0, pad1, x5, _, _) in enumerate(drops):
                    xs.add(x5)
                    tag = f"{net}_p{pair}_d{x}"
                    # The first M4 pad carries the address label on an M6 rail.
                    pad_xs = {x, x5}
                    if input_pin and i == 0:
                        label_x = pad0 + V3_M4_ENCLOSURE
                        pad_xs.add(label_x)
                        sources.append((f"{tag}_m4x{label_x}", line))
                    sorted_pad_xs = sorted(pad_xs)
                    for a, b in pairwise(sorted_pad_xs):
                        na, nb = f"{tag}_m4x{a}", f"{tag}_m4x{b}"
                        resistor(na, nb, (b - a) / 1000 * OHM_PER_UM["M4"])
                        wire_cap(na, (b - a) / 2)
                        wire_cap(nb, (b - a) / 2)
                    # Include M4 pad overhang capacitance even when V3 and V4 share X.
                    extra_pad = (pad1 - pad0) - (sorted_pad_xs[-1] - sorted_pad_xs[0])
                    if extra_pad > 0:
                        wire_cap(f"{tag}_m4x{x5}", extra_pad)
                    m4, top = f"{tag}_m4x{x5}", rail(pair, x5)
                    vertical = abs(y - y4)
                    resistor(
                        m4, top, V4_OHM + vertical / 1000 * OHM_PER_UM["M5"] + V5_OHM
                    )
                    wire_cap(m4, vertical / 2)
                    wire_cap(top, vertical / 2)
                    landings[pair, x] = tag
                    resistor(tag, f"{tag}_m4x{x}", V3_OHM)
            else:
                xs.update(taps)
                if input_pin:
                    label_x = x0 + V3_M4_ENCLOSURE
                    xs.add(label_x)
                    sources.append((rail(pair, label_x), line))
                for x in sorted(taps):
                    tag = f"{net}_p{pair}_d{x}"
                    landings[pair, x] = tag
                    resistor(tag, rail(pair, x), V3_OHM)

            rail_nodes[line, pair] = sorted(xs)
            ohm_per_um = OHM_PER_UM[spec.segment_layers[key]]
            for a, b in pairwise(rail_nodes[line, pair]):
                resistor(rail(pair, a), rail(pair, b), (b - a) / 1000 * ohm_per_um)
                if not coupling:
                    wire_cap(rail(pair, a), (b - a) / 2)
                    wire_cap(rail(pair, b), (b - a) / 2)
            for p, x, pin_y, what in pins[line]:
                if p != pair:
                    continue
                stub = abs(pin_y - spec.pin_v3_y(pair, line, x))
                node = f"{net}_{what[0]}{what[1]}{what[2]}"
                resistor(landings[pair, x], node, stub / 1000 * OHM_PER_UM["M3"] + V2_OHM)
                wire_cap(node, stub)
                pin_node[what] = node
        if join is not None:
            stops = sorted((spec.pin_v3_y(p, line, join), p) for p in pairs)
            for (ya, a), (yb, b) in pairwise(stops):
                na, nb = landings[a, join], landings[b, join]
                resistor(na, nb, (yb - ya) / 1000 * OHM_PER_UM["M3"])
                wire_cap(na, (yb - ya) / 2)
                wire_cap(nb, (yb - ya) / 2)

    couplers = 0
    vertical_couplers = 0
    if coupling:
        tracks: dict[tuple[int, str, int], list[tuple[int, int, str]]] = defaultdict(list)
        by_pair_layer: dict[tuple[int, str], list[tuple[int, int, int, str]]] = (
            defaultdict(list)
        )
        for (pair, line), (y, x0, x1) in spec.segments.items():
            layer = spec.segment_layers[pair, line]
            tracks[pair, layer, y].append((x0, x1, line))
            by_pair_layer[pair, layer].append((y, x0, x1, line))
        coupled: dict[tuple[str, str], float] = defaultdict(float)
        vertical_coupled: dict[tuple[str, str], float] = defaultdict(float)

        def nearest(line: str, pair: int, x: float) -> str:
            xs = rail_nodes[line, pair]
            return f"{_name(line)}_p{pair}_x{min(xs, key=lambda v: abs(v - x))}"

        for (line, pair), xs in rail_nodes.items():
            y = spec.segments[pair, line][0]
            layer = spec.segment_layers[pair, line]
            pitch = RAIL_PITCH_BY_LAYER[layer]
            c_lat = RAIL_COUPLING_BY_LAYER[layer]
            c_gnd = RAIL_GROUND_BY_LAYER[layer]
            other_layer = "M6" if layer == "M4" else "M4"
            for a, b in pairwise(xs):
                ends = (f"{_name(line)}_p{pair}_x{a}", f"{_name(line)}_p{pair}_x{b}")
                um = (b - a) / 1000
                for end in ends:
                    caps[end] += um / 2 * c_gnd
                for dy in (-pitch, pitch):
                    covered = 0.0
                    for x0, x1, other in tracks.get((pair, layer, y + dy), ()):
                        lo, hi = max(a, x0), min(b, x1)
                        if hi <= lo:
                            continue
                        covered += hi - lo
                        ff = (hi - lo) / 1000 * c_lat
                        if aggressors and other in tree:
                            # Counted from both rails: take each half here.
                            near = nearest(other, pair, (lo + hi) / 2)
                            for end in ends:
                                coupled[tuple(sorted((end, near)))] += ff / 4
                        else:
                            # A quiet rail: an AC ground.
                            for end in ends:
                                caps[end] += ff / 2
                    # No rail beside this stretch: its share goes to ground.
                    for end in ends:
                        caps[end] += (b - a - covered) / 1000 / 2 * c_lat
                if vertical_coupling and aggressors:
                    # Reallocate vertical M4<->M6 overlap from ground into explicit
                    # mutual coupling when both rails switch in `tree`, conserving
                    # total rail capacitance.
                    for oy, x0, x1, other in by_pair_layer.get((pair, other_layer), ()):
                        if other not in tree:
                            continue
                        overlap_y = _M4_M6_OVERLAP_HALF - abs(oy - y)
                        if overlap_y <= 0:
                            continue
                        lo, hi = max(a, x0), min(b, x1)
                        if hi <= lo:
                            continue
                        weight = min(1.0, overlap_y / _M4_M6_MIN_WIDTH)
                        v_ff = (
                            (hi - lo)
                            / 1000
                            * M4_M6_VERTICAL_COUPLING_FF_PER_UM
                            * weight
                        )
                        near = nearest(other, pair, (lo + hi) / 2)
                        key_pair = tuple(sorted((ends[0], near)))
                        key_pair_b = tuple(sorted((ends[1], near)))
                        # Counted from both M4 and M6: each side moves v_ff/2 from
                        # its ground share into v_ff/4 on each of its two endpoints.
                        take = min(caps[ends[0]], v_ff / 2)
                        caps[ends[0]] -= take
                        vertical_coupled[key_pair] += take / 2
                        take_b = min(caps[ends[1]], v_ff / 2)
                        caps[ends[1]] -= take_b
                        vertical_coupled[key_pair_b] += take_b / 2
        for (n1, n2), ff in sorted(coupled.items()):
            lines.append(f"CC{couplers} {n1} {n2} {ff:g}f")
            couplers += 1
        for (n1, n2), ff in sorted(vertical_coupled.items()):
            if ff <= 0:
                continue
            lines.append(f"CCV{vertical_couplers} {n1} {n2} {ff:g}f")
            vertical_couplers += 1
            couplers += 1

    loads = 0
    post_n, post_p = _fins(spec.nand)
    pre_nand_n, pre_nand_p = _fins(spec.pre_slot.nand)
    inv_n, inv_p = _fins(spec.pre_slot.inverter)

    def load(node: str, n: int, p: int) -> None:
        nonlocal loads
        lines.append(f"NL{loads}n 0 {node} 0 0 {nmos} L=20n NFIN={n}")
        lines.append(f"NL{loads}p VDD {node} VDD VDD {pmos} L=20n NFIN={p}")
        loads += 1

    for what, node in pin_node.items():
        kind, index, pin = what
        if kind == "post" and index != word:
            load(node, post_n, post_p)
        elif kind == "pre" and pin != "Y" and index not in on_path:
            gate = spec.predecoder[index].gate
            load(
                node,
                *((pre_nand_n, pre_nand_p) if gate.kind == "and" else (inv_n, inv_p)),
            )

    for index in sorted(on_path):
        gate = spec.predecoder[index].gate
        out = pin_node["pre", index, "Y"]
        if gate.kind == "inv":
            a = pin_node["pre", index, "I"]
            lines += [
                f"NX{index}n {out} {a} 0 0 {nmos} L=20n NFIN={inv_n}",
                f"NX{index}p {out} {a} VDD VDD {pmos} L=20n NFIN={inv_p}",
            ]
            continue
        a, b = pin_node["pre", index, "A"], pin_node["pre", index, "B"]
        mid, nand = f"X{index}mid", f"X{index}nand"
        lines += [
            f"NX{index}a {nand} {a} {mid} 0 {nmos} L=20n NFIN={pre_nand_n}",
            f"NX{index}b {mid} {b} 0 0 {nmos} L=20n NFIN={pre_nand_n}",
            f"NX{index}c {nand} {a} VDD VDD {pmos} L=20n NFIN={pre_nand_p}",
            f"NX{index}d {nand} {b} VDD VDD {pmos} L=20n NFIN={pre_nand_p}",
            f"NX{index}e {out} {nand} 0 0 {nmos} L=20n NFIN={inv_n}",
            f"NX{index}f {out} {nand} VDD VDD {pmos} L=20n NFIN={inv_p}",
        ]
    lines += [f"CQ_{node} {node} 0 {ff:g}f" for node, ff in sorted(caps.items()) if ff]
    if address_buffer is not None:
        if address_buffer not in ADDRESS_BUFFERS:
            raise ValueError(
                f"address_buffer must be one of {sorted(ADDRESS_BUFFERS)}; "
                f"got {address_buffer!r}"
            )
        first, second = ADDRESS_BUFFERS[address_buffer]
        buffered = []
        for node, line in sources:
            net = _name(line)
            pin, mid = f"{net}_in", f"{net}_bufmid"
            lines += [
                f"NB{net}a {mid} {pin} 0 0 {nmos} L=20n NFIN={first}",
                f"NB{net}b {mid} {pin} VDD VDD {pmos} L=20n NFIN={first}",
                f"NB{net}c {node} {mid} 0 0 {nmos} L=20n NFIN={second}",
                f"NB{net}d {node} {mid} VDD VDD {pmos} L=20n NFIN={second}",
            ]
            buffered.append((pin, line))
        sources = buffered

    def bit(line: str, address: int) -> bool:
        return line == "EVAL" or bool(
            address >> (int(line.split("<")[1][:-1]) - spec.wl_bit_offset) & 1
        )

    edges = tuple(
        (node, bit(line, word))
        for node, line in sorted(sources)
        if bit(line, word) != bit(line, previous)
    )
    held = tuple(
        (node, bit(line, word))
        for node, line in sorted(sources)
        if bit(line, word) == bit(line, previous)
    )
    return PredecodeNetwork(
        lines=tuple(lines),
        sources=edges,
        pa_pin=pin_node["post", word, "A"],
        pb_pin=pin_node["post", word, "B"],
        word=word,
        tree=tuple(sorted(tree)),
        gates=len(on_path),
        loads=loads,
        couplers=couplers,
        held=held,
        previous=previous,
        vertical_couplers=vertical_couplers,
    )
