"""The ROM's transposed wordline decoder: plan, DRC and decode logic.

The DRC half skips when gdscheck is missing and the logic check without
gdstk; set ``ASAP7_REQUIRE_TOOLS=1`` to make a missing gdscheck a failure.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import pairwise

import gdspy
import pytest

from chipforge_asap7.devices import (
    RomArraySpec,
    RomBitcellSpec,
    RomDecoderSpec,
    build_rom,
    build_rom_decoder,
    size_rom_decoder,
)
from chipforge_asap7.devices.rom_decoder import (
    MIN_GAP,
    RAIL_MARGIN,
    WELL_TAP_REACH,
    main,
)
from chipforge_asap7.devices.rom_predecoder import network
from chipforge_asap7.layout import GATE_PITCH


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


def _spec(words=16, bits=4, fins=2, **kwargs):
    array = RomArraySpec(words, bits, RomBitcellSpec(fins=fins), strap_every=4)
    return RomDecoderSpec(array, **kwargs)


@pytest.mark.parametrize(
    ("words", "predecode", "pa_bits", "rails"),
    [(8, False, 3, 3), (16, True, 3, 4), (64, True, 3, 10), (256, True, 4, 20)],
)
def test_split_picks_minimum_routed_area(words, predecode, pa_bits, rails):
    spec = _spec(words, predecode=predecode, lane=words >= 16)
    assert (spec.pa_bits, spec.pair_rails) == (pa_bits, rails)
    assert all(len(spec.rails(p)) == rails for p in range(spec.pairs))
    if predecode:
        lo, hi = spec.rows_span
        best_area = (hi - lo) * (spec.y0 + spec.height)
        for delta in (-1, 1):
            a = spec.pa_bits + delta
            if spec.row_bits <= a < spec.address_bits:
                alt = replace(spec, split=a)
                alo, ahi = alt.rows_span
                assert best_area <= (ahi - alo) * (alt.y0 + alt.height)


def test_1024_word_default_split_beats_six_bit_pa():
    arr = RomArraySpec(1024, 148)
    spec = RomDecoderSpec(arr, flow_through=True, edge_pins=True)
    alt = RomDecoderSpec(arr, split=6, flow_through=True, edge_pins=True)
    assert spec.pa_bits == 5
    lo, hi = spec.rows_span
    alo, ahi = alt.rows_span
    assert (hi - lo) * (spec.y0 + spec.height) < (ahi - alo) * (alt.y0 + alt.height)
    assert spec.pair_height <= 1200  # down from 2403 nm M4-only
    assert any(layer == "M6" for layer in spec.segment_layers.values())


def test_every_word_has_one_pa_and_one_pb_line():
    spec = _spec(64)
    seen = {spec.lines(w) for w in range(64)}
    assert len(seen) == 64
    for w in range(64):
        pa, pb = spec.lines(w)
        assert pa in spec.rails(spec.row_of(w) // 2) and pb in spec.rails(0)


def test_slots_sit_on_the_gate_grid_under_their_wordlines():
    spec = _spec(64)
    for w in range(64):
        x = spec.slot_x(w)
        assert x % GATE_PITCH == 0
        assert x + spec.wordline_local(w % 2) == spec.wordline_x(w)
        assert spec.wordline_local(w % 2) + 17 <= spec.slot_width  # pad's end
    for w in range(0, 64, 2):  # a pair's two rows stand slot over slot
        assert spec.slot_x(w) == spec.slot_x(w + 1)


def test_stubs_keep_off_every_wordline_track():
    spec = _spec(64)
    for parity in (0, 1):
        tracks = spec.wordline_tracks(parity)
        for x in spec.stubs(parity).values():
            assert min(abs(x - t) for t in tracks) >= 36
    even, odd = spec.stubs(0), spec.stubs(1)
    assert odd["B"] == even["B"] and abs(odd["A"] - even["A"]) >= 36


def test_rails_sit_on_the_m4_or_m6_lattice_inside_their_pair():
    spec = _spec(256)
    for pair in range(spec.pairs):
        lo = spec.y0 + pair * spec.pair_height
        hi = lo + spec.pair_height
        ys = []
        for line in spec.rails(pair):
            y = spec.rail_y(pair, line)
            ys.append(y)
            layer = spec.segment_layers[pair, line]
            if layer == "M4":
                assert (y - 12) % 48 == 0
                assert lo + RAIL_MARGIN <= y <= hi - RAIL_MARGIN
            else:
                assert layer == "M6" and (y - 16) % 64 == 0
                assert lo + 16 <= y <= hi - 16
        # Left-half and right-half PB rails share horizontal tracks.
        assert len(set(ys)) < len(ys)


@pytest.mark.parametrize(("words", "interleave"), [(16, 8), (256, 8), (32, 16)])
def test_straps_stand_on_every_rows_end(words, interleave):
    """Rows are padded to one span; each supply has a strap inside each end."""
    spec = _spec(words, interleave=interleave)
    lo, hi = spec.rows_span
    left, right = spec.slots_span
    assert (left - lo, hi - right) == (6 * GATE_PITCH, 4 * GATE_PITCH)
    assert (right - lo) % GATE_PITCH == 0
    rails = spec.supply_rails
    assert [net for _, net in rails] == ["VSS", "VDD", "VSS"] * spec.pairs
    for x_left, x_right in spec.strap_xs.values():
        assert lo < x_left < lo + 2 * GATE_PITCH  # on the outer filler
        assert hi - 2 * GATE_PITCH < x_right < hi


def _evaluate(gates, address):
    """Every line's value for `address`, from the gate network alone."""
    value = {f"A<{i}>": (address >> i) & 1 for i in range(16)}

    def get(line):
        if line not in value:
            gate = gates[line]
            ins = [get(i) for i in gate.ins]
            value[line] = int(not ins[0]) if gate.kind == "inv" else ins[0] & ins[1]
        return value[line]

    return get


@pytest.mark.parametrize(
    ("words", "interleave"), [(16, 8), (64, 8), (256, 8), (128, 16)]
)
def test_predecoders_make_one_hot_pa_and_pb(words, interleave):
    spec = _spec(words, interleave=interleave)
    gates = network(spec.address_bits, spec.pa_bits, spec.row_bits)
    for address in range(words):
        get = _evaluate(gates, address)
        pa, pb = spec.lines(address)
        high = {line for line in gates if line[:2] in ("PA", "PB") and get(line)}
        assert high == {pa, pb}


@pytest.mark.parametrize(
    ("words", "interleave"), [(16, 8), (64, 8), (256, 8), (128, 16)]
)
def test_predecoders_sit_with_their_rails(words, interleave):
    """PA gates in the pair that uses them; both rows of every column filled."""
    spec = _spec(words, interleave=interleave)
    places = spec.predecoder
    for p in places:
        if p.gate.out.startswith("PA<"):
            assert p.pair == spec.row_of(int(p.gate.out[3:-1])) // 2
    cells = Counter((p.pair, p.column) for p in places)
    assert set(cells.values()) == {2}
    assert {p.gate.out for p in places} == set(
        network(spec.address_bits, spec.pa_bits, spec.row_bits)
    )


@pytest.mark.parametrize(("words", "interleave"), [(16, 8), (256, 8), (128, 16)])
def test_the_lane_splits_the_words_between_two_halves(words, interleave):
    """The right half is the left one a whole number of tiles further on, and
    the lane between them holds the predecoders and the join columns."""
    spec = _spec(words, interleave=interleave)
    n = words // 2
    assert spec.half.words == n and spec.right_x % spec.half.bitcell.width == 0
    for w in range(n):
        assert spec.wordline_x(w) == spec.half.wordline_x(w)
        assert spec.wordline_x(w + n) == spec.right_x + spec.half.wordline_x(w)
        assert spec.slot_x(w + n) == spec.slot_x(w) + spec.right_x
    (_, left_hi), (right_lo, _) = spec.side_span(0), spec.side_span(1)
    assert left_hi < spec.pre_x(0) and spec.pre_x(spec.pre_columns) < right_lo
    assert spec.half.width < spec.pre_x(0)
    # Left-only PB lines join left of the predecoders, right-only PB lines join
    # right of them, and internal nets split across both sides of the lane.
    left_pb = {spec.lines(w)[1] for w in range(n)} - {
        spec.lines(w)[1] for w in range(n, words)
    }
    right_pb = {spec.lines(w)[1] for w in range(n, words)} - {
        spec.lines(w)[1] for w in range(n)
    }
    for line, x in spec.joins.items():
        if line in left_pb:
            assert left_hi < x < spec.pre_x(0), line
        elif line in right_pb:
            assert spec.pre_x(spec.pre_columns) < x < right_lo, line
        else:
            assert (left_hi < x < spec.pre_x(0)) or (
                spec.pre_x(spec.pre_columns) < x < right_lo
            ), line
    # Every row's cells tile its span without overlaps.
    for row in range(interleave):
        cells = [
            (x, x + spec.slot_width)
            for x in (spec.slot_x(w) for w in range(row, words, interleave))
        ]
        cells += spec.fills(row)
        cells.append((spec.pre_x(0), spec.pre_x(spec.pre_columns)))
        cells.sort()
        assert cells[0][0] == spec.slots_span[0] and cells[-1][1] == spec.slots_span[1]
        assert all(a[1] == b[0] for a, b in pairwise(cells)), row


def test_m4_and_m6_segments_keep_their_tracks_apart():
    """Same track: 48 nm between ends.  Next track: tips never corner to corner."""
    spec = _spec(256)
    for pair in range(spec.pairs):
        for layer, pitch in (("M4", 48), ("M6", 64)):
            segs = [
                v
                for (p, line), v in spec.segments.items()
                if p == pair and spec.segment_layers[p, line] == layer
            ]
            if layer == "M4":
                # Include M4 drop pads for M6 segments so pad/segment clearance is checked.
                for (p, _), drops in spec.m6_drops.items():
                    if p == pair:
                        segs.extend((y4, pad_x0, pad_x1) for _, y4, pad_x0, pad_x1, *_ in drops)
            for i, (y, x0, x1) in enumerate(segs):
                assert x0 % 48 == 0 and x1 % 48 == 0
                for y2, a, b in segs[i + 1 :]:
                    if y2 == y:
                        assert x1 + 48 <= a or b + 48 <= x0
                    elif abs(y2 - y) == pitch:
                        assert x0 != b and x1 != a


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"words": 12}, ValueError),
        ({"words": 4}, ValueError),
        ({"words": 8}, ValueError),  # predecoders need a PB bit
        ({"words": 8, "predecode": False}, ValueError),  # each half a slot a row
        ({"interleave": 4}, ValueError),
        ({"interleave": 6}, ValueError),
        ({"interleave": 8.0}, TypeError),
        ({"gap": 27}, ValueError),
        ({"gap": MIN_GAP + 1}, ValueError),
        ({"split": 2}, ValueError),
        ({"split": 4}, ValueError),
    ],
)
def test_spec_rejects(kwargs, error):
    words = kwargs.pop("words", 16)
    with pytest.raises(error):
        _spec(words, **kwargs)


def test_cli_writes_a_rom(tmp_path):
    out = tmp_path / "rom.gds"
    main(["--array.words", "16", "--array.bits", "2", "--out", str(out)])
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    ("words", "bits", "fins", "gap", "lane"),
    [
        (16, 6, 1, 54, True),
        (16, 6, 3, 81, True),
        (64, 8, 2, 54, True),
        (16, 6, 2, 54, False),
    ],
)
def test_rom_drc(asap7_drc, words, bits, fins, gap, lane):
    spec = _spec(words, bits, fins, gap=gap, lane=lane)
    sites = [
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    ]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def test_decoder_drc_with_taller_pairs(asap7_drc):
    """256 words: 16 rails per pair, more than two rows hold."""
    spec = _spec(256, 2)
    assert spec.pair_height > 2 * spec.row_height + 54
    library = _library()
    top = build_rom_decoder(spec, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def test_only_a_row_too_long_for_its_end_taps_gets_a_tap_in_the_lane():
    assert RomDecoderSpec(array=RomArraySpec(512, 16)).lane_tap_x is None
    spec = RomDecoderSpec(array=RomArraySpec(1024, 16))
    taps = spec.well_taps
    assert len(taps) == 3 and taps[1] == spec.lane_tap_x
    assert max(b - a for a, b in pairwise(taps)) <= 2 * WELL_TAP_REACH
    # Every row has filler where the tap stands, and its slots stay clear of it.
    tap = spec.lane_tap_x
    for row in range(spec.interleave):
        spans = spec.fills(row)
        assert not any(x0 < tap + 108 and tap < x1 for x0, x1 in spans), row
        assert any(x1 == tap and x1 - x0 >= 108 for x0, x1 in spans), row
        assert any(x0 == tap + 108 and x1 - x0 >= 108 for x0, x1 in spans), row


@pytest.mark.parametrize(
    "spec",
    [
        {"array": RomArraySpec(1024, 8), "lane": False, "driver_fingers": 4},
        {"array": RomArraySpec(2048, 16), "driver_fingers": 4},
    ],
    ids=["no_lane_or_slot_room", "too_long_without_slot_room"],
)
def test_a_row_no_tap_can_reach_is_refused(spec):
    with pytest.raises(ValueError, match=r"N-well taps.*ACTIVE\.LUP\.1"):
        RomDecoderSpec(**spec)


def test_periodic_slot_taps_cover_2048_words_without_widening():
    spec = RomDecoderSpec(array=RomArraySpec(2048, 16))
    assert spec.slot_tap_words
    for row in range(spec.interleave):
        taps = spec.row_well_taps(row)
        assert max(b - a for a, b in pairwise(taps)) <= 2 * WELL_TAP_REACH
    # Also works without a lane when slots have filler room.
    no_lane = RomDecoderSpec(array=RomArraySpec(1024, 8), lane=False)
    assert no_lane.slot_tap_words
    for row in range(no_lane.interleave):
        taps = no_lane.row_well_taps(row)
        assert max(b - a for a, b in pairwise(taps)) <= 2 * WELL_TAP_REACH


def test_2048_words_are_drc_clean(asap7_drc):
    spec = RomDecoderSpec(array=RomArraySpec(2048, 16))
    library = _library()
    top = build_rom(spec, [(0, 0), (2047, 15)], lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def test_compact_gap_channel_packs_onto_48nm_tracks():
    spec = RomDecoderSpec(RomArraySpec(1024, 148), flow_through=True, edge_pins=True)
    tracks = spec.latch_tracks
    assert all((y - 12) % 48 == 0 for y in tracks.values())
    assert tracks["SAMPLE"] < tracks["READY"] < min(
        tracks[line] for line in spec.channel_lines
    )
    # 13 channel nets packed onto 48 nm tracks (with sharing) stay well below
    # the old 2 * 48 nm stride (~1836 nm).
    assert spec.effective_gap <= 1250
    for b in spec.channel_lines:
        for o in spec.channel_lines:
            if o != b and abs(spec.channel_source_x(b) - spec.joins[o]) < GATE_PITCH:
                assert tracks[o] - tracks[b] >= 2 * 48


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {
            "sense": True,
            "enable": True,
            "latch": True,
            "sample": True,
            "register": True,
            "control": True,
        },
    ],
    ids=["array_and_decoder", "self_timed"],
)
def test_1024_words_are_drc_clean(asap7_drc, flags):
    spec = RomDecoderSpec(array=RomArraySpec(1024, 16), **flags)
    library = _library()
    top = build_rom(spec, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def test_1024_words_without_the_lane_tap_break_the_latchup_rule(asap7_drc):
    """The negative control: this is what the tap is for."""
    spec = RomDecoderSpec(array=RomArraySpec(1024, 16))
    spec.__dict__["lane_tap_x"] = None
    library = _library()
    top = build_rom(spec, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == {"ACTIVE.LUP.1"}


def _extract(tmp_path, spec, sites):
    """``(devices, net)``: the ROM's extracted devices and each pin's one net."""
    gdstk = pytest.importorskip("gdstk")
    from chipforge_asap7.verification import connectivity as cv

    library = _library()
    top = build_rom(spec, sites, lib=library)
    gds = tmp_path / "rom.gds"
    library.write_gds(str(gds))
    flat = next(
        c for c in gdstk.read_gds(str(gds), unit=1e-6).cells if c.name == top.name
    )
    flat = flat.copy("flat").flatten()
    # Merge abutting shapes, which the extractor would otherwise keep apart.
    cell = gdstk.Cell("merged")
    for layer, datatype in {(p.layer, p.datatype) for p in flat.polygons}:
        same = [p for p in flat.polygons if (p.layer, p.datatype) == (layer, datatype)]
        cell.add(*gdstk.boolean(same, [], "or", layer=layer, datatype=datatype))
    cell.add(*flat.labels)
    gates = gdstk.boolean(
        cv.layer_polygons(cell, cv.GATE),
        cv.layer_polygons(cell, cv.GCUT),
        "not",
        precision=1e-6,
    )
    channels = gdstk.boolean(
        cv.layer_polygons(cell, cv.ACTIVE), gates, "and", precision=1e-6
    )
    # The device extractor stops at M5. Trace each actual M6 segment
    # through its V5s to the M5 nets, independently of the routing plan.
    vias = cv.layer_polygons(cell, cv.LAYERS["V5"]["layer"])
    bridges = []
    for i, segment in enumerate(cv.layer_polygons(cell, cv.LAYERS["M6"]["layer"])):
        name = f"__bridge_{i}"
        bridges.append(name)
        for via in vias:
            if cv.overlap(via, segment):
                (x0, y0), (x1, y1) = via.bounding_box()
                cell.add(
                    gdstk.Label(
                        name,
                        ((x0 + x1) / 2, (y0 + y1) / 2),
                        layer=cv.M5,
                        texttype=cv.PIN_TEXTTYPE,
                    )
                )
    devices, labels = cv.extract_connectivity(cell, expected_channels=len(channels))
    if bridges:
        last_pin = max(max(ids) for ids in labels.values())
        last_device = max(max(d["gate"], *d["terminals"]) for d in devices)
        nets = cv.DisjointSetUnion(1 + max(last_pin, last_device))
        for name in bridges:
            first, *others = labels.pop(name)
            for other in others:
                nets.union(first, other)

        for device in devices:
            device["gate"] = nets.find(device["gate"])
            device["terminals"] = tuple(map(nets.find, device["terminals"]))
        labels = {name: set(map(nets.find, ids)) for name, ids in labels.items()}

    # Every pin is one net -- the supply grid joins every row's rails, and
    # the array's VSS columns, to the straps -- and no two pins short.
    net = {}
    for name, ids in labels.items():
        assert len(ids) == 1, name
        net[name] = next(iter(ids))
    assert len(set(net.values())) == len(net)
    assert {"VDD", "VSS"} <= net.keys()
    return devices, net


def _switch_level(devices, net, inputs):
    """Each net's settled value with `inputs` driven: 1, 0 or None (floating).

    A net takes VDD's or VSS's value when a chain of on transistors reaches
    it, and gates read the values of the last pass until nothing changes.
    """
    value = dict(inputs)
    for _ in range(64):
        parent = {}

        def find(n, parent=parent):
            parent.setdefault(n, n)
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for d in devices:
            g = value.get(d["gate"])
            if g is not None and g == (0 if d["pmos"] else 1):
                a, b = d["terminals"]
                parent[find(a)] = find(b)
        high, low = find(net["VDD"]), find(net["VSS"])
        assert high != low, "VDD shorted to VSS"
        new = dict(inputs)
        for n in list(parent):
            root = find(n)
            if root in (high, low) and n not in inputs:
                new[n] = int(root == high)
        if new == value:
            return value
        value = new
    raise AssertionError("the netlist did not settle")


@pytest.mark.parametrize("words", [16, 64])
def test_each_wordline_is_the_and_of_its_lines(tmp_path, words):
    """Extracted nets: WL<w> is driven by one inverter whose input's pull-ups
    are gated by exactly PA and PB of `w`, with every pin -- VDD and VSS
    included -- a single net."""
    spec = _spec(words, 2, 1)
    devices, net = _extract(tmp_path, spec, [(w, w % 2) for w in range(words)])
    for w in range(words):
        drivers = [d for d in devices if net[f"WL<{w}>"] in d["terminals"]]
        assert {d["pmos"] for d in drivers} == {True, False}
        for d in drivers:
            assert net["VDD" if d["pmos"] else "VSS"] in d["terminals"]
        inputs = {d["gate"] for d in drivers}
        assert len(inputs) == 1
        (y,) = inputs
        pull_ups = {d["gate"] for d in devices if d["pmos"] and y in d["terminals"]}
        assert pull_ups == {net[line] for line in spec.lines(w)}


@pytest.mark.parametrize(
    ("words", "interleave", "lane"), [(16, 8, True), (32, 16, True), (16, 8, False)]
)
def test_each_address_raises_its_own_wordline(tmp_path, words, interleave, lane):
    """Switch-level simulation of the extracted ROM, from the address pins:
    for every address exactly its wordline is high and every other low, and
    only its programmed bit's bitline, in its own half, is pulled to VSS."""
    spec = _spec(words, 2, 1, interleave=interleave, lane=lane)
    devices, net = _extract(tmp_path, spec, [(w, w % 2) for w in range(words)])
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    halves = ("BLL", "BLR") if lane else ("BL",)
    for address in range(words):
        pins = {net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)}
        value = _switch_level(devices, net, {**supplies, **pins})
        levels = [value.get(net[f"WL<{w}>"]) for w in range(words)]
        assert levels == [int(w == address) for w in range(words)], address
        side = address >= words // 2 if lane else 0
        bitlines = {
            (h, b): value.get(net[f"{name}<{b}>"])
            for h, name in enumerate(halves)
            for b in range(2)
        }
        assert bitlines == {
            (h, b): 0 if (h, b) == (side, address % 2) else None
            for h in range(len(halves))
            for b in range(2)
        }, address


def _keepers(devices, net):
    """The weak devices of `devices`: each pFET on a bitline gated by a read
    leaf's output, which is a bitline keeper."""
    outputs = {v for k, v in net.items() if k == "READY" or k.startswith("D<")}
    lines = {v for k, v in net.items() if k.startswith(("BLL<", "BLR<"))}
    return frozenset(
        i
        for i, d in enumerate(devices)
        if d["pmos"] and d["gate"] in outputs and lines & set(d["terminals"])
    )


def _settle(devices, net, inputs, held, weak=frozenset()):
    """`_switch_level` with charge: a net no source reaches keeps its `held` value.

    The sources are VDD, VSS and the driven inputs.  The on transistors join
    nets into groups (a source does not join the groups it drives); a group
    takes the value of the sources it reaches.  One that reaches neither
    keeps the charge its nets held, shared: one value if they held the same
    one, unknown otherwise.  If none of them held a value, it keeps what it
    had a moment ago instead.  A latch that closes on a value it never held
    before this step otherwise loses it: under a synchronous update the
    value and an unknown chase each other round its two inverters forever.  One that reaches both is a fight, unknown too:
    a latch's two gates overlap for the inverter delay of its clock, as they
    do in silicon.  A fight still standing once the nets settle is a short.

    The devices at the indices in `weak` (`_keepers`) lose to any other: a
    group they join to a source, or to another group, takes that value only
    if nothing else reaches it, and a fight between weak paths is unknown,
    not a short.
    """
    source = {net["VDD"]: 1, net["VSS"]: 0, **inputs}
    nets = {t for d in devices for t in (*d["terminals"], d["gate"])} | set(held)
    value = {**held, **source}
    for _ in range(256):  # a self-timed read is a long chain of gates
        parent: dict = {}

        def find(n, parent=parent):
            parent.setdefault(n, n)
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        on, weak_on = [], []
        for i, d in enumerate(devices):
            if (g := value.get(d["gate"])) is not None and g == (0 if d["pmos"] else 1):
                (weak_on if i in weak else on).append(d["terminals"])
        for a, b in on:
            if a not in source and b not in source:
                parent[find(a)] = find(b)
        reach: dict = {}
        for a, b in on:
            for n, other in ((a, b), (b, a)):
                if other in source and n not in source:
                    reach.setdefault(find(n), set()).add(source[other])
        # The weak paths: groups they join, and the sources they reach.
        joined: dict = {}

        def top(r, joined=joined):
            joined.setdefault(r, r)
            while joined[r] != r:
                r = joined[r]
            return r

        for a, b in weak_on:
            if a not in source and b not in source:
                joined[top(find(a))] = top(find(b))
        weakly: dict = {}
        for a, b in weak_on:
            for n, other in ((a, b), (b, a)):
                if other in source and n not in source:
                    weakly.setdefault(top(find(n)), set()).add(source[other])
        for root, levels in list(reach.items()):
            weakly.setdefault(top(root), set()).update(levels)
        charge: dict = {}
        recent: dict = {}
        for n in nets - source.keys():
            charge.setdefault(find(n), set()).add(held.get(n))
            recent.setdefault(find(n), set()).add(value.get(n))
        new = dict(source)
        fights = set()
        for n in nets - source.keys():
            root = find(n)
            levels = reach.get(root)
            if levels is None:
                levels = weakly.get(top(root))
            if levels is None:
                levels = (charge[root] - {None}) or (recent[root] - {None})
            elif len(levels) > 1:
                fights.add(root)
            new[n] = next(iter(levels)) if len(levels) == 1 else None
        if new == value:
            assert not fights, "VDD shorted to VSS"
            return value
        value = new
    raise AssertionError("the netlist did not settle")


def test_a_read_puts_each_programmed_bit_on_its_leaf(tmp_path):
    """Switch-level reads of the extracted ROM with its EVAL gate and sense lane.

    Precharge with PRECHN and EVAL low: every bitline rises and no wordline
    does.  Then PRECHN high and EVAL high: the addressed word's programmed
    bits discharge their bitline, in that word's half only, the other
    bitlines hold their charge, and each ``D<b>`` reads the bit.  With EVAL
    held low nothing discharges and every ``D<b>`` stays 0.
    """
    words, bits = 16, 4
    spec = _spec(words, bits, 2, enable=True, sense=True)
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    for address in range(words):
        pins = {net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)}
        pre = _settle(
            devices, net, {**supplies, **pins, net["PRECHN"]: 0, net["EVAL"]: 0}, {}
        )
        assert all(pre[net[f"WL<{w}>"]] == 0 for w in range(words)), address
        assert all(
            pre[net[f"{h}<{b}>"]] == 1 for h in ("BLL", "BLR") for b in range(bits)
        )
        assert all(pre[net[f"D<{b}>"]] == 0 for b in range(bits))
        for enable in (0, 1):
            read = _settle(
                devices,
                net,
                {**supplies, **pins, net["PRECHN"]: 1, net["EVAL"]: enable},
                pre,
            )
            levels = [read[net[f"WL<{w}>"]] for w in range(words)]
            assert levels == [enable * int(w == address) for w in range(words)]
            data = [read[net[f"D<{b}>"]] for b in range(bits)]
            assert data == [enable * int((address, b) in sites) for b in range(bits)]
            side = "BLR" if address >= words // 2 else "BLL"
            for h in ("BLL", "BLR"):
                for b in range(bits):
                    low = enable and h == side and (address, b) in sites
                    assert read[net[f"{h}<{b}>"]] == int(not low), (address, h, b)


def test_the_address_latches_hold_through_the_read(tmp_path):
    """Switch-level reads through the address latches.

    The address is loaded while PRECHN is low, the latches close when it
    rises, and only then do the pins move to another address and EVAL rise:
    the word read is the loaded one, from every address to its complement.
    """
    words, bits = 16, 4
    spec = _spec(words, bits, 2, enable=True, sense=True, latch=True)
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    assert not any(k.startswith("AL<") for k in net)  # the decoder's lines are internal
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    mask = words - 1

    def pins(address):
        return {net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)}

    for address in range(words):
        other = address ^ mask
        steps = [
            {**pins(address), net["PRECHN"]: 0, net["EVAL"]: 0},
            {**pins(address), net["PRECHN"]: 1, net["EVAL"]: 0},
            {**pins(other), net["PRECHN"]: 1, net["EVAL"]: 0},
            {**pins(other), net["PRECHN"]: 1, net["EVAL"]: 1},
        ]
        value: dict = {}
        for inputs in steps:
            value = _settle(devices, net, {**supplies, **inputs}, value)
        levels = [value[net[f"WL<{w}>"]] for w in range(words)]
        assert levels == [int(w == address) for w in range(words)], address
        data = [value[net[f"D<{b}>"]] for b in range(bits)]
        assert data == [int((address, b) in sites) for b in range(bits)], address


def test_the_sample_latches_hold_the_word_through_the_next_precharge(tmp_path):
    """Switch-level reads through the sample latches.

    Each read precharges, evaluates, opens SAMPLE and closes it, and then
    precharges again: D<b> falls back to 0 but Q<b> keeps the word.  The next
    address's evaluation, with SAMPLE low, leaves Q alone too; only opening
    SAMPLE brings its word in.
    """
    words, bits = (
        16,
        6,
    )  # four bits' array is one 513 nm row high, with no rail to spare
    spec = _spec(words, bits, 2, enable=True, sense=True, sample=True)
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(address):
        return [int((address, b) in sites) for b in range(bits)]

    def pins(address, prechn, sample):
        return {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["PRECHN"]: prechn,
            net["EVAL"]: prechn,
            net["SAMPLE"]: sample,
        }

    value: dict = {}
    for address in [*range(words), 0]:
        held = [value.get(net[f"Q<{b}>"]) for b in range(bits)]
        for prechn, sample in ((0, 0), (1, 0)):
            value = _settle(devices, net, pins(address, prechn, sample), value)
            if address or held[0] is not None:
                assert [value[net[f"Q<{b}>"]] for b in range(bits)] == held
        assert [value[net[f"D<{b}>"]] for b in range(bits)] == word(address)
        for prechn, sample in ((1, 1), (1, 0), (0, 0)):
            value = _settle(devices, net, pins(address, prechn, sample), value)
            assert [value[net[f"Q<{b}>"]] for b in range(bits)] == word(address)
        assert all(value[net[f"D<{b}>"]] == 0 for b in range(bits)), address
    # Left open through the precharge, the latches follow D down to 0.
    value = _settle(devices, net, pins(1, 0, 1), value)
    assert all(value[net[f"Q<{b}>"]] == 0 for b in range(bits))


def test_a_self_timed_read_samples_each_word(tmp_path):
    """Switch-level reads of the extracted ROM driven by CLK, RESETN and the
    address alone.

    CLK high precharges and loads the address; CLK low reads: the controller
    lifts PRECHN, fires EVAL, waits for the replica's READY and opens
    SAMPLE, and Q<b> is the word.  Back to CLK high, Q keeps it through the
    precharge while the next address loads.  With RESETN low nothing reads.
    """
    words, bits = 16, 6
    spec = _spec(
        words, bits, 2, enable=True, sense=True, latch=True, sample=True, control=True
    )
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    assert {"CLK", "RESETN", "READY", "EVAL", "SAMPLE"} <= net.keys()
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(address):
        return [int((address, b) in sites) for b in range(bits)]

    def pins(address, clk, resetn=1):
        return {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
        }

    def q(value):
        return [value[net[f"Q<{b}>"]] for b in range(bits)]

    value = _settle(devices, net, pins(0, 1), {})
    assert [value[net[n]] for n in ("PRECHN", "EVAL", "SAMPLE", "READY")] == [0] * 4
    for address in [*range(words), 3]:
        value = _settle(devices, net, pins(address, 0), value)
        assert [value[net[n]] for n in ("PRECHN", "EVAL", "SAMPLE", "READY")] == [1] * 4
        assert q(value) == word(address), address
        value = _settle(devices, net, pins(address ^ 5, 1), value)
        assert [value[net[n]] for n in ("PRECHN", "EVAL", "SAMPLE", "READY")] == [0] * 4
        assert q(value) == word(address), address
    # In reset CLK low reads nothing: no wordline, and Q keeps the last word.
    value = _settle(devices, net, pins(9, 1), value)
    value = _settle(devices, net, pins(9, 0, resetn=0), value)
    assert value[net["EVAL"]] == 0 and value[net["SAMPLE"]] == 0
    assert all(value[net[f"WL<{w}>"]] == 0 for w in range(words))
    assert q(value) == word(3)


def test_a_registered_read_changes_q_only_as_clk_rises(tmp_path):
    """The self-timed read with the output register, at switch level.

    While CLK is low the read runs and is sampled as before, but Q still
    shows the word read in the cycle before.  Q takes the new word only when
    CLK rises and SAMPLE falls, and holds it through the next read.  In reset
    nothing reads and Q keeps the last word.
    """
    words, bits = 16, 6
    spec = _spec(
        words,
        bits,
        2,
        enable=True,
        sense=True,
        latch=True,
        sample=True,
        register=True,
        control=True,
    )
    assert "_qr_c4" in spec.cell_name
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(address):
        return [int((address, b) in sites) for b in range(bits)]

    def pins(address, clk, resetn=1):
        return {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
        }

    def q(value):
        return [value[net[f"Q<{b}>"]] for b in range(bits)]

    value = _settle(devices, net, pins(0, 1), {})
    previous = None
    addresses = [*range(words), 3]
    for address in addresses:
        value = _settle(devices, net, pins(address, 0), value)
        assert [value[net[n]] for n in ("PRECHN", "EVAL", "SAMPLE", "READY")] == [1] * 4
        if previous is not None:
            assert q(value) == word(previous), address  # the read is not out yet
        value = _settle(devices, net, pins(address ^ 5, 1), value)
        assert value[net["SAMPLE"]] == 0
        assert q(value) == word(address), address
        previous = address
    # Two words that differ, so that a leak would show.
    assert word(addresses[-2]) != word(addresses[-1])
    value = _settle(devices, net, pins(9, 0, resetn=0), value)
    assert value[net["SAMPLE"]] == 0 and q(value) == word(3)
    value = _settle(devices, net, pins(9, 1, resetn=0), value)
    assert q(value) == word(3)


def test_a_flow_through_read_takes_one_word_per_rising_edge(tmp_path):
    """The flow-through controller at switch level, on the extracted ROM.

    CLK rising starts a read that ends itself: once the inputs settle the
    controller is idle again, the bitlines precharge, and Q holds the word
    the edge's address selected.  Neither a new address nor CLK falling
    changes Q; only the next rising edge does.  In reset an edge reads nothing.
    """
    words, bits = 16, 6
    spec = _spec(
        words,
        bits,
        2,
        enable=True,
        sense=True,
        latch=True,
        sample=True,
        control=True,
        flow_through=True,
    )
    assert "_ft15" in spec.macro_name
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(address):
        return [int((address, b) in sites) for b in range(bits)]

    def pins(address, clk, resetn=1):
        return {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
        }

    def q(value):
        return [value[net[f"Q<{b}>"]] for b in range(bits)]

    def idle(value):
        return [value[net[n]] for n in ("PRECHN", "EVAL", "SAMPLE")] == [0] * 3

    # Out of reset with CLK low, as the read's latch starts unknown.
    value = _settle(devices, net, pins(0, 0, resetn=0), {})
    value = _settle(devices, net, pins(0, 0), value)
    assert idle(value)
    addresses = [*range(words), 3]
    for address in addresses:
        value = _settle(devices, net, pins(address, 0), value)
        value = _settle(devices, net, pins(address, 1), value)
        assert idle(value) and q(value) == word(address), address
        # Still high, a new address reads nothing; nor does CLK falling.
        value = _settle(devices, net, pins(address ^ 5, 1), value)
        assert q(value) == word(address), address
        value = _settle(devices, net, pins(address ^ 5, 0), value)
        assert idle(value) and q(value) == word(address), address
    assert word(addresses[-2]) != word(addresses[-1])
    value = _settle(devices, net, pins(9, 0, resetn=0), value)
    value = _settle(devices, net, pins(9, 1, resetn=0), value)
    assert idle(value) and q(value) == word(3)


def test_a_flow_through_read_takes_no_register_or_keeper():
    for extra in ({"register": True}, {"keeper": True}):
        with pytest.raises(ValueError, match="no register and no keeper"):
            _spec(16, 6, 2, flow_through=True, **extra)


def test_a_read_option_turns_on_the_parts_it_stands_on():
    path = ("sense", "enable", "latch", "sample", "control")
    full = _spec(16, 6, 2, **dict.fromkeys(path, True), flow_through=True)
    assert _spec(16, 6, 2, flow_through=True) == full
    assert _spec(16, 6, 2, edge_pins=True).control
    register = _spec(16, 6, 2, register=True)
    assert register.sample and register.sense and not register.control
    assert _spec(16, 6, 2, latch=True).sense
    # Parts that are on by default stay the caller's to turn off.
    with pytest.raises(ValueError, match="latch needs predecode"):
        _spec(16, 4, 2, latch=True, predecode=False)


def test_control_takes_a_replica_bit():
    spec = _spec(16, 6, 2, control=True)
    assert spec.cells.bits == 7 and spec.replica_bit == 6
    assert spec.sense_lane.replica_row == spec.sense_lane.rows - 1
    assert spec.sense_lane.d_net(6) == "READY"
    tracks = spec.latch_tracks
    assert (
        tracks["SAMPLE"]
        < tracks["READY"]
        < min(tracks[line] for line in spec.channel_lines)
    )
    assert "EVAL" in spec.joins


def test_sample_stands_in_the_sense_lane():
    spec = _spec(16, 6, 2, sample=True)
    assert spec.sense_lane.sample
    assert spec.cell_name.endswith("_s_q")


def test_latch_grows_the_gap():
    plain = _spec(16, 4, 2, enable=True, sense=True)
    latched = _spec(16, 4, 2, enable=True, sense=True, latch=True)
    assert latched.gap == plain.gap
    assert latched.effective_gap > plain.effective_gap
    assert latched.address_line == "AL"
    assert latched.right_x >= latched.latch_ends[1] + GATE_PITCH
    assert set(latched.latch_tracks) == {
        f"AL<{i}>" for i in range(latched.address_bits)
    }
    assert {f"AL<{i}>" for i in range(latched.address_bits)} <= latched.joins.keys()


def test_enable_gates_the_top_pb_literals():
    gates = network(6, 4, 3, enable="EVAL")
    assert gates["EAN<5>"].ins == ("AN<5>", "EVAL")
    assert gates["EA<5>"].ins == ("A<5>", "EVAL")
    pb = [g for name, g in gates.items() if name.startswith("PB<")]
    assert len(pb) == 4 and all({"EA<5>", "EAN<5>"} & set(g.ins) for g in pb)
    # A one-bit PB group takes EVAL in its own AND2.
    one = network(5, 4, 3, enable="EVAL")
    assert one["PB<0>"].ins == ("AN<4>", "EVAL")
    with pytest.raises(ValueError, match="enable needs predecode"):
        _spec(16, predecode=False, lane=False, enable=True)


def test_independent_sizes_keep_common_rails_and_have_distinct_cell_names():
    base = _spec()
    sized = replace(
        base,
        nand_fins=(4, 2),
        driver_fins=(8, 8),
        predecoder_nand_fins=(6, 3),
        predecoder_driver_fins=(12, 12),
    )
    assert (
        len(
            {
                base.cell_name,
                sized.cell_name,
                replace(sized, driver_fins=(10, 10)).cell_name,
                replace(sized, driver_fingers=4).cell_name,
            }
        )
        == 4
    )
    cells = (sized.nand, sized.inverter, sized.pre_slot.nand, sized.pre_slot.inverter)
    assert len({cell.rows for cell in cells}) == 4
    assert all(cell.stack.rails == sized.stack.rails for cell in cells)
    assert all(cell.rail_sources for cell in cells)
    library = _library()
    build_rom_decoder(base, lib=library)
    build_rom_decoder(sized, lib=library)
    assert base.cell_name in library.cells and sized.cell_name in library.cells


@pytest.mark.parametrize(
    ("words", "bits", "interleave", "load"),
    [
        (16, 8, 8, None),
        (64, 8, 8, None),
        (64, 64, 8, None),
        (256, 8, 8, None),
        (256, 64, 8, None),
        (16, 2, 8, 16),
        (64, 8, 16, None),
    ],
)
def test_sized_rom_drc(asap7_drc, words, bits, interleave, load):
    sizing = size_rom_decoder(
        RomDecoderSpec(RomArraySpec(words, bits), interleave=interleave),
        wl_load_fF=load,
    )
    library = _library()
    top = build_rom(sizing.spec, [(0, 0), (words - 1, bits - 1)], lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


@pytest.mark.parametrize("load", [2.0, 16.0])
def test_sized_rom_extracts_the_requested_fins_and_decodes(tmp_path, load):
    sizing = size_rom_decoder(_spec(16, 2, 1), wl_load_fF=load)
    spec = sizing.spec
    devices, net = _extract(tmp_path, spec, [(w, w % 2) for w in range(16)])
    for word in range(16):
        drivers = [d for d in devices if net[f"WL<{word}>"] in d["terminals"]]
        for pmos, fins in (
            (False, spec.inverter.pull_down_fins),
            (True, spec.inverter.pull_up_fins),
        ):
            assert sum(d["nfin"] for d in drivers if d["pmos"] == pmos) == fins
        (nand_out,) = {d["gate"] for d in drivers}
        for line in spec.lines(word):
            pullups = [
                d
                for d in devices
                if d["pmos"] and d["gate"] == net[line] and nand_out in d["terminals"]
            ]
            assert (
                sum(d["nfin"] for d in pullups)
                == spec.nand.rows[0][1] * spec.nand.fingers
            )
    supplies = {net["VDD"]: 1, net["VSS"]: 0}
    for address in range(16):
        pins = {net[f"A<{i}>"]: (address >> i) & 1 for i in range(4)}
        value = _switch_level(devices, net, {**supplies, **pins})
        assert [value.get(net[f"WL<{w}>"]) for w in range(16)] == [
            int(w == address) for w in range(16)
        ]


def test_cli_can_size_from_a_supplied_wordline_load(tmp_path, capsys):
    out = tmp_path / "sized.gds"
    main(
        [
            "--array.words",
            "16",
            "--array.bits",
            "2",
            "--wl-load-ff",
            "8",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 0
    assert "WL 8.000 fF (supplied total)" in capsys.readouterr().out


def test_mux_spec_validation_and_site_mapping():
    with pytest.raises(ValueError, match="mux must be one of"):
        RomDecoderSpec(array=RomArraySpec(64, 16), mux=3)
    with pytest.raises(TypeError, match="mux must be an integer"):
        RomDecoderSpec(array=RomArraySpec(64, 16), mux=True)
    keeper_spec = RomDecoderSpec(
        array=RomArraySpec(64, 16),
        mux=2,
        sample=True,
        keeper=True,
        flow_through=False,
    )
    assert keeper_spec.mux == 2
    assert keeper_spec.keeper is True
    assert keeper_spec.sample is True
    with pytest.raises(ValueError, match="no register and no keeper"):
        RomDecoderSpec(
            array=RomArraySpec(64, 16), mux=2, flow_through=True, keeper=True
        )
    with pytest.raises(ValueError, match="wordline count"):
        RomDecoderSpec(array=RomArraySpec(16, 16), mux=4)

    spec = RomDecoderSpec(array=RomArraySpec(64, 16), flow_through=True, mux=4)
    assert spec.wl_words == 16
    assert spec.wl_address_bits == 4
    assert spec.address_bits == 6
    assert spec.mux_bits == 2
    assert spec.phys_data_bits == 64
    assert spec.replica_bit == 64
    assert spec.sense_lane.replica_row == spec.sense_lane.rows - 1
    assert spec.map_site(0, 0) == (0, 0)
    assert spec.map_site(16, 0) == (0, 1)
    assert spec.map_site(47, 5) == (15, 22)
    assert spec.map_site(63, 15) == (15, 63)


@pytest.mark.parametrize("mux", [2, 4])
def test_mux_extracted_rom_reads_every_word_correctly(mux, tmp_path):
    """Switch-level simulation of the KLayout-extracted GDS reads all 64 words
    across every mux way."""
    words, bits = 64, 16
    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits),
        flow_through=True,
        mux=mux,
    )
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    devices, net = _extract(tmp_path, spec, sites)
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(address):
        return [int((address, b) in sites) for b in range(bits)]

    def pins(address, clk, resetn=1):
        return {
            **supplies,
            **{net[f"A<{i}>"]: (address >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
        }

    def q(value):
        return [value[net[f"Q<{b}>"]] for b in range(bits)]

    value = _settle(devices, net, pins(0, 0, resetn=0), {})
    value = _settle(devices, net, pins(0, 0, resetn=1), value)
    for address in range(words):
        value = _settle(devices, net, pins(address, 1), value)
        assert q(value) == word(address), (mux, address)
        value = _settle(devices, net, pins(address ^ 7, 0), value)
        assert q(value) == word(address), (mux, address)


def test_default_wl_driver_upgrades_inside_slot_at_zero_area_cost():
    # Small low-load macro keeps 2 fingers.
    small = RomDecoderSpec(RomArraySpec(64, 16, RomBitcellSpec(1)), flow_through=True)
    assert small.driver_fingers == 2

    # Tall / dual-bank / mux>=4 macro upgrades to 4 fingers inside existing slot.
    explicit_2f = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        driver_fingers=2,
    )
    auto_4f = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(1), strap_every=64),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    assert explicit_2f.driver_fingers == 2
    assert auto_4f.driver_fingers == 4
    assert auto_4f.rows_span == explicit_2f.rows_span
    assert auto_4f.pair_height == explicit_2f.pair_height

    # Ultra-deep wl_words=2048 keeps 2 fingers for periodic in-slot well taps
    # and upgrades driver_fins vertically inside the existing pair height.
    deep = RomDecoderSpec(
        RomArraySpec(16384, 148, RomBitcellSpec(1), strap_every=64),
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
    )
    assert deep.driver_fingers == 2
    assert deep.driver_fins == (6, 6)
    assert deep.slot_tap_words


def test_done_delay_none_auto_tunes_while_explicit_int_is_honored():
    from chipforge_asap7.devices.rom_control import auto_done_delay

    default_spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(1)), mux=2, flow_through=True
    )
    auto_spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(1)),
        mux=2,
        flow_through=True,
        done_delay=None,
    )
    explicit_spec = RomDecoderSpec(
        RomArraySpec(64, 16, RomBitcellSpec(1)),
        mux=2,
        flow_through=True,
        done_delay=9,
    )
    assert default_spec.done_delay == 15
    assert auto_spec.done_delay == auto_done_delay(auto_spec)
    assert auto_spec.done_delay < 15
    assert explicit_spec.done_delay == 9


def test_dual_bank_parallel_m5_bridges_are_drc_clean(asap7_drc):
    for words, mux in ((64, 2), (128, 8)):
        spec = RomDecoderSpec(
            RomArraySpec(words, 16, RomBitcellSpec(1), strap_every=64),
            mux=mux,
            banks=2,
            flow_through=True,
            edge_pins=True,
        )
        all_tracks: list[int] = []
        for net in spec.bridge_nets:
            tracks = spec.bridge_m5_tracks[net]
            assert len(tracks) == 2
            all_tracks.extend(tracks)
        all_tracks.sort()
        assert all(b - a >= 96 for a, b in pairwise(all_tracks))
        library = _library()
        top = build_rom(spec, [(0, 0), (words - 1, 15)], lib=library)
        assert set(asap7_drc(library, top, tag=top.name)) == set()


@pytest.mark.parametrize("mux", [2, 4])
def test_mux_keeper_macro_drc_and_flat_lvs(mux, asap7_drc, require_klayout, tmp_path):
    """End-to-end macro with mux>1 and post-mux keeper=True passes DRC and flat LVS."""
    from chipforge_asap7.verification.lvs import run_lvs
    from chipforge_asap7.verification.lvs_report import summarize_lvsdb
    from chipforge_asap7.verification.rom_macro_lvs import (
        label_floating_drains,
        rom_macro_reference,
    )

    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16),
        mux=mux,
        sample=True,
        keeper=True,
        flow_through=False,
    )
    sites = {
        (w, b) for w in range(64) for b in range(16) if (w * 3 + b * 5) % 7 < 3
    }
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()

    label_floating_drains(spec, sites, top)
    gds = tmp_path / f"rom_mux{mux}_keeper.gds"
    library.write_gds(str(gds))
    reference = rom_macro_reference(spec, sites, name_floating=True)
    ref = tmp_path / f"rom_mux{mux}_keeper.spice"
    ref.write_text(reference.render(top.name))
    res = run_lvs(
        gds,
        ref,
        tmp_path / f"lvs_mux{mux}",
        cell_name=top.name,
        flat=True,
    )
    assert res.matched
    circuits = summarize_lvsdb(res.report)["circuits"]
    assert [c.get("renamed_pins", []) for c in circuits] == [[]] * len(circuits)


def test_selective_precharge_spec_validation_alignment_and_sizing(tmp_path):
    from chipforge_asap7.devices.rom_control import auto_prech_delay

    with pytest.raises(ValueError, match="mux > 1"):
        RomDecoderSpec(RomArraySpec(64, 16), mux=1, selective_precharge=True)
    with pytest.raises(ValueError, match="even integer >= 2"):
        RomDecoderSpec(
            RomArraySpec(64, 16), mux=2, selective_precharge=True, prech_delay=3
        )
    with pytest.raises(ValueError, match="even integer >= 2"):
        RomDecoderSpec(
            RomArraySpec(64, 16), mux=2, selective_precharge=True, prech_delay=0
        )
    with pytest.raises(TypeError, match="prech_delay must be an integer"):
        RomDecoderSpec(
            RomArraySpec(64, 16), mux=2, selective_precharge=True, prech_delay=True
        )
    with pytest.raises(TypeError, match="selective_precharge must be a bool"):
        RomDecoderSpec(RomArraySpec(64, 16), mux=2, selective_precharge=1)  # type: ignore[arg-type]

    # Auto-resolved prech_delay, cell_name tag, alignment, bridge, and controller rows.
    sp_m2 = RomDecoderSpec(
        RomArraySpec(64, 16), mux=2, banks=2, flow_through=True, selective_precharge=True
    )
    assert sp_m2.prech_delay == auto_prech_delay(sp_m2)
    assert f"_sp{sp_m2.prech_delay}" in sp_m2.cell_name
    assert sp_m2.control_row.rows == 2
    assert sp_m2.latch_x == sp_m2.sense_lane.latch_align_x - sp_m2.latch_row.prechn_x
    assert sp_m2.bridge_nets == ("PRECH_SELN", "SAMPLE", "YSEL<0>", "YSEL<1>")
    assert "PRECH_SELN" in sp_m2.channel_nets
    assert "PRECHN" not in sp_m2.channel_nets
    for net in sp_m2.bridge_nets:
        assert len(sp_m2.bridge_m5_tracks[net]) == 2

    # Tall prech_delay on M=8 automatically selects rows=3 controller packing.
    sp_m8_r3 = RomDecoderSpec(
        RomArraySpec(128, 16),
        mux=8,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        prech_delay=20,
    )
    assert sp_m8_r3.control_row.rows == 3
    assert "_sp20" in sp_m8_r3.cell_name

    # size_rom_decoder preserves selective_precharge and prech_delay.
    sized = size_rom_decoder(sp_m2)
    assert sized.spec.selective_precharge is True
    assert sized.spec.prech_delay == sp_m2.prech_delay

    # CLI exposes --selective-precharge and --prech-delay.
    out = tmp_path / "rom_sp.gds"
    main(
        [
            "--array.words",
            "64",
            "--array.bits",
            "16",
            "--mux",
            "2",
            "--flow-through",
            "--selective-precharge",
            "--prech-delay",
            "6",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "kwargs"),
    [
        (64, 16, 2, 1, {"flow_through": True}),
        (64, 16, 2, 1, {"flow_through": False, "register": True}),
        (64, 16, 2, 1, {"flow_through": False, "keeper": True}),
        (64, 16, 2, 2, {"flow_through": True}),
        (64, 16, 4, 1, {"flow_through": True}),
        (64, 16, 4, 1, {"flow_through": False, "keeper": True}),
        (128, 16, 8, 2, {"flow_through": True}),
        (128, 16, 8, 2, {"flow_through": False, "register": True}),
        (128, 16, 8, 2, {"flow_through": True, "prech_delay": 20}),
    ],
)
def test_selective_precharge_macro_drc_and_openroad_lef(
    words, bits, mux, banks, kwargs, asap7_drc, tmp_path, external_tool
):
    import shutil
    import subprocess

    from test_rom_views import TECH_LEF

    from chipforge_asap7.devices.rom_netlist import rom_macro_ports
    from chipforge_asap7.devices.rom_views import rom_macro_views

    spec = RomDecoderSpec(
        RomArraySpec(words, bits),
        mux=mux,
        banks=banks,
        edge_pins=True,
        selective_precharge=True,
        **kwargs,
    )
    sites = [(w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / f"{top.name}.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / "read.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out


@pytest.mark.parametrize("fins", [1, 2])
def test_selective_precharge_4096x148_hero_lef(fins, tmp_path, external_tool):
    import shutil
    import subprocess

    from test_rom_views import TECH_LEF

    from chipforge_asap7.devices.rom_netlist import rom_macro_ports
    from chipforge_asap7.devices.rom_views import rom_macro_views

    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=fins), strap_every=64)
    spec = RomDecoderSpec(
        arr,
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        done_delay=None,
        selective_precharge=True,
    )
    sites = [(0, 0), (4095, 147)]
    library = _library()
    top = build_rom(spec, sites, lib=library)

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / f"hero_f{fins}.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / f"read_f{fins}.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out


@pytest.mark.slow
@pytest.mark.parametrize("fins", [1, 2])
def test_selective_precharge_4096x148_hero_drc(fins, asap7_drc):
    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=fins), strap_every=64)
    spec = RomDecoderSpec(
        arr,
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        done_delay=None,
        selective_precharge=True,
    )
    sites = [(0, 0), (4095, 147)]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


# ── Phase 4: Synchronous CE & Over-Array m5_mesh Tests ──────────────────────
def test_ce_and_m5_mesh_validation_sizing_and_cli(tmp_path):
    with pytest.raises(TypeError, match="chip_enable must be a bool"):
        RomDecoderSpec(RomArraySpec(64, 16), chip_enable=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="m5_mesh must be a bool"):
        RomDecoderSpec(RomArraySpec(64, 16), m5_mesh=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="m5_mesh_pitch_um"):
        RomDecoderSpec(RomArraySpec(64, 16), m5_mesh=True, m5_mesh_pitch_um=0.0)

    # chip_enable turns on control without forcing edge_pins; m5_mesh turns on edge_pins.
    ce_int = RomDecoderSpec(RomArraySpec(64, 16), chip_enable=True)
    assert ce_int.control and not ce_int.edge_pins
    assert "_ce" in ce_int.cell_name and "_pins" not in ce_int.cell_name

    ce_mesh = RomDecoderSpec(
        RomArraySpec(64, 16),
        mux=2,
        banks=2,
        flow_through=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    assert ce_mesh.edge_pins and ce_mesh.control
    assert "_ce_pins_mesh" in ce_mesh.cell_name

    # size_rom_decoder preserves chip_enable, m5_mesh, and m5_mesh_pitch_um.
    sized = size_rom_decoder(replace(ce_mesh, m5_mesh_pitch_um=8.5))
    assert sized.spec.chip_enable is True
    assert sized.spec.m5_mesh is True
    assert sized.spec.m5_mesh_pitch_um == 8.5
    assert "_mesh8p5" in sized.spec.cell_name

    # CLI exposes --chip-enable and --m5-mesh.
    out = tmp_path / "rom_ce_mesh.gds"
    main(
        [
            "--array.words",
            "64",
            "--array.bits",
            "16",
            "--mux",
            "2",
            "--flow-through",
            "--selective-precharge",
            "--chip-enable",
            "--m5-mesh",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 0


@pytest.mark.parametrize("flow_through", [True, False])
def test_extracted_macro_chip_enable_holds_q_and_ignores_mid_phase_ce(
    flow_through: bool, tmp_path
):
    """Switch-level simulation of full macro netlist (and gdstk GDS when installed) with CE."""
    import importlib.util

    from chipforge_asap7.devices.rom_netlist import rom_macro_devices

    words, bits = 32, 8
    spec = RomDecoderSpec(
        RomArraySpec(words, bits),
        mux=2,
        flow_through=flow_through,
        register=not flow_through,
        chip_enable=True,
        edge_pins=False,
    )
    sites = {
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    }
    if importlib.util.find_spec("gdstk") is not None:
        devices, net = _extract(tmp_path, spec, sites)
    else:
        raw_devs = rom_macro_devices(spec, sites)
        devices = [
            {
                "terminals": (d.drain, d.source),
                "gate": d.gate,
                "pmos": d.model.startswith("p"),
            }
            for d in raw_devs
            if not d.gate.endswith("_EDGE_G")
        ]
        all_nets = {n for d in devices for n in (*d["terminals"], d["gate"])}
        net = {n: n for n in all_nets}
    assert "CE" in net
    supplies = {net["VDD"]: 1, net["VSS"]: 0}

    def word(addr: int) -> list[int]:
        return [int((addr, b) in sites) for b in range(bits)]

    def pins(addr: int, clk: int, ce: int, resetn: int = 1) -> dict:
        return {
            **supplies,
            **{net[f"A<{i}>"]: (addr >> i) & 1 for i in range(spec.address_bits)},
            net["CLK"]: clk,
            net["RESETN"]: resetn,
            net["CE"]: ce,
        }

    def q(val: dict) -> list[int]:
        return [val[net[f"Q<{b}>"]] for b in range(bits)]

    assert word(3) != word(18) != word(27)
    if flow_through:
        val = _settle(devices, net, pins(0, 0, ce=0, resetn=0), {})
        val = _settle(devices, net, pins(3, 0, ce=1), val)
        # Active read of word 3 on CLK↑ with CE=1.
        val = _settle(devices, net, pins(3, 1, ce=1), val)
        assert q(val) == word(3)
        val = _settle(devices, net, pins(18, 0, ce=0), val)
        # Inhibited cycle on CLK↑ with CE=0: Q holds word 3!
        val = _settle(devices, net, pins(18, 1, ce=0), val)
        assert q(val) == word(3)
        assert all(val[net[f"WL<{w}>"]] == 0 for w in range(spec.wl_words))
        # Mid-high toggle CE: 0 -> 1 while CLK=1 still high MUST NOT trigger word 18!
        val = _settle(devices, net, pins(18, 1, ce=1), val)
        assert q(val) == word(3)
        assert all(val[net[f"WL<{w}>"]] == 0 for w in range(spec.wl_words))
        # Next cycle on word 27 with CE=1 reads word 27 cleanly.
        val = _settle(devices, net, pins(27, 0, ce=1), val)
        val = _settle(devices, net, pins(27, 1, ce=1), val)
        assert q(val) == word(27)
    else:
        val = _settle(devices, net, pins(0, 1, ce=0, resetn=0), {})
        val = _settle(devices, net, pins(3, 1, ce=1), val)
        # Active read of word 3 on CLK↓ with CE=1, registered onto Q on CLK↑.
        val = _settle(devices, net, pins(3, 0, ce=1), val)
        val = _settle(devices, net, pins(18, 1, ce=0), val)
        assert q(val) == word(3)
        # Inhibited cycle on CLK↓ with CE=0: SAMPLE stays 0, Q holds word 3!
        val = _settle(devices, net, pins(18, 0, ce=0), val)
        assert val[net["SAMPLE"]] == 0 and q(val) == word(3)
        # Mid-low toggle CE: 0 -> 1 while CLK=0 MUST NOT trigger word 18!
        val = _settle(devices, net, pins(18, 0, ce=1), val)
        assert val[net["SAMPLE"]] == 0 and q(val) == word(3)
        # Subsequent CLK↑ still holds word 3 on Q!
        val = _settle(devices, net, pins(27, 1, ce=1), val)
        assert q(val) == word(3)
        # Next active cycle reads word 27 cleanly.
        val = _settle(devices, net, pins(27, 0, ce=1), val)
        val = _settle(devices, net, pins(0, 1, ce=0), val)
        assert q(val) == word(27)


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "flow_through", "selective_precharge"),
    [
        (16, 6, 1, 1, True, False),
        (16, 6, 1, 1, False, False),
        (64, 16, 4, 1, True, True),
        (128, 16, 8, 2, True, True),
    ],
)
def test_ce_internal_pins_macro_drc(
    words, bits, mux, banks, flow_through, selective_precharge, asap7_drc
):
    spec = RomDecoderSpec(
        RomArraySpec(words, bits),
        mux=mux,
        banks=banks,
        flow_through=flow_through,
        register=not flow_through,
        selective_precharge=selective_precharge,
        chip_enable=True,
        edge_pins=False,
    )
    sites = [(0, 0), (words - 1, bits - 1)]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


def test_hero_4096x148_ce_selective_precharge_m5_mesh_lef(
    tmp_path, external_tool
):
    import shutil
    import subprocess

    from test_rom_views import TECH_LEF

    from chipforge_asap7.devices.rom_netlist import rom_macro_ports
    from chipforge_asap7.devices.rom_views import rom_macro_views

    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    spec = RomDecoderSpec(
        arr,
        mux=8,
        banks=2,
        flow_through=True,
        done_delay=None,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    assert spec.edge_pins
    sites = [(0, 0), (4095, 147)]
    library = _library()
    top = build_rom(spec, sites, lib=library)

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / "hero_4096x148_ce_sp_mesh.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / "read_hero_mesh.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out


@pytest.mark.slow
def test_hero_4096x148_ce_selective_precharge_m5_mesh_drc(asap7_drc):
    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    spec = RomDecoderSpec(
        arr,
        mux=8,
        banks=2,
        flow_through=True,
        done_delay=None,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    sites = [(0, 0), (4095, 147)]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()


# ── Wave 1 clk_q Speedups: T0 Guard, T2-A SAMPLE Trim + Row-0 Replica, T2-B periph_vt, T2-C skew_sense ──
def test_periph_vt_skew_sense_and_16k_selective_precharge_guard(tmp_path):
    with pytest.raises(ValueError, match="periph_vt must be one of"):
        RomDecoderSpec(RomArraySpec(64, 16), periph_vt="sram")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="skew_sense must be a bool"):
        RomDecoderSpec(RomArraySpec(64, 16), skew_sense=1)  # type: ignore[arg-type]

    # T0: 16K (half_words = 1024 > 512) selective_precharge=True is guarded cleanly.
    arr_16k = RomArraySpec(16384, 148, RomBitcellSpec(fins=1), strap_every=64)
    with pytest.raises(ValueError, match="28-stage cap"):
        RomDecoderSpec(
            arr_16k, mux=8, banks=2, flow_through=True, selective_precharge=True
        )
    with pytest.raises(ValueError, match="half_words=1024 > 512"):
        RomDecoderSpec(
            arr_16k,
            mux=8,
            banks=2,
            flow_through=True,
            selective_precharge=True,
            prech_delay=28,
        )

    # Backwards-compatible defaults: periph_vt=None / "rvt", skew_sense=False.
    base = RomDecoderSpec(
        RomArraySpec(64, 16), mux=2, banks=2, flow_through=True, edge_pins=True
    )
    rvt_explicit = replace(base, periph_vt="rvt")
    assert base.cell_name == rvt_explicit.cell_name
    assert base.effective_periph_vt == "rvt"
    assert base.effective_sample_fingers == 8
    assert base.replica_bit == base.bot_phys_data_bits
    assert base.sense_lane.replica_row == base.sense_lane.rows - 1

    plvt = replace(base, periph_vt="lvt")
    pslvt_sk = replace(base, periph_vt="slvt", skew_sense=True)
    assert "_plvt" in plvt.cell_name and "_sk" not in plvt.cell_name
    assert "_pslvt_sk" in pslvt_sk.cell_name
    # Array bitcell stays strictly RVT while every peripheral block gets periph_vt.
    assert pslvt_sk.array.bitcell.vt == "rvt"
    assert pslvt_sk.cells.bitcell.vt == "rvt"
    assert pslvt_sk.nand.vt == "slvt" and pslvt_sk.inverter.vt == "slvt"
    assert pslvt_sk.latch_row.vt == "slvt" and pslvt_sk.control_row.vt == "slvt"
    assert pslvt_sk.sense_lane.vt == "slvt" and pslvt_sk.top_sense_lane.vt == "slvt"
    assert pslvt_sk.sense_lane.skew_sense and pslvt_sk.top_sense_lane.skew_sense

    # size_rom_decoder preserves periph_vt and skew_sense.
    sized = size_rom_decoder(pslvt_sk)
    assert sized.spec.periph_vt == "slvt" and sized.spec.skew_sense is True

    # CLI exposes --periph-vt and --skew-sense.
    out = tmp_path / "rom_plvt_sk.gds"
    main(
        [
            "--array.words",
            "64",
            "--array.bits",
            "16",
            "--mux",
            "2",
            "--banks",
            "2",
            "--flow-through",
            "--periph-vt",
            "lvt",
            "--skew-sense",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 0


@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "kwargs"),
    [
        (64, 16, 2, 2, {"flow_through": True, "periph_vt": "lvt", "skew_sense": True}),
        (
            64,
            16,
            2,
            2,
            {
                "flow_through": False,
                "register": True,
                "keeper": True,
                "selective_precharge": True,
                "periph_vt": "slvt",
                "skew_sense": True,
            },
        ),
        (128, 16, 8, 2, {"flow_through": True, "periph_vt": "lvt", "skew_sense": True}),
        (
            128,
            16,
            8,
            2,
            {
                "flow_through": True,
                "selective_precharge": True,
                "periph_vt": "slvt",
                "skew_sense": True,
            },
        ),
        (
            128,
            16,
            8,
            2,
            {
                "flow_through": False,
                "register": True,
                "keeper": True,
                "periph_vt": "slvt",
                "skew_sense": True,
            },
        ),
        (
            128,
            16,
            8,
            2,
            {
                "flow_through": False,
                "register": True,
                "selective_precharge": True,
                "periph_vt": "lvt",
                "skew_sense": True,
            },
        ),
    ],
)
def test_periph_vt_and_skew_sense_macro_drc_and_openroad_lef(
    words, bits, mux, banks, kwargs, asap7_drc, tmp_path, external_tool
):
    import shutil
    import subprocess

    from test_rom_views import TECH_LEF

    from chipforge_asap7.devices.rom_netlist import rom_macro_ports
    from chipforge_asap7.devices.rom_views import rom_macro_views

    spec = RomDecoderSpec(
        RomArraySpec(words, bits),
        mux=mux,
        banks=banks,
        edge_pins=True,
        **kwargs,
    )
    assert spec.replica_bit == spec.bot_phys_data_bits
    assert spec.sense_lane.replica_row == spec.sense_lane.rows - 1
    sites = [
        (w, b) for w in range(words) for b in range(bits) if (w * 5 + b * 3) % 7 < 3
    ]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / f"{top.name}.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / "read.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out


def test_hero_4096x148_plvt_skew_sense_drc_and_openroad_lef(
    asap7_drc, tmp_path, external_tool
):
    import shutil
    import subprocess

    from test_rom_views import TECH_LEF

    from chipforge_asap7.devices.rom_netlist import rom_macro_ports
    from chipforge_asap7.devices.rom_views import rom_macro_views

    arr = RomArraySpec(4096, 148, RomBitcellSpec(fins=1), strap_every=64)
    spec = RomDecoderSpec(
        arr,
        mux=8,
        banks=2,
        flow_through=True,
        edge_pins=True,
        done_delay=None,
        periph_vt="lvt",
        skew_sense=True,
    )
    assert spec.replica_bit == spec.bot_phys_data_bits
    assert spec.sense_lane.replica_row == spec.sense_lane.rows - 1
    assert spec.effective_sample_fingers == 8
    sites = [(0, 0), (4095, 147)]
    library = _library()
    top = build_rom(spec, sites, lib=library)
    assert set(asap7_drc(library, top, tag=top.name)) == set()

    openroad = shutil.which("openroad")
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(TECH_LEF.exists(), f"no ASAP7 tech LEF at {TECH_LEF}")
    views = rom_macro_views(spec, sites, top)
    lef_path = tmp_path / "hero_4096x148_plvt_sk.lef"
    lef_path.write_text(views["macro.lef"])
    script = tmp_path / "read_hero_plvt_sk.tcl"
    script.write_text(
        f"read_lef {TECH_LEF}\nread_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getType] [llength [$m getMTerms]]" } }\nexit\n'
    )
    out = subprocess.run(
        [openroad, "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert f"MASTER BLOCK {len(rom_macro_ports(spec))}" in out
    assert "ERROR" not in out
