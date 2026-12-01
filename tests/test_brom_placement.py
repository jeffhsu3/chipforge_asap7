"""Wide-word placement: local data paths, legal taps, and complete routing."""

from collections import Counter, defaultdict
from itertools import pairwise

import pytest

pytest.importorskip("gdspy")
pytest.importorskip("ortools")

from chipforge_asap7.brom import BromSpec, self_timed_macro_circuit
from chipforge_asap7.brom import dense_bank as db
from chipforge_asap7.brom import dense_macro as dm
from chipforge_asap7.brom.dense_place import TAP_PERIOD, TAP_SEGMENT, unit_gap
from chipforge_asap7.brom.dense_slices import banded_rows, sliced_rows
from chipforge_asap7.brom.dense_units import dense_units


def bank_inputs(monkeypatch, depth, bits, ways):
    captured = {}

    class Captured(Exception):
        pass

    def capture(circuit, **kwargs):
        captured.update(circuit=circuit, **kwargs)
        raise Captured

    circuit = self_timed_macro_circuit(
        BromSpec(depth, bits, ways, registered_output=True), [0] * depth
    )
    with monkeypatch.context() as patch:
        patch.setattr(dm, "build_dense_bank", capture)
        with pytest.raises(Captured):
            dm.dense_macro_layout(circuit)
    return captured


@pytest.mark.parametrize(
    "depth,bits,ways", [(16, 148, 1), (32, 148, 2), (16, 9, 2), (64, 148, 4), (16, 9, 4)]
)
def test_slices_keep_data_local_and_every_cell_legal(monkeypatch, depth, bits, ways):
    inputs = bank_inputs(monkeypatch, depth, bits, ways)
    units = dense_units(inputs["circuit"])
    width = inputs["width"]
    usable = width - 324
    spans = inputs["header_spans"](width)
    rows = -(-sum(u.plan.width for u in units) // usable) + 4
    packed = sliced_rows(units, spans, usable, rows, sinks=inputs["bottom"])
    assert packed is not None
    assert Counter(id(u) for row in packed for u, _ in row) == Counter(map(id, units))
    locations = {}
    points = defaultdict(list)
    for r, row in enumerate(packed):
        for unit, x in row:
            assert x >= 0 and x % 54 == 0
            assert x + unit.plan.width <= usable
            assert x % TAP_PERIOD + unit.plan.width <= TAP_SEGMENT
            locations[unit.name] = (r, x)
            mapping = dict(unit.nets)
            for port, dx in unit.plan.trunks:
                if port in unit.ports:
                    points[mapping[port]].append((r, x + dx))
        for (left, x), (right, y) in pairwise(row):
            gap = y - x - left.plan.width
            join, free = unit_gap(left, right)
            assert gap == join or gap >= free
    for bit in range(bits):
        row = locations[f"output_latch_{bit}"][0]
        assert locations[f"register_master_{bit}"][0] == row
        assert locations[f"register_slave_{bit}"][0] == row
        for stage in ("input", "output", "complement", "off", "quiet", "closed"):
            assert locations[f"sample_receiver_{stage}_{bit}"][0] == row
        for net in (f"SAMPLED<{bit}>", f"REG_DATA<{bit}>"):
            assert {r for r, _ in points[net]} == {row}
            xs = [x for _, x in points[net]]
            assert max(xs) - min(xs) < 1500
    if ways > 1:
        for column in range(bits * ways):
            ((_, x),) = points[f"BL<{column}>"]
            # Tap gaps can displace a readout, but never by a bank-wide run.
            assert abs(x - spans[f"BL<{column}>"][0]) <= 432


@pytest.mark.parametrize(
    "depth,bits,ways", [(16, 148, 1), (32, 148, 2), (16, 9, 2), (64, 148, 4), (16, 9, 4)]
)
def test_bands_keep_each_bit_under_its_bitlines(monkeypatch, depth, bits, ways):
    inputs = bank_inputs(monkeypatch, depth, bits, ways)
    units = dense_units(inputs["circuit"])
    width = inputs["width"]
    usable = width - 324
    spans = inputs["header_spans"](width)
    packed = banded_rows(units, spans, usable, sinks=inputs["bottom"])
    assert packed is not None
    assert Counter(id(u) for row in packed for u, _ in row) == Counter(map(id, units))
    locations, points = {}, defaultdict(list)
    for r, row in enumerate(packed):
        for unit, x in row:
            assert x >= 0 and x % 54 == 0
            assert x + unit.plan.width <= usable
            assert x % TAP_PERIOD + unit.plan.width <= TAP_SEGMENT
            locations[unit.name] = (r, x + unit.plan.width / 2)
            mapping = dict(unit.nets)
            for port, dx in unit.plan.trunks:
                if port in unit.ports:
                    points[mapping[port]].append((r, x + dx))
        for (left, x), (right, y) in pairwise(row):
            gap = y - x - left.plan.width
            join, free = unit_gap(left, right)
            assert gap == join or gap >= free
    offsets = []
    for bit in range(bits):
        center = sum(spans[f"BL<{bit * ways + i}>"][0] for i in range(ways)) / ways
        # Data flows down from the array: mux (or readout), latch, register.
        mux = locations[f"output_mux_{bit}" if ways > 1 else f"readout_{bit}"]
        latch = locations[f"output_latch_{bit}"]
        slave = locations[f"register_slave_{bit}"]
        assert slave[0] < latch[0] < mux[0]
        for name in ("output_latch", "register_master", "register_slave"):
            offsets.append(abs(locations[f"{name}_{bit}"][1] - center))
    # Each bit sits under its bitlines: on average within a few cells, at
    # worst where a full band pushes the last bits along their row.
    assert sum(offsets) / len(offsets) < 2000
    assert max(offsets) < usable / 2


def test_band_search_tries_later_spares_after_an_empty_one(monkeypatch):
    spares, found = [], []
    original = db.banded_rows

    def needs_spare_rows(*args, spare, **kwargs):
        # As a bank whose control logic only fits with five or more spare rows.
        result = None if spare < 5 else original(*args, spare=spare, **kwargs)
        spares.append(spare)
        found.append(result is not None)
        return result

    monkeypatch.setattr(db, "banded_rows", needs_spare_rows)
    circuit = self_timed_macro_circuit(
        BromSpec(16, 9, 2, registered_output=True), [0] * 16
    )
    dm.dense_macro_layout(circuit)
    assert 5 in spares
    assert any(found)


@pytest.mark.slow
@pytest.mark.parametrize("depth,ways", [(16, 1), (64, 4), (1024, 4)])
def test_wide_registered_macro_uses_slices_and_routes(monkeypatch, depth, ways):
    called, banded = [], []

    def record(log, original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            log.append(result is not None)
            return result

        return wrapped

    monkeypatch.setattr(db, "sliced_rows", record(called, db.sliced_rows))
    monkeypatch.setattr(db, "banded_rows", record(banded, db.banded_rows))
    circuit = self_timed_macro_circuit(
        BromSpec(depth, 148, ways, registered_output=True), [0] * depth
    )
    top, plan = dm.dense_macro_layout(circuit)
    # Function bands skip redundant bit tiles once their routed height already
    # beats the bit-tile row lower bound, so 4-way banks (including 1024-word)
    # route cleanly without falling back to bit tiles or joint repair.
    assert any(banded)
    expected_calls = [] if ways == 4 else [True]
    assert called == expected_calls
    if ways == 4:
        assert not plan["joint_optimization"]
    dm.verify_dense_routes(top, plan["checkpoints"])
    # Local placement keeps the bank inside the original array footprint.
    assert top.get_bounding_box()[1][0] < 100_000
    assert {f"Q[{i}]" for i in range(148)} <= plan["ports"].keys()
