"""Independent switch-level and physical checks of the BROM port."""

from collections import Counter, defaultdict

import gdspy
import pytest

from chipforge_asap7.brom import (
    BromSpec,
    build_macro,
    build_periphery,
    cgen_circuit,
    decoder_circuit,
    macro_circuit,
    output_circuit,
    selector_map,
)


def settle(circuit, inputs, previous=None, *, ideal_controls=()):
    """Ideal transistor switches, retaining charge on isolated nodes.

    Only supply-connected components drive a new value. Input inverters settle
    first (ideal complementary controls, with no clock skew model).
    This checks logic/holding, not analog timing or leakage.
    """
    fixed = {"VDD": 1, "VSS": 0, **inputs}
    values = {**(previous or {}), **fixed}
    for n in circuit.devices:
        d, g, s, _ = n.nodes
        if (
            n.spec.flavor == "n"
            and s == "VSS"
            and g in fixed
            and any(
                p.spec.flavor == "p" and p.nodes[:3] == (d, g, "VDD")
                for p in circuit.devices
            )
        ):
            values[d] = 1 - fixed[g]
    nets = {n for d in circuit.devices for n in d.nodes}
    for _ in range(200):
        # Explicit ideal complements for internally generated latch controls.
        # Analog overlap and control skew must be checked in SPICE instead.
        for n in circuit.devices:
            d, g, source, _ = n.nodes
            if (
                n.spec.flavor == "n"
                and source == "VSS"
                and g in ideal_controls
                and g in values
                and any(
                    p.spec.flavor == "p" and p.nodes[:3] == (d, g, "VDD")
                    for p in circuit.devices
                )
            ):
                values[d] = 1 - values[g]
        parent = {n: n for n in nets}

        def root(n, parent=parent):
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for device in circuit.devices:
            d, g, s, _ = device.nodes
            if values.get(g) == (0 if device.spec.flavor == "p" else 1):
                parent[root(d)] = root(s)
        driven = {}
        for net, value in fixed.items():
            driven.setdefault(root(net), set()).add(value)
        new = dict(values)
        for net in nets:
            levels = driven.get(root(net), set())
            if len(levels) == 1:
                new[net] = next(iter(levels))
        new.update(fixed)
        if new == values:
            assert all(len(v) == 1 for v in driven.values()), "settled contention"
            return values
        values = new
    raise AssertionError("circuit did not settle")


@pytest.mark.parametrize(
    "ways,depth",
    [(1, 4), (1, 12), (1, 32), (2, 8), (2, 24), (4, 16), (4, 48), (8, 32), (8, 64)],
)
def test_encoding(ways, depth):
    spec = BromSpec(depth, 7, ways)
    words = [(i * 43 + 9) % 128 for i in range(depth)]
    mapping = selector_map(spec, words)
    for address, expected in enumerate(words):
        block, offset, way = spec.decode(address)
        result = sum(
            ((mapping[block][b * ways + way] >> offset) & 1) << b for b in range(7)
        )
        assert result == expected


def test_cgen_all_candidates_and_disabled_state():
    c = cgen_circuit()
    assert len(c.devices) == 96
    for sel in (0, 1):
        for offset in range(4):
            inputs = {"SEL": sel, **{f"G<{k}>": k >> offset & 1 for k in range(16)}}
            values = settle(c, inputs)
            assert [values[f"C<{k}>"] for k in range(16)] == [
                sel & (k >> offset & 1) for k in range(16)
            ]


@pytest.mark.parametrize(
    "spec",
    [
        BromSpec(4, 1),
        BromSpec(12, 1),
        BromSpec(24, 1, 2),
        BromSpec(48, 1, 4),
        BromSpec(64, 1, 8),
    ],
)
def test_decoder_transistors(spec):
    c = decoder_circuit(spec)
    for address in range(1 << spec.address_bits):
        for prechn, evaluate in ((0, 0), (0, 1), (1, 0), (1, 1)):
            v = settle(
                c,
                {
                    "PRECHN": prechn,
                    "EVAL": evaluate,
                    **{f"A<{i}>": address >> i & 1 for i in range(spec.address_bits)},
                },
            )
            row, way = divmod(address, spec.ways)
            block, offset = divmod(row, 4)
            assert [v[f"SEL<{b}>"] for b in range(spec.blocks)] == [
                int(b == block and prechn and evaluate) for b in range(spec.blocks)
            ]
            assert [v[f"G<{k}>"] for k in range(16)] == [
                k >> offset & 1 for k in range(16)
            ]
            if spec.ways == 8:
                assert [v[f"CSEL<{w}>"] for w in range(4)] == [
                    int(w == (way & 3)) for w in range(4)
                ]
                assert [v[f"CSEL_H<{w}>"] for w in range(2)] == [
                    int(w == (way >> 2)) for w in range(2)
                ]
            else:
                assert [v[f"CSEL<{w}>"] for w in range(spec.ways)] == [
                    int(w == way) for w in range(spec.ways)
                ]


@pytest.mark.parametrize(
    "ways,banks", [(1, 1), (2, 1), (4, 1), (8, 1), (4, 2), (8, 2)]
)
def test_macro_reads_and_holds_every_four_bit_pattern(ways, banks):
    # Each output stores one of the 16 candidate patterns; every way differs.
    depth = 16 * ways if (banks == 2 and ways == 4) else 8 * ways
    spec = BromSpec(depth, 16, ways, banks=banks)
    words = [
        sum((((k + (a % ways)) % 16) >> ((a // ways) % 4) & 1) << k for k in range(16))
        for a in range(spec.depth)
    ]
    c = macro_circuit(spec, words)
    state = None
    held = None
    bl_prefixes = ("BL_BOT", "BL_TOP") if banks == 2 else ("BL",)
    for address, expected in enumerate(words):
        pins = {f"A[{i}]": address >> i & 1 for i in range(spec.address_bits)}
        state = settle(c, {**pins, "PRECHN": 0, "EVAL": 0, "SAMPLE": 0}, state)
        if held is not None:
            assert sum(state[f"Q[{i}]"] << i for i in range(spec.bits)) == held
        assert all(
            state[f"{p}<{i}>"] == 1 for p in bl_prefixes for i in range(spec.columns)
        )
        state = settle(c, {**pins, "PRECHN": 1, "EVAL": 1, "SAMPLE": 0}, state)
        # External address changes must not disturb the closed address latches.
        noise = {key: 1 - value for key, value in pins.items()}
        state = settle(c, {**noise, "PRECHN": 1, "EVAL": 1, "SAMPLE": 1}, state)
        held = sum(state[f"Q[{i}]"] << i for i in range(spec.bits))
        assert held == expected
        state = settle(c, {**pins, "PRECHN": 1, "EVAL": 1, "SAMPLE": 0}, state)
        state = settle(c, {**pins, "PRECHN": 1, "EVAL": 0, "SAMPLE": 0}, state)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ways": 3},
        {"ways": 16},
        {"banks": 0},
        {"banks": 3},
        {"banks": True},
        {"depth": 16, "ways": 4, "banks": 2},
        {"depth": 0},
        {"depth": 6},
        {"depth": 12, "ways": 2},
        {"bits": 0},
        {"depth": True},
        {"fins": 0},
        {"fins": 4},  # no qualified selector plan
    ],
)
def test_invalid_specs(kwargs):
    with pytest.raises((ValueError, TypeError)):
        BromSpec(**kwargs)


def test_programming_changes_only_v2_v3():
    from chipforge_asap7.layout.layers import LAYERS

    spec = BromSpec(4, 1)
    cells = [build_macro(macro_circuit(spec, words)) for words in ([0] * 4, [1] * 4)]
    polygons = [c.get_polygons(by_spec=True) for c in cells]
    cuts = {(LAYERS[m]["layer"], 0) for m in ("V2", "V3")}
    for layer in polygons[0].keys() | polygons[1].keys():
        if layer not in cuts:
            assert Counter(p.tobytes() for p in polygons[0][layer]) == Counter(
                p.tobytes() for p in polygons[1][layer]
            ), layer
    assert any(
        Counter(p.tobytes() for p in polygons[0][layer])
        != Counter(p.tobytes() for p in polygons[1][layer])
        for layer in cuts
    )


def test_output_layout_matches_transistors(tmp_path):
    gdstk = pytest.importorskip("gdstk")
    from chipforge_asap7.verification.connectivity import extract_connectivity

    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    circuit = output_circuit()
    top = build_periphery(circuit, lib=lib)
    path = tmp_path / "output.gds"
    lib.write_gds(str(path))
    flat = next(
        c for c in gdstk.read_gds(path, unit=1e-6).cells if c.name == top.name
    ).flatten()
    devices, labels = extract_connectivity(flat, expected_channels=3)
    assert all(len(ids) == 1 for ids in labels.values())
    nets = {name: next(iter(ids)) for name, ids in labels.items()}
    assert len(set(nets.values())) == len(nets)
    expected = Counter(
        (
            d.spec.flavor == "p",
            d.spec.fins,
            nets[d.nodes[1]],
            frozenset((nets[d.nodes[0]], nets[d.nodes[2]])),
        )
        for d in circuit.devices
    )
    actual = Counter(
        (d["pmos"], d["nfin"], d["gate"], frozenset(d["terminals"])) for d in devices
    )
    assert actual == expected


def test_wrong_programming_fails_lvs(tmp_path, require_klayout):
    from chipforge_asap7.verification.lvs import run_lvs

    spec = BromSpec(4, 1)
    correct = macro_circuit(spec, [0, 0, 0, 0])
    wrong = macro_circuit(spec, [0, 1, 0, 0])
    wrong.name = correct.name
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    build_macro(correct, lib=lib)
    gds, reference = tmp_path / "dut.gds", tmp_path / "wrong.spice"
    lib.write_gds(str(gds))
    reference.write_text(wrong.lvs_reference())
    assert not run_lvs(gds, reference, tmp_path / "lvs", cell_name=correct.name).matched


@pytest.mark.parametrize(
    "words", [[0] * 3, [0, 0, 0, 4], [0, 0, 0, 1.0], [0, 0, 0, True]]
)
def test_bad_contents_rejected(words):
    with pytest.raises(ValueError):
        macro_circuit(BromSpec(4, 2), words)


def test_macro_cannot_use_flat_peripheral_builder():
    c = macro_circuit(BromSpec(4, 1), [0, 1, 0, 1])
    with pytest.raises(ValueError, match="selector array"):
        build_periphery(c)
    with pytest.raises(ValueError, match="macro_circuit"):
        build_macro(output_circuit())


def test_macro_splits_devices_between_array_and_periphery():
    from chipforge_asap7.brom.dense_macro import bank_circuit, dense_macro_layout

    # Each fin count has its own selector track plan; check every one's ports.
    for fins in (1, 2, 3):
        spec = BromSpec(12, 3, fins=fins)
        c = macro_circuit(spec, [i % 8 for i in range(12)])
        assert len(c.array.device_names) == 2 * spec.blocks * spec.columns
        bank = bank_circuit(c)
        assert {d.name for d in bank.devices}.isdisjoint(c.array.device_names)
        candidates = {
            n
            for role, ms in c.placement_groups
            if role.startswith(("cgen_", "left_cgen_"))
            for n in ms
        }
        assert len(bank.devices) + len(c.array.device_names) + len(candidates) == len(
            c.devices
        )
        _, floorplan = dense_macro_layout(c)
        assert len(floorplan["arrays"]) == 2
        assert all(
            a["origin_nm"][1] == floorplan["array_y_nm"] for a in floorplan["arrays"]
        )
        assert all(
            u["origin_nm"][1] < floorplan["array_y_nm"]
            for u in floorplan["bottom_units"]
        )
    top = build_macro(c)
    array = next(
        r.ref_cell
        for r in top.references
        if r.ref_cell.name.startswith("brom_selector_")
    )
    assert not array.references  # the compact FEOL is drawn directly
    assert not array.labels  # internal C/BL ports must not become macro pins
    assert {p.text for p in top.labels} == set(c.pins)


@pytest.mark.parametrize("depth,bits", [(16, 8), (64, 32)])
def test_supply_pins_are_reachable_from_the_right_edge(depth, bits):
    """A host's M6 power straps can only meet a supply pin by running in from
    an edge. Each pin sits at the row ends, where only supply buses lie to
    its right over its height; a pin boxed in by signal M6 left PDN open."""
    from chipforge_asap7.brom import self_timed_macro_circuit
    from chipforge_asap7.brom.dense_macro import dense_macro_layout

    c = self_timed_macro_circuit(BromSpec(depth, bits), [0] * depth)
    _, plan = dense_macro_layout(c)
    for net in ("VDD", "VSS"):
        metal, x, _ = plan["ports"][net]
        assert metal == "M5"
        top = max(
            max(a[1], b[1])
            for n, layer, a, b in plan["routes"]
            if n == net and layer == "M5" and a[0] == b[0] == x
        )
        beside = {
            n
            for n, layer, a, b in plan["routes"]
            if layer == "M6" and max(a[0], b[0]) > x and min(a[1], b[1]) <= top
        }
        assert beside <= {"VDD", "VSS"}, (net, beside)


@pytest.mark.parametrize("port_name", ["LC<0,2>", "C<0,8>", "BL<0>", "VSS"])
def test_disconnected_array_interface_is_rejected(port_name, tmp_path, require_klayout):
    from chipforge_asap7.brom.dense_macro import (
        dense_macro_layout,
        verify_dense_routes,
    )
    from chipforge_asap7.layout.layers import LAYERS
    from chipforge_asap7.verification.lvs import run_lvs

    words = [sum((k >> offset & 1) << k for k in range(16)) for offset in range(4)]
    c = macro_circuit(BromSpec(4, 16), words)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = build_macro(c, lib=lib)
    _, plan = dense_macro_layout(c)
    # Candidate sources enter through local V3/V2; BL and supplies use V4.
    target = "V3" if port_name.startswith(("C<", "LC<")) else "V4"
    _net, _layer, a, _b = next(
        r for r in plan["routes"] if r[0] == port_name and r[1] == target
    )
    x, y = a
    top.flatten()
    removed = []

    def remove(points, layer, datatype):
        match = (
            layer == LAYERS[target]["layer"]
            and datatype == 0
            and round(points[:, 0].mean()) == x
            and round(points[:, 1].mean()) == y
        )
        if match:
            removed.append(True)
        return match

    top.remove_polygons(remove)
    assert removed
    with pytest.raises(ValueError, match="disconnected dense route"):
        verify_dense_routes(top, plan["checkpoints"])
    gds, ref = tmp_path / "bad.gds", tmp_path / "expected.spice"
    lib.write_gds(str(gds))
    ref.write_text(c.lvs_reference())
    result = run_lvs(
        gds, ref, tmp_path / "lvs", cell_name=top.name, merge_fin_diffusion=True
    )
    # Substrate continuity can conceal a missing VSS metal bridge in raw LVS.
    if port_name != "VSS":
        assert not result.matched


def test_short_between_array_routes_is_rejected():
    from chipforge_asap7.brom.dense_macro import (
        dense_macro_layout,
        verify_dense_routes,
    )
    from chipforge_asap7.layout.layers import box

    c = macro_circuit(BromSpec(4, 1), [0, 1, 0, 1])
    top = build_macro(c)
    _, plan = dense_macro_layout(c)
    # Pins are M5 columns along the bottom edge; bridge the two nearest.
    at_bottom = defaultdict(list)
    for pin in c.pins:
        _, x, y = plan["ports"][pin]
        at_bottom[y].append(x)
    y, xs = next((y, xs) for y, xs in at_bottom.items() if len(xs) > 1)
    x, bx = min(
        (sorted(xs)[i : i + 2] for i in range(len(xs) - 1)), key=lambda p: p[1] - p[0]
    )
    box(top, "M5", x - 12, y - 12, bx + 12, y + 12)
    with pytest.raises(ValueError, match="shorted dense routes"):
        verify_dense_routes(top, plan["checkpoints"])


@pytest.mark.parametrize("bits", [3, 128])
def test_folded_periphery_preserves_groups_and_selector_lattice(bits):
    from chipforge_asap7.brom.dense_macro import bank_circuit
    from chipforge_asap7.brom.periphery import periphery_plan

    c = macro_circuit(BromSpec(12, bits), [i % 8 for i in range(12)])
    bank = bank_circuit(c)
    plan = periphery_plan(bank)
    placed = [n for u in plan.units for n in u["members"]]
    assert Counter(placed) == Counter(d.name for d in bank.devices)
    assert set(placed).isdisjoint(c.array.device_names)
    # Shared-diffusion cells are gate-pitch multiples, not 108 nm multiples.
    assert all(u["width_nm"] % 54 == 0 and u["height_nm"] == 432 for u in plan.units)
    for kind, members in bank.logic_units:
        if set(members) <= set(placed):
            assert any(set(members) <= set(u["members"]) for u in plan.units)
    assert set(plan.pins) == set(bank.pins)


@pytest.mark.parametrize("net", ["SEL", "VSS", "VDD"])
def test_periphery_metal_audit_rejects_missing_shared_connection(net):
    from chipforge_asap7.brom.dense_bank import build_dense_bank
    from chipforge_asap7.brom.dense_macro import verify_dense_routes
    from chipforge_asap7.layout.layers import LAYERS

    bank = build_dense_bank(cgen_circuit(), width=1296)
    verify_dense_routes(bank.cell, bank.checkpoints)
    # The M5 spine is the only metal connection between the folded rows.
    x = next(a[0] for n, m, a, b in bank.routes if n == net and m == "M5")
    bank.cell.remove_polygons(
        lambda p, l, d: l == LAYERS["M5"]["layer"] and abs(p[:, 0].mean() - x) < 1e-6
    )
    with pytest.raises(ValueError, match="disconnected dense route"):
        verify_dense_routes(bank.cell, bank.checkpoints)


def test_periphery_metal_audit_rejects_shared_net_short():
    from chipforge_asap7.brom.dense_bank import build_dense_bank
    from chipforge_asap7.brom.dense_macro import verify_dense_routes
    from chipforge_asap7.layout.layers import box

    bank = build_dense_bank(cgen_circuit(), width=1296)
    _, x, y = bank.pins["VDD"]
    _, _bx, by = bank.pins["VSS"]
    box(bank.cell, "M4", x - 12, min(y, by) - 12, x + 12, max(y, by) + 12)
    with pytest.raises(ValueError, match="shorted dense routes"):
        verify_dense_routes(bank.cell, bank.checkpoints)


def test_mux4_macro_has_its_documented_size():
    # Dual-NOR2 CGEN shrunk this example from 16416x1907 (31.3 um^2) to 11232x2339 (26.3 um^2).
    c = macro_circuit(BromSpec(16, 3, ways=4), [i % 8 for i in range(16)])
    (x0, y0), (x1, y1) = build_macro(c).get_bounding_box()
    assert (x1 - x0, y1 - y0) == (11_232, 2_339)


def test_macro_pins_are_bracketed_in_the_gds_and_cdl():
    c = macro_circuit(BromSpec(8, 2), [i % 4 for i in range(8)])
    top = build_macro(c, lib=gdspy.GdsLibrary(unit=1e-9, precision=1e-10))
    assert {label.text for label in top.labels} == set(c.pins)
    assert {"A[0]", "A[2]", "Q[1]"} <= set(c.pins)
    assert not any("<" in pin for pin in c.pins)
    assert c.netlist().startswith(f".subckt {c.name} A[0] A[1] A[2] PRECHN")


def test_device_cells_are_named_by_their_geometry():
    from chipforge_asap7.brom.periphery import geometry_digest
    from chipforge_asap7.layout import box

    def device_cells():
        lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
        build_macro(macro_circuit(BromSpec(8, 2), [i % 4 for i in range(8)]), lib=lib)
        return {n: cell for n, cell in lib.cells.items() if n.startswith("brom_dense_")}

    cells = device_cells()
    assert len(cells) > 2
    # Rebuilding names the same shapes the same way; one more shape renames it.
    assert device_cells().keys() == cells.keys()
    cell = next(iter(cells.values())).copy("changed", deep_copy=True)
    before = geometry_digest(cell)
    box(cell, "M1", 0, 0, 18, 18)
    assert geometry_digest(cell) != before


def test_selector_mid_tap_helpers_and_backwards_compat():
    from chipforge_asap7.brom.selector import (
        MID_TAP_HEIGHT,
        TAP_EVERY_BLOCKS,
        array_height,
        block_y,
        build_selector_array,
        default_selector_plan,
        mid_tap_blocks,
        mid_tap_ys,
    )
    from chipforge_asap7.layout.layers import LAYERS

    plan = default_selector_plan(2, "rvt")
    assert MID_TAP_HEIGHT == 432
    assert TAP_EVERY_BLOCKS == 64

    # Arrays up to 69 blocks keep 0 mid-taps and unchanged block Ys / height.
    for blocks in (1, 16, 64, 69):
        assert mid_tap_blocks(blocks) == ()
        assert mid_tap_ys(plan, blocks) == ()
        assert array_height(plan, blocks) == blocks * plan.height
        assert all(block_y(plan, b, blocks) == b * plan.height for b in range(blocks))

    # Crossing 69 blocks inserts periodic mid-taps every 64 blocks on the 432 nm grid.
    assert mid_tap_blocks(70) == (64,)
    assert mid_tap_blocks(128) == (64,)
    assert mid_tap_blocks(129) == (64, 128)
    assert mid_tap_blocks(256) == (64, 128, 192)
    assert mid_tap_ys(plan, 128) == (64 * 432,)
    assert mid_tap_ys(plan, 256) == (64 * 432, 129 * 432, 194 * 432)
    assert block_y(plan, 63, 128) == 63 * 432
    assert block_y(plan, 64, 128) == 65 * 432
    assert block_y(plan, 127, 128) == 128 * 432
    assert array_height(plan, 128) == 129 * 432
    assert array_height(plan, 256) == 259 * 432
    assert block_y(plan, 64, 69) == 64 * 432
    assert block_y(plan, 64, 70) == 65 * 432

    # BromSpec accepts 2048w / 4096w m4 depths and exposes tap metadata.
    for depth, expected_blocks, expected_taps in (
        (280, 70, (64,)),
        (2048, 128, (64,)),
        (4096, 256, (64, 128, 192)),
    ):
        ways = 1 if depth == 280 else 4
        spec = BromSpec(depth, 16, ways=ways)
        assert spec.blocks == expected_blocks
        assert spec.mid_tap_blocks == expected_taps
        assert spec.array_height_nm == array_height(plan, expected_blocks)

    # 69-block array has only the top PSELECT band; 70-block array adds 1 mid-tap band.
    pselect = (LAYERS["PSELECT"]["layer"], 0)
    c69 = build_selector_array(plan, ((0, 1),) * 69)
    c70 = build_selector_array(plan, ((0, 1),) * 70)
    assert len(c69.get_polygons(by_spec=True)[pselect]) == 1
    assert len(c70.get_polygons(by_spec=True)[pselect]) == 2
    assert c69.get_bounding_box()[1][1] == 69 * 432 + 108
    assert c70.get_bounding_box()[1][1] == 71 * 432 + 108

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            mid_tap_blocks(bad)
    with pytest.raises(ValueError):
        block_y(plan, 10, 10)
    with pytest.raises(ValueError):
        block_y(plan, -1, 10)


@pytest.mark.parametrize("depth,bits,ways", [(2048, 16, 4), (4096, 16, 4)])
def test_deep_selector_array_mid_taps_pass_drc_and_lvs(
    depth, bits, ways, tmp_path, asap7_drc, require_klayout
):
    from chipforge_asap7.brom.selector import (
        build_selector_array,
        default_selector_plan,
        selector_lvs_reference,
    )
    from chipforge_asap7.verification.lvs import run_lvs
    from chipforge_asap7.verification.lvs_report import summarize_lvsdb

    spec = BromSpec(depth, bits, ways=ways)
    words = [(i * 131 + 7) & ((1 << bits) - 1) for i in range(depth)]
    mapping = selector_map(spec, words)
    plan = default_selector_plan(spec.fins, spec.vt)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = build_selector_array(plan, mapping, lib=lib)
    assert asap7_drc(lib, top, tag=f"{top.name}_{depth}") == []
    gds, ref = tmp_path / f"sel_{depth}.gds", tmp_path / f"sel_{depth}.spice"
    lib.write_gds(str(gds))
    ref.write_text(selector_lvs_reference(plan, mapping, top.name))
    result = run_lvs(
        gds, ref, tmp_path / f"lvs_{depth}", cell_name=top.name, merge_fin_diffusion=True
    )
    assert result.matched, result.log.read_text()
    assert not any(
        r["renamed_pins"] for r in summarize_lvsdb(result.report)["circuits"]
    )
