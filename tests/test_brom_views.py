"""LEF abstract and Verilog model of the BROM macro, checked against its build.

The Verilog half runs the model under Icarus Verilog and compares it, step by
step, with the transistor switch-level simulation in `test_brom`; it skips
when iverilog is missing.
"""

import random
import re
import shutil
import subprocess

import gdspy
import pytest
from test_brom import settle

from chipforge_asap7.brom import (
    BromSpec,
    build_macro,
    clocked_macro_circuit,
    macro_circuit,
    self_timed_macro_circuit,
    size_control_distribution,
    size_wire_rc_distribution,
)
from chipforge_asap7.brom.views import macro_lef, macro_verilog, rename_lef_macro
from chipforge_asap7.layout.layers import LAYERS

SHAPES = {
    "phases": macro_circuit,
    "clocked": clocked_macro_circuit,
    "self_timed": self_timed_macro_circuit,
}
SIZING = {
    None: lambda c: c,
    "sized": size_control_distribution,
    "wire_rc": size_wire_rc_distribution,
}


def words_for(spec):
    return [(i * 37 + 5) % (1 << spec.bits) for i in range(spec.depth)]


def lef_pins(text):
    pins = {}
    for name, body in re.findall(r"PIN (\S+)\n(.*?)END \1\n", text, re.DOTALL):
        rects = [
            tuple(round(float(v) * 1000) for v in r)
            for r in re.findall(r"RECT (\S+) (\S+) (\S+) (\S+) ;", body)
        ]
        pins[name] = (re.search(r"DIRECTION (\w+)", body)[1], rects)
    return pins


def test_lef_pins_reach_the_bottom_edge_under_their_labels():
    # The clocked macro has the most pins: address, Q, CLK, RESETN and the
    # four acknowledgments.
    spec = BromSpec(12, 3)
    c = clocked_macro_circuit(spec, words_for(spec))
    top = build_macro(c, lib=gdspy.GdsLibrary(unit=1e-9, precision=1e-10))
    text = macro_lef(c, top)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    size = re.search(r"SIZE (\S+) BY (\S+) ;", text)
    assert (float(size[1]), float(size[2])) == ((x1 - x0) / 1000, (y1 - y0) / 1000)
    pins = lef_pins(text)
    assert set(pins) == set(c.pins)
    from chipforge_asap7.brom.dense_macro import dense_macro_layout

    ports = dense_macro_layout(c)[1]["ports"]
    for pin in c.pins:
        direction, rects = pins[pin]
        assert direction == (
            "OUTPUT"
            if pin.startswith("Q")
            else "INOUT"
            if pin[1:] == "SS" or pin == "VDD"
            else "INPUT"
        )
        metal, lx, ly = ports[pin][0], ports[pin][1] - x0, ports[pin][2] - y0
        assert metal == "M5"
        assert any(r[0] <= lx <= r[2] and r[1] <= ly <= r[3] for r in rects)
        # Each pin is an M5 column reaching the bottom edge under its cell.
        assert any(r[1] == 0 for r in rects), f"{pin} does not reach the bottom"
    # No pin shape is also reported as an obstruction.
    obs = text[text.index("  OBS") :]
    for _, rects in pins.values():
        for r in rects:
            assert (
                "RECT {:.3f} {:.3f} {:.3f} {:.3f} ;".format(*(v / 1000 for v in r))
                not in obs
            )


def test_klayout_reads_the_lef(tmp_path):
    kdb = pytest.importorskip("klayout.db")
    spec = BromSpec(16, 2, ways=4)
    c = macro_circuit(spec, words_for(spec))
    top = build_macro(c, lib=gdspy.GdsLibrary(unit=1e-9, precision=1e-10))
    path = tmp_path / "macro.lef"
    path.write_text(macro_lef(c, top))
    layout = kdb.Layout()
    layout.read(str(path))
    cell = layout.cell(c.name)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    assert (cell.bbox().width(), cell.bbox().height()) == (x1 - x0, y1 - y0)
    layers = {layout.get_info(i).name for i in layout.layer_indexes()}
    assert {"M5.PIN", "M1.OBS", "M4.OBS", "M5.OBS"} <= layers


def test_placed_gds_lands_on_the_lef_footprint(tmp_path):
    """A host's DEF places the LEF; its GDS assembly (KLayout here, as in the
    L-Unit flow) must put the macro's geometry on that footprint. The GDS
    boundary starts below y = 0, so FOREIGN's sign matters."""
    kdb = pytest.importorskip("klayout.db")
    spec = BromSpec(4, 1)
    c = macro_circuit(spec, words_for(spec))
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = build_macro(c, lib=lib)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    assert y0 < 0
    (tmp_path / "macro.lef").write_text(macro_lef(c, top))
    lib.write_gds(str(tmp_path / "macro.gds"))
    at = (10000, 20000)
    (tmp_path / "host.def").write_text(
        "VERSION 5.8 ;\nDESIGN host ;\nUNITS DISTANCE MICRONS 1000 ;\n"
        f"DIEAREA ( 0 0 ) ( 200000 200000 ) ;\nCOMPONENTS 1 ;\n"
        f"- u0 {c.name} + FIXED ( {at[0]} {at[1]} ) N ;\nEND COMPONENTS\n"
        "END DESIGN\n"
    )
    options = kdb.LoadLayoutOptions()
    options.lefdef_config.lef_files = [str(tmp_path / "macro.lef")]
    options.lefdef_config.macro_layout_files = [str(tmp_path / "macro.gds")]
    options.lefdef_config.read_lef_with_def = False
    layout = kdb.Layout()
    layout.read(str(tmp_path / "host.def"), options)
    boundary = layout.layer(LAYERS["BOUNDARY"]["layer"], LAYERS["BOUNDARY"]["datatype"])
    placed = layout.top_cell().bbox_per_layer(boundary)
    assert (placed.left, placed.bottom) == at
    assert (placed.width(), placed.height()) == (x1 - x0, y1 - y0)


def test_verilog_rejects_other_words():
    spec = BromSpec(8, 2)
    c = macro_circuit(spec, [0] * 8)
    with pytest.raises(ValueError, match="do not match"):
        macro_verilog(c, spec, [1] * 8)


def test_macro_lef_prebuilt_plan_and_rename(monkeypatch):
    from chipforge_asap7.brom import dense_macro

    spec = BromSpec(16, 2, ways=4)
    c = macro_circuit(spec, words_for(spec))
    top, plan = dense_macro.dense_macro_layout(c)
    expected = macro_lef(c, top)
    renamed_expected = macro_lef(c, top, name="stable_macro_name")

    def fail_layout(_circuit):
        raise AssertionError("macro_lef(plan=...) must not re-invoke dense_macro_layout")

    monkeypatch.setattr(dense_macro, "dense_macro_layout", fail_layout)
    with_plan = macro_lef(c, top, plan=plan)
    assert with_plan == expected
    assert rename_lef_macro(with_plan, c.name, "stable_macro_name") == renamed_expected


def acknowledgments(state):
    """What each completion input stands for, read off the settled circuit."""
    candidates = any(v for n, v in state.items() if n.startswith("C<"))
    return {
        "PRECHN_FAR": state.get("PRECHN", 0),
        "READ_READY": state.get("EVAL", 0),
        "SAMPLE_CLOSED": 1 - state.get("SAMPLE", 0),
        "CANDIDATE_BUSY": int(bool(state.get("EVAL") or candidates)),
    }


def drive(c, mode, spec, steps, seed, watched):
    """Random reads through the switch model: vectors and the `watched` nets
    they settle to.

    Addresses are random, out-of-range codes included when depth is not a
    power of two; so are CLK, RESETN and the phases. Only the orderings the
    switch model needs are kept, since it cannot resolve a crowbar or a race:
    evaluation ends before precharge, acknowledgments follow the circuit
    rather than arriving with the clock, and neither EVAL nor the address
    moves on a PRECHN edge.
    """
    rng = random.Random(seed)
    # Latch controls switch as ideal complements; sizing may move their loads
    # onto a buffered copy of the net, whose complement is then ideal too.
    ideal = () if mode == "phases" else ("PRECHN", "SAMPLE", "REG_M", "REG_S")
    for record in (c.distribution or {}).get("nets", ()):
        if record["net"] in ("PRECHN", "SAMPLE"):
            ideal += (record["receiver_net"],)
    if c.sample_distribution:
        ideal += tuple(bank["enable"] for bank in c.sample_distribution["banks"])
    state, vectors, expected = {}, [], []

    def step(vector):
        nonlocal state
        state = settle(c, vector, state or None, ideal_controls=ideal)
        vectors.append(vector)
        expected.append([state.get(net) for net in watched])

    for _ in range(steps):
        address = rng.randrange(1 << spec.address_bits)
        vector = {f"A[{i}]": address >> i & 1 for i in range(spec.address_bits)}
        if mode == "phases":
            prechn, evaluate, sample = (rng.randrange(2) for _ in range(3))
            if state.get("PRECHN") and state.get("EVAL") and not prechn:
                step({**vectors[-1], "EVAL": 0})
            if state and prechn != state["PRECHN"]:
                # Nothing else moves with a precharge edge: evaluation waits
                # for it, and the pins show what the latches hold while they
                # open or close; the address moves on another step.
                evaluate = 0
                vector = {
                    k: state.get(f"ADDR<{k[2:-1]}>", v) for k, v in vector.items()
                }
            vector.update(PRECHN=prechn, EVAL=evaluate, SAMPLE=sample)
            step(vector)
            continue
        if vectors:
            # PRECHN is internal here, so the address changes on a step of
            # its own, and closed latches see their own value again before
            # they can reopen.
            step({**vectors[-1], **vector})
            if state["PRECHN"]:
                held = {k: state.get(f"ADDR<{k[2:-1]}>", v) for k, v in vector.items()}
                step({**vectors[-1], **held})
            vector = dict(vectors[-1])
        elif mode == "clocked":
            vector.update(acknowledgments({}))
        vector.update(CLK=rng.randrange(2), RESETN=rng.randrange(2))
        step(vector)
        while mode == "clocked" and acknowledgments(state) != {
            k: vectors[-1][k] for k in acknowledgments(state)
        }:
            step({**vectors[-1], **acknowledgments(state)})
    return vectors, expected


@pytest.mark.parametrize(
    "mode,spec,sizing",
    [
        ("phases", BromSpec(32, 2, ways=4), None),
        ("phases", BromSpec(16, 4, ways=2), None),
        ("self_timed", BromSpec(16, 4, ways=2, registered_output=True), None),
        ("phases", BromSpec(64, 4, ways=8), None),
        ("self_timed", BromSpec(64, 4, ways=8, registered_output=True), None),
        ("phases", BromSpec(32, 4, ways=4, banks=2), None),
        ("self_timed", BromSpec(32, 4, ways=4, banks=2, registered_output=True), None),
        # Sizing adds noninverting buffer chains; the model must not change.
        ("phases", BromSpec(64, 4), "sized"),
        pytest.param(
            "clocked", BromSpec(32, 4, ways=4), "wire_rc", marks=pytest.mark.slow
        ),
        # The rising-edge output register sits between the sampling latches
        # and Q. A keeper is left out: the switch model cannot settle its
        # deliberate fight with the selectors.
        ("clocked", BromSpec(12, 3, registered_output=True), None),
        ("self_timed", BromSpec(8, 2, registered_output=True), "sized"),
    ],
)
def test_verilog_model_matches_transistors(mode, spec, sizing, tmp_path, external_tool):
    iverilog = shutil.which("iverilog")
    external_tool(iverilog is not None and shutil.which("vvp"), "iverilog is missing")
    words = words_for(spec)
    c = SIZING[sizing](SHAPES[mode](spec, words))
    assert sizing is None or c.distribution["nets"]
    # Q, and the phases too where the macro makes its own.
    watched = [f"Q[{b}]" for b in range(spec.bits)]
    if mode != "phases":
        watched += ["PRECHN", "EVAL", "SAMPLE"]
    seed = spec.depth * 7 + len(mode)
    vectors, expected = drive(c, mode, spec, 300, seed, watched)
    probes = [net if net.startswith("Q[") else f"dut.{net}" for net in watched]

    scalars = sorted({k for v in vectors for k in v if not k.startswith("A[")})
    bench = [
        "module tb;",
        f"  reg [{spec.address_bits - 1}:0] A;",
        *(f"  reg {name};" for name in scalars),
        f"  wire [{spec.bits - 1}:0] Q;",
        f"  {c.name} dut (.A(A), "
        + ", ".join(f".{n}({n})" for n in scalars)
        + ", .Q(Q));",
        "  initial begin",
    ]
    for vector in vectors:
        address = sum(vector[f"A[{i}]"] << i for i in range(spec.address_bits))
        bench.append(
            f"    A = {address};"
            + "".join(f" {n} = {vector[n]};" for n in scalars)
            + f' #1 $display("S={" %b" * len(probes)}", {", ".join(probes)});'
        )
    bench += ["    $finish;", "  end", "endmodule", ""]
    (tmp_path / "rom.v").write_text(macro_verilog(c, spec, words))
    (tmp_path / "tb.v").write_text("\n".join(bench))
    sim = tmp_path / "tb.vvp"
    subprocess.run(
        [iverilog, "-o", str(sim), str(tmp_path / "tb.v"), str(tmp_path / "rom.v")],
        check=True,
    )
    lines = [
        line.removeprefix("S=").split()
        for line in subprocess.run(
            ["vvp", "-n", str(sim)], check=True, capture_output=True, text=True
        ).stdout.splitlines()
        if line.startswith("S=")
    ]
    assert len(lines) == len(vectors)
    compared = 0
    for step, (model, transistors) in enumerate(zip(lines, expected, strict=True)):
        for net, m, t in zip(watched, model, transistors, strict=True):
            if t is None:
                continue  # never sampled yet in the switch model
            assert m == str(t), f"step {step} {net}: model {m}, transistors {t}"
            compared += 1
    assert compared > len(vectors) * len(watched) // 2
