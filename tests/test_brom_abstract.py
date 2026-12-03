"""Two images of one macro shape share an abstract and differ only in V2/V3."""

import json

import pytest

from chipforge_asap7.brom.__main__ import main
from chipforge_asap7.brom.abstract import abstract_name
from chipforge_asap7.layout.layers import LAYERS

FLAGS = ("--bits", "2", "--self-timed", "--registered-output")


def compile_image(tmp_path, name, words, *flags):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(words))
    out = tmp_path / name
    main([str(path), *FLAGS, *flags, "--out", str(out)])
    return out, json.loads((out / "manifest.json").read_text())


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("brom_abstract")
    return (
        compile_image(tmp_path, "zero", [0, 0, 0, 0]),
        compile_image(tmp_path, "image", [0, 1, 2, 3]),
        tmp_path,
    )


def test_abstract_name_drops_only_the_digest():
    name = "brom_selftimed_64x32_m1_f2_rvt_36dde0f4dae5_dense_posedge_g4_e1"
    assert abstract_name(name) == "brom_selftimed_64x32_m1_f2_rvt_dense_posedge_g4_e1"
    with pytest.raises(ValueError, match="programming digest"):
        abstract_name("brom_selftimed_64x32_m1_f2_rvt_dense")


def test_images_share_an_abstract(images):
    (zero_dir, zero), (image_dir, image), _ = images
    assert zero["top_cell"] != image["top_cell"]
    assert zero["abstract"] == image["abstract"]
    assert (zero_dir / "abstract.lef").read_text() == (
        image_dir / "abstract.lef"
    ).read_text()
    assert zero["abstract"]["programming_layers"] == {"V2": [25, 0], "V3": [35, 0]}


def test_abstract_views_carry_the_stable_name(images):
    (zero_dir, zero), _, _ = images
    kdb = pytest.importorskip("klayout.db")
    cell = zero["abstract"]["cell"]
    assert f"MACRO {cell}\n" in (zero_dir / "abstract.lef").read_text()
    layout = kdb.Layout()
    layout.read(str(zero_dir / "abstract.gds"))
    assert layout.top_cell().name == cell
    # The content-named view keeps its own name.
    assert f"MACRO {zero['top_cell']}\n" in (zero_dir / "macro.lef").read_text()


def test_images_differ_only_in_the_programming_layers(images):
    """Independent of the fingerprint: an XOR of the written GDS files."""
    (zero_dir, _), (image_dir, _), _ = images
    kdb = pytest.importorskip("klayout.db")

    def load(path):
        layout = kdb.Layout()
        layout.read(str(path))
        return layout

    a, b = load(zero_dir / "macro.gds"), load(image_dir / "macro.gds")
    programming = {
        (LAYERS[layer]["layer"], LAYERS[layer]["datatype"]) for layer in ("V2", "V3")
    }
    differing = set()
    for info in {*a.layer_infos(), *b.layer_infos()}:
        key = (info.layer, info.datatype)
        region = [
            kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*key)))
            for layout in (a, b)
        ]
        if not (region[0] ^ region[1]).is_empty():
            differing.add(key)
    assert differing and differing <= programming


def test_a_different_shape_has_a_different_abstract(images):
    (_, zero), _, tmp_path = images
    _, other = compile_image(tmp_path, "fins", [0, 0, 0, 0], "--fins", "1")
    assert other["abstract"]["cell"] != zero["abstract"]["cell"]
    assert (
        other["abstract"]["frozen_geometry_sha256"]
        != zero["abstract"]["frozen_geometry_sha256"]
    )


def test_frozen_geometry_hash_invariants():
    from copy import deepcopy

    gdspy = pytest.importorskip("gdspy")
    from chipforge_asap7.brom import BromSpec, build_macro, self_timed_macro_circuit
    from chipforge_asap7.brom.abstract import frozen_geometry_sha256
    from chipforge_asap7.devices.rowcell import box

    spec = BromSpec(4, 2, registered_output=True)
    top_a = build_macro(self_timed_macro_circuit(spec, [0, 0, 0, 0]))
    top_b = build_macro(self_timed_macro_circuit(spec, [0, 1, 2, 3]))
    base = frozen_geometry_sha256(top_a)
    assert frozen_geometry_sha256(top_b) == base

    # Data-word changes keep frozen_geometry_sha256 identical (with or without spec).
    assert frozen_geometry_sha256(top_a, spec=spec) == base
    assert frozen_geometry_sha256(top_b, spec=spec) == base

    # Adding a data-site V2/V3 inside a data selector array leaves the hash unchanged.
    from chipforge_asap7.brom.abstract import is_data_selector_cell
    from chipforge_asap7.brom.selector import default_selector_plan

    plan = default_selector_plan(spec.fins, spec.vt)
    m2_y = next(y for m, y in plan.tracks if m == "M2")
    m4_y = next(y for m, y in plan.tracks if m == "M4")
    data_via_edit = deepcopy(top_a)
    data_sel = next(
        ref.ref_cell
        for ref in data_via_edit.references
        if is_data_selector_cell(ref.ref_cell.name) is not None
    )
    box(data_sel, "V2", 18, m2_y - 9, 36, m2_y + 9)
    box(data_sel, "V3", 18, m4_y - 12, 36, m4_y + 12)
    assert frozen_geometry_sha256(data_via_edit, spec=spec) == base

    # Negative: periphery V2/V3 edits MUST change frozen_geometry_sha256!
    periph_v2 = deepcopy(top_a)
    box(periph_v2, "V2", 100, 100, 118, 118)
    assert frozen_geometry_sha256(periph_v2) != base
    assert frozen_geometry_sha256(periph_v2, spec=spec) != base

    periph_v3 = deepcopy(top_a)
    box(periph_v3, "V3", 200, 200, 218, 224)
    assert frozen_geometry_sha256(periph_v3) != base
    assert frozen_geometry_sha256(periph_v3, spec=spec) != base

    # Negative: replica selector V2/V3 edits MUST change frozen_geometry_sha256!
    replica_v2 = deepcopy(top_a)
    replica_sel = next(
        ref.ref_cell
        for ref in replica_v2.references
        if ref.ref_cell.name.endswith("_dense_replica")
    )
    box(replica_sel, "V2", 18, m2_y - 9, 36, m2_y + 9)
    assert frozen_geometry_sha256(replica_v2, spec=spec) != base

    # Negative: non-data-site V2 inside a data selector cell MUST change the hash!
    bad_array_v2 = deepcopy(top_a)
    bad_sel = next(
        ref.ref_cell
        for ref in bad_array_v2.references
        if is_data_selector_cell(ref.ref_cell.name) is not None
    )
    box(bad_sel, "V2", 72, m2_y - 9, 90, m2_y + 9)  # x=81 (bitline col, not gate stem)
    assert frozen_geometry_sha256(bad_array_v2, spec=spec) != base

    # Adding a non-programming shape on top or inside a child cell changes the hash.
    extra_top = deepcopy(top_a)
    box(extra_top, "M4", 100, 100, 200, 124)
    assert frozen_geometry_sha256(extra_top) != base

    extra_child = deepcopy(top_a)
    child = extra_child.references[0].ref_cell
    box(child, "M1", 10, 10, 40, 30)
    assert frozen_geometry_sha256(extra_child) != base

    # Moving a label changes the hash.
    moved_label = deepcopy(top_a)
    lbl = moved_label.labels[0]
    moved_label.labels[0] = gdspy.Label(
        lbl.text,
        (lbl.position[0] + 48.0, lbl.position[1]),
        layer=lbl.layer,
        texttype=lbl.texttype,
    )
    assert frozen_geometry_sha256(moved_label) != base


@pytest.mark.parametrize(
    "depth,bits,ways,banks",
    [(64, 4, 8, 1), (32, 4, 4, 2)],
)
def test_mux8_and_dual_bank_differ_only_in_v2_v3(depth, bits, ways, banks, tmp_path):
    kdb = pytest.importorskip("klayout.db")
    mask = (1 << bits) - 1
    zero_words = [0] * depth
    pat_words = [(i * 7 + 3) & mask for i in range(depth)]
    a_dir = tmp_path / "zero"
    b_dir = tmp_path / "pat"
    for out_dir, words in ((a_dir, zero_words), (b_dir, pat_words)):
        wfile = tmp_path / f"{out_dir.name}.json"
        wfile.write_text(json.dumps(words))
        main(
            [
                str(wfile),
                "--bits",
                str(bits),
                "--column-mux",
                str(ways),
                "--banks",
                str(banks),
                "--self-timed",
                "--registered-output",
                "--out",
                str(out_dir),
            ]
        )
    ma = json.loads((a_dir / "manifest.json").read_text())
    mb = json.loads((b_dir / "manifest.json").read_text())
    assert ma["top_cell"] != mb["top_cell"]
    assert ma["abstract"] == mb["abstract"]
    assert (a_dir / "abstract.lef").read_text() == (b_dir / "abstract.lef").read_text()

    def load(path):
        layout = kdb.Layout()
        layout.read(str(path))
        return layout

    la, lb = load(a_dir / "macro.gds"), load(b_dir / "macro.gds")
    programming = {
        (LAYERS[layer]["layer"], LAYERS[layer]["datatype"]) for layer in ("V2", "V3")
    }
    differing = set()
    for info in {*la.layer_infos(), *lb.layer_infos()}:
        key = (info.layer, info.datatype)
        regs = [
            kdb.Region(layout.top_cell().begin_shapes_rec(layout.layer(*key)))
            for layout in (la, lb)
        ]
        if not (regs[0] ^ regs[1]).is_empty():
            differing.add(key)
    assert differing and differing <= programming
