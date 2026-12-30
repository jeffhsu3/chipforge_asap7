"""`asap7-rom --package`: what it writes, what it checks and what images share.

Two images of one shape must differ only in the V1s on their data bit sites,
since a flow hardens against the abstract and swaps each unit's image in.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices.rom_bitcell import RomArraySpec, RomBitcellSpec
from chipforge_asap7.devices.rom_decoder import RomDecoderSpec, build_rom, main
from chipforge_asap7.devices.rom_netlist import rom_macro_ports
from chipforge_asap7.devices.rom_package import (
    frozen_geometry_sha256,
    programming_digest,
    programming_sites,
    rom_image_name,
    sites_from_words,
    write_rom_package,
)
from chipforge_asap7.devices.rom_timing import REPORT_FORMAT, circuit_digest
from chipforge_asap7.layout.layers import LAYERS

WORDS, BITS = 16, 6
V1 = (LAYERS["V1"]["layer"], LAYERS["V1"]["datatype"])
SHAPE = (
    "--sense", "--enable", "--latch", "--sample", "--control", "--register",
    "--edge_pins",
)  # fmt: skip
IMAGE = [(i * 5 + 3) % 2**BITS for i in range(WORDS)]


def _spec(words: int = WORDS, bits: int = BITS) -> RomDecoderSpec:
    return RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=True,
        edge_pins=True,
    )


def _compile(
    tmp_path: Path, name: str, words: list[int], *flags: str, bits: int = BITS
):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(words))
    out = tmp_path / name
    main(
        [
            "--array.words", str(len(words)), "--array.bits", str(bits), *SHAPE,
            "--words", str(path), "--package", str(out), *flags,
        ]
    )  # fmt: skip
    return out, json.loads((out / "manifest.json").read_text())


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("rom_package")
    return (
        _compile(tmp_path, "zero", [0] * WORDS),
        _compile(tmp_path, "image", IMAGE),
        tmp_path,
    )


def _library(path: Path) -> gdspy.GdsLibrary:
    return gdspy.GdsLibrary(infile=str(path))


def _flat(path: Path, cell: str) -> dict[tuple[int, int], set[bytes]]:
    """One written cell's flattened shapes, independent of the fingerprint."""
    polygons = _library(path).cells[cell].get_polygons(by_spec=True)
    return {
        layer: {(p.round(1) + 0.0).tobytes() for p in shapes}
        for layer, shapes in polygons.items()
    }


def _built(sites=()):
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return build_rom(_spec(), list(sites), name="top", lib=library)


def _own(cell) -> tuple:
    """A cell's own shapes, labels and instances, children compared by name."""
    shapes = sorted(
        (layer, datatype, (points.round(1) + 0.0).tobytes())
        for polygon in cell.polygons
        for layer, datatype, points in zip(
            polygon.layers, polygon.datatypes, polygon.polygons
        )
    )
    labels = sorted((x.text, x.layer, tuple(x.position)) for x in cell.labels)
    references = sorted(
        (r.ref_cell.name, tuple(r.origin), r.rotation or 0, bool(r.x_reflection),
         getattr(r, "columns", 1), getattr(r, "rows", 1))
        for r in cell.references
    )  # fmt: skip
    return shapes, labels, references


# ── Words and names ──────────────────────────────────────────────────────────
def test_words_set_their_sites():
    spec = _spec(words=16)
    words = [0] * 16
    words[3], words[15] = 0b101, 0b100000
    assert sites_from_words(words, spec) == [(3, 0), (3, 2), (15, 5)]


@pytest.mark.parametrize(
    "words, error",
    [
        ({"words": []}, "JSON array"),
        ([0] * 15, "15 words for a 16-word"),
        ([0] * 15 + [1 << BITS], "does not fit"),
        ([0] * 15 + [-1], "does not fit"),
        ([0] * 15 + ["1"], "not an integer"),
        ([0] * 15 + [True], "not an integer"),
    ],
)
def test_words_that_are_not_an_image_are_refused(words, error):
    with pytest.raises((TypeError, ValueError), match=error):
        sites_from_words(words, _spec())


def test_the_digest_names_the_contents_alone():
    assert programming_digest([(1, 2), (0, 3)]) == programming_digest(
        [(0, 3), (1, 2), (0, 3)]
    )
    assert programming_digest([(1, 2)]) != programming_digest([(2, 1)])
    spec = _spec()
    assert rom_image_name(spec, [(1, 2)]).startswith(f"{spec.macro_name}_p")


# ── The fingerprint ──────────────────────────────────────────────────────────
def test_the_fingerprint_ignores_programming():
    spec = _spec()
    assert frozen_geometry_sha256(spec, _built()) == frozen_geometry_sha256(
        spec, _built([(0, 0), (7, 5), (8, 2), (15, 5)])
    )


def test_no_frozen_v1_sits_on_a_data_site():
    """Otherwise the fingerprint would miss that V1 going away."""
    polygons = _built().get_polygons(by_spec=True)[V1]
    centres = {
        tuple(((p.min(axis=0) + p.max(axis=0)) / 2).round(1).tolist()) for p in polygons
    }
    assert len(centres) > 16  # The replica row and the periphery.
    assert not centres & programming_sites(_spec())


@pytest.mark.parametrize(
    "layer, box",
    [
        ("V1", (0, 0, 18, 18)),  # A V1 off every site is not programming.
        ("M2", (0, 0, 18, 18)),
    ],
)
def test_the_fingerprint_sees_anything_else(layer, box):
    spec = _spec()
    top = _built()
    before = frozen_geometry_sha256(spec, top)
    x0, y0, x1, y1 = box
    top.add(
        gdspy.Rectangle(
            (x0, y0), (x1, y1),
            layer=LAYERS[layer]["layer"], datatype=LAYERS[layer]["datatype"],
        )
    )  # fmt: skip
    assert frozen_geometry_sha256(spec, top) != before


def test_the_fingerprint_sees_a_label_move():
    spec = _spec()
    top = _built()
    before = frozen_geometry_sha256(spec, top)
    top.labels[0].position = top.labels[0].position + (1, 0)
    assert frozen_geometry_sha256(spec, top) != before


def test_the_fingerprint_sees_the_replica_row():
    """A replica V1 sits on a bit site of its own, and no image may change it."""
    spec = _spec()
    top = _built()
    before = frozen_geometry_sha256(spec, top)
    half = next(r.ref_cell for r in top.references if r.ref_cell.name == "top_left")
    x, y = spec.half.site(0, spec.replica_bit)

    def on_the_site(polygon) -> bool:
        p = polygon.polygons[0]
        centre = (p.min(axis=0) + p.max(axis=0)) / 2
        return polygon.layers[0] == V1[0] and tuple(centre.round(1)) == (
            round(x, 1),
            round(y, 1),
        )

    kept = [polygon for polygon in half.polygons if not on_the_site(polygon)]
    assert len(kept) == len(half.polygons) - 1
    half.polygons = kept
    assert frozen_geometry_sha256(spec, top) != before


# ── Two images, one abstract ─────────────────────────────────────────────────
def test_images_share_an_abstract(images):
    (zero_dir, zero), (image_dir, image), _ = images
    assert zero["top_cell"] != image["top_cell"]
    assert zero["abstract"] == image["abstract"]
    assert zero["abstract"]["programming_layers"] == {"V1": list(V1)}
    for name in ("abstract.lef", "abstract.gds"):
        assert (zero_dir / name).read_bytes() == (image_dir / name).read_bytes()


def test_the_abstract_carries_the_fields_a_swap_compares(images):
    """``cell``, the fingerprints and the layers: core refuses without them."""
    (_, zero), _, _ = images
    assert {
        "cell", "lef", "gds", "lef_sha256", "frozen_geometry_sha256", "programming_layers",
    } == set(zero["abstract"])  # fmt: skip


def test_abstract_views_carry_the_stable_name(images):
    (zero_dir, zero), _, _ = images
    cell = zero["abstract"]["cell"]
    assert cell == _spec().macro_name
    lef = (zero_dir / "abstract.lef").read_text()
    assert f"MACRO {cell}\n" in lef and f"FOREIGN {cell} " in lef
    assert cell in {c.name for c in _library(zero_dir / "abstract.gds").top_level()}
    # The content-named views keep their own name.
    top = zero["top_cell"]
    assert f"MACRO {top}\n" in (zero_dir / "macro.lef").read_text()
    assert top in {c.name for c in _library(zero_dir / "macro.gds").top_level()}
    assert f"module {top} " in (zero_dir / "macro.v").read_text()
    assert f".subckt {top} " in (zero_dir / "macro.cdl").read_text()


def test_images_differ_by_exactly_their_programmed_vias(images):
    (zero_dir, zero), (image_dir, image), _ = images
    empty = _flat(zero_dir / "macro.gds", zero["top_cell"])
    programmed = _flat(image_dir / "macro.gds", image["top_cell"])
    assert empty.keys() == programmed.keys()
    assert [k for k in empty if empty[k] != programmed[k]] == [V1]
    assert not empty[V1] - programmed[V1]
    assert len(programmed[V1] - empty[V1]) == sum(w.bit_count() for w in IMAGE)


def test_the_abstract_is_the_macro_with_no_bits_set(images):
    (zero_dir, zero), _, _ = images
    assert _flat(zero_dir / "abstract.gds", zero["abstract"]["cell"]) == _flat(
        zero_dir / "macro.gds", zero["top_cell"]
    )


def test_images_only_name_apart_what_programming_changes(images):
    """A chip merges every unit's image, so a shared name must be one cell."""
    (zero_dir, _), (image_dir, image), _ = images
    a = _library(zero_dir / "macro.gds").cells
    b = _library(image_dir / "macro.gds").cells
    top = image["top_cell"]
    assert set(b) - set(a) == {top, f"{top}_left", f"{top}_right"}
    for name in a.keys() & b.keys():
        assert _own(a[name]) == _own(b[name]), name


def test_a_different_shape_has_a_different_abstract(images):
    (_, zero), _, tmp_path = images
    _, other = _compile(tmp_path, "narrow", [0] * WORDS, bits=BITS - 2)
    assert other["abstract"]["cell"] != zero["abstract"]["cell"]
    assert (
        other["abstract"]["frozen_geometry_sha256"]
        != zero["abstract"]["frozen_geometry_sha256"]
    )


def test_one_input_gives_one_package_in_any_process(tmp_path):
    """Images are compiled apart, so nothing may follow Python's hash seed."""
    words = tmp_path / "words.json"
    words.write_text(json.dumps(IMAGE))
    outs = []
    for seed in ("1", "2"):
        out = tmp_path / seed
        subprocess.run(
            [
                sys.executable, "-c",
                "from chipforge_asap7.devices.rom_decoder import main; main()",
                "--array.words", str(WORDS), "--array.bits", str(BITS), *SHAPE,
                "--words", str(words), "--package", str(out),
            ],
            env=os.environ | {"PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
        )  # fmt: skip
        outs.append(out)
    names = sorted(p.name for p in outs[0].iterdir())
    assert names == sorted(p.name for p in outs[1].iterdir())
    for name in names:
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes(), name


# ── The manifest ─────────────────────────────────────────────────────────────
def test_the_manifest_describes_the_macro(images):
    _, (out, r), _ = images
    spec = _spec()
    assert r["pins"] == list(rom_macro_ports(spec))
    assert r["timing_qualified"] is False
    assert r["registered_output"] is True
    assert r["read"] == {
        "contract": "two_phase",
        "latency": 1,
        "addr_hold_edge": "fall",
        "reset": {"pin": "RESETN", "active": "low"},
    }
    assert r["spec"]["array"]["words"] == WORDS
    assert r["programming"] == {
        "digest": programming_digest(sites_from_words(IMAGE, spec)),
        "bits_set": sum(w.bit_count() for w in IMAGE),
        "bits": WORDS * BITS,
    }
    macro = r["artifacts"]["macro"]
    assert macro["drc"] == macro["lvs"] == "not_run"
    assert macro["liberty"] == {
        "tt": "macro_tt.lib", "ff": "macro_ff.lib", "ss": "macro_ss.lib",
    }  # fmt: skip
    for key in ("gds", "cdl", "lef", "verilog"):
        assert (out / macro[key]).is_file()
    for filename in macro["liberty"].values():
        assert (out / filename).is_file()
    assert f"{macro['transistors']} transistors" in (out / "macro.cdl").read_text()
    assert macro["width_nm"] > 0 and macro["height_nm"] > 0
    assert (macro["width_nm"], macro["height_nm"]) == pytest.approx(
        tuple(
            float(v) * 1000
            for v in next(
                line.split()[1::2]
                for line in (out / "macro.lef").read_text().splitlines()
                if line.strip().startswith("SIZE")
            )
        )
    )


def test_a_flow_through_macro_reads_on_the_rising_edge(tmp_path):
    path = tmp_path / "words.json"
    path.write_text(json.dumps(IMAGE))
    flags = [f if f != "--register" else "--flow-through" for f in SHAPE]
    main(
        [
            "--array.words", str(WORDS), "--array.bits", str(BITS), *flags,
            "--words", str(path), "--package", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    r = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert r["registered_output"] is True
    assert r["read"] == {
        "contract": "edge_flow_through",
        "latency": 1,
        "addr_hold_edge": "rise",
        "reset": {"pin": "RESETN", "active": "low"},
    }
    assert r["interface"].startswith("CLK rising closes the address latches")
    assert set(r["artifacts"]["macro"]["liberty"]) == {"tt", "ff", "ss"}
    lib = (tmp_path / "out" / "macro_tt.lib").read_text()
    assert "setup_rising" in lib and "hold_rising" in lib
    assert "setup_falling" not in lib


def test_a_latched_macro_has_no_liberty(tmp_path):
    path = tmp_path / "words.json"
    path.write_text(json.dumps(IMAGE))
    flags = [f for f in SHAPE if f != "--register"]
    main(
        [
            "--array.words", str(WORDS), "--array.bits", str(BITS), *flags,
            "--words", str(path), "--package", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    r = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert r["registered_output"] is False
    assert r["read"] is None
    assert r["artifacts"]["macro"]["liberty"] == {}
    assert not list((tmp_path / "out").glob("*.lib"))


def test_a_failed_build_leaves_no_old_manifest(tmp_path, monkeypatch):
    out, _ = _compile(tmp_path, "image", IMAGE)

    def broken(*_args, **_kwargs):
        raise RuntimeError("no netlist")

    monkeypatch.setattr("chipforge_asap7.devices.rom_netlist.write_rom_macro_cdl", broken)
    with pytest.raises(RuntimeError, match="no netlist"):
        _compile(tmp_path, "image", IMAGE)
    assert not (out / "manifest.json").exists()


@pytest.mark.parametrize(
    "flags, error",
    [
        (["--drc"], "--package"),
        (["--lvs"], "--package"),
        (["--package", "x", "--out", "y"], "replaces --out"),
        (["--package", "x", "--cdl", "y"], "replaces --out"),
        (["--package", "x", "--views", "y"], "replaces --out"),
    ],
)
def test_the_command_line_refuses_what_it_cannot_do(flags, error, capsys, tmp_path):
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "--array.words", str(WORDS), "--array.bits", str(BITS), *SHAPE,
                *[str(tmp_path / f) if f in "xy" else f for f in flags],
            ]
        )  # fmt: skip
    assert caught.value.code == 2
    assert error in capsys.readouterr().err


def test_a_words_file_that_cannot_be_read_is_a_usage_error(capsys, tmp_path):
    for path, content in ((tmp_path / "missing.json", None), (tmp_path / "bad", "[0,")):
        if content is not None:
            path.write_text(content)
        with pytest.raises(SystemExit) as caught:
            main(
                [
                    "--array.words", str(WORDS), "--array.bits", str(BITS), *SHAPE,
                    "--words", str(path), "--package", str(tmp_path / "out"),
                ]
            )  # fmt: skip
        assert caught.value.code == 2
    assert not (tmp_path / "out").exists()


def test_one_read_option_packages_a_placeable_macro(tmp_path):
    path = tmp_path / "words.json"
    path.write_text(json.dumps(IMAGE))
    main(
        [
            "--array.words", str(WORDS), "--array.bits", str(BITS),
            "--flow-through", "--words", str(path), "--package", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    spec = manifest["spec"]
    # --flow-through turns on the read path under it, and --package the pins.
    assert all(spec[part] for part in ("sense", "enable", "latch", "sample"))
    assert spec["control"] and spec["edge_pins"]
    assert manifest["read"]["contract"] == "edge_flow_through"


def test_bad_words_are_a_usage_error(capsys, tmp_path):
    path = tmp_path / "words.json"
    path.write_text("[0, 0]")
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "--array.words", str(WORDS), "--array.bits", str(BITS), *SHAPE,
                "--words", str(path), "--package", str(tmp_path / "out"),
            ]
        )  # fmt: skip
    assert caught.value.code == 2
    assert "2 words for a 16-word ROM" in capsys.readouterr().err


# ── The checks ───────────────────────────────────────────────────────────────
def test_the_checks_pass_and_are_recorded(tmp_path, require_klayout, external_tool):
    from chipforge_asap7.verification.drc import find_gdscheck, run_gdscheck

    try:
        find_gdscheck()
        found = True
    except FileNotFoundError:
        found = False
    external_tool(found, "gdscheck is not installed (set GDSCHECK)")
    out, r = _compile(tmp_path, "checked", IMAGE, "--drc", "--lvs")
    macro = r["artifacts"]["macro"]
    assert macro["drc"] == {}
    assert macro["lvs"] == "passed"
    assert macro["renamed_pins"] == macro["missing_pins"] == macro["extra_pins"] == []
    # The labelled copy is only the compare's.
    assert not any(
        label.text.startswith(("AL_F_", "AR_F_"))
        for label in _library(out / "macro.gds").cells[r["top_cell"]].get_labels()
    )
    # A hardened block holds the abstract until its image is swapped in.
    assert not run_gdscheck(
        out / "abstract.gds", tmp_path / "abstract_drc", cell_name=r["abstract"]["cell"]
    )


@pytest.mark.parametrize(
    "bits, strap_every",
    [
        (8, 16),  # M4+M6 sense-lane routing keeps strap_every=16 without extra rows.
        (12, 16),  # The bitlines leave a track for the Q columns.
        (15, 16),  # M4+M6 sense-lane routing keeps strap_every=16 cleanly.
    ],
)
def test_narrow_widths_pass_their_checks(
    bits, strap_every, tmp_path, require_klayout, external_tool
):
    from chipforge_asap7.verification.drc import find_gdscheck

    try:
        find_gdscheck()
        found = True
    except FileNotFoundError:
        found = False
    external_tool(found, "gdscheck is not installed (set GDSCHECK)")
    words = [(i * 5 + 3) % 2**bits for i in range(WORDS)]
    _, r = _compile(tmp_path, "narrow", words, "--drc", "--lvs", bits=bits)
    assert r["strap_every"] == strap_every
    assert r["artifacts"]["macro"]["drc"] == {}
    assert r["artifacts"]["macro"]["lvs"] == "passed"


def test_a_netlist_that_disagrees_fails_the_run(tmp_path, monkeypatch, require_klayout):
    from chipforge_asap7.devices import rom_netlist

    real = rom_netlist.write_rom_macro_cdl

    def missing_a_bit(spec, programmed, *, name, file):
        return real(spec, sorted(programmed)[1:], name=name, file=file)

    monkeypatch.setattr(rom_netlist, "write_rom_macro_cdl", missing_a_bit)
    with pytest.raises(SystemExit) as caught:
        _compile(tmp_path, "bad", IMAGE, "--lvs")
    assert "physical checks failed" in str(caught.value.code)
    r = json.loads((tmp_path / "bad" / "manifest.json").read_text())
    assert r["artifacts"]["macro"]["lvs"] == "failed"


def test_an_lvs_that_times_out_fails_the_run(tmp_path, monkeypatch):
    def out_of_time(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("klayout", 1)

    monkeypatch.setattr("chipforge_asap7.verification.lvs.run_lvs", out_of_time)
    with pytest.raises(SystemExit) as caught:
        _compile(tmp_path, "slow", IMAGE, "--lvs")
    assert "physical checks failed" in str(caught.value.code)
    r = json.loads((tmp_path / "slow" / "manifest.json").read_text())
    assert r["artifacts"]["macro"]["lvs"] == "timed_out"


def test_a_drc_violation_fails_the_run(tmp_path, monkeypatch):
    from chipforge_asap7.verification import drc

    monkeypatch.setattr(
        drc,
        "run_gdscheck",
        lambda *_a, **_k: [drc.DRCViolation("M1.W.1", (0.0, 0.0, 1.0, 1.0))],
    )
    with pytest.raises(SystemExit) as caught:
        _compile(tmp_path, "bad", IMAGE, "--drc")
    assert "physical checks failed" in str(caught.value.code)
    r = json.loads((tmp_path / "bad" / "manifest.json").read_text())
    assert r["artifacts"]["macro"]["drc"] == {"M1.W.1": 1}


@pytest.mark.parametrize(
    "words, bits, register", [(64, 5, False), (16, 4, False), (512, 4, True)]
)
def test_latch_row_vss_strap_clears_the_lanes_vdd_strap(words, bits, register):
    """The two climb past the array's top edge together; 18 nm apart they touched,
    which shorted VDD to VSS."""
    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=register,
        edge_pins=True,
    )
    assert spec.latch_tap_shift >= 1
    gap = spec.latch_strap_xs["VSS"] - spec.sense_lane.strap_xs["VDD"]
    assert abs(gap) >= 54


def test_macro_with_a_moved_latch_tap_is_clean(tmp_path: Path, require_klayout):
    spec = RomDecoderSpec(
        array=RomArraySpec(16, 4),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=False,
        edge_pins=True,
    )
    assert spec.latch_tap_shift >= 1
    sites = [(w, b) for w in range(16) for b in range(4) if (w + b) % 2]
    assert not write_rom_package(spec, sites, tmp_path, drc=True, lvs=True)


def _narrow_band(
    words: int, bits: int, mux: int, fins: int, chip_enable: bool, strap: int, **options
):
    return RomDecoderSpec(
        RomArraySpec(words, bits, RomBitcellSpec(fins=fins), strap_every=strap),
        mux=mux,
        flow_through=True,
        chip_enable=chip_enable,
        edge_pins=True,
        **{"stacked_delay": False, **options},
    )


@pytest.mark.parametrize(
    "words, bits, mux, fins, chip_enable, strap, stacked",
    [
        (128, 64, 2, 1, True, 64, False),
        (64, 4, 1, 1, False, 16, False),
        (16, 6, 1, 2, False, 4, None),
    ],
)
def test_latch_row_vdd_strap_clears_the_lanes_vss_strap(
    words, bits, mux, fins, chip_enable, strap, stacked
):
    """The latch row's VDD strap comes down to the VDD stripe beside the lane's
    VSS strap. Where the latch row and controller ended 18 nm short of it, the
    two touched and shorted VDD to VSS: 128x64 mux 2 with one latch row, 64x4
    with two, and 16x6 with a stacked DONE timer."""
    spec = _narrow_band(words, bits, mux, fins, chip_enable, strap, stacked_delay=stacked)
    assert spec.control_row.stacked_done == (stacked is None)
    assert spec.latch_tap_shift >= 1
    lane = spec.sense_lane.strap_xs
    assert abs(spec.latch_strap_xs["VDD"] - lane["VSS"]) >= 54
    assert abs(spec.latch_strap_xs["VSS"] - lane["VDD"]) >= 54


def test_macro_with_a_latch_vdd_strap_moved_off_the_lanes_vss_strap_is_clean(
    tmp_path: Path, require_klayout
):
    spec = _narrow_band(128, 64, 2, 1, True, 64)
    sites = [(w, b) for w in range(128) for b in range(64) if (w * 5 + b * 3) % 7 < 3]
    assert not write_rom_package(spec, sites, tmp_path, drc=True, lvs=True)


def _timing_report(path: Path, spec: RomDecoderSpec) -> Path:
    corner = {
        "clk_q_rise": [90.0, 100.0, 130.0],
        "clk_q_fall": [80.0, 90.0, 120.0],
        "q_rise_slew": [10.0, 20.0, 50.0],
        "q_fall_slew": [9.0, 19.0, 49.0],
        "setup": -20.0,
        "hold": 30.0,
        "min_low": 150.0,
        "min_high": 60.0,
        "droop": 1.0,
        "max_low": 200000,
        "aborted": 0,
    }
    path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "macro": spec.macro_name,
                "circuit_sha256": circuit_digest(spec),
                "corners": {"typical": corner},
                "failed": {"fast": "did not converge"},
            }
        )
    )
    return path


def _small(words: int = 16, bits: int = 6) -> RomDecoderSpec:
    return RomDecoderSpec(
        array=RomArraySpec(words, bits),
        sense=True,
        enable=True,
        latch=True,
        sample=True,
        control=True,
        register=True,
        edge_pins=True,
    )


def test_package_takes_measured_corners_and_says_which(tmp_path: Path):
    spec = _small()
    report = _timing_report(tmp_path / "timing.json", spec)
    out = tmp_path / "pkg"
    assert not write_rom_package(spec, [], out, timing=report)
    assert "SIMULATED, NOT SIGN-OFF" in (out / "macro_tt.lib").read_text()
    assert "ESTIMATED" in (out / "macro_ff.lib").read_text()
    manifest = json.loads((out / "manifest.json").read_text())
    timing = manifest["timing"]
    assert manifest["timing_qualified"] is False
    # Margin 1.25 on the report: Q's slower arc at 1 fF, the pulse widths, and
    # (with no measured period) their sum; a two-phase read's 50%-duty period
    # is twice its longer pulse.
    assert timing["corners"]["typical"] == {
        "source": "spice",
        "clk_q_ps": 125.0,
        "min_period_ps": 262.5,
        "min_low_ps": 187.5,
        "min_high_ps": 75.0,
        "required_period_ps": 375.0,
        "max_low_ps": 200000,
    }
    assert timing["corners"]["fast"]["source"] == "estimate"
    assert timing["corners"]["fast"]["required_period_ps"] > 0
    assert len(timing["report_sha256"]) == 64


def _clk_limits(lib: str) -> dict[str, float]:
    clk = lib[lib.index("pin(CLK)") :]
    return {
        key: float(re.search(rf"{key} : ([0-9.]+);", clk).group(1))
        for key in ("min_pulse_width_low", "min_pulse_width_high", "min_period")
    }


@pytest.mark.parametrize("flow_through", [False, True])
def test_the_manifest_carries_the_liberty_clock_limits(tmp_path: Path, flow_through):
    spec = (
        replace(_small(), register=False, flow_through=True)
        if flow_through
        else _small()
    )
    assert not write_rom_package(spec, [], tmp_path)
    corners = json.loads((tmp_path / "manifest.json").read_text())["timing"]["corners"]
    for corner, suffix in (("typical", "tt"), ("fast", "ff"), ("slow", "ss")):
        lib = _clk_limits((tmp_path / f"macro_{suffix}.lib").read_text())
        entry = corners[corner]
        assert entry["min_period_ps"] == pytest.approx(lib["min_period"], abs=0.01)
        assert entry["min_low_ps"] == pytest.approx(lib["min_pulse_width_low"], abs=0.01)
        assert entry["min_high_ps"] == pytest.approx(lib["min_pulse_width_high"], abs=0.01)
        assert entry["required_period_ps"] == pytest.approx(
            max(lib["min_period"], 2 * lib["min_pulse_width_low"], 2 * lib["min_pulse_width_high"]),
            abs=0.02,
        )


def test_package_without_a_report_records_no_measurement(tmp_path: Path):
    assert not write_rom_package(_small(), [], tmp_path)
    timing = json.loads((tmp_path / "manifest.json").read_text())["timing"]
    assert timing["report_sha256"] is None
    assert {c["source"] for c in timing["corners"].values()} == {"estimate"}


def test_package_refuses_another_shapes_report(tmp_path: Path):
    report = _timing_report(tmp_path / "timing.json", _small(32, 6))
    with pytest.raises(ValueError, match="measured"):
        write_rom_package(_small(), [], tmp_path / "pkg", timing=report)
    assert not (tmp_path / "pkg" / "manifest.json").exists()


def _argv(*extra: str) -> list[str]:
    return [
        "--array.words", "16", "--array.bits", "6", "--sense", "--enable", "--latch",
        "--sample", "--control", "--edge_pins", *extra,
    ]  # fmt: skip


def test_characterize_needs_the_register(tmp_path: Path, capsys):
    with pytest.raises(SystemExit):
        main(_argv("--characterize", str(tmp_path / "t.json")))
    assert "--register" in capsys.readouterr().err


def test_timing_needs_something_to_apply_to(tmp_path: Path, capsys):
    with pytest.raises(SystemExit):
        main(_argv("--register", "--timing", str(tmp_path / "t.json")))
    assert "--timing is for" in capsys.readouterr().err


# ── Hierarchical fingerprint & fast abstract derivation ──────────────────────
def test_hierarchical_fingerprint_invariants():
    spec = _spec()
    lib_a = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib_a
    top_a = build_rom(spec, [(0, 0), (15, 5)], name="img_alpha", lib=lib_a)

    lib_b = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib_b
    top_b = build_rom(spec, [(1, 2), (7, 4), (8, 0)], name="img_beta", lib=lib_b)

    # Cross-image equality across different top/half names and bit patterns.
    base = frozen_geometry_sha256(spec, top_a)
    assert frozen_geometry_sha256(spec, top_b) == base

    # Adding a data-site V1 directly on top is still ignored as programming.
    sx, sy = spec.half.site(2, 3)
    top_a.add(
        gdspy.Rectangle(
            (sx - 9, sy - 9), (sx + 9, sy + 9), layer=V1[0], datatype=V1[1]
        )
    )
    assert frozen_geometry_sha256(spec, top_a) == base

    # Adding an M2 directly over a data site MUST change the fingerprint.
    m2 = LAYERS["M2"]
    top_m2 = _built([(0, 0)])
    top_m2.add(
        gdspy.Rectangle(
            (sx - 9, sy - 9),
            (sx + 9, sy + 9),
            layer=m2["layer"],
            datatype=m2["datatype"],
        )
    )
    assert frozen_geometry_sha256(spec, top_m2) != base

    # Adding a non-data-site V1 inside a half array cell MUST change it.
    top_half_v1 = _built([(0, 0)])
    half_left = next(
        r.ref_cell for r in top_half_v1.references if r.ref_cell.name == "top_left"
    )
    half_left.add(gdspy.Rectangle((0, 0), (18, 18), layer=V1[0], datatype=V1[1]))
    assert frozen_geometry_sha256(spec, top_half_v1) != base

    # Mutating a shared frozen child cell (bitcell) MUST change it.
    top_bc = _built([(0, 0)])
    half_bc = next(
        r.ref_cell for r in top_bc.references if r.ref_cell.name == "top_left"
    )
    bitcell = next(
        r.ref_cell
        for r in half_bc.references
        if r.ref_cell.name.startswith("rom_bitcell")
    )
    bitcell.add(
        gdspy.Rectangle(
            (0, 0), (10, 10), layer=m2["layer"], datatype=m2["datatype"]
        )
    )
    assert frozen_geometry_sha256(spec, top_bc) != base

    # Moving a label inside a child cell MUST change it.
    top_lbl = _built([(0, 0)])
    half_lbl = next(
        r.ref_cell for r in top_lbl.references if r.ref_cell.name == "top_left"
    )
    half_lbl.labels[0].position = half_lbl.labels[0].position + (1, 0)
    assert frozen_geometry_sha256(spec, top_lbl) != base


def test_derived_abstract_gds_matches_fresh_unprogrammed_build(tmp_path: Path):
    from chipforge_asap7.devices.cli import write_gds
    from chipforge_asap7.devices.rom_package import _TIMESTAMP

    spec = _spec()
    sites = sites_from_words(IMAGE, spec)
    pkg_dir = tmp_path / "pkg"
    assert not write_rom_package(spec, sites, pkg_dir)
    _, fresh = write_gds(
        lambda lib: build_rom(spec, (), name=spec.macro_name, lib=lib),
        tmp_path / "fresh_abstract.gds",
        timestamp=_TIMESTAMP,
    )
    assert (pkg_dir / "abstract.gds").read_bytes() == fresh.read_bytes()


def test_write_rom_package_without_abstract_files(tmp_path: Path):
    spec = _spec()
    sites = sites_from_words(IMAGE, spec)
    full_dir = tmp_path / "full"
    fast_dir = tmp_path / "fast"
    assert not write_rom_package(spec, sites, full_dir, write_abstract=True)
    assert not write_rom_package(spec, sites, fast_dir, write_abstract=False)
    assert (full_dir / "abstract.gds").is_file()
    assert (full_dir / "abstract.lef").is_file()
    assert not (fast_dir / "abstract.gds").exists()
    assert not (fast_dir / "abstract.lef").exists()
    full_m = json.loads((full_dir / "manifest.json").read_text())
    fast_m = json.loads((fast_dir / "manifest.json").read_text())
    assert fast_m["abstract"] == full_m["abstract"]
    assert fast_m["artifacts"]["macro"] == full_m["artifacts"]["macro"]


@pytest.mark.parametrize(("mux", "banks"), [(2, 1), (4, 1), (8, 1), (2, 2), (8, 2)])
def test_mux_package_has_frozen_abstract_and_cli_flag(
    mux: int, banks: int, tmp_path: Path
):
    words, bits = (128 if mux == 8 else 64), 16
    img_a = [((w * 37 + 11) & ((1 << bits) - 1)) for w in range(words)]
    img_b = [((w * 53 + 3) & ((1 << bits) - 1)) for w in range(words)]
    p_a, p_b = tmp_path / "a.json", tmp_path / "b.json"
    p_a.write_text(json.dumps(img_a))
    p_b.write_text(json.dumps(img_b))
    out_a, out_b = tmp_path / f"m{mux}_b{banks}_a", tmp_path / f"m{mux}_b{banks}_b"
    for p_img, out in ((p_a, out_a), (p_b, out_b)):
        main(
            [
                "--array.words", str(words), "--array.bits", str(bits),
                "--mux", str(mux), "--banks", str(banks), "--flow-through",
                "--words", str(p_img), "--package", str(out),
            ]
        )  # fmt: skip
    ma = json.loads((out_a / "manifest.json").read_text())
    mb = json.loads((out_b / "manifest.json").read_text())
    assert ma["spec"]["mux"] == mux
    assert ma["spec"]["banks"] == banks
    assert ma["abstract"]["frozen_geometry_sha256"] == mb["abstract"]["frozen_geometry_sha256"]
    assert ma["abstract"]["lef_sha256"] == mb["abstract"]["lef_sha256"]
    assert (out_a / "abstract.gds").read_bytes() == (out_b / "abstract.gds").read_bytes()


def test_package_forwards_estimated_and_measured_power_into_manifest(tmp_path: Path):
    spec = _small()
    # Without a timing report, all corners carry estimated power metrics.
    est_out = tmp_path / "est_pkg"
    assert not write_rom_package(spec, [], est_out)
    est_m = json.loads((est_out / "manifest.json").read_text())
    for corner in ("typical", "fast", "slow"):
        p = est_m["power"]["corners"][corner]
        assert p["source"] == "estimated"
        assert p["read_energy_pj"] > 0 and p["fj_per_bit"] > 0
        assert p["leakage_uw"] > 0 and p["active_power_mw"] > 0

    # With a measured report containing power data, measured metrics forward cleanly.
    corner_data = {
        "clk_q_rise": [90.0, 100.0, 130.0],
        "clk_q_fall": [80.0, 90.0, 120.0],
        "q_rise_slew": [10.0, 20.0, 50.0],
        "q_fall_slew": [9.0, 19.0, 49.0],
        "setup": -20.0,
        "hold": 30.0,
        "min_low": 150.0,
        "min_high": 60.0,
        "droop": 1.0,
        "max_low": 200000,
        "aborted": 0,
        "read_energy_pj": 0.042,
        "read_energy_0_pj": 0.038,
        "read_energy_1_pj": 0.046,
        "fj_per_bit": 7.0,
        "clk_energy_pj": 0.040,
        "q_rise_energy_fj": [0.35, 0.37, 0.40],
        "q_fall_energy_fj": [0.45, 0.47, 0.48],
        "leakage_uw": 0.015,
        "active_power_mw": 0.200,
        "power_source": "measured",
    }
    report_path = tmp_path / "powered_timing.json"
    report_path.write_text(
        json.dumps(
            {
                "format": REPORT_FORMAT,
                "macro": spec.macro_name,
                "circuit_sha256": circuit_digest(spec),
                "corners": {"typical": corner_data},
                "failed": {},
            }
        )
    )
    meas_out = tmp_path / "meas_pkg"
    assert not write_rom_package(spec, [], meas_out, timing=report_path)
    meas_m = json.loads((meas_out / "manifest.json").read_text())
    assert meas_m["power"]["corners"]["typical"] == {
        "source": "measured",
        "read_energy_pj": 0.042,
        "read_energy_0_pj": 0.038,
        "read_energy_1_pj": 0.046,
        "fj_per_bit": 7.0,
        "leakage_uw": 0.015,
        "active_power_mw": 0.2,
    }
    assert meas_m["power"]["corners"]["fast"]["source"] == "estimated"
    assert meas_m["timing"]["corners"]["typical"]["read_energy_pj"] == 0.042
    assert meas_m["timing"]["corners"]["typical"]["leakage_uw"] == 0.015
    tt_lib = (meas_out / "macro_tt.lib").read_text()
    assert "power_lut_template (rom_q_power)" in tt_lib
    assert "cell_leakage_power : 15.000;" in tt_lib


# ── Selective precharge packaging ────────────────────────────────────────────
@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks", "flow_through", "prech_delay", "expected_pd"),
    [
        (64, 16, 2, 2, True, None, 6),
        (128, 16, 8, 2, True, 10, 10),
        (64, 16, 2, 2, False, 8, 8),
    ],
    ids=["64x16_m2_b2_ft_auto", "128x16_m8_b2_ft_pd10", "64x16_m2_b2_reg_pd8"],
)
def test_selective_precharge_package_cli_manifest_and_abstract(
    words: int,
    bits: int,
    mux: int,
    banks: int,
    flow_through: bool,
    prech_delay: int | None,
    expected_pd: int,
    tmp_path: Path,
):
    img_a = [((w * 37 + 11) & ((1 << bits) - 1)) for w in range(words)]
    img_b = [((w * 53 + 3) & ((1 << bits) - 1)) for w in range(words)]
    p_a, p_b = tmp_path / "a.json", tmp_path / "b.json"
    p_a.write_text(json.dumps(img_a))
    p_b.write_text(json.dumps(img_b))
    mode_flag = "--flow-through" if flow_through else "--register"
    pd_flags = ["--prech-delay", str(prech_delay)] if prech_delay is not None else []
    out_a, out_b = tmp_path / "pkg_a", tmp_path / "pkg_b"
    for p_img, out in ((p_a, out_a), (p_b, out_b)):
        main(
            [
                "--array.words", str(words), "--array.bits", str(bits),
                "--mux", str(mux), "--banks", str(banks), mode_flag,
                "--selective-precharge", *pd_flags,
                "--words", str(p_img), "--package", str(out),
            ]
        )  # fmt: skip
    ma = json.loads((out_a / "manifest.json").read_text())
    mb = json.loads((out_b / "manifest.json").read_text())
    assert ma["precharge"] == "selective"
    assert ma["spec"]["selective_precharge"] is True
    assert ma["spec"]["prech_delay"] == expected_pd
    assert f"prech_delay={expected_pd}" in ma["interface"]
    assert "selectively precharges" in ma["interface"]
    assert f"_sp{expected_pd}" in ma["abstract"]["cell"]
    assert f"_sp{expected_pd}" in ma["top_cell"]
    assert (
        ma["abstract"]["frozen_geometry_sha256"]
        == mb["abstract"]["frozen_geometry_sha256"]
    )
    assert ma["abstract"]["lef_sha256"] == mb["abstract"]["lef_sha256"]
    assert (out_a / "abstract.gds").read_bytes() == (out_b / "abstract.gds").read_bytes()
    assert ma["read"]["contract"] == (
        "edge_flow_through" if flow_through else "two_phase"
    )
    assert set(ma["artifacts"]["macro"]["liberty"]) == {"tt", "ff", "ss"}
    for lib_name in ("macro_tt.lib", "macro_ff.lib", "macro_ss.lib"):
        assert (out_a / lib_name).is_file()
    verilog = (out_a / "macro.v").read_text()
    assert f"selective-precharge (mux={mux}, prech_delay={expected_pd})" in verilog
    assert ma["power"]["corners"]["typical"]["source"] == "estimated"
    assert ma["power"]["corners"]["typical"]["read_energy_pj"] > 0


def test_global_precharge_manifest_keeps_global_mode_and_interface(images):
    _, (_, r), _ = images
    assert r["precharge"] == "global"
    assert r["spec"]["selective_precharge"] is False
    assert r["spec"]["prech_delay"] is None
    assert r["interface"].startswith("CLK high precharges;")


def test_selective_precharge_package_drc_lvs_and_derived_abstract(
    tmp_path: Path, require_klayout, external_tool
):
    from chipforge_asap7.devices.cli import write_gds
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_package import _TIMESTAMP
    from chipforge_asap7.verification.drc import find_gdscheck

    try:
        find_gdscheck()
        found = True
    except FileNotFoundError:
        found = False
    external_tool(found, "gdscheck is not installed (set GDSCHECK)")

    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
    )
    sites = [(w, b) for w in range(64) for b in range(16) if (w * 3 + b) % 5 == 0]
    pkg_dir = tmp_path / "sp_pkg"
    assert not write_rom_package(spec, sites, pkg_dir, drc=True, lvs=True)
    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    macro = manifest["artifacts"]["macro"]
    assert macro["drc"] == {}
    assert macro["lvs"] == "passed"
    assert macro["renamed_pins"] == macro["missing_pins"] == macro["extra_pins"] == []
    _, fresh = write_gds(
        lambda lib: build_rom(spec, (), name=spec.macro_name, lib=lib),
        tmp_path / "fresh_abstract.gds",
        timestamp=_TIMESTAMP,
    )
    assert (pkg_dir / "abstract.gds").read_bytes() == fresh.read_bytes()


@pytest.mark.parametrize(
    ("extra_flags", "error"),
    [
        (["--selective-precharge"], "mux > 1"),
        (["--mux", "2", "--selective-precharge", "--prech-delay", "5"], "even integer >= 2"),
    ],
    ids=["mux1_rejected", "odd_prech_delay_rejected"],
)
def test_selective_precharge_cli_validation(
    extra_flags: list[str], error: str, capsys, tmp_path: Path
):
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "--array.words", "64", "--array.bits", "16", "--flow-through",
                *extra_flags, "--package", str(tmp_path / "out"),
            ]
        )  # fmt: skip
    assert caught.value.code == 2
    assert error in capsys.readouterr().err


# ── Phase 4: Synchronous CE & m5_mesh Packaging ──────────────────────────────
@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "register"])
def test_chip_enable_and_m5_mesh_package_cli_manifest_and_abstract(
    flow_through: bool, tmp_path: Path
):
    from chipforge_asap7.devices.rom_package import main as pkg_main
    from chipforge_asap7.devices.rom_package import read_contract

    words, bits = 64, 16
    img_a = [((w * 37 + 11) & ((1 << bits) - 1)) for w in range(words)]
    img_b = [((w * 53 + 3) & ((1 << bits) - 1)) for w in range(words)]
    p_a, p_b = tmp_path / "a.json", tmp_path / "b.json"
    p_a.write_text(json.dumps(img_a))
    p_b.write_text(json.dumps(img_b))
    mode_flag = "--flow-through" if flow_through else "--register"
    out_a, out_b = tmp_path / "ce_mesh_a", tmp_path / "ce_mesh_b"

    # Compile image A via asap7-rom CLI (`rom_decoder.main`) and image B via `rom_package.main`.
    main(
        [
            "--array.words", str(words), "--array.bits", str(bits),
            "--mux", "2", "--banks", "2", mode_flag,
            "--selective-precharge", "--chip-enable", "--m5-mesh",
            "--m5-mesh-pitch-um", "8.0",
            "--words", str(p_a), "--package", str(out_a),
        ]
    )  # fmt: skip
    rc = pkg_main(
        [
            "--array.words", str(words), "--array.bits", str(bits),
            "--mux", "2", "--banks", "2", mode_flag,
            "--selective-precharge", "--chip-enable", "--m5-mesh",
            "--m5-mesh-pitch-um", "8.0",
            "--words", str(p_b), "--package", str(out_b),
        ]
    )  # fmt: skip
    assert rc == 0

    ma = json.loads((out_a / "manifest.json").read_text())
    mb = json.loads((out_b / "manifest.json").read_text())
    expected_edge = "rise" if flow_through else "fall"
    expected_contract = "edge_flow_through" if flow_through else "two_phase"
    assert ma["read"] == {
        "contract": expected_contract,
        "latency": 1,
        "addr_hold_edge": expected_edge,
        "reset": {"pin": "RESETN", "active": "low"},
        "chip_enable": {"pin": "CE", "active": "high"},
    }
    assert ma["spec"]["chip_enable"] is True
    assert ma["spec"]["m5_mesh"] is True
    assert ma["spec"]["m5_mesh_pitch_um"] == 8.0
    assert "CE" in ma["pins"]
    assert "_ce" in ma["abstract"]["cell"] and "_mesh" in ma["abstract"]["cell"]
    assert "CE active high" in ma["interface"]
    assert (
        "sampled on CLK rising" if flow_through else "sampled on CLK falling"
    ) in ma["interface"]

    # Without chip_enable, read_contract omits "chip_enable".
    plain_spec = _spec()
    plain_read = read_contract(plain_spec)
    assert plain_read is not None and "chip_enable" not in plain_read

    # Two distinct programmed images share identical frozen geometry and abstract views.
    assert ma["top_cell"] != mb["top_cell"]
    assert ma["abstract"] == mb["abstract"]
    assert (out_a / "abstract.gds").read_bytes() == (out_b / "abstract.gds").read_bytes()
    assert (out_a / "abstract.lef").read_bytes() == (out_b / "abstract.lef").read_bytes()


def test_chip_enable_m5_mesh_package_drc_lvs_and_derived_abstract(
    tmp_path: Path, require_klayout, external_tool
):
    from chipforge_asap7.devices.cli import write_gds
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_package import _TIMESTAMP
    from chipforge_asap7.verification.drc import find_gdscheck, run_gdscheck

    try:
        find_gdscheck()
        found = True
    except FileNotFoundError:
        found = False
    external_tool(found, "gdscheck is not installed (set GDSCHECK)")

    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    sites = [(w, b) for w in range(64) for b in range(16) if (w * 3 + b) % 5 == 0]
    pkg_dir = tmp_path / "ce_mesh_pkg"
    assert not write_rom_package(spec, sites, pkg_dir, drc=True, lvs=True)
    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    macro = manifest["artifacts"]["macro"]
    assert macro["drc"] == {}
    assert macro["lvs"] == "passed"
    assert macro["renamed_pins"] == macro["missing_pins"] == macro["extra_pins"] == []
    assert manifest["read"]["chip_enable"] == {"pin": "CE", "active": "high"}
    assert manifest["spec"]["chip_enable"] is True
    assert manifest["spec"]["m5_mesh"] is True

    _, fresh = write_gds(
        lambda lib: build_rom(spec, (), name=spec.macro_name, lib=lib),
        tmp_path / "fresh_abstract.gds",
        timestamp=_TIMESTAMP,
    )
    assert (pkg_dir / "abstract.gds").read_bytes() == fresh.read_bytes()
    assert not run_gdscheck(
        pkg_dir / "abstract.gds",
        tmp_path / "abstract_drc",
        cell_name=manifest["abstract"]["cell"],
    )


def _find_osdi() -> Path:
    rel = Path("build/brom_timing/model/BSIMCMG107.osdi")
    local = Path(__file__).resolve().parents[1] / rel
    if local.is_file():
        return local
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        shared = Path(common).resolve().parent / rel
        if shared.is_file():
            return shared
    except (OSError, subprocess.CalledProcessError):
        pass
    return local


def test_spice_measured_chip_enable_package_liberty_and_opensta(
    tmp_path: Path, external_tool
):
    """End-to-end BSIM-CMG SPICE ``characterize`` (``ce_cap``, ``ce_setup``, ``ce_hold``,
    ``measure_energy``, ``measure_leakage``) -> ``write_rom_package(..., timing=...)``
    on ``64x16 f1 M=2 b=2`` (``chip_enable=True, selective_precharge=True, m5_mesh=True``)
    emits SPICE-measured ``setup_rising``/``hold_rising`` on ``pin(CE)`` and passes OpenSTA."""
    import math
    import shutil

    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_timing import (
        CORNERS as TIMING_CORNERS,
    )
    from chipforge_asap7.devices.rom_timing import (
        characterize,
        load_report,
        measure_energy,
    )
    from chipforge_asap7.devices.rom_views import _guarded

    sta = shutil.which("sta")
    ngspice = shutil.which("ngspice")
    osdi = _find_osdi()
    try:
        has_model = TIMING_CORNERS["typical"].model_card().is_file()
    except FileNotFoundError:
        has_model = False
    external_tool(sta is not None, "OpenSTA is not installed")
    external_tool(ngspice is not None, "ngspice is not installed")
    external_tool(osdi.is_file(), "BSIMCMG107.osdi is not built")
    external_tool(has_model, "ASAP7 model card not found")

    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=True,
        edge_pins=True,
        selective_precharge=True,
        chip_enable=True,
        m5_mesh=True,
    )
    rep = characterize(
        spec,
        ("typical",),
        osdi,
        tmp_path / "char",
        jobs=16,
        resolution=60.0,
    )
    assert not rep["failed"], rep["failed"]
    rep_path = tmp_path / "timing_ce.json"
    rep_path.write_text(json.dumps(rep, indent=2))
    mc = load_report(rep_path, spec)["typical"]
    assert mc.ce_cap is not None and math.isfinite(mc.ce_cap) and mc.ce_cap > 0
    assert mc.ce_setup is not None and math.isfinite(mc.ce_setup)
    assert mc.ce_hold is not None and math.isfinite(mc.ce_hold)
    assert mc.read_energy_pj is not None and mc.read_energy_pj > 0
    assert mc.leakage_uw is not None and mc.leakage_uw > 0

    e_dis = measure_energy(
        spec,
        TIMING_CORNERS["typical"],
        osdi,
        tmp_path / "dis_energy",
        low=800.0,
        high=800.0,
        loads_ff=(1.0,),
        jobs=4,
        enabled=False,
    )
    assert e_dis.read_energy_pj < 0.05 * mc.read_energy_pj

    words = [((w * 257 + 43) & 0xFFFF) for w in range(64)]
    pkg_dir = tmp_path / "pkg_ce_spice"
    assert not write_rom_package(
        spec, sites_from_words(words, spec), pkg_dir, timing=rep_path
    )
    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    assert manifest["read"]["chip_enable"] == {"pin": "CE", "active": "high"}
    tc = manifest["timing"]["corners"]["typical"]
    assert tc["source"] == "spice"
    assert tc["ce_cap_ff"] == mc.ce_cap
    assert tc["ce_setup_ps"] == mc.ce_setup
    assert tc["ce_hold_ps"] == mc.ce_hold

    tt_lib = (pkg_dir / "macro_tt.lib").read_text()
    expected_ce_block = (
        "    pin(CE) {\n      direction : input;\n"
        f"      capacitance : {mc.ce_cap:.3f};\n"
        '      timing() {\n        related_pin : "CLK";\n'
        "        timing_type : setup_rising;\n"
        f'        rise_constraint (scalar) {{ values ("{_guarded(mc.ce_setup):.2f}"); }}\n'
        f'        fall_constraint (scalar) {{ values ("{_guarded(mc.ce_setup):.2f}"); }}\n'
        "      }\n"
        '      timing() {\n        related_pin : "CLK";\n'
        "        timing_type : hold_rising;\n"
        f'        rise_constraint (scalar) {{ values ("{_guarded(mc.ce_hold):.2f}"); }}\n'
        f'        fall_constraint (scalar) {{ values ("{_guarded(mc.ce_hold):.2f}"); }}\n'
        "      }\n"
        "    }\n"
    )
    assert expected_ce_block in tt_lib
    assert "Power/energy measured in BSIM-CMG SPICE" in tt_lib

    top_cell = manifest["top_cell"]
    (tmp_path / "top.v").write_text(
        "module top(input clk, input rn, input ce, input [5:0] a, output [15:0] q);\n"
        f"  {top_cell} u (.A(a), .CLK(clk), .RESETN(rn), .CE(ce), .Q(q));\nendmodule\n"
    )
    sta_script = tmp_path / "sta_ce.tcl"
    sta_script.write_text(
        f"read_liberty {pkg_dir / 'macro_tt.lib'}\n"
        f"read_verilog {tmp_path / 'top.v'}\n"
        "link_design top\n"
        "create_clock -name c -period 2000 [get_ports clk]\n"
        "set_input_delay 20 -clock c [get_ports a]\n"
        "set_input_delay 20 -clock c [get_ports ce]\n"
        "set_output_delay 20 -clock c [get_ports q]\n"
        "report_checks -to [get_ports q[0]] -format short\n"
        "report_checks -from [get_ports a[0]] -format short\n"
        "report_checks -from [get_ports ce] -format short\n"
        "report_check_types -min_period -verbose\n"
        "set_power_activity -input -activity 0.5\n"
        "report_power\n"
    )
    sta_res = subprocess.run(
        [sta, "-no_init", "-exit", str(sta_script)],
        capture_output=True,
        text=True,
        check=True,
    )
    sta_out = sta_res.stdout + sta_res.stderr
    assert "Warning" not in sta_out and "Error" not in sta_out, sta_out
    assert "Endpoint: q[0]" in sta_out
    assert "Startpoint: a[0]" in sta_out
    assert "Startpoint: ce" in sta_out


# ── Wave 2C: Row-0 Replica _site_axes + periph_vt & skew_sense Packaging ─────
@pytest.mark.parametrize(
    ("words", "bits", "mux", "banks"),
    [(16, 6, 1, 1), (64, 16, 2, 2), (128, 16, 8, 2)],
    ids=["16x6_m1_b1", "64x16_m2_b2", "128x16_m8_b2"],
)
def test_row0_replica_site_axes_preserves_replica_v1s_and_exact_swap_delta(
    words: int, bits: int, mux: int, banks: int, tmp_path: Path
):
    from chipforge_asap7.devices.cli import write_gds
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_package import _TIMESTAMP

    spec = RomDecoderSpec(
        array=RomArraySpec(words, bits, RomBitcellSpec(fins=1 if mux > 1 else 2)),
        mux=mux,
        banks=banks,
        flow_through=True,
        edge_pins=True,
    )
    assert spec.replica_bit == spec.bot_phys_data_bits
    assert spec.sense_lane.data_phys_offset == 0

    # Replica bit Y coordinate must NOT appear in programming_sites(spec).
    rep_y = round(spec.half.site(0, spec.replica_bit)[1], 1)
    sites_coords = programming_sites(spec)
    assert all(y != rep_y for _, y in sites_coords)
    assert len(sites_coords) == words * bits

    # Programmed macro vs abstract GDS differs by EXACTLY len(sites) V1s
    # (preserving all wl_words replica V1s at physical bit spec.replica_bit).
    prog_sites = [(w, b) for w in range(words) for b in range(bits) if (w * 3 + b) % 7 == 0]
    pkg_dir = tmp_path / "pkg"
    assert not write_rom_package(spec, prog_sites, pkg_dir)
    manifest = json.loads((pkg_dir / "manifest.json").read_text())

    abs_flat = _flat(pkg_dir / "abstract.gds", manifest["abstract"]["cell"])
    prog_flat = _flat(pkg_dir / "macro.gds", manifest["top_cell"])
    assert [k for k in abs_flat if abs_flat[k] != prog_flat[k]] == [V1]
    assert not abs_flat[V1] - prog_flat[V1]
    assert len(prog_flat[V1] - abs_flat[V1]) == len(prog_sites)

    _, fresh = write_gds(
        lambda lib: build_rom(spec, (), name=spec.macro_name, lib=lib),
        tmp_path / "fresh_abstract.gds",
        timestamp=_TIMESTAMP,
    )
    assert (pkg_dir / "abstract.gds").read_bytes() == fresh.read_bytes()


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "two_phase"])
@pytest.mark.parametrize("periph_vt", ["lvt", "slvt"])
def test_periph_vt_and_skew_sense_package_cli_manifest_and_abstract(
    flow_through: bool, periph_vt: str, tmp_path: Path
):
    from chipforge_asap7.devices.rom_package import main as pkg_main

    words, bits = 64, 16
    img_a = [((w * 37 + 11) & ((1 << bits) - 1)) for w in range(words)]
    img_b = [((w * 53 + 3) & ((1 << bits) - 1)) for w in range(words)]
    p_a, p_b = tmp_path / "a.json", tmp_path / "b.json"
    p_a.write_text(json.dumps(img_a))
    p_b.write_text(json.dumps(img_b))
    mode_flags = ["--flow-through"] if flow_through else ["--register", "--keeper"]
    out_a, out_b = tmp_path / "pkg_a", tmp_path / "pkg_b"

    main(
        [
            "--array.words", str(words), "--array.bits", str(bits),
            "--mux", "2", "--banks", "2", *mode_flags,
            "--periph-vt", periph_vt, "--skew-sense",
            "--words", str(p_a), "--package", str(out_a),
        ]
    )  # fmt: skip
    rc = pkg_main(
        [
            "--array.words", str(words), "--array.bits", str(bits),
            "--mux", "2", "--banks", "2", *mode_flags,
            "--periph-vt", periph_vt, "--skew-sense",
            "--words", str(p_b), "--package", str(out_b),
        ]
    )  # fmt: skip
    assert rc == 0

    ma = json.loads((out_a / "manifest.json").read_text())
    mb = json.loads((out_b / "manifest.json").read_text())
    assert ma["spec"]["periph_vt"] == periph_vt
    assert ma["spec"]["skew_sense"] is True
    assert f"_p{periph_vt}_sk" in ma["abstract"]["cell"]
    assert f"_p{periph_vt}_sk" in ma["top_cell"]
    assert ma["read"]["contract"] == (
        "edge_flow_through" if flow_through else "two_phase"
    )
    assert ma["top_cell"] != mb["top_cell"]
    assert ma["abstract"] == mb["abstract"]
    assert (out_a / "abstract.gds").read_bytes() == (out_b / "abstract.gds").read_bytes()
    assert (out_a / "abstract.lef").read_bytes() == (out_b / "abstract.lef").read_bytes()


@pytest.mark.parametrize("flow_through", [True, False], ids=["flow_through", "two_phase"])
def test_periph_vt_lvt_skew_sense_package_drc_lvs_and_derived_abstract(
    flow_through: bool, tmp_path: Path, require_klayout, external_tool
):
    from chipforge_asap7.devices.cli import write_gds
    from chipforge_asap7.devices.rom_bitcell import RomBitcellSpec
    from chipforge_asap7.devices.rom_package import _TIMESTAMP
    from chipforge_asap7.verification.drc import find_gdscheck, run_gdscheck

    try:
        find_gdscheck()
        found = True
    except FileNotFoundError:
        found = False
    external_tool(found, "gdscheck is not installed (set GDSCHECK)")

    spec = RomDecoderSpec(
        array=RomArraySpec(64, 16, RomBitcellSpec(fins=1)),
        mux=2,
        banks=2,
        flow_through=flow_through,
        register=not flow_through,
        keeper=not flow_through,
        edge_pins=True,
        periph_vt="lvt",
        skew_sense=True,
    )
    sites = [(w, b) for w in range(64) for b in range(16) if (w * 3 + b) % 5 == 0]
    pkg_dir = tmp_path / "lvt_sk_pkg"
    assert not write_rom_package(spec, sites, pkg_dir, drc=True, lvs=True)
    manifest = json.loads((pkg_dir / "manifest.json").read_text())
    macro = manifest["artifacts"]["macro"]
    assert macro["drc"] == {}
    assert macro["lvs"] == "passed"
    assert macro["renamed_pins"] == macro["missing_pins"] == macro["extra_pins"] == []
    assert manifest["spec"]["periph_vt"] == "lvt"
    assert manifest["spec"]["skew_sense"] is True

    _, fresh = write_gds(
        lambda lib: build_rom(spec, (), name=spec.macro_name, lib=lib),
        tmp_path / "fresh_abstract.gds",
        timestamp=_TIMESTAMP,
    )
    assert (pkg_dir / "abstract.gds").read_bytes() == fresh.read_bytes()
    assert not run_gdscheck(
        pkg_dir / "abstract.gds",
        tmp_path / "abstract_drc",
        cell_name=manifest["abstract"]["cell"],
    )

