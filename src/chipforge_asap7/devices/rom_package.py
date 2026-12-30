"""A programmed NOR ROM's deliverables, and the part that programming leaves alone.

Programming only adds V1s at the array's bit sites, so every image of one macro
shape has the same footprint, pins and other shapes.  A flow can therefore
harden against one stable-named abstract and swap each unit's programmed macro
in afterwards.  The fingerprints here let it refuse a macro for which that does
not hold.

V1 is also the periphery's via, so the fingerprint leaves out only the V1s on
data bit sites: a V1 anywhere else, the replica row's included, is frozen.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from ..layout.layers import LAYERS, require_gdspy
from .cli import Option, parse_spec, write_gds
from .rom_bitcell import RomArraySpec, RomBitcellSpec
from .rom_decoder import CLI_DERIVED, RomDecoderSpec, build_rom
from .rom_predecoder import Gate, Placement

__all__ = [
    "PROGRAMMING_LAYERS",
    "frozen_geometry_sha256",
    "main",
    "programming_digest",
    "programming_sites",
    "read_contract",
    "rom_image_name",
    "sites_from_words",
    "spec_from_record",
    "spec_record",
    "write_rom_package",
]

#: The only layer that differs between two images of one macro shape.
PROGRAMMING_LAYERS = ("V1",)

#: Written into each GDS, so one input gives one file byte for byte.
_TIMESTAMP = datetime(2000, 1, 1, tzinfo=UTC)

#: How long `run_lvs` may take: 1024 x 199 needs most of its default half hour.
_LVS_TIMEOUT_S = 4 * 3600

#: The clock protocol of ``control``, for whoever reads the manifest.
_INTERFACE = (
    "CLK high precharges; CLK falling closes the address latches and starts the "
    "read; {output}; RESETN active low; internal replica feedback"
)
_FLOW_THROUGH_INTERFACE = (
    "CLK rising closes the address latches and starts a read that ends itself; "
    "the bitlines precharge between reads; Q holds each word until the next "
    "read's arrives; RESETN active low; internal replica feedback"
)
_SELECTIVE_INTERFACE = (
    "CLK falling closes the address latches, selectively precharges the "
    "addressed column way (prech_delay={prech_delay}), and starts the read; "
    "{output}; CLK high drains the read with prechargers off in standby; "
    "RESETN active low; internal replica feedback"
)
_SELECTIVE_FLOW_THROUGH_INTERFACE = (
    "CLK rising closes the address latches, selectively precharges the "
    "addressed column way (prech_delay={prech_delay}), and starts a read "
    "that ends itself; unselected bitlines remain discharged in standby; "
    "Q holds each word until the next read's arrives; RESETN active low; "
    "internal replica feedback"
)
_SEQUENTIAL_INTERFACE = (
    "Sequential-wordline streaming ROM (no address bus): CLK rising with CE=1 "
    "and REWIND=0 reads the current word and advances the internal walking-1 "
    "wordline/way shift ring; REWIND=1 on CLK rising resets the pointer to "
    "word 0 without reading; bitlines precharge between reads; Q holds each "
    "word until the next read's arrives; RESETN active low; internal replica "
    "feedback"
)
_SELECTIVE_SEQUENTIAL_INTERFACE = (
    "Sequential-wordline streaming ROM (no address bus): CLK rising with CE=1 "
    "and REWIND=0 selectively precharges the active column way "
    "(prech_delay={prech_delay}), reads the current word, and advances the "
    "internal walking-1 wordline/way shift ring; REWIND=1 on CLK rising resets "
    "the pointer to word 0 without reading; unselected bitlines remain "
    "discharged in standby; Q holds each word until the next read's arrives; "
    "RESETN active low; internal replica feedback"
)


def read_contract(spec: RomDecoderSpec) -> dict[str, Any] | None:
    """The read the macro keeps, in the terms of chipforge's
    ``ROMMacroInterface`` (its docs/rom_macro_contract.md); None with neither
    ``register`` nor ``flow_through``, whose output follows the sample latches
    into the next cycle.

    With ``register`` it is a two-phase read: CLK high precharges, CLK falling
    latches A, and Q takes the word just after the next CLK rise, one cycle
    after A launched.  With ``flow_through`` CLK rising latches A and starts the
    read, and Q takes the word before the next rise: one cycle after A
    launched, as the L-Unit sees it, with A held to the rise.

    A ``ce_paced`` macro's record says so (``"ce_paced": true``): its clock
    may be faster than a read, with ``CE`` high only on edges a read interval
    apart, and `write_rom_package` adds each corner's ``read_interval_ps``.
    """
    if spec.flow_through:
        contract, hold = "edge_flow_through", "rise"
    elif spec.register:
        contract, hold = "two_phase", "fall"
    else:
        return None
    out: dict[str, Any] = {
        "contract": contract,
        "latency": 1,
        "addr_hold_edge": hold,
        "reset": {"pin": "RESETN", "active": "low"},
    }
    if spec.chip_enable:
        out["chip_enable"] = {"pin": "CE", "active": "high"}
    if spec.sequential:
        out["sequential"] = True
        out["rewind"] = {"pin": "REWIND", "active": "high"}
    if spec.ce_paced:
        out["ce_paced"] = True
    return out


def sites_from_words(words: Any, spec: RomDecoderSpec) -> list[tuple[int, int]]:
    """The ``(word, bit)`` sites holding a 1 in `words`, a list of unsigned ints."""
    array = spec.array
    if not isinstance(words, list):
        raise TypeError("words must be a JSON array of unsigned integers")
    if len(words) != array.words:
        raise ValueError(f"{len(words)} words for a {array.words}-word ROM")
    for word in words:
        # bool is an int to Python, and never what a ROM image meant.
        if not isinstance(word, int) or isinstance(word, bool):
            raise TypeError(f"word {word!r} is not an integer")
        if not 0 <= word < 1 << array.bits:
            raise ValueError(f"word {word:#x} does not fit in {array.bits} bits")
    return [
        (w, b)
        for w, word in enumerate(words)
        for b in range(array.bits)
        if word >> b & 1
    ]


def programming_digest(programmed: Iterable[tuple[int, int]]) -> str:
    """Twelve hex digits naming a set of programmed sites."""
    sites = sorted({(int(w), int(b)) for w, b in programmed})
    return sha256(json.dumps(sites).encode()).hexdigest()[:12]


def rom_image_name(spec: RomDecoderSpec, programmed: Iterable[tuple[int, int]]) -> str:
    """The macro's name when programmed so: its stable name and contents' digest."""
    return f"{spec.macro_name}_p{programming_digest(programmed)}"


def _site_axes(spec: RomDecoderSpec) -> tuple[frozenset[float], frozenset[float]]:
    """Macro-coordinate X and Y axes of every data bit's programming V1 centre.

    `half.site(word, bit)` separates cleanly into X(word) and Y(bit), so the
    Cartesian product of these two sets is identical to `programming_sites(spec)`
    in O(words + bits) time.
    """
    half = spec.half
    xs = frozenset(
        round(x + half.site(word, 0)[0], 1)
        for x in spec.half_xs
        for word in range(half.words)
    )
    bot_offset = spec.sense_lane.data_phys_offset if spec.sense else 0
    ys_list = [
        round(half.site(0, bit)[1], 1)
        for bit in range(bot_offset, bot_offset + spec.bot_phys_data_bits)
    ]
    if spec.banks == 2:
        top_half = spec.top_half
        y_ref = spec.top_array_y + top_half.height
        ys_list.extend(
            round(y_ref - top_half.site(0, bit)[1], 1)
            for bit in range(spec.top_phys_data_bits)
        )
    return xs, frozenset(ys_list)


def programming_sites(spec: RomDecoderSpec) -> set[tuple[float, float]]:
    """The centre of every data bit's V1 in macro coordinates, programmed or not.

    Not the replica row's: those are programmed in every image.
    """
    xs, ys = _site_axes(spec)
    return {(x, y) for x in xs for y in ys}


def _is_data_v1(
    polygon: Any,
    ox: float,
    oy: float,
    site_xs: frozenset[float],
    site_ys: frozenset[float],
    xref: bool = False,
) -> bool:
    x, y = (polygon.min(axis=0) + polygon.max(axis=0)) / 2
    my = oy - float(y) if xref else float(y) + oy
    return round(float(x) + ox, 1) in site_xs and round(my, 1) in site_ys


def _own_polygons_by_spec(cell: Any) -> dict[tuple[int, int], list[Any]]:
    """Group `cell`'s own polygons (and any path polygons) by ``(layer, datatype)``."""
    by_spec: dict[tuple[int, int], list[Any]] = {}
    for ps in cell.polygons:
        for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes):
            by_spec.setdefault((int(layer), int(dt)), []).append(poly)
    for path in cell.paths:
        for poly, layer, dt in zip(path.polygons, path.layers, path.datatypes):
            by_spec.setdefault((int(layer), int(dt)), []).append(poly)
    return by_spec


def frozen_geometry_sha256(spec: RomDecoderSpec, top: Any) -> str:
    """Hierarchical hash of `top`'s shapes and labels, leaving out programming.

    A V1 centred on a data bit's site (on `top` or its image-named array half
    cells) is programming, and any other shape or label anywhere in the
    hierarchy is frozen.  Cell names are not hashed, and every cell's own
    polygons, labels and child references are canonically sorted and memoized
    so two images of one shape hash identically without flattening bitcell
    arrays.
    """
    via = LAYERS["V1"]["layer"], LAYERS["V1"]["datatype"]
    site_xs, site_ys = _site_axes(spec)
    half_names = {
        f"{top.name}_left",
        f"{top.name}_right",
        f"{top.name}_top_left",
        f"{top.name}_top_right",
    }
    memo: dict[int, bytes] = {}

    def hash_cell(
        cell: Any, filter_offset: tuple[float, float, bool] | None
    ) -> bytes:
        if filter_offset is None:
            cached = memo.get(id(cell))
            if cached is not None:
                return cached

        digest = sha256(b"rom_frozen_hier_v1\0")
        own_polys = _own_polygons_by_spec(cell)
        for layer, polygons in sorted(own_polys.items()):
            # Adding 0.0 turns any -0.0 into 0.0, which differs byte for byte.
            if filter_offset is not None and layer == via:
                ox, oy, xref_f = filter_offset
                kept = [
                    p.round(1) + 0.0
                    for p in polygons
                    if not _is_data_v1(p, ox, oy, site_xs, site_ys, xref_f)
                ]
                if not kept:
                    continue
            else:
                kept = [p.round(1) + 0.0 for p in polygons]
            digest.update(b"P")
            digest.update(repr((layer, len(kept))).encode())
            for blob in sorted(p.tobytes() for p in kept):
                digest.update(blob)

        labels = sorted(
            (
                label.text,
                label.layer,
                label.texttype,
                (
                    round(float(label.position[0]), 1) + 0.0,
                    round(float(label.position[1]), 1) + 0.0,
                ),
            )
            for label in cell.labels
        )
        digest.update(b"L")
        digest.update(repr(labels).encode())

        refs: list[tuple[Any, ...]] = []
        for ref in cell.references:
            ox = round(float(ref.origin[0]), 1) + 0.0
            oy = round(float(ref.origin[1]), 1) + 0.0
            rot = round(float(ref.rotation or 0.0), 3) + 0.0
            mag = round(float(1.0 if ref.magnification is None else ref.magnification), 6) + 0.0
            xref = bool(ref.x_reflection)
            is_array = hasattr(ref, "columns")
            arr_info = (
                (
                    int(ref.columns),
                    int(ref.rows),
                    round(float(ref.spacing[0]), 1) + 0.0,
                    round(float(ref.spacing[1]), 1) + 0.0,
                )
                if is_array
                else None
            )
            child_filter: tuple[float, float, bool] | None = None
            if (
                cell is top
                and not is_array
                and rot == 0.0
                and mag == 1.0
                and (ref.ref_cell.name in half_names or (not spec.lane and not xref))
            ):
                child_filter = (float(ref.origin[0]), float(ref.origin[1]), xref)
            child_hash = hash_cell(ref.ref_cell, child_filter)
            refs.append((child_hash, ox, oy, rot, mag, xref, arr_info))
        refs.sort()
        digest.update(b"R")
        for entry in refs:
            digest.update(entry[0])
            digest.update(repr(entry[1:]).encode())

        out_digest = digest.digest()
        if filter_offset is None:
            memo[id(cell)] = out_digest
        return out_digest

    return hash_cell(top, (0.0, 0.0, False)).hex()


def _strip_data_v1s(
    cell: Any,
    ox: float,
    oy: float,
    site_xs: frozenset[float],
    site_ys: frozenset[float],
    xref: bool = False,
) -> None:
    """Remove programmed data-bit V1 polygons from `cell` in place."""
    via = LAYERS["V1"]["layer"], LAYERS["V1"]["datatype"]
    gdspy = require_gdspy()
    kept = []
    for ps in cell.polygons:
        if len(ps.polygons) == 1:
            if (ps.layers[0], ps.datatypes[0]) == via and _is_data_v1(
                ps.polygons[0], ox, oy, site_xs, site_ys, xref
            ):
                continue
            kept.append(ps)
            continue
        sub = [
            (poly, layer, dt)
            for poly, layer, dt in zip(ps.polygons, ps.layers, ps.datatypes)
            if not (
                (layer, dt) == via
                and _is_data_v1(poly, ox, oy, site_xs, site_ys, xref)
            )
        ]
        if len(sub) == len(ps.polygons):
            kept.append(ps)
        else:
            for poly, layer, dt in sub:
                kept.append(gdspy.Polygon(poly, layer=layer, datatype=dt))
    cell.polygons = kept


def _write_abstract_gds_from_lib(
    spec: RomDecoderSpec, top: Any, lib: Any, name: str, path: Path
) -> None:
    """Derive the unprogrammed abstract GDS directly from the built image `lib`.

    Strips only data-site V1 polygons from the array half cells and renames the
    image-named cells to `name` while preserving `lib.cells` order, avoiding a
    full second `build_rom` pass.
    """
    site_xs, site_ys = _site_axes(spec)
    old_name = top.name
    rename: dict[str, str] = {old_name: name}
    if spec.lane:
        for side, ox in zip(("left", "right"), spec.half_xs):
            old_half = f"{old_name}_{side}"
            half_cell = lib.cells[old_half]
            _strip_data_v1s(half_cell, float(ox), 0.0, site_xs, site_ys)
            rename[old_half] = f"{name}_{side}"
        if spec.banks == 2:
            y_ref = float(spec.top_array_y + spec.top_half.height)
            for side, ox in zip(("left", "right"), spec.half_xs):
                old_half = f"{old_name}_top_{side}"
                half_cell = lib.cells[old_half]
                _strip_data_v1s(
                    half_cell, float(ox), y_ref, site_xs, site_ys, xref=True
                )
                rename[old_half] = f"{name}_top_{side}"
    else:
        for ref in top.references:
            if not hasattr(ref, "columns"):
                _strip_data_v1s(
                    ref.ref_cell,
                    float(ref.origin[0]),
                    float(ref.origin[1]),
                    site_xs,
                    site_ys,
                )
    for old, new in rename.items():
        lib.cells[old].name = new
    lib.cells = {rename.get(key, key): cell for key, cell in lib.cells.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(path), timestamp=_TIMESTAMP)


def _write_abstract(
    spec: RomDecoderSpec,
    top: Any,
    out: Path,
    *,
    lib: Any = None,
    macro_lef: str | None = None,
    write_files: bool = True,
) -> dict[str, Any]:
    """Write the stable-named LEF and GDS, and return the manifest's record.

    The fingerprints come from the image `top`, so that two images whose
    geometry parted ways disagree.  The GDS is the macro with no bits set: it
    depends on nothing but the shape, and a unit's image must replace it.
    """
    from .rom_views import rename_lef_macro, rom_macro_lef

    name = spec.macro_name
    frozen = frozen_geometry_sha256(spec, top)
    lef = (
        rename_lef_macro(macro_lef, top.name, name)
        if macro_lef is not None
        else rom_macro_lef(spec, top, name=name)
    )
    if write_files:
        (out / "abstract.lef").write_text(lef)
        if lib is not None:
            _write_abstract_gds_from_lib(spec, top, lib, name, out / "abstract.gds")
        else:
            write_gds(
                lambda gds_lib: build_rom(spec, (), name=name, lib=gds_lib),
                out / "abstract.gds",
                timestamp=_TIMESTAMP,
            )
    return {
        "cell": name,
        "lef": "abstract.lef",
        "gds": "abstract.gds",
        "lef_sha256": sha256(lef.encode()).hexdigest(),
        "frozen_geometry_sha256": frozen,
        "programming_layers": {
            layer: [LAYERS[layer]["layer"], LAYERS[layer]["datatype"]]
            for layer in PROGRAMMING_LAYERS
        },
    }


def _run_drc(gds: Path, cell: str, out: Path, record: dict[str, Any]) -> bool:
    """Record gdscheck's result; True if it found anything."""
    from ..verification.drc import drc_counts, run_gdscheck

    violations = run_gdscheck(gds, out / "drc", cell_name=cell)
    record["drc"] = dict(drc_counts(violations))
    return bool(violations)


def _run_lvs(
    spec: RomDecoderSpec,
    sites: list[tuple[int, int]],
    cell: str,
    out: Path,
    record: dict[str, Any],
) -> bool:
    """Compare the macro to the CDL written beside it; True if they differ.

    On a copy with its unprogrammed drains labelled, since those labels settle
    ties in the compare but do not belong in a delivered GDS.  KLayout compares
    pins by topology, so a match still has to keep every pin's name, and find
    every label the macro should have and no other.
    """
    from ..verification.lvs import run_lvs
    from ..verification.lvs_engine import extracted_pins, is_gdsbend_report
    from ..verification.lvs_report import summarize_lvsdb
    from ..verification.rom_macro_lvs import floating_drains, label_floating_drains
    from .rom_netlist import rom_macro_pins, rom_macro_ports

    def labelled(lib: Any) -> Any:
        top = build_rom(spec, sites, name=cell, lib=lib)
        label_floating_drains(spec, sites, top)
        return top

    copy = out / "lvs" / "labelled.gds"
    write_gds(labelled, copy)
    try:
        result = run_lvs(
            copy,
            out / record["cdl"],
            out / "lvs",
            cell_name=cell,
            asap7_standard_cell=True,
            tie_bodies=False,
            merge_fin_diffusion=True,
            flat=True,
            timeout=_LVS_TIMEOUT_S,
            engine="auto",
        )
    except subprocess.TimeoutExpired:
        record["lvs"] = "timed_out"
        return True
    summary = summarize_lvsdb(result.report)
    renamed = [p for c in summary["circuits"] for p in c["renamed_pins"]]
    pins = extracted_pins(result)
    if is_gdsbend_report(result.report):
        # Hierarchical gdsbend extraction reports top-cell labels only;
        # subcell internal labels (rom_macro_pins) are not promoted to top pins.
        expected = {
            *rom_macro_ports(spec),
            *(net for net, _ in floating_drains(spec, sites)),
        }
    else:
        expected = {
            *rom_macro_ports(spec),
            *rom_macro_pins(spec),
            *(net for net, _ in floating_drains(spec, sites)),
        }
    missing, extra = sorted(expected - pins), sorted(pins - expected)
    matched = result.matched and not renamed and not missing and not extra
    record["lvs"] = "passed" if matched else "failed"
    record["renamed_pins"] = renamed
    record["missing_pins"] = missing
    record["extra_pins"] = extra
    return not matched


def _resolved_fold(spec: RomDecoderSpec) -> dict[str, int | bool]:
    """The address latches' and controller's rows an address-decoded macro was
    built with, and whether its ``DONE`` timer is stacked, so the manifest's
    spec rebuilds it without a search."""
    if spec.sequential or not (spec.latch and spec.control):
        return {}
    latch_rows, control_rows = spec.latch_fold
    return {
        "latch_rows": latch_rows,
        "control_rows": control_rows,
        "stacked_delay": spec.control_row.stacked_done,
    }


def spec_record(spec: RomDecoderSpec) -> dict[str, Any]:
    """Freeze placement for package replay and independent wire corners."""
    return {
        **asdict(spec),
        "control_inset_cpp": spec.inset_cpp,
        **_resolved_fold(spec),
    }


def spec_from_record(record: dict[str, Any]) -> RomDecoderSpec:
    """Restore the actual placed macro, including resolved geometry choices."""
    attrs = dict(record)
    # In packages, null describes a resolved side-by-side controller.
    # In a new spec, None asks the placer to search for an inset.
    if attrs.get("sequential") and attrs.get("control_inset_cpp") is None:
        attrs["control_inset_cpp"] = 0
    a = dict(attrs.pop("array"))
    cell = RomBitcellSpec(**a.pop("bitcell"))
    attrs["rows"] = tuple(map(tuple, attrs["rows"]))
    for key in (
        "nand_fins",
        "driver_fins",
        "predecoder_nand_fins",
        "predecoder_driver_fins",
    ):
        if attrs.get(key) is not None:
            attrs[key] = tuple(attrs[key])
    if attrs.get("predecoder_placement") is not None:
        attrs["predecoder_placement"] = tuple(
            Placement(
                Gate(p["gate"]["out"], tuple(p["gate"]["ins"])),
                p["pair"],
                p["row"],
                p["column"],
            )
            for p in attrs["predecoder_placement"]
        )
    return RomDecoderSpec(array=RomArraySpec(bitcell=cell, **a), **attrs)


def write_rom_package(
    spec: RomDecoderSpec,
    programmed: Iterable[tuple[int, int]],
    out: Path,
    *,
    drc: bool = False,
    lvs: bool = False,
    timing: Path | None = None,
    write_abstract: bool = True,
    target: dict[str, Any] | None = None,
) -> bool:
    """Write the macro's package to `out`; True if a check it ran failed.

    ``macro.gds``, ``macro.cdl``, ``macro.lef``, ``macro.v``, with ``register``
    or ``flow_through`` ``macro_{tt,ff,ss}.lib``, the abstract and
    ``manifest.json``.  The manifest
    is written before each check runs and after it, so a check that dies leaves
    ``not_run`` behind rather than an older run's result.  `timing` is a report
    from `chipforge_asap7.devices.rom_timing`, of this shape.  Set
    ``write_abstract=False`` when batch-programming additional images against an
    already-written abstract (the manifest still records the abstract metadata
    and fingerprints).  `target` is a clock target, ``{"period_ps": ...,
    "corner": ...}``: the manifest records whether the Liberty that ships meets
    it, and a target it misses fails the run like a check.  A ``ce_paced``
    macro's target may add ``"read_interval_cycles"`` (S, the edges between
    reads; default 1), ``"capture_cycles"`` (C, the edges from a read to the
    one that captures ``Q``) and ``"capture_margin_ps"`` (default 0): it is
    met when the pulse widths fit the period, the read interval fits S
    periods and, with C, clk_q plus the margin fits C periods.  A sequential
    paced macro's may add ``"carry_spacing_cycles"``, the edges from a read
    whose shift carries to the next: the interval of a read that does not
    carry then has to fit S periods, and the carry read's that many.
    """
    from .rom_netlist import rom_macro_ports, write_rom_macro_cdl
    from .rom_timing import load_report
    from .rom_views import (
        CORNERS,
        drawn_pin_columns,
        estimate_timing,
        liberty_timing,
        rom_macro_views,
    )

    if target is not None and not spec.ce_paced:
        for key in (
            "read_interval_cycles",
            "capture_cycles",
            "capture_margin_ps",
            "carry_spacing_cycles",
        ):
            if key in target and not (
                key == "read_interval_cycles" and target[key] == 1
            ):
                raise ValueError(f"a clock target's {key} needs a ce_paced macro")
    if target is not None and "carry_spacing_cycles" in target and not spec.sequential:
        raise ValueError(
            "a clock target's carry_spacing_cycles needs a sequential macro"
        )
    sites = sorted(set(programmed))
    measured = load_report(timing, spec) if timing is not None else {}
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    # Invalidate a prior successful report before writing anything it describes.
    manifest.unlink(missing_ok=True)

    name = rom_image_name(spec, sites)
    built_lib: dict[str, Any] = {}

    def _build_image(lib: Any) -> Any:
        built_lib["lib"] = lib
        return build_rom(spec, sites, name=name, lib=lib)

    top, gds = write_gds(
        _build_image,
        out / "macro.gds",
        timestamp=_TIMESTAMP,
    )
    with (out / "macro.cdl").open("w") as file:
        transistors = write_rom_macro_cdl(spec, sites, name=name, file=file)
    views = rom_macro_views(spec, sites, top, measured)
    for filename, text in views.items():
        (out / filename).write_text(text)
    (x0, y0), (x1, y1) = top.get_bounding_box()
    record: dict[str, Any] = {
        "cell": name,
        "transistors": transistors,
        "gds": gds.name,
        "cdl": "macro.cdl",
        "lef": "macro.lef",
        "verilog": "macro.v",
        "liberty": {
            filename.removesuffix(".lib").removeprefix("macro_"): filename
            for filename in views
            if filename.endswith(".lib")
        },
        "width_nm": float(x1 - x0),
        "height_nm": float(y1 - y0),
        "drc": "not_run",
        "lvs": "not_run",
    }
    output = (
        "Q updates on CLK rising" if spec.register else "Q follows the sample latches"
    )
    if spec.sequential:
        interface = (
            _SELECTIVE_SEQUENTIAL_INTERFACE.format(prech_delay=spec.prech_delay)
            if spec.selective_precharge
            else _SEQUENTIAL_INTERFACE
        )
    elif spec.selective_precharge:
        interface = (
            _SELECTIVE_FLOW_THROUGH_INTERFACE.format(prech_delay=spec.prech_delay)
            if spec.flow_through
            else _SELECTIVE_INTERFACE.format(
                output=output, prech_delay=spec.prech_delay
            )
        )
    else:
        interface = (
            _FLOW_THROUGH_INTERFACE
            if spec.flow_through
            else _INTERFACE.format(output=output)
        )
    if spec.chip_enable and not spec.sequential:
        ce_edge = "rising" if spec.flow_through else "falling"
        ce_clause = (
            f"CE active high (sampled on CLK {ce_edge}; "
            "CE=0 inhibits read and holds Q); RESETN active low"
        )
        if spec.ce_paced:
            ce_clause = ce_clause.replace(
                "CE=0 inhibits read and holds Q",
                "CE=0 inhibits read and holds Q; paced: CE high only on edges a "
                "read interval apart, CLK limited by its pulse widths alone",
            )
        interface = interface.replace("RESETN active low", ce_clause, 1)
    abstract = _write_abstract(
        spec,
        top,
        out,
        lib=built_lib.get("lib"),
        macro_lef=views.get("macro.lef"),
        write_files=write_abstract,
    )
    est = estimate_timing(spec)
    # The CLK limits and Q delay each Liberty ships, from the same estimate the
    # views drew on (its pin columns are the drawn ones) or the measurement.
    shipped = (
        {
            corner: liberty_timing(
                spec,
                corner,
                estimate_timing(spec, drawn_pin_columns(top)),
                measured.get(corner),
            )
            for corner in CORNERS
        }
        if spec.register or spec.flow_through
        else {}
    )

    def _timing_corner(corner: str) -> dict[str, Any]:
        limits = shipped[corner].report() if corner in shipped else {}
        limits.pop("source", None)
        if corner not in measured:
            return {"source": "estimate", **limits}
        m = measured[corner]
        entry: dict[str, Any] = {"source": "spice", **limits, "max_low_ps": m.max_low}
        if m.read_energy_pj is not None:
            entry["read_energy_pj"] = m.read_energy_pj
            entry["fj_per_bit"] = m.fj_per_bit
        if m.leakage_uw is not None:
            entry["leakage_uw"] = m.leakage_uw
        if m.active_power_mw is not None:
            entry["active_power_mw"] = m.active_power_mw
        if spec.chip_enable:
            ce_cap = getattr(m, "ce_cap", getattr(m, "ce_cap_ff", None))
            ce_setup = getattr(m, "ce_setup", getattr(m, "ce_setup_ps", None))
            ce_hold = getattr(m, "ce_hold", getattr(m, "ce_hold_ps", None))
            if ce_cap is not None:
                entry["ce_cap_ff"] = ce_cap
            if ce_setup is not None:
                entry["ce_setup_ps"] = ce_setup
            if ce_hold is not None:
                entry["ce_hold_ps"] = ce_hold
        if spec.sequential:
            rw_cap = getattr(m, "rewind_cap", getattr(m, "rewind_cap_ff", None))
            rw_setup = getattr(m, "rewind_setup", getattr(m, "rewind_setup_ps", None))
            rw_hold = getattr(m, "rewind_hold", getattr(m, "rewind_hold_ps", None))
            if rw_cap is not None:
                entry["rewind_cap_ff"] = rw_cap
            if rw_setup is not None:
                entry["rewind_setup_ps"] = rw_setup
            if rw_hold is not None:
                entry["rewind_hold_ps"] = rw_hold
        return entry

    def _power_corner(corner: str) -> dict[str, Any]:
        m = measured.get(corner)
        if m is not None and m.read_energy_pj is not None:
            return {
                "source": "measured",
                "read_energy_pj": m.read_energy_pj,
                "read_energy_0_pj": m.read_energy_0_pj,
                "read_energy_1_pj": m.read_energy_1_pj,
                "fj_per_bit": m.fj_per_bit,
                "leakage_uw": m.leakage_uw,
                "active_power_mw": m.active_power_mw,
            }
        c_est = est.at(corner)
        return {
            "source": "estimated",
            "read_energy_pj": round(c_est.read_energy_pj, 4),
            "fj_per_bit": round(c_est.read_energy_pj * 1000.0 / spec.array.bits, 4),
            "leakage_uw": round(c_est.leakage_uw, 6),
            "active_power_mw": round(
                c_est.read_energy_pj / c_est.min_period * 1000.0
                + c_est.leakage_uw * 1e-3,
                4,
            ),
        }

    report = {
        "spec": spec_record(spec),
        "top_cell": name,
        "programming": {
            "digest": programming_digest(sites),
            "bits_set": len(sites),
            "bits": spec.array.words * spec.array.bits,
        },
        "pins": list(rom_macro_ports(spec)),
        "controller": "replica_feedback",
        "precharge": "selective" if spec.selective_precharge else "global",
        "registered_output": spec.register or spec.flow_through,
        "layout": "nor_center_lane",
        # A narrow array may draw more straps than asked, for the lane's rows.
        "strap_every": spec.cells.strap_every,
        "interface": interface,
        "read": read_contract(spec),
        "timing_qualified": False,
        "timing": {
            "report_sha256": (
                sha256(timing.read_bytes()).hexdigest() if timing else None
            ),
            "wires": "estimated" if measured else None,
            "corners": {corner: _timing_corner(corner) for corner in CORNERS},
        },
        "power": {
            "corners": {corner: _power_corner(corner) for corner in CORNERS},
        },
        "artifacts": {"macro": record},
        "abstract": abstract,
    }

    if spec.ce_paced:
        report["read"]["read_interval_ps"] = {
            corner: round(limits.read_interval, 2) for corner, limits in shipped.items()
        }
        normal = {
            corner: round(limits.normal_read_interval, 2)
            for corner, limits in shipped.items()
            if limits.normal_read_interval is not None
        }
        if spec.sequential and normal:
            # All but one read in `carry_period` take the shorter interval.
            report["read"]["normal_read_interval_ps"] = normal
            report["read"]["carry_period"] = spec.interleave * spec.mux

    failed = False
    if target is not None:
        corner = target.get("corner", "slow")
        if corner not in shipped:
            raise ValueError(
                f"a clock target needs a Liberty at {corner!r}: needs register "
                "or flow_through"
            )
        limits = shipped[corner]
        period = float(target["period_ps"])
        every = int(target.get("read_interval_cycles", 1))
        carry_every = target.get("carry_spacing_cycles")
        required = (
            limits.period_for(every)
            if carry_every is None
            else limits.period_for(every, carry_spacing_cycles=int(carry_every))
        )
        met = required <= period
        paced: dict[str, Any] = {}
        if spec.ce_paced:
            paced = {
                "read_interval_cycles": every,
                "edge_period_ps": round(limits.edge_period, 2),
                "read_interval_ps": round(limits.read_interval, 2),
            }
            if carry_every is not None:
                paced |= {
                    "carry_spacing_cycles": int(carry_every),
                    "carry_period": spec.interleave * spec.mux,
                    "normal_read_interval_ps": (
                        None
                        if limits.normal_read_interval is None
                        else round(limits.normal_read_interval, 2)
                    ),
                }
            capture = target.get("capture_cycles")
            if capture is not None:
                margin = float(target.get("capture_margin_ps", 0.0))
                capture_slack = int(capture) * period - (limits.clk_q + margin)
                met = met and capture_slack >= 0
                paced |= {
                    "capture_cycles": int(capture),
                    "capture_margin_ps": margin,
                    "capture_slack_ps": round(capture_slack, 2),
                }
        report["target"] = {
            "period_ps": period,
            "corner": corner,
            "required_period_ps": round(required, 2),
            "clk_q_ps": round(limits.clk_q, 2),
            "slack_ps": round(period - required, 2),
            **paced,
            "met": met,
            "source": limits.source,
            **(
                {"calibration": limits.calibration, "extrapolated": limits.extrapolated}
                if limits.calibration
                else {}
            ),
        }
        failed = not met

    def save() -> None:
        manifest.write_text(json.dumps(report, indent=2) + "\n")

    save()
    if drc:
        failed |= _run_drc(gds, name, out, record)
        save()
    if lvs:
        failed |= _run_lvs(spec, sites, name, out, record)
        save()
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    """Package a placeable NOR ROM macro directory from the command line."""
    from dataclasses import replace as dc_replace

    args = parse_spec(
        RomDecoderSpec,
        argv,
        description=__doc__.partition("\n")[0],
        hide=("predecoder_placement",),
        derived=CLI_DERIVED,
        options=(
            Option(
                "package",
                Path | None,
                None,
                "Output package directory (alias for --out).",
            ),
            Option(
                "words",
                Path | None,
                None,
                "JSON array of one integer per word to program.",
            ),
            Option(
                "pattern",
                Literal["none", "all", "checker"],
                "checker",
                "Test programming pattern when --words is omitted.",
            ),
            Option("drc", bool, False, "Run gdscheck DRC on macro.gds."),
            Option("lvs", bool, False, "Run KLayout flat LVS against macro.cdl."),
            Option(
                "timing",
                Path | None,
                None,
                "Characterization timing report JSON for Liberty views.",
            ),
        ),
    )
    out_dir = args.package or args.out
    if out_dir is None:
        print(
            "error: specify an output directory with --package or --out",
            file=sys.stderr,
        )
        raise SystemExit(2)
    spec = dc_replace(args.spec, edge_pins=True)
    if args.words is not None:
        try:
            sites = sites_from_words(json.loads(args.words.read_text()), spec)
        except (OSError, TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
    else:
        every = [
            (w, b) for w in range(spec.array.words) for b in range(spec.array.bits)
        ]
        sites = {
            "none": [],
            "all": every,
            "checker": [(w, b) for w, b in every if (w + b) % 2],
        }[args.pattern]
    failed = write_rom_package(
        spec, sites, out_dir, drc=args.drc, lvs=args.lvs, timing=args.timing
    )
    if failed:
        raise SystemExit("ROM physical checks failed; see manifest.json and reports")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
