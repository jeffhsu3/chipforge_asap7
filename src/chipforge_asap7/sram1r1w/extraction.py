"""The 1R1W macro's post-layout extraction helper, matching ``sram6t.extraction``.

`extract_macro` runs the open PEX flow (`verification.pex.run_open_pex`) on the
drawn 1R1W macro flattened to one cell: boundary GCUT closure over open column
dummy gate ends (`cut_floating_column_edges`), flattening with only the macro's
top-level pin labels (so merged subcell labels cannot rename one net twice),
KLayout LVS against `periphery.macro_cdl` flattened the same way, KPEX
distributed resistance, and optional FasterCap capacitance.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..sram6t.extraction import (
    FASTERCAP,
    bench_netlist,
    extracted,
    flatten_cdl,
)
from ..verification.pex import PEXResult, run_open_pex
from .periphery import MacroSpec, macro_cdl

__all__ = [
    "bench_netlist",
    "cut_floating_column_edges",
    "extract_macro",
    "extracted",
    "flatten_cdl",
]


def cut_floating_column_edges(src: Path, dst: Path) -> None:
    """Copy `src` to `dst` with GCUT closures over open column dummy gate ends.

    Stacked `col1r1w_*` columns leave deviceless, contactless poly pieces at
    their top and bottom edges that would otherwise short across abutment or
    become spurious column pins under hierarchical/flat extraction; this mirrors
    the closure in ``tests/test_sram1r1w.py::_cut_floating_column_edges``.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(str(src))
    gate, gcut, active, lig = (layout.layer(n, 0) for n in (7, 10, 11, 16))
    edge_band = round(0.075 / layout.dbu)
    for cell in layout.each_cell():
        if cell.name.startswith("col1r1w_"):

            def region(li: int, cell: Any = cell) -> Any:
                return kdb.Region(cell.begin_shapes_rec(li)).merged()

            pieces = region(gate) - region(gcut)
            devices = region(active) + region(lig)
            box = cell.bbox()
            for y0, y1 in (
                (box.bottom, box.bottom + edge_band),
                (box.top - edge_band, box.top),
            ):
                band = kdb.Region(kdb.Box(box.left, y0, box.right, y1))
                for piece in pieces.interacting(band).each():
                    if (kdb.Region(piece) & devices).is_empty():
                        cell.shapes(gcut).insert(piece.bbox())
        elif cell.name.startswith("sram1r1w_stack"):
            cell.shapes(gate).clear()
    layout.write(str(dst))


def extract_macro(
    spec: MacroSpec,
    out: Path,
    *,
    cells: Any = None,
    capacitance: bool = True,
    mesh_area_um2: float = 1.0,
    tolerance: float = 0.1,
    fastercap: Path | None = None,
    threads: int | None = None,
    timeout: float = 86400,
) -> PEXResult:
    """Draw `spec`, close column-edge dummy gates, flatten it and its netlist,
    and run `run_open_pex` into `out`."""
    import gdstk

    from .cells import build_cell_library
    from .macro import build_macro

    cells = build_cell_library() if cells is None else cells
    macro = build_macro(spec, cells)
    name = spec.name
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sram1r1w_cut_", dir=out) as scratch:
        drawn = Path(scratch) / f"{name}_drawn.gds"
        cut = Path(scratch) / f"{name}_cut.gds"
        drawn_lib = gdstk.Library(
            name, unit=cells.library.unit, precision=cells.library.precision
        )
        for dep in [macro.cell, *macro.cell.dependencies(True)]:
            drawn_lib.add(dep)
        drawn_lib.write_gds(str(drawn))
        cut_floating_column_edges(drawn, cut)
        cut_lib = gdstk.read_gds(str(cut), unit=1e-6)
        top = next(c for c in cut_lib.cells if c.name == name)
        flat = top.copy(name, deep_copy=True).flatten()
        for label in list(flat.labels):
            flat.remove(label)
        for label in macro.cell.labels:
            flat.add(
                gdstk.Label(
                    label.text,
                    tuple(label.origin),
                    layer=label.layer,
                    texttype=label.texttype,
                )
            )
    library = gdstk.Library(unit=cells.library.unit, precision=cells.library.precision)
    library.add(flat)
    gds, cdl = out / f"{name}_flat.gds", out / f"{name}_flat.cdl"
    library.write_gds(str(gds))
    cdl.write_text(flatten_cdl(macro_cdl(spec, cells), name))
    solver = fastercap or (FASTERCAP if FASTERCAP.is_file() else None)
    return run_open_pex(
        gds,
        cdl,
        out / "pex",
        cell_name=name,
        asap7_standard_cell=True,
        capacitance=capacitance,
        fastercap=solver,
        fastercap_threads=threads,
        capacitance_mesh_area_um2=mesh_area_um2,
        capacitance_tolerance=tolerance,
        timeout=timeout,
    )
