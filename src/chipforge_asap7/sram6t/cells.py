"""The ASAP7 academic 6T cell family, read from OpenFinRAM's released bank.

OpenFinRAM keeps the published ASAP7 6T SRAM bank,
``tech/gds/srambank_32b_boundary_2.gds``, in git.  Its cells are the 6T
compiler's: the bitcell ``sram_cell_6t_122`` (108 x 270 nm: BL/BLN on M2
across the cell, WL on M3 up it), the row's dummy and tap, the column caps,
the edge filler and the dummy end row's pieces.  `load_cells` reads them and
refuses a file other than the recorded one.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..layout.transform import edge_boundary, require_gdstk

__all__ = [
    "BITCELL",
    "CAPS",
    "DUMMY",
    "EDGE_FILLER",
    "SOURCE",
    "SOURCE_CELLS",
    "TAP",
    "CellLibrary",
    "default_source",
    "load_cells",
]

SOURCE = "srambank_32b_boundary_2.gds"
#: SHA-256 of OpenFinRAM's ``tech/gds/srambank_32b_boundary_2.gds``.
SOURCE_SHA256 = "32d81f3ab042d0d1d96b779571a44c11b4ec42f03c0449208b75afa9e1d0bdb9"
BITCELL, DUMMY, TAP = "sram_cell_6t_122", "dummy_sram_6t122", "tapcell_sram_6t122"
#: The column caps: even rows, odd rows (drawn mirrored).
CAPS = ("dummy_topbot_v1", "dummy_topbot_v2")
EDGE_FILLER = "FILLER_cgedge"
#: The released cells a column places.
SOURCE_CELLS = (
    BITCELL, DUMMY, TAP, *CAPS, EDGE_FILLER, "dummy_vertical_6t122", "dummy_corner",
    "dummy_corner_v2", "tapcell_dummy_6t122", "FILLER_BLANK_6t122", "dummy_vertical_array_X64",
)  # fmt: skip


def default_source() -> Path:
    """``$OPENFINRAM_ROOT/tech/gds/<SOURCE>``, or OpenFinRAM's beside this repository."""
    root = os.environ.get("OPENFINRAM_ROOT")
    base = (
        Path(root)
        if root
        else Path(__file__).resolve().parents[3].parent / "OpenFinRAM"
    )
    return base / "tech" / "gds" / SOURCE


@dataclass
class CellLibrary:
    """The 6T family in one gdstk library (um), and the columns built into it."""

    library: Any
    cells: dict[str, Any]
    source: Path

    @property
    def bitcell(self) -> Any:
        return self.cells[BITCELL]

    def boundary(self, name: str = BITCELL) -> tuple[float, float, float, float]:
        return edge_boundary(self.cells[name])

    def width(self, name: str = BITCELL) -> float:
        x0, _, x1, _ = self.boundary(name)
        return x1 - x0

    def height(self, name: str = BITCELL) -> float:
        _, y0, _, y1 = self.boundary(name)
        return y1 - y0


def load_cells(source: Path | None = None, *, check_digest: bool = True) -> CellLibrary:
    """Read `SOURCE_CELLS`, with what they reference, into a fresh library."""
    gdstk = require_gdstk()
    path = Path(source) if source is not None else default_source()
    if not path.is_file():
        raise FileNotFoundError(f"no {SOURCE} at {path}: set OPENFINRAM_ROOT")
    if check_digest:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SOURCE_SHA256:
            raise ValueError(
                f"{path} is not the recorded bank ({digest[:12]} vs {SOURCE_SHA256[:12]})"
            )
    found = {cell.name: cell for cell in gdstk.read_gds(str(path), unit=1e-6).cells}
    library = gdstk.Library("sram6t_cells", unit=1e-6, precision=2.5e-10)
    cells: dict[str, Any] = {}
    for name in SOURCE_CELLS:
        if name not in found:
            raise ValueError(f"{path}: no {name}")
        for cell in (found[name], *found[name].dependencies(True)):
            if cell.name not in cells:
                cells[cell.name] = cell
                library.add(cell)
    return CellLibrary(library, cells, path)
