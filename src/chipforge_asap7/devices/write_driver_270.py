"""`WriteDriverSpec`'s fourteen (or twelve unbuffered) transistors on one 297 nm row (162 nm n band, 135 nm p band).

The same circuit -- ``INV1`` makes ``DN`` from ``D``, and with ``buffered_d=True``
(default) local ``INV2`` (``MNIB``/``MPIB``) makes ``DB`` from ``DN`` so ``D`` is
a pure gate input with zero DC contention current; nFET pass gates load
``(DB, DN)`` into a latch with one-fin pFET keepers while write enable is low;
two transmission gates put the latch on ``SA``/``SAN`` while it is high -- in
810 x 297 nm (702 x 297 nm unbuffered) instead of two 297 nm rows, so that it
fits under the sense amplifier in a 4:1 column group (1080 nm).  It was drawn on
a 270 nm row; the extra 27 nm of n band is what M1.S.2's 25 nm from a pad's tip
to the rail costs (the module keeps its name).

Every poly stripe is one gate through both bands (no cut at the seam), so an
nFET and a pFET share a stripe only when they share a gate net.  The nFETs
make three islands and the pFETs four, broken (92 nm, ACTIVE.S.2A) where a
stripe is one band's gate only (``buffered_d=True``, 14 columns)::

    col   0    1    2    3    4    5    6    7    8    9   10   11   12   13
    p     SA   W    .    .    W    VDD  WN   SAN  .    DB   VDD  DN   .    .
    n     DB   W    SA   .    W    VSS  WN   DN   VSS  DB   .    .    WN   SAN
    gate     ~W   W    .    .    WN   W    ~W   D    DN   DN   D    .    W
             (~W: WRENAN, W: WRENA; keepers are the 1-fin WN/W pair)

The keepers' one-fin island and the transmission gate's three fins meet on
column 6 (a jogged ACTIVE).  The breaks double as the seam crossings M1 can
make (a contacted gate's bar stands 27 nm from every column): ``SA`` crosses
over the dummy stripe after column 2, ``W`` over the one before column 4,
``DB`` over stripe 9 (whose LIG joins ``DN``'s two gates under it), and ``DN``
from column 11 over the dummy stripe after column 11.  The rest climbs to M2
and M3; ``WRENA`` and ``WRENAN`` each join their two gates on a short M4 line
inside the cell.  Contacts sit on the via rows nearest the rails (48 nm in from
each), which leaves two M2 tracks a gate bar can reach and two more beside the
via rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from ..layout.rules import M4_PITCH, M4_X_GRID
from .cli import parse_spec, write_gds
from .row import RowBand, RowStack
from .rowcell import (
    CAP,
    HALF,
    HALF_SD,
    PAD,
    draw_frame,
    draw_rails,
    gate_contact,
    island,
    label,
    m4_track,
    square,
    supply_contact,
)
from .rowcell import V3_M3_CAP as M3_PAST_V3
from .write_driver import WRITE_DRIVER_PINS, WriteDriverSpec

__all__ = ["WriteDriver270Spec", "build_write_driver_270", "render_write_driver_270_lvs_schematic"]

#: A 162 nm n band under a 135 nm p band: the via rows stand 48 nm from the
#: rails (a pad's tip 25 nm from the rail, M1.S.2), which a 270 nm row's two
#: 135 nm bands leave no room for six M2 tracks between.
N_BAND, P_BAND = 162, 135
ROW = N_BAND + P_BAND
COLUMNS = 14
COLUMNS_UNBUF = 12
#: M2 tracks: the via rows, one between each and the gate tracks, and the two
#: gate tracks (34 nm under the seam and 2 over it).  The lower middle one
#: stands 25 nm from the via row's 34 nm landings (M2.S.2); the upper one low
#: enough that SA's M1 climbing to it ends 25 nm under W's flag (M1.S.2).
Y_N, Y_77, Y_GATE_LO, Y_GATE_HI, Y_185, Y_P = 48, 92, N_BAND - 34, N_BAND + 2, 200, ROW - 48
#: M4 lines of the two write enables.  Half a nanometre off the cell's grid
#: so that, mirrored on a column IO's half-nanometre fin-grid row, they land
#: on whole nanometres: a router's on-grid patch over one then leaves no
#: half-nanometre step (M4.AUX.3).
Y_M4 = {"WRENA": 29.5, "WRENAN": ROW - 29.5}
#: The control pins are M3 a router lands on from M4 tracks (M4 is
#: right-way and on-grid only): each runs past its own net's M4 line, over
#: rows a block keeps free.
TOP_OF_WRENA = Y_GATE_LO + 67
#: Half a landing that a track passes 18 nm away: 38 nm long, a long edge.
LONG_LANDING_HALF = 19


def col(i: int) -> int:
    return (i + 1) * GATE_PITCH


def gate(i: int) -> int:
    """The stripe between columns `i` and `i + 1`."""
    return col(i) + GATE_PITCH // 2


#: ``(gate index, net, M2 track of its V1)``: every single-stripe contacted gate.
GATES_UNBUF = (
    (0, "WRENAN", Y_GATE_HI),
    (1, "WRENA", Y_GATE_LO),
    (4, "WN", Y_GATE_LO),
    (5, "W", Y_GATE_HI),
    (6, "WRENAN", Y_GATE_LO),
    (7, "D", Y_GATE_HI),
    (9, "D", Y_GATE_HI),
    (10, "WRENA", Y_GATE_LO),
)
#: Buffered cell's single-stripe contacted gates (gates 8 & 9 share a DN LIG strap).
GATES = (
    (0, "WRENAN", Y_GATE_HI),
    (1, "WRENA", Y_GATE_LO),
    (4, "WN", Y_GATE_LO),
    (5, "W", Y_GATE_HI),
    (6, "WRENAN", Y_GATE_LO),
    (7, "D", Y_GATE_HI),
    (10, "D", Y_GATE_HI),
    (12, "WRENA", Y_GATE_HI),
)


#: Buffered WRENA right M3 column: 2 nm left of col 12 (702) so its M4 end
#: stays >= 48 nm (M4.S.4) from SAN's M4 end at col 13 across every M4 x-grid
#: while keeping >= 18 nm M2 corner clearance to WN at col 11 (M2.S.6).
_WRENA_RIGHT_X = 700


def m3_columns(m4: dict[str, float], *, buffered_d: bool = True) -> dict[str, list[tuple[float, float, float]]]:
    """M3 columns, by net (x, y0, y1), for the enables' M4 lines at `m4`; a net's pin is its first."""
    if buffered_d:
        return {
            "SA": [(col(0), 0, Y_P)],  # to the edge: a sense amplifier's SA track above takes it
            "W": [(col(1), Y_N, Y_P)],
            "WRENAN": [(col(2), Y_GATE_HI, m4["WRENAN"]), (gate(6), Y_GATE_LO, m4["WRENAN"])],
            "WRENA": [(col(3), m4["WRENA"], TOP_OF_WRENA), (_WRENA_RIGHT_X, m4["WRENA"], Y_GATE_HI)],
            "WN": [(col(5), Y_N, Y_P), (col(11), Y_N, Y_185)],
            "D": [(col(8), Y_77, Y_P - 1)],
            "SAN": [(col(13), 0, Y_P)],
        }
    return {
        "SA": [(col(0), 0, Y_P)],  # to the edge: a sense amplifier's SA track above takes it
        "W": [(col(1), Y_N, Y_P)],
        "WRENAN": [(col(2), Y_GATE_HI, m4["WRENAN"]), (gate(6), Y_GATE_LO, m4["WRENAN"])],
        "WRENA": [(col(3), m4["WRENA"], TOP_OF_WRENA), (472, m4["WRENA"], Y_GATE_LO)],
        "WN": [(col(5), Y_N, Y_P), (col(10), Y_N, Y_185)],
        "D": [(gate(8), Y_77, Y_P - 1)],
        "SAN": [(col(11), 0, Y_P)],
    }


M3 = m3_columns(Y_M4)
PIN_NETS = ("D", "WRENA", "WRENAN", "SA", "SAN")


@dataclass(frozen=True)
class WriteDriver270Spec:
    """`WriteDriverSpec` (3-fin nFETs and transmission gates, 1-fin keepers) on one 297 nm row.

    Args:
        m4_grid: ``(x, y)``, nm in the cell, of a point on the DRM's absolute
            M4 grid where the cell is placed: a line of the 24 nm vertex grid
            in x (M4.AUX.1) and a track's centre in y, the tracks 48 nm apart
            (M4.AUX.2).  Each enable's line then takes the one track its M3
            reaches: ``WRENA``'s the first a via's M3 clears the bottom edge
            under, ``WRENAN``'s the last it clears the top edge over.  None:
            29.5 nm in from either edge, the cell's own vertex grid.
    """

    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"
    m4_grid: tuple[float, float] | None = None
    buffered_d: bool = True

    def __post_init__(self) -> None:
        if self.m4_grid is not None:
            x, y = self.m4_grid
            object.__setattr__(self, "m4_grid", (x % M4_X_GRID, y % M4_PITCH))

    @property
    def m4_lines(self) -> dict[str, float]:
        """y of each enable's M4 line."""
        if self.m4_grid is None:
            return dict(Y_M4)
        low, high, track = M3_PAST_V3, ROW - M3_PAST_V3, self.m4_grid[1]
        return {
            "WRENA": low + (track - low) % M4_PITCH,
            "WRENAN": high - (high - track) % M4_PITCH,
        }

    @property
    def m3(self) -> dict[str, list[tuple[float, float, float]]]:
        return m3_columns(self.m4_lines, buffered_d=self.buffered_d)

    @property
    def reference(self) -> WriteDriverSpec:
        """The two-row cell with the same devices: its netlist is this one's."""
        return WriteDriverSpec(n_fins=3, p_fins=3, keeper_fins=1, vt=self.vt, buffered_d=self.buffered_d)

    @property
    def stack(self) -> RowStack:
        return RowStack(rows=((3, 3),), vt=self.vt, band_height=(N_BAND, P_BAND))

    @property
    def bands(self) -> dict[str, RowBand]:
        n, p = self.stack.bands()
        return {"n": n, "p": p, "k": replace(p, spec=replace(p.spec, fins=1))}

    @property
    def width(self) -> int:
        columns = COLUMNS if self.buffered_d else COLUMNS_UNBUF
        return (columns + 1) * GATE_PITCH

    @property
    def height(self) -> int:
        return ROW

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    @property
    def cell_name(self) -> str:
        buf = "" if self.buffered_d else "_unbuf"
        grid = "" if self.m4_grid is None else "_g" + "x".join(f"{v:g}".replace(".", "p") for v in self.m4_grid)
        return f"wrdrv297{'' if self.vt == 'rvt' else '_' + self.vt}{buf}{grid}"

    @property
    def track_x(self) -> dict[str, int]:
        """x of each pin's M3."""
        return {net: self.m3[net][0][0] for net in PIN_NETS}

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        pins: dict[str, tuple[str, tuple[float, float]]] = {}
        for net in PIN_NETS:
            x, y0, y1 = self.m3[net][0]
            pins[net] = ("M3", (x, (y0 + y1) / 2))

        pins["VSS"] = ("M1", (self.width / 2, 0))
        pins["VDD"] = ("M1", (self.width / 2, ROW))
        return pins

    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        return self.reference.devices

    def netlist(self, name: str | None = None) -> str:
        return self.reference.netlist(name or self.cell_name)


def render_write_driver_270_lvs_schematic(spec: WriteDriver270Spec, *, cell_name: str | None = None) -> str:
    """One unit-fin MOS per FIN x GATE channel (every node is contacted)."""
    name = cell_name or spec.cell_name
    bands = spec.bands
    lines = []
    for device, d, g, s, flavor, fins in spec.devices:
        band = bands["n"] if flavor == "n" else bands["p"]
        bulk = "VSS" if flavor == "n" else "VDD"
        for fin in range(fins):
            lines.append(f"{device}_f{fin} {d} {g} {s} {bulk} {band.spec.model} "
                         f"L={band.spec.gate_length}n W={FIN_WIDTH}n")  # fmt: skip
    body = "\n".join(lines)
    return (
        "* ASAP7 270 nm write driver LVS reference: one MOS per FIN x GATE channel\n"
        f".SUBCKT {name} {' '.join(WRITE_DRIVER_PINS)}\n{body}\n.ENDS {name}\n.END\n"
    )


def build_write_driver_270(
    spec: WriteDriver270Spec | None = None,
    *,
    name: str | None = None,
    lib: Any = None,
    draw_pin_labels: bool = True,
) -> Any:
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    spec = spec or WriteDriver270Spec()
    gdspy = require_gdspy()
    cell_name = name or spec.cell_name
    cell = lib.new_cell(cell_name) if lib is not None else gdspy.Cell(cell_name, exclude_from_current=True)
    bands, stack, width = spec.bands, spec.stack, spec.width
    n, p, k = bands["n"], bands["p"], bands["k"]
    seam = stack.seam_y(0)

    draw_frame(cell, stack, width, spec.vt)
    if spec.buffered_d:
        n_islands = ((0, 1, 2), (4, 5, 6, 7, 8, 9), (12, 13))
        p_inv = (9, 10, 11)
        p_vdd = 10
    else:
        n_islands = ((0, 1, 2), (4, 5, 6, 7, 8), (10, 11))
        p_inv = (9, 10)
        p_vdd = 9
    for cols in n_islands:
        island(cell, n, [col(i) for i in cols])
    island(cell, p, [col(0), col(1)])
    island(cell, k, [col(4), col(5), col(6)])  # the keepers, one fin
    island(cell, p, [col(6), col(7)])  # MPTWN, three fins from the keepers' WN on
    island(cell, p, [col(i) for i in p_inv])
    draw_rails(cell, stack, width)
    for i in (5, 8):
        supply_contact(cell, n, col(i))
    supply_contact(cell, k, col(5))
    supply_contact(cell, p, col(p_vdd))
    # The keepers' W column: its bar carried up to the via row.
    k_lo, _ = k.active_span
    box(cell, "LISD", col(4) - HALF_SD, k_lo, col(4) + HALF_SD, Y_P + CAP)

    def pad(x: float, y: float, reach: float | None = None) -> None:
        """A drain contact: V0 under an M1 pad along the column (to `reach`)."""
        square(cell, "V0", x, y)
        ends = (y - CAP, y + CAP, *(() if reach is None else (reach,)))
        box(cell, "M1", x - HALF, min(ends), x + HALF, max(ends))

    def flag(y: float, x0: float, x1: float, flush: tuple[float, ...] = ()) -> None:
        """M1 along the via row; an end at a crossing in `flush` stops at its side (no via to cap)."""
        lo, hi = min(x0, x1), max(x0, x1)
        box(cell, "M1", lo - (HALF if lo in flush else CAP), y - HALF, hi + (HALF if hi in flush else CAP), y + HALF)

    def crossing(x: float, y0: float, y1: float) -> None:
        box(cell, "M1", x - HALF, y0 - HALF, x + HALF, y1 + HALF)

    def via1(x: float, y: float) -> None:
        square(cell, "V1", x, y)

    def m2(y: float, x0: float, x1: float) -> None:
        box(cell, "M2", min(x0, x1) - PAD, y - HALF, max(x0, x1) + PAD, y + HALF)

    def standing(x: float, y: float) -> None:
        """A V1 under an M2 landing turned along the column (beside a neighbour's)."""
        via1(x, y)
        box(cell, "M2", x - HALF, y - PAD, x + HALF, y + PAD)

    # A contact under a flag is the flag's alone: a V0's M1 is exactly as
    # wide as the via across the wire (V0.M1.AUX.3), so no pad along the column.
    if spec.buffered_d:
        flagged = {Y_N: (2, 4, 7, 9), Y_P: (1, 4, 9, 11)}
        sd_rows = ((Y_N, (0, 1, 2, 4, 6, 7, 9, 12, 13)), (Y_P, (0, 1, 4, 6, 7, 9, 11)))
        gates = GATES
    else:
        flagged = {Y_N: (2, 4, 7), Y_P: (1, 4, 10)}
        sd_rows = ((Y_N, (0, 1, 2, 4, 6, 7, 10, 11)), (Y_P, (0, 1, 4, 6, 7, 10)))
        gates = GATES_UNBUF

    for y, columns in sd_rows:
        for i in columns:
            if i in flagged[y]:
                square(cell, "V0", col(i), y)
            else:
                pad(col(i), y, reach=Y_77 + CAP if (i, y) == (0, Y_N) else None)  # DB/D climbs to its track

    # M1: W over the dummy before column 4 (p: columns 1 to 4), SA after
    # column 2 (up to its track), then DN/DB crossings on the right half.
    flag(Y_P, col(1), col(4))
    crossing(gate(3), Y_N, Y_P)
    flag(Y_N, gate(3), col(4), flush=(gate(3),))
    flag(Y_N, col(2), gate(2), flush=(gate(2),))
    crossing(gate(2), Y_N, Y_185 + CAP - HALF)  # under its V1
    if spec.buffered_d:
        # DN: n col 7 -> col 8 -> jog at y=105 into gate 8's M1 bar (which shares LIG with gate 9);
        # and p col 11 -> gate 11 down to Y_GATE_LO.
        flag(Y_N, col(7), col(8), flush=(col(8),))
        crossing(col(8), Y_N, 105)
        flag(105, col(8), gate(8), flush=(col(8), gate(8)))
        gate_contact(cell, seam, [gate(8), gate(9)], gate(8), 105 - HALF)
        flag(Y_P, col(11), gate(11), flush=(gate(11),))
        crossing(gate(11), Y_GATE_LO - CAP + HALF, Y_P)
        # DB: n col 9 & p col 9 joined on M1 over gate 9 (clear of gate 8/9's LIG below).
        flag(Y_N, col(9), gate(9), flush=(gate(9),))
        crossing(gate(9), Y_N, Y_P)
        flag(Y_P, col(9), gate(9), flush=(gate(9),))
    else:
        flag(Y_N, col(7), gate(8))
        crossing(gate(8), Y_N, Y_P)
        flag(Y_P, gate(8), col(10))

    # Gates: one contact each on the seam, the bar on to its track.
    for i, _, y in gates:
        gate_contact(cell, seam, [gate(i)], gate(i), y + (CAP if y > seam else -CAP))

    # V1s and M2, net by net.
    for i, _, y in gates:
        via1(gate(i), y)
    m2(Y_GATE_HI, gate(0), col(2))  # WRENAN: gate 0 to its M3
    # WRENAN: gate 6 under its M3, a long landing under D's gate track.
    box(cell, "M2", gate(6) + PAD - 2 * LONG_LANDING_HALF, Y_GATE_LO - HALF, gate(6) + PAD, Y_GATE_LO + HALF)
    m2(Y_GATE_LO, gate(1), col(3))  # WRENA: gate 1 to its M3
    m2(Y_GATE_LO, gate(4), col(5))  # WN: its gate to its M3
    via1(gate(3), Y_GATE_HI)
    m2(Y_GATE_HI, gate(3), gate(5))  # W: the crossing to its gate
    via1(gate(2), Y_185)
    m2(Y_185, col(0), gate(2))  # SA: the crossing to its M3
    via1(col(1), Y_N)
    m2(Y_N, col(1), col(1))
    # WN: column 6's drains on M2 (an M1 flag over to column 5 would end
    # 26 nm from its neighbours' caps, M1.S.4): along the n via row to WN's
    # M3, and up from the p one to WN's track.
    via1(col(6), Y_N)
    m2(Y_N, col(5), col(6))
    via1(col(6), Y_P)
    via1(col(1), Y_P)  # W, under SA's track: a long landing
    box(cell, "M2", col(1) - PAD, Y_P - HALF, col(1) - PAD + 2 * LONG_LANDING_HALF, Y_P + HALF)
    standing(col(0), Y_P)  # SA
    for x in (col(0), col(6)):
        box(cell, "M2", x - HALF, Y_185, x + HALF, Y_P + PAD)
    via1(col(7), Y_P)
    via1(col(0), Y_77)

    if spec.buffered_d:
        m2(Y_GATE_HI, gate(7), gate(10))  # D: INV1 gates only (pure gate input)
        via1(gate(8), Y_GATE_LO)
        via1(gate(11), Y_GATE_LO)
        m2(Y_GATE_LO, gate(8), gate(11))  # DN: INV1 drains to INV2 gates
        via1(gate(9), Y_77)
        m2(Y_77, col(0), gate(9))  # DB: INV2 drains to MNPD source
        m2(Y_GATE_HI, _WRENA_RIGHT_X, gate(12))  # WRENA: gate 12 to its M3
        m2(Y_185, col(5), col(11))  # WN: to MNTWN's M3 column
        via1(col(12), Y_N)
        m2(Y_N, col(11), col(12))  # WN: MNTWN source to WN's M3
        standing(col(13), Y_N)  # SAN
        box(cell, "M2", col(13) - HALF, Y_N - PAD, col(13) + HALF, Y_N - PAD + 2 * LONG_LANDING_HALF)
        m2(Y_P, col(7), col(13))  # SAN: MPTWN drain to SAN's M3
        v2 = {
            "SA": [(col(0), Y_185), (col(0), Y_P)],
            "W": [(col(1), Y_N), (col(1), Y_P)],
            "WRENAN": [(col(2), Y_GATE_HI), (gate(6), Y_GATE_LO)],
            "WRENA": [(col(3), Y_GATE_LO), (_WRENA_RIGHT_X, Y_GATE_HI)],
            "WN": [(col(5), Y_N), (col(5), Y_GATE_LO), (col(5), Y_185), (col(11), Y_N), (col(11), Y_185)],
            "D": [(col(8), Y_GATE_HI)],
            "SAN": [(col(13), Y_N), (col(13), Y_P)],
        }
    else:
        m2(Y_GATE_LO, 472, gate(10))  # WRENA: gate 10 to its M3
        m2(Y_GATE_HI, gate(7), gate(9))  # D: both gates
        m2(Y_77, col(0), gate(8))  # D: the pass gate's column to the gates' M3
        m2(Y_185, col(5), col(10))  # WN: the transmission gate's nFET
        via1(col(10), Y_N)
        m2(Y_N, col(10), col(10))
        standing(col(11), Y_N)  # SAN
        # SAN's landing a long one, beside WN's pad on the via row.
        box(cell, "M2", col(11) - HALF, Y_N - PAD, col(11) + HALF, Y_N - PAD + 2 * LONG_LANDING_HALF)
        m2(Y_P, col(7), col(11))  # SAN: the transmission gate's pFET to its M3
        v2 = {
            "SA": [(col(0), Y_185), (col(0), Y_P)],
            "W": [(col(1), Y_N), (col(1), Y_P)],
            "WRENAN": [(col(2), Y_GATE_HI), (gate(6), Y_GATE_LO)],
            "WRENA": [(col(3), Y_GATE_LO), (472, Y_GATE_LO)],
            "WN": [(col(5), Y_N), (col(5), Y_GATE_LO), (col(5), Y_185), (col(10), Y_N), (col(10), Y_185)],
            "D": [(gate(8), Y_77), (gate(8), Y_GATE_HI)],
            "SAN": [(col(11), Y_N), (col(11), Y_P)],
        }
    m4, m3 = spec.m4_lines, spec.m3
    for net, columns in m3.items():
        for x, y0, y1 in columns:
            lo, hi = min(y0, y1), max(y0, y1)
            on_m4 = net in m4
            box(cell, "M3", x - HALF, max(0, lo - (M3_PAST_V3 if on_m4 and lo == m4.get(net) else PAD)),
                x + HALF, min(ROW, hi + (M3_PAST_V3 if on_m4 and hi == m4.get(net) else PAD)))  # fmt: skip
        for x, y in v2.get(net, []):
            square(cell, "V2", x, y)
    for net, y in m4.items():
        m4_track(cell, y, [x for x, _, _ in m3[net]], x_grid=0 if spec.m4_grid is None else spec.m4_grid[0])

    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin, metal, origin)
    box(cell, "BOUNDARY", 0, 0, width, ROW)
    return cell


def main(argv: list[str] | None = None) -> None:
    """Write the one-row write driver: ``asap7-write-driver-270``."""
    args = parse_spec(WriteDriver270Spec, argv, description="Generate the write driver on one 270 nm row.")
    cell, out = write_gds(lambda lib: build_write_driver_270(args.spec, lib=lib), args.out)
    print(f"wrote {cell.name} to {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
