"""A dense row of static CMOS gates, with every net on an M2 track.

The NOR ROM's controller row (`chipforge_asap7.devices.rom_control`) made
general: any gates, any input pins and any outputs.  As there, each gate is
one diffusion island on one dense row (`chipforge_asap7.devices.rowcell`),
with a gap column after it:

* a gate's inputs are its poly stripes, each run of one net with a gate
  contact on the seam and an M1 bar to that net's M2 track;
* its output is the drains joined along the via rows, and one M3 column with
  a V2 on the output's track;
* `assign_levels` gives every net a track by interval colouring of the spans
  its terminals cover, `LEVELS` of them between the via rows.

An input pin is an M3 column from its track to the row's top, in a gap
column of its own before the first gate it drives.  An output pin's M3 column
runs on to the row's top.  A net in `left` keeps a track from the row's left
edge, to meet a row abutted there (the address latches' ``PRECHN``), and one in
`right` to the right edge.  An input on an edge has no M3 pin: its track's end
is the pin.

By default the gates follow one another, each input's pin column before the
first gate it drives.  `at` places each gate's first column instead, to line
gates up with cells beside the row (a wordline decoder's slices); each input
pin then takes the nearest free column left of the first gate it drives.

With `tap` the row ends in a 2 CPP well and substrate tap
(`chipforge_asap7.devices.row_support`), for a row whose wells meet no
tapped row's.  The row's own implant runs on past its last gate, the filler
a tap needs between it and logic (ACTIVE.LUP.1, and the implants' 46 nm
enclosure of ACTIVE).

Gate kinds: ``inv``, ``nand2``, ``nor2``, ``nand3`` and ``nor3``.  An
inverter's fingers alternate source and output columns; a two-input gate's
fingers mirror, so ``nand2`` with two fingers is the p band ``Y S Y S Y`` and
the n band ``S . Y . S`` on stripes ``A B B A``.

Units are nanometres.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal

from ..layout.grid import FIN_WIDTH, GATE_PITCH
from ..layout.layers import box, require_gdspy
from .finfet import SELECT_X_ENC
from .rom_control import LEVELS, assign_levels
from .rom_latch import LANDING_CLEAR, M3_EDGE
from .rom_sense import _reach
from .row import RowBand, RowStack
from .row_support import RowSupportSpec, build_row_support
from .rowcell import (
    ISLAND_OVERHANG,
    PAD,
    draw_frame,
    draw_rails,
    gate_contact,
    island,
    label,
    landing,
    m2_track,
    m3_column,
    sd_contact,
    stack_to_m3,
    supply_contact,
    via_y,
)

__all__ = ["Gate", "GateRowSpec", "build_gate_row"]

#: The shortest M2 track: past M2.S.2's 36.25 nm, so its sides are long edges.
MIN_TRACK = 40
#: A tap's width, in columns.
TAP_CPP = 2

Kind = Literal["inv", "nand2", "nor2", "nand3", "nor3"]

# One finger of each three-input kind, p band and n band: a supply ("S"), the
# output ("Y") or an uncontacted series node (None).  Stripe i joins columns
# i and i + 1.
_THREE = {
    "nand3": (("Y", "S", "Y", "S"), ("S", None, None, "Y")),
    "nor3": (("S", None, None, "Y"), ("Y", "S", "Y", "S")),
}


def _parallel(fingers: int) -> tuple[str, ...]:
    return tuple("Y" if i % 2 == 0 else "S" for i in range(2 * fingers + 1))


def _series(fingers: int) -> tuple[str | None, ...]:
    return tuple(
        None if i % 2 else ("S" if i % 4 == 0 else "Y") for i in range(2 * fingers + 1)
    )


@dataclass(frozen=True)
class Gate:
    """``out = kind(*ins)``, with `fingers` copies side by side; `mirrored`
    draws it right to left.

    `taps` repeats an inverter's gate contact and its output column every
    that many fingers (an even number; 0 for one of each, at its first
    finger).  A long inverter needs them: its gates share one strip of local
    interconnect (some 20 ohm a finger) and its drains one M2 bar a band
    (9 ohm a finger), so a hundred fingers fed and tapped at one end sit
    behind 2 kOhm of strip and 0.9 kOhm of bar.  The contacts hang on the
    input's own M2 track, itself 9 ohm a finger, so past some 60 fingers a
    gate also wants its driver beside its middle, or cutting in two.

    A NAND2 takes them too (a multiple of 4), for its output alone: its
    inputs alternate, each pair of stripes with a contact of its own.
    """

    out: str
    kind: Kind
    ins: tuple[str, ...]
    fingers: int = 1
    mirrored: bool = False
    taps: int = 0

    def __post_init__(self) -> None:
        arity = {"inv": 1, "nand2": 2, "nor2": 2, "nand3": 3, "nor3": 3}[self.kind]
        if len(self.ins) != arity:
            raise ValueError(f"{self.out}: a {self.kind} takes {arity} inputs")
        if self.fingers < 1 or (arity == 3 and self.fingers != 1):
            raise ValueError(f"{self.out}: {self.fingers} fingers of a {self.kind}")
        step = {"inv": 2, "nand2": 4}.get(self.kind)
        if self.taps and (step is None or self.taps < 0 or self.taps % step):
            raise ValueError(f"{self.out}: taps every {self.taps} fingers of a {self.kind}")

    @property
    def stripes(self) -> tuple[str, ...]:
        """The net on each poly stripe, left to right."""
        if self.kind == "inv":
            stripes = self.ins * self.fingers
        elif self.kind in _THREE:
            stripes = self.ins
        else:
            a, b = self.ins
            stripes = tuple(
                n
                for k in range(self.fingers)
                for n in ((a, b) if k % 2 == 0 else (b, a))
            )
        return stripes[::-1] if self.mirrored else stripes

    @property
    def bands(self) -> dict[str, tuple[str | None, ...]]:
        """Column nets of the p and n bands, left to right."""
        if self.kind == "inv":
            cols = tuple("S" if i % 2 == 0 else "Y" for i in range(self.fingers + 1))
            bands = {"p": cols, "n": cols}
        elif self.kind in _THREE:
            p, n = _THREE[self.kind]
            bands = {"p": p, "n": n}
        else:
            par, ser = _parallel(self.fingers), _series(self.fingers)
            bands = (
                {"p": par, "n": ser} if self.kind == "nand2" else {"p": ser, "n": par}
            )
        return {b: c[::-1] for b, c in bands.items()} if self.mirrored else bands

    @property
    def columns(self) -> int:
        return len(self.bands["p"])

    @property
    def out_column(self) -> int:
        """The column of the output's M3: an output column of both bands if
        there is one, else the rightmost output column."""
        ys = {
            b: {i for i, n in enumerate(c) if n == "Y"} for b, c in self.bands.items()
        }
        common = ys["p"] & ys["n"]
        return min(common) if common else max(ys["p"] | ys["n"])

    @property
    def out_columns(self) -> tuple[int, ...]:
        """The columns of the output's M3: `out_column`, and with `taps` every
        output column that many fingers on."""
        first = self.out_column
        if not self.taps:
            return (first,)
        both = zip(self.bands["p"], self.bands["n"], strict=True)
        return tuple(
            i
            for i, nets in enumerate(both)
            if nets == ("Y", "Y") and (i - first) % self.taps == 0
        )


@dataclass(frozen=True)
class GateRowSpec:
    """One row of `gates`, in order.

    Args:
        gates: the gates, left to right; each output is a distinct net.
        inputs: nets driven from outside, each an M3 pin to the row's top.
        outputs: gate outputs that are pins, their M3 run to the row's top.
        left: nets that keep a track from the row's left edge, top level down.
        right: nets that keep a track to the row's right edge, on the levels
            under `left`'s.
        at: each gate's first column; empty to place them one after another.
        span: the fewest columns the row has.
        tap: end the row in a well and substrate tap.
        left_tap: start the row in a 2 CPP well and substrate tap.
        name: the cell's name.
        n_fins, p_fins: fins of every nFET and pFET.
        band_height: ``(n_band, p_band)`` in nm, the address-latch row's.
        vt: threshold flavor of every device.
    """

    gates: tuple[Gate, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    left: tuple[str, ...] = ()
    right: tuple[str, ...] = ()
    at: tuple[int, ...] = ()
    pin_at: tuple[tuple[str, int], ...] = ()
    span: int = 0
    tap: bool = False
    left_tap: bool = False
    name: str = "gate_row"
    n_fins: int = 4
    p_fins: int = 4
    band_height: tuple[int, int] = (243, 243)
    m2_levels: int = LEVELS
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"

    def __post_init__(self) -> None:
        object.__setattr__(self, "gates", tuple(self.gates))
        object.__setattr__(self, "band_height", tuple(self.band_height))
        object.__setattr__(self, "at", tuple(self.at))
        object.__setattr__(self, "pin_at", tuple((str(n), int(c)) for n, c in self.pin_at))
        if self.m2_levels < 1:
            raise ValueError(f"m2_levels must be positive, got {self.m2_levels}")
        outs = [g.out for g in self.gates]
        if len(set(outs)) != len(outs):
            raise ValueError("two gates drive one net")
        if set(self.inputs) & set(outs):
            raise ValueError(
                f"inputs driven inside the row: {set(self.inputs) & set(outs)}"
            )
        used = {n for g in self.gates for n in g.ins}
        if missing := used - set(outs) - set(self.inputs) - {"VDD", "VSS"}:
            raise ValueError(f"undriven nets: {sorted(missing)}")
        if extra := set(self.outputs) - set(outs):
            raise ValueError(f"outputs no gate drives: {sorted(extra)}")
        if both := set(self.left) & set(self.right):
            raise ValueError(f"nets on both edges: {sorted(both)}")
        if self.at:
            if len(self.at) != len(self.gates):
                raise ValueError("`at` needs one column per gate")
            end = TAP_CPP if self.left_tap else 1  # column 0 (and left_tap if any) at the row's start
            for gate, column in zip(self.gates, self.at, strict=True):
                if column < end:
                    raise ValueError(f"{gate.out} at column {column} overlaps")
                end = column + gate.columns + 1
        lv = self.levels
        if lv[self.m2_levels - 1] > lv["p"] - LANDING_CLEAR:
            raise ValueError(
                f"bands of {self.band_height} nm leave no room for {self.m2_levels} M2 levels"
            )

    # ── Rows ──────────────────────────────────────────────────────────────────
    @property
    def stack(self) -> RowStack:
        return RowStack(
            rows=((self.n_fins, self.p_fins),), vt=self.vt, band_height=self.band_height
        )

    @property
    def bands(self) -> dict[str, RowBand]:
        n, p = self.stack.bands()
        return {"n": n, "p": p}

    @property
    def height(self) -> int:
        return self.stack.height

    @property
    def rails(self) -> tuple[tuple[int, str], ...]:
        return self.stack.rails

    @property
    def levels(self) -> dict[Any, int]:
        """Y of the via rows (``"n"``, ``"p"``) and of the M2 levels 0 up."""
        y_n, y_p = via_y(self.bands["n"]), via_y(self.bands["p"])
        first = y_n + LANDING_CLEAR
        return {"n": y_n, "p": y_p, **{i: first + 36 * i for i in range(self.m2_levels)}}

    # ── Columns ───────────────────────────────────────────────────────────────
    @property
    def edge_nets(self) -> frozenset[str]:
        return frozenset(self.left) | frozenset(self.right)

    @cached_property
    def placement(self) -> tuple[dict[str, int], dict[str, int]]:
        """``(first column of each gate, pin column of each input)``: a gap
        column follows every gate; an input takes the gap before the first
        gate it drives, or the row's end if none does.  An edge input has no
        pin column."""
        if self.at:
            return self._placed()
        first: dict[str, int] = {}
        pins: dict[str, int] = {}
        column = TAP_CPP if self.left_tap else 0
        for gate in self.gates:
            for net in gate.ins:
                if net in self.inputs and net not in pins and net not in self.edge_nets:
                    pins[net] = column
                    column += 1
            column = max(column, TAP_CPP if self.left_tap else 1)  # gap after any left tap or row start
            first[gate.out] = column
            column += gate.columns + 1
        for net in self.inputs:
            if net not in pins and net not in self.edge_nets:
                pins[net] = column
                column += 1
        return first, pins

    def _placed(self) -> tuple[dict[str, int], dict[str, int]]:
        """`placement` with the gates at `at`: each pin in the nearest column
        left of its first gate that is neither a gate's nor its gap."""
        first = {g.out: c for g, c in zip(self.gates, self.at, strict=True)}
        taken = {
            c
            for g in self.gates
            for c in range(first[g.out], first[g.out] + g.columns + 1)
        }
        uses: dict[str, int] = {}
        for gate in self.gates:
            for net in gate.ins:
                uses.setdefault(net, first[gate.out])
        low = TAP_CPP if self.left_tap else 0
        explicit = dict(self.pin_at)
        used_m3 = {
            first[g.out] + c
            for g in self.gates
            for c in g.out_columns
        }
        pins: dict[str, int] = {}
        for net in self.inputs:
            if net in self.edge_nets:
                continue
            if net in explicit:
                column = explicit[net]
                if column < low or column in used_m3:
                    raise ValueError(
                        f"explicit pin column {column} for {net} conflicts with M3 or tap"
                    )
                pins[net] = column
                used_m3.add(column)
                taken.add(column)
                continue
            column = uses.get(net, self.span) - 1
            while column >= low and column in taken:
                column -= 1
            if column < low:
                raise ValueError(f"no free column left of {net}'s first gate")
            pins[net] = column
            used_m3.add(column)
            taken.add(column)
        return first, pins

    @property
    def columns(self) -> int:
        first, pins = self.placement
        ends = [first[g.out] + g.columns for g in self.gates]
        # A tap: past the last gate's gap column, one column of filler.
        tap = max(ends) + 1 + TAP_CPP if self.tap else 0
        return max(*ends, max(pins.values(), default=0) + 1, self.span, tap)

    @property
    def width(self) -> int:
        return (self.columns + 1) * GATE_PITCH

    @staticmethod
    def column_x(column: int) -> int:
        return (column + 1) * GATE_PITCH

    def gate_column_x(self, gate: Gate, column: int) -> int:
        return self.column_x(self.placement[0][gate.out] + column)

    def stripe_x(self, gate: Gate, stripe: int) -> int:
        return self.gate_column_x(gate, stripe) + GATE_PITCH // 2

    def out_x(self, gate: Gate) -> int:
        return self.gate_column_x(gate, gate.out_column)

    def pin_x(self, pin: str) -> int:
        return self.column_x(self.placement[1][pin])

    def contacts(self, gate: Gate) -> list[tuple[str, list[int]]]:
        """``(net, stripe xs)`` of each run of same-net stripes."""
        runs: list[tuple[str, list[int]]] = []
        for i, net in enumerate(gate.stripes):
            x = self.stripe_x(gate, i)
            if runs and runs[-1][0] == net:
                runs[-1][1].append(x)
            else:
                runs.append((net, [x]))
        return runs

    @staticmethod
    def contact_xs(gate: Gate, run: list[int]) -> list[int]:
        """The stripes of `run` that take a gate contact: its first, and with
        `Gate.taps` every that many on."""
        return run[:: gate.taps] if gate.taps else run[:1]

    # ── Nets ──────────────────────────────────────────────────────────────────
    @cached_property
    def terminals(self) -> dict[str, dict[str, list[int]]]:
        """Each net's track terminals: ``"v1"`` gate xs and ``"v2"`` column xs.
        A supply input is tied at its gate contact and has no track."""
        nets: dict[str, dict[str, list[int]]] = {}
        for gate in self.gates:
            nets.setdefault(gate.out, {"v1": [], "v2": []})["v2"].append(
                self.out_x(gate)
            )
            for net, run in self.contacts(gate):
                nets.setdefault(net, {"v1": [], "v2": []})["v1"].extend(
                    self.contact_xs(gate, run)
                )
        for pin in self.inputs:
            terminal = nets.setdefault(pin, {"v1": [], "v2": []})
            if pin not in self.edge_nets:
                terminal["v2"].append(self.pin_x(pin))
        for supply in ("VDD", "VSS"):
            if supply in nets:
                raise ValueError(f"tie {supply} inputs outside the row, not on a gate")
        return nets

    @cached_property
    def spans(self) -> dict[str, tuple[int, int]]:
        """Each net's M2 track extent, its terminals' outermost plus a pad, at
        least `MIN_TRACK` long.  A net with one terminal, an output's own
        column, has no track: a stub that short has only short edges
        (M2.S.2's, up to 36.25 nm), which need 25 nm to the next level's."""
        spans = {}
        for net, t in self.terminals.items():
            xs = t["v1"] + t["v2"]
            if len(xs) == 1 and net not in self.edge_nets:
                continue
            lo, hi = min(xs) - PAD, max(xs) + PAD
            spans[net] = (lo, max(hi, lo + MIN_TRACK))
        for net in self.left:
            spans[net] = (0, spans[net][1])
        for net in self.right:
            spans[net] = (spans[net][0], self.width)
        return spans

    @cached_property
    def net_levels(self) -> dict[str, int]:
        """The M2 level of every net; `left` nets take the top levels and
        `right` nets the next.  Raises if they do not fit, which only the
        layout needs."""
        edge = (*self.left, *self.right)
        fixed = {net: self.m2_levels - 1 - i for i, net in enumerate(edge)}
        return assign_levels(self.spans, self.m2_levels, fixed=fixed)

    @property
    def pin_positions(self) -> dict[str, tuple[str, tuple[float, float]]]:
        top = self.height - M3_EDGE - 9
        lv = self.levels
        pins: dict[str, tuple[str, tuple[float, float]]] = {
            pin: ("M3", (self.pin_x(pin), top))
            for pin in self.inputs
            if pin not in self.edge_nets
        }
        for net in self.left:
            pins.setdefault(net, ("M2", (PAD, lv[self.net_levels[net]])))
        for net in self.right:
            pins.setdefault(net, ("M2", (self.width - PAD, lv[self.net_levels[net]])))
        for gate in self.gates:
            if gate.out in self.outputs:
                pins[gate.out] = ("M3", (self.out_x(gate), top))
        pins["VDD"] = ("M1", (self.width / 2, self.rails[1][0]))
        pins["VSS"] = ("M1", (self.width / 2, self.rails[0][0]))
        return pins

    @property
    def tap_positions(self) -> dict[str, tuple[tuple[float, float], ...]]:
        """The further M3 columns of each output pin whose gate has `Gate.taps`:
        ``{pin: ((x, y), ...)}``, each the pin's own net at the row's top."""
        top = self.height - M3_EDGE - 9
        return {
            g.out: tuple((self.gate_column_x(g, c), top) for c in g.out_columns[1:])
            for g in self.gates
            if g.out in self.outputs and len(g.out_columns) > 1
        }

    @property
    def pins(self) -> tuple[str, ...]:
        return tuple(self.pin_positions)

    # ── Netlist ───────────────────────────────────────────────────────────────
    @property
    def devices(self) -> tuple[tuple[str, str, str, str, str, int], ...]:
        """``(name, drain, gate, source, flavor, fins)``: stripe i of a band
        joins its columns i and i + 1; series nodes are ``<out>_<band><i>``."""
        out = []
        for gate in self.gates:
            for band, cols in gate.bands.items():
                fins = self.p_fins if band == "p" else self.n_fins
                supply = "VDD" if band == "p" else "VSS"

                def net(i: int, band: str = band, cols: Any = cols) -> str:
                    c = cols[i]
                    if c == "S":
                        return supply
                    if c == "Y":
                        return gate.out
                    return f"{gate.out}_{band}{i}"

                for i, g in enumerate(gate.stripes):
                    out.append(
                        (
                            f"M{band.upper()}_{gate.out}_{i}",
                            net(i),
                            g,
                            net(i + 1),
                            band,
                            fins,
                        )
                    )
        return tuple(out)

    @property
    def series_nodes(self) -> frozenset[str]:
        return frozenset(
            f"{gate.out}_{band}{i}"
            for gate in self.gates
            for band, cols in gate.bands.items()
            for i, c in enumerate(cols)
            if c is None
        )

    @property
    def local_nets(self) -> frozenset[str]:
        """Gate outputs that are not pins: the row's own nets."""
        return frozenset(g.out for g in self.gates) - set(self.outputs) - self.edge_nets

    def lvs_reference(self, name: str | None = None) -> str:
        """The LVS reference: one MOS per FIN x GATE channel."""
        lines = []
        for device, drain, gate, source, flavor, fins in self.devices:
            model = self.bands[flavor].spec
            bulk = "VSS" if flavor == "n" else "VDD"
            for fin in range(fins):
                d, s = (
                    f"{n}_f{fin}" if n in self.series_nodes else n
                    for n in (drain, source)
                )
                lines.append(
                    f"{device}_f{fin} {d} {gate} {s} {bulk} {model.model} "
                    f"L={model.gate_length}n W={FIN_WIDTH}n"
                )
        title = name or self.name
        return "\n".join(
            ["* ASAP7 gate row LVS reference: one MOS per FIN x GATE channel",
             f".SUBCKT {title} {' '.join(self.pins)}", *lines, f".ENDS {title}", ".END", ""]
        )  # fmt: skip


# ── Layout ────────────────────────────────────────────────────────────────────
def _draw_gate(cell: Any, spec: GateRowSpec, gate: Gate) -> None:
    """`gate`'s islands, its output's via-row joins and M3, and its gate contacts."""
    bands = spec.bands
    lv = spec.levels
    seam = spec.stack.seam_y(0)
    xs = [spec.gate_column_x(gate, i) for i in range(gate.columns)]
    x_out = spec.out_x(gate)
    outs = [spec.gate_column_x(gate, i) for i in gate.out_columns]
    for name, cols in gate.bands.items():
        band = bands[name]
        island(
            cell,
            band,
            xs,
            contacted=[x for x, c in zip(xs, cols, strict=True) if c is not None],
        )
        ys = []
        for x, c in zip(xs, cols, strict=True):
            if c == "S":
                supply_contact(cell, band, x)
            elif c == "Y":
                sd_contact(cell, band, x)
                ys.append(x)
        cover = sorted({*ys, x_out})
        y = lv[name]
        if cover == [x_out]:
            if band.rail_below:
                landing(cell, band, x_out)
            else:
                stack_to_m3(cell, x_out, y)
        else:
            m2_track(cell, y, cover[0] - PAD, cover[-1] + PAD, vias=ys)
            for x in outs:
                box(cell, "V2", x - 9, y - 9, x + 9, y + 9)
    # Each of the output's columns meets its net's track where the track runs.
    lo, hi = spec.spans.get(gate.out, (0, 0))
    top = spec.height - M3_EDGE if gate.out in spec.outputs else lv["p"] + PAD
    for x in outs:
        m3_column(
            cell,
            x,
            lv["n"] - PAD,
            top,
            vias=[lv[spec.net_levels[gate.out]]] if lo + PAD <= x <= hi - PAD else [],
        )
    for net, run in spec.contacts(gate):
        reach = _reach(lv[spec.net_levels[net]], seam)
        first, *more = spec.contact_xs(gate, run)
        gate_contact(cell, seam, run, first, reach)
        for x in more:  # the same strip, contacted again
            gate_contact(cell, seam, [x], x, reach)


def build_gate_row(spec: GateRowSpec, *, name: str | None = None, lib: Any = None,
                   draw_pin_labels: bool = True) -> Any:  # fmt: skip
    """Draw `spec` and return the gdspy Cell (nanometre coordinates)."""
    gdspy = require_gdspy()
    cell_name = name or spec.name
    cell = (
        lib.new_cell(cell_name)
        if lib is not None
        else gdspy.Cell(cell_name, exclude_from_current=True)
    )
    lv = spec.levels
    x0 = TAP_CPP * GATE_PITCH if spec.left_tap else 0
    logic = spec.width - (TAP_CPP * GATE_PITCH if spec.tap else 0)
    draw_frame(cell, spec.stack, logic, spec.vt, x0=x0)
    draw_rails(cell, spec.stack, logic, x0=x0)
    if spec.left_tap or spec.tap:
        tap = build_row_support(
            RowSupportSpec(stack=spec.stack, kind="tap", width_cpp=TAP_CPP),
            draw_pin_labels=False,
        )
        tap_xs = (*((0,) if spec.left_tap else ()), *((logic,) if spec.tap else ()))
        for tap_x in tap_xs:
            for (layer, datatype), shapes in tap.get_polygons(by_spec=True).items():
                for points in shapes:
                    cell.add(
                        gdspy.Polygon(points + (tap_x, 0), layer=layer, datatype=datatype)
                    )
    assert spec.column_x(TAP_CPP if spec.left_tap else 1) - ISLAND_OVERHANG >= x0 + SELECT_X_ENC
    for gate in spec.gates:
        _draw_gate(cell, spec, gate)
    for net, (lo, hi) in spec.spans.items():
        m2_track(cell, lv[spec.net_levels[net]], lo, hi, vias=spec.terminals[net]["v1"])
    for pin in spec.inputs:
        if pin in spec.edge_nets:
            continue
        y = lv[spec.net_levels[pin]]
        m3_column(cell, spec.pin_x(pin), y - PAD, spec.height - M3_EDGE, vias=[y])
    if draw_pin_labels:
        for pin, (metal, origin) in spec.pin_positions.items():
            label(cell, pin, metal, origin)
    box(cell, "BOUNDARY", 0, 0, spec.width, spec.height)
    return cell
