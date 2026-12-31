"""The 6T centre band's wires as the timing model takes them.

`characterize.reduced_macro_netlist` (``wire_model="rc"``) keeps the band's
gates and needs the wires between them.  They are computed here from
`MacroSpec` and the control end's rows (`control_end.control_items`), without
drawing anything: along a trunk a wire's length is the distance between the
columns it joins, up the band a share of the band's height.
``tests/test_sram6t.py`` holds them to drawn bands.

* **The B lines** (`b_wires`).  With `MacroSpec.b_split`, a line's third stage
  reaches four driver units, one by each strip, over an M5 riser and an M4
  trunk in each half's driver row; each unit's output goes up its own stretch
  of M5 to a rail of M4 along its strip.  Without, the one driver reaches all
  four rails' inner ends over a trunk and two risers.
* **The spine's lines** (`spine_wires`): from the driver in its gate row, a
  trunk to the riser under the spine, and that up and down to each stack.
* **Long gates** (`tapped_gate_ohm`): a gate contacted every few fingers still
  hangs on its input's M2 track, beside its own strip of local interconnect.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from ..devices.rom_wire import OHM_PER_UM
from .column import io_spec
from .control_end import Item, control_items
from .periphery import (
    BITCELL_NM,
    GATE_PITCH_NM,
    STRIP_OVERHANG_NM,
    SUPPLY_MARGIN_NM,
    MacroSpec,
    macro_pins,
)

__all__ = [
    "BWires",
    "SpineWires",
    "b_wires",
    "band_height_um",
    "replica_trunk_um",
    "sae_link_um",
    "spine_wires",
    "tapped_gate_ohm",
    "track_ohm",
]

#: A gate's strip of local interconnect, ohm a finger.
STRIP_OHM = 20.0
#: M5 from a driver row's channel to the strips' rails, um, up and down: the
#: upper's goes past the precharge row, the replica column and a rank row.
B_FEED_UM = (6.5, 4.5)
#: M5 from the gate rows' channels up to the upper driver rows', um, and down
#: to the lower ones' and between the two halves' as shares of the band's height.
B_LINK_UP_UM, B_LINK_DOWN, B_BETWEEN = 4.0, 0.42, 0.5
#: One driver's risers to the upper and lower rails, as shares of the band's
#: height (it stands among the gate rows, mostly over the middle).
B_LONE_SHARES = (0.5, 0.55)
#: A spine riser's shares of the band's height, from its driver's channel up
#: to the upper stack and down to the lower: where the gate rows stand over
#: the latch rows alone, and where ``PRECHN``'s own rows stand at both ends.
RISER_SHARES, RISER_SHARES_ROWS = (0.65, 0.45), (0.55, 0.55)
#: The spine's pins, by the net the band brings to them.
_SPINE_PINS = {"PRECHN": ("PRECHN", "PRECHN_R"), "SAE": ("SAE",), "wrena": ("WRENA",), "wrenan": ("WRENAN",)}


def track_ohm(fingers: float) -> float:
    """18 nm M2 across `fingers` gates."""
    return OHM_PER_UM["M2"] * fingers * GATE_PITCH_NM / 1000


def tapped_gate_ohm(fingers: float) -> float:
    """A contacted gate from end to end: its track and its strip side by side."""
    strip = STRIP_OHM * fingers
    return strip * track_ohm(fingers) / (strip + track_ohm(fingers))


def band_height_um(spec: MacroSpec) -> float:
    """The centre band's height, um, to within a seventh of the drawn one:
    mostly above it, the most at 2 bits."""
    foot, bit = (10.3, 0.17) if spec.prechn_rows else (11.6, 0.09)
    return foot + bit * spec.bits + 0.005 * spec.wordlines


# ── Where the rows put each net ───────────────────────────────────────────────
def _spine_xs(spec: MacroSpec, net: str) -> list[float]:
    """The x of `net`'s pins on the spine, um from the control end's left."""
    io = io_spec()
    middle = (spec.control_width_nm - SUPPLY_MARGIN_NM) / 2
    return [(middle + io.pin_positions[pin][1][0] - io.width / 2) / 1000 for pin in _SPINE_PINS.get(net, (net,))]


@cache
def _items(spec: MacroSpec) -> tuple[Item, ...]:
    """The control end's row cells as `centre.build_centre_band` has them."""
    exported = {*_SPINE_PINS, *(f"B[{j}]" for j in range(4)), *spec.rank.inputs, *macro_pins(spec)}
    exported |= {pin for pin in io_spec().pin_positions if pin.startswith("YSEL")}
    spine = round(sum(_spine_xs(spec, "PRECHN")) / 2 * 1000)
    return tuple(control_items(spec, spec.control_row_nm, exported, spine))


@cache
def _driver_xs(spec: MacroSpec) -> dict[str, float]:
    """The x of the middle of each net's driver, um from the control end's
    left.  A net with several (the ``PRECHN`` rows, the ``B`` units) has its
    last one's."""
    return {
        item.nets.get(gate.out, gate.out): (item.x + item.spec.out_x(gate)) / 1000
        for item in _items(spec) if not item.latch for gate in item.spec.gates
    }  # fmt: skip


def _strip_ends(spec: MacroSpec) -> dict[str, tuple[float, float]]:
    """Each strip's ``(outer, inner)`` end, of word slot 0 and of the last, um
    from the control end's left."""
    half_end = getattr(spec, "half_end_nm", 2 * BITCELL_NM)
    outer = (STRIP_OVERHANG_NM + half_end - SUPPLY_MARGIN_NM) / 1000
    inner = outer + spec.wordlines * BITCELL_NM / 1000
    width = (spec.control_width_nm - SUPPLY_MARGIN_NM) / 1000
    return {"L": (outer, inner), "R": (width - outer, width - inner)}


# ── The wires ─────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SpineWires:
    """From a spine line's driver: `trunk_um` of M4 to the riser, then
    `up_um` and `down_um` of M5 to the two stacks' feet, on `tracks` risers."""

    trunk_um: float
    up_um: float
    down_um: float
    tracks: int


def spine_wires(spec: MacroSpec, net: str) -> SpineWires:
    """`net` (``SAE``, ``wrena``, ``YSEL[0]``, ...) from its driver to the stacks.

    ``PRECHN`` is here to `periphery.PRECHN_ROWS_BITS`, a riser to each of the
    spine's two lines; past that it has rows and wires of its own
    (`MacroSpec.prechn_feed_ohm`), as ``SAE`` then has
    (`MacroSpec.sae_feed_ohm`)."""
    up, down = RISER_SHARES_ROWS if spec.prechn_rows else RISER_SHARES
    height = band_height_um(spec)
    xs, driver = _spine_xs(spec, net), _driver_xs(spec)[net]
    trunk = max(abs(x - driver) for x in xs)
    tracks = (
        spec.sae_m5_tracks
        if net == "SAE"
        else getattr(spec, "wrena_m5_tracks", 1)
        if net in ("wrena", "wrenan")
        else len(xs)
    )
    return SpineWires(trunk, up * height, down * height, tracks)


@dataclass(frozen=True)
class BWires:
    """One ``B`` line's wires, um.

    `head` of M4 takes its one driver (`MacroSpec.b_split`: its third stage)
    to the nearer of the two sides, `sides` (left, right) on to each.  With
    units, `links` (upper, lower) of M5 lie between the two, and `across` of
    M4 joins a half's two units' outputs, `between` of M5 a side's.  `feeds`
    (upper, lower) of M5 goes to the rails, M4 along the strips; where a
    riser lands, a rail has `outer[side]` to word slot 0's end and
    `inner[side]` to the last's."""

    head: float
    links: tuple[float, float]
    sides: tuple[float, float]
    feeds: tuple[float, float]
    across: float
    between: float
    outer: dict[str, float]
    inner: dict[str, float]


def b_wires(spec: MacroSpec, line: int) -> BWires:
    """``B[line]``'s wires in the band and along the strips."""
    rail, height = spec.wordlines * BITCELL_NM / 1000, band_height_um(spec)
    ends = _strip_ends(spec)
    if spec.b_split:
        stage = f"B[{line}]_T{len(spec.b_fingers) - 3}"
        places = sorted((it.x + it.spec.pin_x(pin)) / 1000 for it in _items(spec)[: 2 + 2 * spec.b_rows] if not it.latch
                        for pin, net in it.nets.items() if net == stage and pin in it.spec.inputs)  # fmt: skip
        risers = dict(zip("LR", (x / 1000 for x in spec.b_riser_nm[line]), strict=True))
        # Above 96 bits the longer DONE chain pushes the upper channel
        # farther from the B driver (4.66 um drawn at 1024x128).
        up = B_LINK_UP_UM + (1.0 if spec.bits > 96 else 0.0)
        links, feeds = (up, B_LINK_DOWN * height), B_FEED_UM
        across, between = risers["R"] - risers["L"], B_BETWEEN * height
        outer = {s: min(max(abs(risers[s] - ends[s][0]), 0.0), rail) for s in "LR"}
    else:
        stage = f"B[{line}]"
        places = [ends["L"][1], ends["R"][1]]
        up, down = B_LONE_SHARES
        links, feeds, across, between = (0.0, 0.0), (up * height, down * height), 0.0, 0.0
        outer = {s: rail for s in "LR"}
    driver = _driver_xs(spec)[stage]
    to = [abs(x - driver) for x in places]
    head = min(to) if driver < min(places) or driver > max(places) else 0.0
    return BWires(head, links, (to[0] - head, to[1] - head), feeds, across, between,
                  outer, {s: rail - outer[s] for s in "LR"})  # fmt: skip


def sae_link_um(spec: MacroSpec) -> tuple[float, float]:
    """The net from the mode row to ``SAE``'s stages in the driver rows
    (`MacroSpec.sae_link`), um: its M4, by way of a riser under the spine's
    middle, and the M5 to each row, half the band's height."""
    row = next(it for it in _items(spec) if not it.latch and spec.sae_link in it.spec.inputs)
    middle = sum(_spine_xs(spec, "PRECHN")) / 2
    ends = (row.x + row.spec.pin_x(spec.sae_link)) / 1000, _driver_xs(spec)[spec.sae_link]
    return sum(abs(x - middle) for x in ends), band_height_um(spec) / 2


def replica_trunk_um(spec: MacroSpec) -> float:
    """M4 from ``RB``'s driver (with `MacroSpec.b_split`, its third stage) to
    the gates behind it in another row, um: the replica of a ``B`` line's
    trunk.  Nothing where they share a row, on one M2 track."""
    stage = f"RB_T{len(spec.b_fingers) - 3}" if spec.b_split else "RB"
    row = next((it for it in _items(spec) if not it.latch and stage in it.spec.inputs), None)
    if row is None:
        return 0.0
    return abs((row.x + row.spec.pin_x(stage)) / 1000 - _driver_xs(spec)[stage])
