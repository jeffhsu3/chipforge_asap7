"""The 6T 1:1:1 HD centre band's wires as the timing model takes them.

Mirrors :mod:`chipforge_asap7.sram6t.band_wires` (exact same API:
``BWires``, ``SpineWires``, ``b_wires``, ``band_height_um``,
``replica_trunk_um``, ``sae_link_um``, ``spine_wires``, ``tapped_gate_ohm``,
``track_ohm``) for the compacted :mod:`chipforge_asap7.sram6t_hd.control_end`
and 4,482 nm pitch-matched column IO spine, leaving ``sram6t/band_wires.py``
100% untouched for 1:2:2 backwards compatibility.
"""

from __future__ import annotations

from functools import cache

from ..sram6t.band import rank_band_height
from ..sram6t.band_wires import (
    BWires,
    SpineWires,
    tapped_gate_ohm,
    track_ohm,
)
from ..sram6t.control_end import Item
from ..sram6t.periphery import BITCELL_NM, STRIP_OVERHANG_NM, SUPPLY_MARGIN_NM
from .column import io_spec
from .control_end import b_riser_nm, control_items
from .periphery import MacroSpec, macro_pins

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

#: M5 from a compacted driver row's channel to the strips' rails (um), up and
#: down: the upper's crosses the replica column (1.404 um), a rank row, and the
#: upper strip; the lower's crosses only gap 2, a rank row, and the lower strip.
B_FEED_UM = (6.4, 3.8)
#: M5 from the gate rows' middle channel up to the upper B driver rows, down
#: to the lower B driver rows, and between the two halves' B driver rows, as
#: shares of the compacted band height.
B_LINK_UP, B_LINK_DOWN, B_BETWEEN = 0.32, 0.35, 0.46
#: M5 from a lone (non-b_split) B driver to the upper and lower strips' rails
#: as shares of the compacted band height (upper crosses the 1.404 um replica).
B_LONE_SHARES_HD = (0.60, 0.55)
#: A spine riser's shares of the compacted band height, from its driver's
#: channel up to the upper stack and down to the lower.
RISER_SHARES, RISER_SHARES_ROWS = (0.65, 0.45), (0.55, 0.55)
#: The HD spine's pins, by the macro net the band brings to them.
_SPINE_PINS: dict[str, tuple[str, ...]] = {
    "PRECHN": ("PRECHN", "PRECHN_R"),
    "SAE": ("SAE",),
    "wrena": ("WRENA",),
    "wrenan": ("WRENAN",),
    "DLCK": ("DLCK",),
    "DLCKB": ("DLCKB",),
}


def band_height_um(spec: MacroSpec) -> float:
    """Compacted HD centre-band height estimate (um), accurate within ~10% of
    drawn across `32x2 .. 4096x128` without building GDS."""
    strips_h = 2.0 * spec.slice.height / 1000.0
    rank_h = 2.0 * sum(rank_band_height(spec)) / 1000.0  # type: ignore[arg-type]
    rep_h = 1.404
    gaps_h = 0.65
    ctrl_h = (5.8 if spec.b_split else 4.9) + 0.015 * spec.bits
    if spec.wordlines >= 256 and spec.bits <= 64:
        ctrl_h += 0.4
    return strips_h + rank_h + rep_h + gaps_h + ctrl_h


# ── Where the compacted HD rows put each net ──────────────────────────────────
def _spine_xs(spec: MacroSpec, net: str) -> list[float]:
    """The x of `net`'s pins on the HD spine, um from the control end's left."""
    io = io_spec()
    middle = (spec.control_width_nm - SUPPLY_MARGIN_NM) / 2.0
    pins = [p for p in _SPINE_PINS.get(net, (net,)) if p in io.pin_positions]
    if not pins:
        return [middle / 1000.0]
    return [(middle + io.pin_positions[pin][1][0] - io.width / 2.0) / 1000.0 for pin in pins]


@cache
def _items(spec: MacroSpec) -> tuple[Item, ...]:
    """The compacted HD control end's row cells as `sram6t_hd.centre` draws them."""
    io = io_spec()
    exported = {
        *(n for n, ps in _SPINE_PINS.items() if any(p in io.pin_positions for p in ps)),
        *(f"B[{j}]" for j in range(4)),
        "RBLR",
        "RWLR",
        *spec.rank.inputs,
        *(p for p in macro_pins(spec) if not p.startswith(("DIN<", "DOUT<")) and p not in ("VDD", "VSS")),
    }
    exported |= {pin for pin in io.pin_positions if pin.startswith("YSEL")}
    spine = round(sum(_spine_xs(spec, "PRECHN")) / 2.0 * 1000)
    return tuple(control_items(spec, spec.control_width_nm, exported, spine))


@cache
def _driver_xs(spec: MacroSpec) -> dict[str, float]:
    """The x of the middle of each net's driver, um from the control end's left."""
    return {
        item.nets.get(gate.out, gate.out): (item.x + item.spec.out_x(gate)) / 1000.0
        for item in _items(spec)
        if not item.latch
        for gate in item.spec.gates
    }


def _strip_ends(spec: MacroSpec) -> dict[str, tuple[float, float]]:
    """Each strip's `(outer, inner)` end, of word slot 0 and of the last, um
    from the control end's left."""
    half_end = getattr(spec, "half_end_nm", 2 * BITCELL_NM)
    outer = (STRIP_OVERHANG_NM + half_end - SUPPLY_MARGIN_NM) / 1000.0
    inner = outer + spec.wordlines * BITCELL_NM / 1000.0
    width = (spec.control_width_nm - SUPPLY_MARGIN_NM) / 1000.0
    return {"L": (outer, inner), "R": (width - outer, width - inner)}


# ── The wires ─────────────────────────────────────────────────────────────────
def spine_wires(spec: MacroSpec, net: str) -> SpineWires:
    """`net` (`SAE`, `wrena`, `wrenan`, `DLCK`, `DLCKB`, `YSEL[0]`, ...) from
    its compacted control-end driver to the upper and lower stacks."""
    up, down = RISER_SHARES_ROWS if spec.prechn_rows else RISER_SHARES
    height = band_height_um(spec)
    xs, driver = _spine_xs(spec, net), _driver_xs(spec)[net]
    trunk = max(abs(x - driver) for x in xs)
    if net == "SAE":
        tracks = spec.sae_m5_tracks
    elif net in ("wrena", "wrenan"):
        tracks = getattr(spec, "wrena_m5_tracks", 1)
    elif net in ("DLCK", "DLCKB"):
        tracks = getattr(spec, "dlck_m5_tracks", 1)
    else:
        tracks = len(xs)
    return SpineWires(trunk, up * height, down * height, tracks)


def b_wires(spec: MacroSpec, line: int) -> BWires:
    """`B[line]`'s wires in the compacted HD centre band and along the strips."""
    rail, height = spec.wordlines * BITCELL_NM / 1000.0, band_height_um(spec)
    ends = _strip_ends(spec)
    if spec.b_split:
        stage = f"B[{line}]_T{len(spec.b_fingers) - 3}"
        places = sorted(
            {
                (it.x + it.spec.pin_x(pin)) / 1000.0
                for it in _items(spec)
                if not it.latch and ("_b0" in it.name or "_b1" in it.name)
                for pin, net in it.nets.items()
                if net == stage and pin in it.spec.inputs
            }
        )
        risers = dict(zip("LR", (x / 1000.0 for x in b_riser_nm(spec)[line]), strict=True))
        links, feeds = (B_LINK_UP * height, B_LINK_DOWN * height), B_FEED_UM
        across, between = risers["R"] - risers["L"], B_BETWEEN * height
        outer = {s: min(max(abs(risers[s] - ends[s][0]), 0.0), rail) for s in "LR"}
    else:
        stage = f"B[{line}]"
        places = [ends["L"][1], ends["R"][1]]
        up, down = B_LONE_SHARES_HD
        links, feeds, across, between = (0.0, 0.0), (up * height, down * height), 0.0, 0.0
        outer = {s: rail for s in "LR"}
    driver = _driver_xs(spec)[stage]
    to = [abs(x - driver) for x in places]
    head = min(to) if driver < min(places) or driver > max(places) else 0.0
    return BWires(
        head,
        links,
        (to[0] - head, to[1] - head),
        feeds,
        across,
        between,
        outer,
        {s: rail - outer[s] for s in "LR"},
    )


def sae_link_um(spec: MacroSpec) -> tuple[float, float]:
    """The net from the mode row to `SAE`'s stages in the driver rows, um:
    its M4 trunk and the M5 riser to each driver row."""
    row = next(it for it in _items(spec) if not it.latch and spec.sae_link in it.spec.inputs)
    pin_x = (row.x + row.spec.pin_x(spec.sae_link)) / 1000.0
    drv_x = _driver_xs(spec)[spec.sae_link]
    return abs(pin_x - drv_x), band_height_um(spec) / 2.0


def replica_trunk_um(spec: MacroSpec) -> float:
    """M4 from `RB`'s driver (with `b_split`, its third stage) to the replica row, um."""
    stage = f"RB_T{len(spec.b_fingers) - 3}" if spec.b_split else "RB"
    row = next((it for it in _items(spec) if not it.latch and stage in it.spec.inputs), None)
    if row is None:
        return 0.0
    return abs((row.x + row.spec.pin_x(stage)) / 1000.0 - _driver_xs(spec)[stage])
