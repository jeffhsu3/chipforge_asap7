"""The 1R1W macro band's control end: both ports' latches and gates in rows.

Everything the centre band holds besides the strips and the two rank rows
(`chipforge_asap7.sram1r1w.periphery`): each port's enable latch on ``CLK``
and access latches on its ``PRECHN``, both controllers, the literal row and
both select rows.  The gates are packed into `GateRowSpec` rows no wider than
the control end, and the latches cut into rows as `MacroSpec.access_latches`
cuts them, so the drawn rows are `periphery.macro_devices`'s.

The rows are stacked and wired by the 6T control end's router
(`chipforge_asap7.sram6t.control_end.route_control_end`): rows in facing
pairs, an M4 channel between each pair, M5 risers where a net crosses
channels or leaves the block.
"""

from __future__ import annotations

from typing import Any

from ..devices.gate_row import Gate
from ..devices.rom_latch import RomAddressLatchRowSpec
from ..sram6t.control_end import (
    ControlEnd,
    Item,
    Target,
    _pack,
    _renamed,
    route_control_end,
)
from .periphery import GATE_PITCH_NM, LATCH_CLOCKS, PORTS, MacroSpec

__all__ = ["INPUT_PIN_PITCH", "build_control_end", "control_gates", "control_items"]

#: Least number of M4 tracks between two input pins at the band's edge.
INPUT_PIN_PITCH = 2

#: Each controller's pins on the macro's nets (as `periphery.macro_devices`).
CONTROLLER_NETS = {
    "W": {"CLK": "CLK", "EB": "WE", "PRECHN": "wprechn", "EVAL": "wrena", "SAMPLE": "WEN", "EVB": "wrenan"},
    "R": {"CLK": "CLK", "EB": "RE", "RBL": "RBLR", "PRECHN": "rprechn", "EVAL": "REN", "SAMPLE": "sae"},
}  # fmt: skip


def control_gates(spec: MacroSpec) -> list[Gate]:
    """Every band gate outside the rank, on the macro's nets: the controllers
    (their own nets ``CW_``/``CR_``), the literals and the select rows
    (``WS_``/``RS_``)."""
    gates: list[Gate] = []
    for port in PORTS:
        gates += _renamed(spec.controllers[port], f"C{port}_", CONTROLLER_NETS[port])
    gates += _renamed(spec.literals, "N_", {})
    for port in PORTS:
        gates += _renamed(spec.select_rows[port], f"{port}S_", {})
    return gates


def _latch_items(spec: MacroSpec, max_width: int, name: str) -> dict[str, list[Item]]:
    """The latch rows by group: ``"E"`` the enable latches, and the groups of
    `MacroSpec.access_latches`."""
    enables = {"PRECHN": "CLK"}
    for k, port in enumerate(PORTS):
        enables |= {f"D<{k}>": f"{port}EB", f"Q<{k}>": f"{port}EBL"}
    groups = {"E": [Item(f"{name}_le", RomAddressLatchRowSpec(latches=len(PORTS)), enables)]}
    for group, chunks in spec.access_latches.items():
        groups[group] = []
        for c, chunk in enumerate(chunks):
            nets = {"PRECHN": LATCH_CLOCKS[group]}
            for k, (d, q) in enumerate(chunk):
                nets |= {f"D<{k}>": d, f"Q<{k}>": q}
            groups[group].append(Item(f"{name}_l{group.lower()}{c}", RomAddressLatchRowSpec(latches=len(chunk)), nets))
    for it in (it for items in groups.values() for it in items):
        if it.width > max_width:
            raise ValueError(f"{it.name}: {it.width} nm of latches in a control end {max_width} nm wide")
    return groups


def control_items(spec: MacroSpec, max_width: int, exported: set[str]) -> list[Item]:
    """The control end's row cells, bottom to top: the lower half's ``DIN``
    latches, the enable latches, the read then the write address latches,
    the gate rows, and the upper
    half's ``DIN`` latches, so each half's ``DL`` risers run from their
    rows to their own edge and can share tracks (`route_control_end`'s
    `partial`)."""
    name = f"sram1r1w_ctl_{spec.words}x{spec.bits}"
    groups = _latch_items(spec, max_width, name)
    latch_ins = {n for items in groups.values() for item in items for pin, n in item.nets.items()
                 if pin == "PRECHN" or pin.startswith("D<")}  # fmt: skip
    rows = _pack(control_gates(spec), exported | latch_ins, max_width, name)
    gates = [Item(row.name, row, {p: p for p in [*row.inputs, *row.outputs]}) for row in rows]
    # The read address latches stand below the write's: each RAL<k> leaves
    # down and each WAL<k> up (to the rank rows), so the two share a track.
    order = [*groups["DL"], *groups["E"], *groups["R"], *groups["W"]]
    # Rows 2k + 1 and 2k + 2 stand back to back, and a latch row's clock M3
    # reaches its edge at the same x in every latch row: two latch rows on
    # different clocks may not meet there, so a gate row goes between them.
    items: list[Item] = []
    for it in [*order, None, *groups["DU"]]:
        if it is None:  # the gate rows left
            items += gates
            gates = []
            continue
        if items and len(items) % 2 == 0 and items[-1].latch and items[-1].nets["PRECHN"] != it.nets["PRECHN"]:
            if not gates:
                raise RuntimeError("no gate row to stand between two latch rows")
            items.append(gates.pop(0))
        items.append(it)
    return items


def build_control_end(
    spec: MacroSpec, library: Any, x0: float, x1: float, targets: list[Target], edge: set[str],
    blocked: tuple[float, ...] = (), y_track: int = 12,
) -> ControlEnd:  # fmt: skip
    """The control end from `x0` to `x1` (um); see `route_control_end`."""
    width_nm = round((x1 - x0) * 1000)
    exported = {t.net for t in targets} | edge
    items = control_items(spec, width_nm - GATE_PITCH_NM, exported)
    name = f"sram1r1w_ctl_{spec.words}x{spec.bits}"
    # The inputs' pins two tracks apart: on adjacent tracks their V4s and M5
    # up from the edge crowd one another (V4 cut spacing, M5 end-of-line).
    return route_control_end(items, name, library, x0, x1, targets, edge, blocked, y_track, partial=True,
                             edge_pitch=INPUT_PIN_PITCH)  # fmt: skip
