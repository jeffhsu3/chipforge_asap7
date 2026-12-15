"""The 1R1W macro band's control end: both ports' latches and gates in rows.

Everything the centre band holds besides the strips and the two rank rows
(`chipforge_asap7.sram1r1w.periphery`): each port's enable latch on ``CLK``
and access latches on its ``LCK``, both controllers, the literal row and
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
from .periphery import (
    CONTROLLER_NETS,
    GATE_PITCH_NM,
    LATCH_CLOCKS,
    PORTS,
    RANK_BITS,
    ROW_TAP_REACH_NM,
    MacroSpec,
)

__all__ = ["INPUT_PIN_PITCH", "build_control_end", "control_gates", "control_items"]

#: Least number of M4 tracks between two input pins at the band's edge.
INPUT_PIN_PITCH = 2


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
    `partial`). Past ``RANK_BITS`` (predecoded group lines), the read select
    rows stand below the write latches and the write select rows at the top of
    the gate rows, so every ``RG*`` (down) and ``WG*`` (up) stays in disjoint
    channels and can share M5 tracks over the read IO."""
    name = f"sram1r1w_ctl_{spec.words}x{spec.bits}"
    groups = _latch_items(spec, max_width, name)
    latch_ins = {n for items in groups.values() for item in items for pin, n in item.nets.items()
                 if pin == "PRECHN" or pin.startswith("D<")}  # fmt: skip

    def to_items(
        raw_gates: list[Gate], tag: str, used_elsewhere: frozenset[str] = frozenset()
    ) -> list[Item]:
        rows = _pack(raw_gates, exported | latch_ins | used_elsewhere, max_width, tag)
        return [Item(row.name, row, {p: p for p in [*row.inputs, *row.outputs]}) for row in rows]

    if spec.upper_bits > RANK_BITS:
        ctrl_gates: list[Gate] = []
        for port in PORTS:
            ctrl_gates += _renamed(spec.controllers[port], f"C{port}_", CONTROLLER_NETS[port])
        ctrl_gates += _renamed(spec.literals, "N_", {})
        packs = {
            "rs": _renamed(spec.select_rows["R"], "RS_", {}),
            "c": ctrl_gates,
            "ws": _renamed(spec.select_rows["W"], "WS_", {}),
        }
        # `_pack` makes a net an output pin only if a gate of its own pack (or
        # `exported`) takes it, so each pack is also given the others' inputs:
        # else a net made in one pack and taken in another (the literals'
        # WALN/RALN<k>, the controllers' WEN/REN) stays inside its row, and the
        # select rows' pins for it are wired to nothing.
        packed = {
            tag: to_items(gs, f"{name}_{tag}",
                          frozenset(i for t, other in packs.items() if t != tag for g in other for i in g.ins))
            for tag, gs in packs.items()
        }  # fmt: skip
        rs_items = packed["rs"]
        gates = [*packed["c"], *packed["ws"]]
        order = [*groups["DL"], *groups["E"], *rs_items, *groups["R"], *groups["W"]]
    else:
        gates = to_items(control_gates(spec), name)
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
        if (
            items
            and len(items) % 2 == 0
            and items[-1].latch
            and it.latch
            and items[-1].nets["PRECHN"] != it.nets["PRECHN"]
        ):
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
    width_nm = min(round((x1 - x0) * 1000) - GATE_PITCH_NM, ROW_TAP_REACH_NM)
    exported = {t.net for t in targets} | edge
    items = control_items(spec, width_nm, exported)
    name = f"sram1r1w_ctl_{spec.words}x{spec.bits}"
    # The inputs' pins two tracks apart: on adjacent tracks their V4s and M5
    # up from the edge crowd one another (V4 cut spacing, M5 end-of-line).
    return route_control_end(items, name, library, x0, x1, targets, edge, blocked, y_track, partial=True,
                             edge_pitch=INPUT_PIN_PITCH)  # fmt: skip
