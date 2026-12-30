"""Scalable reduced-netlist BSIM-CMG 107 SPICE bench for 6T 1:1:1 HD macros.

Mirrors the netlist reduction and distributed-RC modeling of
:mod:`chipforge_asap7.sram6t.characterize` for ``sram6t_hd_<words>x<bits>``
(up through ``4096x128`` = 64 KiB / 524,288 bits):

- full periphery (`sram6t_hd.periphery.macro_devices`) with parallel fingers folded
- reduced ``Xreplica`` keeping ``replica_cells`` native ``sram_cell_6t_111_rep``
  cells, folded 1:1:1 replica loads on ``RWLR``, exact 1-fin off-pass-gate loads,
  distributed M2 bitline RC, and ``io6t_hd_spine_block``
- 2 instrumented bit columns (``Xbit0`` near the centre band and ``Xbit_far`` at
  the far end of the 864 nm column stack), each with real ``sram_cell_6t_111``
  cells at ``active_slots``, exact 1-fin off-pass-gate drain/leakage devices for
  omitted wordlines, ``col_cap_6t_111``, ``dummy_sram_6t_111``, and
  ``io6t_hd_spine_block``
- distributed M2 bitline RC, M3 wordline RC (1-fin pass-gate loads on omitted
  columns, 0.864 um column pitch), M3 ``PRECHN``+strap / ``YSEL`` / ``YSELN``
  (2-fin mux/precharge loads), M5 ``SAE``/``wrena``/``wrenan``/``DL``/``DOUT``
  risers, and centre-band wires (`sram6t.band_wires`)
- dual-ammeter supplies (``V_vdd_periph`` and ``V_vdd_col``) for exact full-word
  read/write dynamic energy scaling: ``E_total = E_periph + (bits / 2) * E_2cols``
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Literal

from ..devices.rom_latch import RomAddressLatchRowSpec
from ..devices.rom_timing import RomCorner
from ..devices.rom_wire import OHM_PER_UM
from ..sram1r1w.macro_bench import _crossings, _node, _osdi_netlist
from ..sram6t.band_wires import band_height_um, spine_wires
from ..sram6t.characterize import (
    _LATCH_CLOCK_DEV_RE,
    _LATCH_DEV_RE,
    _SLICE_DEV_RE,
    CAP_M3_FF_PER_UM,
    CAP_M4_FF_PER_UM,
    CAP_M5_FF_PER_UM,
    LADDER_SEGMENTS,
    TRUNK_JOG_UM,
    ReducedCycleResult,
    ReducedMacroNetlist,
    _BandWires,
    _distribute_int,
    _emit_gate_load,
    _emit_pi_ladder,
    _emit_wire,
    _fold_parallel_devices,
    _integrate_window_pj,
    _latch_tap,
    _latch_track_lines,
    _pwl_ps,
    _resolve_wire_model,
    _rom_corner,
    _run_transient,
    _spine_nets,
    default_active_slots,
    resolve_osdi,
    stack_segments,
)
from ..sram6t.macro_bench import Cycle, _drop_shorted, initial_bit
from .cells import (
    BITCELL,
    BITCELL_NETLIST,
    CAP,
    CAP_NETLIST,
    DUMMY,
    DUMMY_NETLIST,
    REPLICA_CELL,
    REPLICA_CELL_NETLIST,
)
from .column import MUX, io_spec
from .column_bench import SLOT_UM, SPINE_ENTRY_UM, bitline_ff
from .periphery import (
    COLUMN_UM,
    PRECHN_FINS_PER_BIT,
    SAE_FINS_PER_BIT,
    SELECT_FINS_PER_BIT,
    SIDES,
    MacroSpec,
    m3_line_ff_per_um,
    macro_devices,
    prechn_chain_idle,
    wordline_net,
    wordline_ohm_per_um,
)
from .replica import replica_nets, replica_slots
from .spine import spine_netlist

__all__ = [
    "ReducedCycleResult",
    "ReducedMacroNetlist",
    "reduced_macro_netlist",
    "resolve_osdi",
    "run_reduced_cycles",
]

_WRENA_FINS_PER_BIT = 12


@cache
def _hd_spine_device_count() -> int:
    text = spine_netlist(io_spec(), name="io6t_hd_spine_block")
    return sum(1 for ln in text.splitlines() if ln.startswith("M"))


def _full_hd_macro_device_count(spec: MacroSpec) -> int:
    periph = len(macro_devices(spec))
    per_col = 2 * MUX * spec.wordlines * 6 + 2 * MUX * 6 + _hd_spine_device_count()
    end_rows = 12 * (spec.wordlines + 2)
    return periph + (spec.bits + 1) * per_col + end_rows


def _scaled_bitcell_111_subckt(name: str, mult: int) -> str:
    """1:1:1 HD bitcell subcircuit with every transistor's ``NFIN`` scaled by ``mult``."""
    return (
        f".SUBCKT {name} wl bl bln vdd vss\n"
        f"N0 q qb vss vss nmos_sram L=20n NFIN={mult} NF=1\n"
        f"N1 qb q vss vss nmos_sram L=20n NFIN={mult} NF=1\n"
        f"N2 q qb vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
        f"N3 qb q vdd vdd pmos_sram L=20n NFIN={mult} NF=1\n"
        f"N4 q wl bl vss nmos_sram L=20n NFIN={mult} NF=1\n"
        f"N5 qb wl bln vss nmos_sram L=20n NFIN={mult} NF=1\n"
        f".ENDS {name}\n"
    )


def _reduced_hd_column_subckt(
    spec: MacroSpec,
    *,
    col_name: str,
    bit_index: int,
    active_slots: tuple[int, ...],
    bottom: bool,
    top: bool,
    wire_model: Literal["rc", "bench", "none"],
) -> tuple[str, int]:
    active_set = set(active_slots)
    pins = [
        *(f"wl_{k}" for k in active_slots),
        *(f"wl_r_{k}" for k in active_slots),
        *(f"{net}_{r}" for net in ("ysel", "yseln") for r in range(MUX)),
        "prechn",
        *(f"{net}_r_{r}" for net in ("ysel", "yseln") for r in range(MUX)),
        "prechn_r",
        "sae",
        "d",
        "wrena",
        "wrenan",
        "q",
        "vdd",
        "vss",
    ]
    body: list[str] = []
    n_trans = 0
    w = spec.wordlines
    bl_len_um = w * SLOT_UM + SPINE_ENTRY_UM
    bl_r_ohm = OHM_PER_UM["M2"] * bl_len_um
    bl_c_ff = bitline_ff(spec.column)

    for side_idx, (side_char, suffix) in enumerate((("l", ""), ("r", "_r"))):
        for r in range(MUX):
            bl_root = f"bl{suffix}_{r}"
            bln_root = f"bln{suffix}_{r}"
            if wire_model == "rc":
                rc_bl, bl_taps = _emit_pi_ladder(
                    f"bl{side_char}{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss"
                )
                rc_bln, bln_taps = _emit_pi_ladder(
                    f"bln{side_char}{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss"
                )
                body.extend(rc_bl)
                body.extend(rc_bln)
            else:
                bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
                bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)
                if wire_model == "bench":
                    body.append(f"C_{bl_root} {bl_root} vss {bl_c_ff:.4f}f")
                    body.append(f"C_{bln_root} {bln_root} vss {bl_c_ff:.4f}f")

            def _tap_idx(slot: int) -> int:
                frac = (w - 1 - slot + 0.5) / w
                return max(0, min(LADDER_SEGMENTS, round(frac * LADDER_SEGMENTS)))

            for k in active_slots:
                ti = _tap_idx(k)
                body.append(
                    f"X{side_char}_{r}_{k} wl{suffix}_{k} {bl_taps[ti]} {bln_taps[ti]} "
                    f"vdd vss {BITCELL}"
                )
                n_trans += 6

            # Omitted passive 1:1:1 bitcells -> 1-fin nmos_sram off-pass-gates.
            omit_n0_by_tap: Counter[int] = Counter()
            omit_n1_by_tap: Counter[int] = Counter()
            for k in range(w):
                if k in active_set:
                    continue
                addr = side_idx * (w * MUX) + k * MUX + r
                val = initial_bit(addr, bit_index)
                ti = _tap_idx(k) if wire_model == "rc" else 0
                if val == 0:
                    omit_n0_by_tap[ti] += 1
                else:
                    omit_n1_by_tap[ti] += 1
            for ti in sorted(set(omit_n0_by_tap) | set(omit_n1_by_tap)):
                n0 = omit_n0_by_tap[ti]
                n1 = omit_n1_by_tap[ti]
                if n0 > 0:
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bl0 {bl_taps[ti]} vss vss vss "
                        f"nmos_sram L=20n NFIN={n0} NF=1"
                    )
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bln0 {bln_taps[ti]} vss vdd vss "
                        f"nmos_sram L=20n NFIN={n0} NF=1"
                    )
                    n_trans += 2
                if n1 > 0:
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bl1 {bl_taps[ti]} vss vdd vss "
                        f"nmos_sram L=20n NFIN={n1} NF=1"
                    )
                    body.append(
                        f"Npg_{side_char}{r}_t{ti}_bln1 {bln_taps[ti]} vss vss vss "
                        f"nmos_sram L=20n NFIN={n1} NF=1"
                    )
                    n_trans += 2

            body.append(f"X{side_char}_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss {CAP}")
            body.append(f"X{side_char}_dummy_{r} {bln_taps[0]} vdd vss {DUMMY}")
            n_trans += 2

        # End-row active wordline gate loads (1-fin nmos_rvt per end row on each active WL).
        end_mult = int(bottom) + int(top)
        if end_mult > 0:
            for k in active_slots:
                body.append(
                    f"Nend_{side_char}_{k} vss wl{suffix}_{k} vss vss "
                    f"nmos_rvt L=20n NFIN={end_mult} NF=1"
                )
                n_trans += 1

    spine_pins = [
        *(
            tok
            for r in range(MUX)
            for tok in (f"bl_{r}", f"bln_{r}", f"ysel_{r}", f"yseln_{r}")
        ),
        "prechn",
        *(
            tok
            for r in range(MUX)
            for tok in (f"bl_r_{r}", f"bln_r_{r}", f"ysel_r_{r}", f"yseln_r_{r}")
        ),
        "prechn_r",
        "sae",
        "d",
        "wrena",
        "wrenan",
        "q",
        "vdd",
        "vss",
    ]
    body.append(f"Xspine {' '.join(spine_pins)} io6t_hd_spine_block")
    n_trans += _hd_spine_device_count()
    text = f".SUBCKT {col_name} {' '.join(pins)}\n" + "\n".join(body) + f"\n.ENDS {col_name}\n"
    return text, n_trans


def _reduced_hd_replica_subckt(
    spec: MacroSpec,
    *,
    wire_model: Literal["rc", "bench", "none"],
) -> tuple[str, list[str], int, tuple[tuple[str, int], ...]]:
    left_slots, right_slots = replica_slots(spec)
    n_rep = len(left_slots)
    n_extra = len(right_slots)
    w = spec.wordlines
    bl_len_um = w * SLOT_UM + SPINE_ENTRY_UM
    bl_r_ohm = OHM_PER_UM["M2"] * bl_len_um
    bl_c_ff = bitline_ff(spec.column)

    extra_subckts: list[str] = []
    if n_rep > 1:
        extra_subckts.append(_scaled_bitcell_111_subckt(f"rep_hd_load_l_{n_rep}", n_rep))
    if n_extra > 1:
        extra_subckts.append(_scaled_bitcell_111_subckt(f"rep_hd_load_r_{n_extra}", n_extra))

    name = f"col6t_hd_replica_red_x{w}_r{n_rep}"
    pins = ("rwlr", "prechn", "rbl", "rpq", "vdd", "vss")
    body: list[str] = []
    n_trans = 0
    active_ic_cells: list[tuple[str, int]] = []

    for r in range(MUX):
        bl_root = "rbl" if r == 0 else f"bl_{r}"
        bln_root = f"bln_{r}"
        if wire_model == "rc":
            rc_bl, bl_taps = _emit_pi_ladder(f"rbl_l{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss")
            rc_bln, bln_taps = _emit_pi_ladder(f"rbln_l{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss")
            body.extend(rc_bl)
            body.extend(rc_bln)
        else:
            bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
            bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)
            if wire_model == "bench" and r == 0:
                body.append(f"C_rblr {bl_root} vss {bl_c_ff:.4f}f")

        if r == 0:
            for k in range(n_rep):
                ti = LADDER_SEGMENTS if wire_model == "rc" else 0
                body.append(f"Xl_0_{k} rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {REPLICA_CELL}")
                n_trans += 6
        else:
            ti = LADDER_SEGMENTS if wire_model == "rc" else 0
            sub = f"rep_hd_load_l_{n_rep}" if n_rep > 1 else BITCELL
            body.append(f"Xl_{r}_rep rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {sub}")
            active_ic_cells.append((f"xm.xreplica.xl_{r}_rep", 0))
            n_trans += 6

        n_omit = w - n_rep
        if n_omit > 0:
            if wire_model == "rc":
                for step, cnt in enumerate(_distribute_int(n_omit, LADDER_SEGMENTS), start=1):
                    if cnt > 0:
                        body.append(
                            f"Npg_l{r}_s{step}_bl {bl_taps[step]} vss vdd vss "
                            f"nmos_sram L=20n NFIN={cnt} NF=1"
                        )
                        body.append(
                            f"Npg_l{r}_s{step}_bln {bln_taps[step]} vss vss vss "
                            f"nmos_sram L=20n NFIN={cnt} NF=1"
                        )
                        n_trans += 2
            else:
                body.append(f"Npg_l{r}_bl {bl_root} vss vdd vss nmos_sram L=20n NFIN={n_omit} NF=1")
                body.append(f"Npg_l{r}_bln {bln_root} vss vss vss nmos_sram L=20n NFIN={n_omit} NF=1")
                n_trans += 2

        body.append(f"Xl_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss {CAP}")
        body.append(f"Xl_dummy_{r} {bln_taps[0]} vdd vss {DUMMY}")
        n_trans += 2

    for r in range(MUX):
        bl_root = f"bl_r_{r}"
        bln_root = f"bln_r_{r}"
        if wire_model == "rc":
            rc_bl, bl_taps = _emit_pi_ladder(f"rbl_r{r}", bl_root, bl_r_ohm, bl_c_ff, gnd="vss")
            rc_bln, bln_taps = _emit_pi_ladder(f"rbln_r{r}", bln_root, bl_r_ohm, bl_c_ff, gnd="vss")
            body.extend(rc_bl)
            body.extend(rc_bln)
        else:
            bl_taps = [bl_root] * (LADDER_SEGMENTS + 1)
            bln_taps = [bln_root] * (LADDER_SEGMENTS + 1)

        if n_extra > 0:
            ti = LADDER_SEGMENTS if wire_model == "rc" else 0
            sub = f"rep_hd_load_r_{n_extra}" if n_extra > 1 else BITCELL
            body.append(f"Xr_{r}_rep rwlr {bl_taps[ti]} {bln_taps[ti]} vdd vss {sub}")
            active_ic_cells.append((f"xm.xreplica.xr_{r}_rep", 0))
            n_trans += 6

        n_omit = w - n_extra
        if n_omit > 0:
            if wire_model == "rc":
                for step, cnt in enumerate(_distribute_int(n_omit, LADDER_SEGMENTS), start=1):
                    if cnt > 0:
                        body.append(
                            f"Npg_r{r}_s{step}_bl {bl_taps[step]} vss vdd vss "
                            f"nmos_sram L=20n NFIN={cnt} NF=1"
                        )
                        body.append(
                            f"Npg_r{r}_s{step}_bln {bln_taps[step]} vss vss vss "
                            f"nmos_sram L=20n NFIN={cnt} NF=1"
                        )
                        n_trans += 2
            else:
                body.append(f"Npg_r{r}_bl {bl_root} vss vdd vss nmos_sram L=20n NFIN={n_omit} NF=1")
                body.append(f"Npg_r{r}_bln {bln_root} vss vss vss nmos_sram L=20n NFIN={n_omit} NF=1")
                n_trans += 2

        body.append(f"Xr_cap_{r} {bln_taps[LADDER_SEGMENTS]} vdd vss {CAP}")
        body.append(f"Xr_dummy_{r} {bln_taps[0]} vdd vss {DUMMY}")
        n_trans += 2

    # 1-fin nmos_rvt per end row on each RWLR slot.
    rwlr_end_fins = 2 * (n_rep + n_extra)
    if rwlr_end_fins > 0:
        body.append(f"Nend_rwlr vss rwlr vss vss nmos_rvt L=20n NFIN={rwlr_end_fins} NF=1")
        n_trans += 1

    r_nets = replica_nets(spec)

    def _rpin(p: str) -> str:
        v = r_nets[p]
        if v == "VDD":
            return "vdd"
        if v == "VSS":
            return "vss"
        if v == "PRECHN":
            return "prechn"
        if v == "RPQ":
            return "rpq"
        return _node(v)

    spine_pins = [
        *(
            tok
            for r in range(MUX)
            for tok in (
                "rbl" if r == 0 else f"bl_{r}",
                f"bln_{r}",
                _rpin(f"YSEL[{r}]"),
                _rpin(f"YSELN[{r}]"),
            )
        ),
        "prechn",
        *(
            tok
            for r in range(MUX)
            for tok in (
                f"bl_r_{r}",
                f"bln_r_{r}",
                _rpin(f"YSEL_R[{r}]"),
                _rpin(f"YSELN_R[{r}]"),
            )
        ),
        "prechn",
        "vss",
        "vss",
        "vss",
        "vdd",
        "rpq",
        "vdd",
        "vss",
    ]
    body.append(f"Xspine {' '.join(spine_pins)} io6t_hd_spine_block")
    n_trans += _hd_spine_device_count()
    text = f".SUBCKT {name} {' '.join(pins)}\n" + "\n".join(body) + f"\n.ENDS {name}\n"
    return text, extra_subckts, n_trans, tuple(active_ic_cells)


def reduced_macro_netlist(
    spec: MacroSpec,
    *,
    active_slots: Sequence[int] | None = None,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench", "none"] | None = None,
) -> ReducedMacroNetlist:
    """Build a topology-preserving reduced BSIM-CMG 107 netlist for an HD ``MacroSpec``."""
    wm = _resolve_wire_model(wire_rc, wire_model)
    slots = (
        default_active_slots(spec)
        if active_slots is None
        else tuple(sorted({int(s) for s in active_slots}))
    )
    if not slots or any(not 0 <= s < spec.wordlines for s in slots):
        raise ValueError(f"active_slots {slots!r} outside 0..{spec.wordlines - 1}")
    active_set = set(slots)

    h_u = len(spec.halves["U"])
    h_l = len(spec.halves["L"])
    bit_near = 0
    if spec.bits == 2:
        bit_far = 1
        far_half = "L"
        near_bottom, near_top = True, True
        far_bottom, far_top = True, True
        omitted_u = 0
        omitted_l = 0
    else:
        bit_far = h_u - 1
        far_half = "U"
        near_bottom, near_top = True, False
        far_bottom, far_top = False, True
        omitted_u = h_u - 2
        omitted_l = h_l
    watched_set = {bit_near, bit_far}

    din_re = re.compile(r"^DIN<(\d+)>$")
    kept_din_chunk_slots: set[tuple[int, int]] = set()
    latch_rows = spec.latch_rows
    omitted_din_by_tap: Counter[tuple[int, str]] = Counter()
    for c_idx, chunk in enumerate(spec.access_latches):
        for k_idx, (d_net, _q_net) in enumerate(chunk):
            m = din_re.match(d_net)
            if m is not None:
                b = int(m[1])
                if b in watched_set:
                    kept_din_chunk_slots.add((c_idx, k_idx))
                else:
                    tap = _latch_tap(latch_rows[c_idx], k_idx) if wm == "rc" else ""
                    omitted_din_by_tap[c_idx, tap] += 1

    row_wiring = (spec.prechn_row_wiring or {}) if wm == "rc" else {}
    band = _BandWires(spec) if wm == "rc" else None
    row_wires = {net.lower(): f"{net.lower()}_{tag}" for net, (tag, _, _) in row_wiring.items()}

    all_periph = macro_devices(spec)
    raw_kept: list[tuple[str, str, str, str, str, str, int, int]] = []
    slice_gate_loads: Counter[tuple[str, int, str, Literal["lo", "hi"]]] = Counter()
    models: set[str] = {"nmos_rvt", "pmos_rvt", "nmos_sram", "pmos_sram"}

    for d in all_periph:
        sm = _SLICE_DEV_RE.match(d.name)
        if sm is not None:
            slot = int(sm[3])
            if slot not in active_set:
                if d.gate.startswith(("PS[", "B[")):
                    bias: Literal["lo", "hi"] = "lo" if d.model.startswith("n") else "hi"
                    net = _node(d.gate)
                    if band and d.gate.startswith("B["):
                        net = band.rail_node(sm[1], sm[2], slot)
                    slice_gate_loads[d.model, d.length, net, bias] += d.fins
                continue

        lm = _LATCH_DEV_RE.match(d.name)
        supply_net = "vdd_p"
        if lm is not None:
            c_idx, k_idx = int(lm[1]), int(lm[3])
            d_pin = spec.access_latches[c_idx][k_idx][0]
            dm = din_re.match(d_pin)
            if dm is not None:
                if (c_idx, k_idx) not in kept_din_chunk_slots:
                    continue
                supply_net = "vdd_c"

        def _map_rail(n: str, vdd_target: str = supply_net) -> str:
            if n == "VDD":
                return vdd_target
            if n == "VSS":
                return "vss"
            return _node(n)

        dn, gn, sn, bn = (
            _map_rail(d.drain),
            _map_rail(d.gate),
            _map_rail(d.source),
            _map_rail(d.bulk),
        )
        gn = row_wires.get(gn, gn)
        if wm == "rc":
            if lm is not None and gn in (f"a{c_idx}_ck", f"a{c_idx}_ckp"):
                gn += _latch_tap(latch_rows[c_idx], k_idx)
            elif gn == "lck" and _LATCH_CLOCK_DEV_RE.match(d.name):
                gn = "lck_w"
            if sm is not None and d.gate.startswith("B["):
                gn = band.rail_node(sm[1], sm[2], int(sm[3]))
            dn, gn, sn = (
                band.node(d.name, t, n) for t, n in (("drain", dn), ("gate", gn), ("source", sn))
            )
        if len({dn, gn, sn, bn}) == 1:
            continue
        models.add(d.model)
        raw_kept.append((_node(d.name), dn, gn, sn, bn, d.model, d.length, d.fins))

    folded_periph = _fold_parallel_devices(raw_kept)

    base_cdl = "\n".join(
        (
            BITCELL_NETLIST,
            REPLICA_CELL_NETLIST,
            CAP_NETLIST,
            DUMMY_NETLIST,
            spine_netlist(io_spec(), name="io6t_hd_spine_block").replace(".END\n", ""),
        )
    )
    base_osdi, base_models = _osdi_netlist(_drop_shorted(base_cdl))
    models.update(base_models)

    col_near_name = f"col6t_hd_red_near_x{spec.wordlines}"
    col_far_name = f"col6t_hd_red_far_x{spec.wordlines}"
    col_near_subckt, n_col_near = _reduced_hd_column_subckt(
        spec,
        col_name=col_near_name,
        bit_index=bit_near,
        active_slots=slots,
        bottom=near_bottom,
        top=near_top,
        wire_model=wm,
    )
    col_far_subckt, n_col_far = _reduced_hd_column_subckt(
        spec,
        col_name=col_far_name,
        bit_index=bit_far,
        active_slots=slots,
        bottom=far_bottom,
        top=far_top,
        wire_model=wm,
    )
    rep_subckt, rep_extras, n_rep_trans, rep_ic_cells = _reduced_hd_replica_subckt(
        spec, wire_model=wm
    )
    rep_subckt_name = f"col6t_hd_replica_red_x{spec.wordlines}_r{spec.replica_cells}"

    top_pins = (
        "clk",
        "ceb",
        "web",
        *(f"addr_{k}" for k in range(spec.address_bits)),
        f"din_{bit_near}",
        f"din_{bit_far}",
        f"dout_{bit_near}",
        f"dout_{bit_far}",
        "vdd_p",
        "vdd_c",
        "vss",
    )
    subckt_name = f"{spec.name}_red"
    top_body: list[str] = []
    n_top_trans = 0

    for name, dn, gn, sn, bn, model, length, fins in folded_periph:
        top_body.append(f"N{name} {dn} {gn} {sn} {bn} {model} L={length}n NFIN={fins} NF=1")
        n_top_trans += 1

    for idx, ((model, length, net, bias), fins) in enumerate(sorted(slice_gate_loads.items())):
        n_top_trans += _emit_gate_load(
            top_body,
            models,
            f"sl_{idx}",
            net,
            model,
            fins,
            bias=bias,
            vdd_node="vdd_p",
            gnd_node="vss",
            length=f"{length}n",
        )

    latch_spec = RomAddressLatchRowSpec(latches=1)
    for (c_idx, tap), n_om in sorted(omitted_din_by_tap.items()):
        for clock in ("ck", "ckp"):
            for flavor, fins, bias in (("p", latch_spec.p_fins, "hi"), ("n", latch_spec.n_fins, "lo")):
                n_top_trans += _emit_gate_load(
                    top_body,
                    models,
                    f"din_{clock}{c_idx}{tap}_{flavor}",
                    f"a{c_idx}_{clock}{tap}",
                    f"{flavor}mos_rvt",
                    n_om * fins,
                    bias=bias,
                    vdd_node="vdd_p",
                    gnd_node="vss",
                )

    if wm == "rc":
        for c_idx, row in enumerate(latch_rows):
            for clock in ("ck", "ckp"):
                top_body += _latch_track_lines(row, f"a{c_idx}_{clock}")
        top_body += band.lines()
        lck_ohm, lck_ff = spec.lck_wire
        top_body.append(f"R_lck_wire lck lck_w {lck_ohm:.4f}")
        top_body.append(f"C_lck_wire_a lck vss {lck_ff / 2:.5f}f")
        top_body.append(f"C_lck_wire_b lck_w vss {lck_ff / 2:.5f}f")

    near_wl: dict[tuple[str, int], str] = {}
    far_wl: dict[tuple[str, int], str] = {}
    near_sae, far_sae = "sae", "sae"
    near_wrena, far_wrena = "wrena", "wrena"
    near_wrenan, far_wrenan = "wrenan", "wrenan"
    near_dl, far_dl = f"dl_{bit_near}", f"dl_{bit_far}"
    near_q, far_q = f"dout_{bit_near}", f"dout_{bit_far}"
    rblr_rep_net = "rblr"

    omitted_total = omitted_u + omitted_l
    ctrl_w_um = spec.control_width_nm / 1000.0
    ctrl_h_um = 5.0 + 0.14 * spec.bits + 0.025 * spec.wordlines
    total_latches = 2 + spec.address_bits + spec.bits

    # Wordlines: 1-fin pass gates (2 fins/cell * 4 rows = 8 fins/col vs 16 in 1:2:2).
    wl_fins_per_col = MUX * 2
    for half, n_cols_half, n_omit_half in (("U", h_u, omitted_u), ("L", h_l, omitted_l)):
        seg = stack_segments(n_cols_half)
        wl_len_um = n_cols_half * COLUMN_UM
        wl_r_ohm = spec.wordline_ohm_per_um * wl_len_um
        wl_c_ff = wl_len_um * spec.wordline_wire_ff_per_um
        for side in SIDES:
            for k in slots:
                root = _node(wordline_net(half, side, k))
                if wm == "rc":
                    rc_lines, taps = _emit_pi_ladder(
                        f"wl_{half.lower()}{side.lower()}_{k}",
                        root,
                        wl_r_ohm,
                        wl_c_ff,
                        segments=seg,
                        gnd="vss",
                    )
                    top_body.extend(rc_lines)
                else:
                    taps = [root] * (seg + 1)
                    if wm == "bench":
                        top_body.append(f"C_{root} {root} vss {wl_c_ff:.4f}f")

                if half == "U":
                    near_wl[side, k] = taps[0] if spec.bits >= 3 else taps[seg]
                    if far_half == "U":
                        far_wl[side, k] = taps[seg]
                elif far_half == "L":
                    far_wl[side, k] = taps[seg]

                if n_omit_half > 0:
                    if wm == "rc":
                        tap_indices = (
                            list(range(1, seg))
                            if half == "U" and far_half == "U"
                            else list(range(1, seg + 1))
                        )
                        shares = _distribute_int(n_omit_half, len(tap_indices))
                        for ti, cols_here in zip(tap_indices, shares, strict=True):
                            if cols_here > 0:
                                n_top_trans += _emit_gate_load(
                                    top_body,
                                    models,
                                    f"wl_{half.lower()}{side.lower()}{k}_t{ti}",
                                    taps[ti],
                                    "nmos_sram",
                                    cols_here * wl_fins_per_col,
                                    bias="split",
                                    vdd_node="vdd_p",
                                    gnd_node="vss",
                                )
                    else:
                        n_top_trans += _emit_gate_load(
                            top_body,
                            models,
                            f"wl_{half.lower()}{side.lower()}{k}",
                            root,
                            "nmos_sram",
                            n_omit_half * wl_fins_per_col,
                            bias="split",
                            vdd_node="vdd_p",
                            gnd_node="vss",
                        )

                if half == "L" and far_half != "L":
                    n_top_trans += _emit_gate_load(
                        top_body,
                        models,
                        f"wl_end_{half.lower()}{side.lower()}{k}",
                        taps[seg] if wm == "rc" else root,
                        "nmos_rvt",
                        2,
                        bias="lo",
                        vdd_node="vdd_p",
                        gnd_node="vss",
                    )

    near_line: dict[str, str] = {}
    far_line: dict[str, str] = {}

    def _feet(net: str) -> tuple[str, str]:
        feed = {"prechn": spec.prechn_feed_ohm, "sae": spec.sae_feed_ohm}.get(net)
        if feed is not None:
            tracks = spec.sae_m5_tracks if net == "sae" else 2 * spec.prechn_m5_tracks
            for half, ohm in zip("ul", feed, strict=True):
                top_body.append(f"R_feed_{half}_{net} {net} {net}_f{half} {ohm:.4f}")
            top_body.append(
                f"C_feed_{net} {net} vss {tracks * band_height_um(spec) * CAP_M5_FF_PER_UM:.4f}f"
            )
            return f"{net}_fu", f"{net}_fl"
        at = {_node(n): n for n in _spine_nets()}[net]
        w = spine_wires(spec, at)
        top_body.extend(_emit_wire(f"trunk_{net}", net, f"{net}_t", m4=w.trunk_um + TRUNK_JOG_UM))
        for half, um in (("u", w.up_um), ("l", w.down_um)):
            top_body.extend(
                _emit_wire(f"riser_{half}_{net}", f"{net}_t", f"{net}_f{half}", m5=um, tracks=w.tracks)
            )
        return f"{net}_fu", f"{net}_fl"

    if wm == "rc":
        u_riser_um = max(0.5, h_u - 1) * COLUMN_UM
        l_riser_um = max(0.5, h_l - 1) * COLUMN_UM
        seg_u, seg_l = stack_segments(h_u), stack_segments(h_l)
        for net, n_fins_col, p_fins_col in (
            ("sae", 6, 12),
            ("wrena", _WRENA_FINS_PER_BIT, 0),
            ("wrenan", 6, 6),
        ):
            n_tracks = spec.sae_m5_tracks if net == "sae" else spec.wrena_m5_tracks
            r_m5_eff = OHM_PER_UM["M5"] / n_tracks
            foot_u, foot_l = _feet(net)
            c_m5_eff = CAP_M5_FF_PER_UM * n_tracks
            u_lines, u_taps = _emit_pi_ladder(
                f"m5u_{net}", foot_u, r_m5_eff * u_riser_um, c_m5_eff * u_riser_um, segments=seg_u, gnd="vss"
            )
            top_body.extend(u_lines)
            if net == "sae":
                near_sae = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_sae = u_taps[seg_u]
            elif net == "wrena":
                near_wrena = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_wrena = u_taps[seg_u]
            else:
                near_wrenan = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
                if far_half == "U":
                    far_wrenan = u_taps[seg_u]

            if omitted_u > 0:
                shares = _distribute_int(omitted_u, seg_u - 1)
                for idx, cols_here in enumerate(shares, start=1):
                    if cols_here > 0:
                        if n_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body, models, f"{net}_u{idx}_n", u_taps[idx],
                                "nmos_rvt", cols_here * n_fins_col, bias="lo", vdd_node="vdd_p", gnd_node="vss",
                            )
                        if p_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body, models, f"{net}_u{idx}_p", u_taps[idx],
                                "pmos_rvt", cols_here * p_fins_col, bias="hi", vdd_node="vdd_p", gnd_node="vss",
                            )

            l_lines, l_taps = _emit_pi_ladder(
                f"m5l_{net}", foot_l, r_m5_eff * l_riser_um, c_m5_eff * l_riser_um, segments=seg_l, gnd="vss"
            )
            top_body.extend(l_lines)
            if far_half == "L":
                if net == "sae":
                    far_sae = l_taps[seg_l]
                elif net == "wrena":
                    far_wrena = l_taps[seg_l]
                else:
                    far_wrenan = l_taps[seg_l]
            if omitted_l > 0:
                shares = _distribute_int(omitted_l, seg_l)
                for idx, cols_here in enumerate(shares, start=1):
                    if cols_here > 0:
                        if n_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body, models, f"{net}_l{idx}_n", l_taps[idx],
                                "nmos_rvt", cols_here * n_fins_col, bias="lo", vdd_node="vdd_p", gnd_node="vss",
                            )
                        if p_fins_col:
                            n_top_trans += _emit_gate_load(
                                top_body, models, f"{net}_l{idx}_p", l_taps[idx],
                                "pmos_rvt", cols_here * p_fins_col, bias="hi", vdd_node="vdd_p", gnd_node="vss",
                            )

        dl_near_um = 0.5 * COLUMN_UM
        dl_far_um = max(0.5, h_u - 1) * COLUMN_UM if far_half == "U" else 0.5 * COLUMN_UM
        rc_dln, t_dln = _emit_pi_ladder(
            "dl_near", near_dl, OHM_PER_UM["M5"] * dl_near_um, CAP_M5_FF_PER_UM * dl_near_um, gnd="vss"
        )
        rc_dlf, t_dlf = _emit_pi_ladder(
            "dl_far", far_dl, OHM_PER_UM["M5"] * dl_far_um, CAP_M5_FF_PER_UM * dl_far_um, gnd="vss"
        )
        top_body.extend(rc_dln + rc_dlf)
        near_dl, far_dl = t_dln[LADDER_SEGMENTS], t_dlf[LADDER_SEGMENTS]

        dout_near_um = 1.0 * COLUMN_UM
        dout_far_um = h_u * COLUMN_UM
        near_q, far_q = f"q_int_{bit_near}", f"q_int_{bit_far}"
        rc_qn, _ = _emit_pi_ladder(
            "dout_near", near_q, OHM_PER_UM["M5"] * dout_near_um, CAP_M5_FF_PER_UM * dout_near_um,
            gnd="vss", far_node=f"dout_{bit_near}",
        )
        rc_qf, _ = _emit_pi_ladder(
            "dout_far", far_q, OHM_PER_UM["M5"] * dout_far_um, CAP_M5_FF_PER_UM * dout_far_um,
            gnd="vss", far_node=f"dout_{bit_far}",
        )
        top_body.extend(rc_qn + rc_qf)

        rc_rbl, t_rbl = _emit_pi_ladder(
            "rblr_band", "rblr", OHM_PER_UM["M5"] * 2.0, CAP_M5_FF_PER_UM * 2.0, segments=2, gnd="vss"
        )
        top_body.extend(rc_rbl)
        rblr_rep_net = t_rbl[2]

        def _through_line(net: str, model: str, fins_col: int, ohm_um: float, ff_um: float) -> None:
            nonlocal n_top_trans
            foot_u, foot_l = _feet(net)
            u_lines, u_taps = _emit_pi_ladder(
                f"m3u_{net}", foot_u, ohm_um * u_riser_um, ff_um * u_riser_um, segments=seg_u, gnd="vss"
            )
            l_lines, l_taps = _emit_pi_ladder(
                f"m3l_{net}", foot_l, ohm_um * l_riser_um, ff_um * l_riser_um, segments=seg_l, gnd="vss"
            )
            top_body.extend(u_lines + l_lines)
            for tag, taps, shares in (
                ("u", u_taps, _distribute_int(omitted_u, seg_u - 1)),
                ("l", l_taps, _distribute_int(omitted_l, seg_l)),
            ):
                for idx, cols_here in enumerate(shares, start=1):
                    n_top_trans += _emit_gate_load(
                        top_body, models, f"{net}_{tag}{idx}", taps[idx], model,
                        cols_here * fins_col, bias="hi", vdd_node="vdd_p", gnd_node="vss",
                    )
            near_line[net] = u_taps[0] if spec.bits >= 3 else u_taps[seg_u]
            far_line[net] = u_taps[seg_u] if far_half == "U" else l_taps[seg_l]

        m3_ohm = OHM_PER_UM["M3"]
        _through_line(
            "prechn", "pmos_rvt", PRECHN_FINS_PER_BIT,
            wordline_ohm_per_um(spec.prechn_m3_nm) / 2, 2 * m3_line_ff_per_um(spec.prechn_m3_nm),
        )
        for net, (tag, ohms, ff) in row_wiring.items():
            near = net.lower()
            top_body.append(f"R_{near}_{tag} {near} {row_wires[near]} {ohms:.4f}")
            top_body.append(f"C_{near}_{tag}_a {near} vss {ff / 2:.5f}f")
            top_body.append(f"C_{near}_{tag}_b {row_wires[near]} vss {ff / 2:.5f}f")
        for side_sfx in ("", "_r"):
            for r in range(MUX):
                _through_line(f"ysel{side_sfx}_{r}", "nmos_rvt", SELECT_FINS_PER_BIT, m3_ohm, CAP_M3_FF_PER_UM)
                _through_line(f"yseln{side_sfx}_{r}", "pmos_rvt", SELECT_FINS_PER_BIT, m3_ohm, CAP_M3_FF_PER_UM)

        n_rep_l, n_rep_r = replica_slots(spec)
        c_rwlr_wire = ((len(n_rep_l) + len(n_rep_r)) * SLOT_UM + 2.0) * CAP_M4_FF_PER_UM
        top_body.append(f"C_rwlr_wire rwlr vss {c_rwlr_wire:.4f}f")

        c_clk_wire = (ctrl_w_um + 0.55 * ctrl_h_um) * CAP_M4_FF_PER_UM + 0.03 * total_latches
        c_ceb_wire = (0.35 * ctrl_w_um + 0.5) * CAP_M4_FF_PER_UM
        c_web_wire = (0.45 * ctrl_w_um + 0.5) * CAP_M4_FF_PER_UM
        c_addr_wire = (0.55 * ctrl_w_um + 0.8) * CAP_M4_FF_PER_UM
        c_din_wire = (0.45 * ctrl_w_um + 0.15 * ctrl_h_um) * CAP_M4_FF_PER_UM
        top_body.append(f"C_pin_clk clk vss {c_clk_wire:.4f}f")
        top_body.append(f"C_pin_ceb ceb vss {c_ceb_wire:.4f}f")
        top_body.append(f"C_pin_web web vss {c_web_wire:.4f}f")
        for k in range(spec.address_bits):
            top_body.append(f"C_pin_addr_{k} addr_{k} vss {c_addr_wire:.4f}f")
        for b in (bit_near, bit_far):
            top_body.append(f"C_pin_din_{b} din_{b} vss {c_din_wire:.4f}f")
    else:
        if omitted_total > 0:
            n_top_trans += _emit_gate_load(
                top_body, models, "sae_n", "sae", "nmos_rvt", omitted_total * 6,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "sae_p", "sae", "pmos_rvt", omitted_total * 12,
                bias="hi", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrena_n", "wrena", "nmos_rvt", omitted_total * _WRENA_FINS_PER_BIT,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrenan_n", "wrenan", "nmos_rvt", omitted_total * 6,
                bias="lo", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "wrenan_p", "wrenan", "pmos_rvt", omitted_total * 6,
                bias="hi", vdd_node="vdd_p", gnd_node="vss",
            )
            n_top_trans += _emit_gate_load(
                top_body, models, "prechn_col", "prechn", "pmos_rvt", omitted_total * PRECHN_FINS_PER_BIT,
                bias="hi", vdd_node="vdd_p", gnd_node="vss",
            )
            for side_sfx in ("", "_r"):
                for r in range(MUX):
                    n_top_trans += _emit_gate_load(
                        top_body, models, f"ysel{side_sfx}_{r}", f"ysel{side_sfx}_{r}",
                        "nmos_rvt", omitted_total * SELECT_FINS_PER_BIT,
                        bias="hi", vdd_node="vdd_p", gnd_node="vss",
                    )
                    n_top_trans += _emit_gate_load(
                        top_body, models, f"yseln{side_sfx}_{r}", f"yseln{side_sfx}_{r}",
                        "pmos_rvt", omitted_total * SELECT_FINS_PER_BIT,
                        bias="hi", vdd_node="vdd_p", gnd_node="vss",
                    )

    def _col_conn(
        wl_map: Mapping[tuple[str, int], str],
        line: Mapping[str, str],
        sae_n: str,
        d_n: str,
        wrena_n: str,
        wrenan_n: str,
        q_n: str,
    ) -> str:
        def at(net: str) -> str:
            return line.get(net, net)

        conns = [
            *(wl_map["L", k] for k in slots),
            *(wl_map["R", k] for k in slots),
            *(at(f"{net}_{r}") for net in ("ysel", "yseln") for r in range(MUX)),
            at("prechn"),
            *(at(f"{net}_r_{r}") for net in ("ysel", "yseln") for r in range(MUX)),
            at("prechn"),
            sae_n,
            d_n,
            wrena_n,
            wrenan_n,
            q_n,
            "vdd_c",
            "vss",
        ]
        return " ".join(conns)

    top_body.append(
        f"Xbit0 {_col_conn(near_wl, near_line, near_sae, near_dl, near_wrena, near_wrenan, near_q)} "
        f"{col_near_name}"
    )
    top_body.append(
        f"Xbit_far {_col_conn(far_wl, far_line, far_sae, far_dl, far_wrena, far_wrenan, far_q)} "
        f"{col_far_name}"
    )
    top_body.append(f"Xreplica rwlr prechn {rblr_rep_net} rpq vdd_p vss {rep_subckt_name}")

    top_subckt = (
        f".SUBCKT {subckt_name} {' '.join(top_pins)}\n"
        + "\n".join(top_body)
        + f"\n.ENDS {subckt_name}\n"
    )
    netlist = "\n".join(
        [base_osdi, *rep_extras, col_near_subckt, col_far_subckt, rep_subckt, top_subckt]
    )

    local = {
        "CLKB": 1, "ARMED": 1, "ARMB": 0, "SET": 0, "REQB": 1, "REQ": 0,
        "EN": 1, "PN": 1, "ERN": 1, "EV0": 0, "SN": 1, "DONE": 0,
        "EVB": 1, "READY": 0,
    }
    local |= {f"DL{i}": i % 2 for i in range(spec.done_delay - 1)}
    idle_nodes = {f"xm.c_{k.lower()}": v for k, v in local.items()}
    idle_nodes |= {f"xm.{k.lower()}": v for k, v in prechn_chain_idle(spec).items()}
    idle_nodes |= {f"xm.{far}": idle_nodes[f"xm.{near}"] for near, far in row_wires.items()}
    idle_nodes |= {
        "xm.e_ck": 1,
        "xm.cebl": 1,
        "xm.ce": 0,
        **{f"xm.a{c_idx}_ck": 1 for c_idx in range(len(spec.access_latches))},
        **{f"xm.a{c_idx}_ckp": 0 for c_idx in range(len(spec.access_latches))},
        "xm.lck": 0,
        "xm.prechn": 0,
        "xm.wlen": 0,
        "xm.sample": 0,
        "xm.sae": 0,
        "xm.wrena": 0,
        "xm.wrenan": 1,
        "xm.xbit0.xspine.ol_y2": 0,
        "xm.xbit_far.xspine.ol_y2": 0,
        "xm.rwlr": 0,
        "xm.r_rpwn": 1,
        "xm.rblr": 1,
        "xm.xreplica.xspine.ol_y2": 0,
    }

    full_count = _full_hd_macro_device_count(spec)
    reduced_count = n_top_trans + n_col_near + n_col_far + n_rep_trans
    ratio = 1.0 - reduced_count / full_count
    stats = {
        "full_devices": full_count,
        "reduced_devices": reduced_count,
        "reduction_pct": round(100.0 * ratio, 2),
        "active_slots": list(slots),
        "watched_bits": [bit_near, bit_far],
        "wire_model": wm,
        "sae_fins_per_bit": SAE_FINS_PER_BIT,
        "sae_m5_tracks": spec.sae_m5_tracks,
    }
    return ReducedMacroNetlist(
        spec=spec,
        active_slots=slots,
        bit_near=bit_near,
        bit_far=bit_far,
        wire_model=wm,
        subckt_name=subckt_name,
        pins=top_pins,
        netlist=netlist,
        models=frozenset(models),
        full_device_count=full_count,
        reduced_device_count=reduced_count,
        reduction_ratio=ratio,
        reduction_stats=stats,
        idle_nodes=idle_nodes,
        active_replica_rows=rep_ic_cells,
        far_sae_node=f"xm.{far_sae}",
    )


def run_reduced_cycles(
    spec: MacroSpec,
    cycles: Sequence[Cycle],
    corner: str | RomCorner,
    osdi: Path,
    out: Path,
    *,
    period: float = 2.0,
    slew_ns: float = 0.02,
    load_ff: float = 2.0,
    wire_rc: bool = True,
    wire_model: Literal["rc", "bench", "none"] | None = None,
    active_slots: Sequence[int] | None = None,
    max_step_ps: float = 2.0,
    subtract_quiet_leakage: bool = True,
    measure_sense: bool = True,
    timeout_s: float = 900.0,
) -> ReducedCycleResult:
    """Simulate a clocked sequence on the reduced 6T 1:1:1 HD macro netlist."""
    if isinstance(corner, str):
        _, c_obj = _rom_corner(corner)
    else:
        c_obj = corner

    needed_slots = set(default_active_slots(spec) if active_slots is None else active_slots)
    for cyc in cycles:
        for addr in (cyc.write, cyc.read):
            if addr is not None:
                needed_slots.add(int(spec.location(addr)["wordline"]))
    red = reduced_macro_netlist(
        spec, active_slots=sorted(needed_slots), wire_rc=wire_rc, wire_model=wire_model
    )

    period_ps = period * 1000.0
    ramp_ps = slew_ns * 1000.0
    a = spec.address_bits
    steps: dict[str, list[tuple[float, int]]] = {
        "clk": [(0.0, 0)],
        "ceb": [(0.0, 1)],
        "web": [(0.0, 1)],
        **{f"addr_{k}": [(0.0, 0)] for k in range(a)},
        f"din_{red.bit_near}": [(0.0, 0)],
        f"din_{red.bit_far}": [(0.0, 0)],
    }
    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        t_in = edge - 0.5 * period_ps
        steps["clk"] += [(edge, 1), (edge + 0.5 * period_ps, 0)]
        addr = cyc.write if cyc.write is not None else cyc.read
        steps["ceb"].append((t_in, 0 if addr is not None else 1))
        steps["web"].append((t_in, 0 if cyc.write is not None else 1))
        if addr is not None:
            for k in range(a):
                steps[f"addr_{k}"].append((t_in, (addr >> k) & 1))
        if cyc.write is not None:
            for b in red.watched_bits:
                steps[f"din_{b}"].append((t_in, (cyc.data >> b) & 1))
    end_ps = (len(cycles) + 1) * period_ps
    steps["ceb"].append((end_ps - 0.5 * period_ps, 1))
    steps["web"].append((end_ps - 0.5 * period_ps, 1))
    stim_pwl = {pin: _pwl_ps(pts, c_obj.vdd, ramp_ps) for pin, pts in steps.items()}

    watch = [
        "clk",
        f"dout_{red.bit_near}",
        f"dout_{red.bit_far}",
        "i(v_vdd_periph)",
        "i(v_vdd_col)",
        *(
            f"xm.{_node(wordline_net(h, s, sl))}"
            for h in ("U", "L")
            for s in SIDES
            for sl in red.active_slots
        ),
    ]
    watched_addrs = sorted(
        {addr for cyc in cycles for addr in (cyc.write, cyc.read) if addr is not None}
    )
    for addr in watched_addrs:
        for b in red.watched_bits:
            inst = red.cell_instance(addr, b)
            watch.extend((f"{inst}.q", f"{inst}.qb"))

    sense_pairs = {}
    if measure_sense:
        watch.append(red.far_sae_node)
        for addr in watched_addrs:
            loc = spec.location(addr)
            suffix = "_r" if loc["side"] == "R" else ""
            pair = tuple(f"xm.xbit_far.{net}{suffix}_{loc['row']}" for net in ("bl", "bln"))
            sense_pairs[addr] = pair
            watch.extend(node for node in pair if node not in watch)

    stop_ps = (len(cycles) + 1.5) * period_ps
    sim = _run_transient(
        red,
        c_obj,
        osdi,
        out,
        stim_pwl=stim_pwl,
        stop_ps=stop_ps,
        watch=watch,
        load_ff=load_ff,
        max_step_ps=max_step_ps,
        timeout_s=timeout_s,
    )

    half_v = c_obj.vdd / 2.0
    memory = {
        (addr, b): initial_bit(addr, b)
        for addr in watched_addrs
        for b in red.watched_bits
    }
    reads: list[dict[str, Any]] = []
    writes: list[dict[str, Any]] = []
    clk_qs: list[float] = []
    margins: list[float] = []
    cycle_energies: list[dict[str, float]] = []
    read_es: list[float] = []
    write_es: list[float] = []

    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        end = edge + period_ps - 20.0
        t_win_end = edge + period_ps
        e_p = _integrate_window_pj(
            sim.time_ps, sim.traces["i(v_vdd_periph)"], c_obj.vdd,
            edge - 20.0, t_win_end - 20.0, subtract_quiet=subtract_quiet_leakage,
        )
        e_2c = _integrate_window_pj(
            sim.time_ps, sim.traces["i(v_vdd_col)"], c_obj.vdd,
            edge - 20.0, t_win_end - 20.0, subtract_quiet=subtract_quiet_leakage,
        )
        e_tot = e_p + (spec.bits / 2.0) * e_2c
        cycle_energies.append(
            {"cycle": float(n), "e_periph_pj": e_p, "e_2cols_pj": e_2c, "e_total_pj": e_tot}
        )

        if cyc.read is not None:
            read_es.append(e_tot)
            delays: list[float] = []
            ok = True
            for b in red.watched_bits:
                exp_b = memory[(cyc.read, b)]
                got_b = int(sim.at(f"dout_{b}", end) > half_v)
                ok &= got_b == exp_b
                hits = _crossings(sim.time_ps, sim.traces[f"dout_{b}"], half_v)
                hits = hits[(hits > edge) & (hits < end)]
                if len(hits):
                    delays.append(float(hits[0] - edge))
            clk_qs.extend(delays)
            sense = {}
            if measure_sense:
                up = sim.crossing(red.far_sae_node, edge, end, rising=True)
                down = sim.crossing(red.far_sae_node, up, end, rising=False) if up is not None else None
                bl, bln = sense_pairs[cyc.read]
                sense = {
                    "far_sae_ps": round(down - up, 2) if down is not None else 0.0,
                    "far_split_mv": round(1000 * abs(sim.at(bl, up) - sim.at(bln, up)), 1) if up is not None else None,
                }
            reads.append(
                {
                    "cycle": n,
                    "address": cyc.read,
                    **sense,
                    "ok": ok,
                    "clk_to_dout_ps": round(max(delays), 2) if delays else None,
                    "energy_pj": round(e_tot, 5),
                }
            )
        if cyc.write is not None:
            write_es.append(e_tot)
            where = spec.location(cyc.write)
            ok = True
            margin: float | None = None
            for b in red.watched_bits:
                want = (cyc.data >> b) & 1
                memory[(cyc.write, b)] = want
                inst = red.cell_instance(cyc.write, b)
                stored_b = int(sim.at(f"{inst}.q", end) > sim.at(f"{inst}.qb", end))
                ok &= stored_b == want
                wl_node = f"xm.{_node(wordline_net(spec.half_of(b), str(where['side']), int(where['wordline'])))}"
                falls = _crossings(sim.time_ps, sim.traces[wl_node], half_v)
                falls = falls[(falls > edge) & (falls < end)]
                q_diff = sim.traces[f"{inst}.q"] - sim.traces[f"{inst}.qb"]
                flips = _crossings(sim.time_ps, q_diff, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(flips) and len(falls) >= 2:
                    m = float(falls[1] - flips[-1])
                    margin = m if margin is None else min(margin, m)
            if margin is not None:
                margins.append(margin)
            writes.append(
                {
                    "cycle": n,
                    "address": cyc.write,
                    "data": cyc.data,
                    "ok": ok,
                    "margin_ps": round(margin, 2) if margin is not None else None,
                    "energy_pj": round(e_tot, 5),
                }
            )

    final_ps = (len(cycles) + 1.4) * period_ps
    final_ok = all(
        int(sim.at(f"{red.cell_instance(addr, b)}.q", final_ps) > sim.at(f"{red.cell_instance(addr, b)}.qb", final_ps))
        == val
        for (addr, b), val in memory.items()
    )
    passed = final_ok and all(r["ok"] for r in reads) and all(w["ok"] for w in writes)
    return ReducedCycleResult(
        corner=c_obj.name,
        period_ns=period,
        reads=reads,
        writes=writes,
        clk_to_dout_ps=round(max(clk_qs), 2) if clk_qs else None,
        min_write_margin_ps=round(min(margins), 2) if margins else None,
        read_energy_pj=round(sum(read_es) / len(read_es), 5) if read_es else None,
        write_energy_pj=round(sum(write_es) / len(write_es), 5) if write_es else None,
        per_cycle_energy_pj=cycle_energies,
        passed=passed,
    )
