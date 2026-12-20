"""BSIM-CMG 107 SPICE verification for the ASAP7 6T 1:1:1 HD bitcell and array.

Provides two complementary ngspice/OSDI benches:

1. :func:`run_bitcell_dc_bench` — DC butterfly Static Noise Margin (Hold SNM,
   Read SNM, Write Margin), read current (``I_read``), and static leakage
   (``I_leak``) across corners (``typical``, ``slow``, ``fast``), with optional
   wordline underdrive or negative bitline write-assist sweeps.
2. :func:`run_array_transient_bench` — Full transient write/read/half-select
   verification on the exact LVS-verified :func:`half_netlist` (real
   ``sram_cell_6t_111``, ``col_cap_6t_111``, ``dummy_sram_6t_111``, and
   ``end_row`` devices plus calibrated M2 bitline wire capacitance
   ``0.200 fF/um``), checking write flip time, read bitline split, worst-case
   unaddressed/half-selected cell hold margin, and zero bit errors across the
   whole array.

Usage::

    uv run python -m chipforge_asap7.sram6t_hd.array_bench --wordlines 8 --corners typical slow fast
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..devices.rom_timing import CORNERS, WIRE_FF_PER_UM, RomCorner, default_osdi
from ..devices.spice import _osdi_command_path, translate_asap7_model
from ..sram1r1w.column_bench import _node, _pwl, spice_netlist
from .array import WORDLINE_M3_NM, half_netlist
from .cells import CELL_WIDTH_NM

__all__ = [
    "DEFAULT_ARRAY_SEQUENCE",
    "ArrayAccess",
    "ArrayBenchResult",
    "ArrayTiming",
    "BitcellDcResult",
    "bitline_wire_ff",
    "run_array_transient_bench",
    "run_bitcell_dc_bench",
]

SLOT_UM = CELL_WIDTH_NM / 1000.0  # 0.108 um per wordline slot
#: Overhead past active cells (cap stub + dummy + tap + IO entry), um.
ARRAY_BL_OVERHEAD_UM = 0.216 + 0.6


@dataclass(frozen=True)
class BitcellDcResult:
    """DC stability, current, and leakage metrics of one 6T bitcell."""

    corner: str
    vdd_v: float
    temperature_c: float
    pu_fins: int
    pd_fins: int
    pg_fins: int
    vwl_scale: float
    vbl_write_v: float
    hold_snm_mv: float
    read_snm_mv: float
    write_margin_mv: float
    iread_ua: float
    ileak_pa: float


def _snm_from_butterfly(x: np.ndarray, y: np.ndarray) -> float:
    """Symmetric static noise margin (mV) via 45-degree rotated butterfly curves."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    u = (x - y) * inv_sqrt2
    v = (x + y) * inv_sqrt2
    order = np.argsort(u)
    u_s, v_s = u[order], v[order]
    u_grid = np.linspace(0.0, float(np.max(u_s)), 500)
    v_hi = np.interp(u_grid, u_s, v_s)
    v_lo = np.interp(-u_grid, u_s, v_s)
    return float(np.max(v_lo - v_hi) * inv_sqrt2) * 1000.0


def _write_margin_from_curves(
    x: np.ndarray,
    y_read: np.ndarray,
    y_write0: np.ndarray,
) -> float:
    """Write static noise margin (mV) from read-side and write-0-side VTCs."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    o1 = np.argsort(x - y_read)
    u1, v1 = (x - y_read)[o1] * inv_sqrt2, (x + y_read)[o1] * inv_sqrt2
    o2 = np.argsort(y_write0 - x)
    u2, v2 = (y_write0 - x)[o2] * inv_sqrt2, (y_write0 + x)[o2] * inv_sqrt2
    lo = max(float(u1[0]), float(u2[0]), 0.0)
    hi = min(float(u1[-1]), float(u2[-1]))
    ug = np.linspace(lo, hi, 400)
    gap = np.interp(ug, u1, v1) - np.interp(ug, u2, v2)
    return float(np.min(gap) * inv_sqrt2) * 1000.0


def run_bitcell_dc_bench(
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    pu_fins: int = 1,
    pd_fins: int = 1,
    pg_fins: int = 1,
    vwl_scale: float = 1.0,
    vbl_write_v: float = 0.0,
    timeout_s: float = 30.0,
) -> BitcellDcResult:
    """Measure Hold SNM, Read SNM, Write Margin, I_read, and I_leak in BSIM-CMG 107."""
    out.mkdir(parents=True, exist_ok=True)
    vdd = corner.vdd
    vwl = vdd * vwl_scale
    card_path = corner.model_card() if callable(corner.model_card) else corner.model_card
    card_text = Path(card_path).read_text()
    models = "\n".join(
        translate_asap7_model(card_text, m) for m in ("nmos_sram", "pmos_sram")
    )
    (out / "models.pm").write_text(models)

    deck = f"""* 6T {pu_fins}:{pd_fins}:{pg_fins} DC butterfly, Iread, and Ileak ({corner.name})
.include models.pm
.temp {corner.temperature_c:g}
Vdd vdd 0 {vdd:g}

* Hold half-cell (WL = 0, BL = VDD)
Npd_h qb_h q_in 0 0 nmos_sram L=20n NFIN={pd_fins}
Npu_h qb_h q_in vdd vdd pmos_sram L=20n NFIN={pu_fins}
Npg_h qb_h 0 vdd 0 nmos_sram L=20n NFIN={pg_fins}

* Read half-cell (WL = Vwl, BL = VDD)
Npd_r qb_r q_in 0 0 nmos_sram L=20n NFIN={pd_fins}
Npu_r qb_r q_in vdd vdd pmos_sram L=20n NFIN={pu_fins}
Npg_r qb_r wl_r vdd 0 nmos_sram L=20n NFIN={pg_fins}
Vwl_r wl_r 0 {vwl:g}

* Write-0 half-cell (WL = Vwl, BL = vbl_write_v)
Npd_w0 q_w0 qb_in 0 0 nmos_sram L=20n NFIN={pd_fins}
Npu_w0 q_w0 qb_in vdd vdd pmos_sram L=20n NFIN={pu_fins}
Npg_w0 q_w0 wl_r bl_w0 0 nmos_sram L=20n NFIN={pg_fins}
Vbl_w0 bl_w0 0 {vbl_write_v:g}

* Read cell current (Q = 0, QB = VDD, WL = Vwl, BL = VDD)
Npd_i nq vdd 0 0 nmos_sram L=20n NFIN={pd_fins}
Npu_i nq vdd vdd vdd pmos_sram L=20n NFIN={pu_fins}
Npg_i nq wl_r bl_i 0 nmos_sram L=20n NFIN={pg_fins}
Vbl_i bl_i 0 {vdd:g}

* Standby cell leakage (Q = 0, QB = VDD, WL = 0, BL = BLN = VDD):
* Explicitly biased storage nodes avoid metastable DC convergence at VDD/2.
Vdd_lk vdd_lk 0 {vdd:g}
Vbl_lk bl_lk 0 {vdd:g}
* Off PU on Q=0 side (G=VDD, S=VDD, D=0), off PG on Q=0 side (G=0, D=VDD, S=0),
* off PD on QB=VDD side (G=0, D=VDD, S=0).
Npu_lk 0      vdd_lk vdd_lk vdd_lk pmos_sram L=20n NFIN={pu_fins}
Npg_lk 0      0      bl_lk  0      nmos_sram L=20n NFIN={pg_fins}
Npd_lk vdd_lk 0      0      0      nmos_sram L=20n NFIN={pd_fins}

Vin q_in 0 0
Vinb qb_in 0 0
.control
set num_threads=1
pre_osdi {_osdi_command_path(osdi)}
set wr_singlescale
dc Vin 0 {vdd:g} 0.004
wrdata hold_read.dat v(q_in) v(qb_h) v(qb_r) i(Vbl_i) i(Vdd_lk) i(Vbl_lk)
dc Vinb 0 {vdd:g} 0.004
wrdata write.dat v(qb_in) v(q_w0)
quit
.endc
.end
"""
    (out / "dc_bench.sp").write_text(deck)
    proc = subprocess.run(
        ["ngspice", "-b", "dc_bench.sp"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ngspice dc bench failed:\n{proc.stderr}\n{proc.stdout}")

    d1 = np.loadtxt(out / "hold_read.dat")
    d2 = np.loadtxt(out / "write.dat")
    x, yh, yr = d1[:, 1], d1[:, 2], d1[:, 3]
    iread_ua = float(-d1[0, 4] * 1e6)
    ileak_pa = float(-(d1[0, 5] + d1[0, 6]) * 1e12)
    yw0 = d2[:, 2]

    return BitcellDcResult(
        corner=corner.name,
        vdd_v=vdd,
        temperature_c=corner.temperature_c,
        pu_fins=pu_fins,
        pd_fins=pd_fins,
        pg_fins=pg_fins,
        vwl_scale=vwl_scale,
        vbl_write_v=vbl_write_v,
        hold_snm_mv=round(_snm_from_butterfly(x, yh), 2),
        read_snm_mv=round(_snm_from_butterfly(x, yr), 2),
        write_margin_mv=round(_write_margin_from_curves(x, yr, yw0), 2),
        iread_ua=round(iread_ua, 3),
        ileak_pa=round(ileak_pa, 2),
    )


# ── Array transient bench (LVS-verified half_netlist) ─────────────────────────


@dataclass(frozen=True)
class ArrayAccess:
    """One cycle targeting `(wordline, row)` in a half-array."""

    wordline: int
    row: int
    write: bool = False
    data: int = 0


DEFAULT_ARRAY_SEQUENCE: tuple[ArrayAccess, ...] = (
    ArrayAccess(0, 0, write=True, data=1),
    ArrayAccess(0, 0),
    ArrayAccess(1, 2, write=True, data=0),
    ArrayAccess(1, 2),
    ArrayAccess(3, 3, write=True, data=1),
    ArrayAccess(3, 3),
    ArrayAccess(0, 0, write=True, data=0),
    ArrayAccess(0, 0),
)


@dataclass(frozen=True)
class ArrayTiming:
    """Cycle control timing (ns from each cycle's start)."""

    period: float = 2.0
    precharge_end: float = 0.25
    wordline_rise: float = 0.35
    sense: float = 0.65  # 300 ps WL-to-sense window (matches sram6t column_bench)
    wordline_fall: float = 0.85
    write_end: float = 0.90
    slew: float = 0.02
    max_step_ps: float = 2.0


@dataclass(frozen=True)
class ArrayCycleResult:
    cycle: int
    access: ArrayAccess
    expected: int | None
    ok: bool
    write_flip_ps: float | None
    bitline_split_mv: float | None


@dataclass(frozen=True)
class ArrayBenchResult:
    corner: str
    wordlines: int
    mux: int
    bitline_wire_ff: float
    cycles: list[ArrayCycleResult]
    min_hold_margin_mv: float
    min_hold_cell: tuple[int, int]
    final_errors: list[tuple[int, int]]
    passed: bool


def bitline_wire_ff(wordlines: int) -> float:
    """Lumped M2 bitline wire capacitance (fF) for a `wordlines`-slot half."""
    return WIRE_FF_PER_UM * (wordlines * SLOT_UM + ARRAY_BL_OVERHEAD_UM)


def _init_bit(wordline: int, row: int) -> int:
    return (wordline + row) % 2


def run_array_transient_bench(
    wordlines: int,
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    mux: int = 4,
    sequence: Sequence[ArrayAccess] = DEFAULT_ARRAY_SEQUENCE,
    timing: ArrayTiming | None = None,
    bl_extra_ff: float = 0.0,
    timeout_s: float = 120.0,
) -> ArrayBenchResult:
    """Run write/read/half-select transient simulation on `half_netlist(wordlines, mux)`.

    Every bitline pair has a 3-fin RVT precharge pFET pair (matching ASAP7
    ``BitlineMuxSpec``) and a 6-fin RVT write driver pair; unselected rows
    stay precharged during writes so half-selected cells on the active wordline
    experience realistic full-VDD read-disturb stress.
    """
    timing = timing if timing is not None else ArrayTiming()
    out.mkdir(parents=True, exist_ok=True)
    vdd = corner.vdd
    wire_ff = bitline_wire_ff(wordlines) + bl_extra_ff
    cdl = half_netlist(wordlines, mux, bottom=False, top=False, wordline_m3=WORDLINE_M3_NM)
    netlist_raw, _ = spice_netlist(cdl)
    # Strip 4-terminal shorted supply-only fill transistors (S=D=G=B=supply in
    # cap/dummy); every bitcell and every BL-loading MNB device is retained.
    kept_lines = []
    for line in netlist_raw.splitlines():
        toks = line.split()
        if (
            len(toks) >= 6
            and toks[0].upper().startswith("N")
            and set(toks[1:5]) <= {"vdd", "vss"}
        ):
            continue
        kept_lines.append(line)
    netlist = "\n".join(kept_lines)
    sub_name = f"half_x{wordlines}x{mux}_6t_111_noend"

    card_path = corner.model_card() if callable(corner.model_card) else corner.model_card
    card_text = Path(card_path).read_text()
    models = "\n".join(
        translate_asap7_model(card_text, m)
        for m in ("nmos_sram", "pmos_sram", "nmos_rvt", "pmos_rvt")
    )
    (out / "models.pm").write_text(models)

    # Idealised precharge + write-driver behavioural transistor fixture per row.
    fixture = """\
.subckt row_fixture bl bln prechn wr0 wr1 vdd vss
Np_bl  bl  prechn vdd vdd pmos_rvt L=20n NFIN=6
Np_bln bln prechn vdd vdd pmos_rvt L=20n NFIN=6
Np_eq  bl  prechn bln vdd pmos_rvt L=20n NFIN=4
Nw_bl  bl  wr0    vss vss nmos_rvt L=20n NFIN=8
Nw_bln bln wr1    vss vss nmos_rvt L=20n NFIN=8
.ends row_fixture
"""

    pins = [
        *(_node(f"WL[{k}]") for k in range(wordlines)),
        *(_node(f"BL[{r}]") for r in range(mux)),
        *(_node(f"BLN[{r}]") for r in range(mux)),
        "vdd",
        "0",
    ]
    steps: dict[str, list[tuple[float, int]]] = {
        _node(f"WL[{k}]"): [(0.0, 0)] for k in range(wordlines)
    }
    for r in range(mux):
        steps[f"prechn_{r}"] = [(0.0, 0)]
        steps[f"wr0_{r}"] = [(0.0, 0)]
        steps[f"wr1_{r}"] = [(0.0, 0)]

    def pulse(sig: str, start: float, end: float, active: int = 1) -> None:
        steps[sig] += [(start, active), (end, 1 - active)]

    for n, acc in enumerate(sequence):
        t0 = n * timing.period
        pulse(_node(f"WL[{acc.wordline}]"), t0 + timing.wordline_rise, t0 + timing.wordline_fall)
        if acc.write:
            # Release precharge on the written row and pull down the opposite bitline;
            # keep unselected rows precharged to VDD for worst-case half-select stress.
            pulse(f"prechn_{acc.row}", t0 + timing.precharge_end, t0 + timing.period)
            drv = f"wr1_{acc.row}" if acc.data == 1 else f"wr0_{acc.row}"
            pulse(drv, t0 + timing.wordline_rise, t0 + timing.write_end)
        else:
            for r in range(mux):
                pulse(f"prechn_{r}", t0 + timing.precharge_end, t0 + timing.period)

    lines = [
        f"* 6T 1:1:1 HD half-array transient bench ({wordlines}x{mux}, {corner.name})",
        ".include models.pm",
        netlist,
        fixture,
        f".temp {corner.temperature_c:g}",
        ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 chgtol=1e-16 trtol=3 method=gear rshunt=1e10",
        f"Vsupply vdd 0 {vdd:g}",
        f"Xhalf {' '.join(pins)} {sub_name}",
    ]
    for r in range(mux):
        bl, bln = _node(f"BL[{r}]"), _node(f"BLN[{r}]")
        lines.append(f"Xfix_{r} {bl} {bln} prechn_{r} wr0_{r} wr1_{r} vdd 0 row_fixture")
        lines.append(f"C_{bl} {bl} 0 {wire_ff:.3f}f")
        lines.append(f"C_{bln} {bln} 0 {wire_ff:.3f}f")
        lines.append(f".ic v({bl})={vdd:g} v({bln})={vdd:g}")

    for sig, sig_steps in steps.items():
        sig_steps.sort(key=lambda s: s[0])
        lines.append(f"V_{sig} {sig} 0 {_pwl(sig_steps, vdd, timing.slew)}")

    cells_list = [(k, r) for r in range(mux) for k in range(wordlines)]
    for k, r in cells_list:
        val = _init_bit(k, r)
        inst = f"xhalf.xc_{r}_{k}"
        lines.append(f".ic v({inst}.q)={val * vdd:g} v({inst}.qb)={(1 - val) * vdd:g}")

    watch = [
        *(_node(f"BL[{r}]") for r in range(mux)),
        *(_node(f"BLN[{r}]") for r in range(mux)),
        *(f"xhalf.xc_{r}_{k}.{node}" for k, r in cells_list for node in ("q", "qb")),
    ]
    vectors = " ".join(f"v({w})" for w in watch)
    stop = len(sequence) * timing.period
    lines += [
        ".control",
        "set num_threads=1",
        f"pre_osdi {_osdi_command_path(osdi)}",
        "set wr_singlescale",
        "set wr_vecnames",
        "set numdgt=7",
        f"save {vectors}",
        f"tran {timing.max_step_ps:g}p {stop:g}n 0 {timing.max_step_ps:g}p",
        f"wrdata array_wave.dat {vectors}",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    (out / "array_bench.sp").write_text("\n".join(lines))
    proc = subprocess.run(
        ["ngspice", "-b", "array_bench.sp"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ngspice array bench failed:\n{proc.stderr}\n{proc.stdout}")

    data = np.loadtxt(out / "array_wave.dat", skiprows=1)
    t_ns = data[:, 0] * 1e9
    if t_ns[-1] < stop - 1e-3:
        raise RuntimeError(
            f"ngspice stopped early at {t_ns[-1]:.3f} of {stop:g} ns:\n{proc.stderr}"
        )
    col = {name: data[:, idx + 1] for idx, name in enumerate(watch)}

    state = {(k, r): _init_bit(k, r) for k, r in cells_list}
    cycles_out: list[ArrayCycleResult] = []
    min_hold_mv = float("inf")
    min_hold_cell = (0, 0)

    for n, acc in enumerate(sequence):
        t0 = n * timing.period
        t1 = (n + 1) * timing.period
        mask = (t_ns >= t0) & (t_ns <= t1)
        for k, r in cells_list:
            if acc.write and (k, r) == (acc.wordline, acc.row):
                continue
            vq = col[f"xhalf.xc_{r}_{k}.q"][mask]
            vqb = col[f"xhalf.xc_{r}_{k}.qb"][mask]
            margin = (vq - vqb) if state[(k, r)] == 1 else (vqb - vq)
            m_mv = float(np.min(margin)) * 1000.0
            if m_mv < min_hold_mv:
                min_hold_mv = m_mv
                min_hold_cell = (k, r)

        if acc.write:
            state[(acc.wordline, acc.row)] = acc.data
            q_wave = col[f"xhalf.xc_{acc.row}_{acc.wordline}.q"]
            qb_wave = col[f"xhalf.xc_{acc.row}_{acc.wordline}.qb"]
            wl_t = t0 + timing.wordline_rise
            idx_after = np.where((t_ns >= wl_t) & (t_ns <= t1))[0]
            diff = (q_wave[idx_after] - qb_wave[idx_after]) if acc.data == 1 else (qb_wave[idx_after] - q_wave[idx_after])
            flip_idx = np.where(diff > 0.0)[0]
            flip_ps = float((t_ns[idx_after[flip_idx[0]]] - wl_t) * 1000.0) if len(flip_idx) else None
            end_diff = float(diff[-1])
            ok = flip_ps is not None and end_diff > 0.8 * vdd
            cycles_out.append(
                ArrayCycleResult(n, acc, acc.data, ok, round(flip_ps, 2) if flip_ps is not None else None, None)
            )
        else:
            expected = state[(acc.wordline, acc.row)]
            t_sense = t0 + timing.sense
            bl_v = float(np.interp(t_sense, t_ns, col[_node(f"BL[{acc.row}]")]))
            bln_v = float(np.interp(t_sense, t_ns, col[_node(f"BLN[{acc.row}]")]))
            split_mv = (bl_v - bln_v) * 1000.0 if expected == 1 else (bln_v - bl_v) * 1000.0
            ok = split_mv > 100.0  # > 100 mV differential at 300 ps sense point
            cycles_out.append(ArrayCycleResult(n, acc, expected, ok, None, round(split_mv, 2)))

    final_errors = []
    for k, r in cells_list:
        qv = float(col[f"xhalf.xc_{r}_{k}.q"][-1])
        qbv = float(col[f"xhalf.xc_{r}_{k}.qb"][-1])
        got = 1 if qv > qbv else 0
        if got != state[(k, r)] or abs(qv - qbv) < 0.8 * vdd:
            final_errors.append((k, r))

    passed = all(c.ok for c in cycles_out) and not final_errors and min_hold_mv > 200.0
    return ArrayBenchResult(
        corner=corner.name,
        wordlines=wordlines,
        mux=mux,
        bitline_wire_ff=round(wire_ff, 3),
        cycles=cycles_out,
        min_hold_margin_mv=round(min_hold_mv, 2),
        min_hold_cell=min_hold_cell,
        final_errors=final_errors,
        passed=passed,
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wordlines", type=int, default=8)
    parser.add_argument("--mux", type=int, default=4)
    parser.add_argument("--corners", nargs="+", default=["typical", "slow", "fast"])
    parser.add_argument("--out", type=Path, default=Path("build/sram6t_hd/bench"))
    args = parser.parse_args(argv)
    osdi = default_osdi(args.out)
    summary = {"dc": [], "transient": []}
    for cname in args.corners:
        c = CORNERS[cname]
        dc = run_bitcell_dc_bench(c, osdi, args.out / f"dc_{cname}")
        tr = run_array_transient_bench(args.wordlines, c, osdi, args.out / f"tran_{cname}", mux=args.mux)
        summary["dc"].append(asdict(dc))
        summary["transient"].append(asdict(tr))
        print(
            f"[{cname:7s}] DC: HSNM={dc.hold_snm_mv:.1f}mV RSNM={dc.read_snm_mv:.1f}mV "
            f"WM={dc.write_margin_mv:.1f}mV Iread={dc.iread_ua:.2f}uA Ileak={dc.ileak_pa:.1f}pA"
        )
        reads = [x.bitline_split_mv for x in tr.cycles if not x.access.write]
        writes = [x.write_flip_ps for x in tr.cycles if x.access.write]
        print(
            f"[{cname:7s}] Array {args.wordlines}x{args.mux} (Cbl={tr.bitline_wire_ff:.2f}fF): "
            f"pass={tr.passed} hold_min={tr.min_hold_margin_mv:.1f}mV "
            f"write_ps={writes} read_split_mV={reads}"
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":  # pragma: no cover
    main()
