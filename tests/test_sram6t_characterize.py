"""Unit, reduced-vs-full SPICE accuracy, 3-corner BSIM-CMG 107 SPICE, and OpenSTA tests
for ``chipforge_asap7.sram6t.characterize``.

Coverage:
- ``gdstk``-free import & topology-preserving reduced netlist (``>98%`` reduction on ``512x64``).
- Reduced-vs-full accuracy gate (``<= 5%``) against unreduced ``sram6t/macro_bench.py`` on
  ``64x2`` (TT & SS) and ``128x8`` (TT) for ``clk_q``, write margin, read/write energy,
  and DC static leakage.
- Full 3-corner (``tt``/``ff``/``ss``) BSIM-CMG 107 SPICE characterization of ``sram6t_64x8``
  -> JSON report round-trip -> ``macro_liberty(..., timing=...)`` -> OpenSTA ``read_liberty``
  + ``report_checks`` + ``report_check_types`` + ``report_power`` (0 warnings, 0 errors).
- Honest ``sram6t_512x64`` RC physics check: default ``MacroSpec(64, 64)``
  (auto-sized ``done_delay=15, control_fingers=12``, 2-track parallel M5 ``SAE``,
  14T ``buffered_d=True`` write driver) passes full ``wire_model="rc"`` reads and
  writes (including ``FF -40C``), while an explicit degraded single-track/short-pulse
  override still triggers honest M5 ``SAE`` collapse at ``Xbit_far``.
- CLI ``main()`` argument handling, JSON report emission, and ``--write-lib`` output.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from chipforge_asap7.devices.rom_timing import CORNERS, RomCorner
from chipforge_asap7.devices.rom_wire import FITTED_OHM_PER_UM
from chipforge_asap7.devices.spice import translate_asap7_model
from chipforge_asap7.sram1r1w.macro_bench import _crossings, _node, _osdi_netlist
from chipforge_asap7.sram6t import characterize as char_mod
from chipforge_asap7.sram6t.characterize import (
    _idle_periph_levels,
    _integrate_window_pj,
    _pwl_ps,
    _run_dc_op_nw,
    _run_transient,
    characterize_macro,
    default_active_slots,
    estimate_area_um2,
    measure_energy,
    measure_leakage,
    reduced_macro_netlist,
    resolve_osdi,
    run_reduced_cycles,
)
from chipforge_asap7.sram6t.column import column_netlist
from chipforge_asap7.sram6t.macro_bench import (
    Cycle,
    _cell,
    _drop_shorted,
    render_deck,
)
from chipforge_asap7.sram6t.periphery import (
    MacroSpec,
    macro_cdl,
    macro_devices,
    wordline_net,
)
from chipforge_asap7.sram6t.views import macro_liberty
from chipforge_asap7.sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    SRAM_CORNERS,
    SramCornerTiming,
    load_sram_timing_report,
    save_sram_timing_report,
)

# ── Tool discovery helpers ────────────────────────────────────────────────────


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def _require_spice(external_tool) -> tuple[Path, Path]:
    ngspice = shutil.which("ngspice")
    external_tool(ngspice is not None, "ngspice is not installed")
    try:
        osdi = resolve_osdi()
    except FileNotFoundError as exc:
        external_tool(False, str(exc))
        raise AssertionError("unreachable") from exc
    return Path(ngspice), osdi  # type: ignore[arg-type]


def _run_sta(sta: Path, script: Path) -> str:
    res = subprocess.run(
        [str(sta), "-no_init", "-exit", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "Warning" not in out and "Error" not in out, out
    return out


def _parse_macro_power(stdout: str) -> tuple[float, float, float, float]:
    line = next(ln for ln in stdout.splitlines() if ln.startswith("Macro"))
    parts = line.split()
    return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])


# ── Unreduced reference helpers (for <=5% reduced-vs-full validation) ─────────


def _run_full_macro_with_energy(
    spec: MacroSpec,
    cycles: list[Cycle],
    corner: RomCorner,
    osdi: Path,
    out: Path,
    *,
    period: float = 1.5,
) -> dict[str, float]:
    """Run unreduced ``macro_cdl`` via ``macro_bench.render_deck`` plus ``i(vsupply)``."""
    out.mkdir(parents=True, exist_ok=True)
    netlist, models = _osdi_netlist(_drop_shorted(macro_cdl(spec)))
    card = corner.model_card().read_text()
    (out / "models.pm").write_text(
        "\n".join(translate_asap7_model(card, m) for m in sorted(models)) + "\n"
    )
    deck, watch = render_deck(
        spec,
        cycles,
        corner,
        osdi,
        period,
        netlist,
        wire_estimates=True,
        max_step_ps=2.0,
        klu=True,
    )
    out_lines: list[str] = []
    saved_i = False
    wrote_i = False
    for ln in deck.splitlines():
        if ln.startswith(".save ") and not saved_i:
            ln = ln + " i(vsupply)"
            saved_i = True
        elif ln.startswith("wrdata ") and not wrote_i:
            ln = ln + " i(vsupply)"
            wrote_i = True
        out_lines.append(ln)
    (out / "full.sp").write_text("\n".join(out_lines) + "\n")

    ngspice = shutil.which("ngspice")
    assert ngspice is not None
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    res = subprocess.run(
        [ngspice, "-b", "full.sp"],
        cwd=out,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
        env=env,
    )
    assert res.returncode == 0, (res.stdout + res.stderr)[-500:]

    wfs = sorted(out.glob("waveform*.dat"), key=lambda p: (len(p.name), p.name))
    tables = [np.loadtxt(wf, skiprows=1) for wf in wfs]
    t_ps = tables[0][:, 0] * 1e12
    chunk0_n = min(400, len(watch))
    trace: dict[str, np.ndarray] = {}
    for j in range(chunk0_n):
        trace[watch[j]] = tables[0][:, j + 1]
    trace["i(vsupply)"] = tables[0][:, chunk0_n + 1]
    idx = chunk0_n
    for tbl in tables[1:]:
        for j in range(tbl.shape[1] - 1):
            trace[watch[idx]] = tbl[:, j + 1]
            idx += 1

    half = corner.vdd / 2.0
    period_ps = period * 1000.0
    clk_qs: list[float] = []
    margins: list[float] = []
    read_es: list[float] = []
    write_es: list[float] = []
    i_src = trace["i(vsupply)"]
    for n, cyc in enumerate(cycles):
        edge = (n + 1) * period_ps
        end = edge + period_ps - 20.0
        e_tot = _integrate_window_pj(
            t_ps, i_src, corner.vdd, edge - 20.0, edge + period_ps - 20.0, subtract_quiet=True
        )
        if cyc.read is not None:
            read_es.append(e_tot)
            for b in range(spec.bits):
                hits = _crossings(t_ps, trace[f"dout_{b}"], half)
                hits = hits[(hits > edge) & (hits < end)]
                if len(hits):
                    clk_qs.append(float(hits[0] - edge))
        if cyc.write is not None:
            write_es.append(e_tot)
            where = spec.location(cyc.write)
            for b in range(spec.bits):
                line = (
                    f"xm.{_node(wordline_net(spec.half_of(b), str(where['side']), int(where['wordline'])))}"
                )
                falls = _crossings(t_ps, trace[line], half)
                falls = falls[(falls > edge) & (falls < end)]
                diff = (
                    trace[f"{_cell(spec, cyc.write, b)}.q"]
                    - trace[f"{_cell(spec, cyc.write, b)}.qb"]
                )
                flips = _crossings(t_ps, diff, 0.0)
                flips = flips[(flips > edge) & (flips < end)]
                if len(flips) and len(falls) >= 2:
                    margins.append(float(falls[1] - flips[-1]))
    return {
        "clk_q_ps": max(clk_qs),
        "write_margin_ps": min(margins),
        "read_energy_pj": float(np.mean(read_es)),
        "write_energy_pj": float(np.mean(write_es)),
    }


def _run_full_unreduced_subblock_leakage_nw(
    spec: MacroSpec, corner: RomCorner, osdi: Path, out: Path
) -> float:
    """Measure exact unreduced leakage by summing unreduced periphery + bits*column + replica.

    Every single transistor of ``macro_cdl(spec)`` is simulated unreduced using
    ngspice's sparse solver (avoiding KLU pivot drift on >9k shared-rail nodes).
    """
    vdd = corner.vdd
    # 1. Full unreduced column.
    col_cdl = column_netlist(spec.column)
    col_osdi, col_mods = _osdi_netlist(_drop_shorted(col_cdl))
    col_name = ""
    cpins: list[str] = []
    for ln in col_osdi.splitlines():
        if ln.upper().startswith(".SUBCKT COL6T_"):
            toks = ln.split()
            col_name = toks[1]
            cpins = toks[2:]
    hi_pins = {
        "ysel_0",
        "yseln_1",
        "yseln_2",
        "yseln_3",
        "yseln_r_0",
        "yseln_r_1",
        "yseln_r_2",
        "yseln_r_3",
        "wrenan",
    }
    c_conns = [
        "vdd"
        if p == "vdd"
        else "0"
        if p == "vss"
        else "qout"
        if p == "q"
        else "vdd"
        if p in hi_pins
        else "0"
        for p in cpins
    ]
    col_ic = [
        (
            f".ic v(xc.xspine.ol_y2)=0 v(xc.xspine.ol_y1)={vdd:g} "
            f"v(xc.xspine.wd_w)=0 v(xc.xspine.wd_wn)={vdd:g}"
        )
    ]
    for s in ("l", "r"):
        for r in range(4):
            for k in range(spec.wordlines):
                col_ic.append(f".ic v(xc.x{s}_{r}_{k}.qb)={vdd:g}")
    p_col = _run_dc_op_nw(
        "\n".join([col_osdi, f"Xc {' '.join(c_conns)} {col_name}", *col_ic]),
        col_mods,
        corner,
        osdi,
        out / "col_full",
    )

    # 2. Full unreduced replica column.
    raw_cdl = macro_cdl(spec)
    rep_osdi, rep_mods = _osdi_netlist(_drop_shorted(raw_cdl))
    in_rep = False
    rep_6t: list[str] = []
    rep_act: list[str] = []
    for ln in raw_cdl.splitlines():
        if ln.startswith(".SUBCKT col6t_replica"):
            in_rep = True
            continue
        if in_rep:
            if ln.startswith(".ENDS"):
                break
            toks = ln.split()
            if toks and toks[-1] == "sram_cell_6t_122":
                rep_6t.append(toks[0].lower())
            elif toks and toks[-1] == "sram_cell_6t_122_rep":
                rep_act.append(toks[0].lower())
    kept: list[str] = []
    skip = False
    rep_inst_line = ""
    top_hdr = f".SUBCKT {spec.name.upper()}"
    for ln in rep_osdi.splitlines():
        if ln.upper().startswith(top_hdr):
            skip = True
        if skip:
            if ln.lower().startswith("xreplica "):
                rep_inst_line = ln
            if ln.upper().startswith(".ENDS"):
                skip = False
            continue
        kept.append(ln)
    rtoks = rep_inst_line.split()
    rmapped = [rtoks[0]] + [
        "0" if t in ("rwlr", "prechn", "vss") else ("vdd" if t == "vdd" else t)
        for t in rtoks[1:-1]
    ] + [rtoks[-1]]
    rep_ic = [
        (
            f".ic v(xreplica.xspine.ol_y2)=0 v(xreplica.xspine.ol_y1)={vdd:g} "
            f"v(xreplica.xspine.wd_w)=0 v(xreplica.xspine.wd_wn)={vdd:g}"
        ),
        *(f".ic v(xreplica.{c}.qb)={vdd:g}" for c in rep_6t),
        *(f".ic v(xreplica.{c}.q)=0" for c in rep_act),
    ]
    p_rep = _run_dc_op_nw(
        "\n".join([*kept, " ".join(rmapped), *rep_ic]),
        rep_mods,
        corner,
        osdi,
        out / "rep_full",
    )

    # 3. Full unreduced periphery (all macro_devices).
    # ngspice leaves a current residual on a supply node that many devices share: at
    # 128x8 the same full circuit reads 24.9 nW through one ammeter, 27.5 through two,
    # 26.4 through four and 26.2 through sixteen.  So each ammeter takes 100 devices.
    pdevs = macro_devices(spec)
    idle = _idle_periph_levels(spec, pdevs)

    def _run_periph_rail(measured_range: range, tag: str) -> float:
        def _m(n: str, rail: str) -> str:
            x = _node(n)
            return rail if x == "vdd" else ("0" if x == "vss" else x)

        lines = [f"Vother vdd_o 0 {vdd:g}"]
        for i, d in enumerate(pdevs):
            rail = "vdd" if i in measured_range else "vdd_o"
            lines.append(
                f"Np{i} {_m(d.drain, rail)} {_m(d.gate, rail)} {_m(d.source, rail)} "
                f"{_m(d.bulk, rail)} {d.model} L={d.length}n NFIN={d.fins} NF=1"
            )
        lines += [
            "V_clk clk 0 0",
            f"V_ceb ceb 0 {vdd:g}",
            f"V_web web 0 {vdd:g}",
            f"V_rblr rblr 0 {vdd:g}",
            *(f"V_addr_{k} addr_{k} 0 0" for k in range(spec.address_bits)),
            *(f"V_din_{b} din_{b} 0 0" for b in range(spec.bits)),
        ]
        for k, v in idle.items():
            if k in ("VDD", "VSS", "CLK", "CEB", "WEB", "RBLR") or k.startswith(("ADDR<", "DIN<")):
                continue
            lines.append(f".ic v({_node(k)})={v * vdd:g}")
        return _run_dc_op_nw(
            "\n".join(lines),
            frozenset({"nmos_rvt", "pmos_rvt"}),
            corner,
            osdi,
            out / tag,
        )

    sections = [range(k, min(k + 100, len(pdevs))) for k in range(0, len(pdevs), 100)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        p_periph = sum(pool.map(lambda r: _run_periph_rail(r, f"periph_{r.start}"), sections))
    return p_periph + spec.bits * p_col + p_rep


# ── Fast unit tests (no external tools required) ──────────────────────────────


def test_characterize_module_is_gdstk_free():
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import chipforge_asap7.sram6t.characterize as m; "
                "assert 'gdstk' not in sys.modules; "
                "r = m.reduced_macro_netlist(m.MacroSpec(64, 64)); "
                "assert 'gdstk' not in sys.modules; "
                "assert r.reduction_ratio > 0.98"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    ("wl", "bits", "min_reduction"),
    [
        (8, 2, 0.35),
        (8, 8, 0.65),
        (16, 8, 0.78),
        (32, 32, 0.95),
        (64, 64, 0.98),
    ],
)
def test_reduced_macro_netlist_structure_and_reduction(
    wl: int, bits: int, min_reduction: float
):
    spec = MacroSpec(wl, bits)
    red_rc = reduced_macro_netlist(spec, wire_model="rc")
    red_bench = reduced_macro_netlist(spec, wire_model="bench")

    assert red_rc.reduction_ratio > min_reduction, red_rc.reduction_stats
    assert red_rc.full_device_count > red_rc.reduced_device_count > 500
    assert red_rc.bit_near == 0
    assert red_rc.bit_far == (1 if bits == 2 else (bits + 1) // 2 - 1)
    assert "vdd_p" in red_rc.pins and "vdd_c" in red_rc.pins
    assert "Xbit0 " in red_rc.netlist and "Xbit_far " in red_rc.netlist
    assert "Xreplica " in red_rc.netlist

    # Active slots cover outer edge (0), slot 1, and spine edge (wordlines - 1).
    slots = default_active_slots(spec)
    assert 0 in slots and 1 in slots and (wl - 1) in slots
    assert red_rc.active_slots == slots

    # Distributed RC elements present in rc mode, absent in bench mode.
    assert "R_m5u_sae_" in red_rc.netlist
    assert "R_dout_far_" in red_rc.netlist
    assert "R_wl_" in red_rc.netlist
    assert "R_m5u_sae_" not in red_bench.netlist
    assert "R_dout_far_" not in red_bench.netlist
    assert red_rc.reduction_stats["sae_m5_tracks"] == spec.sae_m5_tracks

    # Verify 2-track parallel M5 SAE riser halves R and doubles C vs single-track M5 wrena.
    if spec.sae_m5_tracks == 2:
        import re as _re

        r_sae = float(_re.search(r"R_m5u_sae_0\s+\S+\s+\S+\s+([0-9.]+)", red_rc.netlist)[1])
        r_wrena = float(_re.search(r"R_m5u_wrena_0\s+\S+\s+\S+\s+([0-9.]+)", red_rc.netlist)[1])
        c_sae = float(_re.search(r"C_m5u_sae_0a\s+\S+\s+\S+\s+([0-9.]+)f", red_rc.netlist)[1])
        c_wrena = float(_re.search(r"C_m5u_wrena_0a\s+\S+\s+\S+\s+([0-9.]+)f", red_rc.netlist)[1])
        assert r_sae == pytest.approx(r_wrena / 2.0, rel=1e-3)
        assert c_sae == pytest.approx(c_wrena * 2.0, rel=1e-3)


@pytest.mark.parametrize(("wordlines", "bits"), [(8, 2), (64, 16), (64, 64), (128, 128)])
def test_reduced_netlist_draws_the_latch_rows_clock_tracks(wordlines, bits):
    """The access latches' clock in the reduced netlist: ``LCK`` through its
    wire to each row's first inverter, and each row's two tracks from the
    lead out to both ends, a side's latches (kept, or a DIN latch left out as a
    load) on one node behind half the side's resistance.  Without the wires
    the tracks are one node each."""
    import re

    from chipforge_asap7.devices.rom_wire import OHM_PER_UM

    spec = MacroSpec(wordlines, bits)
    red = reduced_macro_netlist(spec, wire_model="rc")
    text = red.netlist
    wire = re.findall(r"^R_lck_wire lck lck_w ([0-9.]+)$", text, re.MULTILINE)
    assert len(wire) == 1 and float(wire[0]) == pytest.approx(spec.lck_wire[0], abs=1e-3)
    assert "prechn" not in " ".join(re.findall(r"^Nma\d+_\S+ .*$", text, re.MULTILINE))
    assert red.idle_nodes["xm.lck"] == 0
    for c, (chunk, row) in enumerate(zip(spec.access_latches, spec.latch_rows, strict=True)):
        assert red.idle_nodes[f"xm.a{c}_ck"] == 1 and red.idle_nodes[f"xm.a{c}_ckp"] == 0
        # The row's two inverters: LCK's wire, then CK, at the lead.
        first, second = row.clock_fingers
        assert re.findall(rf"^Nma{c}_mpc (\S+) (\S+) vdd_p vdd_p pmos_rvt L=20n NFIN=(\d+)", text, re.MULTILINE) == [
            (f"a{c}_ck", "lck_w", str(4 * first))
        ]
        assert re.findall(rf"^Nma{c}_mpb (\S+) (\S+) vdd_p vdd_p pmos_rvt L=20n NFIN=(\d+)", text, re.MULTILINE) == [
            (f"a{c}_ckp", f"a{c}_ck", str(4 * second))
        ]
        sides = {"l": row.lead_slot, "r": row.latches - row.lead_slot}
        for clock in ("ck", "ckp"):
            root = f"a{c}_{clock}"
            ladder = dict(re.findall(rf"^R_{root}_([lr]) {root} {root}_[lr] ([0-9.]+)$", text, re.MULTILINE))
            assert set(ladder) == {"l", "r"}
            for side, latches in sides.items():
                um = row.lead_columns * 0.054 / 2 + latches * 0.378
                assert float(ladder[side]) == pytest.approx(OHM_PER_UM["M2"] * um / 2, abs=1e-3)
                assert re.search(rf"^C_{root}_{side} {root}_{side} vss {0.2 * um:.5f}f$", text, re.MULTILINE)
                # Every latch's two gates on this clock, kept or a load, on its side's node.
                kept = len(re.findall(rf"^Nma{c}_m[pn][ft]\d+ \S+ {root}_{side} ", text, re.MULTILINE))
                loads = sum(int(n) for n in re.findall(rf"^Nld_din_{clock}{c}_{side}_[pn] \S+ {root}_{side} .* NFIN=(\d+)", text, re.MULTILINE))
                assert 4 * kept + loads == 8 * latches, (root, side, kept, loads)
            assert not re.search(rf"^Nma{c}_m[pn][ft]\d+ \S+ {root} ", text, re.MULTILINE)
    # ADDR<0> is at the first row's left end; both kept DIN latches are on a side's node.
    assert re.search(r"^Nma0_mnt0 addr_0 a0_ck_l a0_x0 ", text, re.MULTILINE)
    assert re.search(r"^Nma0_mpt0 a0_x0 a0_ckp_l addr_0 ", text, re.MULTILINE)
    for bit in (red.bit_near, red.bit_far):
        assert re.search(rf"^Nma\d+_mnt\d+ din_{bit} a\d+_ck_[lr] ", text, re.MULTILINE)
    # As lumped capacitance the tracks and LCK are one node each.
    bench = reduced_macro_netlist(spec, wire_model="bench").netlist
    assert "lck_w" not in bench and not re.search(r"a\d+_ckp?_[lr]\b", bench)
    assert re.search(r"^Nma0_mnt0 addr_0 a0_ck a0_x0 ", bench, re.MULTILINE)
    assert re.search(r"^Nma0_mpc a0_ck lck ", bench, re.MULTILINE)
    # The characterizer times the last latch by every row's CKP at its far ends.
    rows = range(len(spec.latch_rows))
    assert char_mod._latch_clock_nodes(red) == tuple(f"xm.a{c}_ckp_{side}" for c in rows for side in "lr")
    flat = char_mod._latch_clock_nodes(reduced_macro_netlist(spec, wire_model="bench"))
    assert flat == tuple(f"xm.a{c}_ckp" for c in rows)


@pytest.mark.parametrize("shut", [-12.0, 0.0, 8.0])
@pytest.mark.parametrize("t_latch", [30.0, 80.0])
def test_access_setup_and_hold_are_bracketed_about_the_latch_clock(monkeypatch, tmp_path, shut, t_latch):
    """With latches that shut `shut` ps from the last row's ``CKP`` crossing
    half the supply (in SPICE they are fully shut 4 to 8 ps after it), the
    search ends on that time, not on an end of its bracket it never ran."""
    import re

    closes = t_latch + shut
    moves = []

    def latch(red, corner, osdi, out, *, stim_pwl, stop_ps, watch, **_):
        def first_move(pin):
            pts = [(float(t), float(v)) for t, v in re.findall(r"([\d.]+)p ([\d.]+)", stim_pwl[pin])]
            level = float(re.match(r"PWL\(0 ([\d.]+)", stim_pwl[pin]).group(1))
            return level, (pts[0][0] + pts[1][0]) / 2 if pts else None, pts[1][1] if pts else level

        edge = first_move("clk")[1]
        pins = {"xm.re": "web", "xm.cebl": "ceb", "xm.al_0": "addr_0", f"xm.al_{red.spec.side_bit}": f"addr_{red.spec.side_bit}"}
        pins |= {f"xm.dl_{b}": f"din_{b}" for b in red.watched_bits}
        times, traces = np.array([0.0, stop_ps]), {}
        for name in watch:
            if name in pins:
                old, moved, new = first_move(pins[name])
                gate = 10.0 if name == "xm.cebl" else closes
                value = new if moved is not None and moved - edge < gate else old
                if name == "xm.re" and moved is not None:
                    moves.append(moved - edge)
            else:
                value = 0.0
            traces[name] = np.array([value, value])
        if "xm.cebl" in traces:
            traces["xm.prechn"] = corner.vdd - traces["xm.cebl"]
        return char_mod._SimResult(times, traces, corner.vdd)

    monkeypatch.setattr(char_mod, "_run_transient", latch)
    _, corner = char_mod._rom_corner("tt")
    red = reduced_macro_netlist(MacroSpec(8, 2), wire_model="rc")
    setup, hold, raw_setup, raw_hold = char_mod._characterize_setup_hold(
        red, corner, Path("none.osdi"), tmp_path, t_prechn_ps=t_latch + 60.0, t_latch_ps=t_latch, jobs=1
    )
    for pin in ("WEB", "ADDR", "DIN"):
        assert closes <= raw_hold[pin] <= closes + 4.5, pin
        # A setup limit under its bracket reads as the bracket's end: late, never early.
        limit = max(-closes, -t_latch)
        assert limit <= raw_setup[pin] <= limit + 4.5, pin
        assert hold[pin] == max(0.0, raw_hold[pin]) and setup[pin] == 0.0
    assert any(abs(m - raw_hold["WEB"]) < 0.02 for m in moves)  # the limit is a point that was run


@pytest.mark.parametrize(("wordlines", "bits", "chain"), [(64, 18, 3), (64, 34, 3), (64, 64, 3), (128, 128, 5)])
def test_reduced_netlist_draws_the_spine_lines_and_the_precharge_rows_wiring(wordlines, bits, chain):
    """In rc mode PRECHN, YSEL and YSELN run up each stack as ladders with the
    omitted columns' gates on their taps, behind the band's trunk and risers.
    Past 16 bits ``PRECHN``'s feed is its driver rows', whose own wiring is
    kept: the net that reaches the rows, and each row's track onto its last
    stage's gates."""
    import re

    from chipforge_asap7.sram6t.periphery import prechn_chain_idle

    lines = ("prechn", *(f"{n}{s}_{r}" for n in ("ysel", "yseln") for s in ("", "_r") for r in range(4)))
    narrow = reduced_macro_netlist(MacroSpec(wordlines, 16), wire_model="rc").netlist
    assert "R_feed_" not in narrow and "_rows " not in narrow and "_gates " not in narrow
    for line in lines:
        assert f"R_trunk_{line} {line} " in narrow and f"R_riser_u_{line} " in narrow and f"R_m3u_{line}_0 {line}_fu " in narrow

    spec = MacroSpec(wordlines, bits)
    assert len(spec.prechn_fingers) == chain
    red = reduced_macro_netlist(spec, wire_model="rc")
    text = red.netlist
    bench = reduced_macro_netlist(spec, wire_model="bench").netlist
    assert "R_m3u_" not in bench and "R_feed_" not in bench and "_gates " not in bench
    for line in lines:
        assert f"R_m3u_{line}_0 " in text and f"R_m3l_{line}_0 " in text, line
    assert "Nld_prechn_col" not in text
    # Every omitted column's precharge gates are on the line's taps.
    loads = sum(int(m[1]) for m in re.finditer(r"^Nld_prechn_[ul]\d+\S* .* NFIN=(\d+)", text, re.MULTILINE))
    assert loads == 48 * (spec.bits - 2), loads
    feeds = re.findall(r"^R_feed_([ul])_prechn prechn (\S+) ([0-9.]+)$", text, re.MULTILINE)
    up, down = spec.prechn_feed_ohm
    assert feeds == [("u", "prechn_fu", f"{up:.4f}"), ("l", "prechn_fl", f"{down:.4f}")]
    # ``SAE``'s last stages are in those rows too, and the net to them has its trunk and risers.
    feeds = re.findall(r"^R_feed_([ul])_sae sae (\S+) ([0-9.]+)$", text, re.MULTILINE)
    up, down = spec.sae_feed_ohm
    assert feeds == [("u", "sae_fu", f"{up:.4f}"), ("l", "sae_fl", f"{down:.4f}")] and "R_trunk_sae" not in text
    link = spec.sae_link.lower()
    assert re.search(rf"^R_{link}_w {link} {link}_w ", text, re.MULTILINE)
    assert {m[1] for m in re.finditer(rf"^Nm(p\d)_\S+ \S+ {link}_w(?:_g\w+)? ", text, re.MULTILINE)} == {"p0", "p1"}
    assert "R_m3u_prechn_0 prechn_fu " in text and "R_m3l_prechn_0 prechn_fl " in text
    idle = prechn_chain_idle(spec)
    assert set(idle.values()) == {0, 1}
    for net, (tag, ohms, _) in spec.prechn_row_wiring.items():
        near = net.lower()
        assert f"R_{near}_{tag} {near} {near}_{tag} {ohms:.4f}" in text
        assert red.idle_nodes[f"xm.{near}_{tag}"] == red.idle_nodes[f"xm.{near}"] == idle[net]
        assert re.search(rf"^N\S+ \S+ {near}_{tag} ", text, re.MULTILINE) and not re.search(rf"^N\S+ \S+ {near} ", text, re.MULTILINE)


@pytest.mark.parametrize(("wordlines", "bits"), [(8, 2), (64, 32), (64, 64), (128, 128), (256, 16), (256, 128)])
def test_reduced_netlist_draws_the_b_lines_and_the_replica_s(wordlines, bits):
    """In rc mode every slice hangs on its strip's rail at its own place: the
    rails' resistance is the drawn M4's, the omitted slices' gates are all
    on them, and with `MacroSpec.b_split` each of the four driver units and
    the two halves of ``RB``'s load are on nodes of their own.  Every node
    is wired to a driver."""
    import re
    from collections import defaultdict

    from chipforge_asap7.devices.rom_wire import OHM_PER_UM
    from chipforge_asap7.sram6t.periphery import macro_devices

    spec = MacroSpec(wordlines, bits)
    text = reduced_macro_netlist(spec, wire_model="rc").netlist
    top = text[text.rindex(".SUBCKT"):]
    ohms = {m[1]: (m[2], m[3], float(m[4])) for m in re.finditer(r"^R_(\S+) (\S+) (\S+) (\S+)$", top, re.M)}
    rail = wordlines * 0.108 * OHM_PER_UM["M4"]
    for half in "ul":
        for side in "lr":
            pieces = [r for name, (_, _, r) in ohms.items() if re.fullmatch(rf"b_0_f{half}{side}_[oi]\d", name)]
            assert sum(pieces) == pytest.approx(rail, rel=0.01)
    on_b = sum(d.fins for d in macro_devices(spec) if re.fullmatch(r"B\[\d\]", d.gate))
    hung = sum(int(m[1]) for m in re.finditer(r"^N\S+ \S+ b_\d_f[ul][lr]\S* .* NFIN=(\d+) ", top, re.M))
    assert hung == on_b
    drivers = {m[1] for m in re.finditer(r"^N\S*_b[lr]?(?:_0_|0_)\S* \S+ \S+ (b_0(?:_o[ul][lr])?) ", top, re.M)}
    gates = defaultdict(int)
    for m in re.finditer(r"^N\S+ \S+ (rb\S*) .* NFIN=(\d+) ", top, re.M):
        gates[m[1]] += int(m[2])
    if spec.b_split:
        assert drivers <= {f"b_0_o{h}{s}" for h in "ul" for s in "lr"}
        halves = [sum(f for n, f in gates.items() if n.startswith(f"rb_x{k}_")) for k in (0, 1)]
        assert halves[0] == halves[1] > 0 and gates["rb_end"] > 0 and gates["rb"] == 0
    bench = reduced_macro_netlist(spec, wire_model="bench").netlist
    assert "b_0_f" not in bench and "rb_x0" not in bench and "R_trunk" not in bench

    # Every gate is joined to a transistor's drain or a pin by the wires.
    wires, driven, gated = defaultdict(set), set(), set()
    for a, b, _ in ohms.values():
        wires[a].add(b)
        wires[b].add(a)
    for line in top.splitlines()[1:]:
        f = line.split()
        if f and f[0].startswith("N"):
            driven |= {f[1], f[3]} - {"vss", "vdd_p", "vdd_c"}
            gated.add(f[2])
        elif f and f[0].startswith("X"):
            driven |= set(f[1:-1])
    reached, queue = set(), list(driven | {m for m in top.splitlines()[0].split()[2:]})
    while queue:
        node = queue.pop()
        if node not in reached:
            reached.add(node)
            queue += wires[node]
    assert gated <= reached, sorted(gated - reached)[:5]


def test_estimate_area_scales_monotonically():
    a_small = estimate_area_um2(MacroSpec(8, 8))
    a_mid = estimate_area_um2(MacroSpec(32, 32))
    a_big = estimate_area_um2(MacroSpec(64, 64))
    assert 0 < a_small < a_mid < a_big


# ── Reduced-vs-Full accuracy gate (<= 5% vs unreduced macro_bench) ────────────


@pytest.mark.parametrize("corner_key,rom_key", [("tt", "typical"), ("ss", "slow")])
def test_reduced_vs_full_accuracy_64x2(
    corner_key: str, rom_key: str, tmp_path: Path, external_tool
):
    _, osdi = _require_spice(external_tool)
    spec = MacroSpec(8, 2)
    corner = CORNERS[rom_key]
    right = spec.words // 2
    cycles = [
        Cycle(write=5, data=0b11),
        Cycle(read=5),
        Cycle(write=5, data=0b00),
        Cycle(read=5),
        Cycle(write=right + 5, data=0b11),
        Cycle(read=right + 5),
    ]
    full = _run_full_macro_with_energy(spec, cycles, corner, osdi, tmp_path / "full", period=1.5)
    red = run_reduced_cycles(
        spec, cycles, corner, osdi, tmp_path / "red", period=1.5, wire_model="bench"
    )
    assert red.passed
    assert red.clk_to_dout_ps is not None
    assert red.min_write_margin_ps is not None
    assert red.read_energy_pj is not None
    assert red.write_energy_pj is not None

    assert red.clk_to_dout_ps == pytest.approx(full["clk_q_ps"], rel=0.05)
    assert red.min_write_margin_ps == pytest.approx(full["write_margin_ps"], rel=0.05)
    assert red.read_energy_pj == pytest.approx(full["read_energy_pj"], rel=0.05)
    assert red.write_energy_pj == pytest.approx(full["write_energy_pj"], rel=0.05)

    leak_full = _run_full_unreduced_subblock_leakage_nw(spec, corner, osdi, tmp_path / "leak_full")
    leak_red = measure_leakage(spec, corner, osdi, tmp_path / "leak_red", jobs=4)
    assert leak_red.total_nw == pytest.approx(leak_full, rel=0.05), (
        f"64x2 {corner_key}: full={leak_full:.3f} nW vs ccc={leak_red.total_nw:.3f} nW"
    )


def test_reduced_vs_full_accuracy_128x8_tt(tmp_path: Path, external_tool):
    _, osdi = _require_spice(external_tool)
    spec = MacroSpec(16, 8)
    corner = CORNERS["typical"]
    all_ones = (1 << spec.bits) - 1
    cycles = [
        Cycle(write=5, data=all_ones),
        Cycle(read=5),
        Cycle(write=5, data=0),
        Cycle(read=5),
    ]
    full = _run_full_macro_with_energy(spec, cycles, corner, osdi, tmp_path / "full", period=1.5)
    red = run_reduced_cycles(
        spec, cycles, corner, osdi, tmp_path / "red", period=1.5, wire_model="bench"
    )
    assert red.passed
    assert red.clk_to_dout_ps is not None
    assert red.min_write_margin_ps is not None
    assert red.read_energy_pj is not None
    assert red.write_energy_pj is not None

    assert red.clk_to_dout_ps == pytest.approx(full["clk_q_ps"], rel=0.05)
    assert red.min_write_margin_ps == pytest.approx(full["write_margin_ps"], rel=0.05)
    assert red.read_energy_pj == pytest.approx(full["read_energy_pj"], rel=0.05)
    assert red.write_energy_pj == pytest.approx(full["write_energy_pj"], rel=0.05)

    leak_full = _run_full_unreduced_subblock_leakage_nw(spec, corner, osdi, tmp_path / "leak_full")
    leak_red = measure_leakage(spec, corner, osdi, tmp_path / "leak_red", jobs=4)
    assert leak_red.total_nw == pytest.approx(leak_full, rel=0.05), (
        f"128x8 tt: unreduced={leak_full:.3f} nW vs ccc={leak_red.total_nw:.3f} nW"
    )


# ── Full 3-corner BSIM-CMG 107 SPICE + JSON + OpenSTA end-to-end ─────────────


@pytest.fixture(scope="module")
def characterized_64x8(tmp_path_factory: pytest.TempPathFactory) -> dict[str, SramCornerTiming]:
    """Run real 3-corner BSIM-CMG 107 SPICE characterization on ``MacroSpec(8, 8)`` once."""
    ngspice = shutil.which("ngspice")
    if ngspice is None:
        if os.environ.get("ASAP7_REQUIRE_TOOLS") == "1":
            pytest.fail("ASAP7_REQUIRE_TOOLS=1 but ngspice is not installed")
        pytest.skip("ngspice is not installed")
    try:
        osdi = resolve_osdi()
    except FileNotFoundError as exc:
        if os.environ.get("ASAP7_REQUIRE_TOOLS") == "1":
            pytest.fail(f"ASAP7_REQUIRE_TOOLS=1 but {exc}")
        pytest.skip(str(exc))
    out = tmp_path_factory.mktemp("sram6t_64x8_3c")
    return characterize_macro(
        MacroSpec(8, 8),
        corners=("tt", "ff", "ss"),
        osdi=osdi,
        out=out,
        jobs=min(12, os.cpu_count() or 6),
    )


def test_characterize_macro_64x8_three_corner_spice_and_opensta(
    characterized_64x8: dict[str, SramCornerTiming], tmp_path: Path, external_tool
):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")
    assert sta is not None

    spec = MacroSpec(8, 8)
    timings = characterized_64x8
    assert set(timings) == {"tt", "ff", "ss"}

    # Corner monotonicity: timing ff < tt < ss; dynamic energy & input caps ss < tt < ff.
    ff, tt, ss = timings["ff"], timings["tt"], timings["ss"]
    assert ff.nominal_clk_q_ps < tt.nominal_clk_q_ps < ss.nominal_clk_q_ps
    assert ff.min_period_ps < tt.min_period_ps < ss.min_period_ps
    assert ff.min_pulse_width_high_ps < tt.min_pulse_width_high_ps < ss.min_pulse_width_high_ps
    assert ff.min_pulse_width_low_ps < tt.min_pulse_width_low_ps < ss.min_pulse_width_low_ps
    assert ff.setup_ps["CEB"] <= tt.setup_ps["CEB"] <= ss.setup_ps["CEB"]
    assert ff.setup_ps["CEB"] < ss.setup_ps["CEB"]
    for cls in ("WEB", "ADDR", "DIN"):
        assert ff.hold_ps[cls] < tt.hold_ps[cls] < ss.hold_ps[cls]
    for mode in ("idle", "read", "write"):
        assert ss.mode_energy_pj[mode] < tt.mode_energy_pj[mode] < ff.mode_energy_pj[mode]
    assert ss.dout_toggle_fj < tt.dout_toggle_fj < ff.dout_toggle_fj
    for pin in ("CLK", "CEB", "WEB", "ADDR", "DIN"):
        assert ss.input_caps_ff[pin] < tt.input_caps_ff[pin] < ff.input_caps_ff[pin]

    # RVT periphery leakage is strictly ff < tt < ss; total leakage at 125C SS >> TT/FF.
    assert (
        ff.provenance["leakage_breakdown_nw"]["periph_nw"]
        < tt.provenance["leakage_breakdown_nw"]["periph_nw"]
        < ss.provenance["leakage_breakdown_nw"]["periph_nw"]
    )
    assert max(ff.leakage_nw, tt.leakage_nw) * 10.0 < ss.leakage_nw

    # Per-corner 2D table structure, monotonicity, and provenance checks.
    for c_key, ct in timings.items():
        assert ct.source == "spice"
        assert ct.slews_ps == INDEX_SLEWS_PS
        assert ct.loads_ff == INDEX_LOADS_FF
        assert len(ct.provenance["osdi_sha256"]) == 64
        assert ct.provenance["spec"]["name"] == spec.name
        assert ct.provenance["reduction_stats"]["reduction_pct"] > 65.0
        assert ct.min_pulse_width_high_ps + ct.min_pulse_width_low_ps < ct.min_period_ps
        assert 0.0 < ct.mode_energy_pj["idle"] * 20.0 < min(
            ct.mode_energy_pj["read"], ct.mode_energy_pj["write"]
        )
        for tbl in (ct.clk_q_rise, ct.clk_q_fall):
            assert len(tbl) == 3 and all(len(r) == 4 for r in tbl)
            for row in tbl:
                assert all(row[i] < row[i + 1] for i in range(3)), (c_key, row)
            for col in range(4):
                assert all(tbl[r][col] < tbl[r + 1][col] for r in range(2)), (c_key, col)
        for tbl in (ct.slew_rise, ct.slew_fall):
            assert len(tbl) == 3 and all(len(r) == 4 for r in tbl)
            for row in tbl:
                assert all(row[i] < row[i + 1] for i in range(3)), (c_key, row)

    # Save JSON -> reload -> render Liberty -> OpenSTA full verification (0 warnings, 0 errors).
    report_path = save_sram_timing_report(
        tmp_path / f"{spec.name}_timing.json",
        cell_name=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        corners=timings,
    )
    loaded = load_sram_timing_report(report_path)
    assert set(loaded) == {"tt", "ff", "ss"}

    area_um2 = estimate_area_um2(spec)
    ab = spec.address_bits
    bits = spec.bits
    top_v = tmp_path / "top.v"
    top_v.write_text(
        f"module top(input clk, input ceb, input web, input [{ab - 1}:0] addr, "
        f"input [{bits - 1}:0] din, output [{bits - 1}:0] dout);\n"
        f"  {spec.name} u (.CLK(clk), .CEB(ceb), .WEB(web), "
        f".ADDR(addr), .DIN(din), .DOUT(dout));\n"
        "endmodule\n"
    )

    period_ps = 2000.0
    freq_hz = 1e12 / period_ps
    for c_key in ("tt", "ff", "ss"):
        ct = loaded[c_key]
        assert ct.source == "spice"
        lib_path = tmp_path / f"{spec.name}_{c_key}.lib"
        lib_path.write_text(macro_liberty(spec, c_key, area_um2, timing=ct))

        # Timing + DRC checks.
        t_tcl = tmp_path / f"timing_{c_key}.tcl"
        t_tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
            "set_clock_transition 25.0 [get_clocks c]\n"
            "set_input_delay 200 -clock c [get_ports {ceb web addr* din*}]\n"
            "set_output_delay 200 -clock c [get_ports dout*]\n"
            "set_load 2.0 [get_ports dout*]\n"
            "report_checks -path_delay max -to [get_ports dout[0]] -format short\n"
            "report_checks -path_delay min -from [get_ports addr[0]] -format short\n"
            "report_check_types -min_pulse_width -min_period -max_capacitance -max_slew -verbose\n"
        )
        t_out = _run_sta(sta, t_tcl)
        assert "Endpoint: dout[0]" in t_out
        assert "required pulse width" in t_out
        assert "min period" in t_out
        assert "slack (MET)" in t_out
        assert "slack (VIOLATED)" not in t_out

        # Mode-conditional internal power & leakage match Liberty to 1%.
        mode_w: dict[str, float] = {}
        for mode, ceb_duty, web_duty in (
            ("idle", 1.0, 1.0),
            ("read", 0.0, 1.0),
            ("write", 0.0, 0.0),
        ):
            p_tcl = tmp_path / f"pwr_{c_key}_{mode}.tcl"
            p_tcl.write_text(
                f"read_liberty {lib_path}\n"
                f"read_verilog {top_v}\n"
                "link_design top\n"
                f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
                "set_clock_transition 25.0 [get_clocks c]\n"
                "set_load 2.0 [get_ports dout*]\n"
                f"set_power_activity -input_ports {{ceb}} -activity 0.0 -duty {ceb_duty}\n"
                f"set_power_activity -input_ports {{web}} -activity 0.0 -duty {web_duty}\n"
                "report_power -digits 6\n"
            )
            int_w, _sw_w, lk_w, _tot_w = _parse_macro_power(_run_sta(sta, p_tcl))
            assert lk_w == pytest.approx(ct.leakage_nw * 1e-9, rel=0.01)
            assert int_w == pytest.approx(ct.mode_energy_pj[mode] * 1e-12 * freq_hz, rel=0.01)
            mode_w[mode] = int_w
        assert 0.0 < mode_w["idle"] * 20.0 < min(mode_w["read"], mode_w["write"])

        # External DOUT switching power + DOUT internal toggle power match Liberty to 1%.
        tog_tcl = tmp_path / f"pwr_{c_key}_tog.tcl"
        load_ff = 8.0
        tog_tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
            f"set_load {load_ff} [get_ports dout*]\n"
            "set_power_activity -global -activity 0.5 -duty 0.5\n"
            "report_power -digits 6\n"
        )
        int_tog, sw_tog, _, _ = _parse_macro_power(_run_sta(sta, tog_tcl))
        vdd = SRAM_CORNERS[c_key].voltage
        exp_sw = bits * 0.5 * (load_ff * 1e-15) * (vdd**2) * 0.5 * freq_hz
        exp_mix = 0.5 * mode_w["idle"] + 0.25 * mode_w["read"] + 0.25 * mode_w["write"]
        exp_dout_int = bits * 0.5 * (ct.dout_toggle_fj * 1e-15) * freq_hz
        assert sw_tog == pytest.approx(exp_sw, rel=0.01)
        assert int_tog == pytest.approx(exp_mix + exp_dout_int, rel=0.01)


def test_cli_main_generates_report_and_liberty(
    characterized_64x8: dict[str, SramCornerTiming],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    captured: dict[str, object] = {}

    def _fake_char(spec: MacroSpec, **kwargs):
        captured["spec"] = spec
        captured["kwargs"] = kwargs
        return {"tt": characterized_64x8["tt"]}

    monkeypatch.setattr(char_mod, "characterize_macro", _fake_char)
    rc = char_mod.main(
        [
            "--wordlines",
            "8",
            "--bits",
            "8",
            "--corners",
            "tt",
            "--jobs",
            "2",
            "--wire-model",
            "rc",
            "--out",
            str(tmp_path),
            "--write-lib",
        ]
    )
    assert rc == 0
    assert captured["spec"] == MacroSpec(8, 8)
    report_path = tmp_path / "sram6t_64x8_timing.json"
    lib_path = tmp_path / "sram6t_64x8_tt.lib"
    assert report_path.is_file()
    assert lib_path.is_file()
    reloaded = load_sram_timing_report(report_path)
    assert reloaded["tt"].source == "spice"
    assert "cell(sram6t_64x8)" in lib_path.read_text()


# ── Honest sram6t_512x64 RC physics check (default passes; degraded fails) ───


def test_512x64_rc_default_passes_and_degraded_override_catches_sae_collapse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, external_tool
):
    """Verify default ``MacroSpec(64, 64)`` passes ``rc`` reads & writes (incl. ``FF -40C``)
    while an explicit degraded single-track/short-pulse override still catches ``SAE`` collapse."""
    _, osdi = _require_spice(external_tool)
    ramp_ps = 25.0 / 0.6

    def _probe(
        spec: MacroSpec, corner_obj: RomCorner, tag: str
    ) -> tuple[float, float, float, float | None, float | None]:
        """``SAE``'s peak at the driver and the far column (V), the far one's
        time over half the supply (ps), and CLK to DOUT near and far (ps)."""
        vdd = corner_obj.vdd
        red = reduced_macro_netlist(spec, wire_model="rc")
        pts = {
            "clk": [(0.0, 0), (120.0, 1), (820.0, 0)],
            "ceb": [(0.0, 1), (20.0, 0)],
            "web": [(0.0, 1)],
            **{f"addr_{k}": [(0.0, 0)] for k in range(spec.address_bits)},
            f"din_{red.bit_near}": [(0.0, 0)],
            f"din_{red.bit_far}": [(0.0, 0)],
        }
        pts["addr_0"] = [(0.0, 0), (20.0, 1)]
        stim = {p: _pwl_ps(v, vdd, ramp_ps) for p, v in pts.items()}
        sim = _run_transient(
            red,
            corner_obj,
            osdi,
            tmp_path / tag,
            stim_pwl=stim,
            stop_ps=1400.0,
            watch=(
                "clk",
                "xm.sae",
                "xm.sae_fu_rm5u_sae_4",
                f"dout_{red.bit_near}",
                f"dout_{red.bit_far}",
            ),
            load_ff=2.0,
            cell_init={(1, red.bit_near): 1, (1, red.bit_far): 1},
            ol_init={red.bit_near: 0, red.bit_far: 0},
            max_step_ps=2.0,
            tmax_ps=4.0,
        )
        t_clk = sim.crossing("clk", 110.0, 180.0, rising=True, level=0.5)
        t_n = sim.crossing(f"dout_{red.bit_near}", 120.0, 1400.0, rising=True, level=0.5)
        t_f = sim.crossing(f"dout_{red.bit_far}", 120.0, 1400.0, rising=True, level=0.5)
        sae_drv = float(sim.traces["xm.sae"].max())
        far = "xm.sae_fu_rm5u_sae_4"
        sae_far = float(sim.traces[far].max())
        up = sim.crossing(far, 120.0, 1400.0, rising=True, level=0.5)
        down = sim.crossing(far, up, 1400.0, rising=False, level=0.5) if up else None
        return (
            sae_drv,
            sae_far,
            (down - up) if (up and down) else 0.0,
            (t_n - t_clk) if (t_n and t_clk) else None,
            (t_f - t_clk) if (t_f and t_clk) else None,
        )

    # 1. Default MacroSpec(64, 64) (auto done_delay=15, cf=12, 2-track SAE, 14T buffered write driver):
    #    clean read on near & far at BOTH TT and FF (-40C).  The far pulse is held to its time
    #    over half the supply, not its peak: at FF every run with 11 ps or less fails and every one
    #    with 18 ps or more reads, while peaks of 55 to 57% of VDD do both (docs, "The sense pulse").
    default_spec = MacroSpec(64, 64)
    assert (default_spec.done_delay, default_spec.control_fingers, default_spec.sae_m5_tracks) == (
        15,
        12,
        2,
    )
    for cname, rom_key in (("tt", "typical"), ("ff", "fast")):
        c_obj = CORNERS[rom_key]
        sae_drv, _, far_ps, t_near, t_far = _probe(default_spec, c_obj, f"default_512x64_rc_{cname}")
        assert sae_drv > 0.90 * c_obj.vdd, (cname, sae_drv)
        assert far_ps >= 30.0, (cname, far_ps)
        assert t_near is not None and t_far is not None and t_far > t_near

    # 2. Default MacroSpec(64, 64) passes full RC 0->1 & 1->0 writes + reads at FF (-40C)
    #    (zero DL<far> write-driver latch deadlock, positive write margin)!
    all_ones = (1 << default_spec.bits) - 1
    ff_rw = run_reduced_cycles(
        default_spec,
        [Cycle(write=0, data=all_ones), Cycle(read=0), Cycle(write=0, data=0), Cycle(read=0)],
        CORNERS["fast"],
        osdi,
        tmp_path / "default_512x64_ff_rw",
        period=1.4,
        wire_model="rc",
        measure_sense=True,
    )
    assert ff_rw.passed, ff_rw
    assert ff_rw.clk_to_dout_ps is not None
    assert ff_rw.min_write_margin_ps is not None and ff_rw.min_write_margin_ps > 20.0
    for read in ff_rw.reads:
        assert read["far_sae_ps"] >= 30.0
        assert read["far_split_mv"] >= 134.0

    # 3. At 512x64, idle is >100x below active read/write energy (with zero DL contention).
    def_red = reduced_macro_netlist(default_spec, wire_model="rc")
    mode_e, dout_fj, _ = measure_energy(
        def_red, CORNERS["typical"], osdi, tmp_path / "default_energy", period_ps=1400.0, jobs=3
    )
    assert 0.0 < mode_e["idle"] * 100.0 < min(mode_e["read"], mode_e["write"])
    assert dout_fj > 0.5

    # 4. Honest regression guard: ``SAE`` on one riser from the mode row, 9 inverters long,
    #    collapses at Xbit_far and fails the far-column read while the near column reads.  That
    #    takes the roadmap's copper: with 11 inverters the far column reads on it, and on the
    #    typical wires even with 5.
    degraded_spec = MacroSpec(64, 64, done_delay=9, control_fingers=12)
    with monkeypatch.context() as mp:
        mp.setattr(char_mod, "OHM_PER_UM", FITTED_OHM_PER_UM)
        mp.setattr(MacroSpec, "sae_m5_tracks", property(lambda _self: 1))
        mp.setattr(MacroSpec, "sae_row_stages", property(lambda _self: 0))  # driven from the mode row
        sae_drv_deg, sae_far_deg, _, near_deg, far_deg = _probe(
            degraded_spec, CORNERS["typical"], "degraded_512x64_rc_1t"
        )
    assert sae_drv_deg > 0.60
    assert sae_far_deg < 0.45, f"expected M5 SAE collapse at far end, got {sae_far_deg:.3f}V"
    assert near_deg is not None
    assert far_deg is None
