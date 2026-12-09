"""DRC, LVS, switch-level, and BSIM-CMG SPICE tests for `rom_shift`."""

from __future__ import annotations

from pathlib import Path

import gdspy
import pytest

from chipforge_asap7.devices import RowSupportSpec, build_row_support
from chipforge_asap7.devices.rom_shift import (
    RomShiftRowSpec,
    build_rom_shift_row,
)
from chipforge_asap7.verification.lvs import run_lvs

SPECS = [
    RomShiftRowSpec(stages=2, prefix="YSEL"),
    RomShiftRowSpec(stages=4, prefix="YSEL"),
    RomShiftRowSpec(stages=8, prefix="FINE"),
    RomShiftRowSpec(stages=4, stage_cpp=12, bottom_q_pins=True, prefix="COARSE"),
    RomShiftRowSpec(stages=4, vt="lvt", clk_fingers=4, prefix="FINE"),
    # Split-half coarse ring with center-lane clock/reset block.
    RomShiftRowSpec(
        stages=4,
        stage_cpp=12,
        stage_columns=(0, 12, 44, 56),
        lead_column=26,
        total_columns=70,
        clk_fingers=4,
        bottom_q_pins=True,
        export_m0=False,
        prefix="COARSE",
    ),
    # The same, with P1B / P2B returned from the right end to the lead block.
    RomShiftRowSpec(
        stages=4,
        stage_cpp=12,
        stage_columns=(0, 12, 44, 56),
        lead_column=26,
        clk_fingers=4,
        bottom_q_pins=True,
        bottom_clk_pins=True,
        return_clk_pins=True,
        export_m0=False,
        prefix="COARSE",
    ),
    # The same with its clocks strapped on M4, and with two stages packed
    # 10 columns apart, where one stage's Master c[7] is the next one's c[0].
    *(
        RomShiftRowSpec(
            stages=4,
            stage_cpp=12,
            stage_columns=cols,
            lead_column=26,
            clk_fingers=4,
            bottom_q_pins=True,
            bottom_clk_pins=True,
            return_clk_pins=True,
            clk_straps=True,
            export_m0=False,
            prefix="COARSE",
        )
        for cols in ((0, 12, 44, 56), (0, 10, 44, 54))
    ),
]


def _library():
    library = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = library
    return library


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.cell_name)
def test_terminated_shift_row_is_drc_clean(spec, asap7_drc):
    library = _library()
    row = build_rom_shift_row(spec, lib=library)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=spec.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("rom_shift_terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        cell = row if item == "row" else support[item]
        top.add(gdspy.CellReference(cell, origin=(cursor, 0)))
        cursor += spec.width if item == "row" else cell.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag=f"shift_{spec.cell_name}") == []


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.cell_name)
def test_shift_row_matches_unit_fin_lvs(spec, tmp_path: Path, require_klayout):
    library = _library()
    build_rom_shift_row(spec, lib=library)
    gds = tmp_path / "shift.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(spec.lvs_reference())
    result = run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    )
    assert result.matched, result.report
    fins = sum(device[5] for device in spec.devices)
    assert result.extracted_netlist.read_text().count("M$") == fins


def test_shift_row_negative_control_fails_lvs(tmp_path: Path, require_klayout):
    spec = RomShiftRowSpec(stages=4, prefix="FINE")
    library = _library()
    build_rom_shift_row(spec, lib=library)
    gds = tmp_path / "shift.gds"
    library.write_gds(str(gds))
    reference = tmp_path / "reference.spice"
    reference.write_text(
        spec.lvs_reference().replace(
            "MN_SF_0_f0 SX0 P2B FINE<0>", "MN_SF_0_f0 SX0 P2B FINE<1>"
        )
    )
    assert not run_lvs(
        gds, reference, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True
    ).matched


def _extract_and_settle_ring(tmp_path: Path, spec: RomShiftRowSpec):
    gdstk = pytest.importorskip("gdstk")
    from chipforge_asap7.verification import connectivity as cv

    library = _library()
    top = build_rom_shift_row(spec, lib=library)
    gds = tmp_path / "shift.gds"
    library.write_gds(str(gds))
    flat = next(
        c for c in gdstk.read_gds(str(gds), unit=1e-6).cells if c.name == top.name
    )
    flat = flat.copy("flat").flatten()
    cell = gdstk.Cell("merged")
    for layer, datatype in {(p.layer, p.datatype) for p in flat.polygons}:
        same = [p for p in flat.polygons if (p.layer, p.datatype) == (layer, datatype)]
        cell.add(*gdstk.boolean(same, [], "or", layer=layer, datatype=datatype))
    cell.add(*flat.labels)
    gates = gdstk.boolean(
        cv.layer_polygons(cell, cv.GATE),
        cv.layer_polygons(cell, cv.GCUT),
        "not",
        precision=1e-6,
    )
    channels = gdstk.boolean(
        cv.layer_polygons(cell, cv.ACTIVE), gates, "and", precision=1e-6
    )
    devices, labels = cv.extract_connectivity(cell, expected_channels=len(channels))
    net = {}
    supply_ids: dict[str, set[int]] = {}
    for name, ids in labels.items():
        if name in ("VDD", "VSS"):
            supply_ids[name] = set(ids)
            continue
        assert len(ids) == 1, name
        net[name] = next(iter(ids))
    assert len(set(net.values())) == len(net)
    assert {"VDD", "VSS"} <= supply_ids.keys()

    def settle(inputs, held):
        value = dict(held)
        value.update(inputs)
        for _ in range(64):
            parent = {}

            def find(n, parent=parent):
                parent.setdefault(n, n)
                while parent[n] != n:
                    parent[n] = parent[parent[n]]
                    n = parent[n]
                return n

            for d in devices:
                g = value.get(d["gate"])
                if g is not None and g == (0 if d["pmos"] else 1):
                    a, b = d["terminals"]
                    if a not in inputs and b not in inputs:
                        parent[find(a)] = find(b)
            # Propagate sources
            groups = {}
            for d in devices:
                g = value.get(d["gate"])
                if g is not None and g == (0 if d["pmos"] else 1):
                    a, b = d["terminals"]
                    for src, dst in ((a, b), (b, a)):
                        if src in inputs and dst not in inputs:
                            groups.setdefault(find(dst), set()).add(inputs[src])
            new = dict(inputs)
            all_nodes = set(parent) | {n for d in devices for n in d["terminals"]}
            fights = []
            for n in all_nodes:
                if n in inputs:
                    continue
                r = find(n)
                vals = groups.get(r, set())
                if len(vals) == 1:
                    new[n] = next(iter(vals))
                elif len(vals) > 1:
                    fights.append(n)
                elif n in held:
                    new[n] = held[n]
                elif n in value:
                    new[n] = value[n]
            if new == value:
                assert not fights, f"settled with shorted drivers on nets {fights}"
                return value
            value = new
        raise AssertionError("shift ring did not settle")

    return net, supply_ids, settle


def test_shift_ring_switch_level_walk_and_rewind(tmp_path: Path):
    spec = RomShiftRowSpec(stages=8, prefix="FINE", export_m0=True)
    net, supply_ids, settle = _extract_and_settle_ring(tmp_path, spec)
    sup = {
        **{n: 1 for n in supply_ids["VDD"]},
        **{n: 0 for n in supply_ids["VSS"]},
    }

    def step(p1: int, p2: int, rstn: int, state: dict) -> dict:
        return settle(
            {**sup, net["P1"]: p1, net["P2"]: p2, net["RSTN"]: rstn},
            state,
        )

    def q_vec(state: dict) -> list[int | None]:
        return [state.get(net[f"FINE<{k}>"]) for k in range(8)]

    # Reset -> FINE<0> = 1, FINE<1..7> = 0, FINE_M<0> = 0
    st = step(0, 0, 0, {})
    st = step(0, 0, 1, st)
    assert q_vec(st) == [1, 0, 0, 0, 0, 0, 0, 0]
    assert st[net["FINE_M<0>"]] == 0

    # Walk 10 full steps (wraps around 7 -> 0 -> 1 -> 2)
    for idx in range(10):
        expected_cur = idx % 8
        expected_nxt = (idx + 1) % 8
        # Phase 1: Master captures Q[k-1]; FINE_M<0> captures FINE<7>
        st = step(1, 0, 1, st)
        assert q_vec(st) == [int(k == expected_cur) for k in range(8)]
        assert st[net["FINE_M<0>"]] == int(expected_cur == 7)
        # Non-overlapping gap
        st = step(0, 0, 1, st)
        assert st[net["FINE_M<0>"]] == int(expected_cur == 7)
        # Phase 2: Slave advances; FINE_M<0> holds rock-solid throughout P2!
        st = step(0, 1, 1, st)
        assert q_vec(st) == [int(k == expected_nxt) for k in range(8)]
        assert st[net["FINE_M<0>"]] == int(expected_cur == 7)
        # Idle
        st = step(0, 0, 1, st)
        assert q_vec(st) == [int(k == expected_nxt) for k in range(8)]

    # Rewind mid-stream (at stage 2) back to stage 0
    assert q_vec(st) == [0, 0, 1, 0, 0, 0, 0, 0]
    st = step(0, 0, 0, st)
    st = step(0, 0, 1, st)
    assert q_vec(st) == [1, 0, 0, 0, 0, 0, 0, 0]
    assert st[net["FINE_M<0>"]] == 0


# ── Sequential RomControlSpec DRC, LVS, and closed-loop BSIM-CMG 107 SPICE ───
SEQ_CTRL_SPECS = [
    dict(mux=1, rows=2, vt="rvt", shift_delay=6),
    dict(mux=2, rows=2, vt="rvt", sample_feedback=True, done_delay=3, shift_delay=6),
    dict(mux=4, rows=3, vt="rvt", sample_feedback=True, done_delay=3, shift_delay=8),
    dict(
        mux=4,
        rows=3,
        vt="lvt",
        sample_feedback=True,
        selective_precharge=True,
        prech_delay=6,
        done_delay=3,
        shift_delay=8,
    ),
    dict(
        mux=8,
        rows=3,
        vt="rvt",
        sample_feedback=True,
        done_delay=3,
        shift_delay=8,
    ),
]


def _make_seq_ctrl(cfg: dict):
    from chipforge_asap7.devices.rom_control import RomControlSpec

    return RomControlSpec(
        fingers=4,
        edge=True,
        chip_enable=True,
        sequential=True,
        band_height=(270, 270),
        **cfg,
    )


@pytest.mark.parametrize(
    "cfg",
    SEQ_CTRL_SPECS,
    ids=lambda c: f"m{c['mux']}_r{c['rows']}_{c['vt']}_sp{c.get('selective_precharge', False)}",
)
def test_sequential_control_drc_and_lvs(
    cfg, tmp_path: Path, asap7_drc, require_klayout
):
    from chipforge_asap7.devices.rom_control import build_rom_control_row

    spec = _make_seq_ctrl(cfg)
    # DRC inside terminated row
    library = _library()
    row = build_rom_control_row(spec, lib=library)
    support = {
        kind: build_row_support(
            RowSupportSpec(stack=spec.stack, kind=kind), lib=library
        )
        for kind in ("filler", "tap")
    }
    top = library.new_cell("seq_ctrl_terminated")
    cursor = 0
    for item in ("filler", "row", "filler", "tap", "filler"):
        cell = row if item == "row" else support[item]
        top.add(gdspy.CellReference(cell, origin=(cursor, 0)))
        cursor += spec.width if item == "row" else cell.get_bounding_box()[1][0]
    assert asap7_drc(library, top, tag=f"seq_ctrl_{spec.cell_name}") == []

    # KLayout LVS
    lib_lvs = _library()
    build_rom_control_row(spec, lib=lib_lvs)
    gds = tmp_path / "ctrl.gds"
    lib_lvs.write_gds(str(gds))
    ref = tmp_path / "ctrl_ref.spice"
    ref.write_text(spec.lvs_reference())
    res = run_lvs(gds, ref, tmp_path / "lvs", cell_name=spec.cell_name, tie_bodies=True)
    assert res.matched, res.report
    fins = sum(d[5] for d in spec.devices)
    assert res.extracted_netlist.read_text().count("M$") == fins


@pytest.mark.parametrize(
    "corner_name", ["typical", "fast", "slow"], ids=["tt", "ff", "ss"]
)
def test_closed_loop_seq_controller_and_rings_spice(corner_name: str, tmp_path: Path):
    """BSIM-CMG 107 closed-loop transient test of sequential controller +
    YSEL(2) + FINE(8) + COARSE(4) rings across TT/FF/SS:
    - Async RESETN -> (ysel=0, fine=0, coarse=0)
    - CE=0 idle cycle -> no EVAL, no pointer advance
    - 17 active reads -> walks YSEL(0->1->0), FINE(0..7->0), COARSE(0->1)
      with strictly non-overlapping PHI1/PHI2
    - Sync REWIND=1 -> no EVAL, resets cleanly back to (ysel=0, fine=0, coarse=0)
    - Subsequent CE=1 -> reads word 0 and advances to (ysel=1, fine=0, coarse=0)
    """
    import shutil
    import subprocess
    import numpy as np
    from chipforge_asap7.devices.rom_control import RomControlSpec
    from chipforge_asap7.devices.rom_timing import CORNERS, default_osdi
    from chipforge_asap7.devices.spice import _osdi_command_path, translate_asap7_model

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed")

    corner = CORNERS[corner_name]
    vdd = corner.vdd
    ctrl = RomControlSpec(
        fingers=4,
        edge=True,
        chip_enable=True,
        sequential=True,
        mux=2,
        sample_feedback=True,
        done_delay=5,
        shift_delay=8,
        band_height=(270, 270),
        rows=2,
    )
    ysel_ring = RomShiftRowSpec(stages=2, prefix="YSEL_Q", export_m0=True)
    fine_ring = RomShiftRowSpec(stages=8, prefix="FINE", export_m0=True)
    coarse_ring = RomShiftRowSpec(
        stages=4, stage_cpp=12, prefix="COARSE", export_m0=False, return_clk_pins=True
    )

    osdi = default_osdi(tmp_path)
    card = corner.model_card().read_text()
    model_file = tmp_path / f"models_{corner_name}.pm"
    model_file.write_text(
        "\n".join(translate_asap7_model(card, m) for m in ("nmos_rvt", "pmos_rvt"))
    )

    # Build a clean hierarchical netlist with behavioral replica RC (EVAL -> READY, SAMPLE -> SAMPLE_ACKB).
    # Cycle period: 1.5 ns (1500 ps) across all corners so even SS 0.63V 125C finishes comfortably.
    period_ps = 1500
    n_cycles = 21
    # Cycle 0: RESETN=0 (async reset)
    # Cycle 1: CE=0, REWIND=0 (idle -> ptr must stay 0)
    # Cycles 2..18: CE=1, REWIND=0 (17 reads: word 0..16 -> after cycle 18, ptr=17 => ysel=1, fine=0, coarse=1)
    # Cycle 19: CE=0, REWIND=1 (sync rewind -> ptr=0, no EVAL!)
    # Cycle 20: CE=1, REWIND=0 (read word 0 -> after cycle 20, ptr=1 => ysel=1, fine=0, coarse=0)
    t_edge = 15.0  # ps rise/fall

    def pwl_from_levels(levels: list[tuple[float, float]]) -> str:
        pts: list[str] = []
        for i, (t, v) in enumerate(levels):
            if i > 0:
                prev_v = levels[i - 1][1]
                if v != prev_v:
                    pts.append(f"{t - t_edge / 2:.1f}p {prev_v:.4f}")
                    pts.append(f"{t + t_edge / 2:.1f}p {v:.4f}")
                else:
                    pts.append(f"{t:.1f}p {v:.4f}")
            else:
                pts.append(f"{t:.1f}p {v:.4f}")
        return " ".join(pts)

    # CLK: rises at 500 + c*period, falls at 500 + c*period + 750
    clk_pts = [(0.0, 0.0)]
    rst_pts = [(0.0, 0.0), (1200.0, vdd)]
    ce_pts = [(0.0, 0.0)]
    rw_pts = [(0.0, 0.0)]
    for c in range(n_cycles):
        t_r = 500.0 + c * period_ps
        t_f = t_r + period_ps * 0.5
        clk_pts.append((t_r, vdd))
        clk_pts.append((t_f, 0.0))
        # Set CE / REWIND 200 ps before rising edge
        t_setup = t_r - 200.0
        ce_val = vdd if (2 <= c <= 18 or c == 20) else 0.0
        rw_val = vdd if c == 19 else 0.0
        if c >= 1:
            ce_pts.append((t_setup, ce_val))
            rw_pts.append((t_setup, rw_val))

    stop_ps = 500 + n_cycles * period_ps + 500
    raw_path = tmp_path / "sim.raw"

    def flat_osdi_lines(
        devices: tuple[tuple[str, str, str, str, str, int], ...],
        prefix: str,
        pin_map: dict[str, str],
        globals_set: set[str],
    ) -> list[str]:
        out: list[str] = []
        for name, d, g, s, flv, fins in devices:
            model = "nmos_rvt" if flv == "n" else "pmos_rvt"
            bulk = "0" if flv == "n" else "vdd"

            def mnet(n: str) -> str:
                if n in pin_map:
                    n = pin_map[n]
                if n == "VSS":
                    return "0"
                if n == "VDD":
                    return "vdd"
                if n in globals_set:
                    return n.replace("<", "_").replace(">", "")
                return f"{prefix}_{n}".replace("<", "_").replace(">", "")

            out.append(
                f"N{prefix}_{name} {mnet(d)} {mnet(g)} {mnet(s)} {bulk} {model} L=20n NFIN={fins} NF=1"
            )
        return out

    top_nets = {
        "CLK",
        "RESETN",
        "CE",
        "REWIND",
        "READY",
        "SAMPLE_ACKB",
        "PRECHN",
        "EVAL",
        "SAMPLE",
        "PTR_RSTN",
        "PHI1",
        "PHI2",
        "FPHI1",
        "FPHI2",
        "CPHI1",
        "CPHI2",
        "CRB1",
        "CRB2",
        "YSEL_M<0>",
        "FINE_M<0>",
        *(f"YSEL_Q<{w}>" for w in range(2)),
        *(f"YSEL<{w}>" for w in range(2)),
        *(f"FINE<{k}>" for k in range(8)),
        *(f"COARSE<{k}>" for k in range(4)),
    }
    inst_lines = [
        *flat_osdi_lines(ctrl.devices, "C", {}, top_nets),
        *flat_osdi_lines(
            ysel_ring.devices,
            "Y",
            {
                "P1": "PHI1",
                "P2": "PHI2",
                "RSTN": "PTR_RSTN",
                "YSEL_Q_M<0>": "YSEL_M<0>",
            },
            top_nets,
        ),
        *flat_osdi_lines(
            fine_ring.devices,
            "F",
            {"P1": "FPHI1", "P2": "FPHI2", "RSTN": "PTR_RSTN"},
            top_nets,
        ),
        *flat_osdi_lines(
            coarse_ring.devices,
            "G",
            {
                "P1": "CPHI1",
                "P2": "CPHI2",
                "RSTN": "PTR_RSTN",
                "P1B": "CRB1",
                "P2B": "CRB2",
            },
            top_nets,
        ),
    ]

    deck = "\n".join(
        [
            f"* Closed-loop sequential controller + 3-level shift ring SPICE test ({corner_name})",
            f".temp {corner.temperature_c}",
            ".options reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear rshunt=1e10 cshunt=1e-16 itl4=100 bypass=0",
            f'.include "{model_file}"',
            f"VDD vdd 0 {vdd:.4f}",
            f"VCLK CLK 0 PWL({pwl_from_levels(clk_pts)})",
            f"VRST RESETN 0 PWL({pwl_from_levels(rst_pts)})",
            f"VCE CE 0 PWL({pwl_from_levels(ce_pts)})",
            f"VRW REWIND 0 PWL({pwl_from_levels(rw_pts)})",
            *inst_lines,
            # Pure BSIM-CMG replica delay (2-inv buffer EVAL -> READY ~45ps, 1-inv SAMPLE -> SAMPLE_ACKB ~20ps)
            "NREP1_P READY_N EVAL vdd vdd pmos_rvt L=20n NFIN=4 NF=1",
            "NREP1_N READY_N EVAL 0 0 nmos_rvt L=20n NFIN=4 NF=1",
            "CREP1 READY_N 0 8f",
            "NREP2_P READY READY_N vdd vdd pmos_rvt L=20n NFIN=4 NF=1",
            "NREP2_N READY READY_N 0 0 nmos_rvt L=20n NFIN=4 NF=1",
            "CREP2 READY 0 8f",
            "NACK_P SAMPLE_ACKB SAMPLE vdd vdd pmos_rvt L=20n NFIN=4 NF=1",
            "NACK_N SAMPLE_ACKB SAMPLE 0 0 nmos_rvt L=20n NFIN=4 NF=1",
            "CACK SAMPLE_ACKB 0 6f",
            "CC1 CPHI1 0 30f",
            "CC2 CPHI2 0 30f",
            "CRST PTR_RSTN 0 30f",
            ".control",
            "set num_threads=1",
            f"pre_osdi {_osdi_command_path(osdi)}",
            "set wr_singlescale",
            "set numdgt=7",
            "save v(eval) v(phi1) v(phi2) v(ysel_0) v(ysel_1) v(fine_0) v(fine_1) v(fine_7) v(coarse_0) v(coarse_1)",
            f"tran 2p {stop_ps}p 0 2p uic",
            f"wrdata {raw_path} v(eval) v(phi1) v(phi2) v(ysel_0) v(ysel_1) v(fine_0) v(fine_1) v(fine_7) v(coarse_0) v(coarse_1)",
            "quit",
            ".endc",
            ".end",
            "",
        ]
    )
    deck_path = tmp_path / "deck.sp"
    deck_path.write_text(deck)
    proc = subprocess.run(
        ["ngspice", "-b", str(deck_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = np.loadtxt(raw_path)
    # wr_singlescale: col 0 = time, cols 1..10 = signals
    t_ps = data[:, 0] * 1e12
    assert t_ps[-1] >= stop_ps - 1.0, (
        f"transient aborted early at {t_ps[-1]:.1f}ps < {stop_ps}ps:\n{proc.stdout}\n{proc.stderr}"
    )
    sigs = {
        "eval": data[:, 1],
        "phi1": data[:, 2],
        "phi2": data[:, 3],
        "y0": data[:, 4],
        "y1": data[:, 5],
        "f0": data[:, 6],
        "f1": data[:, 7],
        "f7": data[:, 8],
        "c0": data[:, 9],
        "c1": data[:, 10],
    }
    mid = 0.5 * vdd

    def sample_bit(name: str, time_ps: float) -> int:
        val = float(np.interp(time_ps, t_ps, sigs[name]))
        assert val < 0.2 * vdd or val > 0.8 * vdd, (
            f"{name}@{time_ps}ps={val:.3f}V not rail"
        )
        return int(val > mid)

    # 1. Verify PHI1 and PHI2 NEVER overlap (> 0.5 VDD simultaneously)!
    overlap = np.logical_and(sigs["phi1"] > mid, sigs["phi2"] > mid)
    assert not np.any(overlap), f"PHI1 and PHI2 overlapped at {corner_name}!"

    # 2. Sample right before each CLK rising edge (t_r - 50 ps) to check settled pointer state!
    # Before cycle 1 (after RESETN): ptr=0 -> y0=1, y1=0, f0=1, c0=1, c1=0
    t_c1 = 500 + 1 * period_ps - 50
    assert (
        sample_bit("y0", t_c1),
        sample_bit("y1", t_c1),
        sample_bit("f0", t_c1),
        sample_bit("c0", t_c1),
        sample_bit("c1", t_c1),
    ) == (1, 0, 1, 1, 0)

    # Cycle 1 was CE=0 (idle): EVAL must stay low during cycle 1, and before cycle 2 ptr still 0!
    mask_c1 = (t_ps >= 500 + 1 * period_ps) & (t_ps <= 500 + 2 * period_ps - 100)
    assert np.max(sigs["eval"][mask_c1]) < 0.1 * vdd, "EVAL pulsed on CE=0 idle cycle!"
    t_c2 = 500 + 2 * period_ps - 50
    assert (sample_bit("y0", t_c2), sample_bit("f0", t_c2), sample_bit("c0", t_c2)) == (
        1,
        1,
        1,
    )

    # After 1 read (cycle 2): before cycle 3 -> ptr=1 (y0=0, y1=1, f0=1, c0=1)
    t_c3 = 500 + 3 * period_ps - 50
    assert (
        sample_bit("y0", t_c3),
        sample_bit("y1", t_c3),
        sample_bit("f0", t_c3),
        sample_bit("f1", t_c3),
        sample_bit("c0", t_c3),
    ) == (0, 1, 1, 0, 1)

    # After 2 reads (cycle 3): before cycle 4 -> ptr=2 (y0=1, y1=0, f0=0, f1=1, c0=1) -> YSEL wrapped & FINE incremented!
    t_c4 = 500 + 4 * period_ps - 50
    assert (
        sample_bit("y0", t_c4),
        sample_bit("y1", t_c4),
        sample_bit("f0", t_c4),
        sample_bit("f1", t_c4),
        sample_bit("c0", t_c4),
    ) == (1, 0, 0, 1, 1)

    # After 15 reads (cycle 16): before cycle 17 -> ptr=15 (y1=1, f7=1, c0=1, c1=0)
    t_c17 = 500 + 17 * period_ps - 50
    assert (
        sample_bit("y1", t_c17),
        sample_bit("f7", t_c17),
        sample_bit("c0", t_c17),
        sample_bit("c1", t_c17),
    ) == (1, 1, 1, 0)

    # After 16 reads (cycle 17): before cycle 18 -> ptr=16 (y0=1, f0=1, c0=0, c1=1) -> BOTH YSEL & FINE wrapped & COARSE incremented!!
    t_c18 = 500 + 18 * period_ps - 50
    assert (
        sample_bit("y0", t_c18),
        sample_bit("f0", t_c18),
        sample_bit("c0", t_c18),
        sample_bit("c1", t_c18),
    ) == (1, 1, 0, 1)

    # After 17 reads (cycle 18): before cycle 19 -> ptr=17 (y1=1, f0=1, c1=1)
    t_c19 = 500 + 19 * period_ps - 50
    assert (
        sample_bit("y1", t_c19),
        sample_bit("f0", t_c19),
        sample_bit("c1", t_c19),
    ) == (1, 1, 1)

    # Cycle 19 was REWIND=1: EVAL must stay low, and before cycle 20 ptr must be back to 0!
    mask_c19 = (t_ps >= 500 + 19 * period_ps) & (t_ps <= 500 + 20 * period_ps - 100)
    assert np.max(sigs["eval"][mask_c19]) < 0.1 * vdd, "EVAL pulsed on REWIND cycle!"
    t_c20 = 500 + 20 * period_ps - 50
    assert (
        sample_bit("y0", t_c20),
        sample_bit("f0", t_c20),
        sample_bit("c0", t_c20),
        sample_bit("c1", t_c20),
    ) == (1, 1, 1, 0)

    # Cycle 20 was CE=1 (read word 0 again): EVAL pulsed, and after cycle 20 ptr=1 (y1=1, f0=1, c0=1)!
    mask_c20 = (t_ps >= 500 + 20 * period_ps) & (t_ps <= 500 + 21 * period_ps - 100)
    assert np.max(sigs["eval"][mask_c20]) > 0.8 * vdd, "EVAL did not fire after REWIND!"
    t_end = 500 + 21 * period_ps - 50
    assert (
        sample_bit("y0", t_end),
        sample_bit("y1", t_end),
        sample_bit("f0", t_end),
        sample_bit("c0", t_end),
    ) == (0, 1, 1, 1)
