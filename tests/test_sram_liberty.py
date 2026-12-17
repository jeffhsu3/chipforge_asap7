"""Unit, OpenSTA, and OpenROAD tests for ASAP7 SRAM 2D NLDM + power Liberty.

Covers both SRAM families:
- ``sram6t`` (split-6T 1RW): ``64x8``, ``256x64``, ``512x64``
- ``sram1r1w`` (8T 1R1W): ``64x4``, ``128x28``

OpenSTA tests verify 0 warnings / 0 errors across ``tt``/``ff``/``ss`` for
``read_liberty``, ``link_design``, ``report_checks`` (setup & hold),
``report_check_types -min_pulse_width -min_period -max_capacitance -max_transition``,
and quantitative ``report_power`` (leakage within 1% of ``cell_leakage_power``
and mode-conditional dynamic power matching ``E_mode * f`` with
idle below either access, simultaneous access highest for 1R1W).

Full GDS/LEF/manifest ``write_views()`` + OpenROAD ``read_lef`` tests run when
``gdstk`` and OpenFinRAM cell libraries are available.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from chipforge_asap7.sram1r1w.periphery import MacroSpec as Sram1r1wSpec
from chipforge_asap7.sram1r1w.views import (
    CORNERS as SRAM1R1W_CORNERS,
)
from chipforge_asap7.sram1r1w.views import (
    estimate_timing as estimate_1r1w,
)
from chipforge_asap7.sram1r1w.views import (
    macro_liberty as liberty_1r1w,
)
from chipforge_asap7.sram6t.periphery import MacroSpec as Sram6tSpec
from chipforge_asap7.sram6t.views import (
    CORNERS as SRAM6T_CORNERS,
)
from chipforge_asap7.sram6t.views import (
    estimate_timing as estimate_6t,
)
from chipforge_asap7.sram6t.views import (
    macro_liberty as liberty_6t,
)
from chipforge_asap7.sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    MANIFEST_SCHEMA,
    SRAM_CORNERS,
    TIMING_REPORT_SCHEMA,
    SramCornerTiming,
    build_sram_manifest,
    load_sram_timing_report,
    normalize_corner,
    save_sram_timing_report,
    write_sram_manifest,
)


def _find_sta() -> Path | None:
    candidate = shutil.which("sta")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/sta"
    return fallback if fallback.is_file() else None


def _find_openroad() -> Path | None:
    candidate = shutil.which("openroad")
    if candidate:
        return Path(candidate)
    fallback = Path.home() / "bin/usr/local/bin/openroad"
    return fallback if fallback.is_file() else None


def _find_tech_lef() -> Path:
    rel = Path("asap7sc7p5t_28/techlef_misc/asap7_tech_1x_201209.lef")
    if env := os.environ.get("ASAP7_TECH_LEF"):
        return Path(env)
    repos_dir = Path(__file__).resolve().parents[2]
    for candidate in (repos_dir / rel, repos_dir / "asap7" / rel):
        if candidate.exists():
            return candidate
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=Path(__file__).resolve().parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        main_repos = Path(common).resolve().parents[1]
        for candidate in (main_repos / rel, main_repos / "asap7" / rel):
            if candidate.exists():
                return candidate
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return repos_dir / rel


def _parse_macro_power(stdout: str) -> tuple[float, float, float, float]:
    """Return ``(internal_w, switching_w, leakage_w, total_w)`` from OpenSTA ``report_power``."""
    line = next(ln for ln in stdout.splitlines() if ln.startswith("Macro"))
    parts = line.split()
    return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])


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


# ── Corner definitions & legacy CORNERS monotonic fix ────────────────────────


def test_corners_match_asap7_pvt_and_legacy_periods_are_monotonic():
    assert normalize_corner("typical") == normalize_corner("TT") == "tt"
    assert normalize_corner("fast") == normalize_corner("FF") == "ff"
    assert normalize_corner("slow") == normalize_corner("SS") == "ss"
    with pytest.raises(ValueError, match="unknown SRAM Liberty corner"):
        normalize_corner("bogus")

    assert (SRAM_CORNERS["tt"].voltage, SRAM_CORNERS["tt"].temperature_c) == (0.70, 25.0)
    assert (SRAM_CORNERS["ff"].voltage, SRAM_CORNERS["ff"].temperature_c) == (0.77, -40.0)
    assert (SRAM_CORNERS["ss"].voltage, SRAM_CORNERS["ss"].temperature_c) == (0.63, 125.0)

    # Bug fix verification: ff < tt < ss min_period in exported CORNERS tables.
    for tbl in (
        SRAM6T_CORNERS,
        SRAM1R1W_CORNERS,
    ):
        assert tbl["ff"].period < tbl["tt"].period < tbl["ss"].period
        assert tbl["ff"].clk_dout < tbl["tt"].clk_dout < tbl["ss"].clk_dout


# ── Analytical model monotonicity & physical scaling ─────────────────────────


@pytest.mark.parametrize("wl,bits", [(8, 8), (32, 64), (64, 64)])
def test_sram6t_corner_mode_and_2d_table_monotonicity(wl: int, bits: int):
    spec = Sram6tSpec(wl, bits)
    t = {c: estimate_6t(spec, c) for c in ("ff", "tt", "ss")}

    # Corner ordering: timing & leakage ff < tt < ss; dynamic energy ss < tt < ff (Vdd^2).
    assert t["ff"].nominal_clk_q_ps < t["tt"].nominal_clk_q_ps < t["ss"].nominal_clk_q_ps
    assert t["ff"].min_period_ps < t["tt"].min_period_ps < t["ss"].min_period_ps
    assert t["ff"].min_pulse_width_high_ps < t["tt"].min_pulse_width_high_ps < t["ss"].min_pulse_width_high_ps
    assert t["ff"].min_pulse_width_low_ps < t["tt"].min_pulse_width_low_ps < t["ss"].min_pulse_width_low_ps
    assert t["ff"].leakage_nw < t["tt"].leakage_nw < t["ss"].leakage_nw
    for mode in ("idle", "read", "write"):
        assert t["ss"].mode_energy_pj[mode] < t["tt"].mode_energy_pj[mode] < t["ff"].mode_energy_pj[mode]

    for c_key, ct in t.items():
        assert ct.slews_ps == INDEX_SLEWS_PS
        assert ct.loads_ff == INDEX_LOADS_FF
        # A read swings all four muxed pairs of a bit, and costs about what a write does.
        assert 0 < ct.mode_energy_pj["idle"] < 0.2 * ct.mode_energy_pj["write"]
        assert ct.mode_energy_pj["write"] == pytest.approx(ct.mode_energy_pj["read"], rel=0.15)
        assert ct.dout_toggle_fj > 0
        assert ct.min_pulse_width_high_ps + ct.min_pulse_width_low_ps < ct.min_period_ps
        for table in (ct.clk_q_rise, ct.clk_q_fall, ct.slew_rise, ct.slew_fall):
            assert len(table) == 3 and all(len(row) == 4 for row in table)
            for row in table:
                assert all(row[i] < row[i + 1] for i in range(3)), (c_key, row)
            for col in range(4):
                assert all(table[r][col] < table[r + 1][col] for r in range(2)), (c_key, col)


@pytest.mark.parametrize("wl,bits", [(16, 4), (32, 28), (64, 64), (256, 64)])
def test_sram1r1w_corner_mode_and_2d_table_monotonicity(wl: int, bits: int):
    spec = Sram1r1wSpec(wl, bits)
    t = {c: estimate_1r1w(spec, c) for c in ("ff", "tt", "ss")}

    assert t["ff"].nominal_clk_q_ps < t["tt"].nominal_clk_q_ps < t["ss"].nominal_clk_q_ps
    assert t["ff"].min_period_ps < t["tt"].min_period_ps < t["ss"].min_period_ps
    assert t["ff"].min_pulse_width_high_ps < t["tt"].min_pulse_width_high_ps < t["ss"].min_pulse_width_high_ps
    assert t["ff"].min_pulse_width_low_ps < t["tt"].min_pulse_width_low_ps < t["ss"].min_pulse_width_low_ps
    assert t["ff"].leakage_nw < t["tt"].leakage_nw < t["ss"].leakage_nw
    for mode in ("idle", "read", "write", "rw"):
        assert t["ss"].mode_energy_pj[mode] < t["tt"].mode_energy_pj[mode] < t["ff"].mode_energy_pj[mode]

    for c_key, ct in t.items():
        m = ct.mode_energy_pj
        assert 0 < m["idle"] < min(m["write"], m["read"]) and max(m["write"], m["read"]) < m["rw"]
        if bits <= 28:
            assert m["write"] < m["read"]
        assert ct.dout_toggle_fj > 0
        assert ct.min_pulse_width_high_ps + ct.min_pulse_width_low_ps < ct.min_period_ps
        for table in (ct.clk_q_rise, ct.clk_q_fall, ct.slew_rise, ct.slew_fall):
            assert len(table) == 3 and all(len(row) == 4 for row in table)
            for row in table:
                assert all(row[i] < row[i + 1] for i in range(3)), (c_key, row)
            for col in range(4):
                assert all(table[r][col] < table[r + 1][col] for r in range(2)), (c_key, col)


def _nominal_delay(timing: SramCornerTiming) -> tuple[float, float]:
    """CLK to DOUT rising and falling at 20 ps slew and 2 fF, without the margin."""
    margin = timing.provenance["margin"]
    lo = max(i for i, slew in enumerate(INDEX_SLEWS_PS) if slew <= 20.0)
    frac = (20.0 - INDEX_SLEWS_PS[lo]) / (INDEX_SLEWS_PS[lo + 1] - INDEX_SLEWS_PS[lo])
    k = INDEX_LOADS_FF.index(2.0)
    rise, fall = (t[lo][k] + (t[lo + 1][k] - t[lo][k]) * frac for t in (timing.clk_q_rise, timing.clk_q_fall))
    return rise / margin, fall / margin


def test_sram_wire_runs_fit_slow_liberty():
    """Keep the maximum-wire check independent of the typical-wire anchors."""
    seen = set()
    with (Path(__file__).parents[1] / "docs/sram_wire_results.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["revision"] != "new":
                continue
            kind, words, bits = (int(row[k]) for k in ("compiler", "words", "bits"))
            assert row["passed"] == "True" and float(row["min_write_margin_ps"]) > 0
            assert float(row["split"]) >= 134 and float(row["pulse"]) >= 18
            if row["corner"] == "ss" and row["wire"] == "maximum":
                seen.add((kind, words, bits))
                if kind == 6:
                    timing = estimate_6t(Sram6tSpec(words // 8, bits), "ss")
                else:
                    timing = estimate_1r1w(Sram1r1wSpec(words // 4, bits), "ss")
                assert timing.provenance["margin"] == 1.25
                assert float(row["clk_q_max_ps"]) < 1.25 * min(_nominal_delay(timing))
    assert len(seen) == 9 + 14


def test_512_word_replica_trunk_delay():
    """The intermediate 48-bit macro is independent of the 44 and 52 bit anchors."""
    from chipforge_asap7.sram6t.band_wires import replica_trunk_um

    for bits in range(42, 55):
        assert (replica_trunk_um(Sram6tSpec(64, bits)) > 14) == (43 <= bits <= 53)
    assert _nominal_delay(estimate_6t(Sram6tSpec(64, 53), "tt"))[0] == pytest.approx(437.8, abs=0.02)
    for corner, ps in (("tt", 429.4), ("ff", 333.2), ("ss", 596.2)):
        assert _nominal_delay(estimate_6t(Sram6tSpec(64, 48), corner))[0] == pytest.approx(ps, rel=0.01)


def test_sram1r1w_delay_and_energy_are_the_simulated_ones():
    from chipforge_asap7.sram1r1w import views

    for corner, depths in views._RUNS.items():
        for wl, runs in depths.items():
            for bits, (ps, read, write, rw) in zip(views._ANCHOR_BITS, runs, strict=True):
                timing = estimate_1r1w(Sram1r1wSpec(wl, bits), corner)
                assert _nominal_delay(timing) == pytest.approx((ps, ps), abs=0.02)
                assert tuple(timing.mode_energy_pj[k] for k in ("read", "write", "rw")) == (read, write, rw)


def test_sram1r1w_deep_macros_gain_what_the_characterizer_measured():
    """At 512 and 1024 words each 128-word run gains what the characterizer's
    benches gained from 128 words, and at 1024 words the minimum period is
    its search, which also bounds the period at 256 words."""
    from chipforge_asap7.sram1r1w import views

    for corner, depths in views._DEPTH_RUNS.items():
        for wl in sorted(depths)[1:]:
            for bits, shallow, deep in zip(views._DEPTH_BITS, depths[32], depths[wl], strict=True):
                run = views._interp_bits(views._RUNS[corner][32], bits)
                want = tuple(r + d - s for r, s, d in zip(run, shallow, deep, strict=True))
                timing = estimate_1r1w(Sram1r1wSpec(wl, bits), corner)
                assert _nominal_delay(timing) == pytest.approx((want[0], want[0]), abs=0.02)
                energies = tuple(timing.mode_energy_pj[k] for k in ("read", "write", "rw"))
                assert energies == pytest.approx(want[1:], abs=1e-9), (corner, wl, bits)
    for corner, depths in views._DEPTH_PERIODS.items():
        for wl, periods in depths.items():
            for bits, ps in zip(views._DEPTH_BITS, periods, strict=True):
                raw = estimate_1r1w(Sram1r1wSpec(wl, bits), corner).min_period_ps / views.MARGIN
                if wl == views._DEEP_WORDLINES:
                    assert raw == pytest.approx(ps, abs=0.01), (corner, bits)
                else:
                    assert raw >= ps - 0.01, (corner, wl, bits)


#: Between the depth anchors, typical wires: the read probe's far ``DOUT``
#: after ``CLK`` (ps, 20 ps ramps, 2 fF) and the characterizer's period search
#: (raw ps, ``None`` where not run), ``(wordlines, bits)``.  See
#: ``docs/sram_1r1w.md``, "Past 128 words".
SRAM1R1W_DEPTH_CHECKS: dict[str, dict[tuple[int, int], tuple[float, float | None]]] = {
    "tt": {
        (64, 2): (274.4, None),
        (64, 32): (342.0, None),
        (64, 64): (377.6, None),
        (128, 2): (317.8, 387.01),
        (128, 32): (386.0, 476.3),
        (128, 64): (422.5, 580.72),
    },
    "ff": {
        (64, 2): (199.0, None),
        (64, 32): (248.9, None),
        (64, 64): (292.3, None),
        (128, 2): (229.8, None),
        (128, 32): (280.2, None),
        (128, 64): (323.9, None),
    },
    "ss": {
        (64, 2): (398.8, None),
        (64, 32): (503.9, None),
        (64, 64): (525.9, None),
        (128, 2): (462.7, 554.63),
        (128, 32): (568.6, 710.94),
        (128, 64): (592.3, 835.69),
    },
}  # fmt: skip


#: The characterizer at 256 words, which no anchor measured: CLK to ``DOUT``
#: (ps) and the read, write and simultaneous energies (pJ), as
#: ``views._DEPTH_RUNS`` records them.
SRAM1R1W_DEPTH_BENCH_CHECKS: dict[str, dict[tuple[int, int], tuple[float, float, float, float]]] = {
    "tt": {(64, 64): (379.35, 0.758273, 0.861406, 1.618036)},
    "ff": {(64, 32): (250.63, 0.507019, 0.568142, 1.07475)},
}  # fmt: skip


def test_sram1r1w_between_the_depth_anchors():
    """The read probes, a bench apart from the characterizer's, put CLK to
    ``DOUT`` within 2% of the Liberty's at 256 and 512 words; at 512 words,
    which no period anchor measured, the minimum period is never under the
    searches and at most 15% over them, before the margin; and at 256 words
    the characterizer lies on the line `_depth_gain` draws."""
    from chipforge_asap7.sram1r1w import views

    for corner, checks in SRAM1R1W_DEPTH_CHECKS.items():
        for (wl, bits), (dout, period) in checks.items():
            timing = estimate_1r1w(Sram1r1wSpec(wl, bits), corner)
            assert _nominal_delay(timing)[0] == pytest.approx(dout, rel=0.02), (corner, wl, bits)
            if period is not None:
                assert period <= timing.min_period_ps / views.MARGIN <= 1.15 * period, (corner, wl, bits)
    # On the characterizer's own benches the gain with depth is linear
    # enough between 128 and 512 words: within 1% on delay, 5% on energy.
    for corner, checks in SRAM1R1W_DEPTH_BENCH_CHECKS.items():
        for (wl, bits), run in checks.items():
            shallow = views._DEPTH_RUNS[corner][32][views._DEPTH_BITS.index(bits)]
            line = [s + g for s, g in zip(shallow, views._depth_gain(corner, wl, bits), strict=True)]
            assert line[0] == pytest.approx(run[0], rel=0.01), (corner, wl, bits)
            assert line[1:] == pytest.approx(run[1:], rel=0.05), (corner, wl, bits)


def test_sram6t_delay_and_energy_are_the_simulated_ones():
    """At every shape `views._RUNS` holds, the model is the run; the Liberty
    is its delay with the margin, and its energies."""
    from itertools import pairwise

    from chipforge_asap7.sram6t import views

    for c_key, kinds in views._RUNS.items():
        for xs, rows in zip(views._ANCHOR_COLUMNS, kinds, strict=True):
            assert all(a < b for (a, _), (b, _) in pairwise(rows))
            for wl, runs in rows:
                for columns, (ps, read, write) in zip(xs, runs, strict=True):
                    spec = Sram6tSpec(wl, 2 * columns)
                    run = views._simulated(wl, columns, c_key, spec.model.c_fin_fF)
                    assert run == pytest.approx((ps, read, write), rel=1e-9), (c_key, wl, columns)
                    if wl == 64:
                        t = estimate_6t(spec, c_key)
                        assert _nominal_delay(t) == pytest.approx((ps, ps), abs=0.02), (c_key, wl, columns)
                        assert (t.mode_energy_pj["read"], t.mode_energy_pj["write"]) == (read, write)
    # A kind of stack ends where the generator changes the circuit for every depth.
    def circuit(bits: int) -> tuple:
        spec = Sram6tSpec(256, bits)
        return spec.prechn_rows, spec.sae_m5_tracks, spec.done_delay

    ends = [b for b in range(2, 128, 2) if circuit(b) != circuit(b + 2)]
    assert ends == [2 * xs[-1] for xs in views._ANCHOR_COLUMNS[:-1]] == [16, 32, 64, 96]


#: Shapes the model is not given: corner, word slots a side, bits, CLK to DOUT
#: (ps), read and write energy (pJ) of the reduced netlist at 2 ns, 20 ps, 2 fF.
SRAM6T_CHECK_RUNS = (
    ("tt", 4, 2, 228.9, 0.0462, 0.0444),
    ("tt", 8, 12, 283.6, 0.1164, 0.1034),
    ("tt", 64, 26, 339.9, 0.43, 0.4085),
    ("tt", 64, 28, 343.0, 0.451, 0.4257),
    ("tt", 64, 40, 371.5, 0.5939, 0.5598),
    ("tt", 64, 50, 434.7, 0.8287, 0.7941),
    ("tt", 64, 60, 399.5, 0.9068, 0.8629),
    ("ff", 64, 60, 303.4, 1.3008, 1.2313),
    ("tt", 128, 80, 468.5, 1.6495, 1.6223),
    ("tt", 256, 48, 482.0, 1.6412, 1.6812),
    ("ff", 256, 48, 366.8, 2.202, 2.2373),
    ("ss", 256, 48, 677.7, 1.2286, 1.2655),
    ("tt", 256, 112, 605.5, 3.8759, 3.9666),
)


@pytest.mark.parametrize(("c_key", "wl", "bits", "ps", "read", "write"), SRAM6T_CHECK_RUNS)
def test_sram6t_model_interpolates_between_the_runs(c_key, wl, bits, ps, read, write):
    t = estimate_6t(Sram6tSpec(wl, bits), c_key)
    assert 0.97 * ps <= _nominal_delay(t)[0] <= 1.05 * ps
    assert 0.93 * read <= t.mode_energy_pj["read"] <= 1.15 * read
    assert 0.93 * write <= t.mode_energy_pj["write"] <= 1.15 * write


def test_sram6t_delay_grows_with_width():
    """The replica trunk disappears between 512×52 and 512×54."""
    from itertools import pairwise

    from chipforge_asap7.sram6t import views

    for c_key in ("tt", "ff", "ss"):
        for wl, widest in ((4, 16), (8, 16), (16, 32), (32, 64), (64, 64), (128, 128), (256, 128)):
            c_fin = Sram6tSpec(wl, 2).model.c_fin_fF
            qs = [views._simulated(wl, columns, c_key, c_fin)[0] for columns in range(1, widest // 2 + 1)]
            for columns, (a, b) in enumerate(pairwise(qs), 1):
                if (wl, columns) == (64, 26):
                    assert 20 < a - b < 80
                else:
                    assert a - 5.0 < b, (c_key, wl, columns, a, b)
            assert qs[-1] > 1.15 * qs[0]


#: Reduced-netlist SPICE at a 2 ns period, ps after CLK's half: the last access
#: latch's ``CKP`` within 0.2 V of the supply (shut), and ``PN`` down to 0.2 V.
SRAM6T_LATCH_RUNS = {
    "tt": {
        (8, 2): (39.9, 70.1),
        (8, 16): (44.8, 102.2),
        (128, 2): (53.6, 68.5),
        (256, 2): (54.8, 68.6),
        (64, 16): (50.3, 87.6),
        (256, 18): (56.4, 100.9),
        (32, 34): (45.1, 94.0),
        (256, 34): (52.8, 99.6),
        (128, 66): (56.0, 97.2),
        (256, 98): (59.2, 94.3),
    },
    "ff": {
        (8, 2): (30.3, 51.6),
        (8, 16): (34.6, 67.4),
        (128, 2): (39.7, 49.3),
        (256, 2): (40.6, 49.3),
        (64, 16): (39.0, 55.8),
        (256, 18): (43.9, 73.4),
        (32, 34): (35.0, 66.3),
        (256, 34): (43.1, 71.3),
        (128, 66): (46.0, 71.5),
        (256, 98): (51.5, 71.3),
    },
    "ss": {
        (8, 2): (55.0, 100.4),
        (8, 16): (61.2, 154.4),
        (128, 2): (76.2, 100.5),
        (256, 2): (77.8, 100.7),
        (64, 16): (68.8, 144.2),
        (256, 18): (77.4, 145.6),
        (32, 34): (61.6, 139.0),
        (256, 34): (70.6, 146.2),
        (128, 66): (74.2, 143.6),
        (256, 98): (75.8, 135.9),
    },
}  # fmt: skip


def test_sram6t_hold_and_clock_high_bound_the_latch_clock_in_spice():
    """ADDR, WEB and DIN hold until the access latches have shut on ``LCK``,
    and CLK stays high until ``PN`` keeps them shut without it: with CLK low
    sooner, ``LCK = NAND(CLKB, PN)`` falls and they open inside the access."""
    from chipforge_asap7.sram6t import views

    for c_key, runs in SRAM6T_LATCH_RUNS.items():
        for (wl, bits), (shut, pn_low) in runs.items():
            spec = Sram6tSpec(wl, bits)
            t = estimate_6t(spec, c_key)
            assert t.hold_ps["ADDR"] == t.hold_ps["WEB"] == t.hold_ps["DIN"]
            # The Liberty margin is over a model that bounds the run by itself.
            assert views.MARGIN * shut <= t.hold_ps["DIN"] <= views.MARGIN * (shut + 27.0), (c_key, wl, bits)
            assert views.MARGIN * pn_low <= t.min_pulse_width_high_ps, (c_key, wl, bits)
            assert pn_low <= views.clk_to_pn_ps(spec, c_key) <= pn_low + 36.0, (c_key, wl, bits)
    # On PRECHN the latches of 512 x 64 shut 277 ps after CLK at the slow corner.
    assert estimate_6t(Sram6tSpec(64, 64), "ss").hold_ps["WEB"] < 110.0


#: The 1R1W's hold to CLK rising on the reduced RC bench
#: (`characterize.measure_setup_hold`, wire model ``rc``, 5 ps steps), raw ps:
#: ``(wordlines, bits): (WEB and REB, WADDR, RADDR, DIN)``.  See
#: ``docs/sram_1r1w.md``, "Access latch hold".
SRAM1R1W_HOLD_RUNS: dict[str, dict[tuple[int, int], tuple[float, float, float, float]]] = {
    "tt": {
        (16, 4): (0.0, 23.6, 19.31, 20.8),
        (32, 2): (0.0, 23.6, 20.8, 20.8),
        (32, 28): (1.2, 26.4, 20.8, 26.4),
        (64, 64): (5.31, 35.24, 25.46, 28.28),
        (128, 2): (5.31, 36.03, 28.95, 28.95),
        (128, 64): (6.8, 37.15, 28.57, 41.43),
        (256, 2): (6.8, 48.57, 37.72, 41.77),
        (256, 32): (9.6, 46.24, 37.38, 46.24),
        (256, 64): (12.4, 50.46, 42.77, 50.46),
    },
    "ff": {
        (32, 28): (1.2, 20.8, 15.2, 23.6),
        (128, 2): (5.31, 28.81, 21.76, 21.76),
        (128, 64): (9.6, 34.48, 25.83, 34.48),
        (256, 2): (6.8, 37.98, 30.35, 30.35),
        (256, 64): (15.2, 44.88, 34.31, 44.88),
    },
    "ss": {
        (32, 2): (0.0, 34.8, 26.4, 26.4),
        (32, 28): (1.2, 34.8, 26.4, 37.6),
        (128, 2): (1.2, 49.14, 38.7, 38.7),
        (128, 64): (6.8, 51.72, 39.34, 51.72),
        (256, 2): (6.8, 67.83, 51.0, 56.09),
        (256, 64): (12.4, 64.41, 47.9, 63.94),
    },
}  # fmt: skip


def test_sram1r1w_hold_bounds_the_rc_bench():
    """``WADDR``, ``RADDR`` and ``DIN`` hold until their port's ``LCK`` has
    shut the access latches: the model, before the Liberty's margin, bounds
    every RC bench run from 64 to 1024 words by itself, and by at most 17 ps.
    ``WEB`` and ``REB`` latch on ``CLK`` and hold far less than their Liberty."""
    from chipforge_asap7.sram1r1w import views

    for c_key, runs in SRAM1R1W_HOLD_RUNS.items():
        for (wl, bits), (enable, *latched) in runs.items():
            spec = Sram1r1wSpec(wl, bits)
            hold = estimate_1r1w(spec, c_key).hold_ps
            for pin, ps in zip(("WADDR", "RADDR", "DIN"), latched, strict=True):
                model = views.latch_hold_ps(spec, pin, c_key)
                assert ps <= model <= ps + 17.0, (c_key, wl, bits, pin, model)
                assert hold[pin] == round(views.MARGIN * model, 2)
            assert enable <= min(hold["WEB"], hold["REB"]), (c_key, wl, bits)
    # Past 128 words the hold grows with the control end: 1024 x 64's WADDR
    # holds twice 128 x 28's, which the old 128 x 28 anchor gave every macro.
    for c_key in ("tt", "ff", "ss"):
        assert views.latch_hold_ps(Sram1r1wSpec(256, 64), "WADDR", c_key) > 1.7 * views.latch_hold_ps(
            Sram1r1wSpec(32, 28), "WADDR", c_key
        )


def test_wordlines_and_bits_scaling_is_monotonic():
    # sram6t: wordlines scaling (64x16 < 256x16 < 512x16) and bits scaling (512x16 < 512x64).
    s6_w_lo = estimate_6t(Sram6tSpec(8, 16), "tt")
    s6_w_mid = estimate_6t(Sram6tSpec(32, 16), "tt")
    s6_w_hi = estimate_6t(Sram6tSpec(64, 16), "tt")
    s6_b_hi = estimate_6t(Sram6tSpec(64, 64), "tt")
    for lo, hi in ((s6_w_lo, s6_w_mid), (s6_w_mid, s6_w_hi), (s6_w_hi, s6_b_hi)):
        assert lo.nominal_clk_q_ps < hi.nominal_clk_q_ps
        assert lo.min_period_ps < hi.min_period_ps
        assert lo.input_caps_ff["CLK"] < hi.input_caps_ff["CLK"]
        assert lo.mode_energy_pj["read"] < hi.mode_energy_pj["read"]
        assert lo.mode_energy_pj["write"] < hi.mode_energy_pj["write"]
        assert lo.leakage_nw < hi.leakage_nw

    # sram1r1w: wordlines scaling (32x16..1024x16) and bits scaling (128x4 < 128x28, 256x32 < 256x64).
    s8_depths = [estimate_1r1w(Sram1r1wSpec(wl, 16), "tt") for wl in (8, 16, 32, 64, 128, 256)]
    s8_w_lo = estimate_1r1w(Sram1r1wSpec(16, 4), "tt")
    s8_w_hi = estimate_1r1w(Sram1r1wSpec(32, 4), "tt")
    s8_b_hi = estimate_1r1w(Sram1r1wSpec(32, 28), "tt")
    s8_w64_lo = estimate_1r1w(Sram1r1wSpec(64, 32), "tt")
    s8_w64_hi = estimate_1r1w(Sram1r1wSpec(64, 64), "tt")
    for lo, hi in (*pairwise(s8_depths), (s8_w_lo, s8_w_hi), (s8_w_hi, s8_b_hi), (s8_w64_lo, s8_w64_hi)):
        assert lo.nominal_clk_q_ps < hi.nominal_clk_q_ps
        assert lo.min_period_ps < hi.min_period_ps
        assert lo.input_caps_ff["CLK"] < hi.input_caps_ff["CLK"]
        assert lo.mode_energy_pj["read"] < hi.mode_energy_pj["read"]
        assert lo.mode_energy_pj["rw"] < hi.mode_energy_pj["rw"]
        assert lo.leakage_nw < hi.leakage_nw


# ── Liberty syntax & structure ───────────────────────────────────────────────


def test_rendered_liberty_header_templates_and_pin_counts():
    spec6 = Sram6tSpec(64, 64)
    lib6 = liberty_6t(spec6, "tt", 1621.0)
    assert lib6.count("{") == lib6.count("}")
    for token in (
        "library(sram6t_512x64_tt_0p70v_25c)",
        'time_unit : "1ps";',
        'voltage_unit : "1V";',
        'current_unit : "1mA";',
        'pulling_resistance_unit : "1kohm";',
        'leakage_power_unit : "1nW";',
        "capacitive_load_unit (1, ff);",
        "operating_conditions (PVT_tt)",
        "default_operating_conditions : PVT_tt;",
        "lu_table_template (sram_delay_3x4)",
        "power_lut_template (sram_clk_power_1x3)",
        "power_lut_template (sram_dout_power_1x4)",
        "cell_leakage_power :",
        'when : "CEB";',
        'when : "!CEB & WEB";',
        'when : "!CEB & !WEB";',
        "min_pulse_width_high :",
        "min_pulse_width_low :",
        "max_capacitance :",
        "max_transition :",
    ):
        assert token in lib6, token
    assert lib6.count("timing_type : rising_edge;") == spec6.bits
    assert lib6.count("timing_type : setup_rising;") == 2 + spec6.address_bits + spec6.bits
    assert lib6.count("timing_type : hold_rising;") == 2 + spec6.address_bits + spec6.bits

    spec8 = Sram1r1wSpec(32, 28)
    lib8 = liberty_1r1w(spec8, "ss", 950.0)
    assert lib8.count("{") == lib8.count("}")
    for token in (
        "library(sram1r1w_128x28_ss_0p63v_125c)",
        "operating_conditions (PVT_ss)",
        "default_operating_conditions : PVT_ss;",
        'when : "REB & WEB";',
        'when : "!REB & WEB";',
        'when : "REB & !WEB";',
        'when : "!REB & !WEB";',
    ):
        assert token in lib8, token
    assert lib8.count("timing_type : rising_edge;") == spec8.bits
    assert lib8.count("timing_type : setup_rising;") == 2 + 2 * spec8.address_bits + spec8.bits
    assert lib8.count("timing_type : hold_rising;") == 2 + 2 * spec8.address_bits + spec8.bits


# ── Real OpenSTA validation: timing + mode-conditional power + leakage ───────


@pytest.mark.parametrize("wl,bits", [(8, 8), (32, 64), (64, 64)])
@pytest.mark.parametrize("corner", ["tt", "ff", "ss"])
def test_opensta_sram6t_timing_and_mode_power(
    wl: int, bits: int, corner: str, tmp_path: Path, external_tool
):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    spec = Sram6tSpec(wl, bits)
    timing = estimate_6t(spec, corner)
    lib_path = tmp_path / f"{spec.name}_{corner}.lib"
    lib_path.write_text(liberty_6t(spec, corner, 500.0, timing=timing))

    ab = spec.address_bits
    top_v = tmp_path / "top.v"
    top_v.write_text(
        f"module top(input clk, input ceb, input web, input [{ab - 1}:0] addr, "
        f"input [{bits - 1}:0] din, output [{bits - 1}:0] dout);\n"
        f"  {spec.name} u (.CLK(clk), .CEB(ceb), .WEB(web), .ADDR(addr), .DIN(din), .DOUT(dout));\n"
        "endmodule\n"
    )

    period_ps = 2000.0  # 500 MHz (comfortably above SS min_period)
    freq_hz = 1e12 / period_ps

    # 1. Full timing + MPW + min_period + max_cap/max_tran check.
    timing_tcl = tmp_path / "timing.tcl"
    timing_tcl.write_text(
        f"read_liberty {lib_path}\n"
        f"read_verilog {top_v}\n"
        "link_design top\n"
        f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
        "set_clock_transition 25.0 [get_clocks c]\n"
        "set_input_delay 100 -clock c [get_ports {ceb web addr* din*}]\n"
        "set_output_delay 100 -clock c [get_ports dout*]\n"
        "set_load 2.0 [get_ports dout*]\n"
        "report_checks -path_delay max -to [get_ports dout[0]] -format short\n"
        "report_checks -path_delay max -from [get_ports addr[0]] -format short\n"
        "report_checks -path_delay min -from [get_ports addr[0]] -format short\n"
        "report_check_types -min_pulse_width -min_period -max_capacitance -max_slew -verbose\n"
    )
    out = _run_sta(sta, timing_tcl)
    assert "Endpoint: dout[0]" in out
    assert "Startpoint: addr[0]" in out
    assert "required pulse width" in out
    assert "min period" in out
    assert "slack (MET)" in out

    # 2. Quantitative mode-conditional power + leakage check (idle below read and write).
    mode_power: dict[str, float] = {}
    for mode, ceb_duty, web_duty in (("idle", 1.0, 1.0), ("read", 0.0, 1.0), ("write", 0.0, 0.0)):
        pwr_tcl = tmp_path / f"pwr_{mode}.tcl"
        pwr_tcl.write_text(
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
        p_out = _run_sta(sta, pwr_tcl)
        internal_w, _switching_w, leakage_w, _total_w = _parse_macro_power(p_out)
        expected_leak_w = timing.leakage_nw * 1e-9
        expected_int_w = timing.mode_energy_pj[mode] * 1e-12 * freq_hz
        assert leakage_w == pytest.approx(expected_leak_w, rel=0.01)
        assert internal_w == pytest.approx(expected_int_w, rel=0.01)
        mode_power[mode] = internal_w

    assert 0 < mode_power["idle"] < min(mode_power["read"], mode_power["write"])

    # 3. Verify DOUT toggle internal power & external switching power with global activity.
    # Note: `-global` sets duty=0.5 on every signal (including CEB/WEB), giving
    # P(CEB)=0.5 (idle), P(!CEB & WEB)=0.25 (read), P(!CEB & !WEB)=0.25 (write),
    # plus 0.5 transitions/cycle on every DOUT[i].
    tog_tcl = tmp_path / "pwr_tog.tcl"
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
    tog_out = _run_sta(sta, tog_tcl)
    int_tog_w, sw_tog_w, _, _ = _parse_macro_power(tog_out)
    vdd = SRAM_CORNERS[corner].voltage
    expected_sw_w = bits * 0.5 * (load_ff * 1e-15) * (vdd ** 2) * 0.5 * freq_hz
    expected_clk_mix_w = (
        0.5 * mode_power["idle"]
        + 0.25 * mode_power["read"]
        + 0.25 * mode_power["write"]
    )
    expected_dout_int_w = bits * 0.5 * (timing.dout_toggle_fj * 1e-15) * freq_hz
    assert sw_tog_w == pytest.approx(expected_sw_w, rel=0.01)
    assert int_tog_w == pytest.approx(expected_clk_mix_w + expected_dout_int_w, rel=0.01)


@pytest.mark.parametrize("wl,bits", [(16, 4), (32, 28)])
@pytest.mark.parametrize("corner", ["tt", "ff", "ss"])
def test_opensta_sram1r1w_timing_and_4mode_power(
    wl: int, bits: int, corner: str, tmp_path: Path, external_tool
):
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")

    spec = Sram1r1wSpec(wl, bits)
    timing = estimate_1r1w(spec, corner)
    lib_path = tmp_path / f"{spec.name}_{corner}.lib"
    lib_path.write_text(liberty_1r1w(spec, corner, 400.0, timing=timing))

    ab = spec.address_bits
    top_v = tmp_path / "top.v"
    top_v.write_text(
        f"module top(input clk, input web, input reb, input [{ab - 1}:0] waddr, "
        f"input [{ab - 1}:0] raddr, input [{bits - 1}:0] din, output [{bits - 1}:0] dout);\n"
        f"  {spec.name} u (.CLK(clk), .WEB(web), .WADDR(waddr), .DIN(din), "
        ".REB(reb), .RADDR(raddr), .DOUT(dout));\n"
        "endmodule\n"
    )

    period_ps = 2000.0
    freq_hz = 1e12 / period_ps

    timing_tcl = tmp_path / "timing.tcl"
    timing_tcl.write_text(
        f"read_liberty {lib_path}\n"
        f"read_verilog {top_v}\n"
        "link_design top\n"
        f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
        "set_clock_transition 25.0 [get_clocks c]\n"
        "set_input_delay 100 -clock c [get_ports {web reb waddr* raddr* din*}]\n"
        "set_output_delay 100 -clock c [get_ports dout*]\n"
        "set_load 2.0 [get_ports dout*]\n"
        "report_checks -path_delay max -to [get_ports dout[0]] -format short\n"
        "report_checks -path_delay max -from [get_ports raddr[0]] -format short\n"
        "report_checks -path_delay min -from [get_ports waddr[0]] -format short\n"
        "report_check_types -min_pulse_width -min_period -max_capacitance -max_slew -verbose\n"
    )
    out = _run_sta(sta, timing_tcl)
    assert "Endpoint: dout[0]" in out
    assert "Startpoint: raddr[0]" in out
    assert "Startpoint: waddr[0]" in out
    assert "required pulse width" in out
    assert "min period" in out
    assert "slack (MET)" in out

    # 4-mode quantitative power check: reads and writes each fall between idle and concurrent access.
    mode_power: dict[str, float] = {}
    for mode, reb_duty, web_duty in (
        ("idle", 1.0, 1.0),
        ("read", 0.0, 1.0),
        ("write", 1.0, 0.0),
        ("rw", 0.0, 0.0),
    ):
        pwr_tcl = tmp_path / f"pwr_{mode}.tcl"
        pwr_tcl.write_text(
            f"read_liberty {lib_path}\n"
            f"read_verilog {top_v}\n"
            "link_design top\n"
            f"create_clock -name c -period {period_ps:g} [get_ports clk]\n"
            "set_clock_transition 25.0 [get_clocks c]\n"
            "set_load 2.0 [get_ports dout*]\n"
            f"set_power_activity -input_ports {{reb}} -activity 0.0 -duty {reb_duty}\n"
            f"set_power_activity -input_ports {{web}} -activity 0.0 -duty {web_duty}\n"
            "report_power -digits 6\n"
        )
        p_out = _run_sta(sta, pwr_tcl)
        internal_w, _switching_w, leakage_w, _total_w = _parse_macro_power(p_out)
        assert leakage_w == pytest.approx(timing.leakage_nw * 1e-9, rel=0.01)
        assert internal_w == pytest.approx(timing.mode_energy_pj[mode] * 1e-12 * freq_hz, rel=0.01)
        mode_power[mode] = internal_w

    assert 0 < mode_power["idle"] < mode_power["write"] < mode_power["read"] < mode_power["rw"]


# ── Timing report JSON round-trip & manifest validation ──────────────────────


def test_timing_report_roundtrip_injection_and_manifest(tmp_path: Path, external_tool):
    spec = Sram6tSpec(64, 64)
    spice_corners: dict[str, SramCornerTiming] = {}
    for c in ("tt", "ff", "ss"):
        base = estimate_6t(spec, c)
        spice_corners[c] = replace(
            base,
            source="spice",
            leakage_nw=round(base.leakage_nw * 1.15, 3),
            mode_energy_pj={k: round(v * 1.1, 6) for k, v in base.mode_energy_pj.items()},
            provenance={"simulator": "ngspice-bsimcmg107", "reduced": True},
        )

    report_path = save_sram_timing_report(
        tmp_path / "timing.json",
        cell_name=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        corners=spice_corners,
        provenance={"git_sha": "deadbeef"},
    )
    raw = json.loads(report_path.read_text())
    assert raw["schema"] == TIMING_REPORT_SCHEMA
    assert set(raw["corners"]) == {"tt", "ff", "ss"}

    loaded = load_sram_timing_report(report_path, expected_cell=spec.name)
    assert set(loaded) == {"tt", "ff", "ss"}
    for c in ("tt", "ff", "ss"):
        assert loaded[c].source == "spice"
        assert loaded[c].clk_q_rise == spice_corners[c].clk_q_rise
        assert loaded[c].leakage_nw == pytest.approx(spice_corners[c].leakage_nw)
        assert loaded[c].mode_energy_pj == spice_corners[c].mode_energy_pj
        assert loaded[c].provenance["git_sha"] == "deadbeef"
        assert loaded[c].provenance["report_sha256"]

    # Reject mismatched cell or bad schema.
    with pytest.raises(ValueError, match="cell mismatch"):
        load_sram_timing_report(report_path, expected_cell="sram6t_64x8")
    bad_schema = tmp_path / "bad.json"
    bad_schema.write_text(json.dumps({**raw, "schema": "wrong.v0"}))
    with pytest.raises(ValueError, match="schema"):
        load_sram_timing_report(bad_schema)

    # Render Liberty from injected SPICE timing + build & write manifest.json.
    lib_text = liberty_6t(spec, "tt", 1621.0, timing=loaded["tt"])
    assert "SIMULATED (BSIM-CMG 107 SPICE)" in lib_text
    assert f"cell_leakage_power : {loaded['tt'].leakage_nw:.3f};" in lib_text

    manifest = build_sram_manifest(
        top_cell=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        address_bits=spec.address_bits,
        wordlines=spec.wordlines,
        width_um=17.658,
        height_um=91.800,
        area_um2=1621.0044,
        timings=loaded,
        artifacts={
            "gds": f"{spec.name}.gds",
            "cdl": f"{spec.name}.cdl",
            "lef": f"{spec.name}.lef",
            "verilog": f"{spec.name}.v",
            "liberty": {c: f"{spec.name}_{c}.lib" for c in ("tt", "ff", "ss")},
        },
        timing_qualified=False,
    )
    m_path = write_sram_manifest(tmp_path / "manifest.json", manifest)
    parsed = json.loads(m_path.read_text())
    assert parsed["schema"] == MANIFEST_SCHEMA
    assert parsed["top_cell"] == spec.name
    assert parsed["family"] == "sram6t"
    assert parsed["timing_qualified"] is False
    assert parsed["timing"]["source"] == "spice"
    assert parsed["power"]["source"] == "spice"
    assert parsed["timing"]["report_sha256"] is not None
    assert set(parsed["timing"]["corners"]) == {"tt", "ff", "ss"}
    assert parsed["timing"]["corners"]["ff"]["min_period_ps"] < parsed["timing"]["corners"]["tt"]["min_period_ps"]
    assert parsed["timing"]["corners"]["tt"]["min_period_ps"] < parsed["timing"]["corners"]["ss"]["min_period_ps"]

    # Confirm OpenSTA loads the SPICE-injected Liberty cleanly with matching leakage.
    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")
    lib_path = tmp_path / f"{spec.name}_tt.lib"
    lib_path.write_text(lib_text)
    top_v = tmp_path / "top.v"
    top_v.write_text(
        "module top(input clk, input ceb, input web, input [8:0] addr, "
        "input [63:0] din, output [63:0] dout);\n"
        f"  {spec.name} u (.CLK(clk), .CEB(ceb), .WEB(web), .ADDR(addr), .DIN(din), .DOUT(dout));\n"
        "endmodule\n"
    )
    tcl = tmp_path / "check_spice.tcl"
    tcl.write_text(
        f"read_liberty {lib_path}\n"
        f"read_verilog {top_v}\n"
        "link_design top\n"
        "create_clock -name c -period 2000 [get_ports clk]\n"
        "set_power_activity -input_ports {ceb} -activity 0.0 -duty 0.0\n"
        "set_power_activity -input_ports {web} -activity 0.0 -duty 1.0\n"
        "report_power -digits 6\n"
    )
    out = _run_sta(sta, tcl)
    int_w, _, leak_w, _ = _parse_macro_power(out)
    assert leak_w == pytest.approx(loaded["tt"].leakage_nw * 1e-9, rel=0.01)
    assert int_w == pytest.approx(loaded["tt"].mode_energy_pj["read"] * 1e-12 * 5e8, rel=0.01)


# ── Full gdstk write_views + OpenROAD read_lef + OpenSTA end-to-end ──────────


def _verify_openroad_lef(lef_path: Path, expected_pins: int, tmp_path: Path, external_tool) -> None:
    openroad = _find_openroad()
    tech_lef = _find_tech_lef()
    external_tool(openroad is not None, "openroad is not installed")
    external_tool(tech_lef.exists(), f"no ASAP7 tech LEF at {tech_lef}")
    script = tmp_path / f"read_{lef_path.stem}.tcl"
    script.write_text(
        f"read_lef {tech_lef}\n"
        f"read_lef {lef_path}\n"
        "foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] {\n"
        '  puts "MASTER [$m getName] [$m getType] [llength [$m getMTerms]]" } }\n'
        "exit\n"
    )
    res = subprocess.run(
        [str(openroad), "-no_init", "-no_splash", "-exit", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out
    assert "ERROR" not in out, out
    assert f"BLOCK {expected_pins}" in out, out


def test_sram6t_write_views_manifest_openroad_and_spice_injection(tmp_path: Path, external_tool):
    pytest.importorskip("gdstk")
    from chipforge_asap7.sram6t.cells import default_source
    from chipforge_asap7.sram6t.periphery import macro_pins
    from chipforge_asap7.sram6t.views import write_views

    if not default_source().is_file():
        pytest.skip("OpenFinRAM released 6T bank is missing")

    spec = Sram6tSpec(8, 8)
    spice_corners = {
        c: replace(estimate_6t(spec, c), source="spice") for c in ("tt", "ff", "ss")
    }
    report_path = save_sram_timing_report(
        tmp_path / "sram6t_timing.json",
        cell_name=spec.name,
        family="sram6t",
        words=spec.words,
        bits=spec.bits,
        corners=spice_corners,
    )
    paths = write_views(spec, tmp_path / "views", timing_report=report_path)
    for key in ("gds", "cdl", "lef", "v", "tt", "ff", "ss", "manifest"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["top_cell"] == spec.name
    assert manifest["timing"]["source"] == "spice"
    assert manifest["power"]["source"] == "spice"
    assert manifest["timing_qualified"] is False
    assert set(manifest["artifacts"]["liberty"]) == {"tt", "ff", "ss"}

    _verify_openroad_lef(paths["lef"], len(macro_pins(spec)), tmp_path, external_tool)

    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")
    for c in ("tt", "ff", "ss"):
        tcl = tmp_path / f"sta_{c}.tcl"
        tcl.write_text(f"read_liberty {paths[c]}\nputs OK_{c}\n")
        assert f"OK_{c}" in _run_sta(sta, tcl)


def test_sram1r1w_write_views_manifest_openroad_and_spice_injection(tmp_path: Path, external_tool):
    pytest.importorskip("gdstk")
    from chipforge_asap7.sram1r1w.cells import LIBRARIES, default_gds_dir
    from chipforge_asap7.sram1r1w.periphery import macro_pins
    from chipforge_asap7.sram1r1w.views import write_views

    if not all((default_gds_dir() / f"{name}.gds").is_file() for name in LIBRARIES):
        pytest.skip("OpenFinRAM 8T cell libraries are missing")

    spec = Sram1r1wSpec(16, 4)
    spice_corners = {
        c: replace(estimate_1r1w(spec, c), source="spice") for c in ("tt", "ff", "ss")
    }
    report_path = save_sram_timing_report(
        tmp_path / "sram1r1w_timing.json",
        cell_name=spec.name,
        family="sram1r1w",
        words=spec.words,
        bits=spec.bits,
        corners=spice_corners,
    )
    paths = write_views(spec, tmp_path / "views", timing_report=report_path)
    for key in ("gds", "cdl", "lef", "v", "tt", "ff", "ss", "manifest"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["top_cell"] == spec.name
    assert manifest["family"] == "sram1r1w"
    assert manifest["timing"]["source"] == "spice"
    assert manifest["power"]["source"] == "spice"
    assert manifest["timing_qualified"] is False
    assert set(manifest["artifacts"]["liberty"]) == {"tt", "ff", "ss"}

    _verify_openroad_lef(paths["lef"], len(macro_pins(spec)), tmp_path, external_tool)

    sta = _find_sta()
    external_tool(sta is not None, "OpenSTA (sta) is not installed")
    for c in ("tt", "ff", "ss"):
        tcl = tmp_path / f"sta_1r1w_{c}.tcl"
        tcl.write_text(f"read_liberty {paths[c]}\nputs OK_{c}\n")
        assert f"OK_{c}" in _run_sta(sta, tcl)


def test_cli_sram_registers_6t_and_6t_bench(capsys):
    from chipforge_asap7 import cli

    sram_table = cli.GROUPS["sram"][1]
    assert isinstance(sram_table, dict)
    assert sram_table["6t"][0] == "chipforge_asap7.sram6t.views"
    assert sram_table["6t-bench"][0] == "chipforge_asap7.sram6t.macro_bench"
    assert cli.main(["sram"]) == 2
    out = capsys.readouterr().out
    assert re.search(r"usage: asap7 sram \{.*6t.*6t-bench.*1r1w.*\}", out)
