"""Verification suite for the compacted 6T 1:1:1 HD SRAM centre band:

- `src/chipforge_asap7/sram6t_hd/control_end.py` (subsystem packing, flanking
  corridors, `b_riser_nm`, `extract_wing_boxes`, `wing_decap_counts`,
  `wing_decap_cdl`)
- `src/chipforge_asap7/sram6t_hd/band_wires.py` (layout-free wire model parity
  against drawn `CentreBand`, including `DLCK`/`DLCKB`)
- `src/chipforge_asap7/sram6t_hd/centre.py` (compacted 15.768 um 64 KiB centre
  band, flanking inner M3+M5 supply straps stopping M3 at `block_top`, wing
  MOSCAP decap integration, hierarchical CDL/LVS parity)
- `gdscheck` ASAP7 main-suite DRC (0 violations across `32x2 .. 4096x128`, both
  `decap=True` and `decap=False`)
- Native `gdsbend` LVS (`tie_bodies=False`, `CHIPFORGE_LVS_FALLBACK=fail`)
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import gdstk
import pytest

from chipforge_asap7.layout.grid import FIN_PITCH, GATE_PITCH
from chipforge_asap7.layout.layers import LAYERS
from chipforge_asap7.sram6t.centre import THROUGH_NETS
from chipforge_asap7.sram6t_hd.band_wires import (
    _driver_xs,
    b_wires,
    band_height_um,
    replica_trunk_um,
    sae_link_um,
    spine_wires,
)
from chipforge_asap7.sram6t_hd.cells import build_cell_library
from chipforge_asap7.sram6t_hd.centre import build_centre_band, centre_targets
from chipforge_asap7.sram6t_hd.control_end import (
    b_riser_nm,
    wing_decap_cdl,
    wing_decap_counts,
)
from chipforge_asap7.sram6t_hd.pdn import solve_band_pdn
from chipforge_asap7.sram6t_hd.periphery import MacroSpec, macro_cdl
from chipforge_asap7.sram6t_hd.supply import draw_straps
from chipforge_asap7.verification.drc import find_gdscheck, run_drc
from chipforge_asap7.verification.lvs import run_lvs
from chipforge_asap7.verification.lvs_engine import gdsbend_root

FIN_LAYER = LAYERS["FIN"]["layer"]
M3_LAYER = LAYERS["M3"]["layer"]
M4_LAYER = LAYERS["M4"]["layer"]
M5_LAYER = LAYERS["M5"]["layer"]


@pytest.fixture
def require_gdscheck(external_tool):
    try:
        return find_gdscheck()
    except FileNotFoundError:
        external_tool(False, "gdscheck is not installed")


@pytest.fixture
def require_gdsbend(external_tool):
    root = gdsbend_root()
    external_tool(root is not None, "gdsbend checkout is missing")
    return root


def _wrap_centre_band_with_straps(cells, band, suffix: str = "lvs"):
    """Wrap `band.cell` with the macro's 4 outer M5 straps (matching `macro.py`)
    and matching top-level labels + CDL for standalone centre-band DRC/LVS."""
    top = cells.library.new_cell(f"{band.cell.name}_{suffix}")
    top.add(gdstk.Reference(band.cell))
    for lb in band.cell.labels:
        top.add(
            gdstk.Label(
                lb.text,
                tuple(lb.origin),
                layer=lb.layer,
                texttype=lb.texttype,
            )
        )
    draw_straps(top, band.straps, band.bottom, band.top)
    cdl = band.netlist.replace(
        f".SUBCKT {band.cell.name} ", f".SUBCKT {top.name} "
    ).replace(
        f".ENDS {band.cell.name}\n", f".ENDS {top.name}\n"
    )
    return top, cdl


# ── Compaction, Pinning & Target Contracts ────────────────────────────────────
@pytest.mark.parametrize(
    ("wordlines", "bits", "max_height_um"),
    [
        (4, 2, 10.0),
        (8, 8, 10.0),
        (32, 16, 11.0),
        (64, 32, 11.5),
        (128, 64, 14.5),
        (256, 64, 15.0),
        (256, 128, 16.5),
        (512, 2, 11.5),
        (512, 64, 15.5),
        (512, 128, 16.0),  # 64 KiB compacted from 30.024 um -> 15.768 um (-47.5%)
    ],
)
def test_hd_centre_band_compaction_height_and_spine_pins(
    wordlines: int, bits: int, max_height_um: float
):
    """Compacted HD centre band meets height targets and routes DLCK/DLCKB without DIN/DL."""
    cells = build_cell_library()
    spec = MacroSpec(wordlines, bits)
    band = build_centre_band(spec, cells)
    height = band.top - band.bottom
    assert height <= max_height_um, (
        f"{spec.name}: centre band {height:.3f} um > {max_height_um:.3f} um"
    )

    # DIN latches moved to the column spine: zero DIN<*> M4 pins and zero DL<*> M5 risers.
    assert not any(p.startswith(("DIN<", "DL<")) for p in band.pins)
    assert "DLCK" in band.pins and "DLCKB" in band.pins

    by_net: dict[str, list[tuple[int, float, float]]] = {}
    for lb in band.cell.labels:
        by_net.setdefault(lb.text, []).append((lb.layer, float(lb.origin[0]), float(lb.origin[1])))

    assert not any(k.startswith(("DIN<", "DL<")) for k in by_net)
    for net in ("SAE", "wrena", "wrenan", "DLCK", "DLCKB"):
        ys = sorted(y for lay, _, y in by_net[net] if lay == M5_LAYER)
        assert ys[0] < band.bottom + 0.01 and ys[-1] > band.top - 0.01, (spec.name, net, ys)
    for net in THROUGH_NETS:
        ys = sorted(y for lay, _, y in by_net[net] if lay == M3_LAYER)
        assert ys[0] < band.bottom + 0.01 and ys[-1] > band.top - 0.01, (spec.name, net, ys)

    # Guardrail #3: centre_targets uses nudged control_end.b_riser_nm on b_split macros.
    if spec.b_split:
        _, _, width, _ = band.column.bounding_box()[0][0], 0.0, band.column.bounding_box()[1][0], 0.0
        targets = centre_targets(spec, cells, band.strips, band.rows, width)
        b0_targets = sorted(round(t.x * 1000) for t in targets if t.net == "B[0]")
        expected_b0 = sorted(b_riser_nm(spec)[0])
        assert b0_targets == expected_b0

    if (wordlines, bits) == (512, 128):
        assert height == pytest.approx(15.768, abs=1e-3)
        assert band.control.rows == 6
        assert band.decap_tiles >= 400
        assert band.decap_cap_fF >= 5500.0


@pytest.mark.parametrize(
    ("wordlines", "bits"),
    [(4, 7), (4, 100), (8, 120), (8, 126), (64, 112), (256, 96), (512, 96), (512, 112)],
)
def test_non_power_of_two_and_facing_cycle_widths_build_and_match_cdl(wordlines: int, bits: int):
    """M1/H3 regression: odd & non-power-of-two widths build cleanly with exact wing-CDL parity."""
    spec = MacroSpec(wordlines, bits, decap=True)
    band = build_centre_band(spec, build_cell_library())
    assert tuple((wb.name, wb.cols, wb.rows) for wb in band.wing_boxes) == wing_decap_counts(spec)
    assert f".SUBCKT {spec.name} " in macro_cdl(spec)


@pytest.mark.parametrize(
    ("wordlines", "bits", "decap", "max_loop_ohm", "max_wing_rc_ps"),
    [
        (256, 64, True, 45.0, 35.0),
        (512, 64, True, 65.0, 70.0),
        (512, 128, True, 60.0, 50.0),
        (512, 128, False, 70.0, 0.0),
    ],
)
def test_hd_centre_band_pdn_resistance_and_wing_decap_rc(
    wordlines: int,
    bits: int,
    decap: bool,
    max_loop_ohm: float,
    max_wing_rc_ps: float,
):
    """H1/H2 regression: extracted physical PDN keeps inner-strap loop R low and wing decap
    effective (>90% at 1 GHz, RC <= budget) on typical wires with 17 Ohm vias."""
    spec = MacroSpec(wordlines, bits, decap=decap)
    band = build_centre_band(spec, build_cell_library())
    rep = solve_band_pdn(band, wire_corner="typical", via_ohm=17.0)
    assert rep.central_loop_ohm < max_loop_ohm, (
        f"{spec.name}: central_loop_ohm={rep.central_loop_ohm:.1f} >= {max_loop_ohm} "
        f"(inner={rep.inner_strap_ohm})"
    )
    assert all(v < 90.0 for v in rep.inner_strap_ohm.values()), (
        f"{spec.name}: high inner strap R {rep.inner_strap_ohm}"
    )
    if decap:
        assert rep.total_decap_pf > 3.5
        assert rep.effective_decap_1ghz_pf / rep.total_decap_pf > 0.90
        for w in rep.wings:
            assert w.rc_ps < max_wing_rc_ps, f"{spec.name} {w.name}: RC={w.rc_ps:.1f} ps"
            assert w.usable_1ghz > 0.85, f"{spec.name} {w.name}: 1GHz={w.usable_1ghz:.3f}"


# ── Wing Boxes, Fin Grid, Inner Straps & CDL/LVS Parity ──────────────────────
@pytest.mark.parametrize(
    ("wordlines", "bits"),
    [(4, 2), (64, 64), (128, 64), (256, 64), (256, 128), (512, 2), (512, 64), (512, 128)],
)
def test_wing_boxes_invariants_and_cdl_parity(wordlines: int, bits: int):
    """Wing decap boxes respect grid/WELL.S.1/decap=False and match pure-Python CDL counts."""
    spec_on = MacroSpec(wordlines, bits, decap=True)
    band_on = build_centre_band(spec_on, build_cell_library())
    drawn_counts = tuple((wb.name, wb.cols, wb.rows) for wb in band_on.wing_boxes)
    assert drawn_counts == wing_decap_counts(spec_on)

    # Grid alignment + pairwise >= 108 nm clearance (WELL.S.1).
    for i, wb in enumerate(band_on.wing_boxes):
        assert wb.x0 % GATE_PITCH == 0 and wb.x1 % GATE_PITCH == 0
        assert wb.y0 % FIN_PITCH == 0 and wb.y1 % FIN_PITCH == 0
        assert wb.width_nm == wb.cols * 1080
        assert wb.height_nm == wb.rows * 486
        for other in band_on.wing_boxes[i + 1 :]:
            dx = max(other.x0 - wb.x1, wb.x0 - other.x1)
            dy = max(other.y0 - wb.y1, wb.y0 - other.y1)
            assert max(dx, dy) >= 108, f"wing overlap/WELL.S.1 between {wb} and {other}"

    # Pure-Python wing_decap_cdl and flat macro_cdl match drawn CentreBand tile count.
    sub_cdl, insts = wing_decap_cdl(spec_on)
    assert len(insts) == len(band_on.wing_boxes)
    if band_on.decap_tiles > 0:
        assert ".SUBCKT sram6t_hd_decap_cell VDD VSS" in sub_cdl
        assert ".SUBCKT sram6t_hd_decap_cell VDD VSS" in band_on.netlist
        flat_cdl = macro_cdl(spec_on)
        assert ".SUBCKT sram6t_hd_decap_cell VDD VSS" in flat_cdl
        for line in insts:
            assert line in flat_cdl
            assert line in band_on.netlist

    # decap=False omits all wing decap cells and CDL subckts.
    spec_off = MacroSpec(wordlines, bits, decap=False)
    assert wing_decap_counts(spec_off) == ()
    assert wing_decap_cdl(spec_off) == ("", [])
    band_off = build_centre_band(spec_off, build_cell_library())
    assert band_off.wing_boxes == ()
    assert band_off.decap_tiles == 0
    assert band_off.decap_cap_fF == 0.0
    assert "sram6t_hd_decap_cell" not in band_off.netlist
    assert "sram6t_hd_decap_cell" not in macro_cdl(spec_off)


@pytest.mark.parametrize(("wordlines", "bits"), [(256, 64), (512, 64), (512, 128)])
def test_inner_straps_guardrails_and_wing_fin_grid(wordlines: int, bits: int):
    """Guardrail #1/#2: inner M3 stops strictly below replica; inner M5 pairs align flush;
    wing decap cells stay on the canonical 13.5 + 27*k nm FIN grid."""
    spec = MacroSpec(wordlines, bits, decap=True)
    band = build_centre_band(spec, build_cell_library())
    assert band.inner_straps, f"{spec.name} should have flanking inner supply corridors"
    rep_y0_nm = round(band.replica[0] * 1000)

    # Check inner M3 stops strictly below replica (never enters rep_y0..rep_y1),
    # and inner M5 pairs share identical (y0, y1) endpoints (M5.S.4).
    m3_polys = []
    m5_polys = []
    for p in band.cell.polygons:
        if p.datatype != 0:
            continue
        (x0, y0), (x1, y1) = p.bounding_box()
        box = (round(x0 * 1000), round(y0 * 1000), round(x1 * 1000), round(y1 * 1000))
        if p.layer == M3_LAYER:
            m3_polys.append(box)
        elif p.layer == M5_LAYER:
            m5_polys.append(box)

    for side in ("left", "right"):
        pair_m5_ys = set()
        for net in ("VSS", "VDD"):
            x = band.inner_straps[side][net]
            m3_here = [b for b in m3_polys if b[0] == x - 9 and b[2] == x + 9]
            assert len(m3_here) == 1, f"{spec.name} {side} {net}: expected 1 inner M3 bar"
            assert m3_here[0][3] < rep_y0_nm, (
                f"{spec.name} {side} {net}: inner M3 top {m3_here[0][3]} nm reached replica {rep_y0_nm} nm!"
            )
            m5_here = [b for b in m5_polys if b[0] == x - 12 and b[2] == x + 12]
            assert len(m5_here) == 1, f"{spec.name} {side} {net}: expected 1 inner M5 bar"
            assert m5_here[0][3] > rep_y0_nm, (
                f"{spec.name} {side} {net}: inner M5 top {m5_here[0][3]} nm did not reach replica ties"
            )
            pair_m5_ys.add((m5_here[0][1], m5_here[0][3]))
        assert len(pair_m5_ys) == 1, f"{spec.name} {side}: inner M5 pair ends misaligned: {pair_m5_ys}"

    # Verify every wing decap array's FIN stripes sit on 13.5 + 27*k nm in band frame.
    wing_refs = [r for r in band.cell.references if "_W_" in r.cell.name]
    assert len(wing_refs) == len(band.wing_boxes)
    for ref in wing_refs:
        oy_nm = round(ref.origin[1] * 1000)
        fin_phases = {
            round((oy_nm + (p.bounding_box()[0][1] + p.bounding_box()[1][1]) * 500.0) % FIN_PITCH, 2)
            for p in ref.cell.get_polygons(depth=None)
            if p.layer == FIN_LAYER
        }
        assert fin_phases == {13.5}, f"{ref.cell.name} off canonical FIN grid: {fin_phases}"


# ── Layout-Free `band_wires.py` Parity ────────────────────────────────────────
@pytest.mark.parametrize(
    ("wordlines", "bits"),
    [
        (4, 2),
        (8, 8),
        (32, 16),
        (64, 32),
        (64, 64),
        (128, 64),
        (128, 128),
        (256, 64),
        (256, 128),
        (512, 2),
        (512, 64),
        (512, 128),
    ],
)
def test_hd_band_wires_hold_to_drawn_centre_band(wordlines: int, bits: int):
    """`sram6t_hd.band_wires` matches the compacted drawn HD centre band across `32x2 .. 4096x128`."""
    spec = MacroSpec(wordlines, bits)
    band = build_centre_band(spec, build_cell_library())
    control, height = band.control, band.top - band.bottom
    assert -0.10 <= band_height_um(spec) / height - 1.0 <= 0.15

    places = {
        it.nets.get(g.out, g.out): (it.x + it.spec.out_x(g)) / 1000.0
        for it in control.items
        if not it.latch
        for g in it.spec.gates
    }
    assert _driver_xs(spec) == places

    foot = next(r.origin[1] for r in band.cell.references if r.cell is control.cell)
    strips = [r for r in band.cell.references if r.cell.name.startswith("wl6t_hd_strips")]
    rail = {lb.text: lb.origin[1] for lb in strips[0].cell.labels if lb.text.startswith("B")}
    low_strip, high_strip = (f(r.origin[1] for r in strips) for f in (min, max))
    for j in range(4):
        net, wires = f"B[{j}]", b_wires(spec, j)
        ys = [foot + y for y, _, _ in control.trunks[net]]
        up, down = high_strip + rail[net] - max(ys), min(ys) - (low_strip - rail[net])
        assert up <= wires.feeds[0] + 0.7 and down <= wires.feeds[1] + 0.7, (
            spec.name,
            net,
            up,
            down,
            wires.feeds,
        )
        left, right = sorted(control.riser_xs[net])
        if not spec.b_split:
            assert sum(wires.sides) >= right - left - 1.0
            continue
        assert wires.across == pytest.approx(right - left, abs=0.3)
        assert max(ys) - min(ys) <= wires.between + 0.5
        stage = f"{net}_T{len(spec.b_fingers) - 3}"
        trunks = sorted(control.trunks[stage])
        riser = control.riser_xs[stage][0]
        drv_x = _driver_xs(spec)[stage]
        cands = trunks[1:-1] or trunks
        driver = min(cands, key=lambda t: abs((t[1] + t[2]) / 2.0 - riser))
        assert trunks[-1][0] - driver[0] <= wires.links[0] + 0.5
        assert driver[0] - trunks[0][0] <= wires.links[1] + 0.5
        far = abs(drv_x - riser) + max(abs(x - riser) for x in trunks[0][1:])
        assert far <= wires.head + max(wires.sides) + 3.5, (spec.name, net, far, wires)

    if spec.b_split:
        assert replica_trunk_um(spec) >= 0.0
    if spec.sae_link:
        trunk, riser = sae_link_um(spec)
        tr = sorted(control.trunks[spec.sae_link])
        low, high, driver_t = tr[0], tr[-1], tr[1:-1]
        at = control.riser_xs[spec.sae_link][0]
        assert high[0] - low[0] <= 2 * riser + 0.5
        drawn = [max(abs(x - at) for x in ends) for _, *ends in (low, *driver_t)]
        assert sum(drawn) == pytest.approx(trunk, abs=1.5)

    spine_check = ("wrena", "wrenan", "DLCK", "DLCKB")
    if not spec.sae_link:
        spine_check = ("SAE", *spine_check)
    for net in spine_check:
        wires = spine_wires(spec, net)
        assert 0.0 <= wires.trunk_um < spec.control_width_nm / 1000.0
        assert wires.up_um + wires.down_um >= height


def test_hd_centre_band_is_deterministic_across_hash_seeds(tmp_path: Path):
    """Compacted HD centre band GDS + CDL are invariant to `PYTHONHASHSEED`."""
    script = tmp_path / "band_hash.py"
    script.write_text(
        "import hashlib\n"
        "from chipforge_asap7.sram6t_hd.cells import build_cell_library\n"
        "from chipforge_asap7.sram6t_hd.centre import build_centre_band\n"
        "from chipforge_asap7.sram6t_hd.periphery import MacroSpec\n"
        "band = build_centre_band(MacroSpec(8, 8), build_cell_library())\n"
        "polys = sorted((p.layer, p.datatype, tuple(round(v, 4) for pt in p.points for v in pt))\n"
        "               for p in band.cell.get_polygons(apply_repetitions=True, include_paths=True, depth=None))\n"
        "print(hashlib.sha256(repr((polys, band.netlist)).encode()).hexdigest())\n"
    )
    hashes = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(
            [sys.executable, str(script)], env=env, capture_output=True, text=True, check=True
        )
        hashes.add(out.stdout.strip())
    assert len(hashes) == 1


# ── Physical Signoff: `gdscheck` DRC & Native `gdsbend` LVS ───────────────────
@pytest.mark.parametrize(
    ("wordlines", "bits", "decap"),
    [
        (4, 2, True),
        (4, 7, True),
        (8, 8, True),
        (64, 32, True),
        (64, 112, True),
        (128, 64, True),
        (128, 112, True),
        (256, 64, True),
        (256, 112, True),
        (256, 128, True),
        (512, 64, True),
        (512, 112, True),
        (512, 128, True),
        (512, 128, False),
    ],
)
def test_hd_centre_band_is_gdscheck_drc_clean(
    tmp_path: Path, wordlines: int, bits: int, decap: bool, require_gdscheck
):
    """Compacted HD centre band (with wing MOSCAP decap & inner straps) has 0 ASAP7 DRC errors."""
    cells = build_cell_library()
    spec = MacroSpec(wordlines, bits, decap=decap)
    band = build_centre_band(spec, cells)
    top, _ = _wrap_centre_band_with_straps(cells, band, suffix="drc")
    gds = tmp_path / f"{spec.name}_{int(decap)}.gds"
    cells.library.write_gds(str(gds))
    viols = run_drc(gds, tmp_path / "drc", cell_name=top.name)
    assert not viols, (
        f"{spec.name} (decap={decap}) DRC violations: {dict(Counter(v.category for v in viols))}"
    )


@pytest.mark.parametrize(
    ("wordlines", "bits", "decap"),
    [
        (4, 2, True),
        (4, 7, True),
        (8, 8, True),
        (128, 64, True),
        (256, 2, True),
        (256, 64, True),
        (256, 96, True),
        (256, 128, True),
        (512, 2, True),
        (512, 64, True),
        (512, 96, True),
        (512, 128, True),
        (512, 128, False),
    ],
)
def test_hd_centre_band_matches_netlist_in_gdsbend_lvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wordlines: int,
    bits: int,
    decap: bool,
    require_gdsbend,
):
    """Native `gdsbend` LVS (`tie_bodies=False`, no fallback) matches drawn HD centre band
    including flanking inner supply straps and tiled MOSCAP wing decap arrays."""
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    cells = build_cell_library()
    spec = MacroSpec(wordlines, bits, decap=decap)
    band = build_centre_band(spec, cells)
    top, cdl_text = _wrap_centre_band_with_straps(cells, band, suffix="lvs")
    gds = tmp_path / f"{spec.name}_{int(decap)}.gds"
    cdl = tmp_path / f"{spec.name}_{int(decap)}.cdl"
    cells.library.write_gds(str(gds))
    cdl.write_text(cdl_text)
    out_dir = tmp_path / "lvs"
    res = run_lvs(
        gds,
        cdl,
        out_dir,
        cell_name=top.name,
        tie_bodies=False,
        merge_fin_diffusion=True,
        engine="gdsbend",
    )
    assert (out_dir / "layout.gdsbend.json").is_file()
    assert res.matched, f"{spec.name} (decap={decap}) gdsbend LVS mismatch: {res.summary}"
