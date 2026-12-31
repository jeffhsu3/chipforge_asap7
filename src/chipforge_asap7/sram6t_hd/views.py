"""Flow collateral for the 6T 1:1:1 HD 1RW SRAM macro: GDS, CDL, LEF 5.8,
Verilog, OpenSTA-clean 2D NLDM + power Liberty (``tt``/``ff``/``ss``), and
``manifest.json``.

Mirrors :mod:`chipforge_asap7.sram6t.views` for ``sram6t_hd_<words>x<bits>``:

* **GDS:** preserves the exact 0.25 nm database precision (``2.5e-10``) required
  for ASAP7 half-nm 1:1:1 fin/active coordinates (0 ``gdscheck`` DRC violations).
* **LEF 5.8:** reuses :func:`chipforge_asap7.sram6t.views.macro_lef` directly —
  right-edge M4 inputs, far-edge M5 ``DOUT[i]``, four full-height M5 abutment
  supply straps, M1-M4 blockages, and exact non-pin M5 OBS.
* **Liberty (``gdstk``-free):** OpenSTA-clean 2D NLDM delay/slew + mode-conditional
  read/write/idle energy + static leakage anchored to BSIM-CMG 107 clocked
  ``sram6t_hd`` SPICE runs (full-macro ``64x2`` TT/FF/SS, ``256x2`` TT/FF/SS,
  ``64x8`` TT, plus distributed-RC reduced ``2048x2`` TT, ``2048x128`` TT/FF/SS,
  ``4096x2`` TT, and ``4096x128`` TT/FF/SS typical and FF/SS maximum wires),
  reflecting the 1-fin replica bitline discharge at deep arrays, 6-fin 1:1:1
  bitcell (-40% array leakage), 242-fin 216 nm spine (-14.8% spine leakage),
  2-fin mux/precharge switching savings, and 0.864 um (-20%) stack riser height.

Usage::

    python -m chipforge_asap7.sram6t_hd.views --wordlines 32 --bits 64 --output-dir build/sram6t_hd_256x64
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..devices.rom_wire import FITTED_OHM_PER_UM
from ..sram6t.periphery import FINGER_FINS, LATCH_CLOCK_FINS, latch_track_rc
from ..sram6t.views import (
    _CAP_M4_FF_PER_UM,
    _CAP_M5_FF_PER_UM,
    _CORNER_RC_SCALE,
    _DOUT_FINS,
    _DOUT_PS_PER_FF,
    _DOUT_WIRE_FACTOR,
    _LATCH_CLOSE_PS,
    _LATCH_DRIVE_PS,
    _LATCH_WIRE_FACTOR,
    _RVT_LEAK_NW_PER_FIN,
    _SRAM_LEAK_NW_PER_FIN,
    ENABLE_HOLD,
    MARGIN,
    CornerTiming,
    _simulated,
    clk_to_pn_ps,
    flow_name,
    macro_lef,
)
from ..sram_liberty import (
    INDEX_LOADS_FF,
    INDEX_SLEWS_PS,
    SRAM_CORNERS,
    SramCornerTiming,
    build_sram_manifest,
    load_sram_timing_report,
    normalize_corner,
    render_sram_liberty,
    write_sram_manifest,
)
from .periphery import (
    COLUMN_UM,
    DLCK_FINS_PER_BIT,
    WRENAN_FINS_PER_BIT,
    MacroSpec,
    macro_devices,
    macro_pins,
)

__all__ = [
    "CORNERS",
    "MARGIN",
    "CornerTiming",
    "estimate_timing",
    "flow_name",
    "macro_lef",
    "macro_liberty",
    "macro_verilog",
    "write_views",
]

#: Boat.dev BSIM-CMG 107 clocked `sram6t_hd_64x2` (`replica_cells=2`) bench anchors.
CORNERS: dict[str, CornerTiming] = {
    "tt": CornerTiming("tt_0p70v_25c", 226.5, 490.0, 30.0),
    "ff": CornerTiming("ff_0p77v_m40c", 170.1, 375.0, 22.0),
    "ss": CornerTiming("ss_0p63v_125c", 319.7, 710.0, 45.0),
}

_CORNER_DELAY_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 170.1 / 226.5,
    "ss": 319.7 / 226.5,
}
_CORNER_LEAK_SCALE: dict[str, float] = {
    "tt": 1.0,
    "ff": 0.33,
    "ss": 33.0,
}

#: Depth- and width-aware Boat.dev BSIM-CMG 107 HD vs 1:2:2 calibration deltas
#: (ps) anchored to full-macro `64x2`/`256x2`/`64x8` and distributed-RC reduced
#: `2048x2` (TT: 386.72 ps) and `2048x128` (TT: 629.75 ps, FF: 493.51 ps,
#: SS: 871.94 ps):
#: - `_HD_DEEP_BL_DELTA_PS`: additional 1-fin replica discharge time on deep
#:   256-WL M2 bitlines (linear ramp from WL=32 -> WL=256).
#: - `_HD_WIDE_STACK_SAVE_PS`: shorter 0.864 um (-20%) wordline/M5 riser RC and
#:   1-fin pass-gate WL capacitance savings across 64 columns/half (h=1 -> h=64).
_HD_DEEP_BL_DELTA_PS: dict[str, float] = {"tt": 40.0, "ff": 30.0, "ss": 62.0}
_HD_WIDE_STACK_SAVE_PS: dict[str, float] = {"tt": 28.0, "ff": 34.0, "ss": 20.0}

#: Boat.dev-anchored HD vs 1:2:2 read/write dynamic energy ratios from narrow
#: (h=1, periphery-dominated) to wide (h>=16, array/2-fin-mux dominated:
#: 2048x128 measured 0.826-0.835 read, 0.724-0.745 write across TT/FF/SS).
_HD_READ_ENERGY_NARROW = 0.98
_HD_READ_ENERGY_WIDE = 0.84
_HD_WRITE_ENERGY_NARROW = 0.90
_HD_WRITE_ENERGY_WIDE = 0.75

#: Additional 512-WL (4096-word, 64 KiB) delay delta (ps) and read/write energy
#: multipliers over the 256-WL (2048-word) HD model, anchored to distributed-RC
#: BSIM-CMG 107 SPICE runs on `sram6t_hd_4096x2` (TT: 515.56 ps, 0.481/0.488 pJ)
#: and compacted `sram6t_hd_4096x128` (TT: 750.43 ps / 5.237-5.383 pJ,
#: FF: 578.00 ps / 7.748-7.823 pJ, SS: 1056.31 ps / 3.644-3.817 pJ,
#: FF max-wire 188 Ohm/um: 741.61 ps, SS max-wire anchor: 1187.81 ps).
#: Zero for ``wordlines <= 256`` so 32..2048-word views remain bit-for-bit unchanged.
_HD_512WL_DELAY_NARROW_PS: dict[str, float] = {"tt": 130.0, "ff": 91.0, "ss": 206.0}
_HD_512WL_DELAY_WIDE_PS: dict[str, float] = {"tt": 118.0, "ff": 98.0, "ss": 182.0}
_HD_512WL_READ_ENERGY_NARROW = 1.68
_HD_512WL_READ_ENERGY_WIDE = 1.60
_HD_512WL_WRITE_ENERGY_NARROW = 1.83
_HD_512WL_WRITE_ENERGY_WIDE = 1.75

#: Exact drawn fin counts for 1:1:1 HD static leakage accounting:
#: 6 SRAM-Vt fins/bitcell (-40% vs 1:2:2's 10 fins), 258 RVT fins/spine
#: (242 mux/WD/SA/OL + 16 pitch-matched 8T 2-fin DinLatch), and 48 RVT
#: fins/column in cap + dummy cells.
_BITCELL_FINS = 6
_SPINE_FINS = 258
_COL_CAP_DUMMY_FINS = 8 * (3 + 3)
#: Horizontal M4 distance (um) from DinLatch.DIN inside the 4,482 nm spine to
#: the right edge of the spine (+ right half-array width = full DIN M4 length).
_DIN_SPINE_TO_ARRAY_UM = 3.45


def _hd_lck_and_dlck_wire_ps(spec: MacroSpec) -> tuple[float, float]:
    """Return ``(addr_web_clock_wire_ps, din_clock_wire_ps)`` on ``FITTED_OHM_PER_UM``.

    ``ADDR``/``WEB`` sit in a single compact centre-band latch row on ``LCK``;
    ``DIN`` latches sit pitch-matched in every 864 nm stack column clocked by
    dual ``DLCK``/``DLCKB`` M5 risers.
    """
    c_fin = spec.model.c_fin_fF
    ohm, ff = spec.lck_wire_on(FITTED_OHM_PER_UM)
    f_dlckb, _ = spec.dlck_fingers
    first = sum(row.clock_fingers[0] for row in spec.latch_rows) + f_dlckb
    lck_ps = ohm * (ff / 2.0 + FINGER_FINS * first * c_fin) / 1000.0

    track_ps = 0.0
    for row in spec.latch_rows:
        latches = {"l": row.lead_slot, "r": row.latches - row.lead_slot}
        for side, (side_ohm, side_ff) in latch_track_rc(row, FITTED_OHM_PER_UM).items():
            track_ps = max(
                track_ps,
                side_ohm * (side_ff + LATCH_CLOCK_FINS * latches[side] * c_fin) / 1000.0,
            )

    hu = len(spec.halves["U"])
    stack_um = max(0.5, hu - 1) * COLUMN_UM
    band_um = 4.0
    tracks = spec.dlck_m5_tracks
    r_u = FITTED_OHM_PER_UM["M5"] / tracks
    c_band = tracks * band_um * _CAP_M5_FF_PER_UM
    c_stack = tracks * stack_um * _CAP_M5_FF_PER_UM + hu * DLCK_FINS_PER_BIT * c_fin
    dlck_ps = (
        r_u * band_um * (0.5 * c_band + c_stack) + 0.5 * r_u * stack_um * c_stack
    ) / 1000.0
    return lck_ps + track_ps, lck_ps + dlck_ps


def macro_verilog(spec: MacroSpec) -> str:
    """Behavioural 1RW model matching ``sram6t.views.macro_verilog``."""
    a, b, n = spec.address_bits, spec.bits, spec.name
    return f"""// {n}: ASAP7 6T 1:1:1 HD 1RW SRAM, {spec.words} words x {b} bits (chipforge_asap7.sram6t_hd).
// Behavioural model, no timing.
module {n} (
    input  wire          CLK,
    input  wire          CEB,
    input  wire          WEB,
    input  wire [{a - 1}:0]  ADDR,
    input  wire [{b - 1}:0]  DIN,
    output reg  [{b - 1}:0]  DOUT
);
    reg [{b - 1}:0] mem [0:{spec.words - 1}];
    always @(posedge CLK) begin
        if (!CEB) begin
            if (!WEB)
                mem[ADDR] <= DIN;
            else
                DOUT <= mem[ADDR];
        end
    end
endmodule
"""


def estimate_timing(spec: MacroSpec, corner: str = "tt") -> SramCornerTiming:
    """Analytical shape-scaled 2D NLDM timing + mode-conditional power for ``spec``.

    Anchored to the BSIM-CMG 107 ``sram6t_hd`` clocked macro benches
    (``64x2``/``256x2``/``64x8`` full-macro plus distributed-RC ``2048x2``,
    ``2048x128``, ``4096x2``, and ``4096x128`` across TT/FF/SS) and scaled across
    the full ``32..4096 x 2..128`` grid with exact 1:1:1 HD geometry (0.864 um
    column height, 6-fin bitcell, 242-fin spine, 4.05 um control width).
    100% ``gdstk``-free.
    """
    c_key = normalize_corner(corner)
    c_spec = SRAM_CORNERS[c_key]
    d_scale = _CORNER_DELAY_SCALE[c_key]
    rc_scale = _CORNER_RC_SCALE[c_key]
    leak_scale = _CORNER_LEAK_SCALE[c_key]
    vdd = c_spec.voltage
    vdd2 = vdd * vdd
    c_fin = spec.model.c_fin_fF

    # ── 1. CLK to DOUT & cycle energies anchored to Boat.dev HD SPICE ────────
    h = len(spec.halves["U"])  # ceil(bits / 2)
    dh = h - 1
    stack_um = dh * COLUMN_UM
    dout_um = h * COLUMN_UM
    r_dout_ohm = FITTED_OHM_PER_UM["M5"] * dout_um
    c_dout_wire_ff = dout_um * _CAP_M5_FF_PER_UM

    riser = _DOUT_WIRE_FACTOR * r_dout_ohm / 1000.0 * max(1.0, rc_scale)
    r_out_rise, r_out_fall = (r + riser for r in _DOUT_PS_PER_FF[c_key])

    base_clk_q, base_e_read, base_e_write = _simulated(spec.wordlines, h, c_key, c_fin)
    depth_frac = min(1.0, max(0.0, (spec.wordlines - 32.0) / (256.0 - 32.0)))
    extra_wl_frac = max(0.0, (spec.wordlines - 256.0) / 256.0)
    width_frac_delay = min(1.0, (h - 1.0) / 63.0)
    width_frac_energy = min(1.0, (h - 1.0) / 15.0)
    extra_wl_delay = (
        _HD_512WL_DELAY_NARROW_PS[c_key]
        + (_HD_512WL_DELAY_WIDE_PS[c_key] - _HD_512WL_DELAY_NARROW_PS[c_key])
        * width_frac_delay
    ) * extra_wl_frac
    clk_q_nom_raw = (
        base_clk_q
        + _HD_DEEP_BL_DELTA_PS[c_key] * depth_frac
        - _HD_WIDE_STACK_SAVE_PS[c_key] * width_frac_delay
        + extra_wl_delay
    )
    e_rd_ratio = _HD_READ_ENERGY_NARROW + (
        _HD_READ_ENERGY_WIDE - _HD_READ_ENERGY_NARROW
    ) * width_frac_energy
    e_wr_ratio = _HD_WRITE_ENERGY_NARROW + (
        _HD_WRITE_ENERGY_WIDE - _HD_WRITE_ENERGY_NARROW
    ) * width_frac_energy
    e_rd_512 = 1.0 + (
        _HD_512WL_READ_ENERGY_NARROW
        + (_HD_512WL_READ_ENERGY_WIDE - _HD_512WL_READ_ENERGY_NARROW) * width_frac_energy
        - 1.0
    ) * extra_wl_frac
    e_wr_512 = 1.0 + (
        _HD_512WL_WRITE_ENERGY_NARROW
        + (_HD_512WL_WRITE_ENERGY_WIDE - _HD_512WL_WRITE_ENERGY_NARROW) * width_frac_energy
        - 1.0
    ) * extra_wl_frac
    e_read_pj = base_e_read * e_rd_ratio * e_rd_512
    e_write_pj = base_e_write * e_wr_ratio * e_wr_512

    # ── 2. 2D (3 slews x 4 loads) NLDM delay & 20-80% transition tables ──────
    slew_sens = 0.18 * d_scale
    clk_q_rise = tuple(
        tuple(
            round(
                MARGIN
                * (clk_q_nom_raw + slew_sens * (s - 20.0) + r_out_rise * (load - 2.0)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    clk_q_fall = tuple(
        tuple(
            round(
                MARGIN
                * (clk_q_nom_raw + slew_sens * (s - 20.0) + r_out_fall * (load - 2.0)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    slew_rise = tuple(
        tuple(
            round(
                MARGIN
                * (4.0 * d_scale + 0.06 * s + 1.45 * r_out_rise * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )
    slew_fall = tuple(
        tuple(
            round(
                MARGIN
                * (4.0 * d_scale + 0.06 * s + 1.45 * r_out_fall * (load + c_dout_wire_ff)),
                2,
            )
            for load in INDEX_LOADS_FF
        )
        for s in INDEX_SLEWS_PS
    )

    # ── 3. Min period, min pulse widths, setup & hold ────────────────────────
    prech_recover_raw = (64.0 + 1.05 * spec.wordlines + 0.30 * spec.bits) * d_scale
    c_wrena_stack_ff = stack_um * _CAP_M5_FF_PER_UM + dh * WRENAN_FINS_PER_BIT * c_fin
    wrena_rc_ps = (
        0.5 * FITTED_OHM_PER_UM["M5"] * stack_um * c_wrena_stack_ff / 1000.0 * rc_scale
    )
    min_period_raw = max(
        clk_q_nom_raw * 1.18 + prech_recover_raw + 0.5 * wrena_rc_ps,
        295.0 * d_scale,
    )
    min_period_ps = round(MARGIN * min_period_raw, 2)
    min_pulse_width_high_ps = round(
        max(
            min(0.35 * min_period_ps, max(65.0 * d_scale * MARGIN, 0.20 * min_period_ps)),
            MARGIN * clk_to_pn_ps(spec, c_key),
        ),
        2,
    )
    min_pulse_width_low_ps = round(
        min(0.35 * min_period_ps, max(72.0 * d_scale * MARGIN, 0.22 * min_period_ps)),
        2,
    )

    aw_wire_ps, din_wire_ps = _hd_lck_and_dlck_wire_ps(spec)
    lck_drive_ps = _LATCH_DRIVE_PS[c_key] * spec.lck_wire[1] / spec.latch_clock_fingers
    aw_close_ps = (
        _LATCH_CLOSE_PS[c_key]
        + _LATCH_WIRE_FACTOR * aw_wire_ps * max(1.0, rc_scale)
        + lck_drive_ps
    )
    din_close_ps = (
        _LATCH_CLOSE_PS[c_key]
        + _LATCH_WIRE_FACTOR * din_wire_ps * max(1.0, rc_scale)
        + lck_drive_ps
    )
    half_w_um = (spec.half_end_nm + (spec.wordlines + 2) * 108) / 1000.0
    din_m4_um = half_w_um + _DIN_SPINE_TO_ARRAY_UM
    din_m4_r = FITTED_OHM_PER_UM["M4"] * din_m4_um
    din_m4_c = din_m4_um * _CAP_M4_FF_PER_UM
    din_m4_t50_ps = (
        (0.38 * din_m4_r * din_m4_c + 0.69 * din_m4_r * (4.0 * c_fin)) / 1000.0
    ) * max(1.0, rc_scale)

    addr_decode_extra = 2.0 * max(0, spec.upper_bits - 2) * d_scale
    setup_ps = {
        "CEB": round(MARGIN * 28.0 * d_scale, 2),
        "WEB": round(MARGIN * 30.0 * d_scale, 2),
        "ADDR": round(MARGIN * (30.0 * d_scale + addr_decode_extra), 2),
        "DIN": round(MARGIN * (28.0 * d_scale + din_m4_t50_ps), 2),
    }
    hold_ps = {
        "CEB": round(MARGIN * ENABLE_HOLD * d_scale, 2),
        "WEB": round(MARGIN * aw_close_ps, 2),
        "ADDR": round(MARGIN * aw_close_ps, 2),
        "DIN": round(MARGIN * din_close_ps, 2),
    }

    # ── 4. Pin capacitances (fF) ─────────────────────────────────────────────
    devs = macro_devices(spec)
    clk_fins = sum(d.fins for d in devs if d.gate == "CLK")
    ctrl_w_um = spec.control_width_nm / 1000.0
    total_latches = 2 + spec.address_bits
    ctrl_h_um = 3.0 + 0.015 * spec.bits + 0.003 * spec.wordlines
    clk_cap = round(
        clk_fins * c_fin
        + (ctrl_w_um + 0.55 * ctrl_h_um) * _CAP_M4_FF_PER_UM
        + 0.03 * total_latches,
        3,
    )
    latch_d_cap = 6.0 * c_fin
    din_latch_cap = 4.0 * c_fin
    input_caps_ff = {
        "CLK": clk_cap,
        "CEB": round(latch_d_cap + (0.35 * ctrl_w_um + 0.5) * _CAP_M4_FF_PER_UM, 3),
        "WEB": round(latch_d_cap + (0.45 * ctrl_w_um + 0.5) * _CAP_M4_FF_PER_UM, 3),
        "ADDR": round(latch_d_cap + (0.55 * ctrl_w_um + 0.8) * _CAP_M4_FF_PER_UM, 3),
        "DIN": round(din_latch_cap + din_m4_c, 3),
    }

    max_slew = max(slew_rise[-1][-1], slew_fall[-1][-1])
    max_capacitance_ff = 64.0
    max_transition_ps = round(max(250.0, 1.35 * max_slew), 2)

    # ── 5. Mode-conditional dynamic energy (pJ) & static leakage (nW) ────────
    c_idle_ff = clk_cap + 3.0 + 0.04 * spec.bits + 0.02 * spec.wordlines
    e_idle_fj = 1.15 * c_idle_ff * vdd2

    c_ol_int_ff = _DOUT_FINS * c_fin + c_dout_wire_ff
    dout_toggle_fj = round(0.5 * c_ol_int_ff * vdd2, 4)

    mode_energy_pj = {
        "idle": round(e_idle_fj / 1000.0, 6),
        "read": round(e_read_pj, 6),
        "write": round(e_write_pj, 6),
    }

    array_sram_fins = (spec.words * (spec.bits + 1)) * _BITCELL_FINS
    column_rvt_fins = (spec.bits + 1) * (_SPINE_FINS + _COL_CAP_DUMMY_FINS)
    periph_rvt_fins = sum(d.fins for d in devs)
    leakage_tt_nw = (
        array_sram_fins * _SRAM_LEAK_NW_PER_FIN
        + (column_rvt_fins + periph_rvt_fins) * _RVT_LEAK_NW_PER_FIN
    )
    decap_leak_nw = 0.0
    if spec.decap:
        from .control_end import wing_decap_counts
        from .wing_blocks import (
            DECAP_GATE_LEAK_PA_PER_FIN_TT,
            DEFAULT_DECAP_FINGERS,
            DEFAULT_DECAP_FINS,
        )

        decap_tiles = sum(cols * rows for _, cols, rows in wing_decap_counts(spec))
        decap_fins = decap_tiles * 2 * DEFAULT_DECAP_FINS * DEFAULT_DECAP_FINGERS
        # Gate-tunnelling leakage (~0.45 pA/fin at TT 0.70V), NOT off-state RVT channel leakage.
        decap_leak_scale = {"tt": 1.0, "ff": 0.85, "ss": 1.35}[c_key]
        decap_leak_nw = decap_fins * (DECAP_GATE_LEAK_PA_PER_FIN_TT * 1e-3 * 0.70) * decap_leak_scale
    leakage_nw = round(leakage_tt_nw * leak_scale + decap_leak_nw, 3)

    return SramCornerTiming(
        corner=c_key,
        clk_q_rise=clk_q_rise,
        clk_q_fall=clk_q_fall,
        slew_rise=slew_rise,
        slew_fall=slew_fall,
        min_period_ps=min_period_ps,
        min_pulse_width_high_ps=min_pulse_width_high_ps,
        min_pulse_width_low_ps=min_pulse_width_low_ps,
        setup_ps=setup_ps,
        hold_ps=hold_ps,
        input_caps_ff=input_caps_ff,
        max_capacitance_ff=max_capacitance_ff,
        max_transition_ps=max_transition_ps,
        leakage_nw=leakage_nw,
        mode_energy_pj=mode_energy_pj,
        dout_toggle_fj=dout_toggle_fj,
        source="estimate",
        provenance={
            "model": "chipforge_asap7.sram6t_hd.views.estimate_timing",
            "margin": MARGIN,
            "wordlines": spec.wordlines,
            "bits": spec.bits,
            "halves_upper": h,
        },
    )


def macro_liberty(
    spec: MacroSpec,
    corner: str,
    area_um2: float,
    timing: SramCornerTiming | None = None,
) -> str:
    """Render OpenSTA-clean 2D NLDM + power Liberty for ``spec`` at ``corner``."""
    c_key = normalize_corner(corner)
    t = timing if timing is not None else estimate_timing(spec, c_key)
    if t.corner != c_key:
        raise ValueError(
            f"timing corner {t.corner!r} does not match requested corner {c_key!r}"
        )
    return render_sram_liberty(
        cell_name=spec.name,
        family="sram6t_hd",
        words=spec.words,
        bits=spec.bits,
        address_bits=spec.address_bits,
        area_um2=area_um2,
        timing=t,
    )


def write_views(
    spec: MacroSpec,
    out: Path,
    cells: Any = None,
    timing_report: Path | Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Draw `spec` and write all flow views into `out`:
    ``<name>.gds``, ``.cdl``, ``.lef``, ``.v``, ``<name>_{tt,ff,ss}.lib``,
    and ``manifest.json``."""
    import gdstk

    from .cells import build_cell_library
    from .macro import build_macro

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = spec.name

    measured = (
        load_sram_timing_report(timing_report, expected_cell=name)
        if timing_report is not None
        else {}
    )
    cells = cells or build_cell_library()
    macro = build_macro(spec, cells)
    library = gdstk.Library(
        name, unit=cells.library.unit, precision=cells.library.precision
    )
    for c in [macro.cell, *macro.cell.dependencies(True)]:
        library.add(c)

    paths: dict[str, Path] = {
        "gds": out / f"{name}.gds",
        "cdl": out / f"{name}.cdl",
        "lef": out / f"{name}.lef",
        "v": out / f"{name}.v",
    }
    library.write_gds(str(paths["gds"]))
    paths["cdl"].write_text(macro.netlist)
    paths["lef"].write_text(macro_lef(spec, macro))
    paths["v"].write_text(macro_verilog(spec))

    area_um2 = macro.width * macro.height
    timings: dict[str, SramCornerTiming] = {}
    for corner in CORNERS:
        t = measured.get(corner) or estimate_timing(spec, corner)
        timings[corner] = t
        paths[corner] = out / f"{name}_{corner}.lib"
        paths[corner].write_text(macro_liberty(spec, corner, area_um2, timing=t))

    artifacts: dict[str, Any] = {
        "gds": paths["gds"].name,
        "cdl": paths["cdl"].name,
        "lef": paths["lef"].name,
        "verilog": paths["v"].name,
        "liberty": {c: paths[c].name for c in CORNERS},
    }
    decap_meta: dict[str, Any] = {
        "enabled": bool(spec.decap),
        "tiles": int(macro.band.decap_tiles),
        "cap_ff_tt": round(float(macro.band.decap_cap_fF), 2),
        "cap_pf_tt": round(float(macro.band.decap_cap_fF) / 1000.0, 4),
        "wings": [
            {"name": wb.name, "cols": wb.cols, "rows": wb.rows, "tiles": wb.tiles}
            for wb in macro.band.wing_boxes
        ],
    }
    manifest = build_sram_manifest(
        top_cell=name,
        family="sram6t_hd",
        words=spec.words,
        bits=spec.bits,
        address_bits=spec.address_bits,
        wordlines=spec.wordlines,
        width_um=macro.width,
        height_um=macro.height,
        area_um2=area_um2,
        timings=timings,
        artifacts=artifacts,
        timing_qualified=False,
        extra={"decap": decap_meta},
    )
    paths["manifest"] = write_sram_manifest(out / "manifest.json", manifest)
    assert tuple(macro.pins) == tuple(macro_pins(spec))
    return paths


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Draw a 6T 1:1:1 HD 1RW SRAM macro and write its views."
    )
    parser.add_argument(
        "--wordlines",
        type=int,
        default=32,
        help="4, 8, 16, 32, 64, 128, 256, or 512 word slots per side (8*wordlines words total)",
    )
    parser.add_argument("--bits", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--no-decap",
        action="store_true",
        help="Disable wing MOSCAP decap tiling (produces *_nodecap variant)",
    )
    parser.add_argument(
        "--timing",
        type=Path,
        default=None,
        help="Optional chipforge_asap7.sram_timing.v1 JSON report for Liberty views",
    )
    args = parser.parse_args(argv)
    for kind, path in write_views(
        MacroSpec(args.wordlines, args.bits, decap=not args.no_decap),
        args.output_dir,
        timing_report=args.timing,
    ).items():
        print(f"{kind:>8}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
