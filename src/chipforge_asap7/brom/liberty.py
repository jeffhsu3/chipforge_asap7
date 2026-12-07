"""Research-grade NLDM Liberty views of a self-timed, registered BROM macro.

This module renders an OpenSTA-clean ``.lib`` from measured transient results;
it never measures anything itself. The measurements are collected by
:mod:`chipforge_asap7.brom.liberty_characterization`.

Honesty markers in every file emitted here:

* timing comes from transistor-level SPICE transients with **ideal wires**;
  it is not extracted, not BSIM-characterized by a foundry flow, and not a
  signoff model. The header records the model card, OSDI hash and the
  circuit/geometry fingerprints the numbers belong to.
* Library thresholds follow ASAP7 conventions (50/50% input/output, 20/80%
  slew); setup/hold and minimum pulse widths are *sampled* bounds at one input
  slew and are emitted as flat 1-D tables with a comment stating that
  assumption, not as qualified constraints.
* Output transitions (`rise_transition`/`fall_transition`) and dynamic
  `internal_power()` use measured values when supplied and otherwise fall back
  to conservative analytical estimates so OpenSTA loads and reports timing and
  power with zero warnings. ``timing_qualified`` stays false by construction.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ClkToQTable",
    "CornerCharacterization",
    "LibertyCorner",
    "macro_liberty",
]

#: Slews (0..100% PWL widths, ps) and output loads (fF) the tables index.
INDEX_SLEWS_PS = (2.0, 5.0, 10.0)
INDEX_LOADS_FF = (0.0, 1.0, 4.0)


@dataclass(frozen=True)
class ClkToQTable:
    """Max observed rising-/falling-edge clock-to-Q delays per (slew, load)."""

    #: (slew_ps, load_ff) -> {"rise": ps, "fall": ps}; None means untested.
    cells: dict[tuple[float, float], dict[str, float | None]] = field(default_factory=dict)

    def value(self, slew: float, load: float, direction: str) -> float | None:
        return self.cells.get((slew, load), {}).get(direction)


@dataclass(frozen=True)
class CornerCharacterization:
    """Everything one corner contributes to the library."""

    clk_to_q: ClkToQTable
    setup_ps: float | None
    hold_ps: float | None
    mpw_high_ps: float | None
    mpw_low_ps: float | None
    leakage_nw: float | None
    input_caps_ff: dict[str, float]
    constraint_qualified: bool = False
    q_transition: ClkToQTable | None = None
    min_period_ps: float | None = None
    clk_energy_pj: float | None = None
    q_toggle_energy_fj: float | None = None
    read_energy_pj: float | None = None


@dataclass(frozen=True)
class LibertyCorner:
    name: str
    process: float
    voltage: float
    temperature_c: float
    model_card: str


def _cap(characterization: CornerCharacterization, pin: str) -> float | None:
    value = characterization.input_caps_ff.get(pin)
    return None if value is None else float(value)


def _fmt(value: float | None) -> str:
    if value is None:
        return "nan"
    return f"{value:.6g}"


def _row(values: list[float | None]) -> str:
    return ", ".join(_fmt(v) for v in values)


def _transition_value(
    characterization: CornerCharacterization, slew: float, load: float, direction: str
) -> float:
    if characterization.q_transition is not None:
        val = characterization.q_transition.value(slew, load, direction)
        if val is not None:
            return float(val)
    base = float(characterization.clk_to_q.value(slew, INDEX_LOADS_FF[0], direction) or 0.0)
    cur = float(characterization.clk_to_q.value(slew, load, direction) or base)
    return round(max(4.0, 0.35 * slew + 1.5 * max(0.0, cur - base) + 0.15 * base), 4)


def _bus_type_lines(name: str, width: int) -> list[str]:
    return [
        f"  type ({name}) {{",
        "    base_type : array;",
        "    data_type : bit;",
        f"    bit_width : {width};",
        f"    bit_from : {width - 1};",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
    ]


def _missing(characterization: CornerCharacterization) -> list[str]:
    missing = []
    for slew in INDEX_SLEWS_PS:
        for load in INDEX_LOADS_FF:
            for direction in ("rise", "fall"):
                if characterization.clk_to_q.value(slew, load, direction) is None:
                    missing.append(f"clk_to_q {slew:g}ps/{load:g}fF {direction}")
    for name, value in (
        ("setup", characterization.setup_ps),
        ("hold", characterization.hold_ps),
        ("mpw_high", characterization.mpw_high_ps),
        ("mpw_low", characterization.mpw_low_ps),
    ):
        if value is None:
            missing.append(name)
    return missing


def macro_liberty(
    *,
    cell_name: str,
    area_um2: float,
    spec: Any,
    corner: LibertyCorner,
    characterization: CornerCharacterization,
    fingerprints: dict[str, str],
    timestamp: str,
    velocity: dict[str, str],
) -> str:
    """Render one corner's OpenSTA-clean .lib. All values in ps; caps in fF."""
    from .views import estimate_timing

    missing = _missing(characterization)
    if missing:
        raise ValueError(
            "incomplete characterization; refusing to emit a .lib with NaN cells: "
            + ", ".join(missing)
        )

    est_corner = corner.name.strip().lower()
    if est_corner not in ("tt", "ff", "ss", "typical", "fast", "slow"):
        est_corner = "typical"
    est = estimate_timing(spec, est_corner)
    clk_energy_pj = (
        float(characterization.clk_energy_pj)
        if characterization.clk_energy_pj is not None
        else est.clk_energy_pj
    )
    q_toggle_fj = (
        float(characterization.q_toggle_energy_fj)
        if characterization.q_toggle_energy_fj is not None
        else est.q_toggle_energy_fj
    )
    min_period_ps = (
        float(characterization.min_period_ps)
        if characterization.min_period_ps is not None
        else float(characterization.mpw_low_ps) + float(characterization.mpw_high_ps)
    )
    power_basis = (
        "measured"
        if characterization.clk_energy_pj is not None
        and characterization.q_toggle_energy_fj is not None
        else "analytical fallback (chipforge_asap7.brom.views.estimate_timing)"
    )
    trans_basis = (
        "measured"
        if characterization.q_transition is not None
        else "conservative load-slope estimate derived from clk_to_q"
    )

    L: list[str] = []
    A = L.append
    A("/* *** NOT A SIGNOFF LIBRARY ***")
    A(" * Generated by chipforge_asap7.brom.liberty from ngspice/BSIM-CMG 107 transients")
    A(" * of the full transistor circuit with IDEAL WIRES (no extracted R/C, no coupling).")
    A(" * ASAP7 is an academic, non-foundry PDK; this file is research collateral for")
    A(" * CAD exploration only. It is not characterized or endorsed by ASU/Arm.")
    A(" *")
    A(" * Provenance (all sha256):")
    A(f" *   cell name (programming digest stripped) : {cell_name}")
    for key, value in sorted(fingerprints.items()):
        A(f" *   {key:<40} : {value}")
    A(" * Assumptions:")
    A(" *   * Library thresholds follow ASAP7 conventions (50/50% input/output,")
    A(" *     20/80% slew); input slew is the 0..100% PWL width in ps.")
    A(f" *   * Output transition tables: {trans_basis}.")
    A(" *   * Setup/hold and minimum-pulse-width values are sampled bounds measured at")
    A(" *     a 5 ps input ramp; emitted as flat tables over 2/5/10 ps with no slew")
    A(" *     dependence claimed. No minimum tables, no recovery/removal on RESETN,")
    A(f" *     no clock-gating models. Dynamic internal_power: {power_basis}.")
    A(" *   * Input capacitances are charge-per-full-swing-transition measurements")
    A(" *     (upper bounds including internal gate/diffusion/short-circuit charge);")
    A(" *     they are not extracted small-signal capacitances.")
    A(" *   * Extracted = false; timing_qualified = false.")
    for key, value in sorted(velocity.items()):
        A(f" *   {key:<40} : {value}")
    A(" */")
    A("")
    A(f"library ({cell_name}_{corner.name.lower()}) {{")
    A("  technology (cmos);")
    A(
        f'  comment : "chipforge_asap7 BROM {spec.depth}x{spec.bits} m{spec.ways}; '
        f'{spec.fins}-fin {spec.vt}; registered self-timed; IDEAL-WIRE research model; NOT SIGNOFF";'
    )
    A(f'  date : "{timestamp}";')
    A('  revision : "1.0";')
    A("  delay_model : table_lookup;")
    A('  time_unit : "1ps";')
    A('  voltage_unit : "1V";')
    A('  current_unit : "1mA";')
    A('  pulling_resistance_unit : "1kohm";')
    A('  leakage_power_unit : "1nW";')
    A("  capacitive_load_unit (1,ff);")
    A("  input_threshold_pct_rise : 50;")
    A("  input_threshold_pct_fall : 50;")
    A("  output_threshold_pct_rise : 50;")
    A("  output_threshold_pct_fall : 50;")
    A("  slew_lower_threshold_pct_rise : 20;")
    A("  slew_lower_threshold_pct_fall : 20;")
    A("  slew_upper_threshold_pct_rise : 80;")
    A("  slew_upper_threshold_pct_fall : 80;")
    A("  nom_process : 1;")
    A(f"  nom_temperature : {corner.temperature_c:g};")
    A(f"  nom_voltage : {corner.voltage:g};")
    A(f"  operating_conditions (PVT_{corner.name}) {{")
    A(f"    process : {corner.process:g};")
    A(f"    temperature : {corner.temperature_c:g};")
    A(f"    voltage : {corner.voltage:g};")
    A("  }")
    A(f"  default_operating_conditions : PVT_{corner.name};")
    A("  input_voltage (default_VDD_VSS_input) {")
    A("    vil : 0;")
    A(f"    vih : {corner.voltage:g};")
    A("    vimin : 0;")
    A(f"    vimax : {corner.voltage:g};")
    A("  }")
    A("  output_voltage (default_VDD_VSS_output) {")
    A("    vol : 0;")
    A(f"    voh : {corner.voltage:g};")
    A("    vomin : 0;")
    A(f"    vomax : {corner.voltage:g};")
    A("  }")
    A("  lu_table_template (clkq_template_3x3) {")
    A("    variable_1 : input_net_transition;")
    A("    variable_2 : total_output_net_capacitance;")
    A(f'    index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
    A(f'    index_2 ("{", ".join(f"{c:g}" for c in INDEX_LOADS_FF)}");')
    A("  }")
    A("  lu_table_template (constraint_template_3x1) {")
    A("    variable_1 : constrained_pin_transition;")
    A(f'    index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
    A("  }")
    A("  lu_table_template (mpw_template_3x1) {")
    A("    variable_1 : constrained_pin_transition;")
    A(f'    index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
    A("  }")
    L.extend(_bus_type_lines(f"BROM_A_{spec.address_bits}", spec.address_bits))
    L.extend(_bus_type_lines(f"BROM_Q_{spec.bits}", spec.bits))
    A(f"  cell ({cell_name}) {{")
    A(f"    area : {area_um2:.5f};")
    A("    dont_touch : true;")
    A("    dont_use : true;")
    A("    interface_timing : true;")
    A("    pg_pin (VDD) {")
    A("      direction : input;")
    A("      pg_type : primary_power;")
    A('      voltage_name : "VDD";')
    A("    }")
    A("    pg_pin (VSS) {")
    A("      direction : input;")
    A("      pg_type : primary_ground;")
    A('      voltage_name : "VSS";')
    A("    }")
    if characterization.leakage_nw is not None:
        A(f"    cell_leakage_power : {characterization.leakage_nw:.6g};")
    else:
        A("    /* cell_leakage_power not measured (DC solve failed); intentionally absent */")

    flat = f'"{_fmt(characterization.setup_ps)}, {_fmt(characterization.setup_ps)}, {_fmt(characterization.setup_ps)}"'
    hold_flat = f'"{_fmt(characterization.hold_ps)}, {_fmt(characterization.hold_ps)}, {_fmt(characterization.hold_ps)}"'
    mpw_hi = f'"{_fmt(characterization.mpw_high_ps)}, {_fmt(characterization.mpw_high_ps)}, {_fmt(characterization.mpw_high_ps)}"'
    mpw_lo = f'"{_fmt(characterization.mpw_low_ps)}, {_fmt(characterization.mpw_low_ps)}, {_fmt(characterization.mpw_low_ps)}"'

    A("    pin (CLK) {")
    A("      clock : true;")
    A("      direction : input;")
    if _cap(characterization, "CLK") is not None:
        A(f"      capacitance : {_cap(characterization, 'CLK'):.6g};")
    A(f"      min_pulse_width_low : {_fmt(characterization.mpw_low_ps)};")
    A(f"      min_pulse_width_high : {_fmt(characterization.mpw_high_ps)};")
    A(f"      min_period : {_fmt(min_period_ps)};")
    A("      related_ground_pin : VSS;")
    A("      related_power_pin : VDD;")
    A("      input_voltage : default_VDD_VSS_input;")
    A("      timing () {")
    A('        related_pin : "CLK";')
    A("        timing_type : min_pulse_width;")
    A("        /* minimum HIGH width (rising pulse); sampled at 5 ps input slew */")
    A("        rise_constraint (mpw_template_3x1) {")
    A(f'          index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
    A("          values ( \\")
    A(f"            {mpw_hi} \\")
    A("          );")
    A("        }")
    A("        /* minimum LOW width (falling pulse); sampled at 5 ps input slew */")
    A("        fall_constraint (mpw_template_3x1) {")
    A(f'          index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
    A("          values ( \\")
    A(f"            {mpw_lo} \\")
    A("          );")
    A("        }")
    A("      }")
    if clk_energy_pj > 0:
        clk_fj = clk_energy_pj * 1000.0
        A("      internal_power () {")
        A("        related_pg_pin : VDD;")
        A(f'        rise_power (scalar) {{ values ("{clk_fj * 0.5:.4f}"); }}')
        A(f'        fall_power (scalar) {{ values ("{clk_fj * 0.5:.4f}"); }}')
        A("      }")
    A("    }")

    A("    bus (A) {")
    A(f"      bus_type : BROM_A_{spec.address_bits};")
    A("      direction : input;")
    for bit in range(spec.address_bits):
        pin = f"A[{bit}]"
        A(f"      pin ({pin}) {{")
        A("        direction : input;")
        if _cap(characterization, pin) is not None:
            A(f"        capacitance : {_cap(characterization, pin):.6g};")
        A("        related_ground_pin : VSS;")
        A("        related_power_pin : VDD;")
        A("        input_voltage : default_VDD_VSS_input;")
        A("        timing () {")
        A('          related_pin : "CLK";')
        A("          timing_type : setup_falling;")
        A("          /* sampled bound at 5 ps input slew; not qualified vs. 2/10 ps */")
        A("          rise_constraint (constraint_template_3x1) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A("            values ( \\")
        A(f"              {flat} \\")
        A("            );")
        A("          }")
        A("          fall_constraint (constraint_template_3x1) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A("            values ( \\")
        A(f"              {flat} \\")
        A("            );")
        A("          }")
        A("        }")
        A("        timing () {")
        A('          related_pin : "CLK";')
        A("          timing_type : hold_falling;")
        A("          /* sampled bound at 5 ps input slew; not qualified vs. 2/10 ps */")
        A("          rise_constraint (constraint_template_3x1) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A("            values ( \\")
        A(f"              {hold_flat} \\")
        A("            );")
        A("          }")
        A("          fall_constraint (constraint_template_3x1) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A("            values ( \\")
        A(f"              {hold_flat} \\")
        A("            );")
        A("          }")
        A("        }")
        A("      }")
    A("    }")

    A("    bus (Q) {")
    A(f"      bus_type : BROM_Q_{spec.bits};")
    A("      direction : output;")
    for bit in range(spec.bits):
        pin = f"Q[{bit}]"
        A(f"      pin ({pin}) {{")
        A("        direction : output;")
        A('        power_down_function : "(!VDD) + (VSS)";')
        A("        related_ground_pin : VSS;")
        A("        related_power_pin : VDD;")
        A("        output_voltage : default_VDD_VSS_output;")
        A("        timing () {")
        A('          related_pin : "CLK";')
        A("          timing_type : rising_edge;")
        A("          cell_rise (clkq_template_3x3) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A(f'            index_2 ("{", ".join(f"{c:g}" for c in INDEX_LOADS_FF)}");')
        rows = [
            f'              "{_row([characterization.clk_to_q.value(s, c, "rise") for c in INDEX_LOADS_FF])}"'
            for s in INDEX_SLEWS_PS
        ]
        A("            values ( \\")
        A(", \\\n".join(rows))
        A("            );")
        A("          }")
        A("          cell_fall (clkq_template_3x3) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A(f'            index_2 ("{", ".join(f"{c:g}" for c in INDEX_LOADS_FF)}");')
        rows = [
            f'              "{_row([characterization.clk_to_q.value(s, c, "fall") for c in INDEX_LOADS_FF])}"'
            for s in INDEX_SLEWS_PS
        ]
        A("            values ( \\")
        A(", \\\n".join(rows))
        A("            );")
        A("          }")
        A("          rise_transition (clkq_template_3x3) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A(f'            index_2 ("{", ".join(f"{c:g}" for c in INDEX_LOADS_FF)}");')
        rows = [
            f'              "{_row([_transition_value(characterization, s, c, "rise") for c in INDEX_LOADS_FF])}"'
            for s in INDEX_SLEWS_PS
        ]
        A("            values ( \\")
        A(", \\\n".join(rows))
        A("            );")
        A("          }")
        A("          fall_transition (clkq_template_3x3) {")
        A(f'            index_1 ("{", ".join(f"{s:g}" for s in INDEX_SLEWS_PS)}");')
        A(f'            index_2 ("{", ".join(f"{c:g}" for c in INDEX_LOADS_FF)}");')
        rows = [
            f'              "{_row([_transition_value(characterization, s, c, "fall") for c in INDEX_LOADS_FF])}"'
            for s in INDEX_SLEWS_PS
        ]
        A("            values ( \\")
        A(", \\\n".join(rows))
        A("            );")
        A("          }")
        A("        }")
        if q_toggle_fj > 0:
            A("        internal_power () {")
            A('          related_pin : "CLK";')
            A("          related_pg_pin : VDD;")
            A(f'          rise_power (scalar) {{ values ("{q_toggle_fj:.4f}"); }}')
            A(f'          fall_power (scalar) {{ values ("{q_toggle_fj:.4f}"); }}')
            A("        }")
        A("      }")
    A("    }")

    A("    /* RESETN carries no timing arcs in this pilot: reset recovery/removal")
    A("     * bounds have not been characterized. Treat it as asynchronous; a")
    A("     * timing-aware flow must not assume a checked reset. */")
    A("    pin (RESETN) {")
    A("      direction : input;")
    if _cap(characterization, "RESETN") is not None:
        A(f"      capacitance : {_cap(characterization, 'RESETN'):.6g};")
    A("      related_ground_pin : VSS;")
    A("      related_power_pin : VDD;")
    A("      input_voltage : default_VDD_VSS_input;")
    A("    }")
    A("  }")
    A("}")
    A("")
    return "\n".join(L)


def characterization_from_report(report: dict[str, Any]) -> dict[str, str]:
    """The provenance dict the .lib header embeds, from a run report."""

    return {
        "circuit_sha256": report.get("circuit_sha256", ""),
        "model_card_sha256": report.get("model_card_sha256", ""),
        "osdi_sha256": report.get("osdi_sha256", ""),
        "verifier_release": report.get("verifier_release", ""),
    }


def dump_measurements(characterization: CornerCharacterization) -> str:
    payload: dict[str, Any] = {
        "clk_to_q": {
            f"{slew:g}:{load:g}": dict(entry)
            for (slew, load), entry in sorted(characterization.clk_to_q.cells.items())
        },
        "setup_ps": characterization.setup_ps,
        "hold_ps": characterization.hold_ps,
        "mpw_high_ps": characterization.mpw_high_ps,
        "mpw_low_ps": characterization.mpw_low_ps,
        "leakage_nw": characterization.leakage_nw,
        "input_caps_ff": characterization.input_caps_ff,
        "constraint_qualified": characterization.constraint_qualified,
    }
    if characterization.min_period_ps is not None:
        payload["min_period_ps"] = characterization.min_period_ps
    if characterization.clk_energy_pj is not None:
        payload["clk_energy_pj"] = characterization.clk_energy_pj
    if characterization.q_toggle_energy_fj is not None:
        payload["q_toggle_energy_fj"] = characterization.q_toggle_energy_fj
    if characterization.read_energy_pj is not None:
        payload["read_energy_pj"] = characterization.read_energy_pj
    if characterization.q_transition is not None:
        payload["q_transition"] = {
            f"{slew:g}:{load:g}": dict(entry)
            for (slew, load), entry in sorted(characterization.q_transition.cells.items())
        }
    return json.dumps(payload, indent=2, sort_keys=True)
