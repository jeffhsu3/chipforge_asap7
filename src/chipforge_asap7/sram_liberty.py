"""Shared OpenSTA-clean 2D NLDM + mode-conditional power Liberty renderer,
timing-report I/O, and manifest writer for ASAP7 SRAM compilers.

Supports both SRAM macro families in ``chipforge_asap7``:
- ``sram6t``: split-6T single-port (1RW) SRAM (``CLK``, ``CEB``, ``WEB``,
  ``ADDR``, ``DIN``, ``DOUT``) with 3-mode clock power (``idle``/``read``/``write``).
- ``sram1r1w``: 8T true dual-port (1R1W) SRAM (``CLK``, ``WEB``, ``WADDR``,
  ``DIN``, ``REB``, ``RADDR``, ``DOUT``) with 4-mode clock power
  (``idle``/``read``/``write``/``rw``).

Unit conventions (verified quantitatively against OpenSTA ``report_power``):
- ``time_unit : "1ps"``
- ``voltage_unit : "1V"``
- ``current_unit : "1mA"``
- ``pulling_resistance_unit : "1kohm"``
- ``leakage_power_unit : "1nW"``
- ``capacitive_load_unit (1, ff)``
- Consequently, Liberty ``internal_power()`` energy tables are in
  ``1 V * 1 mA * 1 ps = 1e-15 J = 1 fJ`` (so ``1 pJ = 1000.0`` in table values).
  For a periodic clock at frequency ``f``, OpenSTA computes
  ``P_internal = (rise_power + fall_power) * 1e-15 * f = E_mode_pj * 1e-12 * f``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "FAMILY_INPUT_CLASSES",
    "FAMILY_MODES",
    "INDEX_LOADS_FF",
    "INDEX_SLEWS_PS",
    "MANIFEST_SCHEMA",
    "SRAM_CORNERS",
    "TIMING_REPORT_SCHEMA",
    "SramCornerSpec",
    "SramCornerTiming",
    "build_sram_manifest",
    "corner_spec",
    "load_sram_timing_report",
    "normalize_corner",
    "render_sram_liberty",
    "save_sram_timing_report",
    "write_sram_manifest",
]

#: Schema identifier for serialized SRAM timing/power characterization reports.
TIMING_REPORT_SCHEMA = "chipforge_asap7.sram_timing.v1"
#: Schema identifier for SRAM macro view manifests.
MANIFEST_SCHEMA = "chipforge_asap7.sram_manifest.v1"

#: Standard 2D NLDM input clock slew index points, in ps (20–80% / PWL).
INDEX_SLEWS_PS: tuple[float, ...] = (5.0, 25.0, 100.0)
#: Standard 2D NLDM output load capacitance index points, in fF.
INDEX_LOADS_FF: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0)


@dataclass(frozen=True)
class SramCornerSpec:
    """PVT definition of one ASAP7 SRAM Liberty corner."""

    short: str
    canonical: str
    library: str
    process: float
    voltage: float
    temperature_c: float
    model_card: str


#: Standardized ASAP7 PVT corners (matching ``devices.rom_timing`` & ``asap7sc7p5t``).
SRAM_CORNERS: dict[str, SramCornerSpec] = {
    "tt": SramCornerSpec("tt", "typical", "tt_0p70v_25c", 1.0, 0.70, 25.0, "7nm_TT_160803.pm"),
    "ff": SramCornerSpec("ff", "fast", "ff_0p77v_m40c", 1.0, 0.77, -40.0, "7nm_FF_160803.pm"),
    "ss": SramCornerSpec("ss", "slow", "ss_0p63v_125c", 1.0, 0.63, 125.0, "7nm_SS_160803.pm"),
}

_CORNER_ALIASES: dict[str, str] = {
    "tt": "tt",
    "typical": "tt",
    "tt_0p70v_25c": "tt",
    "ff": "ff",
    "fast": "ff",
    "ff_0p77v_m40c": "ff",
    "ss": "ss",
    "slow": "ss",
    "ss_0p63v_125c": "ss",
}

#: Mode-conditional ``CLK`` ``internal_power()`` clauses per SRAM family.
FAMILY_MODES: dict[str, tuple[tuple[str, str], ...]] = {
    "sram6t": (
        ("idle", "CEB"),
        ("read", "!CEB & WEB"),
        ("write", "!CEB & !WEB"),
    ),
    "sram6t_hd": (
        ("idle", "CEB"),
        ("read", "!CEB & WEB"),
        ("write", "!CEB & !WEB"),
    ),
    "sram1r1w": (
        ("idle", "REB & WEB"),
        ("read", "!REB & WEB"),
        ("write", "REB & !WEB"),
        ("rw", "!REB & !WEB"),
    ),
}

#: Input pin classes (excluding ``CLK``) that carry setup/hold constraints & pin cap.
FAMILY_INPUT_CLASSES: dict[str, tuple[str, ...]] = {
    "sram6t": ("CEB", "WEB", "ADDR", "DIN"),
    "sram6t_hd": ("CEB", "WEB", "ADDR", "DIN"),
    "sram1r1w": ("WEB", "REB", "WADDR", "RADDR", "DIN"),
}


def normalize_corner(corner: str) -> str:
    """Resolve ``tt``/``ff``/``ss`` or ``typical``/``fast``/``slow`` to ``tt``/``ff``/``ss``."""
    key = _CORNER_ALIASES.get(str(corner).strip().lower())
    if key is None:
        raise ValueError(
            f"unknown SRAM Liberty corner {corner!r}; expected tt/typical, ff/fast, or ss/slow"
        )
    return key


def corner_spec(corner: str) -> SramCornerSpec:
    """Return the :class:`SramCornerSpec` for ``corner``."""
    return SRAM_CORNERS[normalize_corner(corner)]


def _coerce_grid(
    grid: Sequence[Sequence[float]],
    rows: int,
    cols: int,
    name: str,
) -> tuple[tuple[float, ...], ...]:
    out = tuple(tuple(float(v) for v in row) for row in grid)
    if len(out) != rows or any(len(row) != cols for row in out):
        raise ValueError(
            f"{name} must be a {rows}x{cols} table, got "
            f"{len(out)}x{len(out[0]) if out else 0}"
        )
    for row in out:
        for v in row:
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} contains non-positive or non-finite value {v!r}")
    return out


def _check_positive(value: float, name: str) -> float:
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return f


def _check_nonnegative(value: float, name: str) -> float:
    f = float(value)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value!r}")
    return f


@dataclass(frozen=True)
class SramCornerTiming:
    """Complete 2D NLDM timing + mode-conditional power record for one SRAM corner."""

    corner: str
    clk_q_rise: tuple[tuple[float, ...], ...]
    clk_q_fall: tuple[tuple[float, ...], ...]
    slew_rise: tuple[tuple[float, ...], ...]
    slew_fall: tuple[tuple[float, ...], ...]
    min_period_ps: float
    min_pulse_width_high_ps: float
    min_pulse_width_low_ps: float
    setup_ps: dict[str, float]
    hold_ps: dict[str, float]
    input_caps_ff: dict[str, float]
    max_capacitance_ff: float
    max_transition_ps: float
    leakage_nw: float
    mode_energy_pj: dict[str, float]
    dout_toggle_fj: float
    source: str = "estimate"
    provenance: dict[str, Any] = field(default_factory=dict)
    slews_ps: tuple[float, ...] = INDEX_SLEWS_PS
    loads_ff: tuple[float, ...] = INDEX_LOADS_FF
    mode_energy_slew_pj: dict[str, tuple[float, ...]] | None = None
    dout_toggle_load_fj: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        canon = normalize_corner(self.corner)
        object.__setattr__(self, "corner", canon)
        slews = tuple(float(s) for s in self.slews_ps)
        loads = tuple(float(c) for c in self.loads_ff)
        if len(slews) < 2 or any(slews[i] >= slews[i + 1] for i in range(len(slews) - 1)):
            raise ValueError(f"slews_ps must be strictly increasing, got {slews!r}")
        if len(loads) < 2 or any(loads[i] >= loads[i + 1] for i in range(len(loads) - 1)):
            raise ValueError(f"loads_ff must be strictly increasing, got {loads!r}")
        object.__setattr__(self, "slews_ps", slews)
        object.__setattr__(self, "loads_ff", loads)
        ns, nl = len(slews), len(loads)
        object.__setattr__(
            self, "clk_q_rise", _coerce_grid(self.clk_q_rise, ns, nl, "clk_q_rise")
        )
        object.__setattr__(
            self, "clk_q_fall", _coerce_grid(self.clk_q_fall, ns, nl, "clk_q_fall")
        )
        object.__setattr__(
            self, "slew_rise", _coerce_grid(self.slew_rise, ns, nl, "slew_rise")
        )
        object.__setattr__(
            self, "slew_fall", _coerce_grid(self.slew_fall, ns, nl, "slew_fall")
        )
        object.__setattr__(
            self, "min_period_ps", _check_positive(self.min_period_ps, "min_period_ps")
        )
        object.__setattr__(
            self,
            "min_pulse_width_high_ps",
            _check_positive(self.min_pulse_width_high_ps, "min_pulse_width_high_ps"),
        )
        object.__setattr__(
            self,
            "min_pulse_width_low_ps",
            _check_positive(self.min_pulse_width_low_ps, "min_pulse_width_low_ps"),
        )
        object.__setattr__(
            self,
            "max_capacitance_ff",
            _check_positive(self.max_capacitance_ff, "max_capacitance_ff"),
        )
        object.__setattr__(
            self,
            "max_transition_ps",
            _check_positive(self.max_transition_ps, "max_transition_ps"),
        )
        object.__setattr__(
            self, "leakage_nw", _check_nonnegative(self.leakage_nw, "leakage_nw")
        )
        object.__setattr__(
            self,
            "dout_toggle_fj",
            _check_nonnegative(self.dout_toggle_fj, "dout_toggle_fj"),
        )
        object.__setattr__(
            self,
            "setup_ps",
            {str(k): _check_nonnegative(v, f"setup_ps[{k}]") for k, v in self.setup_ps.items()},
        )
        object.__setattr__(
            self,
            "hold_ps",
            {str(k): _check_nonnegative(v, f"hold_ps[{k}]") for k, v in self.hold_ps.items()},
        )
        caps = {
            str(k): _check_positive(v, f"input_caps_ff[{k}]")
            for k, v in self.input_caps_ff.items()
        }
        if "CLK" not in caps:
            raise ValueError("input_caps_ff must include 'CLK'")
        object.__setattr__(self, "input_caps_ff", caps)
        energies = {
            str(k): _check_nonnegative(v, f"mode_energy_pj[{k}]")
            for k, v in self.mode_energy_pj.items()
        }
        object.__setattr__(self, "mode_energy_pj", energies)
        if self.mode_energy_slew_pj is not None:
            slew_map: dict[str, tuple[float, ...]] = {}
            for mode, vals in self.mode_energy_slew_pj.items():
                tup = tuple(_check_nonnegative(v, f"mode_energy_slew_pj[{mode}]") for v in vals)
                if len(tup) != ns:
                    raise ValueError(
                        f"mode_energy_slew_pj[{mode}] length {len(tup)} != {ns}"
                    )
                slew_map[str(mode)] = tup
            object.__setattr__(self, "mode_energy_slew_pj", slew_map)
        if self.dout_toggle_load_fj is not None:
            tup = tuple(
                _check_nonnegative(v, "dout_toggle_load_fj")
                for v in self.dout_toggle_load_fj
            )
            if len(tup) != nl:
                raise ValueError(f"dout_toggle_load_fj length {len(tup)} != {nl}")
            object.__setattr__(self, "dout_toggle_load_fj", tup)
        object.__setattr__(self, "provenance", dict(self.provenance))

    @property
    def nominal_clk_q_ps(self) -> float:
        """Worst rise/fall ``CLK -> DOUT`` delay at nominal ``(25 ps, 2.0 fF)`` index."""
        si = min(1, len(self.slews_ps) - 1)
        li = min(1, len(self.loads_ff) - 1)
        return max(self.clk_q_rise[si][li], self.clk_q_fall[si][li])

    @property
    def max_clk_q_ps(self) -> float:
        """Worst ``CLK -> DOUT`` delay across the entire 2D table."""
        return max(
            max(v for row in self.clk_q_rise for v in row),
            max(v for row in self.clk_q_fall for v in row),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        out: dict[str, Any] = {
            "corner": self.corner,
            "source": self.source,
            "slews_ps": list(self.slews_ps),
            "loads_ff": list(self.loads_ff),
            "clk_q_rise": [list(row) for row in self.clk_q_rise],
            "clk_q_fall": [list(row) for row in self.clk_q_fall],
            "slew_rise": [list(row) for row in self.slew_rise],
            "slew_fall": [list(row) for row in self.slew_fall],
            "min_period_ps": self.min_period_ps,
            "min_pulse_width_high_ps": self.min_pulse_width_high_ps,
            "min_pulse_width_low_ps": self.min_pulse_width_low_ps,
            "setup_ps": dict(self.setup_ps),
            "hold_ps": dict(self.hold_ps),
            "input_caps_ff": dict(self.input_caps_ff),
            "max_capacitance_ff": self.max_capacitance_ff,
            "max_transition_ps": self.max_transition_ps,
            "leakage_nw": self.leakage_nw,
            "mode_energy_pj": dict(self.mode_energy_pj),
            "dout_toggle_fj": self.dout_toggle_fj,
            "provenance": dict(self.provenance),
        }
        if self.mode_energy_slew_pj is not None:
            out["mode_energy_slew_pj"] = {
                k: list(v) for k, v in self.mode_energy_slew_pj.items()
            }
        if self.dout_toggle_load_fj is not None:
            out["dout_toggle_load_fj"] = list(self.dout_toggle_load_fj)
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        corner: str | None = None,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> SramCornerTiming:
        """Deserialize a corner entry from a JSON dictionary."""
        raw_corner = corner if corner is not None else data.get("corner")
        if raw_corner is None:
            raise ValueError("corner timing entry is missing 'corner'")
        prov = dict(extra_provenance or {})
        prov.update(data.get("provenance") or {})
        raw_mode_slew = data.get("mode_energy_slew_pj")
        mode_slew = (
            {str(k): tuple(float(x) for x in v) for k, v in raw_mode_slew.items()}
            if raw_mode_slew is not None
            else None
        )
        raw_dout_load = data.get("dout_toggle_load_fj")
        dout_load = (
            tuple(float(x) for x in raw_dout_load)
            if raw_dout_load is not None
            else None
        )
        return cls(
            corner=normalize_corner(str(raw_corner)),
            clk_q_rise=data["clk_q_rise"],
            clk_q_fall=data["clk_q_fall"],
            slew_rise=data["slew_rise"],
            slew_fall=data["slew_fall"],
            min_period_ps=float(data["min_period_ps"]),
            min_pulse_width_high_ps=float(data["min_pulse_width_high_ps"]),
            min_pulse_width_low_ps=float(data["min_pulse_width_low_ps"]),
            setup_ps={str(k): float(v) for k, v in data["setup_ps"].items()},
            hold_ps={str(k): float(v) for k, v in data["hold_ps"].items()},
            input_caps_ff={str(k): float(v) for k, v in data["input_caps_ff"].items()},
            max_capacitance_ff=float(data["max_capacitance_ff"]),
            max_transition_ps=float(data["max_transition_ps"]),
            leakage_nw=float(data["leakage_nw"]),
            mode_energy_pj={str(k): float(v) for k, v in data["mode_energy_pj"].items()},
            dout_toggle_fj=float(data["dout_toggle_fj"]),
            source=str(data.get("source", "spice")),
            provenance=prov,
            slews_ps=tuple(float(x) for x in data.get("slews_ps", INDEX_SLEWS_PS)),
            loads_ff=tuple(float(x) for x in data.get("loads_ff", INDEX_LOADS_FF)),
            mode_energy_slew_pj=mode_slew,
            dout_toggle_load_fj=dout_load,
        )


def _fmt_index(values: Sequence[float]) -> str:
    return ", ".join(f"{v:.1f}" if v == int(v) else f"{v:g}" for v in values)


def _bus_type(name: str, width: int) -> str:
    return (
        f"  type ({name}) {{\n"
        "    base_type : array;\n"
        "    data_type : bit;\n"
        f"    bit_width : {width};\n"
        f"    bit_from : {width - 1};\n"
        "    bit_to : 0;\n"
        "    downto : true;\n"
        "  }\n"
    )


def _scalar(kind: str, value: float, indent: str = "          ") -> str:
    return f'{indent}{kind} (scalar) {{ values ("{value:.2f}"); }}\n'


def _constraints(setup: float, hold: float, indent: str) -> str:
    out = ""
    for kind, value in (("setup_rising", setup), ("hold_rising", hold)):
        out += (
            f"{indent}timing() {{\n"
            f'{indent}  related_pin : "CLK";\n'
            f"{indent}  timing_type : {kind};\n"
            + _scalar("rise_constraint", value, indent + "  ")
            + _scalar("fall_constraint", value, indent + "  ")
            + f"{indent}}}\n"
        )
    return out


def _table_2d(
    kind: str,
    template: str,
    grid: Sequence[Sequence[float]],
    indent: str = "          ",
) -> str:
    rows = [
        f'{indent}  "{", ".join(f"{v:.2f}" for v in row)}"' for row in grid
    ]
    return (
        f"{indent}{kind} ({template}) {{\n"
        f"{indent}  values ( \\\n"
        + ", \\\n".join(rows)
        + f" \\\n{indent}  );\n"
        f"{indent}}}\n"
    )


def _power_table_1d(
    kind: str,
    template: str,
    values: Sequence[float],
    indent: str = "        ",
) -> str:
    row = ", ".join(f"{v:.4f}" for v in values)
    return f'{indent}{kind} ({template}) {{ values ("{row}"); }}\n'


def _require_class(mapping: Mapping[str, float], pin_class: str, field_name: str) -> float:
    if pin_class in mapping:
        return float(mapping[pin_class])
    if "default" in mapping:
        return float(mapping["default"])
    raise ValueError(f"missing {pin_class!r} in SramCornerTiming.{field_name}")


def render_sram_liberty(
    *,
    cell_name: str,
    family: Literal["sram6t", "sram6t_hd", "sram1r1w"],
    words: int,
    bits: int,
    address_bits: int,
    area_um2: float,
    timing: SramCornerTiming,
    comment: str | None = None,
) -> str:
    """Render an OpenSTA-clean 2D NLDM + mode-conditional power Liberty ``.lib``.

    Args:
        cell_name: Macro cell name (e.g. ``sram6t_512x64`` or ``sram1r1w_128x28``).
        family: ``"sram6t"`` (1RW) or ``"sram1r1w"`` (1R1W).
        words: Logical word depth of the macro.
        bits: Data word width of the macro.
        address_bits: Address bus width.
        area_um2: Macro footprint area in um^2.
        timing: Per-corner 2D NLDM timing and power model.
        comment: Optional extra banner description line.
    """
    if family not in FAMILY_MODES:
        raise ValueError(
            f"unsupported SRAM family {family!r}; expected 'sram6t', 'sram6t_hd', or 'sram1r1w'"
        )
    if words < 1 or bits < 1 or address_bits < 1:
        raise ValueError(f"invalid SRAM dimensions words={words}, bits={bits}, address_bits={address_bits}")
    area_val = _check_positive(area_um2, "area_um2")
    c = corner_spec(timing.corner)

    # Validate mode energies and input classes up front.
    modes = FAMILY_MODES[family]
    for mode_name, _ in modes:
        if mode_name not in timing.mode_energy_pj:
            raise ValueError(
                f"SramCornerTiming.mode_energy_pj for {family} missing mode {mode_name!r}"
            )
    for cls_name in FAMILY_INPUT_CLASSES[family]:
        _require_class(timing.setup_ps, cls_name, "setup_ps")
        _require_class(timing.hold_ps, cls_name, "hold_ps")
        _require_class(timing.input_caps_ff, cls_name, "input_caps_ff")

    family_label = (
        "ASAP7 6T 1:1:1 HD 1RW SRAM"
        if family == "sram6t_hd"
        else "ASAP7 6T 1RW SRAM"
        if family == "sram6t"
        else "ASAP7 8T 1R1W SRAM"
    )
    if timing.source == "spice":
        status = (
            "SIMULATED (BSIM-CMG 107 SPICE), NOT FOUNDRY SIGNOFF:\n"
            " * reduced-netlist transient characterization with estimated wire RC."
        )
    else:
        status = (
            "ESTIMATED, NOT CHARACTERIZED:\n"
            " * analytical shape-scaled 2D NLDM + power model anchored to BSIM-CMG 107\n"
            " * drawn-replica macro benches (chipforge_asap7.sram_liberty)."
        )
    extra_lines: list[str] = []
    if comment:
        extra_lines.append(f" * {comment}")
    for key in sorted(timing.provenance):
        val = timing.provenance[key]
        if val is not None:
            extra_lines.append(f" * {key}: {val}")
    extra_banner = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

    ns = len(timing.slews_ps)
    nl = len(timing.loads_ff)
    slew_idx = _fmt_index(timing.slews_ps)
    load_idx = _fmt_index(timing.loads_ff)
    delay_tpl = "sram_delay_3x4" if (ns, nl) == (3, 4) else f"sram_delay_{ns}x{nl}"
    clk_pwr_tpl = "sram_clk_power_1x3" if ns == 3 else f"sram_clk_power_1x{ns}"
    dout_pwr_tpl = "sram_dout_power_1x4" if nl == 4 else f"sram_dout_power_1x{nl}"

    # Mode-conditional CLK internal_power() blocks.
    # Energy unit is 1 V * 1 mA * 1 ps = 1 fJ, so pJ * 1000.0 = fJ.
    # Active accesses trigger on CLK rising (90% rise / 10% fall); idle splits 50/50.
    clk_power_blocks: list[str] = []
    for mode_name, when_expr in modes:
        if timing.mode_energy_slew_pj and mode_name in timing.mode_energy_slew_pj:
            per_slew_fj = tuple(e * 1000.0 for e in timing.mode_energy_slew_pj[mode_name])
        else:
            e_fj = timing.mode_energy_pj[mode_name] * 1000.0
            per_slew_fj = tuple(e_fj for _ in range(ns))
        rise_frac = 0.50 if mode_name == "idle" else 0.90
        fall_frac = 1.0 - rise_frac
        rise_vals = tuple(v * rise_frac for v in per_slew_fj)
        fall_vals = tuple(v * fall_frac for v in per_slew_fj)
        clk_power_blocks.append(
            "      internal_power() {\n"
            f'        when : "{when_expr}";\n'
            + _power_table_1d("rise_power", clk_pwr_tpl, rise_vals)
            + _power_table_1d("fall_power", clk_pwr_tpl, fall_vals)
            + "      }\n"
        )

    def input_pin(pin_name: str, pin_class: str, indent: str = "      ") -> str:
        cap = _require_class(timing.input_caps_ff, pin_class, "input_caps_ff")
        setup = _require_class(timing.setup_ps, pin_class, "setup_ps")
        hold = _require_class(timing.hold_ps, pin_class, "hold_ps")
        return (
            f"{indent}pin({pin_name}) {{\n"
            f"{indent}  direction : input;\n"
            f"{indent}  capacitance : {cap:.3f};\n"
            f"{_constraints(setup, hold, indent + '  ')}"
            f"{indent}}}\n"
        )

    def input_bus(base: str, bus_type_name: str, width: int) -> str:
        members = "".join(input_pin(f"{base}[{k}]", base, "      ") for k in range(width))
        return (
            f"    bus({base}) {{\n"
            f"      bus_type : {bus_type_name};\n"
            "      direction : input;\n"
            f"{members}"
            "    }\n"
        )

    dout_pwr_vals = (
        timing.dout_toggle_load_fj
        if timing.dout_toggle_load_fj is not None
        else tuple(timing.dout_toggle_fj for _ in range(nl))
    )
    dout_arc = (
        "        timing() {\n"
        '          related_pin : "CLK";\n'
        "          timing_type : rising_edge;\n"
        + _table_2d("cell_rise", delay_tpl, timing.clk_q_rise)
        + _table_2d("cell_fall", delay_tpl, timing.clk_q_fall)
        + _table_2d("rise_transition", delay_tpl, timing.slew_rise)
        + _table_2d("fall_transition", delay_tpl, timing.slew_fall)
        + "        }\n"
        "        internal_power() {\n"
        '          related_pin : "CLK";\n'
        + _power_table_1d("rise_power", dout_pwr_tpl, dout_pwr_vals, indent="          ")
        + _power_table_1d("fall_power", dout_pwr_tpl, dout_pwr_vals, indent="          ")
        + "        }\n"
    )
    dout_pins = "".join(
        f"      pin(DOUT[{i}]) {{\n"
        "        direction : output;\n"
        f"        max_capacitance : {timing.max_capacitance_ff:.3f};\n"
        f"        max_transition : {timing.max_transition_ps:.2f};\n"
        f"{dout_arc}"
        "      }\n"
        for i in range(bits)
    )

    if family in ("sram6t", "sram6t_hd"):
        scalar_inputs = "".join(input_pin(p, p, "    ") for p in ("CEB", "WEB"))
        bus_inputs = (
            input_bus("ADDR", f"SRAM_A_{address_bits}", address_bits)
            + input_bus("DIN", f"SRAM_D_{bits}", bits)
        )
    else:
        scalar_inputs = "".join(input_pin(p, p, "    ") for p in ("WEB", "REB"))
        bus_inputs = (
            input_bus("WADDR", f"SRAM_A_{address_bits}", address_bits)
            + input_bus("RADDR", f"SRAM_A_{address_bits}", address_bits)
            + input_bus("DIN", f"SRAM_D_{bits}", bits)
        )

    clk_cap = float(timing.input_caps_ff["CLK"])
    return (
        f"/* {cell_name}: {family_label} ({words}x{bits}), {c.short} corner ({c.library}).\n"
        f" * {status}{extra_banner}\n"
        " */\n"
        f"library({cell_name}_{c.library}) {{\n"
        "  technology (cmos);\n"
        "  delay_model : table_lookup;\n"
        '  time_unit : "1ps";\n'
        '  voltage_unit : "1V";\n'
        '  current_unit : "1mA";\n'
        '  pulling_resistance_unit : "1kohm";\n'
        '  leakage_power_unit : "1nW";\n'
        "  capacitive_load_unit (1, ff);\n"
        f"  nom_process : {c.process:g};\n"
        f"  nom_voltage : {c.voltage:g};\n"
        f"  nom_temperature : {c.temperature_c:g};\n"
        f"  operating_conditions (PVT_{c.short}) {{\n"
        f"    process : {c.process:g};\n"
        f"    voltage : {c.voltage:g};\n"
        f"    temperature : {c.temperature_c:g};\n"
        "  }\n"
        f"  default_operating_conditions : PVT_{c.short};\n"
        "  slew_upper_threshold_pct_fall : 80;\n"
        "  slew_lower_threshold_pct_fall : 20;\n"
        "  slew_upper_threshold_pct_rise : 80;\n"
        "  slew_lower_threshold_pct_rise : 20;\n"
        "  input_threshold_pct_fall : 50;\n"
        "  input_threshold_pct_rise : 50;\n"
        "  output_threshold_pct_fall : 50;\n"
        "  output_threshold_pct_rise : 50;\n"
        f"  lu_table_template ({delay_tpl}) {{\n"
        "    variable_1 : input_net_transition;\n"
        "    variable_2 : total_output_net_capacitance;\n"
        f'    index_1 ("{slew_idx}");\n'
        f'    index_2 ("{load_idx}");\n'
        "  }\n"
        f"  power_lut_template ({clk_pwr_tpl}) {{\n"
        "    variable_1 : input_transition_time;\n"
        f'    index_1 ("{slew_idx}");\n'
        "  }\n"
        f"  power_lut_template ({dout_pwr_tpl}) {{\n"
        "    variable_1 : total_output_net_capacitance;\n"
        f'    index_1 ("{load_idx}");\n'
        "  }\n"
        + _bus_type(f"SRAM_A_{address_bits}", address_bits)
        + _bus_type(f"SRAM_D_{bits}", bits)
        + f"  cell({cell_name}) {{\n"
        f"    area : {area_val:.4f};\n"
        "    dont_touch : true;\n"
        "    dont_use : true;\n"
        "    interface_timing : true;\n"
        f"    cell_leakage_power : {timing.leakage_nw:.3f};\n"
        "    pin(CLK) {\n"
        "      direction : input;\n"
        "      clock : true;\n"
        f"      capacitance : {clk_cap:.3f};\n"
        f"      min_period : {timing.min_period_ps:.2f};\n"
        f"      min_pulse_width_high : {timing.min_pulse_width_high_ps:.2f};\n"
        f"      min_pulse_width_low : {timing.min_pulse_width_low_ps:.2f};\n"
        + "".join(clk_power_blocks)
        + "    }\n"
        + scalar_inputs
        + bus_inputs
        + f"    bus(DOUT) {{\n"
        f"      bus_type : SRAM_D_{bits};\n"
        "      direction : output;\n"
        f"      max_capacitance : {timing.max_capacitance_ff:.3f};\n"
        f"      max_transition : {timing.max_transition_ps:.2f};\n"
        f"{dout_pins}"
        "    }\n"
        "  }\n"
        "}\n"
    )


def save_sram_timing_report(
    path: Path,
    *,
    cell_name: str,
    family: Literal["sram6t", "sram6t_hd", "sram1r1w"],
    words: int,
    bits: int,
    corners: Mapping[str, SramCornerTiming],
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write a ``chipforge_asap7.sram_timing.v1`` JSON report to ``path``."""
    if family not in FAMILY_MODES:
        raise ValueError(f"unsupported SRAM family {family!r}")
    if not corners:
        raise ValueError("corners must contain at least one corner timing entry")
    out_corners: dict[str, dict[str, Any]] = {}
    for raw_c, entry in corners.items():
        canon = normalize_corner(raw_c)
        if not isinstance(entry, SramCornerTiming):
            raise TypeError(f"corner {raw_c!r} must be an SramCornerTiming")
        if entry.corner != canon:
            raise ValueError(
                f"corner key {raw_c!r} ({canon}) disagrees with entry.corner={entry.corner!r}"
            )
        out_corners[canon] = entry.to_dict()
    payload = {
        "schema": TIMING_REPORT_SCHEMA,
        "cell_name": cell_name,
        "family": family,
        "words": int(words),
        "bits": int(bits),
        "provenance": dict(provenance or {}),
        "corners": out_corners,
    }
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return dst


def load_sram_timing_report(
    path: Path | str | Mapping[str, Any],
    expected_cell: str | None = None,
) -> dict[str, SramCornerTiming]:
    """Load a ``chipforge_asap7.sram_timing.v1`` timing report into ``{corner: SramCornerTiming}``.

    Accepts a JSON file path or an already-parsed mapping (including a direct
    ``{corner: SramCornerTiming}`` mapping).
    """
    report_sha: str | None = None
    if isinstance(path, (str, Path)):
        src = Path(path)
        raw_bytes = src.read_bytes()
        report_sha = sha256(raw_bytes).hexdigest()
        raw = json.loads(raw_bytes.decode("utf-8"))
    elif isinstance(path, Mapping):
        if path and all(isinstance(v, SramCornerTiming) for v in path.values()):
            return {normalize_corner(str(k)): v for k, v in path.items()}
        raw = path
    else:
        raise TypeError(f"timing_report must be a Path or mapping, got {type(path).__name__}")

    if not isinstance(raw, Mapping):
        raise TypeError("SRAM timing report must be a JSON object")
    schema = raw.get("schema")
    if schema != TIMING_REPORT_SCHEMA:
        raise ValueError(
            f"unexpected SRAM timing report schema {schema!r}; expected {TIMING_REPORT_SCHEMA!r}"
        )
    report_cell = raw.get("cell_name") or raw.get("top_cell")
    if expected_cell is not None and report_cell is not None and report_cell != expected_cell:
        raise ValueError(
            f"timing report cell mismatch: report is for {report_cell!r}, expected {expected_cell!r}"
        )
    corners_raw = raw.get("corners")
    if not isinstance(corners_raw, Mapping) or not corners_raw:
        raise ValueError("SRAM timing report has missing or empty 'corners' object")
    top_prov = dict(raw.get("provenance") or {})
    if report_sha is not None:
        top_prov.setdefault("report_sha256", report_sha)

    out: dict[str, SramCornerTiming] = {}
    for cname, entry in corners_raw.items():
        canon = normalize_corner(str(cname))
        if isinstance(entry, SramCornerTiming):
            out[canon] = entry
        elif isinstance(entry, Mapping):
            out[canon] = SramCornerTiming.from_dict(
                entry, corner=canon, extra_provenance=top_prov
            )
        else:
            raise TypeError(f"corner {cname!r} entry must be a JSON object")
    return out


def build_sram_manifest(
    *,
    top_cell: str,
    family: Literal["sram6t", "sram6t_hd", "sram1r1w"],
    words: int,
    bits: int,
    address_bits: int,
    wordlines: int,
    width_um: float,
    height_um: float,
    area_um2: float,
    timings: Mapping[str, SramCornerTiming],
    artifacts: Mapping[str, Any],
    timing_qualified: bool = False,
    report_sha256: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the ``manifest.json`` payload for an ASAP7 SRAM macro."""
    if family not in FAMILY_MODES:
        raise ValueError(f"unsupported SRAM family {family!r}")
    norm_timings = {normalize_corner(k): v for k, v in timings.items()}
    sources = {t.source for t in norm_timings.values()}
    if len(sources) == 1:
        overall_source = next(iter(sources))
    elif not sources:
        overall_source = "estimate"
    else:
        overall_source = "mixed"

    if report_sha256 is None:
        for t in norm_timings.values():
            sha = t.provenance.get("report_sha256")
            if isinstance(sha, str) and sha:
                report_sha256 = sha
                break

    timing_corners: dict[str, Any] = {}
    power_corners: dict[str, Any] = {}
    for c_key in ("tt", "ff", "ss"):
        if c_key not in norm_timings:
            continue
        t = norm_timings[c_key]
        c = SRAM_CORNERS[c_key]
        timing_corners[c_key] = {
            "library": f"{top_cell}_{c.library}",
            "source": t.source,
            "voltage_v": c.voltage,
            "temperature_c": c.temperature_c,
            "clk_q_nom_ps": round(t.nominal_clk_q_ps, 3),
            "clk_q_max_ps": round(t.max_clk_q_ps, 3),
            "min_period_ps": round(t.min_period_ps, 3),
            "min_pulse_width_high_ps": round(t.min_pulse_width_high_ps, 3),
            "min_pulse_width_low_ps": round(t.min_pulse_width_low_ps, 3),
            "setup_ps": {k: round(v, 3) for k, v in t.setup_ps.items()},
            "hold_ps": {k: round(v, 3) for k, v in t.hold_ps.items()},
            "input_caps_ff": {k: round(v, 4) for k, v in t.input_caps_ff.items()},
            "max_capacitance_ff": round(t.max_capacitance_ff, 3),
            "max_transition_ps": round(t.max_transition_ps, 3),
        }
        leak_uw = t.leakage_nw / 1000.0
        fmax_ghz = 1000.0 / t.min_period_ps
        read_mw = t.mode_energy_pj.get("read", 0.0) * fmax_ghz + leak_uw * 1e-3
        write_mw = t.mode_energy_pj.get("write", 0.0) * fmax_ghz + leak_uw * 1e-3
        pwr_entry: dict[str, Any] = {
            "source": t.source,
            "leakage_nw": round(t.leakage_nw, 3),
            "leakage_uw": round(leak_uw, 6),
            "mode_energy_pj": {k: round(v, 6) for k, v in t.mode_energy_pj.items()},
            "dout_toggle_fj": round(t.dout_toggle_fj, 4),
            "read_power_mw_at_fmax": round(read_mw, 4),
            "write_power_mw_at_fmax": round(write_mw, 4),
        }
        if "rw" in t.mode_energy_pj:
            rw_mw = t.mode_energy_pj["rw"] * fmax_ghz + leak_uw * 1e-3
            pwr_entry["rw_power_mw_at_fmax"] = round(rw_mw, 4)
        power_corners[c_key] = pwr_entry

    return {
        "schema": MANIFEST_SCHEMA,
        "platform": "asap7",
        "family": family,
        "ports": "1rw" if family in ("sram6t", "sram6t_hd") else "1r1w",
        "top_cell": top_cell,
        "words": int(words),
        "bits": int(bits),
        "address_bits": int(address_bits),
        "wordlines": int(wordlines),
        "width_um": round(float(width_um), 4),
        "height_um": round(float(height_um), 4),
        "area_um2": round(float(area_um2), 4),
        "timing_qualified": bool(timing_qualified),
        "timing": {
            "source": overall_source,
            "report_sha256": report_sha256,
            "corners": timing_corners,
        },
        "power": {
            "source": overall_source,
            "corners": power_corners,
        },
        "artifacts": dict(artifacts),
        **(dict(extra) if extra else {}),
    }


def write_sram_manifest(path: Path, manifest: Mapping[str, Any]) -> Path:
    """Write ``manifest`` as formatted JSON to ``path``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(manifest, indent=2) + "\n")
    return dst
