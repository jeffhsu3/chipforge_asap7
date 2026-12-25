"""ASAP7 process stack used by the open KPEX/FasterCap flow.

The metals' and vias' heights from M1 up are the ASAP7 authors' (`STACK_CONDUCTORS`),
and ``asap7.itf`` beside this module has the same stack as an ITF, with the authors' own
dielectrics.  Resistances recovered from the released xACT3D standard-cell netlists are
marked ``released_xact``, the metals' ``asap7_authors``, ``industry_roadmap`` or
``roadmap_interpolation`` (`WIRE_OHM_PER_UM`).  The generated protobuf JSON
intentionally contains only fields understood by KPEX.
:func:`calibration_manifest` carries the provenance and uncertainty alongside it.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "FITTED_CORNER",
    "STACK_CONDUCTORS",
    "WIRE_CORNER",
    "WIRE_OHM_PER_UM",
    "Conductor",
    "calibration_manifest",
    "technology_definition",
    "wire_ohm_per_um",
    "write_kpex_technology",
]


@dataclass(frozen=True)
class Conductor:
    """One routed conductor in the open extraction stack (dimensions in um).

    ``sheet_resistance_ohm`` is per square as drawn, at the layer's minimum
    width: what a tool that divides a drawn length by a drawn width needs
    (`wire_ohm_per_um` for a wider wire).
    """

    name: str
    lvs_name: str
    gds_layer: int
    z_um: float
    thickness_um: float
    sheet_resistance_ohm: float
    provenance: str
    relative_uncertainty: float
    via_above: str | None = None
    via_gds_layer: int | None = None
    via_width_um: float | None = None
    via_resistance_ohm: float | None = None


#: Wire resistance at minimum width by wire corner, ohm/um.  ASAP7 was never made.
#: ``typical`` is what its authors published: 1.2, 0.77, 0.50 and 0.36 ohm/square on
#: M1-M3, M4-M5, M6-M7 and M8-M9, as in ``asap7.itf``.  ``maximum``, to sign off setup
#: on, is the industry roadmaps' copper for a real 7 nm process with its wires 10%
#: narrower and 10% thinner.  Both are the ASAP7 PEX corners of our lambdapdk fork, so
#: macros and place-and-route share one set of wires.  Sources:
#: github.com/jeffhsu3/lambdapdk, lambdapdk/asap7/base/pex/openroad/README.md.
#: ``roadmap`` is that copper at its drawn size: ``typical`` until 2026-12-25, and the
#: wires of the SPICE runs stored in this package (`FITTED_CORNER`).
WIRE_OHM_PER_UM = {
    "typical": {
        "M1": 66.7, "M2": 66.7, "M3": 66.7, "M4": 32.1, "M5": 32.1,
        "M6": 15.6, "M7": 15.6, "M8": 9.0, "M9": 9.0,
    },
    "roadmap": {
        "M1": 133.0, "M2": 133.0, "M3": 133.0, "M4": 56.0, "M5": 56.0,
        "M6": 24.0, "M7": 24.0, "M8": 13.3, "M9": 13.3,
    },
    "maximum": {
        "M1": 188.0, "M2": 188.0, "M3": 188.0, "M4": 77.0, "M5": 77.0,
        "M6": 32.0, "M7": 32.0, "M8": 17.7, "M9": 17.7,
    },
}  # fmt: skip
#: The wire corner this process uses.  The generators copy resistances into module
#: constants, so it is fixed at import: run a bench with ``ASAP7_WIRE_CORNER=maximum``.
WIRE_CORNER = os.environ.get("ASAP7_WIRE_CORNER", "typical")
if WIRE_CORNER not in WIRE_OHM_PER_UM:
    raise ValueError(f"ASAP7_WIRE_CORNER must be one of {sorted(WIRE_OHM_PER_UM)}, not {WIRE_CORNER!r}")
#: The wires of the stored SPICE runs, and so of all that is fitted to them: the Liberty
#: estimates and the NOR ROM's delay counts and ``PRECHN`` limit.  They predate
#: ``typical``'s present table.  Evaluated on lighter wires a fit would promise what no
#: run showed, and shorten a ROM's timers when ``maximum`` wires call for longer ones.
FITTED_CORNER = "roadmap" if WIRE_CORNER == "typical" else WIRE_CORNER


def _min_width_sheet_ohm(layer: str, width_um: float) -> float:
    return WIRE_OHM_PER_UM[WIRE_CORNER][layer] * width_um


def _wire_provenance(roadmap: str) -> str:
    return "asap7_authors" if WIRE_CORNER == "typical" else roadmap


# A metal is twice as thick as its minimum width, and the via above it is a tenth taller
# than the metal is thick, for the hard mask: table 3.1 of V. Vashishtha, "Predictive
# Process Design Kits for the 7 nm and 5 nm Technology Nodes", Arizona State University,
# 2019.  V0's height is not given.  It has V1's here, because the released netlists give
# both the same resistance on the same cut.  V4 to V8's resistance is an assumption, 1.4
# to 1.9 times the authors' 11.8, 8.2 and 6.3 ohm.
STACK_CONDUCTORS: tuple[Conductor, ...] = (
    Conductor(
        "Gate",
        "gate_con",
        7,
        0.100,
        0.056,
        7.14290,
        "released_xact",
        0.20,
        "gate_lig_link",
        16,
        0.020,
        0.1,
    ),
    Conductor(
        "Local",
        "local_con",
        16,
        0.157,
        0.048,
        8.33353,
        "released_xact",
        0.35,
        "v0_local",
        18,
        0.018,
        19.3796,
    ),
    Conductor(
        "M1",
        "m1",
        19,
        0.2446,
        0.036,
        _min_width_sheet_ohm("M1", 0.018),
        _wire_provenance("industry_roadmap"),
        0.45,
        "v1",
        21,
        0.018,
        19.5347,
    ),
    Conductor(
        "M2",
        "m2",
        20,
        0.3202,
        0.036,
        _min_width_sheet_ohm("M2", 0.018),
        _wire_provenance("industry_roadmap"),
        0.45,
        "v2",
        25,
        0.018,
        19.5347,
    ),
    Conductor(
        "M3",
        "m3",
        30,
        0.3958,
        0.036,
        _min_width_sheet_ohm("M3", 0.018),
        _wire_provenance("industry_roadmap"),
        0.45,
        "v3",
        35,
        0.018,
        19.5347,
    ),
    Conductor(
        "M4",
        "m4",
        40,
        0.4714,
        0.048,
        _min_width_sheet_ohm("M4", 0.024),
        _wire_provenance("roadmap_interpolation"),
        0.40,
        "v4",
        45,
        0.024,
        17.0,
    ),
    Conductor(
        "M5",
        "m5",
        50,
        0.5722,
        0.048,
        _min_width_sheet_ohm("M5", 0.024),
        _wire_provenance("roadmap_interpolation"),
        0.40,
        "v5",
        55,
        0.024,
        17.0,
    ),
    Conductor(
        "M6",
        "m6",
        60,
        0.6730,
        0.064,
        _min_width_sheet_ohm("M6", 0.032),
        _wire_provenance("roadmap_interpolation"),
        0.45,
        "v6",
        65,
        0.032,
        14.0,
    ),
    Conductor(
        "M7",
        "m7",
        70,
        0.8074,
        0.064,
        _min_width_sheet_ohm("M7", 0.032),
        _wire_provenance("roadmap_interpolation"),
        0.45,
        "v7",
        75,
        0.032,
        14.0,
    ),
    Conductor(
        "M8",
        "m8",
        80,
        0.9418,
        0.080,
        _min_width_sheet_ohm("M8", 0.040),
        _wire_provenance("industry_roadmap"),
        0.50,
        "v8",
        85,
        0.040,
        12.0,
    ),
    Conductor(
        "M9",
        "m9",
        90,
        1.1098,
        0.080,
        _min_width_sheet_ohm("M9", 0.040),
        _wire_provenance("industry_roadmap"),
        0.50,
    ),
)


def _copper_ohm_per_um(width_nm: float, thickness_nm: float) -> float:
    """A drawn line's resistance from thin copper's resistivity.

    Fuchs-Sondheimer and Mayadas-Shatzkes: 2 nm of barrier on the sides and the floor,
    diffuse surfaces, grains as large as the copper's smaller side and a grain boundary
    reflection of 0.25.  It gives 133 ohm/um at 18 x 36 nm and 12.6 at 40 x 80 nm,
    where the roadmaps have 133 and 13.3.
    """
    width, height = width_nm - 4.0, thickness_nm - 2.0
    bulk, free_path, reflection = 16.8, 39.0, 0.25  # ohm nm, nm, -
    a = free_path / min(width, height) * reflection / (1 - reflection)
    grains = 1 / (3 * (1 / 3 - a / 2 + a**2 - a**3 * math.log(1 + 1 / a)))
    surfaces = 3 / 8 * free_path * (1 / width + 1 / height)
    return bulk * (grains + surfaces) / (width * height) * 1000


def wire_ohm_per_um(layer: str, width_nm: float, corner: str = WIRE_CORNER) -> float:
    """A wire's resistance by its drawn width.

    `WIRE_OHM_PER_UM` at minimum width.  ``typical`` has the authors' sheet resistance at
    every width.  The roadmaps' copper falls as thin copper does: faster than the width,
    since the barrier's share and the scattering fall too.  A ``maximum`` wire of any
    width is a tenth of the layer's minimum width narrower.
    """
    conductor = next(c for c in STACK_CONDUCTORS if c.name == layer)
    minimum, thickness = conductor.thickness_um * 500, conductor.thickness_um * 1000  # 2:1
    if corner == "typical":
        return WIRE_OHM_PER_UM[corner][layer] * minimum / width_nm
    lost, thin = (0.1 * minimum, 0.9) if corner == "maximum" else (0.0, 1.0)
    drawn, least = (_copper_ohm_per_um(w - lost, thin * thickness) for w in (width_nm, minimum))
    return WIRE_OHM_PER_UM[corner][layer] * drawn / least


def _pair(layer: int, datatype: int = 0) -> dict[str, int]:
    result = {"layer": layer}
    if datatype:
        result["datatype"] = datatype
    return result


def _layer(
    name: str,
    purpose: str,
    pair: tuple[int, int],
    *,
    labels: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "purpose": purpose,
        "name": name,
        "description": f"ASAP7 {name}",
        "drw_gds_pair": _pair(*pair),
    }
    if labels:
        # Public ASAP7 cells place pin text on datatype 251 and do not carry a
        # separate pin polygon.  The containing drawing polygon is the pin.
        result["pin_gds_pair"] = _pair(*pair)
        result["label_gds_pair"] = _pair(pair[0], 251)
    return result


def _computed(
    lvs_name: str,
    canonical: str,
    purpose: str,
    pair: tuple[int, int],
    *,
    kind: str = "KIND_REGULAR",
) -> dict[str, Any]:
    return {
        "kind": kind,
        "layer_info": {
            "purpose": purpose,
            "name": lvs_name,
            "description": f"ASAP7 LVS layer {lvs_name}",
            "drw_gds_pair": _pair(*pair),
        },
        "original_layer_name": canonical,
    }


def technology_definition() -> dict[str, Any]:
    """Build a KPEX ``Technology`` protobuf JSON-compatible dictionary."""

    synthetic = {
        "PWell": (100, 100),
        "nSD": (11, 112),
        "pSD": (11, 113),
        "SDT_N": (88, 112),
        "SDT_P": (88, 113),
        "Gate": (7, 100),
        "GateLIG": (16, 101),
        "Local": (16, 100),
        "V0": (18, 100),
    }

    layers = [
        _layer("PWell", "PURPOSE_PWELL", synthetic["PWell"]),
        _layer("NWell", "PURPOSE_NWELL", (1, 0)),
        _layer("nSD", "PURPOSE_N_IMPLANT", synthetic["nSD"]),
        _layer("pSD", "PURPOSE_P_IMPLANT", synthetic["pSD"]),
        _layer("SDT_N", "PURPOSE_CONTACT", synthetic["SDT_N"]),
        _layer("SDT_P", "PURPOSE_CONTACT", synthetic["SDT_P"]),
        _layer("Gate", "PURPOSE_METAL", synthetic["Gate"]),
        _layer("GATE_LIG_LINK", "PURPOSE_VIA", synthetic["GateLIG"]),
        _layer("Local", "PURPOSE_METAL", synthetic["Local"]),
        _layer("V0", "PURPOSE_VIA", synthetic["V0"]),
    ]
    for conductor in STACK_CONDUCTORS[2:]:
        layers.append(
            _layer(
                conductor.name,
                "PURPOSE_METAL",
                (conductor.gds_layer, 0),
                labels=True,
            )
        )
        if conductor.via_above and conductor.via_gds_layer is not None:
            via_number = conductor.via_above.upper()
            layers.append(
                _layer(via_number, "PURPOSE_VIA", (conductor.via_gds_layer, 0))
            )

    computed = [
        _computed("pwell", "PWell", "PURPOSE_PWELL", synthetic["PWell"]),
        _computed("nwell", "NWell", "PURPOSE_NWELL", (1, 0)),
        _computed("nsd", "nSD", "PURPOSE_N_IMPLANT", synthetic["nSD"]),
        _computed("psd", "pSD", "PURPOSE_P_IMPLANT", synthetic["pSD"]),
        _computed("sdt_n", "SDT_N", "PURPOSE_CONTACT", synthetic["SDT_N"]),
        _computed("sdt_p", "SDT_P", "PURPOSE_CONTACT", synthetic["SDT_P"]),
        _computed("gate_con", "Gate", "PURPOSE_METAL", synthetic["Gate"]),
        _computed(
            "gate_lig_link",
            "GATE_LIG_LINK",
            "PURPOSE_VIA",
            synthetic["GateLIG"],
        ),
        _computed("local_con", "Local", "PURPOSE_METAL", synthetic["Local"]),
        _computed("v0_local", "V0", "PURPOSE_VIA", synthetic["V0"]),
    ]
    for conductor in STACK_CONDUCTORS[2:]:
        computed.append(
            _computed(
                conductor.lvs_name,
                conductor.name,
                "PURPOSE_METAL",
                (conductor.gds_layer, 0),
            )
        )
        computed.append(
            _computed(
                f"{conductor.lvs_name}_text",
                conductor.name,
                "PURPOSE_METAL",
                (conductor.gds_layer, 251),
                kind="KIND_LABEL",
            )
        )
        if conductor.via_above and conductor.via_gds_layer is not None:
            computed.append(
                _computed(
                    conductor.via_above,
                    conductor.via_above.upper(),
                    "PURPOSE_VIA",
                    (conductor.via_gds_layer, 0),
                )
            )

    process_layers: list[dict[str, Any]] = [
        {
            "name": "VSUBS",
            "layer_type": "LAYER_TYPE_SUBSTRATE",
            "substrate_layer": {"height": 0.0, "thickness": 0.1, "reference": "fox"},
        },
        {
            "name": "NWell",
            "layer_type": "LAYER_TYPE_NWELL",
            "nwell_layer": {"reference": "fox"},
        },
        {
            "name": "nSD",
            "layer_type": "LAYER_TYPE_DIFFUSION",
            "diffusion_layer": {
                "reference": "fox",
                "contact_above": {
                    "name": "sdt_n",
                    "layer_below": "nsd",
                    "metal_above": "local_con",
                    "thickness": 0.008,
                    "width": 0.024,
                    "spacing": 0.005,
                },
            },
        },
        {
            "name": "pSD",
            "layer_type": "LAYER_TYPE_DIFFUSION",
            "diffusion_layer": {
                "reference": "fox",
                "contact_above": {
                    "name": "sdt_p",
                    "layer_below": "psd",
                    "metal_above": "local_con",
                    "thickness": 0.008,
                    "width": 0.024,
                    "spacing": 0.005,
                },
            },
        },
        {
            "name": "fox",
            "layer_type": "LAYER_TYPE_FIELD_OXIDE",
            "field_oxide_layer": {"dielectric_k": 3.9},
        },
    ]
    for index, conductor in enumerate(STACK_CONDUCTORS):
        metal: dict[str, Any] = {
            "z": conductor.z_um,
            "thickness": conductor.thickness_um,
        }
        if conductor.via_above:
            next_conductor = STACK_CONDUCTORS[index + 1]
            metal["contact_above"] = {
                "name": conductor.via_above,
                "layer_below": conductor.lvs_name,
                "metal_above": next_conductor.lvs_name,
                "thickness": next_conductor.z_um
                - conductor.z_um
                - conductor.thickness_um,
                "width": conductor.via_width_um,
                "spacing": conductor.via_width_um,
            }
        process_layers.append(
            {
                "name": conductor.name,
                "layer_type": "LAYER_TYPE_METAL",
                "metal_layer": metal,
            }
        )
        process_layers.append(
            {
                "name": f"ild_{conductor.name.lower()}",
                "layer_type": "LAYER_TYPE_SIMPLE_DIELECTRIC",
                "simple_dielectric_layer": {
                    # The authors give 2.9 and a thin hard mask.  2.7 is what the
                    # released netlists' M2-to-M2 coupling needs at drawn widths.
                    "dielectric_k": 3.9 if conductor.name in {"Gate", "Local"} else 2.7,
                    "reference": "fox" if conductor.name == "Gate" else conductor.name,
                },
            }
        )

    resistance_layers = [
        {
            "layer_name": conductor.name,
            # KPEX protobuf unit is milliohm/square.
            "resistance": conductor.sheet_resistance_ohm * 1000,
        }
        for conductor in STACK_CONDUCTORS
    ]
    via_resistances = [
        {
            "via_name": "V0"
            if conductor.via_above == "v0_local"
            else conductor.via_above.upper(),
            "resistance": conductor.via_resistance_ohm * 1000,
        }
        for conductor in STACK_CONDUCTORS
        if conductor.via_above and conductor.via_resistance_ohm is not None
    ]

    return {
        "name": "asap7-open-calibrated",
        "layers": layers,
        "lvs_computed_layers": computed,
        "process_stack": {"layers": process_layers},
        "process_parasitics": {
            "side_halo": 0.25,
            "resistance": {
                "layers": resistance_layers,
                "contacts": [
                    {
                        "contact_name": "sdt_n",
                        "device_layer_name": "nsd",
                        "layer_above": "local_con",
                        "resistance": 1000.0,
                    },
                    {
                        "contact_name": "sdt_p",
                        "device_layer_name": "psd",
                        "layer_above": "local_con",
                        "resistance": 1000.0,
                    },
                ],
                "vias": via_resistances,
            },
        },
    }


def calibration_manifest() -> dict[str, Any]:
    """Return machine-readable provenance and uncertainty for the stack."""

    return {
        "status": "research-grade_not_signoff",
        "reference_corner": "ASAP7 typical_27, nominal 25 C, circuit 27 C",
        "released_reference_cell": "INVxp33_ASAP7_75t_R",
        "conductors": [asdict(conductor) for conductor in STACK_CONDUCTORS],
        "dielectric": {
            "field_oxide_k": 3.9,
            "local_ild_k": 3.9,
            "beol_ild_k": 2.7,
            "provenance": "assumption_calibrated_to_released_xact",
            "relative_uncertainty": 0.35,
        },
        "limitations": [
            "No public ASAP7 Calibre LVS/xACT rule deck is redistributed.",
            "Local combines GATE, LIG, and LISD into one distributed-R sheet.",
            "Diffusion resistance is represented at the terminal/contact boundary.",
            "V0's height, V4-V8's resistance and the dielectrics below M1 are assumptions.",
            "FasterCap models Manhattan 3-D conductors; FinFET device-internal capacitance remains in BSIM-CMG.",
        ],
    }


def write_kpex_technology(path: str | Path) -> Path:
    """Materialize the generated KPEX protobuf JSON and validate when possible."""

    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(technology_definition(), indent=2) + "\n")
    try:
        from klayout_pex.tech_info import TechInfo

        TechInfo.parse_tech_def(str(output))
    except ImportError:
        pass
    return output
