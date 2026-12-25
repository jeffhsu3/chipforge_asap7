"""Resistance and lumped capacitance of the NOR ROM's signal wires."""

from collections.abc import Iterable, Mapping

from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.stack import FITTED_CORNER, WIRE_CORNER, wire_ohm_per_um
from .rom_decoder import M5_WIDTH, M6_WIDTH

#: Nominal wire capacitance used by the macro timing bench, in fF/um.
WIRE_FF_PER_UM = 0.2

_WIDTH_NM = {
    "M2": CONTACT_SIZE,
    "M3": CONTACT_SIZE,
    "M4": M4_WIDTH,
    "M5": M5_WIDTH,
    "M6": M6_WIDTH,
}
OHM_PER_UM, FITTED_OHM_PER_UM = (
    {layer: wire_ohm_per_um(layer, nm, corner) for layer, nm in _WIDTH_NM.items()}
    for corner in (WIRE_CORNER, FITTED_CORNER)
)


def wire_rc(
    segments: Iterable[tuple[str, float]],
    ff_per_um: float = WIRE_FF_PER_UM,
    ohm_per_um: Mapping[str, float] = OHM_PER_UM,
) -> tuple[float, float]:
    """Ohms and fF along consecutive (layer, length in um) segments."""
    ohms = ff = 0.0
    for layer, um in segments:
        ohms += ohm_per_um[layer] * um
        ff += ff_per_um * um
    return ohms, ff


def clock_track_rc(
    um: float,
    strapped: bool,
    ff_per_um: Mapping[str, float] | float = WIRE_FF_PER_UM,
    ohm_per_um: Mapping[str, float] = OHM_PER_UM,
) -> tuple[float, float]:
    """Ohms and fF along `um` of a shift row's clock track: its M2, and the M4
    strap above it in parallel when `strapped` (`RomShiftRowSpec.clk_straps`).
    `ff_per_um` is one figure for every layer or one per layer."""
    layers = ("M2", "M4") if strapped else ("M2",)
    caps = [ff_per_um[x] if isinstance(ff_per_um, Mapping) else ff_per_um for x in layers]
    return um / sum(1 / ohm_per_um[x] for x in layers), um * sum(caps)
