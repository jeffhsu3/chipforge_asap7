"""Resistance and lumped capacitance of the NOR ROM's signal wires."""

from collections.abc import Iterable

from ..layout.rules import CONTACT_SIZE, M4_WIDTH
from ..verification.stack import STACK_CONDUCTORS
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
OHM_PER_UM = {
    c.name: c.sheet_resistance_ohm * 1000 / _WIDTH_NM[c.name]
    for c in STACK_CONDUCTORS
    if c.name in _WIDTH_NM
}


def wire_rc(
    segments: Iterable[tuple[str, float]], ff_per_um: float = WIRE_FF_PER_UM
) -> tuple[float, float]:
    """Ohms and fF along consecutive (layer, length in um) segments."""
    ohms = ff = 0.0
    for layer, um in segments:
        ohms += OHM_PER_UM[layer] * um
        ff += ff_per_um * um
    return ohms, ff
