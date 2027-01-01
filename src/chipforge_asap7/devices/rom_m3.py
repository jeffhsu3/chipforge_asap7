"""Resistance and capacitance changes over the widened parts of ROM routes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..verification.stack import FITTED_CORNER, WIRE_CORNER, wire_ohm_per_um

if TYPE_CHECKING:
    from .rom_bitcell import RomArraySpec
    from .rom_decoder import RomDecoderSpec
    from .rom_lane import RomLaneSpec

# Ratios from scripts/rom_m3_cap.py. Keep each model's narrow-wire calibration.
# A converged solve at the stack's published heights gives 1.31, 1.32 and 1.26.
WL_CAP_RATIO = 1.311
SAMPLE_CAP_RATIO = 1.590
ACK_CAP_RATIO = 1.412
R_DELTA, FITTED_R_DELTA = (
    wire_ohm_per_um("M3", 36, corner) - wire_ohm_per_um("M3", 18, corner)
    for corner in (WIRE_CORNER, FITTED_CORNER)
)


def wordline_um(array: RomArraySpec) -> float:
    """Length at 36 nm, excluding narrow end sections and strap landings."""
    return sum(hi - lo for lo, hi in array.wide_wordline_spans) / 1000


def sample_um(spec: RomDecoderSpec, lane: RomLaneSpec) -> float:
    return sum(hi - lo for lo, hi in spec.wide_sample_spans(lane)) / 1000


def prechn_um(spec: RomDecoderSpec, lane: RomLaneSpec) -> float:
    return sum(hi - lo for lo, hi in spec.wide_prechn_spans(lane)) / 1000


def ack_um(spec: RomDecoderSpec) -> float:
    if spec.sample_m3 == 18:
        return 0.0
    lo, hi = spec.wide_ack_span
    return max(0, hi - lo) / 1000
