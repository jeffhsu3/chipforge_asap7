"""Sizing for fixed SRAMVT layouts and measured bounds for paced RVT ROMs.

The sample opening and pulse width have different controls. Old manifests
retain their original bitline mapping, drivers and sample opening.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .rom_decoder import RomDecoderSpec


class IsolatedLayout(NamedTuple):
    mux: int
    ready: int
    done: int


# Physical words after packing and padding. The weak mux-one keeper competes
# too strongly with a dense, weak programmed bit on the longer mux-two bank.
ISOLATED_LAYOUTS = {
    (1536, 532): IsolatedLayout(1, 1416, 49),
    (3840, 276): IsolatedLayout(2, 1488, 3),
}


def isolated_layout(spec: RomDecoderSpec) -> IsolatedLayout | None:
    """The two paced, dual-bank isolation layouts, before choosing a mux."""
    array = spec.array
    if (
        spec.sequential
        and spec.ce_paced
        and array.bitcell.vt == "sram"
        and array.bitcell.fins == 1
        and array.strap_every == 64
        and spec.periph_vt == "rvt"
        and not spec.selective_precharge
    ):
        return ISOLATED_LAYOUTS.get((array.words, array.bits))
    return None


class _Layout(NamedTuple):
    original_done_delay: int
    done_delay: int
    inset_cpp: int
    predecoder_fingers: int
    ready_delay: int
    taper_sample: bool


_LAYOUTS = {
    480: _Layout(39, 39, 48, 14, 142, True),
    944: _Layout(25, 45, 50, 16, 256, True),
}

# Capture is one clock after a CE pulse. The dense walk spaces the reads
# two clocks apart, three across a carry, and asserts REWIND for one
# clock. The reader keeps running on CE-low cycles. Bounds include both
# roadmap and maximum wires (133 and 188 ohm/um on M1-M3). The provider asks
# for roadmap when its corner is typical, whose lighter wires have no walk
# (`stack.FITTED_CORNER`). Round the worst fixed-supply walk, weak
# post-rewind Q80 and 532-pin settling time up to 50 ps. See
# ChipForge scripts/synthesis/experiments/flux_replica/summary.py for the checks.
# The provider adds MEASURED_MARGIN once. Supply loss is separate.
WALK_CLOCK_PS = 2600
_CLK_Q_PS = {
    "rom_f1_480x532_s64_b2_k8_a3_np_e_s_q_c4_ft39_ce_cp_seq10_drv8_sd_r3"
    "_inset48_far_rd142_tg2_pins_sk_201c76bca697": (1700, 1300, 1100),
    "rom_f1_944x532_s64_b2_k8_a3_np_e_s_q_c4_ft45_ce_cp_seq10_drv8_sd_r3"
    "_inset50_far_rd256_tg2_pins_sk_6f7e0daf342b": (2550, 1850, 1500),
}


def measured_walks(
    spec: RomDecoderSpec, wire: str
) -> tuple[tuple[str, int, int, int], ...]:
    """Match only the exact placed layouts and wire models that were walked."""
    if (
        not spec.far_replica
        or not spec.seq_drive_fingers
        or wire not in ("maximum", "roadmap")
    ):
        return ()
    delays = _CLK_Q_PS.get(spec.macro_name)
    if delays is None:
        return ()
    return tuple(
        (corner, q, 2 * WALK_CLOCK_PS, 3 * WALK_CLOCK_PS)
        for corner, q in zip(("slow", "typical", "fast"), delays, strict=True)
    )


def _layout(spec: RomDecoderSpec) -> _Layout | None:
    array = spec.array
    if (
        spec.sequential
        and spec.ce_paced
        and array.bitcell.vt == "rvt"
        and spec.mux == 1
        and spec.banks == 2
        and array.bits == 532
        and array.bitcell.fins == 1
        and array.strap_every == 64
    ):
        return _LAYOUTS.get(array.words)
    return None


def size_sample_window(spec: RomDecoderSpec) -> RomDecoderSpec:
    """Keep the paced planner's historical window, including side-by-side.

    This belongs in the placement search. A raw spec or an older package
    must retain its original DONE chain and physical identity.
    """
    if spec.control_inset_cpp is None or spec.far_replica:
        return spec
    layout = _layout(spec)
    if (
        layout
        and spec.done_delay is not None
        and spec.done_delay < layout.original_done_delay
    ):
        return replace(spec, done_delay=layout.original_done_delay)
    return spec


def driver_layout(spec: RomDecoderSpec) -> _Layout | None:
    """Return the verified layout for the three larger inverters, if any."""
    array = spec.array
    layout = _layout(spec)
    if (
        layout is not None
        and spec.effective_periph_vt == array.bitcell.vt == "rvt"
        and array.wordline_m3 == 18
        and not spec.m5_mesh
        and spec.control_fingers == 4
        and spec.precharge_fingers is None
        and spec.stacked_timers
        and spec.done_delay in (layout.original_done_delay, layout.done_delay)
        and spec.shift_delay == 10
        and spec.predecoder_driver_fingers == layout.predecoder_fingers
    ):
        return layout
    return None


def size_candidate(spec: RomDecoderSpec) -> RomDecoderSpec:
    """Apply the drivers and matched replica only on the studied insets."""
    spec = size_sample_window(spec)
    layout = driver_layout(spec)
    if (
        layout is None
        or spec.far_replica
        or spec.control_inset_cpp not in ("auto", layout.inset_cpp)
    ):
        return spec
    sized = replace(
        spec,
        done_delay=layout.done_delay,
        seq_drive_fingers=8,
        skew_sense=True,
        far_replica=True,
        ready_delay=layout.ready_delay,
        taper_sample=layout.taper_sample,
    )
    return sized if sized.inset_cpp == layout.inset_cpp else spec
