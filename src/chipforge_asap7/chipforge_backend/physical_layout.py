"""ASAP7 compute-die layout target for ChipForge's digital ASIC compiler."""


def layout_target():
    from siliconcompiler.targets import asap7_demo

    from chipforge.physical_layout import LayoutTarget

    return LayoutTarget(
        name="asap7",
        configure=asap7_demo,
        sdc_units_per_ns=1000,
        sdc_units_per_ff=1,
        clock_period_ns=5,
        core_margin_um=2,
        hold_buffer_percent=60,
    )
