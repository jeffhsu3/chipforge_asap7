"""DRC and LVS of every BROM cell the compiler emits, on one shared matrix.

The macro options compose, so a few macros cover them all: each fin count,
both way counts, rvt and lvt, all three interfaces (external phases, clocked,
self-timed), the keeper, the registered output and both sizings. Each case is
named for what it combines, so a failure still points at the options in play.
"""

import gdspy
import pytest

from chipforge_asap7.brom import (
    BromSpec,
    build_macro,
    build_periphery,
    cgen_circuit,
    clocked_macro_circuit,
    controller_circuit,
    decoder_circuit,
    macro_circuit,
    output_circuit,
    self_timed_macro_circuit,
    size_control_distribution,
    size_wire_rc_distribution,
)
from chipforge_asap7.brom.output_register import output_register_circuit


def macro(make, spec, sizing=None):
    def build():
        c = make(spec, [(i * 3 + 1) % (1 << spec.bits) for i in range(spec.depth)])
        return sizing(c) if sizing else c

    return build


CELLS = {
    # Standalone cells the CLI writes beside the macro.
    "output": output_circuit,
    "cgen": cgen_circuit,
    "decoder-12x1": lambda: decoder_circuit(BromSpec(12, 1)),
    "controller-f1": lambda: controller_circuit(fins=1),
    "output-register": lambda: output_register_circuit(bits=2),
    # Macros.
    "phases-4x2": macro(macro_circuit, BromSpec(4, 2)),
    "phases-12x1-f3": macro(macro_circuit, BromSpec(12, 1, fins=3)),
    "phases-16x3-m4-f1-lvt": macro(
        macro_circuit, BromSpec(16, 3, ways=4, fins=1, vt="lvt")
    ),
    "phases-16x4-m2": macro(macro_circuit, BromSpec(16, 4, ways=2, fins=2)),
    "selftimed-32x4-m2-b2-registered": macro(
        self_timed_macro_circuit,
        BromSpec(32, 4, ways=2, banks=2, fins=2, registered_output=True),
    ),
    "selftimed-64x4-m8-registered-autosize": macro(
        self_timed_macro_circuit,
        BromSpec(64, 4, ways=8, banks=1, fins=2, registered_output=True, auto_size=True),
    ),
    "selftimed-64x4-m8-b2-registered": macro(
        self_timed_macro_circuit,
        BromSpec(64, 4, ways=8, banks=2, fins=2, registered_output=True),
    ),
    "clocked-16x1-m4-f3-registered-sized": macro(
        clocked_macro_circuit,
        BromSpec(16, 1, ways=4, fins=3, registered_output=True),
        size_control_distribution,
    ),
    "selftimed-8x1-f1-keeper4-sized": macro(
        self_timed_macro_circuit,
        BromSpec(8, 1, fins=1, keeper_fins=1, keeper_stack=4),
        size_control_distribution,
    ),
    "selftimed-16x1-m4-f3-keeper-registered-wirerc": macro(
        self_timed_macro_circuit,
        BromSpec(
            16, 1, ways=4, fins=3, keeper_fins=2, keeper_stack=1, registered_output=True
        ),
        size_wire_rc_distribution,
    ),
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if "wirerc" in name else name
        for name in CELLS
    ],
)
def test_drc_and_lvs(name, tmp_path, asap7_drc, require_klayout):
    from chipforge_asap7.verification.lvs import run_lvs
    from chipforge_asap7.verification.lvs_report import summarize_lvsdb

    c = CELLS[name]()
    if "sized" in name or "wirerc" in name:
        assert c.distribution["nets"], "sizing inserted no buffers"
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = (build_macro if c.array is not None else build_periphery)(c, lib=lib)
    if c.replica is not None:
        assert len(top.references) >= 4  # dense bank, central lanes and selector halves
    assert asap7_drc(lib, top, tag=top.name) == []
    gds, ref = tmp_path / "dut.gds", tmp_path / "dut.spice"
    lib.write_gds(str(gds))
    ref.write_text(c.lvs_reference())
    result = run_lvs(
        gds,
        ref,
        tmp_path / "lvs",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert result.matched, result.log.read_text()
    assert not any(
        r["renamed_pins"] for r in summarize_lvsdb(result.report)["circuits"]
    )
    pins = {
        line.removeprefix("* pin ").strip()
        for line in result.extracted_netlist.read_text().splitlines()
        if line.startswith("* pin ")
    }
    assert pins == set(c.pins)


def test_flat_lvs_negative_controls(tmp_path, require_klayout):
    """Negative controls: mutated ROM bit, swapped signal net, or missing transistor
    in the reference CDL MUST fail flat KLayout LVS (mirroring test_rom_macro_lvs.py)."""
    from chipforge_asap7.verification.lvs import run_lvs

    spec = BromSpec(16, 4, ways=2, fins=2, registered_output=True)
    words = [(i * 5 + 3) & 0xF for i in range(spec.depth)]
    c = self_timed_macro_circuit(spec, words)
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    top = build_macro(c, lib=lib)
    gds = tmp_path / "dut.gds"
    lib.write_gds(str(gds))

    good_cdl = c.lvs_reference()
    good_ref = tmp_path / "good.spice"
    good_ref.write_text(good_cdl)
    good = run_lvs(
        gds,
        good_ref,
        tmp_path / "lvs_good",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert good.matched, good.log.read_text()

    # 1. Single-bit programming mismatch in reference CDL must fail flat LVS.
    bad_words = list(words)
    bad_words[0] ^= 0b0001
    c_bad_bit = self_timed_macro_circuit(spec, bad_words)
    bad_bit_cdl = c_bad_bit.lvs_reference().replace(c_bad_bit.name, c.name)
    assert bad_bit_cdl != good_cdl
    ref_bit = tmp_path / "bad_bit.spice"
    ref_bit.write_text(bad_bit_cdl)
    res_bit = run_lvs(
        gds,
        ref_bit,
        tmp_path / "lvs_bad_bit",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert not res_bit.matched, "mutated programmed bit must fail flat LVS"

    # 2. Swapped bitline net between readout columns in reference CDL must fail flat LVS.
    lines = good_cdl.splitlines()
    swapped_lines: list[str] = []
    swapped = False
    for line in lines:
        tokens = line.split()
        if (
            not swapped
            and tokens
            and tokens[0].startswith("M")
            and "BL<0>" in tokens[1:5]
        ):
            new_tokens = [
                "BL<1>" if (idx in (1, 2, 3, 4) and tok == "BL<0>") else tok
                for idx, tok in enumerate(tokens)
            ]
            swapped_lines.append(" ".join(new_tokens))
            swapped = True
        else:
            swapped_lines.append(line)
    assert swapped
    ref_swap = tmp_path / "bad_swap.spice"
    ref_swap.write_text("\n".join(swapped_lines) + "\n")
    res_swap = run_lvs(
        gds,
        ref_swap,
        tmp_path / "lvs_bad_swap",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert not res_swap.matched, "swapped bitline connection must fail flat LVS"

    # 3. Missing transistor in reference CDL must fail flat LVS.
    dropped_lines: list[str] = []
    dropped = False
    for line in lines:
        if not dropped and line.startswith("M"):
            dropped = True
            continue
        dropped_lines.append(line)
    assert dropped
    ref_drop = tmp_path / "bad_drop.spice"
    ref_drop.write_text("\n".join(dropped_lines) + "\n")
    res_drop = run_lvs(
        gds,
        ref_drop,
        tmp_path / "lvs_bad_drop",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert not res_drop.matched, "dropped transistor in CDL must fail flat LVS"
