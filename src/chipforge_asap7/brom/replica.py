"""Loaded selector replica and internal completion feedback for BROM.

The replica is a one-column selector strip as tall as the array, not a
fixed-time behavioral source: the observed bitline RBL keeps a data bitline's
length and its selector and isolation gates in every block. The candidate's
other gates are bank cells (`LOAD_GATES` dummy gates each), so the strip has
no dummy columns, grounded isolation gates or unused selector positions.
Guard stages provide explicit transistor delay; their adequacy still requires
transient checks and, for physical timing, extracted interconnect qualification.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .circuit import Circuit, ReplicaInstance, SelectorInstance
from .compiler import BromSpec, add_mux2, add_mux8, add_readout
from .controller import clocked_macro_circuit
from .sample_distribution import add_sample_receivers
from .selector import mid_tap_blocks

#: Dummy candidate gates per bank cell.
LOAD_GATES = 8


@dataclass(frozen=True)
class ReplicaSpec:
    guard_pairs: int = 4
    extra_blocks: int = 1
    #: Output latches each SAMPLE receiver drives; see `add_sample_receivers`.
    share: int = 1

    def __post_init__(self):
        for name in ("guard_pairs", "extra_blocks", "share"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


def add_replica(c: Circuit, spec: BromSpec, replica: ReplicaSpec) -> None:
    if c.array is None or c.replica is not None:
        raise ValueError(
            "replica requires a macro with one unreplicated selector array"
        )
    blocks = spec.replica_blocks + replica.extra_blocks
    mid_tap_blocks(blocks, block_height=c.array.plan.height)
    last = blocks - 1
    # One observed bitline, the full array height plus extra blocks: a
    # one-column selector strip whose every block keeps a real selector and
    # isolation gate on RBL, as a data bitline has. Only the selector in the
    # last block is live, on the replica candidate.
    mapping = tuple((15 if b == last else 0,) for b in range(blocks))
    candidate = f"RC<{last},15>"
    aliases = {f"C<{b},{k}>": "VSS" for b in range(blocks) for k in range(16)}
    aliases[f"C<{last},15>"] = candidate
    aliases["BL<0>"] = "RBL"
    aliases["VSS"] = "VSS"

    def gate(kind, *nets):
        start = len(c.devices)
        getattr(c, kind)(*nets)
        c.group_since(f"replica_{start}", start)

    def delay(source, output, pairs):
        for stage in range(pairs):
            target = output if stage == pairs - 1 else c.node()
            gate("buffer", source, target)
            source = target

    # Match EVAL & PRECHN -> (bank select ->) block SEL -> candidate,
    # including the full sixteen-AND SEL load. Only candidate 15 has gates.
    sz = getattr(c, "brom_sizing", None) if spec.auto_size else None
    evaluate, sel = c.node(), c.node()
    if spec.banks == 2:
        eval_raw = c.node()
        gate("and2", "EVAL", "PRECHN", eval_raw)
        eval_bank = c.node()
        start = len(c.devices)
        c.and2(eval_raw, "VDD", eval_bank)
        c.group_since("replica_eval_bank", start)
        evaluate = eval_bank
    else:
        eval_bank = None
        gate("and2", "EVAL", "PRECHN", evaluate)
    gate("and2", "VDD", evaluate, sel)
    for k in range(16):
        if k == 15 and sz is not None and (
            sz.replica_cgen_p_fins > spec.fins or sz.replica_cgen_n_fins > spec.fins
        ):
            from .sizing import add_sized_inv

            mid_rc = c.node()
            start = len(c.devices)
            c.nand("VDD", sel, mid_rc)
            c.group_since(f"replica_{start}", start)
            add_sized_inv(
                c,
                mid_rc,
                f"RC<{last},15>",
                max(sz.replica_cgen_p_fins, sz.replica_cgen_n_fins),
                "replica_rc15_drv",
                p_fins=sz.replica_cgen_p_fins,
                n_fins=sz.replica_cgen_n_fins,
            )
        else:
            gate("and2", "VDD" if k == 15 else "VSS", sel, f"RC<{last},{k}>")
    devices = set()
    for b, (k,) in enumerate(mapping):
        c.fet(False, "RBL", aliases[f"C<{b},{k}>"], "VSS")
        devices.add(c.devices[-1].name)
        c.fet(False, "RBL", "VSS", "VSS")
        devices.add(c.devices[-1].name)
    # The candidate carries as many selector gates as a real candidate can
    # in one half: the observed one above, and half_columns - 1 dummy gates.
    # A dummy is a selector-sized gate with drain and source on VSS, so on
    # a high candidate its channel inverts: at least the gate charge of a
    # real selector discharging a bitline. They are bank cells, not array
    # positions, so no grounded isolation gate or unused position remains.
    dummies = spec.half_columns - 1
    for i in range(0, dummies, LOAD_GATES):
        start = len(c.devices)
        for _ in range(min(LOAD_GATES, dummies - i)):
            c.fet(False, "VSS", candidate, "VSS")
        group = f"replica_candidate_load_{i // LOAD_GATES}"
        c.group_since(group, start)
        # One dense cell: the gates share VSS diffusion between them.
        c.logic_units.append(("replica_candidate_load", c.placement_groups[-1][1]))
    start = len(c.devices)
    ro_prech = sz.prech_fins if sz is not None else None
    ro_sp = sz.sense_p_fins if sz is not None else None
    ro_sn = sz.sense_n_fins if sz is not None else None
    if spec.banks == 2:
        c.fet(True, "RBL", "PRECHN", "VDD", fins=ro_prech)
        if ro_sp is None and ro_sn is None:
            c.nand("RBL", "VDD", "RDOUT")
        else:
            rmid = c.node()
            c.fet(False, "RDOUT", "RBL", rmid, fins=ro_sn)
            c.fet(False, rmid, "VDD", "VSS", fins=ro_sn)
            c.fet(True, "RDOUT", "RBL", "VDD", fins=ro_sp)
            c.fet(True, "RDOUT", "VDD", "VDD", fins=ro_sp)
        source = "VDD"
        for stage in range(spec.keeper_stack if spec.keeper_fins else 0):
            drain = "RBL" if stage == spec.keeper_stack - 1 else c.node()
            c.fet(True, drain, "RDOUT", source, fins=spec.keeper_fins)
            source = drain
    else:
        add_readout(
            c,
            "RBL",
            "RDOUT",
            keeper_fins=spec.keeper_fins,
            keeper_stack=spec.keeper_stack,
            prech_fins=ro_prech,
            sense_p_fins=ro_sp,
            sense_n_fins=ro_sn,
        )
    c.group_since("replica_readout", start)
    data = "RDOUT"
    if spec.ways == 2:
        muxed = c.node()
        add_mux2(c, [data, "VSS"], ["VDD", "VSS"], muxed)
        data = muxed
    elif spec.ways == 4:
        muxed = c.node()
        c.mux4([data, "VSS", "VSS", "VSS"], ["VDD", "VSS", "VSS", "VSS"], muxed)
        data = muxed
    elif spec.ways == 8:
        muxed = c.node()
        add_mux8(
            c,
            [data, "VSS", "VSS", "VSS", "VSS", "VSS", "VSS", "VSS"],
            ["VDD", "VSS", "VSS", "VSS"],
            ["VDD", "VSS"],
            muxed,
        )
        data = muxed
    # Include a real 8T latch input load on the replicated readout/mux path.
    members = next(m for name, m in c.placement_groups if name == "output_latch_0")
    by_name = {d.name: d for d in c.devices}
    sampleb = by_name[members[1]].nodes[1]
    start = len(c.devices)
    c.latch(data, "RQ", "SAMPLE", sampleb)
    c.group_since("replica_sample_latch", start)
    delay(data, "RVALID", replica.guard_pairs)
    gate("and2", "EVAL", "RVALID", "READ_READY")
    # Fast assertion, guarded release. The direct EVAL term covers startup
    # before the loaded candidate has risen; the candidate tail covers return.
    tail = c.node()
    delay(candidate, tail, replica.guard_pairs)
    pending = "EVAL"
    busy_signals = (
        (eval_bank, evaluate, sel, candidate, tail)
        if eval_bank is not None
        else (evaluate, sel, candidate, tail)
    )
    for i, signal in enumerate(busy_signals):
        target = "CANDIDATE_BUSY" if i == len(busy_signals) - 1 else c.node()
        gate("or2", pending, signal, target)
        pending = target
    # PRECHN retains a bank-end observer. Sampling uses local gate receivers
    # and a closure return from every data/replica latch; their placement is
    # established before the optional distribution pass. PEX is still required.
    delay("PRECHN", "PRECHN_FAR", 2)
    latches = [f"output_latch_{i}" for i in range(spec.bits)]
    groups = [
        tuple(latches[i : i + replica.share])
        for i in range(0, len(latches), replica.share)
    ]
    closed = add_sample_receivers(c, [*groups, "replica_sample_latch"])
    before = len(c.devices)
    delay(closed, "SAMPLE_CLOSED", 2)
    # Every inverter output on the acknowledgment return is a routed control.
    c.sample_distribution["wire_nets"] += sorted(
        {d.nodes[0] for d in c.devices[before:]}
    )
    c.replica = ReplicaInstance(
        SelectorInstance(c.array.plan, mapping, frozenset(devices)),
        aliases,
        replica.guard_pairs,
        replica.extra_blocks,
        dummies,
    )


def default_replica_spec(spec: BromSpec, *, share: int = 1) -> ReplicaSpec:
    """Default :class:`ReplicaSpec` for ``spec`` (auto-tuned ``guard_pairs`` when ``auto_size=True``)."""
    if spec.auto_size:
        from .sizing import auto_guard_pairs

        return ReplicaSpec(guard_pairs=auto_guard_pairs(spec), extra_blocks=1, share=share)
    return ReplicaSpec(guard_pairs=4, extra_blocks=1, share=share)


def self_timed_macro_circuit(
    spec: BromSpec, words: Sequence[int], *, replica: ReplicaSpec | None = None
) -> Circuit:
    """Experimental closed-loop macro; only address, CLK, RESETN, Q and supplies."""
    rep = replica or default_replica_spec(spec)
    c = clocked_macro_circuit(spec, words)
    add_replica(c, spec, rep)
    c.name = c.name.replace("brom_clocked_", "brom_selftimed_")
    c.name += f"_g{c.replica.guard_pairs}_e{c.replica.extra_blocks}"
    if rep.share > 1:
        c.name += f"_s{rep.share}"
    feedback = {"PRECHN_FAR", "READ_READY", "SAMPLE_CLOSED", "CANDIDATE_BUSY"}
    c.pins = tuple(pin for pin in c.pins if pin not in feedback)
    return c
