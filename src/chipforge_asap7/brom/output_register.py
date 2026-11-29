"""Static rising-edge output bank with interlocked master/slave clock phases."""

from dataclasses import replace

from .circuit import Circuit


def add_register_bank(c, connections, *, strength: int = 2):
    """Two 8T latches per bit with both-rail closure feedback.

    The interlock/clock cells are built with `strength` x the base fin count:
    the both-rail acknowledgment loop is long enough that, on extracted RC,
    unit-fin cells cannot open/close the transmission gates decisively inside
    the phase window (Q floats mid-rail). The per-bit latches and their TG
    drivers use the same factor. NOT a synchronizer or an asynchronous-ready
    handshake.
    """
    if c.output_register is not None:
        raise ValueError("output register already present")
    strength = max(1, int(strength))
    fins = c.n.fins * strength

    def gate(kind, name, *nets):
        # Circuit's own builders keep each gate one logic unit, so the bank
        # places it as a cell instead of as loose transistors.
        start = len(c.devices)
        getattr(c, kind)(*nets, fins=fins)
        c.group_since(name, start)

    gate("inv", "register_clock_inverter", "CLK", "REG_CLKB")
    # Each acknowledgment observes both receiving TG controls. A complement
    # alone can advance through its threshold while the other rail is still
    # closing on a loaded route. Keep these acknowledgments in the feedback
    # loop, not in a free-running delay chain.
    gate("inv", "register_master_off", "REG_M", "REG_M_OFF")
    gate("and2", "register_master_closed", "REG_M_OFF", "REG_MB", "REG_M_CLOSED")
    gate("inv", "register_slave_off", "REG_S", "REG_S_OFF")
    gate("and2", "register_slave_closed", "REG_S_OFF", "REG_SB", "REG_S_CLOSED")
    gate("and2", "register_master_enable", "REG_CLKB", "REG_S_CLOSED", "REG_M")
    gate("inv", "register_master_complement", "REG_M", "REG_MB")
    gate("and2", "register_slave_enable", "CLK", "REG_M_CLOSED", "REG_S")
    gate("inv", "register_slave_complement", "REG_S", "REG_SB")
    for bit, (data, output) in enumerate(connections):
        master = f"REG_DATA<{bit}>"
        gate("latch", f"register_master_{bit}", data, master, "REG_M", "REG_MB")
        gate("latch", f"register_slave_{bit}", master, output, "REG_S", "REG_SB")
    c.output_register = {
        "edge": "rising",
        "macro_read_latency_cycles": 1,
        "sample_ready_before_capture_required": True,
        "connections": [list(pair) for pair in connections],
        "master_enable": "REG_M",
        "master_complement": "REG_MB",
        "slave_enable": "REG_S",
        "slave_complement": "REG_SB",
        "clock_topology": "both_rail_closure_interlock",
        "closure_feedback": {"master": "REG_M_CLOSED", "slave": "REG_S_CLOSED"},
        "clock_nets": [
            "CLK",
            "REG_CLKB",
            "REG_M",
            "REG_MB",
            "REG_S",
            "REG_SB",
            "REG_M_OFF",
            "REG_S_OFF",
            "REG_M_CLOSED",
            "REG_S_CLOSED",
        ],
        "setup_hold_qualified": False,
        "reset_clears_q": False,
    }


def add_registered_output(c, bits, *, strength: int = 2):
    """Keep the replica-controlled sampling latches ahead of the edge register."""
    if c.output_register is not None or "CLK" not in c.pins:
        raise ValueError("registered output requires an unregistered clocked macro")
    rename = {f"Q[{i}]": f"SAMPLED<{i}>" for i in range(bits)}
    c.devices = [
        replace(d, nodes=tuple(rename.get(n, n) for n in d.nodes)) for d in c.devices
    ]
    add_register_bank(c, [(f"SAMPLED<{i}>", f"Q[{i}]") for i in range(bits)],
                      strength=strength)
    c.name += "_posedge"


def output_register_circuit(bits=1, fins=2, vt="rvt"):
    if type(bits) is not int or bits < 1:
        raise ValueError("bits must be a positive integer")
    c = Circuit(
        f"brom_output_register_{bits}_f{fins}_{vt}",
        (
            "CLK",
            *(f"D<{i}>" for i in range(bits)),
            *(f"Q<{i}>" for i in range(bits)),
            "VDD",
            "VSS",
        ),
        fins,
        vt,
    )
    add_register_bank(c, [(f"D<{i}>", f"Q<{i}>") for i in range(bits)])
    return c
