"""Static rising-edge output bank with interlocked master/slave clock phases."""

from dataclasses import replace

from .circuit import Circuit


def add_register_bank(
    c,
    connections,
    *,
    strength: int = 2,
    clock: str = "CLK",
    group_bits: int | None = None,
    tile_fins: int | None = None,
    clk_buf_fins: int | None = None,
    latch_fins: int | None = None,
    q_driver_fins: int | None = None,
    q_driver_pre_fins: int | None = None,
):
    """Two 8T latches per bit with both-rail closure feedback.

    The interlock/clock cells are built with `strength` x the base fin count:
    the both-rail acknowledgment loop is long enough that, on extracted RC,
    unit-fin cells cannot open/close the transmission gates decisively inside
    the phase window (Q floats mid-rail). The per-bit latches and their TG
    drivers use the same factor. NOT a synchronizer or an asynchronous-ready
    handshake.

    When ``group_bits`` / ``q_driver_fins`` are set (``auto_size=True``),
    partitions the bits into local clock-interlock tiles of ``group_bits`` bits
    fed by a global buffered ``REG_CLK_TREE`` (so ``REG_M/MB/S/SB`` stay short
    and local instead of driving 139 um unbuffered), uses lightweight
    ``latch_fins`` master/slave TGs, and isolates ``Q`` behind an 8-fin
    ``q_driver_{bit}`` inverter driven directly from the slave latch's ``qb``.
    """
    if c.output_register is not None:
        raise ValueError("output register already present")
    strength = max(1, int(strength))
    default_fins = c.n.fins * strength
    eff_tile_fins = default_fins if tile_fins is None else min(4, max(1, int(tile_fins)))
    eff_latch_fins = (
        c.n.fins * strength if latch_fins is None else min(4, max(1, int(latch_fins)))
    )
    use_tiled = group_bits is not None and group_bits > 0 and len(connections) > group_bits
    use_q_drv = q_driver_fins is not None and q_driver_fins > 0

    def gate(kind, name, *nets, fins_val=None):
        # Circuit's own builders keep each gate one logic unit, so the bank
        # places it as a cell instead of as loose transistors.
        start = len(c.devices)
        getattr(c, kind)(*nets, fins=(default_fins if fins_val is None else fins_val))
        c.group_since(name, start)

    def emit_interlock(clk_in, suffix, fins_val):
        clkb = f"REG_CLKB{suffix}"
        m_net = f"REG_M{suffix}"
        mb_net = f"REG_MB{suffix}"
        s_net = f"REG_S{suffix}"
        sb_net = f"REG_SB{suffix}"
        m_off = f"REG_M_OFF{suffix}"
        m_closed = f"REG_M_CLOSED{suffix}"
        s_off = f"REG_S_OFF{suffix}"
        s_closed = f"REG_S_CLOSED{suffix}"
        pfx = f"register_t{suffix[3:-1]}_" if suffix.startswith("_T<") else "register_"
        gate("inv", f"{pfx}clock_inverter", clk_in, clkb, fins_val=fins_val)
        gate("inv", f"{pfx}master_off", m_net, m_off, fins_val=fins_val)
        gate("and2", f"{pfx}master_closed", m_off, mb_net, m_closed, fins_val=fins_val)
        gate("inv", f"{pfx}slave_off", s_net, s_off, fins_val=fins_val)
        gate("and2", f"{pfx}slave_closed", s_off, sb_net, s_closed, fins_val=fins_val)
        gate("and2", f"{pfx}master_enable", clkb, s_closed, m_net, fins_val=fins_val)
        gate("inv", f"{pfx}master_complement", m_net, mb_net, fins_val=fins_val)
        gate("and2", f"{pfx}slave_enable", clk_in, m_closed, s_net, fins_val=fins_val)
        gate("inv", f"{pfx}slave_complement", s_net, sb_net, fins_val=fins_val)
        return {
            "clkb": clkb,
            "master_enable": m_net,
            "master_complement": mb_net,
            "slave_enable": s_net,
            "slave_complement": sb_net,
            "master_off": m_off,
            "master_closed": m_closed,
            "slave_off": s_off,
            "slave_closed": s_closed,
        }

    def emit_bit(bit, data, output, nets):
        master = f"REG_DATA<{bit}>"
        gate(
            "latch",
            f"register_master_{bit}",
            data,
            master,
            nets["master_enable"],
            nets["master_complement"],
            fins_val=eff_latch_fins,
        )
        if use_q_drv:
            from .sizing import add_isolated_q_latch

            add_isolated_q_latch(
                c,
                master,
                output,
                nets["slave_enable"],
                nets["slave_complement"],
                latch_fins=eff_latch_fins,
                pre_fins=(
                    eff_latch_fins
                    if q_driver_pre_fins is None
                    else max(eff_latch_fins, int(q_driver_pre_fins))
                ),
                q_driver_fins=int(q_driver_fins),
                latch_group=f"register_slave_{bit}",
                driver_group=f"q_driver_{bit}",
            )
        else:
            gate(
                "latch",
                f"register_slave_{bit}",
                master,
                output,
                nets["slave_enable"],
                nets["slave_complement"],
                fins_val=eff_latch_fins,
            )

    if use_tiled:
        from .sizing import add_sized_inv

        buf_fins = max(8, int(clk_buf_fins or 12))
        pre_fins = min(4, max(2, buf_fins // 3))
        add_sized_inv(c, clock, "REG_CLK_B", pre_fins, "register_clk_pre")
        add_sized_inv(c, "REG_CLK_B", "REG_CLK_TREE", buf_fins, "register_clk_tree")
        tiles = []
        clock_nets = [clock, "REG_CLK_B", "REG_CLK_TREE"]
        for t_idx, start_bit in enumerate(range(0, len(connections), int(group_bits))):
            chunk = list(enumerate(connections[start_bit : start_bit + int(group_bits)], start=start_bit))
            tnets = emit_interlock("REG_CLK_TREE", f"_T<{t_idx}>", eff_tile_fins)
            for bit, (data, output) in chunk:
                emit_bit(bit, data, output, tnets)
            tiles.append(
                {
                    "tile": t_idx,
                    "bits": [bit for bit, _ in chunk],
                    **tnets,
                }
            )
            clock_nets.extend(
                [
                    tnets["clkb"],
                    tnets["master_enable"],
                    tnets["master_complement"],
                    tnets["slave_enable"],
                    tnets["slave_complement"],
                    tnets["master_off"],
                    tnets["slave_off"],
                    tnets["master_closed"],
                    tnets["slave_closed"],
                ]
            )
        t0 = tiles[0]
        c.output_register = {
            "edge": "rising",
            "macro_read_latency_cycles": 1,
            "sample_ready_before_capture_required": True,
            "connections": [list(pair) for pair in connections],
            "clock": clock,
            "clock_tree": "REG_CLK_TREE",
            "group_bits": int(group_bits),
            "tiles": tiles,
            "master_enable": t0["master_enable"],
            "master_complement": t0["master_complement"],
            "slave_enable": t0["slave_enable"],
            "slave_complement": t0["slave_complement"],
            "clock_topology": "tiled_both_rail_closure_interlock",
            "closure_feedback": {
                "master": t0["master_closed"],
                "slave": t0["slave_closed"],
            },
            "clock_nets": clock_nets,
            "q_driver_fins": int(q_driver_fins) if use_q_drv else eff_latch_fins,
            "setup_hold_qualified": False,
            "reset_clears_q": False,
        }
        return

    tnets = emit_interlock(clock, "", eff_tile_fins)
    for bit, (data, output) in enumerate(connections):
        emit_bit(bit, data, output, tnets)
    c.output_register = {
        "edge": "rising",
        "macro_read_latency_cycles": 1,
        "sample_ready_before_capture_required": True,
        "connections": [list(pair) for pair in connections],
        "clock": clock,
        "master_enable": "REG_M",
        "master_complement": "REG_MB",
        "slave_enable": "REG_S",
        "slave_complement": "REG_SB",
        "clock_topology": "both_rail_closure_interlock",
        "closure_feedback": {"master": "REG_M_CLOSED", "slave": "REG_S_CLOSED"},
        "clock_nets": [
            clock,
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
        "q_driver_fins": int(q_driver_fins) if use_q_drv else eff_latch_fins,
        "setup_hold_qualified": False,
        "reset_clears_q": False,
    }


def add_registered_output(
    c,
    bits,
    *,
    strength: int = 2,
    clock: str = "CLK",
    group_bits: int | None = None,
    tile_fins: int | None = None,
    clk_buf_fins: int | None = None,
    latch_fins: int | None = None,
    q_driver_fins: int | None = None,
    q_driver_pre_fins: int | None = None,
):
    """Keep the replica-controlled sampling latches ahead of the edge register."""
    if c.output_register is not None or "CLK" not in c.pins:
        raise ValueError("registered output requires an unregistered clocked macro")
    rename = {f"Q[{i}]": f"SAMPLED<{i}>" for i in range(bits)}
    c.devices = [
        replace(d, nodes=tuple(rename.get(n, n) for n in d.nodes)) for d in c.devices
    ]
    add_register_bank(
        c,
        [(f"SAMPLED<{i}>", f"Q[{i}]") for i in range(bits)],
        strength=strength,
        clock=clock,
        group_bits=group_bits,
        tile_fins=tile_fins,
        clk_buf_fins=clk_buf_fins,
        latch_fins=latch_fins,
        q_driver_fins=q_driver_fins,
        q_driver_pre_fins=q_driver_pre_fins,
    )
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
