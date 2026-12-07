"""Clock-request controller with explicit physical completion acknowledgments.

Supports:
- ``two_phase`` (default): CLK high precharges, CLK low requests a read; with
  ``registered_output=True`` the output register captures on CLK rising.
- ``edge_flow_through``: rising-edge pulse FSM (``ARMED/SET/REQ/DONE``) starts
  a self-ending read on CLK rising; ``Q`` holds directly in the sample latches.
- ``chip_enable``: glitch-free 5-gate static NOR latch (``CEB/CS/CR/CEL/CELB``)
  sampling active-high ``CE`` on CLK falling (``two_phase``) or CLK rising
  (``edge_flow_through``), gating ``REG_CLK`` on idle ``CE=0`` cycles in
  registered ``two_phase`` mode.
- ``selective_precharge``: race-free post-address-latch selective precharge FSM
  (``PRECH_SELN``/``PRECH_SEL`` + ``rvt``-pinned ``prech_delay`` tail) so only
  the addressed column way precharges per read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from .circuit import Circuit
from .compiler import (
    VALID_READ_MODES,
    BromSpec,
    _BromCircuit,
    _build_macro_core,
)
from .output_register import add_registered_output

CONTROLLER_INPUTS = (
    "CLK",
    "RESETN",
    "PRECHN_FAR",
    "READ_READY",
    "SAMPLE_CLOSED",
    "CANDIDATE_BUSY",
)
CONTROLLER_OUTPUTS = ("PRECHN", "EVAL", "SAMPLE")
DEFAULT_PRECH_DELAY = 4
DEFAULT_DONE_PAIRS = 4


def _add_nor3(c: Circuit, a: str, b: str, d_in: str, y: str, group: str) -> None:
    """Emit a 6T static CMOS 3-input NOR gate as a single dense logic unit."""
    start = len(c.devices)
    m1, m2 = c.node(), c.node()
    c.fet(True, m1, a, "VDD")
    c.fet(True, m2, b, m1)
    c.fet(True, y, d_in, m2)
    c.fet(False, y, a, "VSS")
    c.fet(False, y, b, "VSS")
    c.fet(False, y, d_in, "VSS")
    c.group_since(group, start)
    c.logic_units.append(("nor3", tuple(d.name for d in c.devices[start:])))


def _add_vt_inv(
    c: Circuit,
    a: str,
    y: str,
    vt: str,
    group: str,
    *,
    fins: int | None = None,
) -> None:
    """Emit a 2T inverter explicitly pinned to ``vt`` (and optional ``fins``) as a dense logic unit."""
    start = len(c.devices)
    if isinstance(c, _BromCircuit):
        c.fet(False, y, a, "VSS", fins=fins, vt=vt)
        c.fet(True, y, a, "VDD", fins=fins, vt=vt)
    else:
        c.inv(a, y)
        for idx in range(start, len(c.devices)):
            d = c.devices[idx]
            new_spec = d.spec
            if new_spec.vt != vt:
                new_spec = replace(new_spec, vt=vt)
            if fins is not None and new_spec.fins != fins:
                new_spec = replace(new_spec, fins=fins)
            if new_spec is not d.spec:
                c.devices[idx] = replace(d, spec=new_spec)
    c.group_since(group, start)
    if isinstance(c, _BromCircuit):
        c.logic_units.append(("inv", tuple(d.name for d in c.devices[start:])))


def add_controller(
    c: Circuit,
    *,
    chip_enable: bool = False,
    read_mode: str = "two_phase",
    selective_precharge: bool = False,
    prech_delay: int = DEFAULT_PRECH_DELAY,
    prech_delay_loaded: bool = False,
    done_pairs: int = DEFAULT_DONE_PAIRS,
    register_clock: bool = False,
    eval_driver_fins: int | None = None,
    prechn_driver_fins: int | None = None,
    sample_driver_fins: int | None = None,
    reg_clk_fins: int | None = None,
) -> None:
    """Drive the macro phases, using active-high acknowledgments.

    On return to precharge, SAMPLE falls first. EVAL stays high until the
    output latch network acknowledges closure. PRECHN stays high until both
    EVAL and the candidate replica have fallen. RESETN cancels a request via
    this same drain sequence; it does not asynchronously clear the data latches.
    """
    if read_mode not in VALID_READ_MODES:
        raise ValueError(
            f"read_mode must be one of {VALID_READ_MODES}, got {read_mode!r}"
        )
    if selective_precharge and (
        type(prech_delay) is not int or prech_delay < 2 or prech_delay % 2 != 0
    ):
        raise ValueError(
            f"prech_delay must be an even integer >= 2, got {prech_delay!r}"
        )
    if read_mode == "edge_flow_through" and (
        type(done_pairs) is not int or done_pairs < 1
    ):
        raise ValueError(f"done_pairs must be a positive integer, got {done_pairs!r}")

    def gate(kind, *nets, name: str | None = None):
        start = len(c.devices)
        getattr(c, kind)(*nets)
        c.group_since(name or f"controller_{start}", start)

    def nor3(a: str, b: str, d_in: str, y: str, name: str | None = None) -> None:
        _add_nor3(c, a, b, d_in, y, name or f"controller_{len(c.devices)}")

    def sized_inv(a: str, y: str, fins_val: int | None, name: str) -> None:
        if fins_val is not None and fins_val > c.n.fins:
            from .sizing import add_sized_inv

            add_sized_inv(c, a, y, fins_val, name)
        else:
            gate("inv", a, y, name=name)

    def sized_and2(a: str, b: str, y: str, fins_val: int | None, name: str) -> None:
        if fins_val is not None and fins_val > c.n.fins:
            from .sizing import add_sized_and2

            add_sized_and2(c, a, b, y, fins_val, name)
        else:
            gate("and2", a, b, y, name=name)

    def sized_or2(a: str, b: str, y: str, fins_val: int | None, name: str) -> None:
        if fins_val is not None and fins_val > c.n.fins:
            from .sizing import add_sized_or2

            add_sized_or2(c, a, b, y, fins_val, name)
        else:
            gate("or2", a, b, y, name=name)

    # ── Request generation (CLK / RESETN / optional CE / edge pulse FSM) ────
    done: str | None = None
    if read_mode == "edge_flow_through":
        rn, clkb = c.node(), c.node()
        gate("inv", "RESETN", rn)
        gate("inv", "CLK", clkb)
        armed, armb, set_p, reqb, request, done = (c.node() for _ in range(6))
        if chip_enable:
            ceb, cs, cr, cel, celb = (c.node() for _ in range(5))
            gate("inv", "CE", ceb, name="controller_ce_inv")
            # Sample active-high CE transparently while CLK=0; lock on CLK↑.
            nor3(ceb, "CLK", rn, cs, name="controller_ce_cs")
            gate("nor", "CE", "CLK", cr, name="controller_ce_cr")
            nor3(cr, celb, rn, cel, name="controller_ce_cel")
            gate("nor", cs, cel, celb, name="controller_ce_celb")
            gate("nor", request, armb, armed, name="controller_ft_armed")
            gate("nor", clkb, armed, armb, name="controller_ft_armb")
            nor3(clkb, armb, celb, set_p, name="controller_ft_set")
        else:
            gate("nor", request, armb, armed, name="controller_ft_armed")
            gate("nor", clkb, armed, armb, name="controller_ft_armb")
            gate("nor", clkb, armb, set_p, name="controller_ft_set")
        gate("nor", set_p, request, reqb, name="controller_ft_reqb")
        nor3(rn, done, reqb, request, name="controller_ft_req")
    elif chip_enable:
        rn, clkb, ceb = c.node(), c.node(), c.node()
        cs, cr, cel, celb, request = (c.node() for _ in range(5))
        gate("inv", "RESETN", rn)
        gate("inv", "CLK", clkb)
        gate("inv", "CE", ceb, name="controller_ce_inv")
        # Sample active-high CE transparently while CLK=1; lock on CLK↓.
        nor3(ceb, clkb, rn, cs, name="controller_ce_cs")
        gate("nor", "CE", clkb, cr, name="controller_ce_cr")
        nor3(cr, celb, rn, cel, name="controller_ce_cel")
        gate("nor", cs, cel, celb, name="controller_ce_celb")
        nor3("CLK", rn, celb, request, name="controller_ce_req")
        if register_clock:
            # REG_CLK = ~REQ stays high (1) during idle CE=0 cycles so the
            # output register's master/slave rails never toggle, falls 1->0
            # during an enabled read (CLK=0), and rises 0->1 immediately on
            # CLK↑ even if CE has already fallen for the next cycle.
            sized_inv(request, "REG_CLK", reg_clk_fins, "controller_reg_clk")
    else:
        clkb, request = c.node(), c.node()
        gate("inv", "CLK", clkb)
        gate("and2", "RESETN", clkb, request)

    # ── Phase sequencing & drain (global precharge vs selective precharge) ──
    sample_open, sampling = c.node(), c.node()
    gate("inv", "SAMPLE_CLOSED", sample_open)
    # Also hold evaluation while SAMPLE itself is still high: acknowledgment
    # must not be able to cut evaluation before the local sample output falls.
    gate("or2", "SAMPLE", sample_open, sampling)

    if selective_precharge:
        pending, busy, en = c.node(), c.node(), c.node()
        gate("or2", request, "EVAL", pending)
        gate("or2", sampling, "CANDIDATE_BUSY", busy)
        sized_or2(
            pending,
            busy,
            "PRECHN",
            min(4, prechn_driver_fins) if prechn_driver_fins is not None else None,
            "controller_sp_prechn",
        )
        gate("inv", "PRECHN", en, name="controller_sp_en")
        ps_en, ps0, pdone, pdonen = (c.node() for _ in range(4))
        p_set = c.node()
        gate("nand", request, "PRECHN_FAR", ps_en, name="controller_sp_ps_en")
        nor3(ps_en, pdone, "EVAL", ps0, name="controller_sp_ps0")
        gate("nor", en, pdonen, pdone, name="controller_sp_pdone")
        gate("nor", p_set, pdone, pdonen, name="controller_sp_pdonen")
        sized_inv(
            ps0,
            "PRECH_SELN",
            min(4, prechn_driver_fins) if prechn_driver_fins is not None else None,
            "controller_sp_prech_seln",
        )
        sized_inv(
            "PRECH_SELN",
            "PRECH_SEL",
            min(4, prechn_driver_fins) if prechn_driver_fins is not None else None,
            "controller_sp_prech_sel",
        )
        ern, ev0, evb = c.node(), c.node(), c.node()
        gate("nor", request, sampling, ern, name="controller_sp_ern")
        nor3(ern, pdonen, "PRECH_SEL", ev0, name="controller_sp_ev0")
        sized_inv(
            ev0,
            evb,
            min(4, max(c.n.fins, eval_driver_fins // 2))
            if eval_driver_fins is not None
            else None,
            "controller_sp_evb",
        )
        sized_inv(evb, "EVAL", eval_driver_fins, "controller_sp_eval")
        ready_eval = c.node()
        gate("and2", "EVAL", "READ_READY", ready_eval)
        sized_and2(request, ready_eval, "SAMPLE", sample_driver_fins, "controller_sample")
        reqn, readyn, p_go_n, pdly_n = (c.node() for _ in range(4))
        gate("inv", request, reqn, name="controller_sp_reqn")
        gate("nor", pdly_n, reqn, p_set, name="controller_sp_p_set")
        gate("inv", "READ_READY", readyn, name="controller_sp_readyn")
        gate("nand", "PRECH_SEL", readyn, p_go_n, name="controller_sp_p_go_n")
        src = p_go_n
        for stage in range(prech_delay):
            nxt = pdly_n if stage == prech_delay - 1 else c.node()
            stage_fins = (
                (1 if stage % 2 == 0 else 4) if prech_delay_loaded else None
            )
            _add_vt_inv(
                c, src, nxt, "rvt", f"controller_sp_pl{stage}", fins=stage_fins
            )
            src = nxt
    else:
        evaluate_request, ready_eval = c.node(), c.node()
        pending, busy = c.node(), c.node()
        gate("or2", request, sampling, evaluate_request)
        sized_and2(evaluate_request, "PRECHN_FAR", "EVAL", eval_driver_fins, "controller_eval")
        gate("and2", "EVAL", "READ_READY", ready_eval)
        sized_and2(request, ready_eval, "SAMPLE", sample_driver_fins, "controller_sample")
        gate("or2", request, "EVAL", pending)
        gate("or2", sampling, "CANDIDATE_BUSY", busy)
        sized_or2(pending, busy, "PRECHN", prechn_driver_fins, "controller_prechn")

    if done is not None:
        done_trigger = c.node()
        gate("and2", "SAMPLE", sample_open, done_trigger, name="controller_ft_done_trig")
        src = done_trigger
        for idx in range(done_pairs):
            nxt = done if idx == done_pairs - 1 else c.node()
            gate("buffer", src, nxt, name=f"controller_ft_done_{idx}")
            src = nxt


def controller_circuit(
    fins: int = 2,
    vt: str = "rvt",
    *,
    chip_enable: bool = False,
    read_mode: str = "two_phase",
    selective_precharge: bool = False,
    register_clock: bool = False,
) -> Circuit:
    inputs = (
        ("CLK", "RESETN", "CE", *CONTROLLER_INPUTS[2:])
        if chip_enable
        else CONTROLLER_INPUTS
    )
    outputs = list(CONTROLLER_OUTPUTS)
    if selective_precharge:
        outputs.extend(("PRECH_SELN", "PRECH_SEL"))
    if register_clock and chip_enable and read_mode == "two_phase":
        outputs.append("REG_CLK")
    tags = ""
    if read_mode == "edge_flow_through":
        tags += "_ft"
    if selective_precharge:
        tags += "_sp"
    if chip_enable:
        tags += "_ce"
    c = _BromCircuit(
        f"brom_controller_f{fins}_{vt}{tags}",
        (*inputs, *outputs, "VDD", "VSS"),
        fins,
        vt,
    )
    add_controller(
        c,
        chip_enable=chip_enable,
        read_mode=read_mode,
        selective_precharge=selective_precharge,
        register_clock=register_clock,
    )
    return c


def clocked_macro_circuit(spec: BromSpec, words: Sequence[int]) -> Circuit:
    """Compile a controller-integrated macro with external completion inputs.

    The feedback pins are real ports, not tied-off stand-ins for a replica.
    The original externally sequenced macro remains available separately.
    """
    c = _build_macro_core(spec, words)
    c.name = c.name.replace("brom_compact_", "brom_clocked_")
    ctrl_inputs = (
        ("CLK", "RESETN", "CE", *CONTROLLER_INPUTS[2:])
        if spec.chip_enable
        else CONTROLLER_INPUTS
    )
    c.pins = (
        *(f"A[{i}]" for i in range(spec.address_bits)),
        *ctrl_inputs,
        *(f"Q[{i}]" for i in range(spec.bits)),
        "VDD",
        "VSS",
    )
    use_reg_clk = spec.chip_enable and spec.registered_output and spec.read_mode == "two_phase"
    sz = getattr(c, "brom_sizing", None) if spec.auto_size else None
    ctrl_kwargs: dict[str, int | bool] = {}
    if sz is not None:
        ctrl_kwargs = {
            "prech_delay": sz.prech_delay,
            "prech_delay_loaded": sz.prech_delay_loaded,
            "done_pairs": sz.done_pairs,
            "eval_driver_fins": sz.eval_driver_fins,
            "prechn_driver_fins": sz.prechn_driver_fins,
            "sample_driver_fins": sz.sample_driver_fins,
            "reg_clk_fins": min(4, max(spec.fins, sz.reg_tile_fins)),
        }
    add_controller(
        c,
        chip_enable=spec.chip_enable,
        read_mode=spec.read_mode,
        selective_precharge=spec.selective_precharge,
        register_clock=use_reg_clk,
        **ctrl_kwargs,
    )
    if spec.registered_output:
        reg_kwargs: dict[str, int] = {}
        if sz is not None:
            reg_kwargs = {
                "group_bits": sz.reg_group_bits,
                "tile_fins": sz.reg_tile_fins,
                "clk_buf_fins": sz.reg_clk_buf_fins,
                "latch_fins": sz.reg_latch_fins,
                "q_driver_fins": sz.q_driver_fins,
                "q_driver_pre_fins": sz.q_driver_pre_fins,
            }
        add_registered_output(
            c,
            spec.bits,
            clock="REG_CLK" if use_reg_clk else "CLK",
            **reg_kwargs,
        )
    c.dense_spec = spec
    return c
