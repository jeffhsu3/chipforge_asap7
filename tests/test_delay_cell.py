"""Stacked delay chains: the checked-in table, and with CPCell the solver."""

from __future__ import annotations

import pytest

from chipforge_asap7.devices import delay_cell as dc

FRAME = dc.DelayFrame()
TARGETS = [
    pytest.param(units, inverting, site, id=f"{units}{'i' if inverting else 'n'}@{site}")
    for units, inverting, site in dc.DEFAULT_TARGETS
]


@pytest.mark.parametrize(("units", "inverting", "site"), TARGETS)
def test_checked_in_chain_meets_its_target(units, inverting, site):
    c = dc.chain(units, inverting, site)
    assert c.site == dc.SITES[site]
    assert c.units >= dc.plain_units(units, c.site) * (1 + dc.DELAY_MARGIN) - 1e-3
    assert c.status in ("OPTIMAL", "FEASIBLE")
    assert len(c.stages) % 2 == int(inverting)
    assert len(c.stages) <= dc.MAX_STAGES
    assert all(1 <= h <= dc.MAX_STACK for h in c.stages)
    # The input contact stands clear of stage 0's output, and the last stage
    # drives the controller's own output as a plain gate would.
    assert c.stages[0] >= 2 and not c.flipped[0]
    assert c.stages[-1] <= dc.OUT_STACK
    starts, columns = dc._layout(c.stages, c.flipped)
    assert (c.starts, c.columns) == (tuple(starts), columns)


@pytest.mark.parametrize(("units", "inverting", "site"), TARGETS)
def test_checked_in_shapes_join_each_net_and_stay_in_the_chain(units, inverting, site):
    c = dc.chain(units, inverting, site)
    internal = {f"Y{k}" for k in range(len(c.stages) - 1)}
    assert {net for net, *_ in c.shapes} == internal
    span = dc.GATE_PITCH * (c.columns - 1)
    for _, layer, x0, y0, x1, y1 in c.shapes:
        assert layer in ("LIG", "V0", "M1")
        assert 0 <= x0 < x1 <= span
        assert FRAME.lo_via - dc.CAP <= y0 < y1 <= FRAME.hi_via + dc.CAP
    dc._check_same_net(c.shapes)


def test_chain_bands_put_a_break_between_unshared_stages():
    # Behind the far-row handshake, whose driver is not fitted, the chain may
    # start four high.
    c = dc.chain(15, True, "ack")
    assert c.stages == (4, 3, 2)
    # Stage 0 faces right, stage 1 left: a diffusion break between them; stage
    # 1's supply column is stage 2's.
    assert c.bands == ("S", None, None, None, "Y0", "-", "Y1", None, None, "S", None, "Y")
    assert c.stripes == ("A",) * 4 + (None, None) + ("Y0",) * 3 + ("Y1",) * 2
    assert c.input_stripe == 0


def test_a_missing_chain_names_the_solver(monkeypatch):
    monkeypatch.setattr(dc, "_table", lambda: {})
    dc.chain.cache_clear()

    def no_solver(*_):
        raise ImportError("cpcell")

    monkeypatch.setattr(dc, "_solve", no_solver)
    try:
        with pytest.raises(dc.MissingDelayChain, match="python -m chipforge_asap7.devices.delay_cell"):
            dc.chain(7, True)
    finally:
        dc.chain.cache_clear()


def test_a_fitted_driver_keeps_the_first_stage_short():
    """SN drives the chain's first stage; the fit charges a tall one for it,
    which picks a chain within a few percent of the plain one (the 4-high
    (4, 3, 2) measured 43% slow behind SN)."""
    c = dc.chain(15, True, "sn")
    assert c.stages[0] < 4
    assert c.units <= dc.plain_units(15, c.site) * 1.1
    sn, ack = dc.SITES["sn"], dc.SITES["ack"]
    assert dc.stage_units((4, 3, 2), sn) - dc.stage_units((3, 3, 1), sn) > (
        dc.stage_units((4, 3, 2), ack) - dc.stage_units((3, 3, 1), ack)
    )


def test_compose_meets_the_target_in_the_fewest_columns():
    pytest.importorskip("ortools")
    stages, flipped = dc.compose(8, False)
    assert dc.stage_units(stages) >= dc.plain_units(8) * (1 + dc.DELAY_MARGIN)
    assert dc._layout(stages, flipped)[1] == dc.chain(8, False).columns
    # A cut placement is not offered again.
    again = dc.compose(8, False, exclude=((stages, flipped),))
    assert again != (stages, flipped)


def test_route_wires_a_checked_in_placement():
    pytest.importorskip("cpcell")
    c = dc.chain(15, True, "sn")
    routed = dc.route(c.stages, c.flipped, FRAME)
    assert routed.status == "OPTIMAL"
    dc._check_same_net(routed.shapes)


ADDRESSED = [
    pytest.param(units, inverting, site, id=f"{units}{'i' if inverting else 'n'}@{site}")
    for units, inverting, site in dc.ADDRESSED_TARGETS
]


@pytest.mark.parametrize(("units", "inverting", "site"), ADDRESSED)
def test_checked_in_address_decoded_chain_meets_its_target_in_its_rows(units, inverting, site):
    frame = dc.ADDRESSED_FRAME
    c = dc.chain(units, inverting, site, frame)
    assert c.units >= dc.plain_units(units, c.site) * (1 + dc.DELAY_MARGIN) - 1e-3
    assert c.status in ("OPTIMAL", "FEASIBLE")
    assert len(c.stages) % 2 == int(inverting) and len(c.stages) <= dc.MAX_STAGES
    assert c.stages[0] >= 2 and not c.flipped[0] and c.stages[-1] <= dc.OUT_STACK
    internal = {f"Y{k}" for k in range(len(c.stages) - 1)}
    assert {net for net, *_ in c.shapes} == internal
    span = dc.GATE_PITCH * (c.columns - 1)
    for _, layer, x0, y0, x1, y1 in c.shapes:
        assert layer in ("LIG", "V0", "M1")
        assert 0 <= x0 < x1 <= span
        assert frame.lo_via - dc.CAP <= y0 < y1 <= frame.hi_via + dc.CAP
    dc._check_same_net(c.shapes)

