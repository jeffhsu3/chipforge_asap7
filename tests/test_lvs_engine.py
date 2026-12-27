"""Tests for the choice of the ASAP7 LVS engine, the KLayout fallback, and shadow mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chipforge_asap7.verification import (
    LVSResult,
    LvsEngineError,
    extracted_pins,
    lvs_engine,
    run_lvs,
    summarize_lvsdb,
)
from chipforge_asap7.verification.lvs import lvs_deck_path


def _fake_klayout(tmp_path: Path, *, matched: bool = True) -> LVSResult:
    out = tmp_path / "kl"
    out.mkdir(parents=True, exist_ok=True)
    report = out / "layout.lvsdb.gz"
    report.write_bytes(b"fake")
    extracted = out / "layout_extracted.spice"
    extracted.write_text("* cell TOP\n* pin A\n* pin VDD\n* pin VSS\n")
    log = out / "klayout_lvs.log"
    log.write_text("LVS completed successfully: circuits match\n" if matched else "mismatch\n")
    return LVSResult(matched, 0, report, extracted, log, ("klayout",))


def test_route_policy_rejects_incompatible_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = lvs_deck_path()
    # Eligible default case (merged fin diffusion + physical body taps).
    spec, _ = lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
    )
    assert (
        spec is not None
        and spec["mode"] == "parallel"
        and spec["hier"] is True
        and spec["tie_bodies"] is False
    )

    # tie_bodies=True is eligible in hierarchical mode (passes --tie-bodies).
    spec_tb, _ = lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=True,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
        allow_series_order=True,
    )
    assert (
        spec_tb is not None
        and spec_tb["mode"] == "sp"
        and spec_tb["hier"] is True
        and spec_tb["tie_bodies"] is True
    )

    # tie_bodies=True with flat mode routes cleanly to KLayout.
    monkeypatch.setenv("CHIPFORGE_GDSBEND_HIER", "0")
    assert lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=True,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
    )[0] is None
    monkeypatch.delenv("CHIPFORGE_GDSBEND_HIER")

    # Each KLayout-only semantic routes cleanly to KLayout (spec=None).
    assert lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=False,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
    )[0] is None
    assert lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=False,
        double_implant_is_tap=True,
        blank_circuits=(),
    )[0] is None
    assert lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=False,
        blank_circuits=(),
    )[0] is None
    assert lvs_engine.route(
        deck=None,
        default_deck=default,
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=("INV*",),
    )[0] is None

    custom = tmp_path / "custom.lvs"
    custom.write_text("# custom\n")
    assert lvs_engine.route(
        deck=custom,
        default_deck=default,
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
    )[0] is None


def test_dispatch_fallback_and_shadow_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gds = tmp_path / "a.gds"
    cdl = tmp_path / "a.cdl"
    gds.write_bytes(b"gds")
    cdl.write_text(".SUBCKT TOP\n.ENDS\n")
    kl_calls = 0

    def kl_fn() -> LVSResult:
        nonlocal kl_calls
        kl_calls += 1
        return _fake_klayout(tmp_path, matched=True)

    # Unsupported gdsbend answer falls back to KLayout by default.
    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "gdsbend")
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "klayout")
    monkeypatch.setattr(
        lvs_engine,
        "run_gdsbend",
        lambda *a, **kw: ("unsupported", {"reason": "test_unsup", "seconds": 0.01}, tmp_path / "r.json", tmp_path / "l.log", ()),
    )
    res = lvs_engine.dispatch_lvs(
        kl_fn,
        gds=gds,
        schematic=cdl,
        output_dir=tmp_path / "out1",
        cell_name="TOP",
        deck=None,
        default_deck=lvs_deck_path(),
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
        timeout=60,
    )
    assert res.matched and kl_calls == 1

    # With CHIPFORGE_LVS_FALLBACK=fail, unsupported raises LvsEngineError.
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    with pytest.raises(LvsEngineError, match="test_unsup"):
        lvs_engine.dispatch_lvs(
            kl_fn,
            gds=gds,
            schematic=cdl,
            output_dir=tmp_path / "out2",
            cell_name="TOP",
            deck=None,
            default_deck=lvs_deck_path(),
            compare=True,
            tie_bodies=False,
            merge_fin_diffusion=True,
            double_implant_is_tap=True,
            blank_circuits=(),
            timeout=60,
        )

    # Shadow mode returns KLayout verdict and appends JSONL row with agreement.
    log_path = tmp_path / "shadow.jsonl"
    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "shadow")
    monkeypatch.setenv("CHIPFORGE_LVS_SHADOW_LOG", str(log_path))
    monkeypatch.setattr(
        lvs_engine,
        "run_gdsbend",
        lambda *a, **kw: ("match", {"seconds": 0.02, "counts": {"leaves": 3}}, tmp_path / "r.json", tmp_path / "l.log", ()),
    )
    res_s = lvs_engine.dispatch_lvs(
        kl_fn,
        gds=gds,
        schematic=cdl,
        output_dir=tmp_path / "out3",
        cell_name="TOP",
        deck=None,
        default_deck=lvs_deck_path(),
        compare=True,
        tie_bodies=False,
        merge_fin_diffusion=True,
        double_implant_is_tap=True,
        blank_circuits=(),
        timeout=60,
    )
    assert res_s.matched and kl_calls == 2
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["gdsbend_status"] == "match" and rows[0]["agree"] is True


def test_auto_is_gdsbend_where_it_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHIPFORGE_LVS_ENGINE", raising=False)
    monkeypatch.setattr(lvs_engine, "gdsbend_root", lambda: Path("somewhere"))
    assert lvs_engine.selected("auto") == "gdsbend"
    assert lvs_engine.selected("klayout") == "klayout"
    # The caller of a plain run_lvs may read KLayout's files.
    assert lvs_engine.selected() == "klayout"
    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "klayout")
    assert lvs_engine.selected("auto") == "klayout"
    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "gdsbend")
    assert lvs_engine.selected() == lvs_engine.selected("auto") == "gdsbend"
    monkeypatch.delenv("CHIPFORGE_LVS_ENGINE")
    monkeypatch.setattr(lvs_engine, "gdsbend_root", lambda: None)
    assert lvs_engine.selected("auto") == "klayout"


def test_auto_leaves_other_port_names_to_klayout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gdsbend pairs ports by the labels of the top cell; a stand-in answers here."""
    ports = {"only_cdl": ["A<0>", "CLK"], "only_gds": ["WL<7>"]}
    doc = {"reason": "flat_port_mismatch", "diagnostics": {"ports": ports}}
    monkeypatch.setattr(lvs_engine, "gdsbend_root", lambda: tmp_path)
    monkeypatch.setattr(
        lvs_engine,
        "run_gdsbend",
        lambda *a, **kw: ("mismatch", dict(doc), tmp_path / "r.json", tmp_path / "l.log", ()),
    )
    monkeypatch.delenv("CHIPFORGE_LVS_ENGINE", raising=False)
    gds, cdl = tmp_path / "a.gds", tmp_path / "a.cdl"
    gds.write_bytes(b"gds")
    cdl.write_text(".SUBCKT TOP\n.ENDS\n")

    def matched(engine: str) -> bool:
        return lvs_engine.dispatch_lvs(
            lambda: _fake_klayout(tmp_path, matched=True),
            gds=gds, schematic=cdl, output_dir=tmp_path, cell_name="TOP", deck=None,
            default_deck=lvs_deck_path(), compare=True, tie_bodies=False,
            merge_fin_diffusion=True, double_implant_is_tap=True, blank_circuits=(),
            timeout=60, engine=engine,
        ).matched  # fmt: skip

    assert matched("auto") is True
    # Whoever asks for gdsbend gets its verdict.
    assert matched("gdsbend") is False
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    why = "no label for A<0>, CLK; the netlist has no port for WL<7>"
    with pytest.raises(LvsEngineError, match=why):
        matched("auto")
    ports["only_cdl"] = ports["only_gds"] = []
    assert matched("auto") is False


def test_gdsbend_end_to_end_on_brom_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = lvs_engine.gdsbend_root()
    if root is None:
        pytest.skip("gdsbend checkout not available")

    from chipforge_asap7.brom import BromSpec, macro_circuit
    from chipforge_asap7.brom.dense_macro import dense_macro_layout
    from chipforge_asap7.layout.layers import require_gdspy

    spec = BromSpec(depth=16, bits=4, ways=2, fins=2, vt="rvt")
    words = [0b1010, 0b0101, 0b1100, 0b0011] * 4
    circuit = macro_circuit(spec, words)
    top, _plan = dense_macro_layout(circuit)
    gdspy = require_gdspy()
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    lib.add(top)
    gds = tmp_path / "brom.gds"
    lib.write_gds(str(gds))
    ref = tmp_path / "brom.lvs.spice"
    ref.write_text(circuit.lvs_reference())

    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "gdsbend")
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")
    res = run_lvs(
        gds,
        ref,
        tmp_path / "lvs_ok",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert res.matched, res.log.read_text()
    assert res.report.name == "layout.gdsbend.json"
    summary = summarize_lvsdb(res.report)
    assert summary["matched"] is True and summary["engine"] == "gdsbend"
    assert not any(c["renamed_pins"] for c in summary["circuits"])
    assert set(circuit.pins) == extracted_pins(res)

    # Dropped transistor must fail with mismatch (not fallback).
    lines = ref.read_text().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("M"):
            del lines[i]
            break
    bad_ref = tmp_path / "brom_bad.lvs.spice"
    bad_ref.write_text("\n".join(lines) + "\n")
    res_bad = run_lvs(
        gds,
        bad_ref,
        tmp_path / "lvs_bad",
        cell_name=top.name,
        merge_fin_diffusion=True,
        flat=True,
    )
    assert not res_bad.matched and res_bad.report.name == "layout.gdsbend.json"
    bad_summary = summarize_lvsdb(res_bad.report)
    assert bad_summary["matched"] is False and bad_summary["diagnostics"] is not None
    assert bad_summary["circuits"][0]["counts"]["devices"]
    assert bad_summary["circuits"][0]["examples"]["devices"]


def test_gdsbend_end_to_end_tie_bodies_tapless_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = lvs_engine.gdsbend_root()
    if root is None:
        pytest.skip("gdsbend checkout not available")

    from chipforge_asap7.devices import NandSpec, build_nand
    from chipforge_asap7.layout.layers import require_gdspy
    from chipforge_asap7.verification import run_hierarchical_lvs

    gdspy = require_gdspy()
    lib = gdspy.GdsLibrary(unit=1e-9, precision=1e-10)
    gdspy.current_library = lib
    build_nand(NandSpec(rows=((3, 3),), fingers=1, abut=False), name="ND2", lib=lib)
    gds = tmp_path / "nd2.gds"
    lib.write_gds(str(gds))

    cdl_a = tmp_path / "nd2_a.cdl"
    cdl_a.write_text(
        ".SUBCKT ND2 A B Y VDD VSS\n"
        "MN0 Y A mid VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MN1 mid B VSS VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MP0 Y A VDD VDD pmos_rvt w=81n l=20n nfin=3\n"
        "MP1 Y B VDD VDD pmos_rvt w=81n l=20n nfin=3\n"
        ".ENDS\n"
    )
    cdl_b = tmp_path / "nd2_b.cdl"
    cdl_b.write_text(
        ".SUBCKT ND2 A B Y VDD VSS\n"
        "MN0 Y B mid VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MN1 mid A VSS VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MP0 Y A VDD VDD pmos_rvt w=81n l=20n nfin=3\n"
        "MP1 Y B VDD VDD pmos_rvt w=81n l=20n nfin=3\n"
        ".ENDS\n"
    )
    nor_cdl = tmp_path / "nor.cdl"
    nor_cdl.write_text(
        ".SUBCKT ND2 A B Y VDD VSS\n"
        "MN0 Y A VSS VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MN1 Y B VSS VSS nmos_rvt w=81n l=20n nfin=3\n"
        "MP0 Y A mid VDD pmos_rvt w=81n l=20n nfin=3\n"
        "MP1 mid B VDD VDD pmos_rvt w=81n l=20n nfin=3\n"
        ".ENDS\n"
    )

    monkeypatch.setenv("CHIPFORGE_LVS_ENGINE", "gdsbend")
    monkeypatch.setenv("CHIPFORGE_LVS_FALLBACK", "fail")

    # run_hierarchical_lvs uses --tie-bodies --mode sp: matches both series orders.
    for tag, cdl in (("a", cdl_a), ("b", cdl_b)):
        res = run_hierarchical_lvs(gds, cdl, tmp_path / f"hier_{tag}", cell_name="ND2")
        assert res.matched and res.failing == ()
        assert res.lvs.report.name == "layout.gdsbend.json"
        assert extracted_pins(res.lvs) == {"A", "B", "Y", "VDD", "VSS"}

    # Wrong gate topology still fails closed with mismatch under --tie-bodies.
    res_nor = run_hierarchical_lvs(gds, nor_cdl, tmp_path / "hier_nor", cell_name="ND2")
    assert not res_nor.matched and res_nor.failing == ("ND2",)
    assert res_nor.lvs.report.name == "layout.gdsbend.json"
    assert res_nor.summary["diagnostics"] is not None
    desc = res_nor.describe()
    assert "LVS MISMATCH: ND2" in desc
    assert "layout " in desc and "reference " in desc

    # run_lvs(..., asap7_standard_cell=True) passes --tie-bodies in strict parallel mode:
    # exactly one series order matches (the drawn one), and the swapped one fails.
    r_a = run_lvs(gds, cdl_a, tmp_path / "par_a", cell_name="ND2", asap7_standard_cell=True)
    r_b = run_lvs(gds, cdl_b, tmp_path / "par_b", cell_name="ND2", asap7_standard_cell=True)
    assert r_a.report.name == "layout.gdsbend.json" and r_b.report.name == "layout.gdsbend.json"
    assert (r_a.matched, r_b.matched).count(True) == 1


def test_summarize_gdsbend_report_diagnostics_and_describe(tmp_path: Path) -> None:
    from chipforge_asap7.verification.lvs_report import HierarchicalLVSResult

    report = tmp_path / "layout.gdsbend.json"
    report.write_text(
        json.dumps(
            {
                "format": lvs_engine.REPORT_FORMAT,
                "status": "mismatch",
                "matched": False,
                "reason": "parent_count_mismatch",
                "top": "TOP_TILE",
                "subckt": "TOP_TILE",
                "extracted_pins": ["A", "VDD", "VSS", "Y"],
                "renamed_pins": [],
                "counts": {"leaves": 4},
                "diagnostics": {
                    "stage": "parent",
                    "cell": "TOP_TILE",
                    "diff_kind": "parent_count_mismatch",
                    "counts": {
                        "gds_nets": 10,
                        "cdl_nets": 11,
                        "gds_devices": 0,
                        "cdl_devices": 0,
                        "gds_ports": 4,
                        "cdl_ports": 4,
                        "gds_insts": 7,
                        "cdl_insts": 6,
                    },
                    "ports": {
                        "only_gds": [],
                        "only_cdl": [],
                        "shorted_gds": [["VSS", "Y"]],
                        "shorted_cdl": [],
                        "split_ports": [],
                    },
                    "supply_shorts": [
                        {"supply": "VSS", "kind": "port", "name": "Y", "count": 1},
                        {"supply": "VDD", "kind": "inst_pin", "name": "INVX1.pin1", "count": 2},
                    ],
                    "device_diffs": [],
                    "inst_diffs": [{"model": "DECAPX10_ASAP7_75T_R", "gds": 2, "cdl": 1}],
                    "imbalance": {
                        "kind": "net",
                        "gds_count": 1,
                        "cdl_count": 2,
                        "gds_examples": [
                            {
                                "name": "n4",
                                "degree": 3,
                                "incident": ["u0(INVX1)"],
                                "x_nm": 120.5,
                                "y_nm": 54,
                            }
                        ],
                        "cdl_examples": [
                            {"name": "wl_0", "degree": 2, "incident": ["X0(INVX1)"]}
                        ],
                    },
                },
            }
        )
    )
    summary = lvs_engine.summarize_gdsbend_report(report)
    assert summary["matched"] is False
    c = summary["circuits"][0]
    assert c["counts"]["pins"]["shorted_layout"] == 1
    assert c["counts"]["subcircuits"] == {"layout": 7, "reference": 6}
    assert c["counts"]["nets"]["imbalanced_layout"] == 1
    assert "@(120.5nm,54nm)" in c["examples"]["nets"][0][0]
    assert len(c["supply_shorts"]) == 2
    assert c["supply_shorts"][1] == {
        "supply": "VDD",
        "circuit": "INVX1",
        "pin": "pin1",
        "count": 2,
    }

    fake_lvs = LVSResult(False, 1, report, tmp_path / "pins", tmp_path / "log", ())
    hr = HierarchicalLVSResult(
        matched=False, lvs=fake_lvs, summary=summary, failing=("TOP_TILE",)
    )
    desc = hr.describe()
    assert "LVS MISMATCH: TOP_TILE" in desc
    assert "DECAPX10_ASAP7_75T_R x2" in desc
    assert "@(120.5nm,54nm)" in desc
    assert "VDD <- INVX1.pin1 x2" in desc
    assert "VSS <- TOP_TILE.Y x1" in desc


def test_schematic_devices_counts_through_the_hierarchy(tmp_path: Path) -> None:
    cdl = tmp_path / "macro.cdl"
    cdl.write_text(
        "* leaf\n"
        ".SUBCKT inv A Y VDD VSS\n"
        "M0 Y A VSS VSS nmos_rvt nfin=2 l=20n\n"
        "M1 Y A VDD VDD pmos_rvt\n"
        "+ nfin=2 l=20n\n"
        ".ENDS inv\n"
        ".subckt ROW A Y VDD VSS\n"
        "X0 A N VDD VSS INV\n"
        "X1 N Y VDD VSS inv / \n"
        "Xpad Y VSS decap_not_in_this_file\n"
        "Mk Y A VSS VSS nmos_rvt nfin=1 l=20n\n"
        ".ends\n"
        ".SUBCKT top A Y VDD VSS\n"
        "Xr0 A M VDD VSS row\n"
        "Xr1 M Y VDD VSS row nf=1\n"
        ".ENDS\n"
    )
    # A row is two inverters and a keeper; the top is two rows.
    assert lvs_engine.schematic_devices(cdl, "row") == 5
    assert lvs_engine.schematic_devices(cdl, "TOP") == 10
    assert lvs_engine.schematic_devices(cdl) == 10  # the last subcircuit
    assert lvs_engine.schematic_devices(cdl, "missing") is None
    assert lvs_engine.schematic_devices(tmp_path / "absent.cdl") is None


def test_search_budget_scales_with_the_schematic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CHIPFORGE_GDSBEND_BUDGET", raising=False)
    leaf = "".join(f"M{i} Y A VSS VSS nmos_rvt nfin=2 l=20n\n" for i in range(10))
    rows = "".join(f"X{i} A Y VDD VSS leaf\n" for i in range(3000))
    cdl = tmp_path / "big.cdl"
    cdl.write_text(
        f".SUBCKT leaf A Y VDD VSS\n{leaf}.ENDS\n"
        f".SUBCKT big A Y VDD VSS\n{rows}.ENDS\n"
    )
    assert lvs_engine.schematic_devices(cdl, "big") == 30_000
    assert lvs_engine.search_budget(cdl, "big") == lvs_engine.BUDGET_PER_DEVICE * 30_000
    # A small cell keeps gdsbend's own default as the floor.
    assert lvs_engine.search_budget(cdl, "leaf") == lvs_engine.GDSBEND_DEFAULT_BUDGET
    # An unreadable schematic leaves the budget to gdsbend.
    assert lvs_engine.search_budget(tmp_path / "absent.cdl", "big") is None

    monkeypatch.setenv("CHIPFORGE_GDSBEND_BUDGET", "5000")
    assert lvs_engine.search_budget(cdl, "big") == 5000
    monkeypatch.setenv("CHIPFORGE_GDSBEND_BUDGET", "0")
    with pytest.raises(ValueError, match="CHIPFORGE_GDSBEND_BUDGET"):
        lvs_engine.search_budget(cdl, "big")


def test_run_gdsbend_passes_and_records_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "gdsbend"
    (root / "tools").mkdir(parents=True)
    (root / "tools/asap7_lvs.py").write_text("# stand-in\n")
    monkeypatch.setenv("CHIPFORGE_GDSBEND", str(root))
    monkeypatch.delenv("CHIPFORGE_GDSBEND_BUDGET", raising=False)
    gds = tmp_path / "a.gds"
    gds.write_bytes(b"gds")
    devices = "".join(f"M{i} Y A VSS VSS nmos_rvt nfin=2 l=20n\n" for i in range(40_000))
    cdl = tmp_path / "a.cdl"
    cdl.write_text(f".SUBCKT TOP A Y VDD VSS\n{devices}.ENDS\n")
    seen: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> object:
        seen.append(command)
        report = Path(command[command.index("--report") + 1])
        report.write_text(json.dumps({"format": lvs_engine.REPORT_FORMAT, "matched": True}))

        class Done:
            returncode = 0
            stdout = ""
            stderr = ""

        return Done()

    monkeypatch.setattr(lvs_engine.subprocess, "run", fake_run)
    status, doc, _, _, cmd = lvs_engine.run_gdsbend(
        gds, cdl, tmp_path / "out", cell_name="TOP", mode="sp", hier=True,
        tie_bodies=True, timeout=60,
    )  # fmt: skip
    assert status == "match"
    assert cmd[cmd.index("--budget") + 1] == "160000"
    assert doc["budget"] == 160_000


def test_summarize_pairs_gdsbend_ranked_imbalances(tmp_path: Path) -> None:
    def device(name: str, gate: str, nfin: int, **at: float) -> dict[str, object]:
        pins = {"d": "VDD", "g": gate, "s": "n869", "b": "VSS"}
        return {"name": name, "model": "nmos_sram", "nfin": nfin, "pins": pins, **at}

    layout_rwl3 = device("sp1", "RWL[3]", 2, x_nm=2025, y_nm=94.5)
    report = tmp_path / "layout.gdsbend.json"
    report.write_text(
        json.dumps(
            {
                "format": lvs_engine.REPORT_FORMAT,
                "status": "mismatch",
                "matched": False,
                "reason": "flat_mismatch",
                "top": "COL",
                "subckt": "COL",
                "extracted_pins": [],
                "renamed_pins": [],
                "counts": {},
                "diagnostics": {
                    "stage": "flat",
                    "cell": "COL",
                    "diff_kind": "device_count",
                    "counts": {"gds_devices": 10, "cdl_devices": 10, "gds_nets": 5, "cdl_nets": 5},
                    "ports": {},
                    "supply_shorts": [],
                    "device_diffs": [],
                    "inst_diffs": [],
                    "imbalance": {"kind": "device", "gds_count": 1, "cdl_count": 0,
                                  "gds_examples": [layout_rwl3], "cdl_examples": []},
                    "imbalances": [
                        {"kind": "device", "gds_count": 1, "cdl_count": 0,
                         "gds_examples": [layout_rwl3], "cdl_examples": []},
                        {"kind": "device", "gds_count": 1, "cdl_count": 0,
                         "gds_examples": [device("sp2", "RWL[4]", 2, x_nm=2079, y_nm=94.5)],
                         "cdl_examples": []},
                        {"kind": "device", "gds_count": 0, "cdl_count": 1,
                         "gds_examples": [], "cdl_examples": [device("sp9", "RWL[4]", 4)]},
                        {"kind": "net", "gds_count": 0, "cdl_count": 1, "gds_examples": [],
                         "cdl_examples": [{"name": "n286", "degree": 130, "incident": []}]},
                    ],
                },
            }
        )
    )  # fmt: skip
    c = lvs_engine.summarize_gdsbend_report(report)["circuits"][0]
    # Each class holds one side's excess; the summary sets the sides side by side.
    layout, reference = c["examples"]["devices"][0]
    assert "g=RWL[3]" in layout and "@(2025nm,94.5nm)" in layout
    assert "g=RWL[4]" in reference and "nfin=4" in reference
    assert "g=RWL[4]" in c["examples"]["devices"][1][0]
    assert c["counts"]["devices"]["imbalanced_layout"] == 2
    assert c["counts"]["devices"]["imbalanced_reference"] == 1
    assert c["examples"]["nets"] == [("(none)", "n286 deg=130")]
