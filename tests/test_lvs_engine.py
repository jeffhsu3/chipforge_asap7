"""Tests for optional gdsbend ASAP7 LVS engine, KLayout fallback, and shadow mode."""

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


def test_route_policy_rejects_incompatible_flags(tmp_path: Path) -> None:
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
    assert spec is not None and spec["mode"] == "parallel" and spec["hier"] is True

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
        tie_bodies=True,
        merge_fin_diffusion=True,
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
