"""Choose the ASAP7 LVS engine: gdsbend with KLayout as fallback, or KLayout.

Mirrors ``chipforge_gt2n.verify.lvs_engine``.

What needs a verdict only asks for ``auto``, which is ``gdsbend`` if a checkout is
found and ``klayout`` if not: `run_hierarchical_lvs`, ``asap7 verify lvs`` and the
ROM and BROM packages.  A ``run_lvs`` call that names no engine runs in KLayout,
since its caller may read the ``.lvsdb`` or the extracted netlist.
``CHIPFORGE_LVS_ENGINE`` selects the engine for both kinds of call:

``klayout``
    KLayout with ``asap7.lvs``.
``gdsbend``
    gdsbend's native ASAP7 LVS (``tools/asap7_lvs.py engine`` in the checkout
    named by ``CHIPFORGE_GDSBEND`` or sibling ``../gdsbend``) for calls whose
    semantics match gdsbend (both physically tapped blocks and ``tie_bodies=True``
    tapless cells/SRAM macros via ``--tie-bodies``); KLayout for everything else
    (KPEX / LVSDB callers, per-fin unmerged diffusion, ``blank_circuits``, custom
    decks).  Writes a JSON report to ``layout.gdsbend.json`` instead of
    ``layout.lvsdb.gz``.
``shadow``
    KLayout decides and returns its normal result; gdsbend also runs on
    eligible calls and both verdicts and timings are appended to the JSON-lines
    file named by ``CHIPFORGE_LVS_SHADOW_LOG``.

gdsbend answers ``match``, ``mismatch``, ``undecided``, or ``unsupported``.  A
mismatch is a verdict.  ``undecided`` and ``unsupported`` fall back to KLayout
when ``CHIPFORGE_LVS_FALLBACK`` is ``klayout`` (default) and raise
:class:`LvsEngineError` when it is ``fail``.  Under ``auto`` so does a mismatch in
which the port names differ: gdsbend pairs ports by the labels of the layout's top
cell, KLayout by structure.

``CHIPFORGE_LVS_RECORD=<dir>`` copies every dispatched call's inputs and
results into ``<dir>`` for replay and benchmarking.

gdsbend's compare stops after a budget of search steps and answers
``undecided``.  Its own default, 100,000 steps, runs out at about as many
transistors, so every call passes ``--budget``: ``CHIPFORGE_GDSBEND_BUDGET``
when set, otherwise :data:`BUDGET_PER_DEVICE` steps per transistor of the
schematic's top cell, never below gdsbend's default.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .lvs import LVSResult

LOG = logging.getLogger(__name__)
ENGINES = ("klayout", "gdsbend", "shadow")
FALLBACKS = ("klayout", "fail")
REPORT_FORMAT = "gdsbend.asap7_lvs_report.v1"
CALIBRATED_DECK_SHA256 = (
    "18a34fc0efe2f841720b2c1f25b65a3e95aa0748d122395483d25c67ceb6e867"
)
EXIT = {0: "match", 1: "mismatch", 3: "undecided", 4: "unsupported"}
# gdsbend's own compare budget, in search steps, when no --budget is given.
GDSBEND_DEFAULT_BUDGET = 100_000
# A regular SRAM array takes about one step per transistor (6T 256x32: 56,557
# steps for 58,556); four leaves room for the search to backtrack.
BUDGET_PER_DEVICE = 4


class LvsEngineError(RuntimeError):
    """gdsbend could not decide and CHIPFORGE_LVS_FALLBACK=fail."""


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected(engine: str | None = None) -> str:
    """The engine of a call: the one it names, else ``CHIPFORGE_LVS_ENGINE``, else
    KLayout, or for ``auto`` gdsbend where a checkout is found."""
    named = None if engine == "auto" else engine
    value = named or os.environ.get("CHIPFORGE_LVS_ENGINE")
    if not value:
        found = engine == "auto" and gdsbend_root() is not None
        value = "gdsbend" if found else "klayout"
    if value not in ENGINES:
        raise ValueError(
            f"CHIPFORGE_LVS_ENGINE must be one of {ENGINES}, not {value!r}"
        )
    return value


def fallback() -> str:
    value = os.environ.get("CHIPFORGE_LVS_FALLBACK") or "klayout"
    if value not in FALLBACKS:
        raise ValueError(
            f"CHIPFORGE_LVS_FALLBACK must be one of {FALLBACKS}, not {value!r}"
        )
    return value


def gdsbend_root() -> Path | None:
    env = os.environ.get("CHIPFORGE_GDSBEND")
    if env:
        return Path(env).expanduser().resolve()
    # Convenience fallback for sibling checkout in /home/.../repos/gdsbend.
    sibling = Path(__file__).resolve().parents[4] / "gdsbend"
    if (sibling / "tools/asap7_lvs.py").is_file():
        return sibling
    return None


def is_gdsbend_report(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix != ".json" or not p.is_file():
        return False
    try:
        return json.loads(p.read_text()).get("format") == REPORT_FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def _fmt_coord(item: dict[str, Any]) -> str:
    if "x_nm" in item and "y_nm" in item:
        return f" @({item['x_nm']}nm,{item['y_nm']}nm)"
    return ""


def _fmt_diag_example(kind: str, item: dict[str, Any]) -> str:
    if kind == "device":
        pins = item.get("pins") or {}
        nfin = item.get("nfin")
        w = f"nfin={nfin}" if nfin is not None else f"w={item.get('width_nm', '?')}nm"
        pin_s = f"d={pins.get('d', '?')},g={pins.get('g', '?')},s={pins.get('s', '?')}"
        return f"{item.get('name', '?')} {item.get('model', '?')} {w} ({pin_s}){_fmt_coord(item)}"
    if kind == "inst":
        pin_s = ",".join(str(p) for p in (item.get("pins") or [])[:4])
        return f"{item.get('name', '?')} {item.get('model', '?')} ({pin_s}){_fmt_coord(item)}"
    inc = ",".join(str(x) for x in (item.get("incident") or [])[:2])
    inc_s = f" [{inc}]" if inc else ""
    return f"{item.get('name', '?')} deg={item.get('degree', 0)}{inc_s}{_fmt_coord(item)}"


def _zip_diag_examples(
    kind: str, gds_ex: Sequence[dict[str, Any]], cdl_ex: Sequence[dict[str, Any]]
) -> list[tuple[str, str]]:
    n = min(4, max(len(gds_ex), len(cdl_ex)))
    pairs: list[tuple[str, str]] = []
    for i in range(n):
        left = _fmt_diag_example(kind, gds_ex[i]) if i < len(gds_ex) else "(none)"
        right = _fmt_diag_example(kind, cdl_ex[i]) if i < len(cdl_ex) else "(none)"
        pairs.append((left, right))
    return pairs


def _imbalance_by_kind(diag: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """gdsbend's unmatched color classes, merged per kind (device, inst, net).

    Newer gdsbend lists its most specific classes, most specific first, as
    ``imbalances``.  A class there usually holds one side's excess only, so the
    layout's and the reference's examples come from different classes; merging
    them shows the two sides next to each other.  Older reports have only the
    single ``imbalance``.
    """
    classes = diag.get("imbalances")
    if not isinstance(classes, list) or not classes:
        single = diag.get("imbalance")
        classes = [single] if isinstance(single, dict) else []
    merged: dict[str, dict[str, Any]] = {}
    for imb in classes:
        if not isinstance(imb, dict):
            continue
        entry = merged.setdefault(
            str(imb.get("kind")),
            {"gds_count": 0, "cdl_count": 0, "gds_examples": [], "cdl_examples": []},
        )
        entry["gds_count"] += int(imb.get("gds_count", 0))
        entry["cdl_count"] += int(imb.get("cdl_count", 0))
        entry["gds_examples"].extend(imb.get("gds_examples") or [])
        entry["cdl_examples"].extend(imb.get("cdl_examples") or [])
    return merged


def summarize_gdsbend_report(report: str | Path) -> dict[str, Any]:
    """Translate a ``gdsbend.asap7_lvs_report.v1`` JSON report into ``summarize_lvsdb`` shape."""
    doc = json.loads(Path(report).read_text())
    matched = bool(doc.get("matched"))
    status = "match" if matched else "mismatch"
    top_name = doc.get("top") or ""
    subckt_name = doc.get("subckt") or ""
    diag = doc.get("diagnostics")
    raw_counts = dict(doc.get("counts", {}))

    counts: dict[str, dict[str, int]] = {}
    examples: dict[str, list[tuple[str, str]]] = {}
    supply_shorts: list[dict[str, Any]] = []
    circuit_layout = top_name
    circuit_ref = subckt_name

    if isinstance(diag, dict) and not matched:
        stage = diag.get("stage")
        cell = diag.get("cell") or top_name
        if stage == "leaf" and cell:
            circuit_layout = cell
            circuit_ref = cell
        dc = diag.get("counts") or {}
        ports = diag.get("ports") or {}

        pin_ex: list[tuple[str, str]] = []
        for p in ports.get("only_gds") or []:
            pin_ex.append((str(p), "(missing)"))
        for p in ports.get("only_cdl") or []:
            pin_ex.append(("(missing)", str(p)))
        for grp in ports.get("shorted_gds") or []:
            pin_ex.append(("shorted:" + "=".join(str(x) for x in grp), "separate"))
        for grp in ports.get("shorted_cdl") or []:
            pin_ex.append(("separate", "shorted:" + "=".join(str(x) for x in grp)))
        for sp in ports.get("split_ports") or []:
            pin_ex.append(
                (f"split:{sp.get('name', '?')} ({sp.get('nets', '?')} nets)", str(sp.get("name", "?")))
            )
        if pin_ex or dc.get("gds_ports") != dc.get("cdl_ports"):
            pin_tally: dict[str, int] = {
                "layout": int(dc.get("gds_ports", 0)),
                "reference": int(dc.get("cdl_ports", 0)),
            }
            if ports.get("shorted_gds"):
                pin_tally["shorted_layout"] = len(ports["shorted_gds"])
            if ports.get("split_ports"):
                pin_tally["split_layout"] = len(ports["split_ports"])
            counts["pins"] = pin_tally
            if pin_ex:
                examples["pins"] = pin_ex[:4]

        by_kind = _imbalance_by_kind(diag)
        dev_imb = by_kind.get("device")
        dev_diffs = diag.get("device_diffs") or []
        dev_ex: list[tuple[str, str]] = []
        if dev_imb:
            dev_ex.extend(
                _zip_diag_examples("device", dev_imb["gds_examples"], dev_imb["cdl_examples"])
            )
        for d in dev_diffs:
            w = f"nfin={d['nfin']}" if d.get("nfin") is not None else f"w={d.get('width_nm', '?')}nm"
            spec = f"{d.get('model', '?')} L={d.get('length_nm', '?')}nm {w}"
            dev_ex.append((f"{spec} x{d.get('gds', 0)}", f"{spec} x{d.get('cdl', 0)}"))
        if dev_ex or dc.get("gds_devices") != dc.get("cdl_devices"):
            dev_tally: dict[str, int] = {
                "layout": int(dc.get("gds_devices", 0)),
                "reference": int(dc.get("cdl_devices", 0)),
            }
            if dev_imb:
                dev_tally["imbalanced_layout"] = dev_imb["gds_count"]
                dev_tally["imbalanced_reference"] = dev_imb["cdl_count"]
            counts["devices"] = dev_tally
            if dev_ex:
                examples["devices"] = dev_ex[:4]

        inst_imb = by_kind.get("inst")
        inst_diffs = diag.get("inst_diffs") or []
        inst_ex: list[tuple[str, str]] = []
        if inst_imb:
            inst_ex.extend(
                _zip_diag_examples("inst", inst_imb["gds_examples"], inst_imb["cdl_examples"])
            )
        for d in inst_diffs:
            inst_ex.append(
                (f"{d.get('model', '?')} x{d.get('gds', 0)}", f"{d.get('model', '?')} x{d.get('cdl', 0)}")
            )
        if inst_ex or dc.get("gds_insts") != dc.get("cdl_insts"):
            inst_tally: dict[str, int] = {
                "layout": int(dc.get("gds_insts", 0)),
                "reference": int(dc.get("cdl_insts", 0)),
            }
            if inst_imb:
                inst_tally["imbalanced_layout"] = inst_imb["gds_count"]
                inst_tally["imbalanced_reference"] = inst_imb["cdl_count"]
            counts["subcircuits"] = inst_tally
            if inst_ex:
                examples["subcircuits"] = inst_ex[:4]

        net_imb = by_kind.get("net")
        net_ex: list[tuple[str, str]] = []
        if net_imb:
            net_ex.extend(
                _zip_diag_examples("net", net_imb["gds_examples"], net_imb["cdl_examples"])
            )
        if net_ex or dc.get("gds_nets") != dc.get("cdl_nets"):
            net_tally: dict[str, int] = {
                "layout": int(dc.get("gds_nets", 0)),
                "reference": int(dc.get("cdl_nets", 0)),
            }
            if net_imb:
                net_tally["imbalanced_layout"] = net_imb["gds_count"]
                net_tally["imbalanced_reference"] = net_imb["cdl_count"]
            counts["nets"] = net_tally
            if net_ex:
                examples["nets"] = net_ex[:4]

        for s in diag.get("supply_shorts") or []:
            nm = str(s.get("name", "?"))
            if s.get("kind") == "inst_pin" and "." in nm:
                c_name, p_name = nm.split(".", 1)
            else:
                c_name, p_name = cell, nm
            supply_shorts.append(
                {
                    "supply": str(s.get("supply", "?")),
                    "circuit": c_name,
                    "pin": p_name,
                    "count": int(s.get("count", 1)),
                }
            )

    return {
        "matched": matched,
        "top": top_name,
        "engine": "gdsbend",
        "diagnostics": diag,
        "circuits": [
            {
                "layout": circuit_layout,
                "reference": circuit_ref,
                "status": status,
                "renamed_pins": list(doc.get("renamed_pins", [])),
                "counts": counts,
                "raw_counts": raw_counts,
                "examples": examples,
                "supply_shorts": supply_shorts,
                "reason": doc.get("reason"),
                "diagnostics": diag,
            }
        ],
    }


def extracted_pins(result: LVSResult) -> set[str]:
    """Return top-level extracted pin names from either a KLayout or gdsbend LVSResult."""
    if is_gdsbend_report(result.report):
        doc = json.loads(result.report.read_text())
        return set(doc.get("extracted_pins", []))
    return {
        line.removeprefix("* pin ").strip()
        for line in result.extracted_netlist.read_text().splitlines()
        if line.startswith("* pin ")
    }


def route(
    *,
    deck: str | Path | None,
    default_deck: Path,
    compare: bool,
    tie_bodies: bool,
    merge_fin_diffusion: bool,
    double_implant_is_tap: bool,
    blank_circuits: Sequence[str],
    allow_series_order: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Return ``(route_spec, reason)``; ``route_spec is None`` routes to KLayout."""
    if not compare:
        return None, "compare=False needs KLayout extraction"
    base_sha = digest(default_deck)
    if base_sha != CALIBRATED_DECK_SHA256:
        return None, "default asap7.lvs deck changed since gdsbend calibration"
    if deck is not None and Path(deck).resolve() != default_deck.resolve():
        return None, f"custom deck {Path(deck).name} is not calibrated for gdsbend"
    if not merge_fin_diffusion:
        return None, "merge_fin_diffusion=False (per-fin series nodes) needs KLayout"
    if not double_implant_is_tap:
        return None, "double_implant_is_tap=False needs KLayout"
    if blank_circuits:
        return None, "blank_circuits needs KLayout"
    hier = os.environ.get("CHIPFORGE_GDSBEND_HIER", "1").lower() not in (
        "0",
        "false",
        "no",
    )
    if tie_bodies and not hier:
        return None, "tie_bodies=True requires gdsbend hierarchical mode"
    mode = os.environ.get("CHIPFORGE_GDSBEND_MODE") or (
        "sp" if allow_series_order else "parallel"
    )
    return {
        "mode": mode,
        "hier": hier,
        "tie_bodies": tie_bodies,
    }, "calibrated asap7 deck"


def schematic_devices(schematic: str | Path, cell_name: str | None = None) -> int | None:
    """Transistors under ``cell_name`` in a SPICE/CDL netlist, through its hierarchy.

    ``cell_name`` defaults to the last subcircuit.  Names compare without case,
    as SPICE's do; a subcircuit the file does not define counts as none.
    Returns None when the file cannot be read or does not define the cell.
    """
    try:
        text = Path(schematic).read_text(errors="replace")
    except OSError:
        return None
    cells: dict[str, tuple[list[int], list[str]]] = {}
    current: str | None = None
    for line in re.sub(r"\n\+", " ", text).splitlines():
        tokens = line.split()
        if not tokens:
            continue
        head = tokens[0].upper()
        if head == ".SUBCKT" and len(tokens) > 1:
            current = tokens[1].upper()
            cells[current] = ([0], [])
        elif head == ".ENDS":
            current = None
        elif current is None:
            continue
        elif head[0] == "M":
            cells[current][0][0] += 1
        elif head[0] == "X":
            plain = [t for t in tokens[1:] if "=" not in t and t != "/"]
            if plain:
                cells[current][1].append(plain[-1].upper())
    if not cells:
        return None
    top = cell_name.upper() if cell_name else list(cells)[-1]
    if top not in cells:
        return None
    memo: dict[str, int] = {}

    def count(cell: str, path: frozenset[str]) -> int:
        if cell not in cells or cell in path:
            return 0
        if cell not in memo:
            own, children = cells[cell]
            memo[cell] = own[0] + sum(count(c, path | {cell}) for c in children)
        return memo[cell]

    return count(top, frozenset())


def search_budget(schematic: str | Path, cell_name: str | None) -> int | None:
    """The ``--budget`` for one gdsbend compare, or None to leave gdsbend's default.

    ``CHIPFORGE_GDSBEND_BUDGET`` when set; otherwise :data:`BUDGET_PER_DEVICE`
    steps per transistor of the schematic's cell, at least
    :data:`GDSBEND_DEFAULT_BUDGET`.
    """
    value = os.environ.get("CHIPFORGE_GDSBEND_BUDGET")
    if value:
        budget = int(value)
        if budget <= 0:
            raise ValueError(f"CHIPFORGE_GDSBEND_BUDGET must be positive, not {value!r}")
        return budget
    devices = schematic_devices(schematic, cell_name)
    if devices is None:
        return None
    return max(GDSBEND_DEFAULT_BUDGET, BUDGET_PER_DEVICE * devices)


def port_names_differ(
    status: str, doc: dict[str, Any], engine: str | None
) -> str | None:
    """Why a mismatch is no verdict for an ``auto`` call, if it is none.

    gdsbend pairs ports by name, from the labels of the layout's top cell; KLayout
    pairs them by structure, and callers that care about the names check them.
    Where the names differ, such a call gets KLayout's answer.
    """
    if (
        status != "mismatch"
        or engine != "auto"
        or os.environ.get("CHIPFORGE_LVS_ENGINE")
    ):
        return None
    ports = (doc.get("diagnostics") or {}).get("ports") or {}
    parts = [
        f"{what} {', '.join(ports[key])}"
        for key, what in (
            ("only_cdl", "the top cell has no label for"),
            ("only_gds", "the netlist has no port for"),
        )
        if ports.get(key)
    ]
    return "; ".join(parts) or None


def run_gdsbend(
    gds: str | Path,
    schematic: str | Path,
    output_dir: str | Path,
    *,
    cell_name: str | None,
    mode: str,
    hier: bool,
    tie_bodies: bool = False,
    timeout: float,
) -> tuple[str, dict[str, Any], Path, Path, tuple[str, ...]]:
    """Invoke ``tools/asap7_lvs.py engine``; returns ``(status, doc, report, log, cmd)``."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = out / "layout.gdsbend.json"
    log = out / "gdsbend_lvs.log"
    root = gdsbend_root()
    if root is None or not (root / "tools/asap7_lvs.py").is_file():
        msg = "CHIPFORGE_GDSBEND does not name a gdsbend checkout with tools/asap7_lvs.py"
        log.write_text(msg + "\n")
        return "error", {"reason": msg, "seconds": 0.0}, report, log, ()

    python = root / ".venv/bin/python"
    exe = str(python) if python.exists() else sys.executable
    threads = os.environ.get("CHIPFORGE_GDSBEND_THREADS", "4")
    command = [
        exe,
        str(root / "tools/asap7_lvs.py"),
        "engine",
        "--gds",
        str(Path(gds).expanduser().resolve()),
        "--cdl",
        str(Path(schematic).expanduser().resolve()),
        "--report",
        str(report),
        "--mode",
        mode,
        "--threads",
        threads,
        "--timeout",
        str(int(timeout)),
    ]
    if cell_name:
        command.extend(["--top", cell_name, "--subckt", cell_name])
    if not hier:
        command.append("--flat")
    else:
        command.append("--match-net-labels")
    if tie_bodies:
        command.append("--tie-bodies")
    budget = search_budget(schematic, cell_name)
    if budget is not None:
        command.extend(["--budget", str(budget)])

    report.unlink(missing_ok=True)
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        seconds = time.perf_counter() - start
        log.write_text(f"gdsbend timed out after {seconds:.2f}s\n")
        return (
            "undecided",
            {"reason": f"timeout_after_{int(timeout)}s", "seconds": seconds, "budget": budget},
            report,
            log,
            tuple(command),
        )
    seconds = time.perf_counter() - start
    log_text = completed.stdout + completed.stderr
    log.write_text(log_text)
    status = EXIT.get(completed.returncode)
    if status is None or not report.is_file():
        return (
            "error",
            {
                "reason": f"gdsbend exited {completed.returncode}: {log_text.strip()[-1500:]}",
                "seconds": seconds,
            },
            report,
            log,
            tuple(command),
        )
    doc = json.loads(report.read_text())
    doc["seconds"] = seconds
    doc["budget"] = budget
    return status, doc, report, log, tuple(command)


def _write_pin_stub(path: Path, top: str, pins: Sequence[str]) -> None:
    lines = [f"* cell {top}", *(f"* pin {pin}" for pin in pins), ""]
    path.write_text("\n".join(lines))


def dispatch_lvs(
    klayout_fn: Callable[[], LVSResult],
    *,
    gds: Path,
    schematic: Path,
    output_dir: Path,
    cell_name: str | None,
    deck: str | Path | None,
    default_deck: Path,
    compare: bool,
    tie_bodies: bool,
    merge_fin_diffusion: bool,
    double_implant_is_tap: bool,
    blank_circuits: Sequence[str],
    timeout: float,
    engine: str | None = None,
    allow_series_order: bool = False,
    caller: str = "run_lvs",
) -> LVSResult:
    """Dispatch one LVS invocation through ``klayout``, ``gdsbend``, or ``shadow``."""
    from .lvs import LVSResult

    chosen = selected(engine)
    record: dict[str, Any] = {
        "caller": caller,
        "engine": chosen,
        "top": cell_name or "",
    }

    def on_klayout() -> LVSResult:
        start = time.perf_counter()
        result = klayout_fn()
        record["klayout_matched"] = bool(result.matched)
        record["klayout_seconds"] = round(time.perf_counter() - start, 3)
        return result

    try:
        if chosen == "klayout":
            return on_klayout()

        spec, reason = route(
            deck=deck,
            default_deck=default_deck,
            compare=compare,
            tie_bodies=tie_bodies,
            merge_fin_diffusion=merge_fin_diffusion,
            double_implant_is_tap=double_implant_is_tap,
            blank_circuits=blank_circuits,
            allow_series_order=allow_series_order,
        )
        record["route"] = reason
        if spec is None:
            LOG.info("LVS of %s on KLayout: %s", cell_name, reason)
            record["routed"] = "klayout"
            result = on_klayout()
            if chosen == "shadow":
                shadow_log(record)
            return result

        record["spec"] = spec
        if chosen == "shadow":
            result = on_klayout()
            status, doc, _, _, _ = run_gdsbend(
                gds,
                schematic,
                output_dir,
                cell_name=cell_name,
                mode=spec["mode"],
                hier=spec["hier"],
                tie_bodies=spec["tie_bodies"],
                timeout=timeout,
            )
            record.update(
                gdsbend_status=status,
                gdsbend_matched=(status == "match")
                if status in ("match", "mismatch")
                else None,
                gdsbend_seconds=round(float(doc.get("seconds", 0.0)), 3),
                gdsbend_reason=doc.get("reason"),
                gdsbend_counts=doc.get("counts"),
                agree=(status == "match") == bool(result.matched)
                if status in ("match", "mismatch")
                else None,
            )
            shadow_log(record)
            return result

        # chosen == "gdsbend"
        status, doc, report, log, cmd = run_gdsbend(
            gds,
            schematic,
            output_dir,
            cell_name=cell_name,
            mode=spec["mode"],
            hier=spec["hier"],
            tie_bodies=spec["tie_bodies"],
            timeout=timeout,
        )
        if names := port_names_differ(status, doc, engine):
            status, doc["reason"] = "undecided", names
        record.update(
            gdsbend_status=status,
            gdsbend_matched=(status == "match")
            if status in ("match", "mismatch")
            else None,
            gdsbend_seconds=round(float(doc.get("seconds", 0.0)), 3),
            gdsbend_reason=doc.get("reason"),
        )
        if status in ("match", "mismatch"):
            record["routed"] = "gdsbend"
            pin_stub = output_dir / "layout_extracted.gdsbend.pins"
            _write_pin_stub(
                pin_stub,
                doc.get("top") or cell_name or "",
                doc.get("extracted_pins", ()),
            )
            return LVSResult(
                matched=(status == "match"),
                returncode=EXIT_CODE_FROM_STATUS[status],
                report=report,
                extracted_netlist=pin_stub,
                log=log,
                command=cmd,
            )

        message = f"gdsbend LVS of {cell_name} is {status}: {doc.get('reason')}"
        if fallback() == "fail":
            raise LvsEngineError(message)
        LOG.warning("%s; falling back to KLayout", message)
        record["routed"] = "klayout_fallback"
        return on_klayout()
    except Exception as error:
        record["error"] = repr(error)[-2000:]
        raise
    finally:
        try:
            record_call(
                record,
                gds=gds,
                schematic=schematic,
                cell_name=cell_name,
                tie_bodies=tie_bodies,
                merge_fin_diffusion=merge_fin_diffusion,
            )
        except OSError as error:
            LOG.warning("could not record LVS call: %s", error)


EXIT_CODE_FROM_STATUS = {v: k for k, v in EXIT.items()}


def shadow_log(row: dict[str, Any]) -> None:
    path = os.environ.get("CHIPFORGE_LVS_SHADOW_LOG")
    if not path:
        return
    entry = {
        "time": time.time(),
        "pid": os.getpid(),
        "test": os.environ.get("PYTEST_CURRENT_TEST"),
        **row,
    }
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")


def record_call(
    row: dict[str, Any],
    *,
    gds: Path,
    schematic: Path,
    cell_name: str | None,
    tie_bodies: bool,
    merge_fin_diffusion: bool,
) -> None:
    directory = os.environ.get("CHIPFORGE_LVS_RECORD")
    if not directory:
        return
    target = (
        Path(directory).expanduser()
        / f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    )
    target.mkdir(parents=True)
    shutil.copyfile(gds, target / "layout.gds")
    shutil.copyfile(schematic, target / "reference.cdl")
    meta = {
        "test": os.environ.get("PYTEST_CURRENT_TEST"),
        "argv": sys.argv,
        "cell_name": cell_name,
        "tie_bodies": tie_bodies,
        "merge_fin_diffusion": merge_fin_diffusion,
        **row,
    }
    (target / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
