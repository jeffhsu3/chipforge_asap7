"""The 6T macro's post-layout netlist, for its bench (`macro_bench`).

`extract_macro` runs the open PEX flow (`verification.pex.run_open_pex`) on
the macro flattened to one cell: KLayout's LVS against `periphery.macro_cdl`
flattened the same way, KPEX's distributed resistance, and (unless asked not
to) FasterCap's coupling capacitance.  The layout keeps only the macro's own
pin labels: the cells' labels, flattened, would name one net twice.

`bench_netlist` turns the extracted subcircuit into one the bench can drive
and probe by the schematic's names.  LVS pairs every extracted net with a
schematic net, so each extracted net takes its schematic name, as the
instance path ngspice gives the hierarchical netlist (``xbit0.xl_0_3.qb``);
one of its terminal nodes takes the bare name, so ``xm.xbit0.xl_0_3.qb`` is a
node of the extracted macro as of the schematic one.  A transistor with all
four terminals on one net (the replica's fills) is dropped, as
`macro_bench._drop_shorted` drops it from the schematic.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..verification.pex import PEXResult, run_open_pex
from .periphery import MacroSpec, macro_cdl

__all__ = ["bench_netlist", "extract_macro", "extracted", "flatten_cdl"]

FASTERCAP = Path("/home/jeff/iv4/repos/build/FasterCap")
_TERMINAL = re.compile(r"^(.*)\.(?:P|\$)\d+\.\d+$")


def _logical_lines(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        if line.startswith("+") and out:
            out[-1] += " " + line[1:].strip()
        else:
            out.append(line)
    return out


def flatten_cdl(text: str, top: str) -> str:
    """`top` with every instance dissolved: devices named, and their internal
    nets named, by instance path (``xbit0.xl_0_3.q``); parameters kept."""
    subs: dict[str, tuple[list[str], list[str]]] = {}
    current = None
    for line in _logical_lines(text):
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        word = s.split()[0].upper()
        if word == ".SUBCKT":
            parts = s.split()
            current = parts[1]
            subs[current] = (parts[2:], [])
        elif word == ".ENDS":
            current = None
        elif current is not None:
            subs[current][1].append(s)

    out: list[str] = []

    def expand(name: str, mapping: dict[str, str], prefix: str) -> None:
        def net(n: str) -> str:
            return mapping.get(n, n if n in ("VDD", "VSS", "0") else f"{prefix}{n}")

        for s in subs[name][1]:
            tok = s.split()
            if tok[0][0] in "Xx":
                args = [t for t in tok[1:] if "=" not in t]
                sub = args[-1]
                expand(sub, dict(zip(subs[sub][0], (net(n) for n in args[:-1]), strict=True)), f"{prefix}{tok[0]}.")
            elif tok[0][0] in "Mm":
                device = f"M{prefix}{tok[0][1:]}".replace(".", "_")
                out.append(" ".join([device, *(net(n) for n in tok[1:5]), *tok[5:]]))
            else:
                raise ValueError(f"{name}: no flattening for {s!r}")

    pins = subs[top][0]
    expand(top, {p: p for p in pins}, "")
    return "\n".join([f".SUBCKT {top} {' '.join(pins)}", *out, f".ENDS {top}", ".END", ""])


def extract_macro(
    spec: MacroSpec, out: Path, *, cells=None, capacitance: bool = True, mesh_area_um2: float = 1.0,
    tolerance: float = 0.1, fastercap: Path | None = None, threads: int | None = None, timeout: float = 86400,
) -> PEXResult:  # fmt: skip
    """Draw `spec`, flatten it and its netlist, and extract it into `out`."""
    import gdstk

    from .cells import load_cells
    from .macro import build_macro

    cells = load_cells() if cells is None else cells
    macro = build_macro(spec, cells)
    name = spec.name
    flat = macro.cell.copy(name, deep_copy=True).flatten()
    for label in list(flat.labels):
        flat.remove(label)
    for label in macro.cell.labels:
        flat.add(gdstk.Label(label.text, tuple(label.origin), layer=label.layer, texttype=label.texttype))
    library = gdstk.Library(unit=cells.library.unit, precision=cells.library.precision)
    library.add(flat)
    out.mkdir(parents=True, exist_ok=True)
    gds, cdl = out / f"{name}_flat.gds", out / f"{name}_flat.cdl"
    library.write_gds(str(gds))
    cdl.write_text(flatten_cdl(macro_cdl(spec), name))
    solver = fastercap or (FASTERCAP if FASTERCAP.is_file() else None)
    return run_open_pex(
        gds, cdl, out / "pex", cell_name=name, asap7_standard_cell=True, capacitance=capacitance,
        fastercap=solver, fastercap_threads=threads, capacitance_mesh_area_um2=mesh_area_um2,
        capacitance_tolerance=tolerance, timeout=timeout,
    )  # fmt: skip


def _schematic_names(lvsdb: Path) -> dict[str, str]:
    """Each extracted net's schematic name, through the LVS cross-reference."""
    import klayout.db as kdb

    lvs = kdb.LayoutVsSchematic()
    lvs.read(str(lvsdb))
    xref = lvs.xref()
    names: dict[str, str] = {}
    for circuits in xref.each_circuit_pair():
        for pair in xref.each_net_pair(circuits):
            layout, schematic = pair.first(), pair.second()
            if layout is not None and schematic is not None:
                names[layout.expanded_name()] = schematic.name or schematic.expanded_name()
    return names


def _node(name: str) -> str:
    return re.sub(r"[\[<](\d+)[\]>]", r"_\1", name).lower()


def extracted(out: Path, name: str) -> tuple[Path, Path] | None:
    """The post-layout netlist and LVS database `extract_macro` left in `out`, if any."""
    netlist, lvsdb = out / "pex" / f"{name}.post_layout.spice", out / "pex" / "lvs" / "layout.lvsdb.gz"
    return (netlist, lvsdb) if netlist.is_file() and lvsdb.is_file() else None


def bench_netlist(post_layout: Path, lvsdb: Path) -> tuple[str, set[str]]:
    """The extracted subcircuit with schematic net names, and the models it uses."""
    text = post_layout.read_text()
    names = _schematic_names(lvsdb)
    renamed: dict[str, str] = {}
    bare: set[str] = set()

    def net_of(token: str) -> str:
        token = token.replace("\\$", "$")
        found = _TERMINAL.match(token)
        return found.group(1) if found else token

    def schematic(net: str) -> str:
        if net in names:
            return _node(names[net])
        return f"n{net.lstrip('$')}" if net.startswith("$") else _node(net)

    def node(token: str) -> str:
        if token in renamed:
            return renamed[token]
        net = net_of(token)
        base = schematic(net)
        clean = token.replace("\\$", "$")
        if clean == net or base not in bare:
            new = base
        else:
            new = f"{base}.{_node(clean[len(net) + 1 :]).replace('$', 'w')}"
        bare.add(base)
        renamed[token] = new
        return new

    models: set[str] = set()
    lines: list[str] = []
    for line in _logical_lines(text):
        tok = line.split()
        if not tok or tok[0].startswith("*"):
            continue
        head = tok[0].upper()
        if head == ".SUBCKT":
            lines.append(" ".join([tok[0], tok[1], *(_node(p) for p in tok[2:])]))
            bare.update(_node(p) for p in tok[2:])
        elif head.startswith("."):
            lines.append(line)
        elif head[0] == "N":  # an OSDI transistor: N name d g s b model params
            terminals = tok[1:5]
            if len({schematic(net_of(t)) for t in terminals}) == 1:
                continue
            models.add(tok[5])
            lines.append(" ".join([tok[0], *(node(t) for t in terminals), *tok[5:]]))
        elif head[0] in "RC":
            lines.append(" ".join([tok[0], node(tok[1]), node(tok[2]), *tok[3:]]))
        else:
            raise ValueError(f"unexpected element in {post_layout}: {line[:80]!r}")
    return "\n".join(lines) + "\n", models
