"""Four-word blocked ROM with factored CGEN and explicit read phases.

Encoding and address order follow chipforge_gt2n's BROM compiler: column
selection uses the lowest address bits, followed by the two word-offset
bits, then the block index. The external phase interface permits measured
ASAP7 timing instead of importing GT2N's unqualified replica delays.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256

from ..devices.finfet import FinFETSpec
from .circuit import Circuit, Device, SelectorInstance
from .selector import array_height, default_selector_plan
from .selector import mid_tap_blocks as _mid_tap_blocks

BLOCK_SIZE = 4
CANDIDATES = 16
VALID_READ_MODES = ("two_phase", "edge_flow_through")


def _validate_keeper(fins, stack):
    if type(fins) is not int or type(stack) is not int:
        raise TypeError("keeper fins and stack must be integers")
    if fins not in (0, 1, 2, 3):
        raise ValueError("keeper_fins must be 0 (disabled), 1, 2 or 3")
    if stack not in (1, 2, 3, 4):
        raise ValueError("keeper_stack must be between 1 and 4")


class _BromCircuit(Circuit):
    """Circuit extension supporting mixed-Vt cells and selective-precharge replica hooks."""

    def __init__(
        self,
        name: str,
        pins: tuple[str, ...],
        fins: int = 2,
        vt: str = "rvt",
        *,
        array_vt: str | None = None,
        selective_precharge: bool = False,
    ):
        super().__init__(name, pins, fins, vt)
        self._array_vt = vt if array_vt is None else array_vt
        self._selective_precharge = selective_precharge
        self._sp_readyn_rewired = False

    def fet(
        self,
        pmos: bool,
        d: str,
        g: str,
        s: str,
        *,
        fins: int | None = None,
        vt: str | None = None,
    ) -> None:
        eff_vt = vt
        if eff_vt is None and not pmos and d == "RBL" and s == "VSS":
            # Keep replica selector strip devices pinned to the selector array's Vt (e.g. "rvt").
            eff_vt = self._array_vt
        if (
            self._selective_precharge
            and pmos
            and d == "RBL"
            and g == "PRECHN"
            and s == "VDD"
        ):
            # In selective-precharge mode, PRECHN serves as AL_HOLD while PRECH_SELN
            # pulses to precharge the selected way and replica bitline RBL.
            g = "PRECH_SELN"
        spec = self.p if pmos else self.n
        if fins is not None and fins != spec.fins:
            spec = replace(spec, fins=fins)
        if eff_vt is not None and eff_vt != spec.vt:
            spec = replace(spec, vt=eff_vt)
        self.devices.append(
            Device(
                f"M{len(self.devices)}",
                spec,
                (d, g, s, "VDD" if pmos else "VSS"),
            )
        )
        if (
            self._selective_precharge
            and not self._sp_readyn_rewired
            and d == "RVALID"
        ):
            self._rewire_sp_readyn_to_rvalid()

    def _rewire_sp_readyn_to_rvalid(self) -> None:
        target_names = set()
        for role, members in self.placement_groups:
            if role == "controller_sp_readyn":
                target_names.update(members)
        if not target_names:
            return
        self.devices = [
            replace(
                dev,
                nodes=(
                    dev.nodes[0],
                    "RVALID" if dev.nodes[1] == "READ_READY" else dev.nodes[1],
                    dev.nodes[2],
                    dev.nodes[3],
                ),
            )
            if dev.name in target_names
            else dev
            for dev in self.devices
        ]
        self._sp_readyn_rewired = True


def spec_feature_tags(spec: BromSpec) -> str:
    """Canonical cell-name tags for non-default Phase P2B-1 features (empty when default)."""
    tags = ""
    if spec.periph_vt is not None and spec.periph_vt != spec.vt:
        tags += f"_p{spec.periph_vt}"
    if spec.read_mode == "edge_flow_through":
        tags += "_ft"
    if spec.selective_precharge:
        tags += "_sp"
    if spec.chip_enable:
        tags += "_ce"
    if spec.m5_mesh:
        tags += (
            "_mesh"
            if spec.m5_mesh_pitch_um == 10.0
            else f"_mesh{spec.m5_mesh_pitch_um:g}".replace(".", "p")
        )
    if spec.auto_size:
        tags += "_sz"
    return tags


@dataclass(frozen=True)
class BromSpec:
    depth: int = 16
    bits: int = 8
    ways: int = 1
    fins: int = 2
    vt: str = "rvt"
    keeper_fins: int = 0
    keeper_stack: int = 2
    registered_output: bool = False
    banks: int = 1
    periph_vt: str | None = None
    chip_enable: bool = False
    read_mode: str = "two_phase"
    selective_precharge: bool = False
    m5_mesh: bool = False
    m5_mesh_pitch_um: float = 10.0
    auto_size: bool = False

    def __post_init__(self) -> None:
        for field in (
            "depth",
            "bits",
            "ways",
            "fins",
            "keeper_fins",
            "keeper_stack",
            "banks",
        ):
            if type(getattr(self, field)) is not int:
                raise TypeError(f"{field} must be an integer")
        for field in (
            "registered_output",
            "chip_enable",
            "selective_precharge",
            "m5_mesh",
            "auto_size",
        ):
            if type(getattr(self, field)) is not bool:
                raise TypeError(f"{field} must be a bool")
        if type(self.read_mode) is not str or self.read_mode not in VALID_READ_MODES:
            raise ValueError(
                f"read_mode must be one of {VALID_READ_MODES}, got {self.read_mode!r}"
            )
        if self.read_mode == "edge_flow_through" and self.registered_output:
            raise ValueError(
                "edge_flow_through holds Q in the sample latches and omits registered_output"
            )
        if self.periph_vt is not None:
            if type(self.periph_vt) is not str:
                raise TypeError("periph_vt must be a string or None")
            FinFETSpec(fins=self.fins, vt=self.periph_vt)
        if (
            isinstance(self.m5_mesh_pitch_um, bool)
            or not isinstance(self.m5_mesh_pitch_um, (int, float))
            or not math.isfinite(self.m5_mesh_pitch_um)
            or self.m5_mesh_pitch_um <= 0
        ):
            raise ValueError(
                f"m5_mesh_pitch_um must be a finite positive number, got {self.m5_mesh_pitch_um!r}"
            )
        _validate_keeper(self.keeper_fins, self.keeper_stack)
        if self.ways not in (1, 2, 4, 8):
            raise ValueError("ways must be 1, 2, 4, or 8")
        if self.selective_precharge and self.ways == 1:
            raise ValueError("selective_precharge requires ways > 1")
        if self.banks not in (1, 2):
            raise ValueError("banks must be 1 or 2")
        if self.depth < 4 * self.ways or self.depth % (4 * self.ways):
            raise ValueError("depth must be a positive multiple of 4 * ways")
        if self.banks == 2 and self.blocks < 2:
            raise ValueError("dual-bank BROM requires at least 2 blocks")
        if self.bits < 1:
            raise ValueError("bits must be positive")
        FinFETSpec(fins=self.fins, vt=self.vt)
        plan = default_selector_plan(self.fins, self.vt)
        if self.banks == 2:
            _mid_tap_blocks(self.bottom_blocks, block_height=plan.height)
            _mid_tap_blocks(self.top_blocks, block_height=plan.height)
        else:
            _mid_tap_blocks(self.blocks, block_height=plan.height)

    @property
    def effective_periph_vt(self) -> str:
        """Threshold flavor for bank periphery, center spine, and CGEN lanes."""
        return self.vt if self.periph_vt is None else self.periph_vt

    @property
    def blocks(self) -> int:
        return self.depth // (4 * self.ways)

    @property
    def bottom_blocks(self) -> int:
        """Blocks placed in the lower half-array (0 for single-bank macros)."""
        if self.banks == 1:
            return 0
        row_bits = self.address_bits - (self.column_bits + 2)
        return 1 << (row_bits - 1)

    @property
    def top_blocks(self) -> int:
        """Blocks placed in the upper half-array (all blocks when banks=1)."""
        return self.blocks - self.bottom_blocks

    @property
    def replica_blocks(self) -> int:
        """Longest single-bitline block count tracked by the replica strip."""
        return self.blocks if self.banks == 1 else self.bottom_blocks

    @property
    def mid_tap_blocks(self) -> tuple[int, ...]:
        """Block boundaries where periodic p+ substrate mid-tap rows sit."""
        plan = default_selector_plan(self.fins, self.vt)
        return _mid_tap_blocks(self.replica_blocks, block_height=plan.height)

    @property
    def array_height_nm(self) -> int:
        """Total selector array core height (nm), including periodic mid-tap rows."""
        plan = default_selector_plan(self.fins, self.vt)
        if self.banks == 2:
            return array_height(plan, self.bottom_blocks) + array_height(
                plan, self.top_blocks
            )
        return array_height(plan, self.blocks)

    @property
    def columns(self) -> int:
        return self.bits * self.ways

    @property
    def left_columns(self) -> int:
        """Columns in the dense floorplan's left half; its own candidates."""
        return (self.bits // 2) * self.ways

    @property
    def half_columns(self) -> int:
        """Most selector gates one candidate driver can carry in either half."""
        return max(self.left_columns, self.columns - self.left_columns)

    @property
    def address_bits(self) -> int:
        return (self.depth - 1).bit_length()

    @property
    def column_bits(self) -> int:
        return self.ways.bit_length() - 1

    @property
    def pins(self) -> tuple[str, ...]:
        return (
            *(f"A[{i}]" for i in range(self.address_bits)),
            "PRECHN",
            "EVAL",
            "SAMPLE",
            *(f"Q[{i}]" for i in range(self.bits)),
            "VDD",
            "VSS",
        )

    def decode(self, address: int) -> tuple[int, int, int]:
        if type(address) is not int or not 0 <= address < self.depth:
            raise ValueError(f"address must be in 0..{self.depth - 1}")
        row, way = divmod(address, self.ways)
        block, offset = divmod(row, 4)
        return block, offset, way


def selector_map(spec: BromSpec, words: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    if len(words) != spec.depth:
        raise ValueError(f"expected {spec.depth} words")
    if any(type(w) is not int or not 0 <= w < (1 << spec.bits) for w in words):
        raise ValueError(f"words must be unsigned {spec.bits}-bit integers")
    return tuple(
        tuple(
            sum(
                ((words[(4 * block + offset) * spec.ways + way] >> bit) & 1) << offset
                for offset in range(4)
            )
            for bit in range(spec.bits)
            for way in range(spec.ways)
        )
        for block in range(spec.blocks)
    )


def _decode(
    c: Circuit,
    literals: Sequence[str],
    prefix: str,
    count: int,
    *,
    out_fins: int | None = None,
) -> None:
    """Shared binary prefix tree; absent addresses have no decoded output."""
    complements = []
    for a in literals:
        an = c.node()
        c.inv(a, an)
        complements.append(an)
    cache: dict[tuple[int, int], str] = {}

    def term(width: int, value: int) -> str:
        if width == 0:
            return "VDD"
        key = width, value
        if key not in cache:
            literal = (
                literals[width - 1]
                if value >> (width - 1) & 1
                else complements[width - 1]
            )
            if width == 1:
                cache[key] = literal
            else:
                cache[key] = c.node()
                c.and2(
                    term(width - 1, value & ((1 << (width - 1)) - 1)),
                    literal,
                    cache[key],
                )
        return cache[key]

    for value in range(count):
        src = term(len(literals), value)
        dst = f"{prefix}<{value}>"
        if out_fins is not None and out_fins > c.n.fins:
            from .sizing import add_sized_inv

            mid = c.node()
            add_sized_inv(
                c, src, mid, min(4, max(c.n.fins, out_fins // 2)), f"dec_{prefix}_{value}_pre"
            )
            add_sized_inv(c, mid, dst, out_fins, f"dec_{prefix}_{value}_drv")
        else:
            c.buffer(src, dst)


def add_g_generator(c: Circuit, a0: str, a1: str) -> None:
    """GT2N's sixteen two-input functions, implemented with ASAP7 devices."""
    n0, n1 = c.node(), c.node()
    c.inv(a0, n0)
    c.inv(a1, n1)
    for k, source in ((0, "VSS"), (3, n1), (5, n0), (10, a0), (12, a1), (15, "VDD")):
        c.buffer(source, f"G<{k}>")
    for k, a, b in ((1, a1, a0), (2, a1, n0), (4, n1, a0)):
        c.nor(a, b, f"G<{k}>")
    for k, a, b in ((7, a1, a0), (11, a1, n0), (13, n1, a0)):
        c.nand(a, b, f"G<{k}>")
    c.and2(a1, a0, "G<8>")
    c.or2(a1, a0, "G<14>")
    c.xor(a1, a0, "G<6>")
    c.inv("G<6>", "G<9>")


def cgen_circuit(fins: int = 2, vt: str = "rvt") -> Circuit:
    pins = (
        "SEL",
        *(f"G<{k}>" for k in range(16)),
        *(f"C<{k}>" for k in range(16)),
        "VDD",
        "VSS",
    )
    c = Circuit(f"brom_cgen_f{fins}_{vt}", pins, fins, vt)
    for k in range(16):
        # SEL is on the ground side of the NAND stack, as in GT2N.
        start = len(c.devices)
        c.and2(f"G<{k}>", "SEL", f"C<{k}>")
        c.group_since(f"candidate_{k}", start)
    return c


def decoder_circuit(spec: BromSpec) -> Circuit:
    csel_pins = (
        (*(f"CSEL<{w}>" for w in range(4)), *(f"CSEL_H<{w}>" for w in range(2)))
        if spec.ways == 8
        else tuple(f"CSEL<{w}>" for w in range(spec.ways))
    )
    pins = (
        *(f"A<{i}>" for i in range(spec.address_bits)),
        "EVAL",
        "PRECHN",
        *(f"G<{k}>" for k in range(16)),
        *(f"SEL<{b}>" for b in range(spec.blocks)),
        *csel_pins,
        "VDD",
        "VSS",
    )
    pvt = spec.effective_periph_vt
    c = Circuit(
        f"brom_decode_{spec.depth}_m{spec.ways}_f{spec.fins}_{pvt}",
        pins,
        spec.fins,
        pvt,
    )
    _add_decoder(c, spec)
    return c


def _add_decoder(
    c: Circuit, spec: BromSpec, address: str = "A", *, csel_fins: int | None = None
) -> None:
    shift = spec.column_bits
    add_g_generator(c, f"{address}<{shift}>", f"{address}<{shift + 1}>")
    if spec.ways == 8:
        _decode(c, [f"{address}<0>", f"{address}<1>"], "CSEL", 4, out_fins=csel_fins)
        _decode(c, [f"{address}<2>"], "CSEL_H", 2, out_fins=csel_fins)
    else:
        _decode(
            c,
            [f"{address}<{i}>" for i in range(shift)],
            "CSEL",
            spec.ways,
            out_fins=csel_fins,
        )
    _decode(
        c,
        [f"{address}<{i}>" for i in range(shift + 2, spec.address_bits)],
        "BLOCK",
        spec.blocks,
    )
    c.and2("EVAL", "PRECHN", "evaluate")
    for block in range(spec.blocks):
        c.and2(f"BLOCK<{block}>", "evaluate", f"SEL<{block}>")


def add_readout(
    c,
    bitline,
    output,
    *,
    keeper_fins=0,
    keeper_stack=2,
    prechn: str = "PRECHN",
    prech_fins: int | None = None,
    sense_p_fins: int | None = None,
    sense_n_fins: int | None = None,
):
    """Precharge, inverter, and optional weak positive-feedback PMOS path.

    All keeper gates use the inverted bitline. Series devices allow weaker
    drive than the minimum single-fin transistor; every bulk stays at VDD.
    When ``sense_p_fins`` / ``sense_n_fins`` are supplied (e.g. hi-skewed
    ``4p/1n`` or ``5p/1n``), raises the sense trip point and boosts ``DOUT``
    rising drive into the column mux.
    """
    c.fet(True, bitline, prechn, "VDD", fins=prech_fins)
    if sense_p_fins is None and sense_n_fins is None:
        c.inv(bitline, output)
    else:
        c.fet(False, output, bitline, "VSS", fins=sense_n_fins)
        c.fet(True, output, bitline, "VDD", fins=sense_p_fins)
    source = "VDD"
    for stage in range(keeper_stack if keeper_fins else 0):
        drain = bitline if stage == keeper_stack - 1 else c.node()
        c.fet(True, drain, output, source, fins=keeper_fins)
        source = drain


def add_dual_readout(
    c,
    bl_bot,
    bl_top,
    output,
    *,
    keeper_fins=0,
    keeper_stack=2,
    prechn: str = "PRECHN",
    prech_fins: int | None = None,
    sense_p_fins: int | None = None,
    sense_n_fins: int | None = None,
):
    """Dual-bank precharge, 4T NAND2 bitline merge, and optional weak keepers.

    Only one half-bank evaluates per read, so the unselected half's bitline
    stays precharged at VDD and ``NAND2(BL_BOT, BL_TOP)`` merges both halves
    with the same polarity as a single-bank readout inverter.
    """
    c.fet(True, bl_bot, prechn, "VDD", fins=prech_fins)
    c.fet(True, bl_top, prechn, "VDD", fins=prech_fins)
    if sense_p_fins is None and sense_n_fins is None:
        c.nand(bl_bot, bl_top, output)
    else:
        mid = c.node()
        c.fet(False, output, bl_bot, mid, fins=sense_n_fins)
        c.fet(False, mid, bl_top, "VSS", fins=sense_n_fins)
        c.fet(True, output, bl_bot, "VDD", fins=sense_p_fins)
        c.fet(True, output, bl_top, "VDD", fins=sense_p_fins)
    if keeper_fins:
        for bitline in (bl_bot, bl_top):
            source = "VDD"
            for stage in range(keeper_stack):
                drain = bitline if stage == keeper_stack - 1 else c.node()
                c.fet(True, drain, output, source, fins=keeper_fins)
                source = drain


def add_mux2(
    c: Circuit, data: Sequence[str], select: Sequence[str], output: str
) -> None:
    """10T static sum of two products, matching mux4's polarity and non-one-hot semantics."""
    inverted = c.node()
    c.aoi22(data[0], select[0], data[1], select[1], inverted)
    c.inv(inverted, output)


def add_mux8(
    c: Circuit,
    data: Sequence[str],
    select_lo: Sequence[str],
    select_hi: Sequence[str],
    output: str,
) -> None:
    """50T static 8:1 mux (two mux4 sub-muxes + mux2 combine), matching mux4 semantics."""
    lo, hi = c.node(), c.node()
    c.mux4(data[:4], select_lo, lo)
    c.mux4(data[4:], select_lo, hi)
    add_mux2(c, (lo, hi), select_hi, output)


def output_circuit(
    fins: int = 2, vt: str = "rvt", *, keeper_fins=0, keeper_stack=2
) -> Circuit:
    _validate_keeper(keeper_fins, keeper_stack)
    name = f"brom_output_f{fins}_{vt}"
    if keeper_fins:
        name += f"_k{keeper_fins}s{keeper_stack}"
    c = Circuit(name, ("BL", "PRECHN", "DOUT", "VDD", "VSS"), fins, vt)
    add_readout(c, "BL", "DOUT", keeper_fins=keeper_fins, keeper_stack=keeper_stack)
    c.group_since("readout_0", 0)
    return c


def _build_macro_core(spec: BromSpec, words: Sequence[int]) -> Circuit:
    """Build the core B-ROM macro circuit (selector array + periphery + dual-NOR2 CGEN).

    Shared by external-phase ``macro_circuit`` and controller-integrated
    ``clocked_macro_circuit`` / ``self_timed_macro_circuit``. Keeps the selector
    array strictly at ``spec.vt`` while promoting periphery, spine, and CGEN to
    ``spec.effective_periph_vt``, and wires way-gated ``PRECHN_W<w>`` prechargers
    when ``spec.selective_precharge`` is enabled.
    """
    mapping = selector_map(spec, words)
    digest = sha256(repr(mapping).encode()).hexdigest()[:12]
    bank_tag = f"_b{spec.banks}" if spec.banks > 1 else ""
    feat_tags = spec_feature_tags(spec)
    pvt = spec.effective_periph_vt
    c = _BromCircuit(
        f"brom_compact_{spec.depth}x{spec.bits}_m{spec.ways}{bank_tag}_f{spec.fins}_{spec.vt}{feat_tags}_{digest}",
        spec.pins,
        spec.fins,
        pvt,
        array_vt=spec.vt,
        selective_precharge=spec.selective_precharge,
    )
    if spec.keeper_fins:
        c.name += f"_k{spec.keeper_fins}s{spec.keeper_stack}"
    sz = None
    if spec.auto_size:
        from .sizing import add_isolated_q_latch, add_sized_inv, size_brom

        sz = size_brom(spec)
        c.brom_sizing = sz
    address_open = c.node()
    c.inv("PRECHN", address_open)
    for i in range(spec.address_bits):
        start = len(c.devices)
        c.latch(f"A[{i}]", f"ADDR<{i}>", address_open, "PRECHN")
        c.group_since(f"address_{i}", start)
    _add_decoder(c, spec, "ADDR", csel_fins=(sz.csel_driver_fins if sz else None))
    if spec.selective_precharge:
        if spec.ways == 8:
            for hi in range(2):
                start = len(c.devices)
                c.and2("PRECH_SEL", f"CSEL_H<{hi}>", f"PRECH_H<{hi}>")
                c.group_since(f"prech_hi_{hi}", start)
            for way in range(8):
                if sz is not None and sz.prechn_driver_fins > spec.fins:
                    p_mid = c.node()
                    p_hi = c.node()
                    start = len(c.devices)
                    c.nand(f"PRECH_H<{way >> 2}>", f"CSEL<{way & 3}>", p_mid)
                    c.group_since(f"prech_way_{way}_nand", start)
                    add_sized_inv(
                        c,
                        p_mid,
                        p_hi,
                        min(4, max(spec.fins, sz.prechn_driver_fins // 2)),
                        f"prech_way_{way}_pre",
                    )
                    add_sized_inv(
                        c, p_hi, f"PRECHN_W<{way}>", sz.prechn_driver_fins, f"prech_way_{way}"
                    )
                else:
                    start = len(c.devices)
                    c.nand(
                        f"PRECH_H<{way >> 2}>", f"CSEL<{way & 3}>", f"PRECHN_W<{way}>"
                    )
                    c.group_since(f"prech_way_{way}", start)
        else:
            for way in range(spec.ways):
                if sz is not None and sz.prechn_driver_fins > spec.fins:
                    p_mid = c.node()
                    p_hi = c.node()
                    start = len(c.devices)
                    c.nand("PRECH_SEL", f"CSEL<{way}>", p_mid)
                    c.group_since(f"prech_way_{way}_nand", start)
                    add_sized_inv(
                        c,
                        p_mid,
                        p_hi,
                        min(4, max(spec.fins, sz.prechn_driver_fins // 2)),
                        f"prech_way_{way}_pre",
                    )
                    add_sized_inv(
                        c, p_hi, f"PRECHN_W<{way}>", sz.prechn_driver_fins, f"prech_way_{way}"
                    )
                else:
                    start = len(c.devices)
                    c.nand("PRECH_SEL", f"CSEL<{way}>", f"PRECHN_W<{way}>")
                    c.group_since(f"prech_way_{way}", start)
    array_devices = set()
    bot_blocks = spec.bottom_blocks
    for block, row in enumerate(mapping):
        for k in range(16):
            start = len(c.devices)
            c.and2(f"G<{k}>", f"SEL<{block}>", f"C<{block},{k}>")
            c.group_since(f"cgen_{block}_{k}", start)
        bl_prefix = (
            "BL"
            if spec.banks == 1
            else ("BL_BOT" if block < bot_blocks else "BL_TOP")
        )
        for column, k in enumerate(row):
            c.fet(False, f"{bl_prefix}<{column}>", f"C<{block},{k}>", "VSS", vt=spec.vt)
            array_devices.add(c.devices[-1].name)
            c.fet(False, f"{bl_prefix}<{column}>", "VSS", "VSS", vt=spec.vt)
            array_devices.add(c.devices[-1].name)
    c.array = SelectorInstance(
        default_selector_plan(spec.fins, spec.vt), mapping, frozenset(array_devices)
    )
    for column in range(spec.columns):
        start = len(c.devices)
        way = column % spec.ways
        prechn_net = f"PRECHN_W<{way}>" if spec.selective_precharge else "PRECHN"
        ro_kwargs: dict[str, int] = {}
        if sz is not None:
            ro_kwargs = {
                "prech_fins": sz.prech_fins,
                "sense_p_fins": sz.sense_p_fins,
                "sense_n_fins": sz.sense_n_fins,
            }
        if spec.banks == 2:
            add_dual_readout(
                c,
                f"BL_BOT<{column}>",
                f"BL_TOP<{column}>",
                f"DOUT<{column}>",
                keeper_fins=spec.keeper_fins,
                keeper_stack=spec.keeper_stack,
                prechn=prechn_net,
                **ro_kwargs,
            )
        else:
            add_readout(
                c,
                f"BL<{column}>",
                f"DOUT<{column}>",
                keeper_fins=spec.keeper_fins,
                keeper_stack=spec.keeper_stack,
                prechn=prechn_net,
                **ro_kwargs,
            )
        c.group_since(f"readout_{column}", start)
    sampleb = c.node()
    c.inv("SAMPLE", sampleb)
    split_csel = spec.banks == 2 and (
        spec.ways == 8 or (spec.ways in (2, 4) and spec.bits >= 2)
    )
    if split_csel:
        csel_count = 4 if spec.ways == 8 else spec.ways
        for way in range(csel_count):
            if sz is not None and sz.csel_driver_fins > spec.fins:
                cmid = c.node()
                add_sized_inv(
                    c,
                    f"CSEL<{way}>",
                    cmid,
                    min(4, max(spec.fins, sz.csel_driver_fins // 2)),
                    f"csel_b_{way}_pre",
                )
                add_sized_inv(
                    c, cmid, f"CSEL_B<{way}>", sz.csel_driver_fins, f"csel_b_{way}_drv"
                )
            else:
                c.buffer(f"CSEL<{way}>", f"CSEL_B<{way}>")
    for bit in range(spec.bits):
        if spec.ways == 1:
            data = f"DOUT<{bit}>"
        else:
            data = c.node()
            mux_data = [f"DOUT<{bit * spec.ways + way}>" for way in range(spec.ways)]
            if spec.ways == 2:
                mux_start = len(c.devices)
                csel_name = "CSEL_B" if (split_csel and bit % 2 == 1) else "CSEL"
                add_mux2(
                    c, mux_data, [f"{csel_name}<{way}>" for way in range(2)], data
                )
                c.group_since(f"output_mux_{bit}", mux_start)
            elif spec.ways == 4:
                mux_start = len(c.devices)
                csel_name = "CSEL_B" if (split_csel and bit % 2 == 1) else "CSEL"
                c.mux4(
                    mux_data, [f"{csel_name}<{way}>" for way in range(4)], data
                )
                c.group_since(f"output_mux_{bit}", mux_start)
            else:
                lo_node, hi_node = c.node(), c.node()
                select_lo = [f"CSEL<{way}>" for way in range(4)]
                select_lo_hi = (
                    [f"CSEL_B<{way}>" for way in range(4)] if split_csel else select_lo
                )
                select_hi = [f"CSEL_H<{way}>" for way in range(2)]
                mux_start = len(c.devices)
                c.mux4(mux_data[:4], select_lo, lo_node)
                c.group_since(f"output_mux_lo_{bit}", mux_start)
                mux_start = len(c.devices)
                c.mux4(mux_data[4:], select_lo_hi, hi_node)
                c.group_since(f"output_mux_hi_{bit}", mux_start)
                mux_start = len(c.devices)
                add_mux2(c, (lo_node, hi_node), select_hi, data)
                c.group_since(f"output_mux_{bit}", mux_start)
        if sz is not None and not spec.registered_output:
            add_isolated_q_latch(
                c,
                data,
                f"Q[{bit}]",
                "SAMPLE",
                sampleb,
                latch_fins=spec.fins,
                pre_fins=sz.q_driver_pre_fins,
                q_driver_fins=sz.q_driver_fins,
                latch_group=f"output_latch_{bit}",
                driver_group=f"q_driver_{bit}",
            )
        else:
            start = len(c.devices)
            c.latch(data, f"Q[{bit}]", "SAMPLE", sampleb)
            c.group_since(f"output_latch_{bit}", start)
    from .dense_macro import prepare_dense_macro

    return prepare_dense_macro(c, spec)


def macro_circuit(spec: BromSpec, words: Sequence[int]) -> Circuit:
    if spec.registered_output:
        raise ValueError(
            "registered output requires clocked_macro_circuit or self_timed_macro_circuit"
        )
    if spec.read_mode != "two_phase":
        raise ValueError(
            f"read_mode={spec.read_mode!r} requires clocked_macro_circuit or self_timed_macro_circuit"
        )
    if spec.chip_enable:
        raise ValueError(
            "chip_enable requires clocked_macro_circuit or self_timed_macro_circuit"
        )
    if spec.selective_precharge:
        raise ValueError(
            "selective_precharge requires clocked_macro_circuit or self_timed_macro_circuit"
        )
    return _build_macro_core(spec, words)
