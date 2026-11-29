"""Four-word blocked ROM with factored CGEN and explicit read phases.

Encoding and address order follow chipforge_gt2n's BROM compiler: column
selection uses the lowest address bits, followed by the two word-offset
bits, then the block index. The external phase interface permits measured
ASAP7 timing instead of importing GT2N's unqualified replica delays.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

from ..devices.finfet import FinFETSpec
from .circuit import Circuit, SelectorInstance
from .selector import array_height, default_selector_plan
from .selector import mid_tap_blocks as _mid_tap_blocks

BLOCK_SIZE = 4
CANDIDATES = 16


def _validate_keeper(fins, stack):
    if type(fins) is not int or type(stack) is not int:
        raise TypeError("keeper fins and stack must be integers")
    if fins not in (0, 1, 2, 3):
        raise ValueError("keeper_fins must be 0 (disabled), 1, 2 or 3")
    if stack not in (1, 2, 3, 4):
        raise ValueError("keeper_stack must be between 1 and 4")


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
        if type(self.registered_output) is not bool:
            raise TypeError("registered_output must be a bool")
        _validate_keeper(self.keeper_fins, self.keeper_stack)
        if self.ways not in (1, 2, 4, 8):
            raise ValueError("ways must be 1, 2, 4, or 8")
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


def _decode(c: Circuit, literals: Sequence[str], prefix: str, count: int) -> None:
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
        c.buffer(term(len(literals), value), f"{prefix}<{value}>")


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
    c = Circuit(
        f"brom_decode_{spec.depth}_m{spec.ways}_f{spec.fins}_{spec.vt}",
        pins,
        spec.fins,
        spec.vt,
    )
    _add_decoder(c, spec)
    return c


def _add_decoder(c: Circuit, spec: BromSpec, address: str = "A") -> None:
    shift = spec.column_bits
    add_g_generator(c, f"{address}<{shift}>", f"{address}<{shift + 1}>")
    if spec.ways == 8:
        _decode(c, [f"{address}<0>", f"{address}<1>"], "CSEL", 4)
        _decode(c, [f"{address}<2>"], "CSEL_H", 2)
    else:
        _decode(c, [f"{address}<{i}>" for i in range(shift)], "CSEL", spec.ways)
    _decode(
        c,
        [f"{address}<{i}>" for i in range(shift + 2, spec.address_bits)],
        "BLOCK",
        spec.blocks,
    )
    c.and2("EVAL", "PRECHN", "evaluate")
    for block in range(spec.blocks):
        c.and2(f"BLOCK<{block}>", "evaluate", f"SEL<{block}>")


def add_readout(c, bitline, output, *, keeper_fins=0, keeper_stack=2):
    """Precharge, inverter, and optional weak positive-feedback PMOS path.

    All keeper gates use the inverted bitline. Series devices allow weaker
    drive than the minimum single-fin transistor; every bulk stays at VDD.
    """
    c.fet(True, bitline, "PRECHN", "VDD")
    c.inv(bitline, output)
    source = "VDD"
    for stage in range(keeper_stack if keeper_fins else 0):
        drain = bitline if stage == keeper_stack - 1 else c.node()
        c.fet(True, drain, output, source, fins=keeper_fins)
        source = drain


def add_dual_readout(c, bl_bot, bl_top, output, *, keeper_fins=0, keeper_stack=2):
    """Dual-bank precharge, 4T NAND2 bitline merge, and optional weak keepers.

    Only one half-bank evaluates per read, so the unselected half's bitline
    stays precharged at VDD and ``NAND2(BL_BOT, BL_TOP)`` merges both halves
    with the same polarity as a single-bank readout inverter.
    """
    c.fet(True, bl_bot, "PRECHN", "VDD")
    c.fet(True, bl_top, "PRECHN", "VDD")
    c.nand(bl_bot, bl_top, output)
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


def macro_circuit(spec: BromSpec, words: Sequence[int]) -> Circuit:
    if spec.registered_output:
        raise ValueError(
            "registered output requires clocked_macro_circuit or self_timed_macro_circuit"
        )
    mapping = selector_map(spec, words)
    digest = sha256(repr(mapping).encode()).hexdigest()[:12]
    bank_tag = f"_b{spec.banks}" if spec.banks > 1 else ""
    c = Circuit(
        f"brom_compact_{spec.depth}x{spec.bits}_m{spec.ways}{bank_tag}_f{spec.fins}_{spec.vt}_{digest}",
        spec.pins,
        spec.fins,
        spec.vt,
    )
    if spec.keeper_fins:
        c.name += f"_k{spec.keeper_fins}s{spec.keeper_stack}"
    address_open = c.node()
    c.inv("PRECHN", address_open)
    for i in range(spec.address_bits):
        start = len(c.devices)
        c.latch(f"A[{i}]", f"ADDR<{i}>", address_open, "PRECHN")
        c.group_since(f"address_{i}", start)
    _add_decoder(c, spec, "ADDR")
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
            c.fet(False, f"{bl_prefix}<{column}>", f"C<{block},{k}>", "VSS")
            array_devices.add(c.devices[-1].name)
            c.fet(False, f"{bl_prefix}<{column}>", "VSS", "VSS")
            array_devices.add(c.devices[-1].name)
    c.array = SelectorInstance(
        default_selector_plan(spec.fins, spec.vt), mapping, frozenset(array_devices)
    )
    for column in range(spec.columns):
        start = len(c.devices)
        if spec.banks == 2:
            add_dual_readout(
                c,
                f"BL_BOT<{column}>",
                f"BL_TOP<{column}>",
                f"DOUT<{column}>",
                keeper_fins=spec.keeper_fins,
                keeper_stack=spec.keeper_stack,
            )
        else:
            add_readout(
                c,
                f"BL<{column}>",
                f"DOUT<{column}>",
                keeper_fins=spec.keeper_fins,
                keeper_stack=spec.keeper_stack,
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
        start = len(c.devices)
        c.latch(data, f"Q[{bit}]", "SAMPLE", sampleb)
        c.group_since(f"output_latch_{bit}", start)
    from .dense_macro import prepare_dense_macro

    return prepare_dense_macro(c, spec)
