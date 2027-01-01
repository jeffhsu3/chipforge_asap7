"""Via-programmed NOR-ROM bitcell whose wordline is the gate poly itself.

chipforge's `scripts/rom_compiler.py` gives every bitcell its own gate contact
up to a horizontal M2 wordline.  On ASAP7 that cannot fit the 81 nm row it
was drawn for, or any row near it: the contact's LIG may not sit on the
channel, so it goes above the diffusion, 14 nm clear of the full-height SDT
(LIG.SDT.S.8, SDT.W.2), and the gate cut above it needs 5 nm (LIG.GCUT.S.11)
and 17 nm of its own (GCUT.W.1) -- ``27 * fins + 57`` nm a row, which rounds
to 108 nm for one fin.

This cell has no gate contact at all.  The array is turned on its side: gate
poly runs the full height of the array and *is* the wordline (strapped to
metal by the periphery, every so many rows), each fin row is one bit, and its
bitline runs along the row on M2::

    x:   0    27    54    81   108   135   162
         D    WLa   S    WLb    D    ISO    D ...
         |    ||    |    ||     |    ||     |
         [=== one ACTIVE strip per row, never broken ===]   BL (M2)
              ||   VSS   ||          ||
                  (M1)            tied to VSS

One tile is two words by one bit, three gate pitches wide.  The two word
transistors share their source, which a continuous M1 column carries to VSS;
each has a drain of its own, with a short horizontal M1 stub under the row's
bitline.  A bit is programmed by one V1 on that stub, so a set bit puts its
transistor on the bitline and a clear bit leaves the drain floating -- a
single-mask edit, as in chipforge's ROM, but on the drain side.  The third
gate, ``ISO``, is held at VSS and isolates one tile's last drain from the next
tile's first. Those drains share a bitline only when both bits are programmed;
off-state isolation leakage still needs electrical characterization.

The diffusion is never broken, which is what lets it be this dense: a break
between nets needs 92 nm (ACTIVE.S.2A).  Rows are ``fins + 1`` fin pitches
tall -- the empty pitch is ACTIVE.S.1's 27 nm -- so a bit costs
``81 * 27 * (fins + 1)`` nm²: 81 x 81 nm with two fins.

All units are nanometres.  The tile assumes it is placed on the ASAP7 grids:
x a multiple of `GATE_PITCH` (gates on ``27 + 54k``, GATE.S.1) and y a
multiple of `FIN_PITCH` (fins on ``10 + 27k``, FIN.S.1); `build_rom_array`
places it so.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from functools import cached_property
from typing import Any, Literal

from ..layout.grid import FIN_PITCH, FIN_WIDTH, GATE_PITCH, GATE_WIDTH
from ..layout.layers import PIN_LAYERS, box, require_gdspy
from ..layout.rules import CONTACT_SIZE, M1_V0_ENCLOSURE, M2_V1_ENCLOSURE
from .cli import Option, parse_spec, write_gds
from .finfet import (
    ACTIVE_ENC,
    SD_BAR_WIDTH,
    SELECT_X_ENC,
    SELECT_Y_ENC,
    TAP_ACTIVE_WIDTH,
    VT_LAYERS,
)
from .inverter import ACTIVE_ABUT_OVERHANG

__all__ = [
    "MID_TAP_HEIGHT",
    "ROM_TILE_WORDS",
    "STRAP_HEIGHT",
    "STRAP_HEIGHT_2F",
    "TAP_HEIGHT",
    "RomArraySpec",
    "RomBitcellSpec",
    "build_rom_array",
    "build_rom_bitcell",
    "build_rom_strap",
    "build_rom_tap",
]

#: Words per tile: two word transistors share one source column.
ROM_TILE_WORDS = 2
HALF = CONTACT_SIZE // 2
HALF_SD = SD_BAR_WIDTH // 2
HALF_GATE = GATE_WIDTH // 2
#: A drain stub is one via wide and this long, along the row.  M1.A.1 wants
#: 504 nm², which is 18 x 28; lying along the row it is only 18 nm tall, so
#: a one-fin row (54 nm) still leaves 36 nm between the stubs above and below.
STUB_LENGTH = 2 * (HALF + M1_V0_ENCLOSURE)
#: How far the stub runs from its drain toward the source column, away from
#: the next tile.  The stub's 18 nm end then faces the VSS column's side at
#: 26 nm (M1.S.2 asks 25), and the other end faces the neighbouring tile's
#: stub at 36.
STUB_REACH = STUB_LENGTH - HALF
#: Strap row height: 108 nm for 1-fin (drain stubs come within 32 nm of the
#: row edge), 81 nm for 2-fin and taller (`build_rom_strap`).
STRAP_HEIGHT = 4 * FIN_PITCH
STRAP_HEIGHT_2F = 3 * FIN_PITCH
#: Strap-row levels, from its bottom: the ISO LIG (and its V0), the M2 VSS
#: track, and the wordline LIGs with their V0/V1/V2 stacks.  The ISO and
#: wordline LIGs are 31 nm apart (LIG.S.4); the M2 landings stand 28 nm above
#: the VSS track (M2.S.2's 25, a short edge facing a long one).
STRAP_ISO_Y = 8
STRAP_VSS_Y = 9
STRAP_WL_Y = 55
#: X of each tile word's strap stack and M3 wordline, from the tile's left edge:
#: as far from the VSS column (x=54) as its LIG may reach (LIG.GATE.S.9B
#: keeps it 17 nm from the next gate).
STRAP_WL_XS = (HALF, 2 * GATE_PITCH - HALF)
#: Tap row height: one fin pitch of n-select clearance above the last bit row
#: (NSELECT.ACTIVE.EN.2) and two of p+ tie.  The tie is 16 nm wide, so it
#: takes two pitches to reach ACTIVE.A.1A's 864 nm².
TAP_TIE_HEIGHT = 2 * FIN_PITCH
TAP_HEIGHT = FIN_PITCH + TAP_TIE_HEIGHT
#: Intermediate tap row height inside tall (>30 um) arrays: one fin pitch of
#: PSELECT clearance both below and above the 54 nm p+ tie (PSELECT.ACTIVE.EN.2).
MID_TAP_HEIGHT = 2 * FIN_PITCH + TAP_TIE_HEIGHT
#: Every n-type ACTIVE must lie within this reach of a substrate tap
#: (ACTIVE.LUP.1).  Arrays taller than this insert intermediate tap rows at
#: strap boundaries so every bit stays within `TAP_MAX_REACH` of a tap.
LATCHUP_REACH = 30_000
TAP_MAX_REACH = LATCHUP_REACH - 1_500
HALF_LIG = 8  # a 16 nm LIG (LIG.W.1): 20 x 16 on the gate is LIG.GATE.A.3's 320 nm²
LIG_PAST_GATE = 1  # LIG.GATE.EX.1
CAP = HALF + M1_V0_ENCLOSURE  # 14: M1 past a V0, along the bar
PAD = HALF + M2_V1_ENCLOSURE  # 17: M2 past a V1
#: The edge dummy gates and select stop this far outside the array.
_EDGE = GATE_PITCH
_GDS_UNIT_METERS = 1e-9


@dataclass(frozen=True)
class RomBitcellSpec:
    """A two-word, one-bit NOR-ROM tile, sized in fins.

    Args:
        fins: active fins per row, the only width knob; the row is ``fins +
            1`` fin pitches tall.
        vt: threshold-voltage flavor: ``"rvt"``, ``"lvt"``, ``"slvt"`` or
            ``"sram"``.  Non-RVT choices add the corresponding marker.
    """

    fins: int = 2
    vt: Literal["rvt", "lvt", "slvt", "sram"] = "rvt"

    def __post_init__(self) -> None:
        if isinstance(self.fins, bool) or not isinstance(self.fins, int):
            raise TypeError(f"fins must be an integer, got {self.fins!r}")
        if self.fins < 1:
            raise ValueError(f"fins must be >= 1, got {self.fins}")
        if self.vt not in VT_LAYERS:
            raise ValueError(f"vt must be one of {tuple(VT_LAYERS)}, got {self.vt!r}")

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.vt == "rvt" else f"_{self.vt}"
        return f"rom_bitcell{vt_tag}_f{self.fins}"

    @property
    def width(self) -> int:
        """Tile width: three gate pitches for two words."""
        return 3 * GATE_PITCH

    @property
    def word_pitch(self) -> float:
        """Width per word, averaged over the tile: 81 nm."""
        return self.width / ROM_TILE_WORDS

    @property
    def height(self) -> int:
        """Row (bit) pitch: the active fins plus one empty fin pitch."""
        return (self.fins + 1) * FIN_PITCH

    @property
    def strap_height(self) -> int:
        """Strap row height: 108 nm for 1-fin, 81 nm for 2-fin and taller."""
        return STRAP_HEIGHT if self.fins == 1 else STRAP_HEIGHT_2F

    @property
    def active_span(self) -> tuple[int, int]:
        """Bottom/top Y of the row's ACTIVE strip: whole fin pitches from y=0."""
        return 0, self.fins * FIN_PITCH

    @property
    def contact_y(self) -> int:
        """Y of every V0, drain stub, programming V1 and the bitline."""
        lo, hi = self.active_span
        return (lo + hi) // 2

    @property
    def gate_xs(self) -> dict[str, int]:
        """Center X of the tile's three gates."""
        return {
            "WLa": GATE_PITCH // 2,
            "WLb": 3 * GATE_PITCH // 2,
            "ISO": 5 * GATE_PITCH // 2,
        }

    @property
    def sd_xs(self) -> dict[str, int]:
        """Center X of the tile's source/drain columns."""
        return {"Da": 0, "S": GATE_PITCH, "Db": 2 * GATE_PITCH}

    @property
    def stubs(self) -> dict[str, tuple[int, int]]:
        """X extent of each drain's M1 stub; each runs toward the source."""
        da, db = self.sd_xs["Da"], self.sd_xs["Db"]
        return {"Da": (da - HALF, da + STUB_REACH), "Db": (db - STUB_REACH, db + HALF)}

    def site(self, word: int) -> tuple[float, float]:
        """Programming V1 centre for `word` (0 or 1) in tile coordinates."""
        if word not in (0, 1):
            raise IndexError(f"a tile holds words 0 and 1, got {word}")
        x0, x1 = self.stubs["Da" if word == 0 else "Db"]
        return (x0 + x1) / 2, self.contact_y

    def netlist(
        self,
        bitline: str = "BL",
        wordlines: tuple[str, str] = ("WLa", "WLb"),
        programmed: tuple[bool, bool] = (True, True),
        vss: str = "VSS",
        prefix: str = "M",
    ) -> str:
        """The tile's transistors; an unprogrammed word's drain is its own floating node."""
        drains = [bitline if programmed[i] else f"{prefix}{i}_float" for i in range(2)]
        lines = [
            f"{prefix}{i} {drains[i]} {wordlines[i]} {vss} {vss} nmos_{self.vt} "
            f"nfin={self.fins} l={GATE_WIDTH}n"
            for i in range(2)
        ]
        return "\n".join(lines)


def _new_cell(name: str, lib: Any) -> Any:
    gdspy = require_gdspy()
    if lib is None:
        return gdspy.Cell(name, exclude_from_current=True)
    if lib.unit != _GDS_UNIT_METERS:
        raise ValueError(
            "the ROM generators emit nanometre coordinates; lib.unit must be "
            f"{_GDS_UNIT_METERS:g} metres, got {lib.unit!r}"
        )
    return lib.new_cell(name)


def _square(cell: Any, layer: str, x: float, y: float) -> None:
    box(cell, layer, x - HALF, y - HALF, x + HALF, y + HALF)


def build_rom_bitcell(
    spec: RomBitcellSpec, *, name: str | None = None, lib: Any = None
) -> Any:
    """Draw the unprogrammed tile and return the gdspy Cell.

    Programming V1s are not part of the tile; `build_rom_array` drops them at
    `RomArraySpec.site`, so one tile serves every bit pattern.  Everything
    that abuts -- fins, gates, ACTIVE, select, the VSS column and the bitline --
    runs to the tile edge; the drain column at x=0 is the tile's own and
    reaches 12 nm left of it.
    """
    cell = _new_cell(name or spec.cell_name, lib)
    width, height = spec.width, spec.height
    act_lo, act_hi = spec.active_span
    y = spec.contact_y

    box(cell, "NSELECT", 0, 0, width, height)
    if vt_layer := VT_LAYERS[spec.vt]:
        box(cell, vt_layer, 0, 0, width, height)
    for k in range(spec.fins + 1):
        y_fin = ACTIVE_ENC + k * FIN_PITCH
        box(cell, "FIN", 0, y_fin, width, y_fin + FIN_WIDTH)
    for x_gate in spec.gate_xs.values():
        box(cell, "GATE", x_gate - HALF_GATE, 0, x_gate + HALF_GATE, height)
    box(cell, "ACTIVE", 0, act_lo, width, act_hi)

    for x_sd in spec.sd_xs.values():
        box(cell, "SDT", x_sd - HALF_SD, act_lo, x_sd + HALF_SD, act_hi)
        box(cell, "LISD", x_sd - HALF_SD, act_lo, x_sd + HALF_SD, act_hi)
        _square(cell, "V0", x_sd, y)
    x_s = spec.sd_xs["S"]
    box(cell, "M1", x_s - HALF, 0, x_s + HALF, height)
    for x0, x1 in spec.stubs.values():
        box(cell, "M1", x0, y - HALF, x1, y + HALF)
    box(cell, "M2", 0, y - HALF, width, y + HALF)

    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def wide_spans(bottom: int, top: int, vias: Iterable[int]) -> tuple[tuple[int, int], ...]:
    """Wide sections between ordered V2s (nm).

    V2.M3.AUX.2 needs a narrow landing. Leave 54 nm centred on each via,
    54 nm at each end and omit short slivers between keepouts.
    """
    spans = []
    lo = bottom + 54
    for y in vias:
        if y - 27 - lo >= 54:
            spans.append((lo, y - 27))
        lo = max(lo, y + 27)
    if top - 54 - lo >= 54:
        spans.append((lo, top - 54))
    return tuple(spans)


@dataclass(frozen=True)
class RomArraySpec:
    """`words` x `bits` of `bitcell` tiles, with a strap row under every `strap_every` rows.

    Args:
        words: wordlines, a multiple of `ROM_TILE_WORDS`; word ``w`` is gate
            ``w`` from the left.
        bits: bitlines; bit ``b`` is fin row ``b`` from the bottom.
        bitcell: the tile.
        strap_every: bit rows per strap row.  The array starts with a strap,
            so a wordline's poly runs at most this many rows from its M3.
        wordline_m3: M3 width between strap landings, 18 or 36 nm.
    """

    words: int = 16
    bits: int = 16
    bitcell: RomBitcellSpec = RomBitcellSpec()
    strap_every: int = 16
    wordline_m3: int = 18

    @property
    def wide_wordline_spans(self) -> tuple[tuple[int, int], ...]:
        """Keep the wordline narrow at each V2 and both array ends (nm)."""
        if self.wordline_m3 == 18:
            return ()
        return wide_spans(0, self.height, (y + STRAP_WL_Y for y in self.strap_ys))

    def __post_init__(self) -> None:
        if self.wordline_m3 not in (18, 36) or not isinstance(self.wordline_m3, int):
            raise ValueError("wordline_m3 must be 18 or 36 nm")
        for field in ("words", "bits", "strap_every"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an integer, got {value!r}")
        if self.words < ROM_TILE_WORDS or self.words % ROM_TILE_WORDS:
            raise ValueError(f"words must be a positive multiple of {ROM_TILE_WORDS}")
        if self.bits < 1:
            raise ValueError(f"bits must be >= 1, got {self.bits}")
        if self.strap_every < 1:
            raise ValueError(f"strap_every must be >= 1, got {self.strap_every}")
        # Validate that intermediate tap placement satisfies ACTIVE.LUP.1.
        self.mid_tap_groups  # noqa: B018

    @property
    def cell_name(self) -> str:
        vt_tag = "" if self.bitcell.vt == "rvt" else f"_{self.bitcell.vt}"
        return (
            f"rom_array{vt_tag}_f{self.bitcell.fins}_{self.words}x{self.bits}"
            f"_s{self.strap_every}"
            + (f"_wl{self.wordline_m3}" if self.wordline_m3 != 18 else "")
        )

    @property
    def tiles(self) -> int:
        return self.words // ROM_TILE_WORDS

    @property
    def straps(self) -> int:
        return -(-self.bits // self.strap_every)

    @property
    def strap_height(self) -> int:
        return self.bitcell.strap_height

    @property
    def mid_tap_groups(self) -> tuple[int, ...]:
        """Strap group indices ``g > 0`` preceded by an intermediate tap row.

        Arrays within `LATCHUP_REACH` need only the top tap row and return
        ``()``.  Taller arrays insert a `MID_TAP_HEIGHT` (108 nm) p+ tap row
        directly under selected strap rows so every bit row stays within
        `TAP_MAX_REACH` of a substrate tap (`ACTIVE.LUP.1`).
        """
        strap_h = self.strap_height
        base_height = (
            self.straps * strap_h + self.bits * self.bitcell.height + TAP_HEIGHT
        )
        if base_height <= LATCHUP_REACH:
            return ()
        group_h = strap_h + self.strap_every * self.bitcell.height
        # First mid-tap must be within TAP_MAX_REACH of the bottom bit row (y = strap_h).
        taps: list[int] = []
        # Walk groups to place intermediate taps just before the furthest strap
        # group that keeps every bit row below it within reach.
        # Distance from bottom bit row to first tap tie (at tap_y + FIN_PITCH).
        # With tap before group k, tap_y = k * group_h (no prior mid-taps),
        # so tie bottom = k * group_h + FIN_PITCH; bit 0 active bottom = strap_h.
        # Reach from bit 0 to tie <= TAP_MAX_REACH => k * group_h <= TAP_MAX_REACH.
        max_first = TAP_MAX_REACH // group_h
        if max_first < 1 or max_first >= self.straps:
            raise ValueError(
                f"array height {base_height} nm exceeds ACTIVE.LUP.1 ({LATCHUP_REACH} nm) "
                f"and strap_every={self.strap_every} leaves no strap boundary within "
                f"{TAP_MAX_REACH} nm for an intermediate tap row"
            )
        taps.append(max_first)
        # Subsequent taps cover up to 2 * TAP_MAX_REACH between adjacent taps,
        # until the top tap row covers the remaining bits.
        while True:
            prev_g = taps[-1]
            # Vertical span from prev mid-tap tie top to top tap tie bottom:
            remaining_groups = self.straps - prev_g
            rem_bits = self.bits - prev_g * self.strap_every
            rem_h = remaining_groups * strap_h + rem_bits * self.bitcell.height
            if rem_h <= 2 * TAP_MAX_REACH:
                break
            step = (2 * TAP_MAX_REACH) // group_h
            if step < 1:
                raise ValueError(
                    f"strap_every={self.strap_every} is too large for ACTIVE.LUP.1 "
                    f"intermediate tap spacing"
                )
            nxt = prev_g + step
            if nxt >= self.straps:
                raise ValueError(
                    f"strap_every={self.strap_every} leaves too many bits above the "
                    f"last strap boundary for ACTIVE.LUP.1"
                )
            taps.append(nxt)
        return tuple(taps)

    @property
    def width(self) -> int:
        """Width of the tiled core, without the edge dummies and select."""
        return self.tiles * self.bitcell.width

    @property
    def height(self) -> int:
        """Height of the tiled core: straps, bit rows, mid-taps and top tap."""
        return self.tap_y + TAP_HEIGHT

    @property
    def tap_y(self) -> int:
        """Bottom Y of the top tap row, which sits on the last bit row."""
        return (
            self.straps * self.strap_height
            + len(self.mid_tap_groups) * MID_TAP_HEIGHT
            + self.bits * self.bitcell.height
        )

    @property
    def strap_ys(self) -> list[int]:
        """Bottom Y of each strap row."""
        group = self.strap_height + self.strap_every * self.bitcell.height
        mids = self.mid_tap_groups
        return [
            g * group + sum(1 for m in mids if m <= g) * MID_TAP_HEIGHT
            for g in range(self.straps)
        ]

    @property
    def mid_tap_ys(self) -> list[int]:
        """Bottom Y of each intermediate tap row (directly under its strap row)."""
        ys = self.strap_ys
        return [ys[g] - MID_TAP_HEIGHT for g in self.mid_tap_groups]

    def row_y(self, bit: int) -> int:
        """Bottom Y of bit row `bit`."""
        if not 0 <= bit < self.bits:
            raise IndexError(f"bit {bit} is outside 0..{self.bits - 1}")
        g, offset = divmod(bit, self.strap_every)
        return self.strap_ys[g] + self.strap_height + offset * self.bitcell.height

    def wordline_x(self, word: int) -> int:
        """X of word `word`'s M3 strap."""
        if not 0 <= word < self.words:
            raise IndexError(f"word {word} is outside 0..{self.words - 1}")
        tile, tile_word = divmod(word, ROM_TILE_WORDS)
        return tile * self.bitcell.width + STRAP_WL_XS[tile_word]

    def site(self, word: int, bit: int) -> tuple[float, float]:
        """Programming V1 centre for ``(word, bit)`` in array coordinates."""
        self.wordline_x(word)  # range check
        tile, tile_word = divmod(word, ROM_TILE_WORDS)
        x, y = self.bitcell.site(tile_word)
        return tile * self.bitcell.width + x, self.row_y(bit) + y


@dataclass(frozen=True, kw_only=True)
class GuardedRomArray(RomArraySpec):
    """Physical SRAMVT subarray with grounded M2 between alternating pairs.

    Start with the replica-to-data gap in the bottom array. Other strap
    groups start with an unshielded pair. A strap already separates groups.
    All coordinates, including program V1s, come from this same row map.
    """

    replica_first: bool

    @classmethod
    def from_array(cls, array: RomArraySpec, *, replica_first: bool) -> GuardedRomArray:
        return cls(
            **{f.name: getattr(array, f.name) for f in fields(RomArraySpec)},
            replica_first=replica_first,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.bitcell.fins != 1
            or self.bitcell.vt != "sram"
            or self.strap_every != 64
            or self.height > TAP_MAX_REACH
        ):
            raise ValueError(
                "Bitline guards require a single-tap 1-fin SRAMVT array with strap_every=64"
            )

    @property
    def cell_name(self) -> str:
        return f"{super().cell_name}_shield_shifted"

    @cached_property
    def guard_rows(self) -> tuple[int, ...]:
        """Rows immediately above a guard, in local array coordinates."""
        return tuple(
            i
            for i in range(1, self.bits)
            if i % self.strap_every
            and i % 2 == int(self.replica_first and i < self.strap_every)
        )

    @cached_property
    def _offsets(self) -> tuple[int, ...]:
        guards = set(self.guard_rows)
        offsets = [0]
        for i in range(1, self.bits):
            offsets.append(offsets[-1] + FIN_PITCH * (i in guards))
        return tuple(offsets)

    @property
    def tap_y(self) -> int:
        return super().tap_y + self._offsets[-1]

    @property
    def strap_ys(self) -> list[int]:
        return [
            y + self._offsets[g * self.strap_every]
            for g, y in enumerate(super().strap_ys)
        ]

    def row_y(self, bit: int) -> int:
        # The base uses the shifted strap. Add only the in-group gaps.
        y = super().row_y(bit)
        return y + self._offsets[bit] - self._offsets[bit - bit % self.strap_every]


def _build_bitline_guard(core: RomBitcellSpec, lib: Any) -> Any:
    """One empty fin pitch. Tie M2 to each M1 source stripe with a fixed V1."""
    cell = _new_cell("rom_sram_bl_guard", lib)
    w = core.width
    for layer in ("NSELECT", VT_LAYERS[core.vt]):
        box(cell, layer, 0, 0, w, FIN_PITCH)
    box(cell, "FIN", 0, ACTIVE_ENC, w, ACTIVE_ENC + FIN_WIDTH)
    for x in core.gate_xs.values():
        box(cell, "GATE", x - HALF_GATE, 0, x + HALF_GATE, FIN_PITCH)
    x = core.sd_xs["S"]
    box(cell, "M1", x - HALF, 0, x + HALF, FIN_PITCH)
    box(cell, "M2", 0, -HALF, w, HALF)
    _square(cell, "V1", x, 0)
    return cell


def build_rom_strap(
    spec: RomBitcellSpec, *, name: str | None = None, lib: Any = None
) -> Any:
    """Draw the strap row for `spec`'s tile and return the gdspy Cell.

    The row has no ACTIVE.  Each gate gets an LIG, a V0 and an M1 bar:

    - ``WLa`` and ``WLb`` go on up through V1, an M2 landing and V2 to their
      M3 strap.  Their V0s sit at the LIG's far end, flush with it, so the bars
      stand 27 nm off the VSS column (M1.S.2: their 28 nm sides are short).
    - ``ISO``'s bar drops a V1 onto the row's M2 VSS track, which takes a V1
      from the VSS column too.  Its LIG sits on a lower level than the
      wordlines': on one level the 16 nm LIG ends would face across 16 nm,
      and LIG.S.4 wants 31.

    The row is 108 nm tall because of a one-fin tile.  There a wordline bar
    must keep 31 nm from the drain stubs above and below, and its LIG 31 nm
    from the ISO LIG.  81 nm would leave room for neither.
    """
    cell = _new_cell(name or _strap_name(spec), lib)
    width, height = spec.width, spec.strap_height
    gates = spec.gate_xs

    box(cell, "NSELECT", 0, 0, width, height)
    if vt_layer := VT_LAYERS[spec.vt]:
        box(cell, vt_layer, 0, 0, width, height)
    for k in range(height // FIN_PITCH):
        y_fin = ACTIVE_ENC + k * FIN_PITCH
        box(cell, "FIN", 0, y_fin, width, y_fin + FIN_WIDTH)
    for x_gate in gates.values():
        box(cell, "GATE", x_gate - HALF_GATE, 0, x_gate + HALF_GATE, height)
    x_s = spec.sd_xs["S"]
    box(cell, "M1", x_s - HALF, 0, x_s + HALF, height)

    # ISO: LIG just wide enough for its gate, V0 centred, bar down to VSS.
    x_iso, y = gates["ISO"], STRAP_ISO_Y
    box(cell, "LIG", x_iso - HALF_GATE - LIG_PAST_GATE, y - HALF_LIG,
        x_iso + HALF_GATE + LIG_PAST_GATE, y + HALF_LIG)  # fmt: skip
    _square(cell, "V0", x_iso, y)
    box(cell, "M1", x_iso - HALF, y - CAP - 1, x_iso + HALF, STRAP_VSS_Y + CAP)
    box(cell, "M2", 0, STRAP_VSS_Y - HALF, width, STRAP_VSS_Y + HALF)
    for x in (x_s, x_iso):
        _square(cell, "V1", x, STRAP_VSS_Y)

    # WLa and WLb: LIG from the gate out to the V0, which is flush with its end.
    # For the compact 81 nm 2-fin+ strap, shift the 28 nm M1 bar down by 2 nm
    # (7 nm bottom / 3 nm top enclosure: V0.M1.EN.1 & V1.M1.EN.1) so its top
    # clears the next bit row's drain stub by 32 nm (M1.S.5 asks 31).
    y = STRAP_WL_Y
    m1_shift = 0 if height == STRAP_HEIGHT else 2
    for tile_word, gate in enumerate(("WLa", "WLb")):
        x_gate, x_via = gates[gate], STRAP_WL_XS[tile_word]
        near = x_gate + (HALF_GATE + LIG_PAST_GATE) * (1 if x_via < x_gate else -1)
        far = x_via - HALF if x_via < x_gate else x_via + HALF
        box(cell, "LIG", near, y - HALF_LIG, far, y + HALF_LIG)
        _square(cell, "V0", x_via, y)
        box(
            cell,
            "M1",
            x_via - HALF,
            y - CAP - m1_shift,
            x_via + HALF,
            y + CAP - m1_shift,
        )
        _square(cell, "V1", x_via, y)
        box(cell, "M2", x_via - PAD, y - HALF, x_via + PAD, y + HALF)
        _square(cell, "V2", x_via, y)

    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def build_rom_tap(
    spec: RomBitcellSpec,
    *,
    mid: bool = False,
    name: str | None = None,
    lib: Any = None,
) -> Any:
    """Draw the tap row for `spec`'s tile and return the gdspy Cell.

    The tap is the tile's source column again, but p+ and on the substrate:
    a 16 nm ACTIVE (ACTIVE.W.3) between ``WLa`` and ``WLb``, 9 nm clear of
    each (GATE.ACTIVE.S.4), whose LISD and V0 land on the VSS column that
    already runs through it.  No gate crosses it, so the wordlines pass
    through the row untouched.

    The bottom fin pitch holds no ACTIVE: it is the 27 nm the last bit row's
    NSELECT reaches past its ACTIVE.  The tie fills the two pitches above it,
    16 x 54 nm being ACTIVE.A.1A's 864 nm², and the array's PSELECT frame
    covers the 27 nm above it (or when `mid=True`, the cell itself includes
    that top fin pitch of PSELECT before the strap row above).
    """
    height = MID_TAP_HEIGHT if mid else TAP_HEIGHT
    default_name = _mid_tap_name(spec) if mid else _tap_name(spec)
    cell = _new_cell(name or default_name, lib)
    width = spec.width
    box(cell, "PSELECT", 0, 0, width, height)
    if vt_layer := VT_LAYERS[spec.vt]:
        box(cell, vt_layer, 0, 0, width, height)
    for k in range(height // FIN_PITCH):
        y_fin = ACTIVE_ENC + k * FIN_PITCH
        box(cell, "FIN", 0, y_fin, width, y_fin + FIN_WIDTH)
    for x_gate in spec.gate_xs.values():
        box(cell, "GATE", x_gate - HALF_GATE, 0, x_gate + HALF_GATE, height)

    x_s = spec.sd_xs["S"]
    act_lo = FIN_PITCH
    act_hi = act_lo + TAP_TIE_HEIGHT
    half_tie = TAP_ACTIVE_WIDTH // 2
    box(cell, "ACTIVE", x_s - half_tie, act_lo, x_s + half_tie, act_hi)
    box(cell, "SDT", x_s - HALF_SD, act_lo, x_s + HALF_SD, act_hi)
    box(cell, "LISD", x_s - HALF_SD, act_lo, x_s + HALF_SD, act_hi)
    _square(cell, "V0", x_s, act_lo + TAP_TIE_HEIGHT // 2)
    box(cell, "M1", x_s - HALF, 0, x_s + HALF, height)

    box(cell, "BOUNDARY", 0, 0, width, height)
    return cell


def _tap_name(spec: RomBitcellSpec) -> str:
    return "rom_tap" + ("" if spec.vt == "rvt" else f"_{spec.vt}")


def _mid_tap_name(spec: RomBitcellSpec) -> str:
    return "rom_mid_tap" + ("" if spec.vt == "rvt" else f"_{spec.vt}")


def _strap_name(spec: RomBitcellSpec) -> str:
    vt_tag = "" if spec.vt == "rvt" else f"_{spec.vt}"
    h_tag = "" if spec.strap_height == STRAP_HEIGHT else f"_h{spec.strap_height}"
    return f"rom_strap{vt_tag}{h_tag}"


def _cell(lib: Any, name: str, build: Any) -> Any:
    """`lib`'s cell `name`, or a fresh one from `build`; tiles are shared across arrays."""
    if lib is not None and name in lib.cells:
        return lib.cells[name]
    return build()


def build_rom_array(
    spec: RomArraySpec,
    programmed: Iterable[tuple[int, int]] = (),
    *,
    name: str | None = None,
    lib: Any = None,
    bitline: str = "BL",
    bitline_side: Literal["left", "right"] = "left",
    first_word: int = 0,
) -> Any:
    """Tile `spec`, add its straps and close its edges; return the gdspy Cell.

    `programmed` holds ``(word, bit)`` pairs that get a V1.  Bit ``b``'s
    bitline is ``BL<b>`` on M2 (`bitline` names it), word ``w``'s wordline
    ``WL<w>`` on M3, labelled ``WL<first_word + w>``.  The edges are what a
    lone tile cannot provide:

    - a dummy gate at each end of every row, and an 8 nm ACTIVE overhang.
      That is 25 nm past the last gate on it (GATE.ACTIVE.EX.2) and 9 nm short
      of the dummy (GATE.ACTIVE.S.4);
    - the bitlines carried out past the edge on `bitline_side`;
    - select around the lot: NSELECT beside the rows, PSELECT around the
      tap row along the top.
    """
    sites = set(programmed)
    for word, bit in sites:
        if not (0 <= word < spec.words and 0 <= bit < spec.bits):
            raise IndexError(
                f"programmed site {(word, bit)} is outside {spec.words} x {spec.bits}"
            )

    gdspy = require_gdspy()
    bitcell = spec.bitcell
    tile = _cell(lib, bitcell.cell_name, lambda: build_rom_bitcell(bitcell, lib=lib))
    strap = _cell(lib, _strap_name(bitcell), lambda: build_rom_strap(bitcell, lib=lib))
    tap = _cell(lib, _tap_name(bitcell), lambda: build_rom_tap(bitcell, lib=lib))
    cell = _new_cell(name or spec.cell_name, lib)
    width, height = spec.width, spec.height
    for y_strap in spec.strap_ys:
        cell.add(
            gdspy.CellArray(strap, spec.tiles, 1, (bitcell.width, 0), (0, y_strap))
        )
    if spec.mid_tap_groups:
        mid_tap = _cell(
            lib,
            _mid_tap_name(bitcell),
            lambda: build_rom_tap(bitcell, mid=True, lib=lib),
        )
        for y_mid in spec.mid_tap_ys:
            cell.add(
                gdspy.CellArray(mid_tap, spec.tiles, 1, (bitcell.width, 0), (0, y_mid))
            )
    cell.add(gdspy.CellArray(tap, spec.tiles, 1, (bitcell.width, 0), (0, spec.tap_y)))
    guards = set(spec.guard_rows) if isinstance(spec, GuardedRomArray) else set()
    if guards:
        guard = _cell(
            lib, "rom_sram_bl_guard", lambda: _build_bitline_guard(bitcell, lib)
        )
    pitch = (bitcell.width, bitcell.height)
    cuts = sorted(guards | set(range(0, spec.bits, spec.strap_every)) | {spec.bits})
    for first, end in zip(cuts, cuts[1:]):
        y = spec.row_y(first)
        if first in guards:
            cell.add(gdspy.CellArray(guard, spec.tiles, 1, pitch, (0, y - FIN_PITCH)))
        cell.add(gdspy.CellArray(tile, spec.tiles, end - first, pitch, (0, y)))

    act_lo, act_hi = bitcell.active_span
    for bit in range(spec.bits):
        y0 = spec.row_y(bit)
        for x0, x1 in (
            (-ACTIVE_ABUT_OVERHANG, 0),
            (width, width + ACTIVE_ABUT_OVERHANG),
        ):
            box(cell, "ACTIVE", x0, y0 + act_lo, x1, y0 + act_hi)
        y_bl = y0 + bitcell.contact_y
        if bitline_side == "left":
            x0, x1, x_pin = -PAD - GATE_PITCH, 0, -GATE_PITCH
        else:
            x0, x1, x_pin = width, width + GATE_PITCH + PAD, width + GATE_PITCH
            # Word 0's programming V1 sits 5 nm inside the left edge and
            # still needs its M2 end-cap (V1.M2.EN.2).
            box(cell, "M2", -PAD, y_bl - HALF, 0, y_bl + HALF)
        box(cell, "M2", x0, y_bl - HALF, x1, y_bl + HALF)
        _label(cell, f"{bitline}<{bit}>", "M2", (x_pin, y_bl))

    spans = spec.wide_wordline_spans
    for word in range(spec.words):
        x = spec.wordline_x(word)
        for lo, hi in spans:
            half_width = spec.wordline_m3 // 2
            box(cell, "M3", x - half_width, lo, x + half_width, hi)
        box(cell, "M3", x - HALF, 0, x + HALF, height)
        _label(cell, f"WL<{first_word + word}>", "M3", (x, height - HALF))
    for x_gate in (-GATE_PITCH // 2, width + GATE_PITCH // 2):
        box(cell, "GATE", x_gate - HALF_GATE, 0, x_gate + HALF_GATE, height)
    for k in range(height // FIN_PITCH):
        y_fin = ACTIVE_ENC + k * FIN_PITCH
        for x0, x1 in ((-_EDGE, 0), (width, width + _EDGE)):
            box(cell, "FIN", x0, y_fin, x1, y_fin + FIN_WIDTH)

    # Select reaches 46 nm past ACTIVE across the rows (NSELECT.ACTIVE.EN.1)
    # and one fin pitch past the gate ends; the frame covers what the tiles
    # leave.  It is n-type beside the rows and p-type beside and above the
    # tap row.
    sel_x0 = -ACTIVE_ABUT_OVERHANG - SELECT_X_ENC
    sel_x1 = width + ACTIVE_ABUT_OVERHANG + SELECT_X_ENC
    sel_y0, sel_y1 = -SELECT_Y_ENC, height + SELECT_Y_ENC
    # Alternate NSELECT and PSELECT along the left/right edges over every tap row.
    edge_bands: list[tuple[str, int, int]] = []
    cursor = sel_y0
    for y_mid in spec.mid_tap_ys:
        edge_bands.append(("NSELECT", cursor, y_mid))
        edge_bands.append(("PSELECT", y_mid, y_mid + MID_TAP_HEIGHT))
        cursor = y_mid + MID_TAP_HEIGHT
    edge_bands.append(("NSELECT", cursor, spec.tap_y))
    edge_bands.append(("PSELECT", spec.tap_y, sel_y1))
    for layer, y0, y1 in edge_bands:
        box(cell, layer, sel_x0, y0, 0, y1)
        box(cell, layer, width, y0, sel_x1, y1)
    box(cell, "NSELECT", 0, sel_y0, width, 0)
    box(cell, "PSELECT", 0, height, width, sel_y1)
    if vt_layer := VT_LAYERS[bitcell.vt]:
        box(cell, vt_layer, sel_x0, sel_y0, 0, sel_y1)
        box(cell, vt_layer, width, sel_y0, sel_x1, sel_y1)
        box(cell, vt_layer, 0, sel_y0, width, 0)
        box(cell, vt_layer, 0, height, width, sel_y1)

    # The bottom strap's VSS V1 sits on the array edge; carry each VSS column
    # on below it so the via keeps its end-cap (V1.M1.EN.1).
    for t in range(spec.tiles):
        x_s = t * bitcell.width + bitcell.sd_xs["S"]
        box(cell, "M1", x_s - HALF, -HALF, x_s + HALF, 0)
        _label(cell, "VSS", "M1", (x_s, HALF))
    for word, bit in sorted(sites):
        _square(cell, "V1", *spec.site(word, bit))

    box(cell, "BOUNDARY", sel_x0, sel_y0, sel_x1, sel_y1)
    return cell


def _label(cell: Any, text: str, metal: str, origin: tuple[float, float]) -> None:
    layer, texttype = PIN_LAYERS[metal]
    cell.add(require_gdspy().Label(text, origin, layer=layer, texttype=texttype))


def main(argv: list[str] | None = None) -> None:
    """Write a ROM tile, or an array with ``--words``: ``asap7-rom-bitcell --fins 2``."""
    args = parse_spec(
        RomBitcellSpec,
        argv,
        description="Generate the ASAP7 poly-wordline NOR-ROM tile.",
        options=(
            Option(
                "words",
                int,
                0,
                "Words in a test array (a multiple of 2); 0 writes the tile.",
            ),
            Option("bits", int, 1, "Bits (rows) in the test array."),
            Option("strap_every", int, 16, "Bit rows per wordline strap row."),
        ),
    )
    spec = args.spec
    if args.words:
        array = RomArraySpec(args.words, args.bits, spec, args.strap_every)
        build = lambda lib: build_rom_array(array, lib=lib)
    else:
        build = lambda lib: build_rom_bitcell(spec, lib=lib)
    cell, out = write_gds(build, args.out)
    print(f"✓ {cell.name} -> {out}")
    print(f"  bit: {spec.word_pitch:g} x {spec.height} nm ({spec.fins} fins)")


if __name__ == "__main__":  # pragma: no cover
    main()
