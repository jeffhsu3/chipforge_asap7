"""Over-cell routing for abutting CMOS rows.

M4 carries pin escapes inside each row. Same-net pins within a short x window
form a group with one M5 column across the rows it touches. An M6 bus joins a
net's groups in the row that needs the least column extension and has room;
rows above the bank carry buses only. Only one column per bank port rises to
the port's M4 header track above the rows. Columns span only the rows they
serve, so columns in disjoint row ranges share an x position.

A port may instead be *anchored*: its riser column is asked to sit within an
x range where the parent connects to it directly, so it needs no header
track; the row escape absorbs the offset between the cell and the column,
or, when that row is full, a *jog*: a column near the cell rises to a row
with room, an M4 segment there reaches the anchored column, which rises on
from that row. An anchor that finds no free column in its range, or no row
for its run, falls back to a header track. A *bottom* port's column runs
down to the bank's lower edge, where its pin lies. A *right* bottom port's
column is its rightmost group's, so a supply pin sits at the row ends, where
a power-grid strap entering from the right edge can reach it.

Every M5 and M6 end lies on a 48 nm lattice. Tip stagger, parallel run and
same-track gaps are then multiples of 48 nm (ASAP7 M5/M6.S.2, S.4 and S.5
need 40, 40 and 44 nm). The remaining corner rule (S.3) forbids an end that
exactly meets an end on the adjacent track; the packers check it directly.
This is a routing heuristic, not an area optimum.
"""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache

from .compact import assign_tracks

#: Rising port columns end above the header; compare as unbounded.
TOP = 1 << 40
#: Bottom pin columns start at the bank's lower boundary.
BOTTOM = -54
#: Same-net pins within this x window share one M5 column; M4 escapes in
#: each row reach it.
GROUP_SPAN = 864
#: A one-row internal net within this span needs only its M4 escape.
LOCAL_SPAN = 864
#: Rows above the bank available to buses that do not fit over the cells.
BUS_ROWS_ABOVE = 64
#: Relief passes over overfull rows before giving up. Each pass relieves
#: every crowded row at once; passes with anchored ports count separately.
MAX_SPLITS = 64


def _ceil(n, grid):
    return -(-n // grid) * grid


def _band(row):
    """M5 extent covering every M4 escape track of a row, V4 enclosure included."""
    return row * 432 + 36, row * 432 + 420


_MIXED_KIND = object()


class _TrackSpans:
    """Indexed disjoint intervals per track with O(1) adjacent tip checks."""

    __slots__ = ("end_sets", "ends", "start_sets", "starts")

    def __init__(self):
        self.starts: dict[int, list[int]] = {}
        self.ends: dict[int, list[int]] = {}
        self.start_sets: dict[int, set[int]] = {}
        self.end_sets: dict[int, set[int]] = {}

    def fits(self, at: int, lo: int, hi: int) -> bool:
        ss = self.start_sets
        es = self.end_sets
        prev_s = ss.get(at - 1)
        if prev_s is not None and (hi in prev_s or lo in es[at - 1]):
            return False
        next_s = ss.get(at + 1)
        if next_s is not None and (hi in next_s or lo in es[at + 1]):
            return False
        ts = self.starts.get(at)
        if ts is None:
            return True
        te = self.ends[at]
        if len(ts) == 1:
            return not (lo < te[0] + 48 and ts[0] < hi + 48)
        idx = bisect_left(ts, lo)
        if idx > 0 and lo < te[idx - 1] + 48:
            return False
        return not (idx < len(ts) and ts[idx] < hi + 48)

    def add(self, at: int, lo: int, hi: int) -> None:
        ts = self.starts.get(at)
        if ts is None:
            self.starts[at] = [lo]
            self.ends[at] = [hi]
            self.start_sets[at] = {lo}
            self.end_sets[at] = {hi}
        else:
            idx = bisect_left(ts, lo)
            ts.insert(idx, lo)
            self.ends[at].insert(idx, hi)
            self.start_sets[at].add(lo)
            self.end_sets[at].add(hi)


def _fits(spans, at, lo, hi):
    """Can (lo, hi) join ``spans[at]`` without breaking same/adjacent-track rules?"""
    if isinstance(spans, _TrackSpans):
        return spans.fits(at, lo, hi)
    if any(lo < b + 48 and a < hi + 48 for a, b in spans.get(at, ())):
        return False
    return not any(
        hi == a or lo == b for k in (at - 1, at + 1) for a, b in spans.get(k, ())
    )


def _pack_columns(demands, limit, blocked=frozenset(), blocked_bottom=frozenset()):
    """Greedy x for (target x, lo, hi, net, window, kind) demands.

    Tallest first, nearest free slot; a demand with a ``window`` (x lo, x hi)
    tries the slots inside it before any outside, and never takes a slot in
    ``blocked``, where the parent's own M5 lies above the bank. A demand
    reaching ``BOTTOM`` never takes a slot in ``blocked_bottom``. Two columns
    of one net never take adjacent tracks over a shared y range: their vias
    onto one bus or escape would sit 24 nm apart. Nor do two anchored
    columns of different ``kind``: the parent ends them at heights that can
    differ by less than a tip stagger.
    """
    n = len(demands)
    result: list[int | None] = [None] * n
    if not n:
        return result
    last = (limit - 12) // 48
    if last < 0:
        return None
    size = last + 3
    starts: list[list[int]] = [[] for _ in range(size)]
    ends: list[list[int]] = [[] for _ in range(size)]
    start_sets: list[set[int]] = [set() for _ in range(size)]
    end_sets: list[set[int]] = [set() for _ in range(size)]
    kinds: list[object] = [None] * size
    net_spans: dict[tuple[int, object], list[tuple[int, int]]] = {}
    blocked_slots = (
        frozenset((x - 12) // 48 for x in blocked if (x - 12) % 48 == 0)
        if blocked
        else frozenset()
    )
    blocked_bottom_slots = (
        frozenset((x - 12) // 48 for x in blocked_bottom if (x - 12) % 48 == 0)
        if blocked_bottom
        else frozenset()
    )
    # Path-compressed skip pointers for slots already taken by a TOP column:
    # no two TOP columns can share a track.
    top_right = list(range(last + 2))
    top_left = list(range(last + 2))

    def find_right(k: int) -> int:
        r = k
        while top_right[r] != r:
            r = top_right[r]
        while k != r:
            nxt = top_right[k]
            top_right[k] = r
            k = nxt
        return r

    def find_left(k: int) -> int:
        x = k + 1
        left = x
        while top_left[left] != left:
            left = top_left[left]
        while x != left:
            nxt = top_left[x]
            top_left[x] = left
            x = nxt
        return left - 1

    order = sorted(
        range(n),
        key=lambda i: (
            demands[i][2] < TOP,
            demands[i][4] is None,
            (demands[i][4][1] - demands[i][4][0]) if demands[i][4] is not None else 0,
            -(demands[i][2] - demands[i][1]),
            demands[i][0],
            i,
        ),
    )

    def try_slot(
        k: int, lo: int, hi: int, net: object, kind: object, check_blocked: bool
    ) -> bool:
        if check_blocked and k in blocked_slots:
            return False
        if lo == BOTTOM and k in blocked_bottom_slots:
            return False
        idx = k + 1
        if (
            hi in start_sets[idx - 1]
            or lo in end_sets[idx - 1]
            or hi in start_sets[idx + 1]
            or lo in end_sets[idx + 1]
        ):
            return False
        if kind is not None:
            kp = kinds[idx - 1]
            if kp is not None and kp != kind:
                return False
            kn = kinds[idx + 1]
            if kn is not None and kn != kind:
                return False
        ts = starts[idx]
        if ts:
            te = ends[idx]
            if len(ts) == 1:
                if lo < te[0] + 48 and ts[0] < hi + 48:
                    return False
                pos = 0 if lo <= ts[0] else 1
            else:
                pos = bisect_left(ts, lo)
                if pos > 0 and lo < te[pos - 1] + 48:
                    return False
                if pos < len(ts) and ts[pos] < hi + 48:
                    return False
        else:
            pos = 0
        ns_prev = net_spans.get((k - 1, net))
        if ns_prev is not None and any(lo < b and a < hi for a, b in ns_prev):
            return False
        ns_next = net_spans.get((k + 1, net))
        if ns_next is not None and any(lo < b and a < hi for a, b in ns_next):
            return False
        ts.insert(pos, lo)
        ends[idx].insert(pos, hi)
        start_sets[idx].add(lo)
        end_sets[idx].add(hi)
        key = (k, net)
        existing = net_spans.get(key)
        if existing is None:
            net_spans[key] = [(lo, hi)]
        else:
            existing.append((lo, hi))
        if kind is not None:
            cur = kinds[idx]
            if cur is None:
                kinds[idx] = kind
            elif cur != kind:
                kinds[idx] = _MIXED_KIND
        if hi == TOP:
            top_right[k] = k + 1
            top_left[k + 1] = k
        return True

    for i in order:
        target, lo, hi, net, window, kind = demands[i]
        home = min(max(round((target - 12) / 48), 0), last)
        is_top = hi == TOP
        placed_k = -1
        if window is None:
            max_share = (
                16
                if (not is_top and lo == BOTTOM)
                else (
                    12
                    if (not is_top and isinstance(net, str) and net.startswith("DOUT<"))
                    else 0
                )
            )
            if max_share:
                # Prefer sharing a nearby track that already holds a disjoint
                # segment (e.g. BL_BOT sharing BL_TOP, or DOUT sharing an
                # adjacent-row BL_TOP/BL_BOT track) before taking an empty track.
                for step_d in range(max_share + 1):
                    for k in (
                        (home,)
                        if step_d == 0
                        else (home + step_d, home - step_d)
                    ):
                        if (
                            0 <= k <= last
                            and starts[k + 1]
                            and try_slot(k, lo, hi, net, kind, False)
                        ):
                            placed_k = k
                            break
                    if placed_k >= 0:
                        break
            if placed_k < 0:
                r = find_right(home) if is_top else home
                left = find_left(home - 1) if is_top else home - 1
                while r <= last or left >= 0:
                    if r <= last and (left < 0 or r - home <= home - left):
                        k = r
                        r = find_right(r + 1) if is_top else r + 1
                    else:
                        k = left
                        left = find_left(left - 1) if is_top else left - 1
                    if try_slot(k, lo, hi, net, kind, False):
                        placed_k = k
                        break
        else:
            wlo, whi = window
            k_lo = max(0, -((12 - wlo) // 48))
            k_hi = min(last, (whi - 12) // 48)
            check_blocked = bool(blocked_slots)
            if k_lo <= k_hi:
                r0 = max(home, k_lo)
                l0 = min(home - 1, k_hi)
                r = find_right(r0) if is_top else r0
                left = find_left(l0) if is_top else l0
                while r <= k_hi or left >= k_lo:
                    if r <= k_hi and (left < k_lo or r - home <= home - left):
                        k = r
                        r = find_right(r + 1) if is_top else r + 1
                    else:
                        k = left
                        left = find_left(left - 1) if is_top else left - 1
                    if try_slot(k, lo, hi, net, kind, check_blocked):
                        placed_k = k
                        break
            if placed_k < 0:
                r = find_right(home) if is_top else home
                if k_lo <= r <= k_hi:
                    r = find_right(k_hi + 1) if is_top else k_hi + 1
                left = find_left(home - 1) if is_top else home - 1
                if k_lo <= left <= k_hi:
                    left = find_left(k_lo - 1) if is_top else k_lo - 1
                while r <= last or left >= 0:
                    if r <= last and (left < 0 or r - home <= home - left):
                        k = r
                        r = find_right(r + 1) if is_top else r + 1
                        if k_lo <= r <= k_hi:
                            r = find_right(k_hi + 1) if is_top else k_hi + 1
                    else:
                        k = left
                        left = find_left(left - 1) if is_top else left - 1
                        if k_lo <= left <= k_hi:
                            left = find_left(k_lo - 1) if is_top else k_lo - 1
                    if try_slot(k, lo, hi, net, kind, check_blocked):
                        placed_k = k
                        break
        if placed_k < 0:
            return None
        result[i] = 48 * placed_k + 12
    return result


def _pack_buses(demands, spans=None):
    """Greedy M6 tracks for (x lo, x hi, y ranges in preference order).

    Longest buses go first; each takes the track nearest the middle of its
    first range with room. Return (y, range index) per bus, None if none fit.
    ``spans`` carries the tracks already taken, and is extended in place.
    """
    if spans is None:
        spans = _TrackSpans()
    indexed = isinstance(spans, _TrackSpans)
    result: list[tuple[int, int] | None] = [None] * len(demands)
    order = sorted(
        range(len(demands)), key=lambda i: (demands[i][0] - demands[i][1], i)
    )
    track_cache: dict[tuple[int, int], tuple[int, ...] | range] = {}
    for i in order:
        lo, hi, ranges = demands[i]
        for choice, (ylo, yhi) in enumerate(ranges):
            tracks = track_cache.get((ylo, yhi))
            if tracks is None:
                first, last = _ceil(ylo - 16, 64) // 64, (yhi - 16) // 64
                if yhi - ylo > 432:
                    tracks = range(first, last + 1)
                else:
                    middle = (ylo + yhi) / 2
                    tracks = tuple(
                        sorted(
                            range(first, last + 1),
                            key=lambda k: abs(16 + 64 * k - middle),
                        )
                    )
                track_cache[(ylo, yhi)] = tracks
            if indexed:
                fits = spans.fits
                k = next((t for t in tracks if fits(t, lo, hi)), None)
                if k is not None:
                    spans.add(k, lo, hi)
                    result[i] = (16 + 64 * k, choice)
                    break
            else:
                k = next((t for t in tracks if _fits(spans, t, lo, hi)), None)
                if k is not None:
                    spans[k].append((lo, hi))
                    result[i] = (16 + 64 * k, choice)
                    break
    return result


@lru_cache(maxsize=128)
def route_bank(
    points,
    pins,
    row_width,
    row_count,
    pin_width,
    anchors=(),
    bottom=(),
    spans=(),
    edges=None,
    blocked=(),
    diagnostics=False,
    right=(),
    bottom_anchors=(),
    blocked_bottom=(),
):
    """Plan from (net, row, x, y) accesses; return None if this search fails.

    ``anchors`` holds (net, x lo, x hi, kind) windows for anchored ports,
    ``bottom`` the ports pinned at the lower edge, ``spans`` the (net, xs)
    where a parent drops onto a port's header track, ``edges`` the ports
    whose track runs on to the nearer bank edge (every port when None) and
    ``blocked`` the x positions an anchored column may not take. Anchored
    columns of different kinds never sit on adjacent lattice slots.
    ``right`` names the bottom ports whose column is their rightmost group's.

    A row whose escapes need more than its eight M4 tracks is relieved first
    by moving the run of the anchored port with the widest escape crossing
    the crowded x up a row: a short escape to a nearby column, an M4 jog in
    the row above to the anchored column, which rises from there. A run
    with no row left is released to a header track. Failing that, the
    widest group crossing it is split into two groups, each with its own
    column, and the bank is routed again.

    With ``diagnostics``, a failed search retains its last M4 conflicts and
    routing candidate for joint repair. Neither outcome proves infeasibility.
    """
    last_failure = None
    breaks = defaultdict(set)
    anchors = {net: (lo, hi, kind) for net, lo, hi, kind in anchors}
    bot_anchors = {net: (lo, hi, kind) for net, lo, hi, kind in bottom_anchors}
    jogs, tried = {}, defaultdict(set)
    bottom_set = frozenset(bottom)
    spans_dict = dict(spans)
    edges_set = None if edges is None else frozenset(edges)
    blocked_set = frozenset(blocked)
    blocked_bottom_set = frozenset(blocked_bottom)
    right_set = frozenset(right) & bottom_set

    # Pre-group and sort points by net once across all relief passes.
    by_net_raw: dict[object, list[tuple[int, int, int]]] = defaultdict(list)
    for net, row, x, y in points:
        by_net_raw[net].append((row, x, y))
    by_net_sorted = tuple(
        (net, tuple(sorted(set(ps), key=lambda p: (p[1], p[0], p[2]))))
        for net, ps in sorted(by_net_raw.items())
    )

    def build_row_index(groups, columns):
        """Index per-row escape spans and per-net first row once per overfull."""
        row_spans: list[list[tuple[int, int]]] = [[] for _ in range(row_count)]
        row_entries: list[list[tuple[int, object, tuple, int, int]]] = [
            [] for _ in range(row_count)
        ]
        net_first: dict[object, int] = {}
        for i, (net, ps) in enumerate(groups):
            by_row: dict[int, list[int]] = {}
            min_r = row_count
            for rr, x, _ in ps:
                min_r = min(min_r, rr)
                xs = by_row.get(rr)
                if xs is None:
                    by_row[rr] = [x]
                else:
                    xs.append(x)
            prev_first = net_first.get(net)
            if prev_first is None or min_r < prev_first:
                net_first[net] = min_r
            col_x = columns[i]
            for rr, xs in by_row.items():
                if col_x is not None:
                    xs.append(col_x)
                lo = (min(xs) - 24) // 48 * 48
                hi = _ceil(max(xs) + 24, 48) + 40
                row_spans[rr].append((lo, hi))
                row_entries[rr].append((i, net, ps, lo, hi))
        return row_spans, row_entries, net_first

    def load(row_spans, jog_spans, r, lo, hi):
        """Most M4 escapes live at once in row ``r`` over x in [lo, hi]."""
        events = [
            (x, d)
            for a, b in row_spans[r]
            if a < hi and b > lo
            for x, d in ((max(a, lo), 1), (min(b, hi), -1))
        ]
        for rr, a, b in jog_spans.values():
            if rr == r and a < hi and b + 40 > lo:
                events.append((max(a, lo), 1))
                events.append((min(b + 40, hi), -1))
        events.sort()
        live = most = 0
        for _, d in events:
            live += d
            most = max(most, live)
        return most

    def relieve(row, at, row_spans, row_entries, net_first, jog_spans):
        """Relieve one crowded x: move a jog, split a group, or release.

        Anchored ports crossing the crowded x, via a jog or a direct escape,
        can move their run to another row with room. Prefer the move that
        lands in the emptiest row; failing any, split the widest other
        group crossing; failing that, release the widest anchored port to
        a header track. Return False when nothing applies.
        """
        crossing, split = [], None
        for net, (r, lo, hi) in jog_spans.items():
            if r == row and lo <= at < hi + 40:
                crossing.append((hi - lo, net, lo, hi))
        for _i, net, ps, lo, hi in row_entries[row]:
            if at in breaks[net] or not lo <= at < hi:
                continue
            # A jogged port's short escape to its first column stays put.
            if net in anchors and net not in jogs:
                crossing.append((hi - lo, net, lo, hi - 40))
            # Only a group with points on both sides of ``at`` can split.
            if net not in anchors and (split is None or hi - lo > split[0]):
                px_lo = min(x for _, x, _ in ps)
                px_hi = max(x for _, x, _ in ps)
                if px_lo < at <= px_hi:
                    split = (hi - lo, net)
        moves = []
        for width_, net, lo, hi in crossing:
            first = net_first[net]
            tried[net].add(jogs.get(net, first))
            for r in range(first, row_count):
                if r not in tried[net]:
                    moves.append(
                        (
                            load(row_spans, jog_spans, r, lo, hi + 40),
                            -width_,
                            net,
                            r,
                            first,
                            lo,
                            hi,
                        )
                    )
        moves.sort()
        if moves and moves[0][0] < 8:
            _, _, net, r, first, lo, hi = moves[0]
            if r == first:
                jogs.pop(net, None)
                jog_spans.pop(net, None)
            else:
                jogs[net] = r
                jog_spans[net] = (r, lo, hi)
            return True
        if split is not None:
            breaks[split[1]].add(at)
            return True
        if crossing:
            net = max(crossing)[1]
            del anchors[net]
            jogs.pop(net, None)
            jog_spans.pop(net, None)
            return True
        if bot_anchors:
            bot_crossing = [
                (hi - lo, net)
                for _i, net, _ps, lo, hi in row_entries[row]
                if net in bot_anchors and lo <= at < hi
            ]
            if bot_crossing:
                del bot_anchors[max(bot_crossing)[1]]
                return True
        return False

    budget = MAX_SPLITS
    seen_states = set()
    for _ in range(2 * MAX_SPLITS):
        state = (
            frozenset((k, frozenset(v)) for k, v in breaks.items() if v),
            tuple(sorted(anchors.items())),
            tuple(sorted(bot_anchors.items())),
            tuple(sorted(jogs.items())),
        )
        if state in seen_states:
            if anchors or bot_anchors:
                anchors.clear()
                bot_anchors.clear()
                jogs.clear()
                continue
            return last_failure if diagnostics else None
        seen_states.add(state)
        result = _route(
            points,
            pins,
            row_width,
            row_count,
            pin_width,
            breaks,
            anchors,
            bottom_set,
            spans_dict,
            edges_set,
            blocked_set,
            jogs,
            right_set,
            by_net_sorted=by_net_sorted,
            bottom_anchors=bot_anchors,
            blocked_bottom=blocked_bottom_set,
        )
        if result is None:
            return last_failure if diagnostics else None
        if "overfull" not in result:
            return result
        last_failure = result
        events, groups, columns, jog_spans = result["overfull"]
        jog_spans = dict(jog_spans)
        if (anchors or bot_anchors) and budget == 0:
            # Out of passes with anchors in play: route as before, without.
            anchors.clear()
            bot_anchors.clear()
            jogs.clear()
            continue
        if anchors or bot_anchors:
            budget -= 1
        row_spans, row_entries, net_first = build_row_index(groups, columns)
        for row, at in events:
            if not relieve(row, at, row_spans, row_entries, net_first, jog_spans):
                if anchors or bot_anchors:
                    anchors.clear()
                    bot_anchors.clear()
                    jogs.clear()
                    break
                return last_failure if diagnostics else None
    return last_failure if diagnostics else None


def _route(
    points,
    pins,
    row_width,
    row_count,
    pin_width,
    breaks,
    anchors,
    bottom,
    spans,
    edges,
    blocked,
    jogs,
    right=frozenset(),
    *,
    by_net_sorted=None,
    bottom_anchors=None,
    blocked_bottom=frozenset(),
):
    if by_net_sorted is None:
        by_net = defaultdict(list)
        for net, row, x, y in points:
            by_net[net].append((row, x, y))
        by_net_sorted = tuple(
            (net, tuple(sorted(set(ps), key=lambda p: (p[1], p[0], p[2]))))
            for net, ps in sorted(by_net.items())
        )
    pin_set = frozenset(pins)
    groups = []
    local_only = set()
    for net, sorted_ps in by_net_sorted:
        net_breaks = breaks.get(net)
        if not net_breaks:
            group = []
            for point in sorted_ps:
                if group and point[1] - group[0][1] > GROUP_SPAN:
                    groups.append((net, tuple(group)))
                    group = []
                group.append(point)
            if group:
                groups.append((net, tuple(group)))
            if (
                net not in pin_set
                and sorted_ps[-1][1] - sorted_ps[0][1] <= LOCAL_SPAN
                and len({r for r, _, _ in sorted_ps}) == 1
            ):
                local_only.add(net)
        else:
            group = []
            for point in sorted_ps:
                if group and (
                    point[1] - group[0][1] > GROUP_SPAN
                    or any(group[-1][1] < b <= point[1] for b in net_breaks)
                ):
                    groups.append((net, tuple(group)))
                    group = []
                group.append(point)
            if group:
                groups.append((net, tuple(group)))
    groups.sort(key=lambda g: (sum(x for _, x, _ in g[1]) / len(g[1]), g))
    by_group = defaultdict(list)
    for i, (net, _) in enumerate(groups):
        if net not in local_only:
            by_group[net].append(i)
    nets = sorted(n for n, members in by_group.items() if len(members) > 1)
    if edges is None:
        edges = pin_set
    # A port rises to the header unless it is only a bottom pin.
    rising = {n for n in pins if n in spans or n in anchors or n not in bottom}
    risers = {}
    for net, members in by_group.items():
        if net not in pin_set:
            continue
        if net in rising:
            # The highest group's column rises to the header; a bus joins
            # the rest. Lower groups never block the rows above them.
            # Groups are in x order; a right port takes the rightmost.
            risers[net] = max(
                members,
                key=lambda i: (
                    max(r for r, _, _ in groups[i][1]),
                    i if net in right else -i,
                ),
            )
        else:
            # A column that only descends to a bottom pin starts from the
            # lowest group.
            risers[net] = min(
                members,
                key=lambda i: (
                    min(r for r, _, _ in groups[i][1]),
                    -i if net in right else i,
                ),
            )
    rows = {i: [r for r, _, _ in groups[i][1]] for ms in by_group.values() for i in ms}
    row_bounds = {i: (min(rs), max(rs)) for i, rs in rows.items()}
    targets = {
        i: sorted(x for _, x, _ in groups[i][1])[len(groups[i][1]) // 2] for i in rows
    }
    # A jogged anchor keeps its cell's column ordinary and puts the window
    # on a second column, which rises from the jog row.
    jog_rows = {
        net: r
        for net, r in jogs.items()
        if net in anchors
        and net in risers
        and len(by_group[net]) == 1
        and row_bounds[risers[net]][1] < r < row_count
    }
    windows, kinds = {}, {}
    for net, (lo, hi, kind) in anchors.items():
        if net not in risers:
            continue
        key = ("J", net) if net in jog_rows else risers[net]
        windows[key] = (lo, hi)
        kinds[key] = kind
        targets[key] = min(max(targets[risers[net]], lo), hi)
    if bottom_anchors:
        for net, (lo, hi, kind) in bottom_anchors.items():
            if net not in risers or net in anchors:
                continue
            key = risers[net]
            windows[key] = (lo, hi)
            kinds[key] = kind
            targets[key] = min(max(targets[key], lo), hi)
    limit = max(pin_width, row_width + 324) - 108
    # Each bus prefers the row needing the least column extension.
    choices = {}
    dual_mode = bool(bottom_anchors) or len(bottom) > len(pins)
    for net in nets:
        own = [row_bounds[i] for i in by_group[net]]
        prefer_lower = dual_mode and max(hi for _, hi in own) < row_count // 2
        choices[net] = sorted(
            range(row_count),
            key=lambda b, own=own, pl=prefer_lower: (
                sum(max(0, b - hi) + max(0, lo - b) for lo, hi in own),
                b if pl else -b,
            ),
        ) + [row_count]
    header = _ceil(row_count * 432 + 48, 48) + 12
    width = _ceil(max(pin_width, row_width + 324), 432)

    bus_ranges = [
        (_band(b)[0] + 27, _band(b)[1] - 27) for b in range(row_count)
    ] + [(_band(row_count)[0] + 27, _band(row_count + BUS_ROWS_ABOVE)[1] - 27)]
    band_lo = [_band(b)[0] for b in range(row_count + 1)]
    band_hi = [_band(b)[1] for b in range(row_count + 1)]
    routed_keys = sorted(rows)
    extra_keys = sorted(("J", net) for net in jog_rows)
    all_keys = routed_keys + extra_keys
    key_meta = [
        (
            k,
            targets[k],
            groups[k][0] if isinstance(k, int) else k[1],
            windows.get(k),
            kinds.get(k),
        )
        for k in all_keys
    ]

    def settle(on_m4):
        """Pack columns and M6 buses until every bus keeps its row.

        Buses in ``on_m4`` take an M4 header track instead, so their columns
        rise to the top.
        """
        bus_row = {net: rows_[0] for net, rows_ in choices.items()}
        bus_y = {}
        rounds = 2 * row_count + 8
        stable = defaultdict(int)
        on_m6 = [net for net in nets if net not in on_m4]
        for step in range(rounds + 2):
            # A bus that has kept its row for two rounds is held there, so
            # the loop settles; the last rounds hold every bus, and one that
            # no longer fits its row goes to a band above the rows instead.
            final = step >= rounds
            column_spans, jog_columns = {}, {}
            for net, members in by_group.items():
                bus = bus_row.get(net)
                in_m4 = net in on_m4
                jog_r = jog_rows.get(net)
                for i in members:
                    lo, hi = row_bounds[i]
                    if bus is not None and bus < row_count:
                        lo = min(lo, bus)
                        hi = max(hi, bus)
                    if jog_r is not None and jog_r > hi:
                        hi = jog_r
                    if in_m4:
                        column_spans[i] = (band_lo[lo], TOP)
                    else:
                        high = band_hi[hi]
                        if bus is not None and bus >= row_count:
                            alt = _ceil(bus_y.get(net, band_hi[row_count]) - 9, 48) + 36
                            high = max(high, alt)
                        column_spans[i] = (band_lo[lo], high)
                if net in risers:
                    ri = risers[net]
                    low, high = column_spans[ri]
                    if net in rising and jog_r is None:
                        high = TOP
                    if net in bottom:
                        low = BOTTOM
                    column_spans[ri] = (low, high)
                if jog_r is not None:
                    column_spans["J", net] = (band_lo[jog_r], TOP)
            placed = _pack_columns(
                [
                    (tgt, *column_spans[k], net_k, win_k, kind_k)
                    for k, tgt, net_k, win_k, kind_k in key_meta
                ],
                limit,
                blocked,
                blocked_bottom,
            )
            if placed is None:
                return None
            columns: list[int | None] = [None] * len(groups)
            for k, x in zip(all_keys, placed):
                if isinstance(k, int):
                    columns[k] = x
                else:
                    jog_columns[k[1]] = x
            demands, order = [], {}
            for net in on_m6:
                xs = [columns[i] for i in by_group[net]]
                # Keep the current row while it has room, so the loop settles.
                held = final or stable[net] >= 2
                cur = bus_row[net]
                if held:
                    ord_net = [cur]
                else:
                    ord_net = [cur, *(b for b in choices[net] if b != cur)]
                order[net] = ord_net
                # V5 needs 27 nm of M5 beyond its centre, and M6 23 nm beyond.
                ranges = [bus_ranges[b] for b in ord_net]
                demands.append((min(xs) - 24, max(xs) + 24, ranges))
            taken = _TrackSpans()
            packed = _pack_buses(demands, taken)
            if any(p is None for p in packed):
                if step > rounds:
                    return None
                # Free the stuck buses into any band above the rows, around
                # the buses already placed.
                stuck = [k for k, p in enumerate(packed) if p is None]
                above_range = [bus_ranges[row_count]]
                for k in stuck:
                    net = on_m6[k]
                    order[net] = [row_count]
                    demands[k] = (*demands[k][:2], above_range)
                    stable[net] = 0
                freed = _pack_buses([demands[k] for k in stuck], taken)
                if any(p is None for p in freed):
                    return None
                for k, p in zip(stuck, freed):
                    packed[k] = p
            bus_y = {net: p[0] for net, p in zip(on_m6, packed) if p}
            rows_now = dict(bus_row)
            rows_now.update(
                {net: order[net][p[1]] for net, p in zip(on_m6, packed) if p}
            )
            if rows_now == bus_row:
                for net, p in zip(on_m6, packed):
                    if p and bus_row[net] >= row_count:
                        for i in by_group[net]:
                            if column_spans[i][1] < TOP:
                                hi = row_bounds[i][1]
                                if net in jog_rows and jog_rows[net] > hi:
                                    hi = jog_rows[net]
                                column_spans[i] = (
                                    column_spans[i][0],
                                    max(band_hi[hi], _ceil(p[0] - 9, 48) + 36),
                                )
                return (
                    columns,
                    jog_columns,
                    column_spans,
                    routed_keys,
                    bus_row,
                    on_m6,
                    packed,
                    demands,
                )
            for net in on_m6:
                stable[net] = stable[net] + 1 if rows_now[net] == bus_row[net] else 0
            bus_row = rows_now
        return None

    def extent(xs):
        return (min(xs) - 24) // 48 * 48, _ceil(max(xs) + 24, 48)

    def riser_x(net, columns, jog_columns):
        """The column of ``net`` that rises above the rows."""
        return jog_columns.get(net, columns[risers[net]])

    def port_columns(net, columns, jog_columns, on_m4):
        """Columns of ``net`` that rise to its header track."""
        if net in on_m4:
            return tuple(columns[i] for i in by_group[net])
        return (riser_x(net, columns, jog_columns),)

    def port_spans(columns, jog_columns, on_m4=frozenset()):
        """Header span of every port that needs a track.

        A port whose own bus moved onto M4 has every column rise to its one
        header track, which then spans them all.
        """
        result = {}
        for net in pins:
            if net not in risers:
                if spans.get(net):
                    raise ValueError(f"bank port {net} has no access")
                continue
            column = riser_x(net, columns, jog_columns)
            lo, hi, _ = anchors.get(net, (None, None, None))
            if lo is not None and lo <= column <= hi and net not in on_m4:
                continue
            if net in bottom and not spans.get(net) and net not in on_m4:
                continue
            lo, hi = extent(
                [*port_columns(net, columns, jog_columns, on_m4), *spans.get(net, ())]
            )
            if net in edges and net not in bottom:
                if lo < width - hi:
                    lo = -48
                else:
                    hi = max(hi, width + 48)
            result[net] = (lo, hi)
        return result

    settled = settle(frozenset())
    if settled is None:
        return None
    columns, jog_columns, column_spans, routed, bus_row, on_m6, packed, demands = (
        settled
    )
    # Buses that overflowed above the rows cost a 432 nm band of M6 per five;
    # an M4 header track costs 48 nm. Move the highest down onto M4 tracks
    # until the two layers end at about the same height.
    ports = port_spans(columns, jog_columns)
    bus_y = {
        net: p[0] for net, p in zip(on_m6, packed) if p and bus_row[net] >= row_count
    }
    above = sorted(bus_y, key=lambda net: (-bus_y[net], net))
    on_m4 = set()
    m4_margin = 148 if anchors or spans else 0
    while above:
        top_m6 = bus_y[above[0]]
        trial = on_m4 | {n for n in above if bus_y[n] == top_m6}
        channel = list(ports.values()) + [
            extent([columns[i] for i in by_group[net]]) for net in trial
        ]
        tracks = 0
        if channel:
            assigned, _ = assign_tracks(
                tuple((lo, hi + 40) for lo, hi in channel), end_space=40
            )
            tracks = max(assigned) + 1
        if top_m6 <= header + 48 * max(tracks - 1, 0) + m4_margin:
            break
        on_m4 = trial
        above = [n for n in above if bus_y[n] != top_m6]
    if on_m4:
        settled = settle(frozenset(on_m4))
        if settled is None:
            return None
        columns, jog_columns, column_spans, routed, bus_row, on_m6, packed, demands = (
            settled
        )
        ports = port_spans(columns, jog_columns, frozenset(on_m4))
    return finish_route(
        {
            "groups": groups,
            "columns": columns,
            "column_spans": column_spans,
            "routed": routed,
            "bus_row": bus_row,
            "on_m6": on_m6,
            "packed": packed,
            "demands": demands,
            "jog_columns": jog_columns,
            "jog_rows": jog_rows,
            "risers": risers,
            "rising": rising,
            "by_group": by_group,
            "on_m4": on_m4,
            "anchors": dict(anchors),
            "spans": spans,
            "bottom": bottom,
            "edges": edges,
            "header": header,
            "width": width,
            "limit": limit,
            "row_count": row_count,
            "row_width": row_width,
            "pins": pins,
            "blocked": blocked,
            "blocked_bottom": blocked_bottom,
            "targets": targets,
            "windows": windows,
            "kinds": kinds,
        }
    )


def finish_route(candidate):
    """Assign M4 escapes and emit a fixed placement/column/bus candidate.

    Failed candidates retain the topology and geometry needed for a joint
    placement/routing repair. A failure is not an infeasibility proof.
    """
    (
        groups,
        columns,
        column_spans,
        routed,
        on_m6,
        packed,
        demands,
        jog_columns,
        jog_rows,
        risers,
        rising,
        by_group,
        on_m4,
        anchors,
        spans,
        bottom,
        edges,
        header,
        width,
        row_count,
        pins,
    ) = (
        candidate[k]
        for k in (
            "groups",
            "columns",
            "column_spans",
            "routed",
            "on_m6",
            "packed",
            "demands",
            "jog_columns",
            "jog_rows",
            "risers",
            "rising",
            "by_group",
            "on_m4",
            "anchors",
            "spans",
            "bottom",
            "edges",
            "header",
            "width",
            "row_count",
            "pins",
        )
    )

    def extent(xs):
        return (min(xs) - 24) // 48 * 48, _ceil(max(xs) + 24, 48)

    def riser_x(net, columns, jog_columns):
        """The column of ``net`` that rises above the rows."""
        return jog_columns.get(net, columns[risers[net]])

    def port_columns(net, columns, jog_columns, on_m4):
        """Columns of ``net`` that rise to its header track."""
        if net in on_m4:
            return tuple(columns[i] for i in by_group[net])
        return (riser_x(net, columns, jog_columns),)

    def port_spans(columns, jog_columns, on_m4=frozenset()):
        """Header span of every port that needs a track.

        A port whose own bus moved onto M4 has every column rise to its one
        header track, which then spans them all.
        """
        result = {}
        for net in pins:
            if net not in risers:
                if spans.get(net):
                    raise ValueError(f"bank port {net} has no access")
                continue
            column = riser_x(net, columns, jog_columns)
            lo, hi, _ = anchors.get(net, (None, None, None))
            if lo is not None and lo <= column <= hi and net not in on_m4:
                continue
            if net in bottom and not spans.get(net) and net not in on_m4:
                continue
            lo, hi = extent(
                [*port_columns(net, columns, jog_columns, on_m4), *spans.get(net, ())]
            )
            if net in edges and net not in bottom:
                if lo < width - hi:
                    lo = -48
                else:
                    hi = max(hi, width + 48)
            result[net] = (lo, hi)
        return result

    ports = port_spans(columns, jog_columns, frozenset(on_m4))
    spans_by_group = column_spans
    displacement = max(
        (max(abs(columns[i] - x) for _, x, _ in groups[i][1]) for i in routed),
        default=0,
    )
    # A jog joins a jogged anchor's two columns on its row's M4 channel.
    jog_spans = {
        net: (r, *extent([columns[risers[net]], jog_columns[net]]))
        for net, r in jog_rows.items()
    }
    # Every row's M4 channel: escapes to columns, and jogs between columns.
    by_row: list[list[tuple[object, tuple, int, int]]] = [[] for _ in range(row_count)]
    for i, (_net, ps) in enumerate(groups):
        row_acc: dict[int, list[tuple[int, int]]] = {}
        for r, x, y in ps:
            acc = row_acc.get(r)
            if acc is None:
                row_acc[r] = [(x, y)]
            else:
                acc.append((x, y))
        col_x = columns[i]
        for r, acc in row_acc.items():
            xs = [x for x, _ in acc]
            if col_x is not None:
                xs.append(col_x)
            lo = (min(xs) - 24) // 48 * 48
            hi = _ceil(max(xs) + 24, 48)
            by_row[r].append((i, tuple(acc), lo, hi))
    for net, (r, lo, hi) in jog_spans.items():
        by_row[r].append((("J", net), (), lo, hi))
    channels, overfull, peaks = {}, [], {}
    for row in range(row_count):
        local = by_row[row]
        channels[row] = local
        # Reject an overfull row before asking CP-SAT to minimize a channel
        # that cannot fit. End events precede starts at a shared endpoint.
        events = sorted(
            (x, delta) for _, _, a, b in local for x, delta in ((a, 1), (b + 40, -1))
        )
        live, peak = 0, (0, 0)
        for x, delta in events:
            live += delta
            if live > 8:
                overfull.append((row, x))
                break
            if live > peak[0] or (live == peak[0] and x > peak[1]):
                peak = (live, x)
        peaks[row] = peak[1]
    if overfull:
        return {
            "overfull": (overfull, groups, columns, jog_spans),
            "candidate": candidate,
        }
    escapes, jog_tracks, certificates = [], [], []
    for row, local in channels.items():
        intervals = tuple((a, b + 40) for _, _, a, b in local)
        assignment = assign_tracks(intervals, end_space=40)
        if assignment.track_count > 8:
            # Aligned tips need a spare track: relieve the busiest x.
            overfull.append((row, peaks[row]))
            continue
        certificates.append(
            {
                **assignment.certificate(intervals, 40),
                "channel": "row",
                "row": row,
                "layer": "M4",
                "track_y_nm": row * 432 + 60,
                "pitch_nm": 48,
                "nets": tuple(
                    groups[key][0] if isinstance(key, int) else key[1]
                    for key, _, _, _ in local
                ),
            }
        )
        for (key, accesses, lo, hi), track in zip(local, assignment.tracks):
            y = row * 432 + 60 + 48 * track
            if isinstance(key, int):
                escapes.append((key, y, accesses, lo, hi))
            else:
                net = key[1]
                jog_tracks.append(
                    (net, y, lo, hi, (columns[risers[net]], jog_columns[net]))
                )
    if overfull:
        return {
            "overfull": (overfull, groups, columns, jog_spans),
            "candidate": candidate,
        }
    buses = tuple(
        (net, p[0], lo, hi, tuple(columns[i] for i in by_group[net]))
        for net, p, (lo, hi, _) in zip(on_m6, packed, demands)
        if p
    )
    anchored = {
        net: riser_x(net, columns, jog_columns)
        for net, (lo, hi, _) in anchors.items()
        if net in risers and lo <= riser_x(net, columns, jog_columns) <= hi
    }
    return {
        "groups": tuple(groups),
        "columns": tuple(columns),
        "column_shapes": tuple(
            (groups[i][0], columns[i], *spans_by_group[i]) for i in routed
        )
        + tuple(
            (net, x, *spans_by_group["J", net])
            for net, x in sorted(jog_columns.items())
        ),
        "escapes": tuple(escapes),
        "routing_certificates": certificates,
        "jogs": tuple(jog_tracks),
        "buses": buses,
        "m4_buses": {
            net: (
                *extent([columns[i] for i in by_group[net]]),
                tuple(columns[i] for i in by_group[net]),
            )
            for net in sorted(on_m4)
            if net not in pins
        },
        "port_spans": ports,
        "header": header,
        "port_columns": {
            n: port_columns(n, columns, jog_columns, on_m4)
            if n in risers and (n in rising or n in on_m4)
            else ()
            for n in pins
        },
        "anchored": anchored,
        "bottom": {n: columns[risers[n]] for n in pins if n in bottom and n in risers},
        "width": width,
        "max_pin_displacement_nm": displacement,
    }


def route_header(plan):
    """Assign the M4 header; return (tracks, height, certificate or None).

    Every port that needs a track spans its M5 column and the x positions
    where a parent drops onto it (`port_spans`), and every bus moved onto
    M4 spans its columns. Disjoint spans share tracks. ``tracks`` maps each
    net to (y, left end, right end).
    """
    local = [(net, lo, hi) for net, (lo, hi) in plan["port_spans"].items()]
    local += [(net, lo, hi) for net, (lo, hi, _) in plan["m4_buses"].items()]
    tracks = {}
    certificate = None
    if local:
        intervals = tuple((lo, hi + 40) for _, lo, hi in local)
        assignment = assign_tracks(intervals, end_space=40)
        tracks = {
            net: (plan["header"] + 48 * track, lo, hi)
            for (net, lo, hi), track in zip(local, assignment.tracks)
        }
        certificate = {
            **assignment.certificate(intervals, 40),
            "channel": "header",
            "layer": "M4",
            "track_y_nm": plan["header"],
            "pitch_nm": 48,
            "nets": tuple(net for net, _, _ in local),
        }
    top = max(
        [y + 48 for y, _, _ in tracks.values()]
        + [y + 48 for _, y, _, _, _ in plan["buses"]]
        # Columns may climb above the rows to a bus there.
        + [hi for _, _, _, hi in plan["column_shapes"] if hi < TOP],
        default=plan["header"],
    )
    return tracks, _ceil(top, 54), certificate
