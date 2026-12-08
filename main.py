# 0/1 Knapsack Blitz v2 — exact solver, Python 3.13 stdlib only.
# SPDX-License-Identifier: MIT
#
# Reads a batch of knapsack cases from /input/<id>.in
# (MAKEFUN_INPUT_DIR, default /input) and writes one answer per case
# to /output/<id>.out (MAKEFUN_OUTPUT_DIR, default /output).
# Local use: python3 main.py <input.in> <output.out>.
#
# Method, per case:
#   * every usable item fits -> sum of values (C-speed slice sums);
#   * packed-field (SWAR) DP over capacities or over values: the whole
#     DP row lives in one big integer, one field per capacity/value,
#     and each item update is a shift, an add and a SWAR field-wise
#     max/min, all in C;
#   * for larger cases, reduced-cost fixing against the fractional
#     (LP) knapsack bound first: items whose forced inclusion or
#     exclusion loses more than the LP gap are fixed in/out, leaving
#     a small core that the packed DP then solves;
#   * branch-and-bound (fractional bound, density order) for cores
#     with huge capacity and huge values, with meet-in-the-middle as
#     the exact fallback if the node budget is exceeded;
#   * per-weight / per-value truncation when there are very many
#     items but a tiny capacity / tiny total value.
#
# Item-level "dominance" pruning is deliberately NOT used: it is
# unsound for 0/1 knapsack (items (1,100), (2,100), (2,1), W=3 has
# optimum 200 using the "dominated" (2,100); dropping it gives 101).
# Reduced-cost fixing is sound: it only fixes an item when every
# solution disagreeing with the LP optimum on it is provably worse
# than a known feasible incumbent.

import os
import sys

# Packed-DP constants cache: (fields, field width) -> (ones, H, FULL).
_CONSTANTS = {}


def _constants(fields, width):
    key = (fields << 7) | width
    const = _CONSTANTS.get(key)
    if const is None:
        full = (1 << (fields * width)) - 1
        ones = full // ((1 << width) - 1)
        const = (ones, ones << (width - 1), full)
        if fields * width <= 65536:
            _CONSTANTS[key] = const
    return const


def cap_dp(items, W, sum_v):
    """Packed DP over capacities. Field c = best value, weight <= c.

    Field width leaves a guard bit: every field stays below
    2**(width-1), so adding v to all fields never carries into the
    next field and the SWAR compare below never borrows across
    fields. Adding v before the shift makes fields below w zero.
    """
    width = sum_v.bit_length() + 1
    ones, high, full = _constants(W + 1, width)
    guard = width - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * width)) & full
        # high bit of each field of ge is set iff dp_field >= cand_field
        ge = ((dp | high) - cand) & high
        mask = (ge << 1) - (ge >> guard)  # expand to full-field mask
        dp = cand ^ ((dp ^ cand) & mask)
    return dp >> (W * width)


def val_dp(items, W, sum_v):
    """Packed DP over values. Field x = min weight achieving value x,
    capped at INF = W + 1. Field width keeps INF + max weight below
    the guard bit, so the add never carries across fields."""
    inf = W + 1
    max_w = 0
    for w, v in items:
        if w > max_w:
            max_w = w
    width = (inf + max_w).bit_length() + 1
    ones, high, full = _constants(sum_v + 1, width)
    guard = width - 1
    dp = inf * ones - inf  # every field INF except field 0 = 0
    low_cache = {}
    for w, v in items:
        cand = ((dp + w * ones) << (v * width)) & full
        low = low_cache.get(v)
        if low is None:
            # fields below v cannot use this item: mark them INF so
            # the field-wise min never picks the shifted-in zero
            low = inf * (ones & ((1 << (v * width)) - 1))
            low_cache[v] = low
        cand |= low
        ge = ((dp | high) - cand) & high  # dp_field >= cand_field
        mask = (ge << 1) - (ge >> guard)
        dp = dp ^ ((dp ^ cand) & mask)
    # highest field x with dp[x] <= W, via one SWAR compare
    ge = (((W * ones) | high) - dp) & high
    return (ge.bit_length() - 1) // width if ge else 0


class _TooManyNodes(Exception):
    pass


def branch_and_bound(items, W, node_limit=30000):
    """Exact DFS in density order with the fractional-knapsack bound.
    items must already be sorted by decreasing value/weight."""
    from bisect import bisect_right

    n = len(items)
    pref_w = [0] * (n + 1)
    pref_v = [0] * (n + 1)
    for i, (w, v) in enumerate(items):
        pref_w[i + 1] = pref_w[i] + w
        pref_v[i + 1] = pref_v[i] + v
    total_w = pref_w[n]
    total_v = pref_v[n]
    # incumbent: greedy in density order, then fill the remainder
    # from after the break item; also consider the best single item
    best = 0
    rem = W
    break_i = n
    for i, (w, v) in enumerate(items):
        if w <= rem:
            rem -= w
            best += v
        else:
            break_i = i
            break
    fill_rem = rem
    fill_v = best
    for w, v in items[break_i + 1:]:
        if w <= fill_rem:
            fill_rem -= w
            fill_v += v
    if fill_v > best:
        best = fill_v
    for w, v in items:
        if w <= W and v > best:
            best = v
    nodes = 0

    def dfs(i, rem, val):
        nonlocal best, nodes
        nodes += 1
        if nodes > node_limit:
            raise _TooManyNodes
        if val + total_v - pref_v[i] <= best:
            return
        if rem >= total_w - pref_w[i]:
            best = val + total_v - pref_v[i]
            return
        # fractional bound: whole items i..j-1, fraction of item j
        j = bisect_right(pref_w, pref_w[i] + rem, i, n + 1) - 1
        whole_v = pref_v[j] - pref_v[i]
        if j >= n:
            if val + whole_v > best:
                best = val + whole_v
            return
        bw, bv = items[j]
        rem2 = rem - (pref_w[j] - pref_w[i])
        # bound = val + whole_v + bv*rem2/bw, compared exactly
        if (val + whole_v - best) * bw + bv * rem2 <= 0:
            return
        w, v = items[i]
        if w <= rem:
            dfs(i + 1, rem - w, val + v)
        dfs(i + 1, rem, val)

    dfs(0, W, 0)
    return best


def meet_in_the_middle(items, W):
    """Enumerate both halves, prune to Pareto frontiers, combine.
    Subset (weight, value) pairs are encoded as single integers
    (weight << shift) | value, so enumeration and sorting run on
    plain ints instead of tuples."""
    from bisect import bisect_right

    total_v = 0
    for w, v in items:
        total_v += v
    shift = total_v.bit_length()
    limit = ((W + 1) << shift) - 1
    v_mask = (1 << shift) - 1

    def frontier(part):
        pairs = [0]
        for w, v in part:
            delta = (w << shift) + v
            pairs += [p + delta for p in pairs if p + delta <= limit]
        pairs.sort()
        ws = []
        vs = []
        best = -1
        for p in pairs:
            pv = p & v_mask
            if pv > best:
                best = pv
                ws.append(p >> shift)
                vs.append(pv)
        return ws, vs

    half = len(items) // 2
    aw, av = frontier(items[:half])
    bw, bv = frontier(items[half:])
    best = 0
    for pw, pv in zip(aw, av):
        i = bisect_right(bw, W - pw) - 1
        if i >= 0:
            tot = pv + bv[i]
            if tot > best:
                best = tot
    return best


def pareto(items, W):
    """Pareto-frontier list method. Exact fallback for cases where
    neither packed DP dimension is feasible and the core is large;
    the stated bounds should keep this unreachable."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in frontier if pw + w <= W]
        merged = frontier + cand
        merged.sort(key=lambda p: (p[0], -p[1]))
        new_frontier = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                new_frontier.append((pw, pv))
        frontier = new_frontier
    return frontier[-1][1] if frontier else 0


def core_reduce(items, W):
    """Reduced-cost fixing against the fractional knapsack optimum.

    Returns (fixed_value, remaining_capacity, core_items) with core
    items in decreasing density order, or None if the float density
    order is not exactly correct (adjacent cross-multiplication
    check), in which case the caller uses an unreduced method.
    """
    decorated = [(-v / w, w, v) for w, v in items]
    decorated.sort()
    ordered = [(w, v) for _d, w, v in decorated]
    rem = W
    whole_v = 0
    break_i = -1
    prev_w = prev_v = None
    for i, (w, v) in enumerate(ordered):
        if prev_w is not None and prev_v * w < v * prev_w:
            return None  # float order inexact; do not trust the bound
        prev_w, prev_v = w, v
        if break_i < 0:
            if w <= rem:
                rem -= w
                whole_v += v
            else:
                break_i = i
    if break_i < 0 or rem == 0:
        # fractional optimum is integral: greedy is optimal
        return whole_v, 0, []
    bw, bv = ordered[break_i]
    # incumbent: greedy whole items, filled from after the break item
    incumbent = whole_v
    fill_rem = rem
    fill_v = whole_v
    for w, v in ordered[break_i + 1:]:
        if w <= fill_rem:
            fill_rem -= w
            fill_v += v
    if fill_v > incumbent:
        incumbent = fill_v
    if bv > incumbent:
        incumbent = bv
    # LP gap times bw: (whole_v + bv*rem/bw - incumbent) * bw
    gap_num = (whole_v - incumbent) * bw + bv * rem
    fixed_v = 0
    fixed_w = 0
    core = []
    for i, (w, v) in enumerate(ordered):
        if i < break_i:
            # loss if excluded, times bw: (v - (bv/bw)*w) * bw
            if v * bw - bv * w > gap_num:
                fixed_v += v
                fixed_w += w
                continue
        elif i > break_i:
            # loss if included, times bw: ((bv/bw)*w - v) * bw
            if bv * w - v * bw > gap_num:
                continue
        core.append((w, v))
    return fixed_v, W - fixed_w, core


def packed_or_search(items, W, sum_v, density_sorted=False):
    """Solve exactly, choosing packed DP / B&B / MITM by estimated
    packed-DP work (items x packed bits)."""
    n = len(items)
    cap_work = n * (W + 1) * (sum_v.bit_length() + 1) if W <= 4000000 else None
    val_work = n * (sum_v + 1) * (W.bit_length() + 2) if sum_v <= 4000000 else None
    works = [x for x in (cap_work, val_work) if x is not None]
    if works and min(works) <= 8000000:
        if val_work is None or (cap_work is not None and cap_work <= val_work):
            return cap_dp(items, W, sum_v)
        return val_dp(items, W, sum_v)
    if n <= 34:
        if not density_sorted:
            decorated = [(-v / w, w, v) for w, v in items]
            decorated.sort()
            items = [(w, v) for _d, w, v in decorated]
            # verify exact density order; if inexact, go straight to MITM
            for (w1, v1), (w2, v2) in zip(items, items[1:]):
                if v1 * w2 < v2 * w1:
                    return meet_in_the_middle(items, W)
        try:
            return branch_and_bound(items, W)
        except _TooManyNodes:
            return meet_in_the_middle(items, W)
    if works:
        if val_work is None or (cap_work is not None and cap_work <= val_work):
            return cap_dp(items, W, sum_v)
        return val_dp(items, W, sum_v)
    return pareto(items, W)


def solve_items(items, W, total_w=None, total_v=None):
    """items: usable items only (weight <= W, value > 0), not all fitting
    is not assumed; returns the exact optimum."""
    n = len(items)
    if n == 0:
        return 0
    if total_w is None:
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
    if total_w <= W:
        return total_v
    if n > 1500 and W <= 4000:
        # At most W//w items of weight w can be taken, so only the
        # W//w most valuable of each weight class can appear in an
        # optimal solution (swap argument).
        by_w = [[] for _ in range(W + 1)]
        for w, v in items:
            by_w[w].append(v)
        items = []
        for w in range(1, W + 1):
            vs = by_w[w]
            if vs:
                vs.sort(reverse=True)
                items.extend((w, v) for v in vs[:W // w])
        n = len(items)
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
        if total_w <= W:
            return total_v
    elif n > 1500 and total_v <= 4000:
        # Symmetric truncation by value: only the lightest
        # total_v//v items of each value class can be needed.
        by_v = {}
        for w, v in items:
            lst = by_v.get(v)
            if lst is None:
                by_v[v] = [w]
            else:
                lst.append(w)
        items = []
        for v, ws in by_v.items():
            ws.sort()
            items.extend((w, v) for w in ws[:total_v // v])
        n = len(items)
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
        if total_w <= W:
            return total_v
    # Small packed work: solve directly, no core reduction overhead.
    cap_work = n * (W + 1) * (total_v.bit_length() + 1) if W <= 4000000 else None
    val_work = n * (total_v + 1) * (W.bit_length() + 2) if total_v <= 4000000 else None
    works = [x for x in (cap_work, val_work) if x is not None]
    if works and min(works) <= 250000:
        if val_work is None or (cap_work is not None and cap_work <= val_work):
            return cap_dp(items, W, total_v)
        return val_dp(items, W, total_v)
    reduced = core_reduce(items, W)
    if reduced is None:
        return packed_or_search(items, W, total_v)
    fixed_v, rem_w, core = reduced
    if not core:
        return fixed_v
    core_sum_v = 0
    core_sum_w = 0
    for w, v in core:
        core_sum_w += w
        core_sum_v += v
    if core_sum_w <= rem_w:
        return fixed_v + core_sum_v
    return fixed_v + packed_or_search(core, rem_w, core_sum_v,
                                       density_sorted=True)


def solve(data):
    """Parse the whole batch and return the answer lines."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    idx = 1
    out = []
    append = out.append
    for _ in range(nums[0]):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        if n == 0 or W == 0:
            idx += 2 * n
            append("0")
            continue
        ws = nums[idx:idx + 2 * n:2]
        vs = nums[idx + 1:idx + 2 * n:2]
        idx += 2 * n
        if n > 40 and max(ws) <= W:
            total_w = sum(ws)
            if total_w <= W:
                append(str(sum(vs)))
                continue
            if min(vs) > 0:
                append(str(solve_items(list(zip(ws, vs)), W,
                                       total_w, sum(vs))))
                continue
        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v]
        append(str(solve_items(items, W)))
    return out


def main():
    argv = sys.argv
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        names.sort()
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "rb") as f:
        data = f.read()
    answers = solve(data)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        if answers:
            f.write("\n".join(answers))
            f.write("\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
