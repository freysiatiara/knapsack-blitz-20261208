# 0/1 Knapsack Blitz — exact solver, Python 3.13 stdlib only.
# SPDX-License-Identifier: MIT
#
# Reads a batch of knapsack cases from /input/<id>.in
# (MAKEFUN_INPUT_DIR, default /input) and writes one answer per case
# to /output/<id>.out (MAKEFUN_OUTPUT_DIR, default /output).
# Local use: python3 main.py <input.in> <output.out>; with no file
# arguments it falls back to stdin/stdout.
#
# Method per case (cheapest applicable wins):
#   * all items fit            -> sum of values
#   * capacity DP  (n*W small) -> slice/map vectorised update
#   * value DP     (n*sumV small) -> min-weight-per-value DP
#   * meet-in-the-middle (n <= 32)
#   * Pareto frontier list (fallback; the brief guarantees one of the
#     first four bounds holds, so this should never be needed)
#
# NOTE on pruning: item-level "dominance" pruning (dropping an item
# when another has weight <= and value >=) is NOT safe for 0/1
# knapsack and is deliberately not used here. Counterexample:
# items (1,100), (2,100), (2,1), W=3: the unique optimum {first two}
# = 200 contains the "dominated" (2,100) item; dropping it gives 101.
# Only the Pareto-frontier method prunes *states*, which is safe.

import os
import sys
from bisect import bisect_right

CAP = 2000000          # max cells for either DP (n*W or n*sumV)
MITM_MAX_N = 32        # meet-in-the-middle only for small n
INF = 10 ** 30         # larger than any achievable total weight


def cap_dp(items, W):
    """0/1 DP over capacities. dp[c] = best value with weight <= c."""
    if len(items) > 300:
        # Safe per-weight truncation: at most W//w items of weight w can
        # ever be taken, so only the W//w most valuable of each weight
        # class can appear in an optimal solution (swap argument: any
        # taken item outside the top W//w swaps for an unused better one
        # of the same weight). Shrinks e.g. 20,000 items at W=60 to ~261.
        by_w = {}
        for w, v in items:
            by_w.setdefault(w, []).append(v)
        items = []
        for w, vs in by_w.items():
            vs.sort(reverse=True)
            items.extend((w, v) for v in vs[:W // w])
    dp = [0] * (W + 1)
    for w, v in items:
        # Snapshot of the prefix keeps the update 0/1: dp[c] uses the
        # pre-item dp[c-w]. Slice assignment + C-level map/max makes
        # this fast in pure Python.
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp[:W + 1 - w])))
    return dp[W]


def val_dp(items, W, sum_v):
    """0/1 DP over values. dp[x] = min weight achieving value exactly x."""
    dp = [INF] * (sum_v + 1)
    dp[0] = 0
    cur = 0  # max value achievable with the items processed so far
    for w, v in items:
        # Only values up to cur+v can change; the prefix dp[:cur+1] is
        # the pre-item snapshot, so the update stays 0/1.
        dp[v:cur + v + 1] = list(map(min, dp[v:cur + v + 1],
                                     map(w.__add__, dp[:cur + 1])))
        cur += v
    for x in range(sum_v, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def _pareto_pairs(part, W):
    """All subset (weight, value) pairs of part, pruned to the Pareto
    frontier: sorted by weight, values strictly increasing."""
    pairs = [(0, 0)]
    for w, v in part:
        pairs += [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
    pairs.sort()
    ws = []
    vs = []
    best = -1
    for pw, pv in pairs:
        if pv > best:
            best = pv
            ws.append(pw)
            vs.append(pv)
    return ws, vs


def mitm(items, W):
    """Meet-in-the-middle. Enumerate both halves, prune to Pareto
    frontiers, combine with binary search (bisect_right, so a pair
    filling W exactly is found)."""
    half = len(items) // 2
    aw, av = _pareto_pairs(items[:half], W)
    bw, bv = _pareto_pairs(items[half:], W)
    best = 0
    for pw, pv in zip(aw, av):
        i = bisect_right(bw, W - pw) - 1
        if i >= 0:
            tot = pv + bv[i]
            if tot > best:
                best = tot
    return best


def pareto(items, W):
    """Pareto-frontier list method. Exact; used only when no DP or
    MITM bound applies."""
    frontier = [(0, 0)]  # (weight, value), weight asc, value strictly inc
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


def solve_one(items, W):
    """items: usable items only (weight <= W, value > 0)."""
    n = len(items)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    # Cheapest applicable method by estimated cell/subset count.
    cap_cost = n * (W + 1) if n * (W + 1) <= CAP else None
    val_cost = n * (total_v + 1) if n * (total_v + 1) <= CAP else None
    mitm_cost = (1 << (n // 2 + 3)) if n <= MITM_MAX_N else None

    best_cost = None
    method = None
    for cost, m in ((cap_cost, 0), (val_cost, 1), (mitm_cost, 2)):
        if cost is not None and (best_cost is None or cost < best_cost):
            best_cost = cost
            method = m
    if method == 0:
        return cap_dp(items, W)
    if method == 1:
        return val_dp(items, W, total_v)
    if method == 2:
        return mitm(items, W)
    return pareto(items, W)


def solve(data):
    """Parse the whole batch and return the answer lines."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    idx = 0
    t = nums[idx]
    idx += 1
    out = []
    append = out.append
    for _ in range(t):
        if idx + 1 >= len(nums):
            break
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        iappend = items.append
        for _ in range(n):
            w = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if w <= W and v > 0:
                iappend((w, v))
        append(str(solve_one(items, W)))
    return out


def main():
    argv = sys.argv
    in_path = None
    out_path = None
    if len(argv) >= 3:
        in_path = argv[1]
        out_path = argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        if os.path.isdir(in_dir):
            ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
            if ins:
                in_path = os.path.join(in_dir, ins[0])
                out_path = os.path.join(out_dir, ins[0][:-3] + ".out")
    if in_path is not None:
        with open(in_path, "rb") as f:
            data = f.read()
        answers = solve(data)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(answers))
            if answers:
                f.write("\n")
        os.chmod(out_path, 0o644)
    else:
        answers = solve(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers))
        if answers:
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
