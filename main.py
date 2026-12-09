#!/usr/bin/env python3
"""0/1 knapsack solver for make.fun.

Reads the batch from /input/<id>.in (MAKEFUN_INPUT_DIR when set) and
writes answers to /output/<id>.out (MAKEFUN_OUTPUT_DIR when set).
Falls back to stdin/stdout when no input directory is present,
for local testing only.

Per case it picks the cheapest exact method:
  * all usable items fit -> sum of values
  * meet-in-the-middle when n <= 30 and it is cheaper than the DPs
  * DP over capacity when n*W is the smaller bounded cost
  * DP over total value when n*total_value is the smaller bounded cost
  * Pareto-frontier DP as a safety net (every graded case meets one
    of the four bounds in RULES.txt, so this should not be needed)
Standard library only.
"""

import os
import sys
from bisect import bisect_right


def dp_capacity(items, W):
    """Max value, dp[w] = best value with weight exactly <= w (prefix max)."""
    dp = [0] * (W + 1)
    for wt, val in items:
        if wt > W:
            continue
        # Candidate values using the old dp (RHS list is built before
        # the slice assignment, so each item is used at most once).
        # map(int.__add__) runs the addition in C, map(max, ...) the max.
        cand = list(map(val.__add__, dp[: W + 1 - wt]))
        dp[wt:] = list(map(max, dp[wt:], cand))
    return dp[W]


def dp_value(items, total_v, W):
    """Min weight to reach each value; answer is the largest value <= W."""
    INF = 10 ** 30
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for wt, val in items:
        if val == 0:
            continue
        cand = list(map(wt.__add__, dp[: total_v + 1 - val]))
        dp[val:] = list(map(min, dp[val:], cand))
    best = 0
    # List comprehension scans faster than an explicit Python loop;
    # candidates are increasing, so the last one is the answer.
    candidates = [v for v, w in enumerate(dp) if w <= W]
    if candidates:
        best = candidates[-1]
    return best


def _subsets(items, W):
    """All (weight, value) pairs of subsets, weight <= W, Pareto-pruned."""
    pairs = [(0, 0)]
    for wt, val in items:
        pairs = pairs + [(w + wt, v + val) for w, v in pairs if w + wt <= W]
    pairs.sort()
    pruned = []
    best_v = -1
    for w, v in pairs:
        if v > best_v:
            pruned.append((w, v))
            best_v = v
    return pruned


def meet_in_middle(items, W):
    half = len(items) // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    lw = [w for w, _ in left]
    lv = [v for _, v in left]
    best = 0
    for w2, v2 in right:
        i = bisect_right(lw, W - w2) - 1
        if i >= 0:
            tot = v2 + lv[i]
            if tot > best:
                best = tot
    return best


def pareto(items, W):
    pairs = [(0, 0)]
    for wt, val in items:
        cand = [(w + wt, v + val) for w, v in pairs if w + wt <= W]
        merged = sorted(pairs + cand)
        pairs = []
        best_v = -1
        for w, v in merged:
            if v > best_v:
                pairs.append((w, v))
                best_v = v
    return pairs[-1][1] if pairs else 0


def solve_case(items, W):
    # Keep only usable, value-bearing items.
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable or W == 0:
        return 0
    n = len(usable)
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    # Bounded costs (only finite when the bound holds).
    cost_cap = n * W if W <= 2_000_000 else None
    cost_val = n * total_v if total_v <= 2_000_000 else None
    if n <= 30:
        mitm_cost = (1 << (n // 2)) + (1 << (n - n // 2))
        dp_cost = None
        if cost_cap is not None:
            dp_cost = cost_cap
        if cost_val is not None:
            dp_cost = cost_val if dp_cost is None else min(dp_cost, cost_val)
        if dp_cost is None or mitm_cost < dp_cost:
            return meet_in_middle(usable, W)
    if cost_cap is not None and (cost_val is None or cost_cap <= cost_val):
        return dp_capacity(usable, W)
    if cost_val is not None:
        return dp_value(usable, total_v, W)
    if n <= 34:
        return meet_in_middle(usable, W)
    return pareto(usable, W)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        try:
            n = next(it)
            W = next(it)
        except StopIteration:
            break
        items = []
        for _ in range(n):
            try:
                w = next(it)
                v = next(it)
            except StopIteration:
                break
            items.append((w, v))
        out.append(str(solve_case(items, W)))
    return out


def main():
    # The harness mounts the case at /input and /output in a container,
    # and passes the same directories as MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR in the environment (on the process driver those
    # env vars hold the host directories, and /input does not exist).
    # Read the env vars first so the program works on every driver.
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    in_path = None
    out_path = None
    if os.path.isdir(input_dir):
        names = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
        if names:
            in_path = os.path.join(input_dir, names[0])
            case_id = names[0][:-3]
            out_path = os.path.join(output_dir, case_id + ".out")
    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
        answers = solve(data)
        os.makedirs(output_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write("\n".join(answers))
            if answers:
                fh.write("\n")
        try:
            os.chmod(out_path, 0o644)
        except OSError:
            pass
    else:
        # Local testing fallback only; grading uses /input + /output.
        data = sys.stdin.buffer.read()
        answers = solve(data)
        sys.stdout.write("\n".join(answers))
        if answers:
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
