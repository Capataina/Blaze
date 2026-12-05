#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The drift check: do the two binaries still compute the same numbers?

`blaze-bench` and `blaze-baseline` compile the same shared `blaze-workloads`
crate against patched (`vendor/burn-blaze`) vs. pristine (`vendor/burn-stock`)
Burn checkouts. This check verifies both arms still produce agreeing losses.

The signal is that the same fusion plan stops producing the same loss.

    stock_full  vs  blaze_adaptive    SAME plan, DIFFERENT binaries.
                                      Must agree exactly; any difference is
                                      drift, and that is the whole check.
    stock_none  vs  stock_full        A DIFFERENT plan, deliberately. May
                                      differ at f32 accumulation-order
                                      magnitude and no further.

Measured accumulation-order differences, 2026-08-25: 2.4e-7 on the transformer,
6.4e-5 on the residual net — the larger one because batch norm's variance is a
sum of squares, the most order-sensitive reduction in the tree, and its running
statistics carry each step's difference forward through nine layers, amplifying
rather than damping it. The tolerance sits well above that and well below
anything a real divergence produces.

Written as a file rather than inline in the driver because it is a check with
its own reasoning, and because a heredoc inside a heredoc is how a shell script
acquires a bug nobody can see.

Usage: check_cross_arm_agreement.py <trace-dir> <arch> [<arch> ...]
Exits non-zero if any architecture fails.
"""

import json
import math
import os
import sys

#: Same plan, different binaries — these two must be identical.
SAME_PLAN = ("stock_full", "blaze_adaptive")
#: A different plan may move a loss by this much and no more.
TOLERANCE = 1.0e-3


def losses_by_step(path):
    """Map step -> recorded loss (may be None if non-finite) for every loss step in a trace."""
    with open(path) as handle:
        out = {}
        for line in handle:
            record = json.loads(line)
            if record.get("kind") == "step" and "loss" in record and "step" in record:
                out[record["step"]] = record["loss"]
        return out


def main(argv):
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[-2])
        return 2
    directory, architectures = argv[1], argv[2:]

    print("  cross-arm agreement — same plan must be EXACT, stock_none may")
    print("  differ at f32 accumulation-order magnitude")
    failures = []
    checked = 0
    for architecture in architectures:
        try:
            arms = {
                arm: losses_by_step(os.path.join(directory, f"{architecture}-{arm}-r1.jsonl"))
                for arm in ("stock_full", "stock_none", "blaze_adaptive")
            }
        except FileNotFoundError:
            print(f"    {architecture:<14}skipped — not all three arms present")
            continue

        if not arms["stock_full"]:
            print(f"    {architecture:<14}skipped — no loss records to compare")
            continue

        checked += 1
        same_shared = sorted(set(arms[SAME_PLAN[0]]) & set(arms[SAME_PLAN[1]]))
        identical = bool(same_shared) and all(
            arms[SAME_PLAN[0]][s] == arms[SAME_PLAN[1]][s]
            and arms[SAME_PLAN[0]][s] is not None
            and math.isfinite(arms[SAME_PLAN[0]][s])
            for s in same_shared
        )
        none_shared = sorted(set(arms["stock_none"]) & set(arms["stock_full"]))
        coverage_ok = (
            bool(none_shared)
            and all(
                arms["stock_none"][s] is not None
                and math.isfinite(arms["stock_none"][s])
                and arms["stock_full"][s] is not None
                and math.isfinite(arms["stock_full"][s])
                for s in none_shared
            )
        )
        if not coverage_ok:
            failures.append(architecture)
            print(
                f"    {architecture:<14}"
                f"{'EXACT' if identical else 'DRIFTED':<10}"
                f"stock_none NO VALID OVERLAP ({len(arms['stock_none'])} vs {len(arms['stock_full'])})  FAIL"
            )
            continue
        divergence = max(
            (
                abs(arms["stock_none"][s] - arms["stock_full"][s]) / abs(arms["stock_full"][s])
                for s in none_shared
                if arms["stock_full"][s]
            ),
            default=0.0,
        )
        passed = identical and divergence < TOLERANCE
        if not passed:
            failures.append(architecture)
        print(
            f"    {architecture:<14}"
            f"{'EXACT' if identical else 'DRIFTED':<10}"
            f"stock_none {divergence:.3e}  {'ok' if passed else 'FAIL'}"
        )

    if failures:
        print()
        print(f"  DRIFT CHECK FAILED on {', '.join(failures)}.")
        print("  Either the two binaries have stopped computing the same numbers")
        print("  under the same plan, or a plan difference moved a loss further")
        print("  than accumulation order can explain. Both invalidate every")
        print("  cross-arm comparison until resolved.")
        return 1

    if checked == 0:
        print()
        print("  NOTHING CHECKED — no architecture had all three arms present.")
        print("  Reported as a failure: a check that did not run must not read")
        print("  like one that passed.")
        return 1

    print()
    print(f"  drift check passed on {checked} architecture(s): both binaries")
    print("  compute the same numbers under the same plan")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
