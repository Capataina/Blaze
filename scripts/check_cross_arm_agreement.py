"""The drift check: do the two binaries still compute the same numbers?

`blaze-bench` and `blaze-baseline` are compiled against different Burn
checkouts and share their training code only BY SOURCE, through `#[path]`
includes. Nothing at compile time can catch them drifting apart, and a drift
does not present as an error — it presents as a fusion result.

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
import os
import sys

#: Same plan, different binaries — these two must be identical.
SAME_PLAN = ("stock_full", "blaze_adaptive")
#: A different plan may move a loss by this much and no more.
TOLERANCE = 1.0e-3


def losses(path):
    """Every recorded loss in a trace, in step order."""
    with open(path) as handle:
        out = []
        for line in handle:
            record = json.loads(line)
            if record.get("kind") == "step" and "loss" in record:
                out.append(record["loss"])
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
                arm: losses(os.path.join(directory, f"{architecture}-{arm}-r1.jsonl"))
                for arm in ("stock_full", "stock_none", "blaze_adaptive")
            }
        except FileNotFoundError:
            # A scoped run may not have produced every arm. Skipping is right;
            # silently passing a check that never ran is not, so it is counted.
            print(f"    {architecture:<14}skipped — not all three arms present")
            continue

        if not arms["stock_full"]:
            print(f"    {architecture:<14}skipped — no loss records to compare")
            continue

        checked += 1
        identical = arms[SAME_PLAN[0]] == arms[SAME_PLAN[1]]
        divergence = max(
            (
                abs(none - full) / abs(full)
                for none, full in zip(arms["stock_none"], arms["stock_full"])
                if full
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
