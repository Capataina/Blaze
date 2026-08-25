#!/usr/bin/env python3
"""Rebuild results/all-runs-rollup.csv from every trace under results/.

The rollup is the quotable index over the raw JSON Lines traces: one row per
run, taken verbatim from each trace's own summary record. It carries no
aggregation — medians across repeats are computed by the consumer (see
results/takeover-claims.md), never here, so a disagreement between a claim
and this file is always a claim defect. Regenerate after every measurement
block; the script is idempotent and ordering is stable (path-sorted).
"""
import csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "all-runs-rollup.csv"

COLUMNS = ["trace","architecture","shape","width","dim","arm","repeat","smoke",
           "steps","warmup_steps","settle_step","fee_seconds","fee_is_lower_bound",
           "window_steps","window_median_ms","window_mean_ms","window_band_pct",
           "first_100_mean_ms","last_100_mean_ms","final_loss","final_accuracy",
           "decision","equivalence","burn"]

rows = []
for trace in sorted(RESULTS.rglob("*.jsonl")):
    summary = None
    with open(trace) as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind") == "summary":
                summary = record  # last summary wins; traces carry exactly one
    if summary is None:
        continue  # partial or killed run: raw evidence stays, the index skips it
    row = {c: summary.get(c, "") for c in COLUMNS}
    row["trace"] = str(trace.relative_to(RESULTS))
    row["burn"] = "0.22.0-pre.2 @ 2c06be35"
    # summaries store arm under "arm" and misc knobs as flat strings already;
    # width/dim may live in the summary's extra fields
    for k in ("width","dim"):
        if not row[k]:
            row[k] = summary.get(k, "")
    rows.append(row)

with open(OUT, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"{len(rows)} runs -> {OUT.relative_to(ROOT)}", file=sys.stderr)
