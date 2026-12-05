#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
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
pins = set()
for trace in sorted(RESULTS.rglob("*.jsonl")):
    rel = trace.relative_to(RESULTS)
    if rel.parts and rel.parts[0] == "raw":
        continue  # gitignored scratch traces never enter the published rollup
    summary = None
    header = None
    with open(trace) as fh:
        for line in fh:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind") == "header":
                header = record
            elif record.get("kind") == "summary":
                summary = record  # last summary wins; traces carry exactly one
    if summary is None:
        continue  # partial or killed run: raw evidence stays, the index skips it
    row = {c: summary.get(c, "") for c in COLUMNS}
    row["trace"] = str(trace.relative_to(RESULTS))
    # provenance is transcribed from the trace's own header, never assumed:
    # a pin bump must show up here, not be flattened to whatever was current
    # when this script was written
    row["burn"] = (header or {}).get("burn", "")
    pins.add(row["burn"])
    # summaries key the model dimension as "model_dim"; the CSV column is "dim"
    if not row["dim"]:
        row["dim"] = summary.get("model_dim", "")
    rows.append(row)

if not rows:
    sys.exit("refusing to overwrite the index with zero rows - is results/ present?")
if len(pins) > 1:
    print(f"NOTE: {len(pins)} distinct burn pins in this index: {sorted(pins)}", file=sys.stderr)

with open(OUT, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"{len(rows)} runs -> {OUT.relative_to(ROOT)}", file=sys.stderr)
