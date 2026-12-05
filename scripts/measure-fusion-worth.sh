#!/usr/bin/env bash
# THE CHEAP SCREEN — what is fusion worth on this shape, before anyone hunts a plan on it.
#
# blaze-bench's own rule, learned the hard way on the first five-operation MLP:
# before searching a workload's plan space, measure what fusion is worth on it at
# all. If fused-versus-unfused sits inside the noise band, no plan chooser can
# recover anything there and the search is wasted GPU time.
#
# The `single` and `selection` branches answer this too, but they pay for a full
# plan-space search to do it — on attention that is 5-8 cut points and a long
# run. This script answers only the screening question, using `forced` mode: two
# fixed plans, alternated, one binary. No enumeration, no selection.
#
# Protocol is the project's, unchanged and deliberately so — numbers taken under
# a different protocol cannot be compared with the classification table's:
# alternating processes so neither plan owns the cold slot, medians of
# per-process medians, band = half the p5-p95 spread, never min/max, never
# block-measured.
#
#   ROUNDS=12 ARCH=attention SHAPE="BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=257 BLAZE_DEPTH=4" \
#     bash scripts/measure-fusion-worth.sh
#
# Reads: ROUNDS (default 12), ARCH (default attention), SHAPE (env assignments),
#        LABEL (a tag for the output), OUT (raw sample file).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ROUNDS="${ROUNDS:-12}"
ARCH="${ARCH:-attention}"
SHAPE="${SHAPE:-}"
LABEL="${LABEL:-$ARCH}"

BLAZE=target/release/blaze-bench
[ -x "$BLAZE" ] || { echo "missing binary: $BLAZE — cargo build --release -p blaze-bench" >&2; exit 1; }

OUT="${OUT:-/tmp/blaze-fusion-worth-$$.txt}"
: > "$OUT"

# Deliberately does NOT set planner = "adaptive": this is a forced-plan screen,
# and an engaged planner would be selecting rather than obeying.
BURN_TOML_BACKUP=$(mktemp)
cp burn.toml "$BURN_TOML_BACKUP"
restore_burn_toml() { [ -f "$BURN_TOML_BACKUP" ] && cp "$BURN_TOML_BACKUP" burn.toml; rm -f "$BURN_TOML_BACKUP"; }
trap restore_burn_toml EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml

echo "fusion worth — $LABEL"
echo "arch=$ARCH rounds=$ROUNDS shape='$SHAPE'"
echo

for r in $(seq 1 "$ROUNDS"); do
  # Alternate which plan goes first, so neither permanently owns the cold slot
  # at the top of a round.
  if [ $((r % 2)) -eq 0 ]; then order="full none"; else order="none full"; fi
  for plan in $order; do
    line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_BRANCH=forced BLAZE_PLAN="$plan" BLAZE_QUIET=1 \
           "$BLAZE" 2>/dev/null | grep '^RESULT')
    [ -n "$line" ] || { echo "  round $r plan $plan produced no RESULT line" >&2; continue; }
    echo "plan=$plan $line" >> "$OUT"
  done
  printf '.'
done
echo
echo

python3 - "$OUT" "$LABEL" <<'PY'
import sys, re, statistics as st, collections
rows = collections.defaultdict(list)
fused_blocks = collections.defaultdict(set)
for line in open(sys.argv[1]):
    m = dict(re.findall(r'(\w+)=([\w.\-]+)', line))
    if 'median_ms' not in m: continue
    rows[m['plan']].append(float(m['median_ms']))
    for key in ('fused_blocks', 'blocks', 'unfused_ops'):
        if key in m: fused_blocks[m['plan']].add(m[key])

def summarise(v):
    v = sorted(v); med = st.median(v)
    lo = v[max(0, int(0.05 * (len(v) - 1)))]
    hi = v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]
    return med, (hi - lo) / 2 / med * 100 if med else float('nan')

if 'full' not in rows or 'none' not in rows:
    print("  one of the two plans never produced a sample — nothing to compare"); sys.exit(1)

f_med, f_band = summarise(rows['full'])
n_med, n_band = summarise(rows['none'])

# Positive => unfused is slower => fusion is worth that much.
# Negative => unfused is FASTER => no fusion wins, matching the table's sign.
worth = (n_med - f_med) / f_med * 100
band = max(f_band, n_band)
snr = abs(worth) / band if band else float('inf')

print(f"  samples: full n={len(rows['full'])}  none n={len(rows['none'])}")
if fused_blocks:
    for plan in ('full', 'none'):
        if fused_blocks.get(plan):
            print(f"  plan={plan:<5} structure witnesses: {sorted(fused_blocks[plan])}")
print()
print(f"  {'plan':<8}{'median':>12}{'band':>9}")
print("  " + "-" * 30)
print(f"  {'full':<8}{f_med:>9.3f} ms{f_band:>8.2f}%")
print(f"  {'none':<8}{n_med:>9.3f} ms{n_band:>8.2f}%")
print()
print(f"  fusion worth: {worth:+.2f}%   band {band:.2f}%   SNR {snr:.1f}x")
print()
if snr < 1.0:
    print("  INSIDE THE BAND — unmeasured, not small. This shape cannot answer a")
    print("  plan question at this resolution; do not record it as a verdict.")
elif snr < 3.0:
    print("  MARGINAL — clears its band but under 3x. Provisional at best; this")
    print("  project has watched three sub-3x wins evaporate on re-run.")
elif worth > 0:
    print("  FULL FUSION — fusion pays on this shape, resolved.")
else:
    print("  NO FUSION — refusing to fuse is faster on this shape, resolved.")
PY
