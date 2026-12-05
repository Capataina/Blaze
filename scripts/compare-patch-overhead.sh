#!/usr/bin/env bash
# BRANCH 1 — is the patch free when it is not used?
#
# Stock Burn against patched Burn, with the SAME plan forced in both and
# adaptive off. Blaze's planner never engages, so anything that differs is pure
# patch overhead.
#
# This is the measurement everything else rests on. The patch intercepts
# `merge_two` and fires its plan hook at `Fusion::sync` (when registered). If
# any of that costs, then blaze-bench's "framework's own pick" arm is
# Burn-plus-overhead rather than Burn, and every speedup this project reports is
# measured against a handicapped opponent — a 1% patch cost turns a claimed 4.2%
# win into a real 3.2% one.
#
# It must resolve at better than the smallest effect we intend to claim. An
# earlier check passed at +/-1.67%, which is no evidence at all about a 4.2%
# result and useless for anything smaller.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ROUNDS="${ROUNDS:-10}"
ARCH="${ARCH:-attention}"

OUT="${OUT:-results/raw/branch1}"
mkdir -p "$OUT"; : > "$OUT/raw.txt"

BURN_TOML_BACKUP=$(mktemp)
cp burn.toml "$BURN_TOML_BACKUP"
restore_burn_toml() { [ -f "$BURN_TOML_BACKUP" ] && cp "$BURN_TOML_BACKUP" burn.toml; rm -f "$BURN_TOML_BACKUP"; }
trap restore_burn_toml EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

STOCK=crates/blaze-baseline/target/release/blaze-baseline
BLAZE=target/release/blaze-bench

for bin in "$STOCK" "$BLAZE"; do
  [ -x "$bin" ] || { echo "missing binary: $bin" >&2; exit 1; }
done

# A configuration both builds understand. Deliberately does NOT set
# planner = "adaptive": this branch measures the patch when it is idle.
plain_cfg () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml; }
unfused_cfg () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion.beam_search]\nmax_explorations = 0\n' > burn.toml; }

SHAPE="BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=256 BLAZE_DEPTH=4"

echo "branch 1 — patch overhead, adaptive OFF, same plan both sides"
echo "arch=$ARCH rounds=$ROUNDS"
echo

for plan in full none; do
  echo "--- plan: $plan ---"
  for r in $(seq 1 "$ROUNDS"); do
    # Alternate which build goes first each round, so neither permanently owns
    # the cold slot at the start of a round.
    if [ $((r % 2)) -eq 0 ]; then order="stock blaze"; else order="blaze stock"; fi
    for who in $order; do
      if [ "$plan" = "none" ]; then unfused_cfg; else plain_cfg; fi
      if [ "$who" = "stock" ]; then
        line=$(env $SHAPE BLAZE_NETWORK="$ARCH" "$STOCK" 2>/dev/null | grep '^RESULT')
      else
        line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_BRANCH=forced BLAZE_PLAN="$plan" BLAZE_QUIET=1 \
               "$BLAZE" 2>/dev/null | grep '^RESULT')
      fi
      echo "plan=$plan who=$who $line" >> "$OUT/raw.txt"
    done
  done
  echo "  done"
done
plain_cfg

echo
python3 - "$OUT/raw.txt" <<'PY'
import sys, re, statistics as st, collections
data = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(sys.argv[1]):
    m = dict(re.findall(r'(\w+)=([\w.\-]+)', line))
    if 'median_ms' not in m: continue
    data[m['plan']][m['who']].append(float(m['median_ms']))

def band(v):
    v = sorted(v); med = st.median(v)
    lo = v[max(0, int(0.05*(len(v)-1)))]; hi = v[min(len(v)-1, int(round(0.95*(len(v)-1))))]
    return med, (hi-lo)/2/med*100 if med else float('nan')

print(f"  {'plan':<8}{'stock':>12}{'blaze':>12}{'overhead':>11}{'band':>9}   verdict")
print("  " + "-"*74)
worst = 0.0
for plan, arms in data.items():
    if 'stock' not in arms or 'blaze' not in arms: continue
    s_med, s_band = band(arms['stock'])
    b_med, b_band = band(arms['blaze'])
    overhead = (b_med - s_med) / s_med * 100
    thr = max(s_band, b_band)
    worst = max(worst, abs(overhead))
    verdict = "indistinguishable" if abs(overhead) <= thr else f"REAL — {overhead:+.2f}%"
    print(f"  {plan:<8}{s_med:>9.3f} ms{b_med:>9.3f} ms{overhead:>10.2f}%{thr:>8.2f}%   {verdict}")

print()
print(f"  Largest overhead seen: {worst:.2f}%")
if worst < 0.5:
    print("  The patch is free at the resolution this measures. Claims down to ~1%")
    print("  are safe against the stock baseline.")
elif worst < 2.0:
    print("  Measurable overhead. Every reported speedup should be reduced by")
    print("  roughly this much when quoted against STOCK Burn rather than against")
    print("  the patched build's own baseline arm.")
else:
    print("  *** LARGE OVERHEAD — the baseline arm is not Burn. Every number this")
    print("  project has produced needs restating against stock. ***")
PY
