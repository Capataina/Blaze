#!/usr/bin/env bash
# BRANCH 2 — the fair fight.
#
# Blaze on adaptive against stock Burn set to what a user can actually choose:
# full fusion, or none. Total wall-clock for the same number of steps, with
# Blaze charged its FULL selection cost — discovery, sampling under suboptimal
# candidates, the plan switches themselves. Neither arm gets a warm-up, because
# a user does not get to discard their first iterations.
#
# # The fairness argument, which belongs in the write-up rather than assumed
#
# Comparing stock-on-full-fusion against blaze-on-adaptive is only fair if the
# implementer did not already know full fusion was correct. If they knew, stock
# wins outright, having paid nothing to find out. Not knowing is the premise of
# the project, and this comparison is honest precisely because it grants stock
# Burn a free correct guess while making Blaze pay for finding out.
#
# The stronger form is measurable and is also run below: to know which setting
# is right, a user does not merely think about it — they have to RUN BOTH. So
# Blaze's overhead should be compared against the cost of that manual A/B, not
# against zero.
#
# # Scenarios, including the ones Blaze is expected to lose
#
# Reporting the losses is what makes any win credible.
#
#   chain, CNN        adaptive collapses onto full fusion  → expected LOSS
#   MLP @ w1025       adaptive collapses onto no fusion    → expected WIN
#   attention         an intermediate wins, which stock
#                     cannot express at any setting        → the headline
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

STEPS="${STEPS:-1200}"
REPEATS="${REPEATS:-2}"

OUT="${OUT:-results/raw/branch2}"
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

plain_cfg   () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml; }
unfused_cfg () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion.beam_search]\nmax_explorations = 0\n' > burn.toml; }
adaptive_cfg() { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion]\nplanner = "adaptive"\ntrace = "off"\ncache = "off"\n' > burn.toml; }

# name : env
run_scenario () {
  local NAME="$1"; shift
  local ENVS="$1"; shift
  echo "--- $NAME ---"
  for r in $(seq 1 "$REPEATS"); do
    for arm in stock_full stock_none blaze_adaptive; do
      case "$arm" in
        stock_full)     plain_cfg;    line=$(env $ENVS BLAZE_TOTAL_STEPS="$STEPS" "$STOCK" 2>/dev/null | grep '^TOTAL') ;;
        stock_none)     unfused_cfg;  line=$(env $ENVS BLAZE_TOTAL_STEPS="$STEPS" "$STOCK" 2>/dev/null | grep '^TOTAL') ;;
        blaze_adaptive) adaptive_cfg; line=$(env $ENVS BLAZE_BRANCH=adaptive BLAZE_STEPS="$STEPS" BLAZE_QUIET=1 "$BLAZE" 2>/dev/null | grep '^TOTAL') ;;
      esac
      echo "scenario=$NAME arm=$arm $line" >> "$OUT/raw.txt"
    done
  done
  echo "  done"
}

echo "branch 2 — adaptive vs what stock Burn can actually choose"
echo "steps=$STEPS repeats=$REPEATS  (no warm-up for either arm)"
echo

run_scenario attention "BLAZE_NETWORK=attention BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=256 BLAZE_DEPTH=4"
run_scenario mlp1025   "BLAZE_NETWORK=mlp BLAZE_BATCH=256 BLAZE_WIDTH=1025 BLAZE_DEPTH=8 BLAZE_EXPANSION=4"
run_scenario chain     "BLAZE_NETWORK=chain BLAZE_BATCH=512 BLAZE_WIDTH=4096 BLAZE_DEPTH=48"
run_scenario cnn       "BLAZE_NETWORK=cnn BLAZE_BATCH=64 BLAZE_WIDTH=64 BLAZE_CHANNELS=32 BLAZE_DEPTH=3"
plain_cfg

echo
python3 - "$OUT/raw.txt" <<'PY'
import sys, re, statistics as st, collections
data = collections.defaultdict(lambda: collections.defaultdict(list))
order = []
for line in open(sys.argv[1]):
    m = dict(re.findall(r'(\w+)=([\w.\-]+)', line))
    if 'elapsed_s' not in m: continue
    if m['scenario'] not in order: order.append(m['scenario'])
    data[m['scenario']][m['arm']].append(float(m['elapsed_s']))

print(f"  {'scenario':<12}{'stock full':>12}{'stock none':>12}{'blaze':>12}"
      f"{'vs best':>10}{'vs A/B':>10}   verdict")
print("  " + "-"*92)

# Plausibility guard.
#
# The two arms are separate binaries with no shared constant for passes per
# step, so a divergence there is invisible to the compiler and does not look
# like an error — it looks like a spectacular result. It has already happened
# once: the stock arm ran five passes per step against the adaptive loop's one,
# and this table reported Blaze winning by 77%, which is roughly 1 - 1/5.
#
# No fusion decision moves a workload by more than about 20x, and nothing
# measured in this project moves one by more than 15x. A gap beyond that is
# a bug in the harness until proven otherwise.
IMPLAUSIBLE = 2.5
suspicious = []


wins = losses = 0
for s in order:
    a = data[s]
    if not all(k in a for k in ('stock_full','stock_none','blaze_adaptive')): continue
    full = st.median(a['stock_full']); none = st.median(a['stock_none'])
    blaze = st.median(a['blaze_adaptive'])
    best = min(full, none)
    gap  = (blaze - best) / best * 100
    # The strong fairness form: to KNOW which setting is right, a stock user has
    # to run both. That is what Blaze's overhead should be compared against.
    ab   = full + none
    gap_ab = (blaze - ab) / ab * 100
    ratio = max(best, blaze) / max(min(best, blaze), 1e-9)
    if ratio > IMPLAUSIBLE:
        suspicious.append((s, ratio))
    if gap < 0: wins += 1; verdict = f"BLAZE WINS by {abs(gap):.1f}%"
    else:       losses += 1; verdict = f"stock wins by {gap:.1f}%"
    flag = "  <!! IMPLAUSIBLE" if ratio > IMPLAUSIBLE else ""
    print(f"  {s:<12}{full:>9.3f} s{none:>9.3f} s{blaze:>9.3f} s"
          f"{gap:>9.1f}%{gap_ab:>9.1f}%   {verdict}{flag}")

print()
print(f"  Against stock's BEST setting (a lucky correct guess): {wins} win, {losses} loss")
print("  'vs A/B' charges the stock user what it actually costs to LEARN which")
print("  setting is best — running both — which is the comparison a user who")
print("  does not already know the answer is really making.")
PY
