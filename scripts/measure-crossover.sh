#!/usr/bin/env bash
# Where does adaptive overtake stock?
#
# A single training length answers the wrong question. Selection is paid once
# and the saving is paid every step afterwards, so the comparison depends
# entirely on how long the training is:
#
#   stock  total = N x slow_step
#   blaze  total = selection + N x fast_step
#   level at  N* = selection / (slow_step - fast_step)
#
# Below N* adaptive is behind, having bought something it has not yet used.
# Above it, adaptive is ahead and the gap widens without limit. Reporting one
# short run as the verdict is like judging a mortgage by the deposit.
#
# So this measures each arm at TWO training lengths and fits
#
#   total(N) = fixed + per_step x N
#
# which separates the one-off cost from the recurring one. `fixed` for stock is
# near zero by construction, since it pays nothing to decide; `fixed` for blaze
# is what selection actually cost, measured rather than asserted. The crossover
# then follows from the fit, and can be checked against the raw points.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

SHORT="${SHORT:-100}"
LONG="${LONG:-600}"
REPEATS="${REPEATS:-3}"
ARCH="${ARCH:-attention}"
SHAPE="${SHAPE:-BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=256 BLAZE_DEPTH=4}"

OUT="${OUT:-results/raw/crossover}"
mkdir -p "$OUT"; : > "$OUT/raw.txt"

STOCK=crates/blaze-baseline/target/release/blaze-baseline
BLAZE=target/release/blaze-bench
for bin in "$STOCK" "$BLAZE"; do
  [ -x "$bin" ] || { echo "missing binary: $bin" >&2; exit 1; }
done

BURN_TOML_BACKUP=$(mktemp)
cp burn.toml "$BURN_TOML_BACKUP"
restore_burn_toml() { [ -f "$BURN_TOML_BACKUP" ] && cp "$BURN_TOML_BACKUP" burn.toml; rm -f "$BURN_TOML_BACKUP"; }
trap restore_burn_toml EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

plain_cfg   () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml; }
unfused_cfg () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion.beam_search]\nmax_explorations = 0\n' > burn.toml; }
adaptive_cfg() { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion]\nplanner = "adaptive"\ntrace = "off"\ncache = "off"\n' > burn.toml; }

echo "crossover — arch=$ARCH  N in {$SHORT, $LONG}  repeats=$REPEATS"
for n in "$SHORT" "$LONG"; do
  for r in $(seq 1 "$REPEATS"); do
    for arm in stock_full stock_none blaze_adaptive; do
      case "$arm" in
        stock_full)     plain_cfg;    line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_TOTAL_STEPS="$n" "$STOCK" 2>/dev/null | grep '^TOTAL') ;;
        stock_none)     unfused_cfg;  line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_TOTAL_STEPS="$n" "$STOCK" 2>/dev/null | grep '^TOTAL') ;;
        blaze_adaptive) adaptive_cfg; line=$(env $SHAPE BLAZE_NETWORK="$ARCH" BLAZE_BRANCH=adaptive BLAZE_STEPS="$n" BLAZE_QUIET=1 "$BLAZE" 2>/dev/null | grep '^TOTAL') ;;
      esac
      echo "n=$n arm=$arm $line" >> "$OUT/raw.txt"
    done
  done
  echo "  N=$n done"
done
plain_cfg

echo
python3 - "$OUT/raw.txt" <<'PY'
import sys, re, statistics as st, collections
pts = collections.defaultdict(dict)
raw = collections.defaultdict(lambda: collections.defaultdict(list))
for line in open(sys.argv[1]):
    m = dict(re.findall(r'(\w+)=([\w.\-]+)', line))
    if 'elapsed_s' not in m: continue
    raw[m['arm']][int(m['n'])].append(float(m['elapsed_s']))

fits = {}
print(f"  {'arm':<16}{'fixed cost':>13}{'per step':>14}   measured points")
print("  " + "-"*74)
for arm, byn in raw.items():
    ns = sorted(byn)
    if len(ns) < 2: continue
    n1, n2 = ns[0], ns[-1]
    t1, t2 = st.median(byn[n1]), st.median(byn[n2])
    per = (t2 - t1) / (n2 - n1)
    fixed = t1 - per * n1
    fits[arm] = (fixed, per)
    pretty = "  ".join(f"N={n}:{st.median(byn[n]):.2f}s" for n in ns)
    print(f"  {arm:<16}{fixed:>10.3f} s{per*1e3:>11.3f} ms   {pretty}")

print()
if 'blaze_adaptive' in fits:
    bf, bp = fits['blaze_adaptive']
    best_stock = min(
        (v for k, v in fits.items() if k.startswith('stock')),
        key=lambda v: v[1], default=None)
    if best_stock:
        sf, sp = best_stock
        gain = sp - bp
        print(f"  Blaze's one-off selection cost:  {bf - sf:+.3f} s")
        print(f"  Per-step advantage:              {gain*1e3:+.4f} ms  ({gain/sp*100:+.2f}%)")
        if gain > 0:
            n_star = (bf - sf) / gain
            print(f"\n  CROSSOVER at N* = {n_star:,.0f} steps")
            print("  Below that, adaptive is behind — it has bought something it has")
            print("  not yet used. Above it, the gap widens without limit.")
            for n in (1_000, 10_000, 100_000):
                saved = gain * n - (bf - sf)
                print(f"    N={n:>7,}  saves {saved:8.1f} s")
        else:
            print("\n  NO CROSSOVER: adaptive's per-step rate is not better than the")
            print("  best stock setting on this workload, so no amount of training")
            print("  repays the selection cost. Report this as-is.")
PY
