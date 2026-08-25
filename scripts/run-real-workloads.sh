#!/usr/bin/env bash
# BRANCH 4 — the fair fight, on a real training run.
#
# Branches 1-3 all measure forward-only graphs on random weights, which is
# roughly a third of a training step and has been carried as a caveat on every
# number this project has produced. This script drives the fourth branch: three
# real models on real datasets, with cross-entropy, Adam and a backward pass,
# under the same three arms.
#
#   cnn on MNIST              full-fusion category
#   mlp @ w1025 on MNIST      no-fusion category (ALIGNMENT, not oddness)
#   attention LM on           intermediate category — the only interior optimum
#     tiny-Shakespeare
#
# and, since 2026-08-25, three more for the no-fusion hunt — all three of the
# above kept Burn's own plan under training, so the owner's contingency rule
# fires and the hunt continues until one-per-class holds IN THE TRAINING REGIME:
#
#   contrastive on MNIST      forward NONE at 1.9x — the one no-fusion
#                             CLASSIFICATION row never trained
#   gemm tower on MNIST       forward UNCLASSIFIABLE; a pure matmul chain gives
#                             the elementwise fusers the least to weld
#   moe on MNIST              forward INTERMEDIATE at -11.35%, the largest
#                             interior margin held — a third witness if it
#                             repeats under training
#
# # The run shape, and why it is not a fixed step count
#
# Blaze's cost is two terms with opposite characters:
#
#     total(N) = fee (paid once) + settled_rate x N (paid forever)
#
# A fixed-N run mixes them into one number whose verdict depends entirely on
# which N was picked. So each run has two spans instead:
#
#   PHASE A   blaze: run until the planner settles AND its equivalence verdict
#             is in, timing the whole span — that IS the fee, not a warm-up to
#             discard. stock: an untimed warm-up until step time stabilises,
#             by the same rule the planner itself uses.
#   PHASE B   the same measurement window for every arm, per-step samples at
#             full resolution so the wobble is replayable rather than averaged.
#
# The forecast is then downstream arithmetic on the traces, not something this
# script computes.
#
# # Alternation, because a laptop is a thermal instrument
#
# Arm order rotates between repeats. Running one arm's three repeats back to
# back would measure the cooling curve and report it as a plan decision — the
# oldest trap in this project.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

WINDOW_SECONDS=60
MODE=smoke
SMOKE_STEPS=30
REPEATS=3

# The workloads, in the order they were built. Ten of them: three founding, three
# for the no-fusion hunt, four for the production round — real architectures with
# real trainer features (dropout, label smoothing, AdamW with weight decay,
# batch normalisation, learning-rate schedules), kept light.
#
# The first three are the founding set, one per forward-only fusion class. The
# last three were added for the no-fusion hunt, after all three of the first set
# kept Burn's own plan under training — each reproduces a graph the bench
# already measured forward-only, AT THE SHAPE it was measured at, because
# comparability with those classifications is the whole reason they exist.
#
# Overridable so a screen can drive one workload without editing this file:
#   ARCHITECTURES="moe" scripts/run-real-workloads.sh --smoke
ARCHITECTURES="${ARCHITECTURES:-cnn mlp attention contrastive gemm moe gpt_mini resnet_mini lstm_char autoencoder}"

usage () {
  cat <<'USAGE'
usage: scripts/run-real-workloads.sh [--fetch-only] [--smoke] [--full]
                                     [--window-seconds N] [--smoke-steps N]

  --fetch-only      download and verify the datasets, then stop
  --smoke           build both arms and run every configuration briefly
                    (the default): one run per architecture per arm
  --full            the full protocol: every architecture x 3 arms x 3 repeats,
                    arm order alternated between repeats
  ARCHITECTURES=    environment override for the workload list. Defaults to all
                    six, so --smoke is 18 configurations and --full is 54 runs;
                    scope it to screen one graph, e.g. ARCHITECTURES="moe"
  --window-seconds  length of the measurement window in --full mode (default 60)
  --smoke-steps     steps per smoke configuration (default 30)
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --fetch-only)     MODE=fetch ;;
    --smoke)          MODE=smoke ;;
    --full)           MODE=full ;;
    --window-seconds) WINDOW_SECONDS="$2"; shift ;;
    --smoke-steps)    SMOKE_STEPS="$2"; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)                echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
  shift
done

STOCK=crates/blaze-baseline/target/release/blaze-baseline
BLAZE=target/release/blaze-bench

# ---------------------------------------------------------------- burn.toml
#
# burn.toml is the experiment's independent variable and it is a tracked file.
# Every arm rewrites it, so it is snapshotted before anything runs and restored
# byte-for-byte afterwards — VERIFIED, not assumed. A script that left a
# modified burn.toml behind would silently change the configuration of the next
# person's run, and Burn's config is a process-global singleton that is read
# once at startup, so nothing would report it.
BURN_TOML_BACKUP="$(mktemp -t blaze-burn-toml)"
cp burn.toml "$BURN_TOML_BACKUP"

restore_burn_toml () {
  cp "$BURN_TOML_BACKUP" burn.toml
  if ! cmp -s "$BURN_TOML_BACKUP" burn.toml; then
    echo "FATAL: burn.toml could not be restored — compare against $BURN_TOML_BACKUP" >&2
    exit 1
  fi
  rm -f "$BURN_TOML_BACKUP"
}
trap restore_burn_toml EXIT INT TERM

plain_cfg   () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n' > burn.toml; }
unfused_cfg () { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion.beam_search]\nmax_explorations = 0\n' > burn.toml; }
adaptive_cfg() { printf '[fusion.logger]\nstdout = false\nlevel = "disabled"\n\n[fusion]\nplanner = "adaptive"\n' > burn.toml; }

# ----------------------------------------------------------------- datasets
#
# The BUILD never needs the network; only this step does.
#
# MNIST goes into Burn's own cache rather than into data/, because Burn's
# MnistDataset reads from there and short-circuits on file existence. Two
# properties of that loader make seeding it here the right move rather than a
# convenience: it PANICS instead of erroring when the cache is cold and
# unreachable, and it has NO CHECKSUM, so an interrupted download leaves a
# truncated file that passes its existence gate forever and panics inside the
# header read on every later run. The size check below is the guard the loader
# does not have.
MNIST_URL=https://storage.googleapis.com/cvdf-datasets/mnist
MNIST_CACHE="$HOME/Library/Caches/burn-dataset/mnist"
SHAKESPEARE_URL=https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

fetch_mnist_file () {
  local split="$1" name="$2" expected="$3"
  local dir="$MNIST_CACHE/$split"
  local target="$dir/$name"
  mkdir -p "$dir"

  if [ -f "$target" ]; then
    local size
    size=$(wc -c < "$target" | tr -d ' ')
    if [ "$size" = "$expected" ]; then
      echo "  ok       $split/$name ($size bytes)"
      return 0
    fi
    echo "  TRUNCATED $split/$name — $size bytes, expected $expected. Removing."
    rm -f "$target"
  fi

  echo "  fetching $split/$name"
  # Into a temporary file, then moved into place. A partial download that
  # landed at the real path would be indistinguishable from a good one to the
  # existence gate that reads it next.
  local tmp="$target.partial"
  if ! curl -fsSL "$MNIST_URL/$name.gz" -o "$tmp.gz"; then
    echo "  FAILED to download $name" >&2
    rm -f "$tmp.gz"
    return 1
  fi
  gunzip -c "$tmp.gz" > "$tmp" && rm -f "$tmp.gz"
  local size
  size=$(wc -c < "$tmp" | tr -d ' ')
  if [ "$size" != "$expected" ]; then
    echo "  FAILED $name decompressed to $size bytes, expected $expected" >&2
    rm -f "$tmp"
    return 1
  fi
  mv "$tmp" "$target"
  echo "  ok       $split/$name ($size bytes)"
}

fetch_datasets () {
  echo "datasets"
  fetch_mnist_file train train-images-idx3-ubyte 47040016 || exit 1
  fetch_mnist_file train train-labels-idx1-ubyte    60008 || exit 1
  fetch_mnist_file test  t10k-images-idx3-ubyte   7840016 || exit 1
  fetch_mnist_file test  t10k-labels-idx1-ubyte     10008 || exit 1

  mkdir -p data
  if [ -s data/tinyshakespeare.txt ]; then
    echo "  ok       data/tinyshakespeare.txt ($(wc -c < data/tinyshakespeare.txt | tr -d ' ') bytes)"
  else
    echo "  fetching data/tinyshakespeare.txt"
    if ! curl -fsSL "$SHAKESPEARE_URL" -o data/tinyshakespeare.txt.partial; then
      echo "  FAILED to download tiny-Shakespeare" >&2
      exit 1
    fi
    mv data/tinyshakespeare.txt.partial data/tinyshakespeare.txt
    echo "  ok       data/tinyshakespeare.txt ($(wc -c < data/tinyshakespeare.txt | tr -d ' ') bytes)"
  fi
  echo
}

build_arms () {
  echo "building both arms"
  cargo build -p blaze-bench --release 2>&1 | grep -E '^error' && exit 1
  cargo build --release --manifest-path crates/blaze-baseline/Cargo.toml 2>&1 | grep -E '^error' && exit 1
  for bin in "$STOCK" "$BLAZE"; do
    [ -x "$bin" ] || { echo "missing binary: $bin" >&2; exit 1; }
  done
  echo "  ok"
  echo
}

# Run one configuration. $1 arm, $2 architecture, $3 repeat, $4.. extra flags.
run_one () {
  local arm="$1" arch="$2" repeat="$3"; shift 3
  local trace="$OUT/${arch}-${arm}-r${repeat}.jsonl"
  local bin cfg
  case "$arm" in
    stock_full)     bin="$STOCK"; plain_cfg ;;
    stock_none)     bin="$STOCK"; unfused_cfg ;;
    blaze_adaptive) bin="$BLAZE"; adaptive_cfg ;;
    *) echo "unknown arm $arm" >&2; return 1 ;;
  esac
  printf '  %-16s %-10s r%s ' "$arm" "$arch" "$repeat"
  local line
  line=$("$bin" --train "$arch" --arm "$arm" --repeat "$repeat" --trace "$trace" "$@" \
          2>>"$OUT/stderr.log" | grep '^TRAIN')
  if [ -z "$line" ]; then
    echo "FAILED (see $OUT/stderr.log)"
    echo "scenario=$arch arm=$arm repeat=$repeat status=failed" >> "$OUT/raw.txt"
    return 1
  fi
  echo "$line" | sed 's/^TRAIN //'
  echo "$line" >> "$OUT/raw.txt"
}

fetch_datasets
[ "$MODE" = fetch ] && exit 0

build_arms

STAMP=$(date +%Y-%m-%d)
if [ "$MODE" = smoke ]; then
  OUT=/private/tmp/claude-501/-Users-atacanercetinkaya-Code-Blaze/6d683321-e5e2-4a1a-a197-761f6cbcc1a9/scratchpad/real-workloads-smoke
else
  OUT="results/real-workloads-$STAMP"
fi
mkdir -p "$OUT"; : > "$OUT/raw.txt"; : > "$OUT/stderr.log"

if [ "$MODE" = smoke ]; then
  echo "SMOKE — $ARCHITECTURES x 3 arms, $SMOKE_STEPS steps each"
  echo "  These per-step figures are INDICATIVE ONLY. The first several steps of"
  echo "  any run pay kernel compilation and autotune, no arm is warmed, and no"
  echo "  arm has settled. They exist to size the real runs, not to be quoted."
  echo
  failures=0
  total=0
  for arch in $ARCHITECTURES; do
    for arm in stock_full stock_none blaze_adaptive; do
      total=$((total+1))
      run_one "$arm" "$arch" 1 --smoke --steps "$SMOKE_STEPS" || failures=$((failures+1))
    done
  done
  echo
  if [ "$failures" -gt 0 ]; then
    echo "  $failures of $total configurations FAILED"
    exit 1
  fi
  echo "  $total of $total configurations completed"

  # THE DRIFT CHECK, as an executable check rather than a human reading traces.
  #
  # The two binaries are compiled against different Burn checkouts and share
  # their training code only BY SOURCE, so nothing at compile time can catch
  # them drifting apart. The signal that they have is that the same fusion plan
  # stops producing the same numbers — and until now that comparison was made by
  # eye, which let a commit claim "the drift detector says both binaries run one
  # program" while no detector existed.
  #
  # `stock_full` and `blaze_adaptive` run the SAME plan on DIFFERENT binaries,
  # so they must agree exactly; any difference is drift. `stock_none` runs a
  # different plan deliberately, so it may differ at f32 accumulation-order
  # magnitude — measured at 2.4e-7 on the transformer and 6.4e-5 on the residual
  # net, where batch norm's sum-of-squares variance and its running statistics
  # amplify an epsilon across steps. The tolerance sits well above that and well
  # below anything a real divergence would produce.
  echo
  python3 "$(dirname "${BASH_SOURCE[0]}")/check_cross_arm_agreement.py" "$OUT" $ARCHITECTURES
  drift=$?
  echo
  echo "  traces in $OUT"
  exit $drift
fi

set -- $ARCHITECTURES
echo "FULL PROTOCOL — $# architectures x 3 arms x $REPEATS repeats, ${WINDOW_SECONDS}s window"
echo "  arm order alternates between repeats; never one arm's repeats back to back"
echo
for arch in $ARCHITECTURES; do
  echo "--- $arch ---"
  for repeat in $(seq 1 "$REPEATS"); do
    # Rotate the order. Odd repeats run full/none/blaze, even repeats reverse
    # it, so no arm systematically occupies the coolest or hottest slot.
    if [ $((repeat % 2)) -eq 1 ]; then
      order="stock_full stock_none blaze_adaptive"
    else
      order="blaze_adaptive stock_none stock_full"
    fi
    for arm in $order; do
      run_one "$arm" "$arch" "$repeat" --window-seconds "$WINDOW_SECONDS"
    done
  done
done

echo
echo "  traces in $OUT"
python3 - "$OUT/raw.txt" <<'PY'
import sys, re, statistics as st, collections
data = collections.defaultdict(lambda: collections.defaultdict(list))
fees = collections.defaultdict(lambda: collections.defaultdict(list))
order = []
for line in open(sys.argv[1]):
    m = dict(re.findall(r'(\w+)=([\w.\-]+)', line))
    if 'median_ms' not in m:
        continue
    if m['arch'] not in order:
        order.append(m['arch'])
    data[m['arch']][m['arm']].append(float(m['median_ms']))
    fees[m['arch']][m['arm']].append(float(m['fee_s']))

print()
print(f"  {'arch':<11}{'arm':<17}{'settled ms/step':>17}{'fee s':>10}   repeats")
print("  " + "-" * 62)
for arch in order:
    for arm in ('stock_full', 'stock_none', 'blaze_adaptive'):
        if arm not in data[arch]:
            continue
        rates = data[arch][arm]
        print(f"  {arch:<11}{arm:<17}{st.median(rates):>17.4f}"
              f"{st.median(fees[arch][arm]):>10.3f}   {len(rates)}")
    print()
print("  total(N) = fee + settled_rate x N. The crossover against each stock arm")
print("  is downstream arithmetic on these two columns; the per-step samples in")
print("  the traces carry the uncertainty envelope.")
PY
