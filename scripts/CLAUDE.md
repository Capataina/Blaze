# `scripts/` — the measurement protocol's outer loop

Nine bash scripts, in four jobs. One **reconstructs** the two Burn checkouts every measurement depends on. Four are **comparison drivers** that run arms against each other and print a verdict table — branches 1, 2 and 4, plus the crossover fit, which carries no branch number of its own. Two are **axis sweeps**, over the per-kernel operation cap and over batch size. Two are **screens** that run before anyone spends GPU time on a candidate at all.

```
reconstruct   setup-burn.sh
compare       compare-patch-overhead.sh          branch 1
              compare-adaptive-against-stock.sh  branch 2
              run-real-workloads.sh              branch 4 — real training, f42a38f
              measure-crossover.sh               no branch number
sweep         sweep-ops-per-kernel.sh            the second fusion axis
              sweep-batch-size.sh                the third — shape, not plan
screen        screen-cut-count.sh                untimed; how many cuts even exist
              measure-fusion-worth.sh            is fusion worth anything here at all
```

**There is no branch 3 in this folder.** Only branches 1, 2 and 4 label themselves, and `run-real-workloads.sh` refers to "branches 1–3" in its header to mean the forward-only era collectively. Do not retro-fit the number onto `measure-crossover.sh`.

**These scripts are where the protocol is enforced, not the Rust.** Interleaving, alternation, repeat structure, which configuration each arm gets, and the arithmetic that turns raw samples into a verdict all live here. `blaze-bench` and `blaze-baseline` each time *one* thing under *one* configuration; deciding what to compare against what, in what order, is this folder's job.

---

## Why the loop is in shell and not in the binary

Two constraints force process boundaries, and they are different constraints. Conflating them is the mistake this section exists to stop.

```
                          can it change inside one process?
─────────────────────────────────────────────────────────────────────────
which PLAN runs           YES, since d606c7d — a plan generation counter
(a partition of one         in patches/burn.patch invalidates Burn's cached
graph)                      exploration, so the next step re-explores.
                            This is what makes the adaptive runtime path
                            possible at all

which ARM runs            NO — stock and Blaze are two separate binaries
(stock Burn vs              by lockfile construction: two `burn` packages at
patched Burn)               the same version and different paths cannot share
                            one lockfile. See crates/CLAUDE.md

which CONFIG applies      NO — Burn's config is a process-global singleton and
(burn.toml)                 `set` panics on a second call. burn.toml is read
                            once, at startup
```

So d606c7d **moved the constraint down a layer; it did not remove it.** In-process switching unblocked candidate measurement on live training steps inside the adaptive planner. It did nothing for arm-versus-arm or config-versus-config comparison, which is exactly what the comparison drivers do. A stranger who reads only "in-process switching works now" and deletes these scripts has deleted the comparison.

The consequence is that every arm change costs a process launch, and interleaving to defeat thermal drift therefore has to happen in a shell loop. That is the whole reason this folder exists.

---

## The map

```
scripts/
├─ setup-burn.sh                     Reconstructs BOTH vendored Burn checkouts from
│                                    scratch: pristine burn-stock at the pinned SHA,
│                                    plus burn-blaze cloned locally from it with
│                                    patches/burn.patch applied. Refuses to run if
│                                    patches/burn.patch is missing, and refuses to
│                                    continue if burn-stock is dirty. Idempotent —
│                                    leaves an existing checkout alone. Writes only
│                                    into vendor/. Run this first, always
├─ compare-patch-overhead.sh         BRANCH 1 — is the patch free when idle? Stock
│                                    binary against Blaze binary with the SAME plan
│                                    forced in both and the planner OFF, so anything
│                                    that differs is pure patch cost. Alternates which
│                                    build runs first each round. Prints per-plan
│                                    overhead against a p5–p95 band and grades itself
│                                    (<0.5% free · <2% deduct it from every claim ·
│                                    otherwise the baseline arm is not Burn)
├─ compare-adaptive-against-stock.sh BRANCH 2 — the fair fight, and the product claim.
│                                    Blaze on `planner = "adaptive"` against stock Burn
│                                    set to what a user can actually pick (full fusion
│                                    or none), total wall-clock for the same step count,
│                                    Blaze charged its full selection fee and neither
│                                    arm given a warm-up. Four scenarios; reports both
│                                    `vs best` (stock handed a free correct guess) and
│                                    `vs A/B` (stock pays to find out). Carries a 2.5x
│                                    implausibility guard — see the traps
├─ run-real-workloads.sh             BRANCH 4 — branch 2's fair fight, on a REAL
│                                    TRAINING RUN: cross-entropy, Adam and a backward
│                                    pass, against the forward-only caveat every number
│                                    in this project carries. Landed in `f42a38f`.
│                                    Three architectures paired to the
│                                    classification table's three categories — cnn on
│                                    MNIST (full fusion), mlp@1025 on MNIST (no fusion),
│                                    attention LM on tiny-Shakespeare (intermediate) —
│                                    against the same three arms, driving the two
│                                    binaries' `--train` mode. Owns its own dataset
│                                    fetch. Settle-then-window rather than fixed-N, and
│                                    it snapshots burn.toml rather than merely rewriting
│                                    it at the end. Alone in this folder it is
│                                    FLAG-driven, not env-driven
├─ measure-crossover.sh              Where does adaptive overtake stock? Runs each arm
│                                    at TWO training lengths and fits
│                                    total(N) = fixed + per_step*N, which separates the
│                                    one-off selection cost from the recurring saving,
│                                    then solves N* = fixed / advantage and projects
│                                    savings at 1k/10k/100k steps. Answers the question
│                                    a single short run gets wrong by construction
├─ sweep-ops-per-kernel.sh           THE SECOND AXIS (`7976cdd`) — sweeps
│                                    BLAZE_MAX_OPS_PER_KERNEL, the per-kernel operation
│                                    cap. The merge veto cannot subdivide a block, so on
│                                    graphs where Burn discovers no merge boundaries this
│                                    is the only axis with anything in it. The cap is
│                                    read once per process, so one process per cap is
│                                    forced and alternation is mandatory. Reports a cap
│                                    that did not change the discovered structure as
│                                    INERT and refuses to let its timings mean anything
├─ sweep-batch-size.sh               THE THIRD AXIS (`d728d8d`) — holds the plan space
│                                    and varies the SHAPE, asking whether the fuse-or-not
│                                    verdict itself flips as tensors grow. Motivated by
│                                    Korch (ASPLOS '24, arXiv:2406.09465 §6.4), where
│                                    full fusion is efficient at batch 1 and suboptimal
│                                    at batch 16 because codegen quality collapses as
│                                    kernel complexity grows — a property of the COMPILER
│                                    rather than the graph, which no other workload here
│                                    touches. A LOOP OVER measure-fusion-worth.sh, never
│                                    a reimplementation of it: one owner for the protocol
├─ measure-fusion-worth.sh           THE CHEAP SCREEN (`89fab82`) — what is fusion worth
│                                    on this shape, before anyone hunts a plan on it? Two
│                                    forced plans alternated, one binary, no enumeration
│                                    and no selection. Encodes the rule the first
│                                    five-operation MLP taught: if fused-versus-unfused
│                                    sits inside the noise band, no chooser can recover
│                                    anything there and the search is wasted GPU time
└─ screen-cut-count.sh               THE CHEAPEST SCREEN (`215bbd9`) — how many merge
                                     boundaries does this graph even have? UNTIMED, and
                                     that is the point: it runs BLAZE_BRANCH=smoke with
                                     the merge logger on and reads accepted merges off
                                     stderr, so it can run on a busy machine without
                                     corrupting anyone's numbers, and its wall-clock must
                                     never be quoted. Exists because three architectures
                                     were filed as full fusion off a merge-axis search
                                     with nowhere to go — under two cut points the axis
                                     cannot hold an interior optimum at all, and the
                                     candidate goes to sweep-ops-per-kernel.sh before
                                     anyone calls it closed. Carries `--calibrate`, which
                                     checks it against three known graphs and tells you
                                     not to trust it if they disagree

the two python tools, which measure nothing and are not part of any branch
├─ rebuild-results-rollup.py         THE ROLLUP GENERATOR (`996b422`, 2026-08-25) —
│                                    scans every trace under `results/` and emits one
│                                    row per trace summary into results/all-runs-rollup
│                                    .csv. NO AGGREGATION of any kind, path-sorted,
│                                    idempotent, so re-running it after a measurement
│                                    block is the sanctioned way to extend the rollup
│                                    and a hand-edit is not. It exists because the
│                                    rollup was the one committed artefact with no
│                                    reproducible builder, which is the condition that
│                                    let a silent outlier exclusion survive in
│                                    results/takeover-claims.md until `60499b2` caught
│                                    it. Verified against the hand-built file before
│                                    replacing it: 55 pure additions, zero changed
│                                    rows, zero dropped, so the committed history's
│                                    numbers are untouched
└─ check_cross_arm_agreement.py      THE DRIFT CHECK — do the two BINARIES still compute
                                     the same numbers? `blaze-bench` and `blaze-baseline`
                                     compile against different Burn checkouts and share
                                     their training code only BY SOURCE via `#[path]`
                                     includes, so nothing at compile time can catch them
                                     drifting apart — and a drift does not present as an
                                     error, it presents as a FUSION RESULT. The signal is
                                     that the same fusion plan stops producing the same
                                     loss, so the two comparisons are read differently:
                                     stock_full vs blaze_adaptive is the SAME plan on
                                     DIFFERENT binaries and must agree EXACTLY, which is
                                     the whole check; stock_none vs stock_full is a
                                     DIFFERENT plan deliberately and may differ at f32
                                     accumulation-order magnitude and no further.
                                     Measured 2026-08-25: 2.4e-7 on the transformer,
                                     6.4e-5 on the residual net — the larger because
                                     batch norm's variance is a sum of squares, the most
                                     order-sensitive reduction in the tree, and its
                                     running statistics carry each step's difference
                                     forward through nine layers, amplifying rather than
                                     damping. Takes a trace dir and one or more archs;
                                     exits non-zero if any fails
```

Every script `cd`s to the repository root before doing anything, so all are safe to invoke by any path.

---

## Operating manual

### Only one script builds anything, and it is the newest

Stated plainly because it is the first thing that bites: **with one exception, no script in this folder compiles a binary.** The drivers assert the two binaries exist (`compare-patch-overhead.sh:31-33`, `compare-adaptive-against-stock.sh:42-44`) and exit rather than build them.

**The exception is `run-real-workloads.sh`**, whose `build_arms` compiles both arms itself before any run, then applies the same `[ -x ]` assertion to what came out. It is the only script here you can invoke from a fresh checkout without building first — and the reason it can be is that it also owns its dataset fetch, so a reader who has just cloned the repository has exactly one command to type. Do not generalise the convenience: the other eight still assume built binaries.

The full sequence from a fresh clone:

```bash
./scripts/setup-burn.sh                 # both vendored checkouts, from the tracked patch

cargo build --release                   # → target/release/blaze-bench
                                        #   the workspace; resolves burn from vendor/burn-blaze

cargo build --release \
  --manifest-path crates/blaze-baseline/Cargo.toml
                                        # → crates/blaze-baseline/target/release/blaze-baseline
```

**The second `cargo build` is not optional and is not implied by the first.** `blaze-baseline` is `exclude`d from the workspace in the root `Cargo.toml`, because it resolves `burn` from `vendor/burn-stock` while every other member resolves it from `vendor/burn-blaze`, and Cargo cannot write two packages of the same name and version at different paths into one lockfile. It therefore carries its own `Cargo.lock` and its own `target/`, and `cargo build --release` at the root builds *nothing* for it. `crates/CLAUDE.md` owns the full reasoning.

### The datasets, and why the build never needs the network

`run-real-workloads.sh` is the only script here that touches the network, and it does so in one step that can be run alone with `--fetch-only`. Two destinations, for two different reasons:

```
MNIST              ~/Library/Caches/burn-dataset/mnist/{train,test}/
                   OUT OF THE REPOSITORY ENTIRELY. Burn's MnistDataset reads
                   from there and short-circuits on file existence, so seeding
                   that cache directly is what makes the loader find the data.
                   Four DECOMPRESSED IDX files, from the CVDF mirror

tiny-Shakespeare   data/tinyshakespeare.txt — 1,115,394 bytes, karpathy's
                   char-rnn copy. data/ is gitignored
```

**The mirror is `storage.googleapis.com/cvdf-datasets/mnist`, not `yann.lecun.com`.** The original host now refuses these requests; the CVDF mirror was verified HTTP 200 on 2026-08-24. A future failure here is far more likely to be the URL than the script.

**The size check is a guard the loader does not have, and this is the part worth keeping.** `MnistDataset` panics rather than erroring on a cold unreachable cache, and its cache gate is **existence-only with no checksum**. So an interrupted download leaves a truncated file that passes that gate forever and panics inside the header read on every later run — a permanent failure with no diagnostic pointing at its cause. The script therefore checks exact byte counts, downloads to a `.partial` path and only moves the file into place once the size matches, and deletes anything that fails:

```
train/train-images-idx3-ubyte   47,040,016
train/train-labels-idx1-ubyte        60,008
test/t10k-images-idx3-ubyte      7,840,016
test/t10k-labels-idx1-ubyte          10,008
```

### Running the drivers

```bash
./scripts/setup-burn.sh                                   # takes no options

ROUNDS=10 ARCH=attention ./scripts/compare-patch-overhead.sh

STEPS=1200 REPEATS=2 ./scripts/compare-adaptive-against-stock.sh

SHORT=100 LONG=600 REPEATS=3 ARCH=attention ./scripts/measure-crossover.sh

ARCH=se CAPS="0 2 4 8 16" ROUNDS=3 ./scripts/sweep-ops-per-kernel.sh

ARCH=mlp BATCHES="256 512 1024 2048" ./scripts/sweep-batch-size.sh

ROUNDS=12 ARCH=attention SHAPE="BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=257 BLAZE_DEPTH=4" \
  ./scripts/measure-fusion-worth.sh

./scripts/screen-cut-count.sh --calibrate                 # before trusting it
ARCHES="qk moe contrastive" ./scripts/screen-cut-count.sh
```

Every value above is that script's own default except `STEPS`/`REPEATS` on branch 2 — see the traps. `measure-crossover.sh` additionally takes `SHAPE`, defaulting to the attention shape.

**`run-real-workloads.sh` is the odd one out: it takes flags, not environment variables.** Nothing else here does, so the habit built on the other eight will silently do nothing to it.

```bash
./scripts/run-real-workloads.sh --fetch-only              # datasets only, then stop
./scripts/run-real-workloads.sh                           # --smoke is the DEFAULT:
                                                          # 9 configurations, 30 steps
./scripts/run-real-workloads.sh --smoke --smoke-steps 50
./scripts/run-real-workloads.sh --full --window-seconds 60
```

`--full` is the 27-run protocol: 3 architectures × 3 arms × 3 repeats. **`REPEATS=3` is a plain assignment rather than `${REPEATS:-3}`**, so unlike every sibling script it cannot be overridden from the environment and there is no flag for it; changing the repeat count means editing the file.

### The run shape: settle-then-window, not fixed N

The reason is the same two-term structure the crossover script exists to separate, and it is worth restating because a reader who reaches for a fixed step count will get a verdict that depends entirely on which count they picked:

```
total(N) = fee (paid once) + settled_rate x N (paid forever)
```

Those two terms want measuring under *different* conditions, so each run has two spans:

```
PHASE A   blaze  run until the planner settles AND its equivalence verdict is
                 in, TIMED IN FULL — that span IS the fee, not a warm-up to
                 discard
          stock  an untimed warm-up ending on step-time stability, by the same
                 rule blaze-burn's planner uses to leave its own warming state.
                 Deliberately the same rule, so the two arms' phase A spans are
                 the same KIND of span rather than two different ideas wearing
                 one name

PHASE B   all    the same measurement window, per-step samples at FULL
                 resolution in the trace, so the wobble is replayable rather
                 than averaged away
```

**The forecast is downstream arithmetic on the traces; the script does not compute it.** It prints settled rate and fee per arm and stops there.

Arm order **alternates between repeats** — odd repeats run full/none/blaze, even repeats reverse it. Running one arm's three repeats back to back would measure the cooling curve and report it as a plan decision, which is the oldest trap in this project.

### What the scripts write, and where

| Script | Writes |
|---|---|
| `setup-burn.sh` | `vendor/burn-stock/`, `vendor/burn-blaze/` — nothing else |
| every script except `setup-burn.sh` | `burn.toml` at the repository root, rewritten before **every** run |
| `compare-patch-overhead.sh` | `$OUT/raw.txt` under a `branch1` scratch directory |
| `compare-adaptive-against-stock.sh` | `$OUT/raw.txt` under a `branch2` scratch directory |
| `measure-crossover.sh` | `$OUT/raw.txt` under a `crossover` scratch directory |
| `sweep-ops-per-kernel.sh` | `$OUT` under an `opsaxis` scratch directory |
| `measure-fusion-worth.sh` | `$OUT`, defaulting to `/tmp/blaze-fusion-worth-$$.txt` |
| `sweep-batch-size.sh` | nothing of its own — it is a loop over the screen above |
| `screen-cut-count.sh` | nothing but `burn.toml`; its output is the terminal |
| `run-real-workloads.sh` — smoke | one JSON Lines trace per run, plus `raw.txt` and `stderr.log`, into a session scratchpad |
| `run-real-workloads.sh` — `--full` | the same three, into **`results/real-workloads-<date>/`** — durable, in the repository |
| `run-real-workloads.sh` — fetch | `~/Library/Caches/burn-dataset/mnist/` and `data/tinyshakespeare.txt` |

Two things in that table are new in kind rather than in degree.

**`run-real-workloads.sh --full` writes durable output**, where every earlier driver wrote only to scratch. Its per-step JSON Lines traces are the replayable input the downstream crossover arithmetic runs on, so they are an artefact rather than a by-product. Everything else here still produces **ephemeral** samples — inputs to the inline Python block that prints a table, not an archive.

**It also writes outside the repository**, into Burn's own dataset cache under `~/Library/Caches`. That is the only out-of-tree write any script here performs, and it is why the destination is stated rather than left to be discovered.

Durable *verdicts* still live in the root `CLAUDE.md` decision record, which is canonical for every result this project reports.

### The three `burn.toml` shapes the drivers write

Each driver defines these as shell functions and calls one before each launch. This file *is* the experiment's independent variable.

```
plain_cfg      logger off                              → Burn's own pick: fuse maximally
unfused_cfg    logger off + [fusion.beam_search]        → fuse nothing
                              max_explorations = 0
adaptive_cfg   logger off + [fusion] planner="adaptive" → Blaze selects at runtime
```

The logger is disabled in all three deliberately: turning Burn's fusion logger on to stdout lands its writes inside the timed region and moved a measured median by ~40% in an earlier session. Plan readback and timing are separate runs, permanently.

### The environment the scripts set

Two families, and the drivers touch only the first.

**Read by the binaries** — `blaze-bench` and `blaze-baseline` parse these:

| Variable | What it moves |
|---|---|
| `BLAZE_NETWORK` | which architecture: `attention` · `mlp` · `chain` · `cnn` |
| `BLAZE_BATCH` `BLAZE_WIDTH` `BLAZE_DEPTH` `BLAZE_SEQ` `BLAZE_CHANNELS` `BLAZE_EXPANSION` | workload shape |
| `BLAZE_BRANCH` | which mode `blaze-bench` runs: `selection` · `single` · `forced` · `adaptive` |
| `BLAZE_PLAN` | with `BLAZE_BRANCH=forced`, which fixed plan (`full` / `none`) |
| `BLAZE_STEPS` | step count for `blaze-bench`'s adaptive branch |
| `BLAZE_TOTAL_STEPS` | step count for `blaze-baseline` — **the same quantity under a different name**, because the two binaries share no constants |
| `BLAZE_QUIET` | suppresses the terminal presentation so `grep '^RESULT'` / `grep '^TOTAL'` can parse the output |

`blaze-bench` also reads a budget family (`BLAZE_WARMUP_MS`, `BLAZE_MEASURE_MS`, `BLAZE_MIN_WARMUP`, `BLAZE_MIN_SAMPLES`, `BLAZE_MAX_SAMPLES`, `BLAZE_ROUNDS`, `BLAZE_SAMPLES`, `BLAZE_WARMUP`, `BLAZE_RTOL`). No script here sets any of them; the defaults are derived from a pilot run rather than chosen.

`blaze-bench`'s `--train` mode additionally reads `BLAZE_TRAIN_MAX_FEE_STEPS` and `BLAZE_TRAIN_MAX_FEE_SECONDS` (added `45c2cdd`, 2026-08-25), which override Phase A's give-up caps — 4,000 steps or 240 seconds by default, whichever fires first — per run. **`run-real-workloads.sh` sets neither**, which is worth stating explicitly because it is the one script here that drives `--train` at all: it always runs against the compiled defaults, and reaching the round-3/round-4 caps recorded in `cc5d22f` (raised to let attention@257's larger plan space settle) meant setting the variable by hand rather than through this folder's driver. A future driver that wants to raise the cap sets the variable itself; nothing here does it today. `crates/blaze-bench/src/training/CLAUDE.md` owns the full mechanism and the `fee_is_lower_bound` flag that marks a run which hit the cap before settling.

**Read by the Burn-side patch** — `BLAZE_VETO_MASK`, `BLAZE_VETO_BOUNDARIES`, `BLAZE_VETO_STRIDE`, `BLAZE_VETO_PHASE`, `BLAZE_MERGE`, `BLAZE_LOG_MERGES`, `BLAZE_MAX_OPS_PER_KERNEL`. These are the manual plan controls the v1 hand-measurement era used directly. **Two scripts now set one each**, and no script sets any of the rest: `sweep-ops-per-kernel.sh` drives `BLAZE_MAX_OPS_PER_KERNEL`, which is its entire purpose, and `screen-cut-count.sh` turns on `BLAZE_LOG_MERGES` to read accepted merges off stderr.

**`run-real-workloads.sh` sets no `BLAZE_*` variable at all.** It selects its workload with `--train <arch>` and its arm with `--arm`, which is the same flags-not-environment split noted above and the reason a reader cannot carry the other scripts' habits across to it.

---

## Current state — 2026-08-24

**All nine scripts are current, committed, and matching `HEAD`.** `run-real-workloads.sh` was the last to land, in `f42a38f`, alongside the `--train` mode it drives.

```
setup-burn.sh                     ██████████  current — the reproducibility definition of done
compare-patch-overhead.sh         ██████████  current — the standing control under everything
compare-adaptive-against-stock.sh ██████████  current, but its STEPS default is stale
measure-crossover.sh              ██████████  current
sweep-ops-per-kernel.sh           ██████████  current — the second axis
sweep-batch-size.sh               ██████████  current — the third; its hypothesis is untested
measure-fusion-worth.sh           ██████████  current — the cheap screen
screen-cut-count.sh               ██████████  current — calibrated against three known graphs
run-real-workloads.sh             ████████░░  current. Smoked 9/9; single longer runs in
                                              f42a38f already returned a finding; the
                                              FULL protocol has never been run
```

**An earlier version of this section claimed four scripts and a clean working tree. Both were false** — three scripts had landed since it was written (`89fab82`, `d728d8d`, `215bbd9`) and a fourth, `sweep-ops-per-kernel.sh` from `7976cdd`, was named in the opening prose but never entered the map. The map is this folder's fastest-rotting claim; check `ls scripts/` against it before trusting it.

### Branch 4, as measured on 2026-08-24

Apple M5, burn `0.22.0-pre.2` @ `2c06be35`. **Smoke only.**

```
smoke      9 of 9 configurations completed, 30 steps each, ~51 s wall clock total
```

Its per-step figures are **indicative only, and the script says so itself before printing them** — the first several steps of any run pay kernel compilation and autotune, no arm is warmed and no arm has settled. They exist to size the real runs, and nothing else.

The sizing below is **not** from the smoke, and the arithmetic is the proof: a 67-second selection fee cannot occur inside a nine-configuration run that finished in 51 seconds. It comes from the single longer runs recorded in `f42a38f`, which are what actually let the planner settle. For a 60-second window:

```
                settled steps in 60 s      blaze-arm fee
cnn                         ~4,770                 3.9 s
attention                   ~1,850                  67 s
mlp                           ~555                  77 s
```

No single run exceeds about 2.5 minutes; the whole 27 is roughly 35–40 minutes.

**Branch 4 has already returned a finding, from single longer runs rather than from the smoke.** The distinction matters: the planner settles at steps 547, 997 and up to 708 on these workloads, so no 30-step run reaches a verdict at all. In those longer runs `f42a38f` reports that the planner **kept Burn's own plan on all three architectures** under a backward pass, where forward-only the MLP wins by 19% and attention by 4.22%. So a forward-only verdict does not transfer to a training step **even in its sign** — the caveat this folder has carried was understated in kind, not merely in magnitude. **The smoke carried its own finding**, and this one genuinely is the smoke's, because a boundary count is read off discovery rather than off a verdict: the project's oldest inferred claim is now measured — the backward pass does emit into the fusion stream and offers merge boundaries, the CNN going from zero to sixteen. The root ledger owns that row and cites `--smoke` as its source.

**Those numbers belong to `f42a38f` and the crates' memory, not here.** This folder owns the protocol; the verdicts are recorded where the ledger is.

> **SUPERSEDED 2026-08-25.** The blockquote below is preserved as the state on 2026-08-24, the day this section is dated; it was true then and is stale now. The full 27-run protocol, its three repeats included, ran the following night (`12311d9`) and is recorded in *Gaps and planned work* below. The open question the blockquote names — dilution versus a winning combination versus genuine absent headroom — was substantially answered by rounds 3 and 4 (`cc5d22f`): raising the fee cap let the planner find intermediate partitions on both remaining candidates, which points at "discovery needed longer" rather than "headroom is gone".
>
> **THE FULL PROTOCOL HAS NOT BEEN RUN [as of 2026-08-24].** Everything above is one run per configuration — the smoke at 30 steps, plus the single longer runs that reach a verdict. There are no repeats, and `f42a38f` names the reason they are needed: the CNN's fee spanned 3.9 to 10.6 s across two runs of one configuration, because greedy rounds are seeded by whichever single cut wins, and where several are worth nothing the round order is decided by noise. Whether the planner's unanimous "kept the framework's plan" is dilution, a winning combination greedy rounds cannot see, or a genuine absence of headroom on a full training step is **open** — and it is exactly the question three repeats at a real window exist to attack.

The one thing that has moved out from under a script is a **default, not a script**. `compare-adaptive-against-stock.sh` defaults to `STEPS=400`. Commit `65f1b00` establishes that N=400 sits below the rebuilt planner's crossover and therefore under-sells every scenario; the definitive recorded table was run at `STEPS=1200 REPEATS=2` on the final binary. Run it that way. The numbers themselves are in the root `CLAUDE.md` decision record under *"the definitive branch 2 table, N=1200"* — deliberately not copied here, because a second copy is the thing that silently falsifies itself the next time one is corrected.

`compare-patch-overhead.sh` is a **standing control rather than a one-off**, and **its expired result has since been re-measured.** An earlier version of this section recorded the expiry and is preserved here as the shape of the failure, because it will recur: the patch this script prices sits on the path of every fusion decision Burn makes, so the measurement dies whenever `patches/burn.patch` changes.

```
9ab838d   the "patch is free" table — full 0.00%, none 0.01%
a524711   patches/burn.patch CHANGED — the hook moved from dispatched
          strategy to FusionBackend::sync, so 9ab838d priced a patch
          that no longer existed
7bd0a18   RE-RUN against the patch actually in the tree — free at 0.14%
```

So the gap is closed: the patch is free when idle, at |overhead| ≤ 0.14%, an order of magnitude under the smallest effect this project claims. **The root `CLAUDE.md` verified ledger owns that row with its full provenance and its two caveats** — the band is a machine resolution floor rather than a sampling artefact, and the run was taken with an unstoppable GPU-rendering application present. Do not copy the number here; a second copy is what silently falsifies itself the next time one is corrected.

**The standing obligation survives the fix.** Re-run this script whenever `patches/burn.patch` changes, before quoting "the patch costs nothing" and before treating any Blaze speedup as measured against unhandicapped Burn.

One thing `7bd0a18` did not touch: the script's own header comment still says it "fires a hook on every dispatched strategy", which `a524711` made stale — the hook fires at sync now. Recorded rather than fixed, because this folder's memory does not edit code.

---

## Traps

The measurement traps are the expensive ones, because each produces a confident number rather than a visible failure.

**An interrupted driver leaves `burn.toml` poisoned — and one script now shows how not to.** Every script here except `setup-burn.sh` rewrites `burn.toml`, a **tracked** file, and they all run `set -uo pipefail` *without* `-e`. The older ones restore `plain_cfg` only at the very end, so a Ctrl-C mid-run leaves the file holding whatever was written last — `max_explorations = 0` or `planner = "adaptive"` — and every subsequent manual `cargo run` silently inherits it, because Burn reads the config once at startup and nothing reports which one it read. If a hand-run result looks strange, `cat burn.toml` before believing anything.

Note that even the tidy exit is only accidentally correct: `compare-adaptive-against-stock.sh` ends by *writing* `plain_cfg`, which merely happens to match the committed file today. Nothing checks that it does.

**`run-real-workloads.sh` is the corrected pattern, and new scripts follow it rather than its siblings.** Three parts, and all three are load-bearing:

```
snapshot   cp burn.toml to a mktemp path, BEFORE anything runs
trap       trap restore_burn_toml EXIT INT TERM — so a Ctrl-C restores too
verify     cmp -s after restoring, and a FATAL naming the backup path if it
           failed. Restoring without checking is a hope, not a guarantee
```

That returns the file byte-for-byte to whatever it was, rather than to whatever the script's author assumed it was.

**The concurrency corollary is untouched by that fix.** Snapshot-and-restore solves interruption, not sharing: **two scripts here can never run concurrently**, because they share one `burn.toml` at the repository root and the second one's writes land inside the first one's timed region. `screen-cut-count.sh` is the one exception in spirit — it produces no numbers, so it cannot be corrupted — but it still writes `burn.toml` and so still cannot run beside a driver.

**A truncated MNIST file passes its gate forever.** Burn's `MnistDataset` **panics rather than errors** when its cache is cold and unreachable, and its cache gate is **existence-only with no checksum**. An interrupted download therefore leaves a file that satisfies the gate on every later run and panics inside the header read, with nothing in the failure pointing at the cause. `run-real-workloads.sh` guards this with exact byte counts and a `.partial`-then-move, but a file placed there by any other means has no such guard. The remedy when a training run panics in the loader: delete the cache under `~/Library/Caches/burn-dataset/mnist/` and re-run `--fetch-only`.

**Never measure plans in blocks.** Running `P0×100` then `P1×100` on a laptop measures the thermal curve, not the plans. Every timing script here interleaves: `compare-patch-overhead.sh:51` alternates which build goes first on each round, branches 2 and the crossover put the arm loop *inside* the repeat loop, and `run-real-workloads.sh` rotates arm order between repeats so no arm systematically occupies the coolest or hottest slot. Any new driver copies that structure or it is not a measurement.

One deliberate exception, worth knowing so it is not filed as a defect: `sweep-batch-size.sh` does **not** interleave across batch values. Different batches are different workloads with different runtimes, so alternating them would compare medians taken under different thermal loads while fixing nothing. The interleaving that matters there is full-versus-none *within* a batch, and the screen it loops over already does that.

**A shell redirect opens its target before the script's own `mkdir` runs.** Cost one failed sweep. Every driver therefore writes `mkdir -p "$OUT"; : > "$OUT/raw.txt"` in that order, on one line. Preserve it.

**A missing or crashing binary degrades into a thin table, not an error.** Every invocation is `2>/dev/null | grep '^RESULT'`, so a binary that dies contributes an empty line and simply vanishes from the aggregation. Most scripts guard with an `[ -x ]` check up front — `compare-patch-overhead.sh`, `compare-adaptive-against-stock.sh`, `sweep-ops-per-kernel.sh`, `measure-fusion-worth.sh`, `screen-cut-count.sh`, and `run-real-workloads.sh` after its own build step. `sweep-batch-size.sh` checks for the screen it delegates to instead, which is the right check for a script that runs no binary itself.

**`measure-crossover.sh` alone does not**, so its failure mode is near-empty output that reads like a weak result rather than a missing input. That gap is recorded below and is still open.

**The two arms are separate binaries and share no constants.** They are compiled against different Burn checkouts, so a divergence between them is invisible to the compiler and does not present as an error — it presents as a spectacular result. It has already happened: the stock arm ran five forward passes per step against the adaptive loop's one, and branch 2 reported Blaze winning by 77%, which is roughly 1 − 1/5 (`a524711`). That is why `compare-adaptive-against-stock.sh` carries a **2.5× implausibility guard** in its Python block. Read what it compares: `ratio` is Blaze against *stock's best setting*, never one stock arm against the other. Fusion decisions genuinely move workloads by 12× and more — the chain's two stock arms are 1.366 s and 16.392 s — but a settled planner should land near the better end of that bracket, so a 2.5× gap between Blaze and the best stock arm is a harness bug until proven otherwise. Do not remove it, and do not raise it to accommodate a result.

**A control must resolve better than the effect it licenses.** Branch 1 exists to license claims down to ~1%; an earlier version of that check passed at a ±1.67% band, which is no evidence at all about a 4.22% result. Read the `band` column before reading the `overhead` column.

**`setup-burn.sh` refuses rather than repairs, on purpose.** It exits if `patches/burn.patch` is missing (that file is the only tracked copy of the Burn-side work — `vendor/` is gitignored entirely) and exits if `vendor/burn-stock` has any local modification. A modified "pristine" baseline silently stops being a baseline while its numbers keep looking fine. If it refuses, fix the checkout; do not edit the script.

---

## Gaps and planned work

Every entry here is **recorded rather than done, because these files are code and this folder's memory does not edit code.**

- **DONE, 2026-08-25 (`12311d9`, `cc5d22f`) — the full branch 4 protocol has been run, and it ran ad hoc rather than through a committed script.** The night block (`results/night-block-2026-08-25/`) covers the 27-run protocol, three training-regime class screens (mlp@2049, attn@257, attn@384 against stock pairs), both cap sweeps, and rounds 2 through 4 of the attn257 fee-cap investigation. `results/night-block-2026-08-25/orchestrator.log` records every phase in the same `arch=… arm=… repeat=… fee_s=… median_ms=… band_pct=…` line shape `run-real-workloads.sh --full` prints — but the commit that landed the results carries no script, and this folder's map lists none that could have produced a multi-phase run spanning the protocol, three class screens and a cap-raised re-run in one session. **The orchestration is ad hoc, driven by hand or by a script that was never committed**, and that is a gap in this folder's own inventory claim rather than a finished item: a reader who wants to reproduce the night block cannot do it from what is checked in. Recorded rather than built, because writing that script is code.

- **A cheaper separator should probably run first**, per `f42a38f`'s own closing question: a forced-plan run under autodiff, applying the forward-only winning cut set directly. That asks "is the headroom gone?" without involving the search at all, and no script in this folder does it — `measure-fusion-worth.sh` is the closest shape, being a forced-plan alternation, but it drives forward-only `BLAZE_BRANCH=forced`. **Partially answered by the night block instead**: rounds 3 and 4 (`cc5d22f`) found the planner locating intermediate partitions on both attn@257 and attn@258 once the fee caps were raised, and all six forward no-fusion members defected to full-class or intermediate-class under training — which is evidence toward "headroom was there, discovery just needed longer" rather than "headroom is gone". **Rounds 5-7 (`8826258`, `290c968`, `996b422`) then completed the class map and corrected the reading this sentence used to carry.** It said the no-fusion class "came up empty" under training; it is not empty — `lstm_char`, Burn's own LSTM under a real training step, measures no fusion 22% faster than full fusion and the planner found and verified that choice live across 134 boundaries. The class moved rather than emptied: the six forward winners all defect, and training produces its own no-fusion winner on a recurrent family the forward screens never flagged. **The forced-plan separator itself is still unbuilt**, and the completed class map does not substitute for it — "the planner is blind" versus "the headroom is genuinely absent" is still the question it would answer.

- `measure-crossover.sh` is missing the `[ -x "$bin" ] || exit 1` guard that both sibling drivers carry (`compare-patch-overhead.sh:31-33`, `compare-adaptive-against-stock.sh:42-44`). It declares `STOCK` and `BLAZE` at lines 36–37 and launches straight into the run loop. With a binary absent it produces a near-empty raw file and a fit over too few points, which reads as a weak result rather than as a missing input. The fix is the four lines its siblings already have, dropped in after line 37.

- **Four scripts hard-code `OUT` to a session-specific scratchpad path containing a session UUID**, and all four are committed that way rather than locally edited: `compare-patch-overhead.sh`, `compare-adaptive-against-stock.sh`, `sweep-ops-per-kernel.sh`, and now `run-real-workloads.sh`'s smoke mode, which **shipped in `f42a38f` carrying one session's UUID**. The path will not exist on another machine or in another session, and `mkdir -p` will happily create the whole tree anyway, so the failure is silent rather than loud. The fix is a `mktemp -d` or a repo-relative directory, applied identically in all four; `run-real-workloads.sh --full` already does the right thing with `results/real-workloads-<date>/` and is the model. `measure-fusion-worth.sh` is the other correct one, defaulting `OUT` to `/tmp/blaze-fusion-worth-$$.txt` and letting it be overridden. Not done because they are code.

One observation, deliberately **not** raised as a finding:

- The survey's cluster candidate pairing `compare-patch-overhead.sh` with `setup-burn.sh` (1 of 5 signals) is **skipped**: the two do unrelated jobs — one reconstructs build inputs, one prices the patch — and they are shell scripts, which are never moved, renamed or split.

---

## The folder's place in the whole

```
patches/burn.patch ──▶ setup-burn.sh ──▶ vendor/burn-stock   (control)
                                     └─▶ vendor/burn-blaze   (treatment)
                                              │
                              cargo build ────┤
                                              ▼
                      crates/blaze-baseline ──┐
                      crates/blaze-bench   ───┤
                                              ▼
                        the nine scripts in this folder
                              │                    │
                 CVDF mirror ─┘                    │  (branch 4 only:
             karpathy/char-rnn                     │   datasets in,
                                                   │   traces out)
                                                   ▼
                   results/real-workloads-<date>/*.jsonl
                                                   │
                          verdict tables ──▶ root CLAUDE.md
                                             (decision record — canonical
                                              for every result number)
```

What this folder draws on: `patches/burn.patch` for the Burn-side hooks, `vendor/` for the two framework checkouts, both binaries under `crates/`, and — new with branch 4 — two external dataset hosts and Burn's own cache directory outside the repository. What draws on it: nothing in code — the scripts are the top of the stack and are invoked by hand.

Where the output goes is the part worth stating, and **branch 4 changed it.** Every earlier script produces a table in a terminal and raw samples in ephemeral scratch, and neither is the record. `run-real-workloads.sh --full` is the first to write a durable artefact: per-step JSON Lines traces under `results/`, which exist precisely because the forecast arithmetic is downstream of the run rather than inside it, and because a per-step trace can be re-read for a question nobody asked while the run was happening.

That does not make the traces the record either. **A result becomes real when it is written into the root `CLAUDE.md` decision record with its provenance** — machine, Burn revision, sample count, noise band. The traces are evidence that the record can cite; the record is what the project reports. `crates/CLAUDE.md` owns the workspace mechanics these commands depend on, and owns the binaries' `--train` mode that branch 4 drives; `README.md` is canonical for what the project is, and its reproduction commands are these scripts.

The pre-2026-10-27 design README (`git show aac9743:README.md`) described a *planned* `scripts/` holding `bench-stock.sh`, `bench-blaze.sh` and `compare.sh`. Those were never written, and the current README names only the real scripts. The files mapped above are the real folder.
