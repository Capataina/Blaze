# `scripts/` — the measurement protocol's outer loop

Five bash drivers. One reconstructs the two Burn checkouts every measurement depends on; the other four run comparison arms against each other and print a verdict table — `sweep-ops-per-kernel.sh` (added in `7976cdd`) sweeps the second fusion axis, the per-kernel operation cap, which is the only axis with anything in it on graphs where Burn discovers no merge boundaries.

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

So d606c7d **moved the constraint down a layer; it did not remove it.** In-process switching unblocked candidate measurement on live training steps inside the adaptive planner. It did nothing for arm-versus-arm or config-versus-config comparison, which is exactly what the three drivers do. A stranger who reads only "in-process switching works now" and deletes these scripts has deleted the comparison.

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
└─ measure-crossover.sh              Where does adaptive overtake stock? Runs each arm
                                     at TWO training lengths and fits
                                     total(N) = fixed + per_step*N, which separates the
                                     one-off selection cost from the recurring saving,
                                     then solves N* = fixed / advantage and projects
                                     savings at 1k/10k/100k steps. Answers the question
                                     a single short run gets wrong by construction
```

All three drivers `cd` to the repository root before doing anything, so they are safe to invoke by any path.

---

## Operating manual

### Nothing here builds anything

Stated plainly because it is the first thing that bites: **no script in this folder compiles a binary.** The three drivers assert the two binaries exist (`compare-patch-overhead.sh:31-33`, `compare-adaptive-against-stock.sh:42-44`) and exit rather than build them. The full sequence from a fresh clone:

```bash
./scripts/setup-burn.sh                 # both vendored checkouts, from the tracked patch

cargo build --release                   # → target/release/blaze-bench
                                        #   the workspace; resolves burn from vendor/burn-blaze

cargo build --release \
  --manifest-path crates/blaze-baseline/Cargo.toml
                                        # → crates/blaze-baseline/target/release/blaze-baseline
```

**The second `cargo build` is not optional and is not implied by the first.** `blaze-baseline` is `exclude`d from the workspace in the root `Cargo.toml`, because it resolves `burn` from `vendor/burn-stock` while every other member resolves it from `vendor/burn-blaze`, and Cargo cannot write two packages of the same name and version at different paths into one lockfile. It therefore carries its own `Cargo.lock` and its own `target/`, and `cargo build --release` at the root builds *nothing* for it. `crates/CLAUDE.md` owns the full reasoning.

### Running the drivers

```bash
./scripts/setup-burn.sh                                   # takes no options

ROUNDS=10 ARCH=attention ./scripts/compare-patch-overhead.sh

STEPS=1200 REPEATS=2 ./scripts/compare-adaptive-against-stock.sh

SHORT=100 LONG=600 REPEATS=3 ARCH=attention ./scripts/measure-crossover.sh
```

Every value above is that script's own default except `STEPS`/`REPEATS` on branch 2 — see the traps. `measure-crossover.sh` additionally takes `SHAPE`, defaulting to the attention shape.

### What the scripts write, and where

| Script | Writes |
|---|---|
| `setup-burn.sh` | `vendor/burn-stock/`, `vendor/burn-blaze/` — nothing else |
| all three drivers | `burn.toml` at the repository root, rewritten before **every** run |
| `compare-patch-overhead.sh` | `$OUT/raw.txt` under a `branch1` scratch directory |
| `compare-adaptive-against-stock.sh` | `$OUT/raw.txt` under a `branch2` scratch directory |
| `measure-crossover.sh` | `$OUT/raw.txt` under a `crossover` scratch directory |

`OUT` is a hard-coded absolute path into a session scratchpad in each driver. The raw samples are **ephemeral and do not survive** — they are inputs to the inline Python block that prints the table, not an archive. Durable numbers live in the root `CLAUDE.md` decision record, which is canonical for every result this project reports.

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

**Read by the Burn-side patch** — `BLAZE_VETO_MASK`, `BLAZE_VETO_BOUNDARIES`, `BLAZE_VETO_STRIDE`, `BLAZE_VETO_PHASE`, `BLAZE_MERGE`, `BLAZE_LOG_MERGES`, `BLAZE_MAX_OPS_PER_KERNEL`. **No script in this folder sets any of these.** They are the manual plan controls the v1 hand-measurement era used directly; who drives them now is the crates' business, not this folder's.

---

## Current state — 2026-08-24

**All four scripts are current. None is historical.** The working tree matches `HEAD` exactly (`git status --porcelain -- scripts/` is empty), so what is on disk is what was committed.

```
setup-burn.sh                     ██████████  current — the reproducibility definition of done
compare-patch-overhead.sh         ██████████  current — the standing control under everything
compare-adaptive-against-stock.sh ██████████  current, but its STEPS default is stale
measure-crossover.sh              ██████████  current
```

The one thing that has moved out from under a script is a **default, not a script**. `compare-adaptive-against-stock.sh` defaults to `STEPS=400`. Commit `65f1b00` establishes that N=400 sits below the rebuilt planner's crossover and therefore under-sells every scenario; the definitive recorded table was run at `STEPS=1200 REPEATS=2` on the final binary. Run it that way. The numbers themselves are in the root `CLAUDE.md` decision record under *"the definitive branch 2 table, N=1200"* — deliberately not copied here, because a second copy is the thing that silently falsifies itself the next time one is corrected.

`compare-patch-overhead.sh` is a **standing control rather than a one-off**, and **its recorded result has expired.** The patch it prices sits on the path of every fusion decision Burn makes, so the measurement dies whenever `patches/burn.patch` changes. The order is the problem:

```
9ab838d   the "patch is free" table — full 0.00%, none 0.01%
a524711   patches/burn.patch CHANGED — the hook moved from dispatched
          strategy to FusionBackend::sync
   ...    no commit since re-runs branch 1
```

So the free-when-idle result was measured against the *previous* patch. **Whether the patch is still free is unverified.** Re-run this script before quoting "the patch costs nothing" against stock Burn, and before treating any Blaze speedup as measured against unhandicapped Burn. Its own header comment ("fires a hook on every dispatched strategy") also predates that move and is stale — the hook fires at sync now.

---

## Traps

The measurement traps are the expensive ones, because each produces a confident number rather than a visible failure.

**An interrupted driver leaves `burn.toml` poisoned.** All three drivers restore `plain_cfg` only at the very end, and they run `set -uo pipefail` *without* `-e`. A Ctrl-C mid-run therefore leaves the file holding whatever was written last — `max_explorations = 0` or `planner = "adaptive"` — and every subsequent manual `cargo run` silently inherits it. If a hand-run result looks strange, `cat burn.toml` before believing anything. The corollary: **two drivers can never run concurrently**, because they share one `burn.toml` at the repository root.

**Never measure plans in blocks.** Running `P0×100` then `P1×100` on a laptop measures the thermal curve, not the plans. All three drivers interleave: `compare-patch-overhead.sh:51` alternates which build goes first on each round, and the other two put the arm loop *inside* the repeat loop. Any new driver copies that structure or it is not a measurement.

**A shell redirect opens its target before the script's own `mkdir` runs.** Cost one failed sweep. Every driver therefore writes `mkdir -p "$OUT"; : > "$OUT/raw.txt"` in that order, on one line. Preserve it.

**A missing or crashing binary degrades into a thin table, not an error.** Every invocation is `2>/dev/null | grep '^RESULT'`, so a binary that dies contributes an empty line and simply vanishes from the aggregation. `compare-patch-overhead.sh` and `compare-adaptive-against-stock.sh` guard with an `[ -x ]` check up front; `measure-crossover.sh` does not, so its failure mode is near-empty output that reads like a result.

**The two arms are separate binaries and share no constants.** They are compiled against different Burn checkouts, so a divergence between them is invisible to the compiler and does not present as an error — it presents as a spectacular result. It has already happened: the stock arm ran five forward passes per step against the adaptive loop's one, and branch 2 reported Blaze winning by 77%, which is roughly 1 − 1/5 (`a524711`). That is why `compare-adaptive-against-stock.sh` carries a **2.5× implausibility guard** in its Python block. Read what it compares: `ratio` is Blaze against *stock's best setting*, never one stock arm against the other. Fusion decisions genuinely move workloads by 12× and more — the chain's two stock arms are 1.366 s and 16.392 s — but a settled planner should land near the better end of that bracket, so a 2.5× gap between Blaze and the best stock arm is a harness bug until proven otherwise. Do not remove it, and do not raise it to accommodate a result.

**A control must resolve better than the effect it licenses.** Branch 1 exists to license claims down to ~1%; an earlier version of that check passed at a ±1.67% band, which is no evidence at all about a 4.22% result. Read the `band` column before reading the `overhead` column.

**`setup-burn.sh` refuses rather than repairs, on purpose.** It exits if `patches/burn.patch` is missing (that file is the only tracked copy of the Burn-side work — `vendor/` is gitignored entirely) and exits if `vendor/burn-stock` has any local modification. A modified "pristine" baseline silently stops being a baseline while its numbers keep looking fine. If it refuses, fix the checkout; do not edit the script.

---

## Gaps and planned work

One entry, and it is **recorded rather than done because these files are code and this folder's memory does not edit code**:

- `measure-crossover.sh` is missing the `[ -x "$bin" ] || exit 1` guard that both sibling drivers carry (`compare-patch-overhead.sh:31-33`, `compare-adaptive-against-stock.sh:42-44`). It declares `STOCK` and `BLAZE` at lines 36–37 and launches straight into the run loop. With a binary absent it produces a near-empty raw file and a fit over too few points, which reads as a weak result rather than as a missing input. The fix is the four lines its siblings already have, dropped in after line 37.

- All three drivers hard-code `OUT` to a **session-specific scratchpad path containing a session UUID**, and the working tree matches `HEAD`, so that path is committed rather than a local edit. It will not exist on another machine or in another session, and `mkdir -p` will happily create the whole tree anyway, so the failure is silent rather than loud. The fix is a `mktemp -d` or a repo-relative `results/` directory, applied identically in all three. Not done because they are code.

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
                           the three drivers in this folder
                                              │
                                              ▼
                          verdict tables ──▶ root CLAUDE.md
                                             (decision record — canonical
                                              for every result number)
```

What this folder draws on: `patches/burn.patch` for the Burn-side hooks, `vendor/` for the two framework checkouts, and both binaries under `crates/`. What draws on it: nothing in code — the drivers are the top of the stack and are invoked by hand.

Where the output goes is the part worth stating. These scripts produce a table in a terminal and raw samples in ephemeral scratch. **Neither is the record.** A result becomes real when it is written into the root `CLAUDE.md` decision record with its provenance — machine, Burn revision, sample count, noise band. `crates/CLAUDE.md` owns the workspace mechanics these commands depend on; `README.md` is canonical for the design.

One correction a reader of the README needs: its repository-layout section describes a *planned* `scripts/` holding `bench-stock.sh`, `bench-blaze.sh` and `compare.sh`. Those do not exist and were never written. The four files mapped above are the real folder.
