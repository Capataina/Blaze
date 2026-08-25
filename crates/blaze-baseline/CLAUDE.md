# blaze-baseline — the control arm

**The same workload, compiled against pristine Burn.** Everything else in `crates/` is the treatment; this is the control. It exists so the Blaze patch can be *priced* rather than assumed free.

The argument in one line, from this crate's own `Cargo.toml:8-13`: if the patch costs anything, then blaze-bench's "framework's own pick" arm is Burn-plus-overhead rather than Burn, and every speedup this project reports is measured against a handicapped opponent — a 1% patch cost turns a claimed 4.22% win into a real 3.2% one.

---

## Why this crate looks like a mistake, twice, and is not

Two mechanics here read as accidents until explained. Both are load-bearing.

### It is a separate binary, not a flag on blaze-bench

```
crates/blaze-bench      ──▶  vendor/burn-blaze    (pinned + patches/burn.patch)
crates/blaze-baseline   ──▶  vendor/burn-stock    (pinned, pristine, never edited)
```

Two crates named `burn` at different paths **cannot coexist in one dependency graph** — their types do not unify (`src/main.rs:5-7`). A `--stock` feature flag on blaze-bench is therefore not merely inconvenient, it is impossible to compile. So the comparison happens **across processes**: two binaries, run alternately by a driver script, never inside one run.

### It is excluded from the workspace despite living in `crates/`

The root `Cargo.toml:17` reads `exclude = ["vendor", "crates/blaze-baseline"]`. Cargo cannot write two packages of the same name and version at different paths into one lockfile, and that refusal is correct, since their types would not unify anyway. The baseline therefore carries **its own `Cargo.lock`** (`crates/blaze-baseline/Cargo.lock`, 180 kB) and its own `target/`, and is built with `--manifest-path`.

The framing to keep, from that same comment: **the separation is the measurement, not an obstacle to it.** Comparing patched Burn against pristine Burn requires two binaries by construction.

### The networks — and now the training loop — are shared by source, not by crate

```rust
#[allow(dead_code)]
#[path = "../../blaze-bench/src/networks/mod.rs"]
mod networks;

#[allow(dead_code)]
#[path = "../../blaze-bench/src/training/mod.rs"]
mod training;                                        // added 2026-08-24
```

A crate dependency is impossible (see above). Re-typing the models would be *worse* than impossible — it would be quietly wrong: the two arms would drift, and the overhead measurement would silently become a comparison of two different operation graphs while still printing a plausible number.

Including the source by path makes the operation graph **identical by construction**. The only difference between the two binaries is which Burn they were compiled against, which is exactly the variable being measured. The same discipline extends to two constants held in sync by hand: `PASSES_PER_ITERATION = 5` (`src/main.rs:62`) and the seed `0xB1A2E_5EED` (`src/main.rs:116`).

**`training/` is shared the same way, and it is the stronger case of the same argument.** The tree is written to be includable here: nothing under it names `blaze-core`, `blaze-burn` or `burn_fusion`, because pristine Burn has none of them. The planner reaches the loop through a single trait, `TrainingObserver` — this binary passes `StockArmObserver`, whose every method is a no-op, and `blaze-bench` passes an observer that engages the planner and drives its equivalence gate. Neither binary's copy of the loop differs by a line.

**And the training tree does *not* widen the duplicated-literal blind spot below.** The shapes it runs are constants in shared source — `batch_size()`, `RESIDUAL_WIDTH`, `LANGUAGE_MODEL_SEQ` in `build_trainable_workloads.rs` — so both arms read the same numbers from the same file. The duplicated-literal problem remains a `networks/`-arm problem only, and the reason is worth keeping in view: it exists because the *forward* arms are configured through an environment surface this crate re-implements, while the training arms are configured through code both arms share.

### `#[allow(dead_code)]` sits on both includes, and only here

One source is compiled into two binaries and each uses a different part of it: `blaze-bench` constructs the adaptive observer and never `StockArmObserver`, this crate does the reverse, and neither uses every network helper. Silencing the lint at the module declaration keeps it live where it can still catch something — inside `blaze-bench`, whose own build sees the same source with dead-code detection fully on. It also cleared about eighteen pre-existing warnings that had been accumulating here for the same structural reason.

The direction of that asymmetry is deliberate and should not be reversed for symmetry's sake: the allow belongs on the *consumer that uses less*, never on the source.

### What this binary must never gain

Any dependency on `blaze_plan_control`, `blaze-core`, or anything else Blaze-side. It has none and it cannot: stock Burn does not carry the patch. **That absence is the point** — it is what makes this a baseline rather than a second treatment (`src/main.rs:28-32`).

---

## The map

```
crates/blaze-baseline/
├─ Cargo.toml    Its own manifest, OUTSIDE the workspace. Depends on burn and
│                burn-wgpu from vendor/burn-stock with features metal, fusion,
│                autotune — plus dataset and vision since 2026-08-24, for MNIST.
│                THE FEATURE LIST MUST MATCH blaze-bench's EXACTLY; see Traps.
│                The doc comment on it is the crate's charter
├─ Cargo.lock    Its OWN lockfile — the direct consequence of the exclusion.
│                A dependency bump has to be made here as well as at the root,
│                and the feature change of 2026-08-24 moved it as evidence that
│                the two-lockfile trap fires the way it is supposed to
├─ src/
│  └─ main.rs    The whole crate. Doc comment carries the mechanics above; body
│                is the --train dispatch, arg parsing, the FOURTEEN forward
│                architectures, and three run modes
└─ target/       Its own build directory, because it is not a workspace member.
                 The driver scripts read the binary from here directly
```

There is no `src/networks/` and no `src/training/` here, and there never will be — see the shared-by-source section.

---

## Operating manual

### `cargo build` at the workspace root does not build this crate

It is excluded. The root build **succeeds**, prints nothing about the baseline, and leaves whatever binary was last produced sitting in `crates/blaze-baseline/target/release/`. That is the single most important sentence in this file; see Traps.

```bash
# build the baseline (from the repository root)
cargo build --release --manifest-path crates/blaze-baseline/Cargo.toml

# the binary the driver scripts expect
crates/blaze-baseline/target/release/blaze-baseline
```

The binary path is verified: it is hard-coded identically in all **four** drivers — `scripts/compare-patch-overhead.sh:28`, `scripts/compare-adaptive-against-stock.sh:40`, `scripts/measure-crossover.sh:36` and `scripts/run-real-workloads.sh:75`. **The first three never build; they assume you did**, checking `[ -x "$bin" ]` and exiting rather than compiling. `run-real-workloads.sh` is the exception and builds both arms itself, which is why the stale-baseline trap below is a trap of the three older drivers rather than of the folder as a whole — and why the correct habit is still to rebuild by hand, since three of four scripts will not do it for you. The `--manifest-path` invocation is what the exclusion forces, and **this file is its owner** — `crates/CLAUDE.md` states the workspace boundary and points here for the consequences, so this is the one place the build line is recorded. It is *not* executed here, because this file's author is barred from running cargo. Treat the flag as verified and the exact line as reconstructed.

Before any of this, `scripts/setup-burn.sh` must have produced `vendor/burn-stock`. That script refuses to continue if the baseline checkout has local modifications (`setup-burn.sh:56-58`), which is the guard that keeps this crate honest.

### Running it

**The forward branches are environment-driven; branch 4 is the flag exception.** Everything in the table below is a `BLAZE_*` variable read from the environment (`src/main.rs:95-120`), and that was the whole surface until 2026-08-24. The training mode added the one CLI argument set this binary takes — `--train` and its companions, parsed *before* any variable below is read, and documented under *Three run modes*.

| Variable | Default | What it selects |
|---|---|---|
| `BLAZE_NETWORK` | `attention` | **all fourteen** architectures, resolved by `Architecture::parse` in `blaze-bench/src/networks/mod.rs` — which is the authority, not this row. Anything unrecognised **silently falls back to attention** (`main.rs:119`) rather than erroring, so a typo runs the wrong network and reports it cheerfully. This row previously listed eight and had been stale by six families since batch 1 and batch 2 added `lnseam`, `qk`, `contrastive`, `moe`, `trunk` and `lngelu` |
| `BLAZE_BATCH` | 256 | clamped to 64 on attention, 128 on CNN, 32 on SE, GroupNorm and depthwise-separable |
| `BLAZE_WIDTH` | 1024 | attention `dim`; spatial `size` on CNN (clamped to 256), SE, GroupNorm and depthwise-separable (clamped to 64) |
| `BLAZE_DEPTH` | 8 | CNN clamps to 4; SE, GroupNorm and depthwise-separable clamp to 6 |
| `BLAZE_SEQ` | 256 | attention only |
| `BLAZE_EXPANSION` / `BLAZE_CHANNELS` | 4 / 32 | residual stack and SE / CNN, SE, GroupNorm and depthwise-separable |
| `BLAZE_SE_REDUCTION` / `BLAZE_GROUPS` | 4 / 8 | SE squeeze ratio / GroupNorm groups. **Read directly from the environment here**, because this crate has no `WorkloadConfig` — the defaults are duplicated literals and must match `blaze-bench`'s |
| `BLAZE_WARMUP` / `BLAZE_SAMPLES` / `BLAZE_ROUNDS` | 12 / 15 / 3 | sampling mode only |
| `BLAZE_TOTAL_STEPS` | unset | **switches run mode** — see below |

**The six families added by batch 1 and batch 2 are almost all unclamped**, and that is copied from `blaze-bench`'s adapter rather than re-derived: `lnseam`, `contrastive`, `moe`, `trunk` and `lngelu` take the config straight through, and only `qk` clamps — batch to 64, matching the attention arm, because it carries the same `[batch, seq, seq]` score matrix. `moe` and `trunk` read `BLAZE_EXPERTS` and `BLAZE_HEADS` directly from the environment with defaults of 4 and 2, which must match `MoeGateShape::default` and `SharedTrunkShape::default`, for the reason the duplicated-literal trap gives.

**`gemm_epilogue` takes no clamp at all, and its absence from every clamp row above is deliberate rather than an omission.** It is 2-D and matmul-dominated, so it clamps exactly as `ResidualStack` and `ElementwiseChain` do — which is to say not at all (`main.rs:255-272`). Read a missing name in those rows as "unclamped by design", and check the `blaze-bench` adapter before adding one: a clamp invented here and not mirrored there is precisely the drift the coupling's blind spot describes below.

The fusion plan itself is *not* an argument. It is set by rewriting `burn.toml` in the working directory before launch, because Burn's config is a process-global singleton; the drivers do exactly that with their `plain_cfg` / `unfused_cfg` helpers.

### Three run modes, and they answer different questions

The third arrives by **flag**, and it is tried before a single environment variable is read:

```
--train <arch> …         ──▶  TRAIN  build=stock arch=… arm=… steps=… fee_s=…
                              window_steps=… median_ms=… band_pct=… smoke=…
                              a real training run: cross-entropy, Adam, a
                              backward pass. Phase A untimed on this arm, then
                              the measurement window
```

**The dispatch mirrors `blaze-bench`'s exactly, including happening first**, and the mirroring is load-bearing rather than tidy: a stock arm that ignored `--train` would fall through to the forward-only branches and emit a `RESULT` line where the driver expected a `TRAIN` line — which reads as a *missing* run rather than as a wrong one, and is therefore the failure most likely to be misdiagnosed.

Which fusion setting stock Burn is on for a training run — full or none — is decided by `burn.toml` and set by the driver, exactly as branch 2 does it. This binary cannot know and does not guess: the arm label arrives as `--arm` and is recorded in the trace verbatim.

The remaining two are the original environment-driven pair:

```
BLAZE_TOTAL_STEPS unset  ──▶  RESULT build=stock arch=… median_ms=… band_pct=… n=…
                              warm-up, then samples×rounds timed iterations,
                              median and half the p5–p95 spread as the band

BLAZE_TOTAL_STEPS=N      ──▶  TOTAL  build=stock arch=… steps=N elapsed_s=…
                              total wall clock, NO WARM-UP, deliberately
```

The missing warm-up in total mode is a decision, not an oversight (`src/main.rs:430-435`): the comparison it feeds asks what a user actually waits for, and a user does not get to discard their first iterations. Charging Blaze its full selection cost while letting the stock arm warm up free would be a thumb on the scale.

The band is half the p5–p95 spread, matching blaze-core's `robust_band_pct`. Min/max was tried and rejected — with a few dozen samples the extremes are unstable, and it once reported ±8.5% on a run whose interquartile spread was 1.5% (`src/main.rs:474-477`).

---

## Traps

**Every one of these produces a plausible number rather than an error.**

- **The stale baseline.** `cargo build --release` at the root does not touch this crate, and does not say so. You change `src/main.rs` or the shared networks, rebuild at the root, run a driver, and get results — from the *previous* binary. Nothing errors, nothing warns, and the comparison is void. Rebuild with `--manifest-path` every time either arm changes. Mechanism: workspace exclusion plus drivers that read a pre-built path and never build.

- **The shared source guarantees the same *network*, never the same *shape*.** This is the coupling's blind spot, and it widened on 2026-08-24. `networks/` is shared by `#[path]`, so both arms build the identical model — but the shape handed to it is *not* shared. `blaze-bench` reads a `WorkloadConfig`; this crate has no such struct and reads the environment itself, so every clamp and default is a **duplicated literal in two files**. The SE and GroupNorm arms added that day duplicate five of them each (`batch.min(32)`, `width.min(64)`, `depth.min(6)`, plus the `BLAZE_SE_REDUCTION`/`BLAZE_GROUPS` defaults), and it widened again later the same day with `gemm_epilogue` and `depthwise_separable` (`d355ec3`): `depthwise_separable` duplicates the same three clamps a third time (`main.rs:274-296`), while `gemm_epilogue` duplicates none because it takes none. Three arms now carry the identical `batch.min(32)` / `width.min(64)` / `depth.min(6)` triple, so a single drift in `blaze-bench` falsifies three rows at once rather than one. Let one drift and the arms run the same architecture at different sizes, which does not present as an error — it presents as patch overhead, in exactly the direction of whichever arm got the smaller tensor. Same failure family as the `PASSES_PER_ITERATION` mismatch that once reported a 77.8% win.

- **The shared-source coupling runs both ways.** `crates/blaze-bench/src/networks/` is compiled into *this* binary too, by `#[path]`. Editing a network changes the baseline silently — and only after a rebuild, which means an edit plus a partial rebuild leaves the two arms running **different graphs** while every output still looks well-formed. Anyone touching that folder rebuilds both arms or the comparison is void. This coupling is the mechanism that guarantees graph identity; it is also the mechanism that destroys it when half-applied.

- **A burn feature on one side only presents as patch overhead, not as an error.** This is the same family as the shape drift above and it bites harder, because a feature list looks like packaging rather than like a measurement input. Both manifests carry `metal`, `dataset` and `vision`, and both carry the comment saying so; the memory file has to carry it too, because the next person adding a feature will be editing whichever manifest their work is in. `autodiff` and `optim` are deliberately **absent from both** and must not be added — burn's own `default` feature set already carries `optim`, and `optim = ["burn-optim", "autodiff"]` (`vendor/burn-stock/crates/burn/Cargo.toml:25-33,92`), so naming them would restate what is already on and invite someone to "fix" the asymmetry on one side.

- **Two lockfiles.** A dependency bump, a Burn re-pin, or an edition change has to be made in the root manifest *and* here. Only this crate resolves `burn` from `vendor/burn-stock`; the root cannot see it and will not complain. The 2026-08-24 feature addition is the worked example: `crates/blaze-baseline/Cargo.lock` moved in the same change as the manifest, which is the trap firing correctly rather than a second problem.

- **Hand-synced constants.** `PASSES_PER_ITERATION` (5) and the seed are duplicated from blaze-bench with no compile-time link. If they diverge the two arms stop measuring the same unit, and the overhead number becomes a ratio of two different things while still looking plausible (`src/main.rs:59-62`).

- **The baseline checkout must stay pristine.** A patch applied to `vendor/burn-stock` makes this crate a second treatment, and the resulting numbers look fine. This has already happened once in the project's history and was corrected in `d606c7d`. `setup-burn.sh` now refuses to proceed on a dirty baseline.

- **Device sync is not optional.** `device.sync()` failing is treated as fatal, with the message "this makes the measurement invalid, not slow" (`src/main.rs:425`). GPU work is asynchronous; timing without a sync measures how fast Rust enqueues work.

---

## Key findings

**The Blaze patch is free when idle.** This crate is the instrument that established it, first in `9ab838d`.

**The figure below is the original run and is superseded.** The patch changed after `9ab838d` — `a524711` moved the hook to sync and `5f62693` landed six planner defects — and an overhead figure is a property of the patch in the tree rather than a fact established once. It was **re-priced on 2026-08-24 in `7bd0a18`** at **|overhead| ≤ 0.14%**, from two independent runs at 10 and 22 rounds agreeing to within 0.02 percentage points. That is the current number; `blaze-bench/CLAUDE.md` carries its table and the validity check that goes with it, and the root `CLAUDE.md`'s ledger owns the claim. The run below is kept as history, because the method it demonstrates is what the re-pricing repeated:

```
plan     stock       blaze       overhead   band
full     42.960 ms   42.960 ms     0.00%    1.57%
none     44.623 ms   44.629 ms     0.01%    0.07%
```

Conditions: attention at `BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=256 BLAZE_DEPTH=4`, the same plan forced in both builds, adaptive **off**, alternating which build runs first each round (`scripts/compare-patch-overhead.sh:39-58`). The unfused case resolves at a 0.07% band, roughly twenty times finer than an earlier ±1.67% check that was too loose to license anything.

Why this is the crate's whole reason for existing: the patch intercepts `merge_two`, on the path of every fusion decision Burn makes, and also counts executions and fires a hook on every dispatched strategy. Had it cost even 1%, the 4.22% attention result would really have been 3.2%. It does not — so every number in this project stands against **stock Burn** rather than only against the patched build's own baseline. That is the difference between a comparison with what Burn does today and a comparison against a mutant.

A methodological rule this measurement obeys and earlier ones did not: **a control must resolve better than the smallest effect it licenses** (`compare-patch-overhead.sh:16-18`). A ±1.67% inertness check is no evidence at all about a 4.22% claim.

---

## Current state — 2026-08-25

Frozen at **1.0.0** with the rest of the workspace (`6f1cffa`), which for this crate means the control arm is final: any change to it would invalidate comparison with every number the campaign recorded.

The baseline is built and in use as the **stock arm of the three-arm branch 2 comparison**, driven by `scripts/compare-adaptive-against-stock.sh`:

```
stock_full      this binary, burn.toml default                  ─┐
stock_none      this binary, max_explorations = 0                ├─ what a user
                                                                 │  can choose
blaze_adaptive  blaze-bench, planner = "adaptive"               ─┘  vs Blaze
```

Two arms of the three are this crate, because the fairness argument requires it: comparing stock-on-full-fusion against blaze-on-adaptive is only fair if the implementer did not already know which setting was correct, and the stronger form is that learning the answer means **running both** — so Blaze's overhead is charged against the cost of that manual A/B, not against zero (`compare-adaptive-against-stock.sh:10-21`).

The definitive N=1200 table landed in `65f1b00`; attention's adaptive arm beat stock's *best* setting — the lucky correct guess — with the full selection fee charged. **The numbers live in the root `CLAUDE.md`'s decision record and are not repeated here**; this file owns how the stock arm works, not what it concluded.

**Since 2026-08-24 it is also the stock arm of branch 4, the same fight on a real training run.** Same three arms, driven by `scripts/run-real-workloads.sh`, with `stock_full` and `stock_none` both being this binary under different `burn.toml` settings. The smoke passed 9 of 9 configurations, and the number that matters to *this* crate is that the loss trajectory is **identical across all three arms** — cnn 2.3197 → 2.2182, mlp 2.3512 → 0.3230, attention 4.1693 → 3.7835 over 20 steps. That identity is the evidence the shared-by-source arrangement is working: two binaries against two different Burns, drawing the same batches from the same seeded sampler, producing the same trajectory — identical to all six decimal places the trace records on the MLP and the language model, and on the CNN identical between the two arms sharing a fusion plan while `stock_none` sits one unit in the seventh significant figure away (`2.319740` against `2.319741`), which is what running unfused does to f32 accumulation order. It is the strongest check this crate has ever had that it is running the same program as its sibling, and it is worth re-reading after any change to the shared trees. Read it at full trace precision rather than at the four decimal places a terminal prints: the interesting part is in the last digit.

The branch's own verdict belongs to `blaze-bench/CLAUDE.md` and the root record, and **it moved after the smoke**: "the planner keeps Burn's plan on all three real workloads" was the smoke-era reading and is no longer true as written. The 27-run protocol and the class hunt that followed (`12311d9`, `cc5d22f`, `290c968`) found the CNN choosing an intermediate in one repeat of three, intermediates beating both endpoints on `attn@257` and `attn@258`, and no fusion winning on `lstm_char`. Read the class map there rather than a verdict quoted here.

---

## What is pending, and what is now worth watching

This crate used to say "nothing in this crate is pending", and that was true while its shared surface was frozen. The surface moved on 2026-08-24, so the honest version is shorter than a plan and longer than nothing:

- **The feature-parity invariant is a live watch item, not a settled fact.** It holds today. It has no compile-time enforcement and never will, because the two manifests cannot see each other, so it holds only for as long as whoever edits one remembers the other. Any change to `blaze-bench/Cargo.toml`'s `[dependencies]` reopens it.
- **✓ The full 27-run branch-4 protocol HAS now been run** — 2026-08-25 (`12311d9`), 3 architectures × 3 arms × 3 repeats at 60 s windows with arm order alternated, this crate supplying two of the three arms throughout. Traces are in `results/night-block-2026-08-25/`, and `results/CLAUDE.md` reads them off. The stale-baseline warning this bullet was written to carry is **not** retired by that: it is exactly the way a re-run would silently go wrong, and the three older drivers still will not rebuild for you.
- **Nothing else.** The crate remains complete for its job and changes only when blaze-bench's shared surface does — which, on the evidence of this file's own edit history, is more often than "nothing pending" suggested.

---

## Place in the whole

```
crates/
├─ blaze-core       the planner              ─┐
├─ blaze-burn       the adapter Burn calls    ├─ TREATMENT (vendor/burn-blaze)
├─ blaze-bench      the rig / consumer       ─┘
└─ blaze-baseline   ────────────────────────── CONTROL (vendor/burn-stock)
```

This crate **draws on** `crates/blaze-bench/src/networks/` and `crates/blaze-bench/src/training/` by source path, and on `vendor/burn-stock` by manifest path. Nothing draws on it as a crate — its consumers are the four shell drivers in `scripts/`, which consume its *binary* and its stdout lines.

The foundation it shares with its siblings is the measurement protocol: same seed, same passes-per-iteration, same median-and-p5–p95-band statistics, same flush-then-sync discipline. For the forward branches it **re-implements** that protocol locally, because importing it would mean a crate dependency, which is the one thing this crate cannot have. For branch 4 it does not re-implement anything: the loop, the phases and the statistics are the same source compiled twice, and only the observer differs. That is the better arrangement of the two, and it is available there only because the training tree was written from the start to name nothing Blaze-side.

`crates/CLAUDE.md` owns the sibling comparison and the workspace layout. The root `CLAUDE.md` owns the project's results, the pinned revisions, and the decision record.
