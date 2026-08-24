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

Two crates named `burn` at different paths **cannot coexist in one dependency graph** — their types do not unify (`src/main.rs:5-8`). A `--stock` feature flag on blaze-bench is therefore not merely inconvenient, it is impossible to compile. So the comparison happens **across processes**: two binaries, run alternately by a driver script, never inside one run.

### It is excluded from the workspace despite living in `crates/`

The root `Cargo.toml:17` reads `exclude = ["vendor", "crates/blaze-baseline"]`. Cargo cannot write two packages of the same name and version at different paths into one lockfile, and that refusal is correct, since their types would not unify anyway. The baseline therefore carries **its own `Cargo.lock`** (`crates/blaze-baseline/Cargo.lock`, 180 kB) and its own `target/`, and is built with `--manifest-path`.

The framing to keep, from that same comment: **the separation is the measurement, not an obstacle to it.** Comparing patched Burn against pristine Burn requires two binaries by construction.

### The networks are shared by source, not by crate

```rust
#[path = "../../blaze-bench/src/networks/mod.rs"]
mod networks;                                        // src/main.rs:33-34
```

A crate dependency is impossible (see above). Re-typing the models would be *worse* than impossible — it would be quietly wrong: the two arms would drift, and the overhead measurement would silently become a comparison of two different operation graphs while still printing a plausible number.

Including the source by path makes the operation graph **identical by construction**. The only difference between the two binaries is which Burn they were compiled against, which is exactly the variable being measured. The same discipline extends to two constants held in sync by hand: `PASSES_PER_ITERATION = 5` (`src/main.rs:44`) and the seed `0xB1A2E_5EED` (`src/main.rs:57`).

### What this binary must never gain

Any dependency on `blaze_plan_control`, `blaze-core`, or anything else Blaze-side. It has none and it cannot: stock Burn does not carry the patch. **That absence is the point** — it is what makes this a baseline rather than a second treatment (`src/main.rs:27-32`).

---

## The map

```
crates/blaze-baseline/
├─ Cargo.toml    Its own manifest, OUTSIDE the workspace. Depends on burn and
│                burn-wgpu from vendor/burn-stock with features metal, fusion,
│                autotune. The doc comment on it is the crate's charter
├─ Cargo.lock    Its OWN lockfile — the direct consequence of the exclusion.
│                A dependency bump has to be made here as well as at the root
├─ src/
│  └─ main.rs    The whole crate. Doc comment carries the two mechanics above;
│                body is arg parsing, the eight architectures, and two run modes
└─ target/       Its own build directory, because it is not a workspace member.
                 The driver scripts read the binary from here directly
```

There is no `src/networks/` here and there never will be — see the shared-by-source section.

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

The binary path is verified: it is hard-coded identically in all three drivers — `scripts/compare-patch-overhead.sh:28`, `scripts/compare-adaptive-against-stock.sh:40`, `scripts/measure-crossover.sh:36`, each of which checks `[ -x "$bin" ]` and exits rather than building. **The scripts never build; they assume you did.** The `--manifest-path` invocation is what the exclusion forces, and **this file is its owner** — `crates/CLAUDE.md` states the workspace boundary and points here for the consequences, so this is the one place the build line is recorded. It is *not* executed here, because this file's author is barred from running cargo. Treat the flag as verified and the exact line as reconstructed.

Before any of this, `scripts/setup-burn.sh` must have produced `vendor/burn-stock`. That script refuses to continue if the baseline checkout has local modifications (`setup-burn.sh:56-58`), which is the guard that keeps this crate honest.

### Running it

Everything is environment-driven; there are no CLI arguments (`src/main.rs:46-72`).

| Variable | Default | What it selects |
|---|---|---|
| `BLAZE_NETWORK` | `attention` | exactly `mlp`\|`residual`, `chain`\|`elementwise`, `attention`, `cnn`\|`convolutional`, `se`\|`se_block`\|`squeeze_excitation`, `gn`\|`groupnorm`\|`group_norm`, `gemm`\|`gemm_epilogue`, `dws`\|`depthwise`\|`depthwise_separable` (`Architecture::parse` in `blaze-bench/src/networks/mod.rs`) — anything else silently falls back to attention (`main.rs:60`) |
| `BLAZE_BATCH` | 256 | clamped to 64 on attention, 128 on CNN, 32 on SE, GroupNorm and depthwise-separable |
| `BLAZE_WIDTH` | 1024 | attention `dim`; spatial `size` on CNN (clamped to 256), SE, GroupNorm and depthwise-separable (clamped to 64) |
| `BLAZE_DEPTH` | 8 | CNN clamps to 4; SE, GroupNorm and depthwise-separable clamp to 6 |
| `BLAZE_SEQ` | 256 | attention only |
| `BLAZE_EXPANSION` / `BLAZE_CHANNELS` | 4 / 32 | residual stack and SE / CNN, SE, GroupNorm and depthwise-separable |
| `BLAZE_SE_REDUCTION` / `BLAZE_GROUPS` | 4 / 8 | SE squeeze ratio / GroupNorm groups. **Read directly from the environment here**, because this crate has no `WorkloadConfig` — the defaults are duplicated literals and must match `blaze-bench`'s |
| `BLAZE_WARMUP` / `BLAZE_SAMPLES` / `BLAZE_ROUNDS` | 12 / 15 / 3 | sampling mode only |
| `BLAZE_TOTAL_STEPS` | unset | **switches run mode** — see below |

**`gemm_epilogue` takes no clamp at all, and its absence from every clamp row above is deliberate rather than an omission.** It is 2-D and matmul-dominated, so it clamps exactly as `ResidualStack` and `ElementwiseChain` do — which is to say not at all (`main.rs:196-204`). Read a missing name in those rows as "unclamped by design", and check the `blaze-bench` adapter before adding one: a clamp invented here and not mirrored there is precisely the drift the coupling's blind spot describes below.

The fusion plan itself is *not* an argument. It is set by rewriting `burn.toml` in the working directory before launch, because Burn's config is a process-global singleton; the drivers do exactly that with their `plain_cfg` / `unfused_cfg` helpers.

### Two run modes, and they answer different questions

```
BLAZE_TOTAL_STEPS unset  ──▶  RESULT build=stock arch=… median_ms=… band_pct=… n=…
                              warm-up, then samples×rounds timed iterations,
                              median and half the p5–p95 spread as the band

BLAZE_TOTAL_STEPS=N      ──▶  TOTAL  build=stock arch=… steps=N elapsed_s=…
                              total wall clock, NO WARM-UP, deliberately
```

The missing warm-up in total mode is a decision, not an oversight (`src/main.rs:158-164`): the comparison it feeds asks what a user actually waits for, and a user does not get to discard their first iterations. Charging Blaze its full selection cost while letting the stock arm warm up free would be a thumb on the scale.

The band is half the p5–p95 spread, matching blaze-core's `robust_band_pct`. Min/max was tried and rejected — with a few dozen samples the extremes are unstable, and it once reported ±8.5% on a run whose interquartile spread was 1.5% (`src/main.rs:204-207`).

---

## Traps

**Every one of these produces a plausible number rather than an error.**

- **The stale baseline.** `cargo build --release` at the root does not touch this crate, and does not say so. You change `src/main.rs` or the shared networks, rebuild at the root, run a driver, and get results — from the *previous* binary. Nothing errors, nothing warns, and the comparison is void. Rebuild with `--manifest-path` every time either arm changes. Mechanism: workspace exclusion plus drivers that read a pre-built path and never build.

- **The shared source guarantees the same *network*, never the same *shape*.** This is the coupling's blind spot, and it widened on 2026-08-24. `networks/` is shared by `#[path]`, so both arms build the identical model — but the shape handed to it is *not* shared. `blaze-bench` reads a `WorkloadConfig`; this crate has no such struct and reads the environment itself, so every clamp and default is a **duplicated literal in two files**. The SE and GroupNorm arms added that day duplicate five of them each (`batch.min(32)`, `width.min(64)`, `depth.min(6)`, plus the `BLAZE_SE_REDUCTION`/`BLAZE_GROUPS` defaults), and it widened again later the same day with `gemm_epilogue` and `depthwise_separable` (`d355ec3`): `depthwise_separable` duplicates the same three clamps a third time (`main.rs:221-224`), while `gemm_epilogue` duplicates none because it takes none. Three arms now carry the identical `batch.min(32)` / `width.min(64)` / `depth.min(6)` triple, so a single drift in `blaze-bench` falsifies three rows at once rather than one. Let one drift and the arms run the same architecture at different sizes, which does not present as an error — it presents as patch overhead, in exactly the direction of whichever arm got the smaller tensor. Same failure family as the `PASSES_PER_ITERATION` mismatch that once reported a 77.8% win.

- **The shared-source coupling runs both ways.** `crates/blaze-bench/src/networks/` is compiled into *this* binary too, by `#[path]`. Editing a network changes the baseline silently — and only after a rebuild, which means an edit plus a partial rebuild leaves the two arms running **different graphs** while every output still looks well-formed. Anyone touching that folder rebuilds both arms or the comparison is void. This coupling is the mechanism that guarantees graph identity; it is also the mechanism that destroys it when half-applied.

- **Two lockfiles.** A dependency bump, a Burn re-pin, or an edition change has to be made in the root manifest *and* here. Only this crate resolves `burn` from `vendor/burn-stock`; the root cannot see it and will not complain.

- **Hand-synced constants.** `PASSES_PER_ITERATION` (5) and the seed are duplicated from blaze-bench with no compile-time link. If they diverge the two arms stop measuring the same unit, and the overhead number becomes a ratio of two different things while still looking plausible (`src/main.rs:41-44`).

- **The baseline checkout must stay pristine.** A patch applied to `vendor/burn-stock` makes this crate a second treatment, and the resulting numbers look fine. This has already happened once in the project's history and was corrected in `d606c7d`. `setup-burn.sh` now refuses to proceed on a dirty baseline.

- **Device sync is not optional.** `device.sync()` failing is treated as fatal, with the message "this makes the measurement invalid, not slow" (`src/main.rs:153-155`). GPU work is asynchronous; timing without a sync measures how fast Rust enqueues work.

---

## Key findings

**The Blaze patch is free when idle.** This crate is the instrument that established it, in `9ab838d`:

```
plan     stock       blaze       overhead   band
full     42.960 ms   42.960 ms     0.00%    1.57%
none     44.623 ms   44.629 ms     0.01%    0.07%
```

Conditions: attention at `BLAZE_BATCH=8 BLAZE_SEQ=256 BLAZE_WIDTH=256 BLAZE_DEPTH=4`, the same plan forced in both builds, adaptive **off**, alternating which build runs first each round (`scripts/compare-patch-overhead.sh:39-58`). The unfused case resolves at a 0.07% band, roughly twenty times finer than an earlier ±1.67% check that was too loose to license anything.

Why this is the crate's whole reason for existing: the patch intercepts `merge_two`, on the path of every fusion decision Burn makes, and also counts executions and fires a hook on every dispatched strategy. Had it cost even 1%, the 4.22% attention result would really have been 3.2%. It does not — so every number in this project stands against **stock Burn** rather than only against the patched build's own baseline. That is the difference between a comparison with what Burn does today and a comparison against a mutant.

A methodological rule this measurement obeys and earlier ones did not: **a control must resolve better than the smallest effect it licenses** (`compare-patch-overhead.sh:16-18`). A ±1.67% inertness check is no evidence at all about a 4.22% claim.

---

## Current state — 2026-08-24

The baseline is built and in use as the **stock arm of the three-arm branch 2 comparison**, driven by `scripts/compare-adaptive-against-stock.sh`:

```
stock_full      this binary, burn.toml default                  ─┐
stock_none      this binary, max_explorations = 0                ├─ what a user
                                                                 │  can choose
blaze_adaptive  blaze-bench, planner = "adaptive"               ─┘  vs Blaze
```

Two arms of the three are this crate, because the fairness argument requires it: comparing stock-on-full-fusion against blaze-on-adaptive is only fair if the implementer did not already know which setting was correct, and the stronger form is that learning the answer means **running both** — so Blaze's overhead is charged against the cost of that manual A/B, not against zero (`compare-adaptive-against-stock.sh:10-21`).

The definitive N=1200 table landed in `65f1b00`; attention's adaptive arm beat stock's *best* setting — the lucky correct guess — with the full selection fee charged. **The numbers live in the root `CLAUDE.md`'s decision record and are not repeated here**; this file owns how the stock arm works, not what it concluded.

Nothing in this crate is pending. It is complete for its job and changes only when blaze-bench's shared surface does.

---

## Place in the whole

```
crates/
├─ blaze-core       the planner              ─┐
├─ blaze-burn       the adapter Burn calls    ├─ TREATMENT (vendor/burn-blaze)
├─ blaze-bench      the rig / consumer       ─┘
└─ blaze-baseline   ────────────────────────── CONTROL (vendor/burn-stock)
```

This crate **draws on** `crates/blaze-bench/src/networks/` by source path, and on `vendor/burn-stock` by manifest path. Nothing draws on it as a crate — its consumers are the three shell drivers in `scripts/`, which consume its *binary* and its stdout lines.

The foundation it shares with its siblings is the measurement protocol: same seed, same passes-per-iteration, same median-and-p5–p95-band statistics, same flush-then-sync discipline. It re-implements that protocol locally rather than importing it, because importing it would mean a crate dependency, which is the one thing this crate cannot have.

`crates/CLAUDE.md` owns the sibling comparison and the workspace layout. The root `CLAUDE.md` owns the project's results, the pinned revisions, and the decision record.
