# Blaze

**Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution**

> Let the hardware choose the fusion plan — and prove the choice still holds.

Blaze is a research project asking one question: when a deep-learning framework has several legal ways to group tensor operations into GPU kernels, is it better to **measure** them on the actual device than to **score** them with a static formula?

It is built against [Burn](https://github.com/tracel-ai/burn) and its CubeCL GPU stack, in Rust, evaluated on Apple Silicon via Metal.

**Status as of 2026-08-25: 1.0.0 — built, measured, and the premise held.** The gate described below was passed on 2026-08-23, the runtime planner shipped on 2026-08-24, and the measurement campaign closed on 2026-08-25 with one architecture witnessing each fusion class **under real training with a backward pass**:

```
intermediate   mixture-of-experts   13.2% faster than the BEST setting a stock
               (moe, MNIST)         user can choose — a plan stock Burn cannot
                                    express at any setting. Also attention@257
                                    (4.9% past best) and attention@258
no fusion      lstm_char            19.6% faster than the framework default,
               (Burn's own Lstm)    found by the planner live and verified
full fusion    everything else      the mlp family, cnn, contrastive, and the
                                    remaining attention shapes
```

Every one of those choices was made by the planner on live training steps and checked for numerical equivalence with the two plans proven to execute differently. The honest half travels with them: on `lstm_char`, a user who *already knows* to disable fusion measures 3.4% ahead of Blaze's settled rate on this data, and that loss is stated rather than smoothed — see [When stock Burn is the better choice](#when-stock-burn-is-the-better-choice).

Sections below written in the future tense date from the design phase and are kept as the record of what was planned; where a claim has since been measured, the measurement is named inline. **Tense alone is not the guide, and one section in particular is not:** [Design of the full system](#design-of-the-full-system) describes the complete design — contracts, guarded persistence, the numerical-policy set — in the present tense, and its **guard layer is deferred to v3**, built in `blaze-core` but not wired into the live path. What ships in its place is the drift detector described under [Your shapes change during the run](#your-shapes-change-during-the-run).

---

## Contents

- [What Blaze is](#what-blaze-is)
- [Using Blaze, if you already use Burn](#using-blaze-if-you-already-use-burn)
- [When Blaze is the better choice — and when it is not](#when-blaze-is-the-better-choice--and-when-it-is-not)
- [Why — the limitation, verified in Burn's source](#why--the-limitation-verified-in-burns-source)
- [What Burn actually does today](#what-burn-actually-does-today)
- [Why nobody has done this, and why it might work anyway](#why-nobody-has-done-this-and-why-it-might-work-anyway)
- [The gate](#the-gate)
- [How the headroom gets measured](#how-the-headroom-gets-measured)
- [What v1 needs versus what the product needs](#what-v1-needs-versus-what-the-product-needs)
- [Design of the full system](#design-of-the-full-system)
- [Repository layout](#repository-layout)
- [Reproduction](#reproduction)
- [Scope boundaries](#scope-boundaries)
- [Risks](#risks)
- [Prior art](#prior-art)
- [Related work in this workspace](#related-work-in-this-workspace)
- [References](#references)

---

## What Blaze is

Blaze is **not** a fusion engine. Burn already has a good one. Blaze is the layer that decides *how* a computation runs on this specific machine, and remembers that decision only for as long as it is genuinely still valid.

Three responsibilities, and everything in the project is one of them:

| | | |
|---|---|---|
| **1. Generate** | What are the legal ways to run this operation graph? | Which operations group together into one kernel |
| **2. Measure** | Which is actually fastest on *this* device at *this* shape? | Not which one a formula predicts |
| **3. Guard** | Under exactly what conditions does that answer stay true? | Alignment, stride, dtype, layout, device, size — attached to the winner, checked on every reuse |

Burn today does a weak version of 1, none of 2 at the plan level, and an incomplete version of 3.

### The one-sentence version

> Burn predicts which tensor operations should be fused together using a static score. Blaze tries several promising legal plans on the actual GPU, keeps the fastest one that produces correct numbers, and remembers that choice for later runs — but only while the conditions it was measured under still hold.

### What it is optimising, and what it is not

Blaze does not search neural-network architectures. The model is fixed. Given

```
Conv2D → ReLU → Conv2D → Residual Add → Pool → Linear
```

Blaze does not ask whether there should be three convolutions or five. It asks how those already-existing operations should be partitioned into GPU kernels on this hardware.

```
Neural architecture   WHAT computation should happen?     ← not Blaze's business
Blaze                 HOW should it be partitioned and
                      executed on this GPU?
```

Architecture-adaptivity comes for free and is never special-cased: Blaze sees an operation graph, not "a CNN" or "a transformer", so it works on architectures that do not exist yet.

---

## Using Blaze, if you already use Burn

You change one line of configuration. Not your model, not your device, not your training loop.

### 1. Build against the patched Burn

Blaze is not a crate you add alongside Burn — it is Burn with a small patch, plus a planner that Burn calls into. The patch is tracked, so the checkout is reproducible:

```bash
./scripts/setup-burn.sh
```

That produces two trees. `vendor/burn-stock` is pristine and exists only so the patch can be priced; `vendor/burn-blaze` is the one you build against. Point your `Cargo.toml` at it and add the adapter:

```toml
[dependencies]
burn       = { path = "vendor/burn-blaze/crates/burn", features = ["metal"] }
blaze-burn = { path = "crates/blaze-burn" }
```

### 2. Ask for adaptive planning

In `burn.toml`, in your working directory:

```toml
[fusion]
planner = "adaptive"
```

That is the entire user-facing surface. Leave it out, or set `planner = "static"`, and you get stock Burn behaviour exactly.

### 3. Engage it once at startup

```rust
fn main() {
    blaze_burn::engage_if_configured();   // no-op unless burn.toml asks for it

    let device = Device::metal(DeviceKind::DefaultDevice);
    let model  = MyModel::new(&device);
    // ... your training loop, unchanged ...
}
```

Everything after that is your ordinary code. The planner observes executions as they happen, tries candidate partitions across successive steps, and settles on the fastest one — then checks that the winner computes the same answer before keeping it.

**The equivalence check is caller-driven, and the order matters.** As shipped, the planner runs inside a sync hook and has no access to your model, so it cannot fingerprint a candidate on its own. It selects on speed, then verifies the *winner* against the framework's plan using a probe your application supplies, and abandons the choice permanently if the numbers moved. Supply no probe and you still get selection — and `describe_choice` tells you, in those words, that the choice is **unverified**.

### What it actually does, and when it is worth it

```
your steps 0..N     each stretch runs under a different candidate partition.
                    These are REAL steps — they update weights like any other,
                    so the only cost is the penalty of the suboptimal ones
step N              the winner is locked in
periodically        the winner is re-checked against the runner-up, backing
                    off exponentially. A reshape or dtype change re-opens
                    selection immediately
```

Selection pays for itself in seconds of training on the forward-only bench. **Under a real training step it is minutes, not seconds**, because the backward pass roughly triples the step and adds an order of magnitude more merge boundaries to search: on `attention@257` Blaze takes the lead 35 minutes in against the *best* setting a stock user could have guessed and 21 minutes in against the framework default; on `lstm_char` it is 25 minutes against the default; and on `moe` it is **already ahead of the best stock setting before it has finished selecting**, with the entire fee charged. Anyone training long enough to care about a few percent of throughput trains for orders of magnitude longer than selection costs — and if you are training for two minutes, you do not need this and should pick a setting by hand.

**It cannot break your run.** Every failure path — a candidate that will not build, a numerical rejection, an exhausted budget — falls back to Burn's own plan and records why. The worst outcome is that it achieves nothing. (On the shipped runtime path the numerical rejection fires on the settled *winner* rather than on each candidate, per the scoping below; on the offline bench it fires per candidate.)

**It will not change your numbers.** Any plan that changes a prediction is rejected however fast it is. Two scopes, because they differ and the difference is worth knowing: the offline bench fingerprints **every candidate** before it competes, while the shipped runtime path fingerprints the **winner** — the only plan whose arithmetic ever reaches you — using the probe you supply. Measured on the live path under real training on `attention@257`, `attention@258`, `moe` and `lstm_char`: equivalent every time, with the two plans proven to have executed differently rather than assumed to. The rejection branch has fired in unit tests and has never yet needed to fire on hardware, because no plan measured here has diverged.

### Inspecting what it chose

```rust
if let Some(choice) = blaze_burn::drive_selection_on_live_steps::describe_choice() {
    println!("blaze: {choice}");
    // e.g. "chose intermediate — [0 1 2][3 4 5]"
}
```

---

## When Blaze is the better choice — and when it is not

The instinctive question is *"is the selection overhead worth it?"*, and it is the wrong question. The right one is *"is adaptive better than what I would otherwise have done?"* — because the alternative is never free. It is a person deciding, or guessing, or running the experiment themselves.

Every scenario below, with the honest cases last.

### Long training — the overhead rounds to zero

The scenario the project is really for. Selection is paid **once**; the saving is paid on **every step afterwards**.

```
stock, whichever setting you guessed        8 h 00 min
adaptive: 15 min selecting, then faster     6 h 15 min
                                            ─────────
saved                                       1 h 45 min
```

At eight hours, even a 1% improvement is worth several minutes, and no plausible selection cost competes with that. There is no length of training at which a one-off cost beats a per-step saving — there is only a length below which it has not yet been repaid, and it is short.

### You do not know which setting is right — and finding out costs a full run

This is the case people underrate, and it is the strongest argument.

Stock Burn gives you full fusion or none. To *know* which is better for your model at your shape on your device, you do not think about it — **you run both**. That is two training runs, or two benchmark harnesses you have to write, set up and interpret.

```
stock user     run with fusion  +  run without  +  decide    ← two runs
adaptive       one run, decided from measurement             ← one run
```

Measured here, the answer genuinely is not guessable: on the forward-only bench the *same* MLP wants full fusion at width 1024 and loses 17–19% to it at width **1025**. One unit apart, opposite answers. Nobody predicts that.

The governing variable turned out to be **alignment**, not oddness — width 1032 is even, is not a power of two, is divisible by the vector width, and behaves like 1024. And the regime moves the answer again: put a backward pass under that same MLP at 1025 and the verdict **inverts**, full fusion beating no fusion by 43% per step (106.1 ms against 152.2). Two variables nobody guesses, in opposite directions, on one model. That is the argument in one workload.

### An intermediate plan wins — which stock cannot express at any setting

On the attention stack an intermediate partition beats both endpoints by 4.22%, bit-identically — that figure is the **forward-only bench**, which is the controlled instrument, and it was the result that passed the gate.

It survived the harder regime. Under real training with a backward pass the planner finds intermediates unaided on `attention@257` (4.9% past the best stock setting) and `attention@258`, and on a **mixture-of-experts** model the same mechanism is worth **13.2% past the best setting stock Burn can be configured into** — 122.91 ms/step against 141.52, reproduced across both repeats, both settling on the same partition at the same step and both verified equivalent. There is no configuration of stock Burn that produces any of them. Its best available choice is already behind before Blaze has spent anything.

### Short training — you should not be tuning at all, so set it and forget it

The tempting objection is that adaptive is not worth it for a two-minute job. True, and irrelevant: for a two-minute job **no fusion setting is worth thinking about**, and the minutes you would spend reading about fusion strategies dwarf both the selection cost and the saving.

The honest framing is that the cost of a *human decision* never appears in a benchmark table and is almost always the largest term.

### Your shapes change during the run

A batch that shrinks at the end of an epoch, variable sequence lengths, a fine-tuning stage at a different resolution. Stock Burn's setting is fixed for the process; Blaze re-selects when its choice stops paying.

**What ships today is the drift detector, not the full contract.** The guard layer described in [Design of the full system](#design-of-the-full-system) — the fingerprint recording alignment, stride, dtype and device alongside the winner — is built in `blaze-core` and deliberately **deferred to v3**; it stopped being a v2 blocker once plans were shown to be switchable inside one process. What the live path actually does is watch the settled rate against a 5,000-step horizon and reopen selection when it drifts. Observed doing exactly that on a 6,000-step run: settled at step 691, reopened at 5691, re-settled at 5996, and re-verified automatically.

### You have several models, or move to different hardware

One global setting has to serve every graph in the project. Blaze decides per graph. And a setting tuned on one GPU carries no information about another — the whole premise is that the right answer is device-dependent — so moving hardware means redoing the manual experiment, or letting the measurement redo itself.

### The claim is total training time, not per-step latency

This distinction is the whole economic argument and it is easy to lose, so it is stated in arithmetic rather than prose.

**Selection is paid once. The saving is paid on every step afterwards.** Discovering and benchmarking the plan space costs the same whether the training that follows is 40 steps or 40,000 — the graph is the same size either way.

```
  stock   total  =  N × slow_step
  blaze   total  =  selection  +  N × fast_step

  they break even at

           N*  =  selection ÷ (slow_step − fast_step)

  below N*   adaptive is slightly behind — it is still paying for the answer
  at    N*   they are level
  above N*   adaptive is ahead, and the gap WIDENS WITHOUT LIMIT
```

Two consequences that matter for how any benchmark of this is read.

**A single short run measures the wrong thing.** Forty steps of a workload where the plans differ by a few percent sits far below `N*`, so the honest result there is "adaptive is marginally behind, having just bought something it has not yet used". Reporting that as the verdict is like judging a mortgage by the deposit.

**The right figure is the crossover, not a bar.** `N*` says exactly how much training makes selection worthwhile, in the units a user actually has. It is falsifiable, it does not require running an eight-hour job to demonstrate, and it is honest about the region where adaptive loses.

### The demonstration this deserves: three columns, running together

A bar chart hides the shape of the argument. What shows it is three training runs side by side, in real time:

```
   burn · no fusion        burn · full fusion       BLAZE · adaptive
   ─────────────────       ──────────────────       ────────────────
   step 1  ▓               step 1  ▓                enumerating plans…
   step 2  ▓▓              step 2  ▓▓                 [0 1 2 3 4 5]  ⟳
   step 3  ▓▓▓             step 3  ▓▓▓                [0 1 2][3 4 5] ⟳
   step 4  ▓▓▓▓            step 4  ▓▓▓▓               [0][1 2 3 4 5] ⟳
     …                       …                        …
                                                    chose [0 1 2][3 4 5]
   step 40 ▓▓▓▓▓▓▓         step 38 ▓▓▓▓▓▓▓          step 31 ▓▓▓▓▓▓
     …                       …                        … catching up …
   step 80                 step 74                  step 79
     …                       …                        … level …
   step 400                step 372                 step 411   ← ahead
```

Both stock columns start immediately, because they pay nothing to decide. Blaze visibly spends time up front — the plans are listed and benchmarked one by one where a viewer can watch it happen — then starts behind, catches up, and pulls away.

The scenario chosen for it should be one where **an intermediate partition beats both endpoints by a wide margin**, because that is the case stock Burn cannot reach at any setting: neither of its two columns can express the plan the third one found.

This makes the cost visible rather than hidden, which is what makes the eventual win believable.

**This was built.** `crates/blaze-gui` is the demonstration above, running: `cargo run -p blaze-gui --release`. One thing it deliberately does *not* do is train — it is an arithmetic simulator over the measured rates, fees and settle steps recorded in `results/`, because the app exists to show a proven result rather than to re-prove it, and simulation is what lets three columns race at once, at 1×–25× speed, on a shape you choose. Measured shapes are labelled measured; anything interpolated is labelled an estimate.

### When stock Burn is the better choice

Stating this plainly is what makes the rest credible.

- **You already know the answer, and the shape never changes.** A fixed production graph you have already benchmarked and pinned. Selection would re-derive a known result and charge you for it.
- **You need bit-reproducible timing across runs for its own sake.** Adaptive measures, and measurement means the first steps of two runs may differ in which plan they used. The *numbers* are unaffected — the selected plan is checked for numerical equivalence before it is kept — but the timing profile is not identical.
- **You already know the answer AND the correct answer is the non-default one.** Measured on `lstm_char`: against Burn's default of full fusion Blaze is 19.6% faster, but against a user who has already learned to disable fusion, Blaze's settled rate measures **3.4% behind** and never crosses on this data. Part of that gap is a measurement asymmetry — Blaze's window arrives pre-heated by its own selection fee while the stock screens are cold — but no clean same-thermal-state comparison exists here, so the loss stands as measured.
- **A run so short that selection never completes.** Blaze falls back to Burn's plan, so nothing is lost, but nothing is gained either.

The pattern is that stock wins exactly when the answer is already known and stable. Every other case is one where somebody has to find out, and finding out is what this automates.

---

## Why — the limitation, verified in Burn's source

Every fusion decision in Burn passes through one function, in `crates/burn-cubecl-fusion/src/engine/scoring.rs`:

```rust
fn calculate_score(&self, reads_fused, writes_fused, num_penalty) -> u64 {
    // Those could be tweaked eventually.
    const FACTOR_IO: u64      = 100;
    const FACTOR_LAUNCH: u64  = 10;
    const FACTOR_PENALTY: u64 = 50;
    ...
    (score_io + score_launch).saturating_sub(score_penalty)
}
```

Reduced:

```
score = 100 × (I/O operations saved)
      +  10 × (kernel launches saved)
      −  50 × (view penalty)
```

**It counts I/O operations, not bytes.** A fusion over `[4, 4]` and a fusion over `[4096, 4096]` receive an identical score. There is no term for dtype, occupancy, register pressure, or the device it will run on. The comment above the constants is the framework authors', not ours.

Two corroborating findings in the same stack:

- `crates/burn-router/src/fusion.rs` — `FACTOR_SAVED = 100`, `FREE_OPS = 64`, and **`PENALTY_PER_OP = 0`**. Nothing currently penalises an over-large fusion on that path.
- `crates/burn-cubecl-fusion/src/optim/nhwc_relayout/fuser.rs` — `Some(_) => 100, // TODO : proper score calculation`.

The hypothesis Blaze tests is the obvious consequence: **a shape-blind, device-blind decision procedure should sometimes produce the wrong plan.** Whether it actually does, and by how much, was an empirical question nobody had answered — and as of 2026-08-23 the answer on at least one shape is yes, by 21.5%. See [What Burn actually does today](#what-burn-actually-does-today) for the corrected mechanism, which is stronger than this section originally claimed.

### Why "more fusion" is not automatically better

Fusing more operations into one kernel reduces launch overhead, memory traffic, and intermediate allocations. It also increases register pressure and code size, and can cost occupancy, hurt memory coalescing, and complicate indexing. The optimum is a genuine trade-off that moves with GPU architecture, tensor dimensions, batch size, dtype, layout, stride, and alignment — none of which the current score can see.

---

## What Burn actually does today

Getting this right matters, because the naive version of the claim is wrong and a maintainer would correct it in one comment.

**Burn does search.** There is a `BeamSearchConfig` (`crates/burn-std/src/config/fusion.rs`) consumed by `crates/burn-fusion/src/stream/execution/explorer.rs`, and `crates/burn-fusion/src/search/merging.rs` tries multiple block orderings and permutations before falling back to a sequential accumulator strategy.

**Correction, 2026-08-23: there is no plan ranking at all.** This section previously said "the gap is in the ranking, not the searching". That was wrong, and the truth is stronger. Verified three ways against the pinned checkout:

- A search for every score *comparison* in `burn-fusion/src/search/` and `src/stream/execution/` returns exactly one, at `search/block.rs:443`.
- That comparison ranges over competing **fusers** — elementwise vs matmul vs reduce — bidding on a block that has already been formed. It never sees an alternative partition.
- Partitions come from `merge_blocks` in `search/merging.rs`, which is **greedy and deterministic**: it merges every pair it legally can and returns Full/Partial/Fail. It does not score alternatives, because it does not generate alternatives.

So Burn **greedily maximises fusion**, then picks which fuser implements each resulting block. The cost model chooses an implementation and gates fuse-versus-don't per block; it never chooses a partition. "Fuse as much as is legal" is a fixed policy, not a tuned one — which is why it can only be right by luck, and why the headroom this project hunts is not a ranking error but the absence of any ranking.

`find_best_optimization_index` (`crates/burn-fusion/src/search/block.rs:433`) is a plain argmax:

```rust
for (i, optimization) in optimizations.iter().enumerate() {
    let properties = optimization.properties();
    if properties.ready && properties.score > best_score { ... }
}
```

and critically, it ranges over competing **fusers** — elementwise vs matmul vs reduce, each bidding on the *same* block — never over alternative *partitions* of the graph. Burn has no representation of "the same graph, cut differently", which is why generating that alternative is real work rather than a flag.

**One level down, CubeCL does measure.** Its `LocalTuner` benchmarks candidate kernel implementations on a cache miss and reuses the winner. So the stack today is:

```
Burn      which operations should be fused?      →  static, shape-blind score
CubeCL    which kernel implements them?          →  real hardware measurement
```

Blaze pushes hardware adaptivity **up** into the plan level, where none currently exists.

### Configuration levers that already exist

Verified by tracing consumers, because two of the four do not bind on the GPU path:

| Knob | Consumed by | Binds on Metal/WGPU? |
|---|---|:--:|
| `beam_search.max_blocks` (default 5) | `burn-fusion/.../explorer.rs` | **yes** |
| `beam_search.max_explorations` | `burn-fusion/.../explorer.rs` | **yes** |
| `growth_patience` (default 32) | `burn-router/src/fusion.rs` | no — router only |
| `max_graph_size` | `burn-router/src/fusion.rs` | no — router only |

---

## Why nobody has done this, and why it might work anyway

**It has been done — ahead of time.** AutoTVM and Ansor generate candidates, measure them on real hardware, and keep the winner. This is mature, well-published work.

The reason it lives in a compile step rather than a running program is cost. Published AutoTVM figures put tuning at **$0.05 to $512.61 per model** depending on hardware, with compilation hundreds of times slower than the untuned path — hours to days of machine time. Nobody can pay that inside a live forward pass. That economics taught the field that runtime measurement is unaffordable.

**Fusion-plan choice inherited that reputation without deserving it:**

```
Ansor / AutoTVM search space          Blaze search space
──────────────────────────────        ─────────────────────────
loop tiling × unrolling ×             which operations group
vectorisation × thread binding        together
× cache placement × ...
                                      a 4-op chain → ~8 partitions
MILLIONS of schedules                 SINGLE DIGITS

one trial = compile + run a kernel    one trial = run a subgraph you
                                      were going to run anyway

total: hours to days                  total: milliseconds
```

A tiny tractable search space sits directly beside an enormous intractable one. The field reached for the big one, because that is where the big wins were, and the small one was tarred by association.

Add persistent caching — CubeCL already has the machinery — and the search is paid once ever rather than once per process. That asymmetry is the project's central justification.

**Honestly unverified:** we searched Burn's issue tracker for a prior attempt at plan-level measurement and found nothing either way. That is absence of evidence, not evidence of absence.

This line originally ended "ask in their Discord before building deeply", and **that step was deliberately dropped** rather than forgotten: it puts an async dependency on strangers directly on the critical path with no known latency, and the answer may never arrive. What replaced it is entirely under our own control and was run — `git log -S` over the fusion decision path, message greps, and closed-PR archaeology against a full clone. It found nothing either way, and Burn's squashed one-line commit bodies carry no reasoning, so this stays weak evidence rather than a clean negative. The residual risk — that maintainers tried plan-level measurement and rejected it for a reason that never reached the code — is simply accepted.

---

## The gate

```
v1   Does an alternative plan ever win?          ~2 days, throwaway rig    ← THE GATE
       │
       ├── no measurable gap  ──▶  STOP. Write up the negative result.
       │                           "The cost model is crude but adequate,
       │                            because CubeCL's kernel autotuning
       │                            absorbs the error underneath it."
       │
       └── gap found  ──▶  continue
              ↓
v2   Pick the winner at runtime, cache it under a guard      the actual system
              ↓
v3   Does the winner differ by device?                       the headline claim
       Apple picks P2, NVIDIA picks P3 — rent a GPU for an afternoon
```

**Outcome, 2026-08-23–25: v1 passed, v2 shipped, v3 is still open.** The gate found an intermediate partition that is the global optimum on attention — faster than fusing everything *and* faster than fusing nothing, at 7–17× the noise band, bit-identical. v2 followed the next day: the runtime planner now finds such plans on live training steps and verifies them. v3, the cross-device claim, is untouched — every number in this repository is Apple M5, and whether the winner *differs* by device is exactly as unproven as it was on day one.

**The accepted risk, stated plainly:** Blaze has no fallback. If v1 finds no gap, the project becomes a negative-result write-up rather than the system described here. This is a known and deliberately accepted bet, taken 2026-08-23. It is why the gate is two days rather than two months, and why it comes first.

A negative result is still a real finding with a mechanism — it would say something non-obvious about where adaptivity pays in a layered optimiser — but it is not the project as pitched.

---

## How the headroom gets measured

### Step 0 — force a different plan

Burn has no `use_plan(P2)` API. Four ways to produce one, in increasing cost:

| Method | Patch? | Gives you | Use it? |
|---|:--:|---|---|
| Disable fusion | no | the fully-unfused plan P0 | yes — free baseline |
| `beam_search.max_blocks` | no | less exploration → coarser plans | yes — crude second point |
| Sync points in model code | no | manual partition boundaries | smell test only — see below |
| ~20-line patch to the fuser | yes | pick plan index N via env var | **the real mechanism** |

The **sync-point trick**: forcing a readback between operations flushes Burn's stream so it cannot fuse across that point, letting you chop the graph from user code. Its flaw is that the sync itself costs time, so you measure *plan + sync overhead*. Fine for a first look, never for a published number.

The real mechanism is intercepting `find_best_optimization_index` to take an env-var-named index instead of the argmax. Roughly twenty lines, and it is also the first piece of the eventual integration rather than throwaway work.

### Step 1 — prove the plan actually changed

Before timing anything. Burn ships `FusionInspector` at `crates/burn-fusion/src/inspect.rs`, behind `#[cfg(feature = "test-util")]` — **reachable from an external crate by enabling that feature, no patch required**:

```rust
let inspector = FusionInspector::install(stream);
// ... run the model, then sync ...
let reports = inspector.drain();
// per report: which OperationIrs fused into each block, and which fuser won
```

Cross-check with **kernel dispatch count**, which is deterministic and noise-free. If your "different plan" issues the same number of kernels as the default, nothing changed and everything downstream is noise.

### Step 2 — measure the noise before measuring the difference

The most-skipped step, and the one that invalidates results. **Run the same plan against itself ~20 times and record the spread.**

```
plan P0 vs itself, 20 runs → 0.478, 0.491, 0.483, 0.502, 0.475 ...
                              spread: ±3.2%    ← THE NOISE BAND
```

Anything below the band is invisible to the instrument. A 2% improvement inside a 3.2% band is not a small win, it is an unmeasured one.

### Step 3 — the protocol

```
1. warm up        discard the first ~20 iterations (kernel compilation, cache fill)
2. INTERLEAVE     P0 P1 P2 P3  P0 P1 P2 P3  P0 P1 P2 P3 ...
                  NOT P0×100 then P1×100 — that measures the laptop cooling down
3. randomise      shuffle order each round so no plan sits in a fixed slot
4. repeat         ~100 rounds per plan
5. synchronise    GPU work is async; time around an explicit device sync or you
                  are timing how fast Rust can enqueue work, which is nothing
6. report         median and p95. Never the mean — one thermal spike ruins it
```

Interleaving is the important one: thermal throttling on a laptop otherwise punishes whichever plan runs last.

### Step 4 — the output

```
graph: matmul → bias → gelu → residual        shape [64, 512] f32, Metal

                    median     p95    dispatches   vs Burn's pick
  P0  unfused       0.481ms   0.52         6           +31%
  P1  [ab][cd]      0.402ms   0.43         3            +9%
  P2  [abc][d]      0.368ms   0.39         2          BURN PICKS THIS
  P3  [abcd]        0.351ms   0.38         1           −4.6%   ← beats it

  noise band ±1.8%  →  both gaps clear the band
```

Repeat across a grid of shapes and dtypes. The v1 verdict is one sentence:

> Across N graphs × M shapes on Apple M5, Burn's chosen plan was slower than the fastest legal alternative in **X%** of cells, median gap **Y%**, maximum **Z%**, against a measurement noise band of **±W%**.

### Workload

Deliberately boring. A plain MLP — `linear → relu → linear → relu → linear` — with random tensors and a fixed seed. **No dataset is needed**: what matters is shapes, not data. Widths deliberately straddle powers of two (6/7/8/9, 15/16/17, 31/32/33), because vectorisation and alignment assumptions change at those boundaries.

MNIST enters later, only for a demo loss curve a human recognises.

### Forward pass or training?

v1 measures a **microbenchmark, not a workload** — one subgraph, forward only, steady state. Training adds an optimiser, autograd bookkeeping, gradient allocation and data loading, all of which is variance that hides the signal.

**Known trap:** the backward pass emits its own operations into the same fusion stream, so a forward-only measurement covers roughly a third of a training step. Forward-only is a *screening* result, sufficient to justify continuing and never sufficient for the paper. (Reasoned from Burn's architecture, not yet verified in source.)

**Verified by measurement, 2026-08-24 — and it is worse than a caveat about magnitude.** Counting the merge boundaries the planner's own discovery window finds, forward-only against a real training step, the counts do not merely rise, they rise by an order of magnitude: `cnn 0 → 16`, `mlp 5 → 51`, `attention 5–8 → 99`. The CNN's rises **from zero**, so a graph offering no merge decision at all forward-only offers sixteen once the backward pass is in it. The consequence, measured across seven rounds in 2026-08-25: a forward-only verdict does not transfer to a training step even in its **sign**. All six forward-only no-fusion winners defect to another class under training, and training then produces its own no-fusion winner on a recurrent model the forward screens never flagged. The two class maps are kept deliberately separate — the sign flip is the finding, not a discrepancy to reconcile away.

```
v1      one subgraph, forward only, median of ~100        screening
v2      full training step: forward + backward + optim    realistic
final   time to reach a target loss, ≥5 seeds             end-to-end claim
```

### Accuracy is a control variable, not an outcome

Fusion changes *where intermediate values live*, not what is computed. A fused kernel may keep a value in a register instead of rounding it into memory, so outputs can differ by roughly 1e-6 relative in f32. That difference has no preferred direction — change the seed and it flips sign.

```
wall-clock to target accuracy  =  steps needed  ×  time per step
                                       ↑                 ↑
                                  Blaze does NOT     the only term
                                  touch this         Blaze attacks
```

So the loss curves for stock Burn and Blaze **must lie on top of each other** across matched seeds. If they diverge, that is a defect, not a discovery. Claiming Blaze improves model accuracy would be an error of understanding, and the project must never make it.

Two honest caveats. In **f16/bf16** a fused kernel that accumulates in registers genuinely avoids rounding that an unfused one pays, which could improve numerical stability — a possible secondary finding, needing many seeds, never a headline. And fusion lowers peak memory by removing intermediate buffers, which *could* fund a larger batch and thereby change training dynamics — but that is deliberately spending the saving, not fusion improving the model.

The headline stays: **same maths, same step count, less wall clock.**

---

## What v1 needs versus what the product needs

v1 is not a smaller version of the product. It is a different thing that shares two boxes:

| | v1 | product |
|---|:--:|:--:|
| force a specific plan | ✅ | ✅ |
| time it | ✅ | ✅ |
| enumerate candidates automatically | ❌ typed by hand, one graph | ✅ |
| legality checking | ❌ only tries plans Burn produced | ✅ |
| numerical validation | ❌ eyeballed once | ✅ |
| cache the winner | ❌ nothing persists | ✅ |
| cache keys / fingerprints | ❌ | ✅ |
| contracts and guards | ❌ | ✅ |
| bounded candidate search | ❌ the space is 4 items | ✅ |
| decide at runtime | ❌ forced from outside | ✅ |
| handle arbitrary graphs | ❌ one graph you chose | ✅ |

**v1 is offline, exhaustive and manual. The product is online, selective and automatic.** Those three words are where the engineering lives. v1 also need not be fast, general, or correct on inputs it never tried — dropping those three requirements removes most of the work.

---

## Design of the full system

### The candidate

For an operation graph, a candidate is a pair:

```
C = (fusion partition, kernel implementations)
```

and the objective is

```
C* = argmin  T(C, X, H)      over legal, numerically acceptable candidates
       C
```

where `X` is the concrete tensor workload, `H` the hardware, `T` measured execution time.

### Pipeline

```
operation graph
      ↓
generate bounded candidate set        beam search; Burn's own pick always included,
      ↓                               plus an unfused baseline
filter by static contract             reject candidates whose declared requirements
      ↓                               the workload cannot satisfy — before benchmarking
validate numerically                  compare against a conservative reference
      ↓
benchmark survivors on device         warm-up, sync, interleave, median
      ↓
select minimum-latency winner
      ↓
persist under a guard                 region fingerprint + shape class + layout +
                                      dtype + device + Burn/CubeCL/Blaze revisions
```

On a later run: look up → check the guard → execute if it passes, re-tune if it does not.

### Contracts

Each candidate declares what it needs to run correctly:

```rust
CandidateContract {
    dtype: F16,
    rhs_alignment: 16,
    channels_multiple: 8,
    contiguous: true,
    mutates_inputs: false,
}
```

This is the mechanism that lets a measured decision be *reused* safely, and it is the part of the design with the most external evidence behind it — see the sibling issue in [Related work in this workspace](#related-work-in-this-workspace).

### Numerical policy

Byte equality is the wrong bar, because different legal execution orders round differently. Policies, chosen per operation:

```
Exact
AbsoluteRelative { atol, rtol }
ULPBound { max_ulps }
NormalizedError { threshold }
ApplicationMetric { threshold }
```

### Benchmark modes

```
stock        normal Burn behaviour
blaze-cold   no cache: generate, validate, benchmark, select
blaze-warm   winner already persisted; guard check then execute
unfused      fusion disabled — lower bound
oracle       offline near-exhaustive search, to measure how close bounded search gets
```

### Cold-start economics

Runtime adaptation costs something, and the project must measure rather than hide it:

```
tuning cost      220 ms          (illustrative — real numbers come from experiments)
stock inference  8.4 ms
blaze inference  7.1 ms
saving           1.3 ms/run
break-even       220 / 1.3 ≈ 169 runs
```

Blaze should be valuable for model servers, repeated local inference, training, and long-running processes; less so for one-off command-line workloads. That boundary is a result, not an embarrassment.

---

## Repository layout

Directories are created when they hold something; empty scaffolding is not progress. Everything without a `(planned)` marker now exists — the three that keep theirs still hold nothing.

```
Blaze/
├─ README.md              this file
├─ CLAUDE.md              agent-facing state, decisions, traps, next actions
├─ .gitignore             written early so a Burn checkout can never be committed
├─ Cargo.toml             workspace root — excludes vendor/ AND blaze-baseline,
│                         which resolves `burn` from the other checkout and so
│                         carries its own lockfile
├─ burn.toml              Burn's runtime config, and the experiment's independent
│                         variable — the driver scripts rewrite it between runs
│
├─ crates/
│  ├─ blaze-core/            planner, candidate, contract, validator, cache, fingerprint.
│  │                         ZERO dependencies — it unit-tests with no GPU
│  ├─ blaze-burn/            the Burn adapter, the only crate that knows both sides
│  ├─ blaze-bench/           experiment runner, and the real training workloads
│  ├─ blaze-baseline/        the stock arm: the same workloads against PRISTINE Burn,
│  │                         so the patch itself can be priced
│  └─ blaze-gui/             the interactive simulator — no Burn dependencies at all
│
├─ design/                visual-design artefacts and the iteration record
├─ research/              dated external-evidence packets
├─ results/               raw measurement evidence, one dated directory per block,
│                         plus the all-runs rollup and the takeover claims
├─ data/                  GITIGNORED — datasets fetched by run-real-workloads.sh
│
├─ experiments/           (planned) one directory per experiment, inputs beside outputs
├─ visualisations/        (planned) plan graphs, timelines, heatmaps
├─ paper/                 (planned)
│
├─ patches/               TRACKED — the diff against pinned Burn
│  └─ burn.patch
├─ scripts/               setup-burn.sh, compare-patch-overhead.sh,
│                         compare-adaptive-against-stock.sh, measure-crossover.sh,
│                         run-real-workloads.sh, sweep-ops-per-kernel.sh and the
│                         screens — the measurement protocol's outer loop
│
└─ vendor/                GITIGNORED ENTIRELY
   ├─ burn-stock/            clean pinned Burn        — the baseline
   └─ burn-blaze/            same pin + patch applied — the treatment
```

### Why the Burn checkout is ignored but the patch is tracked

Cloning Burn into the repo and gitignoring it would leave your Burn modifications saved nowhere — not reproducible by anyone else, and lost with the disk.

```
the Burn checkout   a build artefact, like target/     → gitignored
the patch file      the real source of your changes    → tracked
```

Working loop:

```
1. edit vendor/burn-blaze/ freely — it is an ordinary git checkout
2. build and measure against it
3. when a change is good, regenerate the patch:
      cd vendor/burn-blaze && git diff <pinned-commit> HEAD > ../../patches/burn.patch
4. commit the patch to Blaze
```

### Why two Burn checkouts

A single modified checkout compared against itself-from-memory gives contaminated results: shared autotune caches, stale build artefacts, and no way to answer "was fusion on for that run?". Two directories make the baseline a real thing on disk that can be re-run at any time.

### How much lives in Blaze

Target roughly **75–85% Blaze, 15–25% Burn integration**. Blaze owns plan representation, ranking, benchmark orchestration, contracts, numerical validation, cache identity, guarded reuse, experiment metadata and results. Burn provides the operation graph, legal candidates, executable fused regions, tensor metadata and execution hooks.

Early prototypes may live directly inside `burn-fusion` / `burn-cubecl-fusion` while the real constraints are still being learned. That is expected, and extraction into `crates/` happens once the interfaces are visible — not before.

---

## Reproduction

```bash
git clone <blaze>
cd Blaze
./scripts/setup-burn.sh                        # clone both Burn checkouts at the pin, apply the patch
cargo build --release                          # the patched arm (blaze-bench + planner)
cargo build --release \
  --manifest-path crates/blaze-baseline/Cargo.toml   # the pristine stock arm
./scripts/compare-patch-overhead.sh            # branch 1: the patch is free when unused
./scripts/compare-adaptive-against-stock.sh    # branch 2: adaptive vs both stock settings
./scripts/measure-crossover.sh                 # the fee, the rate, and where they cross
./scripts/run-real-workloads.sh --full         # branch 4: the same fight on a REAL
                                               # training run with a backward pass —
                                               # the 27-run settle-then-window protocol
                                               # (--smoke for a 9-configuration check)
```

Branch 4 is the one that produces the class map in the status block at the top of this file, and it is the only arm that measures a training step rather than a forward pass. Its raw traces land in `results/`, one dated directory per measurement block; `results/takeover-claims.md` computes the crossover claims from the committed medians, showing its arithmetic.

A stranger reproducing the numbers on their own machine is the definition of done. If they cannot, this is a demo rather than a result.

---

## Scope boundaries

**Blaze is purely the adaptive kernel-fusion planner.**

Explicitly **not** in scope:

- **The upstream autotune cache-key bug.** Burn's autotune keys are lossy by design and can silently corrupt training. That is a real, separately-tracked piece of work with its own evidence and its own plan. It is a *different artefact with a different risk profile*, and folding it in here would contort Blaze's scope to manufacture a safety net. See [Related work](#related-work-in-this-workspace).
- **Any Burn pull request.** Blaze is a standalone research repository. Freedom to explore invasive plan search, experimental caching, unusual instrumentation and designs a maintainer would reasonably reject as too complex for production is the point. Upstream acceptance is not a success condition.
- **Beating XLA, TVM, or TensorRT.** Blaze applies an established technique to a framework that lacks it. It must never claim novelty of the technique itself.
- **Replacing Burn.** Burn is the experimental host runtime, not a competitor.

---

## Risks

| Risk | Mitigation |
|---|---|
| **Codebase archaeology** — weeks spent reading `burn-cubecl-fusion` before a first result | v1 is designed to need almost no codebase understanding: an env var, a feature flag, and a timer |
| **Version drift** — Burn recently shipped a fusion search-engine refactor and is actively in this code | Pin exact revisions; keep integration as a patch; move fast rather than thoroughly |
| **Measurement noise** — laptop thermals, async GPU execution | Measure the noise band first; interleave; randomise; median and p95; explicit device sync |
| **Contaminated measurements** — if fusion+autotune silently corrupts on Metal, benchmark numbers may be garbage | Confirm clean runs against an unbucketed oracle before trusting any v1 result |
| **Search explosion** — combinatorial partitions | Bounded beam search; Burn's own heuristic as the prior; always include stock and unfused |
| **Mutation and aliasing** — benchmarking candidates that write shared tensors | Restrict early work to inference-only pure regions |
| **Prior-art framing** — reviewers will name FusionStitching immediately | Position as applied measurement in a dynamic Rust runtime, never as a new technique |
| **The gate fails** | Accepted. Publish the negative result and stop |

---

## Prior art

Measurement-based selection over fusion plans is **not novel as a concept**, and the project must say so plainly.

| Work | What it does | Relation to Blaze |
|---|---|---|
| **FusionStitching** (Alibaba, 2020) | Beam search over fusion plans with a cost model; production-deployed | Closest prior art. Static graphs, ahead of time |
| **AutoTVM / Ansor** | Measure candidate *schedules* on real hardware | Same idea, different level, offline, expensive |
| **Welder, Apollo, DNNFusion, PCGC** | Fusion planning and partitioning in DL compilers | Static-graph compilers |
| **TensorRT** | Layer fusion + measured tactic selection at build time | Build-phase, closed, vendor-specific |
| **CubeCL `LocalTuner`** | Measures kernel implementations at runtime | *Inside the system Blaze extends* — the precedent that runtime measurement is affordable at this granularity |

The narrow, honest claim: **fusion-plan adaptation, measured at runtime, in a dynamic eager-mode Rust ML runtime, with explicit validity contracts and persistent guarded reuse.** Each ingredient exists somewhere; the combination and the setting do not.

---

## Related work in this workspace

- **CAP-234** — this project.
- **CAP-235** — Burn's lossy autotune cache key, tracked separately and deliberately out of scope here. It is the pivot target if this project's gate fails, and it is the source of the evidence that validity contracts are worth having at all.

---

## References

**Burn / CubeCL source** (read 2026-08-23 at `main`, then re-verified against the pins every number in this repository cites: `tracel-ai/burn` at `2c06be351006851d42fdb6df16b976f4a82d9747`, workspace version `0.22.0-pre.2`, and `tracel-ai/cubecl` at `48348968468e433235be3db6e7c344c34bc446c0` as pinned by Burn's own manifest. Machine: Apple M5, macOS 26.5.2, rustc 1.96.0. Paths below are relative to `crates/` inside the checkout.)

- `crates/burn-cubecl-fusion/src/engine/scoring.rs` — the fusion cost model
- `crates/burn-fusion/src/search/block.rs` — `find_best_optimization_index`
- `crates/burn-fusion/src/search/merging.rs` — block merge strategy
- `crates/burn-fusion/src/search/optimization/stream.rs` — `repair_order`, execution strategies
- `crates/burn-fusion/src/inspect.rs` — `FusionInspector`, feature `test-util`
- `crates/burn-std/src/config/fusion.rs` — `FusionConfig`, `BeamSearchConfig`
- `crates/burn-router/src/fusion.rs` — the router-path score
- `crates/cubecl-runtime/src/tune/util.rs` — `anchor`, autotune levels
- `crates/cubecl-runtime/src/tune/tune_cache.rs` — persistent autotune cache

**Papers**

- [FusionStitching: Boosting Memory Intensive Computations for Deep Learning Workloads](https://arxiv.org/abs/2009.10924)
- [TLP: A Deep Learning-based Cost Model for Tensor Program Tuning](https://arxiv.org/pdf/2211.03578) — source of the AutoTVM cost figures
- [awesome-tensor-compilers](https://github.com/merrymercy/awesome-tensor-compilers)

---

*Blaze is a research project. Its central claim was unproven by design, and the first experiment existed to find out whether it should continue — it did. As of 1.0.0 the claim is measured on one device across ten-plus architectures, with each fusion class witnessed under real training, and every win reported beside the cases where stock Burn is still the better choice. Whether the winning plan differs by **device** — v3, the headline claim — remains untested, and the write-up is the deliverable.*
