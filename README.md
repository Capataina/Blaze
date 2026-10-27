# Blaze: adaptive kernel fusion for Burn, which measures fusion plans on the real GPU instead of scoring them with a formula

> Let the hardware choose the fusion plan, and prove the choice still holds.

Blaze is a research system that answers one question with measurements rather than argument: when a deep-learning framework has several legal ways of grouping tensor operations into GPU kernels, is it better to try them on the actual machine than to pick one with a formula? It is built against [Burn](https://github.com/tracel-ai/burn) and its CubeCL GPU stack, in Rust, and evaluated on Apple Silicon through Metal. The answer is measured, and the written argument (a full class map of which architectures want which fusion behaviour under real training, with the losses reported beside the wins) is the deliverable, published as [the Blaze write-up on capataina.dev](https://capataina.dev/blaze/).

## Showcase: one architecture witnessing each fusion class under real training

```
intermediate   mixture-of-experts   13.2% faster than the BEST setting a stock
               (moe, MNIST)         user can choose: a plan stock Burn cannot
                                    express at any setting. Also attention@257
                                    (4.9% past best) and attention@258
no fusion      lstm_char            19.6% faster than the framework default,
               (Burn's own Lstm)    found by the planner live and verified
full fusion    everything else      the mlp family, cnn, contrastive, and the
                                    remaining attention shapes
```

Every one of those choices was made by the planner on live training steps, with a backward pass and an optimiser step, and checked for numerical equivalence after proving the two plans executed differently. The honest half travels with them: on `lstm_char`, a user who already knows to disable fusion measures 3.4% ahead of Blaze's settled rate, and that loss is stated rather than smoothed. All figures are from one machine (an Apple M5) at one pinned Burn revision.

`crates/blaze-gui` is an interactive explorer that races three training runs side by side (no fusion, full fusion, adaptive) as an arithmetic simulation over the measured rates, so the up-front cost and the takeover are visible: `cargo run -p blaze-gui --release`.

## Overview: the layer that decides how a computation runs on this machine

### What it is and is not: a planner over Burn's fusion, not a fusion engine

Blaze is not a fusion engine; Burn already has a good one. Blaze is the layer that decides *how* a computation runs on this specific machine, and keeps that decision only while it is still valid. Three responsibilities, and everything in the project is one of them:

| | | |
|---|---|---|
| **1. Generate** | What are the legal ways to run this operation graph? | Which operations group together into one kernel |
| **2. Measure** | Which is actually fastest on *this* device at *this* shape? | Not which one a formula predicts |
| **3. Guard** | Under exactly what conditions does that answer stay true? | Alignment, stride, dtype, layout, device, size |

It does not search neural architectures: the model is fixed, and Blaze only asks how its existing operations should be partitioned into kernels. Because it sees an operation graph rather than "a CNN" or "a transformer", it works on architectures that do not exist yet. It is also deliberately not a Burn pull request, not a replacement for Burn, and not a claim to beat XLA, TVM or TensorRT; it applies an established technique to a framework that lacks it and never claims novelty of the technique itself.

### Who it is for: people training on Burn, and readers who want the evidence

Anyone training on Burn who does not know whether fusion helps their model at their shape on their device, and would otherwise find out by running both settings. Above all it is written for the careful reader who wants a checkable answer to whether plan-level measurement pays, with every figure traceable to a committed run.

### Why it exists: Burn ranks fusion plans with a static score and never measures them

Burn decides which operations to fuse with a static scoring formula and does not compare plans at runtime at all; its only lever is fusion on or off. Measured here, the right answer is not guessable: on the forward-only bench the same MLP wants full fusion at width 1024 and loses 17 to 19% to it at width 1025, and under a backward pass the verdict at 1025 inverts again. Measurement-driven selection is famous for costing hours in ahead-of-time compilers; timing candidates on training steps that were going to happen anyway makes it a one-off fee instead.

## Features: what the planner does on a live training run

- **Enumerates the legal fusion partitions** of the graph in front of it, including intermediate partitions no Burn setting can express.
- **Times candidates on real training steps**, which update weights like any other step, so the only cost is the penalty of the slower candidates.
- **Culls hopeless candidates early by successive halving**, because the cost of finding out is set by the worst candidate, not the number of candidates.
- **Verifies the winner computes the same numbers** as the framework's own plan, after confirming the two actually executed differently, and abandons the choice permanently if they differ.
- **Re-checks its decision as the run drifts**, reopening selection when the settled rate drifts past its horizon or the shapes change.
- **Falls back to Burn's own plan on every failure path** (a candidate that will not build, a numerical rejection, an exhausted budget) and records why.
- **Reports what it chose** through `describe_choice()`, including saying in words when a choice is unverified.

## Behaviour: what Blaze promises a user

### Goals: never slower than what you had, never different numbers

- The settled speed is never worse than stock, because the framework's own choice is always among the candidates.
- A plan that changes a prediction is rejected however fast it is.
- The patch costs nothing when it is not switched on.

### Behaviours: what happens over a run

```
your steps 0..N     each stretch runs under a different candidate partition.
                    These are REAL steps, so the only cost is the penalty of
                    the suboptimal ones
step N              the winner is locked in and verified against the
                    framework's plan with your probe
periodically        the winner is re-checked against the runner-up, backing off
                    exponentially; a reshape or dtype change re-opens selection
```

On a 6,000-step run the planner settled at step 691, reopened at 5,691 as its drift horizon passed, re-settled at 5,996 and re-verified itself without intervention.

### Guarantees and limits: where the claim stops

- **The claim is total training time, not per-step latency.** Selection is paid once and the saving on every step after, so the two break even at `N* = selection ÷ (slow_step − fast_step)`; below it adaptive is behind, above it the gap widens without limit. Under real training selection costs minutes, not seconds, because the backward pass triples the step and multiplies the merge boundaries to search.
- **For short jobs, do not tune at all.** For a two-minute run no fusion setting is worth thinking about.
- **The runtime path verifies only the winner**, using a probe your application supplies; the offline bench fingerprints every candidate. With no probe you still get selection, reported as unverified.
- **The rejection branch has never fired on hardware**, because no measured plan has diverged.
- **The guard layer is built in `blaze-core` and not wired into the live path.** What ships is a drift detector that re-checks periodically without knowing why it should.
- **Single device, single revision.** Whether the winning plan differs by device, the strongest possible version of the result, was never measured.
- **Long-horizon figures are arithmetic.** Savings per long run and minutes to takeover are derived from measured per-step rates; no long run was executed.

## Getting started: build against the patched Burn and add one line

### Requirements: macOS on Apple Silicon, Rust, git

An Apple Silicon Mac (Metal), a recent stable Rust toolchain, and git. Burn is pinned to `tracel-ai/burn@2c06be35` (workspace `0.22.0-pre.2`), with CubeCL at the revision Burn's own manifest pins.

### Install: reproduce both Burn checkouts from the tracked patch

```bash
git clone https://github.com/Capataina/Blaze
cd Blaze
./scripts/setup-burn.sh
```

Success is two trees under `vendor/`: `burn-stock`, pristine, which exists only so the patch can be priced, and `burn-blaze`, the pin with `patches/burn.patch` applied, which is the one you build against.

### Quick start: opt in with one line and one call

Point your project at the patched Burn and the adapter:

```toml
[dependencies]
burn       = { path = "vendor/burn-blaze/crates/burn", features = ["metal"] }
blaze-burn = { path = "crates/blaze-burn" }
```

Ask for adaptive planning in `burn.toml` in your working directory:

```toml
[fusion]
planner = "adaptive"
```

Engage it once at startup; everything after is your ordinary training loop:

```rust
fn main() {
    blaze_burn::engage_if_configured();   // no-op unless burn.toml asks for it
    // ... your device, model and training loop, unchanged ...
}
```

Leave the line out, or set `planner = "static"`, and you get stock Burn exactly.

### Usage: inspecting the choice and reproducing the evidence

```rust
if let Some(choice) = blaze_burn::drive_selection_on_live_steps::describe_choice() {
    println!("blaze: {choice}");   // e.g. "chose intermediate — [0 1 2][3 4 5]"
}
```

To reproduce the published numbers:

```bash
cargo build --release                                             # the patched arm
cargo build --release --manifest-path crates/blaze-baseline/Cargo.toml   # the stock arm
./scripts/compare-patch-overhead.sh          # the patch is free when unused
./scripts/compare-adaptive-against-stock.sh  # adaptive against both stock settings
./scripts/measure-crossover.sh               # the fee, the rate, and where they cross
./scripts/run-real-workloads.sh --full       # the class map under real training
                                             # (--smoke, the default, runs every architecture once per arm)
```

Raw traces land in `results/`, one dated directory per measurement block; `results/all-runs-rollup.csv` collects every run and `results/takeover-claims.md` computes the crossover claims from the committed medians, showing its arithmetic. A stranger reproducing the numbers on their own machine is the definition of done.

## How it works: a framework-free planner, a tiny adapter, and a bench

### Architecture: three separable pieces and the evidence beside them

```
   your training loop
          │  (unchanged)
          ▼
   patched Burn (vendor/burn-blaze) ── one call site ──▶ blaze-burn  (adapter: a trait,
          │                                               │          a registration point)
          │                                               ▼
          │                                          blaze-core   (planner: enumerate,
          │                                               │        confirm-different, time,
          │                                               │        cull, verify, settle,
          │                                               │        re-check; ZERO deps)
          ▼                                               │
   Metal GPU  ◀── runs the chosen partition ──────────────┘

   blaze-bench     the same experiments under laboratory conditions
   blaze-baseline  the same workloads against pristine Burn, to price the patch
   results/        every run, its raw output, and the claims derived from it
```

| crate | owns |
|---|---|
| `blaze-core` | The whole decision procedure, plus candidate, contract, validator, cache and fingerprint types. No dependencies at all, so all of it unit-tests without a GPU |
| `blaze-burn` | The adapter, the only crate that knows both Burn and Blaze; deliberately tiny, because the patch is reapplied against a fast-moving upstream and a small patch rots slowly |
| `blaze-bench` | The experiment runner and the real training workloads |
| `blaze-baseline` | The stock arm, resolving `burn` from the pristine checkout with its own lockfile |
| `blaze-gui` | The interactive explorer, an arithmetic simulator with no Burn dependency, frozen as a reference implementation |

**The stack, and what each choice beat:**

- **Burn at its development tip, pinned to one revision**, over its released versions, because the premise was verified by reading the development branch's source and the fusion engine had recently been reshaped; the cost (the patch rots, every figure is scoped to its revision) is accepted and named.
- **Two vendored checkouts, pristine and patched**, over one, because the single checkout was patched by accident and contaminated the only baseline. A control that shares a build with the thing it controls is not a control.
- **A small patch over a deeper fork**, because a larger fork rots faster and blows open the candidate space, destroying the bounded fee.
- **Arithmetic simulation in the explorer** over live GPU replay, because an illustration must never compete for the device the project exists to measure.

### Key concepts: the vocabulary of fusion planning

- **Partition / plan**: one legal grouping of a graph's operations into kernels. The endpoints are full fusion and no fusion; anything between is an **intermediate**.
- **Fusion class**: which kind of plan an architecture wants under real training: full, none, or intermediate.
- **Selection fee**: the one-off cost of finding the winner, paid in slower training steps.
- **Crossover (`N*`)**: the number of steps after which the fee has been repaid.
- **Equivalence gate**: the check that the winning plan computes the same numbers as the framework's own.
- **Noise band**: the run-to-run variation measured before any comparison; a difference under roughly 2% is unmeasured until reproduced separately.

### Invariants: what is always true of the measurements

- No comparison is made before the noise band is established.
- Two plans are confirmed to have executed differently before their numbers or their times are compared.
- Every figure cites the pinned Burn and CubeCL revisions and the machine.
- Every published number is traceable to a committed raw run.
- A figure derived by arithmetic is labelled as derived.

## Project layout: the crates, the evidence and the scripts

```
Blaze/
├── crates/
│   ├── blaze-core/       the planner, with no dependencies
│   ├── blaze-burn/       the Burn adapter
│   ├── blaze-bench/      the experiment runner and real workloads
│   ├── blaze-baseline/   the stock arm against pristine Burn
│   └── blaze-gui/        the interactive explorer (frozen)
├── patches/burn.patch    the tracked diff against pinned Burn
├── scripts/              setup and the measurement protocol's outer loop
├── results/              raw evidence, one dated directory per block, plus the rollup
├── research/             dated external-evidence packets on fusion policy
├── design/               the explorer's visual-design record
├── burn.toml             Burn's runtime config, and the experiment's independent variable
└── vendor/               gitignored: burn-stock and burn-blaze, rebuilt by setup-burn.sh
```

Each folder's `CLAUDE.md` holds its depth.

## Development: tests, verification and the patch loop

```bash
just test      # the workspace suite, summarised as a count
just verify    # the full verification recipe
```

Success is a green count with exit code 0. `blaze-core` tests need no GPU. To change Burn, edit `vendor/burn-blaze/` as an ordinary checkout, build and measure against it, then regenerate the tracked patch with `cd vendor/burn-blaze && git diff <pinned-commit> HEAD > ../../patches/burn.patch` and commit the patch.

## Direction: finished, with one claim deliberately left unbought

The research question is answered within its stated scope and the project is complete. The one result that would make it materially stronger, that two different GPU vendors pick different winning plans for the same graph, needs hardware this project never had. Open work is tracked privately.

## Related work and acknowledgements: measurement-based selection is not new, and Blaze says so

| work | what it does | relation to Blaze |
|---|---|---|
| FusionStitching (Alibaba, 2020) | Beam search over fusion plans with a cost model; production-deployed | Closest prior art; static graphs, ahead of time |
| AutoTVM / Ansor | Measure candidate schedules on real hardware | The same idea at a different level, offline and expensive |
| Welder, Apollo, DNNFusion, PCGC | Fusion planning and partitioning in DL compilers | Static-graph compilers |
| TensorRT | Layer fusion and measured tactic selection at build time | Build-phase, closed, vendor-specific |
| CubeCL `LocalTuner` | Measures kernel implementations at runtime | Inside the system Blaze extends: the precedent that runtime measurement is affordable at this granularity |

The narrow claim: fusion-plan adaptation, measured at runtime, in a dynamic eager-mode Rust ML runtime, with explicit validity contracts. Each ingredient exists somewhere; the combination and the setting do not. Burn and CubeCL are by [Tracel AI](https://github.com/tracel-ai). Papers: [FusionStitching](https://arxiv.org/abs/2009.10924), [TLP](https://arxiv.org/abs/2211.03578), and the [awesome-tensor-compilers](https://github.com/merrymercy/awesome-tensor-compilers) index.

## License: none granted

The repository is private and no licence is granted. Burn and CubeCL keep their own licences, and `patches/burn.patch` is a diff against Burn's source.
