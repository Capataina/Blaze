# blaze-burn — the adapter, and the crate where every defect has lived

This is the only crate that knows both sides. `blaze-core` speaks candidates, samples and contracts and depends on nothing at all; the vendored Burn speaks veto masks, merge callbacks and a sync hook. Everything that must actually touch Burn lives here, and nothing else does.

**The defining fact about this folder, and the first thing a stranger should know: every defect this project has found in its selection path was on this side of the seam.** The runtime planner spent weeks unable to see a 4.22% win that the bench resolves on the same workload at 5.3× signal-to-noise. That was written down as an inherent limitation of riding on live steps. It was not. It was six specific defects in *this crate's observation of Burn* — when the recorder is armed, when the clock starts, what the gate compares against, how the space is enumerated — and `blaze-core` was explicitly exonerated in the same change: the bench drives core's own protocol to the 4.22% result and core's 23 unit tests pass (`5f62693`, opening paragraph).

That is the argument for the seam. Core is pure and testable with no GPU present, so when a number is wrong the search starts here.

---

## The map

```
crates/blaze-burn/
├─ CLAUDE.md      this file — the boundary, the selection protocol, the traps
├─ Cargo.toml     three dependencies and a comment explaining the arrow: blaze-core,
│                 plus burn-fusion and burn-std by path into vendor/burn-blaze.
│                 Burn takes NO dependency back — it defines a hook and an empty
│                 slot, and this crate fills it at startup
└─ src/
   ├─ lib.rs                            87 lines. The whole public surface:
   │                                    `adaptive_requested()` reads the config,
   │                                    `engage_if_configured()` installs the planner
   │                                    and returns whether it engaged, the worked
   │                                    example of supplying a verification probe, and
   │                                    the module doc stating the promise — adaptive
   │                                    mode never breaks a training run
   └─ drive_selection_on_live_steps.rs  1645 lines. The entire runtime planner: the
                                        state machine, the tuning constants and the
                                        measured reason for each, the pilot cull, the
                                        standard-error gate, the greedy rounds, the
                                        equivalence gate, the `install()` that arms
                                        the merge recorder and registers the sync
                                        hook, and 18 unit tests
```

Two files, and one of them is 94% of the crate. That is a recorded split candidate whose case strengthened considerably on 2026-08-24 — the file nearly doubled — see *Planned work*, and note it is code, so it is a plan and not an edit.

---

## The boundary against blaze-core, stated exactly

| | `blaze-core` | `blaze-burn` |
|---|---|---|
| depends on | nothing — `[dependencies]` is empty | `blaze-core`, `burn-fusion`, `burn-std` |
| knows about | candidates, samples, drift, contracts | veto masks, merge positions, the sync hook, `burn.toml` |
| testable | yes, with no GPU, against a fake runner | no — it exists to touch a real device |
| supplies | `enumerate_forward_round`, `Candidate`, `PlanControl`, `DriftTracker` | the state machine that calls them and the Burn calls that apply them |

Concretely, this crate imports exactly four things from core (`drive_selection_on_live_steps.rs:76-79`): `enumerate_forward_round`, `Candidate`, `PlanControl` and `DriftTracker`. Everything else in the file is either statistics computed inline or a call into `burn_fusion::blaze_plan_control`.

The arrow never reverses. The vendored Burn holds no path dependency on any Blaze crate — it defines the hook and this crate fills it — which is what keeps `patches/burn.patch` small enough to survive Burn's refactors and reproducible against a fresh pristine clone (`Cargo.toml:6-14`, and `crates/CLAUDE.md` owns the workspace-wide version of this argument).

---

## Current state — 2026-08-25

**Frozen at 1.0.0 with the rest of the workspace** (`6f1cffa`). The adapter's own open task is unchanged by that and is stated below: selection still times candidates without first proving they differ.

**The table below is the FORWARD-ONLY record, and a backward pass moves every answer in it.** It is kept because it is what this crate's four original workloads do, and because the settle steps are facts about the adapter. Under real training (`12311d9`, `290c968`, `996b422`) the live planner found intermediates on attention and `moe` and no fusion on Burn's own `lstm_char`, while mlp1025's no-fusion win — right there in the table — does **not** survive autodiff. The root `CLAUDE.md` and `crates/blaze-bench/CLAUDE.md` keep the forward-only matrix and the training-regime class map deliberately apart, because the sign flip between them is the finding rather than a discrepancy to reconcile.

**The live path selects an intermediate partition for the first time.** All six defects fixed, landed in `5f62693`. Verified behaviour of the final binary on all four workloads:

```
workload    what the live planner settles on              settle step
──────────────────────────────────────────────────────────────────────
attention   THE INTERMEDIATE — [0 1 2 3][4 5 6 7 8]           ~446
mlp1025     no fusion (the unfused endpoint)                   121
chain       keeps Burn's plan, sub-second fee                    —
cnn         keeps Burn's plan, sub-second fee                    —
```

Attention: 75.80 s against stock-full's 78.51 at N=1800, −3.5% with the *entire* selection fee charged, reproduced across three runs of evolving builds (76.33, 76.68, 75.80). At N=1200 on the final binary it beats stock's *best* setting — the lucky correct guess — by 1.5%, which is the first outright win against a user who was handed the answer for free (`65f1b00`).

mlp1025 settling moved from step 511 to step 121 for the same winner once sequential testing landed.

**The root `CLAUDE.md` is canonical for every result number**, including the full N=1200 three-arm table. The figures above are here only because they are facts about this crate's behaviour; do not maintain a second copy of the table.

```
adapter runs                 ██████████  yes, since 9ab838d
patch measured free          ██████████  0.00%/0.01% overhead, 9ab838d
hook times execution         ██████████  moved to sync, a524711
in-process plan switching    ██████████  generation counter, d606c7d
finds the intermediate       ██████████  5f62693 — the sensitivity gap is closed
fingerprints its winner      ██████████  DONE 2026-08-24 — the equivalence gate,
                                         with distinctness OBSERVED rather than
                                         assumed. Live: bit-identical, plans seen
                                         to execute differently, 4 settles
confirms candidates differ   ░░░░░░░░░░  NOT DONE, and it is a different gate:
  BEFORE TIMING them                     selection still times candidates without
                                         proving they differ. See Planned work 5
```

---

## Operating manual

**Engaging selection is one line of configuration and one call.** No model code, no device constructor, no training-loop change:

```toml
# burn.toml, read from the working directory
[fusion]
planner = "adaptive"
```

```rust
blaze_burn::engage_if_configured();   // once, at startup
```

`engage_if_configured()` returns whether it engaged, and is safe and cheap to call unconditionally — without `planner = "adaptive"` it is a no-op (`lib.rs:55-60`). The config path is `config().fusion().planner.is_adaptive()`, backed by `PlannerMode::Adaptive` in `vendor/burn-blaze/crates/burn-std/src/config/fusion.rs:78-83`. Burn's config is a process-global singleton, so this is read once and never changes within a process.

**Inspection, for a caller that wants to log what happened:** `blaze_burn::drive_selection_on_live_steps::status()` returns the current `PlannerStatus`, `discovered_boundary_count()` returns how many distinct merge boundaries discovery found (`None` until it has finished, because a count read during `Discovering` or `Warming` is a count of whatever happened to have executed — the exact mistake that once had the planner enumerate boundaries `{2,3}` of eight), and `describe_choice()` returns a one-line human string — `"chose … [0 1 2 3][4 5 6 7 8] · equivalence verified, bit-identical"`, `"kept the framework's plan — nothing beat it past the noise band"`, or `"fell back to the framework's plan — <reason>"`.

**Verification is one optional call, and it is the difference between "faster" and "faster and correct".** Poll after each synchronisation and hand in a probe when it fires:

```rust
use blaze_burn::drive_selection_on_live_steps as planner;

if planner::settled_choice_needs_verification() {
    let mut probe = || {
        let (values, row_len) = my_model.forward_and_read();
        blaze_core::OutputFingerprint::of(&values, row_len)
    };
    planner::verify_settled_choice(&mut probe);
}
```

Three things about that shape are load-bearing rather than stylistic. **Poll every step rather than checking once** — a drift-triggered re-selection settles again and reopens the flag, so polling is what makes re-verification free. **Call it after the step's own sync**, so the chosen plan is fully in force and nothing is in flight. And **the probe must not be cheap-but-wrong**: it has to run the computation whose output the application actually cares about, because the gate can only compare what the probe returns. `blaze-bench`'s `observe_adaptive_runtime` is the worked consumer.

The cost is two extra forward passes, once per settle, and the bench charges them to its own wall clock deliberately — a correctness check the timing pretends not to have paid for is not an honest number.

**This crate reads no environment variables at all.** Verified by grep: there is no `env::var` and no `BLAZE_` string anywhere in `src/`. The `BLAZE_*` variables belong to the Burn-side patch and are read inside `vendor/burn-blaze/crates/burn-fusion/src/blaze_plan_control.rs`:

```
BLAZE_LOG_MERGES          print every accepted merge and its boundary position.
                          The instrument that proved defect 3 below — it is how
                          "the recorder caught boundaries {2,3} of 8" was measured
BLAZE_VETO_MASK           force a partition by bitmask, for the bench and manual runs
BLAZE_VETO_BOUNDARIES     the same, named rather than packed
BLAZE_VETO_STRIDE/_PHASE  the retired stride veto — kept, known to be a dud, see the
                          root CLAUDE.md's trap entry on guessing where cuts are
BLAZE_MAX_OPS_PER_KERNEL  the second control axis: close a fuser after N accepted ops
BLAZE_MERGE               merge-path control
```

The adaptive planner does not use any of them. It calls the same controls through the Rust API — `set_veto_mask`, `set_fusion_disabled`, `bump_plan_generation`, `start_recording_merges`, `take_recorded_merges`, `register_plan_hook`. **A run with `planner = "adaptive"` and a `BLAZE_VETO_MASK` set is a run where two things are fighting over the same mask**; do not do it.

### The hook fires at `sync`, and that is the unit of everything here

`register_plan_hook` is called from `FusionBackend::sync`. Sync blocks until the device is finished, and virtually every training loop synchronises once per step, so **every count in this crate is in steps**. This was not always true and the correction cost a thrown-out result — see trap 1.

The hook is re-entrancy guarded on the Burn side (`blaze_plan_control.rs:374-387`, a thread-local `IN_HOOK` cell), because the hook drives a planner that issues tensor operations that dispatch strategies that would fire the hook again. An unguarded version looks perfectly healthy in every test that does not enable adaptive mode.

---

## The selection protocol

```
   install()                                  ← recorder armed HERE, before any
      │                                         execution exists (trap 3)
      ▼
 ┌──────────────┐
 │ DISCOVERING  │  exactly one hook firing, to seed the interval clock.
 └──────┬───────┘  No veto applied. Burn runs its own plan.
        ▼
 ┌──────────────┐  no comparison happens here, by design.
 │   WARMING    │  Wait until two consecutive 8-step windows agree
 │              │  within 10%, capped at 300 steps. The window
 │              │  doubles as the discovery window: every merge Burn
 └──────┬───────┘  accepts while we watch becomes the candidate space.
        │
        │  take_recorded_merges() → boundaries → enumerate_forward_round()
        │  ALWAYS greedy rounds, NEVER exhaustive: reference + each single
        │  addition + (round 1 only) the unfused endpoint.
        │  < 2 candidates ⇒ fall back, "no alternative partitions exist"
        ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │ SAMPLING                                                         │
 │                                                                  │
 │  pass 0 — THE PILOT      5 steps each (2 discarded after the     │
 │      │                   switch + 3 usable). Rotate every        │
 │      │                   candidate, then CULL: drop anything     │
 │      │                   >50% behind the running best. The       │
 │      │                   baseline is never dropped.              │
 │      ▼                                                           │
 │  passes 1..3 — FULL      10 steps each per candidate, rotated.   │
 │      │                   At EVERY pass boundary, an early        │
 │      │                   decision check: 5σ AND unanimity        │
 │      │                   across completed passes ⇒ settle now.   │
 │      ▼                                                           │
 │  final look              3σ AND majority-of-passes ⇒ winner.     │
 │      │                   Between 1σ and 3σ ⇒ FINALIST ROUND:     │
 │      │                   drop everyone but the baseline and the  │
 │      │                   marginal candidate, double the pass     │
 │      │                   budget, keep sampling. Runs once.       │
 │      ▼                                                           │
 │  winner is a cut set and cuts remain ⇒ it seeds the NEXT GREEDY  │
 │  ROUND: pass resets to 0, samples cleared, rotation restarts.    │
 │  Selection ends when the reference holds, when the winner is     │
 │  the unfused endpoint, or when no cuts remain.                   │
 └──────┬───────────────────────────────────────────────────────────┘
        ▼
 ┌──────────────┐  winner applied and locked. DriftTracker(5_000):
 │   SETTLED    │  after 5,000 more steps, re-open the FULL space
 └──────────────┘  (including previously dropped candidates) and
        │          re-select. A stable workload converges on paying
        │          nothing.
        ▼
 ┌──────────────┐  every failure route ends here: bad candidate index,
 │  FELL BACK   │  baseline collected no samples, every candidate
 └──────────────┘  dropped, a poisoned lock from a panicked hook.
                   Mask cleared, fusion re-enabled, generation bumped,
                   reason recorded. NEVER fatal.
```

### The gate arithmetic, and why it changed

This is the single most consequential piece of reasoning in the crate, so it is written out rather than referenced.

```
THE OLD GATE   a win had to beat half the p5–p95 spread of RAW per-step
               intervals.

THE ERROR      the decision does not compare individual steps. It compares
               MEANS of ~30 intervals. The uncertainty of a mean is the
               STANDARD ERROR — σ/√n — which at n≈30 is about 5x tighter
               than the raw spread.

               So a 4.2% real difference could never clear the raw band,
               while the mean it moved was resolvable all along. That, and
               nothing about riding on live steps, was the sensitivity gap.

THE NEW GATE   -Δ% > 3 × SE(difference)%
               where SE(diff) = sqrt(se_candidate² + se_baseline²) / mean_baseline

               3σ, not 2σ, because up to 2ⁿ candidates are tested against
               the baseline at once. Multiple comparisons make a phantom
               winner per run a statistical guarantee at looser thresholds.

PLUS           majority-of-passes agreement. Passes are ROTATED, so thermal
               drift is shared WITHIN a pass and a per-pass comparison
               cancels it — the same protection the bench buys by
               interleaving. Early looks demand unanimity instead.

PLUS           the finalist round for 1σ–3σ: resolve the marginal case with
               more data rather than guessing it either way.
```

A related and easily-missed decision: **the gate uses the MEAN, where the bench uses the median.** Both are right for their instrument. The bench times a controlled unit, where a median is the correct defence against a thermal spike. Here the samples are intervals between hook firings, and a median of those measures typical *interval latency*, which barely moves when total throughput shifts a few percent — measured, the planner could not see attention's 4.22% at all with a median (`drive_selection_on_live_steps.rs:505-522`).

### The constants, and the measurement behind each

| Constant | Value | Why that value |
|---|---|---|
| `EXECUTIONS_PER_CANDIDATE` | 10 | steps, since the hook fires at sync. Same sample size the bench uses |
| `SAMPLING_PASSES` | 3 | full rotations after the pilot; doubled for a finalist round |
| `PILOT_EXECUTIONS` | 5 | `SETTLE_AFTER_SWITCH + 3` — three usable samples, enough to resolve a 12× gap and nowhere near enough for 2%. That division of labour is intentional |
| `DROP_IF_BEHIND_PCT` | 50.0 | deliberately enormous — see trap 4 |
| `DECIDE_SIGMA` | 3.0 | multiple comparisons across ~2ⁿ candidates |
| `EXPLORE_SIGMA` | 1.0 | the floor of the finalist band |
| `EARLY_DECIDE_SIGMA` | 5.0 | the sequential-testing guard — see trap 5 |
| `WARMUP_WINDOW` / `_TOLERANCE_PCT` / `_MAX_STEPS` | 8 / 10.0 / 300 | see trap 2 |
| `SETTLE_AFTER_SWITCH` | 2 | a plan switch forces re-exploration; charging it to the incoming candidate systematically penalises whichever plan ran first |
| drift interval | 2_000 pre-settle, 5_000 after | steps between re-checks |

---

## Traps — every one of these was paid for

These are not cautions. Each is a measured failure that produced a **confident, plausible, wrong** result rather than an error, which is what makes them worth the space.

**1. Timing enqueues instead of execution.** The hook originally fired after each *dispatched strategy*. Dispatching is asynchronous — the host enqueues and moves on — so those intervals measured the enqueue rate and host scheduling noise, not GPU time. No sample count and no estimator recovers a quantity that is not in the data. The hook moved to `FusionBackend::sync`, which blocks until the device is finished and is the closest thing Burn has to a step boundary. **Branch 2's first result was thrown out entirely.** It had reported Blaze winning attention by 77.8% (18.068 s vs 4.008 s), which the arithmetic gave away immediately: 18.068 s over 400 steps is 45 ms per step against a known ~8.6 ms forward pass. The stock arm ran five forward passes per step and the adaptive loop ran one — 1 − 1/5 = 80%. Two separate binaries against two Burn checkouts cannot share a constant, so nothing catches it at compile time, and it presents as a spectacular success rather than an error. The comparison script now flags any gap beyond 2.5×. (`a524711`)

Two constants moved with the hook, both wrong in the same direction: a per-candidate window of 12 *dispatches* measured each candidate over a sixth of one step of a four-block attention graph (~70 dispatches per step), and the drift threshold of 2,000 dispatches re-opened selection every 29 steps of a 300-step run.

**2. The pilot compared cold candidates against warm ones.** Sampling began at step ~3, which charges kernel compilation and autotune to whichever candidates happen to rotate first. The 50% cull then read that cold-start inflation as *hopelessness* and killed most of a 33-candidate space — **including the known winner**. The tell was arithmetic: selection settled at step 73 on a space whose pilot alone needs 165 steps. Hence the `Warming` state, which blocks all comparison until two consecutive 8-step windows agree within 10%. Candidates must be compared under the same conditions, and the first ~100 steps of a process are not the same conditions. (`5f62693`; `drive_selection_on_live_steps.rs:154-173`)

**3. Discovery itself was blind — the subtlest of the six.** The merge recorder was armed on the first hook firing. But the hook fires at *sync*, after step 1 has already executed, while Burn's main exploration — where nearly every merge is accepted — happens **during step 1**. Proven with `BLAZE_LOG_MERGES`: the old 4-step window caught boundaries `{2,3}` of `{1..8}`, so the planner enumerated a 2-candidate space that never contained the winner, and *"kept the framework's plan"* was the only verdict reachable. The recorder is now armed in `install()`, before any execution exists, and records through the whole warm-up (`drive_selection_on_live_steps.rs:721-726`).

The lesson generalises past this project: **a planner that cannot see the decision points cannot choose between them, and it does not fail loudly — it produces a confident, plausible, wrong verdict.** Every symptom pointed at the estimator. The estimator was fine.

**4. Selection cost is a property of the worst candidate, not of the workload.** The elementwise chain's unfused endpoint runs 12× slower than fused (41 ms vs 3.4 ms per step). Giving it the same 30-step window as everything else cost **1.23 s of a 1.30 s total gap** against stock — the fee was almost entirely one candidate nobody needed to keep measuring. Hence the pilot cull. Measured after: the chain's branch-2 gap fell 95.2% → 27.9%, cnn 8.8% → 2.1%, and mlp1025 correctly dropped nothing, its alternatives sitting ~22% behind and under the cutoff.

**Why the 50% threshold is deliberately enormous, and must stay that way.** Three candidate "wins" in this project's history — 1.81%, 1.55% and 1.20% — evaporated on reproduction. A drop rule anywhere near single digits therefore risks the exactly symmetric error: killing a real winner for being slightly behind on three noisy samples. Nothing worth keeping is 50% behind; the chain's dud is 1100% behind. Anyone tempted to tighten this is re-running a decision that has already been made against measurements.

**5. The mirror-image defect — fixing discovery broke termination.** Once discovery saw the real boundaries the space widened, and mlp1025's 19% winner had to wait through every pass of it. **A 400-step run ended before selection did.** Hence the decision check at every pass boundary: sequential testing, with the classic guard that early looks pay a stricter bar (5σ and unanimity across completed passes) than the final look (3σ and majority). A 19% effect proves itself in one pass; a 4% effect fails the early bar and correctly keeps sampling. Measured: mlp settling moved from step 511 to step 121, same winner.

**6. Exhaustive enumeration is exponential and the runtime cannot pay it.** Full-window discovery then found 8 boundaries on attention — 2⁸ candidates, with selection still running at step 3,000. Even at five boundaries exhaustive costs 33 candidates where greedy forward rounds cost seven, and at zero or one boundary the two construct *identical* sets, so nothing is lost on small graphs. The runtime now always runs rounds; `enumerate_forward_round` lives in `blaze-core`. **The accepted miss is stated rather than hidden: a pair of cuts that only wins together is invisible to greedy rounds.** The bench's exhaustive space remains the instrument for that, and every winning set measured so far is built from individually-winning cuts.

**7. Plans could not be switched inside a process, and the failure was silent.** Before `d606c7d`, four alternating phases flipping the veto mask measured 42.976, 42.922, 43.002, 43.311 ms for two plans known to differ by 4% across processes. Burn explores a graph once, caches the plan, and never reconsults the mask. A generation counter fixed it, and the fix was verified three ways — in-process gap −3.66% matching the cross-process −3.82%, absolute values within 0.2% of the cross-process medians, and accepted merges rising 21 → 51 to confirm re-exploration in every phase. That third check is the one that mattered: **this project has produced three controls that ran clean while changing nothing** (the stride veto, `max_blocks = 1` on the small MLP, and this mask flip). Timing agreement is necessary and has never been sufficient.

---

## Key findings

**The reversal, narrated, because a limitation accepted as inherent stops being investigated.** For weeks the runtime path's insensitivity relative to the bench was recorded as *inherent* — the bench applies a candidate, warms up, times a controlled unit and interleaves rounds, while the runtime rides on executions it neither initiated nor bounded, so its samples include whatever else the application did and the band swallows the difference (`9ab838d`, and the same conclusion restated in `a524711`: *"that is not a threshold to tweak"*). Three consequences were drawn from it and written into the module: classification for the write-up uses the bench, the runtime is conservative by construction, and closing the gap needs a notion of a step boundary Burn does not have.

Two of those three survive. The third was wrong. There were six defects, each with a fingerprint, and once they were fixed the live path found the intermediate. **The pattern worth carrying: "this is a limitation of the approach" and "there are six bugs I have not found yet" produce identical evidence, and only one of them is worth acting on.** What made the difference was refusing to accept a plausible-looking result — each defect was found by asking why a specific number was the value it was, not by reasoning about the architecture.

**Conservatism is the design, not a shortfall.** Burn's own pick is always in the candidate set, so refusing to beat Burn means choosing Burn. The settled rate can only ever tie, never lose; the selection fee is the only thing that can lose, and it is bounded and one-off. That is why the failure mode is forgoing a speedup rather than choosing a worse plan.

**The patch is free when idle**, which is what makes every bench number a comparison against stock Burn rather than against Burn-plus-overhead: 0.00% on the fused plan and 0.01% on the unfused, the latter resolved at a 0.07% band (`9ab838d`). Had it cost even 1%, the 4.22% attention result would really have been 3.2%.

---

## Gaps and planned work

**1. ✓ CLOSED 2026-08-24 — the live path now proves its winner equivalent.** Task 27, the last open item on this path. The bench fingerprinted every candidate while the runtime selected on speed alone; the v2 design calls numerical verification a **hard gate**, and the runtime had none. It does now, and the shape of the fix is the part worth keeping.

**The check could not go where the analogous bench check goes.** `settle()` runs inside the sync hook, which has no model, no tensors and no idea what the application's output is — so verification is inverted rather than inlined. The caller supplies a **probe**, and `verify_settled_choice` drives it twice: once under the winner (already in force) and once under the framework's plan. Two fingerprints, judged by `blaze-core`'s existing `OutputFingerprint::compare_to`, whose doctrine is untouched.

Three consequences that a reader will otherwise rediscover:

- **The planner's lock is released around every probe call.** The hook takes that same `Mutex` and it is not reentrant, so a probe that synchronises while the lock is held would hang the training loop — the precise outcome this crate promises cannot happen. The gate is therefore a sequence of short locked phases with the probes between them, never one locked block.
- **A `verifying` flag makes `on_execution` a complete no-op while a probe runs** — no sample, no drift observation, no state transition. A probe's forward passes are not the application's work, and attributing them would be the planner manufacturing evidence out of its own measurement. `last_fired` is reset afterwards so the next real step is not charged for the pause.
- **Rejection is permanent and failure is distinct from it.** An unacceptable verdict routes through `fall_back()` like every other failure here; a check that could not complete reports `Failed` rather than `Rejected`, because nothing was proven about the winner's arithmetic and saying otherwise would be a claim the evidence does not carry.

**The fourth consequence is the one an adversarial review had to supply, and it is the one that makes the verdict mean anything.** The first implementation compared two fingerprints and never established that the two probes had run *different plans*. That is this project's signature failure — the stride veto, `max_blocks = 1` and the in-process mask flip each ran clean while changing nothing — and an agreeing comparison of one plan against itself agrees always. A **dispatch tally** is now taken around each probe: different partitions dispatch different numbers of strategies, so an unequal count is positive evidence of difference. It fires positively on the live path.

That also converts a documentation-only mitigation into a detectable condition. If the output changes while the plan was *not* observed to change, the honest reading is a non-deterministic probe — dropout, a stochastic layer, a resampled input, all of which are the default in a training loop — and it is reported as a failed check rather than as `winner rejected — the plan changed the answer`, which would be a false causal claim aimed at the wrong component. The probe's contract (deterministic given fixed state) is now stated on `verify_settled_choice`.

Verified on the live path, attention `b8 s256 d256 d4`, Apple M5: three runs, four settles, every verdict **bit-identical with the plans observed to execute differently**. **That is the forward-only record, and it is no longer the whole of it** — under a backward pass the gate has since reached VERIFIED on `attn@257`, `attn@258`, `moe` (bit-identical, both repeats) and `lstm_char` (within rounding at 9.51e-10 / 1.16e-10 relative, the accumulation-order signature of running unfused, both repeats), plans observed to differ in each. So "attention shapes only" no longer bounds this gate. Two nulls travel with that and are recorded as nulls rather than folded into the passes: `cnn` r1 and `gpt_mini` both returned INCONCLUSIVE — bit-identical, but both probes dispatched identically, so the plans were never observed to differ, which on `gpt_mini` is dropout putting the training graph and the probe's inference graph on different code paths. **Fired and verified are not the same event**; `results/CLAUDE.md` owns that distinction and the evidence. A 900-step run settled at 506; a 6,000-step run settled at 691, had drift reopen selection at 5691 — exactly the `DriftTracker(5_000)` horizon — re-settled at 5996 and was re-verified automatically, which proves the reset-on-re-settle invariant on hardware rather than only in a unit test. Eighteen unit tests cover the states with no GPU. **The rejection branch has never fired on hardware** and is proven at unit level only, because no real plan measured in this project diverges — which is a good problem to have and still a scope line on the claim.

**The winning cut set varies run to run** — `[0 1 2 3][4 5 6 7 8]`, `[0 1 2 3][4 5][6 7 8]` and `[0][1 2 3 4 5 6 7 8]` across the three runs, all intermediate, all bit-identical. Greedy forward rounds are seeded by whichever single cut wins its round, and on a workload where several cuts are worth a few percent the round order is decided by noise. That is expected rather than alarming, and it is a reason the *bench* remains ground truth for the write-up.

**The residual is a reporting property, not a hole.** The gate is caller-driven, so an application that supplies no probe still gets adaptive selection and `describe_choice()` says *"equivalence unverified — no probe supplied"*. That is deliberate: a check that did not run must not read like one that passed.

**2. Parked anomaly — blaze's settled unfused rate on mlp looks faster than stock's hard-disable.** 85 ms/step marginal against stock's `max_explorations = 0` path at 97.7 ms flat. Possibly the hard-disable path carries config-path overhead the veto route avoids. *Parked, not claimed.* **Reopens when:** alternating runs of the two configurations have been done, the same way every other cross-binary comparison in this project is done. Until then it is an observation, and it is exactly the shape of thing this project has three times found to be an instrument artefact.

**3. RECORDED, NOT EXECUTED — `drive_selection_on_live_steps.rs` is a split candidate, and the case is now much stronger.** The survey flagged it at 757 lines, 1.9× one reading, as structural candidate #3. The equivalence gate took it to **1645 lines** — roughly 4.1× one reading — and added a sixth region plus a test module. The threshold argument no longer needs making; what stops it is still the same thing.

**The case that stopped me: it is code.** Documents are restructured by a sweep; code is not, because imports, re-exports and dynamic references are a surface no sweep sees in full. This is recorded at execution granularity so a later session with the compiler available can fire it without re-deriving anything.

The file divides into five regions that a reader genuinely seeks separately, and the boundaries are already visible in the source:

```
region                        currently at    what it holds
──────────────────────────────────────────────────────────────────────────
module doc + constants        lines 1–231     the state-machine diagram, the
                                              attribution argument, the
                                              equivalence-gate rationale, and all
                                              eleven tuning constants with their
                                              measured justifications. Read on its
                                              own more often than any other part
the state machine             232–450         PlannerStatus, EquivalenceState,
                                              VerificationOutcome,
                                              AdaptivePlanner, new/status/
                                              fall_back/apply, on_execution
warm-up + discovery           451–499         warm(), take_recorded_merges,
                                              the first enumerate_forward_round
the pilot and the cull        500–617         next_live_candidate, window_for_pass,
                                              drop_hopeless_candidates, sample()
the gate arithmetic           618–819         settle() — CandidateStats, stats_for,
                                              passes_agree, the σ comparison, the
                                              finalist round, the greedy advance.
                                              A single ~200-line function
the equivalence gate          820–935         record_settled_choice,
  (NEW 2026-08-24)                            needs_verification, begin/conclude/
                                              abandon_verification, describe_choice,
                                              describe_equivalence
the Burn hooks + entry        936–1083        the PLANNER static, install(),
  points                                      with_planner, the free functions,
                                              VerificationEpisode,
                                              verify_settled_choice
the tests                     1084–1427       14 unit tests, no GPU required
```

The natural split is a folder `drive_selection_on_live_steps/` with `mod.rs` holding the module doc, the constants and the struct, plus `warm_up_and_discover.rs`, `run_pilot_and_cull.rs`, `decide_from_samples.rs`, `gate_choice_on_equivalence.rs` and `install_burn_hooks.rs`. Two regions are the strongest single cases. The gate arithmetic is ~200 lines carrying the project's most consequential reasoning, buried in the middle of a file people open to change a constant. The equivalence gate is a genuinely separable concern that shares nothing with selection but the struct it hangs off — it was deliberately kept in-file rather than half-executing this plan, and it is the cleanest seam in the list.

**The evidence the threshold is crossed:** 3.5× one reading; seven regions with no shared mutable state beyond `&mut self`; and the module doc already narrates them as separate concerns, which is the tell that the file is a folder wearing a file's name.

**One more reference the sweep must now carry:** `crates/blaze-bench/src/comparisons/observe_adaptive_runtime.rs` imports `drive_selection_on_live_steps::VerificationOutcome` and calls two free functions from the module path, so the bench is no longer reference-free with respect to this file.

**The reference surface a later session must sweep** — enumerate all of it before moving anything:

```
crates/blaze-burn/src/lib.rs:35        pub mod drive_selection_on_live_steps;
crates/blaze-burn/src/lib.rs:37        pub use ...::{AdaptivePlanner, PlannerStatus};
crates/blaze-burn/src/lib.rs:59        drive_selection_on_live_steps::install()
crates/CLAUDE.md                       "File names describe the work inside them"
                                       convention, which the split must satisfy
this file                              the map, and this plan itself
crates/blaze-bench, scripts/           grep for `drive_selection_on_live_steps`
                                       and for `status()` / `describe_choice()`
                                       callers before assuming there are none
```

`install()` is `pub(crate)` and `status()` / `describe_choice()` / `discovered_boundary_count()` are `pub`, so the module path is part of the public surface — a rename without a re-export is a breaking change to any caller.

**Why `discovered_boundary_count()` exists rather than a caller reading the number some other way.** The plan space's size is the first thing anyone asks about a new workload, and the two alternatives were both bad. Parsing it out of `describe_choice()`'s rendered cluster string couples a caller to a presentation format. Turning on `BLAZE_LOG_MERGES` writes to stdout from inside the region the caller is timing, and this project has measured what that costs: a median moving 0.4886 to 0.6828 ms and a noise band going from 8.5% to 22.5%. An accessor behind the same mutex as `status()` costs a relaxed read.

**4. ✓ FIXED 2026-08-24 — the two stale doc comments.** They were recorded here as belonging to whoever next edited the source, and the equivalence gate was that edit.
- `lib.rs` documented a `candidates` closure parameter that `engage_if_configured()` does not take. Replaced with what actually happens — the plan space is *discovered* from the merges Burn accepts — plus the worked example of supplying a verification probe.
- The module doc said **four** defects where the record documents **six**. Retitled, and the two missing bullets written out: the sequential-testing check, and exhaustive enumeration leaving the runtime entirely.

**5. RECORDED, NOT EXECUTED — the confirm gate is missing from SELECTION, and it is the same defect class this crate has been bitten by three times.** Surfaced by an adversarial review of the equivalence gate on 2026-08-24. Recorded rather than executed because it changes how selection spends its sampling windows, which is a behavioural change to the measurement path rather than a repair to it.

The *verification* gate now observes distinctness — a dispatch tally around each probe — so its verdict is about two plans rather than possibly one. **Selection does not.** It enumerates candidates from discovered merge boundaries and starts timing them immediately, so two candidates that are secretly the same plan can each consume a full window, and the noise between them can be read as a difference. That is precisely what the stride veto did: five "different" plans with fused-block counts of 262/264/264/264/264, and four wins at ~1.2% that were artefacts.

What stands in for it today is the 3σ settle threshold, which is the weaker instrument — it makes a false difference *unlikely* where an observation would make it *impossible*, and this project has three times found that a control which timed cleanly had changed nothing at all.

None of the pieces is new work. `blaze-core::confirm_plan_changed` owns the doctrine and the `PlanSignature` type, `burn_fusion::blaze_plan_control::take_execution_tally` is the instrument the verification gate already uses, and `recorded_execution_counts` is what the bench's `observe_plan` uses. The work is to record a per-candidate tally on its first applied window, collapse candidates whose signature matches one already seen, and skip their remaining windows — which *saves* selection time rather than costing it, since a duplicate candidate's windows are pure waste today.

---

## Place in the whole

```
                blaze-core            pure planner, no dependencies
                    │                 supplies enumerate_forward_round,
                    │                 Candidate, PlanControl, DriftTracker
                    ▼
   ┌────────────  blaze-burn  ────────────┐    THIS FOLDER
   │           the only both-sides crate  │
   ▼                                      ▼
burn_fusion::blaze_plan_control      burn_std::config
  set_veto_mask                        planner = "adaptive"
  set_fusion_disabled
  bump_plan_generation                 vendor/burn-blaze — the PATCHED
  start_recording_merges               treatment. vendor/burn-stock is
  take_recorded_merges                 pristine and this crate never
  register_plan_hook  ◀── sync         touches it
```

**Draws on:** `blaze-core` for the vocabulary and the enumeration; `vendor/burn-blaze` for the hook and the controls, which exist only because `patches/burn.patch` puts them there. Since both vendor checkouts are gitignored, that patch is the only tracked copy of the Burn-side half of this crate's contract — `scripts/setup-burn.sh` reconstructs both.

**Drawn on by:** any application that sets `planner = "adaptive"` and calls `engage_if_configured()`. `blaze-bench` is the measurement rig and mostly drives `blaze-core` directly with its own controlled protocol; `blaze-baseline` deliberately knows nothing about this crate, which is what makes it a baseline.

**The shared foundation with its siblings**, invisible from inside any one of them: `crates/CLAUDE.md` owns the four-crate boundary and the workspace mechanics, and the root `CLAUDE.md` owns every measured number, the decision record, and the traps that apply project-wide. This file is the local delta — what only the adapter knows.
