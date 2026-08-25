# comparisons — the three benchmark branches, and which of them run in this crate

Each branch answers a different question with a different control variable, and conflating two of them produces either an unfair comparison or a meaningless one. **`mod.rs`'s module doc is canonical for the fairness argument** — why the losing scenarios are run rather than skipped, why the A/B cost is the honest baseline for a stock user. This file does not restate it; it carries the operational surface `mod.rs` does not: which branch lives where, which script drives it, and what each measured file actually does.

## The map

```
comparisons/
├─ CLAUDE.md                     this file — the operational surface of the three branches
├─ mod.rs                        the branch taxonomy and the fairness argument, as a module
│                                doc. CANONICAL for why the comparisons are shaped this way
├─ explore_adaptive_selection.rs BRANCH 3 — the planner alone. Holds `known_conclusions()`,
│                                SEVEN classified results with the exact shapes they were
│                                taken at, and checks the planner reproduces each. Four are
│                                v1's hand measurements; three (se, gn, dws) came from the
│                                2026-08-24 classification sweep and were measured through
│                                this branch rather than by hand — so a disagreement on
│                                those means the rig drifted, not that a hand run was wrong
└─ observe_adaptive_runtime.rs   the live-loop observer. Turns the planner on, runs an
                                 ordinary loop it does not control, and watches what the
                                 planner decides. Since 2026-08-24 it is also the planner's
                                 VERIFICATION PROBE: it polls after each step's sync and,
                                 when the planner settles on a plan of its own, hands in a
                                 closure over `workload.snapshot()` so the choice must
                                 prove itself equivalent. Emits the `TOTAL` line branch 2
                                 consumes
```

## Which branch runs where, and why only one is in-process

```
branch                     control variable          driven by
──────────────────────────────────────────────────────────────────────────────
1  OVERHEAD CONTROL        stock vs patched Burn,    scripts/compare-patch-overhead.sh
   adaptive OFF            same plan forced in both  → drives BLAZE_BRANCH=forced
                                                       in main.rs, two binaries

2  THE FAIR FIGHT          adaptive vs what a user   scripts/compare-adaptive-against-stock.sh
   adaptive ON             can actually pick         → drives BLAZE_BRANCH=adaptive here,
                                                       against crates/blaze-baseline
                                                     scripts/measure-crossover.sh sweeps N

3  BLAZE ALONE             architecture              BLAZE_BRANCH=selection (the seven in
   no stock Burn                                     known_conclusions) or =single (any one
                                                     of the fourteen), in-process
```

Branches 1 and 2 need **two binaries** because stock Burn and patched Burn are different vendor checkouts and the path dependency is fixed at compile time — one process cannot hold both. That is a separate constraint from Burn's process-global config singleton, and it did not go away when the plan-generation counter made in-process plan switching work (`d606c7d`). Branch 3 needs only the patched build, which is why it is the branch implemented here.

## What each file measures

| | `explore_adaptive_selection` | `observe_adaptive_runtime` |
|---|---|---|
| who drives the loop | blaze-core's protocol does | the loop does; the planner rides along |
| plan application | explicit — `apply`, warm up, time, next | none; `blaze_burn::engage_if_configured()` |
| unit measured | a controlled candidate comparison | wall-clock for the whole loop |
| headline result | which plan won, and by how much | the loop finished without the planner breaking it, and the choice is equivalent |
| what it proves | the planner agrees with v1's hand measurements | the planner survives a loop it does not own, and does not buy speed with a changed answer |
| equivalence | fingerprints EVERY candidate before timing it | supplies the probe that verifies the WINNER — the scope differs because these candidates are the loop's own steps |

The second is deliberately the weaker instrument and is the honest one for the product claim: the bench can define the unit it measures, and a planner inside somebody else's training loop cannot. Its `TOTAL` line is wall-clock **including** everything selection cost — discovery, sampling under suboptimal candidates, the switches themselves — because reporting the settled steady-state rate would be the flattering number rather than the true one.

## Invariants

- **`observe_adaptive_runtime::PASSES_PER_STEP` must equal `run_workload_through_burn::PASSES_PER_ITERATION` and `blaze-baseline`'s constant (re-verified 2026-08-25 against the current source, after the citation's target file moved past this memory's own last-sync date: all three are 5 — `crates/blaze-bench/src/comparisons/observe_adaptive_runtime.rs:43`, `crates/blaze-bench/src/run_workload_through_burn.rs:42`, `crates/blaze-baseline/src/main.rs:62`).** They cannot share a constant: the baseline is a crate outside the workspace compiled against a different Burn. See the traps in `../../CLAUDE.md` for what a divergence costs — it does not look like an error, it looks like a spectacular result.
- **Branch 3 states its expected outcome alongside the measured one.** `known_conclusions()` carries each verdict *and* its shape, and a disagreement is reported as a disagreement rather than smoothed. A validation that does not say what it expected is not a validation.
- **An architecture joins `known_conclusions()` only once it has a settled category, never on the strength of a prediction.** `gemm_epilogue` is the standing example of the exclusion working: it was built with a specific expected result, was measured twice, and is still absent because both shapes came back unclassifiable or provisional. Adding it would make this branch assert a verdict nobody can be held to, which is the precise failure the branch exists to catch elsewhere.

  **The converse now has a backlog, and it is recorded rather than assumed away.** The rule licenses inclusion once a category settles, and five architectures have settled since the seven were written: `lnseam` (full), `lngelu` (full), `contrastive` (none), `moe` (intermediate) and `qk` (intermediate). None is in `known_conclusions()`. So the branch's seven entries are a *subset* of what it could assert, and a reader should not take its coverage as the repertoire's classified set — `../../CLAUDE.md`'s classification table is that. Only `gemm_epilogue` and `shared_trunk` are excluded for the reason this invariant names.
- **A no-winner report means the framework's own plan held**, and is rendered as "full fusion" — an outcome expressed as an absence, not a failure to decide.
- **The verification probe runs after the step's own `sync`, never before or during it.** The chosen plan has to be fully in force with nothing in flight, or the probe fingerprints a computation that is not the one being judged. The poll is every step rather than once, which is what makes a drift-triggered re-selection get re-verified for free — the planner re-settles, its flag reopens, the next poll catches it.
- **The equivalence verdict prints whatever happened, including when nothing was verified.** A report that silently omitted the check would read exactly like one that passed it, and the two probe passes are charged to the branch's own `TOTAL` wall clock — a correctness check the timing pretends not to have paid for is not an honest number.

## Place in the whole

Consumers of `blaze-core` only: enumeration, the confirm gate, the measurement protocol, the equivalence check and selection all live there, so adding a fifteenth architecture cannot get any of them wrong — a claim the repertoire has now tested ten times over. The runtime path these branches observe is `blaze-burn::drive_selection_on_live_steps`. Every result number these branches produced lives in the root `CLAUDE.md`'s decision record, which owns them; nothing here restates a figure.
