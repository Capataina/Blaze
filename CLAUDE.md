# Blaze — folder memory

**Blaze: Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution.**

A standalone research repository testing whether GPU fusion plans should be **measured on the target device** rather than chosen by a static cost model, built against Burn/CubeCL in Rust on Apple Silicon.

`README.md` is the canonical design document — the problem, the science, the measurement protocol, the full system design. **This file does not repeat it.** This file carries current state, the decision record, what is verified versus assumed, the traps, and what happens next.

> [!important] There is no git repository yet, by decision
> Version control has not been initialised. Until it is, **this file is the substitute for commit history**: every decision, reversal and dead end goes here, because there is nowhere else for it to live. When git is initialised, the decision log below becomes the seed for the first commit body, and new reasoning moves into commit messages.

---

## Current state — 2026-08-23 (second session)

**THE V1 GATE IS PASSED.** An intermediate fusion partition is the global optimum on an attention stack — faster than fusing everything *and* faster than fusing nothing, reproduced, at 7–17× the noise band. Details in the decision record.

### The complete result matrix

Four architectures × two control axes. Every cell measured with the same protocol on Apple M5, Burn `0.22.0-pre.2` @ `2c06be35`.

```
architecture      fusion worth   merge axis              ops-per-kernel axis
                  (unfused vs                            (cap ops in one
                   Burn's pick)                           fused kernel)
─────────────────────────────────────────────────────────────────────────────
elementwise chain    +1411%      only 1 boundary —       monotonic: more is
                                 no space to search      always better
CNN                   +141%      ZERO boundaries —       flat beyond cap 2
                                 axis is empty
attention               +4%      ** INTERIOR OPTIMUM **  flat beyond cap 4
                                 -4.2%, beats both
                                 endpoints
residual MLP (w1025)   -19%      unfused wins outright   not tested
```

Two things this matrix establishes that no single measurement could:

**The value of fusion spans three orders of magnitude across architectures** — from +1411% (refusing to fuse the chain is catastrophic) to −19% (insisting on fusing the MLP at width 1025 is actively harmful). No fixed policy serves both, which is the argument for measuring rather than assuming.

**The two axes are not interchangeable.** Attention's win lives entirely on the *merge* axis — which blocks are allowed to join — and its ops-per-kernel axis is flat. The chain is the mirror image: its merge axis has nothing in it while the ops axis carries everything. A planner that controls only one axis would find nothing on half these workloads.

Burn is now cloned locally and pinned, the source ledger below has been re-verified against that pinned checkout rather than against GitHub, and `crates/blaze-bench` exists and is compiling for the first time.

The most important thing this session produced is **an architectural correction to the project's premise** — see the decision record. Burn does not rank fusion partitions with a shape-blind score. It does not rank partitions *at all*.

```
research and design    ██████████  done
source re-verified     ██████████  done, against pinned SHA
blaze-bench builds     ████░░░░░░  first compile in progress
gate experiment (v1)   ░░░░░░░░░░  not started    ← everything still depends on this
the system (v2)        ░░░░░░░░░░  gated on v1
cross-device (v3)      ░░░░░░░░░░  gated on v2
```

### The pinned revisions — every number must cite these

| What | Revision | Date |
|---|---|---|
| `tracel-ai/burn` at `vendor/burn-stock` | `2c06be351006851d42fdb6df16b976f4a82d9747` | 2026-08-21 |
| `tracel-ai/cubecl`, pinned by Burn's own workspace | `48348968468e433235be3db6e7c344c34bc446c0` | via `Cargo.toml:225` |
| Machine | Apple M5, macOS 26.5.2, rustc 1.96.0 | |

Burn's workspace version at this revision is `0.22.0-pre.2`, edition 2024. The clone is 109 MB with full history (3113 commits) — full rather than shallow, deliberately, because `git log` archaeology replaced the Discord question.

---

## The map

```
Blaze/
├─ README.md      Canonical design document: what Blaze is, the verified limitation in
│                 Burn's source, why runtime plan measurement may be affordable when
│                 schedule tuning is not, the v1/v2/v3 gate, the full measurement
│                 protocol, system design, repository plan, scope boundaries, prior art
├─ CLAUDE.md      This file — state, decision record, verified/assumed ledger, traps,
│                 next actions. The stand-in for commit history until git exists
├─ Cargo.toml     Workspace root. members = crates/*, and vendor/ is EXCLUDED — without
│                 that exclusion cargo pulls Burn's ~30 crates in as workspace members
├─ .gitignore     Written before vendor/ exists, deliberately: the one mistake that
│                 would be genuinely expensive is committing a whole Burn checkout
├─ burn.toml      Burn's runtime config, read from the working directory. THIS FILE IS
│                 THE EXPERIMENT'S INDEPENDENT VARIABLE — the driver scripts rewrite it
│                 between runs, because Burn's config is a process-global singleton
├─ patches/
│  └─ burn.patch  TRACKED. The Burn-side change, regenerated with
│                 `cd vendor/burn-stock && git diff > ../../patches/burn.patch`.
│                 Since vendor/ is gitignored and Blaze has no repo yet, this file is
│                 currently the ONLY durable copy of the Burn-side work
├─ research/      Dated external-evidence packets (literature surveys, candidate
│                 lists) — see research/CLAUDE.md. First packet: the 4/4/4
│                 fusion-policy candidates, 2026-08-24
├─ crates/        Blaze's own code — see crates/CLAUDE.md
│  └─ blaze-bench/   The v1 feasibility rig — see its own CLAUDE.md
└─ vendor/           GITIGNORED ENTIRELY
   └─ burn-stock/    Pinned Burn checkout, full history, now carrying the Blaze patch.
                     A second clean checkout appears only when v2 needs stock-vs-Blaze;
                     v1 does not need one, because both arms share a binary and an
                     unset veto mask is bit-identical to stock
```

Directories from the README's planned layout are still created **when they hold something**. `results/`, `patches/`, `experiments/` and the rest do not exist yet because nothing has produced content for them.

---

## What is verified, and what is not

The single most useful thing in this file. A later session must not promote an inference into a fact.

### Verified against the pinned checkout (`2c06be35`, re-read 2026-08-23 session 2)

Every row below was re-confirmed against `vendor/burn-stock` at the pinned SHA, not against GitHub. The paths are exact.

| Claim | Where |
|---|---|
| The fusion cost model is `100×IO + 10×launch − 50×penalty`, hand-set, with the comment "Those could be tweaked eventually." | `burn-cubecl-fusion/src/engine/scoring.rs:56` |
| It counts I/O **operations**, not bytes — shape-blind and device-blind | same file, `calculate_score` |
| `FACTOR_SAVED = 100`, `FREE_OPS = 64`, `PENALTY_PER_OP = 0` on the router path | `burn-router/src/fusion.rs:199-201` |
| A placeholder score survives in-tree: `Some(_) => 100, // TODO : proper score calculation` | `burn-cubecl-fusion/src/optim/nhwc_relayout/fuser.rs:133` |
| `find_best_optimization_index` is an argmax over competing **fusers** on one block | `burn-fusion/src/search/block.rs:433` |
| `BeamSearchConfig` exists, `max_blocks` default 5, `max_explorations` default `None` | `burn-std/src/config/fusion.rs:53` |
| `FusionInspector` behind `#[cfg(feature = "test-util")]`, not `cfg(test)` | `burn-fusion/src/lib.rs:28-29`, used from the external `burn-backend-tests` crate |
| **Burn has NO plan-level ranking whatsoever** — the only score comparison in the entire fusion search path is the fuser argmax | see the decision record below; three independent confirmations |
| `merge_blocks` is greedy and deterministic — merges everything legal, returns Full/Partial/Fail, never ranks alternatives | `burn-fusion/src/search/merging.rs:37` |
| Burn's config is a **process-global singleton**; `set` panics on a second call | `cubecl-environment/src/config/mod.rs:126-128` |
| `CUBECL_AUTOTUNE_LEVEL` **does** bind on the Metal path | measured: `full` vs default changed fused timing 0.8749 → 0.8773 ms, i.e. it took effect and changed nothing |
| Burn builds and runs on Metal + fusion + autotune on this machine | `blaze-bench` runs; Apple M5, macOS 26.5.2, rustc 1.96.0 |
| **An alternative legal plan beats Burn's pick by 21.5%** at batch 1024 × width 512 on the 5-op MLP | reproduced twice (−21.31%, −21.51%) against a 1.3% band; not an autotune artefact |

### NOT verified — do not treat as fact

| Claim | Status |
|---|---|
| That an **intermediate** partition ever wins | The live question. Config levers only reach coarser partitions and the unfused endpoint, never a different cut of the same graph. Needs the `merge_two` patch |
| That the 21.5% result generalises beyond that one shape | One shape, one graph, f32, one device. Its neighbours at 512/768/1280 showed nothing like it |
| The backward pass emits ops into the same fusion stream | Still inferred from architecture. Load-bearing for the "forward-only is a third of training" caveat |
| Burn's maintainers have not already tried plan-level measurement | Searched: `git log -S find_best_optimization_index`, message greps, and a TODO sweep of the whole fusion decision path. **Found nothing either way.** Burn's commit bodies are squashed one-liners with no reasoning, so absence here is weak evidence. The Discord question was **killed by decision** — see the decision record |
| The "~8% throughput cost" figure | One user's report on CUDA. Motivating anecdote for the sibling project, not measured here |
| Every timing number in the README's example tables | **Illustrative placeholders**, still. The real numbers live in this file and in `crates/blaze-bench/CLAUDE.md` |

---

## Decision record

Chronological, because several of these reversed earlier positions. This is the git history until git exists.

### 2026-08-23 — the project was validated before being accepted

The original concept arrived as a 69-section document. Rather than building it, the premise was checked against Burn's actual source. It survived, and improved: the cost model is *worse* than the document claimed, because it counts operations rather than bytes and therefore cannot see tensor size at all.

Three claims in the original document were **wrong and are corrected in the README**:

1. *"Burn commits to one plan with no search."* It searches. The gap is in the ranking.
2. *"`find_best_optimization_index` picks a fusion plan."* It picks among *fusers* bidding on the same block.
3. *"Exposing alternative plans is step 6 of Phase 0."* Burn has no alternative-partition machinery at all. Building it **is** the project, not a preliminary.

Also corrected: the document proposed persistent guarded caching as a contribution. **CubeCL already has a persistent autotune cache.** What it lacks is a guard covering alignment, stride and contiguity — its `checksum` covers code identity and its `bounds` field is optional and size-only.

### 2026-08-23 — scope cut, from 69 sections to a gated three

The original plan front-loaded architecture and deferred measurement. Inverted: the gate comes first, and the CUDA arm, oracle mode, ablation matrix and nine research questions all sit downstream of it. Rationale in the README.

### 2026-08-23 — the correctness work was folded in, then deliberately split back out

A combined project was proposed: fix Burn's unsound autotune cache keys (a *proven* problem, with filed bugs) as phase 1, then the fusion planner (an *unproven* opportunity) as phase 2, unified by a shared contract mechanism. The argument for combining was that it derisked the whole thing — the correctness half guarantees a result even if the fusion gate fails.

**Caner rejected the combination, and was right.** An upstream bug belongs upstream; wrapping it inside a research repo contorts Blaze's scope to manufacture a safety net. The two are different artefacts with different risk profiles.

**The consequence was named and accepted:** Blaze now has no fallback. If the v1 gate fails, Blaze becomes a negative-result write-up rather than the system in the README. Caner accepted this explicitly. Do not quietly re-add the correctness work to hedge — that decision has been made once.

The autotune work is tracked as **CAP-235** and is the pivot target if the gate fails.

### 2026-08-23 — file issues upstream, never pull requests

If the work produces upstream-relevant findings, they are filed as **issues with reproductions**, not PRs. An issue cannot be rejected; a PR reintroduces exactly the acceptance anxiety this project's standalone framing exists to avoid. The OSS-contributor credential is already banked (burn PR #4894, A-FINE, merged). A PR is optional, later, and never blocking.

### 2026-08-23 — the name

`Blaze: Contract-Guarded Adaptive Kernel Fusion for Dynamic Tensor Execution`. Two words added to the original title so that the contract/guard layer belongs in the name rather than reading as a side quest.

**"Verified" was considered and rejected** for the title. In systems and PL it implies formal proof; this project does empirical differential measurement. Using it invites a question the project cannot answer and puts it on the back foot. Same reason "soundness" stays in prose and out of the title. Revive only if the project ever grows an actual proof.

### 2026-08-23 — no empty scaffolding

The original document's full directory tree is a destination, not a starting point. Directories appear when they hold content. Structure that exists for imagined future content is the failure the Craftsmanship bar names directly.

---

### 2026-08-23 (session 2) — the premise was corrected: Burn does not rank plans *at all*

The single most important finding so far, and it changes what the README argues.

The README's motivation says Burn "ranks fusion plans with a shape-blind score, so it sometimes ranks wrong". **That is false as written.** There is no ranking of partitions to be wrong. Three independent confirmations against the pinned checkout:

1. A grep for every score comparison across `burn-fusion/src/search/` and `src/stream/execution/` returns exactly one: `block.rs:443`, inside `find_best_optimization_index`.
2. That argmax ranges over `optimizations: &mut [Box<dyn OperationFuser<O>>]` — competing *fusers* (elementwise vs matmul vs reduce) bidding on one already-formed block. It never sees an alternative partition.
3. Partitions come from `merge_blocks` in `merging.rs`, which is greedy and deterministic: it merges everything it legally can. The one other `score` that looked like a plan comparison, at `optimization/stream.rs:629`, turned out to be inside `#[cfg(test)] mod tests` — a test helper.

So the accurate claim is: **Burn greedily maximises fusion, then picks which fuser implements each resulting block.** The famous cost model chooses an implementation and gates fuse-versus-don't per block; it never chooses a partition.

This is a *better* motivation than the original — there is genuinely nothing there, not even a crude ranking — but the README's premise paragraph needs rewriting to say it. It also moves the patch target: intercepting `find_best_optimization_index` changes which fuser wins, **not** which partition runs. The lever for partitions is `merge_two` / block formation.

### 2026-08-23 (session 2) — the Discord question was killed permanently

Decided by Caner: no asking maintainers whether plan-level measurement has been tried. The reasoning is that an async dependency on strangers sits on the critical path with no known latency, and the answer may never come.

The accepted cost: the one risk source-reading cannot rule out — that maintainers tried this and rejected it for a reason that never reached the code — is now simply accepted, in the same spirit as the no-fallback bet.

The partial replacement, which is better than nothing and entirely under our control: the full clone gives `git log -S`, message greps and closed-PR archaeology. That was run and **found nothing either way**. Burn's commit bodies are squashed one-liners with no reasoning, so this is weak evidence rather than a clean negative.

### 2026-08-23 (session 2) — the first workload was too small to answer the question

Built, measured, and replaced. Worth recording because the failure was invisible until measured.

The first MLP was `matmul → relu → matmul → relu → matmul`. Five operations. It ran and produced clean numbers, and it was the wrong instrument twice over:

- **Almost no legal partitions**, so "does an intermediate plan win" was unanswerable by construction.
- **Matmul-dominated**, so fusing everything beat fusing nothing by only 1.10% at 64×512. That figure is a *ceiling* on what any plan chooser could ever recover there.

The rule this produced, now recorded in `crates/blaze-bench/src/networks/CLAUDE.md`: **before hunting for a better plan on a workload, measure what fusion is worth on it at all.** If fused-versus-unfused is inside the noise band, that workload cannot answer the question no matter how good the chooser is.

Replaced by a residual feed-forward stack — LayerNorm, Linear, Gelu, Linear, residual add, ×depth — which has reductions, joins and long elementwise chains, and therefore an actual plan space.

### 2026-08-23 (session 2) — the measurement instrument was rebuilt twice on evidence

Two instrument defects were found by measurement rather than by reasoning:

**Observation contaminated the measurement.** Turning Burn's fusion logger on to stdout to read the plan back moved the median from 0.4886 → 0.6828 ms and took the noise band from 8.5% → 22.5%, because the writes land inside the timed region. Plan readback and timing are now separate run modes, never one run doing both.

**Min/max was a useless noise band.** It reported ±8.5% on a run whose interquartile spread was 1.5%, because with a few dozen samples the extremes are unstable. A threshold that swings 5× on re-measurement cannot gate a decision. Replaced with half the p5–p95 spread.

The combination of a bigger workload and median-of-medians across alternating processes took the band from ±8.5% to **±0.22%** — roughly a 40× improvement in resolution, and the difference between being able to see a 1% effect and not.

### 2026-08-23 (session 2) — a 21.5% gap was found, reproduced, and survived its confound

On the original five-operation MLP at batch 1024 × width 512, **not fusing beat Burn's fused pick by 21.5%**.

- Reproduced: −21.31% in the first sweep, −21.51% in a dedicated confirmation run.
- Against a 1.30% band — a 16× signal-to-noise ratio.
- Structured rather than isolated: neutral at 512 and 768, inverted at 1024, then *fusion wins* by 21.5%, 18.7% and 10.6% at 1280, 1536 and 2048. The fused path jumps 0.679 → 0.876 ms between batch 768 and 1024 while the unfused path stays flat until 1280.
- **Not an autotune artefact.** At `CUBECL_AUTOTUNE_LEVEL=full`, which disables shape bucketing, the fused path measured 0.8773 ms against 0.8749 ms at default — unchanged. This also settles the open question of whether that variable binds on Metal: it does.

What this licenses and what it does not: it demonstrates that Burn's fuse-everything policy is sometimes badly wrong, on a real shape, measurably. It does **not** demonstrate that intermediate partitions are worth searching, because "unfused" is an endpoint rather than a middle. Both endpoints are legitimate candidates in Blaze's own candidate set, so this is a genuine win for a chooser — but the project's distinctive claim needs the middle.

### 2026-08-23 (session 2) — the plan space was enumerated exhaustively, and only the endpoints matter *on this graph*

The strongest result of the session, and it is partly negative.

Instrumenting `merge_two` to announce every **accepted** merge showed that on the residual MLP at width 1025, Burn makes only **8 accepted merges at 5 distinct boundaries: {2, 7, 9, 11, 12}**. That is a plan space of 2⁵ = 32 partitions — small enough to time every single one rather than sample.

All 32 were timed, 3 rounds × 12 samples each, alternating. The masks were confirmed to genuinely change the partition first (fused-block counts 262–272, unfused-op counts 860–1013, accepted merges 8 → 0 as the mask fills).

```
unfused (endpoint)        96.67 ms    -17.84%   ** the winner **
best intermediate        117.12 ms     -0.46%   inside its 1.64% band
Burn's pick              117.66 ms    baseline
worst intermediate       119.64 ms     +1.68%
```

**Not one of the 30 intermediate partitions beat Burn's pick past its band.** They span a range of about 2%, clustered tightly around the baseline, while the unfused endpoint sits 18% below all of them.

Because the space is *exhausted* rather than sampled, this closes the question for this graph rather than leaving it open. The honest statement: on the residual MLP at width 1025, the fusion plan decision is effectively **binary** — fuse maximally, or do not fuse — and the middle is irrelevant.

**A structural caveat that bounds the claim.** Vetoing merges controls *block merging only*. Even with all 8 merges vetoed, 262 blocks remained fused, because the fusers still fuse *within* each block. So the enumerated space is the block-merge space, not the whole partition space; a second axis sits below it, reachable only by also constraining each fuser's operation acceptance. What is exhausted is one axis, and it is the axis Burn's own merge machinery exposes.

### 2026-08-23 (session 2) — two instrument defects were caught by refusing to trust a positive result

Both are recorded because each produced a *plausible* number that would have entered the record as a finding.

**The stride veto was a dud, for a reason worth remembering.** `BLAZE_VETO_STRIDE` vetoed boundaries where `position % stride == phase`, on the assumption that block positions were spread across the graph's ~580 operations. They are not: the real boundaries are {2, 7, 9, 11, 12}, all tiny. The modulus almost never landed on one, so strides 2/3/4/6/8 produced fused-block counts of 262/264/264/264/264 — near-identical plans. The four "intermediate wins" it reported at ~1.2% were an artefact. **Guessing where the decision points are is not a substitute for instrumenting where they are.**

**A control must be more sensitive than the effect it licenses.** The zero-mask inertness test passed with a gap of +0.25% against a band of ±1.67%. That is not evidence of inertness at the 1.2% scale the sweep then claimed. Any invariant test must resolve better than the smallest effect that will be claimed through it, and the first one did not.

Two candidate wins from the earlier config sweep also failed reproduction — `blocks3` went 1.81% → 1.17% (inside band) and `blocks10` went 1.55% → 0.19%. Only the straddle result survived, and it strengthened: 18.09% → 18.95%.

### 2026-08-23 (session 2) — THE GATE IS PASSED: an intermediate partition is the global optimum on attention

The result the project exists to find, on the architecture theory predicted it would appear in.

On a 4-block attention stack (`batch 8 × seq 256 × dim 256`), vetoing a specific merge decision produces a partition that is faster than **both** endpoints. 12 alternating rounds × 20 samples:

```
plan     cuts vetoed        median      band     vs Burn's pick
mask48   b4+b5            41.326 ms    0.46%       -4.22%
mask18   b1+b4            41.338 ms    0.25%       -4.20%
mask50   b1+b4+b5         41.502 ms    0.54%       -3.82%
mask34   b1+b5            42.627 ms    0.33%       -1.21%
mask2    b1               42.783 ms    1.66%       -0.85%  (inside band)
mask0    Burn's pick      43.149 ms    0.56%       baseline
unfused  fuse nothing     44.673 ms    0.37%       +3.53%
```

**The ordering is the claim**: intermediate (41.3 ms) beats fuse-everything (43.1 ms) beats fuse-nothing (44.7 ms). A measured chooser wins 4% here that neither endpoint could reach.

**What makes this credible rather than a lucky cell** is the structure across neighbours, which is why they were included. Every mask containing cut **b4** wins by ~4.2%; every mask without it does not. The effect is attributable to one identifiable merge decision rather than smeared across the mask space. Signal-to-noise runs 7× to 17× depending on the mask.

It also reproduced and strengthened: the discovery run gave −3.98% at ±1.19%, the confirmation −3.82% at ±0.56%.

**Why attention and not the others** — this was predicted before it was measured, from the operator-fusion literature: nested matmuls are reported to degrade under full fusion (the GCN/GraphSAGE finding), and attention is exactly `matmul → softmax → matmul` with a reduction in the middle. The reduction is the hardest legal fusion boundary, since it cannot emit an output until it has consumed every input, so fusing across it forces the whole `[batch, seq, seq]` intermediate to stay live. That is the textbook place for register pressure to bite, and it is where the win turned up.

### 2026-08-23 (session 2) — the winning plan is numerically identical, verified

The last gap between "this partition is faster" and "this partition is faster *and correct*", now closed.

Fingerprints of one attention forward pass, same seed so the weights are identical and the fusion plan is the only variable:

```
plan       logit sum        mean|logit|    predictions   finite
mask0      71.643312286     0.252321389    119789        true    Burn's pick
mask50     71.643312286     0.252321389    119789        true    -3.82% winner
mask48     71.643312286     0.252321389    119789        true    -4.22% winner
mask18     71.643312286     0.252321389    119789        true    -4.20% winner
unfused    71.643301276     0.252321397    119789        true
```

**Every winning intermediate plan is bit-identical to Burn's pick** — not merely within tolerance, identical to all printed digits. The 4.2% is free.

The unfused endpoint differs by `1.10e-5` absolute, `1.54e-7` relative. That is essentially f32 machine epsilon (`1.19e-7`) and is the expected signature of a different accumulation order, not a defect. Per-row argmax is identical across all five plans, which is the bar that actually matters: rounding may move a logit, it must never move the answer.

A useful side effect: the bit-identical fingerprints between `mask0` and the vetoed masks are independent evidence that the Blaze patch changes *which operations are grouped* without perturbing the arithmetic — which is what a partition control is supposed to do and what a buggy one would not.

### 2026-08-23 (session 2) — the cost-of-measurement objection, computed rather than feared

Raised as a possible v2 killer, and retired after doing the arithmetic from measured numbers rather than guessing.

Attention runs at 43.095 ms per sample over 5 forward passes, so ~8.6 ms per pass. Selecting among 7 candidate plans at ~10 iterations each is 70 iterations, or 0.60 s. Against a 4.2% saving that is a **break-even of about 14 seconds of training**.

The sharper version, which Caner supplied and which is correct: **during training the measurement iterations are real training steps.** They update weights and make progress like any other step, so the cost is not their full duration but only the *penalty* of running them under a suboptimal plan — roughly 70 × 4% × 8.6 ms ≈ 24 ms, putting break-even under a second.

This is the difference between a synthetic benchmark, which discards its warm-up, and a training run, which does not. The consequence for scope: anyone training long enough to care about a 4% throughput difference trains for orders of magnitude longer than selection costs, and anyone training for two minutes should flip the flag by hand. A guard that estimates selection cost from the first few iterations and declines to search on short runs is a cheap policy, not a research problem.

### 2026-08-23 (session 2) — what each architecture actually showed

All four measured with the same protocol. The spread is the point: **the value of fusion varies by more than three orders of magnitude across architectures**, which is itself an argument that a single fixed policy cannot be right for all of them.

```
architecture        fusion worth    best plan            what it teaches
elementwise chain      +1411%       fuse everything      fusion is enormous here; only
                                                         1 merge boundary, so the merge
                                                         veto has nothing to search
CNN                     +141%       fuse everything      ZERO merge boundaries — Burn
                                                         does not merge blocks at all on
                                                         convs, so this axis is empty
attention                 +4%       INTERMEDIATE         the interior optimum
residual MLP              -19%      fuse nothing         Burn's policy is actively wrong;
                                                         confirmed three times
```

The two extremes bracket the argument neatly. On the chain, refusing to fuse costs 15×. On the MLP at width 1025, insisting on fusing costs 19%. No fixed policy can serve both, which is the case for measuring.

### 2026-08-23 (session 2) — the merge veto reaches only one of two axes

Discovered by measurement, and it bounds every negative result recorded above.

Vetoing merges controls **which blocks join**. It cannot subdivide a single block, because within-block fusion is decided by the fuser's own operation acceptance. Two consequences, both measured:

- The elementwise chain is fused into essentially **one block**, so the merge veto found one boundary and a plan space of two — on the workload where fusion is worth 1411%.
- The CNN produced **zero** accepted merges, so the merge veto is completely inert there.

A second control was therefore added: `BLAZE_MAX_OPS_PER_KERNEL`, patched into `burn-cubecl-fusion/src/engine/fuser.rs`, which closes a fuser once it has accepted a given number of operations. That is the axis the register-pressure mechanism actually lives on — every extra fused op extends the lifetime of temporaries and partial sums until values spill to local memory.

**So "no interior optimum" on the chain and the CNN means only "none on the merge axis".** Those workloads have not yet been searched on the axis where theory says their optimum would be.

### 2026-08-24 — branch 2 measured: 1 win, 3 losses on raw time, 4 wins on what it actually costs to find out

The comparison that makes the product claim, run properly after two false starts. Equal work both sides, same step count, no warm-up for either arm, Blaze charged its full selection cost.

```
scenario     stock full   stock none      blaze    vs best    vs A/B
attention     17.797 s    18.100 s     17.675 s     -0.7%     -50.8%
mlp1025       48.680 s    40.447 s     41.167 s     +1.8%     -53.8%
cnn            5.669 s    13.212 s      6.166 s     +8.8%     -67.3%
chain          1.366 s    16.392 s      2.667 s    +95.2%     -85.0%
```

**Two columns, two different questions, and the second is the honest one.** `vs best` grants the stock user a free correct guess — it compares against whichever setting turned out to be right. `vs A/B` charges them what learning actually costs, which is running both configurations, and Blaze wins every scenario there by 50–85%.

The mlp1025 row shows why the distinction is not rhetorical. Blaze correctly picked unfused, so its settled rate matches `stock_none` and it stays a constant 0.7 s behind **forever** — there is no crossover against a lucky guess. Against *finding out*, it wins immediately and permanently. Both statements are true; only one describes a user who does not already know the answer.

### 2026-08-24 — selection cost is dominated by the worst candidate, and the chain proves it

The 95.2% loss on the elementwise chain is a real defect and is recorded as one.

```
chain per step    fused 3.4 ms      unfused 41.0 ms     12x worse
sampling          ~30 steps of the unfused candidate
waste             30 x 41 ms = 1.23 s
observed gap      2.667 - 1.366 = 1.30 s
```

The waste accounts for essentially the entire gap. The planner keeps measuring a plan it could have dismissed after three samples, and it does so for the same fixed window it gives every other candidate.

So **selection cost is not a property of the workload, it is a property of the worst candidate in the space.** That explains why attention looks fine and the chain looks catastrophic despite both enumerating a small space: the chain's unfused endpoint is 12x slow, and attention's worst is a few percent.

The fix is successive halving, standard in hyperparameter search: sample everything briefly, drop candidates already far outside the running best, give survivors progressively longer windows. Tracked separately. The guard on it is that "far outside" must mean *far* — three candidate wins at 1.81%, 1.55% and 1.20% in this project evaporated on reproduction, and the symmetric error of dropping a real winner for being slightly behind early is just as available.

### 2026-08-24 — the crossover, derived rather than run

Selection is paid once; the saving is paid every step. So the comparison depends entirely on training length, and a single short run answers the wrong question.

Solved from two measured points on the same binary, attention:

```
  S + 400·P  = 17.675 s
  S + 1400·P = 61.327 s
  -----------------------
  P = 43.65 ms/step   (Blaze settled rate)
  S = 0.214 s         (selection cost)

  stock full           44.49 ms/step
  advantage             0.84 ms/step  (1.9%)
  crossover  N* = 214 / 0.84 = 254 steps = ~11 seconds of training
```

Projected: ~8.2 s saved at 10,000 steps, ~84 s at 100,000, ~9.1 minutes on an eight-hour run. This is how long-training claims should be made — from measured per-step rates and a measured selection cost, with the arithmetic shown — rather than by running an eight-hour job twice.

**Honest limits.** The direct N=400 comparison is 0.7% against a run-to-run spread of about 0.8%, so it is suggestive rather than established; the two-point fit is the stronger signal. And the 1.9% here is well below the 4.22% the bench resolves on the same workload, which is the runtime path's known sensitivity gap rather than a disagreement about the underlying effect.

### 2026-08-24 — successive halving landed, and the fee collapsed where predicted

Selection cost is a property of the worst candidate, so the fix is not to sample the worst candidate for the same window as everything else. A pilot rotation (~5 steps each, 3 usable samples) now runs first; anything more than 50% behind the running best is dropped before the full 10-step × 3-pass windows begin. The 50% threshold is deliberately enormous — three ~1.5% "wins" in this project's history evaporated on reproduction, so a drop rule near single digits risks culling a real winner on three noisy samples.

Branch 2 rerun with halving as the only change (N=400, 3 repeats, same protocol as 2026-08-24's first table):

```
vs stock's lucky guess     before      after     mechanism
attention                   -0.7%      -0.6%     unchanged — win holds
mlp1025                     +1.8%      +0.8%     nothing culled (duds ~22% behind,
                                                 under the cutoff — correctly kept)
cnn                         +8.8%      +2.1%     2.3×-slow unfused culled at 5 steps
chain                      +95.2%     +27.9%     12×-slow unfused culled at 5 steps
```

Every loss is now a sub-half-second one-off fee (chain 0.38 s, cnn 0.12 s, mlp 0.33 s). The vs-A/B column improved everywhere (chain −85% → −90%). The chain's percentage stays visually large only because 400 chain steps total 1.3 s — the fee is fixed while the denominator is tiny.

### 2026-08-24 — the runtime sensitivity gap was four defects, and the live path now finds the intermediate

The biggest correction of the session. The runtime path's failure to see attention's 4.22% was recorded as an inherent sensitivity limitation ("it rides on executions it does not control"). Wrong — it was four specific, fixable defects in the adapter, each found by refusing to accept a plausible-looking result:

1. **Discovery armed after the evidence was gone.** The merge recorder started on the first hook firing — at sync, *after* step 1 — while Burn's main exploration, where nearly every merge is accepted, happens during step 1. Proven with `BLAZE_LOG_MERGES`: the old 4-step window caught boundaries {2,3} of 8, so the planner enumerated a 2-candidate space that never contained the winner and "kept the framework's plan" was the only reachable verdict. The recorder is now armed at `install()`, before any execution, and records through the whole warm-up.
2. **The pilot compared cold candidates to warm ones.** Sampling began at step ~3, charging kernel compilation and autotune to whichever candidates rotated first; the halving cull read the inflation as hopelessness and killed most of a 33-candidate space including the known winner (settled at step 73 where the pilot alone needed 165). A `Warming` state now blocks all comparison until two consecutive 8-step windows agree within 10% (cap 300 steps).
3. **The gate judged means by the wrong yardstick.** The decision compares means of ~30 step intervals; a mean's uncertainty is its standard error — √n ≈ 5× tighter than the raw per-step p5–p95 band the old gate used. A 4.2% difference could never clear the raw band, yet the mean it moved was resolvable all along. New gate: 3× the standard error of the mean difference (3σ because up to 2ⁿ candidates are tested per selection — multiple comparisons make phantom winners a guarantee at looser thresholds), plus a majority-of-rotated-passes check that cancels shared thermal drift, plus a "finalist round" that continues sampling only the top two when a result lands between 1σ and 3σ.
4. **Exhaustive enumeration is exponential and a live run cannot pay it.** Full-window discovery found 8 boundaries on attention → 2⁸ candidates → selection still running at step 3,000. Above 5 discovered cuts the planner now runs greedy forward selection: round 1 tries the reference, each single cut, and unfused; the round's winner seeds the next round; selection ends when the reference holds. Linear per round. Known limitation, stated in the code: an interaction where only a *pair* of cuts wins while each single does nothing would be missed — the exhaustive bench remains the instrument for that, and on everything measured so far winning sets are built from individually-winning cuts.

**Result, reproduced twice:** the live path chose an intermediate partition (`[0 1 2 3][4 5 6 7 8]`, settled ~step 646) and beat stock-full 76.33/76.68 s vs 78.15/78.51 s at N=1800 — ~2.3% with the full selection fee included, on the path that had never beaten anything.

Two follow-on defects surfaced the same day by re-running the other workloads against the fixed discovery, and both were fixed on their measurements:

- **Selection waited for evidence it already had.** The wider space pushed mlp1025's selection past a 400-step run's end — it never got to lock in its 19% unfused win, running at stock-full pace instead. Sequential testing fixed it: a decision check now runs at every pass boundary, with the classic early-look guard (5σ and unanimity across completed passes, against the final look's 3σ and majority). A 19% effect proves itself in one pass; a 4% effect fails the early bar and correctly continues. Measured: mlp settling moved from step 511 to step 121, same winner.
- **Exhaustive enumeration was then retired from the runtime entirely.** At five boundaries the exhaustive space is 33 candidates where greedy rounds need seven, and for zero or one boundary the two construct identical sets — so the exhaustive path bought nothing at any size the runtime meets. Always-greedy now; the bench keeps the exhaustive space as ground truth.

Final verified state, all four workloads through the final binary: attention picks the intermediate (settle ~446, 75.80 s vs stock-full 78.51 at N=1800, −3.5% fee included); mlp1025 picks no fusion (settle 121; at N=1200: 120.67 s vs stock-full 141.61 (−14.8%) and lucky-guess 117.26 (+2.9%, a ~3.4 s one-off fee)); chain and CNN keep Burn's plan with sub-second fees. One anomaly parked, not claimed: blaze's settled unfused rate on mlp (85 ms/step marginal) appears faster than stock's `max_explorations = 0` path (97.7 flat) — possibly the hard-disable avoiding config-path overhead; needs alternating runs before it is anything.

Blaze-core was explicitly exonerated: the bench drives core's own protocol to the 4.22%/5.3× result, core's 23 unit tests pass, and all four defects lived in the adapter's observation of Burn. Open gap recorded as a task: the runtime path still selects on speed alone and never fingerprints its winner — the bench fingerprints every candidate; the live path needs its equivalence gate before the claim is complete.

### 2026-08-24 — the definitive branch 2 table, N=1200, final binary: attention beats even the lucky guess

Run after all six planner fixes landed, at the length where selection amortises (N=400 sat below the new crossover and under-sold every scenario). Two repeats, medians, no warm-up for either arm, Blaze charged its full fee:

```
scenario     stock full   stock none      blaze    vs best    vs A/B
attention      52.510 s     54.296 s    51.730 s    -1.5%     -51.6%   BLAZE WINS
mlp1025       145.070 s    116.744 s   120.861 s    +3.5%     -53.8%
chain           3.764 s     54.132 s     4.574 s   +21.5%     -92.1%
cnn            18.375 s     43.315 s    19.021 s    +3.5%     -69.2%
```

The headline moved: **attention now beats stock's best setting outright with the whole selection fee included**, and that gap widens every step past 1200 — the first time the live path has beaten a lucky guess rather than merely the A/B cost. The three losses are one-off fees in absolute terms: cnn 0.65 s, chain 0.81 s, mlp 4.1 s. Chain's percentage stays large only because 1200 chain steps total 3.8 s. Against the A/B a real user runs to learn the right setting, Blaze wins every scenario by 52–92%. These rates are the provenance data the GUI simulator bundles.

### 2026-08-24 — what a Blaze "loss" actually is, decomposed

Raised by Caner against the branch 2 table's "1 win, 3 losses" framing, and the framing was the sloppy part. Blaze's total cost is exactly two terms with opposite characters:

```
blaze total = selection fee (one-off) + settled rate × steps

settled rate   can never lose: Burn's own pick is always in the candidate
               set, so refusing to beat Burn means choosing Burn. Worst
               case is a tie on rate.
selection fee  the only thing Blaze can ever lose, and it is bounded.
```

So the genuinely-bad cases are exactly the ones where the fee never gets repaid: training shorter than the crossover (~11 s of training on attention), and — until successive halving landed — a catastrophic candidate bloating the fee (the chain). There is no case where Blaze settles on a worse plan than stock. Downside bounded at the fee, upside grows with every step.

The raw-time "losses" in the branch 2 table are all the fee measured against a user who was gifted the correct setting for free.

### 2026-08-24 — the GUI is an interactive research platform, not a dashboard

Caner's vision, dictated 2026-08-24 in two passes and recorded here at full depth so none of the direction is lost (task #24). These are stated as initial thoughts, open to expansion — but the framing, the tab structure, the chart list, the opening-page content, the warm-up trick and the lightweight constraint are all explicit direction, not inferences.

**The framing, in his words rephrased minimally:** the entire app *is* the interactive research. Instead of a reader having to write code or run our scripts to test Blaze, they launch the app and everything is there — they interact with the research itself, watch Blaze win *and lose* against different options in real time, and read explanations of why it is winning or losing as it happens. The audience reaction it is built for: "oh yeah, you can really *see* this."

**The opening page is a readable abstract, not a menu.** First thing shown: a summary of the research — classical Burn does this; our solution does this instead; the expected result is this; the cases where you would want Blaze; the cases where Blaze does not make much sense. The honesty is deliberate and load-bearing: the app documents where Blaze loses with the same prominence as where it wins, exactly like the branch 2 table does.

**The opening animation is also the thermal warm-up.** The machine must be warmed before any comparison lane starts, or the first lane measured pays the cold-start penalty and the comparison lies. Caner's move: make the warm-up *be* the opening animation, so presentation time and thermal control are the same seconds. No lane ever starts cold.

**Three lanes, and the app opens on the best one — not lane order as narrated.** Numbering below is narrative order; the app's default tab is lane 3, because an app must open on its strongest material, not its worst:

```
lane 1  user guessed RIGHT   stock on the correct setting vs Blaze adaptive.
                             Blaze loses by the selection fee and the lane
                             shows it honestly — this is the anti-hype lane
                             that makes the other two credible
lane 2  user guessed WRONG   stock on the incorrect setting vs Blaze adaptive.
                             Blaze blows past it and the gap widens without
                             limit for as long as the run continues
lane 3  user CANNOT be right stock full ‖ stock none ‖ Blaze adaptive, three
        (the DEFAULT tab)    columns, on a workload where an INTERMEDIATE
                             partition wins. Both stock columns lose because
                             stock cannot express the winner at any setting.
                             Blaze finds it and overtakes both
```

**Layout: the columns do not take the whole app.** The live columns sit above; the lower portion of the window is charts, graphs and infographics describing what is going on as it goes on:

- **Cumulative training time, live.** Blaze's line starts flat (it has done no training while stock is already stepping) then behind, then visibly steeper — the viewer watches the slope difference before the lines cross.
- **The crossover prediction, drawn before it happens.** Total time is linear in steps (`total = fee + rate × N`, the measure-crossover.sh arithmetic), so from the first ~tens of steps the app fits each lane's line, extends all of them forward, and marks the intersection. At step 40 the viewer already sees the step at which Blaze will overtake — then watches the real lines reach it. Prediction first, confirmation live: the project's whole "derive it, then verify it" method as an animation.
- **Latency per step**, where the plan switch effects and the settled rates are visible directly.
- **Accuracy**, standing evidence that the faster plan computes the same answer — the equivalence claim rendered rather than asserted.
- **Explanations beside the numbers**: why the current lane is winning or losing, in plain words, drawn from the same category logic the planner already reports.

**Lightweight is a hard constraint.** No heavy engine in the background. The GUI is a pretty front-end over what the code already does — every number it displays already exists in the planner's and bench's output. It renders; it does not measure.

**The app stays agent-pilotable.** Explicit direction, 2026-08-24: having a GUI must not make the app something only a human at a screen can drive. Everything a viewer sees in a lane — the run, the columns, the chart data, the crossover fit — is also reachable through CLI flags (or similar), the way blaze-bench already is, so the agent can run and verify the exact scenario a human watches. Practically this is the lightweight constraint restated: if the GUI is a renderer over data the code already emits, then a headless mode is just printing that same data — and it doubles as the test surface, because a lane that cannot run headless cannot be verified by anything but eyeballs.

Open questions he explicitly left open: exact tab count (more lanes may earn a place), which workloads each lane runs, and how far the platform expands. Build order unchanged: after the runtime sensitivity gap closes (#26), because the default lane's adaptive column currently cannot find the intermediate on the live path.

**Pivot, 2026-08-24 (same day, settled in the design conversation): the GUI is an arithmetic simulator, not a runner.** The lanes never execute training. Every column is computed from the project's measured numbers — per-architecture, per-shape settled rates, selection fees, planner-state timelines — and drawn as if running. His reasoning, which is correct: the app exists to showcase a proven result, not to re-prove it; simulation makes three columns "run" simultaneously with zero GPU cost, allows 1×–25× speed control, pausing, and reconfiguring shapes on the fly — none of which a real run could offer. What this buys and binds:

- **Provenance is the honesty contract.** The simulator reads a bundled measurements file generated from real bench runs (rates, fees, decisions, stamped with machine + Burn revision). Measured shapes are labelled measured; custom shapes interpolate and are labelled as estimates. The chrome says "simulated from measured rates". The full evidence lives in the paper (planned for the personal website's paper section — tracked on Linear; LinkedIn posts to follow), not in the app.
- **Page 6 becomes the Experiment Designer**: choose an architecture (or compose ops), set width/depth/batch/seq, then watch full vs none vs adaptive race under the model. The interactive-research-platform promise, deliverable only because nothing real runs.
- **The stack choice survives**: egui confirmed (Bevy was only ever an example; Tauri declined). Launch via `cargo run -p blaze-gui`.
- **The three v1 lanes stay** as hard-set configurations; the Matrix page grows with the 4/4/4.
- **Fusion itself gets animated**: looping op-block animations showing what no fusion / full fusion / an intermediate partition *is* — with the intermediate reshuffling into a different legal partition on each loop, so the space's variety is visible without words.
- **The landing page is long, skimmable, animation-first**: one continuous prose arc (abstract → story → conclusion, no hard sections), carried by infographics so the gist lands by looking, not reading.
- Ignition/warm-up survives as the brand moment, shortened — with no real training behind the lanes, its thermal function is gone and it no longer gates anything.

## Rejected, with revival conditions

Keeping these so they are not re-argued in three months.

| Rejected | Why | What would revive it |
|---|---|---|
| Folding the autotune-key fix into Blaze | Different artefact, different risk profile; contorts scope | Nothing — decided and accepted 2026-08-23 |
| "Verified" in the project name | Implies formal methods the project does not do | An actual proof layer |
| Building the full `crates/` tree up front | Empty folders are not progress | Content that needs a home |
| Starting with architecture rather than measurement | The premise is unproven; architecture-first risks months on a dead gap | Gate passes |
| Claiming novelty of measurement-based fusion selection | FusionStitching (2020) and others got there first | Nothing — the honest claim is the *setting*, not the technique |
| Claiming Blaze improves model accuracy | Fusion changes rounding, not mathematics; any gain is seed noise | Nothing. See the README's control-variable section |
| Upstream PR as part of this project | Acceptance risk the standalone framing exists to avoid | A maintainer explicitly inviting one, after the fact |

---

## Traps

**The measurement traps are the ones that will actually bite**, because each produces a confident number that is wrong rather than an obvious failure.

- **Timing without an explicit device sync measures nothing.** GPU work is asynchronous; wall-clock around a dispatch times how fast Rust enqueues work.
- **Never measure plans in blocks** (`P0×100`, then `P1×100`). Thermal throttling on a laptop makes that a measurement of the cooling curve. Interleave and randomise.
- **Measure the noise band before measuring any difference.** Run one plan against itself ~20 times. Any gap smaller than that spread is unmeasured, not small.
- **Confirm the plan actually changed before timing it.** Use `FusionInspector` and the kernel dispatch count. A "different plan" issuing the same dispatch count changed nothing.
- **The sync-point trick contaminates its own measurement.** Forcing a readback between operations does chop the graph without a patch, but the sync's cost lands inside the number. Smell test only.
- **Forward-only covers roughly a third of a training step.** Screening result, never the published claim.
- **Two Burn checkouts, not one.** A single modified checkout compared against remembered numbers shares autotune caches and build artefacts, and the baseline stops being reproducible.
- **Gitignore the Burn checkout, track the patch.** Ignoring a modified checkout means the Burn-side work is saved nowhere and dies with the disk.
- **Burn moves fast in exactly this code.** A fusion search-engine refactor shipped recently. Pin revisions; expect the integration to rot; prefer speed over thoroughness on the integration layer.

### Traps confirmed by walking into them (2026-08-23 session 2)

- **Observation contaminates the measurement.** Turning Burn's fusion logger on to stdout to read a plan back moved the median from 0.4886 → 0.6828 ms and took the noise band from 8.5% → 22.5%, because the writes land inside the timed region. Plan readback and timing are separate runs, permanently.
- **A "different plan" is frequently the same plan.** `max_blocks = 1` produced a byte-identical partition to the default on the small MLP — same `score=410, 3 ops`. Timing them would have yielded a confident number about nothing. Confirm the plan changed *before* timing it.
- **Min/max is not a usable noise band.** It reported ±8.5% on a run whose interquartile spread was 1.5%; with a few dozen samples the extremes are unstable. A threshold that swings 5× on re-measurement cannot gate a decision. Use half the p5–p95 spread.
- **A workload too small to have a plan space cannot answer the question**, and looks fine while failing. The first MLP was five operations and matmul-dominated, capping recoverable headroom at ~1%. Measure what fusion is *worth* on a workload before hunting for a better plan on it.
- **Burn's config is a process-global singleton**, so plans cannot be switched inside one process. Every plan comparison is across processes, and the interleaving that protects against thermal drift has to live in the driver script.
- **`flush` and `sync` are both required and neither is sufficient.** Burn's fusion backend buffers operations to build optimisations; GPU execution is async on top of that.
- **A shell redirect opens its target before the script's own `mkdir` runs.** Cost one failed sweep.

---

## Operating manual

- **`README.md` is canonical for design.** This file is canonical for state and decisions. When they disagree about *what the project is*, the README wins; about *where it stands*, this file wins. Fix the disagreement rather than living with it.
- **Update this file in the same change that makes it stale.** Especially the verified/unverified ledger — promoting a row from unverified to verified is the single most valuable edit anyone will make here.
- **Every number gets its provenance.** Which machine, which Burn revision, which autotune level, how many samples, and the noise band it was measured against. A figure without those is not a measurement.
- **British English**, matching the rest of the portfolio.
- Blaze is a **standalone research repository**, not a Burn fork and not a Burn contribution. Keep the intellectual core visibly in `crates/`, and keep Burn-side changes to integration hooks.

---

## Next actions

The first session's list is complete. Steps 1–5 — Burn on Metal, plan readback, fused-vs-unfused, the noise band, and a forced alternative plan — all landed on 2026-08-23. The Discord step was killed by decision.

What remains, in order:

```
1. Build the patched binary and prove the veto mask reaches genuinely
   intermediate partitions — verified through the fusion log, NOT by timing
2. Prove the zero-mask invariant: with BLAZE_VETO_MASK unset, timings must be
   statistically indistinguishable from the unpatched binary. Without this the
   "burn_pick" arm is not Burn's behaviour and every comparison is void
3. Sweep the veto space on the residual MLP: does any intermediate partition
   beat Burn's greedy pick past the band, on any shape?
4. If yes — the gate is passed on the project's own terms, not just the
   endpoints. Record it, then decide whether v2 starts
5. If no — extend to the CNN and reduction workloads before concluding.
   A negative on one topology is not a negative on the technique
```

**Step 2 is the sleeper now**, replacing the noise band. The patch touches `merge_two`, which is on the path of every fusion decision Burn makes. If the zero-mask path is not genuinely inert, the baseline arm silently stops being stock Burn and every number in the project becomes a comparison against a mutant. The module is written to short-circuit before any observable side effect, and that claim needs measuring rather than trusting.

**The instrument question is settled.** The noise band was the thing that could have killed the measurement design; on the residual MLP it is ±0.22% within a run and ±0.5–0.7% across alternating rounds. Wall-clock timing resolves ~1% effects reliably here, so the fallback to dispatch counts and GPU timestamps is not needed.

---

## The v2 plan — blaze-core

### Step 0 gates the design: can a plan be switched inside one process?

**Measured 2026-08-23: currently no.** Four alternating phases flipping the veto mask between 0 and 50 on the attention stack measured 42.976, 42.922, 43.002 and 43.311 ms — a 0.30% spread on plans known to differ by 4% across processes. The merge log shows why: all 21 accepted merges occur during phase 1 and none afterwards. Burn explores once, caches the plan, and never reconsults the mask.

The fix looks reachable but is **unverified**. `ExecutionPlanStore<O>` lives at `burn-fusion/src/stream/store/base.rs` and `policy.rs:118` already carries a `reset`. Adding an invalidation hook — clearing the store, or a generation counter every lookup compares against — should restore in-process switching. Proving that is the first piece of v2 work, because the two outcomes produce different cores:

| | in-process works | in-process does not |
|---|---|---|
| candidate evaluation | interleaved, milliseconds each | one process each, 1–2 s |
| thermal drift | cancels properly | handled only by round rotation |
| guard layer | a v3 concern | **a v2 blocker** — re-measuring on every process start is unaffordable |
| core complexity | one loop | process orchestration plus aggregation |

### What blaze-core owns

Six responsibilities, held centrally so a newly added architecture cannot get them wrong — every one of them was got wrong by hand at least once during v1:

1. **Enumerate** — instrument the merger for real cut points, then all 2ⁿ clusterings, plus the ops-per-kernel axis.
2. **Measure** — warm-up, flush and sync, interleaving, median-of-medians, noise band.
3. **Verify** — fingerprint every candidate. A plan that changes predictions is rejected however fast. This is a hard gate rather than a warning: the one winner measured so far was bit-identical, and that is luck to confirm rather than design around.
4. **Select** — the fastest verified candidate that clears the band.
5. **Guard** — record the conditions under which the answer stays true: shape, dtype, layout, alignment, device, Burn revision.
6. **Report** — category, the exact clustering, speedup, equivalence verdict, and the break-even training duration.

### Crate layout

```
crates/
├─ blaze-core/     the planner. Depends on burn-ir ONLY, never burn-fusion,
│                  so Burn's fusion path calls into it and no cycle forms.
│                  Keeps the README's 75–85% Blaze / 15–25% Burn split.
├─ blaze-burn/     the thin adapter Burn calls
└─ blaze-bench/    the existing rig, becoming a consumer of the core
```

Files inside `blaze-core` are named for the work they do: `enumerate_partition_space`, `measure_candidate_plans`, `verify_plan_equivalence`, `select_winning_plan`, `describe_plan_outcome`, and a `guard/` subfolder for the contract definition and its check.

### Vendor layout, and a mistake to undo

The Blaze patch was applied to `vendor/burn-stock`, which was supposed to stay pristine as the baseline. Nothing is lost — all 357 lines are tracked in `patches/burn.patch` — but the arrangement should be corrected before v2:

```
vendor/burn-stock    re-cloned pristine at 2c06be35   the BASELINE, never edited
vendor/burn-blaze    same pin + patches/burn.patch    the TREATMENT
```

v1 genuinely did not need two checkouts, because both arms shared one binary and sharing it removed a variable rather than adding one. v2 compares stock Burn against Blaze Burn, which is exactly when the second checkout earns its place.

### The intended user experience

No model code changes. One line in `burn.toml`:

```toml
[fusion]
planner = "adaptive"
```

The device constructor, the network and the training loop are untouched. This is preferred over a new device type because an existing project opts in and reverts by editing one line, and because the fusion configuration already lives in this file.

### Build order

```
0. cache-invalidation spike        gates the design — do first
1. re-clone burn-stock, create burn-blaze
2. blaze-core: enumerate, measure, verify, select
3. blaze-bench becomes its consumer; add the `adaptive` arm
4. the guard layer (urgency set by step 0)
5. the 4/4/4 architecture sweep — cheap once each architecture is one file
```

---

## Place in the whole

Blaze sits in the systems-plus-ML corner of the portfolio, alongside the merged Burn A-FINE contribution (PR #4894) that established familiarity with this codebase, NeuroDrive's differential testing and numerical kernels, and the tModLoader profiler's instrumentation work.

It is tracked as **CAP-234** in the Linear Incubator, status Planning. Its sibling **CAP-235** holds the upstream autotune-key work, deliberately out of scope here and the pivot target should this project's gate fail.

**The deliverable is the write-up, not the repository.** A fourth impressive repo nobody reads converts to nothing. Publication is part of the definition of done, not an epilogue.
