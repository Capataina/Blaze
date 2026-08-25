# networks — the architectures under test

Each subfolder here defines one network whose only job is to present Burn's fusion engine with a particular **shape of fusion problem**. These are not models anybody would deploy, and their accuracy is irrelevant except as a control variable.

## Why a set of architectures rather than one, and why these

The four below are the founding set, each classified by measurement. Ten more were added on 2026-08-24 across three waves — the classification sweep's four, batch 1's five, and batch 2's single control — and all but two of the fourteen now carry a measured category. The reasoning in this section is what every one of them was chosen against.

Testing one architecture risks a false negative that would kill the project wrongly. If an MLP shows no exploitable gap, that could mean the cost model is fine — or it could mean an MLP is simply not the kind of graph that exposes a bad fusion decision. You cannot tell those apart from one workload, and a false negative is the expensive failure here because it ends the project.

The MLP alone did give a flat answer: all 32 of its legal partitions landed within 2% of each other while the unfused endpoint won by 18%. The diagnosis is that the MLP is **matmul-dominated** — matmuls are compute-bound and CubeCL already autotunes them hard, so the fusion decision was arguing over a small slice of the runtime. That is the measurement that turned one workload into four.

So the four are chosen as **fusion topologies, not as models**, each posing a different shape of decision:

```
                    dominant op    fusion structure        what it stresses
mlp/                matmul         elementwise chains,     the common case; the
                                   reductions, joins       calibration workload
elementwise/        mul/add/tanh   one long fusable run,   fusion SIZE as the only
                                   no reduction at all     variable, memory-bound
attention/          matmul         fusion ACROSS a         the hardest legal cut
                                   reduction boundary
convolutional/      conv           layout + spatial        Burn's placeholder score
                                                           lives in this family
```

The choice paid off in a way a single workload could never have shown: **the value of fusion spans three orders of magnitude across these four**, from refusing to fuse the chain costing 15× to insisting on fusing the MLP at width 1025 costing 19%, and each family put its winner in a different place. The result matrix itself lives in the root `CLAUDE.md`, which owns every project result number; it is not restated here.

## The map

```
networks/
├─ CLAUDE.md        this file — the whole comparable set, and why it is a set
├─ mod.rs           the `Architecture` enum, the `parse`/`all`/`name`/`topology`
│                   surface, and the re-exports. A CLOSED enum rather than a
│                   string match, because an earlier `&str` match with a
│                   catch-all arm ran the MLP for every unknown name
├─ mlp/             the common case, and the calibration workload
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_residual_feedforward_stack.rs    LayerNorm, Linear, Gelu, Linear,
│                                             residual add, ×depth. MATMUL-
│                                             DOMINATED, which is why its plan
│                                             space is flat — and the source of
│                                             the width-ALIGNMENT finding
├─ elementwise/     fusion size isolated as the only variable
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_elementwise_chain.rs             (mul, add, tanh) ×N, no matmuls at
│                                             all. Memory-bound by construction
├─ attention/       the headline result lives here
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_attention_block.rs               QK^T → scale → softmax → @V → proj.
│                                             Matmuls around a REDUCTION
├─ convolutional/   layout and spatial fusion
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_convolutional_network.rs         conv3×3 → relu → pool2, ×depth. The
│                                             family carrying Burn's literal
│                                             `TODO: proper score calculation`
├─ squeeze_excitation/  CLASSIFIED FULL FUSION — reduce-then-broadcast with no
│  │                    matmul anywhere in it. Built as an INTERMEDIATE
│  │                    candidate; measurement said otherwise, on both axes
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_squeeze_excitation_block.rs      MBConv: expand 1×1 → depthwise 3×3 →
│                                             global avg pool → FC → sigmoid →
│                                             channel scale → project 1×1 +
│                                             residual, ×depth
├─ group_norm/      CLASSIFIED FULL FUSION — two chained reductions per block.
│  │                Also built as an INTERMEDIATE candidate, and also not one
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_group_norm_tower.rs              conv3×3 → hand-rolled group
│                                             statistics (mean, then variance of
│                                             the centred tensor) → broadcast
│                                             normalise → scale/shift → relu +
│                                             residual, ×depth
├─ gemm_epilogue/   UNCLASSIFIABLE so far — matmul-dominated, almost no legal
│  │                partition space. It reproduced the original workload's
│  │                DEFECT rather than its result: fusion is worth less than
│  │                the noise band, so nothing measured through it settles
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_gemm_epilogue_stack.rs           matmul → relu ×depth → matmul, a
│                                             reconstruction of the ORIGINAL
│                                             five-op MLP this project started
│                                             with, at the shape that produced
│                                             the reproduced 21.5% unfused win
├─ depthwise_separable/  CLASSIFIED FULL FUSION — two memory-bound conv stages,
│  │                     nothing compute-bound between them. The one candidate
│  │                     that landed exactly where the packet predicted
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_depthwise_separable_stack.rs     MobileNet-style: depthwise 3×3
│                                             (groups = channels) → pointwise
│                                             1×1 → relu, ×depth, no residual
│
│  ── batch 1 of the evidence-matrix campaign, built and classified 2026-08-24 ──
│
├─ layernorm_seam/  CLASSIFIED FULL FUSION — +10.63% at 16.1×, merge space
│  │                exhausted. The reduction species with the MATMUL REMOVED, so
│  │                it stands to `attention/` as `elementwise/` stands to `mlp/`.
│  │                Its two "cut points" turned out to be forward-pass seams the
│  │                harness itself creates: within a pass carrying ninety-six
│  │                reductions Burn forms ZERO merge boundaries
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_layernorm_seam_stack.rs          LayerNorm seams ×depth, no matmul
├─ qk_rmsnorm/      CLASSIFIED INTERMEDIATE — −4.40% at 17.4×, the campaign's
│  │                second interior optimum. Attention's matmul sandwich held
│  │                fixed with the reduction count raised one → five, in a third
│  │                reduction species (RMSNorm: no mean-centring, one reduction
│  │                per site). Four cut points `{2, 4, 10, 11}`, FLAT at every
│  │                depth — more reductions, FEWER boundaries than attention
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_qk_rmsnorm_block.rs              QK-RMSNorm transformer block ×depth
├─ contrastive_head/  CLASSIFIED NO FUSION — −3.14%. Attention's matmul-softmax-
│  │                  matmul sandwich ALONE, with the projections, per-head
│  │                  structure and `[batch, seq, seq]` score matrix removed, so
│  │                  a result either generalises the mechanism or narrows it.
│  │                  Softmax runs over the BATCH axis of a square similarity
│  │                  matrix, making batch the only quadratic dimension
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_contrastive_similarity_head.rs   similarity head, `BLAZE_EMBED`
├─ moe_gate/        CLASSIFIED INTERMEDIATE — −11.35%, the LARGEST interior
│  │                margin this project holds. The first family here to pose a
│  │                BRANCH: one gate output feeding several independently-fusable
│  │                expert chains rejoining at a weighted sum. The mixture is
│  │                DENSE by design — top-k routing would let the operation graph
│  │                vary per step, and the whole method rests on it being fixed.
│  │                Three cut points `{2, 4, 9}`, invariant across E; the winner
│  │                cuts b2. `BLAZE_EXPERTS`
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_moe_gate_block.rs                dense MoE gate block ×depth
├─ aligned_norm_gelu/  CLASSIFIED FULL FUSION — +19.16% at 12.8×, both axes. The
│  │                   FALSIFICATION TEST: every other family was built to find
│  │                   something, this one to try to break the width-alignment
│  │                   claim before it ships in a paper. Aligned width 4096, no
│  │                   residual, GELU swapped in. One cut point `{17}` — the
│  │                   merge axis is nearly inert, which is why the ops axis had
│  │                   to agree before the verdict was taken
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_aligned_norm_gelu_stack.rs       LayerNorm → GELU ×depth, no residual
│
│  ── batch 2's discriminator, built 2026-08-24 ──
│
└─ shared_trunk/    BUILT, NOT YET CLASSIFIED — batch 2's DISCRIMINATOR, and the
   │                first family here built as a control rather than a candidate.
   │                `moe_gate/` with the gating softmax and the weighted join
   │                deleted: one reduction trunk, N ungated sibling heads, a
   │                plain sum. Exposes SIX cut points, twice moe's three
   ├─ mod.rs                                  family doc + re-exports
   └─ define_shared_trunk_block.rs            LayerNorm → heads ×(Linear, Gelu,
                                              Linear) → unweighted sum +
                                              residual, ×depth. `BLAZE_HEADS`
```

**The classification sweep's four were built as candidates on 2026-08-24 and classified the same day.** `squeeze_excitation/` and `group_norm/` came from the research packet's two strongest *intermediate wins* leads; `gemm_epilogue/` and `depthwise_separable/` from its top *no fusion wins* and *full fusion wins* leads. Three now carry a measured category and one does not, and the split between those two groups is the interesting part rather than a bookkeeping detail — see *what the four candidates actually posed* below. The numbers behind every verdict live in `../../CLAUDE.md`'s classification table, which owns them.

**The map above is complete against `mod.rs` as of 2026-08-24** — fourteen families, matching `Architecture::all()` and the fourteen subfolders on disk. It had been six short for a day: the batch-1 five landed in `685e0c5` without an entry here, and `shared_trunk/` was drawn on arrival while they were left recorded as a known gap. The lesson is the one this folder keeps paying for — a gap recorded in prose beside a structure is a gap that survives every reader who trusts the structure.

**`define_multi_layer_perceptron.rs` no longer exists.** It was renamed to `mlp/define_residual_feedforward_stack.rs` when the flat file list became one subfolder per family; anything still pointing at the old name is stale.

**Every classification in this file — every "CLASSIFIED FULL FUSION", "CLASSIFIED INTERMEDIATE", "CLASSIFIED NO FUSION" label in the map above and in the current-state summary below — is a property of the forward graph on random weights, never a claim about training.** `../CLAUDE.md`'s *"Since 2026-08-24 the crate carries a second, differently-shaped thing"* section and its training-regime class map are the reframe this file inherits without restating: adding a backward pass changes the merge decision set itself on every architecture measured (cnn 0 → 16 boundaries, mlp 5 → 51, attention 5–8 → 99), and the training-regime verdict on a shape can differ from — and has differed from, on `attention@257` and `attention@258` — the forward-only verdict this file records. Read every classification below as "this is what the forward graph does", not as "this is what the architecture does when trained".

## Current state — 2026-08-25

**Fourteen architectures exist; twelve are classified, all classifications forward-only.** The count went four → eight → thirteen → fourteen inside 2026-08-24: the classification sweep added four, batch 1 added five, and batch 2's `shared_trunk/` a fourteenth. Only two carry no settled category — `gemm_epilogue/`, which is *unclassifiable* at both shapes tried for a reason that is itself a result rather than an absence of one, and `shared_trunk/`, which has never been timed at all.

The classification sweep turned candidates into members and left the matrix badly lopsided; batches 1 and 2 then moved it, and the intermediate column is no longer the thinnest thing in it:

```
full fusion    chain · cnn · se · gn · dws · mlp@1024        8 members — still OVER-FULL
               · lnseam · lngelu
no fusion      mlp@1025 · contrastive                        2 architectures
               (mlp@2049 provisional ×6)
intermediate   attention · moe · qk                          3 architectures
               (gemm_epilogue provisional only)
unclassified   shared_trunk — BUILT, screened at 6 cut        awaiting a quiet machine
               points {2,5,6,7,9,14}, NOT measured
```

**`qk_rmsnorm/` is a settled intermediate architecture, and this reverses a claim batch 1 recorded.** Batch 1 graded it *provisional* and this folder carried a sentence saying it must not be quoted as a second intermediate architecture. That was falsified on 2026-08-24 (batch 2, commit `4604bc7`): re-run on a quiet machine it resolved at −3.82% (3.9×) and then −4.40% at **17.4×**, same winning plan both times, bit-identical. Its batch-1 bands were contention in the framework's-pick arm, not a property of the workload — the same arm measured 0.27% once the machine was idle. The provisional wording has been corrected wherever it appeared here rather than left standing under a notice; the reversal is kept as a record because the *reason* it was wrong — an arm-asymmetric band read as a workload property — is a mistake worth not repeating.

**The two thin columns filled, and not through the mechanism that was predicted.** The classification sweep's four all landed full fusion, and the reading taken then was that a settled non-full-fusion verdict needs either an *alignment* mechanism (the MLP's odd width) or a *reduction-boundary* mechanism (attention's softmax) — three of the four had posed a reduce-then-broadcast boundary Burn offers no merge decision at, and the fourth a fusion envelope too small to measure inside. Batch 1 then filled both columns anyway: `contrastive_head/` resolved **no fusion**, and `moe_gate/` and `qk_rmsnorm/` both resolved **intermediate**. What batch 2 established is that the winning cut in the two new intermediates is neither alignment nor a reduction boundary but the **Linear bias-add epilogue seam** (`b2`) — a mechanism nothing in the packet predicted, and one that does not transfer to attention. `../../CLAUDE.md` owns that section.

All fourteen run on Metal and all fourteen are driven by both arms — `blaze-bench` (patched Burn) and `blaze-baseline` (pristine Burn), which shares this folder **by source** via `#[path]` rather than as a crate dependency. A network is selected at runtime with `BLAZE_NETWORK`, verified against `mod.rs`'s `Architecture::parse` (`mod.rs:143-156`) and its four call sites in `main.rs` (130, 150, 175, 252 — the first and last reject an unknown name, the middle two fall back to attention):

```
BLAZE_NETWORK=mlp          or  residual      default when unset: attention
              chain        or  elementwise
              attention
              cnn          or  convolutional
              se           or  se_block, squeeze_excitation
              gn           or  groupnorm, group_norm
              gemm         or  gemm_epilogue
              dws          or  depthwise, depthwise_separable
              lnseam       or  layernorm_seam        ── batch 1 ──
              qk           or  qk_rmsnorm
              contrastive  or  contrastive_head
              moe          or  moe_gate
              lngelu       or  aligned_norm_gelu
              trunk        or  shared_trunk          ── batch 2 ──
```

The accepted list in the binary's own error message is derived from `Architecture::all()` rather than retyped, so it cannot drift from this enum the way the two hard-coded literals it replaced did.

An unrecognised name is an error rather than a silent fallback — that is the whole reason `Architecture` is a closed enum.

The **founding four** have also been run end to end through the live runtime planner, not only the bench; the ten added on 2026-08-24 have not, and are bench-only so far. What the final binary picks on each of the four, and at what selection fee, is recorded in the root `CLAUDE.md`'s decision record. **Do not copy those numbers here** — one fact, one owner.

## The mechanisms, and which network targets which

The operator-fusion literature names mechanisms by which *partial* fusion can beat *full* fusion. Each non-MLP network was built to target one. The evidence for each is graded against `research/Fusion Policy Candidates For The 4-4-4 Matrix.md` (2026-08-24), which read its sources as primary PDFs rather than as search snippets.

| Mechanism | Why it produces an interior optimum | Network | Evidence |
|---|---|---|---|
| **Register pressure** — each fused op extends the lifetime of inputs, temporaries and partial sums until values spill to local memory | fusing more helps until it suddenly doesn't | `elementwise/` | Mechanism confirmed on this hardware — Apple Tech Talk 111373, quoted in the packet: "The GPU lowers occupancy to keep registers on chip… excessive eviction and data thrashing" |
| **Reduce-then-broadcast** — a reduction cannot emit its first output until it has consumed its last input, so fusing across it forces the whole intermediate to stay live | the hardest legal fusion boundary is exactly where the cost turns over | `attention/` | Medium — AStitch (ASPLOS '22) names this as one of two patterns compilers mishandle. See the caveat below |
| **Layout and data movement** — relayout cost depends on size and alignment, which a constant score cannot see | Burn scores this path as a literal `100` | `convolutional/` | Medium — the `TODO: proper score calculation` is in Burn's own tree; TensorRT#4677 reports the forced-transpose cost externally |
| **Reduce-then-broadcast, without a matmul** — a global spatial pool collapses `[b,c,h,w]` to `[b,c,1,1]`, and the excite multiplies it straight back out | tests whether attention's interior optimum is a property of *attention* or of the *boundary*; if the mechanism is real it must reproduce in a graph made of convolutions | `squeeze_excitation/` | **MEASURED AND FALSIFIED, 2026-08-24.** The packet graded it speculative-but-mechanistically-strong and predicted an interior optimum. Full fusion won, on both axes. The prediction was the reasonable one and it was wrong, which is the small novel result the packet said measuring it would produce — just with the opposite sign |
| **Two chained reductions** — normalisation statistics reduce, broadcast, then reduce again over the broadcast output | AStitch says compilers fail this in *both* directions — redundant recompute or refusal to fuse — which is a claim that neither endpoint is right | `group_norm/` | **MEASURED AND FALSIFIED, 2026-08-24.** AStitch (ASPLOS '22) names the pattern and the packet graded it Medium. Full fusion won, on both axes, at a well-resolved shape — the losing intermediate sat at +0.04% against a ±0.84% band, which is flat rather than merely unproven. AStitch's caveat now bites harder than it read on paper: it is evidence the *diagnosed problem* is real, and this measurement is evidence the problem does not surface as a partition choice **in Burn**, whatever it does in the compiler AStitch studied |

### The mechanism claim that was killed, and why it is recorded rather than deleted

**Until 2026-08-24 the attention row read: "Nested matmuls — reported to degrade GCN/GraphSAGE under full fusion, with partial fusion staying better." That claim is a search-engine confabulation and must not be revived.**

The primary source it was attributed to says the opposite. FuseFlow (ASPLOS '26), read as a full PDF, shows in its own Figure 4b that its **maximal-fusion configuration wins 2.63× on GCN** — the inverse of the claim citing it. FuseFlow also targets reconfigurable dataflow hardware rather than GPUs, so it could not have supported a GPU claim either way. No GPU-specific paper measuring GNN fusion regression was found in either direction; the packet's status for it is *open question, weakest candidate, deprioritised*.

This is recorded rather than silently removed because a deleted lead is a lead that gets re-proposed in three months, and this one is one search away from looking authoritative again.

**The attention result is untouched by this.** What changed is the literature justification for *why* the win happens, not the win. An intermediate partition really is the global optimum on the attention stack: −4.2% against Burn's pick, beating both endpoints, reproduced, at 7–17× the noise band, and bit-identical to Burn's own output. That is Blaze's own measurement and it depends on no external paper. The better-sourced explanation is the reduce-then-broadcast / register-pressure mechanism above, which is what the softmax boundary actually is.

**Two caveats the packet attaches, and this folder inherits:**

- **AStitch supports a narrower claim than Blaze's.** It frames reduce-then-broadcast as a compiler defect fixable by smarter codegen, and never tests whether an externally *measured* partition beats a compiler's best static choice. It is evidence the diagnosed problem is real, not that measurement is the fix.
- **Nearly all quantified fusion-tradeoff literature is CUDA-specific.** The mechanisms transfer to Metal; every numeric threshold in that literature is an NVIDIA number, not an M5 number.

That second caveat retires a sentence this file used to carry: *"reported crossovers sit around three or so fused kernels."* No primary source for that figure was found, and even if one exists it would be an NVIDIA threshold. Treat mechanisms as transferable and thresholds as not — measure the crossover here rather than importing one.

Verified absent, 2026-08-24: the untraceable 16.5×/39.1× fused-LayerNorm figure flagged in `9688b56` does **not** appear anywhere in this folder's memory. Do not introduce it.

**Terminology trap worth recording, because it is one search away.** "Intermediate fusion" in the general ML literature means something entirely different — combining *modalities* (image, text, audio) at a middle layer, as opposed to early fusion (concatenated inputs) or late fusion (combined predictions). That is a model-architecture question with no connection to kernel fusion. Searching the phrase returns confident, correct, irrelevant answers about multimodal models. The right search terms here are **operator fusion**, **kernel fusion**, **fusion planning**.

## Two endpoint-category candidates, added to fill the thinnest columns

The mechanisms table above is about the *intermediate wins* row and the reduce-then-broadcast mechanism that produces it. `gemm_epilogue/` and `depthwise_separable/`, both added 2026-08-24, are a different kind of addition: they do not test for an interior optimum, they test whether one of Burn's own endpoints — fuse everything, or fuse nothing — is already correct on a second instance, so the 4/4/4 matrix's thinnest two rows stop resting on one architecture each.

| Candidate | Category | Mechanism | Evidence |
|---|---|---|---|
| `gemm_epilogue/` | (a) no fusion wins | A hand-fused elementwise epilogue can be worse-tuned than the vendor GEMM it replaces — the fusion engine is not a GEMM autotuner | Medium — Colfax CUTLASS notes: "replacing cuBLAS for an individual GEMM may not always be profitable". The packet notes this "matches Blaze's own 21.5% unfused win on the 5-op MLP @ batch 1024" |
| `depthwise_separable/` | (b) full fusion wins | Both stages (depthwise 3×3, pointwise 1×1) are memory-bound; fusing deletes the depthwise intermediate from memory traffic entirely | High — [ACM 2024](https://dl.acm.org/doi/fullHtml/10.1145/3677333.3678153) |

**`gemm_epilogue/` is a reconstruction, not a fresh design.** It is this project's own original five-operation workload — `matmul -> relu -> matmul -> relu -> matmul` — the one that was deleted from `mlp/` and replaced with the residual feed-forward stack once it was shown to be too small to answer the project's *general* question (see "The trap that produced this folder's design", below). It was never a wrong instrument for the *narrower* question of whether full fusion can lose outright: at batch 1024 × width 512 it produced this project's reproduced 21.5% unfused win, recorded in the root `CLAUDE.md`'s decision record. That result previously had no permanent home in the repertoire. `gemm_epilogue/`'s default shape (`batch: 1024, width: 512, depth: 2`) is exactly that shape, so re-running the measurement against this file is re-running the original result, not a new one.

Both are smoke-tested only, exactly like `squeeze_excitation/` and `group_norm/`: they build in both arms, produce finite output on a repeated forward pass, and nothing about them belongs in the result matrix until a fusion measurement is taken.

## What the four candidates actually posed, once measured

The classification sweep of 2026-08-24 is the first time this folder's *predictions* were graded rather than its networks merely run, and three of the four predictions were wrong. The pattern in how they were wrong is worth more than any single verdict.

**Burn does not offer a merge decision at a reduce-then-broadcast boundary in a convolutional graph.** This is the finding that explains both falsifications at once, and it is a fact about the framework rather than about the hardware. Discovered cut points, from the planner's own instrumented runs:

```
attention              5-8 cut points    the interior optimum lives here
residual MLP           5 cut points      the alignment cliff lives here
                                         {2, 7, 9, 11, 12} — CORRECTED 2026-08-24,
                                         this line read "2" and was wrong
squeeze-excitation     1 cut point       at depths 2, 4 AND 6 — it does not grow
group-norm tower       1 cut point
depthwise-separable    1 cut point
CNN                    0 cut points      recorded earlier; the original instance

  ── batch 1, measured 2026-08-24 with scripts/screen-cut-count.sh ──
qk-rmsnorm             4 cut points      {2, 4, 10, 11} — FLAT at every depth
moe gate               3 cut points      {2, 4, 9}
layernorm seam         2 cut points      {434, 866} out of 48 seams
contrastive head       2 cut points      {2, 4}
aligned norm+gelu      1 cut point       {17} — merge axis nearly inert

  ── batch 2, measured 2026-08-24 with the same screen ──
shared trunk           6 cut points      {2, 5, 6, 7, 9, 14} — TWICE moe's, and
                                         FLAT at every depth 1/2/4/8 and every
                                         head count 2/4/8. b2 is present
```

**The single most surprising number in that table is qk-rmsnorm's, and it is worth stating as a finding rather than leaving as a row.** That graph carries five reduction sites per block against attention's one — forty in total at depth eight — and it forms *fewer* merge boundaries than attention does. Measured at matched shapes (`b8 s256 dim256`, both architectures, both depths): attention 7 cuts, qk-rmsnorm 4.

The depth sweep is sharper still, and it was the control that made the comparison readable:

```
depth       1     2     4     8
attention   3     6     7     7      grows with repetition, then saturates
qk          4     4     4     4      flat — the same {2, 4, 10, 11} every time
```

Attention's plan space grows as blocks are stacked and saturates at seven. qk-rmsnorm's does not grow at all: the identical boundary set appears at depth one and never changes, so every extra block is absorbed into structure the merge machinery has already decided about. **Reduction count and cut count are not the same quantity, and adding reductions can lower the second while raising the first.** Whatever produces attention's rich merge structure, it is not simply "there are reductions here".

That kills the cheapest reading of the wave-2 hypothesis — that more matmul-sandwiched reductions mean a bigger plan space to search — and it does so with a control rather than an argument.

**The MLP row above was wrong until 2026-08-24 and is worth a sentence, because this table is what routes a candidate between the two axes.** It read "2 cut points" while the root `CLAUDE.md`'s decision record — the primary source, and the run that made the exhaustive 32-partition sweep possible — records "8 accepted merges at 5 distinct boundaries: {2, 7, 9, 11, 12}". The error was caught by `../../../../scripts/screen-cut-count.sh --calibrate`, which exists to check a discovery instrument against known graphs and instead caught the known graph being misrecorded. The screen reproduces `{2, 7, 9, 11, 12}` exactly, at width 1024 and 1025 alike, so the correction rests on matching boundary ids rather than on a matching count. Nothing measured moves: 2⁵ = 32 is what was actually swept, so the sweep was always against five boundaries and only this summary line disagreed. The general lesson is the one this folder keeps relearning — a summary of a measurement is not the measurement, and the summary is what later work routes by.

A merge-axis sweep on a one-cut graph compares two plans. It is not a search that came back empty, it is a search with almost nowhere to go — and it will report "the framework's own plan held" in exactly the tone it would use after exhausting a large space. So the reduce-then-broadcast mechanism was never really put to the question on the merge axis: attention's softmax sits between two matmuls and Burn forms separable blocks around it, while SE's global pool sits inside a run of convolutions that Burn fuses into essentially one block regardless.

That is why both were re-run on the **ops-per-kernel axis**, where the register-pressure mechanism actually lives and where a one-cut graph still has a real space. Both were monotonic: uncapped fastest, every cap slower, no interior optimum. Only after both axes agreed was either called full fusion. `../../../../scripts/sweep-ops-per-kernel.sh` is the driver, and its commit body carries why that axis needs a script rather than a branch.

**`gemm_epilogue/` reproduced the original workload's defect rather than its result, and that is the honest reading.** It was built to recover this project's 21.5% unfused win by reconstructing the deleted five-operation MLP at the shape that produced it. At that shape the whole workload runs in 3.5 ms and the per-sample band is ±10%, so fusion's own worth (+9.62%) sits inside the noise — the workload cannot answer any question, which is precisely the diagnosis that got the original retired as a calibration instrument in the first place. Scaled up to `b1024 × w2048 × d8` it produced an apparent 5.46% intermediate win, reproduced at 7.56% with the same winning cut, and **it is recorded as provisional rather than as a member** because the fusion envelope is still inside the band at that shape and the signal-to-noise never exceeded 1.1×. Three wins at 1.2–1.8% have already evaporated on reproduction in this project; a 1.1× result is not evidence, however tidily it prints.

**The width-sensitivity finding does not generalise to convolutions, and its mechanism was misnamed until 2026-08-24.** Two separate probes, with two different strengths of answer, plus a correction to what the effect actually tracks — see the subsection below before quoting any of this.

Across architectures: depthwise-separable at 65 channels behaves like 64 — full fusion wins either way, +7.75% against +10.23%. So this is not a universal alignment law and must not be written up as one. Scope that claim precisely, because the probe can only see what it could resolve: at a ±2.10% band it rules out a flip *of the magnitude the MLP shows* (−17%), not a subtle one, and it was taken under machine contention.

Within the MLP: width 2049 puts no-fusion fastest in all six runs now taken (−5.19%, −5.21%, −4.06%, −5.72%, −4.81%, −4.52%) but has resolved past its band in only one, so it stays provisional. The direction is settled at six of six; the magnitude is stable near −5.00%; the resolution is at the instrument's floor for that shape. `../../CLAUDE.md` owns the full six-run table.

### "Parity" was the wrong word, and the corrected claim is stronger in one architecture and weaker across them

**Retired 2026-08-24: the mechanism is not odd-versus-even.** The claim above used to read "flips category on the parity of the matmul's inner dimension", and two controls falsified that framing outright — recorded here rather than silently rewritten, because the parity phrasing had already reached a research packet and would otherwise be re-proposed.

The MLP at **1026** is even and does not return to 1024's behaviour. The decisive row is **1032** — even, *not* a power of two, and divisible by 8 — which behaves exactly like 1024 at +3.61% and 13.5×. So the governing variable is **alignment**: divisibility of the matmul's inner dimension by the vector width. Every MLP width measured is consistent with it, in both directions:

```
aligned (8 | w)      1024  +6.67%      1032  +3.61%          fusion pays
not aligned          1025 −15.51%      1026  ≈−2.9%          fusion does not
                     2049  ≈−5.00%                            (1026 unmeasured)
```

This is a *better* claim than the parity one, not a retreat: it is mechanistically ordinary — the TVM/Halide padding-for-vectorisation tradition and NVIDIA's own GEMM guidance both describe it — which is exactly why it should be stated in the form the literature would recognise rather than in a novel-sounding form that the data does not support.

**Across architectures the news is worse, and it bounds the write-up.** The odd-width effect *does* exist outside the MLP and is far larger there: attention flips between width 256 and 257 by −28.74% and −28.88% on two runs, at 58–100×. But alignment does not explain attention either — `attention @ 384` is divisible by 8 and by 128 and still puts no fusion ahead at 19.2×. Only 256 makes fusion pay among the four attention widths measured, and no rule tested so far fits all four.

So the write-up carries two claims and must not merge them: **alignment governs the residual MLP**, well supported in both directions; and **attention is at least as shape-sensitive by a mechanism not yet identified**. The second is the more striking measurement and the more dangerous to over-claim. Both together are the argument for measuring on the device rather than predicting from the shape, which is the project's thesis and survives the correction intact — arguably better served by a mechanism nobody can predict than by a tidy parity law.

## Batch 2's discriminator: `shared_trunk/` is a control, not a candidate

**Built 2026-08-24. Not classified — no timing has been run on it at all.**

Every other family here was added because someone hoped it would win something. This one was added because of what its answer *separates*, and it is the first family in the folder built as a control.

`moe_gate/` measured an intermediate partition at −11.35%, the largest interior margin this project holds. Its own doc comment is honest that it poses **two** ingredients at once: a matmul-sandwiched gating softmax, and a fan-out of sibling chains sharing one producer. From the MoE block alone those cannot be told apart. `shared_trunk/` is that block with the gate deleted and nothing else changed:

```
moe_gate/       reduction + fan-out + GATING SOFTMAX + WEIGHTED join
shared_trunk/   reduction + fan-out +      —         + UNWEIGHTED join
```

**Two batch-2 results already point away from the gate, and neither settles it.** The winning cut `b2` is a stream *position*, not a semantic label — an op-stream dump shows Burn lowering every `Linear` to `Float::Matmul` → `BaseFloat::Reshape` → `NumericFloat::Add`, so `b2` is a bias-add epilogue rather than anything to do with a gating reduction. And an expert-count sweep found the margin *rising* with fan-out width (−6.87% at E=2, −9.69% at E=4, −11.43% at E=8), where a fixed-size gate would make the relative margin shrink as the expert bodies scale linearly around it.

But the plain residual MLP has as many `Linear` layers as anything here and does not win an intermediate at an aligned width, so a Linear-epilogue seam is not sufficient on its own. The surviving hypothesis is the **conjunction** — a Linear-epilogue seam *and* sibling branches sharing a producer — and `shared_trunk/` is the only graph in the repertoire posing that ungated.

### What the cut-count screen already established, before any timing

Six cut points, `{2, 5, 6, 7, 9, 14}` — **twice `moe_gate/`'s three**, so the merge axis offers 64 partitions where the MoE offers 8. `b2` is in the set, which is the specific thing that had to be true for this graph to be able to answer the question at all.

**And the boundary set is completely flat on both axes**, which is the more interesting half:

```
depth       1     2     4     8          ids identical at every cell
heads       —     2     4     8          ids identical at every cell ≥ 2
            {2, 5, 6, 7, 9, 14} throughout
```

That is the qk-rmsnorm signature — a plan space that is a property of the block's internal structure rather than of repetition or width — and here it is a convenience rather than a puzzle. **The search space is held constant while the head count moves**, so a head sweep varies the thing the attribution rests on without varying the space being searched. The MoE's expert sweep could not claim that.

(`heads = 1` gives six cuts at a shifted `{2, 4, 5, 7, 9, 13}`, which is the degenerate no-fan-out control and remains legal to run.)

### How to read the result when it arrives

```
intermediate wins, margin grows in heads   the gate is ruled out. The mechanism
                                           is the Linear-epilogue seam × sibling
                                           branches, and moe_gate/'s win is
                                           attributed without it
intermediate wins, margin FLAT in heads    the fan-out is implicated but its
                                           WIDTH is not — a different claim, and
                                           the E-sweep would need re-reading
no intermediate                            the gate is back in play, and the MoE
                                           result needs the softmax after all
```

The fusion-worth screen comes first in every branch of that. If fused-versus-unfused is inside the noise band this graph settles nothing, whatever the planner reports — and `describe_plan_outcome` will say "the framework's own plan held" in exactly the tone it would use after exhausting a large space.

## The trap that produced this folder's design

**The first MLP was too small to answer the question, and it took a measurement to notice.**

It was `matmul -> relu -> matmul -> relu -> matmul`: five operations. Two defects, and the second is the subtle one:

1. **Almost no legal partitions.** A five-operation chain gives a plan chooser essentially nothing to choose between, so "does an intermediate plan ever win" was unanswerable by construction.
2. **Matmul-dominated, so fusion was worth ~1%.** Measured: fusing everything beat fusing nothing by 1.10% at 64×512. That figure is a *ceiling* on what any plan chooser could ever recover on that workload. Hunting for a 5% win inside a 1% envelope is hunting for noise.

The rule this produces, which applies to every network added here: **before hunting for a better plan on a workload, measure what fusion is worth on it at all.** If fused-versus-unfused is inside the noise band, that workload cannot answer the question, whatever the plan chooser does.

A second, later trap sits beside it, and it is the mirror image: **a workload can have a plan space the merge axis cannot reach.** The elementwise chain fuses into essentially one block, giving one refusable merge; the CNN produces zero accepted merges, so the merge veto is completely inert on it. A negative result on a workload means "no interior optimum *on the axis that was searched*", never "no interior optimum". Say which axis.

## Invariants for anything added here

- **The same definition serves timing and correctness.** A network defined twice drifts, and then the accuracy check is validating a different graph from the one that was timed. This now binds across crates too, not just across modes: `blaze-baseline` includes this folder by `#[path]` precisely so the two Burn arms cannot compare different graphs.
- **Shape is a parameter, never a constant.** Depth, width and expansion are the experiment's independent variables; a hard-coded width is a measurement that cannot be swept.
- **Widths straddle powers of two.** Alignment and vectorisation assumptions turn over at those boundaries, and CubeCL's autotune cache buckets dimensions to powers of a base — so 1025 may be served by a kernel tuned at 1024.

  **This invariant now has a result to its name, and it may be the project's novel one.** The same residual stack wants full fusion at width 1024 and loses 19% to it at width 1025 — one unit apart, opposite answers, reproduced three times. **The novelty claim was narrowed on 2026-08-24 and must be stated in its narrow form.** The first packet searched for prior art on fusion sensitivity to tensor width parity and found none, which read as unqualified novelty. The wave-2 packet (`research/Fusion Policy Candidates, Wave 2 — Matmul-Sandwiched Reductions.md`, category (a) candidate 1, `cd7e2a2`) found the *mechanism class* well precedented across three independent sources: NVIDIA's own GEMM guide states that "among values of K that are not divisible by 8, even values still result in faster calculation than odd values"; arXiv:2605.29752 measures adjacent GEMM problems on Intel Battlemage differing by one 128-element step in N showing 30% different throughput, which makes the phenomenon cross-vendor rather than a Metal peculiarity; and the TVM/Halide padding-for-vectorisation tradition is the textbook version of the same idea.

What none of them tests is the claim this folder actually holds: that the sensitivity flips **which fusion partition is optimal**, at a **one-unit** width difference, on Apple Silicon. Every external source measures throughput on a bare GEMM at tiling-scale granularity; none measures a plan-category flip. So the surviving claim is the specific instance and its magnitude on this hardware, not the general alignment-sensitivity phenomenon — narrower, still unlocated in the literature, and considerably more defensible. **The measurement is untouched by this**: 1024 at +5.83% against 1025 at −16.94%, both clean, both settled. Only the novelty wording moved.

Had the invariant said "use round widths", the finding would not exist. Do not relax it.
- **No dropout, no randomness in the forward path.** The numerical-equivalence check compares two executions of the same graph; anything stochastic makes that comparison meaningless.
- **A boundary the workload exists to pose must actually be in the graph.** Added 2026-08-24 with `group_norm/`, where getting this wrong was one library call away and would not have failed visibly.

  A normalisation layer in **inference mode does not reduce at all** — it reads statistics accumulated during training out of a stored buffer and applies them as a plain affine scale. A tower built on `nn::BatchNorm` would therefore present the fusion engine with an unbroken elementwise chain, pose none of the reduce-then-broadcast question it was built for, and still produce a tight, plausible, entirely meaningless set of timings. So the statistics are computed from the activations with tensor operations on every forward pass.

  The general form, which applies to anything added here: a library call that *implements* the boundary may also *hide* or *elide* it, and the only way to know which is to check what operations the graph actually contains. This is the same class of error as the first MLP being too small to have a plan space — a workload that looks right and answers nothing.
- **Fail loudly on an impossible shape; never clamp silently.** Both new families validate before building and panic with the offending values in the message (`channels(33) must divide evenly into groups(8) — remainder 1`). A silent clamp is worse than a crash here: the run would produce perfectly respectable timings for a network nobody asked for, and nothing downstream would ever reveal which one had been measured. The deliberate exception is the adapter's `.min()` clamps against the shared config's MLP-shaped defaults, which are reported through `describe()` and therefore visible in every run's output.

## The folder's place in the whole

Consumed by `blaze-bench` (the measurement rig, patched Burn) and by `blaze-baseline` (the stock arm, pristine Burn) — the second by shared source rather than by dependency, for the reason in the first invariant. Fed by `research/`, where candidate architectures for future additions arrive as dated evidence packets with mechanisms and confidence grades attached. Every result number these workloads produce is owned by the root `CLAUDE.md`.

## Planned work

- **✓ CLASSIFIED — all four 2026-08-24 candidates were measured the same day.** `squeeze_excitation/`, `group_norm/` and `depthwise_separable/` are **full fusion**, the first two confirmed on both axes; `gemm_epilogue/` is **unclassifiable** at both shapes tried. The verdicts and what they cost the packet's predictions are in *what the four candidates actually posed* above; the numbers are in `../../CLAUDE.md`'s classification table.
- **The two thin columns are no longer thin, and the bullet that said so is retired.** As the classification sweep left it, *no fusion wins* held one architecture at two odd widths and *intermediate wins* held one. Batch 1 moved both: *no fusion* holds two (mlp@1025, contrastive) and *intermediate* holds three (attention, moe, qk). What the sweep established still stands and still routes candidate selection — the packet's reduce-then-broadcast leads are spent, three of them measured full-fusion, so a fourth graph on the same mechanism is predicted to land the same way and is not worth the build. What has changed is that the demonstrated-flip list is no longer just **alignment** and **a reduction between two matmuls**: batch 2 added the **Linear bias-add epilogue seam**, which neither the packet nor this bullet anticipated. The column's remaining problem is attribution rather than membership — see batch 3 below.
- **✓ BATCH 1 OF THE QUEUE IS BUILT AND CLASSIFIED — 2026-08-24.** Items 1, 2, 3 and 4 below are struck, and item 6 is untouched. What landed:

  ```
  item 1  batch-size sweep        ✓ NULL, both arms, and the direction is the finding
  item 2  layernorm seam          ✓ FULL FUSION  +10.63%  16.1×
  item 3  qk-rmsnorm block        ✓ INTERMEDIATE  −4.40%  17.4×  (batch 2 re-resolved
                                    it; batch 1's ◐ PROVISIONAL was contention)
  item 4  aligned norm+gelu       ✓ FULL FUSION  +19.16%  12.8×
  item 5  shared-trunk fan-out    ✓ BUILT 2026-08-24, NOT CLASSIFIED — and for a
                                    different reason than the queue gave it. See
                                    the discriminator section below
  item 6  threadgroup sweep       ◐ ATTEMPTED in batch 2, UNRESOLVED — 1 of 5 cells
                                    resolved before machine load reached 10.9. Not a
                                    null; it needs a quiet machine, not more thought
  ```

  Two candidates outside the queue's numbering were added to the same batch and both earned their place: `contrastive_head/` resolved **no fusion** and `moe_gate/` resolved **INTERMEDIATE at −11.35%**, the largest interior margin this project has measured. It read at the time as the intermediate column's second member; batch 2's re-resolution of `qk` made the batch's real contribution *two* members rather than one. The numbers are in `../../CLAUDE.md`'s classification table, which owns them.

  **The queue's ordering assumption was right and its prediction was wrong, in the same batch.** Item 2 was placed before item 3 precisely because its answer decides how item 3 reads, and it did: bare norm seams resolve to full fusion, so a LayerNorm-sandwiched graph resolving toward full fusion is now this repository's own result rather than only Apollo's and FusionStitching's. But the queue named item 3 "the intermediate column's best remaining bet", and it is the one candidate in the batch that never resolved, while the unranked MoE gate is the one that landed.

- **✓ BATCH 2 IS MEASURED — 2026-08-24, commits `4604bc7`, `93778de`, `6d9cf66`.** It attributed rather than extended: the whole point was to convert `moe_gate/`'s win from a result into a mechanism.

  ```
  b2 attributed        ✓ the LINEAR BIAS-ADD EPILOGUE seam — Burn lowers every
                         Linear to Matmul(0) Reshape(1) Add(2), and position 2 is
                         NumericFloat::Add in 54-81% of segments in every graph.
                         NOT the gate softmax, which forms no boundary at all
  moe expert sweep     ✓ E=2 −6.87% · E=4 −9.69% · E=8 −11.43%, one protocol,
                         all bit-identical. The GATE IS EXCLUDED
  qk re-resolved       ✓ −4.40% at 17.4× — promoted out of provisional
  shared-trunk         ✓ built (item 5), 6 cut points, INCLUDING b2. Unmeasured
  occupancy sweep      ◐ item 6, unresolved under contention
  depth control        ◐ preliminary — disfavours Linear count, has not resolved
  ```

  **The finding that governs how every future cut id is read:** a boundary id is a *stream position*, so it names a **class** of merge decisions whose members differ segment by segment, and b2 is the only id in this repository whose dominance has actually been counted. `../../CLAUDE.md` owns the full section and the one-command recipe for counting it.

  **Two things batch 2 got wrong and corrected in-session, recorded because both are cheap to repeat.** The first draft attributed `b6`, `b7` and `b9` from single occurrences — the exact reasoning it had just disqualified — and an independent review caught it; the counts are 1/6, 1/5 and 1/6 against b2's 54–81%. And the gate exclusion was first argued from "the gate's cost does not move with E", which is false: the gate `Linear` is `width → experts`. The conclusion survives on the gate's constant, negligible FLOP *share*, which is the stronger argument and was one grep away.

- **⛔ THE EVIDENCE-MATRIX CAMPAIGN IS CLOSED — owner decision, 2026-08-24, at 9 full / 6 none / 3 intermediate.** Three-plus members per category is declared sufficient; the intermediate column's three *distinct architectures* — `attention`, `moe_gate`, `qk_rmsnorm` — are the result the campaign existed to produce. The stated reason is that cost has outrun value, and the instruction was to wrap gracefully rather than thoroughly.

  **The tally's counting basis, stated so nobody re-derives a different number and thinks the record is wrong.** 9/6/3 counts measured *(architecture, shape)* cells, not families: nine full (`chain`, `cnn`, `se`, `gn`, `dws`, `mlp@1024`, `mlp@1032`, `lnseam`, `lngelu`), six none (`mlp@1025`, `mlp@2049`, `contrastive`, `attention@257`, `attention@258`, `attention@384`), three intermediate (`attention@256`, `moe`, `qk`). Counted as *families* the same evidence reads 8 / 2 / 3, because `mlp` and `attention` each carry verdicts at more than one shape. Both numbers are correct about different things; the block near the top of this file counts families.

  **Everything below this line is DORMANT, not queued.** No future session should read the open items as a mandate to resume. They are recorded because knowing what was left half-done is worth more than pretending the campaign ended tidy — not because anybody is expected to pick them up. Reviving any of them needs a fresh owner decision, not a spare afternoon.

- **BATCH 3 WAS DESIGNED AND IS WITHDRAWN — never built, and not to be built.** It was deposited earlier on 2026-08-24 (commit `416479e`) as a live queue of four candidates, hours before the campaign closed. It is kept only as the record of where the evidence was pointing when work stopped, and every item is **cancelled**: the depth-control re-run, attributing attention's `b4+b5`, the bias-free MoE falsification test, and classifying `shared_trunk` on a head sweep. The reasoning behind each is preserved in `416479e`'s body for anyone who ever reopens the question. Nothing in it is outstanding work.

  **The four cancelled items, one line each, kept only as a record of the shape of the unfinished edge:** the depth-control re-run, attributing attention's `b4+b5`, the bias-free MoE falsification test, and classifying `shared_trunk` on a head sweep.

- **DORMANT OPEN ITEMS — three measurements were left half-done when the campaign closed. Each carries one line on what would settle it, and none is queued.**

  ```
  what is open                    what it would take to settle          why it is fine
  ────────────────────────────────────────────────────────────────────────────────────────
  the depth control at E=4        the same config-only run on a quiet   the gate exclusion,
  resolved 1 of 3 cells. d=8      machine, ~10 min. The load-bearing    which is what the
  came back at a 21.71% band      pair is E=2,d=4 against E=4,d=2       sweep was FOR, does
  and a 10-round retry at         (20 Linears vs 18, sibling count      not depend on it. Only
  39.46% under load average 16.9  doubled, -6.87% against -10.60%)      fan-out-vs-Linear-count
                                                                        does, and that is a
                                                                        refinement, not a result
  the occupancy sweep resolved    the same five widths on a quiet       it is NOT a null. No
  1 of 5 cells (lnseam, reduction machine; the instrument is sound      verdict flip was found,
  width against on-chip capacity) — its anchor reproduced the           and none was excluded
                                  recorded +10.63% at +11.98%           either. Nothing rests
                                                                        on it
  shared_trunk was built and      one classification run, ~5 min on     the mechanism it would
  never timed. 6 cut points       a quiet machine. It is already        have tested is already
  {2,5,6,7,9,14}, includes b2,    built, registered and smoke-passed    supported by the moe
  smoke-finite, no verdict        — nothing needs writing               expert sweep at 7.9-9.6x
  ```

  **One further gap is a limit on what was concluded rather than an unfinished run, and it is the honest asterisk on the whole intermediate column:** `attention`'s winning cut `b4+b5` is **unattributed**. Batch 2 attributed `b2` — the Linear bias-add epilogue seam — for `moe` and `qk`, but attention's position 4 is heterogeneous across segments (`Matmul` 3×, `Add` 3×, `Reshape` 2×, `MaxDim` 1×), so no operation can be named as the carrier. The column therefore holds three members by *measurement* and two by *explanation*. That is the accurate description of the campaign's result and it is what the record says.

- **The original queue, retained because item 6 is still live and because the reasoning behind the struck items is what makes batches 2 and 3 choosable.** Folded 2026-08-24 from all five research packets (`research/`, waves 1–5), ranked by information per unit cost. Six measured units, in execution order, each with its packet lineage:

  1. **Batch-size sweep on already-built workloads** (wave 3, from Korch ASPLOS '24: full fusion won at batch 1 and lost 2.24× at batch 16 on a real model, because codegen quality collapses on large kernels at large shapes). Zero build cost — reuse the existing sweep machinery with batch as the axis on the chain and the residual MLP. Tests a mechanism nothing built so far touches, and any flip found is a new two-column member for free.
  2. **Isolated LayerNorm microbenchmark, seam-instrumented** (wave 3's contradiction test, refined by wave 5). The literature is split: Apollo and FusionStitching both found LayerNorm-sandwiched graphs resolving toward *full* fusion, while Blaze's softmax resolved *interior* — so the matmul-sandwiched-reduction mechanism creates the decision point without fixing its direction. Wave 5 adds a checkable sub-prediction: TVM never classifies the norm ops at all (they default opaque), so check whether Burn even FORMS cuts at the mean/variance/normalise seams before interpreting any timing. This runs before item 3 because it decides how item 3's result gets read.
  3. **QK-RMSNorm transformer block** (wave 4's headline, refining wave 2's plain transformer block — build the QK-RMSNorm variant as primary, plain-LayerNorm as a config toggle if cheap). Backed by a maintainer-confirmed production regression (PyTorch #179423/#179494: over-fusing this exact shape register-spilled an 11,855-line kernel, +6.3 ms/step on H100 — backward-pass evidence, forward shape buildable). Four reduction sites per block, a third reduction species (RMSNorm ≠ LayerNorm ≠ softmax), and the direct test of whether cut count keeps scaling past attention's. This is the intermediate column's best remaining bet.
  4. **Aligned-width LayerNorm→GELU stack, width 4096, no residual** (wave 4, from PyTorch #119611 — a real fusion regression at an ALIGNED width). Cheap: the existing MLP file with the residual stripped and GELU swapped. It falsification-tests whether the width-parity finding is really about width or partly about activation complexity — run before the novelty claim ships.
  5. **✓ BUILT 2026-08-24 — Shared-trunk, two-head fan-out** (wave 4's #191469, independently converged on by wave 5's compiler-source mining — two disjoint corpora, same candidate, same day). One reduction feeding two independently-fused consumer chains: the only candidate testing the redundant-computation mechanism rather than register pressure. **It was built for a reason the queue did not anticipate** — not as a redundant-computation candidate but as the control that attributes `moe_gate/`'s win. The section below owns that argument.
  6. **Threadgroup/shared-memory occupancy sweep** (wave 2's candidate, priority raised by wave 5: three production compilers on three vendors hard-code the same reduction-width-versus-on-chip-capacity decision with three different numbers). A shape sweep on an existing reduction-carrying workload, not a new file.

  **Reserve, recorded so they are not re-derived**: long-skip/DenseNet distance sweep (wave 5's most novel — liveness extension as its own mechanism), auxiliary head with two differently-shaped simultaneous reductions (wave 5), soft-MoE and the AdaLN predicted-negative control (wave 2), Mirage/Welder re-read (wave 3, a research task not a build). Every candidate gets the cut-count screen (one untimed discovery run) before any timing is spent, and the build change fixes `mod.rs`'s stale doc comments in passing since it is editing that module anyway — the exact lines are recorded two bullets down.
- **A shape whose fusion envelope is inside its own noise band is unclassifiable, and must be reported that way rather than as full fusion.** `gemm_epilogue/` at `b1024 × w512 × d2` produced exactly this: fusion worth +9.62% against a ±10.25% band. The report renders a no-winner outcome as "the framework's own plan held", which reads identically to a settled full-fusion verdict, so the distinction has to be drawn by whoever reads it. Check the unfused row against the band **before** reading the verdict line.
- **Shape the classification runs explicitly; do not accept the defaults.** The shared `WorkloadConfig` defaults are sized for the MLP's 2-D tensors, so the clamped 4-D shape a bare run produces is `[32×32×64×64] ×6`. There is a second reason beyond cost, learned on the GroupNorm tower: **band quality tracks workload size**, because per-sample dispersion is roughly fixed while the measured quantity is not. The same tower measured ±3.04% at `[32×32×32×32] ×2` (15.8 ms) and ±0.84% at `[32×32×64×64] ×4` (166.6 ms). A shape under ~50 ms cannot resolve the 4% effects this project exists to find, so sizing up is a correctness requirement rather than a nicety.
- **SE is the expensive one, and the depthwise convolution is the suspect.** At an identical shape the GroupNorm tower runs roughly 6× faster than the SE stack, whose only structurally unusual operation is a `groups = channels` convolution. Whether Metal has a slow path for grouped convolution is unverified and worth one measurement before the shape is tuned around it — the alternative reading is simply that the inverted bottleneck does more arithmetic. **A partial answer arrived with `depthwise_separable/`**, which is also `groups = channels` and runs 253 ms at `[32×64×64×64] ×6`, so grouped convolution is not obviously pathological; the inverted bottleneck reading gained ground without being settled.
- **✓ FIXED — `mod.rs`'s stale module doc comment**, corrected 2026-08-24 by the change that added `shared_trunk/`, which was editing that block anyway. **Both items this bullet originally named had already been fixed by `685e0c5`** and this entry was simply never struck, which is how a resolved obligation went on being dispatched as live work. What was *actually* still stale, and is what got fixed:
  - `networks/mod.rs` claimed the residual MLP discovers **2** cut points. The record has always said **5**, at `{2, 7, 9, 11, 12}` — the number that made its exhaustive 2⁵ = 32-partition sweep possible, and the one `scripts/screen-cut-count.sh` reproduces by id. The wrong summary had propagated from this file's own table, which was corrected earlier the same day while `mod.rs`'s copy was not.
  - Its family listing showed **8** families while 13 modules were declared below it — the batch-1 five were never added. It now lists all fourteen.

  The general lesson is the one this folder keeps paying for: a struck item that is not struck *in writing* gets re-dispatched, and the second agent spends its budget rediscovering that the work was done.
- **`mod.rs`'s module doc has a dangling antecedent since the inventory grew, and this folder cannot fix it** — code, recorded rather than edited, found 2026-08-24 while completing this file's map. The listing at `mod.rs:9-24` correctly names all fourteen families. The paragraph immediately below it, `mod.rs:26`, opens *"Three of those four were classified on 2026-08-24"* — a sentence written when the list ended at eight and "those four" pointed at the last four entries. It now reads as a claim about fourteen families and is wrong on its face. The fix is one clause: name the classification sweep's four explicitly (`squeeze_excitation`, `group_norm`, `gemm_epilogue`, `depthwise_separable`) instead of relying on the list's tail, since the tail will keep moving. While that block is open, the same edit should carry the ten added families' verdicts, which the doc does not mention at all — `layernorm_seam` full, `qk_rmsnorm` intermediate, `contrastive_head` none, `moe_gate` intermediate, `aligned_norm_gelu` full, `shared_trunk` unmeasured. The numbers stay in `../../CLAUDE.md`; the doc comment carries verdicts only.
- **Two attention doc comments now assert a mechanism this campaign has un-asserted, and this folder cannot fix them** — code, recorded rather than edited, found by the independent review of batch 2 on 2026-08-24. Both read as settled and are no longer supported:
  - `attention/mod.rs:11` — "the textbook place for register pressure to bite, **and where the win turned up**".
  - `attention/define_attention_block.rs:38-39` — "the textbook place for register pressure to bite, and therefore the textbook place for **an interior optimum to exist**".

  The measured facts are untouched: attention's interior win is real, reproduced, and bit-identical. What is no longer supported is the causal attribution to the reduction boundary, because batch 2 showed a cut id is a *class* of merge decisions and attention's winning positions are heterogeneous across segments — position 4 splits `Matmul` 3×, `Add` 3×, `Reshape` 2×, `MaxDim` 1×, so no operation can be named as the carrier. The correction in each is the same: keep the register-pressure paragraph as the *reason the shape was chosen* and stop it short of claiming that is where the win came from. This is the same failure shape as the GNN claim below, arrived at from the opposite direction — that one was a false external citation, this is an internal claim measured and found unsupported. Batch 3 item 1 is the unit that would either restore or replace these sentences.

- **Three source-file doc comments still carry the killed GNN claim, and this folder cannot fix them** — they are code, and a documentation sweep does not edit code. Recorded here at execution granularity for whoever owns that change:
  - `attention/define_attention_block.rs:1-10` — opens "the architecture the literature names as degrading under *full* fusion" and then states the GCN/GraphSAGE claim outright as its "Why this specific shape" justification.
  - `attention/mod.rs:3-5` — repeats "the architecture the operator-fusion literature names as degrading under full fusion".
  - `elementwise/define_elementwise_chain.rs:19-21` — "the operator-fusion literature identifies a specific, well-documented trade-off"; this one is register pressure and is *supported*, but the wording deserves the same source check.

  The correction is the same in each: the shape is justified by the reduce-then-broadcast boundary, which is Blaze's own measured result plus AStitch, not by the GNN claim. The measured result each file reports is unaffected and must be preserved verbatim.
- **✓ FIXED — `mod.rs`'s promise that "each family gets its own `CLAUDE.md`"**, which by decision they do not. Corrected on 2026-08-24 by the change that added the two new families, which was rewriting that exact doc comment anyway. It now points at the per-family `mod.rs` doc comments for the local delta and at this file for the argument that makes them a set.
- **Restructure plan, recorded rather than executed: this file has outgrown one reading, and the case for keeping it flat below does not settle the case for keeping it whole.** The mechanical survey flags this file at 69.8k characters, 3.5× a one-reading size. *Why the families share one memory file* argues against splitting the file **per architecture family** — that argument is sound and is not being reopened here. What it does not address is a split **by concern within one still-comparable set**: the file currently interleaves the founding-four rationale, the fourteen-family map, the mechanism table, three separate measurement narratives (the boundary-attribution deep-dive, the width-sweep/alignment correction, the shared-trunk discriminator argument), the invariants list, and a long planned-work section carrying a struck queue, a withdrawn batch, and a dormant-items table. A concern-based split — keeping purpose/map/mechanism-table/invariants/current-state here and moving the three long measurement narratives and the planned-work history to their own file(s), cross-referenced rather than restated — would leave the comparability argument fully intact, because the comparison lives in the prose connecting the sections, not in their physical adjacency. This has **not** been enumerated to execution: the reference surface (this file is cited by section and by line number from `../CLAUDE.md`, `../../CLAUDE.md`, and possibly `research/CLAUDE.md`) has not been counted. The gate that stopped the split tonight: this run's scope is a fixed set of files under an explicit instruction not to restructure, so the plan is deposited here rather than attempted partially.

## Why the families share one memory file rather than carrying one each

Stated explicitly because the coverage survey lists every subfolder as missing a `CLAUDE.md`, and the honest answer is that they should not have one. **Re-affirmed 2026-08-24**, when a brief to add two architectures asked for per-family files: the two new families were given `mod.rs` doc comments and an entry here instead, because the revival condition below had not fired — each is a single workload, not a family with several variants and its own local conventions. **Re-affirmed again the same day**, when a second brief added `gemm_epilogue/` and `depthwise_separable/` with the same explicit instruction that they not get their own `CLAUDE.md`; the same reasoning applies unchanged.

These are not independent components that happen to sit together. They are **members of one deliberately-comparable set**, and every sentence worth writing about any of them is a comparison against the others: the MLP is the calibration workload *because* it went flat, the chain exists *because* the MLP was matmul-dominated, attention is the one that beat both endpoints *where the others did not*, the CNN's empty merge space is only meaningful next to the chain's near-empty one, and the reduce-then-broadcast additions of 2026-08-24 exist *because* attention's win needs a second and third instance before the mechanism behind it can be called a mechanism rather than a result. Splitting that across fourteen files would put the comparison nowhere and leave fourteen files each restating the other thirteen to make sense — which is the duplication rule's failure mode, arrived at by way of a coverage metric. The argument got *stronger* as the folder grew: at four families the restatement cost was arguable, and at fourteen it is not.

The per-family delta that genuinely is local already has a home: each `mod.rs` carries a module doc comment doing exactly that job, in the place a Rust reader looks first. Adding a `CLAUDE.md` beside it would be a second copy of the same fact, in a file that drifts independently.

The condition that would reverse this: a family growing to several workload variants with their own local conventions — at which point that folder has its own material rather than its share of one argument, and earns its own file.
