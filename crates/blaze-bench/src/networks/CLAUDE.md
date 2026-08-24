# networks — the architectures under test

Each subfolder here defines one network whose only job is to present Burn's fusion engine with a particular **shape of fusion problem**. These are not models anybody would deploy, and their accuracy is irrelevant except as a control variable.

## Why four architectures, and why these four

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
│                                             the width-parity finding
├─ elementwise/     fusion size isolated as the only variable
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_elementwise_chain.rs             (mul, add, tanh) ×N, no matmuls at
│                                             all. Memory-bound by construction
├─ attention/       the headline result lives here
│  ├─ mod.rs                                  family doc + re-exports
│  └─ define_attention_block.rs               QK^T → scale → softmax → @V → proj.
│                                             Matmuls around a REDUCTION
└─ convolutional/   layout and spatial fusion
   ├─ mod.rs                                  family doc + re-exports
   └─ define_convolutional_network.rs         conv3×3 → relu → pool2, ×depth. The
                                              family carrying Burn's literal
                                              `TODO: proper score calculation`
```

**`define_multi_layer_perceptron.rs` no longer exists.** It was renamed to `mlp/define_residual_feedforward_stack.rs` when the flat file list became one subfolder per family; anything still pointing at the old name is stale.

## Current state — 2026-08-24

All four exist, run on Metal, and are driven by both arms — `blaze-bench` (patched Burn) and `blaze-baseline` (pristine Burn), which shares this folder **by source** via `#[path]` rather than as a crate dependency. A network is selected at runtime with `BLAZE_NETWORK`, verified against `mod.rs`'s `Architecture::parse` and `main.rs:106`:

```
BLAZE_NETWORK=mlp        or  residual        default when unset: attention
              chain      or  elementwise
              attention
              cnn        or  convolutional
```

An unrecognised name is an error rather than a silent fallback — that is the whole reason `Architecture` is a closed enum.

All four have now also been run end to end through the live runtime planner, not only the bench. What the final binary picks on each, and at what selection fee, is recorded in the root `CLAUDE.md`'s decision record. **Do not copy those numbers here** — one fact, one owner.

## The mechanisms, and which network targets which

The operator-fusion literature names mechanisms by which *partial* fusion can beat *full* fusion. Each non-MLP network was built to target one. The evidence for each is graded against `research/Fusion Policy Candidates For The 4-4-4 Matrix.md` (2026-08-24), which read its sources as primary PDFs rather than as search snippets.

| Mechanism | Why it produces an interior optimum | Network | Evidence |
|---|---|---|---|
| **Register pressure** — each fused op extends the lifetime of inputs, temporaries and partial sums until values spill to local memory | fusing more helps until it suddenly doesn't | `elementwise/` | Mechanism confirmed on this hardware — Apple Tech Talk 111373, quoted in the packet: "The GPU lowers occupancy to keep registers on chip… excessive eviction and data thrashing" |
| **Reduce-then-broadcast** — a reduction cannot emit its first output until it has consumed its last input, so fusing across it forces the whole intermediate to stay live | the hardest legal fusion boundary is exactly where the cost turns over | `attention/` | Medium — AStitch (ASPLOS '22) names this as one of two patterns compilers mishandle. See the caveat below |
| **Layout and data movement** — relayout cost depends on size and alignment, which a constant score cannot see | Burn scores this path as a literal `100` | `convolutional/` | Medium — the `TODO: proper score calculation` is in Burn's own tree; TensorRT#4677 reports the forced-transpose cost externally |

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

  **This invariant now has a result to its name, and it may be the project's novel one.** The same residual stack wants full fusion at width 1024 and loses 19% to it at width 1025 — one unit apart, opposite answers, reproduced three times. The 2026-08-24 packet searched for prior art on fusion sensitivity to tensor width parity and **found none**, in either direction, which makes this apparently novel and worth its own section in the write-up. Had the invariant said "use round widths", the finding would not exist. Do not relax it.
- **No dropout, no randomness in the forward path.** The numerical-equivalence check compares two executions of the same graph; anything stochastic makes that comparison meaningless.

## The folder's place in the whole

Consumed by `blaze-bench` (the measurement rig, patched Burn) and by `blaze-baseline` (the stock arm, pristine Burn) — the second by shared source rather than by dependency, for the reason in the first invariant. Fed by `research/`, where candidate architectures for future additions arrive as dated evidence packets with mechanisms and confidence grades attached. Every result number these workloads produce is owned by the root `CLAUDE.md`.

## Planned work

- **Fourth-category candidates from the 2026-08-24 packet, not yet built.** The strongest implementable leads for the *intermediate wins* category are Squeeze-and-Excitation inside MBConv (global-pool → FC → sigmoid → scale is attention's reduce-then-broadcast shape in convolutional clothing) and training-mode BatchNorm/GroupNorm towers. Both are inference from AStitch's pattern taxonomy plus this project's attention result rather than direct citation, which the packet states plainly — measuring either would itself be a small novel result.
- **Three source-file doc comments still carry the killed GNN claim, and this folder cannot fix them** — they are code, and a documentation sweep does not edit code. Recorded here at execution granularity for whoever owns that change:
  - `attention/define_attention_block.rs:1-10` — opens "the architecture the literature names as degrading under *full* fusion" and then states the GCN/GraphSAGE claim outright as its "Why this specific shape" justification.
  - `attention/mod.rs:3-5` — repeats "the architecture the operator-fusion literature names as degrading under full fusion".
  - `elementwise/define_elementwise_chain.rs:19-21` — "the operator-fusion literature identifies a specific, well-documented trade-off"; this one is register pressure and is *supported*, but the wording deserves the same source check.

  The correction is the same in each: the shape is justified by the reduce-then-broadcast boundary, which is Blaze's own measured result plus AStitch, not by the GNN claim. The measured result each file reports is unaffected and must be preserved verbatim.
- **`mod.rs:5` promises that "each family gets its own `CLAUDE.md`", and by decision they do not** — see below. That line is stale; fixing it is a one-line code edit, recorded here rather than made.

## Why the four families share one memory file rather than carrying four

Stated explicitly because the coverage survey lists all four subfolders as missing a `CLAUDE.md`, and the honest answer is that they should not have one.

These are not four independent components that happen to sit together. They are **four members of one deliberately-comparable set**, and every sentence worth writing about any of them is a comparison against the other three: the MLP is the calibration workload *because* it went flat, the chain exists *because* the MLP was matmul-dominated, attention is the one that beat both endpoints *where the others did not*, and the CNN's empty merge space is only meaningful next to the chain's near-empty one. Splitting that across four files would put the comparison nowhere and leave four files each restating the other three to make sense — which is the duplication rule's failure mode, arrived at by way of a coverage metric.

The per-family delta that genuinely is local already has a home: each `mod.rs` carries a module doc comment doing exactly that job, in the place a Rust reader looks first. Adding a `CLAUDE.md` beside it would be a second copy of the same fact, in a file that drifts independently.

The condition that would reverse this: a family growing to several workload variants with their own local conventions — at which point that folder has its own material rather than its share of one argument, and earns its own file.
