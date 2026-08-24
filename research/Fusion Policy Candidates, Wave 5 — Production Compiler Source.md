# Fusion-policy candidates, wave 5 — what shipped compilers actually refuse to fuse

External research, 2026-08-24 (numbered wave 5 rather than wave 4: a sibling packet gathered independently the same session, "Practitioner Regression Reports," claimed wave 4 first — mining issue trackers rather than source code — and this file was renamed after the collision was discovered rather than before, per the same pattern that packet itself records). This wave's corpus is deliberately narrow and does not overlap with its siblings: wave 1 read general fusion-tradeoff literature, wave 2 read Blaze's own instrumented cut-point data plus a redirect inference, wave 3 read the evaluation sections of academic partition-search *systems* (papers about research prototypes), wave 4 read GitHub issue trackers for real-world regression reports. This wave reads **the fusion-decision source code three teams actually ship in production compilers** — PyTorch Inductor, XLA (GPU backend), and TVM's Relay `FuseOps` pass — on the premise stated in the brief: every "do not fuse X" rule that survived into shipped, maintained code is a distilled, paid-for regression, and the comment beside it usually names the mechanism.

Every file quoted below was fetched as raw source (`curl` against `raw.githubusercontent.com`, pinned to a commit SHA or tag) and read line-by-line, not summarised from a search snippet — the confabulation guard this project has already needed once (wave 1's GNN-fusion claim, contradicted by its own cited source) is run again here, and it catches something: wave 1's claim that "XLA maintains a list of expensive operations that should not be fused" (citing Snider & Liang 2023) is **imprecise about the mechanism** once XLA's own source is read directly — see the correction below.

## Pinned revisions, so every line number is checkable

| Repository | Revision | Fetched |
|---|---|---|
| `pytorch/pytorch` | `e36eb63464c9b19ed84cbfac705067a8d8171791` (main, at fetch time) | `torch/_inductor/scheduler.py`, `torch/_inductor/choices.py`, `torch/_inductor/config.py` |
| `openxla/xla` | `ef32f1e6ca786ecf9774ccefd8fa76e8061f27c9` (main, at fetch time) | `xla/service/instruction_fusion.cc`, `xla/service/gpu/gpu_fusible.cc` |
| `apache/tvm` | tag `v0.17.0` (main's `include/tvm/relay/` and `src/relay/` no longer exist — Relay is legacy, superseded by Relax; the last tagged release carrying it was fetched instead, and this is named as a gap below, not silently substituted) | `include/tvm/relay/op_attr_types.h`, `src/relay/transforms/fuse_ops.cc`, `src/relay/analysis/graph_partitioner.cc`, `src/relay/op/nn/nn.cc`, `src/relay/op/tensor/reduce.cc` |

All three are read directly, not via WebFetch's summarisation — every quote below was independently `grep`/`sed`-extracted from the downloaded file, and the line numbers are exact.

---

## The eight rules, ranked by (replicability × mechanism-diversity)

### 1. TVM Relay: two "complex" ops can never share one fusion group — a hard structural rule, not a threshold

**The rule, verbatim.** `OpPatternKind`, `include/tvm/relay/op_attr_types.h:44-65`:

```
44: enum OpPatternKind {
    ...
59:  kOutEWiseFusable = 4,   // Complex operation, can still fuse elemwise operations
                             // into its output. but cannot chain another complex op
    ...
64:  kOpaque = 8             // Opaque operation, cannot fuse anything.
```

The enforcement, `src/relay/analysis/graph_partitioner.cc:421-431`:

```cc
421:    if (group_node->pattern == kOutEWiseFusable) {
422:      if (phase != 0) continue;
423:      // Path for OutEWiseFusable: conv2d
424:      // Check if the dominator relation is elemwise.
425:      if (dom_node->parent != nullptr && dom_node->pattern == kElemWise) {
426:        ICHECK(dom_node->parent->gnode != nullptr);
427:        // The fuse can be executed if all the intermediate ops are still broadcast.
428:        auto fcond = [](OpPatternKind kind, bool is_sink) { return kind <= kBroadcast; };
429:        if (CheckPath(graph_node, dom_node->parent->gnode, fcond)) {
430:          CommitFuse(graph_node, dom_node->parent->gnode);
```

A `kOutEWiseFusable` node fuses forward into its post-dominator **only if that dominator's own pattern is exactly `kElemWise`** — line 425. Nothing else. And the `else` branch that would let a `kCommReduce` node fuse forward does nothing at all (`graph_partitioner.cc:464`, `ICHECK(group_node->pattern == kCommReduce);` with no `CommitFuse` call). So a `kCommReduce` group is never the *source* of a forward fusion either.

**What this forbids, checked against the actual op registrations.** `src/relay/op/nn/nn.cc` tags `nn.matmul` (`:198`), `nn.dense` (`:238`), `nn.softmax` (`:455`), and `nn.batch_matmul` (`:1135`) all as `kOutEWiseFusable`. Since a `kOutEWiseFusable` node's *only* legal forward-fusion path requires its dominator to be `kElemWise`, and softmax's own pattern is `kOutEWiseFusable` (not `kElemWise`), **`matmul → softmax` and `softmax → matmul` can never be pulled into the same Relay fusion group, for any shape, at any batch size.** This is not a cost-model choice that a threshold could override — it is the traversal algorithm's own case statement. TVM will *always* partition an attention block into at least three groups (QKᵀ, softmax, ·V), never zero, never one.

**Mechanism.** Distinct from every resource-limit mechanism in wave 2 or wave 3: this is a **graph-algebra classification rule**, not a hardware budget. `kOutEWiseFusable` exists precisely to say "this op can absorb a cheap epilogue but is not itself absorbable into a chain of other complex ops" — the compiler author's own name for the category is a direct description of Blaze's own vocabulary ("matmul-sandwiched reduction," wave 2). The difference is that TVM enforces this as a hard partition, not a search: it never offers "fuse everything across the softmax" as a *candidate* the way Burn's greedy `merge_blocks` apparently does (per the root `CLAUDE.md`'s ledger, an alternative legal plan crossing this boundary was found and measured).

**Minimal Burn-expressible replication graph.** This is not a new architecture — it is a structural *prediction about an architecture already built*: `crates/blaze-bench`'s attention workload (`batch 8 × seq 256 × dim 256`, 4 blocks). TVM's rule predicts that any correct fuser confronted with `QKᵀ → softmax → ·V` must produce at least 2 boundaries per block purely from the op-pattern algebra — independent of register pressure, independent of shape. This is a **cross-check on an existing result**, not a build item: Blaze's own gate experiment found the winning masks all contain cut `b4`, and TVM's rule is a second, independent, structural reason a cut *must* exist there regardless of what the register-pressure story says.

**Predicted category.** INTERMEDIATE (already measured; this is corroborating theory, not a new prediction). **Confidence: High** that the source says what is quoted — independently re-derived from three separate files (`op_attr_types.h`, `graph_partitioner.cc`, `nn.cc`) that had to agree with each other for the reading to hold, and they do. **Shape-conditional: No** — this is the one rule in this packet that is *not* shape-conditional. It fires on op-pattern identity alone, which is exactly why it is ranked first: every shape-conditional rule below could in principle be tuned away by a big enough threshold; this one cannot.

---

### 2. TVM Relay: LayerNorm, GroupNorm and BatchNorm carry **no declared fusion pattern at all** — they default to opaque

**The rule, verbatim.** `src/relay/op/nn/nn.cc:1017-1028` registers `nn.layer_norm` with `describe`, `set_attrs_type`, `set_num_inputs`, three `add_argument` calls, `set_attr<FInferCorrectLayout>`, `set_support_level`, and `add_type_rel` — **no `.set_attr<TOpPattern>` call anywhere in the registration.** The same is true for `nn.batch_norm` (`:835-874`) and `nn.group_norm` (`:1062-1092`), confirmed by a full-text grep of the file for all three op names (no `TOpPattern` line appears within 40 lines of any of the three `RELAY_REGISTER_OP` calls).

What happens to an unregistered pattern, verbatim, `src/relay/transforms/fuse_ops.cc:183-189`:

```cc
183:    // If the pattern is not annotated we will default to opaque.
    ...
189:    OpPatternKind op_pattern = kOpaque;
```

**This is the opposite convention from softmax.** TVM's authors chose to expose `nn.softmax` to the fuser as a classified, partially-fusable `kOutEWiseFusable` op (rule 1 above) — but they never gave `nn.layer_norm`, `nn.group_norm`, or `nn.batch_norm` a pattern at all, so Relay's fuser sees each of them as a single, indivisible, opaque unit that cannot be fused *into*, cannot have anything fused *into it*, and offers the partition search **zero internal decision points**, structurally, by omission rather than by policy.

**Why this matters more than a new candidate — it revises an existing one.** Wave 2's candidate 1 (full transformer block, its own top recommendation) predicts LayerNorm's reduction inside the block adds *extra* matmul-sandwiched cut points beyond softmax's. Wave 3's candidates 2 and 3 (isolated LayerNorm, Apollo/FusionStitching) already found two independent academic systems measuring a LayerNorm-shaped reduction and getting full fusion, and flagged this as an open contradiction against wave 2's prediction. **This rule supplies the missing mechanism for why that contradiction might not be a contradiction at all**: if a mature production compiler's own authors never bothered to classify LayerNorm as decomposable — treating it as one atomic vendor-style kernel, the same convention cuDNN and CUTLASS ship fused-LayerNorm kernels under — then the "full fusion wins on LayerNorm" result in Apollo and FusionStitching may not be a search resolving in the direction of more fusion; it may be a search that was **never offered a genuine partial-fusion candidate for that op family in the first place**, because the tooling those systems build on inherited TVM/XLA-style opaque treatment of normalisation. Whether Burn's own CubeCL fuser follows TVM's convention (LayerNorm as one opaque primitive) or Blaze's assumption (LayerNorm decomposed into mean/variance/normalise/scale, each independently mergeable) is now the single most decision-relevant open question this project's own instrumented cut-count table (SE: 1 cut, GroupNorm: 1 cut, unchanging across depth) is already circumstantial evidence for — a plateau at exactly 1 is more consistent with "opaque, offers no internal search space" than with "matmul-sandwiched, offers a search space that Burn's greedy merge happens to always resolve the same way."

**Minimal Burn-expressible replication graph.** Exactly wave 3's recommendation #2 (isolated LayerNorm microbenchmark, primitive decomposition stacked N times) — this packet does not propose a new architecture here, it supplies a second, independent, primary-sourced reason that exact candidate is the right next build, and a sharper thing to look for once it runs: **count the accepted-merge boundaries specifically at the mean/variance/normalise seams**, not just the total. If Burn's own fuser shows zero cuts at those seams (consistent with TVM's opaque convention) while still showing cuts elsewhere, that is different evidence than zero cuts everywhere.

**Predicted category.** Ambiguous by design — this rule predicts the *isolated LayerNorm* candidate should classify closer to SE/GroupNorm's plateau (full-fusion-wins or a single flat cut) than to attention's growing cut count, which is the opposite of wave 2's original prediction and roughly the same direction as wave 3's literature finding. **Confidence: Medium-high** on the source reading (three separate op registrations checked, absence of a positive attribute is a weaker claim than presence of one, so this is flagged accordingly), **medium** on the inference that Burn follows the same convention — CubeCL's fuser was not read for this packet and may not share TVM's op-classification design at all. **Shape-conditional: No.**

---

### 3. XLA GPU: a hard, per-device shared-memory budget check on reduction fusion

**The rule, verbatim**, `xla/service/gpu/gpu_fusible.cc:851-871`:

```cc
851: FusionDecision FusionFitsInBudget(const HloInstruction& instr1,
                                      const HloInstruction& instr2,
                                      const se::DeviceDescription& device_info,
                                      bool is_consumer_producer_fusion,
                                      FusionInfoCache* cache /*=nullptr*/) {
     if (SharedMemoryUsage(instr1, cache, device_info) +
             SharedMemoryUsage(instr2, cache, device_info) >
         device_info.shared_memory_per_block()) {
       return FusionDecision::Forbid(
860:               "shared memory usage would be over the budget of ")
             << device_info.shared_memory_per_block() << "B";
     }

     if (NumUnnestedReductions(instr1, cache, device_info) +
             NumUnnestedReductions(instr2, cache, device_info) >
         kMaxUnnestedReductionOutputsPerFusion) {
       return FusionDecision::Forbid("over ")
869:            << kMaxUnnestedReductionOutputsPerFusion
             << " unnested reductions in fusion";
```

`kMaxUnnestedReductionOutputsPerFusion` is declared at `gpu_fusible.cc:704` as `constexpr int64_t ... = 8`, with the comment directly above it: *"Codegen'ing unnested reductions requires a lot of registers, so a MOF combining many of those runs a high risk of spilling."* The shared-memory estimate it is checked against is computed per-reduction in `SharedMemoryUsageNoCache` (`:629-668`), which distinguishes row reductions (`32 * primitive_size_sum` — "we write at most one element per warp to shared memory… we have at most 32 warps for a single row") from column reductions (`32 * (kMaxVectorSize * 32 + 1) * primitive_size_sum`).

**Mechanism.** This is the shared-memory/threadgroup-occupancy mechanism wave 2's candidate 4 already proposed on Apple-only evidence (a Metal developer-talk quote). This is **independent, primary-sourced, quantified, cross-vendor corroboration**: a totally different compiler team, targeting NVIDIA rather than Apple, hard-codes the identical resource — `device_info.shared_memory_per_block()`, a literal per-device byte budget — as a fusion-legality gate specifically for reductions. Wave 2's candidate was medium confidence because no vendor document quantified where the crossover sits; this rule shows a production team decided the crossover is worth a hard-coded device-queried check rather than a tuned heuristic, which strengthens the case that this mechanism is real and worth Blaze's own measurement rather than assumed transferable at a specific width.

**Minimal Burn-expressible replication graph.** Unchanged from wave 2's candidate 4: a softmax or LayerNorm swept wide on its reduction axis (hidden dimension or sequence length from the low hundreds into the thousands), looking for the point where a single-pass fused reduction's shared-memory demand crosses whatever CubeCL's own per-threadgroup budget is on the M5. This packet does not add a new architecture here — it raises this existing candidate's build priority, because it is now the most cross-vendor-corroborated shape-conditional mechanism in any of the five packets.

**Predicted category.** NO-FUSION above the crossover width, FULL-FUSION below it — a genuine category flip, shape-conditional by construction (the check is literally `bytes_used > device_budget`). **Confidence: High** on the source (verbatim, single file, unambiguous). **Shape-conditional: Yes — this is the packet's cleanest category-flipper candidate**, because the threshold is a hard inequality against a queryable device constant, not a heuristic tuned on someone else's workload distribution.

---

### 4. XLA GPU: multi-output fusion of two reductions is forbidden outright when their tile shapes differ

**The rule, verbatim**, `xla/service/gpu/gpu_fusible.cc:368-370`:

```cc
368:    if (hero1_is_unnested_reduce && hero2_is_unnested_reduce &&
369:        !AreReductionsMultiOutputFusionCompatible(hero2, hero1)) {
370:      return FusionDecision::Forbid("tiled reductions with different shapes");
```

Immediately below, a related and more general comment on why differing read patterns are penalised even outside this exact branch (`:385-388`): *"A multi-output fusion with roots that have different read patterns is generally not profitable. Input data will be read multiple times by different threads, which defeats the purpose of multi-output fusion. What is worse, increased register pressure can impact performance."*

**Mechanism.** Distinct from rule 3: rule 3 is about total shared-memory *capacity*, a sum. This rule is about *shape compatibility between two simultaneous outputs* — two reductions of different sizes cannot share one kernel's tiling scheme, independent of whether either alone would fit the memory budget. It is a topology mismatch, not a resource-budget overflow.

**What this implies for Blaze's own candidate space.** Every architecture built or proposed across all three prior waves is a linear chain with at most one reduction shape active at a time (attention: one softmax shape repeated per block; the residual MLP: no reduction proper; SE/GroupNorm: one pooling shape per block). **Nothing in the current matrix tests what happens when a graph asks the fuser to combine two reductions of genuinely different shapes into one output.** Wave 2 named this exact gap for soft-MoE (a branching topology with no fusion-search literature found); wave 3 confirmed no source in its own corpus studied a fan-out topology either. This rule gives that gap a concrete, Burn-buildable, non-branching form that is cheaper than soft-MoE to implement.

**Minimal Burn-expressible replication graph.** An **auxiliary-head architecture**: a shared backbone (e.g. the residual MLP or a small conv stack already built) feeding two simultaneous reduction outputs of different shapes from the same intermediate tensor — for instance a per-channel mean (shape `[C]`) for a normalisation-style branch and a single global scalar norm (shape `[1]`) for an auxiliary loss or gating branch, both consuming the same upstream activation, both live at once. This is a real, common pattern (an auxiliary classification head alongside a main head, or a gating scalar computed alongside a normalisation statistic) rather than a synthetic stress test, fully static, no dynamic shapes, and it is the first candidate in any of the five packets whose defining feature is **two simultaneous reductions of different output shapes sharing one producer**, rather than one reduction repeated N times.

**Predicted category.** NO-FUSION or INTERMEDIATE (the rule predicts the fuser should refuse to combine the two reduction outputs into one kernel; whether Burn's own merge machinery already avoids this the way Burn's `merge_blocks` avoided the conv/reduction pairing in the CNN workload, or whether it naively tries and pays for it, is the open question this candidate tests). **Confidence: High** on the source; **medium** on transfer to Burn, since CubeCL's own multi-output-fusion machinery (if any) was not read this wave. **Shape-conditional: Yes, but on shape *mismatch* rather than absolute size** — a genuinely different flavour of shape-conditionality from every other candidate in the four packets, worth naming as such.

---

### 5. PyTorch Inductor: fusing far-apart nodes is forbidden because it extends a tensor's live interval, not because it exceeds a register count

**The rule, verbatim**, `torch/_inductor/scheduler.py:7720-7745`:

```python
7720:    def are_long_distant_nodes(
             self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
         ) -> bool:
             """
             This function prevents fusion for nodes that can increase memory
             footprint. This problem is more common in horizontal fusion, where nodes
             that are far apart in the original order get fused, lengthening the live
             intervals of tensors. This is very evident in models with activation
             checkpointing, where the recomputed nodes from different checkpointed
             regions get fused and significantly increase the memory footprint.
             ...
             """
             proximity_score = max(
                 abs(node1.min_order - node2.max_order),
                 abs(node2.min_order - node1.max_order),
             )
7745:        return proximity_score > 64
```

Its sibling, `can_fusion_increase_peak_memory` (`scheduler.py:7615-7667`), computes a lower bound on extra memory allocation from fusion candidacy directly (buffers that would otherwise be reused if left unfused) and forbids the fusion when *"the saving for fusion can not trade off the extra memory allocation"* — with the honest comment at `:7667`, *"The factor 32 here is quite arbitrary."*

**Mechanism.** A named, distinct mechanism from every register-pressure or shared-memory-capacity story in this or any prior wave: **liveness extension across topological distance**, independent of how much on-chip resource either individual node uses. Two cheap elementwise nodes, neither expensive alone, can still be a bad fusion purely because fusing them forces whatever tensor sits between their positions in the original graph order to stay resident for the whole span between them. The comment names the real-world trigger explicitly: activation checkpointing, where a value recomputed for one purpose gets opportunistically fused with something unrelated far away, and the peak-memory cost of keeping both live dominates.

**Minimal Burn-expressible replication graph.** A **long-skip-connection network** — the forward-pass-only, static-shape analogue of the checkpointing pattern the comment names. A DenseNet-style or U-Net-style architecture where an early activation is held and consumed much later in the graph (concatenated or added into a block many layers downstream, rather than the adjacent-residual pattern already built), with the skip distance swept as the independent variable — e.g. `x0 → block1 → block2 → … → blockN`, with `x0` concatenated into `blockN`'s input alongside the normal chain, and N swept from 2 (adjacent, already covered by the existing residual-MLP workload) up past Inductor's own `proximity_score > 64` node-count threshold. This is a genuinely new topology in the current matrix: every architecture built so far is a chain or a chain-with-one-side-branch of bounded, small depth; nothing tests what happens to fusion policy as a **long-range dependency's span** grows, independent of the per-block op count.

**Predicted category.** NO-FUSION above the skip-distance threshold that makes materialising the skip cheaper than extending its live interval; FULL-FUSION or INTERMEDIATE below it — a distance-conditioned flip, mechanistically distinct from every width- or shape-conditioned flip already in the matrix (`mlp1025`'s alignment cliff, the persistent-reduction width crossover) because the independent variable here is **graph topology (hop count)**, not a tensor dimension. **Confidence: High** on the source (verbatim, unambiguous, the mechanism is stated in plain English by the function's own author); **medium** on whether Burn's own greedy `merge_blocks` — which the root `CLAUDE.md`'s ledger already documents as merging everything legal with no ranking — has any equivalent distance-awareness at all. If it does not, this candidate is a strong bet for a NO-FUSION win once the skip is long enough, because Burn would be paying the liveness cost Inductor's authors explicitly built a guard against. **Shape-conditional: Yes, on topological distance rather than tensor size — the packet's second category-flipper candidate, and the only one keyed on graph structure rather than a dimension.**

---

### 6. PyTorch Inductor: a shape-conditional threshold decides single-pass ("persistent") versus split reduction — a second, independent quantification of rule 3's mechanism

**The rule, verbatim**, `torch/_inductor/choices.py:448-467`:

```python
448:    def should_use_persistent_reduction(
             features: SIMDKernelFeatures,
             cooperative_reduction: bool,
         ) -> bool:
             """
             Heuristic to decide if a persistent reduction should be used.
             """
             ...
464:        threshold = {
465:            ReductionHint.INNER: 1024,
466:        }.get(reduction_hint, 64)
```

A persistent reduction keeps the entire reduction row resident for one fused pass; the alternative splits it into a multi-pass, lower-residency kernel. The threshold is **shape-conditional and hint-conditional**: 1024 elements when the reduction hint says the access pattern is favourably inner-contiguous, 64 otherwise — a 16× difference in where the same underlying decision flips, purely from how the surrounding access pattern is classified.

**Mechanism.** The same shared-memory/register-residency mechanism as rule 3 (XLA) and wave 2's candidate 4 (Apple Metal), from a *third* independent compiler team, on a *third* vendor's hardware (Inductor targets NVIDIA/AMD via Triton, distinct from XLA's own GPU backend and from Apple Metal), using a materially different number (1024/64 vs. XLA's queried device byte budget) — which is itself informative: three teams independently concluded this decision is real and worth hard-coding, and none of their numbers agree with each other, which is exactly the "thresholds are not transferable, mechanisms are" caveat wave 1 stated up front, now demonstrated with a third data point rather than assumed.

**Minimal Burn-expressible replication graph.** Identical to rule 3's — this is not a new candidate, it is a second, independently-derived numeric target for the same sweep. Practically: since Inductor's own threshold varies 16× by access-pattern classification alone, Blaze's sweep of this candidate should not expect a single clean crossover width the way a single vendor's number might suggest — it should expect the crossover to itself be sensitive to whatever access pattern the surrounding graph gives CubeCL's fuser, which is worth stating as an expectation before the sweep runs rather than discovering it as a surprise afterward.

**Predicted category.** Same as rule 3 — a width-conditioned NO-FUSION/FULL-FUSION flip. **Confidence: High** on the source. **Shape-conditional: Yes**, and doubly so — conditional on width *and* on access-pattern classification, which is new information this packet adds to that candidate's build plan even though the candidate itself is not new.

---

### 7. PyTorch Inductor: an expensive op with more than a handful of consumers gets materialised rather than duplicated — corrected against XLA's version of the same idea

**The rule, verbatim**, `torch/_inductor/config.py:908-911`:

```python
908: # control store vs recompute heuristic
909: # For fanouts, rematerialization can lead to exponential blowup. So, have
910: # smaller threshold
911: realize_reads_threshold = 4
```

**XLA's independent version of the same mechanism**, `xla/service/instruction_fusion.cc:1159-1167`:

```cc
1159:  // Cost condition: don't duplicate expensive instructions.
       if (!legality_check_only && FusionWouldDuplicate(*producer, *consumer) &&
1161:      (!may_duplicate_ || is_expensive_(*producer)) &&
           !IsAlwaysDuplicable(*producer)) {
1164:    VLOG(2) << "Fusion rejected: producer '" << producer->name()
                 << "' is too expensive to duplicate into '" << consumer->name()
                 << "'.";
     return FusionDecision::Forbid(...);
```

**The wave-1 correction, stated plainly.** Wave 1's citation of this mechanism (Snider & Liang 2023, quoting *"XLA maintains a list of 'expensive' operations… that should not be fused"*) reads, against the primary source, as an overstatement of what `IsExpensive` actually gates. Reading `instruction_fusion.cc:80-235` directly: `IsExpensive` classifies `kDot`, `kConvolution`, `kExp`, `kReduce`, and a long list of others as `true`. But the *only* place this classification is consulted (`:1159-1167`, quoted above) is inside a check that fires **conditional on `FusionWouldDuplicate`** — i.e. it governs whether an expensive op gets *recomputed once per consumer* when it has multiple fan-out consumers, not whether it may ever be fused at all. An expensive op with exactly one consumer is fused into that consumer freely; the same op with three consumers is fused into at most one of them, and the other two read a materialised buffer instead of recomputing it. This is a **recompute-avoidance rule with a fan-out precondition**, not a blanket non-fusability list — the distinction wave 1's own framing blurred, and it is worth restating precisely for anyone building the XLA-derived candidate from wave 1's table rather than from primary source.

**Mechanism.** The same class Inductor names explicitly: recompute-vs-materialise under fan-out, quantified by Inductor at a hard count (4 consumers) and by XLA at a boolean gate keyed on the op's own expense classification. Two independent production compilers, converging on the same shape of guard (fan-out triggers a materialise-instead-of-duplicate decision) via different mechanics (a fixed reader-count threshold vs. a per-op expense classification), which is reasonably strong convergent evidence the mechanism is general rather than an artefact of either compiler's internal architecture.

**Minimal Burn-expressible replication graph — already proposed, from a different corpus.** A **shared-computation fan-out block**: one moderately expensive elementwise or normalisation-adjacent op whose output feeds several independent downstream branches, swept as the independent variable against Inductor's own threshold of 4. This is the same topology wave 4's "shared-trunk, two-head fan-out" candidate proposes, built from a live GitHub issue (`pytorch/pytorch#191469`) rather than from source. **This is genuine convergence, not a coincidence worth diluting into two separate build items**: two completely disjoint corpora — a real production regression report, and the shipped source that would have prevented it — landed on the same mechanism the same day. Rules 4 and 7 are not the same candidate, though the graphs look superficially similar: rule 4's mechanism is *shape-incompatibility between two simultaneous reduction outputs sharing a kernel*; this rule's mechanism is *recompute-cost when one value is duplicated into several separately-fused consumers*. A single build could plausibly probe both if the two reduction outputs in rule 4's graph are also swept in fan-out count, but they are answering different questions and the result should be read as two data points, not collapsed into one.

**Predicted category.** NO-FUSION above the fan-out threshold (Burn should prefer materialising the shared value once the fan-out count crosses whatever its own fuser implicitly tolerates, if it has any such preference at all — which is itself the open question, since the root `CLAUDE.md`'s ledger records Burn's merge machinery as purely greedy with no cost-based duplication avoidance documented anywhere in the traced source). **Confidence: High** on both primary sources; **medium-low** on whether Burn's fuser has *any* mechanism analogous to this at all — if it does not, this candidate may simply show FULL-FUSION-wins-until-it-doesn't-for-unrelated-reasons rather than a clean fan-out-conditioned flip, and that null result is itself informative about a gap in Burn's fuser relative to two mature production compilers. **Shape-conditional: Yes, on consumer count rather than tensor size or op-count-along-a-chain — the packet's third, and most novel, category-flipper axis.**

---

### 8. Convergent but not diversifying — three compilers cap total fused-operand count for the same underlying reason

Named for completeness and then set aside rather than built, because it does not add a new mechanism to the matrix: Inductor's `max_fusion_size = 64` (`config.py:1015`, *"how many nodes to allow into a single fusion"*), XLA's `MaxOperandsAndOutputsPerFusion()` gate (`gpu_fusible.cc:774-836`, with the explicit comment *"a fusion with many operands, each GPU thread likely has to do a lot of work, and so possibly uses a lot of registers, thus limiting occupancy"*), and TVM's `kMaxFusedOps = 256` (`fuse_ops.cc:87`, enforced via `CountFusedNodesWithNewChild(...) > max_fuse_depth_` at `graph_partitioner.cc:379`) are three independent, hard-coded caps on raw fused-op or fused-operand count. This is the same register-pressure-via-kernel-size mechanism already covered by wave 1's elementwise-chain result and wave 2's register-pressure framing — three more numbers for the same story, not a new one. Not ranked as a build candidate; recorded so a future wave does not re-discover it and mistake three confirmations for a fifth mechanism.

---

## Contradictions and open tensions preserved

- **TVM's LayerNorm-is-opaque convention (rule 2) offers a structural explanation for wave 3's open contradiction** (Apollo and FusionStitching both measuring full-fusion-wins on a LayerNorm-shaped reduction, against Blaze's own softmax-shaped interior win), but it is an inference from a *different* compiler's source, not a direct resolution — Apollo and FusionStitching are built on MindSpore and XLA respectively, not TVM, and this packet did not check whether either inherits an equivalent opaque-LayerNorm convention. The isolated-LayerNorm build (wave 3's #2, now doubly motivated) is still the only thing that actually settles this for Burn specifically.
- **Rule 1's hard structural cut (TVM) sits in tension with Burn's own measured behaviour.** The root `CLAUDE.md`'s ledger records that Burn's greedy `merge_blocks` *does* sometimes cross the softmax boundary when left to its own default — that is precisely what Blaze's merge-veto experiment vetoes against, and precisely why an alternative plan beats "Burn's pick." If TVM is representative of mature compiler practice, Burn's fuser is measurably *less conservative* about reduction-crossing than a compiler that has shipped this exact restriction as a hard rule for years — which reframes part of Blaze's win: some of the 4.2% may be Blaze recovering ground a more mature compiler would never have given up in the first place, rather than discovering genuinely novel territory. This is worth stating plainly in the eventual write-up rather than left implicit.
- **This wave's compilers converge on far more hard-coded numeric caps (rule 8) than on named, distinct mechanisms.** Three teams independently picked a "cap total fused ops" number; only three teams independently named liveness-extension, fan-out-recompute, and shape-mismatch-in-MOF as *separate* concerns from raw register pressure. The mechanism count this wave adds is smaller than the rule count — worth noting so the eventual write-up's mechanism taxonomy is not inflated by counting near-duplicate caps as distinct findings.

## Gaps, named

- TVM's `main` branch no longer carries `include/tvm/relay/` or `src/relay/` (both returned HTTP 404); Relay is legacy tooling, superseded by Relax, and the last tag confirmed to carry it (`v0.17.0`, 2024) was used instead. Whether the *current* Relax fusion pass (`src/relax/transform/fuse_ops.cc` or equivalent) preserves, relaxes, or drops the `kOutEWiseFusable`-cannot-chain rule was not checked this wave — a real gap if TVM's current practice is later cited rather than its last-Relay-era practice.
- CubeCL's own fuser source (the actual system whose behaviour every prediction in this packet is a claim about) was not re-read this wave — every "predicted category" above is a prediction *from a different compiler's rule*, transferred by mechanism-analogy, exactly as wave 1 and wave 2's transfers from CUDA/NVIDIA literature to Apple Metal were. The root `CLAUDE.md`'s own verified-ledger table remains the only primary source for what CubeCL itself actually does, and it was consulted for grounding but not re-derived here.
- ONNX Runtime's fusion rules, named as in-scope in the brief, were not reached this wave — the corpus (Inductor, XLA, TVM) already produced eight ranked findings and the packet's own budget closed before a fourth compiler's source was opened. Named as a real gap for a future wave rather than silently dropped.
- The exact numeric shared-memory-per-block budget on Apple M5 (the quantity rule 3's Burn-side replication needs to predict *where* its crossover should sit, rather than merely that one exists) was not looked up this wave — Apple's own Metal Feature Set tables would be the primary source, and this is named as the natural next step for whichever session builds candidate 3/6.

## Recommended build list, deduplicated against waves 1–4, ranked

Items already recommended anywhere in waves 1–4 (soft-MoE, encoder-decoder cross-attention, DiT/AdaLN, width-parity, persistent RNN cells, NCHW/NHWC layout-forcing, threadgroup/shared-memory occupancy sweep, batch-size sweep for codegen-complexity collapse, isolated LayerNorm, the full transformer block, the QK-RMSNorm block, the aligned-width LayerNorm→GELU stack, and — this wave's one direct overlap — the shared-trunk two-head fan-out from wave 4's `#191469`) are not repeated here as new items. Rule 7 above is folded into that last one rather than listed separately: two disjoint corpora landing on the same candidate the same day is corroboration to cite when it is built, not two builds.

1. **Long-skip / DenseNet-style topology, skip distance swept** (rule 5). The single most novel candidate in this packet — no prior wave tests graph *distance* as an independent variable, only tensor dimensions and op counts along a single chain. Cheap relative to soft-MoE (no branching sub-networks, just a held tensor and a late concatenation), and it tests a mechanism (liveness extension) that two of Blaze's own already-named mechanisms (register pressure, alignment) do not cover.
2. **Auxiliary-head architecture with two differently-shaped simultaneous reductions** (rule 4). The cheapest available Burn-buildable instance of the fan-out/branching-topology gap wave 2 and wave 3 both named and neither built a minimal version of — soft-MoE tests fan-out of whole sub-networks; wave 4's shared-trunk candidate tests fan-out of a single duplicated value; this tests fan-out of reduction *shapes specifically differing from each other*, which none of the others do.
3. **Raise the priority of the threadgroup/shared-memory sweep** (wave 2's candidate 4, corroborated independently by rules 3 and 6 above from two more production compilers on two more vendors) — not a new build, but this packet's strongest argument that it should move up the queue: three independent teams, three different numbers, one mechanism, all converging on "reduction width vs. on-chip capacity is a real, hard-coded, shape-conditional fusion decision" is the densest corroboration any single candidate in any of the five packets now has.
4. **Instrument the isolated-LayerNorm build (wave 3's #2, also fed by wave 4's #119611) to separate cuts attributable to the normalisation seams from cuts attributable to anything else** (rule 2). Not a new build — a refinement of an already-recommended one, added because rule 2 gives a concrete, checkable prediction (near-zero cuts at the mean/variance/normalise boundaries specifically) that the existing plan did not have a reason to look for before this wave.

A fifth item is deliberately not added. Rule 8 (the three convergent op-count caps) and rule 1 (TVM's structural cut, already measured) are both genuine findings but neither implies a build Blaze does not already have — padding to five here would mean listing a citation as an architecture, which the confabulation guard this project runs on argues against as much for omission as for invention.

## What this packet does not do

It does not pick a build order beyond the ranking above, and it does not resolve any of the three open tensions it names — the TVM-vs-Burn conservatism gap, the LayerNorm-opacity question, or whether CubeCL's own fuser has any fan-out-aware recompute policy. Per this folder's convention, build-order and implementation choices belong with the measurement context in the root `CLAUDE.md` decision record.
