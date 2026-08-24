# Fusion-policy candidates, wave 2 — the matmul-sandwiched-reduction redirect

External research, 2026-08-24, gathered after the first packet's two strongest intermediate leads (squeeze-and-excitation, group-norm towers) were built and measured — both classified **full fusion** on both control axes, falsifying the packet's predictions. This wave starts from the mechanism that falsification exposed rather than from the fusion-tradeoff literature in the abstract, because the literature was never wrong about register pressure; it was silent about the one variable that turned out to decide everything in Burn specifically.

## The redirect, stated first because everything below is chosen against it

Blaze's own instrumented planner counted discovered merge-boundary cut points per architecture (`crates/blaze-bench/src/networks/CLAUDE.md:180-190`, 2026-08-24):

```
attention              5-8 cut points    the interior optimum lives here
residual MLP           2 cut points      the alignment cliff lives here
squeeze-excitation     1 cut point       at depths 2, 4 AND 6 — it does not grow
group-norm tower       1 cut point
depthwise-separable    1 cut point
CNN                    0 cut points
```

Two things in that table are the whole redirect, and both are Blaze's own primary measurement, not a citation. **Stacking depth does not multiply cut points on SE or GroupNorm** — the same folder file states explicitly that SE's cut count "does not grow" across depths 2, 4 and 6. **Attention's cut count does scale with structure** — a 4-block attention stack yields 5-8 cuts, roughly one to two per block, and the exhaustive gate sweep's own veto space (`b1`, `b4`, `b5` — three named boundaries in a 4-block stack) corroborates the same order of magnitude from the bench side (`CLAUDE.md`'s gate entry, 2026-08-23 session 2).

**The inference this packet is built on** (stated as inference because it is drawn from four data points, not from a paper): the difference is not "has a reduction" versus "has none" — SE and GroupNorm both have reductions and both plateaued. The difference is **what sits on either side of the reduction**. In SE and GroupNorm, the reduction is embedded inside a run of convolutions, and convolutions are already opaque, already-separate scheduling units in CubeCL's fuser — a conv forces a block boundary regardless of whether a reduction sits nearby, so the reduction adds no *new* decision for the merge machinery to make. In attention, the reduction (softmax) sits between two matmuls that are themselves elementwise-fusable with their neighbours — QK^T's output feeds directly into the softmax, and the softmax's output feeds directly into `@V`, so the fuser has a genuine choice about where to draw the block boundary, and that choice is what the merge veto exploits. Call this the **matmul-sandwiched reduction**: a reduction whose immediate producer and immediate consumer are both matmul-adjacent, elementwise-fusable regions, rather than convolution-adjacent opaque regions.

Every candidate below is ranked by how strongly it reproduces a matmul-sandwiched reduction, and by how many independent instances of one it stacks — because that second property is what separates attention (grows with depth) from SE (does not).

One caveat on the inference itself, stated honestly: it explains four data points and has not been tested against a fifth. The strongest test of it is candidate 1 below, and if a full transformer block does *not* show more cuts than plain attention, the "matmul-sandwiched" framing is wrong or incomplete and needs revising rather than defended.

---

## Category (c) — INTERMEDIATE candidates, ranked by (expected cut count × confidence)

### 1. Full transformer block — self-attention + LayerNorm + MLP, stacked — HIGHEST PRIORITY

**Structure.** `x → LN → [QK^T → scale → softmax → @V → proj] → residual add → LN → [Linear → GELU → Linear] → residual add`, repeated N times. This is attention's own workload with two LayerNorms added around it and a real MLP sub-block, rather than attention in isolation.

**Expected cut count and why.** Predicted higher than plain attention's 5-8, on the matmul-sandwiched hypothesis above: the pre-attention LayerNorm's reduction sits between the block's input (elementwise-adjacent to the previous block's residual add) and the QKV projection matmuls — matmul-sandwiched. The pre-MLP LayerNorm's reduction sits between the attention output projection (a matmul) and the MLP's first Linear (a matmul) — also matmul-sandwiched. So each block now poses three reduction boundaries with matmul on both sides (2 LayerNorms + 1 softmax) rather than attention's one, and if the mechanism scales the way it appears to, N blocks could pose on the order of 3N boundaries rather than the roughly 1-2N attention alone showed.

**Why an interior cut could beat both endpoints.** Same register-pressure logic as attention's own result, but compounded: fusing across a LayerNorm forces the whole normalised tensor to stay live through the following matmul, and doing that at two points per block (pre-attention and pre-MLP) rather than one gives the planner two independent decisions per block instead of one, which is exactly the kind of larger, richer search space the project needs to demonstrate the value of measurement over a heuristic.

**Burn-expressibility.** Fully static — LayerNorm, Linear, matmul, softmax, GELU, residual add are all ordinary tensor ops with no dynamic control flow and no data-dependent shapes. This is the lowest-implementation-risk candidate in the whole packet, since Blaze already has both halves (`attention/define_attention_block.rs` and `mlp/define_residual_feedforward_stack.rs`) built and could be composed directly rather than written from scratch.

**Confidence.** Medium-high. The mechanism is Blaze's own inference rather than a cited paper's claim, but it is grounded in four measured data points from this project, the two sub-components are independently already measured as intermediate-relevant (attention) and alignment-relevant (MLP), and general fusion literature agrees LayerNorm is a canonical reduce-then-broadcast site (AStitch, ASPLOS '22, cited in the first packet, names normalisation as one of its two named patterns, alongside the caveat that AStitch never tests whether a measured partition beats a compiler's static choice — the same caveat applies here). No paper was found that measures a full self-attention-plus-MLP block's partition space directly rather than attention alone or the MLP alone.

**Sources.** AStitch ASPLOS '22 (inherited from the first packet, re-read for this packet, exact same quotes — no new passage located; the PDF text extraction failed on a repeat attempt via WebFetch, so this packet does not add a new AStitch quote beyond what the first packet already verified). Apple Tech Talk 111373 (`https://developer.apple.com/videos/play/tech-talks/111373/`), same register/occupancy quote as before, confirmed still applicable since the mechanism (register lifetime extension across a fused span) is architecture-general.

---

### 2. Encoder-decoder cross-attention block (self-attention + cross-attention + MLP)

**Structure.** `x → LN → self-attn(x,x,x) → residual → LN → cross-attn(x, encoder_out, encoder_out) → residual → LN → MLP → residual`, repeated per decoder layer. Two independent softmax reductions per block instead of attention's one, each matmul-sandwiched (`Q@K^T → softmax → @V`), plus the same two LayerNorm boundaries as candidate 1.

**Expected cut count and why.** Predicted to exceed even candidate 1's expected count on a per-block basis — four matmul-sandwiched reductions per block (2 LayerNorms + self-attn softmax + cross-attn softmax) rather than three — but candidate 1 is ranked higher because it is strictly simpler to build and verify (one attention call, not two, and no second input tensor stream to construct for the encoder side), and the marginal information this candidate adds over candidate 1 is smaller than it looks: cross-attention's softmax boundary is structurally identical to self-attention's, just applied to a different key/value source, so it tests the same mechanism a second time rather than a new one. Worth building only after candidate 1 lands and if the matmul-sandwiched hypothesis needs a second confirming instance at a different topology (two attention calls rather than one, encoder-decoder rather than decoder-only).

**Burn-expressibility.** Static; needs a second synthetic input tensor to stand in for encoder output, which is a shape decision, not a control-flow one.

**Confidence.** Medium — same reasoning as candidate 1, one level down because it adds structural complexity without adding mechanism diversity.

**Sources.** No primary source specifically measuring encoder-decoder block partitioning was located; the search returned general architecture descriptions (Emergentmind topic pages, not primary literature) rather than a fusion-tradeoff paper. This candidate's justification rests entirely on the matmul-sandwiched inference above, and should be read as such.

---

### 3. Soft/dense mixture-of-experts feed-forward layer — different topology, not just more cuts

**Structure.** `x → Linear(gate) → softmax(over E experts) → [for each of E experts: Linear → activation → Linear, run on ALL tokens] → weighted broadcast-sum by gate scores`, stacked per layer. This is a **dense/dropless soft-MoE** — every expert processes every token, weighted by its softmax gate score — deliberately avoiding the top-k hard-routing variant, which needs data-dependent gather/scatter and would violate the project's no-dynamic-control-flow constraint.

**Expected cut count and why.** Genuinely uncertain, and that uncertainty is itself the reason to test it rather than skip it. The gating softmax is matmul-sandwiched (gate matmul in, weighted-sum-of-matmul-outputs out), which argues for at least one real cut per layer on the matmul-sandwiched hypothesis. What is new and untested by anything in the current matrix is the **fan-out topology**: E parallel branches rather than a single linear chain. Everything measured so far — attention, the MLP, SE, GroupNorm — is a chain or a chain-with-one-side-reduction. A soft-MoE layer is the first candidate in either packet whose graph branches into E independent sub-computations that must later be recombined, and Burn's greedy block-merge machinery has never been tested against that shape. It could produce many more cuts (each expert branch is a separate candidate for inclusion in the surrounding block) or it could produce very few (if the fuser treats the whole fan-out-then-combine as one opaque region, the way it appears to treat convolutions).

**Why an interior cut could beat both endpoints.** If fully fused, all E expert branches plus the gate plus the combine step share one kernel's register budget simultaneously — with E=8 small FFN branches, that is a plausible register-pressure ceiling distinct from attention's single large reduction. If not fused at all, the memory traffic between E separate expert outputs and the combine step is pure waste on a workload that is otherwise elementwise-cheap per branch. An intermediate plan — fusing the gate and the combine, but leaving each expert's own two-matmul body as its own block — is a structurally plausible middle ground nothing else in the matrix currently tests.

**Burn-expressibility.** Confirmed feasible without dynamic control flow, at the cost of doing E× the FLOPs a real sparse-routed MoE would do — softmax over E is a static-shape reduction over a small fixed axis, and the E expert bodies are E static tensor-op subgraphs combined by an elementwise weighted sum. A true top-k/dropless-with-capacity variant is also plausible (fixed-capacity buffers, static shapes, masked writes) but adds real implementation complexity for a question this candidate does not need answered — the dense form already poses the fan-out topology question cleanly.

**Confidence.** Medium-low on the specific prediction (full fusion vs no fusion vs intermediate is genuinely a coin flip here), medium-high on the candidate being *worth building* precisely because it is the one topology gap in the current matrix. FasterTransformer / SGLang integrate a fused `topk_gating_softmax` kernel as a vendor-shipped primitive (`https://github.com/NVIDIA/FasterTransformer`, referenced via the MoE search results), which is weak evidence that the industry treats the gating softmax as worth hand-fusing separately from the expert bodies — consistent with, but not proof of, an interior optimum existing at the plan level.

**Sources.** No fusion-plan-search paper was found studying MoE partition spaces directly; all sources found describe routing/dispatch optimisation (token-to-device placement, grouped GEMM scheduling) rather than the block-merge question this project asks. This is named as a gap rather than papered over.

---

### 4. Diffusion transformer block with AdaLN-Zero timestep modulation — PREDICTED NEGATIVE, build only as a confirming control

**Structure.** A timestep embedding (sinusoidal → MLP) produces per-block scale/shift/gate parameters via a small projection; these modulate LayerNorm output before attention and before the MLP (`x_modulated = LN(x) * (1 + scale) + shift`), per DiT's own design (Emergentmind DiT summary, and the apxml.com DiT-block walkthrough, both secondary sources describing the published DiT architecture rather than primary literature — no primary DiT paper text was fetched directly for this packet).

**Expected cut count and why.** Predicted to plateau like SE and GroupNorm, **not** to behave like attention or candidate 1 — stated as a prediction precisely so it is falsifiable rather than silently assumed. The reasoning: the timestep-conditioning branch (embedding → MLP → scale/shift/gate) is a broadcast-style modulation structurally identical to SE's global-pool-then-scale — a small side computation whose output broadcasts back into the main tensor via a cheap elementwise multiply-add, exactly the shape that failed to produce new cut points twice already. The block's own attention and MLP sub-parts still carry candidate 1's LayerNorm/softmax boundaries; the AdaLN addition is predicted to be inert on top of those, not to add anything.

**Why worth building despite the negative prediction.** A candidate genuinely worth building only if it might fail is not on this list to pad it — this one is included because a *third* confirmation of the broadcast-modulation-plateaus pattern, at a shape that is neither SE's convolutional context nor GroupNorm's, would upgrade "does not grow" from a two-instance observation to a three-instance pattern with a different substrate each time (conv, conv, transformer). If it instead shows growth, that falsifies the matmul-sandwiched-broadcast distinction directly, which is more informative than a third confirmation would be.

**Burn-expressibility.** Static; timestep embeddings are typically produced from a fixed sinusoidal function of an integer input, which is itself a deterministic elementwise computation with no control flow.

**Confidence.** Medium that the *prediction* (plateau, like SE/GN) is correct; this is explicitly the lowest-build-priority candidate in the intermediate category because a negative result here is expected rather than novel.

**Sources.** Architecture description only (secondary), no fusion-specific literature found.

---

### Deprioritised, and why (not built, not ranked)

- **RWKV / Mamba / SSM recurrences.** These pose a genuinely different fusion problem — sequential per-timestep dependency, which either unrolls into many small serialized ops (a different topology than the "one large fusable span either side of one reduction" shape this matrix targets) or requires the kind of hand-written persistent-kernel fusion Diamos et al. describe for LSTMs, which CubeCL's automatic block-merge fuser is not built to replicate. Mamba's own paper (`arXiv:2312.00752`) names kernel fusion as one of three hardware-aware strategies it uses, alongside a parallel associative scan and backward-pass recomputation — but that fusion is hand-authored for the scan operator specifically, not an instance of the block-merge search space Blaze measures. Relevant to a *different* future research question (does Burn's generic fuser handle recurrence-shaped graphs at all), out of scope for this wave.
- **VAE reparameterisation trick in isolation.** `z = mu + exp(0.5*logvar) * eps` is a short elementwise chain with no reduction in it at all — mechanistically indistinguishable from the existing `elementwise/` calibration workload once the encoder/decoder convolutional or linear stacks around it are stripped away. Including the surrounding encoder/decoder would just be the MLP or CNN workload again with a cosmetic reparameterisation step bolted on. Not a new mechanism.
- **Multi-query / grouped-query attention variants.** Same single-softmax-reduction structure as plain attention; the KV-head-sharing change affects memory footprint and matmul shape, not the reduction topology the merge machinery reacts to. Predicted to classify identically to attention itself, so building it spends effort confirming a result already in hand rather than testing new ground.
- **Contrastive/InfoNCE similarity head in isolation.** Structurally a single matmul-sandwiched softmax, same shape as one attention block, but typically appears once at the end of a graph (the loss head) rather than stacked N times — so it does not pose the "does cut count grow with repetition" question candidate 1 and 2 do. Would need to be built stacked behind a real encoder backbone to be informative, at which point it is testing the encoder's fusion behaviour, not the InfoNCE head's.

---

## Category (a) — NO-FUSION candidates, ranked by mechanism diversity

### 1. Width-parity / alignment sensitivity — DEEPENED, and the novelty claim is narrowed rather than confirmed or killed

This is the mechanism behind the project's own `mlp1025` result. The prior packet found no prior art at all; this wave found the *general* mechanism well documented across three independent sources, none of them Apple-Metal-specific and none of them testing a fusion-*plan-category* flip the way Blaze's result does.

**Source 1 — NVIDIA's own GEMM performance guide** (`https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html`, primary/vendor documentation, section 2.2, fetched and quoted directly this wave): *"When K is not divisible by 8, switching from cuBLAS 10.2 to cuBLAS 11.0 allows Tensor Cores to be used and results in 2-4x speedup"*, and, in the same section, *"among values of K that are not divisible by 8, even values still result in faster calculation than odd values."* This is a direct, primary, vendor-sourced statement that odd dimensions specifically (not merely non-power-of-two dimensions) underperform even ones in raw GEMM throughput — the closest external match found to Blaze's own odd/even flip, though it is about a GEMM's own reduction dimension K in isolation, not about a fused elementwise-plus-matmul *plan* choice.

**Source 2 — "From Roofline to Ruggedness"** (arXiv:2605.29752, fetched, abstract quoted, dated 2026), on Intel Arc B580 (Battlemage) via SYCL-TLA — genuinely NVIDIA-adjacent-but-not-NVIDIA hardware, which is itself useful: it shows the phenomenon is not cuBLAS-specific. Its abstract states: *"Adjacent GEMM problems that differ by a single 128-element step in N can show 30% different throughput,"* with an initial measured roughness of 16.8 TFLOPs per 128-element step across 32,768 configurations spanning M/N/K from 128 to 4,096. This is a **new source not in the first packet**, and it is the strongest available evidence that dimension-sensitive performance "ruggedness" in fused/tiled GEMM kernels is a cross-vendor phenomenon rather than an NVIDIA or a Metal peculiarity — but it measures a *tiling* cliff at 128-element granularity on a bare GEMM, not a *fusion-plan-category* flip at a 1-element width difference the way `mlp1025` does. The mechanisms plausibly share a root cause (tile/wave-quantisation boundaries interacting with vectorised memory access), but the specific claim shapes differ.

**Source 3 — general tensor-compiler literature (TVM/Halide padding-for-vectorisation).** Search results describe padding tensor dimensions to SIMD-width multiples specifically to enable vectorised code generation, and note that non-aligned shapes force scalar fallback loops — a mechanism consistent with, but again not identical to, Blaze's finding. No primary paper URL was pinned down for this row; it is reported as the general, textbook-level consensus rather than as a specific citable claim.

**The honest verdict.** The *mechanism class* — non-aligned tensor dimensions defeat vectorised/tiled fused kernels — is well established across at least three independent technical sources spanning two vendors and one general-compiler tradition. **What remains genuinely unlocated in the external literature is the specific claim Blaze would need to call novel without qualification: that this sensitivity flips which fusion *partition* is optimal, at a one-unit width difference, on Apple Silicon.** The write-up should claim novelty of the *specific instance and its magnitude on this hardware*, not of the *general alignment-sensitivity phenomenon*, which is well precedented. This is a narrower and more defensible claim than the first packet's "no prior art found" framing implied, and it should replace that framing rather than sit beside it unqualified.

### 2. Persistent/fused RNN cells past the register ceiling — DEEPENED, confidence downgraded

Diamos et al., ICML 2016 (already cited in the first packet, `http://proceedings.mlr.press/v48/diamos16.pdf`), quoted again for context: *"we dedicate 896 bytes to store recurrent weights"* — their persistent kernel keeps the recurrent weight matrix resident in registers/shared memory across the whole sequence, and that residency is what breaks down past a hidden-size ceiling.

**The concrete Burn-expressible shape**, as requested: an LSTM or GRU cell, hidden size swept from roughly 512 to 2048 in steps that straddle a plausible register-file ceiling (the paper's own reported crossover is a TitanX-specific number and must be treated as illustrative rather than transferable — flagged CUDA, per the source bar), unrolled statically over a fixed sequence length (e.g. 32-64 steps), batch swept from small (4-16, where the paper's persistent-kernel advantage is largest) to large (512+, where GEMM-based execution is reported to win).

**Why confidence is downgraded from the first packet's framing.** The first packet's table read as if Burn's own fuser could reproduce Diamos's crossover. It almost certainly cannot in the way the paper means it: Diamos's speedup comes from a **hand-written persistent kernel** that explicitly pins weights across the whole sequence — a specific low-level engineering technique, not the output of an automatic block-merge search over a naively-unrolled graph. What Burn's fuser *can* plausibly do is decide whether to fuse each timestep's small matmul-plus-gate-elementwise chain into a single kernel per step or leave it as separate ops — a real but much smaller decision than the one the paper measures. Building this candidate tests **whether Burn's automatic fusion of a naively unrolled recurrent cell wins or loses**, which is a legitimate and diverse mechanism to add to the no-fusion column, but it is not the same claim as "reproduces Diamos's 30× crossover," and the write-up must not conflate the two. Confidence downgraded from the first packet's "High mechanism / inferred crossover" to **medium mechanism, low confidence in reproducing any specific crossover number** on this hardware via this fuser.

### 3. Layout-forcing fusion around vendor conv kernels (NCHW/NHWC) — unchanged, still unmeasured

Retained from the first packet unmodified: TensorRT#4677 (`https://github.com/NVIDIA/tensorrt/issues/4677`) reports forced transposes around fused conv ops costing more than they save; Burn's own `nhwc_relayout/fuser.rs` carries a literal `TODO: proper score calculation`, confirmed again this session by the verified-ledger table in the root `CLAUDE.md`. No new external source located this wave — this candidate's evidence base is exactly what it was, and it remains an engineering-measurement candidate (build a mixed-layout conv graph, measure) rather than one needing more literature.

### 4. NEW — shared-memory / threadgroup-occupancy ceiling on a wide reduction, distinct from both the register-pressure and the alignment mechanisms

**The gap this fills.** The elementwise chain's full-fusion win is attributed to register pressure specifically (Apple Tech Talk 111373: registers spill, occupancy drops). The MLP's no-fusion win is attributed to alignment/vectorisation. Both packets so far have named exactly these two GPU resource-limit mechanisms. A third, distinct resource ceiling exists in the same source material and has not been proposed as a candidate: **threadgroup (shared) memory**, which is a separate, explicitly-traded-off resource from registers on Apple GPUs.

**Source.** Apple's own Metal developer documentation (via the search results this wave, `https://developer.apple.com/videos/play/tech-talks/10580/` and related Metal performance material): *"With high threadgroup memory usage, the only way to increase occupancy is to reduce the amount of shared memory used,"* and separately, on the trade Apple's compiler makes: *"Apple would rather you spill to device memory than create chances to decrease ALU utilization."* This is a primary, vendor-documented, Metal-specific (not CUDA-derived) statement that threadgroup memory and occupancy trade off independently of the register-spill mechanism already named for the elementwise chain.

**The candidate this implies.** A reduction wide enough that materialising its input row in threadgroup memory (a common technique for a numerically-stable softmax or a LayerNorm's mean/variance pass) genuinely competes for the shared-memory budget — e.g. a normalisation or softmax over an unusually wide axis (hidden dimension or sequence length in the multiple thousands), swept as the independent variable, expecting a crossover where a two-pass unfused reduction (which can use less shared memory per pass) starts to beat a single fused kernel that must hold the whole row resident.

**Why this is a genuinely different mechanism from the other three named so far**, stated so the diversity claim in the task is checkable: register pressure (elementwise chain) is about *how long a value's lifetime is once fused*; alignment (the MLP) is about *whether a value's byte layout supports vectorised instructions at all*; layout-forcing (NCHW/NHWC) is about *whether fusion inserts an extra data-movement op*; this candidate is about *how much on-chip shared-memory capacity a single kernel is allowed to claim before occupancy collapses*, which is a resource axis none of the other three touch.

**Confidence.** Medium — the mechanism is primary-sourced and Metal-specific (a genuine improvement over the CUDA-derived thresholds elsewhere in both packets), but no paper or vendor document was found quantifying a specific width at which the crossover occurs on Apple Silicon; that number would have to come from Blaze's own measurement, exactly as the project's own methodology intends.

### Deprioritised

- **GEMM epilogue vs bare vendor GEMM** — retained conceptually from the first packet (Colfax CUTLASS note, unchanged), but no longer a "candidate to build": Blaze already built and measured this exact mechanism as `gemm_epilogue/`, reproducing the original 21.5% unfused win and a provisional 5.46-7.56% result at a larger shape (`crates/blaze-bench/src/networks/CLAUDE.md:196`). This mechanism has graduated from "candidate" to "member," and is listed here only so a future reader does not re-propose it as new.
- **XLA's hard "never fuse" op list** (Snider & Liang 2023, `arXiv:2301.13062`, unchanged from the first packet) — strong evidence a whole op class is better unfused in a different compiler, but not something Burn exposes a comparable policy for, so there is no direct way to build a Burn-expressible test of *this specific claim* rather than of the general "some ops resist fusion" idea already covered by the other rows.

---

## Contradictions and open tensions preserved

- **The matmul-sandwiched-reduction hypothesis is Blaze's own inference, not literature.** It explains all four current data points cleanly but has been tested against zero new architectures. Candidate 1 (full transformer block) is simultaneously this packet's top recommendation and its most direct falsification test — if it plateaus like SE and GroupNorm did, the hypothesis needs revision, not defence.
- **The width-parity "novelty" framing from the first packet is narrowed, not overturned.** The mechanism class has real prior art (NVIDIA's own docs, an Intel-hardware arXiv paper, general compiler literature); the specific fusion-plan-category-flip claim at ±1 width on Apple Metal still has none located. Both statements are true and the write-up needs both, not the stronger one alone.
- **The RNN candidate's crossover number is not transferable, and neither is its mechanism at the fidelity the first packet implied.** Diamos et al. measure a hand-written persistent kernel; Burn's automatic fuser is a different, much less aggressive, mechanism. Building the candidate is still worthwhile — it tests a real and distinct question — but the paper's own numbers must not be quoted as a prediction for what Burn will do.

## Gaps, named

- No primary source was found studying MoE, soft-MoE, or any fan-out/branching topology's fusion-plan partition space specifically — candidate 3's cut-count prediction is genuinely unconfirmed either direction, which is exactly why it is flagged as worth building rather than worth trusting.
- No primary source was found for a full self-attention-plus-MLP transformer block's partition space measured against an automatic fuser (as opposed to attention alone, which several papers cover). Candidate 1 is this packet's best-justified guess, not a documented result.
- ClusterFusion++ (`arXiv:2604.23553`) was fetched and its PDF did not extract as readable text via the available tooling; its title implies a distinction between cluster-level (partial) and full-transformer-block fusion on NVIDIA Hopper hardware, which is weak circumstantial support for treating full-block fusion as a genuinely harder, distinct problem from attention-alone fusion — but no verified quote could be pulled from it, and it should not be cited as a source of specific claims until re-fetched successfully.
- AStitch's own Figure 4 transformer worked example, mentioned in the first packet, could not be re-extracted as readable text this wave either (repeat PDF fetch failure); this packet relies on the first packet's already-verified quotes from that paper rather than adding new ones.

## What this packet does not do

It does not pick the build order, and it does not resolve the open question of whether the matmul-sandwiched-reduction inference is correct — only a measurement can do that. Build-order and implementation choices belong with the measurement context in the root `CLAUDE.md`'s decision record, per this folder's stated convention.
