# Fusion-policy candidates, wave 4 — practitioner regression reports from the field

Renamed from an initial "wave 3" draft to "wave 4": a sibling research dispatch landed a wave-3 packet (academic partition-search evaluations) concurrently, in the same session, on the same date. This packet does not read or depend on that one — the two were gathered independently against disjoint corpora (that packet reads papers' evaluation sections; this one reads GitHub issue trackers) — but the numbering is kept sequential rather than colliding.

External research, 2026-08-24, mining a corpus the first two packets did not touch: real users reporting that **kernel fusion made their workload slower**, on `pytorch/pytorch` (inductor), `openxla/xla`, `jax-ml/jax`, `triton-lang/triton`, and our own `tracel-ai/burn` / `tracel-ai/cubecl` trackers. Every issue below was fetched and read in full via `gh issue view --json body,comments`, not judged from a search snippet — the search snippet is never quoted as if it were the finding. Where a thread was searched for but not fetched (a title looked promising but reading it would not have changed the packet, or a fetch genuinely failed), it is named as a gap rather than cited.

**Framing correction before the table, because it changes how to read every row below.** The brief asked for "op patterns and shapes" the way a benchmark paper reports them. Practitioner reports do not talk that way. What a real regression report actually contains is: a minimal repro (sometimes a whole model), a profiler diff, and — when a maintainer engages — an identified root-cause mechanism inside the compiler's fusion heuristic. The shape is almost always incidental to the report (whatever the user's model happened to be); the mechanism is the reusable part. So this packet is organised by mechanism, same as wave 2, and the "shape" column is honestly the specific numbers the reporter happened to use, not a swept parameter.

## Search corpus actually covered, and what came up empty

| Corpus | Queries run | Yield |
|---|---|---|
| `tracel-ai/burn`, `tracel-ai/cubecl` | `fusion slow/regression/overhead`, `disable fusion`, `slower`, `fusion` (title, broad) | No clean "fusion plan choice hurt" report with a shape. Two adjacent findings kept anyway (framework overhead, Metal launch overhead) |
| `pytorch/pytorch` | `torch.compile slower`, `fusion slower`, `epilogue/conv/layernorm/softmax/attention/reduction fusion slower`, `over-fusion`, `fused kernel slower`, `unfused faster`, `disable fusion faster`, `max_fusion_size`, `realize_reads_threshold`, `grouped/vertical/horizontal fusion regression`, `kernel fusion hurts` | **Highest yield of the three frameworks** — three dev-diagnosed regressions fetched in full, below |
| `openxla/xla`, `jax-ml/jax` | `XLA/fusion slower`, `fusion regression`, `jit slower fusion`, `fused kernel slower`, `fusion slow/overhead/too aggressive/budget`, `kFusion slower`, `jit slow`, `compile slower than eager` | One real mechanism discussion (broadcast duplication) but **no measured regression** attached to it — the GPU path was confirmed by a maintainer not to use the vulnerable code anymore. One jit-slower report that resolved to **CPU-backend-specific**, explicitly out of scope per the brief's GPU/Metal framing |
| `triton-lang/triton` | `fusion slower`, `over-fusion`, `fusion regression` | Nothing on-topic |
| Web (dev-discuss.pytorch.org, forums) | `dev-discuss.pytorch.org inductor over-fusion register pressure slower` | Confirmed the persistent-reduction/register-pressure mechanism is discussed in the ecosystem (a third-party technical blog, `karthick.ai`, was surfaced but **not fetched** — named as a gap, not cited) |

---

## Ranked reports — dev-diagnosed mechanism, quoted, with a Burn-expressible replication graph

### 1. PyTorch #179423 + PR #179494 — over-fusion of a normalization backward creates a 11,855-line kernel that is slower than two smaller ones

**Link, date.** [`pytorch/pytorch#179423`](https://github.com/pytorch/pytorch/issues/179423), opened 2026-04-05; fix PR [`#179494`](https://github.com/pytorch/pytorch/pull/179494), merged the next day.

**Quoted diagnosis, verbatim from the fetched issue body:**
> "Inductor generates fewer but larger fused Triton kernels in 2.11: … Key difference: 2.11 fuses `_fused_rms_norm_backward` into adjacent kernels. 2.9.1 keeps them separate. The larger fused kernels run slower."

And from the fix PR body, which is the sharper, root-cause version:
> "`FusedMixOrderReductions.sub_node_can_fuse()` absorbs additional nodes into mixed-order reduction kernels without checking the resulting load count. This creates Triton kernels with excessive `tl.load()` calls in the RSPLIT loop, causing register spills and a **+6.3ms/step regression** on H100."

**Op pattern and shape.** The reporter's own model, quoted from the PR: a transformer, `dim=512`, 11 blocks, GQA attention with **QK-RMSNorm** (RMSNorm applied to Q and K individually before the attention matmul), squared-leaky-ReLU MLP, RMSNorm before both attention and MLP sub-blocks (4 RMSNorm sites per block, plus a final one). Batch×seq = 32×2048, bf16 autocast. The specific failing pattern: `mix_order_reduction` fuses two reductions over the *same data but different iteration orders* — the RMSNorm-backward's inner reduction (`ncol=512`) and the weight-gradient's outer reduction (`xnumel=98304`) — into one kernel, then `sub_node_can_fuse` keeps absorbing surrounding pointwise ops into that same kernel with no cap on how many loads accumulate.

**Mechanism.** Register spill from an unbounded fusion size, specifically triggered by combining two reductions with different iteration orders (mixed-order reduction) plus greedy absorption of neighbouring pointwise ops. This is the same resource-ceiling family Blaze's attention result already lives in (register pressure from an extended live range), but the *trigger* is new and more specific than "a reduction exists": it is **two reductions over the same tensor, walked in different orders, sharing one kernel**.

**Metal-transferability.** The specific failure surface — Triton's `RSPLIT` loop and its `tl.load()` accounting — is CUDA/Triton-codegen-specific and does not transfer literally. The underlying resource mechanism — a fused kernel's live-value count growing past what the register file holds, forcing spills — is architecture-general and independently confirmed on Apple Silicon by the Metal Tech Talk source already cited in waves 1 and 2 ("The GPU lowers occupancy to keep registers on chip… excessive eviction and data thrashing"). Label: **mechanism transfers, exact trigger threshold (RSPLIT/load-count) does not.**

**Burn-expressible replication graph.** This is a forward-only project (per the root ledger's standing caveat, backward-pass fusion is out of scope), so the exact backward-pass repro cannot be built as-is. But the **forward-pass shape of the same model is directly buildable and is a genuinely new candidate**, not yet proposed in either earlier packet: `x → RMSNorm → [Q,K,V proj] → RMSNorm(Q) → RMSNorm(K) → softmax(QK^T/√d) → @V → proj → residual → RMSNorm → [Linear → squared-leaky-relu → Linear] → residual`, stacked N times. Every op — RMSNorm, matmul, softmax, elementwise square, leaky-relu, residual add — is an ordinary static tensor op with no dynamic control flow. Compared with wave 2's candidate 1 (plain LayerNorm transformer block, 3 matmul-sandwiched reductions/block: pre-attn LN, softmax, pre-MLP LN), **this shape has four**: pre-attn RMSNorm, Q-RMSNorm, K-RMSNorm, pre-MLP RMSNorm, plus the softmax — five reduction sites per block rather than three. On wave 2's own matmul-sandwiched-reduction hypothesis, this predicts a *larger* cut-count than wave 2's candidate 1, making it a stronger test of whether cut count keeps scaling with reduction density or saturates.

**Predicted Blaze category.** Intermediate (forward-pass analogue of a confirmed full-fusion-hurts result on the backward pass of the identical architecture).

**Confidence.** High on the mechanism and the shape (both directly quoted from a merged, maintainer-reviewed fix with a working minimal repro); medium on whether the *forward* pass reproduces a comparable effect, since the regression was measured on backward and Blaze's own standing caveat is that forward-only numbers cover "roughly a third of a training step" — stated as an open question, not assumed.

---

### 2. PyTorch #119611 — a real-world confirmation that a LayerNorm→GELU stack is fusion-sensitive, at an *aligned* width

**Link, date.** [`pytorch/pytorch#119611`](https://github.com/pytorch/pytorch/issues/119611), opened 2024-02-10, open/tracked for over a year before resolving.

**Quoted diagnosis, verbatim:**
> "compiled: 12249.492us / eager: 12180.403us … This is... not ideal. It seems something specific-ish to Gelu - changing it to relu makes `torch.compile` perform better."

And the maintainer's (`eellison`) own follow-up, quoting a second maintainer (`Chillee`/Horace He):
> "horace says he can get better perf by adjusting `realize_reads_threshold = 10`, `realize_opcount_threshold = 50`."

Fifteen months later a triage comment (`Chillee`, 2024-09-12) confirms the regression was still live: *"we're still slower (although we do use less memory)"* — and only resolves by 2025-07-11, per `BoyuanFeng`'s close-out comment.

**Op pattern and shape.** `nn.Sequential(Linear(4096,4096), LayerNorm([4096]), GELU())`, stacked 10 deep, batch 2048, bf16, forward **and backward** (`.sum().backward()`).

**Mechanism.** Less precisely diagnosed than #179423 — no maintainer ever produced a kernel-count profiler diff the way #179423's reporter did — but the two facts on record (GELU specifically triggers it; tuning the two *fusion-eagerness thresholds* changes the outcome) point at the same family: Inductor's default fusion greediness pulls a wide reduction (LayerNorm) and a non-trivial elementwise op (GELU, which is itself a multi-term polynomial/erf approximation, unlike ReLU's single compare) into one kernel, and doing that repeatedly across ten stacked blocks compounds whatever the per-kernel cost is.

**Why this is worth recording even though the exact cause was never pinned down.** It is a second, independent, real-world data point that the LayerNorm/GELU family is fusion-fragile, **at an aligned width** (4096 = 2¹²), which is a meaningfully different regime from Blaze's own `mlp1025` result — that result is specifically about an *odd, unaligned* width. If Blaze's mechanism were purely alignment-driven, an aligned-4096 stack should not show any fusion sensitivity at all; this report says a maintainer-grade compiler *did* show sensitivity there too, for over a year, before a separate line of Inductor improvements incidentally fixed it. That is evidence the width-parity story from wave 1/2 is not the whole picture — activation complexity (GELU vs ReLU) is at least a contributing variable independent of alignment, and the write-up's width-parity novelty claim should be read against this rather than around it.

**Metal-transferability.** No CUDA-specific mechanism is named here at all (no register/warp claim), so nothing to discount — but also nothing precise enough to claim as architecture-general either. Label: **mechanism unclear, so transferability is unclear rather than confirmed.**

**Burn-expressible replication graph.** `x → [Linear(4096,4096) → LayerNorm([4096]) → GELU] × 10`, no residual (the reporter's own repro has none — worth building faithfully first, then adding a residual as a variant since Blaze's own MLP candidates all use one). Fully static, batch 2048, forward-only (backward is out of scope). This is close to but not identical to Blaze's existing `mlp1025` workload: same LayerNorm→Linear→activation shape family, but **aligned width, GELU not GELU-then-Linear-then-residual, and no residual add**. Building it is cheap (the MLP network file already exists) and it functions as a **falsification test**: if it classifies "full fusion wins" or "flat," that is evidence the odd-width mechanism and this report's mechanism are genuinely different phenomena rather than the same one at two widths.

**Predicted Blaze category.** Uncertain by design — this is a probe, not a confident prediction. If width-parity is the *only* driver of the existing `mlp1025` result, this aligned variant should land in category (b) (full fusion wins, same as the CNN/chain). If GELU's complexity is an independent contributor, it could land in (a) or (c) even at aligned width, which would be the more interesting and more novel result.

**Confidence.** Medium. The regression is real and independently re-confirmed at two points fifteen months apart by two different maintainers, but the mechanism itself was never nailed down with a profiler diff the way #179423 was — the `realize_reads_threshold` remark is a workaround discovered empirically, not a stated root cause.

---

### 3. PyTorch #191469 — over-fusion duplicating a shared producer into a larger consumer's kernel, a mechanism distinct from register pressure

**Link, date.** [`pytorch/pytorch#191469`](https://github.com/pytorch/pytorch/issues/191469), opened 2026-07-29, still open/in-triage as of the fetch (a contributor volunteered to fix it; no merged PR found).

**Quoted description, verbatim from the fetched body:**
> "A performance regression is observed in the `pyhpc_turbulent_kinetic_energy` TorchDynamo benchmark after upgrading from PyTorch 2.12 to PyTorch 2.13… On 4080Super GPU, `pyhpc_turbulent_kinetic_energy` is **15% slower**. I found a TorchInductor performance regression where a computation producing a 2D slice is inlined into a full 3D tensor reconstruction kernel."

The minimal repro directly sets the same threshold flag #119611's maintainer recommended tuning, as a way of *forcing* the bad fusion decision to reproduce it deterministically:
```python
with config.patch(realize_reads_threshold=1):
    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
```

**Op pattern and shape.** `p = a[...,1]*b[...,0] + c[...,1]*d[...,0]` (a small 2D elementwise computation sliced out of 3D tensors, shape `[200,200,26]`), then `torch.select_scatter(base, p, dim=2, index=1)` — writing that 2D result back into one slice of a larger 3D tensor.

**Mechanism — genuinely distinct from #179423 and worth naming as its own category.** #179423's mechanism is *register pressure from a kernel that grew too large*. This one is different: the small 2D producer computation gets **inlined into the full 3D reconstruction kernel**, meaning the 3D kernel now redundantly recomputes (or at minimum re-touches, at 3D-tensor granularity) work that only needed to happen at 2D scale, once. This is a **redundant-computation** mechanism rather than a resource-ceiling mechanism — fusion here is not "too expensive to run," it is "computing more than the unfused version would have." No comparable mechanism is named in either earlier packet.

**Metal-transferability.** The mechanism as stated is about scheduling/lowering logic (which tensor rank a producer gets inlined at), not about a GPU-architecture resource limit at all — it is a compiler decision that is equally possible to make badly on any backend. Label: **mechanism is architecture-neutral by construction; this is not a hardware-resource story the way the other two are.**

**Burn-expressible replication graph.** Not directly — `select_scatter` and the surrounding indexing pattern are outside Blaze's declared scope (no scatter/gather ops, no custom kernels). But the **underlying topology is buildable in a different, in-scope shape**: any graph where one intermediate tensor is consumed by two or more downstream ops that each get fused into their own block — for example `h = LN(x); a = Linear_A(h) → activation; b = Linear_B(h) → activation` (a shared trunk feeding two heads) — poses the same question Burn's merge machinery has never been tested against: does duplicating `h`'s computation into both consumers' fused kernels (rather than computing it once and materialising it) show up as a measurable regression the way it did here? This is a genuinely new topology candidate, distinct from wave 2's soft-MoE fan-out (which recombines E *parallel* branches) — this is a **fan-out from a single shared reduction into multiple independent consumers**, closer to a multi-head readout than a mixture layer.

**Predicted Blaze category.** Unclear/genuinely untested — flagged as worth building precisely because nothing in either existing packet poses a shared-producer fan-out, and this report is the only piece of evidence, anywhere in this wave, that the *duplication* mechanism (as opposed to the *register-pressure* mechanism) is real and measured in production.

**Confidence.** Medium-high on the mechanism being real (a maintainer accepted the triage and a contributor is fixing it, so this was not dismissed as user error); low on how strongly it would transfer to the shared-trunk topology proposed above, since the actual reproduction is scatter-specific and the generalisation to a plain shared-reduction fan-out is this packet's own inference, not a tested claim.

---

## Field evidence that is not a build candidate but is directly load-bearing for Blaze's own selection-cost arithmetic

### Burn/CubeCL #4807 — an independent, third-party measurement of the framework tax Blaze's own selection procedure also pays

**Link, date.** [`tracel-ai/burn#4807`](https://github.com/tracel-ai/burn/issues/4807), opened 2026-04-15, still open, no comments (self-filed by a maintainer, not yet triaged with a fix).

**Quoted, verbatim:**
> "With burn-fusion layered on top of burn-cubecl, we observe a ~40% slowdown on model inference compared to running burn-cubecl directly — even with all fusion optimizations disabled and the exact same kernels executing… **Workload**: transformer block inference, 62 kernels. **Without fusion**: ~800 µs end-to-end. **With fusion (no optimizations)**: ~1.2 ms end-to-end. **Overhead**: ~400 µs / ~40%, spread across 62 kernels (~6.5 µs per kernel of pure framework tax)."

**Why this belongs in the packet despite not being a build candidate.** It is the strongest available field evidence — from Burn's own tracker, the single highest-priority corpus named in the brief — that **routing a kernel through the fusion machinery at all has a fixed per-kernel cost, independent of whether anything gets fused**. That number (~6.5 µs/kernel) is an *independent, third-party measurement* of exactly the kind of overhead Blaze's own runtime planner pays per candidate during selection, and it corroborates rather than duplicates the root `CLAUDE.md`'s own successive-halving section (which derived selection cost from Blaze's own bench, not from an external source). It is named here as a **triangulating data point**, not a new claim.

**Metal-transferability.** Not stated by device in the report (the reporter does not name a backend), but the mechanism list they propose investigating — channel/thread-local dispatch, IR allocation churn, handle reference counting — is backend-generic Rust/CubeCL machinery, not CUDA-specific. Label: **plausibly device-neutral, unconfirmed.**

---

## Reports checked, fetched, and excluded — with the reason, so they are not re-proposed

| Report | Why excluded |
|---|---|
| [`pytorch/pytorch#148073`](https://github.com/pytorch/pytorch/issues/148073), "slows down exponentially for certain graphs" | Fetched in full. The maintainer diagnosis (`bdhirsh`, `eellison`) attributes it to **compile time** — `Pointwise.store_output` running recursively during lowering — not runtime kernel execution. The brief explicitly excludes compile-time-attributed slowdowns; excluded on that criterion even though the same `realize_reads_threshold` flag appears in the fix, corroborating #119611's workaround was pointed at a real lever |
| [`pytorch/pytorch#130740`](https://github.com/pytorch/pytorch/issues/130740), "torch.compile slows down paged flash attention" (6×) | Fetched in full. Root cause, quoted: an `a.copy_(a)` **re-inplacing bug** the compiler failed to optimise away, not a fusion-plan decision. A correctness/dead-code-elimination defect wearing a performance-report title |
| [`pytorch/pytorch#185534`](https://github.com/pytorch/pytorch/issues/185534), "Sub-optimal heuristics in MixOrderReduction **prevent** fusion" | Fetched in full. This is the mirror-image report — fusion being too *conservative*, costing up to 1.63× by not merging reductions Blaze would call profitable. Real and shape-quantified (`[4096,8192]` and `[8192,8192]`, NVIDIA GB200), but it argues fusion should have happened *more*, which is the opposite of this lens's brief. Kept as context: it independently confirms reduction-fusion decisions carry real, shape-sensitive magnitude in *either* direction, which is the project's whole premise |
| [`openxla/xla#37117`](https://github.com/openxla/xla/issues/37117), broadcast duplication under fusion | Fetched in full, mechanism is real and well-argued (duplicated broadcasts replicate index-computation and register cost across consumers) but the responding XLA maintainer (`akuegel`) states plainly: *"GPU doesn't use this code anymore."* No measured regression is attached anywhere in the thread — a design-note discussion, not a field report |
| [`jax-ml/jax#24373`](https://github.com/jax-ml/jax/issues/24373), `jax.jit` 4× slower with `jnp.roll` | Fetched in full. A JAX maintainer (`jakevdp`) isolates it directly: *"it seems this issue is particular to the XLA:CPU compiler"* — confirmed CPU-backend-specific by testing the same repro on Colab GPU, where it does not reproduce. Out of scope: the brief is about GPU/Metal fusion. The follow-up `openxla/xla#18478` was not fetched, since the CPU-only finding already disqualifies the lead |
| `tracel-ai/burn#2129`, "Burn fusion optimisation" | Fetched in full. 2024, a design discussion about *when* to start a fusion exploration segment, not a user-reported slowdown with a shape |
| `tracel-ai/burn#3463`, "Slow metal performance" | Fetched in full. Two comments identify a **data-corruption race condition** (tensors reading back as zero on Metal/wgpu, filed separately as `cubecl#1120`) as at least part of the cause, not a fusion-plan decision |
| `tracel-ai/cubecl#984`, "Severe Performance Regressions" | Fetched in full. Closed by the reporter's own admission: *"the problem was my RMSnorm Benchmark… after refactoring the RMSNorm benchmark, the performance regression is fully resolved."* A benchmark-harness bug, not a real regression — recorded because it is exactly the class of "plausible number that would have entered the record as a finding" this project's own traps section warns about |
| `tracel-ai/burn#4875`, "CNN training much slower than PyTorch on MPS" | Fetched in full, zero comments, unresolved. Uses the `tch`/LibTorch backend, not the `wgpu`/fusion backend this project measures — a different code path entirely, not evidence about fusion plan choice |
| `tracel-ai/cubecl#1215`, "High launch overhead for Metal" | Fetched in full. Real and Metal-specific, but it is about **per-kernel launch cost** (uniform buffers vs push constants), not a fusion-plan regression — it is evidence for *why* fusion (fewer, larger kernels) tends to win on Metal, the opposite direction from what this lens was asked to mine. Kept as background context only |

## Gaps, named

- The `karthick.ai` blog post on TorchInductor reduction kernels, surfaced by web search with a promising quote about the persistent-reduction-to-looped-reduction fallback threshold, was **not fetched**. It is not cited anywhere above and should not be treated as read.
- `openxla/xla#18478` (the JAX:CPU follow-up filed against XLA directly) was not fetched, since the CPU-only finding in the parent JAX issue already disqualified the lead for this GPU/Metal-focused packet.
- No PyTorch, XLA, or CubeCL report was found that names a **specific numeric shape threshold** (a batch size, a hidden width, a sequence length) at which a fusion regression turns on or off, the way Blaze's own `mlp1025` result or the `merge_two` veto sweep does. Every practitioner report in this corpus reports "this one model regressed" rather than "regression begins at N." This is a real gap in the field evidence relative to what a bench-driven exhaustive sweep can produce, and it is worth stating plainly in the write-up: **practitioner reports establish that the phenomenon is real in production systems; they do not establish its shape-dependence the way Blaze's own instrument does.** That gap is exactly what the project's own measurement contributes beyond restating the literature.
- No burn/cubecl issue was found where a user explicitly disabled fusion (partially or fully) and reported the result faster — the "partial disabling was the fix" evidence (question 4 of the brief) came entirely from PyTorch's `realize_reads_threshold`/`realize_opcount_threshold`/load-count-cap mechanisms, never from Burn's own tracker. Burn's fusion system does not currently expose an equivalent user-facing threshold to tune, which is itself worth noting: **Blaze's contract-guarded measurement approach has no existing "turn the fusion knob down" escape hatch to compare itself against in Burn**, unlike Inductor.

## Recommended build list, deduplicated against waves 1 and 2, ranked

1. **QK-RMSNorm transformer block** (from #179423/#179494) — the strongest candidate in this wave. Not a duplicate of wave 2's candidate 1 (plain-LayerNorm transformer block): it has two additional reduction sites (Q-RMSNorm, K-RMSNorm) that wave 2's candidate does not, is backed by an actual maintainer-confirmed production regression rather than pure inference, and directly tests whether cut-count keeps scaling past three reductions/block. **Build this instead of, or alongside, wave 2's candidate 1** — it is a refinement with field evidence behind it, not a competing guess. It also lands inside a genuine open question wave 3 raised independently the same day: wave 3's academic sources found LayerNorm-shaped matmul-sandwiched reductions resolving toward *full* fusion (Apollo, FusionStitching), against Blaze's own softmax-shaped reduction resolving toward an *interior* cut, and recommends an isolated LayerNorm test before the full transformer block. This candidate's RMSNorm sites are neither LayerNorm nor softmax — a third reduction shape — so building it contributes a data point to that exact contradiction rather than sitting beside it unrelated.
2. **Shared-trunk, two-head fan-out** (from #191469, generalised past its non-buildable scatter specifics) — the only candidate in any wave testing the *redundant-computation* mechanism rather than the *register-pressure* mechanism. Genuinely new topology: one reduction feeding two independently-fused consumer chains.
3. **Aligned-width (4096) deep LayerNorm→GELU stack, no residual** (from #119611) — cheap to build (reuses the existing MLP network file with the residual stripped and GELU swapped in), and it is a direct falsification test of whether wave 1's width-parity finding is really about *width* or partly about *activation complexity*.
4. Burn/CubeCL's `#4807` per-kernel framework-tax figure (~6.5 µs/kernel) is recommended for citation in the write-up's selection-cost section as third-party corroboration, **not as something to build** — it is a number, not an architecture.
5. No fifth architecture is recommended. Extending past four would mean including a candidate this wave's own evidence rates weakly (the broadcast-duplication or CPU-only leads), which the brief's own confabulation guard argues against padding in.

## What this packet does not do

It does not pick build order among these and wave 1/2's remaining candidates, and it does not resolve whether the forward-pass QK-RMSNorm block reproduces a comparable effect to the backward-pass regression that motivates it — only a measurement can do that. Build-order and implementation choices belong with the measurement context in the root `CLAUDE.md`'s decision record, per this folder's stated convention.
