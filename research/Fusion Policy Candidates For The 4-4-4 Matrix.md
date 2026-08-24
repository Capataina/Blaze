# Fusion-policy candidate architectures — the 4/4/4 research packet

External research, 2026-08-24, gathered to populate the 4/4/4 evidence matrix: four architectures each where **no fusion** wins, **full fusion** wins, and an **intermediate partition** beats both endpoints. Sources were read as primary documents where possible; three papers were fetched and quoted from their own text (AStitch ASPLOS '22, FuseFlow ASPLOS '26, Persistent RNNs ICML '16). Confidence is stated per row, and contradictions are preserved rather than averaged.

One framing caveat governs the whole packet: **most rigorous fusion-tradeoff literature is CUDA/NVIDIA-specific.** The mechanisms (register files, shared memory, occupancy cliffs) are GPU-architecture-general and Apple's own Metal documentation confirms they operate on this hardware, but every numeric threshold cited is an NVIDIA number, not an M5 number. Treat mechanisms as transferable, thresholds as not.

## Category (a) — NO fusion wins

| Architecture | Concrete shape | Mechanism | Confidence |
|---|---|---|---|
| Residual MLP at odd width | LN→Linear→GELU→Linear→residual ×8, width 1025 | Odd width defeats vectorisation/coalescing in the fused path | High — Blaze's own result, reproduced 3×. **No external literature found on width-parity effects: this is a novel finding, ours to write up** |
| Persistent/fused RNN cells past the register ceiling | LSTM/GRU, hidden ≳1152 or growing batch | The maximally-fused kernel stashes recurrent weights in the register file; past a hidden-size ceiling it cannot, and at large batch the GEMM-based (unfused, vendor-tuned) route wins | High mechanism / inferred crossover — Diamos et al., ICML 2016 ([pdf](http://proceedings.mlr.press/v48/diamos16.pdf)): "we dedicate 896 bytes to store recurrent weights" |
| Layout-forcing fusion around vendor conv kernels | conv graphs where fusion inserts NCHW↔NHWC transposes | The forced transpose is itself memory-bound and offsets what fusion saved | Medium — [TensorRT#4677](https://github.com/NVIDIA/tensorrt/issues/4677); NB Burn's own `nhwc_relayout/fuser.rs` carries a literal `TODO: proper score calculation`, so Burn has not solved this either |
| GEMM epilogue fusion vs bare vendor GEMM | matmul-dominated block with a fused elementwise epilogue | A hand-fused epilogue kernel can be worse-tuned than the vendor GEMM it replaces | Medium — Colfax CUTLASS notes: "replacing cuBLAS for an individual GEMM may not always be profitable". Matches Blaze's own 21.5% unfused win on the 5-op MLP @ batch 1024 |
| Ops XLA refuses to fuse by policy | conv, sort, all-reduce anywhere in a graph | A production compiler team ships a hard "never fuse these" list — strongest evidence a whole op class is better unfused | High — Snider & Liang 2023, [arXiv:2301.13062](https://arxiv.org/abs/2301.13062): "XLA maintains a list of 'expensive' operations… that should not be fused" |

## Category (b) — FULL fusion wins

| Architecture | Concrete shape | Mechanism | Confidence |
|---|---|---|---|
| Long elementwise chain | mul/add/tanh ×48, w4096 | Memory-bound, no reduction boundary; fusion removes N−1 memory round-trips | High — ours, +1411% |
| CNN stack | conv3×3→relu→pool ×3 | Compute-bound convs dominate; the elementwise tail is pure upside | High — ours, +141% |
| Persistent RNN at small batch | hidden ≈1152, batch 4 | Maximal fusion turns memory-bound GEMV sequences compute-bound; 30× measured (0.099→2.8 TFLOP/s on TitanX) | High — Diamos et al. 2016 |
| Depthwise-separable conv (MobileNet family) | depthwise 3×3 → pointwise 1×1 fused | Both stages memory-bound; fusing deletes the depthwise intermediate entirely | High — [ACM 2024](https://dl.acm.org/doi/fullHtml/10.1145/3677333.3678153) |
| Conv+Bias+ReLU (canonical vertical fusion) | any conv→bias→relu triple | Output tile already resident when the epilogue runs; cuDNN ships this as a first-class fused API | High — vendor-shipped pattern |
| Single-pass fused LayerNorm/RMSNorm | LN over hidden dim, no larger reduction crossed | Small local reduction + elementwise collapse to one launch; no register cost | Medium-high (a 16.5×/39.1× figure circulating in search results could NOT be traced to a primary source — do not cite it) |

## Category (c) — INTERMEDIATE wins

| Architecture | Concrete shape | Mechanism | Confidence |
|---|---|---|---|
| Attention stacks | 4 blocks, b8 × s256 × d256 | Softmax reduction between matmuls is the hardest legal fusion boundary; fusing across keeps `[b,s,s]` live | High — ours, −4.2%, bit-identical; mechanism corroborated by FlashAttention and AStitch independently |
| Squeeze-and-Excitation inside MBConv (EfficientNet family) | expand 1×1 → depthwise 3×3 → **global-avg-pool → FC → sigmoid → scale** → project 1×1 → residual | Same reduce-then-broadcast as attention: the SE branch's global pool is a hard reduction inside an otherwise fusable chain | Speculative but mechanistically strong — inference from our attention result + AStitch's pattern taxonomy; no direct paper found |
| Reduce-then-broadcast conv blocks (training-mode BatchNorm/GroupNorm) | conv block where batch/spatial statistics feed a broadcast normalise+scale+activation | AStitch names exactly this as one of two patterns compilers mishandle: redundant recompute or refuse-to-fuse, neither endpoint right | Medium — AStitch ASPLOS '22 (read in full): "reduce ops with its consumers… and costly element-wise ops followed by broadcast ops"; its Figure 4 worked example is a Transformer subgraph |
| GNN aggregation (GCN/GraphSAGE) | message passing: aggregate → matmul | **CONTRADICTED — do not build on this.** See below | Low |

## Contradictions preserved

**GNN fusion degradation is likely a confabulation.** A confident search-result claim ("GCN degrades ~2.6× under full fusion") is contradicted by its own primary source: FuseFlow (ASPLOS '26, read directly) reports its *maximal-fusion* configuration **winning** 2.63× over unfused GCN — and FuseFlow targets reconfigurable dataflow hardware, not GPUs, anyway. No GPU-specific paper measuring GNN fusion regression was found. Status: open question, weakest candidate in the packet, deprioritised.

**AStitch supports a narrower claim than Blaze's.** AStitch frames reduce-then-broadcast as a compiler defect fixed by smarter codegen ("stitching"); it never tests whether an externally *measured* partition beats a compiler's best static choice. Citing it as evidence for Blaze's exact claim would over-reach — it is evidence the diagnosed problem is real, not that measurement is the fix.

## Gaps, named

- Width-parity/alignment sensitivity of fusion: no prior art found. Blaze's mlp1025 finding appears novel.
- Apple-Silicon-specific fusion numbers: absent from the literature. One Metal primary source confirms the occupancy/register mechanism ([Apple Tech Talk 111373](https://developer.apple.com/videos/play/tech-talks/111373/): "The GPU lowers occupancy to keep registers on chip… excessive eviction and data thrashing").
- GNN-on-GPU fusion regressions: no primary source either way.
- SE/MBConv fusion partitions: inference, not citation — measuring it here would itself be a small novel result.

## What this packet does not do

It does not pick the build order. That decision belongs with the measurement context (which categories are short, what Burn's tensor API makes cheap to express, what the bench can classify per day).
