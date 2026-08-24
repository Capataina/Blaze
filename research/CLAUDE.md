# research — external evidence packets

Durable research artefacts that inform Blaze's experiments: literature surveys, prior-art readings, candidate lists. Each file is a dated packet with its sources cited and its confidence stated per claim; contradictions are preserved rather than averaged. A packet records what the outside world says — the measurements that confirm or refute it live in `crates/blaze-bench` and the decision record in the root `CLAUDE.md`.

This folder appeared 2026-08-24 with its first packet, per the no-empty-scaffolding rule: directories exist when they hold content.

## The map

```
research/
├─ CLAUDE.md                                       this file
├─ Fusion Policy Candidates For The 4-4-4 Matrix.md
│                                                  2026-08-24 packet, wave 1: candidate
│                                                  architectures per fusion-policy
│                                                  category (no/full/intermediate),
│                                                  mechanisms, confidence, the GNN
│                                                  contradiction, and the named gaps
│                                                  (width-parity flagged as a novel
│                                                  finding). Its two strongest
│                                                  intermediate leads (squeeze-
│                                                  excitation, group-norm) were built
│                                                  and MEASURED FULL FUSION the same
│                                                  day — see wave 2
├─ Fusion Policy Candidates, Wave 2 — Matmul-Sandwiched Reductions.md
                                                   2026-08-24 packet, wave 2: redirected
                                                   from Blaze's own discovered-cut-point
                                                   table after wave 1's falsification.
                                                   The mechanism inference (matmul-
                                                   sandwiched reductions create merge
                                                   decisions; conv-embedded ones don't)
                                                   and its ranked candidates — full
                                                   transformer block top priority. Also
                                                   narrows the width-parity novelty claim
                                                   (mechanism has prior art; the specific
                                                   plan-category flip does not) and adds a
                                                   new no-fusion mechanism: threadgroup/
                                                   shared-memory occupancy, distinct from
                                                   register pressure and alignment
├─ Fusion Policy Candidates, Wave 3 — Academic Partition-Search Evaluations.md
                                                   2026-08-24 packet, wave 3: reads the
                                                   EVALUATION SECTIONS of systems that
                                                   searched over fusion/partition decisions
                                                   (Korch, Apollo, FusionStitching,
                                                   DNNFusion, FlashAttention's own IO-
                                                   complexity analysis; Welder unreachable,
                                                   Mirage/BOLT only partially verified).
                                                   Central finding: Korch's Segformer
                                                   subgraph is a primary-sourced, shape-
                                                   conditional fusion-strategy flip on a
                                                   real model (TVM full-fuses at batch 1,
                                                   loses to a multi-kernel plan by 2.24x at
                                                   batch 16) — the closest external analogue
                                                   to Blaze's own thesis found across all
                                                   three waves, and it names a FIFTH no-
                                                   fusion mechanism (codegen-complexity
                                                   collapse) distinct from wave 2's four.
                                                   Also surfaces a genuine contradiction:
                                                   Apollo and FusionStitching both measured
                                                   a LayerNorm-shaped matmul-sandwiched
                                                   reduction and found FULL fusion optimal,
                                                   against Blaze's own softmax-shaped
                                                   reduction finding an INTERIOR cut optimal
                                                   — tempering wave 2's candidate-1
                                                   prediction rather than confirming it, and
                                                   recommending an isolated LayerNorm test
                                                   before the full transformer block
├─ Fusion Policy Candidates, Wave 4 — Practitioner Regression Reports.md
                                                   2026-08-24 packet, wave 4 (renamed from an
                                                   initial "wave 3" that collided with the
                                                   academic-evaluations packet above, gathered
                                                   independently the same session). MINES
                                                   GITHUB ISSUE TRACKERS rather than papers —
                                                   pytorch/pytorch (inductor), openxla/xla,
                                                   jax-ml/jax, triton-lang/triton, and our own
                                                   tracel-ai/burn / tracel-ai/cubecl — for real
                                                   users reporting fusion made a workload
                                                   SLOWER, with the actual dev-diagnosis
                                                   thread quoted, not a search snippet. Central
                                                   finding: PyTorch #179423/#179494, a
                                                   maintainer-confirmed, merged-PR regression
                                                   from over-fusing a QK-RMSNorm transformer
                                                   block's reduction sites (register spill from
                                                   an uncapped mixed-order-reduction fusion) —
                                                   the strongest field evidence in any wave
                                                   that a real production compiler regressed
                                                   from over-fusing exactly this op family, and
                                                   its forward-pass shape (5 reduction sites/
                                                   block, more than wave 2's plain-LayerNorm
                                                   candidate) is proposed as a refinement of
                                                   wave 2's candidate 1. Also finds a THIRD
                                                   no-fusion-adjacent mechanism distinct from
                                                   both wave 2 and wave 3's sets — redundant
                                                   computation from a shared producer
                                                   duplicated into multiple fused consumers
                                                   (PyTorch #191469) — and a real-world
                                                   LayerNorm+GELU regression at an ALIGNED
                                                   width (PyTorch #119611), which complicates
                                                   wave 1's width-parity novelty claim rather
                                                   than confirming it. Burn/CubeCL's own
                                                   tracker yielded no clean fusion-plan-choice
                                                   regression, but #4807 independently measures
                                                   the framework's own per-kernel tax (~6.5µs),
                                                   corroborating the root CLAUDE.md's selection-
                                                   cost arithmetic from outside the project
└─ Fusion Policy Candidates, Wave 5 — Production Compiler Source.md
                                                   2026-08-24 packet, wave 5 (renamed from an
                                                   initial "wave 4" that collided with the
                                                   practitioner-regression packet above, gathered
                                                   independently the same session). Reads FUSION-
                                                   DECISION SOURCE CODE from three shipped
                                                   compilers — PyTorch Inductor, XLA (GPU
                                                   backend), TVM's Relay FuseOps pass (v0.17.0
                                                   tag; main no longer carries Relay) — eight rules
                                                   quoted verbatim with permalinks. Central
                                                   finding: TVM's OpPatternKind algebra makes
                                                   matmul→softmax→matmul structurally unfusable
                                                   into one group (kOutEWiseFusable cannot chain
                                                   to another kOutEWiseFusable, not a threshold —
                                                   a hard rule), independently confirming wave 2's
                                                   matmul-sandwiched-reduction hypothesis by a
                                                   totally different mechanism than register
                                                   pressure. A second TVM finding complicates wave
                                                   2/3 instead of confirming them: LayerNorm/
                                                   GroupNorm/BatchNorm carry NO declared fusion
                                                   pattern at all and default to opaque, offering a
                                                   structural reason wave 3's Apollo/FusionStitching
                                                   full-fusion-on-LayerNorm results might reflect
                                                   "never offered a partial-fusion candidate" rather
                                                   than "search resolved toward more fusion" — and
                                                   sharpens wave 3's isolated-LayerNorm build with a
                                                   checkable prediction (near-zero cuts at the norm
                                                   seams specifically). Corrects wave 1's XLA
                                                   "never-fuse expensive-op list" claim against XLA's
                                                   own source: IsExpensive only gates duplication
                                                   under fan-out, not fusion outright. Cross-vendor-
                                                   corroborates wave 2's threadgroup-occupancy
                                                   candidate with two more production compilers'
                                                   hard-coded, differently-numbered thresholds
                                                   (XLA's per-device shared_memory_per_block
                                                   budget; Inductor's persistent-reduction threshold,
                                                   64/1024 by access-pattern hint). Independently
                                                   converges with wave 4's #191469 candidate
                                                   (shared-trunk fan-out) via Inductor's
                                                   realize_reads_threshold=4 and XLA's expensive-op
                                                   duplication gate — two disjoint corpora, one
                                                   mechanism, the same day. Two genuinely new build
                                                   candidates: a long-skip/DenseNet-style topology
                                                   testing graph-DISTANCE as an independent variable
                                                   (Inductor's are_long_distant_nodes, proximity >
                                                   64 nodes — liveness extension, not register
                                                   pressure), and an auxiliary-head architecture with
                                                   two differently-shaped simultaneous reductions
                                                   (XLA's AreReductionsMultiOutputFusionCompatible)
```

## Conventions

- **A packet is evidence, not a decision.** Build-order and implementation choices are made in the main thread with the measurement context, and recorded in the root decision record.
- **Every claim carries its source and confidence.** A number that cannot be traced to a primary source is flagged as untraceable, not silently included.
- **Packets are dated and immutable in spirit** — a later reading that overturns one gets its own entry or a dated correction, never a silent rewrite, because experiments may have already cited the original.

## Place in the whole

Feeds `crates/blaze-bench/src/networks/` (new architectures get built from these candidates) and the README's prior-art section. The root `CLAUDE.md` decision record references packets when a build decision draws on one.
