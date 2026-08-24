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
└─ Fusion Policy Candidates, Wave 3 — Academic Partition-Search Evaluations.md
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
```

## Conventions

- **A packet is evidence, not a decision.** Build-order and implementation choices are made in the main thread with the measurement context, and recorded in the root decision record.
- **Every claim carries its source and confidence.** A number that cannot be traced to a primary source is flagged as untraceable, not silently included.
- **Packets are dated and immutable in spirit** — a later reading that overturns one gets its own entry or a dated correction, never a silent rewrite, because experiments may have already cited the original.

## Place in the whole

Feeds `crates/blaze-bench/src/networks/` (new architectures get built from these candidates) and the README's prior-art section. The root `CLAUDE.md` decision record references packets when a build decision draws on one.
