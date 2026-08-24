# research — external evidence packets

Durable research artefacts that inform Blaze's experiments: literature surveys, prior-art readings, candidate lists. Each file is a dated packet with its sources cited and its confidence stated per claim; contradictions are preserved rather than averaged. A packet records what the outside world says — the measurements that confirm or refute it live in `crates/blaze-bench` and the decision record in the root `CLAUDE.md`.

This folder appeared 2026-08-24 with its first packet, per the no-empty-scaffolding rule: directories exist when they hold content.

## The map

```
research/
├─ CLAUDE.md                                       this file
└─ Fusion Policy Candidates For The 4-4-4 Matrix.md
                                                   2026-08-24 packet: candidate
                                                   architectures per fusion-policy
                                                   category (no/full/intermediate),
                                                   mechanisms, confidence, the GNN
                                                   contradiction, and the named gaps
                                                   (width-parity is a novel finding)
```

## Conventions

- **A packet is evidence, not a decision.** Build-order and implementation choices are made in the main thread with the measurement context, and recorded in the root decision record.
- **Every claim carries its source and confidence.** A number that cannot be traced to a primary source is flagged as untraceable, not silently included.
- **Packets are dated and immutable in spirit** — a later reading that overturns one gets its own entry or a dated correction, never a silent rewrite, because experiments may have already cited the original.

## Place in the whole

Feeds `crates/blaze-bench/src/networks/` (new architectures get built from these candidates) and the README's prior-art section. The root `CLAUDE.md` decision record references packets when a build decision draws on one.
