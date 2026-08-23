# crates — the Rust workspace members

Blaze's own code. Everything Burn-side lives in `vendor/burn-stock` (gitignored) and eventually as a tracked patch; nothing in this folder is a fork of Burn.

## The map

```
crates/
├─ CLAUDE.md      this file
└─ blaze-bench/   the v1 feasibility rig — see its own CLAUDE.md
```

## Why there is only one crate

The README's planned layout has three (`blaze-core`, `blaze-burn`, `blaze-bench`). Only the rig exists, deliberately: the interfaces a planner needs are not visible yet, and a workspace split made before they are visible bakes in the wrong boundaries. Craftsmanship's rule applies — invest in modularity when the second component arrives, not in anticipation of it.

The split has a concrete trigger rather than a date: **`blaze-core` earns its own crate the moment something other than `blaze-bench` needs the planner.** Until then a module inside the rig is the honest shape.

## The intended arc

```
blaze-bench   NOW    the rig: force a plan, time it, answer the gate
blaze-core    v2     planner, candidate generation, contracts, guards, cache
blaze-burn    v2     the Burn adapter, kept thin — target 75–85% of the code
                     in Blaze, 15–25% in Burn integration
blaze-gui     v2+    live comparison and training playback, for the write-up
```

`blaze-bench` survives all of it — once `blaze-core` exists, the rig becomes its consumer and gains a third arm (`adaptive`) alongside `burn_pick` and `unfused`.

## Conventions

- **File names describe the work inside them**, not the category they belong to: `measure_execution_timing.rs`, not `harness.rs`. Casing is snake_case rather than the portfolio-standard PascalCase because Rust's `non_snake_case` lint fires on PascalCase module files — the descriptive half of the rule binds, the casing half bends, which is what the rule itself permits.
- **The measurement protocol is a stable interface.** Anything that changes how a sample is taken invalidates comparison with every number already recorded, so it changes with the same care as a public API.
- **Every number carries its provenance** — machine, Burn revision, autotune level, sample count, and the noise band it was measured against. A figure without those is not a measurement.
